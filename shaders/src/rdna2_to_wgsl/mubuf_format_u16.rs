//! 16-bit / sub-dword typed `MUBUF` formatted buffer analysis and WGSL lowering.
//!
//! On AMD RDNA2 (GFX10.3), typed `Buffer<uint16_t>` / `RWBuffer<uint16_t>` (`R16_UINT`,
//! `V#.STRIDE = 2`) and `Buffer<uint16_t4>` / `RWBuffer<uint16_t4>` (`R16G16B16A16_UINT`,
//! `V#.STRIDE = 8`) execute via 32-bit-VGPR `buffer_{load,store}_format_{x,xyzw}` (`d16 = 0`)
//! instructions whose hardware `V#` descriptor supplies the sub-dword or 4x16-bit packed stride:
//!
//! 1. **`buffer_load_format_x` (`V#.STRIDE = 1` or `2`):** extracts the sub-dword byte or u16
//!    lane from `sbuf[eff_byte_addr >> 2]` (`>> ((eff_byte_addr & mask) << 3) & val_mask`),
//!    preserving raw 32-bit identity when `stride == 0 || stride >= 4`.
//! 2. **`buffer_store_format_x` / narrowed 1-comp `xyzw` with 16-bit value (`V#.STRIDE < 4`):**
//!    upgrades the UAV to `array<atomic<u32>>` and performs thread-safe `atomicAnd`/`atomicOr`
//!    sub-dword RMW when runtime `stride < 4`, falling back to a normal store when `stride >= 4`.
//! 3. **Un-narrowed `buffer_{load,store}_format_xyzw` with 4x16-bit channels (`V#.STRIDE = 8`):**
//!    unpacks/packs 4x16-bit channels across 2 dwords (`base_dword`, `base_dword + 1`) when
//!    runtime `stride == 8` instead of clobbering adjacent elements at `base_dword + 2/+3`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use naga::{
    AtomicFunction, BinaryOperator, Expression, GlobalVariable, Handle, Statement, TypeInner,
};

use crate::rdna2::{Rdna2Detail, Rdna2Instruction, vop2_is_madk};
use crate::rdna2_cfg::ControlFlowGraph;

use super::ir_state::IrEmitter;
use super::isa_helpers::{
    DsLdsOp, StorageBufOpKind, checked_vgpr_reg, ds_lds_op, mtbuf_storage_op, mubuf_is_atomic,
    mubuf_storage_op,
};
use super::mubuf_format_width::mubuf_is_d16_raw;
use super::sdwa::{decode_sdwa, effective_vop1_src0, effective_vop2_srcs};

const MAX_BLOCK_VISITS: u8 = 8;

#[inline]
fn decode_u32_const_operand(src: u16, literal: Option<u32>) -> Option<u32> {
    match src {
        128..=192 => Some(u32::from(src - 128)),
        255 => literal,
        _ => None,
    }
}

#[inline]
fn is_u16_const_operand(src: u16, literal: Option<u32>) -> bool {
    decode_u32_const_operand(src, literal).is_some_and(|v| v <= 0xFFFF)
}

#[inline]
fn is_vop1_u16_producer(op: u8) -> bool {
    op == 0x0A || (0x50..=0x64).contains(&op)
}

#[inline]
fn is_vop1_u16_consumer(op: u8) -> bool {
    op == 0x0B || (0x50..=0x61).contains(&op) || matches!(op, 0x63 | 0x64)
}

#[inline]
fn is_vop2_u16_op(op: u8) -> bool {
    (0x32..=0x3B).contains(&op)
}

#[inline]
fn is_vop3_u16_producer(op: u16) -> bool {
    matches!(
        op,
        0x132..=0x13B | 0x18A | 0x1D0..=0x1E4 | 0x303..=0x30E | 0x314..=0x316 | 0x34B
    )
}

#[inline]
fn is_vop3_u16_consumer(op: u16) -> bool {
    matches!(
        op,
        0x132..=0x13B
            | 0x18B
            | 0x1D0..=0x1E1
            | 0x1E3..=0x1E4
            | 0x303..=0x30E
            | 0x311
            | 0x314..=0x316
            | 0x34B
    )
}

#[inline]
fn vgpr_from_src(src: u16) -> Option<u8> {
    (256..=511).contains(&src).then(|| (src - 256) as u8)
}

fn transfer_u16_prov(state: &mut [bool; 256], inst: &Rdna2Instruction) {
    let clobber = |st: &mut [bool; 256], base: u8, count: u8, val: bool| {
        for k in 0..count {
            if let Some(r) = checked_vgpr_reg(base, k) {
                st[usize::from(r)] = val;
            }
        }
    };
    let operand_is_u16 = |st: &[bool; 256], src: u16, lit: Option<u32>| -> bool {
        if let Some(v) = vgpr_from_src(src) {
            st[usize::from(v)]
        } else {
            is_u16_const_operand(src, lit)
        }
    };
    match inst.detail {
        Rdna2Detail::Vop1 {
            op,
            vdst,
            src0,
            literal,
        } => {
            if src0 == 0xF9
                && let Some(w1) = literal
            {
                let sdwa = decode_sdwa(w1, 0);
                state[usize::from(vdst)] = sdwa.dst_sel <= 4 && sdwa.dst_unused == 0;
            } else if op == 0x01 {
                let s0 = effective_vop1_src0(src0, literal);
                state[usize::from(vdst)] = operand_is_u16(state, s0, literal);
            } else {
                state[usize::from(vdst)] = is_vop1_u16_producer(op);
            }
        }
        Rdna2Detail::Vop2 {
            op,
            vdst,
            src0,
            vsrc1,
            literal,
        } => {
            let is_sdwa = src0 == 0xF9 && !vop2_is_madk(op) && literal.is_some();
            if is_sdwa && let Some(w1) = literal {
                let sdwa = decode_sdwa(w1, vsrc1);
                if sdwa.dst_sel == 5 {
                    state[usize::from(vdst)] = false;
                    return;
                }
                if sdwa.dst_sel <= 4 && sdwa.dst_unused == 0 {
                    state[usize::from(vdst)] = true;
                    return;
                }
            }
            let (s0, s1, eff_lit) = effective_vop2_srcs(op, src0, vsrc1, literal);
            let res = match op {
                0x01 => operand_is_u16(state, s0, eff_lit) && operand_is_u16(state, s1, eff_lit),
                0x1B => operand_is_u16(state, s0, eff_lit) || operand_is_u16(state, s1, eff_lit),
                0x16 => decode_u32_const_operand(s0, eff_lit).is_some_and(|sh| sh >= 16),
                _ => is_vop2_u16_op(op),
            };
            state[usize::from(vdst)] = res;
        }
        Rdna2Detail::Vop3 {
            op,
            vdst,
            src0,
            src1,
            src2,
            op_sel,
            literal,
            ..
        } => {
            if (op_sel & 8) != 0 {
                state[usize::from(vdst)] = false;
                return;
            }
            let res = match op {
                0x148 => decode_u32_const_operand(src2, literal).is_some_and(|w| w <= 16),
                0x11B => {
                    operand_is_u16(state, src0, literal) || operand_is_u16(state, src1, literal)
                }
                0x116 => decode_u32_const_operand(src0, literal).is_some_and(|sh| sh >= 16),
                0x101 => {
                    operand_is_u16(state, src0, literal) && operand_is_u16(state, src1, literal)
                }
                0x181 => operand_is_u16(state, src0, literal),
                _ => is_vop3_u16_producer(op),
            };
            state[usize::from(vdst)] = res;
        }
        Rdna2Detail::Vop3P { vdst, .. } => {
            state[usize::from(vdst)] = false;
        }
        Rdna2Detail::Mubuf { op, vdata, .. } => {
            if let Some(buf_op) = mubuf_storage_op(op)
                && !buf_op.is_store()
            {
                let is_sub =
                    matches!(buf_op, StorageBufOpKind::LoadUbyte | StorageBufOpKind::LoadUshort);
                clobber(state, vdata, buf_op.vdata_count(), is_sub);
            } else if mubuf_is_atomic(op) {
                clobber(state, vdata, 2, false);
            }
        }
        Rdna2Detail::Mtbuf { op, vdata, .. } => {
            if let Some(buf_op) = mtbuf_storage_op(op)
                && !buf_op.is_store()
            {
                clobber(state, vdata, buf_op.vdata_count(), false);
            }
        }
        Rdna2Detail::Mimg { op, dmask, vdata, .. } => {
            if !matches!(op, 0x08..=0x0B | 0x0C..=0x16) {
                clobber(state, vdata, (dmask.count_ones() as u8).max(1), false);
            }
        }
        Rdna2Detail::Ds { op, vdst, .. } => {
            let is_u16_load = matches!(op, 0x3A | 0x3C); // ds_read_u8 / ds_read_u16
            if let Some(lds_op) = ds_lds_op(op) {
                let dwords = match lds_op {
                    DsLdsOp::ReadContiguous(n) => n,
                    DsLdsOp::Read2 { .. } => 2,
                    DsLdsOp::Atomic { returns_value: true, .. }
                    | DsLdsOp::Swizzle
                    | DsLdsOp::Permute
                    | DsLdsOp::BPermute => 1,
                    _ => 0,
                };
                clobber(state, vdst, dwords, is_u16_load);
            } else {
                clobber(state, vdst, 1, is_u16_load);
            }
        }
        Rdna2Detail::Flat { vdst, .. } => clobber(state, vdst, 4, false),
        Rdna2Detail::Vintrp { vdst, .. } => state[usize::from(vdst)] = false,
        _ => {}
    }
}

/// Returns `true` iff every reachable consumer of all 4 channels `v[vdata..vdata+4]` produced by
/// `buffer_load_format_xyzw` at `(start_bb, load_inst_idx)` consumes them exclusively as 16-bit
/// values (e.g. `v_*_f16`, `sdwa` `WORD_0`/`WORD_1` packing, `& 0xFFFF`, `v_bfe_u32(_, _, 0, 16)`).
fn load_xyzw_all_channels_consumed_as_u16(
    active: &[Rdna2Instruction],
    cfg: &ControlFlowGraph,
    start_bb: usize,
    load_inst_idx: usize,
    vdata: u8,
) -> bool {
    let mut init_tracked = [None; 256];
    for c in 0..4u8 {
        let Some(r) = checked_vgpr_reg(vdata, c) else {
            return false;
        };
        init_tracked[usize::from(r)] = Some(c);
    }
    let mut chan_consumed = [false; 4];
    let mut visited_blocks = BTreeSet::new();
    let mut queue = VecDeque::new();
    queue.push_back((start_bb, load_inst_idx + 1, init_tracked));
    let mut inspected = 0usize;

    while let Some((bb_id, start_i, mut tracked)) = queue.pop_front() {
        if bb_id >= cfg.blocks.len() || cfg.blocks[bb_id].synthetic_exit {
            continue;
        }
        let block = &cfg.blocks[bb_id];
        for inst_idx in start_i.max(block.instr_range.start)..block.instr_range.end {
            inspected += 1;
            if inspected > 256 {
                return false;
            }
            let Some(inst) = active.get(inst_idx) else {
                continue;
            };
            if tracked.iter().all(Option::is_none) {
                break;
            }
            match inst.detail {
                Rdna2Detail::Vop1 {
                    op,
                    vdst,
                    src0,
                    literal,
                } => {
                    if src0 == 0xF9
                        && let Some(w1) = literal
                    {
                        let sdwa = decode_sdwa(w1, 0);
                        if let Some(r0) = vgpr_from_src(sdwa.src0.src)
                            && let Some(ch) = tracked[usize::from(r0)]
                        {
                            if sdwa.src0.sel <= 5 || sdwa.dst_sel <= 5 || is_vop1_u16_consumer(op) {
                                chan_consumed[usize::from(ch)] = true;
                            } else {
                                return false;
                            }
                        }
                        if let Some(ch) = tracked[usize::from(vdst)] {
                            if sdwa.dst_sel == 5 && sdwa.dst_unused == 2 {
                                // `dst_sel:WORD_1 dst_unused:PRESERVE` packs `vdst.lo16` with `src0`.
                                chan_consumed[usize::from(ch)] = true;
                            }
                            tracked[usize::from(vdst)] = None;
                        }
                    } else {
                        let s0 = effective_vop1_src0(src0, literal);
                        let propagated = if op == 0x01 {
                            vgpr_from_src(s0).and_then(|r| tracked[usize::from(r)])
                        } else {
                            if let Some(r0) = vgpr_from_src(s0)
                                && let Some(ch) = tracked[usize::from(r0)]
                            {
                                if is_vop1_u16_consumer(op) {
                                    chan_consumed[usize::from(ch)] = true;
                                } else {
                                    return false;
                                }
                            }
                            None
                        };
                        tracked[usize::from(vdst)] = propagated;
                    }
                }
                Rdna2Detail::Vop2 {
                    op,
                    vdst,
                    src0,
                    vsrc1,
                    literal,
                } => {
                    let is_sdwa = src0 == 0xF9 && !vop2_is_madk(op) && literal.is_some();
                    let sdwa = is_sdwa.then(|| decode_sdwa(literal.unwrap_or(0), vsrc1));
                    let (s0, s1, eff_lit) = effective_vop2_srcs(op, src0, vsrc1, literal);
                    let c0 = vgpr_from_src(s0).and_then(|r| tracked[usize::from(r)]);
                    let c1 = vgpr_from_src(s1).and_then(|r| tracked[usize::from(r)]);
                    let mut propagated = None;
                    if op == 0x01 && !is_sdwa {
                        if let Some(ch) = c0
                            && (c1 == Some(ch) || is_u16_const_operand(s1, eff_lit))
                        {
                            propagated = Some(ch);
                        } else if let Some(ch) = c1
                            && is_u16_const_operand(s0, eff_lit)
                        {
                            propagated = Some(ch);
                        } else if c0.is_some() || c1.is_some() {
                            return false;
                        }
                    } else {
                        let u16_mask_and = op == 0x1B
                            && (is_u16_const_operand(s0, eff_lit)
                                || is_u16_const_operand(s1, eff_lit));
                        if let Some(ch) = c0 {
                            if is_vop2_u16_op(op)
                                || u16_mask_and
                                || sdwa.is_some_and(|sd| sd.src0.sel <= 5 || sd.dst_sel <= 5)
                            {
                                chan_consumed[usize::from(ch)] = true;
                            } else {
                                return false;
                            }
                        }
                        if let Some(ch) = c1 {
                            if is_vop2_u16_op(op)
                                || u16_mask_and
                                || sdwa.is_some_and(|sd| sd.src1.sel <= 5 || sd.dst_sel <= 5)
                            {
                                chan_consumed[usize::from(ch)] = true;
                            } else {
                                return false;
                            }
                        }
                    }
                    tracked[usize::from(vdst)] = propagated;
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
                    let c0 = vgpr_from_src(src0).and_then(|r| tracked[usize::from(r)]);
                    let c1 = vgpr_from_src(src1).and_then(|r| tracked[usize::from(r)]);
                    let c2 = vgpr_from_src(src2).and_then(|r| tracked[usize::from(r)]);
                    let mut propagated = None;
                    if op == 0x101 {
                        if let Some(ch) = c0
                            && (c1 == Some(ch) || is_u16_const_operand(src1, literal))
                        {
                            propagated = Some(ch);
                        } else if let Some(ch) = c1
                            && is_u16_const_operand(src0, literal)
                        {
                            propagated = Some(ch);
                        } else if c0.is_some() || c1.is_some() {
                            return false;
                        }
                    } else if op == 0x181 {
                        propagated = c0;
                    } else {
                        let is_u16_bfe = op == 0x148
                            && decode_u32_const_operand(src1, literal) == Some(0)
                            && decode_u32_const_operand(src2, literal).is_some_and(|w| w <= 16);
                        let is_u16_and = op == 0x11B
                            && (is_u16_const_operand(src0, literal)
                                || is_u16_const_operand(src1, literal));
                        for ch in [c0, c1, c2].into_iter().flatten() {
                            if is_vop3_u16_consumer(op) || is_u16_bfe || is_u16_and {
                                chan_consumed[usize::from(ch)] = true;
                            } else {
                                return false;
                            }
                        }
                    }
                    tracked[usize::from(vdst)] = propagated;
                }
                Rdna2Detail::Vop3P {
                    vdst,
                    src0,
                    src1,
                    src2,
                    ..
                } => {
                    for s in [src0, src1, src2] {
                        if vgpr_from_src(s).is_some_and(|r| tracked[usize::from(r)].is_some()) {
                            return false;
                        }
                    }
                    tracked[usize::from(vdst)] = None;
                }
                Rdna2Detail::Vopc {
                    src0,
                    vsrc1,
                    literal,
                    ..
                } => {
                    let s0 = if src0 == 0xF9 {
                        literal.map(|w1| decode_sdwa(w1, vsrc1).src0.src).unwrap_or(src0)
                    } else {
                        src0
                    };
                    if vgpr_from_src(s0).is_some_and(|r| tracked[usize::from(r)].is_some())
                        || tracked[usize::from(vsrc1)].is_some()
                    {
                        return false;
                    }
                }
                Rdna2Detail::Mubuf {
                    op,
                    vaddr,
                    vdata,
                    offen,
                    idxen,
                    ..
                } => {
                    if (offen || idxen) && tracked[usize::from(vaddr)].is_some() {
                        return false;
                    }
                    if let Some(buf_op) = mubuf_storage_op(op) {
                        let cnt = buf_op.vdata_count();
                        if buf_op.is_store() {
                            for k in 0..cnt {
                                if checked_vgpr_reg(vdata, k)
                                    .is_some_and(|r| tracked[usize::from(r)].is_some())
                                {
                                    return false;
                                }
                            }
                        } else {
                            for k in 0..cnt {
                                if let Some(r) = checked_vgpr_reg(vdata, k) {
                                    tracked[usize::from(r)] = None;
                                }
                            }
                        }
                    }
                }
                Rdna2Detail::Exp { vsrc, .. } => {
                    if vsrc.iter().any(|&r| tracked[usize::from(r)].is_some()) {
                        return false;
                    }
                }
                Rdna2Detail::Mimg {
                    op,
                    dmask,
                    vdata,
                    vaddr,
                    ..
                } => {
                    if tracked[usize::from(vaddr)].is_some() {
                        return false;
                    }
                    let cnt = (dmask.count_ones() as u8).max(1);
                    if matches!(op, 0x08..=0x0B | 0x0C..=0x16) {
                        for k in 0..cnt {
                            if checked_vgpr_reg(vdata, k)
                                .is_some_and(|r| tracked[usize::from(r)].is_some())
                            {
                                return false;
                            }
                        }
                    } else {
                        for k in 0..cnt {
                            if let Some(r) = checked_vgpr_reg(vdata, k) {
                                tracked[usize::from(r)] = None;
                            }
                        }
                    }
                }
                Rdna2Detail::Ds {
                    addr,
                    data0,
                    data1,
                    vdst,
                    ..
                } => {
                    if tracked[usize::from(addr)].is_some()
                        || tracked[usize::from(data0)].is_some()
                        || tracked[usize::from(data1)].is_some()
                    {
                        return false;
                    }
                    tracked[usize::from(vdst)] = None;
                }
                Rdna2Detail::Flat {
                    addr,
                    data,
                    vdst,
                    ..
                } => {
                    if tracked[usize::from(addr)].is_some() || tracked[usize::from(data)].is_some()
                    {
                        return false;
                    }
                    for k in 0..4u8 {
                        if let Some(r) = checked_vgpr_reg(vdst, k) {
                            tracked[usize::from(r)] = None;
                        }
                    }
                }
                _ => {}
            }
        }
        if tracked.iter().any(Option::is_some) {
            for sid in block.terminator.successors() {
                if sid < cfg.blocks.len()
                    && !cfg.blocks[sid].synthetic_exit
                    && visited_blocks.insert(sid)
                {
                    let s_start = cfg.blocks[sid].instr_range.start;
                    queue.push_back((sid, s_start, tracked));
                }
            }
        }
    }
    chan_consumed.iter().all(|&c| c)
}

/// Analyze 16-bit typed-buffer `MUBUF` formatted loads & stores (`R16G16B16A16_UINT` `stride == 8`
/// and `R16_UINT` `stride < 4` stores).
pub(super) fn analyze_mubuf_format_16bit(
    bytes: &[u8],
    active: &[Rdna2Instruction],
    cfg: &ControlFlowGraph,
    narrow_insts: &BTreeMap<usize, u8>,
) -> (BTreeSet<usize>, BTreeSet<usize>) {
    let mut xyzw_u16_insts = BTreeSet::new();
    let mut subdword_store_insts = BTreeSet::new();

    let has_fmt_candidate = active.iter().any(|inst| {
        !inst.truncated
            && matches!(
                inst.detail,
                Rdna2Detail::Mubuf {
                    op: 0x03 | 0x04 | 0x07,
                    idxen: true,
                    offen: false,
                    ..
                }
            )
            && !mubuf_is_d16_raw(bytes, inst.offset)
    });
    if !has_fmt_candidate || cfg.blocks.is_empty() {
        return (xyzw_u16_insts, subdword_store_insts);
    }

    let n_blocks = cfg.blocks.len();
    let mut block_in: Vec<Option<[bool; 256]>> = vec![None; n_blocks];
    let mut visits = vec![0u8; n_blocks];
    let mut worklist = VecDeque::new();
    block_in[0] = Some([false; 256]);
    worklist.push_back(0usize);

    while let Some(bb_id) = worklist.pop_front() {
        let block = &cfg.blocks[bb_id];
        if block.synthetic_exit {
            continue;
        }
        let Some(mut st) = block_in[bb_id] else {
            continue;
        };
        for inst_idx in block.instr_range.clone() {
            if let Some(inst) = active.get(inst_idx) {
                transfer_u16_prov(&mut st, inst);
            }
        }
        for sid in block.terminator.successors() {
            if sid >= n_blocks || cfg.blocks[sid].synthetic_exit {
                continue;
            }
            let changed = match &mut block_in[sid] {
                None => {
                    block_in[sid] = Some(st);
                    true
                }
                Some(existing) => {
                    if visits[sid] >= MAX_BLOCK_VISITS {
                        false
                    } else {
                        let mut c = false;
                        for r in 0..256 {
                            let m = existing[r] && st[r];
                            if existing[r] != m {
                                existing[r] = m;
                                c = true;
                            }
                        }
                        c
                    }
                }
            };
            if changed {
                visits[sid] = visits[sid].saturating_add(1);
                worklist.push_back(sid);
            }
        }
    }

    for (bb_id, block) in cfg.blocks.iter().enumerate() {
        if block.synthetic_exit {
            continue;
        }
        let Some(mut st) = block_in[bb_id] else {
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
                    vdata,
                    ..
                } = inst.detail
                && !mubuf_is_d16_raw(bytes, inst.offset)
            {
                match op {
                    0x03 if !narrow_insts.contains_key(&inst_idx) => {
                        if load_xyzw_all_channels_consumed_as_u16(active, cfg, bb_id, inst_idx, vdata)
                        {
                            xyzw_u16_insts.insert(inst_idx);
                        }
                    }
                    0x04 => {
                        if st[usize::from(vdata)] {
                            subdword_store_insts.insert(inst_idx);
                        }
                    }
                    0x07 => {
                        if narrow_insts.get(&inst_idx) == Some(&1) {
                            if st[usize::from(vdata)] {
                                subdword_store_insts.insert(inst_idx);
                            }
                        } else if !narrow_insts.contains_key(&inst_idx) {
                            let all_u16 = (0..4u8).all(|k| {
                                checked_vgpr_reg(vdata, k).is_some_and(|r| st[usize::from(r)])
                            });
                            if all_u16 {
                                xyzw_u16_insts.insert(inst_idx);
                            }
                        }
                    }
                    _ => {}
                }
            }
            transfer_u16_prov(&mut st, inst);
        }
    }

    (xyzw_u16_insts, subdword_store_insts)
}

impl IrEmitter {
    /// Branch-free sub-dword lane extract for `buffer_load_format_x` (`op == 0x00`) when runtime
    /// `V#.STRIDE` is `1` (`R8_UINT`) or `2` (`R16_UINT`), identity when `stride == 0 || stride >= 4`.
    pub(super) fn emit_mubuf_fmt_subdword_extract(
        &mut self,
        word: Handle<Expression>,
        eff_byte_addr: Handle<Expression>,
        elem_stride: u32,
        elem_stride_expr: Option<Handle<Expression>>,
    ) -> Handle<Expression> {
        if let Some(stride_e) = elem_stride_expr {
            let one = self.lit_u32(1);
            let two = self.lit_u32(2);
            let three = self.lit_u32(3);
            let zero = self.lit_u32(0);
            let is_s1 = self.emit_bin(BinaryOperator::Equal, stride_e, one);
            let is_s2 = self.emit_bin(BinaryOperator::Equal, stride_e, two);
            let lm_01 = self.emit_select(is_s1, three, zero);
            let lane_mask = self.emit_select(is_s2, two, lm_01);
            let lane = self.emit_bin(BinaryOperator::And, eff_byte_addr, lane_mask);
            let bit_shift = self.emit_bin(BinaryOperator::ShiftLeft, lane, three);
            let shifted = self.emit_bin(BinaryOperator::ShiftRight, word, bit_shift);
            let mask_ff = self.lit_u32(0xFF);
            let mask_ffff = self.lit_u32(0xFFFF);
            let mask_all = self.lit_u32(0xFFFF_FFFF);
            let vm_01 = self.emit_select(is_s1, mask_ff, mask_all);
            let val_mask = self.emit_select(is_s2, mask_ffff, vm_01);
            self.emit_bin(BinaryOperator::And, shifted, val_mask)
        } else if elem_stride == 1 || elem_stride == 2 {
            let lane_mask = self.lit_u32(if elem_stride == 1 { 3 } else { 2 });
            let lane = self.emit_bin(BinaryOperator::And, eff_byte_addr, lane_mask);
            let three = self.lit_u32(3);
            let bit_shift = self.emit_bin(BinaryOperator::ShiftLeft, lane, three);
            let shifted = self.emit_bin(BinaryOperator::ShiftRight, word, bit_shift);
            let val_mask = self.lit_u32(if elem_stride == 1 { 0xFF } else { 0xFFFF });
            self.emit_bin(BinaryOperator::And, shifted, val_mask)
        } else {
            word
        }
    }

    /// Dynamic-stride 1-component formatted store: performs atomic sub-dword RMW when runtime
    /// `V#.STRIDE < 4` (`R8_UINT`/`R16_UINT`) and a normal 32-bit guarded store otherwise.
    pub(super) fn emit_mubuf_fmt_dyn_subdword_store(
        &mut self,
        buf_global: Handle<GlobalVariable>,
        base_dword: Handle<Expression>,
        eff_byte_addr: Handle<Expression>,
        stride_e: Handle<Expression>,
        val: Handle<Expression>,
    ) {
        let buf_ptr = self.raw_expr(Expression::GlobalVariable(buf_global));
        let buf_len = self.emit_expr(Expression::ArrayLength(buf_ptr));
        let in_bounds = self.emit_bin(BinaryOperator::Less, base_dword, buf_len);
        let is_atomic = matches!(
            self.module.types[self.module.global_variables[buf_global].ty].inner,
            TypeInner::Array { base, .. }
                if matches!(self.module.types[base].inner, TypeInner::Atomic(_))
        );
        let accept = self.lower_nested(|s| {
            let elem_ptr = s.emit_expr(Expression::Access {
                base: buf_ptr,
                index: base_dword,
            });
            let one = s.lit_u32(1);
            let two = s.lit_u32(2);
            let is_s1_outer = s.emit_bin(BinaryOperator::Equal, stride_e, one);
            let is_s2_outer = s.emit_bin(BinaryOperator::Equal, stride_e, two);
            let is_sub = s.emit_bin(BinaryOperator::InclusiveOr, is_s1_outer, is_s2_outer);
            let sub_arm = s.lower_nested(|s2| {
                let is_s1 = is_s1_outer;
                let three = s2.lit_u32(3);
                let addr_mask = s2.emit_select(is_s1, three, two);
                let mask_ff = s2.lit_u32(0xFF);
                let mask_ffff = s2.lit_u32(0xFFFF);
                let width_mask = s2.emit_select(is_s1, mask_ff, mask_ffff);
                let lane = s2.emit_bin(BinaryOperator::And, eff_byte_addr, addr_mask);
                let bit_shift = s2.emit_bin(BinaryOperator::ShiftLeft, lane, three);
                let masked = s2.emit_bin(BinaryOperator::And, val, width_mask);
                let placed = s2.emit_bin(BinaryOperator::ShiftLeft, masked, bit_shift);
                let slot_mask = s2.emit_bin(BinaryOperator::ShiftLeft, width_mask, bit_shift);
                let inv_mask = s2.emit_bit_not(slot_mask);
                if is_atomic {
                    for (fun, v) in [
                        (AtomicFunction::And, inv_mask),
                        (AtomicFunction::InclusiveOr, placed),
                    ] {
                        let res = s2.raw_expr(Expression::AtomicResult {
                            ty: s2.types.u32_ty,
                            comparison: false,
                        });
                        s2.push_stmt(Statement::Atomic {
                            pointer: elem_ptr,
                            fun,
                            value: v,
                            result: Some(res),
                        });
                    }
                } else {
                    let old_word = s2.emit_expr(Expression::Load { pointer: elem_ptr });
                    let cleared = s2.emit_bin(BinaryOperator::And, old_word, inv_mask);
                    let new_word = s2.emit_bin(BinaryOperator::InclusiveOr, cleared, placed);
                    s2.push_stmt(Statement::Store {
                        pointer: elem_ptr,
                        value: new_word,
                    });
                }
            });
            let dword_arm = s.lower_nested(|s2| {
                s2.push_stmt(Statement::Store {
                    pointer: elem_ptr,
                    value: val,
                });
            });
            s.push_stmt(Statement::If {
                condition: is_sub,
                accept: sub_arm,
                reject: dword_arm,
            });
        });
        self.push_stmt(Statement::If {
            condition: in_bounds,
            accept,
            reject: naga::Block::new(),
        });
    }

    /// Dynamic-stride 4-component 16-bit formatted store (`R16G16B16A16_UINT`, `stride == 8`):
    /// packs `(v0, v1)` into `dword[0]` and `(v2, v3)` into `dword[1]` when `stride == 8`,
    /// avoiding clobbering adjacent elements at `base_dword + 2/+3`.
    pub(super) fn emit_mubuf_fmt_xyzw_u16_store(
        &mut self,
        buf_global: Handle<GlobalVariable>,
        base_dword: Handle<Expression>,
        stride_e: Handle<Expression>,
        vals: &[Option<Handle<Expression>>; 4],
    ) {
        let eight = self.lit_u32(8);
        let is_s8 = self.emit_bin(BinaryOperator::Equal, stride_e, eight);
        let accept = self.lower_nested(|s| {
            let mask16 = s.lit_u32(0xFFFF);
            let sh16 = s.lit_u32(16);
            let mut pack_pair = |lo_opt: Option<Handle<Expression>>,
                                 hi_opt: Option<Handle<Expression>>| {
                let lo = lo_opt.unwrap_or_else(|| s.lit_u32(0));
                let hi = hi_opt.unwrap_or_else(|| s.lit_u32(0));
                let lo_m = s.emit_bin(BinaryOperator::And, lo, mask16);
                let hi_m = s.emit_bin(BinaryOperator::And, hi, mask16);
                let hi_s = s.emit_bin(BinaryOperator::ShiftLeft, hi_m, sh16);
                s.emit_bin(BinaryOperator::InclusiveOr, lo_m, hi_s)
            };
            let p0 = pack_pair(vals[0], vals[1]);
            let p1 = pack_pair(vals[2], vals[3]);
            s.emit_storage_buf_store_dwords_guarded(buf_global, base_dword, &[Some(p0), Some(p1)]);
        });
        let reject = self.lower_nested(|s| {
            s.emit_storage_buf_store_dwords_guarded(buf_global, base_dword, vals);
        });
        self.push_stmt(Statement::If {
            condition: is_s8,
            accept,
            reject,
        });
    }

    pub(super) fn emit_mubuf_fmt_xyzw_u16_load(
        &mut self,
        vdata: u8,
        base_dword: Handle<Expression>,
        stride_e: Handle<Expression>,
        mut load_word: impl FnMut(&mut Self, Handle<Expression>) -> Handle<Expression>,
    ) {
        let w0 = load_word(self, base_dword);
        let one = self.lit_u32(1);
        let idx1 = self.emit_bin(BinaryOperator::Add, base_dword, one);
        let w1_raw = load_word(self, idx1);
        let nw1 = self.emit_bin(BinaryOperator::GreaterEqual, idx1, base_dword);
        let zero = self.lit_u32(0);
        let w1 = self.emit_select(nw1, w1_raw, zero);
        let eight = self.lit_u32(8);
        let is_s8 = self.emit_bin(BinaryOperator::Equal, stride_e, eight);
        let accept = self.lower_nested(|s| {
            let mask16 = s.lit_u32(0xFFFF);
            let sh16 = s.lit_u32(16);
            let c0 = s.emit_bin(BinaryOperator::And, w0, mask16);
            let c1 = s.emit_bin(BinaryOperator::ShiftRight, w0, sh16);
            let c2 = s.emit_bin(BinaryOperator::And, w1, mask16);
            let c3 = s.emit_bin(BinaryOperator::ShiftRight, w1, sh16);
            s.store_vgpr_offset_u32(vdata, 0, c0);
            s.store_vgpr_offset_u32(vdata, 1, c1);
            s.store_vgpr_offset_u32(vdata, 2, c2);
            s.store_vgpr_offset_u32(vdata, 3, c3);
        });
        let reject = self.lower_nested(|s| {
            let two_l = s.lit_u32(2);
            let idx2 = s.emit_bin(BinaryOperator::Add, base_dword, two_l);
            let w2_raw = load_word(s, idx2);
            let nw2 = s.emit_bin(BinaryOperator::GreaterEqual, idx2, base_dword);
            let z2 = s.lit_u32(0);
            let w2 = s.emit_select(nw2, w2_raw, z2);
            let three_l = s.lit_u32(3);
            let idx3 = s.emit_bin(BinaryOperator::Add, base_dword, three_l);
            let w3_raw = load_word(s, idx3);
            let nw3 = s.emit_bin(BinaryOperator::GreaterEqual, idx3, base_dword);
            let z3 = s.lit_u32(0);
            let w3 = s.emit_select(nw3, w3_raw, z3);
            s.store_vgpr_offset_u32(vdata, 0, w0);
            s.store_vgpr_offset_u32(vdata, 1, w1);
            s.store_vgpr_offset_u32(vdata, 2, w2);
            s.store_vgpr_offset_u32(vdata, 3, w3);
        });
        self.push_stmt(Statement::If {
            condition: is_s8,
            accept,
            reject,
        });
    }

    pub(super) fn upgrade_sbuf_store_targets_atomic(
        &mut self,
        inst_idx: usize,
        two_way_dispatch: Option<(usize, [super::isa_helpers::ResourceKey; 2])>,
        bounded_dispatch: Option<(usize, usize)>,
        sbuf_key: Option<super::isa_helpers::ResourceKey>,
    ) {
        if let Some((_, keys)) = two_way_dispatch {
            for k in keys {
                self.ensure_storage_buf_global_atomic(k);
            }
        } else if bounded_dispatch.is_some() {
            let arm_keys: Vec<_> = match self.inst_storage_buf_dispatches.get(&inst_idx) {
                Some(super::isa_helpers::StorageDispatch::BoundedIndexed { keys, .. }) => keys.clone(),
                _ => Vec::new(),
            };
            for k in arm_keys {
                self.ensure_storage_buf_global_atomic(k);
            }
        } else if let Some(k) = sbuf_key {
            self.ensure_storage_buf_global_atomic(k);
        }
    }
}
