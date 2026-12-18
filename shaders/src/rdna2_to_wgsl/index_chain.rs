//! Draw-uniform descriptor index chains for `dynamic_offset_unbounded` textures and samplers
//! (#2419, ROADMAP N4). Runtime half: `runtime/gpu/dyn_index_chain.h` / `dyn_index_join.h`, which
//! evaluates the chain per draw and binds the heap view it names (boot option `dynamic_descriptors`).
//!
//! The origin lattice gives up on a T#/S# loaded from the descriptor heap at an offset computed
//! through more steps than its shapes know (a constant-buffer dword indexed by another
//! constant-buffer dword, scaled, offset, masked). Rather than adding lattice shapes, this pass
//! tracks every SGPR as a small expression over constants, user SGPRs and constant-buffer dwords
//! (a forward dataflow over the CFG; a join keeps a value only when all paths agree), and, for each
//! image instruction the lattice left `dynamic_offset_unbounded`, writes the descriptor load's heap
//! byte offset as the runtime's postfix program. The WGSL is unchanged: the binding keeps its slot
//! and the runtime fills it per draw, or binds today's dummy when the chain cannot be evaluated.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt::Write as _;
use std::rc::Rc;
use std::sync::{Mutex, OnceLock};

use crate::convert::ShaderStage;
use crate::rdna2::{Rdna2Detail, Rdna2Instruction};
use crate::rdna2_cfg::{BranchKind, ControlFlowGraph, Terminator};

use super::isa_helpers::{ResourceKey, checked_descriptor_sgpr};
use super::origin_analysis::{
    BlockGuardFacts, detect_block_guards, initial_user_sgpr_base, initial_user_sgpr_limit,
    inst_written_sgpr_mask,
};
use super::origin_lattice::{DescriptorAnalysis, decode_inline_u32_src};
use super::types::{CbvRefSource, LaneIndexedHeapSource};
use super::unresolved_reason::UnresolvedReason;

const TRACKED: usize = 108;
/// Expression nodes kept per SGPR; larger values are dropped (the runtime caps a chain at 48 ops).
const MAX_NODES: u32 = 40;
// Runtime limits (`runtime/gpu/dyn_index_chain.h`).
const MAX_INSNS: usize = 48;
const MAX_STACK: u32 = 8;
const MAX_CBV_READS: usize = 8;
const MAX_CBV_REFS: usize = 8;
const MAX_BLOCK_VISITS: u8 = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Op {
    Add,
    Sub,
    Mul,
    Shl,
    Shr,
    Ashr,
    And,
    Or,
    Xor,
    Min,
    Max,
    Bfe,
}

impl Op {
    const fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Shl => "shl",
            Self::Shr => "shr",
            Self::Ashr => "ashr",
            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
            Self::Min => "min",
            Self::Max => "max",
            Self::Bfe => "bfe",
        }
    }

    /// Same semantics as the runtime's `apply` (SALU wrap-around, shift amounts `& 31`).
    fn eval(self, a: u32, b: u32) -> u32 {
        match self {
            Self::Add => a.wrapping_add(b),
            Self::Sub => a.wrapping_sub(b),
            Self::Mul => a.wrapping_mul(b),
            Self::Shl => a << (b & 31),
            Self::Shr => a >> (b & 31),
            Self::Ashr => ((a as i32) >> (b & 31)) as u32,
            Self::And => a & b,
            Self::Or => a | b,
            Self::Xor => a ^ b,
            Self::Min => a.min(b),
            Self::Max => a.max(b),
            Self::Bfe => {
                let v = a >> (b & 31);
                let width = (b >> 16) & 0x7f;
                if width >= 32 { v } else { v & ((1u32 << width) - 1) }
            }
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Expr {
    Const(u32),
    /// Initial value of a user-data SGPR (a root argument).
    User(u32),
    Bin(Op, Val, Val),
    /// Dword of a constant buffer at a byte offset (`s_buffer_load_dword*`).
    Cbv(CbvRefSource, Val),
    /// Word `k` of the 32-bit table / heap memory at user SGPR `user` + `offset` (`s_load_dword*`).
    Mem { user: u32, offset: Val, k: u8 },
    /// Dynamic (non-draw-uniform) offset into a descriptor heap (e.g. loop-varying scalar index or
    /// merged multi-branch heap fetch). Never CPU-evaluable (`Emitter::emit` returns `None`), so
    /// `descriptor_chain` returns `ChainOutcome::GpuHeapOnly` and routes cleanly through TexBank.
    DynamicHeapOffset,
}

type Val = Rc<Expr>;

fn nodes(v: &Expr) -> u32 {
    match v {
        Expr::Const(_) | Expr::User(_) | Expr::DynamicHeapOffset => 1,
        Expr::Bin(_, a, b) => 1 + nodes(a) + nodes(b),
        Expr::Cbv(_, o) | Expr::Mem { offset: o, .. } => 1 + nodes(o),
    }
}

fn konst(v: u32) -> Val {
    Rc::new(Expr::Const(v))
}

fn bin(op: Op, a: Val, b: Val) -> Option<Val> {
    if let (Expr::Const(x), Expr::Const(y)) = (&*a, &*b) {
        return Some(konst(op.eval(*x, *y)));
    }
    if matches!((op, &*b), (Op::Add | Op::Sub | Op::Shl | Op::Shr | Op::Ashr | Op::Or | Op::Xor, Expr::Const(0))) {
        return Some(a);
    }
    if matches!((op, &*a), (Op::Add | Op::Or | Op::Xor, Expr::Const(0))) {
        return Some(b);
    }
    if matches!((op, &*b), (Op::Mul, Expr::Const(1))) || matches!((op, &*b), (Op::And, Expr::Const(u32::MAX))) {
        return Some(a);
    }
    if matches!((op, &*a), (Op::Mul, Expr::Const(1))) || matches!((op, &*a), (Op::And, Expr::Const(u32::MAX))) {
        return Some(b);
    }
    if matches!((op, &*b), (Op::Mul | Op::And, Expr::Const(0)))
        || matches!((op, &*a), (Op::Mul | Op::And | Op::Shl | Op::Shr | Op::Ashr, Expr::Const(0)))
    {
        return Some(konst(0));
    }
    if let (Op::Add, Expr::Bin(Op::Add, x, c1), Expr::Const(c2)) = (op, &*a, &*b)
        && let Expr::Const(c1) = **c1
    {
        return bin(Op::Add, x.clone(), konst(c1.wrapping_add(*c2)));
    }
    let v = Rc::new(Expr::Bin(op, a, b));
    (nodes(&v) <= MAX_NODES).then_some(v)
}

type State = [Option<Val>; TRACKED];
/// Per-VGPR uniform constant value known to hold on every currently active lane (`exec` bit = 1).
type VConst = [Option<u32>; 256];
type ChainState = (State, VConst, BlockGuardFacts);

fn join(into: &mut State, other: &State) -> bool {
    let mut changed = false;
    for (a, b) in into.iter_mut().zip(other.iter()) {
        let same = match (&*a, b) {
            (Some(x), Some(y)) => Rc::ptr_eq(x, y) || x == y,
            (None, _) => true,
            (Some(_), None) => false,
        };
        if !same {
            // Preserve shared descriptor-heap provenance across branches/loops when both sides
            // loaded the same word `k` from the same heap `user` with different dynamic offsets.
            let merged_heap = match (&*a, b) {
                (
                    Some(x),
                    Some(y),
                ) => match (&**x, &**y) {
                    (
                        Expr::Mem { user: u1, offset: o1, k: k1 },
                        Expr::Mem { user: u2, offset: o2, k: k2 },
                    ) if u1 == u2
                        && k1 == k2
                        && !matches!((&**o1, &**o2), (Expr::Const(_), Expr::Const(_))) =>
                    {
                        if matches!(**o1, Expr::DynamicHeapOffset) {
                            None // already at fixed point
                        } else {
                            Some(Rc::new(Expr::Mem {
                                user: *u1,
                                offset: Rc::new(Expr::DynamicHeapOffset),
                                k: *k1,
                            }))
                        }
                    }
                    _ => None,
                },
                _ => None,
            };
            if let Some(m) = merged_heap {
                *a = Some(m);
                changed = true;
            } else if matches!(
                (&*a, b),
                (
                    Some(x),
                    Some(y),
                ) if matches!(
                    (&**x, &**y),
                    (
                        Expr::Mem { user: u1, offset: o1, k: k1 },
                        Expr::Mem { user: u2, offset: o2, k: k2 },
                    ) if u1 == u2
                        && k1 == k2
                        && matches!(**o1, Expr::DynamicHeapOffset)
                        && !matches!(**o2, Expr::Const(_))
                )
            ) {
                // Already widened to `DynamicHeapOffset` on `a`: keep fixed point without change.
            } else {
                *a = None;
                changed = true;
            }
        }
    }
    changed
}

fn join_vconst(into: &mut VConst, other: &VConst) -> bool {
    let mut changed = false;
    for (a, b) in into.iter_mut().zip(other.iter()) {
        if a.is_some() && *a != *b {
            *a = None;
            changed = true;
        }
    }
    changed
}

fn join_chain_state(into: &mut ChainState, other: &ChainState) -> bool {
    let s = join(&mut into.0, &other.0);
    let v = join_vconst(&mut into.1, &other.1);
    let f = into.2.join_from(&other.2);
    s || v || f
}

fn sgpr_const_u32(state: &State, facts: &BlockGuardFacts, reg: u8) -> Option<u32> {
    if let Some(Some(v)) = state.get(usize::from(reg))
        && let Expr::Const(c) = **v
    {
        return Some(c);
    }
    facts.get_const(reg)
}

fn read_valu_const_u32(state: &State, vconst: &VConst, src: u16, literal: Option<u32>) -> Option<u32> {
    if usize::from(src) < TRACKED {
        if let Some(v) = state[usize::from(src)].as_deref()
            && let Expr::Const(c) = *v
        {
            return Some(c);
        }
        None
    } else if (256..=511).contains(&src) {
        vconst[usize::from((src - 256) as u8)]
    } else {
        decode_inline_u32_src(src, literal).map(|v| v as u32)
    }
}

fn clear_vgpr_range(vconst: &mut VConst, base: u8, count: u8) {
    for k in 0..count {
        if let Some(reg) = base.checked_add(k) {
            vconst[usize::from(reg)] = None;
        }
    }
}

fn step_vconst(state: &State, vconst: &mut VConst, inst: &Rdna2Instruction) {
    if inst.truncated {
        *vconst = [None; 256];
        return;
    }
    // Any instruction that may widen `exec` (activate previously inactive lanes) invalidates all
    // active-lane VGPR constants; strictly narrowing `exec` preserves them.
    let widens_exec = match &inst.detail {
        Rdna2Detail::Sop1 { op, sdst, .. } => {
            (*sdst == 126 || *sdst == 127)
                || (matches!(*op, 0x24..=0x2B | 0x37 | 0x38 | 0x3C..=0x45)
                    && !matches!(*op, 0x24 | 0x28 | 0x3C | 0x40))
        }
        Rdna2Detail::Sop2 { op, sdst, ssrc0, ssrc1, .. } if *sdst == 126 || *sdst == 127 => {
            !((matches!(*op, 0x0E | 0x0F) && (*ssrc0 == 126 || *ssrc1 == 126))
                || (matches!(*op, 0x14 | 0x15) && *ssrc0 == 126))
        }
        Rdna2Detail::Sopk { sdst, .. } if *sdst == 126 || *sdst == 127 => true,
        Rdna2Detail::Unknown { .. } => true,
        _ => false,
    };
    if widens_exec {
        *vconst = [None; 256];
        return;
    }
    match &inst.detail {
        Rdna2Detail::Vop1 { op: 0x01, vdst, src0, literal } => {
            vconst[usize::from(*vdst)] = read_valu_const_u32(state, vconst, *src0, *literal);
        }
        Rdna2Detail::Vop1 { op: 0x02, .. } => {}
        Rdna2Detail::Vop1 { op: 0x65, vdst, src0, .. } => {
            if (256..=511).contains(src0) {
                vconst.swap(usize::from(*vdst), usize::from((*src0 - 256) as u8));
            } else {
                vconst[usize::from(*vdst)] = None;
            }
        }
        Rdna2Detail::Vop1 { vdst, .. }
        | Rdna2Detail::Vop2 { vdst, .. }
        | Rdna2Detail::Vop3P { vdst, .. }
        | Rdna2Detail::Vintrp { vdst, .. } => {
            vconst[usize::from(*vdst)] = None;
        }
        Rdna2Detail::Vop3 { op, vdst, src0, literal, abs, neg, omod, clamp, .. } => {
            if *op <= 0xFF || matches!(*op, 0x182 | 0x360) {
                // VOPC_e64 / v_readfirstlane_b32_e64 / v_readlane_b32: writes SGPR, not VGPR.
            } else if *op == 0x181 && *abs == 0 && *neg == 0 && *omod == 0 && !*clamp {
                vconst[usize::from(*vdst)] = read_valu_const_u32(state, vconst, *src0, *literal);
            } else if *op == 0x1E5 {
                if (256..=511).contains(src0) {
                    vconst.swap(usize::from(*vdst), usize::from((*src0 - 256) as u8));
                } else {
                    vconst[usize::from(*vdst)] = None;
                }
            } else if matches!(*op, 0x280 | 0x2FF..=0x301) {
                clear_vgpr_range(vconst, *vdst, 2);
            } else {
                vconst[usize::from(*vdst)] = None;
            }
        }
        Rdna2Detail::Mubuf { vdata, .. } | Rdna2Detail::Mtbuf { vdata, .. } => {
            clear_vgpr_range(vconst, *vdata, 4);
        }
        Rdna2Detail::Mimg { vdata, .. } => {
            clear_vgpr_range(vconst, *vdata, 5);
        }
        Rdna2Detail::Flat { vdst, .. } | Rdna2Detail::Ds { vdst, .. } => {
            clear_vgpr_range(vconst, *vdst, 4);
        }
        _ => {}
    }
}

fn read(state: &State, src: u8, literal: Option<u32>) -> Option<Val> {
    if usize::from(src) < TRACKED {
        return state[usize::from(src)].clone();
    }
    if src == 0x7D {
        return Some(konst(0)); // null
    }
    decode_inline_u32_src(u16::from(src), literal).map(|v| konst(v as u32))
}

fn set(state: &mut State, reg: u8, v: Option<Val>) {
    if let Some(slot) = state.get_mut(usize::from(reg)) {
        *slot = v;
    }
}

fn sop2_op(mnemonic: &str) -> Option<Op> {
    Some(match mnemonic {
        "s_add_u32" | "s_add_i32" => Op::Add,
        "s_sub_u32" | "s_sub_i32" => Op::Sub,
        "s_mul_i32" => Op::Mul,
        "s_lshl_b32" => Op::Shl,
        "s_lshr_b32" => Op::Shr,
        "s_ashr_i32" => Op::Ashr,
        "s_and_b32" => Op::And,
        "s_or_b32" => Op::Or,
        "s_xor_b32" => Op::Xor,
        "s_min_u32" => Op::Min,
        "s_max_u32" => Op::Max,
        "s_bfe_u32" => Op::Bfe,
        _ => return None,
    })
}

fn collect_addends<'a>(e: &'a Val, out: &mut Vec<&'a Val>) {
    if let Expr::Bin(Op::Add, a, b) = &**e {
        collect_addends(a, out);
        collect_addends(b, out);
    } else {
        out.push(e);
    }
}

fn sum_except(terms: &[&Val], skip_idx: usize) -> Option<Val> {
    let mut acc: Option<Val> = None;
    for (i, &t) in terms.iter().enumerate() {
        if i == skip_idx {
            continue;
        }
        acc = Some(match acc {
            None => t.clone(),
            Some(prev) => bin(Op::Add, prev, t.clone())?,
        });
    }
    Some(acc.unwrap_or_else(|| konst(0)))
}

fn expr_is_user_hi(e: &Expr, hi_user: u32) -> bool {
    match e {
        Expr::Const(_) => true,
        Expr::User(u) => *u == hi_user,
        Expr::Bin(_, a, b) => expr_is_user_hi(a, hi_user) && expr_is_user_hi(b, hi_user),
        Expr::Cbv(_, _) | Expr::Mem { .. } | Expr::DynamicHeapOffset => false,
    }
}

/// Splits a pointer expression in `s[base_reg]` into `(base_user_sgpr, byte_offset)`.
/// Supports both a direct `User(u)` and pointer-added forms like `s_add_u32`/`s_lshlN_add_u32`.
fn split_ptr_base(state: &State, base_reg: u8, base: &Val) -> Option<(u32, Val)> {
    if let Expr::User(u) = **base {
        return Some((u, konst(0)));
    }
    if !matches!(&**base, Expr::Bin(Op::Add, ..)) {
        return None;
    }
    let mut terms = Vec::new();
    collect_addends(base, &mut terms);
    let mut user_idxs: Vec<(usize, u32)> = Vec::new();
    for (i, t) in terms.iter().enumerate() {
        if let Expr::User(u) = ***t {
            user_idxs.push((i, u));
        }
    }
    if user_idxs.len() == 1 {
        let (idx, u) = user_idxs[0];
        return Some((u, sum_except(&terms, idx)?));
    }
    if user_idxs.len() > 1
        && let Some(hi) = state.get(usize::from(base_reg) + 1).and_then(|s| s.as_deref())
    {
        let matching: Vec<(usize, u32)> = user_idxs
            .into_iter()
            .filter(|&(_, u)| !matches!(hi, Expr::Const(_)) && expr_is_user_hi(hi, u.saturating_add(1)))
            .collect();
        if matching.len() == 1 {
            let (idx, u) = matching[0];
            return Some((u, sum_except(&terms, idx)?));
        }
    }
    None
}

fn split_mem_base(base: &Val, user: u32, table_off: u32) -> Option<Val> {
    if let Expr::Mem { user: u, offset: o, k: 0 } = &**base
        && *u == user
        && matches!(**o, Expr::Const(off) if off == table_off)
    {
        return Some(konst(0));
    }
    if !matches!(&**base, Expr::Bin(Op::Add, ..)) {
        return None;
    }
    let mut terms = Vec::new();
    collect_addends(base, &mut terms);
    let mut mem_idx = None;
    for (i, t) in terms.iter().enumerate() {
        if let Expr::Mem { user: u, offset: o, k: 0 } = &***t
            && *u == user
            && matches!(**o, Expr::Const(off) if off == table_off)
        {
            if mem_idx.is_some() {
                return None;
            }
            mem_idx = Some(i);
        }
    }
    sum_except(&terms, mem_idx?)
}

/// The constant-buffer V# in `s[v..v+3]` and any byte offset added to its base address:
/// supports descriptor-table entries (direct or pointer-offset) and synthesized root CBVs.
fn vsharp_cbv(state: &State, v: u8) -> Option<(CbvRefSource, Val)> {
    let w0 = state.get(usize::from(v))?.as_ref()?;
    let w1 = state.get(usize::from(v) + 1).and_then(|s| s.as_deref());
    let w2 = state.get(usize::from(v) + 2).and_then(|s| s.as_deref());
    let w3 = state.get(usize::from(v) + 3).and_then(|s| s.as_deref());

    // 1. Descriptor-table (or static implicit-heap) V# loaded via `s_load_dwordx4`.
    if let (
        Some(Expr::Mem { user: u2, offset: o2, k: 2 }),
        Some(Expr::Mem { user: u3, offset: o3, k: 3 }),
    ) = (w2, w3)
        && u2 == u3
        && o2 == o3
        && let Expr::Const(off) = **o2
        && let Some(base_off) = split_mem_base(w0, *u2, off)
    {
        let w1_ok = match w1 {
            Some(Expr::Mem { user: u1, offset: o1, k: 1 }) => u1 == u2 && o1 == o2,
            None => !matches!(*base_off, Expr::Const(0)),
            _ => false,
        };
        if w1_ok {
            return Some((
                CbvRefSource::Table {
                    user_sgpr: *u2,
                    table_byte_offset: off,
                },
                base_off,
            ));
        }
    }

    // 2. Synthesized root-descriptor CBV V# (`w0 = User(u) [+ off]`, `w2`/`w3` const).
    if matches!(w2, Some(Expr::Const(_))) || matches!(w3, Some(Expr::Const(_))) {
        let (u, base_off) = split_ptr_base(state, v, w0)?;
        let hi_u = u.saturating_add(1);
        let w1_ok = match w1 {
            Some(e) => expr_is_user_hi(e, hi_u),
            None => !matches!(*base_off, Expr::Const(0)),
        };
        if w1_ok {
            return Some((CbvRefSource::RootDescriptor { user_sgpr: u }, base_off));
        }
    }

    None
}

/// Dereference of a descriptor-table CBV's 64-bit GPU VA via `s_load_dword*` (`!is_buffer`).
fn table_cbv_ptr(state: &State, base_reg: u8, base: &Val, tables: &BTreeSet<u32>) -> Option<(CbvRefSource, Val)> {
    let mut terms = Vec::new();
    collect_addends(base, &mut terms);
    let mut found: Option<(u32, u32)> = None;
    for t in &terms {
        if let Expr::Mem { user, offset, k: 0 } = &***t
            && let Expr::Const(off) = **offset
            && tables.contains(user)
            && off % 32 == 0
        {
            if found.is_some() {
                return None;
            }
            found = Some((*user, off));
        }
    }
    let (user, off) = found?;
    let base_off = split_mem_base(base, user, off)?;
    let w1 = state.get(usize::from(base_reg) + 1).and_then(|s| s.as_deref());
    let w1_ok = match w1 {
        Some(Expr::Mem { user: u1, offset: o1, k: 1 }) => {
            *u1 == user && matches!(**o1, Expr::Const(o) if o == off)
        }
        None => !matches!(*base_off, Expr::Const(0)),
        _ => false,
    };
    w1_ok.then_some((
        CbvRefSource::Table {
            user_sgpr: user,
            table_byte_offset: off,
        },
        base_off,
    ))
}

fn smem_dwords(op: u8) -> Option<(bool, u8)> {
    Some(match op {
        0x00..=0x04 => (false, 1u8 << op),
        0x08..=0x0C => (true, 1u8 << (op - 8)),
        _ => return None,
    })
}

/// `tables`: user SGPRs that are the base of a constant-offset descriptor load (T# / S# / V#).
fn step(state: &mut State, inst: &Rdna2Instruction, tables: &mut BTreeSet<u32>) {
    let written = inst_written_sgpr_mask(inst);
    let mut out: Vec<(u8, Option<Val>)> = Vec::new();
    match &inst.detail {
        Rdna2Detail::Sop1 { sdst, ssrc0, literal, .. } => match inst.mnemonic.as_str() {
            "s_mov_b32" => out.push((*sdst, read(state, *ssrc0, *literal))),
            "s_not_b32" => {
                let v = read(state, *ssrc0, *literal).and_then(|a| bin(Op::Xor, a, konst(u32::MAX)));
                out.push((*sdst, v));
            }
            "s_mov_b64" if usize::from(*ssrc0) + 1 < TRACKED => {
                out.push((*sdst, read(state, *ssrc0, None)));
                out.push((sdst.saturating_add(1), read(state, *ssrc0 + 1, None)));
            }
            "s_mov_b64" if matches!(*ssrc0, 128 | 193) => {
                let c = if *ssrc0 == 128 { 0 } else { u32::MAX };
                out.push((*sdst, Some(konst(c))));
                out.push((sdst.saturating_add(1), Some(konst(c))));
            }
            _ => {}
        },
        Rdna2Detail::Sop2 { sdst, ssrc0, ssrc1, literal, .. } => {
            let a = read(state, *ssrc0, *literal);
            let b = read(state, *ssrc1, *literal);
            let shift_add = match inst.mnemonic.as_str() {
                "s_lshl1_add_u32" => Some(1),
                "s_lshl2_add_u32" => Some(2),
                "s_lshl3_add_u32" => Some(3),
                "s_lshl4_add_u32" => Some(4),
                _ => None,
            };
            let v = match (inst.mnemonic.as_str(), a, b, shift_add) {
                (_, Some(a), Some(b), Some(n)) => bin(Op::Shl, a, konst(n)).and_then(|s| bin(Op::Add, s, b)),
                ("s_lshl_b64", Some(a), Some(b), None) => match *b {
                    Expr::Const(c) if (c & 63) < 32 => bin(Op::Shl, a, konst(c & 31)),
                    Expr::Const(_) => Some(konst(0)),
                    _ => None,
                },
                ("s_and_b64", Some(a), Some(b), None) => bin(Op::And, a, b),
                ("s_or_b64", Some(a), Some(b), None) => bin(Op::Or, a, b),
                ("s_xor_b64", Some(a), Some(b), None) => bin(Op::Xor, a, b),
                ("s_andn2_b32", Some(a), Some(b), None) => {
                    bin(Op::Xor, b, konst(u32::MAX)).and_then(|nb| bin(Op::And, a, nb))
                }
                ("s_cselect_b32", Some(a), Some(b), None) if Rc::ptr_eq(&a, &b) || a == b => {
                    Some(a)
                }
                ("s_bfm_b32", Some(a), Some(b), None) => match (&*a, &*b) {
                    (Expr::Const(w), Expr::Const(o)) => {
                        let width = *w & 31;
                        let mask = if width == 0 { 0 } else { ((1u32 << width) - 1) << (*o & 31) };
                        Some(konst(mask))
                    }
                    _ => None,
                },
                ("s_pack_ll_b32_b16", Some(a), Some(b), None) => bin(Op::And, a, konst(0xFFFF))
                    .and_then(|lo| bin(Op::Shl, b, konst(16)).and_then(|hi| bin(Op::Or, lo, hi))),
                ("s_pack_lh_b32_b16", Some(a), Some(b), None) => bin(Op::And, a, konst(0xFFFF))
                    .and_then(|lo| bin(Op::And, b, konst(0xFFFF_0000)).and_then(|hi| bin(Op::Or, lo, hi))),
                ("s_pack_hh_b32_b16", Some(a), Some(b), None) => bin(Op::Shr, a, konst(16))
                    .and_then(|lo| bin(Op::And, b, konst(0xFFFF_0000)).and_then(|hi| bin(Op::Or, lo, hi))),
                (m, Some(a), Some(b), None) => sop2_op(m).and_then(|op| bin(op, a, b)),
                _ => None,
            };
            out.push((*sdst, v));
        }
        Rdna2Detail::Sopk { sdst, simm16, .. } => {
            let imm = konst(i32::from(*simm16 as i16) as u32);
            let cur = state.get(usize::from(*sdst)).cloned().flatten();
            let v = match inst.mnemonic.as_str() {
                "s_movk_i32" => Some(imm),
                "s_addk_i32" => cur.and_then(|c| bin(Op::Add, c, imm)),
                "s_mulk_i32" => cur.and_then(|c| bin(Op::Mul, c, imm)),
                _ => None,
            };
            out.push((*sdst, v));
        }
        Rdna2Detail::Smem { op, sdata, sbase, soffset, offset, .. } => {
            if let Some((is_buffer, n)) = smem_dwords(*op) {
                let base_reg = sbase.saturating_mul(2); // SMEM `sbase` counts SGPR pairs
                let soff = read(state, *soffset, None);
                let total = soff.and_then(|s| bin(Op::Add, s, konst(*offset as u32)));
                for k in 0..n {
                    let v = if let Some(t) = total.clone() {
                        if is_buffer {
                            vsharp_cbv(state, base_reg).and_then(|(cbv, base_off)| {
                                let at = bin(Op::Add, base_off, t)
                                    .and_then(|x| bin(Op::Add, x, konst(4 * u32::from(k))))?;
                                Some(Rc::new(Expr::Cbv(cbv, at)))
                            })
                        } else {
                            state.get(usize::from(base_reg)).and_then(|b| b.as_ref()).and_then(|base| {
                                if let Some((user, ptr_off)) = split_ptr_base(state, base_reg, base) {
                                    let total_off = bin(Op::Add, ptr_off, t)?;
                                    if n >= 4 && matches!(*total_off, Expr::Const(_)) {
                                        tables.insert(user);
                                    }
                                    Some(Rc::new(Expr::Mem { user, offset: total_off, k }))
                                } else {
                                    let (cbv, base_off) = table_cbv_ptr(state, base_reg, base, tables)?;
                                    let at = bin(Op::Add, base_off, t)
                                        .and_then(|x| bin(Op::Add, x, konst(4 * u32::from(k))))?;
                                    Some(Rc::new(Expr::Cbv(cbv, at)))
                                }
                            })
                        }
                    } else if !is_buffer
                        && matches!(n, 4 | 8)
                        && (*soffset <= 105 || *soffset == 124)
                    {
                        // Loop-varying or opaque dynamic `soffset` on a descriptor heap base:
                        // track heap provenance so `descriptor_chain` emits `GpuHeapOnly` -> TexBank.
                        state.get(usize::from(base_reg)).and_then(|b| b.as_ref()).and_then(|base| {
                            let (user, ptr_off) = split_ptr_base(state, base_reg, base)?;
                            matches!(*ptr_off, Expr::Const(0)).then(|| {
                                Rc::new(Expr::Mem {
                                    user,
                                    offset: Rc::new(Expr::DynamicHeapOffset),
                                    k,
                                })
                            })
                        })
                    } else {
                        None
                    };
                    out.push((sdata.saturating_add(k), v));
                }
            }
        }
        _ => {}
    }
    for reg in 0..TRACKED as u8 {
        if written & (1u128 << reg) != 0 {
            set(state, reg, None);
        }
    }
    for (reg, v) in out {
        let kept = v.and_then(|val| {
            if nodes(&val) <= MAX_NODES {
                Some(val)
            } else if let Expr::Mem { user, offset, k } = &*val
                && !matches!(**offset, Expr::Const(_))
            {
                Some(Rc::new(Expr::Mem {
                    user: *user,
                    offset: Rc::new(Expr::DynamicHeapOffset),
                    k: *k,
                }))
            } else {
                None
            }
        });
        set(state, reg, kept);
    }
}

/// Postfix emission into the runtime's `index_chain` JSON ops.
struct Emitter {
    ops: Vec<String>,
    cbvs: Vec<CbvRefSource>,
    cbv_reads: usize,
    has_sgpr: bool,
}

impl Emitter {
    /// Emits `v`; returns the stack depth it needs.
    fn emit(&mut self, v: &Expr) -> Option<u32> {
        match v {
            Expr::Const(c) => {
                self.ops.push(format!("[\"const\", {c}]"));
                Some(1)
            }
            Expr::User(u) => {
                self.has_sgpr = true;
                self.ops.push(format!("[\"sgpr\", {u}]"));
                Some(1)
            }
            Expr::Bin(op, a, b) => {
                let da = self.emit(a)?;
                let db = self.emit(b)?;
                self.ops.push(format!("\"{}\"", op.name()));
                Some(da.max(db + 1))
            }
            Expr::Cbv(cbv, at) => {
                let d = self.emit(at)?;
                let r = match self.cbvs.iter().position(|c| c == cbv) {
                    Some(r) => r,
                    None => {
                        self.cbvs.push(*cbv);
                        self.cbvs.len() - 1
                    }
                };
                self.cbv_reads += 1;
                self.ops.push(format!("[\"cbv\", {r}]"));
                Some(d)
            }
            Expr::Mem { .. } | Expr::DynamicHeapOffset => None, // raw table / heap memory is not a CPU-visible constant
        }
    }
}

fn chain_json(offset: &Expr, sampler: bool) -> Option<String> {
    let mut e = Emitter {
        ops: Vec::new(),
        cbvs: Vec::new(),
        cbv_reads: 0,
        has_sgpr: false,
    };
    let depth = e.emit(offset)?;
    if depth > MAX_STACK
        || e.ops.len() > MAX_INSNS
        || e.cbvs.len() > MAX_CBV_REFS
        || e.cbv_reads > MAX_CBV_READS
        || (e.cbvs.is_empty() && !e.has_sgpr)
    {
        return None;
    }
    let heap = if sampler { "sampler" } else { "resource" };
    let mut s = format!("{{\"index_chain\": {{\"version\": 1, \"heap\": \"{heap}\", \"cbvs\": [");
    for (i, c) in e.cbvs.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        super::types::write_cbv_ref_json(&mut s, *c);
    }
    let _ = write!(s, "], \"ops\": [{}]}}}}", e.ops.join(", "));
    Some(s)
}

/// Outcome of `descriptor_chain`: either a CPU-evaluable `index_chain` JSON, a heap load whose
/// dynamic offset failed CPU-chain emission (e.g. raw `Mem`/GPU buffer, >8 CBVs, >48 ops) that can
/// still be evaluated on the GPU via TexBank, or not a dynamic heap load.
enum ChainOutcome {
    Chain(String),
    GpuHeapOnly,
    None,
}

/// The descriptor in `s[first..first+n]` at the state before an image instruction: all `n` words of
/// one heap load whose offset is a CPU-evaluable chain (or a GPU-only dynamic heap offset).
/// A base that is also a static descriptor table is not the heap: a chain is relative to the heap start.
fn descriptor_chain(state: &State, first: u8, n: u8, sampler: bool, tables: &BTreeSet<u32>) -> ChainOutcome {
    let Some(w0) = state.get(usize::from(first)).and_then(Option::as_ref) else {
        return ChainOutcome::None;
    };
    let Expr::Mem { user, offset, k: 0 } = &**w0 else {
        return ChainOutcome::None;
    };
    if matches!(**offset, Expr::Const(_)) || tables.contains(user) {
        return ChainOutcome::None;
    }
    for k in 1..n {
        match state.get(usize::from(first) + usize::from(k)).and_then(|s| s.as_deref()) {
            Some(Expr::Mem { user: u, offset: o, k: wk }) if u == user && *wk == k && o == offset => {}
            _ => return ChainOutcome::None,
        }
    }
    match chain_json(offset, sampler) {
        Some(json) => ChainOutcome::Chain(json),
        None => ChainOutcome::GpuHeapOnly,
    }
}

/// Interns chain JSON so a [`ResourceKey`] / binding source can carry it as `&'static str`.
fn intern(s: String) -> &'static str {
    static POOL: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    let mut pool = POOL.get_or_init(|| Mutex::new(HashSet::new())).lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&p) = pool.get(s.as_str()) {
        return p;
    }
    let p: &'static str = Box::leak(s.into_boxed_str());
    pool.insert(p);
    p
}

struct Query {
    inst: usize,
    first: u8,
    words: u8,
    sampler: bool,
}

fn step_chain_block(
    cs: &mut ChainState,
    active: &[Rdna2Instruction],
    range: std::ops::Range<usize>,
    tables: &mut BTreeSet<u32>,
) {
    for i in range {
        let inst = &active[i];
        step_vconst(&cs.0, &mut cs.1, inst);
        step(&mut cs.0, inst, tables);
        cs.2.step_inst(inst);
    }
}

/// Runs the CFG dataflow fixpoint and returns `(cfg, block_in, tables)` on convergence.
fn run_dataflow(
    active: &[Rdna2Instruction],
    stage: ShaderStage,
    is_mesh: bool,
) -> Option<(ControlFlowGraph, Vec<Option<ChainState>>, BTreeSet<u32>)> {
    let cfg = ControlFlowGraph::from_instructions(active);
    let entry = cfg.entry()?;
    let mut pred_counts = vec![0usize; cfg.blocks.len()];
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
    let (block_guards, guard_slot_count) = detect_block_guards(&cfg, active, &pred_counts);

    let mut entry_regs: State = std::array::from_fn(|_| None);
    let user_end = initial_user_sgpr_limit(is_mesh).min(TRACKED);
    for reg in initial_user_sgpr_base(stage, is_mesh)..user_end {
        entry_regs[reg] = Some(Rc::new(Expr::User(reg as u32)));
    }
    let entry_state: ChainState = (entry_regs, [None; 256], BlockGuardFacts::default());
    let mut block_in: Vec<Option<ChainState>> = vec![None; cfg.blocks.len()];
    let mut guard_ft_pruned = vec![false; guard_slot_count];
    let mut guard_ft_in: Vec<Option<ChainState>> = vec![None; guard_slot_count];
    let mut guard_taken_pruned = vec![false; guard_slot_count];
    let mut guard_taken_in: Vec<Option<ChainState>> = vec![None; guard_slot_count];
    let mut visits = vec![0u8; cfg.blocks.len()];
    block_in[entry] = Some(entry_state);
    let mut worklist: BTreeSet<usize> = BTreeSet::from([entry]);
    let mut tables = BTreeSet::new();
    while let Some(bid) = worklist.pop_first() {
        let block = &cfg.blocks[bid];
        if block.synthetic_exit {
            continue;
        }
        visits[bid] += 1;
        if visits[bid] > MAX_BLOCK_VISITS {
            return None; // no fixpoint: answer nothing rather than a stale value
        }
        let Some(mut state) = block_in[bid].clone() else {
            continue;
        };
        step_chain_block(&mut state, active, block.instr_range.clone(), &mut tables);

        let cur_guard = block_guards.get(bid).copied().flatten();
        let cur_ft_pruned = cur_guard.is_some_and(|g| guard_ft_pruned[g.slot]);
        let cur_taken_pruned = cur_guard.is_some_and(|g| guard_taken_pruned[g.slot]);
        let guard_ft_out = if let Some(g) = cur_guard
            && cur_ft_pruned
            && let Some(mut ft) = guard_ft_in[g.slot].clone()
        {
            step_chain_block(&mut ft, active, block.instr_range.clone(), &mut tables);
            Some(ft)
        } else {
            None
        };
        let guard_taken_out = if let Some(g) = cur_guard
            && cur_taken_pruned
            && let Some(mut tk) = guard_taken_in[g.slot].clone()
        {
            step_chain_block(&mut tk, active, block.instr_range.clone(), &mut tables);
            Some(tk)
        } else {
            None
        };

        for succ in block.terminator.successors() {
            let base_out = if cur_ft_pruned && cur_guard.is_some_and(|g| g.fallthrough == succ) {
                let Some(ref ft) = guard_ft_out else {
                    continue;
                };
                ft
            } else if cur_taken_pruned && cur_guard.is_some_and(|g| g.target == succ) {
                let Some(ref tk) = guard_taken_out else {
                    continue;
                };
                tk
            } else {
                &state
            };
            let mut edge_facts = base_out.2;
            if let Terminator::CondBranch {
                kind: kind @ (BranchKind::Scc0 | BranchKind::Scc1),
                target,
                ..
            } = block.terminator
            {
                edge_facts.apply_scc_branch_edge(kind, succ == target);
            }
            let edge_out: ChainState = (base_out.0.clone(), base_out.1, edge_facts);

            let succ_guard = block_guards.get(succ).copied().flatten();
            let branch_taken = succ_guard.and_then(|g| {
                g.eval_branch_taken_with(
                    |reg| sgpr_const_u32(&edge_out.0, &edge_out.2, reg),
                    |vgpr| edge_out.1[usize::from(vgpr)],
                )
            });
            let mut guard_newly_pruned = false;
            if let Some(sg) = succ_guard {
                if branch_taken == Some(true) && !guard_ft_pruned[sg.slot] {
                    guard_ft_pruned[sg.slot] = true;
                    if let Some(prev) = block_in.get(succ).and_then(Option::as_ref) {
                        guard_ft_in[sg.slot] = Some(prev.clone());
                    }
                    guard_newly_pruned = true;
                }
                if branch_taken == Some(false) && !guard_taken_pruned[sg.slot] {
                    guard_taken_pruned[sg.slot] = true;
                    if let Some(prev) = block_in.get(succ).and_then(Option::as_ref) {
                        guard_taken_in[sg.slot] = Some(prev.clone());
                    }
                    guard_newly_pruned = true;
                }
            }

            let mut succ_changed = match &mut block_in[succ] {
                Some(s) => join_chain_state(s, &edge_out),
                slot @ None => {
                    *slot = Some(edge_out.clone());
                    true
                }
            };
            if guard_newly_pruned {
                succ_changed = true;
            }
            if let Some(sg) = succ_guard {
                if guard_ft_pruned[sg.slot] && branch_taken != Some(true) {
                    let c = match &mut guard_ft_in[sg.slot] {
                        Some(s) => join_chain_state(s, &edge_out),
                        slot @ None => {
                            *slot = Some(edge_out.clone());
                            true
                        }
                    };
                    succ_changed |= c;
                }
                if guard_taken_pruned[sg.slot] && branch_taken != Some(false) {
                    let c = match &mut guard_taken_in[sg.slot] {
                        Some(s) => join_chain_state(s, &edge_out),
                        slot @ None => {
                            *slot = Some(edge_out.clone());
                            true
                        }
                    };
                    succ_changed |= c;
                }
            }
            if succ_changed {
                worklist.insert(succ);
            }
        }
    }
    // Recompute static descriptor tables from the converged CFG states so loop-varying
    // heap offsets that were transiently constant on iteration 1 do not poison `tables`.
    let mut final_tables = BTreeSet::new();
    for (bid, block) in cfg.blocks.iter().enumerate() {
        if block.synthetic_exit {
            continue;
        }
        let Some(mut state) = block_in[bid].clone() else {
            continue;
        };
        step_chain_block(&mut state, active, block.instr_range.clone(), &mut final_tables);
    }
    Some((cfg, block_in, final_tables))
}

/// Runs the dataflow and answers `queries` (state before each instruction), returning each query's
/// outcome together with the CFG-reaching `s_load_dwordx8`/`x4` descriptor fetches for `(first, sampler)`.
fn solve(
    active: &[Rdna2Instruction],
    stage: ShaderStage,
    is_mesh: bool,
    queries: &[Query],
) -> Vec<(ChainOutcome, Vec<(usize, bool)>)> {
    let mut answers: Vec<(ChainOutcome, Vec<(usize, bool)>)> =
        (0..queries.len()).map(|_| (ChainOutcome::None, Vec::new())).collect();
    let Some((cfg, block_in, tables)) = run_dataflow(active, stage, is_mesh) else {
        return answers;
    };
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); cfg.blocks.len()];
    for (bid, block) in cfg.blocks.iter().enumerate() {
        if block.synthetic_exit {
            continue;
        }
        for succ in block.terminator.successors() {
            if let Some(p) = preds.get_mut(succ) {
                p.push(bid);
            }
        }
    }
    let mut by_block: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (qi, q) in queries.iter().enumerate() {
        if let Some(b) = cfg.block_of_instruction(q.inst) {
            by_block.entry(b).or_default().push(qi);
        }
    }
    for (bid, qs) in by_block {
        let Some((mut state, _, _)) = block_in[bid].clone() else {
            continue;
        };
        let mut replay_tables = tables.clone();
        for i in cfg.blocks[bid].instr_range.clone() {
            for &qi in &qs {
                let q = &queries[qi];
                if q.inst == i {
                    let out = descriptor_chain(&state, q.first, q.words, q.sampler, &tables);
                    let fetches = if !matches!(out, ChainOutcome::None) {
                        find_reaching_heap_fetches(&cfg, &preds, active, bid, q.inst, q.first, q.sampler)
                    } else {
                        Vec::new()
                    };
                    answers[qi] = (out, fetches);
                }
            }
            step(&mut state, &active[i], &mut replay_tables);
        }
    }
    answers
}

/// Finds all CFG-reaching `s_load_dwordx8`/`x4` fetches defining `s[first..]` before `inst`,
/// returning `(fetch_inst_idx, uses_dynamic_soffset)` pairs.
fn find_reaching_heap_fetches(
    cfg: &ControlFlowGraph,
    preds: &[Vec<usize>],
    active: &[Rdna2Instruction],
    start_bid: usize,
    inst: usize,
    first: u8,
    sampler: bool,
) -> Vec<(usize, bool)> {
    let want_op = if sampler { 0x02u8 } else { 0x03u8 };
    let rsrc_grp = first / 4;
    let scan_range = |start: usize, end: usize| -> Option<(usize, bool)> {
        for p in (start..end).rev() {
            if let Rdna2Detail::Smem { op, sdata, soffset, .. } = active[p].detail
                && op == want_op
                && sdata / 4 == rsrc_grp
            {
                return Some((p, soffset <= 105 || soffset == 124));
            }
        }
        None
    };
    let start_lo = cfg.blocks[start_bid].instr_range.start;
    if let Some(hit) = scan_range(start_lo, inst) {
        return vec![hit];
    }
    let mut out = Vec::new();
    let mut visited = BTreeSet::new();
    let mut work: Vec<usize> = preds[start_bid].clone();
    while let Some(bid) = work.pop() {
        if !visited.insert(bid) {
            continue;
        }
        let r = &cfg.blocks[bid].instr_range;
        if let Some(hit) = scan_range(r.start, r.end) {
            out.push(hit);
        } else {
            for &pr in &preds[bid] {
                if !visited.contains(&pr) {
                    work.push(pr);
                }
            }
        }
    }
    out
}

/// Gives every image instruction whose T# / S# the origin analysis left `dynamic_offset_unbounded`
/// an [`ResourceKey::IndexChain`] key when its heap offset is a draw-uniform chain, or routes
/// non-CPU-evaluable heap offsets (GPU-written / raw-memory / >8-CBV) through GPU-side TexBank.
pub(super) fn attach_index_chains(
    active: &[Rdna2Instruction],
    stage: ShaderStage,
    is_mesh: bool,
    analysis: &mut DescriptorAnalysis,
) {
    let eligible = |r: Option<&UnresolvedReason>| {
        matches!(
            r,
            Some(
                UnresolvedReason::DynamicOffsetUnbounded
                    | UnresolvedReason::LoadedFromUnknownPtr
                    | UnresolvedReason::UnknownOrigin
            )
        )
    };
    let mut queries = Vec::new();
    for (inst, i) in active.iter().enumerate() {
        let Rdna2Detail::Mimg { srsrc, ssamp, r128, .. } = &i.detail else {
            continue;
        };
        if eligible(analysis.inst_tex_unresolved_reasons.get(&inst))
            && !analysis.inst_tex_keys.contains_key(&inst)
            && !analysis.inst_tex_dispatches.contains_key(&inst)
        {
            let words = if *r128 { 4 } else { 8 };
            if let Some(first) = checked_descriptor_sgpr(*srsrc, 4) {
                queries.push(Query { inst, first, words, sampler: false });
            }
        }
        if eligible(analysis.inst_samp_unresolved_reasons.get(&inst))
            && !analysis.inst_samp_keys.contains_key(&inst)
            && !analysis.inst_samp_dispatches.contains_key(&inst)
        {
            if let Some(first) = checked_descriptor_sgpr(*ssamp, 4) {
                queries.push(Query { inst, first, words: 4, sampler: true });
            }
        }
    }
    if queries.is_empty() {
        return;
    }
    let answers = solve(active, stage, is_mesh, &queries);
    for (q, (a, fetches)) in queries.iter().zip(answers) {
        let all_dyn = !fetches.is_empty() && fetches.iter().all(|&(_, is_dyn)| is_dyn);
        let key = match a {
            ChainOutcome::Chain(json) => {
                if all_dyn {
                    for &(fi, _) in &fetches {
                        analysis.vsharp_fetch_insts.insert(fi);
                    }
                }
                ResourceKey::IndexChain(intern(json))
            }
            ChainOutcome::GpuHeapOnly if all_dyn => {
                for &(fi, _) in &fetches {
                    analysis.vsharp_fetch_insts.insert(fi);
                }
                if q.sampler {
                    ResourceKey::LaneIndexedSamplerHeap(LaneIndexedHeapSource {
                        max_count: 64,
                        shift: 4,
                        stride: 16,
                        window_base: None,
                    })
                } else {
                    ResourceKey::LaneIndexedResourceHeap(LaneIndexedHeapSource {
                        max_count: 64,
                        shift: 5,
                        stride: 32,
                        window_base: None,
                    })
                }
            }
            ChainOutcome::GpuHeapOnly | ChainOutcome::None => continue,
        };
        if q.sampler {
            analysis.inst_samp_keys.insert(q.inst, key);
            analysis.inst_samp_unresolved_reasons.remove(&q.inst);
        } else {
            analysis.inst_tex_keys.insert(q.inst, key);
            analysis.inst_tex_unresolved_reasons.remove(&q.inst);
        }
    }
}

/// Query passed by `lane_tex_expand` to materialize `N` [`ResourceKey::IndexChain`] keys for a
/// bounded per-lane texture table lookup.
pub(super) enum LaneChainQuery {
    /// Indexed CBV `buffer_load_dword*` at `load_inst` feeding `s_load_dwordx8` at `smem_inst`.
    CbvTable {
        smem_inst: usize,
        heap_sbase: u8,
        smem_off: u32,
        heap_shift: u32,
        load_inst: usize,
        cbv_srsrc: u8,
        base_sgpr: Option<u8>,
        const_base_off: u32,
        stride_shift: u8,
        count: u32,
    },
    /// Explicit `v_cndmask_b32` ladder over `arms = [(def_inst, sgpr)]` feeding `s_load_dwordx8`.
    SgprArms {
        smem_inst: usize,
        heap_sbase: u8,
        smem_off: u32,
        heap_shift: u32,
        arms: Vec<(usize, u8)>,
    },
}

/// Evaluates each [`LaneChainQuery`] against the converged `index_chain` dataflow state and
/// returns the expanded `ResourceKey::IndexChain` list for every query whose heap base and all
/// arm expressions are draw-uniform CPU-evaluable chains.
pub(super) fn solve_lane_tex_chains(
    active: &[Rdna2Instruction],
    stage: ShaderStage,
    is_mesh: bool,
    queries: &[LaneChainQuery],
) -> Vec<Option<Vec<ResourceKey>>> {
    let mut answers = vec![None; queries.len()];
    if queries.is_empty() {
        return answers;
    }
    let Some((cfg, block_in, tables)) = run_dataflow(active, stage, is_mesh) else {
        return answers;
    };
    // Collect all instruction indices whose pre-instruction `State` is needed.
    let mut needed_insts: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    let mut need = |inst: usize| {
        if let Some(b) = cfg.block_of_instruction(inst) {
            needed_insts.entry(b).or_default().insert(inst);
        }
    };
    for q in queries {
        match q {
            LaneChainQuery::CbvTable { smem_inst, load_inst, .. } => {
                need(*smem_inst);
                need(*load_inst);
            }
            LaneChainQuery::SgprArms { smem_inst, arms, .. } => {
                need(*smem_inst);
                for &(def_inst, _) in arms {
                    need(def_inst);
                }
            }
        }
    }
    let mut snapshots: BTreeMap<usize, State> = BTreeMap::new();
    for (bid, insts) in needed_insts {
        let Some((mut state, _, _)) = block_in[bid].clone() else {
            continue;
        };
        let mut replay_tables = tables.clone();
        for i in cfg.blocks[bid].instr_range.clone() {
            if insts.contains(&i) {
                snapshots.insert(i, state.clone());
            }
            step(&mut state, &active[i], &mut replay_tables);
        }
    }

    let resolve_heap_ptr = |smem_inst: usize, heap_sbase: u8| -> Option<Val> {
        let state = snapshots.get(&smem_inst)?;
        let base_reg = heap_sbase.checked_mul(2)?;
        let base = state.get(usize::from(base_reg))?.as_ref()?;
        let (user, ptr_off) = split_ptr_base(state, base_reg, base)?;
        (!tables.contains(&user)).then_some(ptr_off)
    };
    let finish_key = |ptr_off: &Val, idx_val: Val, heap_shift: u32, smem_off: u32| -> Option<ResourceKey> {
        let shifted = if heap_shift == 0 {
            idx_val
        } else {
            bin(Op::Shl, idx_val, konst(heap_shift))?
        };
        let with_off = bin(Op::Add, shifted, konst(smem_off))?;
        let total_off = bin(Op::Add, ptr_off.clone(), with_off)?;
        let json = chain_json(&total_off, false)?;
        Some(ResourceKey::IndexChain(intern(json)))
    };

    for (qi, q) in queries.iter().enumerate() {
        answers[qi] = match q {
            LaneChainQuery::CbvTable {
                smem_inst,
                heap_sbase,
                smem_off,
                heap_shift,
                load_inst,
                cbv_srsrc,
                base_sgpr,
                const_base_off,
                stride_shift,
                count,
            } => (|| -> Option<Vec<ResourceKey>> {
                let ptr_off = resolve_heap_ptr(*smem_inst, *heap_sbase)?;
                let load_state = snapshots.get(load_inst)?;
                let vsharp_reg = cbv_srsrc.checked_mul(4)?;
                let (cbv, cbv_base_off) = vsharp_cbv(load_state, vsharp_reg)?;
                let sgpr_expr = match base_sgpr {
                    Some(s) => load_state.get(usize::from(*s))?.as_ref()?.clone(),
                    None => konst(0),
                };
                let prefix = bin(Op::Add, cbv_base_off, sgpr_expr)?;
                let mut keys = Vec::with_capacity(*count as usize);
                for k in 0..*count {
                    let elem_off = const_base_off.wrapping_add(k << u32::from(*stride_shift));
                    let at = bin(Op::Add, prefix.clone(), konst(elem_off))?;
                    let idx_val = Rc::new(Expr::Cbv(cbv, at));
                    keys.push(finish_key(&ptr_off, idx_val, *heap_shift, *smem_off)?);
                }
                Some(keys)
            })(),
            LaneChainQuery::SgprArms {
                smem_inst,
                heap_sbase,
                smem_off,
                heap_shift,
                arms,
            } => (|| -> Option<Vec<ResourceKey>> {
                let ptr_off = resolve_heap_ptr(*smem_inst, *heap_sbase)?;
                let mut keys = Vec::with_capacity(arms.len());
                for &(def_inst, sgpr) in arms {
                    let st = snapshots.get(&def_inst)?;
                    let idx_val = st.get(usize::from(sgpr))?.as_ref()?.clone();
                    keys.push(finish_key(&ptr_off, idx_val, *heap_shift, *smem_off)?);
                }
                Some(keys)
            })(),
        };
    }
    answers
}
