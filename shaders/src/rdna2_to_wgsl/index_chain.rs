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
use crate::rdna2_cfg::ControlFlowGraph;

use super::isa_helpers::{ResourceKey, checked_descriptor_sgpr};
use super::origin_analysis::{initial_user_sgpr_base, initial_user_sgpr_limit};
use super::origin_analysis::inst_written_sgpr_mask;
use super::origin_lattice::{DescriptorAnalysis, decode_inline_u32_src};
use super::types::CbvRefSource;
use super::unresolved_reason::UnresolvedReason;

const TRACKED: usize = 108;
/// Expression nodes kept per SGPR; larger values are dropped (the runtime caps a chain at 48 ops).
const MAX_NODES: u32 = 40;
// Runtime limits (`runtime/gpu/dyn_index_chain.h`).
const MAX_INSNS: usize = 48;
const MAX_STACK: u32 = 8;
const MAX_CBV_READS: usize = 8;
const MAX_CBV_REFS: usize = 4;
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
}

type Val = Rc<Expr>;

fn nodes(v: &Expr) -> u32 {
    match v {
        Expr::Const(_) | Expr::User(_) => 1,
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
    if matches!((op, &*b), (Op::Add | Op::Sub | Op::Shl | Op::Shr | Op::Or, Expr::Const(0))) {
        return Some(a);
    }
    if matches!((op, &*a), (Op::Add | Op::Or, Expr::Const(0))) {
        return Some(b);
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

fn join(into: &mut State, other: &State) -> bool {
    let mut changed = false;
    for (a, b) in into.iter_mut().zip(other.iter()) {
        let same = match (&*a, b) {
            (Some(x), Some(y)) => Rc::ptr_eq(x, y) || x == y,
            (None, _) => true,
            (Some(_), None) => false,
        };
        if !same {
            *a = None;
            changed = true;
        }
    }
    changed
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

/// The constant-buffer V# in `s[v..v+3]`: four words of one descriptor-table entry.
fn vsharp_cbv(state: &State, v: u8) -> Option<CbvRefSource> {
    let w0 = state.get(usize::from(v))?.as_ref()?;
    let Expr::Mem { user, offset, k: 0 } = &**w0 else {
        return None;
    };
    let Expr::Const(off) = **offset else {
        return None;
    };
    for k in 1..4u8 {
        let w = state.get(usize::from(v) + usize::from(k))?.as_ref()?;
        match &**w {
            Expr::Mem { user: u, offset: o, k: wk } if u == user && *wk == k && o == offset => {}
            _ => return None,
        }
    }
    Some(CbvRefSource::Table {
        user_sgpr: *user,
        table_byte_offset: off,
    })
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
            "s_mov_b64" if usize::from(*ssrc0) + 1 < TRACKED => {
                out.push((*sdst, read(state, *ssrc0, None)));
                out.push((sdst.saturating_add(1), read(state, *ssrc0 + 1, None)));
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
            let v = match (a, b, shift_add, sop2_op(&inst.mnemonic)) {
                (Some(a), Some(b), Some(n), _) => bin(Op::Shl, a, konst(n)).and_then(|s| bin(Op::Add, s, b)),
                (Some(a), Some(b), None, Some(op)) => bin(op, a, b),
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
                    let v = total.clone().and_then(|t| {
                        if is_buffer {
                            let cbv = vsharp_cbv(state, base_reg)?;
                            let at = bin(Op::Add, t, konst(4 * u32::from(k)))?;
                            Some(Rc::new(Expr::Cbv(cbv, at)))
                        } else {
                            let base = state.get(usize::from(base_reg))?.as_ref()?;
                            let Expr::User(user) = **base else {
                                return None;
                            };
                            if n >= 4 && matches!(*t, Expr::Const(_)) {
                                tables.insert(user);
                            }
                            Some(Rc::new(Expr::Mem { user, offset: t, k }))
                        }
                    });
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
        set(state, reg, v.filter(|v| nodes(v) <= MAX_NODES));
    }
}

/// Postfix emission into the runtime's `index_chain` JSON ops.
struct Emitter {
    ops: Vec<String>,
    cbvs: Vec<CbvRefSource>,
    cbv_reads: usize,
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
            Expr::Mem { .. } => None, // raw table / heap memory is not a CPU-visible constant
        }
    }
}

fn chain_json(offset: &Expr, sampler: bool) -> Option<String> {
    let mut e = Emitter {
        ops: Vec::new(),
        cbvs: Vec::new(),
        cbv_reads: 0,
    };
    let depth = e.emit(offset)?;
    if depth > MAX_STACK
        || e.ops.len() > MAX_INSNS
        || e.cbvs.len() > MAX_CBV_REFS
        || e.cbv_reads > MAX_CBV_READS
        || e.cbvs.is_empty()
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

/// The descriptor in `s[first..first+n]` at the state before an image instruction: all `n` words of
/// one heap load whose offset is a CPU-evaluable chain. Returns the chain JSON.
/// A base that is also a static descriptor table is not the heap: a chain is relative to the heap start.
fn descriptor_chain(state: &State, first: u8, n: u8, sampler: bool, tables: &BTreeSet<u32>) -> Option<String> {
    let w0 = state.get(usize::from(first))?.as_ref()?;
    let Expr::Mem { user, offset, k: 0 } = &**w0 else {
        return None;
    };
    if matches!(**offset, Expr::Const(_)) || tables.contains(user) {
        return None;
    }
    for k in 1..n {
        match state.get(usize::from(first) + usize::from(k))?.as_deref() {
            Some(Expr::Mem { user: u, offset: o, k: wk }) if u == user && *wk == k && o == offset => {}
            _ => return None,
        }
    }
    chain_json(offset, sampler)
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

/// Runs the dataflow and answers `queries` (state before each instruction).
fn solve(active: &[Rdna2Instruction], stage: ShaderStage, is_mesh: bool, queries: &[Query]) -> Vec<Option<String>> {
    let mut answers = vec![None; queries.len()];
    let cfg = ControlFlowGraph::from_instructions(active);
    let Some(entry) = cfg.entry() else {
        return answers;
    };
    let mut entry_state: State = std::array::from_fn(|_| None);
    let user_end = initial_user_sgpr_limit(is_mesh).min(TRACKED);
    for reg in initial_user_sgpr_base(stage, is_mesh)..user_end {
        entry_state[reg] = Some(Rc::new(Expr::User(reg as u32)));
    }
    let mut block_in: Vec<Option<State>> = vec![None; cfg.blocks.len()];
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
            return answers; // no fixpoint: answer nothing rather than a stale value
        }
        let Some(mut state) = block_in[bid].clone() else {
            continue;
        };
        for i in block.instr_range.clone() {
            step(&mut state, &active[i], &mut tables);
        }
        for succ in block.terminator.successors() {
            match &mut block_in[succ] {
                Some(s) => {
                    if join(s, &state) {
                        worklist.insert(succ);
                    }
                }
                slot @ None => {
                    *slot = Some(state.clone());
                    worklist.insert(succ);
                }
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
        let Some(mut state) = block_in[bid].clone() else {
            continue;
        };
        for i in cfg.blocks[bid].instr_range.clone() {
            for &qi in &qs {
                let q = &queries[qi];
                if q.inst == i {
                    answers[qi] = descriptor_chain(&state, q.first, q.words, q.sampler, &tables);
                }
            }
            step(&mut state, &active[i], &mut BTreeSet::new());
        }
    }
    answers
}

/// Gives every image instruction whose T# / S# the origin analysis left `dynamic_offset_unbounded`
/// an [`ResourceKey::IndexChain`] key when its heap offset is a draw-uniform chain, so the binding
/// is reflected as `{"index_chain": ...}` instead of `{"unresolved": "dynamic_offset_unbounded"}`.
pub(super) fn attach_index_chains(
    active: &[Rdna2Instruction],
    stage: ShaderStage,
    is_mesh: bool,
    analysis: &mut DescriptorAnalysis,
) {
    let unbounded = |r: Option<&UnresolvedReason>| r == Some(&UnresolvedReason::DynamicOffsetUnbounded);
    let mut queries = Vec::new();
    for (inst, i) in active.iter().enumerate() {
        let Rdna2Detail::Mimg { srsrc, ssamp, r128, .. } = &i.detail else {
            continue;
        };
        if unbounded(analysis.inst_tex_unresolved_reasons.get(&inst)) && !analysis.inst_tex_dispatches.contains_key(&inst) {
            let words = if *r128 { 4 } else { 8 };
            if let Some(first) = checked_descriptor_sgpr(*srsrc, 4) {
                queries.push(Query { inst, first, words, sampler: false });
            }
        }
        if unbounded(analysis.inst_samp_unresolved_reasons.get(&inst)) {
            if let Some(first) = checked_descriptor_sgpr(*ssamp, 4) {
                queries.push(Query { inst, first, words: 4, sampler: true });
            }
        }
    }
    if queries.is_empty() {
        return;
    }
    let answers = solve(active, stage, is_mesh, &queries);
    for (q, a) in queries.iter().zip(answers) {
        let Some(json) = a else {
            continue;
        };
        let key = ResourceKey::IndexChain(intern(json));
        if q.sampler {
            analysis.inst_samp_keys.insert(q.inst, key);
            analysis.inst_samp_unresolved_reasons.remove(&q.inst);
        } else {
            analysis.inst_tex_keys.insert(q.inst, key);
            analysis.inst_tex_unresolved_reasons.remove(&q.inst);
        }
    }
}
