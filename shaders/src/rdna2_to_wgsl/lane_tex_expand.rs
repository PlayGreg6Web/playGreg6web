//! Bounded `lane_indexed_resource_heap` -> WebGPU 1.0 `StorageDispatch::BoundedIndexed` lowering.
//!
//! Many G-buffer / terrain / material-splat shaders index a small per-draw CBV table of texture
//! heap descriptors (`N in 2..=16`, e.g. 8 splat layers) using a per-lane VGPR index and load
//! the descriptor through a `v_readfirstlane_b32` waterfall loop:
//! 1. **Indexed CBV `buffer_load_dword*` pattern:** a bounded layer VGPR (`v_min_u32` / `v_and_b32`
//!    or contiguous `v_cmp_eq_u32 _, 1..=N-1, v` ladder) is shifted (`<< stride_shift`), optionally
//!    sub-offset (`| sub_off`) and offset by a draw-uniform SGPR + constant, and passed as `vaddr`
//!    to `buffer_load_dword[x2/x3/x4] ... offen` from a known CBV V#.
//! 2. **`v_cndmask_b32` ladder pattern:** a `2..=16`-arm chain of `v_cndmask_b32` instructions
//!    selects between draw-uniform SGPRs (each carrying a CPU-evaluable `index_chain` expression).
//!
//! When all `N` expanded texture descriptors resolve to standard draw-uniform
//! `ResourceKey::IndexChain` bindings and total stage sampled textures stay within
//! [`MAX_EXPANDED_SAMPLED_TEXTURES`], this pass lowers the `MIMG` site into
//! `StorageDispatch::BoundedIndexed` (emitting `N` standard `@binding` textures and a portable
//! WebGPU 1.0 `switch (slot)` with pre-branch `dpdx`/`dpdy` gradients).

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use naga::{BinaryOperator, Handle, Expression};

use crate::convert::ShaderStage;
use crate::rdna2::{Rdna2Detail, Rdna2Instruction};
use crate::rdna2_cfg::ControlFlowGraph;

use super::index_chain::{LaneChainQuery, solve_lane_tex_chains};
use super::ir_state::IrEmitter;
use super::isa_helpers::{
    ChoiceWrite, ResourceKey, StorageDispatch, checked_descriptor_sgpr, mimg_addr_layout,
    mtbuf_load_components, mubuf_load_components,
};
use super::origin_analysis::inst_written_sgpr_mask;
use super::origin_lattice::DescriptorAnalysis;

const MAX_LAYER_COUNT: u32 = 16;
const MAX_EXPANDED_SAMPLED_TEXTURES: usize = 48;
const MAX_BLOCK_VISITS: u8 = 8;
const TRACKED_SGPRS: usize = 106;
const TRACKED_VGPRS: usize = 256;

impl IrEmitter {
    /// Emit any selector-variable updates attached to `inst_idx` (runs right before the
    /// instruction itself so overwritten source VGPRs/SGPRs are captured first).
    pub(super) fn emit_choice_def_writes(&mut self, inst_idx: usize) {
        let Some(write_len) = self.choice_def_writes.get(&inst_idx).map(Vec::len) else {
            return;
        };
        for i in 0..write_len {
            let (choice_id, write) = self.choice_def_writes[&inst_idx][i];
            let Some(&sel_local) = self.choice_sel_locals.get(choice_id) else {
                continue;
            };
            let val = match write {
                ChoiceWrite::Const(arm) => self.lit_u32(arm),
                ChoiceWrite::CopySgpr(reg) => self.load_sgpr_u32(reg),
                ChoiceWrite::SelectFromScc => {
                    let scc = self.load_scc();
                    let zero = self.lit_u32(0);
                    let one = self.lit_u32(1);
                    self.emit_select(scc, zero, one)
                }
                ChoiceWrite::LaneLayerFromVgpr {
                    vaddr,
                    base_sgpr,
                    addr_const_off,
                    stride_shift,
                } => {
                    let mut addr = self.read_src_u32(256 + u16::from(vaddr), None);
                    if let Some(base) = base_sgpr {
                        let b = self.load_sgpr_u32(base);
                        addr = self.emit_bin(BinaryOperator::Subtract, addr, b);
                    }
                    if addr_const_off != 0 {
                        let c = self.lit_u32(addr_const_off);
                        addr = self.emit_bin(BinaryOperator::Subtract, addr, c);
                    }
                    let sh = self.lit_u32(u32::from(stride_shift));
                    self.emit_bin(BinaryOperator::ShiftRight, addr, sh)
                }
                ChoiceWrite::LaneCndmaskInit {
                    cond_src,
                    false_arm,
                    true_arm,
                } => {
                    let cond = self.eval_lane_cndmask_cond(cond_src);
                    let f_val = self.lit_u32(false_arm);
                    let t_val = self.lit_u32(true_arm);
                    self.emit_select(cond, t_val, f_val)
                }
                ChoiceWrite::LaneCndmaskUpdate {
                    cond_src,
                    arm,
                    on_true,
                } => {
                    let cond = self.eval_lane_cndmask_cond(cond_src);
                    let cur = self.load_local(sel_local);
                    let arm_val = self.lit_u32(arm);
                    if on_true {
                        self.emit_select(cond, arm_val, cur)
                    } else {
                        self.emit_select(cond, cur, arm_val)
                    }
                }
            };
            self.store_local(sel_local, val);
        }
    }

    fn eval_lane_cndmask_cond(&mut self, cond_src: u16) -> Handle<Expression> {
        match cond_src {
            106 => self.load_vcc(),
            csrc if self.subgroups_active() => self.read_lane_mask_bit(csrc, None),
            csrc if csrc <= 255
                && self.is_wave_bitmask_ssrc(csrc as u8, !self.is_wave32) =>
            {
                self.read_compute_wave_bitmask_bit(csrc as u8, None)
            }
            csrc => {
                let cu = self.read_src_u32(csrc, None);
                let zero = self.lit_u32(0);
                self.emit_bin(BinaryOperator::NotEqual, cu, zero)
            }
        }
    }
}

/// Small sorted set of up to 4 VGPRs known to hold the same unshifted layer index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct SmallRegs {
    regs: [u8; 4],
    len: u8,
}

impl SmallRegs {
    fn single(r: u8) -> Self {
        Self { regs: [r, 0, 0, 0], len: 1 }
    }

    fn as_slice(&self) -> &[u8] {
        &self.regs[..usize::from(self.len)]
    }

    fn contains(&self, r: u8) -> bool {
        self.as_slice().contains(&r)
    }

    fn insert(&mut self, r: u8) {
        if self.contains(r) || usize::from(self.len) >= self.regs.len() {
            return;
        }
        self.regs[usize::from(self.len)] = r;
        self.len += 1;
        self.regs[..usize::from(self.len)].sort_unstable();
    }

    fn remove(&mut self, r: u8) {
        let n = usize::from(self.len);
        if let Some(pos) = self.regs[..n].iter().position(|&x| x == r) {
            for i in pos..n - 1 {
                self.regs[i] = self.regs[i + 1];
            }
            self.regs[n - 1] = 0;
            self.len -= 1;
        }
    }

    fn intersect(self, other: Self) -> Self {
        let mut out = Self::default();
        for &r in self.as_slice() {
            if other.contains(r) {
                out.insert(r);
            }
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CndmaskStep {
    inst_idx: usize,
    cond_src: u16,
    write: ChoiceWrite,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CndmaskLadder {
    final_inst: usize,
    arms: Vec<(usize, u8)>,
    steps: Vec<CndmaskStep>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum IdxSource {
    CbvLoad {
        load_inst: usize,
        cbv_srsrc: u8,
        vaddr: u8,
        base_sgpr: Option<u8>,
        addr_const_off: u32,
        total_const_off: u32,
        stride_shift: u8,
        count: u32,
    },
    Cndmask(Rc<CndmaskLadder>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum VVal {
    Unknown,
    Alias {
        regs: SmallRegs,
        bound: Option<u32>,
    },
    SgprCopy {
        def_inst: usize,
        sgpr: u8,
    },
    LinearAddr {
        layer_regs: SmallRegs,
        bound: Option<u32>,
        stride_shift: u8,
        base_sgpr: Option<u8>,
        const_off: u32,
    },
    Idx {
        src: Rc<IdxSource>,
        shift: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SVal {
    Unknown,
    Idx {
        src: Rc<IdxSource>,
        shift: u32,
    },
    TexDesc {
        smem_inst: usize,
        heap_sbase: u8,
        smem_off: u32,
        src: Rc<IdxSource>,
        shift: u32,
    },
}

#[derive(Clone, PartialEq, Eq)]
struct FlowState {
    vgprs: Vec<VVal>,
    sgprs: Vec<SVal>,
}

impl FlowState {
    fn new() -> Self {
        Self {
            vgprs: vec![VVal::Unknown; TRACKED_VGPRS],
            sgprs: vec![SVal::Unknown; TRACKED_SGPRS],
        }
    }
}

fn join_bound(a: Option<u32>, b: Option<u32>) -> Option<u32> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        _ => None,
    }
}

fn join_vval(cur: &VVal, inc: &VVal) -> VVal {
    if cur == inc {
        return cur.clone();
    }
    match (cur, inc) {
        (
            VVal::Alias { regs: r1, bound: b1 },
            VVal::Alias { regs: r2, bound: b2 },
        ) => {
            let regs = r1.intersect(*r2);
            let bound = join_bound(*b1, *b2);
            if regs.len == 0 && bound.is_none() {
                VVal::Unknown
            } else {
                VVal::Alias { regs, bound }
            }
        }
        (
            VVal::LinearAddr {
                layer_regs: r1,
                bound: b1,
                stride_shift: s1,
                base_sgpr: g1,
                const_off: o1,
            },
            VVal::LinearAddr {
                layer_regs: r2,
                bound: b2,
                stride_shift: s2,
                base_sgpr: g2,
                const_off: o2,
            },
        ) if s1 == s2 && g1 == g2 && o1 == o2 => {
            let layer_regs = r1.intersect(*r2);
            let bound = join_bound(*b1, *b2);
            if layer_regs.len == 0 && bound.is_none() {
                VVal::Unknown
            } else {
                VVal::LinearAddr {
                    layer_regs,
                    bound,
                    stride_shift: *s1,
                    base_sgpr: *g1,
                    const_off: *o1,
                }
            }
        }
        _ => VVal::Unknown,
    }
}

fn join_flow_state(dst: &mut FlowState, src: &FlowState) -> bool {
    let mut changed = false;
    for i in 0..TRACKED_VGPRS {
        let merged = join_vval(&dst.vgprs[i], &src.vgprs[i]);
        if dst.vgprs[i] != merged {
            dst.vgprs[i] = merged;
            changed = true;
        }
    }
    for i in 0..TRACKED_SGPRS {
        if dst.sgprs[i] != SVal::Unknown && dst.sgprs[i] != src.sgprs[i] {
            dst.sgprs[i] = SVal::Unknown;
            changed = true;
        }
    }
    changed
}

#[inline]
fn decode_inline_u32(src: u16, literal: Option<u32>) -> Option<u32> {
    match src {
        128..=192 => Some(u32::from(src - 128)),
        193..=208 => Some((-(i32::from(src - 192))) as u32),
        255 => literal,
        _ => None,
    }
}

#[inline]
fn vgpr_from_src(src: u16) -> Option<u8> {
    (256..512).contains(&src).then(|| (src - 256) as u8)
}

#[inline]
fn sgpr_from_src(src: u16) -> Option<u8> {
    (src < TRACKED_SGPRS as u16).then_some(src as u8)
}

/// Conservative count of VGPRs written starting at `vdst` by `inst`.
fn written_vgprs(inst: &Rdna2Instruction) -> Option<(u8, u8)> {
    match &inst.detail {
        Rdna2Detail::Vop1 { op, vdst, .. } => {
            if *op == 0x02 || inst.mnemonic == "v_readfirstlane_b32" {
                None // writes SGPR
            } else if inst.mnemonic.ends_with("_f64") || inst.mnemonic.ends_with("_b64") {
                Some((*vdst, 2))
            } else {
                Some((*vdst, 1))
            }
        }
        Rdna2Detail::Vop2 { vdst, .. } => Some((*vdst, 1)),
        Rdna2Detail::Vop3 { op, vdst, .. } => {
            if inst.mnemonic.starts_with("v_cmp") || inst.mnemonic == "v_readfirstlane_b32" {
                None
            } else if matches!(*op, 0x2FF | 0x300 | 0x301)
                || inst.mnemonic.ends_with("_f64")
                || inst.mnemonic.ends_with("_b64")
                || inst.mnemonic.ends_with("_u64")
                || inst.mnemonic.ends_with("_i64")
            {
                Some((*vdst, 2))
            } else {
                Some((*vdst, 1))
            }
        }
        Rdna2Detail::Vop3P { vdst, .. } | Rdna2Detail::Vintrp { vdst, .. } => Some((*vdst, 1)),
        Rdna2Detail::Mubuf { op, vdata, glc, .. } => {
            if let Some(n) = mubuf_load_components(*op) {
                Some((*vdata, n))
            } else if *glc && *op >= 0x30 {
                Some((*vdata, 2))
            } else {
                None
            }
        }
        Rdna2Detail::Mtbuf { op, vdata, .. } => {
            mtbuf_load_components(*op).map(|n| (*vdata, n))
        }
        Rdna2Detail::Mimg { op, dmask, vdata, .. } => {
            let layout = mimg_addr_layout(*op);
            if let Some(l) = layout {
                if l.is_store {
                    None
                } else if l.is_gather4 {
                    Some((*vdata, 4))
                } else {
                    Some((*vdata, (dmask.count_ones() as u8).max(1)))
                }
            } else if matches!(*op, 0xE6 | 0xE7) {
                Some((*vdata, 4))
            } else {
                Some((*vdata, 4))
            }
        }
        Rdna2Detail::Ds { vdst, .. } => {
            if inst.mnemonic.starts_with("ds_write") || inst.mnemonic.starts_with("ds_store") {
                None
            } else if inst.mnemonic.contains("b128") {
                Some((*vdst, 4))
            } else if inst.mnemonic.contains("b96") {
                Some((*vdst, 3))
            } else if inst.mnemonic.contains("b64") || inst.mnemonic.contains("2_b32") {
                Some((*vdst, 2))
            } else {
                Some((*vdst, 1))
            }
        }
        Rdna2Detail::Flat { op, vdst, .. } => {
            if matches!(*op, 0x18..=0x1F) {
                None
            } else {
                Some((*vdst, 4))
            }
        }
        _ => None,
    }
}

fn clobber_vgpr(state: &mut FlowState, reg: u8) {
    state.vgprs[usize::from(reg)] = VVal::Unknown;
    for v in &mut state.vgprs {
        match v {
            VVal::Alias { regs, bound } => {
                regs.remove(reg);
                if regs.len == 0 && bound.is_none() {
                    *v = VVal::Unknown;
                }
            }
            VVal::LinearAddr { layer_regs, bound, .. } => {
                layer_regs.remove(reg);
                if layer_regs.len == 0 && bound.is_none() {
                    *v = VVal::Unknown;
                }
            }
            _ => {}
        }
    }
}

fn clobber_sgpr(state: &mut FlowState, reg: u8) {
    if usize::from(reg) < TRACKED_SGPRS {
        state.sgprs[usize::from(reg)] = SVal::Unknown;
    }
    for v in &mut state.vgprs {
        if matches!(v, VVal::LinearAddr { base_sgpr: Some(b), .. } if *b == reg) {
            *v = VVal::Unknown;
        }
    }
}

/// Apply contiguous `v_cmp_eq_u32 _, {1..=N-1}, v_reg` equality-ladder bounds at block entry
/// (scanning only up to the first instruction in the block that writes `v_reg`).
fn apply_block_cmp_ladder_bounds(
    state: &mut FlowState,
    active: &[Rdna2Instruction],
    range: std::ops::Range<usize>,
) {
    let mut written = [false; TRACKED_VGPRS];
    let mut cmp_mask = [0u32; TRACKED_VGPRS];
    for i in range {
        let inst = &active[i];
        if matches!(inst.mnemonic.as_str(), "v_cmp_eq_u32" | "v_cmp_eq_i32") {
            let pair = match &inst.detail {
                Rdna2Detail::Vopc { src0, vsrc1, literal, .. } => {
                    Some((*src0, 256 + u16::from(*vsrc1), *literal))
                }
                Rdna2Detail::Vop3 { src0, src1, literal, abs, neg, .. }
                    if *abs == 0 && *neg == 0 =>
                {
                    Some((*src0, *src1, *literal))
                }
                _ => None,
            };
            if let Some((a, b, lit)) = pair {
                let kv = decode_inline_u32(a, lit)
                    .and_then(|c| vgpr_from_src(b).map(|v| (c, v)))
                    .or_else(|| {
                        decode_inline_u32(b, lit).and_then(|c| vgpr_from_src(a).map(|v| (c, v)))
                    });
                if let Some((c, v)) = kv
                    && !written[usize::from(v)]
                    && (1..MAX_LAYER_COUNT).contains(&c)
                {
                    cmp_mask[usize::from(v)] |= 1u32 << c;
                }
            }
        }
        if let Some((base, count)) = written_vgprs(inst) {
            for k in 0..count {
                if let Some(r) = base.checked_add(k) {
                    written[usize::from(r)] = true;
                }
            }
        }
    }
    for (v, &mask) in cmp_mask.iter().enumerate() {
        if mask == 0 {
            continue;
        }
        // Require a contiguous ladder covering every 1..=N-1 with N in 3..=MAX_LAYER_COUNT.
        let mut n = 1u32;
        while n < MAX_LAYER_COUNT && (mask & (1u32 << n)) != 0 {
            n += 1;
        }
        if n < 3 || (mask & !((1u32 << n) - 2)) != 0 {
            continue;
        }
        let v_reg = v as u8;
        let apply_b = |cur: &mut Option<u32>| {
            *cur = Some(cur.map_or(n, |old| old.min(n)));
        };
        match &mut state.vgprs[v] {
            VVal::Alias { bound, .. } => apply_b(bound),
            VVal::Unknown => {
                state.vgprs[v] = VVal::Alias {
                    regs: SmallRegs::single(v_reg),
                    bound: Some(n),
                };
            }
            _ => {}
        }
        for vv in &mut state.vgprs {
            if let VVal::LinearAddr { layer_regs, bound, .. } = vv
                && layer_regs.contains(v_reg)
            {
                apply_b(bound);
            }
        }
    }
}

fn vgpr_regs_and_bound(state: &FlowState, v: u8) -> (SmallRegs, Option<u32>) {
    match &state.vgprs[usize::from(v)] {
        VVal::Alias { regs, bound } => {
            let mut r = *regs;
            r.insert(v);
            (r, *bound)
        }
        _ => (SmallRegs::single(v), None),
    }
}

fn resolve_sgpr_operand(state: &FlowState, src: u16, inst_idx: usize) -> Option<(usize, u8)> {
    if let Some(s) = sgpr_from_src(src) {
        return Some((inst_idx, s));
    }
    if let Some(v) = vgpr_from_src(src)
        && let VVal::SgprCopy { def_inst, sgpr } = state.vgprs[usize::from(v)]
    {
        return Some((def_inst, sgpr));
    }
    None
}

fn step_flow(state: &mut FlowState, inst_idx: usize, inst: &Rdna2Instruction) {
    let mut new_vgprs: Vec<(u8, VVal)> = Vec::new();
    let mut new_sgprs: Vec<(u8, SVal)> = Vec::new();
    let mn = inst.mnemonic.as_str();

    match &inst.detail {
        Rdna2Detail::Vop1 { op, vdst, src0, .. } => {
            if *op == 0x02 || mn == "v_readfirstlane_b32" {
                let sdst = *vdst & 0x7F;
                if let Some(vsrc) = vgpr_from_src(*src0)
                    && let VVal::Idx { src, shift } = &state.vgprs[usize::from(vsrc)]
                {
                    new_sgprs.push((sdst, SVal::Idx { src: src.clone(), shift: *shift }));
                }
            } else if (*op == 0x01 || mn == "v_mov_b32") && *src0 != 0xF9 {
                if let Some(vsrc) = vgpr_from_src(*src0) {
                    let val = match &state.vgprs[usize::from(vsrc)] {
                        VVal::Unknown => {
                            let mut regs = SmallRegs::single(vsrc);
                            regs.insert(*vdst);
                            VVal::Alias { regs, bound: None }
                        }
                        VVal::Alias { regs, bound } => {
                            let mut r = *regs;
                            r.insert(vsrc);
                            r.insert(*vdst);
                            VVal::Alias { regs: r, bound: *bound }
                        }
                        other => other.clone(),
                    };
                    // Also record alias on `vsrc` if it was Unknown/Alias so subsequent
                    // `v_lshlrev_b32 _, 4, vsrc` knows `*vdst` aliases `vsrc`!
                    if let VVal::Alias { regs, bound } = &val
                        && vsrc != *vdst
                    {
                        new_vgprs.push((vsrc, VVal::Alias { regs: *regs, bound: *bound }));
                    }
                    new_vgprs.push((*vdst, val));
                } else if let Some(s) = sgpr_from_src(*src0) {
                    new_vgprs.push((*vdst, VVal::SgprCopy { def_inst: inst_idx, sgpr: s }));
                }
            }
        }
        Rdna2Detail::Vop2 { op, vdst, vsrc1, src0, literal } if *src0 != 0xF9 => {
            step_valu_bin(
                state,
                inst_idx,
                mn,
                *op as u16,
                *vdst,
                *src0,
                256 + u16::from(*vsrc1),
                Some(106),
                *literal,
                &mut new_vgprs,
            );
        }
        Rdna2Detail::Vop3 {
            op,
            vdst,
            src0,
            src1,
            src2,
            clamp,
            omod,
            abs,
            neg,
            literal,
            ..
        } if !*clamp && *omod == 0 && *abs == 0 && *neg == 0 => {
            if mn == "v_readfirstlane_b32" {
                let sdst = *vdst & 0x7F;
                if let Some(vsrc) = vgpr_from_src(*src0)
                    && let VVal::Idx { src, shift } = &state.vgprs[usize::from(vsrc)]
                {
                    new_sgprs.push((sdst, SVal::Idx { src: src.clone(), shift: *shift }));
                }
            } else {
                step_valu_bin(
                    state,
                    inst_idx,
                    mn,
                    *op,
                    *vdst,
                    *src0,
                    *src1,
                    Some(*src2),
                    *literal,
                    &mut new_vgprs,
                );
            }
        }
        Rdna2Detail::Sop1 { sdst, ssrc0, .. } if mn == "s_mov_b32" => {
            if let Some(s) = sgpr_from_src(u16::from(*ssrc0)) {
                new_sgprs.push((*sdst, state.sgprs[usize::from(s)].clone()));
            }
        }
        Rdna2Detail::Sop2 { sdst, ssrc0, ssrc1, literal, .. } if mn == "s_lshl_b32" => {
            if let Some(s) = sgpr_from_src(u16::from(*ssrc0))
                && let Some(sh) = decode_inline_u32(u16::from(*ssrc1), *literal)
                && sh < 32
                && let SVal::Idx { src, shift } = &state.sgprs[usize::from(s)]
                && shift + sh < 32
            {
                new_sgprs.push((*sdst, SVal::Idx { src: src.clone(), shift: shift + sh }));
            }
        }
        Rdna2Detail::Mubuf {
            op,
            offset,
            offen,
            idxen,
            vaddr,
            vdata,
            srsrc,
            soffset,
            ..
        } if *offen && !*idxen && *soffset == 0x80 && matches!(*op, 0x0C..=0x0F) => {
            let num_dwords: u8 = match *op {
                0x0C => 1,
                0x0D => 2,
                0x0E => 4,
                0x0F => 3,
                _ => 0,
            };
            if let VVal::LinearAddr {
                bound: Some(count),
                stride_shift,
                base_sgpr,
                const_off,
                ..
            } = state.vgprs[usize::from(*vaddr)]
                && (2..=MAX_LAYER_COUNT).contains(&count)
            {
                for d in 0..num_dwords {
                    if let Some(dst) = vdata.checked_add(d) {
                        let total_const_off = const_off
                            .wrapping_add(u32::from(*offset))
                            .wrapping_add(4 * u32::from(d));
                        let src = Rc::new(IdxSource::CbvLoad {
                            load_inst: inst_idx,
                            cbv_srsrc: *srsrc,
                            vaddr: *vaddr,
                            base_sgpr,
                            addr_const_off: const_off,
                            total_const_off,
                            stride_shift,
                            count,
                        });
                        new_vgprs.push((dst, VVal::Idx { src, shift: 0 }));
                    }
                }
            }
        }
        Rdna2Detail::Smem { op, sdata, sbase, soffset, offset, .. }
            if matches!(*op, 0x02 | 0x03) =>
        {
            let dwords = if *op == 0x02 { 4u8 } else { 8u8 };
            if let Some(s) = sgpr_from_src(u16::from(*soffset))
                && let SVal::Idx { src, shift } = &state.sgprs[usize::from(s)]
            {
                let td = SVal::TexDesc {
                    smem_inst: inst_idx,
                    heap_sbase: *sbase,
                    smem_off: *offset as u32,
                    src: src.clone(),
                    shift: *shift,
                };
                for k in 0..dwords {
                    if let Some(dst) = sdata.checked_add(k) {
                        new_sgprs.push((dst, td.clone()));
                    }
                }
            }
        }
        _ => {}
    }

    // Clobber all overwritten VGPRs/SGPRs before installing new outputs.
    if let Some((base, count)) = written_vgprs(inst) {
        for k in 0..count {
            if let Some(r) = base.checked_add(k) {
                clobber_vgpr(state, r);
            }
        }
    }
    let smask = inst_written_sgpr_mask(inst);
    if smask != 0 {
        for reg in 0..TRACKED_SGPRS as u8 {
            if (smask & (1u128 << reg)) != 0 {
                clobber_sgpr(state, reg);
            }
        }
    }
    for (r, v) in new_vgprs {
        state.vgprs[usize::from(r)] = v;
    }
    for (r, s) in new_sgprs {
        if usize::from(r) < TRACKED_SGPRS {
            state.sgprs[usize::from(r)] = s;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn step_valu_bin(
    state: &FlowState,
    inst_idx: usize,
    mn: &str,
    op: u16,
    vdst: u8,
    src0: u16,
    src1: u16,
    cond_src: Option<u16>,
    literal: Option<u32>,
    out: &mut Vec<(u8, VVal)>,
) {
    match mn {
        "v_min_u32" => {
            let imm = decode_inline_u32(src0, literal).or_else(|| decode_inline_u32(src1, literal));
            if let Some(m) = imm
                && (1..MAX_LAYER_COUNT).contains(&m)
            {
                out.push((
                    vdst,
                    VVal::Alias {
                        regs: SmallRegs::single(vdst),
                        bound: Some(m + 1),
                    },
                ));
            }
        }
        "v_and_b32" => {
            let imm = decode_inline_u32(src0, literal).or_else(|| decode_inline_u32(src1, literal));
            if let Some(mask) = imm
                && (1..MAX_LAYER_COUNT).contains(&mask)
                && (mask + 1).is_power_of_two()
            {
                out.push((
                    vdst,
                    VVal::Alias {
                        regs: SmallRegs::single(vdst),
                        bound: Some(mask + 1),
                    },
                ));
            }
        }
        "v_lshlrev_b32" => {
            if let Some(sh) = decode_inline_u32(src0, literal)
                && let Some(vsrc) = vgpr_from_src(src1)
            {
                if let VVal::Idx { src, shift } = &state.vgprs[usize::from(vsrc)] {
                    if shift + sh < 32 {
                        out.push((vdst, VVal::Idx { src: src.clone(), shift: shift + sh }));
                    }
                } else if (2..=8).contains(&sh) {
                    let (layer_regs, bound) = vgpr_regs_and_bound(state, vsrc);
                    out.push((
                        vdst,
                        VVal::LinearAddr {
                            layer_regs,
                            bound,
                            stride_shift: sh as u8,
                            base_sgpr: None,
                            const_off: 0,
                        },
                    ));
                }
            }
        }
        "v_or_b32" => {
            let pair = decode_inline_u32(src0, literal)
                .and_then(|c| vgpr_from_src(src1).map(|v| (c, v)))
                .or_else(|| {
                    decode_inline_u32(src1, literal)
                        .and_then(|c| vgpr_from_src(src0).map(|v| (c, v)))
                });
            if let Some((imm, vsrc)) = pair
                && let VVal::LinearAddr {
                    layer_regs,
                    bound,
                    stride_shift,
                    base_sgpr: None,
                    const_off,
                } = state.vgprs[usize::from(vsrc)]
                && imm < (1u32 << stride_shift)
                && (const_off & imm) == 0
            {
                out.push((
                    vdst,
                    VVal::LinearAddr {
                        layer_regs,
                        bound,
                        stride_shift,
                        base_sgpr: None,
                        const_off: const_off | imm,
                    },
                ));
            }
        }
        "v_add_nc_u32" | "v_add_u32" | "v_add_co_u32" => {
            let try_add = |vsrc: u8, other: u16| -> Option<VVal> {
                let VVal::LinearAddr {
                    layer_regs,
                    bound,
                    stride_shift,
                    base_sgpr,
                    const_off,
                } = state.vgprs[usize::from(vsrc)]
                else {
                    return None;
                };
                if let Some(c) = decode_inline_u32(other, literal) {
                    Some(VVal::LinearAddr {
                        layer_regs,
                        bound,
                        stride_shift,
                        base_sgpr,
                        const_off: const_off.wrapping_add(c),
                    })
                } else if base_sgpr.is_none()
                    && let Some(s) = sgpr_from_src(other)
                {
                    Some(VVal::LinearAddr {
                        layer_regs,
                        bound,
                        stride_shift,
                        base_sgpr: Some(s),
                        const_off,
                    })
                } else {
                    None
                }
            };
            let res = vgpr_from_src(src1)
                .and_then(|v| try_add(v, src0))
                .or_else(|| vgpr_from_src(src0).and_then(|v| try_add(v, src1)));
            if let Some(v) = res {
                out.push((vdst, v));
            }
        }
        "v_cndmask_b32" if matches!(op, 0x00 | 0x01 | 0x100 | 0x101) => {
            let Some(csrc) = cond_src else {
                return;
            };
            if csrc > 106 {
                return;
            }
            let get_ladder = |src: u16| -> Option<&Rc<CndmaskLadder>> {
                let v = vgpr_from_src(src)?;
                if let VVal::Idx { src: idx_src, shift: 0 } = &state.vgprs[usize::from(v)]
                    && let IdxSource::Cndmask(l) = idx_src.as_ref()
                {
                    return Some(l);
                }
                None
            };
            if let Some(l) = get_ladder(src0)
                && (l.arms.len() as u32) < MAX_LAYER_COUNT
                && let Some(arm) = resolve_sgpr_operand(state, src1, inst_idx)
            {
                let mut arms = l.arms.clone();
                let arm_idx = arms.len() as u32;
                arms.push(arm);
                let mut steps = l.steps.clone();
                steps.push(CndmaskStep {
                    inst_idx,
                    cond_src: csrc,
                    write: ChoiceWrite::LaneCndmaskUpdate {
                        cond_src: csrc,
                        arm: arm_idx,
                        on_true: true,
                    },
                });
                let ladder = Rc::new(CndmaskLadder { final_inst: inst_idx, arms, steps });
                out.push((
                    vdst,
                    VVal::Idx { src: Rc::new(IdxSource::Cndmask(ladder)), shift: 0 },
                ));
            } else if let Some(l) = get_ladder(src1)
                && (l.arms.len() as u32) < MAX_LAYER_COUNT
                && let Some(arm) = resolve_sgpr_operand(state, src0, inst_idx)
            {
                let mut arms = l.arms.clone();
                let arm_idx = arms.len() as u32;
                arms.push(arm);
                let mut steps = l.steps.clone();
                steps.push(CndmaskStep {
                    inst_idx,
                    cond_src: csrc,
                    write: ChoiceWrite::LaneCndmaskUpdate {
                        cond_src: csrc,
                        arm: arm_idx,
                        on_true: false,
                    },
                });
                let ladder = Rc::new(CndmaskLadder { final_inst: inst_idx, arms, steps });
                out.push((
                    vdst,
                    VVal::Idx { src: Rc::new(IdxSource::Cndmask(ladder)), shift: 0 },
                ));
            } else if let Some(a0) = resolve_sgpr_operand(state, src0, inst_idx)
                && let Some(a1) = resolve_sgpr_operand(state, src1, inst_idx)
            {
                let ladder = Rc::new(CndmaskLadder {
                    final_inst: inst_idx,
                    arms: vec![a0, a1],
                    steps: vec![CndmaskStep {
                        inst_idx,
                        cond_src: csrc,
                        write: ChoiceWrite::LaneCndmaskInit {
                            cond_src: csrc,
                            false_arm: 0,
                            true_arm: 1,
                        },
                    }],
                });
                out.push((
                    vdst,
                    VVal::Idx { src: Rc::new(IdxSource::Cndmask(ladder)), shift: 0 },
                ));
            }
        }
        _ => {}
    }
}

struct MatchedSite {
    mimg_inst: usize,
    src: Rc<IdxSource>,
    query: LaneChainQuery,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ChoiceDedupKey {
    CbvLoad {
        load_inst: usize,
        vaddr: u8,
        base_sgpr: Option<u8>,
        addr_const_off: u32,
        stride_shift: u8,
    },
    Cndmask {
        final_inst: usize,
    },
}

/// Expands bounded `ResourceKey::LaneIndexedResourceHeap` sampled/load textures into portable
/// WebGPU 1.0 `StorageDispatch::BoundedIndexed` of standard `ResourceKey::IndexChain` bindings.
pub(super) fn expand_bounded_lane_indexed_textures(
    active: &[Rdna2Instruction],
    stage: ShaderStage,
    is_mesh: bool,
    analysis: &mut DescriptorAnalysis,
) {
    // 1. Collect candidate MIMG sites currently tagged `LaneIndexedResourceHeap`.
    let mut candidates: Vec<(usize, u8, u8)> = Vec::new();
    for (&inst_idx, &key) in &analysis.inst_tex_keys {
        let ResourceKey::LaneIndexedResourceHeap(h) = key else {
            continue;
        };
        if h.shift >= 32 || analysis.inst_tex_dispatches.contains_key(&inst_idx) {
            continue;
        }
        let Some(inst) = active.get(inst_idx) else {
            continue;
        };
        let Rdna2Detail::Mimg { op, srsrc, r128, .. } = &inst.detail else {
            continue;
        };
        let Some(layout) = mimg_addr_layout(*op) else {
            continue;
        };
        if layout.is_store || layout.is_atomic {
            continue;
        }
        let words = if *r128 { 4 } else { 8 };
        if let Some(first) = checked_descriptor_sgpr(*srsrc, 4) {
            candidates.push((inst_idx, first, words));
        }
    }
    if candidates.is_empty() {
        return;
    }

    // 2. Run forward CFG VGPR/SGPR provenance pass.
    let cfg = ControlFlowGraph::from_instructions(active);
    let Some(entry) = cfg.entry() else {
        return;
    };
    let mut block_in: Vec<Option<FlowState>> = vec![None; cfg.blocks.len()];
    let mut visits = vec![0u8; cfg.blocks.len()];
    block_in[entry] = Some(FlowState::new());
    let mut worklist: BTreeSet<usize> = BTreeSet::from([entry]);
    while let Some(bid) = worklist.pop_first() {
        let block = &cfg.blocks[bid];
        if block.synthetic_exit {
            continue;
        }
        visits[bid] += 1;
        if visits[bid] > MAX_BLOCK_VISITS {
            return;
        }
        let Some(mut state) = block_in[bid].clone() else {
            continue;
        };
        apply_block_cmp_ladder_bounds(&mut state, active, block.instr_range.clone());
        for i in block.instr_range.clone() {
            step_flow(&mut state, i, &active[i]);
        }
        for succ in block.terminator.successors() {
            let changed = match &mut block_in[succ] {
                Some(existing) => join_flow_state(existing, &state),
                slot @ None => {
                    *slot = Some(state.clone());
                    true
                }
            };
            if changed {
                worklist.insert(succ);
            }
        }
    }

    // 3. Replay only blocks containing candidate MIMG instructions to extract matches.
    let mut cand_by_block: BTreeMap<usize, Vec<(usize, u8, u8)>> = BTreeMap::new();
    for c in candidates {
        if let Some(b) = cfg.block_of_instruction(c.0) {
            cand_by_block.entry(b).or_default().push(c);
        }
    }
    let mut matched: Vec<MatchedSite> = Vec::new();
    for (bid, cs) in cand_by_block {
        let Some(mut state) = block_in[bid].clone() else {
            continue;
        };
        let block = &cfg.blocks[bid];
        apply_block_cmp_ladder_bounds(&mut state, active, block.instr_range.clone());
        for i in block.instr_range.clone() {
            for &(mimg_inst, first, words) in &cs {
                if mimg_inst != i {
                    continue;
                }
                let first_u = usize::from(first);
                if first_u + usize::from(words) > TRACKED_SGPRS {
                    continue;
                }
                let SVal::TexDesc { smem_inst, heap_sbase, smem_off, src, shift } =
                    &state.sgprs[first_u]
                else {
                    continue;
                };
                let all_match = (1..usize::from(words))
                    .all(|k| state.sgprs[first_u + k] == state.sgprs[first_u]);
                if !all_match {
                    continue;
                }
                let query = match src.as_ref() {
                    IdxSource::CbvLoad {
                        load_inst,
                        cbv_srsrc,
                        base_sgpr,
                        total_const_off,
                        stride_shift,
                        count,
                        ..
                    } => LaneChainQuery::CbvTable {
                        smem_inst: *smem_inst,
                        heap_sbase: *heap_sbase,
                        smem_off: *smem_off,
                        heap_shift: *shift,
                        load_inst: *load_inst,
                        cbv_srsrc: *cbv_srsrc,
                        base_sgpr: *base_sgpr,
                        const_base_off: *total_const_off,
                        stride_shift: *stride_shift,
                        count: *count,
                    },
                    IdxSource::Cndmask(ladder) => LaneChainQuery::SgprArms {
                        smem_inst: *smem_inst,
                        heap_sbase: *heap_sbase,
                        smem_off: *smem_off,
                        heap_shift: *shift,
                        arms: ladder.arms.clone(),
                    },
                };
                matched.push(MatchedSite { mimg_inst, src: src.clone(), query });
            }
            step_flow(&mut state, i, &active[i]);
        }
    }
    if matched.is_empty() {
        return;
    }

    // 4. Solve all matched queries via `index_chain` in one pass.
    let queries: Vec<LaneChainQuery> = matched.iter().map(|m| match &m.query {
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
        } => LaneChainQuery::CbvTable {
            smem_inst: *smem_inst,
            heap_sbase: *heap_sbase,
            smem_off: *smem_off,
            heap_shift: *heap_shift,
            load_inst: *load_inst,
            cbv_srsrc: *cbv_srsrc,
            base_sgpr: *base_sgpr,
            const_base_off: *const_base_off,
            stride_shift: *stride_shift,
            count: *count,
        },
        LaneChainQuery::SgprArms { smem_inst, heap_sbase, smem_off, heap_shift, arms } => {
            LaneChainQuery::SgprArms {
                smem_inst: *smem_inst,
                heap_sbase: *heap_sbase,
                smem_off: *smem_off,
                heap_shift: *heap_shift,
                arms: arms.clone(),
            }
        }
    }).collect();
    let solved = solve_lane_tex_chains(active, stage, is_mesh, &queries);

    // 5. Enforce the per-stage sampled-texture budget (`MAX_EXPANDED_SAMPLED_TEXTURES`)
    //    and apply resolved expansions with shared `choice_id`s.
    let mut resolved: Vec<(usize, Rc<IdxSource>, Vec<ResourceKey>)> = Vec::new();
    for (m, ans) in matched.into_iter().zip(solved) {
        if let Some(keys) = ans
            && keys.len() >= 2
        {
            resolved.push((m.mimg_inst, m.src, keys));
        }
    }
    if resolved.is_empty() {
        return;
    }

    let expanded_insts: BTreeSet<usize> = resolved.iter().map(|(i, _, _)| *i).collect();
    let mut distinct_tex: BTreeSet<ResourceKey> = BTreeSet::new();
    for (&inst_idx, &k) in &analysis.inst_tex_keys {
        if !expanded_insts.contains(&inst_idx) {
            distinct_tex.insert(k);
        }
    }
    for disp in analysis.inst_tex_dispatches.values() {
        match disp {
            StorageDispatch::TwoWayChoice { keys, .. } => {
                distinct_tex.extend(keys.iter().copied());
            }
            StorageDispatch::BoundedIndexed { keys, .. } => {
                distinct_tex.extend(keys.iter().copied());
            }
        }
    }
    let mut expanded_unique: BTreeSet<ResourceKey> = BTreeSet::new();
    for (_, _, keys) in &resolved {
        expanded_unique.extend(keys.iter().copied());
    }
    let total_if_expanded = distinct_tex.union(&expanded_unique).count();
    let has_remaining_lane_tex = analysis.inst_tex_keys.iter().any(|(&inst_idx, &k)| {
        !expanded_insts.contains(&inst_idx)
            && matches!(
                k,
                ResourceKey::LaneIndexedResourceHeap(_)
                    | ResourceKey::LaneIndexedResourceHeapWithCbvOffset { .. }
            )
    }) || total_if_expanded > MAX_EXPANDED_SAMPLED_TEXTURES;
    // When unexpanded `LaneIndexedResourceHeap` sites would remain (either not in `resolved` or
    // dropped by the 48-texture ceiling), OR when expanding large multi-layer sites (> 8 unique
    // arms) would crowd the stage past 32 sampled textures, skip CPU `index_chain` expansion so
    // GPU-side TexBank handles all layers cleanly with generous K instead of squeezing K down to 1.
    if expanded_unique.len() > 8 && (has_remaining_lane_tex || total_if_expanded > 32) {
        return;
    }
    let tex_ceiling = if has_remaining_lane_tex {
        MAX_EXPANDED_SAMPLED_TEXTURES.saturating_sub(16)
    } else {
        MAX_EXPANDED_SAMPLED_TEXTURES
    };
    // Check if every resolved site fits within `tex_ceiling`; if not, accept sites greedily in
    // deterministic order while respecting the ceiling.
    let mut accepted: Vec<(usize, Rc<IdxSource>, Vec<ResourceKey>)> = Vec::new();
    for (mimg_inst, src, keys) in resolved {
        let added = keys.iter().filter(|k| !distinct_tex.contains(k)).count();
        if distinct_tex.len() + added <= tex_ceiling {
            distinct_tex.extend(keys.iter().copied());
            accepted.push((mimg_inst, src, keys));
        }
    }
    if accepted.is_empty() {
        return;
    }

    let mut choice_ids: BTreeMap<ChoiceDedupKey, usize> = BTreeMap::new();
    for (mimg_inst, src, keys) in accepted {
        let dedup_key = match src.as_ref() {
            IdxSource::CbvLoad {
                load_inst,
                vaddr,
                base_sgpr,
                addr_const_off,
                stride_shift,
                ..
            } => ChoiceDedupKey::CbvLoad {
                load_inst: *load_inst,
                vaddr: *vaddr,
                base_sgpr: *base_sgpr,
                addr_const_off: *addr_const_off,
                stride_shift: *stride_shift,
            },
            IdxSource::Cndmask(l) => ChoiceDedupKey::Cndmask { final_inst: l.final_inst },
        };
        let choice_id = if let Some(&cid) = choice_ids.get(&dedup_key) {
            cid
        } else {
            let cid = analysis.choice_count;
            analysis.choice_count += 1;
            choice_ids.insert(dedup_key, cid);
            match src.as_ref() {
                IdxSource::CbvLoad {
                    load_inst,
                    vaddr,
                    base_sgpr,
                    addr_const_off,
                    stride_shift,
                    ..
                } => {
                    analysis.choice_def_writes.entry(*load_inst).or_default().push((
                        cid,
                        ChoiceWrite::LaneLayerFromVgpr {
                            vaddr: *vaddr,
                            base_sgpr: *base_sgpr,
                            addr_const_off: *addr_const_off,
                            stride_shift: *stride_shift,
                        },
                    ));
                }
                IdxSource::Cndmask(ladder) => {
                    for step in &ladder.steps {
                        analysis
                            .choice_def_writes
                            .entry(step.inst_idx)
                            .or_default()
                            .push((cid, step.write));
                    }
                }
            }
            cid
        };
        analysis.inst_tex_keys.remove(&mimg_inst);
        analysis.inst_tex_unresolved_reasons.remove(&mimg_inst);
        analysis
            .inst_tex_dispatches
            .insert(mimg_inst, StorageDispatch::BoundedIndexed { choice_id, keys });
    }
}
