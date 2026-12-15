//! Multi-arm CFG `OriginChoice` tracking, canonical origin normalization, `EXEC == 0` dead-edge
//! guard pruning, and lossless `StorageDispatch` resolution for `cfg_join_conflict` (#2419).
//!
//! 100% lossless and ABI-neutral:
//! * **Canonicalization:** Unifies equivalent `(stride, shift)`, effective right-shifted CBV masks
//!   (`mask & (u32::MAX >> bit_offset)`), `UserTable`/`MaskedUserSgpr`/`RootConstants` forms, and
//!   null/execz sentinels before CFG joins.
//! * **`EXEC == 0` Dead-Path Pruning:** Monotonic 1-bit `exec_is_zero` fact prunes dead bypass
//!   edges at `s_cbranch_execz`, `s_cbranch_execnz`, and `s_and*_saveexec` + `s_cbranch_scc0/scc1`.
//! * **Bounded Multi-Arm `ChoiceSidecarState`:** Interns `1..=8`-arm descriptor, pointer, and
//!   scaled-offset choice sets in a bounded `ChoicePool` (4-byte `ChoiceSlot` per SGPR) and
//!   resolves `cfg_join_conflict` `MIMG`/`MUBUF`/`MTBUF` consumers into `StorageDispatch`
//!   (`TwoWayChoice` / `BoundedIndexed`) or single unified keys with `ByDefInst` / `ByCselectScc`
//!   soundness verification.

use std::collections::{BTreeMap, BTreeSet};

use crate::convert::ShaderStage;
use crate::rdna2::{Rdna2Detail, Rdna2Instruction, sop2_src_pair_widths};
use crate::rdna2_cfg::{BlockId, BranchKind, ControlFlowGraph, Terminator};

use super::super::isa_helpers::{
    ChoiceWrite, DynamicHeapOrigin, ResourceKey, StorageBufOpKind, StorageDispatch,
    checked_descriptor_sgpr, checked_tracked_sgpr_reg, mimg_addr_layout, mtbuf_storage_op,
    mubuf_is_atomic, mubuf_storage_op, smem_load_dword_count, vopc_sdwab_sdst,
};
use super::super::origin_analysis_cbv2::{Cbv2DwordEntry, Cbv2HeapEntry, Cbv2Pool};
use super::super::origin_lattice::{
    AnalysisCollector, HeapOffset, MAX_TRACKED_SGPR, OriginState, SgprOrigin, TRACKED_SGPR_COUNT,
    decode_inline_u32_src, effective_heap_stride, is_const_zero, load_fits_in_heap_slot,
    load_fits_in_heap_slot_u32, record_def_alias, resolve_const_u32,
};
use super::super::types::{
    CbvDwordSource, CbvIndexedHeapSource, CbvRefSource, LaneIndexedHeapSource,
};
use super::super::unresolved_reason::join_unresolved_reason;
use super::origin_analysis_guard::{
    BlockGuard, GuardFacts, detect_block_guards, inst_preserves_scc,
};
use super::origin_analysis_lane::{LaneAuxState, WritelaneSpillMap};
use super::origin_step_helpers::CbvByteOffsetState;

pub(super) const MAX_ORIGIN_CHOICE_ARMS: usize = 8;
const MAX_CHOICE_POOL_ENTRIES: usize = 4096;
const GFX10_MAX_DESCRIPTOR_STRIDE_BYTES: u32 = 64;

// ---------------------------------------------------------------------------
// 1. Canonical Equivalent-Origin Normalization & Enhanced CFG Join
// ---------------------------------------------------------------------------

#[inline]
pub(super) const fn canonicalize_stride_shift(stride: u32, shift: u32) -> (u32, u32) {
    if stride == 0 && shift > 0 && shift < 32 {
        (1u32 << shift, shift)
    } else if stride > 1
        && stride.is_power_of_two()
        && (shift == 0 || (shift < 32 && (1u32 << shift) == stride))
    {
        (stride, stride.trailing_zeros())
    } else {
        (stride, shift)
    }
}

#[inline]
pub(super) const fn canonicalize_cbv_mask(bit_offset: u32, mask: u32) -> u32 {
    if bit_offset < 32 { mask & (u32::MAX >> bit_offset) } else { mask }
}

#[inline] fn canon_cbv_src(mut d: CbvDwordSource) -> CbvDwordSource { d.mask = canonicalize_cbv_mask(d.bit_offset, d.mask); d }
#[inline] fn canon_cbv_heap(mut h: CbvIndexedHeapSource) -> CbvIndexedHeapSource { (h.stride, h.shift) = canonicalize_stride_shift(h.stride, h.shift); h.mask = canonicalize_cbv_mask(h.bit_offset, h.mask); h }
#[inline] fn canon_lane_heap(mut h: LaneIndexedHeapSource) -> LaneIndexedHeapSource { (h.stride, h.shift) = canonicalize_stride_shift(h.stride, h.shift); h.window_base = h.window_base.map(canon_cbv_src); h }
#[inline] fn canon_dyn_heap(mut h: DynamicHeapOrigin) -> DynamicHeapOrigin { (h.stride, h.index_shift) = canonicalize_stride_shift(h.stride, h.index_shift); h }
#[inline] fn canon_cbv2_dword(mut e: Cbv2DwordEntry) -> Cbv2DwordEntry { e.mask = canonicalize_cbv_mask(e.bit_offset, e.mask); e.outer = canon_cbv_src(e.outer); e }
#[inline] fn canon_cbv2_heap(mut e: Cbv2HeapEntry) -> Cbv2HeapEntry { e.heap = canon_cbv_heap(e.heap); e.outer = canon_cbv_src(e.outer); e }
#[inline] fn lane_heap_compat(a: LaneIndexedHeapSource, b: LaneIndexedHeapSource) -> bool { a.shift == b.shift && a.stride == b.stride && a.window_base == b.window_base }

pub(super) fn canonicalize_origin(origin: SgprOrigin) -> SgprOrigin {
    use SgprOrigin::*;
    match origin {
        MaskedUserSgpr { user_sgpr, mask: u32::MAX } => UserTable { user_sgpr, byte_offset: 0 },
        ScaledUserSgpr { user_sgpr, stride, shift, byte_offset } => {
            let (stride, shift) = canonicalize_stride_shift(stride, shift);
            ScaledUserSgpr { user_sgpr, stride, shift, byte_offset }
        }
        DynamicHeapPtr(h) => DynamicHeapPtr(HeapOffset::with_offset(canon_dyn_heap(h.origin), h.slot_byte_offset)),
        DynamicHeapDesc { def_inst_idx, origin } => DynamicHeapDesc { def_inst_idx, origin: canon_dyn_heap(origin) },
        CbvDword { cbv, byte_offset, bit_offset, mask, index_offset } => CbvDword { cbv, byte_offset, bit_offset, mask: canonicalize_cbv_mask(bit_offset, mask), index_offset },
        ScaledCbvDword(h) => ScaledCbvDword(HeapOffset::with_offset(canon_cbv_heap(h.origin), h.slot_byte_offset)),
        CbvIndexedHeapPtr(h) => CbvIndexedHeapPtr(HeapOffset::with_offset(canon_cbv_heap(h.origin), h.slot_byte_offset)),
        CbvIndexedHeapDesc { def_inst_idx, origin, cbv2_dword_id } => CbvIndexedHeapDesc { def_inst_idx, origin: canon_cbv_heap(origin), cbv2_dword_id },
        LaneIndex { max_count, window_base } => LaneIndex { max_count, window_base: window_base.map(canon_cbv_src) },
        ScaledLaneIndex(h) => ScaledLaneIndex(HeapOffset::with_offset(canon_lane_heap(h.origin), h.slot_byte_offset)),
        LaneIndexedHeapPtr(h) => LaneIndexedHeapPtr(HeapOffset::with_offset(canon_lane_heap(h.origin), h.slot_byte_offset)),
        LaneIndexedHeapDesc { def_inst_idx, origin } => LaneIndexedHeapDesc { def_inst_idx, origin: canon_lane_heap(origin) },
        other => other,
    }
}

pub(super) fn try_join_canonical_pair(
    a: SgprOrigin,
    b: SgprOrigin,
    def_aliases: Option<&mut BTreeMap<usize, BTreeSet<usize>>>,
    cbv2_pool: Option<&Cbv2Pool>,
) -> Option<SgprOrigin> {
    use SgprOrigin::*;
    if a == b { return Some(a); }
    match (a, b) {
        (z, e @ (ExeczCbvDword { .. } | ExeczCbv2Dword { .. }))
        | (e @ (ExeczCbvDword { .. } | ExeczCbv2Dword { .. }), z) if is_const_zero(z) => return Some(e),
        (ExeczScratch, u @ UnshiftedOrShifted { .. })
        | (u @ UnshiftedOrShifted { .. }, ExeczScratch) => return Some(u),
        _ => {}
    }
    let (ca, cb) = (canonicalize_origin(a), canonicalize_origin(b));
    if ca == cb { return Some(ca); }

    for (lhs, rhs) in [(ca, cb), (cb, ca)] {
        if let CbvDword { cbv: CbvRefSource::RootConstants { user_sgpr: u2 }, byte_offset: 0, bit_offset: 0, mask: m2, index_offset: None } = rhs {
            if let UserTable { user_sgpr: u1, byte_offset: 0 } = lhs && u1 == u2 && m2 == u32::MAX { return Some(lhs); }
            if let MaskedUserSgpr { user_sgpr: u1, mask: m1 } = lhs && u1 == u2 && m1 == m2 { return Some(rhs); }
        }
        if let (
            ScaledUserSgpr { user_sgpr: u1, stride: st1, shift: sh1, byte_offset: bo1 },
            ScaledCbvDword(HeapOffset {
                origin: CbvIndexedHeapSource { cbv: CbvRefSource::RootConstants { user_sgpr: u2 }, byte_offset: 0, shift: sh2, bit_offset: 0, mask: u32::MAX, stride: st2, index_offset: None },
                slot_byte_offset: sbo2,
            }),
        ) = (lhs, rhs)
            && u1 == u2 && st1 == st2 && sh1 == sh2 && bo1 == u32::from(sbo2)
        {
            return Some(rhs);
        }
    }

    match (ca, cb) {
        (DynamicHeapDesc { def_inst_idx: d1, origin: h1 }, DynamicHeapDesc { def_inst_idx: d2, origin: h2 }) if h1 == h2 => {
            record_def_alias(def_aliases, d1, d2);
            Some(DynamicHeapDesc { def_inst_idx: d1.min(d2), origin: h1 })
        }
        (CbvIndexedHeapDesc { def_inst_idx: d1, origin: h1, cbv2_dword_id: c1 }, CbvIndexedHeapDesc { def_inst_idx: d2, origin: h2, cbv2_dword_id: c2 }) if h1 == h2 => {
            record_def_alias(def_aliases, d1, d2);
            Some(CbvIndexedHeapDesc { def_inst_idx: d1.min(d2), origin: h1, cbv2_dword_id: (c1 == c2).then_some(c1).flatten() })
        }
        (LaneIndex { max_count: m1, window_base: w1 }, LaneIndex { max_count: m2, window_base: w2 }) if w1 == w2 => {
            Some(LaneIndex { max_count: m1.zip(m2).map(|(x, y)| x.max(y)), window_base: w1 })
        }
        (ScaledLaneIndex(h1), ScaledLaneIndex(h2)) if h1.slot_byte_offset == h2.slot_byte_offset && lane_heap_compat(h1.origin, h2.origin) => {
            Some(ScaledLaneIndex(HeapOffset::with_offset(LaneIndexedHeapSource { max_count: h1.origin.max_count.max(h2.origin.max_count), ..h1.origin }, h1.slot_byte_offset)))
        }
        (LaneIndexedHeapPtr(h1), LaneIndexedHeapPtr(h2)) if h1.slot_byte_offset == h2.slot_byte_offset && lane_heap_compat(h1.origin, h2.origin) => {
            Some(LaneIndexedHeapPtr(HeapOffset::with_offset(LaneIndexedHeapSource { max_count: h1.origin.max_count.max(h2.origin.max_count), ..h1.origin }, h1.slot_byte_offset)))
        }
        (LaneIndexedHeapDesc { def_inst_idx: d1, origin: h1 }, LaneIndexedHeapDesc { def_inst_idx: d2, origin: h2 }) if lane_heap_compat(h1, h2) => {
            record_def_alias(def_aliases, d1, d2);
            Some(LaneIndexedHeapDesc { def_inst_idx: d1.min(d2), origin: LaneIndexedHeapSource { max_count: h1.max_count.max(h2.max_count), ..h1 } })
        }
        (Cbv2Dword { id: i1 }, Cbv2Dword { id: i2 }) if i1 != i2 => {
            let p = cbv2_pool?;
            (canon_cbv2_dword(p.dword(i1)?) == canon_cbv2_dword(p.dword(i2)?)).then_some(Cbv2Dword { id: i1.min(i2) })
        }
        (ScaledCbv2Dword { id: i1, slot_byte_offset: o1 }, ScaledCbv2Dword { id: i2, slot_byte_offset: o2 }) if i1 != i2 && o1 == o2 => {
            let p = cbv2_pool?;
            (canon_cbv2_heap(p.heap(i1)?) == canon_cbv2_heap(p.heap(i2)?)).then_some(ScaledCbv2Dword { id: i1.min(i2), slot_byte_offset: o1 })
        }
        (Cbv2IndexedHeapPtr { id: i1, slot_byte_offset: o1 }, Cbv2IndexedHeapPtr { id: i2, slot_byte_offset: o2 }) if i1 != i2 && o1 == o2 => {
            let p = cbv2_pool?;
            (canon_cbv2_heap(p.heap(i1)?) == canon_cbv2_heap(p.heap(i2)?)).then_some(Cbv2IndexedHeapPtr { id: i1.min(i2), slot_byte_offset: o1 })
        }
        (Cbv2IndexedHeapDesc { def_inst_idx: d1, id: i1 }, Cbv2IndexedHeapDesc { def_inst_idx: d2, id: i2 }) if i1 != i2 => {
            let p = cbv2_pool?;
            if canon_cbv2_heap(p.heap(i1)?) == canon_cbv2_heap(p.heap(i2)?) {
                record_def_alias(def_aliases, d1, d2);
                Some(Cbv2IndexedHeapDesc { def_inst_idx: d1.min(d2), id: i1.min(i2) })
            } else { None }
        }
        _ => None,
    }
}

pub(super) fn join_origin_state_canonical(
    existing: &mut OriginState,
    other: &OriginState,
    def_aliases: &mut BTreeMap<usize, BTreeSet<usize>>,
    divergent_def_aliases: &mut BTreeMap<usize, BTreeSet<usize>>,
    mut cbv2_pool: Option<&mut Cbv2Pool>,
) -> bool {
    let pool_ref = cbv2_pool.as_deref();
    let needs_patch = (0..TRACKED_SGPR_COUNT).any(|i| {
        existing.origins[i] != other.origins[i]
            && try_join_canonical_pair(existing.origins[i], other.origins[i], None, pool_ref).is_some()
    }) || (0..4).any(|w| {
        let mut bits = existing.vgpr_present_mask[w] | other.vgpr_present_mask[w];
        while bits != 0 {
            let idx = (w << 6) | (bits.trailing_zeros() as usize);
            bits &= bits - 1;
            if existing.vgpr_uniform_origins[idx] != other.vgpr_uniform_origins[idx]
                && try_join_canonical_pair(existing.vgpr_uniform_origins[idx], other.vgpr_uniform_origins[idx], None, pool_ref).is_some()
            {
                return true;
            }
        }
        false
    });
    if !needs_patch {
        return existing.join_from_with_pool(other, def_aliases, divergent_def_aliases, cbv2_pool);
    }
    let mut changed = false;
    let mut patched = other.clone();
    for i in 0..TRACKED_SGPR_COUNT {
        let (a, b) = (existing.origins[i], patched.origins[i]);
        if a != b && let Some(j) = try_join_canonical_pair(a, b, Some(def_aliases), cbv2_pool.as_deref()) {
            if j != a { existing.origins[i] = j; changed = true; }
            patched.origins[i] = j;
            let nr = join_unresolved_reason(existing.unknown_reasons[i], patched.unknown_reasons[i]);
            if nr != existing.unknown_reasons[i] { existing.unknown_reasons[i] = nr; changed = true; }
            patched.unknown_reasons[i] = nr;
        }
    }
    for w in 0..4 {
        let mut bits = existing.vgpr_present_mask[w] | patched.vgpr_present_mask[w];
        while bits != 0 {
            let b = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let idx = (w << 6) | b;
            let (oa, ob) = (existing.vgpr_uniform_origins[idx], patched.vgpr_uniform_origins[idx]);
            if oa != ob && let Some(j) = try_join_canonical_pair(oa, ob, Some(def_aliases), cbv2_pool.as_deref()) {
                if j != oa {
                    existing.vgpr_uniform_origins[idx] = j;
                    if j != SgprOrigin::Unwritten { existing.vgpr_present_mask[w] |= 1u64 << b; } else { existing.vgpr_present_mask[w] &= !(1u64 << b); }
                    changed = true;
                }
                patched.vgpr_uniform_origins[idx] = j;
            }
        }
    }
    let rest = existing.join_from_with_pool(&patched, def_aliases, divergent_def_aliases, cbv2_pool.as_deref_mut());
    changed || rest
}

pub(super) fn recover_canonical_cselect_post_step(
    pre_origins: &[SgprOrigin; TRACKED_SGPR_COUNT],
    state: &mut OriginState,
    inst: &Rdna2Instruction,
    mut def_aliases: Option<&mut BTreeMap<usize, BTreeSet<usize>>>,
    cbv2_pool: &Cbv2Pool,
) {
    let Rdna2Detail::Sop2 { op: op @ (0x0A | 0x0B), sdst, ssrc0, ssrc1, .. } = &inst.detail else { return };
    for lane in 0..if *op == 0x0B { 2u8 } else { 1u8 } {
        let Some(dst) = checked_tracked_sgpr_reg(*sdst, lane) else { continue };
        if !matches!(state.sgpr_origin(dst), SgprOrigin::Unknown | SgprOrigin::DivergentDesc { .. }) { continue; }
        let (Some(r0), Some(r1)) = (checked_tracked_sgpr_reg(*ssrc0, lane), checked_tracked_sgpr_reg(*ssrc1, lane)) else { continue };
        if let Some(j) = try_join_canonical_pair(
            pre_origins[usize::from(r0)],
            pre_origins[usize::from(r1)],
            def_aliases.as_deref_mut(),
            Some(cbv2_pool),
        ) && !matches!(j, SgprOrigin::Unknown | SgprOrigin::Unwritten)
        {
            let saved_bound = state.sgpr_bound(dst);
            state.set_sgpr_origin(dst, j);
            if saved_bound > 0 {
                state.set_sgpr_bound(dst, saved_bound);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. EXEC == 0 Dead-Path Guard Pruning & Edge/Join Orchestration
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ExecZeroGuardKind { ExeczBranch, ExecnzBranch, SccFromAndExecBranch { branch_on_scc1: bool } }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MergedBlockGuard {
    pub(super) target: BlockId,
    pub(super) fallthrough: BlockId,
    pub(super) base: Option<BlockGuard>,
    pub(super) exec_zero: Option<ExecZeroGuardKind>,
    pub(super) slot: usize,
}

impl MergedBlockGuard {
    #[inline]
    pub(super) fn eval_branch_taken(&self, pred_exit: &OriginState, pred_facts: &GuardFacts, pred_exec_zero: bool) -> Option<bool> {
        if let Some(b) = self.base && let Some(t) = b.eval_branch_taken(pred_exit, pred_facts) { return Some(t); }
        pred_exec_zero.then_some(self.exec_zero).flatten().map(|ez| match ez {
            ExecZeroGuardKind::ExeczBranch => true,
            ExecZeroGuardKind::ExecnzBranch => false,
            ExecZeroGuardKind::SccFromAndExecBranch { branch_on_scc1 } => !branch_on_scc1,
        })
    }
}

#[inline]
pub(super) fn step_exec_zero(exec_zero: bool, inst: &Rdna2Instruction, is_wave32: bool) -> bool {
    if inst.truncated { return false; }
    match &inst.detail {
        Rdna2Detail::Sop1 { op, sdst, ssrc0, literal } => {
            if *sdst == 126 || *sdst == 127 {
                return *sdst == 126 && (*ssrc0 == 128 || (*ssrc0 == 255 && *literal == Some(0))) && (*op == 0x04 || (*op == 0x03 && is_wave32));
            }
            if matches!(*op, 0x24 | 0x28 | 0x3C | 0x40) { return exec_zero; }
            !matches!(*op, 0x24..=0x2B | 0x37 | 0x38 | 0x3C..=0x45) && exec_zero
        }
        Rdna2Detail::Sop2 { op, sdst, ssrc0, ssrc1, .. } if *sdst == 126 || *sdst == 127 => {
            exec_zero && *sdst == 126
                && ((matches!(*op, 0x0E | 0x0F) && (*ssrc0 == 126 || *ssrc1 == 126)) || (matches!(*op, 0x14 | 0x15) && *ssrc0 == 126))
        }
        Rdna2Detail::Sopk { sdst, .. } if *sdst == 126 || *sdst == 127 => false,
        Rdna2Detail::Unknown { .. } => false,
        _ => exec_zero,
    }
}

#[inline]
pub(super) fn edge_exec_zero(exit_exec_zero: bool, terminator: Terminator, succ: BlockId) -> bool {
    match terminator {
        Terminator::CondBranch { kind: BranchKind::Execz, target, fallthrough } if target != fallthrough => {
            if succ == target { true } else if succ == fallthrough { false } else { exit_exec_zero }
        }
        Terminator::CondBranch { kind: BranchKind::Execnz, target, fallthrough } if target != fallthrough => {
            if succ == fallthrough { true } else if succ == target { false } else { exit_exec_zero }
        }
        _ => exit_exec_zero,
    }
}

fn detect_exec_zero_guard(slice: &[Rdna2Instruction], kind: BranchKind, is_wave32: bool) -> Option<ExecZeroGuardKind> {
    let body = slice.get(..slice.len().saturating_sub(1))?;
    match kind {
        BranchKind::Execz => body.iter().all(|i| step_exec_zero(true, i, is_wave32)).then_some(ExecZeroGuardKind::ExeczBranch),
        BranchKind::Execnz => body.iter().all(|i| step_exec_zero(true, i, is_wave32)).then_some(ExecZeroGuardKind::ExecnzBranch),
        BranchKind::Scc0 | BranchKind::Scc1 => {
            let idx = (0..body.len()).rev().find(|&i| body[i].truncated || !inst_preserves_scc(&body[i]))?;
            if body[idx].truncated || !body[..idx].iter().all(|i| step_exec_zero(true, i, is_wave32)) { return None; }
            let forces_scc0 = match &body[idx].detail {
                Rdna2Detail::Sop1 { op: 0x24 | 0x28 | 0x3C | 0x40, .. } => true,
                Rdna2Detail::Sop2 { op: 0x0E | 0x0F, ssrc0, ssrc1, .. } => *ssrc0 == 126 || *ssrc1 == 126,
                Rdna2Detail::Sop2 { op: 0x14 | 0x15, ssrc0, .. } => *ssrc0 == 126,
                _ => false,
            };
            forces_scc0.then_some(ExecZeroGuardKind::SccFromAndExecBranch { branch_on_scc1: kind == BranchKind::Scc1 })
        }
        _ => None,
    }
}

pub(super) fn detect_merged_block_guards(cfg: &ControlFlowGraph, active: &[Rdna2Instruction], pred_counts: &[usize], is_wave32: bool) -> (Vec<Option<MergedBlockGuard>>, usize) {
    let (base_guards, _) = detect_block_guards(cfg, active, pred_counts);
    let mut merged = vec![None; cfg.blocks.len()];
    let mut slot_count = 0usize;
    for (bid, block) in cfg.blocks.iter().enumerate() {
        if block.synthetic_exit || pred_counts.get(bid).copied().unwrap_or(0) < 2 || block.instr_range.is_empty() { continue; }
        let Terminator::CondBranch { kind, target, fallthrough } = block.terminator else { continue };
        if target == fallthrough { continue; }
        let (base, exec_zero) = (base_guards.get(bid).copied().flatten(), detect_exec_zero_guard(&active[block.instr_range.clone()], kind, is_wave32));
        if base.is_some() || exec_zero.is_some() {
            merged[bid] = Some(MergedBlockGuard { target, fallthrough, base, exec_zero, slot: slot_count });
            slot_count += 1;
        }
    }
    (merged, slot_count)
}

pub(super) fn build_edge_state(
    src_state: &OriginState,
    src_aux: &mut LaneAuxState,
    cbv2_pool: &mut Cbv2Pool,
    spill_map: &WritelaneSpillMap,
    is_execz_merge: bool,
    bound_override: Option<(u8, u8)>,
) -> Option<OriginState> {
    if !is_execz_merge && bound_override.is_none() { return None; }
    let mut edge_state = src_state.clone();
    if is_execz_merge {
        let mut mark_execz = |orig: &mut SgprOrigin| match *orig {
            SgprOrigin::Unknown => *orig = SgprOrigin::ExeczScratch,
            SgprOrigin::CbvDword { cbv, byte_offset, bit_offset, mask, index_offset } => {
                let d = CbvDwordSource { cbv, byte_offset, bit_offset, mask, index_offset };
                *orig = cbv2_pool.intern_cbv1_dword(d).map_or(SgprOrigin::ExeczScratch, |id| SgprOrigin::ExeczCbvDword { id });
            }
            SgprOrigin::Cbv2Dword { id } => *orig = SgprOrigin::ExeczCbv2Dword { id },
            _ => {}
        };
        for orig in &mut edge_state.origins { mark_execz(orig); }
        for w in 0..4 {
            let mut bits = edge_state.vgpr_present_mask[w];
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                mark_execz(&mut edge_state.vgpr_uniform_origins[(w << 6) | b]);
            }
        }
        for orig in edge_state.lane_origins.values_mut() { mark_execz(orig); }
        src_aux.mark_execz_scratch(&edge_state, spill_map);
    }
    if let Some((reg, max_e)) = bound_override {
        let prev = edge_state.sgpr_bound(reg);
        edge_state.set_sgpr_bound(reg, if prev == 0 { max_e } else { prev.min(max_e) });
    }
    Some(edge_state)
}

pub(super) type GuardBranchSnapshot = (OriginState, LaneAuxState, CbvByteOffsetState, GuardFacts, bool, ChoiceSidecarState);

#[allow(clippy::too_many_arguments)]
pub(super) fn join_guard_snapshot(
    slot: &mut Option<GuardBranchSnapshot>,
    edge_state: &OriginState,
    src_aux: LaneAuxState,
    src_cbv_off: CbvByteOffsetState,
    src_facts: GuardFacts,
    src_exec_zero: bool,
    src_choice: &ChoiceSidecarState,
    def_aliases: &mut BTreeMap<usize, BTreeSet<usize>>,
    divergent_def_aliases: &mut BTreeMap<usize, BTreeSet<usize>>,
    cbv2_pool: &mut Cbv2Pool,
    choice_pool: &mut ChoicePool,
) -> bool {
    match slot {
        None => { *slot = Some((edge_state.clone(), src_aux, src_cbv_off, src_facts, src_exec_zero, *src_choice)); true }
        Some((ex_s, ex_a, ex_c, ex_f, ex_ez, ex_ch)) => {
            let a_chg = ex_a.join_from(&ex_s.origins, &src_aux, &edge_state.origins);
            let c_chg = ex_c.join_from(&ex_s.origins, &src_cbv_off, &edge_state.origins);
            let f_chg = ex_f.join_from(&src_facts);
            let ez_next = *ex_ez && src_exec_zero;
            let ez_chg = ez_next != *ex_ez;
            *ex_ez = ez_next;
            let ch_chg = ex_ch.join_from(&ex_s.origins, src_choice, &edge_state.origins, choice_pool);
            let s_chg = join_origin_state_canonical(ex_s, edge_state, def_aliases, divergent_def_aliases, Some(cbv2_pool));
            a_chg || c_chg || f_chg || ez_chg || ch_chg || s_chg
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Bounded Multi-Arm ChoiceSidecarState & ChoicePool
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum ChoiceSelectorKind { ByDefInst, ByCselectScc { select_inst_idx: usize } }

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ChoiceArm<T: Copy> { pub(super) target: T, pub(super) sel_def: usize, pub(super) load_inst: usize }

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ChoiceSet<T: Copy> {
    pub(super) selector: ChoiceSelectorKind,
    pub(super) origin_reg: u8,
    pub(super) aliased_from_reg: Option<u8>,
    pub(super) len: u8,
    pub(super) arms: [ChoiceArm<T>; MAX_ORIGIN_CHOICE_ARMS],
}

impl<T: Copy + Ord> ChoiceSet<T> {
    #[inline]
    fn single(selector: ChoiceSelectorKind, origin_reg: u8, target: T, sel_def: usize, load_inst: usize) -> Self {
        Self { selector, origin_reg, aliased_from_reg: None, len: 1, arms: [ChoiceArm { target, sel_def, load_inst }; MAX_ORIGIN_CHOICE_ARMS] }
    }

    #[inline]
    fn cselect_pair(select_inst_idx: usize, origin_reg: u8, arm0: ChoiceArm<T>, arm1: ChoiceArm<T>) -> Self {
        let mut arms = [arm0; MAX_ORIGIN_CHOICE_ARMS];
        arms[1] = arm1;
        Self { selector: ChoiceSelectorKind::ByCselectScc { select_inst_idx }, origin_reg, aliased_from_reg: None, len: 2, arms }
    }

    #[inline] pub(super) fn slice(&self) -> &[ChoiceArm<T>] { &self.arms[..usize::from(self.len)] }

    fn join(a: Self, b: Self, sel_aliases: &mut BTreeMap<usize, BTreeSet<usize>>, load_aliases: &mut BTreeMap<usize, BTreeSet<usize>>) -> Option<Self> {
        if a == b { return Some(a); }
        match (a.selector, b.selector) {
            (ChoiceSelectorKind::ByCselectScc { select_inst_idx: s1 }, ChoiceSelectorKind::ByCselectScc { select_inst_idx: s2 })
                if s1 == s2 && a.len == 2 && b.len == 2 && a.arms[0].target == b.arms[0].target && a.arms[1].target == b.arms[1].target =>
            {
                let mut out = a;
                for k in 0..2 {
                    record_def_alias(Some(load_aliases), a.arms[k].load_inst, b.arms[k].load_inst);
                    out.arms[k].load_inst = a.arms[k].load_inst.min(b.arms[k].load_inst);
                }
                out.aliased_from_reg = a.aliased_from_reg.or(b.aliased_from_reg);
                Some(out)
            }
            (ChoiceSelectorKind::ByDefInst, ChoiceSelectorKind::ByDefInst)
                if a.origin_reg == b.origin_reg && a.aliased_from_reg.is_none() && b.aliased_from_reg.is_none() =>
            {
                let mut out = a;
                for arm_b in b.slice() {
                    if let Some(ex) = out.arms[..usize::from(out.len)].iter_mut().find(|x| x.target == arm_b.target) {
                        // A pre-merge lifted `sel_def != load_inst` refines an earlier iteration's
                        // single-arm unlifted `sel_def == load_inst` on the exact same `load_inst`;
                        // never alias the shared `load_inst` into `sel_aliases`.
                        if ex.load_inst == arm_b.load_inst && (ex.sel_def == ex.load_inst) != (arm_b.sel_def == arm_b.load_inst) {
                            if ex.sel_def == ex.load_inst { ex.sel_def = arm_b.sel_def; }
                        } else {
                            record_def_alias(Some(sel_aliases), ex.sel_def, arm_b.sel_def);
                            ex.sel_def = ex.sel_def.min(arm_b.sel_def);
                            record_def_alias(Some(load_aliases), ex.load_inst, arm_b.load_inst);
                            ex.load_inst = ex.load_inst.min(arm_b.load_inst);
                        }
                    } else if usize::from(out.len) < MAX_ORIGIN_CHOICE_ARMS {
                        out.arms[usize::from(out.len)] = *arm_b;
                        out.len += 1;
                    } else { return None; }
                }
                let n = usize::from(out.len);
                for i in 0..n {
                    for j in (i + 1)..n { if out.arms[i].sel_def == out.arms[j].sel_def { return None; } }
                }
                out.arms[..n].sort_unstable_by_key(|arm| arm.target);
                let pad = out.arms[0];
                out.arms[n..].fill(pad);
                Some(out)
            }
            _ => None,
        }
    }
}

#[inline]
const fn is_valid_gfx10_heap_stride(eff: u32) -> bool { eff >= 16 && eff <= GFX10_MAX_DESCRIPTOR_STRIDE_BYTES }

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum HeapTarget { Cbv(CbvIndexedHeapSource), Cbv2(u16), Lane(LaneIndexedHeapSource), LaneCbv2(u16) }

impl HeapTarget {
    fn lift_smem_load(self, sbo: u8, raw_off: i32, count: u8, cbv2_pool: &Cbv2Pool) -> Option<ResourceKey> {
        let (eff, key) = match self {
            Self::Cbv(o) => (effective_heap_stride(o.stride, o.shift), ResourceKey::CbvIndexedResourceHeap(o)),
            Self::Cbv2(id) => { let e = cbv2_pool.heap(id)?; (effective_heap_stride(e.heap.stride, e.heap.shift), e.to_resource_key(false)) }
            Self::Lane(o) => (effective_heap_stride(o.stride, o.shift), ResourceKey::LaneIndexedResourceHeap(o)),
            Self::LaneCbv2(id) => { let e = cbv2_pool.lane_heap(id)?; (effective_heap_stride(e.heap.stride, e.heap.shift), e.to_resource_key(false)) }
        };
        (is_valid_gfx10_heap_stride(eff) && load_fits_in_heap_slot(sbo, raw_off, count, eff)).then_some(key)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum PtrChoiceTarget {
    Table { user_sgpr: u32, byte_offset: i32 },
    Dynamic { origin: DynamicHeapOrigin, slot_byte_offset: u8 },
    Heap { target: HeapTarget, slot_byte_offset: u8 },
}

impl PtrChoiceTarget {
    fn from_origin(origin: SgprOrigin) -> Option<Self> {
        match canonicalize_origin(origin) {
            SgprOrigin::UserTable { user_sgpr, byte_offset } if byte_offset >= 0 && byte_offset % 4 == 0 => Some(Self::Table { user_sgpr, byte_offset }),
            SgprOrigin::DynamicHeapPtr(h) => Some(Self::Dynamic { origin: h.origin, slot_byte_offset: h.slot_byte_offset }),
            SgprOrigin::CbvIndexedHeapPtr(h) => Some(Self::Heap { target: HeapTarget::Cbv(h.origin), slot_byte_offset: h.slot_byte_offset }),
            SgprOrigin::Cbv2IndexedHeapPtr { id, slot_byte_offset } => Some(Self::Heap { target: HeapTarget::Cbv2(id), slot_byte_offset }),
            SgprOrigin::LaneIndexedHeapPtr(h) => Some(Self::Heap { target: HeapTarget::Lane(h.origin), slot_byte_offset: h.slot_byte_offset }),
            SgprOrigin::LaneIndexedHeapPtrWithCbv2 { id, slot_byte_offset } => Some(Self::Heap { target: HeapTarget::LaneCbv2(id), slot_byte_offset }),
            _ => None,
        }
    }

    fn lift_smem_load(self, raw_off: i32, count: u8, cbv2_pool: &Cbv2Pool) -> Option<ResourceKey> {
        match self {
            Self::Table { user_sgpr, byte_offset } => {
                let total = byte_offset.checked_add(raw_off)?;
                (total >= 0 && total % 32 == 0).then_some(ResourceKey::Table { user_sgpr, table_byte_offset: total as u32 })
            }
            Self::Dynamic { origin, slot_byte_offset } => {
                let eff = effective_heap_stride(origin.stride, origin.index_shift);
                (is_valid_gfx10_heap_stride(eff) && load_fits_in_heap_slot(slot_byte_offset, raw_off, count, eff))
                    .then_some(ResourceKey::ResourceHeap { base_user_sgpr: origin.base_user_sgpr, stride: eff, index_user_sgpr: origin.index_user_sgpr, index_shift: origin.index_shift })
            }
            Self::Heap { target, slot_byte_offset } => target.lift_smem_load(slot_byte_offset, raw_off, count, cbv2_pool),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum OffsetChoiceTarget {
    ScaledUser { user_sgpr: u32, stride: u32, shift: u32, byte_offset: u32 },
    Heap { target: HeapTarget, slot_byte_offset: u8 },
}

impl OffsetChoiceTarget {
    fn from_origin(origin: SgprOrigin) -> Option<Self> {
        match canonicalize_origin(origin) {
            SgprOrigin::ScaledUserSgpr { user_sgpr, stride, shift, byte_offset } => Some(Self::ScaledUser { user_sgpr, stride, shift, byte_offset }),
            SgprOrigin::ScaledCbvDword(h) => Some(Self::Heap { target: HeapTarget::Cbv(h.origin), slot_byte_offset: h.slot_byte_offset }),
            SgprOrigin::ScaledCbv2Dword { id, slot_byte_offset } => Some(Self::Heap { target: HeapTarget::Cbv2(id), slot_byte_offset }),
            SgprOrigin::ScaledLaneIndex(h) => Some(Self::Heap { target: HeapTarget::Lane(h.origin), slot_byte_offset: h.slot_byte_offset }),
            SgprOrigin::ScaledLaneIndexWithCbv2 { id, slot_byte_offset } => Some(Self::Heap { target: HeapTarget::LaneCbv2(id), slot_byte_offset }),
            _ => None,
        }
    }

    fn lift_smem_load(self, base_user_sgpr: u32, raw_off: i32, count: u8, cbv2_pool: &Cbv2Pool) -> Option<ResourceKey> {
        match self {
            Self::ScaledUser { user_sgpr, stride, shift, byte_offset } => {
                let eff = effective_heap_stride(stride, shift);
                (is_valid_gfx10_heap_stride(eff) && load_fits_in_heap_slot_u32(byte_offset, raw_off, count, eff))
                    .then_some(ResourceKey::ResourceHeap { base_user_sgpr, stride: eff, index_user_sgpr: user_sgpr, index_shift: shift })
            }
            Self::Heap { target, slot_byte_offset } => target.lift_smem_load(slot_byte_offset, raw_off, count, cbv2_pool),
        }
    }

    fn to_ptr_target(self, base_user_sgpr: u32) -> Option<PtrChoiceTarget> {
        match self {
            Self::ScaledUser { user_sgpr, stride, shift, byte_offset } => {
                let eff = effective_heap_stride(stride, shift);
                let sbo = u8::try_from(byte_offset).ok()?;
                (is_valid_gfx10_heap_stride(eff) && u32::from(sbo) < eff.min(32) && sbo % 4 == 0).then_some(PtrChoiceTarget::Dynamic {
                    origin: DynamicHeapOrigin { base_user_sgpr, stride: eff, index_user_sgpr: user_sgpr, index_shift: shift },
                    slot_byte_offset: sbo,
                })
            }
            Self::Heap { target, slot_byte_offset } => Some(PtrChoiceTarget::Heap { target, slot_byte_offset }),
        }
    }
}

#[derive(Default)]
pub(super) struct ChoicePool {
    descs: Vec<ChoiceSet<ResourceKey>>,
    desc_map: BTreeMap<ChoiceSet<ResourceKey>, u16>,
    ptrs: Vec<ChoiceSet<PtrChoiceTarget>>,
    ptr_map: BTreeMap<ChoiceSet<PtrChoiceTarget>, u16>,
    offsets: Vec<ChoiceSet<OffsetChoiceTarget>>,
    offset_map: BTreeMap<ChoiceSet<OffsetChoiceTarget>, u16>,
    sel_def_aliases: BTreeMap<usize, BTreeSet<usize>>,
    load_def_aliases: BTreeMap<usize, BTreeSet<usize>>,
}

fn intern_choice<T: Copy + Ord>(vec: &mut Vec<ChoiceSet<T>>, map: &mut BTreeMap<ChoiceSet<T>, u16>, val: ChoiceSet<T>) -> Option<u16> {
    if let Some(&id) = map.get(&val) { return Some(id); }
    if vec.len() >= MAX_CHOICE_POOL_ENTRIES { return None; }
    let id = u16::try_from(vec.len()).ok()?;
    vec.push(val);
    map.insert(val, id);
    Some(id)
}

impl ChoicePool {
    #[inline] fn intern_desc(&mut self, s: ChoiceSet<ResourceKey>) -> Option<u16> { intern_choice(&mut self.descs, &mut self.desc_map, s) }
    #[inline] pub(super) fn desc(&self, id: u16) -> Option<ChoiceSet<ResourceKey>> { self.descs.get(usize::from(id)).copied() }
    #[inline] fn intern_ptr(&mut self, s: ChoiceSet<PtrChoiceTarget>) -> Option<u16> { intern_choice(&mut self.ptrs, &mut self.ptr_map, s) }
    #[inline] fn ptr(&self, id: u16) -> Option<ChoiceSet<PtrChoiceTarget>> { self.ptrs.get(usize::from(id)).copied() }
    #[inline] fn intern_offset(&mut self, s: ChoiceSet<OffsetChoiceTarget>) -> Option<u16> { intern_choice(&mut self.offsets, &mut self.offset_map, s) }
    #[inline] fn offset(&self, id: u16) -> Option<ChoiceSet<OffsetChoiceTarget>> { self.offsets.get(usize::from(id)).copied() }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ChoiceSlot { Bottom, Desc(u16), Ptr(u16), Offset(u16), Top }

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct ChoiceSidecarState { non_bottom_mask: u128, slots: [ChoiceSlot; TRACKED_SGPR_COUNT] }

impl Default for ChoiceSidecarState {
    fn default() -> Self { Self { non_bottom_mask: 0, slots: [ChoiceSlot::Bottom; TRACKED_SGPR_COUNT] } }
}

#[inline]
fn is_choice_transparent_origin(o: SgprOrigin) -> bool {
    matches!(o, SgprOrigin::Unwritten | SgprOrigin::ExeczScratch | SgprOrigin::ExeczCbvDword { .. } | SgprOrigin::ExeczCbv2Dword { .. }) || is_const_zero(o)
}

#[inline]
fn desc_resource_key_from_origin(origin: SgprOrigin, cbv2_pool: &Cbv2Pool) -> Option<(ResourceKey, usize)> {
    match canonicalize_origin(origin) {
        SgprOrigin::TableDesc { def_inst_idx, user_sgpr, table_byte_offset, addr_offset: 0, .. }
            if table_byte_offset % 32 == 0 => Some((ResourceKey::Table { user_sgpr, table_byte_offset }, def_inst_idx)),
        SgprOrigin::DynamicHeapDesc { def_inst_idx, origin } => {
            let eff = effective_heap_stride(origin.stride, origin.index_shift);
            is_valid_gfx10_heap_stride(eff).then_some((ResourceKey::ResourceHeap { base_user_sgpr: origin.base_user_sgpr, stride: eff, index_user_sgpr: origin.index_user_sgpr, index_shift: origin.index_shift }, def_inst_idx))
        }
        SgprOrigin::CbvIndexedHeapDesc { def_inst_idx, origin, .. } => is_valid_gfx10_heap_stride(effective_heap_stride(origin.stride, origin.shift)).then_some((ResourceKey::CbvIndexedResourceHeap(origin), def_inst_idx)),
        SgprOrigin::Cbv2IndexedHeapDesc { def_inst_idx, id } => cbv2_pool.heap(id).and_then(|e| is_valid_gfx10_heap_stride(effective_heap_stride(e.heap.stride, e.heap.shift)).then(|| (e.to_resource_key(false), def_inst_idx))),
        SgprOrigin::LaneIndexedHeapDesc { def_inst_idx, origin } => is_valid_gfx10_heap_stride(effective_heap_stride(origin.stride, origin.shift)).then_some((ResourceKey::LaneIndexedResourceHeap(origin), def_inst_idx)),
        SgprOrigin::LaneIndexedHeapDescWithCbv2 { def_inst_idx, id } => cbv2_pool.lane_heap(id).and_then(|e| is_valid_gfx10_heap_stride(effective_heap_stride(e.heap.stride, e.heap.shift)).then(|| (e.to_resource_key(false), def_inst_idx))),
        _ => None,
    }
}

fn written_sgpr_mask_for_choice(inst: &Rdna2Instruction, is_wave32: bool) -> u128 {
    let bit = |r: u8| -> u128 { if r <= MAX_TRACKED_SGPR { 1u128 << r } else { 0 } };
    let range = |b: u8, c: u8| -> u128 { (0..c).fold(0u128, |m, k| b.checked_add(k).map_or(m, |r| m | bit(r))) };
    let wave_mask = |s: u8| if !is_wave32 && s % 2 == 0 { range(s, 2) } else { bit(s) };
    match &inst.detail {
        Rdna2Detail::Sop1 { op, sdst, .. } => match *op {
            0x30 | 0x31 | 0x49 => u128::MAX,
            0x20 | 0x22 => 0,
            0x04 | 0x06 | 0x08 | 0x0A | 0x0C | 0x1C | 0x1E | 0x24..=0x2B | 0x2F | 0x37 | 0x38 => range(*sdst, 2),
            _ => bit(*sdst),
        },
        Rdna2Detail::Sopk { op, sdst, .. } => match *op {
            0x01 | 0x03..=0x0E | 0x12 | 0x13 | 0x15 | 0x17..=0x1A => 0,
            0x16 => range(*sdst, 2),
            _ => bit(*sdst),
        },
        Rdna2Detail::Sop2 { op, sdst, .. } => if sop2_src_pair_widths(*op).0 || *op == 0x25 { range(*sdst, 2) } else { bit(*sdst) },
        Rdna2Detail::Smem { op, sdata, .. } => smem_load_dword_count(*op).map_or(0, |c| range(*sdata, c)),
        Rdna2Detail::Vop1 { op: 0x02, vdst, .. } => bit(*vdst & 0x7F),
        Rdna2Detail::Vop2 { op: 0x25..=0x2B, .. } => range(106, 2),
        Rdna2Detail::Vopc { op, src0, literal, .. } if (*op & 0x10) == 0 => wave_mask(vopc_sdwab_sdst(*op, *src0, *literal).unwrap_or(106)),
        Rdna2Detail::Vop3 { op, vdst, sdst, .. } => {
            let mut m = sdst.map_or(0, |sd| wave_mask(sd & 0x7F));
            if *op <= 0xFF && (*op & 0x10) == 0 { m |= wave_mask(*vdst & 0x7F); } else if matches!(*op, 0x182 | 0x360) { m |= bit(*vdst & 0x7F); }
            m
        }
        Rdna2Detail::Unknown { .. } => u128::MAX,
        _ => 0,
    }
}

fn lift_choice_set<T: Copy + Ord, U: Copy + Ord>(src: ChoiceSet<T>, dst_reg: u8, load_inst: usize, mut map_arm: impl FnMut(T) -> Option<U>) -> Option<ChoiceSet<U>> {
    if src.len == 0 || src.aliased_from_reg.is_some() { return None; }
    let mut arms = [ChoiceArm { target: map_arm(src.arms[0].target)?, sel_def: src.arms[0].sel_def, load_inst }; MAX_ORIGIN_CHOICE_ARMS];
    let mut len = 1usize;
    for arm in &src.slice()[1..] {
        let u = map_arm(arm.target)?;
        if matches!(src.selector, ChoiceSelectorKind::ByDefInst) {
            if arms[..len].iter().any(|x| x.target == u) { continue; }
            if arms[..len].iter().any(|x| x.sel_def == arm.sel_def) { return None; }
        }
        arms[len] = ChoiceArm { target: u, sel_def: arm.sel_def, load_inst };
        len += 1;
    }
    if matches!(src.selector, ChoiceSelectorKind::ByDefInst) { arms[..len].sort_unstable_by_key(|a| a.target); }
    let pad = arms[0];
    arms[len..].fill(pad);
    Some(ChoiceSet { selector: src.selector, origin_reg: dst_reg, aliased_from_reg: None, len: len as u8, arms })
}

impl ChoiceSidecarState {
    pub(super) fn initial(entry_state: &OriginState) -> Self {
        let mut out = Self::default();
        for r in 0..TRACKED_SGPR_COUNT {
            if !is_choice_transparent_origin(entry_state.origins[r]) { out.set(r as u8, ChoiceSlot::Top); }
        }
        out
    }

    #[inline] pub(super) fn get(&self, reg: u8) -> ChoiceSlot { self.slots.get(usize::from(reg)).copied().unwrap_or(ChoiceSlot::Top) }

    #[inline]
    fn set(&mut self, reg: u8, slot: ChoiceSlot) {
        if reg <= MAX_TRACKED_SGPR {
            self.slots[usize::from(reg)] = slot;
            if slot == ChoiceSlot::Bottom { self.non_bottom_mask &= !(1u128 << reg); } else { self.non_bottom_mask |= 1u128 << reg; }
        }
    }

    fn invalidate_aliases_of(&mut self, written_mask: u128, pool: &ChoicePool) {
        let mut mask = self.non_bottom_mask;
        while mask != 0 {
            let r = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if r >= TRACKED_SGPR_COUNT { break; }
            let aliased = match self.slots[r] {
                ChoiceSlot::Desc(id) => pool.desc(id).and_then(|s| s.aliased_from_reg),
                ChoiceSlot::Ptr(id) => pool.ptr(id).and_then(|s| s.aliased_from_reg),
                ChoiceSlot::Offset(id) => pool.offset(id).and_then(|s| s.aliased_from_reg),
                ChoiceSlot::Bottom | ChoiceSlot::Top => None,
            };
            if let Some(src_r) = aliased && src_r <= MAX_TRACKED_SGPR && ((written_mask >> src_r) & 1) != 0 {
                self.set(r as u8, ChoiceSlot::Top);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_inst(
        &mut self,
        pre_origins: &[SgprOrigin; TRACKED_SGPR_COUNT],
        post_state: &OriginState,
        cbv2_pool: &Cbv2Pool,
        pool: &mut ChoicePool,
        inst_idx: usize,
        inst: &Rdna2Instruction,
        is_wave32: bool,
    ) {
        if inst.truncated { return; }
        let written = written_sgpr_mask_for_choice(inst, is_wave32);
        if written == 0 { return; }
        self.invalidate_aliases_of(written, pool);
        let fallback = |post: SgprOrigin| if is_choice_transparent_origin(post) { ChoiceSlot::Bottom } else { ChoiceSlot::Top };

        match &inst.detail {
            Rdna2Detail::Smem { op: op @ (0x02 | 0x03 | 0x04), sdata, sbase, soffset, offset, .. } => {
                let count = smem_load_dword_count(*op).unwrap_or(0);
                let sbase_sgpr = checked_descriptor_sgpr(*sbase, 2);
                let const_soff = if *soffset == 0x7D { Some(0i32) } else { resolve_const_u32(*soffset, None, pre_origins).map(|v| v as i32) };
                let resolved = if let Some((key, d)) = desc_resource_key_from_origin(post_state.sgpr_origin(*sdata), cbv2_pool) && d == inst_idx {
                    pool.intern_desc(ChoiceSet::single(ChoiceSelectorKind::ByDefInst, *sdata, key, inst_idx, inst_idx)).map(ChoiceSlot::Desc)
                } else if let Some(sb) = sbase_sgpr && let Some(sv) = const_soff && let ChoiceSlot::Ptr(pid) = self.get(sb) && let Some(ps) = pool.ptr(pid) {
                    let raw_off = offset.saturating_add(sv);
                    lift_choice_set(ps, *sdata, inst_idx, |p| p.lift_smem_load(raw_off, count, cbv2_pool)).and_then(|ds| pool.intern_desc(ds)).map(ChoiceSlot::Desc)
                } else if let Some(sb) = sbase_sgpr && *soffset <= MAX_TRACKED_SGPR
                    && let SgprOrigin::UserTable { user_sgpr: base_sgpr, byte_offset: 0 } = pre_origins[usize::from(sb)]
                    && let ChoiceSlot::Offset(oid) = self.get(*soffset) && let Some(os) = pool.offset(oid)
                {
                    lift_choice_set(os, *sdata, inst_idx, |o| o.lift_smem_load(base_sgpr, *offset, count, cbv2_pool)).and_then(|ds| pool.intern_desc(ds)).map(ChoiceSlot::Desc)
                } else { None };
                for k in 0..count {
                    if let Some(r) = checked_tracked_sgpr_reg(*sdata, k) { self.set(r, resolved.unwrap_or_else(|| fallback(post_state.sgpr_origin(r)))); }
                }
            }
            Rdna2Detail::Sop2 { op: op @ (0x0A | 0x0B), sdst, ssrc0, ssrc1, .. } => {
                for lane in 0..if *op == 0x0B { 2u8 } else { 1u8 } {
                    let Some(dst) = checked_tracked_sgpr_reg(*sdst, lane) else { continue };
                    let (r0, r1) = (checked_tracked_sgpr_reg(*ssrc0, lane), checked_tracked_sgpr_reg(*ssrc1, lane));
                    let (s0, s1) = (r0.map_or(ChoiceSlot::Top, |r| self.get(r)), r1.map_or(ChoiceSlot::Top, |r| self.get(r)));
                    let (o0, o1) = (r0.map_or(SgprOrigin::Unknown, |r| pre_origins[usize::from(r)]), r1.map_or(SgprOrigin::Unknown, |r| pre_origins[usize::from(r)]));
                    self.set(dst, build_cselect_choice_slot(inst_idx, dst, s0, s1, o0, o1, cbv2_pool, pool).unwrap_or_else(|| fallback(post_state.sgpr_origin(dst))));
                }
            }
            Rdna2Detail::Sop2 { op, sdst, ssrc0, ssrc1, .. } => {
                for lane in 0..if sop2_src_pair_widths(*op).0 || *op == 0x25 { 2u8 } else { 1u8 } {
                    let Some(dst) = checked_tracked_sgpr_reg(*sdst, lane) else { continue };
                    let post = post_state.sgpr_origin(dst);
                    if lane == 0 && matches!(*op, 0x00 | 0x02) && let Some(slot) = try_lift_add_offset_choice_to_ptr(self, pre_origins, *ssrc0, *ssrc1, dst, pool) {
                        self.set(dst, slot);
                        continue;
                    }
                    let slot = if lane == 0 && let Some(pt) = PtrChoiceTarget::from_origin(post) {
                        pool.intern_ptr(ChoiceSet::single(ChoiceSelectorKind::ByDefInst, dst, pt, inst_idx, inst_idx)).map_or(ChoiceSlot::Top, ChoiceSlot::Ptr)
                    } else if lane == 0 && let Some(ot) = OffsetChoiceTarget::from_origin(post) {
                        pool.intern_offset(ChoiceSet::single(ChoiceSelectorKind::ByDefInst, dst, ot, inst_idx, inst_idx)).map_or(ChoiceSlot::Top, ChoiceSlot::Offset)
                    } else { fallback(post) };
                    self.set(dst, slot);
                }
            }
            Rdna2Detail::Sop1 { op: op @ (0x03 | 0x04), sdst, ssrc0, literal } => {
                let is_zero = decode_inline_u32_src(u16::from(*ssrc0), *literal) == Some(0);
                for lane in 0..if *op == 0x04 { 2u8 } else { 1u8 } {
                    let Some(dst) = checked_tracked_sgpr_reg(*sdst, lane) else { continue };
                    if is_zero { self.set(dst, ChoiceSlot::Bottom); continue; }
                    let copied = checked_tracked_sgpr_reg(*ssrc0, lane).map(|src| { let s = self.get(src); if dst == src { s } else { mark_copied_alias(s, pool) } });
                    self.set(dst, copied.unwrap_or(ChoiceSlot::Top));
                }
            }
            _ => {
                let mut m = written;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    m &= m - 1;
                    if r >= TRACKED_SGPR_COUNT { break; }
                    self.set(r as u8, fallback(post_state.sgpr_origin(r as u8)));
                }
            }
        }
    }

    pub(super) fn join_from(&mut self, dst_origins: &[SgprOrigin; TRACKED_SGPR_COUNT], other: &Self, src_origins: &[SgprOrigin; TRACKED_SGPR_COUNT], pool: &mut ChoicePool) -> bool {
        let mut changed = false;
        let mut mask = self.non_bottom_mask | other.non_bottom_mask;
        while mask != 0 {
            let r = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if r >= TRACKED_SGPR_COUNT { break; }
            let eff = |slot: ChoiceSlot, orig: SgprOrigin| if is_choice_transparent_origin(orig) { ChoiceSlot::Bottom } else if slot == ChoiceSlot::Bottom { ChoiceSlot::Top } else { slot };
            let joined = match (eff(self.slots[r], dst_origins[r]), eff(other.slots[r], src_origins[r])) {
                (x, y) if x == y => x,
                (ChoiceSlot::Bottom, x) | (x, ChoiceSlot::Bottom) => x,
                (ChoiceSlot::Top, _) | (_, ChoiceSlot::Top) => ChoiceSlot::Top,
                (ChoiceSlot::Desc(i1), ChoiceSlot::Desc(i2)) => pool.desc(i1).zip(pool.desc(i2))
                    .and_then(|(s1, s2)| ChoiceSet::join(s1, s2, &mut pool.sel_def_aliases, &mut pool.load_def_aliases))
                    .and_then(|s| pool.intern_desc(s)).map_or(ChoiceSlot::Top, ChoiceSlot::Desc),
                (ChoiceSlot::Ptr(i1), ChoiceSlot::Ptr(i2)) => pool.ptr(i1).zip(pool.ptr(i2))
                    .and_then(|(s1, s2)| ChoiceSet::join(s1, s2, &mut pool.sel_def_aliases, &mut pool.load_def_aliases))
                    .and_then(|s| pool.intern_ptr(s)).map_or(ChoiceSlot::Top, ChoiceSlot::Ptr),
                (ChoiceSlot::Offset(i1), ChoiceSlot::Offset(i2)) => pool.offset(i1).zip(pool.offset(i2))
                    .and_then(|(s1, s2)| ChoiceSet::join(s1, s2, &mut pool.sel_def_aliases, &mut pool.load_def_aliases))
                    .and_then(|s| pool.intern_offset(s)).map_or(ChoiceSlot::Top, ChoiceSlot::Offset),
                _ => ChoiceSlot::Top,
            };
            if joined != self.slots[r] { self.set(r as u8, joined); changed = true; }
        }
        changed
    }
}

fn mark_copied_alias(slot: ChoiceSlot, pool: &mut ChoicePool) -> ChoiceSlot {
    macro_rules! alias_set {
        ($get:ident, $intern:ident, $ctor:ident, $id:expr) => {
            pool.$get($id).and_then(|mut s| {
                if matches!(s.selector, ChoiceSelectorKind::ByDefInst) { s.aliased_from_reg = Some(s.origin_reg); }
                pool.$intern(s)
            }).map_or(ChoiceSlot::Top, ChoiceSlot::$ctor)
        };
    }
    match slot {
        ChoiceSlot::Desc(id) => alias_set!(desc, intern_desc, Desc, id),
        ChoiceSlot::Ptr(id) => alias_set!(ptr, intern_ptr, Ptr, id),
        ChoiceSlot::Offset(id) => alias_set!(offset, intern_offset, Offset, id),
        other => other,
    }
}

fn try_lift_add_offset_choice_to_ptr(sidecar: &ChoiceSidecarState, pre_origins: &[SgprOrigin; TRACKED_SGPR_COUNT], ssrc0: u8, ssrc1: u8, dst_reg: u8, pool: &mut ChoicePool) -> Option<ChoiceSlot> {
    for (base_r, off_r) in [(ssrc0, ssrc1), (ssrc1, ssrc0)] {
        if base_r > MAX_TRACKED_SGPR || off_r > MAX_TRACKED_SGPR { continue; }
        let SgprOrigin::UserTable { user_sgpr: base_sgpr, byte_offset: 0 } = pre_origins[usize::from(base_r)] else { continue };
        let ChoiceSlot::Offset(oid) = sidecar.get(off_r) else { continue };
        let off_set = pool.offset(oid)?;
        if off_set.len >= 2 && let Some(ps) = lift_choice_set(off_set, dst_reg, 0, |o| o.to_ptr_target(base_sgpr)) && ps.len >= 2 {
            return pool.intern_ptr(ps).map(ChoiceSlot::Ptr);
        }
    }
    None
}

fn single_desc_arm(slot: ChoiceSlot, orig: SgprOrigin, cbv2_pool: &Cbv2Pool, pool: &ChoicePool) -> Option<(ResourceKey, usize)> {
    if let ChoiceSlot::Desc(id) = slot && let Some(set) = pool.desc(id) && set.len == 1 {
        return Some((set.arms[0].target, set.arms[0].load_inst));
    }
    desc_resource_key_from_origin(orig, cbv2_pool)
}

#[allow(clippy::too_many_arguments)]
fn build_cselect_choice_slot(sel_idx: usize, dst_reg: u8, s0: ChoiceSlot, s1: ChoiceSlot, o0: SgprOrigin, o1: SgprOrigin, cbv2_pool: &Cbv2Pool, pool: &mut ChoicePool) -> Option<ChoiceSlot> {
    if let (Some((k0, d0)), Some((k1, d1))) = (single_desc_arm(s0, o0, cbv2_pool, pool), single_desc_arm(s1, o1, cbv2_pool, pool)) && k0 != k1 {
        return pool.intern_desc(ChoiceSet::cselect_pair(sel_idx, dst_reg, ChoiceArm { target: k0, sel_def: sel_idx, load_inst: d0 }, ChoiceArm { target: k1, sel_def: sel_idx, load_inst: d1 })).map(ChoiceSlot::Desc);
    }
    if let (Some(p0), Some(p1)) = (PtrChoiceTarget::from_origin(o0), PtrChoiceTarget::from_origin(o1))
        && p0 != p1 && !matches!((p0, p1), (PtrChoiceTarget::Table { .. }, PtrChoiceTarget::Table { .. }))
    {
        return pool.intern_ptr(ChoiceSet::cselect_pair(sel_idx, dst_reg, ChoiceArm { target: p0, sel_def: sel_idx, load_inst: sel_idx }, ChoiceArm { target: p1, sel_def: sel_idx, load_inst: sel_idx })).map(ChoiceSlot::Ptr);
    }
    if let (Some(f0), Some(f1)) = (OffsetChoiceTarget::from_origin(o0), OffsetChoiceTarget::from_origin(o1)) && f0 != f1 {
        return pool.intern_offset(ChoiceSet::cselect_pair(sel_idx, dst_reg, ChoiceArm { target: f0, sel_def: sel_idx, load_inst: sel_idx }, ChoiceArm { target: f1, sel_def: sel_idx, load_inst: sel_idx })).map(ChoiceSlot::Offset);
    }
    None
}

// ---------------------------------------------------------------------------
// 4. Pass-2 Consumer Dispatch Resolution for `cfg_join_conflict`
// ---------------------------------------------------------------------------

#[derive(Default)]
pub(super) struct MultiArmChoiceCache {
    by_def_ids: BTreeMap<Vec<(ResourceKey, usize)>, usize>,
    by_cselect_ids: BTreeMap<(usize, ResourceKey, ResourceKey), usize>,
}

fn expand_def_aliases(root: usize, a: &BTreeMap<usize, BTreeSet<usize>>, b: Option<&BTreeMap<usize, BTreeSet<usize>>>) -> BTreeSet<usize> {
    let mut visited = BTreeSet::new();
    let mut stack = vec![root];
    while let Some(d) = stack.pop() {
        if visited.len() >= 64 || !visited.insert(d) { continue; }
        for map in [Some(a), b].into_iter().flatten() {
            if let Some(aliases) = map.get(&d) {
                for &x in aliases { if !visited.contains(&x) { stack.push(x); } }
            }
        }
    }
    visited
}

fn record_direct_loads(load_inst: usize, pool: &ChoicePool, collector: &mut AnalysisCollector) {
    for d in expand_def_aliases(load_inst, &pool.load_def_aliases, None) { collector.direct_descriptor_defs.insert(d); }
}

#[inline] fn inst_supports_choice_write(active: &[Rdna2Instruction], idx: usize) -> bool { active.get(idx).is_some_and(|i| !i.truncated && matches!(i.detail, Rdna2Detail::Smem { .. } | Rdna2Detail::Sop2 { .. })) }
fn inst_block_id(cfg: &ControlFlowGraph, inst_idx: usize) -> Option<BlockId> { cfg.blocks.iter().enumerate().find(|(_, b)| !b.synthetic_exit && b.instr_range.contains(&inst_idx)).map(|(bid, _)| bid) }

fn sel_writes_untouched_between(cfg: &ControlFlowGraph, start: usize, end: usize, forbidden: &BTreeSet<usize>) -> bool {
    let (Some(sb), Some(eb)) = (inst_block_id(cfg, start), inst_block_id(cfg, end)) else { return false };
    if sb == eb && start <= end { return !forbidden.iter().any(|&f| f > start && f < end); }
    if forbidden.iter().any(|&f| f > start && cfg.blocks[sb].instr_range.contains(&f))
        || forbidden.iter().any(|&f| f < end && cfg.blocks[eb].instr_range.contains(&f))
    { return false; }
    let mut visited = vec![false; cfg.blocks.len()];
    let mut queue: Vec<BlockId> = cfg.blocks[sb].terminator.successors().into_iter().filter(|&s| s < cfg.blocks.len()).collect();
    for &s in &queue { visited[s] = true; }
    let mut head = 0usize;
    while head < queue.len() {
        let bid = queue[head];
        head += 1;
        if bid == eb || bid == sb || cfg.blocks[bid].synthetic_exit { continue; }
        if forbidden.iter().any(|&f| cfg.blocks[bid].instr_range.contains(&f)) { return false; }
        for succ in cfg.blocks[bid].terminator.successors() {
            if succ < cfg.blocks.len() && !visited[succ] { visited[succ] = true; queue.push(succ); }
        }
    }
    true
}

fn is_non_sampler_resource_key(key: ResourceKey) -> bool {
    key.to_source().is_some()
        && !matches!(
            key,
            ResourceKey::RawSlot(_) | ResourceKey::StaticSampler(_) | ResourceKey::InlineSampler(_)
                | ResourceKey::SamplerHeap { .. } | ResourceKey::CbvIndexedSamplerHeap(_)
                | ResourceKey::Cbv2IndexedSamplerHeap { .. } | ResourceKey::LaneIndexedSamplerHeap(_)
                | ResourceKey::LaneIndexedSamplerHeapWithCbvOffset { .. }
        )
}

fn resolve_validated_desc_choice(choice_state: &ChoiceSidecarState, choice_pool: &ChoicePool, cfg: &ControlFlowGraph, active: &[Rdna2Instruction], rsrc_sgpr: u8, word_count: usize) -> Option<(ChoiceSet<ResourceKey>, Vec<usize>)> {
    let ChoiceSlot::Desc(id0) = choice_state.get(rsrc_sgpr) else { return None };
    let set0 = choice_pool.desc(id0)?;
    if set0.len == 0 || usize::from(set0.len) > MAX_ORIGIN_CHOICE_ARMS || !set0.slice().iter().all(|a| is_non_sampler_resource_key(a.target)) { return None; }
    let mut extra = Vec::new();
    let (mut min_sel, mut max_sel) = match set0.selector {
        ChoiceSelectorKind::ByCselectScc { select_inst_idx } => (select_inst_idx, select_inst_idx),
        ChoiceSelectorKind::ByDefInst => (0, 0),
    };
    for w in 1..word_count.min(4) {
        let ChoiceSlot::Desc(idw) = choice_state.get(rsrc_sgpr.checked_add(w as u8)?) else { return None };
        let setw = choice_pool.desc(idw)?;
        if setw.len != set0.len { return None; }
        match (set0.selector, setw.selector) {
            (ChoiceSelectorKind::ByDefInst, ChoiceSelectorKind::ByDefInst) if setw.slice() == set0.slice() => {}
            (ChoiceSelectorKind::ByCselectScc { .. }, ChoiceSelectorKind::ByCselectScc { select_inst_idx: selw })
                if set0.len == 2 && setw.arms[0].target == set0.arms[0].target && setw.arms[1].target == set0.arms[1].target =>
            {
                min_sel = min_sel.min(selw);
                max_sel = max_sel.max(selw);
                extra.extend_from_slice(&[setw.arms[0].load_inst, setw.arms[1].load_inst]);
            }
            _ => return None,
        }
    }
    let mut canonical = set0;
    if matches!(set0.selector, ChoiceSelectorKind::ByCselectScc { .. }) {
        if inst_block_id(cfg, min_sel) != inst_block_id(cfg, max_sel) { return None; }
        for idx in min_sel..max_sel {
            let inst = active.get(idx)?;
            if inst.truncated || !inst_preserves_scc(inst) { return None; }
        }
        canonical.selector = ChoiceSelectorKind::ByCselectScc { select_inst_idx: min_sel };
    }
    if word_count == 8 {
        for w in 4..8 {
            if let Some(reg) = rsrc_sgpr.checked_add(w as u8) && let ChoiceSlot::Desc(idw) = choice_state.get(reg) && let Some(setw) = choice_pool.desc(idw) {
                if setw.len != set0.len || !setw.slice().iter().zip(set0.slice()).all(|(a, b)| a.target == b.target) { return None; }
                for arm in setw.slice() { extra.push(arm.load_inst); }
            }
        }
    }
    Some((canonical, extra))
}

#[allow(clippy::too_many_arguments)]
fn allocate_choice_dispatch(
    set: &ChoiceSet<ResourceKey>,
    extra_loads: &[usize],
    consumer_inst_idx: usize,
    choice_pool: &ChoicePool,
    cfg: &ControlFlowGraph,
    active: &[Rdna2Instruction],
    collector: &mut AnalysisCollector,
    cache: &mut MultiArmChoiceCache,
) -> Option<StorageDispatch> {
    let arms = set.slice();
    if !(2..=MAX_ORIGIN_CHOICE_ARMS).contains(&arms.len()) { return None; }
    let choice_id = match set.selector {
        ChoiceSelectorKind::ByDefInst => {
            let mut arm_sel_sets = Vec::with_capacity(arms.len());
            let mut all_sel_defs = BTreeSet::new();
            for arm in arms {
                let expanded = expand_def_aliases(arm.sel_def, &choice_pool.sel_def_aliases, Some(&collector.def_aliases));
                if expanded.is_empty() || !expanded.iter().all(|&i| inst_supports_choice_write(active, i)) { return None; }
                for &idx in &expanded { if !all_sel_defs.insert(idx) { return None; } }
                arm_sel_sets.push(expanded);
            }
            for arm in arms {
                if arm.sel_def != arm.load_inst && (all_sel_defs.contains(&arm.load_inst) || !sel_writes_untouched_between(cfg, arm.load_inst, consumer_inst_idx, &all_sel_defs)) {
                    return None;
                }
            }
            let key: Vec<(ResourceKey, usize)> = arms.iter().map(|a| (a.target, a.sel_def)).collect();
            if let Some(&id) = cache.by_def_ids.get(&key) { id } else {
                let id = collector.out.choice_count;
                collector.out.choice_count += 1;
                cache.by_def_ids.insert(key, id);
                for (arm_idx, def_set) in arm_sel_sets.iter().enumerate() {
                    let write = (id, ChoiceWrite::Const(arm_idx as u32));
                    for &d in def_set {
                        let e = collector.out.choice_def_writes.entry(d).or_default();
                        if !e.contains(&write) { e.push(write); }
                    }
                }
                id
            }
        }
        ChoiceSelectorKind::ByCselectScc { select_inst_idx } => {
            if arms.len() != 2 || !inst_supports_choice_write(active, select_inst_idx) { return None; }
            let key = (select_inst_idx, arms[0].target, arms[1].target);
            if let Some(&id) = cache.by_cselect_ids.get(&key) { id } else {
                let id = collector.out.choice_count;
                collector.out.choice_count += 1;
                cache.by_cselect_ids.insert(key, id);
                let write = (id, ChoiceWrite::SelectFromScc);
                let e = collector.out.choice_def_writes.entry(select_inst_idx).or_default();
                if !e.contains(&write) { e.push(write); }
                id
            }
        }
    };
    for arm in arms { record_direct_loads(arm.load_inst, choice_pool, collector); }
    for &d in extra_loads { record_direct_loads(d, choice_pool, collector); }
    Some(if arms.len() == 2 {
        StorageDispatch::TwoWayChoice { choice_id, keys: [arms[0].target, arms[1].target] }
    } else {
        StorageDispatch::BoundedIndexed { choice_id, keys: arms.iter().map(|a| a.target).collect() }
    })
}

fn is_cross_table_only(arms: &[ChoiceArm<ResourceKey>]) -> bool {
    let Some(ResourceKey::Table { user_sgpr: first, .. }) = arms.first().map(|a| a.target) else { return false };
    arms.iter().all(|a| matches!(a.target, ResourceKey::Table { .. }))
        && arms.iter().any(|a| matches!(a.target, ResourceKey::Table { user_sgpr, .. } if user_sgpr != first))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_resolve_consumer_choice(
    choice_state: &ChoiceSidecarState,
    choice_pool: &ChoicePool,
    cfg: &ControlFlowGraph,
    active: &[Rdna2Instruction],
    inst_idx: usize,
    inst: &Rdna2Instruction,
    stage: ShaderStage,
    collector: &mut AnalysisCollector,
    cache: &mut MultiArmChoiceCache,
) {
    if inst.truncated { return; }
    match &inst.detail {
        Rdna2Detail::Mimg { op, r128, srsrc, .. } => {
            let Some(layout) = mimg_addr_layout(*op) else { return };
            if layout.is_get_lod { return; }
            let resolved = if layout.is_store {
                collector.out.inst_storage_tex_keys.contains_key(&inst_idx) || collector.out.inst_storage_tex_dispatches.contains_key(&inst_idx)
            } else {
                collector.out.inst_tex_keys.contains_key(&inst_idx) || collector.out.inst_tex_dispatches.contains_key(&inst_idx)
            };
            if resolved { return; }
            let Some(rsrc_sgpr) = checked_descriptor_sgpr(*srsrc, 4) else { return };
            let Some((set, extra)) = resolve_validated_desc_choice(choice_state, choice_pool, cfg, active, rsrc_sgpr, if *r128 { 4 } else { 8 }) else { return };
            let arms = set.slice();
            if arms.len() == 1 {
                record_direct_loads(arms[0].load_inst, choice_pool, collector);
                for &d in &extra { record_direct_loads(d, choice_pool, collector); }
                if layout.is_store {
                    collector.out.inst_storage_tex_keys.insert(inst_idx, arms[0].target);
                    collector.out.inst_storage_tex_unresolved_reasons.remove(&inst_idx);
                } else {
                    collector.out.inst_tex_keys.insert(inst_idx, arms[0].target);
                    collector.out.inst_tex_unresolved_reasons.remove(&inst_idx);
                }
            } else if (layout.is_store || layout.is_load || arms.len() == 2)
                && !(layout.is_store && is_cross_table_only(arms))
                && let Some(d) = allocate_choice_dispatch(&set, &extra, inst_idx, choice_pool, cfg, active, collector, cache)
            {
                if layout.is_store {
                    collector.out.inst_storage_tex_dispatches.insert(inst_idx, d);
                    collector.out.inst_storage_tex_unresolved_reasons.remove(&inst_idx);
                } else {
                    collector.out.inst_tex_dispatches.insert(inst_idx, d);
                    collector.out.inst_tex_unresolved_reasons.remove(&inst_idx);
                }
            }
        }
        Rdna2Detail::Mubuf { op, srsrc, .. } | Rdna2Detail::Mtbuf { op, srsrc, .. } => {
            if collector.out.inst_storage_buf_keys.contains_key(&inst_idx)
                || collector.out.inst_storage_buf_dispatches.contains_key(&inst_idx)
                || collector.out.vertex_fetch_vb_slots.contains_key(&inst_idx)
            {
                return;
            }
            let is_mtbuf = matches!(inst.detail, Rdna2Detail::Mtbuf { .. });
            if is_mtbuf && mtbuf_storage_op(*op).is_none() { return; }
            let Some(rsrc_sgpr) = checked_descriptor_sgpr(*srsrc, 4) else { return };
            let Some((set, extra)) = resolve_validated_desc_choice(choice_state, choice_pool, cfg, active, rsrc_sgpr, 4) else { return };
            let arms = set.slice();
            if arms.len() == 1 {
                record_direct_loads(arms[0].load_inst, choice_pool, collector);
                for &d in &extra { record_direct_loads(d, choice_pool, collector); }
                collector.out.inst_storage_buf_keys.insert(inst_idx, arms[0].target);
                collector.out.inst_storage_buf_unresolved_reasons.remove(&inst_idx);
                if stage == ShaderStage::Vertex && (is_mtbuf || mubuf_storage_op(*op).is_some()) { collector.out.vertex_storage_buf_insts.insert(inst_idx); }
                return;
            }
            let (supports_multi, is_write) = if is_mtbuf {
                let op_kind = mtbuf_storage_op(*op);
                let ok = op_kind.is_some_and(|b| (!b.is_store() || stage != ShaderStage::Vertex) && !matches!(b, StorageBufOpKind::StoreByte | StorageBufOpKind::StoreShort));
                (ok, op_kind.is_some_and(StorageBufOpKind::is_store))
            } else {
                let op_kind = mubuf_storage_op(*op);
                let is_atomic = mubuf_is_atomic(*op);
                let ok = op_kind.is_some_and(|b| (!b.is_store() || stage != ShaderStage::Vertex) && !matches!(b, StorageBufOpKind::StoreByte | StorageBufOpKind::StoreShort))
                    || (stage != ShaderStage::Vertex && is_atomic);
                (ok, op_kind.is_some_and(StorageBufOpKind::is_store) || is_atomic)
            };
            if !supports_multi || (!is_mtbuf && is_write && is_cross_table_only(arms)) { return; }
            if let Some(d) = allocate_choice_dispatch(&set, &extra, inst_idx, choice_pool, cfg, active, collector, cache) {
                collector.out.inst_storage_buf_dispatches.insert(inst_idx, d);
                collector.out.inst_storage_buf_unresolved_reasons.remove(&inst_idx);
                if stage == ShaderStage::Vertex && (is_mtbuf || mubuf_storage_op(*op).is_some()) { collector.out.vertex_storage_buf_insts.insert(inst_idx); }
            }
        }
        _ => {}
    }
}
