//! Exact `EXEC`-mask save/restore & loop-invariance CFG dataflow analysis (`#2419`).
//!
//! Computes a sound, bounded forward worklist fixpoint (at most `MAX_BLOCK_VISITS` visits per
//! basic block) over `(exec_known_one: bool, sgpr_known_one_mask: u128)`:
//! - Entry block 0 begins at `(true, 0)`.
//! - `s_*_saveexec_b32/b64` and `s_mov_b32/b64 sdst, exec_lo` copy `exec_known_one` into bit
//!   `sdst` of `sgpr_known_one_mask` and update `exec_known_one` per the exact mask operation.
//! - `s_mov_b32/b64 exec_lo, ssrc` and `s_or_b32/b64 exec_lo, exec_lo, ssrc` (either operand
//!   order) restore `exec_known_one = true` whenever `ssrc` has its bit set in
//!   `sgpr_known_one_mask` or is an inline/literal constant with bit 0 set (`1`, `-1`, etc.).
//! - Every other scalar/vector write to `s0..=s105` clears the affected bit(s).
//! - `s_cbranch_execz` fallthrough and `s_cbranch_execnz` taken edges refine
//!   `exec_known_one = true` when `!subgroups_active`.
//! - Join blocks meet with logical AND on `exec_known_one` and bitwise AND on
//!   `sgpr_known_one_mask`.
//!
//! Also computes `loop_modifies_exec` and `summarize_structured_exec_effects` so `EXEC`-free
//! loops preserve `exec_known_one` and unmodified saved-`EXEC` SGPRs across loop entry and exit.

use std::collections::VecDeque;

use crate::rdna2::{Rdna2Detail, Rdna2Instruction};
use crate::rdna2_cfg::{
    BlockId, BranchKind, ControlFlowGraph, ExecMaskOp, StructuredNode, Terminator,
    classify_exec_mask_op,
};

use super::isa_helpers::{MAX_SGPR_INDEX, smem_load_dword_count, vopc_sdwab_sdst};

/// Highest register index tracked in `sgpr_const_mask` (`0..=105` SGPRs + `106` `vcc_lo` + `107` `vcc_hi`).
const MAX_CONST_MASK_REG: u8 = 107;
/// Bitmask covering `vcc_lo` (`106`) and `vcc_hi` (`107`) in `sgpr_const_mask` / `clobbered`.
const VCC_CONST_MASK_BITS: u128 = (1u128 << 106) | (1u128 << 107);

/// Hard upper bound on fixpoint visits per basic block; on the final visit a changing block
/// widens to [`ExecFlowState::BOTTOM`] so termination and soundness are both guaranteed.
const MAX_BLOCK_VISITS: u8 = 8;

/// Flow-sensitive `EXEC` / saved-`EXEC` lattice element at a program point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ExecFlowState {
    /// `true` iff this invocation's `exec_mask` is statically proven to be `1u`.
    pub(super) exec_known_one: bool,
    /// Bit `r` (`0..=105`) is `1` iff architectural SGPR `s[r]` is statically guaranteed to have
    /// bit 0 equal to `1u` in single-lane mode (`!subgroups_active`, and all lanes `1` when
    /// `wave_lane_exec` is active). Always `0` when `subgroups_active`.
    pub(super) sgpr_known_one_mask: u128,
    /// Bit `r` (`0..=105`) is `1` iff architectural SGPR `s[r]` is statically proven to hold a
    /// pure compile-time scalar constant (e.g. a wave lane bitmask like `s_mov_b32 s12, 17`),
    /// as opposed to a per-lane `0u/1u` boolean copied from `exec`/`vcc`/`v_cmp_*`.
    pub(super) sgpr_const_mask: u128,
}

impl ExecFlowState {
    /// Entry-point initial state: invocation starts active (`exec_mask == 1u`), no SGPRs known.
    pub(super) const ENTRY: Self = Self {
        exec_known_one: true,
        sgpr_known_one_mask: 0,
        sgpr_const_mask: 0,
    };

    /// Conservative bottom state: neither `EXEC` nor any SGPR is known to hold `1u`.
    pub(super) const BOTTOM: Self = Self {
        exec_known_one: false,
        sgpr_known_one_mask: 0,
        sgpr_const_mask: 0,
    };

    /// Greatest lower bound at a CFG / structured-if join point.
    #[inline]
    pub(super) const fn meet(self, other: Self) -> Self {
        Self {
            exec_known_one: self.exec_known_one && other.exec_known_one,
            sgpr_known_one_mask: self.sgpr_known_one_mask & other.sgpr_known_one_mask,
            sgpr_const_mask: self.sgpr_const_mask & other.sgpr_const_mask,
        }
    }

    /// Combine two independently sound proofs at the same program point (logical/bitwise OR).
    #[inline]
    pub(super) const fn combine_sound(self, other: Self) -> Self {
        Self {
            exec_known_one: self.exec_known_one || other.exec_known_one,
            sgpr_known_one_mask: self.sgpr_known_one_mask | other.sgpr_known_one_mask,
            sgpr_const_mask: self.sgpr_const_mask | other.sgpr_const_mask,
        }
    }

    #[inline]
    pub(super) const fn sgpr_is_known_one(self, reg: u8) -> bool {
        reg <= MAX_SGPR_INDEX && (self.sgpr_known_one_mask & (1u128 << reg)) != 0
    }

    #[inline]
    pub(super) const fn sgpr_is_const_mask(self, reg: u8) -> bool {
        reg <= MAX_CONST_MASK_REG && (self.sgpr_const_mask & (1u128 << reg)) != 0
    }

    #[inline]
    pub(super) fn set_sgpr_known_one(&mut self, reg: u8, known_one: bool) {
        if reg <= MAX_SGPR_INDEX {
            let bit = 1u128 << reg;
            if known_one {
                self.sgpr_known_one_mask |= bit;
            } else {
                self.sgpr_known_one_mask &= !bit;
            }
        }
    }

    #[inline]
    pub(super) fn set_sgpr_const_mask(&mut self, reg: u8, is_const: bool) {
        if reg <= MAX_CONST_MASK_REG {
            let bit = 1u128 << reg;
            if is_const {
                self.sgpr_const_mask |= bit;
            } else {
                self.sgpr_const_mask &= !bit;
            }
        }
    }

    #[inline]
    pub(super) fn clear_sgpr(&mut self, reg: u8) {
        if reg <= MAX_CONST_MASK_REG {
            let bit = 1u128 << reg;
            if reg <= MAX_SGPR_INDEX {
                self.sgpr_known_one_mask &= !bit;
            }
            self.sgpr_const_mask &= !bit;
        }
    }
}

/// Summary of `EXEC` and SGPR write effects across a structured region or block list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct StructuredExecSummary {
    /// `true` iff at least one instruction in the region writes `EXEC`.
    pub(super) modifies_exec: bool,
    /// Bitmask of architectural SGPRs (`0..=105`) potentially written anywhere in the region.
    pub(super) clobbered_sgpr_mask: u128,
}

/// Whole-CFG forward fixpoint result for `exec_known_one` and `sgpr_known_one_mask`.
#[derive(Debug, Clone)]
pub(super) struct ExecCfgAnalysis {
    block_in: Vec<ExecFlowState>,
}

impl ExecCfgAnalysis {
    /// Compute the sound forward fixpoint over `cfg` (bounded at [`MAX_BLOCK_VISITS`] visits per
    /// basic block).
    pub(super) fn analyze(
        cfg: &ControlFlowGraph,
        insts: &[Rdna2Instruction],
        subgroups_active: bool,
        wave_lane_exec: bool,
    ) -> Self {
        let num_blocks = cfg.blocks.len();
        if num_blocks == 0 {
            return Self {
                block_in: Vec::new(),
            };
        }

        let mut block_in: Vec<Option<ExecFlowState>> = vec![None; num_blocks];
        let mut visits: Vec<u8> = vec![0; num_blocks];
        let mut in_queue: Vec<bool> = vec![false; num_blocks];
        let mut worklist: VecDeque<BlockId> = VecDeque::with_capacity(num_blocks);

        block_in[0] = Some(ExecFlowState::ENTRY);
        worklist.push_back(0);
        in_queue[0] = true;

        while let Some(bid) = worklist.pop_front() {
            in_queue[bid] = false;
            visits[bid] = visits[bid].saturating_add(1);

            let mut state = block_in[bid].unwrap_or(ExecFlowState::BOTTOM);
            let block = &cfg.blocks[bid];
            for idx in block.instr_range.clone() {
                if let Some(inst) = insts.get(idx) {
                    transfer_exec_inst(&mut state, inst, subgroups_active, wave_lane_exec);
                }
            }

            let mut propagate = |succ: BlockId, edge_state: ExecFlowState| {
                if succ >= num_blocks {
                    return;
                }
                let prev = block_in[succ];
                let merged = match prev {
                    None => edge_state,
                    Some(p) => p.meet(edge_state),
                };
                if Some(merged) == prev {
                    return;
                }
                if visits[succ].saturating_add(1) >= MAX_BLOCK_VISITS {
                    if prev != Some(ExecFlowState::BOTTOM) {
                        block_in[succ] = Some(ExecFlowState::BOTTOM);
                        if !in_queue[succ] && visits[succ] < MAX_BLOCK_VISITS {
                            in_queue[succ] = true;
                            worklist.push_back(succ);
                        }
                    }
                } else {
                    block_in[succ] = Some(merged);
                    if !in_queue[succ] {
                        in_queue[succ] = true;
                        worklist.push_back(succ);
                    }
                }
            };

            match block.terminator {
                Terminator::Fallthrough(t) | Terminator::Branch(t) => propagate(t, state),
                Terminator::CondBranch {
                    kind,
                    target,
                    fallthrough,
                } => {
                    propagate(target, refine_branch_edge(state, kind, true, subgroups_active));
                    propagate(
                        fallthrough,
                        refine_branch_edge(state, kind, false, subgroups_active),
                    );
                }
                Terminator::End => {}
            }
        }

        let resolved = block_in
            .into_iter()
            .map(|opt| opt.unwrap_or(ExecFlowState::BOTTOM))
            .collect();
        Self { block_in: resolved }
    }

    /// Sound `ExecFlowState` guaranteed upon entering basic block `id`.
    #[inline]
    pub(super) fn block_in(&self, id: BlockId) -> ExecFlowState {
        self.block_in
            .get(id)
            .copied()
            .unwrap_or(ExecFlowState::BOTTOM)
    }
}

/// Refine `state` along the `taken` or fallthrough (`!taken`) edge of `kind`.
#[inline]
pub(super) fn refine_branch_edge(
    mut state: ExecFlowState,
    kind: BranchKind,
    taken: bool,
    subgroups_active: bool,
) -> ExecFlowState {
    if subgroups_active {
        // Under `WaveEmulMode::Subgroups`, `Execz`/`Execnz` tests wave-uniform
        // `subgroupBallot(exec_mask != 0u)`, which proves at least one lane is active rather than
        // every lane having `exec_mask == 1u`.
        return state;
    }
    match (kind, taken) {
        (BranchKind::Execnz, true) | (BranchKind::Execz, false) => state.exec_known_one = true,
        (BranchKind::Execz, true) | (BranchKind::Execnz, false) => state.exec_known_one = false,
        _ => {}
    }
    state
}

#[inline]
fn ssrc_known_bit0_one(
    state: ExecFlowState,
    ssrc: u8,
    literal: Option<u32>,
    subgroups_active: bool,
    wave_lane_exec: bool,
    is_64bit: bool,
) -> bool {
    if subgroups_active {
        // Under `WaveEmulMode::Subgroups`, keep `exec_known_one` conservative after any EXEC
        // mutation so per-lane `exec_mask != 0u` guards stay intact across wave-wide masks.
        return false;
    }
    if wave_lane_exec {
        // In Compute `WorkgroupLds` mode, a constant wave lane bitmask only keeps every lane
        // active when ALL wave bits are 1 (`-1` = inline constant `193`, or 32-bit literal
        // `0xFFFF_FFFF` for a 32-bit op). `+1` (`129`) / `17` (`145`) only activate specific
        // lanes and MUST NOT set `exec_known_one = true`.
        return match ssrc {
            0..=MAX_SGPR_INDEX => state.sgpr_is_known_one(ssrc),
            126 => state.exec_known_one,
            193 => true,
            255 => !is_64bit && literal == Some(0xFFFF_FFFF),
            _ => false,
        };
    }
    match ssrc {
        0..=MAX_SGPR_INDEX => state.sgpr_is_known_one(ssrc),
        126 => state.exec_known_one,
        129..=192 => ((ssrc - 128) & 1) == 1,
        193..=208 => ((-(i32::from(ssrc - 192))) & 1) != 0,
        255 => literal.is_some_and(|v| (v & 1) == 1),
        _ => false,
    }
}

#[inline]
fn ssrc_known_bit0_zero(ssrc: u8, literal: Option<u32>, wave_lane_exec: bool) -> bool {
    if wave_lane_exec {
        return ssrc == 128 || (ssrc == 255 && literal == Some(0));
    }
    match ssrc {
        128 => true,
        129..=192 => ((ssrc - 128) & 1) == 0,
        193..=208 => ((-(i32::from(ssrc - 192))) & 1) == 0,
        255 => literal.is_some_and(|v| (v & 1) == 0),
        _ => false,
    }
}

#[inline]
fn sop1_writes_pair(op: u8) -> bool {
    !matches!(
        op,
        0x03 | 0x05 | 0x07 | 0x09 | 0x0B | 0x0D..=0x1B | 0x1D | 0x2C | 0x34
    )
}

#[inline]
fn sop2_writes_pair(op: u8) -> bool {
    !matches!(
        op,
        0x00..=0x0A
            | 0x0E
            | 0x10
            | 0x12
            | 0x14
            | 0x16
            | 0x18
            | 0x1A
            | 0x1C
            | 0x1E
            | 0x20
            | 0x22
            | 0x24
            | 0x26..=0x28
            | 0x2C
            | 0x2E..=0x36
    )
}

#[inline]
fn sopk_is_readonly_or_noop(op: u8) -> bool {
    matches!(op, 0x01 | 0x03..=0x0E | 0x12 | 0x15 | 0x17..=0x1A)
}

#[inline]
fn sgpr_range_mask(base: u8, count: u8) -> u128 {
    let mut mask = 0u128;
    for offset in 0..count {
        match base.checked_add(offset) {
            Some(reg) if reg <= MAX_CONST_MASK_REG => mask |= 1u128 << reg,
            _ => break,
        }
    }
    mask
}

/// Returns `(writes_exec, clobbered_sgpr_mask)` for any decoded RDNA2 instruction.
pub(super) fn inst_write_effects(inst: &Rdna2Instruction) -> (bool, u128) {
    if inst.truncated {
        return (false, 0);
    }
    if let Some(write) = classify_exec_mask_op(inst)
        && let Rdna2Detail::Sop1 { sdst, .. } = inst.detail
    {
        return (true, sgpr_range_mask(sdst, if write.wave64 { 2 } else { 1 }));
    }
    match &inst.detail {
        Rdna2Detail::Sop1 { op, sdst, .. } => (
            *sdst == 126 || *sdst == 127,
            sgpr_range_mask(*sdst, if sop1_writes_pair(*op) { 2 } else { 1 }),
        ),
        Rdna2Detail::Sop2 { op, sdst, .. } => (
            *sdst == 126 || *sdst == 127,
            sgpr_range_mask(*sdst, if sop2_writes_pair(*op) { 2 } else { 1 }),
        ),
        Rdna2Detail::Sopk { op, sdst, .. } => {
            if sopk_is_readonly_or_noop(*op) {
                (false, 0)
            } else {
                (*sdst == 126 || *sdst == 127, sgpr_range_mask(*sdst, 2))
            }
        }
        Rdna2Detail::Smem { op, sdata, .. } => {
            let count = smem_load_dword_count(*op).unwrap_or(16);
            let writes_exec = u16::from(*sdata) <= 127 && u16::from(*sdata) + u16::from(count) > 126;
            (writes_exec, sgpr_range_mask(*sdata, count))
        }
        Rdna2Detail::Vop1 { op: 0x02, vdst, .. } => {
            let sd = *vdst & 0x7F;
            (sd == 126 || sd == 127, sgpr_range_mask(sd, 1))
        }
        Rdna2Detail::Vop2 { op: 0x20..=0x22, .. } => (false, VCC_CONST_MASK_BITS),
        Rdna2Detail::Vopc {
            op, src0, literal, ..
        } => {
            if (*op & 0x10) != 0 {
                (true, 0)
            } else if let Some(sd) = vopc_sdwab_sdst(*op, *src0, *literal) {
                (sd == 126 || sd == 127, sgpr_range_mask(sd, 2))
            } else {
                (false, VCC_CONST_MASK_BITS)
            }
        }
        Rdna2Detail::Vop3 { op, vdst, sdst, .. } => {
            let mut writes_exec = false;
            let mut mask = 0u128;
            if *op <= 0xFF {
                if ((*op as u8) & 0x10) != 0 {
                    writes_exec = true;
                } else {
                    let sd = *vdst & 0x7F;
                    writes_exec |= sd == 126 || sd == 127;
                    mask |= sgpr_range_mask(sd, 2);
                }
            } else if matches!(*op, 0x182 | 0x360) {
                let sd = *vdst & 0x7F;
                writes_exec |= sd == 126 || sd == 127;
                mask |= sgpr_range_mask(sd, 1);
            }
            if let Some(sd) = *sdst {
                writes_exec |= sd == 126 || sd == 127;
                mask |= sgpr_range_mask(sd, 2);
            }
            (writes_exec, mask)
        }
        _ => (false, 0),
    }
}

/// `true` iff `ssrc` is a compile-time constant or an SGPR (pair for `is_64`) tracked in
/// `state.sgpr_const_mask` (i.e. a pure scalar wave bitmask, never a per-lane `0u/1u` boolean).
#[inline]
fn ssrc_is_const_mask(state: ExecFlowState, ssrc: u8, is_64: bool) -> bool {
    match ssrc {
        128..=208 | 255 => true,
        0..=MAX_CONST_MASK_REG => {
            if is_64 {
                ssrc < MAX_CONST_MASK_REG
                    && state.sgpr_is_const_mask(ssrc)
                    && state.sgpr_is_const_mask(ssrc + 1)
            } else {
                state.sgpr_is_const_mask(ssrc)
            }
        }
        _ => false,
    }
}

/// Abstract transfer function updating `state` across a single RDNA2 instruction.
pub(super) fn transfer_exec_inst(
    state: &mut ExecFlowState,
    inst: &Rdna2Instruction,
    subgroups_active: bool,
    wave_lane_exec: bool,
) {
    if inst.truncated {
        return;
    }

    if let Some(write) = classify_exec_mask_op(inst)
        && let Rdna2Detail::Sop1 {
            sdst,
            ssrc0,
            literal,
            ..
        } = inst.detail
    {
        if subgroups_active {
            state.sgpr_known_one_mask = 0;
            state.sgpr_const_mask = 0;
            state.exec_known_one = false;
            return;
        }
        let old_one = state.exec_known_one;
        let s_one =
            ssrc_known_bit0_one(*state, ssrc0, literal, false, wave_lane_exec, write.wave64);
        let s_zero = ssrc_known_bit0_zero(ssrc0, literal, wave_lane_exec);
        let new_one = match write.op {
            ExecMaskOp::AndSaveExec => old_one && s_one,
            ExecMaskOp::OrSaveExec => old_one || s_one,
            ExecMaskOp::OrN1SaveExec => old_one || s_zero,
            ExecMaskOp::OrN2SaveExec => s_one,
            ExecMaskOp::XorSaveExec => old_one && s_zero,
            ExecMaskOp::AndN1SaveExec | ExecMaskOp::AndN1WrExec => old_one && s_zero,
            ExecMaskOp::AndN2SaveExec | ExecMaskOp::AndN2WrExec => false,
            ExecMaskOp::NandSaveExec => s_zero,
            ExecMaskOp::NorSaveExec => false,
            ExecMaskOp::XnorSaveExec => old_one && s_one,
        };
        let saved_one = if matches!(write.op, ExecMaskOp::AndN1WrExec | ExecMaskOp::AndN2WrExec) {
            new_one
        } else {
            old_one
        };
        state.set_sgpr_known_one(sdst, saved_one);
        state.set_sgpr_const_mask(sdst, false);
        if write.wave64
            && let Some(hi) = sdst.checked_add(1)
        {
            state.clear_sgpr(hi);
        }
        state.exec_known_one = new_one;
        return;
    }

    if !subgroups_active {
        match &inst.detail {
            // s_mov_b32 / s_wqm_b32 / s_mov_b64 / s_wqm_b64
            Rdna2Detail::Sop1 {
                op: op @ (0x03 | 0x04 | 0x09 | 0x0A),
                sdst,
                ssrc0,
                literal,
            } => {
                let is_64 = matches!(*op, 0x04 | 0x0A);
                let val_one =
                    ssrc_known_bit0_one(*state, *ssrc0, *literal, false, wave_lane_exec, is_64);
                let is_plain_mov = matches!(*op, 0x03 | 0x04);
                let const_lo = is_plain_mov
                    && (matches!(*ssrc0, 128..=208 | 255)
                        || (*ssrc0 <= MAX_CONST_MASK_REG && state.sgpr_is_const_mask(*ssrc0)));
                let const_hi = is_plain_mov
                    && is_64
                    && (matches!(*ssrc0, 128..=208 | 255)
                        || (*ssrc0 < MAX_CONST_MASK_REG && state.sgpr_is_const_mask(*ssrc0 + 1)));
                if *sdst == 126 {
                    state.exec_known_one = val_one;
                } else if *sdst != 127 {
                    state.set_sgpr_known_one(*sdst, val_one);
                    state.set_sgpr_const_mask(*sdst, const_lo);
                    if is_64
                        && let Some(hi) = sdst.checked_add(1)
                    {
                        state.set_sgpr_known_one(hi, false);
                        state.set_sgpr_const_mask(hi, const_hi);
                    }
                }
                return;
            }
            // s_not_b32 / s_not_b64 / s_brev_b32 / s_brev_b64 / s_bitreplicate_b64_b32
            Rdna2Detail::Sop1 {
                op: op @ (0x07 | 0x08 | 0x0B | 0x0C | 0x3B),
                sdst,
                ssrc0,
                ..
            } => {
                let dst_64 = matches!(*op, 0x08 | 0x0C | 0x3B);
                let src_64 = matches!(*op, 0x08 | 0x0C);
                let is_const = ssrc_is_const_mask(*state, *ssrc0, src_64);
                if *sdst == 126 {
                    state.exec_known_one = false;
                } else if *sdst != 127 {
                    state.set_sgpr_known_one(*sdst, false);
                    state.set_sgpr_const_mask(*sdst, is_const);
                    if dst_64
                        && let Some(hi) = sdst.checked_add(1)
                    {
                        state.set_sgpr_known_one(hi, false);
                        state.set_sgpr_const_mask(hi, is_const);
                    }
                }
                return;
            }
            // s_or_{b32,b64}, s_and_{b32,b64}, s_cselect_{b32,b64}, s_orn2_{b32,b64},
            // s_xor_{b32,b64}, s_andn2_{b32,b64}
            Rdna2Detail::Sop2 {
                op: op @ (0x0A | 0x0B | 0x0E..=0x17),
                sdst,
                ssrc0,
                ssrc1,
                literal,
            } => {
                let is_64 = sop2_writes_pair(*op);
                let one0 =
                    ssrc_known_bit0_one(*state, *ssrc0, *literal, false, wave_lane_exec, is_64);
                let one1 =
                    ssrc_known_bit0_one(*state, *ssrc1, *literal, false, wave_lane_exec, is_64);
                let res_one = match *op {
                    0x10 | 0x11 => one0 || one1,
                    0x0A | 0x0B | 0x0E | 0x0F => one0 && one1,
                    0x16 | 0x17 => one0 || ssrc_known_bit0_zero(*ssrc1, *literal, wave_lane_exec),
                    _ => false,
                };
                // Pure bitwise ops on two compile-time scalar constants produce a compile-time
                // wave bitmask (unlike `s_cselect` whose `scc` condition may be runtime/per-lane).
                let is_const = !matches!(*op, 0x0A | 0x0B)
                    && ssrc_is_const_mask(*state, *ssrc0, is_64)
                    && ssrc_is_const_mask(*state, *ssrc1, is_64);
                if *sdst == 126 {
                    state.exec_known_one = res_one;
                } else if *sdst != 127 {
                    state.set_sgpr_known_one(*sdst, res_one);
                    state.set_sgpr_const_mask(*sdst, is_const);
                    if is_64
                        && let Some(hi) = sdst.checked_add(1)
                    {
                        state.set_sgpr_known_one(hi, false);
                        state.set_sgpr_const_mask(hi, is_const);
                    }
                }
                return;
            }
            // s_lshl_{b32,b64} (0x1E/0x1F), s_lshr_{b32,b64} (0x20/0x21), s_bfm_{b32,b64} (0x24/0x25)
            Rdna2Detail::Sop2 {
                op: op @ (0x1E..=0x21 | 0x24 | 0x25),
                sdst,
                ssrc0,
                ssrc1,
                ..
            } => {
                let dst_64 = matches!(*op, 0x1F | 0x21 | 0x25);
                let src0_64 = matches!(*op, 0x1F | 0x21);
                let is_const = ssrc_is_const_mask(*state, *ssrc0, src0_64)
                    && ssrc_is_const_mask(*state, *ssrc1, false);
                if *sdst == 126 {
                    state.exec_known_one = false;
                } else if *sdst != 127 {
                    state.set_sgpr_known_one(*sdst, false);
                    state.set_sgpr_const_mask(*sdst, is_const);
                    if dst_64
                        && let Some(hi) = sdst.checked_add(1)
                    {
                        state.set_sgpr_known_one(hi, false);
                        state.set_sgpr_const_mask(hi, is_const);
                    }
                }
                return;
            }
            // s_movk_i32
            Rdna2Detail::Sopk {
                op: 0x00,
                sdst,
                simm16,
                ..
            } => {
                let val_one = if wave_lane_exec {
                    *simm16 == u16::MAX
                } else {
                    (*simm16 & 1) == 1
                };
                if *sdst == 126 {
                    state.exec_known_one = val_one;
                } else if *sdst != 127 {
                    state.set_sgpr_known_one(*sdst, val_one);
                    state.set_sgpr_const_mask(*sdst, true);
                }
                return;
            }
            _ => {}
        }
    }

    // Default conservative invalidation for any other EXEC / SGPR write.
    let (writes_exec, clobbered) = inst_write_effects(inst);
    if writes_exec {
        state.exec_known_one = false;
    }
    state.sgpr_known_one_mask &= !clobbered;
    state.sgpr_const_mask &= !clobbered;
}

fn accumulate_block_effects(
    summary: &mut StructuredExecSummary,
    bid: BlockId,
    cfg: &ControlFlowGraph,
    insts: &[Rdna2Instruction],
) {
    let Some(block) = cfg.blocks.get(bid) else {
        return;
    };
    for idx in block.instr_range.clone() {
        if let Some(inst) = insts.get(idx) {
            let (writes_exec, clobbered) = inst_write_effects(inst);
            summary.modifies_exec |= writes_exec;
            summary.clobbered_sgpr_mask |= clobbered;
        }
    }
}

/// Summarize `EXEC` and SGPR write effects across all blocks inside a [`StructuredNode`].
pub(super) fn summarize_structured_exec_effects(
    node: &StructuredNode,
    cfg: &ControlFlowGraph,
    insts: &[Rdna2Instruction],
) -> StructuredExecSummary {
    let mut summary = StructuredExecSummary::default();
    let mut stack = vec![node];
    while let Some(cur) = stack.pop() {
        match cur {
            StructuredNode::Block(id) => accumulate_block_effects(&mut summary, *id, cfg, insts),
            StructuredNode::Seq(nodes) => stack.extend(nodes.iter()),
            StructuredNode::If {
                then_branch,
                else_branch,
                ..
            } => {
                stack.push(then_branch);
                if let Some(e) = else_branch {
                    stack.push(e);
                }
            }
            StructuredNode::Loop { body } | StructuredNode::Breakable { body } => stack.push(body),
            StructuredNode::IfSel { then_branch, .. } => stack.push(then_branch),
            StructuredNode::Dispatch { blocks, .. } => {
                for &bid in blocks {
                    accumulate_block_effects(&mut summary, bid, cfg, insts);
                }
            }
            StructuredNode::Break
            | StructuredNode::Continue
            | StructuredNode::Return
            | StructuredNode::SetSel(_) => {}
        }
    }
    summary
}

/// Summarize `EXEC` and SGPR write effects across a slice of basic-block IDs.
pub(super) fn summarize_blocks_exec_effects(
    blocks: &[BlockId],
    cfg: &ControlFlowGraph,
    insts: &[Rdna2Instruction],
) -> StructuredExecSummary {
    let mut summary = StructuredExecSummary::default();
    for &bid in blocks {
        accumulate_block_effects(&mut summary, bid, cfg, insts);
    }
    summary
}

/// Returns `true` iff any block inside a `StructuredNode::Loop` body writes `EXEC`.
#[allow(dead_code)]
pub(super) fn loop_modifies_exec(
    body: &StructuredNode,
    cfg: &ControlFlowGraph,
    insts: &[Rdna2Instruction],
) -> bool {
    summarize_structured_exec_effects(body, cfg, insts).modifies_exec
}
