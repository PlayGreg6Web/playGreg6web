//! Sound zero-flag guarded-fallthrough dead-edge pruning for CFG origin analysis (#663, #2419).
//!
//! Recognizes merge blocks `M` whose conditional exit branch (`s_cbranch_scc0`, `s_cbranch_scc1`,
//! `s_cbranch_execz`, or `s_cbranch_vccnz`) is mathematically forced to jump to `target` (never
//! reaching `fallthrough`) whenever a specific entry SGPR is `0` or entry VGPR is a constant
//! unequal to `0xFFFF_FFFF`.
//!
//! Typical real-world shader pattern (both compute and pixel):
//! ```text
//!   P_load:
//!     s_buffer_load_dword sIdx, s[cbv], sOff   ; sIdx = LaneIndex
//!     s_cselect_b32 sFlag, -1, 0               ; sFlag = Unknown (live)
//!     s_branch M
//!   P_skip:
//!     s_mov_b32 sFlag, 0                       ; sFlag = ConstImmediate(0) (sIdx stale!)
//!   M:
//!     s_and_b32 sTmp, sTmp, sFlag              ; zero-killed by sFlag
//!     s_and_b32 sTmp, sTmp, exec_lo            ; scc = (sTmp != 0)
//!     s_cbranch_scc0 exit                      ; P_skip ALWAYS branches to exit!
//!   F (fallthrough):
//!     s_lshl_b32 sIdx, sIdx, 5
//!     s_load_dwordx8 s[t#], s[heap], sIdx      ; sIdx is 100% from P_load!
//! ```
//!
//! Monotonicity & soundness guarantee:
//! - Only predecessors proving `ConstImmediate { value: Some(0) }` (for SGPR zero guards) or
//!   `ConstImmediate { value: Some(c) }` with `c != u32::MAX` (for `v_cmp_eq_u32 vcc, -1, vGuard`
//!   guards) are excluded from `M`'s separate `fallthrough` input state (`guard_ft_in`).
//! - `block_in[M]` still joins ALL predecessors unmodified (so `M` itself and `M -> target` are
//!   completely unaffected).
//! - Because `OriginState::join_from` is monotonic, a predecessor can only transition from
//!   `ConstImmediate(0)` -> `Unknown` (excluded -> included), NEVER back, so `guard_ft_in` is
//!   strictly monotonic and fixpoint convergence is guaranteed.

use crate::rdna2::{Rdna2Detail, Rdna2Instruction, sop2_src_pair_widths, vop2_is_co_ci};
use crate::rdna2_cfg::{BlockId, BranchKind, ControlFlowGraph, Terminator};

use super::super::isa_helpers::vopc_sdwab_sdst;
use super::super::origin_lattice::{MAX_TRACKED_SGPR, OriginState, SgprOrigin};

/// Maximum number of proven SGPR equality constants carried in [`GuardFacts`].
const MAX_GUARD_CONST_FACTS: usize = 4;

/// Compact zero-alloc per-block proven-constant facts established by dominating `s_cmp_eq_*` /
/// `s_cmp_lg_*` + `s_cbranch_scc0/scc1` guards without clobbering `OriginState::origins[reg]`
/// (so a CBV-loaded or lane-loaded type/mode register retains its origin while also proving
/// mutual exclusion across guarded branches, C7 / #663, #2419).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::rdna2_to_wgsl) struct GuardFacts {
    /// Active `(sgpr, value)` entries in `facts[0..len]`, sorted by ascending `sgpr`.
    facts: [(u8, u32); MAX_GUARD_CONST_FACTS],
    len: u8,
    /// Pending equality comparison `(sgpr, value, eq_when_scc1)` from the most recent SCC-writing
    /// `SOPC`/`SOPK` compare; cleared by any subsequent SCC modification.
    pub(super) last_scc_eq: Option<(u8, u32, bool)>,
}

impl Default for GuardFacts {
    fn default() -> Self {
        Self {
            facts: [(0, 0); MAX_GUARD_CONST_FACTS],
            len: 0,
            last_scc_eq: None,
        }
    }
}

impl GuardFacts {
    #[inline]
    pub(in crate::rdna2_to_wgsl) fn get_const(&self, reg: u8) -> Option<u32> {
        for &(r, v) in &self.facts[..usize::from(self.len)] {
            if r == reg {
                return Some(v);
            }
        }
        None
    }

    #[inline]
    pub(super) fn set_const(&mut self, reg: u8, val: u32) {
        if reg > MAX_TRACKED_SGPR {
            return;
        }
        let len = usize::from(self.len);
        for slot in &mut self.facts[..len] {
            if slot.0 == reg {
                slot.1 = val;
                return;
            }
        }
        if len < MAX_GUARD_CONST_FACTS {
            self.facts[len] = (reg, val);
            self.len += 1;
            self.facts[..usize::from(self.len)].sort_unstable_by_key(|&(r, _)| r);
        }
    }

    #[inline]
    pub(super) fn clear_reg(&mut self, reg: u8) {
        let len = usize::from(self.len);
        let mut i = 0;
        while i < len {
            if self.facts[i].0 == reg {
                for j in i + 1..len {
                    self.facts[j - 1] = self.facts[j];
                }
                self.len -= 1;
                break;
            }
            i += 1;
        }
        if let Some((r, _, _)) = self.last_scc_eq
            && r == reg
        {
            self.last_scc_eq = None;
        }
    }

    #[inline]
    fn clear_mask(&mut self, mask: u128) {
        if mask == 0 {
            return;
        }
        let mut out = 0usize;
        let len = usize::from(self.len);
        for i in 0..len {
            let (r, v) = self.facts[i];
            if r <= MAX_TRACKED_SGPR && ((mask >> r) & 1) == 0 {
                self.facts[out] = (r, v);
                out += 1;
            }
        }
        self.len = out as u8;
        if let Some((r, _, _)) = self.last_scc_eq
            && r <= MAX_TRACKED_SGPR
            && ((mask >> r) & 1) != 0
        {
            self.last_scc_eq = None;
        }
    }

    /// Strictly monotonic CFG join (set intersection of proven `(reg, val)` facts).
    /// Returns `true` iff `self` changed.
    pub(in crate::rdna2_to_wgsl) fn join_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        let mut out = 0usize;
        let len = usize::from(self.len);
        for i in 0..len {
            let (r, v) = self.facts[i];
            if other.get_const(r) == Some(v) {
                self.facts[out] = (r, v);
                out += 1;
            } else {
                changed = true;
            }
        }
        self.len = out as u8;
        if self.last_scc_eq != other.last_scc_eq && self.last_scc_eq.is_some() {
            self.last_scc_eq = None;
            changed = true;
        }
        changed
    }

    /// Update `GuardFacts` across one RDNA2 instruction.
    pub(in crate::rdna2_to_wgsl) fn step_inst(&mut self, inst: &Rdna2Instruction) {
        if inst.truncated {
            *self = Self::default();
            return;
        }
        if !inst_preserves_scc(inst) {
            self.last_scc_eq = None;
        }
        match &inst.detail {
            // `s_mov_b32 sdst, ssrc0`: copy proven constant fact (or inline literal).
            Rdna2Detail::Sop1 {
                op: 0x03,
                sdst,
                ssrc0,
                literal,
            } => {
                let copied = decode_guard_const_u8(*ssrc0, *literal)
                    .or_else(|| (*ssrc0 <= MAX_TRACKED_SGPR).then(|| self.get_const(*ssrc0)).flatten());
                if let Some(v) = copied {
                    self.set_const(*sdst, v);
                } else {
                    self.clear_reg(*sdst);
                }
                return;
            }
            // `s_movk_i32 sdst, simm16`
            Rdna2Detail::Sopk {
                op: 0x00,
                sdst,
                simm16,
                ..
            } => {
                self.set_const(*sdst, i32::from(*simm16) as u32);
                return;
            }
            // `s_cmp_eq_{i32,u32}` (0x00/0x06) and `s_cmp_lg_{i32,u32}` (0x01/0x07)
            Rdna2Detail::Sopc {
                op: op @ (0x00 | 0x01 | 0x06 | 0x07),
                ssrc0,
                ssrc1,
                literal,
            } => {
                let eq_when_scc1 = matches!(*op, 0x00 | 0x06);
                if *ssrc0 <= MAX_TRACKED_SGPR
                    && let Some(k) = decode_guard_const_u8(*ssrc1, *literal)
                {
                    self.last_scc_eq = Some((*ssrc0, k, eq_when_scc1));
                } else if *ssrc1 <= MAX_TRACKED_SGPR
                    && let Some(k) = decode_guard_const_u8(*ssrc0, *literal)
                {
                    self.last_scc_eq = Some((*ssrc1, k, eq_when_scc1));
                }
                return;
            }
            // `s_cmpk_eq_{i32,u32}` (0x03/0x09) and `s_cmpk_lg_{i32,u32}` (0x04/0x0A)
            Rdna2Detail::Sopk {
                op: op @ (0x03 | 0x04 | 0x09 | 0x0A),
                sdst,
                simm16,
                ..
            } => {
                if *sdst <= MAX_TRACKED_SGPR {
                    let eq_when_scc1 = matches!(*op, 0x03 | 0x09);
                    let k = if *op <= 0x04 {
                        i32::from(*simm16) as u32
                    } else {
                        u32::from(*simm16 as u16)
                    };
                    self.last_scc_eq = Some((*sdst, k, eq_when_scc1));
                }
                return;
            }
            _ => {}
        }
        let written = inst_written_sgpr_mask(inst);
        if written != 0 {
            self.clear_mask(written);
        }
    }

    /// Record the equality fact proven on a conditional `s_cbranch_scc0/scc1` outgoing edge.
    #[inline]
    pub(in crate::rdna2_to_wgsl) fn apply_scc_branch_edge(&mut self, kind: BranchKind, is_taken: bool) {
        if let Some((reg, val, eq_when_scc1)) = self.last_scc_eq {
            let scc_is_1 = match kind {
                BranchKind::Scc1 => is_taken,
                BranchKind::Scc0 => !is_taken,
                _ => return,
            };
            if scc_is_1 == eq_when_scc1 {
                self.set_const(reg, val);
            }
        }
    }
}

/// Comparison operator for [`BlockGuardKind::SgprCmpConst`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GuardCmp {
    Eq,
    Ne,
    GtI,
    GeI,
    LtI,
    LeI,
    GtU,
    GeU,
    LtU,
    LeU,
}

impl GuardCmp {
    #[inline]
    const fn eval(self, lhs: u32, rhs: u32) -> bool {
        match self {
            Self::Eq => lhs == rhs,
            Self::Ne => lhs != rhs,
            Self::GtI => (lhs as i32) > (rhs as i32),
            Self::GeI => (lhs as i32) >= (rhs as i32),
            Self::LtI => (lhs as i32) < (rhs as i32),
            Self::LeI => (lhs as i32) <= (rhs as i32),
            Self::GtU => lhs > rhs,
            Self::GeU => lhs >= rhs,
            Self::LtU => lhs < rhs,
            Self::LeU => lhs <= rhs,
        }
    }

    #[inline]
    const fn swap_operands(self) -> Self {
        match self {
            Self::Eq => Self::Eq,
            Self::Ne => Self::Ne,
            Self::GtI => Self::LtI,
            Self::GeI => Self::LeI,
            Self::LtI => Self::GtI,
            Self::LeI => Self::GeI,
            Self::GtU => Self::LtU,
            Self::GeU => Self::LeU,
            Self::LtU => Self::GtU,
            Self::LeU => Self::GeU,
        }
    }
}

/// Zero-alloc guard descriptor for a CFG merge block whose conditional branch provably takes or
/// skips `target`/`fallthrough` when a predecessor supplies a known constant at block entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::rdna2_to_wgsl) struct BlockGuard {
    pub(in crate::rdna2_to_wgsl) target: BlockId,
    pub(in crate::rdna2_to_wgsl) fallthrough: BlockId,
    pub(super) kind: BlockGuardKind,
    /// Compact dense index into `guard_ft_in` / `guard_taken_in`.
    pub(in crate::rdna2_to_wgsl) slot: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BlockGuardKind {
    /// Any SGPR bit set in `zero_kill_sgprs` being `0` (or in `ones_kill_sgprs` being `u32::MAX`)
    /// at block entry forces the terminator branch to be taken (`taken_when_zero == true`) or not
    /// taken (`taken_when_zero == false`).
    SgprZeroKillsBranch {
        zero_kill_sgprs: u128,
        ones_kill_sgprs: u128,
        taken_when_zero: bool,
    },
    /// Wave64 64-bit SGPR pair analogue of `SgprZeroKillsBranch`: bit `lo` in `zero_kill_pairs`
    /// requires BOTH `s[lo] == 0` AND `s[lo+1] == 0` at block entry; bit `lo` in `ones_kill_pairs`
    /// requires BOTH `s[lo] == u32::MAX` AND `s[lo+1] == u32::MAX` at block entry.
    SgprPairZeroKillsBranch {
        zero_kill_pairs: u128,
        ones_kill_pairs: u128,
        taken_when_zero: bool,
    },
    /// Entry SGPR `reg` compared against `rhs` (`scc = cmp(reg, rhs)`) before `s_cbranch_scc0`
    /// (`branch_on_true == false`) or `s_cbranch_scc1` (`branch_on_true == true`).
    SgprCmpConst {
        reg: u8,
        cmp: GuardCmp,
        rhs: u32,
        branch_on_true: bool,
    },
    /// Entry SGPR `reg` tested via `s_bitcmp0_b32` (`cmp_one == false`) or `s_bitcmp1_b32`
    /// (`cmp_one == true`) on bit `bit` before `s_cbranch_scc0/scc1`.
    SgprBitCmp {
        reg: u8,
        bit: u8,
        cmp_one: bool,
        branch_on_true: bool,
    },
    /// Entry VGPR `vgpr` being `ConstImmediate(Some(c))` with `c != expected` forces
    /// `v_cmp_eq_u32 vcc, expected, vgpr` to `0` for all lanes, so `s_andn2_b32 vcc_lo, exec_lo,
    /// vcc_lo; s_cbranch_vccnz target` jumps to `target` whenever any lane is active.
    VgprNeConstKillsFallthrough { vgpr: u8, expected: u32 },
}

#[inline]
fn known_sgpr_const(pred_exit: &OriginState, pred_facts: &GuardFacts, reg: u8) -> Option<u32> {
    if reg > MAX_TRACKED_SGPR {
        return None;
    }
    if let SgprOrigin::ConstImmediate { value: Some(v), .. } = pred_exit.sgpr_origin(reg) {
        return Some(v);
    }
    pred_facts.get_const(reg)
}

impl BlockGuard {
    /// Returns `Some(true)` iff `pred_exit`/`pred_facts` mathematically prove the branch is
    /// ALWAYS TAKEN (`-> target`, killing `fallthrough`), `Some(false)` iff NEVER TAKEN
    /// (`-> fallthrough`, killing `target`), or `None` if either direction is possible.
    #[inline]
    pub(super) fn eval_branch_taken(
        &self,
        pred_exit: &OriginState,
        pred_facts: &GuardFacts,
    ) -> Option<bool> {
        self.eval_branch_taken_with(
            |reg| known_sgpr_const(pred_exit, pred_facts, reg),
            |vgpr| match pred_exit.vgpr_origin(vgpr) {
                SgprOrigin::ConstImmediate { value, .. } => value,
                _ => None,
            },
        )
    }

    /// Generic guard evaluator parameterized by SGPR/VGPR entry constant lookups (shared by
    /// `origin_analysis` and `index_chain`).
    #[inline]
    pub(in crate::rdna2_to_wgsl) fn eval_branch_taken_with(
        &self,
        mut sgpr_const: impl FnMut(u8) -> Option<u32>,
        mut vgpr_const: impl FnMut(u8) -> Option<u32>,
    ) -> Option<bool> {
        match self.kind {
            BlockGuardKind::SgprZeroKillsBranch {
                zero_kill_sgprs,
                ones_kill_sgprs,
                taken_when_zero,
            } => {
                let mut bits = zero_kill_sgprs;
                while bits != 0 {
                    let reg = bits.trailing_zeros() as u8;
                    bits &= bits - 1;
                    if sgpr_const(reg) == Some(0) {
                        return Some(taken_when_zero);
                    }
                }
                let mut bits = ones_kill_sgprs;
                while bits != 0 {
                    let reg = bits.trailing_zeros() as u8;
                    bits &= bits - 1;
                    if sgpr_const(reg) == Some(u32::MAX) {
                        return Some(taken_when_zero);
                    }
                }
                None
            }
            BlockGuardKind::SgprPairZeroKillsBranch {
                zero_kill_pairs,
                ones_kill_pairs,
                taken_when_zero,
            } => {
                let mut bits = zero_kill_pairs;
                while bits != 0 {
                    let lo = bits.trailing_zeros() as u8;
                    bits &= bits - 1;
                    if sgpr_const(lo) == Some(0) && sgpr_const(lo + 1) == Some(0) {
                        return Some(taken_when_zero);
                    }
                }
                let mut bits = ones_kill_pairs;
                while bits != 0 {
                    let lo = bits.trailing_zeros() as u8;
                    bits &= bits - 1;
                    if sgpr_const(lo) == Some(u32::MAX) && sgpr_const(lo + 1) == Some(u32::MAX) {
                        return Some(taken_when_zero);
                    }
                }
                None
            }
            BlockGuardKind::SgprCmpConst {
                reg,
                cmp,
                rhs,
                branch_on_true,
            } => {
                let lhs = sgpr_const(reg)?;
                let cond = cmp.eval(lhs, rhs);
                Some(cond == branch_on_true)
            }
            BlockGuardKind::SgprBitCmp {
                reg,
                bit,
                cmp_one,
                branch_on_true,
            } => {
                let lhs = sgpr_const(reg)?;
                let bit_set = ((lhs >> (bit & 31)) & 1) != 0;
                let scc = bit_set == cmp_one;
                Some(scc == branch_on_true)
            }
            BlockGuardKind::VgprNeConstKillsFallthrough { vgpr, expected } => {
                if vgpr_const(vgpr).is_some_and(|v| v != expected) {
                    Some(true)
                } else {
                    None
                }
            }
        }
    }
}

/// Pre-scan CFG merge blocks (`pred_counts[bid] >= 2`) to build a compact per-block guard table
/// and return `(block_guards, guard_slot_count)`.
pub(in crate::rdna2_to_wgsl) fn detect_block_guards(
    cfg: &ControlFlowGraph,
    active: &[Rdna2Instruction],
    pred_counts: &[usize],
) -> (Vec<Option<BlockGuard>>, usize) {
    let mut guards = vec![None; cfg.blocks.len()];
    let mut slot_count = 0usize;

    for (bid, block) in cfg.blocks.iter().enumerate() {
        if block.synthetic_exit || pred_counts.get(bid).copied().unwrap_or(0) < 2 {
            continue;
        }
        let Terminator::CondBranch {
            kind,
            target,
            fallthrough,
        } = block.terminator
        else {
            continue;
        };
        if target == fallthrough || block.instr_range.is_empty() {
            continue;
        }
        let slice = &active[block.instr_range.clone()];
        let detected = match kind {
            BranchKind::Scc0 => detect_scc_guard(slice, false),
            BranchKind::Scc1 => detect_scc_guard(slice, true),
            BranchKind::Execz => detect_execz_zero_guard(slice),
            BranchKind::Vccz => detect_vccz_zero_guard(slice),
            BranchKind::Vccnz => detect_vccnz_vgpr_guard(slice),
            _ => None,
        };
        if let Some(guard_kind) = detected {
            guards[bid] = Some(BlockGuard {
                target,
                fallthrough,
                kind: guard_kind,
                slot: slot_count,
            });
            slot_count += 1;
        }
    }

    (guards, slot_count)
}

#[inline]
const fn decode_guard_const_u8(src: u8, literal: Option<u32>) -> Option<u32> {
    match src {
        128..=192 => Some((src - 128) as u32),
        193..=208 => Some((-((src - 192) as i32)) as u32),
        255 => literal,
        _ => None,
    }
}

#[inline]
const fn is_inline_neg_one(src: u8, literal: Option<u32>) -> bool {
    src == 193 || (src == 255 && matches!(literal, Some(u32::MAX)))
}

#[inline]
const fn sgpr_bit(reg: u8) -> u128 {
    if reg <= MAX_TRACKED_SGPR {
        1u128 << reg
    } else {
        0
    }
}

#[inline]
const fn sgpr_pair_bit(reg: u8) -> u128 {
    if reg < MAX_TRACKED_SGPR {
        1u128 << reg
    } else {
        0
    }
}

/// Returns `true` only for instructions guaranteed NOT to modify `scc`.
#[inline]
pub(super) fn inst_preserves_scc(inst: &Rdna2Instruction) -> bool {
    match &inst.detail {
        Rdna2Detail::Sopp { .. }
        | Rdna2Detail::Smem { .. }
        | Rdna2Detail::Vop1 { .. }
        | Rdna2Detail::Vop2 { .. }
        | Rdna2Detail::Vop3 { .. }
        | Rdna2Detail::Vop3P { .. }
        | Rdna2Detail::Vopc { .. }
        | Rdna2Detail::Vintrp { .. }
        | Rdna2Detail::Mubuf { .. }
        | Rdna2Detail::Mtbuf { .. }
        | Rdna2Detail::Mimg { .. }
        | Rdna2Detail::Flat { .. }
        | Rdna2Detail::Ds { .. }
        | Rdna2Detail::Exp { .. } => true,
        Rdna2Detail::Sop1 { op, .. } => matches!(*op, 0x03 | 0x04 | 0x05 | 0x06),
        Rdna2Detail::Sopk { op, .. } => matches!(*op, 0x00 | 0x02 | 0x10),
        Rdna2Detail::Sop2 { op, .. } => {
            matches!(*op, 0x0A | 0x0B | 0x24 | 0x25 | 0x26 | 0x32..=0x36)
        }
        Rdna2Detail::Sopc { .. } | Rdna2Detail::Unknown { .. } => false,
    }
}

/// Returns `true` only for instructions guaranteed NOT to modify `exec_lo`/`exec_hi`.
#[inline]
fn inst_preserves_exec(inst: &Rdna2Instruction) -> bool {
    match &inst.detail {
        Rdna2Detail::Sopp { .. }
        | Rdna2Detail::Smem { .. }
        | Rdna2Detail::Sopc { .. }
        | Rdna2Detail::Vop1 { .. }
        | Rdna2Detail::Vop2 { .. }
        | Rdna2Detail::Vop3P { .. }
        | Rdna2Detail::Vintrp { .. }
        | Rdna2Detail::Mubuf { .. }
        | Rdna2Detail::Mtbuf { .. }
        | Rdna2Detail::Mimg { .. }
        | Rdna2Detail::Flat { .. }
        | Rdna2Detail::Ds { .. }
        | Rdna2Detail::Exp { .. } => true,
        Rdna2Detail::Vopc { op, .. } => (*op & 0x10) == 0,
        Rdna2Detail::Vop3 { op, .. } => !(*op <= 0xFF && (*op & 0x10) != 0),
        Rdna2Detail::Sop1 { op, sdst, .. } => {
            *sdst != 126
                && *sdst != 127
                && !matches!(*op, 0x24..=0x2B | 0x37 | 0x38 | 0x3C..=0x45)
        }
        Rdna2Detail::Sopk { sdst, .. } => *sdst != 126 && *sdst != 127,
        Rdna2Detail::Sop2 { sdst, .. } => *sdst != 126 && *sdst != 127,
        Rdna2Detail::Unknown { .. } => false,
    }
}

/// Returns the 128-bit mask of tracked SGPRs overwritten by `inst` (conservative over-approximation).
pub(in crate::rdna2_to_wgsl) fn inst_written_sgpr_mask(inst: &Rdna2Instruction) -> u128 {
    match &inst.detail {
        Rdna2Detail::Sop1 { op, sdst, .. } => {
            let is_pair = matches!(
                *op,
                0x04 | 0x06 | 0x08 | 0x0A | 0x0C | 0x1C | 0x1E | 0x24..=0x2B | 0x2F | 0x37 | 0x38
            );
            let mut m = sgpr_bit(*sdst);
            if is_pair && *sdst < MAX_TRACKED_SGPR {
                m |= sgpr_bit(*sdst + 1);
            }
            m
        }
        Rdna2Detail::Sopk { op, sdst, .. } => {
            if matches!(*op, 0x03..=0x0E) {
                // s_cmpk_* only writes scc
                0
            } else {
                let mut m = sgpr_bit(*sdst);
                if *op == 0x16 && *sdst < MAX_TRACKED_SGPR {
                    m |= sgpr_bit(*sdst + 1);
                }
                m
            }
        }
        Rdna2Detail::Sop2 { op, sdst, .. } => {
            let (pair0, _) = sop2_src_pair_widths(*op);
            let is_pair = pair0 || *op == 0x25;
            let mut m = sgpr_bit(*sdst);
            if is_pair && *sdst < MAX_TRACKED_SGPR {
                m |= sgpr_bit(*sdst + 1);
            }
            m
        }
        Rdna2Detail::Smem { op, sdata, .. } => {
            let count = match *op {
                0x00 | 0x08 => 1u8,
                0x01 | 0x09 => 2,
                0x02 | 0x0A => 4,
                0x03 | 0x0B => 8,
                0x04 | 0x0C => 16,
                _ => 0,
            };
            let mut m = 0u128;
            for k in 0..count {
                m |= sgpr_bit(sdata.saturating_add(k));
            }
            m
        }
        Rdna2Detail::Vop1 { op: 0x02, vdst, .. } => sgpr_bit(*vdst & 0x7F),
        Rdna2Detail::Vop2 { op, .. } if vop2_is_co_ci(*op) => sgpr_bit(106) | sgpr_bit(107),
        Rdna2Detail::Vopc {
            op, src0, literal, ..
        } if (*op & 0x10) == 0 => {
            let dst = vopc_sdwab_sdst(*op, *src0, *literal).unwrap_or(106);
            let mut m = sgpr_bit(dst);
            if (dst & 1) == 0 {
                m |= sgpr_bit(dst.saturating_add(1));
            }
            m
        }
        Rdna2Detail::Vop3 { op, vdst, sdst, .. } => {
            let mut m = 0u128;
            if let Some(sd) = sdst {
                let sd7 = *sd & 0x7F;
                m |= sgpr_bit(sd7);
                // RDNA2 Wave64 64-bit SGPR mask pairs are strictly even-aligned; odd `sd` can
                // only occur in Wave32 mode and writes a single 32-bit SGPR (never `sd + 1`).
                if (sd7 & 1) == 0 {
                    m |= sgpr_bit(sd7.saturating_add(1));
                }
            }
            if *op <= 0xFF && (*op & 0x10) == 0 {
                let sd = *vdst & 0x7F;
                m |= sgpr_bit(sd);
                if (sd & 1) == 0 {
                    m |= sgpr_bit(sd.saturating_add(1));
                }
            } else if matches!(*op, 0x182 | 0x360) {
                m |= sgpr_bit(*vdst & 0x7F);
            }
            m
        }
        Rdna2Detail::Unknown { .. } => u128::MAX,
        _ => 0,
    }
}

/// Returns `true` iff `inst` can write VGPR `vgpr` (conservative).
fn inst_writes_vgpr(inst: &Rdna2Instruction, vgpr: u8) -> bool {
    match &inst.detail {
        Rdna2Detail::Vop1 { op, vdst, src0, .. } => {
            if *op == 0x02 {
                false
            } else if *op == 0x65 {
                *vdst == vgpr || (*src0 >= 256 && *src0 <= 511 && (*src0 - 256) as u8 == vgpr)
            } else {
                *vdst == vgpr
            }
        }
        Rdna2Detail::Vop2 { vdst, .. }
        | Rdna2Detail::Vop3P { vdst, .. }
        | Rdna2Detail::Vintrp { vdst, .. } => *vdst == vgpr,
        Rdna2Detail::Vop3 { op, vdst, src0, .. } => {
            if *op <= 0xFF || matches!(*op, 0x182 | 0x360) {
                false
            } else if *op == 0x1E5 {
                *vdst == vgpr || (*src0 >= 256 && *src0 <= 511 && (*src0 - 256) as u8 == vgpr)
            } else if matches!(*op, 0x280 | 0x2FF..=0x301) {
                *vdst == vgpr || vdst.saturating_add(1) == vgpr
            } else {
                *vdst == vgpr
            }
        }
        Rdna2Detail::Mubuf { vdata, .. }
        | Rdna2Detail::Mtbuf { vdata, .. }
        | Rdna2Detail::Mimg { vdata, .. } => vgpr >= *vdata && vgpr < vdata.saturating_add(4),
        Rdna2Detail::Flat { vdst, .. } | Rdna2Detail::Ds { vdst, .. } => {
            vgpr >= *vdst && vgpr < vdst.saturating_add(4)
        }
        Rdna2Detail::Unknown { .. } => true,
        _ => false,
    }
}

/// Propagate dual `(need_zero, need_ones)` candidate 32-bit SGPR masks backward through `prefix`.
///
/// Invariant: for every SGPR `g` in `need_zero` (resp. `need_ones`), `g == 0` (resp. `g == u32::MAX`)
/// at block entry guarantees that the original guard value at the end of `prefix` is `0`.
fn backprop_zero_kill_sgprs(
    prefix: &[Rdna2Instruction],
    mut need_zero: u128,
    mut need_ones: u128,
) -> (u128, u128) {
    for inst in prefix.iter().rev() {
        if need_zero == 0 && need_ones == 0 {
            break;
        }
        if inst.truncated {
            return (0, 0);
        }
        let written = inst_written_sgpr_mask(inst);
        if (written & (need_zero | need_ones)) == 0 {
            continue;
        }
        match &inst.detail {
            // `s_and_b32 sdst, a, b`: `a == 0 || b == 0 => sdst == 0`.
            Rdna2Detail::Sop2 {
                op: 0x0E,
                sdst,
                ssrc0,
                ssrc1,
                ..
            } => {
                let dst_b = sgpr_bit(*sdst);
                let was_zero = (need_zero & dst_b) != 0;
                need_zero &= !written;
                need_ones &= !written;
                if was_zero {
                    need_zero |= sgpr_bit(*ssrc0) | sgpr_bit(*ssrc1);
                }
            }
            // `s_or_b32 sdst, a, b`: `a == ~0 || b == ~0 => sdst == ~0`.
            Rdna2Detail::Sop2 {
                op: 0x10,
                sdst,
                ssrc0,
                ssrc1,
                ..
            } => {
                let dst_b = sgpr_bit(*sdst);
                let was_ones = (need_ones & dst_b) != 0;
                need_zero &= !written;
                need_ones &= !written;
                if was_ones {
                    need_ones |= sgpr_bit(*ssrc0) | sgpr_bit(*ssrc1);
                }
            }
            // `s_andn2_b32 sdst, a, b` (`a & ~b`): `a == 0 || b == ~0 => sdst == 0`.
            Rdna2Detail::Sop2 {
                op: 0x14,
                sdst,
                ssrc0,
                ssrc1,
                ..
            } => {
                let dst_b = sgpr_bit(*sdst);
                let was_zero = (need_zero & dst_b) != 0;
                need_zero &= !written;
                need_ones &= !written;
                if was_zero {
                    need_zero |= sgpr_bit(*ssrc0);
                    need_ones |= sgpr_bit(*ssrc1);
                }
            }
            // `s_orn2_b32 sdst, a, b` (`a | ~b`): `a == ~0 || b == 0 => sdst == ~0`.
            Rdna2Detail::Sop2 {
                op: 0x16,
                sdst,
                ssrc0,
                ssrc1,
                ..
            } => {
                let dst_b = sgpr_bit(*sdst);
                let was_ones = (need_ones & dst_b) != 0;
                need_zero &= !written;
                need_ones &= !written;
                if was_ones {
                    need_ones |= sgpr_bit(*ssrc0);
                    need_zero |= sgpr_bit(*ssrc1);
                }
            }
            // `s_nand_b32 sdst, a, b`: `a == 0 || b == 0 => sdst == ~0`.
            Rdna2Detail::Sop2 {
                op: 0x18,
                sdst,
                ssrc0,
                ssrc1,
                ..
            } => {
                let dst_b = sgpr_bit(*sdst);
                let was_ones = (need_ones & dst_b) != 0;
                need_zero &= !written;
                need_ones &= !written;
                if was_ones {
                    need_zero |= sgpr_bit(*ssrc0) | sgpr_bit(*ssrc1);
                }
            }
            // `s_nor_b32 sdst, a, b`: `a == ~0 || b == ~0 => sdst == 0`.
            Rdna2Detail::Sop2 {
                op: 0x1A,
                sdst,
                ssrc0,
                ssrc1,
                ..
            } => {
                let dst_b = sgpr_bit(*sdst);
                let was_zero = (need_zero & dst_b) != 0;
                need_zero &= !written;
                need_ones &= !written;
                if was_zero {
                    need_ones |= sgpr_bit(*ssrc0) | sgpr_bit(*ssrc1);
                }
            }
            // `s_mov_b32 sdst, src0`
            Rdna2Detail::Sop1 {
                op: 0x03,
                sdst,
                ssrc0,
                ..
            } => {
                let dst_b = sgpr_bit(*sdst);
                let was_zero = (need_zero & dst_b) != 0;
                let was_ones = (need_ones & dst_b) != 0;
                need_zero &= !written;
                need_ones &= !written;
                if was_zero {
                    need_zero |= sgpr_bit(*ssrc0);
                }
                if was_ones {
                    need_ones |= sgpr_bit(*ssrc0);
                }
            }
            // `s_not_b32 sdst, src0`: flips zero <-> all-ones.
            Rdna2Detail::Sop1 {
                op: 0x07,
                sdst,
                ssrc0,
                ..
            } => {
                let dst_b = sgpr_bit(*sdst);
                let was_zero = (need_zero & dst_b) != 0;
                let was_ones = (need_ones & dst_b) != 0;
                need_zero &= !written;
                need_ones &= !written;
                if was_zero {
                    need_ones |= sgpr_bit(*ssrc0);
                }
                if was_ones {
                    need_zero |= sgpr_bit(*ssrc0);
                }
            }
            _ => {
                need_zero &= !written;
                need_ones &= !written;
            }
        }
    }
    (need_zero, need_ones)
}

/// Wave64 64-bit SGPR pair analogue of [`backprop_zero_kill_sgprs`].
///
/// Bit `lo` in `need_zero` (resp. `need_ones`) represents the 64-bit pair `s[lo:lo+1]` being
/// `0u64` (resp. `u64::MAX`) at block entry, guaranteeing the guard value at the end of `prefix`
/// is `0u64`.
fn backprop_zero_kill_sgpr_pairs(
    prefix: &[Rdna2Instruction],
    mut need_zero: u128,
    mut need_ones: u128,
) -> (u128, u128) {
    for inst in prefix.iter().rev() {
        if need_zero == 0 && need_ones == 0 {
            break;
        }
        if inst.truncated {
            return (0, 0);
        }
        let written = inst_written_sgpr_mask(inst);
        // Any write to `r` touches pairs starting at `r` and `r - 1`.
        let touched_pairs = written | (written >> 1);
        if (touched_pairs & (need_zero | need_ones)) == 0 {
            continue;
        }
        match &inst.detail {
            // `s_and_b64 sdst, a, b`: `a == 0 || b == 0 => sdst == 0`.
            Rdna2Detail::Sop2 {
                op: 0x0F,
                sdst,
                ssrc0,
                ssrc1,
                ..
            } => {
                let dst_b = sgpr_pair_bit(*sdst);
                let was_zero = (need_zero & dst_b) != 0;
                need_zero &= !touched_pairs;
                need_ones &= !touched_pairs;
                if was_zero {
                    need_zero |= sgpr_pair_bit(*ssrc0) | sgpr_pair_bit(*ssrc1);
                }
            }
            // `s_or_b64 sdst, a, b`: `a == ~0 || b == ~0 => sdst == ~0`.
            Rdna2Detail::Sop2 {
                op: 0x11,
                sdst,
                ssrc0,
                ssrc1,
                ..
            } => {
                let dst_b = sgpr_pair_bit(*sdst);
                let was_ones = (need_ones & dst_b) != 0;
                need_zero &= !touched_pairs;
                need_ones &= !touched_pairs;
                if was_ones {
                    need_ones |= sgpr_pair_bit(*ssrc0) | sgpr_pair_bit(*ssrc1);
                }
            }
            // `s_andn2_b64 sdst, a, b` (`a & ~b`): `a == 0 || b == ~0 => sdst == 0`.
            Rdna2Detail::Sop2 {
                op: 0x15,
                sdst,
                ssrc0,
                ssrc1,
                ..
            } => {
                let dst_b = sgpr_pair_bit(*sdst);
                let was_zero = (need_zero & dst_b) != 0;
                need_zero &= !touched_pairs;
                need_ones &= !touched_pairs;
                if was_zero {
                    need_zero |= sgpr_pair_bit(*ssrc0);
                    need_ones |= sgpr_pair_bit(*ssrc1);
                }
            }
            // `s_orn2_b64 sdst, a, b` (`a | ~b`): `a == ~0 || b == 0 => sdst == ~0`.
            Rdna2Detail::Sop2 {
                op: 0x17,
                sdst,
                ssrc0,
                ssrc1,
                ..
            } => {
                let dst_b = sgpr_pair_bit(*sdst);
                let was_ones = (need_ones & dst_b) != 0;
                need_zero &= !touched_pairs;
                need_ones &= !touched_pairs;
                if was_ones {
                    need_ones |= sgpr_pair_bit(*ssrc0);
                    need_zero |= sgpr_pair_bit(*ssrc1);
                }
            }
            // `s_nand_b64 sdst, a, b`: `a == 0 || b == 0 => sdst == ~0`.
            Rdna2Detail::Sop2 {
                op: 0x19,
                sdst,
                ssrc0,
                ssrc1,
                ..
            } => {
                let dst_b = sgpr_pair_bit(*sdst);
                let was_ones = (need_ones & dst_b) != 0;
                need_zero &= !touched_pairs;
                need_ones &= !touched_pairs;
                if was_ones {
                    need_zero |= sgpr_pair_bit(*ssrc0) | sgpr_pair_bit(*ssrc1);
                }
            }
            // `s_nor_b64 sdst, a, b`: `a == ~0 || b == ~0 => sdst == 0`.
            Rdna2Detail::Sop2 {
                op: 0x1B,
                sdst,
                ssrc0,
                ssrc1,
                ..
            } => {
                let dst_b = sgpr_pair_bit(*sdst);
                let was_zero = (need_zero & dst_b) != 0;
                need_zero &= !touched_pairs;
                need_ones &= !touched_pairs;
                if was_zero {
                    need_ones |= sgpr_pair_bit(*ssrc0) | sgpr_pair_bit(*ssrc1);
                }
            }
            // `s_mov_b64 sdst, src0`
            Rdna2Detail::Sop1 {
                op: 0x04,
                sdst,
                ssrc0,
                ..
            } => {
                let dst_b = sgpr_pair_bit(*sdst);
                let was_zero = (need_zero & dst_b) != 0;
                let was_ones = (need_ones & dst_b) != 0;
                need_zero &= !touched_pairs;
                need_ones &= !touched_pairs;
                if was_zero {
                    need_zero |= sgpr_pair_bit(*ssrc0);
                }
                if was_ones {
                    need_ones |= sgpr_pair_bit(*ssrc0);
                }
            }
            // `s_not_b64 sdst, src0`: flips zero <-> all-ones.
            Rdna2Detail::Sop1 {
                op: 0x08,
                sdst,
                ssrc0,
                ..
            } => {
                let dst_b = sgpr_pair_bit(*sdst);
                let was_zero = (need_zero & dst_b) != 0;
                let was_ones = (need_ones & dst_b) != 0;
                need_zero &= !touched_pairs;
                need_ones &= !touched_pairs;
                if was_zero {
                    need_ones |= sgpr_pair_bit(*ssrc0);
                }
                if was_ones {
                    need_zero |= sgpr_pair_bit(*ssrc0);
                }
            }
            _ => {
                need_zero &= !touched_pairs;
                need_ones &= !touched_pairs;
            }
        }
    }
    (need_zero, need_ones)
}

/// Trace a single SGPR backward through `s_mov_b32` copies inside `prefix`.
/// Returns `None` if `reg` is modified by any other instruction before the guard.
fn backprop_copy_sgpr(prefix: &[Rdna2Instruction], mut reg: u8) -> Option<u8> {
    if reg > MAX_TRACKED_SGPR {
        return None;
    }
    for inst in prefix.iter().rev() {
        if inst.truncated {
            return None;
        }
        let written = inst_written_sgpr_mask(inst);
        if (written & sgpr_bit(reg)) == 0 {
            continue;
        }
        match &inst.detail {
            Rdna2Detail::Sop1 {
                op: 0x03,
                sdst,
                ssrc0,
                ..
            } if *sdst == reg && *ssrc0 <= MAX_TRACKED_SGPR => {
                reg = *ssrc0;
            }
            _ => return None,
        }
    }
    Some(reg)
}

fn sopc_to_guard_cmp(op: u8) -> Option<GuardCmp> {
    match op {
        0x00 => Some(GuardCmp::Eq),
        0x01 => Some(GuardCmp::Ne),
        0x02 => Some(GuardCmp::GtI),
        0x03 => Some(GuardCmp::GeI),
        0x04 => Some(GuardCmp::LtI),
        0x05 => Some(GuardCmp::LeI),
        0x06 => Some(GuardCmp::Eq),
        0x07 => Some(GuardCmp::Ne),
        0x08 => Some(GuardCmp::GtU),
        0x09 => Some(GuardCmp::GeU),
        0x0A => Some(GuardCmp::LtU),
        0x0B => Some(GuardCmp::LeU),
        _ => None,
    }
}

fn sopk_to_guard_cmp(op: u8) -> Option<(GuardCmp, bool)> {
    match op {
        0x03 => Some((GuardCmp::Eq, true)),
        0x04 => Some((GuardCmp::Ne, true)),
        0x05 => Some((GuardCmp::GtI, true)),
        0x06 => Some((GuardCmp::GeI, true)),
        0x07 => Some((GuardCmp::LtI, true)),
        0x08 => Some((GuardCmp::LeI, true)),
        0x09 => Some((GuardCmp::Eq, false)),
        0x0A => Some((GuardCmp::Ne, false)),
        0x0B => Some((GuardCmp::GtU, false)),
        0x0C => Some((GuardCmp::GeU, false)),
        0x0D => Some((GuardCmp::LtU, false)),
        0x0E => Some((GuardCmp::LeU, false)),
        _ => None,
    }
}

fn detect_scc_guard(slice: &[Rdna2Instruction], branch_on_scc1: bool) -> Option<BlockGuardKind> {
    for idx in (0..slice.len().saturating_sub(1)).rev() {
        let inst = &slice[idx];
        if inst.truncated {
            return None;
        }
        if inst_preserves_scc(inst) {
            continue;
        }
        let prefix = &slice[..idx];
        match &inst.detail {
            // `s_and_b32 dst, a, b` -> scc = ((a & b) != 0); a==0 || b==0 => scc==0
            Rdna2Detail::Sop2 {
                op: 0x0E,
                ssrc0,
                ssrc1,
                ..
            } => {
                let (zero_m, ones_m) =
                    backprop_zero_kill_sgprs(prefix, sgpr_bit(*ssrc0) | sgpr_bit(*ssrc1), 0);
                return (zero_m != 0 || ones_m != 0).then_some(BlockGuardKind::SgprZeroKillsBranch {
                    zero_kill_sgprs: zero_m,
                    ones_kill_sgprs: ones_m,
                    taken_when_zero: !branch_on_scc1,
                });
            }
            // `s_andn2_b32 dst, a, b` -> scc = ((a & ~b) != 0); a==0 || b==~0 => scc==0
            Rdna2Detail::Sop2 {
                op: 0x14,
                ssrc0,
                ssrc1,
                ..
            } => {
                let (zero_m, ones_m) =
                    backprop_zero_kill_sgprs(prefix, sgpr_bit(*ssrc0), sgpr_bit(*ssrc1));
                return (zero_m != 0 || ones_m != 0).then_some(BlockGuardKind::SgprZeroKillsBranch {
                    zero_kill_sgprs: zero_m,
                    ones_kill_sgprs: ones_m,
                    taken_when_zero: !branch_on_scc1,
                });
            }
            // `s_and_saveexec_b32 dst, ssrc0` -> scc = ((exec & ssrc0) != 0); ssrc0==0 => scc==0
            Rdna2Detail::Sop1 {
                op: 0x3C, ssrc0, ..
            } => {
                let (zero_m, ones_m) = backprop_zero_kill_sgprs(prefix, sgpr_bit(*ssrc0), 0);
                return (zero_m != 0 || ones_m != 0).then_some(BlockGuardKind::SgprZeroKillsBranch {
                    zero_kill_sgprs: zero_m,
                    ones_kill_sgprs: ones_m,
                    taken_when_zero: !branch_on_scc1,
                });
            }
            // `s_andn2_saveexec_b32 dst, ssrc0` -> scc = ((exec & ~ssrc0) != 0); ssrc0==~0 => scc==0
            Rdna2Detail::Sop1 {
                op: 0x40, ssrc0, ..
            } => {
                let (zero_m, ones_m) = backprop_zero_kill_sgprs(prefix, 0, sgpr_bit(*ssrc0));
                return (zero_m != 0 || ones_m != 0).then_some(BlockGuardKind::SgprZeroKillsBranch {
                    zero_kill_sgprs: zero_m,
                    ones_kill_sgprs: ones_m,
                    taken_when_zero: !branch_on_scc1,
                });
            }
            // Wave64 `s_and_b64 dst, a, b` -> scc = ((a & b) != 0); a==0 || b==0 => scc==0
            Rdna2Detail::Sop2 {
                op: 0x0F,
                ssrc0,
                ssrc1,
                ..
            } => {
                let (zero_p, ones_p) = backprop_zero_kill_sgpr_pairs(
                    prefix,
                    sgpr_pair_bit(*ssrc0) | sgpr_pair_bit(*ssrc1),
                    0,
                );
                return (zero_p != 0 || ones_p != 0).then_some(
                    BlockGuardKind::SgprPairZeroKillsBranch {
                        zero_kill_pairs: zero_p,
                        ones_kill_pairs: ones_p,
                        taken_when_zero: !branch_on_scc1,
                    },
                );
            }
            // Wave64 `s_andn2_b64 dst, a, b` -> scc = ((a & ~b) != 0); a==0 || b==~0 => scc==0
            Rdna2Detail::Sop2 {
                op: 0x15,
                ssrc0,
                ssrc1,
                ..
            } => {
                let (zero_p, ones_p) = backprop_zero_kill_sgpr_pairs(
                    prefix,
                    sgpr_pair_bit(*ssrc0),
                    sgpr_pair_bit(*ssrc1),
                );
                return (zero_p != 0 || ones_p != 0).then_some(
                    BlockGuardKind::SgprPairZeroKillsBranch {
                        zero_kill_pairs: zero_p,
                        ones_kill_pairs: ones_p,
                        taken_when_zero: !branch_on_scc1,
                    },
                );
            }
            // Wave64 `s_and_saveexec_b64 dst, ssrc0` -> scc = ((exec & ssrc0) != 0); ssrc0==0 => scc==0
            Rdna2Detail::Sop1 {
                op: 0x24, ssrc0, ..
            } => {
                let (zero_p, ones_p) =
                    backprop_zero_kill_sgpr_pairs(prefix, sgpr_pair_bit(*ssrc0), 0);
                return (zero_p != 0 || ones_p != 0).then_some(
                    BlockGuardKind::SgprPairZeroKillsBranch {
                        zero_kill_pairs: zero_p,
                        ones_kill_pairs: ones_p,
                        taken_when_zero: !branch_on_scc1,
                    },
                );
            }
            // Wave64 `s_andn2_saveexec_b64 dst, ssrc0` -> scc = ((exec & ~ssrc0) != 0); ssrc0==~0 => scc==0
            Rdna2Detail::Sop1 {
                op: 0x28, ssrc0, ..
            } => {
                let (zero_p, ones_p) =
                    backprop_zero_kill_sgpr_pairs(prefix, 0, sgpr_pair_bit(*ssrc0));
                return (zero_p != 0 || ones_p != 0).then_some(
                    BlockGuardKind::SgprPairZeroKillsBranch {
                        zero_kill_pairs: zero_p,
                        ones_kill_pairs: ones_p,
                        taken_when_zero: !branch_on_scc1,
                    },
                );
            }
            // `s_bitcmp0_b32` (0x0C) / `s_bitcmp1_b32` (0x0D)
            Rdna2Detail::Sopc {
                op: op @ (0x0C | 0x0D),
                ssrc0,
                ssrc1,
                literal,
            } => {
                let bit = decode_guard_const_u8(*ssrc1, *literal)?;
                let entry_reg = backprop_copy_sgpr(prefix, *ssrc0)?;
                return Some(BlockGuardKind::SgprBitCmp {
                    reg: entry_reg,
                    bit: (bit & 31) as u8,
                    cmp_one: *op == 0x0D,
                    branch_on_true: branch_on_scc1,
                });
            }
            // All 12 SOPC scalar comparisons against any constant
            Rdna2Detail::Sopc {
                op,
                ssrc0,
                ssrc1,
                literal,
            } => {
                let cmp = sopc_to_guard_cmp(*op)?;
                let (reg, eff_cmp, rhs) = if *ssrc0 <= MAX_TRACKED_SGPR
                    && let Some(k) = decode_guard_const_u8(*ssrc1, *literal)
                {
                    (*ssrc0, cmp, k)
                } else if *ssrc1 <= MAX_TRACKED_SGPR
                    && let Some(k) = decode_guard_const_u8(*ssrc0, *literal)
                {
                    (*ssrc1, cmp.swap_operands(), k)
                } else {
                    return None;
                };
                if let Some(entry_reg) = backprop_copy_sgpr(prefix, reg) {
                    return Some(BlockGuardKind::SgprCmpConst {
                        reg: entry_reg,
                        cmp: eff_cmp,
                        rhs,
                        branch_on_true: branch_on_scc1,
                    });
                }
                if rhs == 0
                    && matches!(eff_cmp, GuardCmp::Eq | GuardCmp::Ne | GuardCmp::GtU)
                {
                    let (zero_m, ones_m) = backprop_zero_kill_sgprs(prefix, sgpr_bit(reg), 0);
                    let scc_when_zero = matches!(eff_cmp, GuardCmp::Eq);
                    return (zero_m != 0 || ones_m != 0).then_some(
                        BlockGuardKind::SgprZeroKillsBranch {
                            zero_kill_sgprs: zero_m,
                            ones_kill_sgprs: ones_m,
                            taken_when_zero: scc_when_zero == branch_on_scc1,
                        },
                    );
                }
                return None;
            }
            // All 12 SOPK scalar comparisons against any 16-bit constant
            Rdna2Detail::Sopk {
                op, sdst, simm16, ..
            } => {
                let (cmp, is_signed) = sopk_to_guard_cmp(*op)?;
                let rhs = if is_signed {
                    i32::from(*simm16) as u32
                } else {
                    u32::from(*simm16 as u16)
                };
                if let Some(entry_reg) = backprop_copy_sgpr(prefix, *sdst) {
                    return Some(BlockGuardKind::SgprCmpConst {
                        reg: entry_reg,
                        cmp,
                        rhs,
                        branch_on_true: branch_on_scc1,
                    });
                }
                if rhs == 0 && matches!(cmp, GuardCmp::Eq | GuardCmp::Ne | GuardCmp::GtU) {
                    let (zero_m, ones_m) = backprop_zero_kill_sgprs(prefix, sgpr_bit(*sdst), 0);
                    let scc_when_zero = matches!(cmp, GuardCmp::Eq);
                    return (zero_m != 0 || ones_m != 0).then_some(
                        BlockGuardKind::SgprZeroKillsBranch {
                            zero_kill_sgprs: zero_m,
                            ones_kill_sgprs: ones_m,
                            taken_when_zero: scc_when_zero == branch_on_scc1,
                        },
                    );
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

fn detect_execz_zero_guard(slice: &[Rdna2Instruction]) -> Option<BlockGuardKind> {
    for idx in (0..slice.len().saturating_sub(1)).rev() {
        let inst = &slice[idx];
        if inst.truncated {
            return None;
        }
        if inst_preserves_exec(inst) {
            continue;
        }
        let prefix = &slice[..idx];
        match &inst.detail {
            // 32-bit `s_and_b32 exec_lo, a, b`
            Rdna2Detail::Sop2 {
                op: 0x0E,
                sdst: 126,
                ssrc0,
                ssrc1,
                ..
            } => {
                let (zero_m, ones_m) =
                    backprop_zero_kill_sgprs(prefix, sgpr_bit(*ssrc0) | sgpr_bit(*ssrc1), 0);
                return (zero_m != 0 || ones_m != 0).then_some(BlockGuardKind::SgprZeroKillsBranch {
                    zero_kill_sgprs: zero_m,
                    ones_kill_sgprs: ones_m,
                    taken_when_zero: true,
                });
            }
            // 32-bit `s_andn2_b32 exec_lo, a, b`
            Rdna2Detail::Sop2 {
                op: 0x14,
                sdst: 126,
                ssrc0,
                ssrc1,
                ..
            } => {
                let (zero_m, ones_m) =
                    backprop_zero_kill_sgprs(prefix, sgpr_bit(*ssrc0), sgpr_bit(*ssrc1));
                return (zero_m != 0 || ones_m != 0).then_some(BlockGuardKind::SgprZeroKillsBranch {
                    zero_kill_sgprs: zero_m,
                    ones_kill_sgprs: ones_m,
                    taken_when_zero: true,
                });
            }
            // 32-bit `s_and_saveexec_b32 dst, ssrc0` or `s_mov_b32 exec_lo, ssrc0`
            Rdna2Detail::Sop1 {
                op: 0x3C, ssrc0, ..
            }
            | Rdna2Detail::Sop1 {
                op: 0x03,
                sdst: 126,
                ssrc0,
                ..
            } => {
                let (zero_m, ones_m) = backprop_zero_kill_sgprs(prefix, sgpr_bit(*ssrc0), 0);
                return (zero_m != 0 || ones_m != 0).then_some(BlockGuardKind::SgprZeroKillsBranch {
                    zero_kill_sgprs: zero_m,
                    ones_kill_sgprs: ones_m,
                    taken_when_zero: true,
                });
            }
            // 32-bit `s_andn2_saveexec_b32 dst, ssrc0`
            Rdna2Detail::Sop1 {
                op: 0x40, ssrc0, ..
            } => {
                let (zero_m, ones_m) = backprop_zero_kill_sgprs(prefix, 0, sgpr_bit(*ssrc0));
                return (zero_m != 0 || ones_m != 0).then_some(BlockGuardKind::SgprZeroKillsBranch {
                    zero_kill_sgprs: zero_m,
                    ones_kill_sgprs: ones_m,
                    taken_when_zero: true,
                });
            }
            // 64-bit `s_and_b64 exec, a, b`
            Rdna2Detail::Sop2 {
                op: 0x0F,
                sdst: 126,
                ssrc0,
                ssrc1,
                ..
            } => {
                let (zero_p, ones_p) = backprop_zero_kill_sgpr_pairs(
                    prefix,
                    sgpr_pair_bit(*ssrc0) | sgpr_pair_bit(*ssrc1),
                    0,
                );
                return (zero_p != 0 || ones_p != 0).then_some(
                    BlockGuardKind::SgprPairZeroKillsBranch {
                        zero_kill_pairs: zero_p,
                        ones_kill_pairs: ones_p,
                        taken_when_zero: true,
                    },
                );
            }
            // 64-bit `s_andn2_b64 exec, a, b`
            Rdna2Detail::Sop2 {
                op: 0x15,
                sdst: 126,
                ssrc0,
                ssrc1,
                ..
            } => {
                let (zero_p, ones_p) = backprop_zero_kill_sgpr_pairs(
                    prefix,
                    sgpr_pair_bit(*ssrc0),
                    sgpr_pair_bit(*ssrc1),
                );
                return (zero_p != 0 || ones_p != 0).then_some(
                    BlockGuardKind::SgprPairZeroKillsBranch {
                        zero_kill_pairs: zero_p,
                        ones_kill_pairs: ones_p,
                        taken_when_zero: true,
                    },
                );
            }
            // 64-bit `s_and_saveexec_b64 dst, ssrc0` or `s_mov_b64 exec, ssrc0`
            Rdna2Detail::Sop1 {
                op: 0x24, ssrc0, ..
            }
            | Rdna2Detail::Sop1 {
                op: 0x04,
                sdst: 126,
                ssrc0,
                ..
            } => {
                let (zero_p, ones_p) =
                    backprop_zero_kill_sgpr_pairs(prefix, sgpr_pair_bit(*ssrc0), 0);
                return (zero_p != 0 || ones_p != 0).then_some(
                    BlockGuardKind::SgprPairZeroKillsBranch {
                        zero_kill_pairs: zero_p,
                        ones_kill_pairs: ones_p,
                        taken_when_zero: true,
                    },
                );
            }
            // 64-bit `s_andn2_saveexec_b64 dst, ssrc0`
            Rdna2Detail::Sop1 {
                op: 0x28, ssrc0, ..
            } => {
                let (zero_p, ones_p) =
                    backprop_zero_kill_sgpr_pairs(prefix, 0, sgpr_pair_bit(*ssrc0));
                return (zero_p != 0 || ones_p != 0).then_some(
                    BlockGuardKind::SgprPairZeroKillsBranch {
                        zero_kill_pairs: zero_p,
                        ones_kill_pairs: ones_p,
                        taken_when_zero: true,
                    },
                );
            }
            _ => return None,
        }
    }
    None
}

fn detect_vccz_zero_guard(slice: &[Rdna2Instruction]) -> Option<BlockGuardKind> {
    let vcc_mask = sgpr_bit(106) | sgpr_bit(107);
    for idx in (0..slice.len().saturating_sub(1)).rev() {
        let inst = &slice[idx];
        if inst.truncated {
            return None;
        }
        if (inst_written_sgpr_mask(inst) & vcc_mask) == 0 {
            continue;
        }
        let prefix = &slice[..idx];
        match &inst.detail {
            Rdna2Detail::Sop2 {
                op: 0x0E,
                sdst: 106,
                ssrc0,
                ssrc1,
                ..
            } => {
                let (zero_m, ones_m) =
                    backprop_zero_kill_sgprs(prefix, sgpr_bit(*ssrc0) | sgpr_bit(*ssrc1), 0);
                return (zero_m != 0 || ones_m != 0).then_some(BlockGuardKind::SgprZeroKillsBranch {
                    zero_kill_sgprs: zero_m,
                    ones_kill_sgprs: ones_m,
                    taken_when_zero: true,
                });
            }
            Rdna2Detail::Sop2 {
                op: 0x14,
                sdst: 106,
                ssrc0,
                ssrc1,
                ..
            } => {
                let (zero_m, ones_m) =
                    backprop_zero_kill_sgprs(prefix, sgpr_bit(*ssrc0), sgpr_bit(*ssrc1));
                return (zero_m != 0 || ones_m != 0).then_some(BlockGuardKind::SgprZeroKillsBranch {
                    zero_kill_sgprs: zero_m,
                    ones_kill_sgprs: ones_m,
                    taken_when_zero: true,
                });
            }
            Rdna2Detail::Sop1 {
                op: 0x03,
                sdst: 106,
                ssrc0,
                ..
            } => {
                let (zero_m, ones_m) = backprop_zero_kill_sgprs(prefix, sgpr_bit(*ssrc0), 0);
                return (zero_m != 0 || ones_m != 0).then_some(BlockGuardKind::SgprZeroKillsBranch {
                    zero_kill_sgprs: zero_m,
                    ones_kill_sgprs: ones_m,
                    taken_when_zero: true,
                });
            }
            Rdna2Detail::Sop2 {
                op: 0x0F,
                sdst: 106,
                ssrc0,
                ssrc1,
                ..
            } => {
                let (zero_p, ones_p) = backprop_zero_kill_sgpr_pairs(
                    prefix,
                    sgpr_pair_bit(*ssrc0) | sgpr_pair_bit(*ssrc1),
                    0,
                );
                return (zero_p != 0 || ones_p != 0).then_some(
                    BlockGuardKind::SgprPairZeroKillsBranch {
                        zero_kill_pairs: zero_p,
                        ones_kill_pairs: ones_p,
                        taken_when_zero: true,
                    },
                );
            }
            Rdna2Detail::Sop2 {
                op: 0x15,
                sdst: 106,
                ssrc0,
                ssrc1,
                ..
            } => {
                let (zero_p, ones_p) = backprop_zero_kill_sgpr_pairs(
                    prefix,
                    sgpr_pair_bit(*ssrc0),
                    sgpr_pair_bit(*ssrc1),
                );
                return (zero_p != 0 || ones_p != 0).then_some(
                    BlockGuardKind::SgprPairZeroKillsBranch {
                        zero_kill_pairs: zero_p,
                        ones_kill_pairs: ones_p,
                        taken_when_zero: true,
                    },
                );
            }
            Rdna2Detail::Sop1 {
                op: 0x04,
                sdst: 106,
                ssrc0,
                ..
            } => {
                let (zero_p, ones_p) =
                    backprop_zero_kill_sgpr_pairs(prefix, sgpr_pair_bit(*ssrc0), 0);
                return (zero_p != 0 || ones_p != 0).then_some(
                    BlockGuardKind::SgprPairZeroKillsBranch {
                        zero_kill_pairs: zero_p,
                        ones_kill_pairs: ones_p,
                        taken_when_zero: true,
                    },
                );
            }
            _ => return None,
        }
    }
    None
}

/// Detect the compiler's wave-wide constant-sentinel check before `s_cbranch_vccnz`:
///
/// Direct form:
/// ```text
///   v_cmp_eq_u32 vcc, -1, vGuard
///   s_andn2_b32 vcc_lo, exec_lo, vcc_lo
///   s_cbranch_vccnz target
/// ```
///
/// OR-combined form (used when multiple skip conditions are combined before one branch):
/// ```text
///   v_cmp_eq_u32 vcc, -1, vGuard
///   s_andn2_b32 sA, exec_lo, vcc_lo   ; or `s_xor_b32 sA, vcc_lo, -1` / `s_not_b32 sA, vcc_lo`
///   s_or_b32 sB, sOther, sA
///   s_and_b32 vcc_lo, exec_lo, sB
///   s_cbranch_vccnz target
/// ```
///
/// When `vGuard` is a constant != `-1` (e.g., `v_mov_b32 vGuard, 0` on the skip arm), `vcc` is
/// `0` for all lanes, so `sA` covers every bit of `exec_lo` (`exec_lo` or `0xFFFF_FFFF`),
/// `(sB & exec_lo) = exec_lo`, and `vcc_lo = exec_lo`, jumping to `target` for every active wave.
fn detect_vccnz_vgpr_guard(slice: &[Rdna2Instruction]) -> Option<BlockGuardKind> {
    let vcc_mask = sgpr_bit(106) | sgpr_bit(107);
    let mut andn2_idx: Option<usize> = None;
    let mut exec_cover_sgprs: u128 = 0;

    for idx in (0..slice.len().saturating_sub(1)).rev() {
        let inst = &slice[idx];
        if inst.truncated || !inst_preserves_exec(inst) {
            return None;
        }
        if exec_cover_sgprs == 0 {
            if (inst_written_sgpr_mask(inst) & vcc_mask) == 0 {
                continue;
            }
            match &inst.detail {
                // Direct: `s_andn2_b{32,64} vcc, exec, vcc`, `s_xor_b{32,64} vcc, vcc, -1`,
                // or `s_not_b{32,64} vcc, vcc`.
                Rdna2Detail::Sop2 {
                    op: 0x14 | 0x15,
                    sdst: 106,
                    ssrc0: 126,
                    ssrc1: 106,
                    ..
                }
                | Rdna2Detail::Sop1 {
                    op: 0x07 | 0x08,
                    sdst: 106,
                    ssrc0: 106,
                    ..
                } => {
                    andn2_idx = Some(idx);
                    break;
                }
                Rdna2Detail::Sop2 {
                    op: 0x12 | 0x13,
                    sdst: 106,
                    ssrc0,
                    ssrc1,
                    literal,
                } if (*ssrc0 == 106 && is_inline_neg_one(*ssrc1, *literal))
                    || (*ssrc1 == 106 && is_inline_neg_one(*ssrc0, *literal)) =>
                {
                    andn2_idx = Some(idx);
                    break;
                }
                // Combined: `s_and_b{32,64} vcc, exec, sReg` (or `sReg, exec`)
                Rdna2Detail::Sop2 {
                    op: 0x0E | 0x0F,
                    sdst: 106,
                    ssrc0: 126,
                    ssrc1,
                    ..
                } => {
                    exec_cover_sgprs = sgpr_bit(*ssrc1);
                }
                Rdna2Detail::Sop2 {
                    op: 0x0E | 0x0F,
                    sdst: 106,
                    ssrc0,
                    ssrc1: 126,
                    ..
                } => {
                    exec_cover_sgprs = sgpr_bit(*ssrc0);
                }
                _ => return None,
            }
            if exec_cover_sgprs == 0 {
                return None;
            }
        } else {
            let written = inst_written_sgpr_mask(inst);
            if (written & exec_cover_sgprs) == 0 {
                continue;
            }
            match &inst.detail {
                // `s_andn2_b{32,64} sDst, exec, vcc` / `s_not_b{32,64} sDst, vcc` /
                // `s_xor_b{32,64} sDst, vcc, -1`: covered when `vcc == 0`!
                Rdna2Detail::Sop2 {
                    op: 0x14 | 0x15,
                    sdst,
                    ssrc0: 126,
                    ssrc1: 106,
                    ..
                }
                | Rdna2Detail::Sop1 {
                    op: 0x07 | 0x08,
                    sdst,
                    ssrc0: 106,
                    ..
                } if (exec_cover_sgprs & sgpr_bit(*sdst)) != 0 => {
                    andn2_idx = Some(idx);
                    break;
                }
                Rdna2Detail::Sop2 {
                    op: 0x12 | 0x13,
                    sdst,
                    ssrc0,
                    ssrc1,
                    literal,
                } if (exec_cover_sgprs & sgpr_bit(*sdst)) != 0
                    && ((*ssrc0 == 106 && is_inline_neg_one(*ssrc1, *literal))
                        || (*ssrc1 == 106 && is_inline_neg_one(*ssrc0, *literal))) =>
                {
                    andn2_idx = Some(idx);
                    break;
                }
                // `s_or_b{32,64} sDst, a, b`: `(a & exec) == exec || (b & exec) == exec => ((a|b) & exec) == exec`
                Rdna2Detail::Sop2 {
                    op: 0x10 | 0x11,
                    sdst,
                    ssrc0,
                    ssrc1,
                    ..
                } if (exec_cover_sgprs & sgpr_bit(*sdst)) != 0 => {
                    exec_cover_sgprs &= !sgpr_bit(*sdst);
                    exec_cover_sgprs |= sgpr_bit(*ssrc0) | sgpr_bit(*ssrc1);
                }
                // `s_mov_b{32,64} sDst, a`
                Rdna2Detail::Sop1 {
                    op: 0x03 | 0x04,
                    sdst,
                    ssrc0,
                    ..
                } if (exec_cover_sgprs & sgpr_bit(*sdst)) != 0 => {
                    exec_cover_sgprs &= !sgpr_bit(*sdst);
                    exec_cover_sgprs |= sgpr_bit(*ssrc0);
                }
                _ => {
                    exec_cover_sgprs &= !written;
                }
            }
            if exec_cover_sgprs == 0 {
                return None;
            }
        }
    }
    let andn2_idx = andn2_idx?;

    for idx in (0..andn2_idx).rev() {
        let inst = &slice[idx];
        if inst.truncated {
            return None;
        }
        if (inst_written_sgpr_mask(inst) & vcc_mask) == 0 {
            continue;
        }
        let cmp_match = match &inst.detail {
            // VOPC `v_cmp_eq_u32` (0xC2) / `v_cmp_eq_i32` (0x82) writing vcc
            Rdna2Detail::Vopc {
                op: 0xC2 | 0x82,
                src0,
                vsrc1,
                literal,
            } => {
                // -1 inline is 0xC1 (193), or literal 0xFFFF_FFFF
                let expected = if *src0 == 193 {
                    Some(u32::MAX)
                } else if *src0 == 255 {
                    *literal
                } else {
                    None
                };
                expected.map(|exp| (*vsrc1, exp))
            }
            // VOP3 `v_cmp_eq_u32_e64` (0xC2) / `v_cmp_eq_i32_e64` (0x82) writing vcc_lo (106)
            Rdna2Detail::Vop3 {
                op: 0xC2 | 0x82,
                vdst: 106,
                src0,
                src1,
                literal,
                ..
            } => {
                let const_val = |s: u16| -> Option<u32> {
                    if s == 193 {
                        Some(u32::MAX)
                    } else if s == 255 {
                        *literal
                    } else {
                        None
                    }
                };
                if let Some(exp) = const_val(*src0)
                    && (256..=511).contains(src1)
                {
                    Some(((*src1 - 256) as u8, exp))
                } else if let Some(exp) = const_val(*src1)
                    && (256..=511).contains(src0)
                {
                    Some(((*src0 - 256) as u8, exp))
                } else {
                    None
                }
            }
            _ => None,
        };
        let (vgpr, expected) = cmp_match?;
        // Ensure `vgpr` is not modified earlier inside this merge block.
        if slice[..idx].iter().any(|pre| inst_writes_vgpr(pre, vgpr)) {
            return None;
        }
        return Some(BlockGuardKind::VgprNeConstKillsFallthrough { vgpr, expected });
    }
    None
}

#[cfg(test)]
mod tests {
    use crate::rdna2_to_wgsl::types::WgslBindingSource;
    use crate::rdna2_to_wgsl::{
        Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl,
    };

    fn origin_only_compute(words: &[u32]) -> crate::rdna2_to_wgsl::origin_lattice::DescriptorAnalysis {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let active = crate::rdna2::decode_program(&bytes);
        super::super::analyze_vsharp_indirections_with_excluded_user_sgprs(
            &bytes,
            &active,
            crate::convert::ShaderStage::Compute,
            false,
            0,
        )
    }

    fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
        (0b1011_1110_1u32 << 23)
            | (u32::from(sdst & 0x7F) << 16)
            | (u32::from(op) << 8)
            | u32::from(ssrc0)
    }

    fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
        (0b10u32 << 30)
            | (u32::from(op & 0x7F) << 23)
            | (u32::from(sdst & 0x7F) << 16)
            | (u32::from(ssrc1) << 8)
            | u32::from(ssrc0)
    }

    fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
        (0b1011_1111_0u32 << 23)
            | (u32::from(op & 0x7F) << 16)
            | (u32::from(ssrc1) << 8)
            | u32::from(ssrc0)
    }

    fn enc_sopp(op: u8, simm16: i16) -> u32 {
        (0b1011_1111_1u32 << 23)
            | (u32::from(op & 0x7F) << 16)
            | u32::from(simm16 as u16)
    }

    fn enc_smem(op: u8, sdata: u8, sbase: u8, soffset: u8, offset: i32) -> [u32; 2] {
        let w0 = (0b1111_01u32 << 26)
            | (u32::from(op) << 18)
            | (u32::from(sdata & 0x7F) << 6)
            | u32::from(sbase & 0x3F);
        let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
        [w0, w1]
    }

    fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
        (0b0111_111u32 << 25)
            | (u32::from(vdst) << 17)
            | (u32::from(op) << 9)
            | u32::from(src0 & 0x1FF)
    }

    fn enc_vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
        (0b0111_110u32 << 25)
            | (u32::from(op) << 17)
            | (u32::from(vsrc1) << 9)
            | u32::from(src0 & 0x1FF)
    }

    fn enc_mimg_load(vaddr: u8, vdata: u8, srsrc: u8) -> [u32; 2] {
        // image_load (op=0x00), dmask=0xF, dim=1 (2D)
        let w0 = (0b1111_00u32 << 26) | (0xFu32 << 8) | (1u32 << 3);
        let w1 = (u32::from(srsrc & 0x1F) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr);
        [w0, w1]
    }

    fn translate(words: &[u32], stage: Rdna2StageOverride) -> crate::rdna2_to_wgsl::Rdna2WgslOutput {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        translate_rdna2_to_wgsl(
            &bytes,
            &Rdna2TranslateOptions {
                stage,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("RDNA2 translation should succeed")
    }

    fn assert_naga_roundtrip(wgsl: &str) {
        let module = naga::front::wgsl::parse_str(wgsl).expect("WGSL must parse in Naga");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("WGSL must pass Naga validation");
    }

    #[test]
    fn zero_flag_scc0_guard_prunes_stale_skip_arm_for_lane_texture() {
        // Models the exact cross-stage diamond pattern in compute & pixel shaders:
        //   ARM 1 (loaded): loads s23 from per-lane CBV, sets s65 = cselect(-1, 0), branches to M
        //   ARM 2 (skip):   s23 still holds stale non-lane TableDesc/const, sets s65 = 0
        //   M:              s_and_b32 s29, s29, s65; s_and_b32 s29, s29, exec_lo; s_cbranch_scc0 EXIT
        //   F (fallthrough): s_lshl_b32 s23, s23, 5; s_load_dwordx8 s[32:39], s[12:13], s23; image_load
        let mut w = Vec::new();
        // Heap base in s[12:13] from user s5, CBV V# in s[16:19] from Table(s4, 0)
        w.push(enc_sop1(0x03, 12, 5));
        w.push(enc_sop1(0x03, 13, 0x80));
        w.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0)); // s_load_dwordx4 s[16:19], s[4:5], 0
        // Stale non-lane value in s23 before diamond
        w.push(enc_sop1(0x03, 23, 4)); // UserTable(s4) -> aux[23] = false!
        // Lane offset in s11
        w.push(enc_vop1(0x02, 11, 256)); // v_readfirstlane_b32 s11, v0
        w.push(enc_sop2(0x26, 11, 11, 0xFF));
        w.push(100);
        // Branch on s6 != 0 -> ARM 1 or ARM 2
        w.push(enc_sopc(0x07, 6, 0x80)); // s_cmp_lg_u32 s6, 0
        let br_skip_idx = w.len();
        w.push(enc_sopp(0x04, 0)); // s_cbranch_scc0 ARM2 (patched below)
        // ARM 1: load s23 from CBV at lane offset s11 + 8, set guard flag s65 = cselect(-1, 0)
        w.extend_from_slice(&enc_smem(0x08, 23, 8, 11, 8)); // s_buffer_load_dword s23, s[16:19], s11, 0x8
        w.push(enc_sop2(0x0A, 65, 193, 128)); // s_cselect_b32 s65, -1, 0
        let br_merge_idx = w.len();
        w.push(enc_sopp(0x02, 0)); // s_branch M (patched below)
        // ARM 2 (skip): leave s23 stale, set s65 = 0
        let arm2_word = w.len();
        w.push(enc_sop1(0x03, 65, 128)); // s_mov_b32 s65, 0
        // MERGE M: chained AND with s65 & exec_lo -> s_cbranch_scc0 EXIT
        let merge_word = w.len();
        w.push(enc_sop2(0x0A, 29, 193, 128)); // s_cselect_b32 s29, -1, 0
        w.push(enc_sop2(0x0E, 29, 29, 65)); // s_and_b32 s29, s29, s65
        w.push(enc_sop2(0x0E, 29, 29, 126)); // s_and_b32 s29, s29, exec_lo
        let br_exit_idx = w.len();
        w.push(enc_sopp(0x04, 0)); // s_cbranch_scc0 EXIT (patched below)
        // FALLTHROUGH F: shift s23 << 5, fetch T#, sample
        w.push(enc_sop2(0x1E, 23, 23, 128 + 5)); // s_lshl_b32 s23, s23, 5
        w.extend_from_slice(&enc_smem(0x03, 32, 6, 23, 0)); // s_load_dwordx8 s[32:39], s[12:13], s23
        w.extend_from_slice(&enc_mimg_load(0, 4, 8)); // image_load v[4:7], v0, s[32:39]
        // EXIT
        let exit_word = w.len();
        w.push(enc_sopp(0x01, 0)); // s_endpgm

        w[br_skip_idx] = enc_sopp(0x04, (arm2_word as i32 - br_skip_idx as i32 - 1) as i16);
        w[br_merge_idx] = enc_sopp(0x02, (merge_word as i32 - br_merge_idx as i32 - 1) as i16);
        w[br_exit_idx] = enc_sopp(0x04, (exit_word as i32 - br_exit_idx as i32 - 1) as i16);

        let out = translate(&w, Rdna2StageOverride::Compute);
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert!(
            out.bindings
                .iter()
                .all(|b| b.unresolved_reason != Some("dynamic_offset_unbounded")),
            "expected 0 dynamic_offset_unbounded: {:?}",
            out.bindings
        );
        assert!(
            out.bindings.iter().any(|b| {
                b.kind == "read-only-storage"
                    && b.source == Some(WgslBindingSource::TexBankLut(crate::reflect::TexBankKind::Tex2d))
            }),
            "expected TexBankLut(Tex2d) after lane-indexed resolution: {:?}",
            out.bindings
        );
        assert_naga_roundtrip(&out.wgsl);
    }

    #[test]
    fn vccnz_vgpr_sentinel_guard_prunes_stale_skip_arm() {
        // Models the CS[3] wave-wide VGPR sentinel guard:
        //   ARM 1: loads s21 from per-lane CBV, sets v25 = s20 (non-zero sentinel)
        //   ARM 2: sets v25 = 0, leaves s21 stale non-lane
        //   M:     v_cmp_eq_u32 vcc, -1, v25; s_andn2_b32 vcc_lo, exec_lo, vcc_lo; s_cbranch_vccnz EXIT
        //   F:     s_lshl_b32 s2, s21, 5; s_load_dwordx8 s[32:39], s[12:13], s2; image_load
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 12, 5));
        w.push(enc_sop1(0x03, 13, 0x80));
        w.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0));
        w.push(enc_sop1(0x03, 21, 4)); // stale non-lane UserTable(s4)
        w.push(enc_vop1(0x02, 11, 256)); // s11 = LaneIndex
        w.push(enc_sopc(0x07, 6, 0x80));
        let br_skip_idx = w.len();
        w.push(enc_sopp(0x04, 0)); // s_cbranch_scc0 ARM2
        // ARM 1
        w.extend_from_slice(&enc_smem(0x08, 21, 8, 11, 0));
        w.push(enc_sop2(0x0A, 20, 193, 128));
        w.push(enc_vop1(0x01, 25, 20)); // v_mov_b32 v25, s20
        let br_merge_idx = w.len();
        w.push(enc_sopp(0x02, 0)); // s_branch M
        // ARM 2
        let arm2_word = w.len();
        w.push(enc_vop1(0x01, 25, 128)); // v_mov_b32 v25, 0
        // MERGE M
        let merge_word = w.len();
        w.push(enc_vopc(0xC2, 193, 25)); // v_cmp_eq_u32 vcc, -1, v25
        w.push(enc_sop2(0x14, 106, 126, 106)); // s_andn2_b32 vcc_lo, exec_lo, vcc_lo
        let br_exit_idx = w.len();
        w.push(enc_sopp(0x07, 0)); // s_cbranch_vccnz EXIT
        // FALLTHROUGH F
        w.push(enc_sop2(0x1E, 2, 21, 128 + 5));
        w.extend_from_slice(&enc_smem(0x03, 32, 6, 2, 0));
        w.extend_from_slice(&enc_mimg_load(0, 4, 8));
        let exit_word = w.len();
        w.push(enc_sopp(0x01, 0));

        w[br_skip_idx] = enc_sopp(0x04, (arm2_word as i32 - br_skip_idx as i32 - 1) as i16);
        w[br_merge_idx] = enc_sopp(0x02, (merge_word as i32 - br_merge_idx as i32 - 1) as i16);
        w[br_exit_idx] = enc_sopp(0x07, (exit_word as i32 - br_exit_idx as i32 - 1) as i16);

        let out = translate(&w, Rdna2StageOverride::Compute);
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert!(
            out.bindings
                .iter()
                .all(|b| b.unresolved_reason != Some("dynamic_offset_unbounded")),
            "expected 0 dynamic_offset_unbounded: {:?}",
            out.bindings
        );
        assert_naga_roundtrip(&out.wgsl);
    }

    #[test]
    fn negative_nonzero_guard_flag_does_not_prune_stale_arm() {
        // Soundness check: if ARM 2 sets s65 = 1 (NOT 0!), ARM 2 CAN fall through `s_cbranch_scc0`,
        // so the stale non-lane s23 from ARM 2 MUST NOT be pruned and the texture MUST stay
        // unresolved (`dynamic_offset_unbounded` or `cfg_join_conflict`).
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 12, 5));
        w.push(enc_sop1(0x03, 13, 0x80));
        w.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0));
        w.push(enc_sop1(0x03, 23, 7)); // stale non-lane s7 (not lane-derived!)
        w.push(enc_vop1(0x02, 11, 256));
        w.push(enc_sopc(0x07, 6, 0x80));
        let br_skip_idx = w.len();
        w.push(enc_sopp(0x04, 0));
        // ARM 1
        w.extend_from_slice(&enc_smem(0x08, 23, 8, 11, 0));
        w.push(enc_sop2(0x0A, 65, 193, 128));
        let br_merge_idx = w.len();
        w.push(enc_sopp(0x02, 0));
        // ARM 2 sets s65 = 1 (NON-ZERO — can fall through!)
        let arm2_word = w.len();
        w.push(enc_sop1(0x03, 65, 129)); // s_mov_b32 s65, 1
        // MERGE M
        let merge_word = w.len();
        w.push(enc_sop2(0x0E, 65, 65, 126));
        let br_exit_idx = w.len();
        w.push(enc_sopp(0x04, 0));
        // FALLTHROUGH F
        w.push(enc_sop2(0x1E, 23, 23, 128 + 5));
        w.extend_from_slice(&enc_smem(0x03, 32, 6, 23, 0));
        w.extend_from_slice(&enc_mimg_load(0, 4, 8));
        let exit_word = w.len();
        w.push(enc_sopp(0x01, 0));

        w[br_skip_idx] = enc_sopp(0x04, (arm2_word as i32 - br_skip_idx as i32 - 1) as i16);
        w[br_merge_idx] = enc_sopp(0x02, (merge_word as i32 - br_merge_idx as i32 - 1) as i16);
        w[br_exit_idx] = enc_sopp(0x04, (exit_word as i32 - br_exit_idx as i32 - 1) as i16);

        let origin = origin_only_compute(&w);
        assert!(
            origin.inst_tex_keys.is_empty()
                && origin.inst_tex_unresolved_reasons.values().any(|r| {
                    *r == crate::rdna2_to_wgsl::unresolved_reason::UnresolvedReason::DynamicOffsetUnbounded
                }),
            "non-zero guard flag must NOT prune stale non-lane arm in origin_analysis: keys={:?} reasons={:?}",
            origin.inst_tex_keys,
            origin.inst_tex_unresolved_reasons
        );
        let out = translate(&w, Rdna2StageOverride::Compute);
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    }

    #[test]
    fn vccnz_xor_neg_one_or_combined_vgpr_guard_prunes_stale_skip_arm() {
        // Models the OR-combined `s_xor_b32 sTmp, vcc_lo, -1` VGPR sentinel guard:
        //   ARM 1: loads s21 from per-lane CBV, sets v49 = s20 (unknown/non-zero)
        //   ARM 2: sets v49 = 0, leaves s21 stale non-lane
        //   M:     v_cmp_eq_u32 vcc, -1, v49
        //          s_xor_b32 s6, vcc_lo, -1
        //          s_cselect_b32 s7, exec_lo, 0
        //          s_or_b32 s6, s7, s6
        //          s_and_b32 vcc_lo, exec_lo, s6
        //          s_cbranch_vccnz EXIT
        //   F:     s_lshl_b32 s2, s21, 5; s_load_dwordx8 s[32:39], s[12:13], s2; image_load
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 12, 5));
        w.push(enc_sop1(0x03, 13, 0x80));
        w.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0));
        w.push(enc_sop1(0x03, 21, 4)); // stale non-lane UserTable(s4)
        w.push(enc_vop1(0x02, 11, 256)); // s11 = LaneIndex
        w.push(enc_sopc(0x07, 6, 0x80));
        let br_skip_idx = w.len();
        w.push(enc_sopp(0x04, 0));
        // ARM 1
        w.extend_from_slice(&enc_smem(0x08, 21, 8, 11, 0));
        w.push(enc_sop2(0x0A, 20, 193, 128));
        w.push(enc_vop1(0x01, 49, 20)); // v_mov_b32 v49, s20
        let br_merge_idx = w.len();
        w.push(enc_sopp(0x02, 0));
        // ARM 2
        let arm2_word = w.len();
        w.push(enc_vop1(0x01, 49, 128)); // v_mov_b32 v49, 0
        // MERGE M
        let merge_word = w.len();
        w.push(enc_vopc(0xC2, 193, 49)); // v_cmp_eq_u32 vcc, -1, v49
        w.push(enc_sop2(0x12, 6, 106, 193)); // s_xor_b32 s6, vcc_lo, -1
        w.push(enc_sop2(0x0A, 7, 126, 128)); // s_cselect_b32 s7, exec_lo, 0
        w.push(enc_sop2(0x10, 6, 7, 6)); // s_or_b32 s6, s7, s6
        w.push(enc_sop2(0x0E, 106, 126, 6)); // s_and_b32 vcc_lo, exec_lo, s6
        let br_exit_idx = w.len();
        w.push(enc_sopp(0x07, 0)); // s_cbranch_vccnz EXIT
        // FALLTHROUGH F
        w.push(enc_sop2(0x1E, 2, 21, 128 + 5));
        w.extend_from_slice(&enc_smem(0x03, 32, 6, 2, 0));
        w.extend_from_slice(&enc_mimg_load(0, 4, 8));
        let exit_word = w.len();
        w.push(enc_sopp(0x01, 0));

        w[br_skip_idx] = enc_sopp(0x04, (arm2_word as i32 - br_skip_idx as i32 - 1) as i16);
        w[br_merge_idx] = enc_sopp(0x02, (merge_word as i32 - br_merge_idx as i32 - 1) as i16);
        w[br_exit_idx] = enc_sopp(0x07, (exit_word as i32 - br_exit_idx as i32 - 1) as i16);

        let out = translate(&w, Rdna2StageOverride::Compute);
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert!(
            out.bindings
                .iter()
                .all(|b| b.unresolved_reason != Some("dynamic_offset_unbounded")),
            "expected 0 dynamic_offset_unbounded: {:?}",
            out.bindings
        );
        assert!(
            out.bindings.iter().any(|b| {
                b.kind == "read-only-storage"
                    && b.source == Some(WgslBindingSource::TexBankLut(crate::reflect::TexBankKind::Tex2d))
            }),
            "expected TexBankLut(Tex2d) after lane-indexed resolution: {:?}",
            out.bindings
        );
        assert_naga_roundtrip(&out.wgsl);
    }

    #[test]
    fn scc_const_materialization_feeds_scc1_and_execz_guards() {
        // Tests both:
        // 1. `s_cbranch_scc0` -> branch target runs `s_mov_b32 s65, src_scc` (materializing
        //    `ConstImmediate(0)`) -> `s_cmp_eq_u32 s65, 0; s_cbranch_scc1 EXIT` guard.
        // 2. `s_cbranch_scc0` -> branch target runs `s_mov_b32 s65, src_scc` ->
        //    `s_and_b32 exec_lo, s65, exec_lo; s_cbranch_execz EXIT` guard.
        for use_execz in [false, true] {
            let mut w = Vec::new();
            w.push(enc_sop1(0x03, 12, 5));
            w.push(enc_sop1(0x03, 13, 0x80));
            w.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0));
            w.push(enc_sop1(0x03, 23, 4)); // stale non-lane UserTable(s4)
            w.push(enc_vop1(0x02, 11, 256)); // s11 = LaneIndex
            w.push(enc_sopc(0x07, 6, 0x80)); // s_cmp_lg_u32 s6, 0
            let br_skip_idx = w.len();
            w.push(enc_sopp(0x04, 0)); // s_cbranch_scc0 ARM2 (scc == 0 on taken edge!)
            // ARM 1
            w.extend_from_slice(&enc_smem(0x08, 23, 8, 11, 0));
            w.push(enc_sop2(0x0A, 65, 193, 128));
            let br_merge_idx = w.len();
            w.push(enc_sopp(0x02, 0));
            // ARM 2 (taken edge of `s_cbranch_scc0` -> `scc_const == Some(0)`!)
            let arm2_word = w.len();
            w.push(enc_sop1(0x03, 65, 253)); // s_mov_b32 s65, src_scc -> ConstImmediate(0)!
            // MERGE M
            let merge_word = w.len();
            let br_exit_idx = if use_execz {
                w.push(enc_sop2(0x0E, 126, 65, 126)); // s_and_b32 exec_lo, s65, exec_lo
                let idx = w.len();
                w.push(enc_sopp(0x08, 0)); // s_cbranch_execz EXIT
                idx
            } else {
                w.push(enc_sopc(0x06, 65, 128)); // s_cmp_eq_u32 s65, 0
                let idx = w.len();
                w.push(enc_sopp(0x05, 0)); // s_cbranch_scc1 EXIT
                idx
            };
            // FALLTHROUGH F
            w.push(enc_sop2(0x1E, 23, 23, 128 + 5));
            w.extend_from_slice(&enc_smem(0x03, 32, 6, 23, 0));
            w.extend_from_slice(&enc_mimg_load(0, 4, 8));
            let exit_word = w.len();
            w.push(enc_sopp(0x01, 0));

            w[br_skip_idx] = enc_sopp(0x04, (arm2_word as i32 - br_skip_idx as i32 - 1) as i16);
            w[br_merge_idx] = enc_sopp(0x02, (merge_word as i32 - br_merge_idx as i32 - 1) as i16);
            let exit_op = if use_execz { 0x08 } else { 0x05 };
            w[br_exit_idx] = enc_sopp(exit_op, (exit_word as i32 - br_exit_idx as i32 - 1) as i16);

            let out = translate(&w, Rdna2StageOverride::Compute);
            assert!(out.naga_validated, "use_execz={use_execz}\n{}", out.wgsl);
            assert!(
                out.bindings
                    .iter()
                    .all(|b| b.unresolved_reason != Some("dynamic_offset_unbounded")),
                "use_execz={use_execz} expected 0 dynamic_offset_unbounded: {:?}",
                out.bindings
            );
            assert_naga_roundtrip(&out.wgsl);
        }
    }

    #[test]
    fn negative_scc_clobbered_before_mov_and_matching_vgpr_sentinel_do_not_prune() {
        // Soundness guard 1: if an SCC-modifying instruction (`s_add_u32`) runs BEFORE
        // `s_mov_b32 s65, src_scc` on the `s_cbranch_scc0` target, `scc_const` MUST be cleared,
        // so `s65` is NOT `ConstImmediate(0)` and the stale arm MUST NOT be pruned.
        {
            let mut w = Vec::new();
            w.push(enc_sop1(0x03, 12, 5));
            w.push(enc_sop1(0x03, 13, 0x80));
            w.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0));
            w.push(enc_sop1(0x03, 23, 7)); // stale non-lane s7
            w.push(enc_vop1(0x02, 11, 256));
            w.push(enc_sopc(0x07, 6, 0x80));
            let br_skip_idx = w.len();
            w.push(enc_sopp(0x04, 0));
            // ARM 1
            w.extend_from_slice(&enc_smem(0x08, 23, 8, 11, 0));
            w.push(enc_sop2(0x0A, 65, 193, 128));
            let br_merge_idx = w.len();
            w.push(enc_sopp(0x02, 0));
            // ARM 2: clobber scc BEFORE reading src_scc!
            let arm2_word = w.len();
            w.push(enc_sop2(0x00, 8, 6, 129)); // s_add_u32 s8, s6, 1 (clobbers scc!)
            w.push(enc_sop1(0x03, 65, 253)); // s_mov_b32 s65, src_scc (scc now Unknown!)
            // MERGE M
            let merge_word = w.len();
            w.push(enc_sopc(0x06, 65, 128));
            let br_exit_idx = w.len();
            w.push(enc_sopp(0x05, 0));
            // FALLTHROUGH F
            w.push(enc_sop2(0x1E, 23, 23, 128 + 5));
            w.extend_from_slice(&enc_smem(0x03, 32, 6, 23, 0));
            w.extend_from_slice(&enc_mimg_load(0, 4, 8));
            let exit_word = w.len();
            w.push(enc_sopp(0x01, 0));

            w[br_skip_idx] = enc_sopp(0x04, (arm2_word as i32 - br_skip_idx as i32 - 1) as i16);
            w[br_merge_idx] = enc_sopp(0x02, (merge_word as i32 - br_merge_idx as i32 - 1) as i16);
            w[br_exit_idx] = enc_sopp(0x05, (exit_word as i32 - br_exit_idx as i32 - 1) as i16);

            let origin = origin_only_compute(&w);
            assert!(
                origin.inst_tex_keys.is_empty()
                    && origin.inst_tex_unresolved_reasons.values().any(|r| {
                        *r == crate::rdna2_to_wgsl::unresolved_reason::UnresolvedReason::DynamicOffsetUnbounded
                    }),
                "clobbered scc before s_mov_b32 src_scc must NOT prune stale arm in origin_analysis: keys={:?} reasons={:?}",
                origin.inst_tex_keys,
                origin.inst_tex_unresolved_reasons
            );
            let out = translate(&w, Rdna2StageOverride::Compute);
            assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        }

        // Soundness guard 2: if ARM 2 sets `v49 = -1` (MATCHES `v_cmp_eq_u32 vcc, -1, v49`),
        // then `vcc_lo == exec_lo` and `s_xor_b32 s6, vcc_lo, -1` yields `0` on active lanes,
        // so ARM 2 CAN fall through and MUST NOT be pruned!
        {
            let mut w = Vec::new();
            w.push(enc_sop1(0x03, 12, 5));
            w.push(enc_sop1(0x03, 13, 0x80));
            w.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0));
            w.push(enc_sop1(0x03, 21, 7)); // stale non-lane s7
            w.push(enc_vop1(0x02, 11, 256));
            w.push(enc_sopc(0x07, 6, 0x80));
            let br_skip_idx = w.len();
            w.push(enc_sopp(0x04, 0));
            // ARM 1
            w.extend_from_slice(&enc_smem(0x08, 21, 8, 11, 0));
            w.push(enc_sop2(0x0A, 20, 193, 128));
            w.push(enc_vop1(0x01, 49, 20));
            let br_merge_idx = w.len();
            w.push(enc_sopp(0x02, 0));
            // ARM 2 sets v49 = -1 (matches expected -1 -> falls through!)
            let arm2_word = w.len();
            w.push(enc_vop1(0x01, 49, 193)); // v_mov_b32 v49, -1
            // MERGE M
            let merge_word = w.len();
            w.push(enc_vopc(0xC2, 193, 49));
            w.push(enc_sop2(0x12, 6, 106, 193));
            w.push(enc_sop2(0x0E, 106, 126, 6));
            let br_exit_idx = w.len();
            w.push(enc_sopp(0x07, 0));
            // FALLTHROUGH F
            w.push(enc_sop2(0x1E, 2, 21, 128 + 5));
            w.extend_from_slice(&enc_smem(0x03, 32, 6, 2, 0));
            w.extend_from_slice(&enc_mimg_load(0, 4, 8));
            let exit_word = w.len();
            w.push(enc_sopp(0x01, 0));

            w[br_skip_idx] = enc_sopp(0x04, (arm2_word as i32 - br_skip_idx as i32 - 1) as i16);
            w[br_merge_idx] = enc_sopp(0x02, (merge_word as i32 - br_merge_idx as i32 - 1) as i16);
            w[br_exit_idx] = enc_sopp(0x07, (exit_word as i32 - br_exit_idx as i32 - 1) as i16);

            let origin = origin_only_compute(&w);
            assert!(
                origin.inst_tex_keys.is_empty()
                    && origin.inst_tex_unresolved_reasons.values().any(|r| {
                        *r == crate::rdna2_to_wgsl::unresolved_reason::UnresolvedReason::DynamicOffsetUnbounded
                    }),
                "matching VGPR sentinel (-1) must NOT prune stale arm in origin_analysis: keys={:?} reasons={:?}",
                origin.inst_tex_keys,
                origin.inst_tex_unresolved_reasons
            );
            let out = translate(&w, Rdna2StageOverride::Compute);
            assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        }
    }
}
