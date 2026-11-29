//! Core types, guard accumulators, and bit/address helpers for jump-table recovery.

use iced_x86::{Instruction, Register};

use crate::cfg::{JumpTable, JumpTableIndex};
use crate::code_image::CodeImage;

use super::MAX_EXCLUDED_VALUES;

/// Return the unique case targets of `table` in strictly ascending, deterministic order.
///
/// [`JumpTable::targets`] preserves table-slot order (including duplicate entries) so slot-level
/// relocations remain aligned with table offsets; callers building CFG edges or canonical target
/// sets consume this sorted, deduplicated view.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn sorted_unique_targets(table: &JumpTable) -> Vec<u64> {
    let mut targets = table.targets.clone();
    targets.sort_unstable();
    targets.dedup();
    targets
}

/// Resolve an IP-relative memory operand address with checked 32-bit signed displacement arithmetic
/// so 64-bit address-space wraparound is rejected.
pub(super) fn checked_rip_target(instr: &Instruction) -> Option<u64> {
    if !instr.is_ip_rel_memory_operand() {
        return None;
    }
    let next_ip = instr.next_ip();
    let target = instr.ip_rel_memory_address();
    let rel = target.wrapping_sub(next_ip) as i64;
    if !(i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(&rel) {
        return None;
    }
    (next_ip.checked_add_signed(rel)? == target).then_some(target)
}

/// Add a sign-extended x86-64 memory displacement (`disp` as `i64`) to `base` without wrapping
/// across `0` or `u64::MAX`.
pub(super) fn checked_disp_add(base: u64, disp: u64) -> Option<u64> {
    base.checked_add_signed(disp as i64)
}

/// One instruction of the trace. `taken` is set on a conditional branch that ends a predecessor
/// block: whether the path to the jump took it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Step<'b> {
    pub instr: &'b Instruction,
    pub taken: Option<bool>,
}

/// How jump-table entries encode target virtual addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum EntryEncoding {
    /// 16-bit unsigned offset added to `base` (e.g. `movzx eax, word [table + idx*2]; add rax, base`).
    Unsigned16 { base: u64 },
    /// 16-bit signed offset added to `base` (e.g. `movsx rax, word [table + idx*2]; add rax, base`).
    Signed16 { base: u64 },
    /// 32-bit unsigned offset added to `base` (e.g. `__ImageBase + u32`).
    Unsigned32 { base: u64 },
    /// 32-bit signed offset added to `base` (e.g. `table_va + i32` or `anchor_va + i32`).
    Signed32 { base: u64 },
    /// 64-bit absolute target virtual address stored directly in the table.
    Absolute64,
}

impl EntryEncoding {
    pub(super) fn entry_size(self) -> u64 {
        match self {
            Self::Unsigned16 { .. } | Self::Signed16 { .. } => 2,
            Self::Unsigned32 { .. } | Self::Signed32 { .. } => 4,
            Self::Absolute64 => 8,
        }
    }

    pub(super) fn decode(self, chunk: &[u8]) -> Option<u64> {
        match self {
            Self::Unsigned16 { base } => {
                let bytes: [u8; 2] = chunk.try_into().ok()?;
                let raw = u16::from_le_bytes(bytes);
                base.checked_add(u64::from(raw))
            }
            Self::Signed16 { base } => {
                let bytes: [u8; 2] = chunk.try_into().ok()?;
                let raw = i16::from_le_bytes(bytes);
                base.checked_add_signed(i64::from(raw))
            }
            Self::Unsigned32 { base } => {
                let bytes: [u8; 4] = chunk.try_into().ok()?;
                let raw = u32::from_le_bytes(bytes);
                base.checked_add(u64::from(raw))
            }
            Self::Signed32 { base } => {
                let bytes: [u8; 4] = chunk.try_into().ok()?;
                let raw = i32::from_le_bytes(bytes);
                base.checked_add_signed(i64::from(raw))
            }
            Self::Absolute64 => {
                let bytes: [u8; 8] = chunk.try_into().ok()?;
                Some(u64::from_le_bytes(bytes))
            }
        }
    }
}

/// Symbolic value of a 64-bit register at a trace position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Value {
    /// Known address constant (e.g. `__ImageBase`, table VA, or section/anchor VA).
    Const(u64),
    /// Pre-computed pointer to a table element (`lea rPtr, [base + index*scale + disp]`).
    TablePtr {
        table: u64,
        index: Register,
        index_at: usize,
        index_width: u32,
        scale: u32,
    },
    /// A 16- or 32-bit table entry loaded into a register.
    Entry {
        load: Load,
        signed: bool,
        element: u32,
    },
    /// Resolved dispatch target address.
    Target { load: Load, encoding: EntryEncoding },
}

/// `[base + index*scale + disp]` table read at trace position `at`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Load {
    /// Trace position of the memory-read instruction (`load_site`).
    pub(super) at: usize,
    /// Base VA of the table (index 0).
    pub(super) table: u64,
    /// Full 64-bit register holding the unscaled table index.
    pub(super) index: Register,
    /// Trace position where `index` is consumed (usually `at`, or an earlier `shl`/`lea`).
    pub(super) index_at: usize,
    /// Bit width of `index` read at `index_at` (usually 64; 32 for 32-bit pre-scaling).
    pub(super) index_width: u32,
}

/// Proven inclusive range of an index: either unsigned `[min, max]` or a bounded signed interval
/// `[min, max]` (used to propagate negative-case switch ranges through `add`/`sub`/`inc`/`dec`/`lea`).
#[derive(Debug, Clone, Copy)]
pub(super) enum RangeBound {
    Unsigned(Bound),
    Signed { min: i64, max: i64 },
}

/// Accumulated branch-guard facts on a single value.
#[derive(Debug, Default, Clone)]
pub(super) struct GuardAccumulator {
    pub(super) unsigned_upper: Option<u64>,
    pub(super) unsigned_lower: u64,
    pub(super) signed_upper: Option<i64>,
    pub(super) signed_lower: Option<i64>,
    pub(super) excluded: Vec<u64>,
}

impl GuardAccumulator {
    pub(super) fn add(&mut self, fact: GuardFact, wmask: u64) {
        match fact {
            GuardFact::UnsignedUpper(u) => {
                let u = u.min(wmask);
                self.unsigned_upper = Some(self.unsigned_upper.map_or(u, |cur| cur.min(u)));
            }
            GuardFact::UnsignedLower(l) => {
                self.unsigned_lower = self.unsigned_lower.max(l);
            }
            GuardFact::SignedUpper(su) => {
                self.signed_upper = Some(self.signed_upper.map_or(su, |cur| cur.min(su)));
            }
            GuardFact::SignedLower(sl) => {
                self.signed_lower = Some(self.signed_lower.map_or(sl, |cur| cur.max(sl)));
            }
            GuardFact::Equal(v) => {
                let v = v.min(wmask);
                self.unsigned_lower = self.unsigned_lower.max(v);
                self.unsigned_upper = Some(self.unsigned_upper.map_or(v, |cur| cur.min(v)));
            }
            GuardFact::NotEqual(v) => {
                if !self.excluded.contains(&v) && self.excluded.len() < MAX_EXCLUDED_VALUES {
                    self.excluded.push(v);
                }
            }
        }
    }

    pub(super) fn resolve(mut self, def_b: Option<RangeBound>, width: u32) -> Option<RangeBound> {
        if width == 0 || width > 64 {
            return None;
        }
        let wmask = mask(width);
        let smin = min_signed(width);
        let smax = max_signed(width);

        // When any signed bound is negative (or the defining range is signed), resolve via signed
        // interval intersection so negative-case ranges like `[-4, 3]` survive into shifts.
        let has_negative_signed = self.signed_lower.is_some_and(|sl| sl < 0)
            || self.signed_upper.is_some_and(|su| su < 0)
            || matches!(def_b, Some(RangeBound::Signed { .. }));

        if !has_negative_signed {
            let def_u = match def_b {
                Some(RangeBound::Unsigned(b)) => Some(b),
                _ => None,
            };
            let mut max_opt = self.unsigned_upper;
            if let Some(su) = self.signed_upper {
                let u = (su as u64).min(wmask);
                max_opt = Some(max_opt.map_or(u, |cur| cur.min(u)));
            }
            let mut min = self.unsigned_lower;
            if let Some(sl) = self.signed_lower
                && sl > 0
            {
                min = min.max(sl as u64);
            }

            let (mut min, mut max, index) = match (def_u, max_opt) {
                (Some(db), Some(gmax)) => (db.min.max(min), db.max.min(gmax), db.index),
                (Some(db), None) => (db.min.max(min), db.max, db.index),
                (None, Some(gmax)) => (min, gmax, None),
                (None, None) => return None,
            };

            if min > max {
                return None;
            }
            self.excluded.sort_unstable();
            while self.excluded.binary_search(&max).is_ok() {
                if max == min {
                    return None;
                }
                max = max.checked_sub(1)?;
            }
            while self.excluded.binary_search(&min).is_ok() {
                if min == max {
                    return None;
                }
                min = min.checked_add(1)?;
            }
            if min > max {
                return None;
            }
            return Some(RangeBound::Unsigned(Bound { min, max, index }));
        }

        // Signed interval resolution (handles negative lower/upper bounds and signed def ranges).
        let mut lo_opt = self.signed_lower;
        let mut hi_opt = self.signed_upper;
        match def_b {
            Some(RangeBound::Signed { min: d_lo, max: d_hi }) => {
                lo_opt = Some(lo_opt.map_or(d_lo, |cur| cur.max(d_lo)));
                hi_opt = Some(hi_opt.map_or(d_hi, |cur| cur.min(d_hi)));
            }
            Some(RangeBound::Unsigned(db)) => {
                if db.index.is_some() {
                    return None;
                }
                if db.max <= smax as u64 {
                    let d_lo = db.min as i64;
                    let d_hi = db.max as i64;
                    lo_opt = Some(lo_opt.map_or(d_lo, |cur| cur.max(d_lo)));
                    hi_opt = Some(hi_opt.map_or(d_hi, |cur| cur.min(d_hi)));
                } else if db.min > smax as u64 && db.max <= wmask {
                    let d_lo = sign_extend(db.min, width);
                    let d_hi = sign_extend(db.max, width);
                    lo_opt = Some(lo_opt.map_or(d_lo, |cur| cur.max(d_lo)));
                    hi_opt = Some(hi_opt.map_or(d_hi, |cur| cur.min(d_hi)));
                }
            }
            None => {}
        }
        if let Some(uu) = self.unsigned_upper
            && uu <= smax as u64
        {
            lo_opt = Some(lo_opt.map_or(0, |cur| cur.max(0)));
            hi_opt = Some(hi_opt.map_or(uu as i64, |cur| cur.min(uu as i64)));
        }
        if self.unsigned_lower > 0
            && self.unsigned_lower <= smax as u64
            && lo_opt.is_some_and(|l| l >= 0)
        {
            lo_opt = Some(lo_opt.unwrap_or(0).max(self.unsigned_lower as i64));
        }

        let (mut s_lo, mut s_hi) = (lo_opt?, hi_opt?);
        if s_lo < smin || s_hi > smax || s_lo > s_hi {
            return None;
        }
        let mut excl_s: Vec<i64> = self
            .excluded
            .iter()
            .map(|&v| sign_extend(v, width))
            .collect();
        excl_s.sort_unstable();
        while excl_s.binary_search(&s_hi).is_ok() {
            if s_hi == s_lo {
                return None;
            }
            s_hi = s_hi.checked_sub(1)?;
        }
        while excl_s.binary_search(&s_lo).is_ok() {
            if s_lo == s_hi {
                return None;
            }
            s_lo = s_lo.checked_add(1)?;
        }
        if s_lo > s_hi {
            return None;
        }
        if s_lo >= 0 {
            Some(RangeBound::Unsigned(Bound {
                min: s_lo as u64,
                max: s_hi as u64,
                index: None,
            }))
        } else {
            Some(RangeBound::Signed {
                min: s_lo,
                max: s_hi,
            })
        }
    }
}

/// Key grouping guard facts that apply to the same offset-shifted ancestor SSA value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ShiftedGuardKey {
    pub(super) anc_reg: Register,
    pub(super) anc_def: Option<usize>,
    pub(super) anc_at: usize,
    pub(super) guard_delta: i128,
    pub(super) guard_bits: u32,
    pub(super) eff_bits: u32,
    pub(super) net_delta: i128,
    pub(super) sign_ext_32: bool,
    pub(super) zero_ext: bool,
}

pub(super) enum AdaptedGuard {
    Direct(GuardFact),
    Shifted {
        key: ShiftedGuardKey,
        fact: GuardFact,
    },
}

/// One node along a backward SSA copy/extension/offset chain from a register at a trace position.
#[derive(Debug, Clone, Copy)]
pub(super) struct AliasNode {
    pub(super) reg: Register,
    pub(super) def: Option<usize>,
    pub(super) at: usize,
    pub(super) eff_bits: u32,
    pub(super) delta: i128,
    pub(super) sign_ext_32: bool,
    pub(super) zero_ext: bool,
}


/// Proven inclusive unsigned range `[min, max]` of an index.
#[derive(Debug, Clone, Copy)]
pub(super) struct Bound {
    pub(super) min: u64,
    pub(super) max: u64,
    pub(super) index: Option<JumpTableIndex>,
}

/// Constraint proven on a register by a conditional branch.
#[derive(Debug, Clone, Copy)]
pub(super) enum GuardFact {
    /// Unsigned `reg <= max`.
    UnsignedUpper(u64),
    /// Unsigned `reg >= min`.
    UnsignedLower(u64),
    /// Signed `reg <= max`.
    SignedUpper(i64),
    /// Signed `reg >= min`.
    SignedLower(i64),
    /// Exact equality `reg == val`.
    Equal(u64),
    /// Exclusion `reg != val`.
    NotEqual(u64),
}

#[derive(Debug, Clone, Copy)]
pub(super) struct RawGuard {
    pub(super) reg: Register,
    pub(super) bits: u32,
    pub(super) fact: GuardFact,
    /// Trace position where `reg` held the compared value (usually the branch site, or the
    /// `sub`/`dec` site itself when the guard comes from flags set before modifying `reg`).
    pub(super) at: usize,
}

/// `len` initialised bytes at `va` from a single section, rejecting zero-length reads and VA
/// wraparound past `u64::MAX`.
pub(super) fn read<'a>(image: &CodeImage<'a>, va: u64, len: u64) -> Option<&'a [u8]> {
    if len == 0 {
        return None;
    }
    va.checked_add(len)?;
    let section = image.section_at(va)?;
    let start = usize::try_from(va.checked_sub(section.va)?).ok()?;
    let end = start.checked_add(usize::try_from(len).ok()?)?;
    section.data.get(start..end)
}

pub(super) fn mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

pub(super) fn sign_extend(val: u64, bits: u32) -> i64 {
    if bits == 0 {
        return 0;
    }
    let shift = 64u32.saturating_sub(bits);
    ((val << shift) as i64) >> shift
}

pub(super) fn min_signed(bits: u32) -> i64 {
    if bits == 0 {
        return 0;
    }
    i64::MIN >> 64u32.saturating_sub(bits)
}

pub(super) fn max_signed(bits: u32) -> i64 {
    if bits == 0 {
        return 0;
    }
    i64::MAX >> 64u32.saturating_sub(bits)
}

/// `AH`/`CH`/`DH`/`BH` alias bits 8..16 of their full register.
pub(super) fn is_high_byte(reg: Register) -> bool {
    matches!(
        reg,
        Register::AH | Register::CH | Register::DH | Register::BH
    )
}

/// Windows x64 ABI non-volatile (callee-saved) general-purpose registers.
pub(super) fn is_win64_nonvolatile(reg: Register) -> bool {
    matches!(
        reg.full_register(),
        Register::RBX
            | Register::RBP
            | Register::RDI
            | Register::RSI
            | Register::RSP
            | Register::R12
            | Register::R13
            | Register::R14
            | Register::R15
    )
}
