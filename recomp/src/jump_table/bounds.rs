//! Index range bounds, arithmetic range propagation, cmov clamps, and two-level index tables.

use iced_x86::{Mnemonic, OpKind, Register};

use crate::cfg::JumpTableIndex;

use super::slicer::Slicer;
use super::types::{
    AdaptedGuard, Bound, GuardAccumulator, GuardFact, Load, RangeBound, ShiftedGuardKey,
    is_high_byte, mask, max_signed, min_signed, read, sign_extend,
};
use super::{MAX_ALIAS_DEPTH, MAX_JUMP_TABLE_ENTRIES, MAX_SHIFTED_GROUPS, MAX_SLICE_DEPTH};

impl Slicer<'_, '_, '_, '_> {
    /// Proven inclusive unsigned range `[min, max]` of the low `width` bits of the full register
    /// `reg` just before position `before` (`width == 64`: of the whole register).
    pub(super) fn bound(&mut self, reg: Register, before: usize, width: u32, depth: u32) -> Option<Bound> {
        match self.range_bound(reg, before, width, depth)? {
            RangeBound::Unsigned(b) => Some(b),
            RangeBound::Signed { .. } => None,
        }
    }

    /// Proven inclusive unsigned or signed range of the low `width` bits of the full register
    /// `reg` just before position `before`.
    fn range_bound(
        &mut self,
        reg: Register,
        before: usize,
        width: u32,
        depth: u32,
    ) -> Option<RangeBound> {
        if depth > MAX_SLICE_DEPTH || width == 0 || width > 64 || !self.consume_step() {
            return None;
        }
        let reg = reg.full_register();
        let wmask = mask(width);
        let mut acc = GuardAccumulator::default();
        let mut shifted_groups: Vec<(ShiftedGuardKey, GuardAccumulator)> = Vec::new();
        let mut def_at: Option<usize> = None;

        for i in (0..before).rev() {
            let step = self.trace[i];
            if self.writes(step.instr, reg) {
                def_at = Some(i);
                break;
            }
            if let Some(taken) = step.taken
                && let Some(raw) = self.guard_at(i, taken)
                && let Some(adapted) = self.adapt_guard_ex(reg, width, i, raw)
            {
                match adapted {
                    AdaptedGuard::Direct(fact) => acc.add(fact, wmask),
                    AdaptedGuard::Shifted { key, fact } => {
                        let gmask = mask(key.guard_bits);
                        if let Some((_, group)) =
                            shifted_groups.iter_mut().find(|(k, _)| *k == key)
                        {
                            group.add(fact, gmask);
                        } else if shifted_groups.len() < MAX_SHIFTED_GROUPS {
                            let mut group = GuardAccumulator::default();
                            group.add(fact, gmask);
                            shifted_groups.push((key, group));
                        }
                    }
                }
            }
        }

        // Resolve any shifted guard groups (e.g. `lea eax, [rcx - 10]` guarded on `rcx`, or
        // unshifted index guarded via `lea eax, [rcx - 10]; cmp eax, 5; ja default`) and fold
        // them into the main accumulator.
        for (key, group) in shifted_groups {
            let pre = if key.guard_delta == 0 && key.anc_at < before {
                self.range_bound(key.anc_reg, key.anc_at, key.guard_bits, depth + 1)
            } else {
                None
            };
            let Some(guard_range) = group.resolve(pre, key.guard_bits) else {
                continue;
            };
            if key.guard_bits > key.eff_bits {
                let fits = match guard_range {
                    RangeBound::Unsigned(b) => b.max <= mask(key.eff_bits),
                    RangeBound::Signed { min, max } => {
                        min >= min_signed(key.eff_bits) && max <= max_signed(key.eff_bits)
                    }
                };
                if !fits {
                    continue;
                }
            }
            let shift_out_width = if key.sign_ext_32 { 32 } else { width };
            let Some(shifted) =
                Self::shift_range(guard_range, key.net_delta, key.eff_bits, shift_out_width)
            else {
                continue;
            };
            let final_range = if key.sign_ext_32 {
                let Some(ext) = Self::sign_extend_32_range(shifted, width) else {
                    continue;
                };
                ext
            } else if key.zero_ext && key.eff_bits < width {
                let Some(ext) = Self::zero_extend_range(shifted, key.eff_bits, width) else {
                    continue;
                };
                ext
            } else {
                shifted
            };
            match final_range {
                RangeBound::Unsigned(b) => {
                    acc.add(GuardFact::UnsignedLower(b.min), wmask);
                    acc.add(GuardFact::UnsignedUpper(b.max), wmask);
                }
                RangeBound::Signed { min, max } => {
                    acc.add(GuardFact::SignedLower(min), wmask);
                    acc.add(GuardFact::SignedUpper(max), wmask);
                }
            }
        }

        let def_b = def_at.and_then(|at| self.def_bound(at, width, depth));
        let has_guard = acc.unsigned_upper.is_some()
            || acc.unsigned_lower > 0
            || acc.signed_upper.is_some()
            || acc.signed_lower.is_some()
            || !acc.excluded.is_empty();
        if has_guard {
            self.width_only = false;
        }
        acc.resolve(def_b, width)
    }

    /// Propagate a 32-bit `RangeBound` through 32->64 sign extension (`movsxd`/`cdqe`).
    fn sign_extend_32_range(deeper: RangeBound, width: u32) -> Option<RangeBound> {
        match deeper {
            RangeBound::Unsigned(b) => {
                if width <= 32 || b.max < 0x8000_0000 {
                    Some(RangeBound::Unsigned(b))
                } else if b.index.is_none() && b.min >= 0x8000_0000 && b.max <= u64::from(u32::MAX)
                {
                    Some(RangeBound::Signed {
                        min: i64::from(b.min as u32 as i32),
                        max: i64::from(b.max as u32 as i32),
                    })
                } else {
                    None
                }
            }
            RangeBound::Signed { min, max } => {
                if min < i64::from(i32::MIN) || max > i64::from(i32::MAX) || min > max {
                    return None;
                }
                if min >= 0 {
                    Some(RangeBound::Unsigned(Bound {
                        min: min as u64,
                        max: max as u64,
                        index: None,
                    }))
                } else {
                    Some(RangeBound::Signed { min, max })
                }
            }
        }
    }

    /// Propagate an `eff_bits`-wide `RangeBound` through zero extension to `width` bits (e.g.
    /// 32-bit GPR writes zeroing bits 32..63).
    fn zero_extend_range(deeper: RangeBound, eff_bits: u32, width: u32) -> Option<RangeBound> {
        if eff_bits == 0 || eff_bits > 64 || width == 0 || width > 64 {
            return None;
        }
        match deeper {
            RangeBound::Unsigned(b) => Some(RangeBound::Unsigned(Bound {
                min: b.min.min(mask(eff_bits)).min(mask(width)),
                max: b.max.min(mask(eff_bits)).min(mask(width)),
                index: b.index,
            })),
            RangeBound::Signed { min, max } => {
                if width <= eff_bits {
                    Some(RangeBound::Signed { min, max })
                } else if min >= 0 {
                    Some(RangeBound::Unsigned(Bound {
                        min: min as u64,
                        max: max as u64,
                        index: None,
                    }))
                } else if max < 0 {
                    // All values are negative in `eff_bits`; zero-extending maps them contiguously
                    // to the top half of `[0, 2^eff_bits - 1]`.
                    let m = mask(eff_bits);
                    let lo = (min as u64) & m;
                    let hi = (max as u64) & m;
                    (lo <= hi && hi <= mask(width)).then_some(RangeBound::Unsigned(Bound {
                        min: lo,
                        max: hi,
                        index: None,
                    }))
                } else {
                    // Straddles zero: zero-extension splits the interval across `[0, max]` and
                    // `[min + 2^eff_bits, 2^eff_bits - 1]`, no longer contiguous.
                    None
                }
            }
        }
    }

    /// Shift a proven range (unsigned or signed) by signed `delta` using wrap-free modular
    /// arithmetic on `eff_bits`, returning either an unsigned range or (when `eff_bits >= width`)
    /// a contiguous signed range.
    fn shift_range(
        deeper: RangeBound,
        delta: i128,
        eff_bits: u32,
        width: u32,
    ) -> Option<RangeBound> {
        if eff_bits == 0 || eff_bits > 64 || width == 0 || width > 64 {
            return None;
        }
        let (lo, hi) = match deeper {
            RangeBound::Unsigned(b) => {
                if b.index.is_some() || b.min > b.max {
                    return None;
                }
                (i128::from(b.min), i128::from(b.max))
            }
            RangeBound::Signed { min, max } => {
                if min > max {
                    return None;
                }
                (i128::from(min), i128::from(max))
            }
        };
        let modulus = 1i128 << eff_bits;
        let len = hi.checked_sub(lo)?;
        if len < 0 || len >= modulus {
            return None;
        }
        // 1) Wrap-free unsigned output on `eff_bits` (handles both `sub eax, min_case` on unsigned
        //    `[min_case, max_case]` and `add eax, offset` / `sub eax, -offset` on signed ranges).
        let y_lo = lo.checked_add(delta)?.rem_euclid(modulus);
        let y_hi = y_lo.checked_add(len)?;
        let max_out = i128::from(mask(eff_bits.min(width)));
        if y_hi < modulus && y_hi <= max_out {
            return Some(RangeBound::Unsigned(Bound {
                min: u64::try_from(y_lo).ok()?,
                max: u64::try_from(y_hi).ok()?,
                index: None,
            }));
        }
        // 2) Wrap-free signed output on `eff_bits` (only when not zero-extended to a wider query
        //    width), allowing chained negative-offset shifts before reaching `[0, N]`.
        if eff_bits >= width {
            let half = 1i128 << (eff_bits - 1);
            let s_lo = ((lo.checked_add(delta)?.checked_add(half)?).rem_euclid(modulus)) - half;
            let s_hi = s_lo.checked_add(len)?;
            if s_lo >= i128::from(min_signed(width)) && s_hi <= i128::from(max_signed(width)) {
                if s_lo >= 0 {
                    return Some(RangeBound::Unsigned(Bound {
                        min: u64::try_from(s_lo).ok()?,
                        max: u64::try_from(s_hi).ok()?,
                        index: None,
                    }));
                }
                return Some(RangeBound::Signed {
                    min: i64::try_from(s_lo).ok()?,
                    max: i64::try_from(s_hi).ok()?,
                });
            }
        }
        None
    }

    /// Bound of the register written by the instruction at `at`.
    fn def_bound(&mut self, at: usize, width: u32, depth: u32) -> Option<RangeBound> {
        let instr = self.trace.get(at)?.instr;
        let dst = instr.op0_register();
        let src = instr.op1_register();
        let src_is_reg = instr.op_count() == 2 && instr.op1_kind() == OpKind::Register;
        match instr.mnemonic() {
            Mnemonic::Mov if src_is_reg && dst.is_gpr32() && src.is_gpr32() => {
                let deeper = self.range_bound(src, at, 32, depth + 1)?;
                Self::zero_extend_range(deeper, 32, width)
            }
            Mnemonic::Mov if src_is_reg && dst.is_gpr64() && src.is_gpr64() => {
                self.range_bound(src, at, width, depth + 1)
            }
            Mnemonic::Mov
                if instr.op_count() == 2
                    && instr.op0_kind() == OpKind::Register
                    && instr.op1_kind() == OpKind::Memory
                    && width <= 8
                    && dst.is_gpr8()
                    && !is_high_byte(dst) =>
            {
                let load = self.table_load(at, 1, 1, depth)?;
                self.index_table_from_load(load, 1, false, width, depth)
                    .map(RangeBound::Unsigned)
            }
            // 16-bit index table (`mov r16, word [base + idx*2 + disp]`).
            Mnemonic::Mov
                if instr.op_count() == 2
                    && instr.op0_kind() == OpKind::Register
                    && instr.op1_kind() == OpKind::Memory
                    && width <= 16
                    && dst.is_gpr16() =>
            {
                let load = self.table_load(at, 1, 2, depth)?;
                self.index_table_from_load(load, 2, false, width, depth)
                    .map(RangeBound::Unsigned)
            }
            // 32-bit index table (`mov r32, dword [base + idx*4 + disp]`) or guarded memory slot.
            Mnemonic::Mov
                if instr.op_count() == 2
                    && instr.op0_kind() == OpKind::Register
                    && instr.op1_kind() == OpKind::Memory
                    && dst.is_gpr32()
                    && instr.memory_size().size() == 4 =>
            {
                if let Some(load) = self.table_load(at, 1, 4, depth) {
                    return self
                        .index_table_from_load(load, 4, false, width, depth)
                        .map(RangeBound::Unsigned);
                }
                self.slot_bound(at, width).map(RangeBound::Unsigned)
            }
            // 64-bit index reloaded from a guarded memory slot (`mov rax, [rsp+0x30]`).
            Mnemonic::Mov
                if instr.op_count() == 2
                    && instr.op0_kind() == OpKind::Register
                    && instr.op1_kind() == OpKind::Memory
                    && dst.is_gpr64()
                    && instr.memory_size().size() == 8 =>
            {
                self.slot_bound(at, width).map(RangeBound::Unsigned)
            }
            Mnemonic::Mov
                if instr.op_count() == 2
                    && instr.op0_kind() == OpKind::Register
                    && dst.is_gpr()
                    && instr.try_immediate(1).is_ok()
                    && (dst.is_gpr32()
                        || dst.is_gpr64()
                        || (!is_high_byte(dst) && width <= dst.size() as u32 * 8)) =>
            {
                let dst_bits = dst.size() as u32 * 8;
                let v = (instr.try_immediate(1).ok()? & mask(dst_bits)) & mask(width);
                Some(RangeBound::Unsigned(Bound {
                    min: v,
                    max: v,
                    index: None,
                }))
            }
            Mnemonic::Xor
                if src_is_reg
                    && dst == src
                    && dst.is_gpr()
                    && (dst.is_gpr32()
                        || dst.is_gpr64()
                        || (!is_high_byte(dst) && width <= dst.size() as u32 * 8)) =>
            {
                Some(RangeBound::Unsigned(Bound {
                    min: 0,
                    max: 0,
                    index: None,
                }))
            }
            Mnemonic::Movsxd if src_is_reg && dst.is_gpr64() && src.is_gpr32() => {
                let deeper = self.range_bound(src, at, 32, depth + 1)?;
                Self::sign_extend_32_range(deeper, width)
            }
            // 32-bit sign-extended index table (`movsxd r64, dword [base + idx*4 + disp]`) or
            // guarded 32-bit stack slot.
            Mnemonic::Movsxd
                if instr.op_count() == 2
                    && instr.op0_kind() == OpKind::Register
                    && instr.op1_kind() == OpKind::Memory
                    && dst.is_gpr64()
                    && instr.memory_size().size() == 4 =>
            {
                if let Some(load) = self.table_load(at, 1, 4, depth) {
                    return self
                        .index_table_from_load(load, 4, true, width, depth)
                        .map(RangeBound::Unsigned);
                }
                let slot = self.slot_bound(at, 32)?;
                Self::sign_extend_32_range(RangeBound::Unsigned(slot), width)
            }
            Mnemonic::Cdqe => {
                let deeper = self.range_bound(Register::RAX, at, 32, depth + 1)?;
                Self::sign_extend_32_range(deeper, width)
            }
            // 8-bit / 16-bit sign-extended index table (`movsx r32/r64, byte/word [base + idx*s + disp]`).
            Mnemonic::Movsx
                if instr.op_count() == 2
                    && instr.op0_kind() == OpKind::Register
                    && instr.op1_kind() == OpKind::Memory
                    && matches!(instr.memory_size().size(), 1 | 2)
                    && (dst.is_gpr32()
                        || dst.is_gpr64()
                        || (dst.is_gpr16() && instr.memory_size().size() == 1 && width <= 16)) =>
            {
                let elem = instr.memory_size().size() as u32;
                let load = self.table_load(at, 1, elem, depth)?;
                self.index_table_from_load(load, elem, true, width, depth)
                    .map(RangeBound::Unsigned)
            }
            Mnemonic::Movzx
                if src_is_reg
                    && (src.is_gpr8() || src.is_gpr16())
                    && (dst.is_gpr32() || dst.is_gpr64() || width <= dst.size() as u32 * 8) =>
            {
                let bits = src.size() as u32 * 8;
                let deeper = if is_high_byte(src) {
                    None
                } else {
                    self.bound(src, at, bits, depth + 1)
                };
                match deeper {
                    Some(b) => Some(RangeBound::Unsigned(Bound {
                        min: b.min.min(mask(bits)),
                        max: b.max.min(mask(bits)),
                        index: b.index,
                    })),
                    None => {
                        self.width_only = true;
                        Some(RangeBound::Unsigned(Bound {
                            min: 0,
                            max: mask(bits),
                            index: None,
                        }))
                    }
                }
            }
            Mnemonic::Movzx
                if instr.op1_kind() == OpKind::Memory
                    && matches!(instr.memory_size().size(), 1 | 2)
                    && (dst.is_gpr32()
                        || dst.is_gpr64()
                        || (dst.is_gpr16() && instr.memory_size().size() == 1 && width <= 16)) =>
            {
                let elem = instr.memory_size().size() as u32;
                if let Some(load) = self.table_load(at, 1, elem, depth) {
                    self.index_table_from_load(load, elem, false, width, depth)
                        .map(RangeBound::Unsigned)
                } else {
                    let max = mask(elem * 8);
                    if max <= mask(width) {
                        self.width_only = true;
                        Some(RangeBound::Unsigned(Bound {
                            min: 0,
                            max,
                            index: None,
                        }))
                    } else {
                        None
                    }
                }
            }
            // Power-of-2 or arbitrary bitmask bound (`and ecx, 7`, `and rcx, 0xf`, etc.).
            Mnemonic::And
                if instr.op_count() == 2
                    && instr.op0_kind() == OpKind::Register
                    && dst.is_gpr()
                    && instr.try_immediate(1).is_ok() =>
            {
                let dst_bits = dst.size() as u32 * 8;
                if !(dst.is_gpr32() || dst.is_gpr64() || (!is_high_byte(dst) && width <= dst_bits))
                {
                    return None;
                }
                let imm_mask = instr.try_immediate(1).ok()? & mask(dst_bits);
                let deeper = self.bound(dst, at, dst_bits, depth + 1);
                let max = deeper
                    .map_or(imm_mask, |b| b.max.min(imm_mask))
                    .min(mask(width));
                Some(RangeBound::Unsigned(Bound {
                    min: 0,
                    max,
                    index: None,
                }))
            }
            // Value-preserving `and r, r` / `or r, r` (often used to test sign/zero).
            Mnemonic::And | Mnemonic::Or
                if src_is_reg && dst == src && (dst.is_gpr32() || dst.is_gpr64()) =>
            {
                let eff_bits = if dst.is_gpr32() { 32 } else { width };
                let deeper = self.range_bound(dst, at, eff_bits, depth + 1)?;
                if dst.is_gpr32() {
                    Self::zero_extend_range(deeper, 32, width)
                } else {
                    Some(deeper)
                }
            }
            // Logical right shift (`shr eax, 28` -> `0..=15`).
            Mnemonic::Shr
                if instr.op_count() == 2
                    && instr.op0_kind() == OpKind::Register
                    && dst.is_gpr()
                    && instr.try_immediate(1).is_ok() =>
            {
                let dst_bits = dst.size() as u32 * 8;
                if !(dst.is_gpr32() || dst.is_gpr64() || (!is_high_byte(dst) && width <= dst_bits))
                {
                    return None;
                }
                let shift =
                    (instr.try_immediate(1).ok()? & if dst_bits == 64 { 63 } else { 31 }) as u32;
                let deeper = self.bound(dst, at, dst_bits, depth + 1);
                let wmask = mask(width);
                let (min, max) = match deeper {
                    Some(b) => {
                        let lo = b.min >> shift;
                        let hi = b.max >> shift;
                        if hi <= wmask {
                            (lo, hi)
                        } else {
                            (0, wmask)
                        }
                    }
                    None => (0, (mask(dst_bits) >> shift).min(wmask)),
                };
                // Nothing narrowed the shifted value (`shr eax, 24` of a loaded dword): the bound
                // is only the width left by the shift, like a zero-extended byte or word.
                if min == 0 && shift > 0 && max == mask(dst_bits) >> shift {
                    self.width_only = true;
                }
                Some(RangeBound::Unsigned(Bound {
                    min,
                    max,
                    index: None,
                }))
            }
            // Case-offset shift: `sub r, imm` / `add r, imm` / `dec r` / `inc r`.
            Mnemonic::Sub | Mnemonic::Add
                if instr.op_count() == 2
                    && instr.op0_kind() == OpKind::Register
                    && instr.try_immediate(1).is_ok()
                    && (dst.is_gpr32() || dst.is_gpr64()) =>
            {
                let eff_bits = if dst.is_gpr32() { 32 } else { width };
                let imm = instr.try_immediate(1).ok()?;
                let signed_imm = i128::from(sign_extend(imm, eff_bits));
                let delta = if instr.mnemonic() == Mnemonic::Sub {
                    -signed_imm
                } else {
                    signed_imm
                };
                let deeper = self.range_bound(dst, at, eff_bits, depth + 1)?;
                Self::shift_range(deeper, delta, eff_bits, width)
            }
            Mnemonic::Dec | Mnemonic::Inc
                if instr.op_count() == 1
                    && instr.op0_kind() == OpKind::Register
                    && (dst.is_gpr32() || dst.is_gpr64()) =>
            {
                let eff_bits = if dst.is_gpr32() { 32 } else { width };
                let delta = if instr.mnemonic() == Mnemonic::Dec {
                    -1
                } else {
                    1
                };
                let deeper = self.range_bound(dst, at, eff_bits, depth + 1)?;
                Self::shift_range(deeper, delta, eff_bits, width)
            }
            // `lea dst, [src + disp]` (copy or case-offset shift, e.g. `lea eax, [rcx - min_case]`).
            Mnemonic::Lea
                if instr.op_count() == 2
                    && instr.op0_kind() == OpKind::Register
                    && instr.op1_kind() == OpKind::Memory
                    && !instr.is_ip_rel_memory_operand()
                    && (dst.is_gpr32() || dst.is_gpr64())
                    && instr.memory_base().is_gpr64()
                    && instr.memory_index() == Register::None =>
            {
                let eff_bits = if dst.is_gpr32() { 32 } else { width };
                let src_reg = instr.memory_base();
                let disp = sign_extend(instr.memory_displacement64(), eff_bits);
                let deeper = self.range_bound(src_reg, at, eff_bits, depth + 1)?;
                if disp == 0 {
                    if dst.is_gpr32() {
                        Self::zero_extend_range(deeper, 32, width)
                    } else {
                        Some(deeper)
                    }
                } else {
                    Self::shift_range(deeper, i128::from(disp), eff_bits, width)
                }
            }
            // Branchless switch clamp: `cmp dst, imm; cmovcc dst, src` (e.g. `cmova eax, edx`
            // clamping an out-of-range index to a bounded default slot).
            Mnemonic::Cmova
            | Mnemonic::Cmovae
            | Mnemonic::Cmovb
            | Mnemonic::Cmovbe
            | Mnemonic::Cmovg
            | Mnemonic::Cmovge
            | Mnemonic::Cmovl
            | Mnemonic::Cmovle
                if src_is_reg
                    && ((dst.is_gpr32() && src.is_gpr32())
                        || (dst.is_gpr64() && src.is_gpr64())) =>
            {
                self.cmov_clamp_bound(at, width, depth)
            }
            _ => None,
        }
    }

    /// Map a conditional-move mnemonic to the equivalent conditional-branch mnemonic.
    fn cmov_to_jcc(mnemonic: Mnemonic) -> Option<Mnemonic> {
        match mnemonic {
            Mnemonic::Cmova => Some(Mnemonic::Ja),
            Mnemonic::Cmovae => Some(Mnemonic::Jae),
            Mnemonic::Cmovb => Some(Mnemonic::Jb),
            Mnemonic::Cmovbe => Some(Mnemonic::Jbe),
            Mnemonic::Cmovg => Some(Mnemonic::Jg),
            Mnemonic::Cmovge => Some(Mnemonic::Jge),
            Mnemonic::Cmovl => Some(Mnemonic::Jl),
            Mnemonic::Cmovle => Some(Mnemonic::Jle),
            _ => None,
        }
    }

    /// Flip a conditional branch for swapped operands (`cmp a, b` <-> `cmp b, a`).
    pub(super) fn swap_jcc(jcc: Mnemonic) -> Option<Mnemonic> {
        match jcc {
            Mnemonic::Ja => Some(Mnemonic::Jb),
            Mnemonic::Jae => Some(Mnemonic::Jbe),
            Mnemonic::Jb => Some(Mnemonic::Ja),
            Mnemonic::Jbe => Some(Mnemonic::Jae),
            Mnemonic::Jg => Some(Mnemonic::Jl),
            Mnemonic::Jge => Some(Mnemonic::Jle),
            Mnemonic::Jl => Some(Mnemonic::Jg),
            Mnemonic::Jle => Some(Mnemonic::Jge),
            Mnemonic::Je => Some(Mnemonic::Je),
            Mnemonic::Jne => Some(Mnemonic::Jne),
            _ => None,
        }
    }

    /// Convex hull of two proven ranges of the same bit width (drops any two-level index table).
    fn union_range(a: RangeBound, b: RangeBound) -> Option<RangeBound> {
        match (a, b) {
            (RangeBound::Unsigned(ua), RangeBound::Unsigned(ub)) => {
                Some(RangeBound::Unsigned(Bound {
                    min: ua.min.min(ub.min),
                    max: ua.max.max(ub.max),
                    index: None,
                }))
            }
            (RangeBound::Signed { min: a_lo, max: a_hi }, RangeBound::Signed { min: b_lo, max: b_hi }) => {
                Some(RangeBound::Signed {
                    min: a_lo.min(b_lo),
                    max: a_hi.max(b_hi),
                })
            }
            (RangeBound::Signed { min: s_lo, max: s_hi }, RangeBound::Unsigned(u))
            | (RangeBound::Unsigned(u), RangeBound::Signed { min: s_lo, max: s_hi }) => {
                let u_lo = i64::try_from(u.min).ok()?;
                let u_hi = i64::try_from(u.max).ok()?;
                let lo = s_lo.min(u_lo);
                let hi = s_hi.max(u_hi);
                if lo >= 0 {
                    Some(RangeBound::Unsigned(Bound {
                        min: lo as u64,
                        max: hi as u64,
                        index: None,
                    }))
                } else {
                    Some(RangeBound::Signed { min: lo, max: hi })
                }
            }
        }
    }

    /// Bound of a branchless clamp `cmp dst, imm; cmovcc dst, src`: when `cmovcc` is not taken,
    /// `dst` satisfies the negated flag condition; when taken, `dst` receives `src`. The result is
    /// the conservative union of both branches.
    fn cmov_clamp_bound(&mut self, at: usize, width: u32, depth: u32) -> Option<RangeBound> {
        let instr = self.trace.get(at)?.instr;
        let dst = instr.op0_register();
        let src = instr.op1_register();
        let jcc = Self::cmov_to_jcc(instr.mnemonic())?;
        let eff_bits = if dst.is_gpr32() { 32 } else { 64 };
        let raw = self.flag_guard_for_jcc(at, jcc, false)?;
        if raw.reg.full_register() != dst.full_register()
            || raw.bits != eff_bits
            || raw.at != at
        {
            return None;
        }
        let mut acc = GuardAccumulator::default();
        acc.add(raw.fact, mask(eff_bits));
        let pre_dst = self.range_bound(dst, at, eff_bits, depth + 1);
        let keep = acc.resolve(pre_dst, eff_bits)?;
        let taken = self.range_bound(src, at, eff_bits, depth + 1)?;
        let merged = Self::union_range(keep, taken)?;
        if dst.is_gpr32() {
            Self::zero_extend_range(merged, 32, width)
        } else {
            Some(merged)
        }
    }

    /// Resolve a compile-time constant immediate loaded into `reg` before `before` (e.g.
    /// `xor edx, edx` -> `0`, `mov edx, 12` -> `12`, through up to [`MAX_ALIAS_DEPTH`] copies).
    pub(super) fn const_imm(&mut self, reg: Register, before: usize, bits: u32, depth: u32) -> Option<u64> {
        if bits == 0 || bits > 64 || depth > MAX_ALIAS_DEPTH || !self.consume_step() {
            return None;
        }
        let full = reg.full_register();
        let at = self.def(full, before)?;
        let instr = self.trace[at].instr;
        if instr.op_count() != 2 || instr.op0_kind() != OpKind::Register {
            return None;
        }
        let dst = instr.op0_register();
        let dst_bits = dst.size() as u32 * 8;
        match instr.mnemonic() {
            Mnemonic::Xor
                if instr.op1_kind() == OpKind::Register
                    && dst == instr.op1_register()
                    && (dst.is_gpr32() || dst.is_gpr64() || (!is_high_byte(dst) && dst_bits >= bits)) =>
            {
                Some(0)
            }
            Mnemonic::Mov
                if instr.try_immediate(1).is_ok()
                    && (dst.is_gpr32() || dst.is_gpr64() || (!is_high_byte(dst) && dst_bits >= bits)) =>
            {
                let v = instr.try_immediate(1).ok()? & mask(dst_bits);
                Some(v & mask(bits))
            }
            Mnemonic::Mov if instr.op1_kind() == OpKind::Register => {
                let src = instr.op1_register();
                if dst.is_gpr64() && src.is_gpr64() {
                    self.const_imm(src, at, bits, depth + 1)
                } else if dst.is_gpr32() && src.is_gpr32() {
                    self.const_imm(src, at, bits.min(32), depth + 1)
                        .map(|v| v & mask(bits))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Two-level dispatch: 8-bit, 16-bit, or 32-bit unsigned (`mov`/`movzx`) or signed
    /// (`movsx`/`movsxd`) index table read from `load`. Rejects signed tables immediately if ANY
    /// entry in the bounded range is negative.
    fn index_table_from_load(
        &mut self,
        load: Load,
        element: u32,
        signed: bool,
        width: u32,
        depth: u32,
    ) -> Option<Bound> {
        if depth > MAX_SLICE_DEPTH || width == 0 || width > 64 || !self.consume_step() {
            return None;
        }
        let load_site = self.trace.get(load.at)?.instr.ip();
        let outer = self.bound(load.index, load.index_at, load.index_width, depth + 1)?;
        if outer.index.is_some() || outer.min > outer.max {
            return None;
        }
        let count = outer.max.checked_sub(outer.min)?.checked_add(1)?;
        if count > MAX_JUMP_TABLE_ENTRIES {
            return None;
        }
        let elem = u64::from(element);
        let table_start = load.table.checked_add(outer.min.checked_mul(elem)?)?;
        let byte_len = count.checked_mul(elem)?;
        table_start.checked_add(byte_len)?;
        let bytes = read(self.image, table_start, byte_len)?;
        let max = match (element, signed) {
            (1, false) => u64::from(bytes.iter().copied().max()?),
            (1, true) => {
                let mut m: u64 = 0;
                for &b in bytes {
                    let v = b as i8;
                    if v < 0 {
                        return None;
                    }
                    m = m.max(v as u64);
                }
                m
            }
            (2, false) => bytes
                .chunks_exact(2)
                .map(|c| u64::from(u16::from_le_bytes([c[0], c[1]])))
                .max()?,
            (2, true) => {
                let mut m: u64 = 0;
                for c in bytes.chunks_exact(2) {
                    let v = i16::from_le_bytes([c[0], c[1]]);
                    if v < 0 {
                        return None;
                    }
                    m = m.max(v as u64);
                }
                m
            }
            (4, false) => bytes
                .chunks_exact(4)
                .map(|c| u64::from(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .max()?,
            (4, true) => {
                let mut m: u64 = 0;
                for c in bytes.chunks_exact(4) {
                    let v = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    if v < 0 {
                        return None;
                    }
                    m = m.max(v as u64);
                }
                m
            }
            _ => return None,
        };
        if max >= MAX_JUMP_TABLE_ENTRIES || max > mask(width) {
            return None;
        }
        Some(Bound {
            min: 0,
            max,
            index: Some(JumpTableIndex {
                load_site,
                table: table_start,
                len: byte_len,
            }),
        })
    }
}
