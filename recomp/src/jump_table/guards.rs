//! Flag/branch guards, stack-slot aliasing and bounds, and SSA alias-chain guard adaptation.

use iced_x86::{FlowControl, Instruction, Mnemonic, OpAccess, OpKind, Register};

use super::MAX_ALIAS_DEPTH;
use super::slicer::Slicer;
use super::types::{
    AdaptedGuard, AliasNode, Bound, GuardFact, RawGuard, ShiftedGuardKey, checked_rip_target,
    is_high_byte, mask, max_signed, min_signed, sign_extend,
};

impl Slicer<'_, '_, '_, '_> {
    /// Constraint implied by the conditional branch at `at` (taken or not, per `taken`) from the
    /// last flag-modifying instruction before it.
    pub(super) fn guard_at(&mut self, at: usize, taken: bool) -> Option<RawGuard> {
        let jcc = self.trace.get(at)?.instr.mnemonic();
        self.flag_guard_for_jcc(at, jcc, taken)
    }

    /// Constraint implied by evaluating `jcc` (`taken` or fallthrough) at trace position `at`
    /// against the last flag-modifying instruction before `at`.
    pub(super) fn flag_guard_for_jcc(&mut self, at: usize, jcc: Mnemonic, taken: bool) -> Option<RawGuard> {
        for i in (0..at).rev() {
            let instr = self.trace[i].instr;
            if matches!(
                instr.flow_control(),
                FlowControl::Call | FlowControl::IndirectCall
            ) {
                return None;
            }
            if instr.rflags_modified() == 0 {
                continue;
            }
            match instr.mnemonic() {
                Mnemonic::Cmp => {
                    if instr.op0_kind() != OpKind::Register {
                        return None;
                    }
                    let cmp_reg = instr.op0_register();
                    let bits = cmp_reg.size() as u32 * 8;
                    if !cmp_reg.is_gpr() || bits == 0 || bits > 64 || is_high_byte(cmp_reg) {
                        return None;
                    }
                    if let Ok(imm) = instr.try_immediate(1) {
                        if (i + 1..at).any(|k| self.writes(self.trace[k].instr, cmp_reg)) {
                            return None;
                        }
                        let fact = Self::cmp_imm_fact(jcc, taken, imm, bits)?;
                        return Some(RawGuard {
                            reg: cmp_reg,
                            bits,
                            fact,
                            at,
                        });
                    }
                    if instr.op1_kind() == OpKind::Register {
                        let rhs = instr.op1_register();
                        if !rhs.is_gpr() || is_high_byte(rhs) || rhs.size() != cmp_reg.size() {
                            return None;
                        }
                        if let Some(imm) = self.const_imm(rhs, i, bits, 0) {
                            if (i + 1..at).any(|k| self.writes(self.trace[k].instr, cmp_reg)) {
                                return None;
                            }
                            let fact = Self::cmp_imm_fact(jcc, taken, imm, bits)?;
                            return Some(RawGuard {
                                reg: cmp_reg,
                                bits,
                                fact,
                                at,
                            });
                        }
                        if let Some(imm) = self.const_imm(cmp_reg, i, bits, 0)
                            && let Some(swapped) = Self::swap_jcc(jcc)
                            && !(i + 1..at).any(|k| self.writes(self.trace[k].instr, rhs))
                        {
                            let fact = Self::cmp_imm_fact(swapped, taken, imm, bits)?;
                            return Some(RawGuard {
                                reg: rhs,
                                bits,
                                fact,
                                at,
                            });
                        }
                    }
                    return None;
                }
                Mnemonic::Sub => {
                    if instr.op_count() != 2 || instr.op0_kind() != OpKind::Register {
                        return None;
                    }
                    let sub_reg = instr.op0_register();
                    let bits = sub_reg.size() as u32 * 8;
                    if !sub_reg.is_gpr() || bits == 0 || bits > 64 || is_high_byte(sub_reg) {
                        return None;
                    }
                    let imm = if let Ok(v) = instr.try_immediate(1) {
                        v
                    } else if instr.op1_kind() == OpKind::Register {
                        let rhs = instr.op1_register();
                        if !rhs.is_gpr() || is_high_byte(rhs) || rhs.size() != sub_reg.size() {
                            return None;
                        }
                        self.const_imm(rhs, i, bits, 0)?
                    } else {
                        return None;
                    };
                    // `sub r, imm` sets flags identically to `cmp r_before, imm`; anchor the guard
                    // at `i` (just before `sub` writes `r`).
                    let fact = Self::cmp_imm_fact(jcc, taken, imm, bits)?;
                    return Some(RawGuard {
                        reg: sub_reg,
                        bits,
                        fact,
                        at: i,
                    });
                }
                Mnemonic::Dec => {
                    // `dec r` sets ZF/SF/OF identically to `cmp r_before, 1`, but leaves CF
                    // unchanged — reject any CF-dependent branch condition (`ja`/`jae`/`jb`/`jbe`).
                    if !matches!(
                        jcc,
                        Mnemonic::Je
                            | Mnemonic::Jne
                            | Mnemonic::Js
                            | Mnemonic::Jns
                            | Mnemonic::Jl
                            | Mnemonic::Jle
                            | Mnemonic::Jg
                            | Mnemonic::Jge
                    ) {
                        return None;
                    }
                    if instr.op_count() != 1 || instr.op0_kind() != OpKind::Register {
                        return None;
                    }
                    let dec_reg = instr.op0_register();
                    let bits = dec_reg.size() as u32 * 8;
                    if !dec_reg.is_gpr() || bits == 0 || bits > 64 || is_high_byte(dec_reg) {
                        return None;
                    }
                    let fact = Self::cmp_imm_fact(jcc, taken, 1, bits)?;
                    return Some(RawGuard {
                        reg: dec_reg,
                        bits,
                        fact,
                        at: i,
                    });
                }
                Mnemonic::Test | Mnemonic::And | Mnemonic::Or => {
                    if instr.op0_kind() != OpKind::Register {
                        return None;
                    }
                    let r = instr.op0_register();
                    let bits = r.size() as u32 * 8;
                    if !r.is_gpr()
                        || bits == 0
                        || bits > 64
                        || is_high_byte(r)
                        || (i + 1..at).any(|k| self.writes(self.trace[k].instr, r))
                    {
                        return None;
                    }
                    if instr.op1_kind() == OpKind::Register && instr.op1_register() == r {
                        let fact = match (jcc, taken) {
                            (Mnemonic::Js, false)
                            | (Mnemonic::Jns, true)
                            | (Mnemonic::Jl, false)
                            | (Mnemonic::Jge, true) => GuardFact::SignedLower(0),
                            (Mnemonic::Jle, false) | (Mnemonic::Jg, true) => {
                                GuardFact::SignedLower(1)
                            }
                            (Mnemonic::Je, true) | (Mnemonic::Jne, false) => GuardFact::Equal(0),
                            (Mnemonic::Je, false) | (Mnemonic::Jne, true) => GuardFact::NotEqual(0),
                            _ => return None,
                        };
                        return Some(RawGuard {
                            reg: r,
                            bits,
                            fact,
                            at,
                        });
                    }
                    if instr.mnemonic() == Mnemonic::Test
                        && let Ok(imm) = instr.try_immediate(1)
                    {
                        let imm_u = imm & mask(bits);
                        if matches!((jcc, taken), (Mnemonic::Je, true) | (Mnemonic::Jne, false)) {
                            return Some(RawGuard {
                                reg: r,
                                bits,
                                fact: GuardFact::UnsignedUpper((!imm_u) & mask(bits)),
                                at,
                            });
                        }
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    /// Whether `instr` may write memory (explicit operands, pushes, string stores, calls).
    fn writes_memory(&mut self, instr: &Instruction) -> bool {
        if matches!(
            instr.flow_control(),
            FlowControl::Call | FlowControl::IndirectCall
        ) {
            return true;
        }
        self.info.info(instr).used_memory().iter().any(|m| {
            matches!(
                m.access(),
                OpAccess::Write
                    | OpAccess::CondWrite
                    | OpAccess::ReadWrite
                    | OpAccess::ReadCondWrite
            )
        })
    }

    /// Fixed `[rsp + disp]` or `[rbp + disp]` byte span `(base, disp, size)` for non-indexed
    /// stack/frame slots.
    fn fixed_frame_slot(instr: &Instruction, op: u32) -> Option<(Register, i64, u64)> {
        if instr.op_kind(op) != OpKind::Memory
            || instr.is_ip_rel_memory_operand()
            || instr.memory_index() != Register::None
            || matches!(instr.memory_segment(), Register::FS | Register::GS)
        {
            return None;
        }
        let base = instr.memory_base();
        if !matches!(base, Register::RSP | Register::RBP) {
            return None;
        }
        let size = instr.memory_size().size() as u64;
        (size > 0).then_some((base, instr.memory_displacement64() as i64, size))
    }

    /// Whether `instr` may write memory that overlaps the slot operand `slot_instr[slot_op]`.
    /// Two fixed `[rsp+d]`/`[rbp+d]` slots on the same unmodified frame base with non-overlapping
    /// byte spans are provably disjoint; all other memory writes and calls return `true`.
    pub(super) fn may_alias_slot(&mut self, instr: &Instruction, slot_instr: &Instruction, slot_op: u32) -> bool {
        if !self.writes_memory(instr) {
            return false;
        }
        if matches!(
            instr.flow_control(),
            FlowControl::Call | FlowControl::IndirectCall
        ) {
            return true;
        }
        let Some((slot_base, slot_disp, slot_size)) = Self::fixed_frame_slot(slot_instr, slot_op)
        else {
            return true;
        };
        let slot_lo = i128::from(slot_disp);
        let slot_hi = slot_lo + i128::from(slot_size);
        let ii = self.info.info(instr);
        for m in ii.used_memory() {
            if !matches!(
                m.access(),
                OpAccess::Write
                    | OpAccess::CondWrite
                    | OpAccess::ReadWrite
                    | OpAccess::ReadCondWrite
            ) {
                continue;
            }
            if m.base() != slot_base
                || m.index() != Register::None
                || matches!(m.segment(), Register::FS | Register::GS)
            {
                return true;
            }
            let write_size = m.memory_size().size() as u64;
            if write_size == 0 {
                return true;
            }
            let w_lo = i128::from(m.displacement() as i64);
            let w_hi = w_lo + i128::from(write_size);
            if w_lo < slot_hi && slot_lo < w_hi {
                return true;
            }
        }
        false
    }

    /// Whether the memory operands of `a` (operand `a_op`) and `b` (operand `b_op`) name the same
    /// non-indexed location of the same size, e.g. the stack slot `[rsp+0x30]` in
    /// `cmp dword [rsp+0x30], 11` and `mov eax, [rsp+0x30]`.
    pub(super) fn same_slot(a: &Instruction, a_op: u32, b: &Instruction, b_op: u32) -> bool {
        a.op_kind(a_op) == OpKind::Memory
            && b.op_kind(b_op) == OpKind::Memory
            && a.memory_index() == Register::None
            && b.memory_index() == Register::None
            && a.memory_segment() == b.memory_segment()
            && !matches!(a.memory_segment(), Register::FS | Register::GS)
            && a.memory_size().size() == b.memory_size().size()
            && if a.is_ip_rel_memory_operand() || b.is_ip_rel_memory_operand() {
                matches!(
                    (checked_rip_target(a), checked_rip_target(b)),
                    (Some(ta), Some(tb)) if ta == tb
                )
            } else {
                a.memory_base().is_gpr64()
                    && a.memory_base() == b.memory_base()
                    && a.memory_displacement64() == b.memory_displacement64()
            }
    }

    /// Bound of `mov r, [slot]` at `at` from `cmp [slot], imm` + `jcc` guards on the path before
    /// it, accepted only while nothing on the path between guard and load can write memory or
    /// change the slot's base register (`cmp dword [rsp+0x30], 11; ja default; ...;
    /// mov eax, [rsp+0x30]`).
    pub(super) fn slot_bound(&mut self, at: usize, width: u32) -> Option<Bound> {
        if width == 0 || width > 64 {
            return None;
        }
        let load = self.trace.get(at)?.instr;
        let base = load.memory_base();
        let bits = load.memory_size().size() as u32 * 8;
        if bits == 0 || bits > 64 {
            return None;
        }
        let mut upper: Option<u64> = None;
        let mut lower: u64 = 0;
        for i in (0..at).rev() {
            let instr = self.trace[i].instr;
            if self.may_alias_slot(instr, load, 1) || (base.is_gpr64() && self.writes(instr, base)) {
                break;
            }
            if instr.mnemonic() == Mnemonic::Cmp
                && Self::same_slot(instr, 0, load, 1)
                && let Ok(imm) = instr.try_immediate(1)
            {
                // The flags of this `cmp` reach every later `jcc` up to the next flag write.
                for k in i + 1..at {
                    let step = self.trace[k];
                    if let Some(taken) = step.taken
                        && let Some(fact) =
                            Self::cmp_imm_fact(step.instr.mnemonic(), taken, imm, bits)
                    {
                        match fact {
                            GuardFact::UnsignedUpper(u) => {
                                upper = Some(upper.map_or(u, |cur| cur.min(u)));
                            }
                            GuardFact::UnsignedLower(l) => lower = lower.max(l),
                            GuardFact::Equal(v) => {
                                lower = lower.max(v);
                                upper = Some(upper.map_or(v, |cur| cur.min(v)));
                            }
                            _ => {}
                        }
                    }
                    if step.instr.rflags_modified() != 0 {
                        break;
                    }
                }
            }
        }
        let upper = upper?;
        if upper > mask(width) {
            return Some(Bound {
                min: 0,
                max: mask(width),
                index: None,
            });
        }
        let max = upper;
        (lower <= max).then_some(Bound {
            min: lower,
            max,
            index: None,
        })
    }

    /// Fact proven about the left operand of `cmp x, imm` (`bits` wide) when the conditional
    /// branch `jcc` is taken (`taken`) or falls through.
    pub(super) fn cmp_imm_fact(jcc: Mnemonic, taken: bool, imm: u64, bits: u32) -> Option<GuardFact> {
        if bits == 0 || bits > 64 {
            return None;
        }
        let imm_u = imm & mask(bits);
        let imm_s = sign_extend(imm, bits);
        let fact = match (jcc, taken) {
            (Mnemonic::Ja, false) | (Mnemonic::Jbe, true) => GuardFact::UnsignedUpper(imm_u),
            (Mnemonic::Jae, false) | (Mnemonic::Jb, true) => {
                GuardFact::UnsignedUpper(imm_u.checked_sub(1)?)
            }
            (Mnemonic::Jb, false) | (Mnemonic::Jae, true) => GuardFact::UnsignedLower(imm_u),
            (Mnemonic::Jbe, false) | (Mnemonic::Ja, true) => {
                if imm_u < mask(bits) {
                    GuardFact::UnsignedLower(imm_u.checked_add(1)?)
                } else {
                    return None;
                }
            }
            (Mnemonic::Jg, false) | (Mnemonic::Jle, true) => GuardFact::SignedUpper(imm_s),
            (Mnemonic::Jge, false) | (Mnemonic::Jl, true) => {
                if imm_s > min_signed(bits) {
                    GuardFact::SignedUpper(imm_s.checked_sub(1)?)
                } else {
                    return None;
                }
            }
            (Mnemonic::Jl, false) | (Mnemonic::Jge, true) => GuardFact::SignedLower(imm_s),
            (Mnemonic::Jle, false) | (Mnemonic::Jg, true) => {
                if imm_s < max_signed(bits) {
                    GuardFact::SignedLower(imm_s.checked_add(1)?)
                } else {
                    return None;
                }
            }
            (Mnemonic::Je, true) | (Mnemonic::Jne, false) => GuardFact::Equal(imm_u),
            (Mnemonic::Je, false) | (Mnemonic::Jne, true) => GuardFact::NotEqual(imm_u),
            (Mnemonic::Js, false) | (Mnemonic::Jns, true) if imm_u == 0 => {
                GuardFact::SignedLower(0)
            }
            _ => return None,
        };
        Some(fact)
    }

    /// Trace a register backwards from `start_pos` through copy, extension, and constant-offset
    /// instructions (`mov`, `movsxd`, `cdqe`, `movzx`, `lea [src+disp]`, `add`/`sub`/`inc`/`dec`),
    /// recording each ancestor's exact SSA identity `(full_reg, def_pos)` so live-span clobbers
    /// are checked accurately per hop.
    fn trace_alias_chain(
        &mut self,
        start_reg: Register,
        start_width: u32,
        start_pos: usize,
    ) -> Vec<AliasNode> {
        let mut chain = Vec::with_capacity(MAX_ALIAS_DEPTH as usize + 1);
        let mut cur_reg = start_reg.full_register();
        let mut cur_width = start_width;
        let mut cur_pos = start_pos;
        let mut cur_delta: i128 = 0;
        let mut sign_ext_32 = false;
        let mut zero_ext = false;

        let mut cur_def = self.def(cur_reg, cur_pos);
        chain.push(AliasNode {
            reg: cur_reg,
            def: cur_def,
            at: cur_pos,
            eff_bits: cur_width,
            delta: 0,
            sign_ext_32: false,
            zero_ext: false,
        });

        for _ in 0..MAX_ALIAS_DEPTH {
            if !self.consume_step() {
                break;
            }
            let Some(def_at) = cur_def else {
                break;
            };
            let instr = self.trace[def_at].instr;
            let step = match instr.mnemonic() {
                Mnemonic::Mov
                    if instr.op_count() == 2
                        && instr.op0_kind() == OpKind::Register
                        && instr.op1_kind() == OpKind::Register =>
                {
                    let (dst, src) = (instr.op0_register(), instr.op1_register());
                    if dst.is_gpr64() && src.is_gpr64() {
                        Some((src.full_register(), cur_width, cur_delta, sign_ext_32, zero_ext))
                    } else if dst.is_gpr32() && src.is_gpr32() {
                        if cur_width > 32 {
                            (cur_delta == 0).then(|| (src.full_register(), 32, 0, false, true))
                        } else {
                            Some((src.full_register(), cur_width, cur_delta, sign_ext_32, zero_ext))
                        }
                    } else {
                        None
                    }
                }
                Mnemonic::Movsxd
                    if instr.op_count() == 2
                        && instr.op0_kind() == OpKind::Register
                        && instr.op1_kind() == OpKind::Register
                        && instr.op0_register().is_gpr64()
                        && instr.op1_register().is_gpr32() =>
                {
                    let src = instr.op1_register().full_register();
                    if cur_width > 32 {
                        (cur_delta == 0).then_some((src, 32, 0, true, false))
                    } else {
                        Some((src, cur_width, cur_delta, sign_ext_32, zero_ext))
                    }
                }
                Mnemonic::Cdqe if cur_reg == Register::RAX => {
                    if cur_width > 32 {
                        (cur_delta == 0).then_some((Register::RAX, 32, 0, true, false))
                    } else {
                        Some((Register::RAX, cur_width, cur_delta, sign_ext_32, zero_ext))
                    }
                }
                Mnemonic::Movzx
                    if instr.op_count() == 2
                        && instr.op0_kind() == OpKind::Register
                        && instr.op1_kind() == OpKind::Register
                        && (instr.op0_register().is_gpr32() || instr.op0_register().is_gpr64())
                        && !is_high_byte(instr.op1_register()) =>
                {
                    let src = instr.op1_register();
                    let src_bits = src.size() as u32 * 8;
                    if cur_delta == 0 && src_bits > 0 {
                        let next_w = cur_width.min(src_bits);
                        let zext = zero_ext || cur_width > src_bits;
                        Some((src.full_register(), next_w, 0, false, zext))
                    } else {
                        None
                    }
                }
                Mnemonic::Lea
                    if instr.op_count() == 2
                        && instr.op0_kind() == OpKind::Register
                        && instr.op1_kind() == OpKind::Memory
                        && !instr.is_ip_rel_memory_operand()
                        && (instr.op0_register().is_gpr32() || instr.op0_register().is_gpr64())
                        && instr.memory_base().is_gpr64()
                        && instr.memory_index() == Register::None =>
                {
                    let dst = instr.op0_register();
                    let base = instr.memory_base().full_register();
                    let raw_disp = instr.memory_displacement64();
                    if dst.is_gpr32() {
                        if cur_width > 32 {
                            if cur_delta == 0 {
                                let d = i128::from(sign_extend(raw_disp, 32));
                                Some((base, 32, d, false, true))
                            } else {
                                None
                            }
                        } else {
                            let d = i128::from(sign_extend(raw_disp, cur_width));
                            cur_delta
                                .checked_add(d)
                                .map(|nd| (base, cur_width, nd, sign_ext_32, zero_ext))
                        }
                    } else {
                        let d = i128::from(sign_extend(raw_disp, cur_width));
                        cur_delta
                            .checked_add(d)
                            .map(|nd| (base, cur_width, nd, sign_ext_32, zero_ext))
                    }
                }
                Mnemonic::Add | Mnemonic::Sub
                    if instr.op_count() == 2
                        && instr.op0_kind() == OpKind::Register
                        && instr.try_immediate(1).is_ok()
                        && (instr.op0_register().is_gpr32() || instr.op0_register().is_gpr64()) =>
                {
                    let dst = instr.op0_register();
                    let imm = instr.try_immediate(1).ok();
                    imm.and_then(|imm| {
                        let eff = if dst.is_gpr32() {
                            cur_width.min(32)
                        } else {
                            cur_width
                        };
                        let signed_imm = i128::from(sign_extend(imm, eff));
                        let step_d = if instr.mnemonic() == Mnemonic::Sub {
                            -signed_imm
                        } else {
                            signed_imm
                        };
                        if dst.is_gpr32() && cur_width > 32 {
                            (cur_delta == 0).then_some((dst.full_register(), 32, step_d, false, true))
                        } else {
                            cur_delta.checked_add(step_d).map(|nd| {
                                (dst.full_register(), cur_width, nd, sign_ext_32, zero_ext)
                            })
                        }
                    })
                }
                Mnemonic::Inc | Mnemonic::Dec
                    if instr.op_count() == 1
                        && instr.op0_kind() == OpKind::Register
                        && (instr.op0_register().is_gpr32() || instr.op0_register().is_gpr64()) =>
                {
                    let dst = instr.op0_register();
                    let step_d: i128 = if instr.mnemonic() == Mnemonic::Dec { -1 } else { 1 };
                    if dst.is_gpr32() && cur_width > 32 {
                        (cur_delta == 0).then_some((dst.full_register(), 32, step_d, false, true))
                    } else {
                        cur_delta.checked_add(step_d).map(|nd| {
                            (dst.full_register(), cur_width, nd, sign_ext_32, zero_ext)
                        })
                    }
                }
                _ => None,
            };

            let Some((next_reg, next_width, next_delta, next_sext, next_zext)) = step else {
                break;
            };
            cur_reg = next_reg;
            cur_width = next_width;
            cur_pos = def_at;
            cur_delta = next_delta;
            sign_ext_32 = next_sext;
            zero_ext = next_zext;
            cur_def = self.def(cur_reg, cur_pos);
            chain.push(AliasNode {
                reg: cur_reg,
                def: cur_def,
                at: cur_pos,
                eff_bits: cur_width,
                delta: cur_delta,
                sign_ext_32,
                zero_ext,
            });
        }
        chain
    }

    /// Translate a guard fact on `V_guard = ext_g((V_anc + g.delta) mod 2^g.eff_bits)` back to
    /// `(V_anc + g.delta) mod 2^g.eff_bits`.
    fn unwrap_guard_ext(raw_fact: GuardFact, g: AliasNode) -> Option<GuardFact> {
        if g.sign_ext_32 {
            // `V_guard = sign_ext_32(x32)` (64-bit compare on a sign-extended 32-bit value).
            return match raw_fact {
                GuardFact::UnsignedUpper(u) if u < 0x8000_0000 => Some(GuardFact::UnsignedUpper(u)),
                GuardFact::Equal(v) if v < 0x8000_0000 => Some(GuardFact::Equal(v)),
                GuardFact::NotEqual(v) if v < 0x8000_0000 => Some(GuardFact::NotEqual(v)),
                GuardFact::SignedUpper(su) => Some(GuardFact::SignedUpper(
                    su.clamp(i64::from(i32::MIN), i64::from(i32::MAX)),
                )),
                GuardFact::SignedLower(sl) => Some(GuardFact::SignedLower(
                    sl.clamp(i64::from(i32::MIN), i64::from(i32::MAX)),
                )),
                _ => None,
            };
        }
        if g.zero_ext {
            // `V_guard = zero_ext(x_narrow)` where `x_narrow` is `g.eff_bits` wide.
            let m = mask(g.eff_bits);
            return match raw_fact {
                GuardFact::UnsignedUpper(u) => Some(GuardFact::UnsignedUpper(u.min(m))),
                GuardFact::UnsignedLower(l) => (l <= m).then_some(GuardFact::UnsignedLower(l)),
                GuardFact::Equal(v) => (v <= m).then_some(GuardFact::Equal(v)),
                GuardFact::NotEqual(v) => (v <= m).then_some(GuardFact::NotEqual(v)),
                GuardFact::SignedUpper(su) => {
                    (su >= 0).then(|| GuardFact::UnsignedUpper((su as u64).min(m)))
                }
                GuardFact::SignedLower(sl) => {
                    (sl > 0 && (sl as u64) <= m).then_some(GuardFact::UnsignedLower(sl as u64))
                }
            };
        }
        Some(raw_fact)
    }

    /// Translate a fact on `V_anc[0..q.eff_bits]` forward through `q`'s sign/zero extension to
    /// the queried `(reg, width)`.
    fn wrap_query_ext(fact: GuardFact, q: AliasNode, query_width: u32) -> Option<GuardFact> {
        if q.sign_ext_32 {
            return match fact {
                GuardFact::UnsignedUpper(u) if u < 0x8000_0000 => Some(GuardFact::UnsignedUpper(u)),
                GuardFact::UnsignedLower(l) if l < 0x8000_0000 => Some(GuardFact::UnsignedLower(l)),
                GuardFact::Equal(v) if v < 0x8000_0000 => Some(GuardFact::Equal(v)),
                GuardFact::NotEqual(v) if v < 0x8000_0000 => Some(GuardFact::NotEqual(v)),
                GuardFact::SignedUpper(su) => Some(GuardFact::SignedUpper(su)),
                GuardFact::SignedLower(sl) => Some(GuardFact::SignedLower(sl)),
                _ => None,
            };
        }
        if q.zero_ext && q.eff_bits < query_width {
            // Zero extension of a byte/word (`q.eff_bits < 32`) turns negative signed values into
            // large positive integers, so signed facts do not transfer.
            if q.eff_bits < 32 {
                return match fact {
                    fact @ (GuardFact::UnsignedUpper(_)
                    | GuardFact::UnsignedLower(_)
                    | GuardFact::Equal(_)
                    | GuardFact::NotEqual(_)) => Some(fact),
                    _ => None,
                };
            }
            // Zero extension of a 32-bit value to 64 bits preserves unsigned facts and non-negative
            // signed facts, but negative 32-bit values become `0x8000_0000..=0xffff_ffff`.
            return match fact {
                GuardFact::SignedLower(sl) if sl < 0 => None,
                GuardFact::SignedUpper(su) if su < 0 => None,
                other => Some(other),
            };
        }
        Some(fact)
    }

    /// Adapt `raw` (proven at `branch_at`) to `(reg, width)`, tracing BOTH the queried index
    /// register and the guarded register backwards through SSA copy, extension, and constant-offset
    /// chains with exact per-hop live-span clobber verification.
    pub(super) fn adapt_guard_ex(
        &mut self,
        reg: Register,
        width: u32,
        branch_at: usize,
        raw: RawGuard,
    ) -> Option<AdaptedGuard> {
        let query_chain = self.trace_alias_chain(reg, width, branch_at);
        let guard_chain = self.trace_alias_chain(raw.reg, raw.bits, raw.at);

        let mut best_shifted: Option<(usize, AdaptedGuard)> = None;
        let mut best_direct: Option<(usize, GuardFact)> = None;

        for (qi, &q) in query_chain.iter().enumerate() {
            for (gi, &g) in guard_chain.iter().enumerate() {
                if q.reg != g.reg || q.def != g.def {
                    continue;
                }
                let cost = qi + gi;
                let Some(anc_fact) = Self::unwrap_guard_ext(raw.fact, g) else {
                    continue;
                };
                let Some(net_delta) = q.delta.checked_sub(g.delta) else {
                    continue;
                };

                if net_delta == 0 {
                    // Direct alias match (same value modulo bit width / extension).
                    let direct_fact = if g.eff_bits < 32
                        && g.eff_bits < q.eff_bits
                        && self.is_zero_above(q.reg, q.at, g.eff_bits)
                    {
                        match anc_fact {
                            fact @ (GuardFact::UnsignedUpper(_)
                            | GuardFact::UnsignedLower(_)
                            | GuardFact::Equal(_)
                            | GuardFact::NotEqual(_)) => Self::wrap_query_ext(fact, q, width),
                            _ => None,
                        }
                    } else {
                        let width_ok = g.eff_bits >= q.eff_bits
                            || (g.eff_bits == 32
                                && q.eff_bits == 64
                                && self.is_zero_extended_32(q.reg, q.at, 0));
                        if width_ok {
                            Self::wrap_query_ext(anc_fact, q, width)
                        } else {
                            None
                        }
                    };
                    if let Some(fact) = direct_fact
                        && best_direct.as_ref().is_none_or(|(c, _)| cost < *c)
                    {
                        best_direct = Some((cost, fact));
                    }
                } else {
                    // Shifted match: `V_query[0..eff] = (V_guard[0..eff] + net_delta) mod 2^eff`.
                    // Sound when `g.eff_bits == q.eff_bits`, or `g.eff_bits > q.eff_bits` with
                    // `g.delta == 0` (the resolved guard interval is checked to fit `q.eff_bits`
                    // without truncation before shifting), or `g.eff_bits == 32 && q.eff_bits == 64`
                    // when `q.reg` is zero-extended 32-bit and `q.delta == 0`.
                    let shift_width_ok = g.eff_bits == q.eff_bits
                        || (g.eff_bits > q.eff_bits && g.delta == 0)
                        || (g.eff_bits == 32
                            && q.eff_bits == 64
                            && q.delta == 0
                            && self.is_zero_extended_32(q.reg, q.at, 0));
                    if !shift_width_ok {
                        continue;
                    }
                    let eff_bits = q.eff_bits.min(g.eff_bits);
                    let key = ShiftedGuardKey {
                        anc_reg: q.reg,
                        anc_def: q.def,
                        anc_at: q.at.min(g.at),
                        guard_delta: g.delta,
                        guard_bits: g.eff_bits,
                        eff_bits,
                        net_delta,
                        sign_ext_32: q.sign_ext_32,
                        zero_ext: q.zero_ext,
                    };
                    if best_shifted.as_ref().is_none_or(|(c, _)| cost < *c) {
                        best_shifted = Some((
                            cost,
                            AdaptedGuard::Shifted {
                                key,
                                fact: anc_fact,
                            },
                        ));
                    }
                }
            }
        }

        if let Some((_, fact)) = best_direct {
            Some(AdaptedGuard::Direct(fact))
        } else {
            best_shifted.map(|(_, adapted)| adapted)
        }
    }
}
