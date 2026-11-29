//! Backward data-flow slicer for indirect jump targets, table bases, and scaled loads.

use iced_x86::{
    FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess, OpKind, Register,
};

use crate::code_image::CodeImage;

use super::types::{
    EntryEncoding, Load, Step, Value, checked_disp_add, checked_rip_target, is_high_byte,
    is_win64_nonvolatile, mask, read, sign_extend,
};
use super::{MAX_ALIAS_DEPTH, MAX_SLICE_DEPTH, MAX_SLICE_STEPS};

pub(super) struct Slicer<'t, 'b, 'i, 'a> {
    pub(super) image: &'i CodeImage<'a>,
    pub(super) trace: &'t [Step<'b>],
    pub(super) info: InstructionInfoFactory,
    /// Set when a bound came only from the width of a zero-extended byte/word or of what a
    /// logical right shift leaves (no guard or definition narrowed it): the full range
    /// `[0, 0xff]` or `[0, 0xffff]`.
    pub(super) width_only: bool,
    /// Remaining recursive slice steps before aborting to bound worst-case work.
    pub(super) steps_remaining: usize,
}

impl<'t, 'b, 'i, 'a> Slicer<'t, 'b, 'i, 'a> {
    pub(super) fn new(image: &'i CodeImage<'a>, trace: &'t [Step<'b>]) -> Self {
        Self {
            image,
            trace,
            info: InstructionInfoFactory::new(),
            width_only: false,
            steps_remaining: MAX_SLICE_STEPS,
        }
    }

    pub(super) fn consume_step(&mut self) -> bool {
        if let Some(next) = self.steps_remaining.checked_sub(1) {
            self.steps_remaining = next;
            true
        } else {
            false
        }
    }
}

impl Slicer<'_, '_, '_, '_> {
    /// Whether `instr` may write any part of the full register `reg`. Calls clobber volatile
    /// Win64 registers and preserve non-volatile callee-saved registers.
    pub(super) fn writes(&mut self, instr: &Instruction, reg: Register) -> bool {
        let reg = reg.full_register();
        if matches!(
            instr.flow_control(),
            FlowControl::Call | FlowControl::IndirectCall
        ) {
            return !is_win64_nonvolatile(reg);
        }
        self.info.info(instr).used_registers().iter().any(|used| {
            used.register().full_register() == reg
                && matches!(
                    used.access(),
                    OpAccess::Write
                        | OpAccess::CondWrite
                        | OpAccess::ReadWrite
                        | OpAccess::ReadCondWrite
                )
        })
    }

    /// Position of the last write to `reg` before `before`.
    pub(super) fn def(&mut self, reg: Register, before: usize) -> Option<usize> {
        let reg = reg.full_register();
        let trace = self.trace;
        (0..before)
            .rev()
            .find(|&i| self.writes(trace[i].instr, reg))
    }

    /// Whether bits 32..63 of the full 64-bit register `reg` are guaranteed zero just before
    /// `before` (e.g., produced by a 32-bit GPR write, `movzx`, or `and r64, imm32_u`).
    pub(super) fn is_zero_extended_32(&mut self, reg: Register, before: usize, depth: u32) -> bool {
        if depth > MAX_ALIAS_DEPTH || !self.consume_step() {
            return false;
        }
        let reg = reg.full_register();
        let Some(at) = self.def(reg, before) else {
            return false;
        };
        let instr = self.trace[at].instr;
        if matches!(
            instr.flow_control(),
            FlowControl::Call | FlowControl::IndirectCall
        ) {
            return false;
        }
        if instr.mnemonic() == Mnemonic::Movzx
            && instr.op_count() == 2
            && instr.op0_kind() == OpKind::Register
            && (instr.op0_register().is_gpr32() || instr.op0_register().is_gpr64())
        {
            return true;
        }
        if instr.mnemonic() == Mnemonic::And
            && instr.op_count() == 2
            && instr.op0_kind() == OpKind::Register
            && instr.op0_register().is_gpr64()
            && let Ok(imm) = instr.try_immediate(1)
            && imm <= u64::from(u32::MAX)
        {
            return true;
        }
        if instr.mnemonic() == Mnemonic::Mov
            && instr.op_count() == 2
            && instr.op0_kind() == OpKind::Register
            && instr.op1_kind() == OpKind::Register
            && instr.op0_register().is_gpr64()
            && instr.op1_register().is_gpr64()
        {
            return self.is_zero_extended_32(instr.op1_register(), at, depth + 1);
        }
        // In x86-64, every unconditional write to a 32-bit GPR zeroes bits 32..63.
        // Note: `iced_x86::InstructionInfo::used_registers()` widens 32-bit GPR writes to the
        // 64-bit register in 64-bit mode, so inspect operand 0 directly alongside `op0_access()`.
        let info = self.info.info(instr);
        instr.op_count() >= 1
            && instr.op0_kind() == OpKind::Register
            && instr.op0_register().is_gpr32()
            && instr.op0_register().full_register() == reg
            && matches!(info.op0_access(), OpAccess::Write | OpAccess::ReadWrite)
    }

    /// Whether every bit of the full register `reg` from bit `bits` up is zero just before
    /// `before`: its last write is a `movzx` from at most `bits` bits, an `and` with a mask
    /// below `1 << bits`, or a `shr` by an immediate of a value zero above `bits + shift`, into a
    /// 32- or 64-bit register.
    pub(super) fn is_zero_above(&mut self, reg: Register, before: usize, bits: u32) -> bool {
        self.is_zero_above_at(reg, before, bits, 0)
    }

    fn is_zero_above_at(&mut self, reg: Register, before: usize, bits: u32, depth: u32) -> bool {
        if bits == 0 || bits > 64 || depth > MAX_ALIAS_DEPTH || !self.consume_step() {
            return false;
        }
        let Some(at) = self.def(reg, before) else {
            return false;
        };
        let instr = self.trace[at].instr;
        if instr.op_count() != 2
            || instr.op0_kind() != OpKind::Register
            || !(instr.op0_register().is_gpr32() || instr.op0_register().is_gpr64())
        {
            return false;
        }
        match instr.mnemonic() {
            Mnemonic::Movzx => {
                let src_bits = match instr.op1_kind() {
                    OpKind::Register if !is_high_byte(instr.op1_register()) => {
                        instr.op1_register().size() as u32 * 8
                    }
                    OpKind::Memory => instr.memory_size().size() as u32 * 8,
                    _ => return false,
                };
                src_bits > 0 && src_bits <= bits
            }
            Mnemonic::And => instr
                .try_immediate(1)
                .is_ok_and(|imm| imm & mask(instr.op0_register().size() as u32 * 8) <= mask(bits)),
            // `movzx ecx, cx; shr ecx, 4; cmp cx, 4; ja default`: a logical right shift by an
            // immediate leaves the top `shift` bits of the (zero-extended) destination zero, and
            // moves the source's zero bits down by `shift`.
            Mnemonic::Shr if instr.op1_kind() == OpKind::Immediate8 => {
                let dst_bits = instr.op0_register().size() as u32 * 8;
                let shift = (instr.immediate8() as u32) & (dst_bits - 1);
                if dst_bits.saturating_sub(shift) <= bits {
                    return true;
                }
                shift > 0 && self.is_zero_above_at(reg, at, bits + shift, depth + 1)
            }
            _ => false,
        }
    }

    /// Symbolic value of the full register `reg` just before position `before`.
    pub(super) fn value(&mut self, reg: Register, before: usize, depth: u32) -> Option<Value> {
        if depth > MAX_SLICE_DEPTH || !self.consume_step() {
            return None;
        }
        let reg = reg.full_register();
        let at = self.def(reg, before)?;
        let instr = self.trace[at].instr;
        if instr.mnemonic() == Mnemonic::Cdqe {
            return match self.value(Register::RAX, at, depth + 1)? {
                Value::Entry { load, element, .. } => Some(Value::Entry {
                    load,
                    signed: true,
                    element,
                }),
                _ => None,
            };
        }
        if instr.op_count() != 2 || instr.op0_kind() != OpKind::Register {
            return None;
        }
        let dst = instr.op0_register();
        match (instr.mnemonic(), instr.op1_kind()) {
            (Mnemonic::Lea, OpKind::Memory)
                if dst.is_gpr64() && instr.is_ip_rel_memory_operand() =>
            {
                let va = checked_rip_target(instr)?;
                self.image.contains(va).then_some(Value::Const(va))
            }
            (Mnemonic::Lea, OpKind::Memory)
                if dst.is_gpr64() && !instr.is_ip_rel_memory_operand() =>
            {
                self.lea_value(at, depth)
            }
            (Mnemonic::Mov, OpKind::Immediate64 | OpKind::Immediate32to64) if dst.is_gpr64() => {
                let va = instr.try_immediate(1).ok()?;
                self.image.contains(va).then_some(Value::Const(va))
            }
            (Mnemonic::Mov, OpKind::Register)
                if dst.is_gpr64() && instr.op1_register().is_gpr64() =>
            {
                self.value(instr.op1_register(), at, depth + 1)
            }
            (Mnemonic::Mov, OpKind::Register)
                if dst.is_gpr32() && instr.op1_register().is_gpr32() =>
            {
                match self.value(instr.op1_register(), at, depth + 1)? {
                    Value::Entry { load, element, .. } => Some(Value::Entry {
                        load,
                        signed: false,
                        element,
                    }),
                    _ => None,
                }
            }
            (Mnemonic::Movsxd, OpKind::Register)
                if dst.is_gpr64() && instr.op1_register().is_gpr32() =>
            {
                match self.value(instr.op1_register(), at, depth + 1)? {
                    Value::Entry { load, element, .. } => Some(Value::Entry {
                        load,
                        signed: true,
                        element,
                    }),
                    _ => None,
                }
            }
            (Mnemonic::Movzx, OpKind::Memory)
                if (dst.is_gpr32() || dst.is_gpr64()) && instr.memory_size().size() == 2 =>
            {
                let load = self.table_load(at, 1, 2, depth)?;
                Some(Value::Entry {
                    load,
                    signed: false,
                    element: 2,
                })
            }
            (Mnemonic::Movsx, OpKind::Memory)
                if (dst.is_gpr32() || dst.is_gpr64()) && instr.memory_size().size() == 2 =>
            {
                let load = self.table_load(at, 1, 2, depth)?;
                Some(Value::Entry {
                    load,
                    signed: true,
                    element: 2,
                })
            }
            (Mnemonic::Mov, OpKind::Memory) if dst.is_gpr32() => {
                let load = self.table_load(at, 1, 4, depth)?;
                Some(Value::Entry {
                    load,
                    signed: false,
                    element: 4,
                })
            }
            (Mnemonic::Movsxd, OpKind::Memory) if dst.is_gpr64() => {
                let load = self.table_load(at, 1, 4, depth)?;
                Some(Value::Entry {
                    load,
                    signed: true,
                    element: 4,
                })
            }
            (Mnemonic::Mov, OpKind::Memory) if dst.is_gpr64() => {
                if instr.is_ip_rel_memory_operand() {
                    let slot = checked_rip_target(instr)?;
                    if self.image.data_relocs.contains(&slot)
                        && let Some(bytes) = read(self.image, slot, 8)
                    {
                        let va = u64::from_le_bytes(bytes.try_into().ok()?);
                        if self.image.contains(va) {
                            return Some(Value::Const(va));
                        }
                    }
                    return None;
                }
                if let Some(load) = self.table_load(at, 1, 8, depth) {
                    return Some(Value::Target {
                        load,
                        encoding: EntryEncoding::Absolute64,
                    });
                }
                self.spilled_value(at, depth)
            }
            (Mnemonic::Add, OpKind::Register)
                if dst.is_gpr64() && instr.op1_register().is_gpr64() =>
            {
                self.add_reg_value(dst, instr.op1_register(), at, 0, depth)
            }
            (Mnemonic::Add | Mnemonic::Sub, _)
                if dst.is_gpr64() && instr.try_immediate(1).is_ok() =>
            {
                let imm = instr.try_immediate(1).ok()? as i64;
                let delta = if instr.mnemonic() == Mnemonic::Sub {
                    imm.checked_neg()?
                } else {
                    imm
                };
                let val = self.value(dst, at, depth + 1)?;
                Self::offset_value(val, delta)
            }
            _ => None,
        }
    }

    /// Recover a 64-bit symbolic value reloaded from a non-indexed stack/frame slot
    /// (`mov rBase, [rsp+0x20]` paired with an earlier `mov [rsp+0x20], rSrc` with no intervening
    /// base modification or aliasing memory write).
    fn spilled_value(&mut self, at: usize, depth: u32) -> Option<Value> {
        if depth >= MAX_SLICE_DEPTH || !self.consume_step() {
            return None;
        }
        let load = self.trace.get(at)?.instr;
        if load.op_count() != 2
            || load.op1_kind() != OpKind::Memory
            || load.is_ip_rel_memory_operand()
            || load.memory_index() != Register::None
            || matches!(load.memory_segment(), Register::FS | Register::GS)
            || load.memory_size().size() != 8
        {
            return None;
        }
        let base = load.memory_base();
        if !base.is_gpr64() {
            return None;
        }
        for i in (0..at).rev() {
            let instr = self.trace[i].instr;
            if instr.mnemonic() == Mnemonic::Mov
                && instr.op_count() == 2
                && instr.op1_kind() == OpKind::Register
                && instr.op1_register().is_gpr64()
                && Self::same_slot(instr, 0, load, 1)
            {
                return self.value(instr.op1_register(), i, depth + 1);
            }
            if self.writes(instr, base) || self.may_alias_slot(instr, load, 1) {
                break;
            }
        }
        None
    }

    fn offset_value(val: Value, delta: i64) -> Option<Value> {
        match val {
            Value::Const(va) => va.checked_add_signed(delta).map(Value::Const),
            Value::TablePtr {
                table,
                index,
                index_at,
                index_width,
                scale,
            } => Some(Value::TablePtr {
                table: table.checked_add_signed(delta)?,
                index,
                index_at,
                index_width,
                scale,
            }),
            Value::Target {
                load,
                encoding: EntryEncoding::Unsigned16 { base },
            } => Some(Value::Target {
                load,
                encoding: EntryEncoding::Unsigned16 {
                    base: base.checked_add_signed(delta)?,
                },
            }),
            Value::Target {
                load,
                encoding: EntryEncoding::Signed16 { base },
            } => Some(Value::Target {
                load,
                encoding: EntryEncoding::Signed16 {
                    base: base.checked_add_signed(delta)?,
                },
            }),
            Value::Target {
                load,
                encoding: EntryEncoding::Unsigned32 { base },
            } => Some(Value::Target {
                load,
                encoding: EntryEncoding::Unsigned32 {
                    base: base.checked_add_signed(delta)?,
                },
            }),
            Value::Target {
                load,
                encoding: EntryEncoding::Signed32 { base },
            } => Some(Value::Target {
                load,
                encoding: EntryEncoding::Signed32 {
                    base: base.checked_add_signed(delta)?,
                },
            }),
            _ => None,
        }
    }

    /// Combine two registers added together (`add a, b` or `lea dst, [a + b + disp]`).
    fn add_reg_value(
        &mut self,
        a: Register,
        b: Register,
        at: usize,
        disp: u64,
        depth: u32,
    ) -> Option<Value> {
        let lhs = self.value(a, at, depth + 1);
        let rhs = self.value(b, at, depth + 1);
        match (lhs, rhs) {
            (
                Some(Value::Const(base)),
                Some(Value::Entry {
                    load,
                    signed,
                    element,
                }),
            )
            | (
                Some(Value::Entry {
                    load,
                    signed,
                    element,
                }),
                Some(Value::Const(base)),
            ) => {
                let adj_base = checked_disp_add(base, disp)?;
                let encoding = match (element, signed) {
                    (2, false) => EntryEncoding::Unsigned16 { base: adj_base },
                    (2, true) => EntryEncoding::Signed16 { base: adj_base },
                    (4, false) => EntryEncoding::Unsigned32 { base: adj_base },
                    (4, true) => EntryEncoding::Signed32 { base: adj_base },
                    _ => return None,
                };
                Some(Value::Target { load, encoding })
            }
            (Some(Value::Const(base)), _) => self.ptr_from_base_and_idx(base, b, at, disp, depth),
            (_, Some(Value::Const(base))) => self.ptr_from_base_and_idx(base, a, at, disp, depth),
            _ => None,
        }
    }

    fn ptr_from_base_and_idx(
        &mut self,
        base: u64,
        idx: Register,
        at: usize,
        disp: u64,
        depth: u32,
    ) -> Option<Value> {
        let table = checked_disp_add(base, disp)?;
        if let Some((orig_idx, orig_at, orig_width, scale, byte_disp)) =
            self.scaled_index(idx, at, depth + 1)
        {
            Some(Value::TablePtr {
                table: table.checked_add_signed(byte_disp)?,
                index: orig_idx,
                index_at: orig_at,
                index_width: orig_width,
                scale,
            })
        } else {
            Some(Value::TablePtr {
                table,
                index: idx.full_register(),
                index_at: at,
                index_width: 64,
                scale: 1,
            })
        }
    }

    /// Evaluate a non-RIP `lea dst64, [base + index*scale + disp]` at `at`.
    fn lea_value(&mut self, at: usize, depth: u32) -> Option<Value> {
        let instr = self.trace[at].instr;
        let segment = instr.memory_segment();
        if segment == Register::FS || segment == Register::GS {
            return None;
        }
        let base = instr.memory_base();
        let index = instr.memory_index();
        let scale = instr.memory_index_scale();
        let disp = instr.memory_displacement64();

        if base.is_gpr64() && index == Register::None {
            let v = self.value(base, at, depth + 1)?;
            return Self::offset_value(v, disp as i64);
        }
        if base.is_gpr64() && index.is_gpr64() && scale == 1 {
            return self.add_reg_value(base, index, at, disp, depth);
        }
        if base.is_gpr64()
            && index.is_gpr64()
            && scale > 1
            && let Some(Value::Const(base_va)) = self.value(base, at, depth + 1)
        {
            return Some(Value::TablePtr {
                table: checked_disp_add(base_va, disp)?,
                index: index.full_register(),
                index_at: at,
                index_width: 64,
                scale,
            });
        }
        if base == Register::None && index.is_gpr64() && scale > 1 && self.image.contains(disp) {
            return Some(Value::TablePtr {
                table: disp,
                index: index.full_register(),
                index_at: at,
                index_width: 64,
                scale,
            });
        }
        None
    }

    /// If `reg` before `before` holds `orig_idx * scale + byte_disp` (with `scale` in `{2, 4, 8}`),
    /// return `(orig_idx, orig_at, orig_width, scale, byte_disp)`.
    fn scaled_index(
        &mut self,
        reg: Register,
        before: usize,
        depth: u32,
    ) -> Option<(Register, usize, u32, u32, i64)> {
        if depth > MAX_SLICE_DEPTH || !self.consume_step() {
            return None;
        }
        let reg = reg.full_register();
        let at = self.def(reg, before)?;
        let instr = self.trace[at].instr;
        if instr.mnemonic() == Mnemonic::Cdqe {
            let (orig, orig_at, orig_w, s, d) = self.scaled_index(Register::RAX, at, depth + 1)?;
            return Some((orig, orig_at, orig_w.min(32), s, d));
        }
        if instr.op0_kind() != OpKind::Register {
            return None;
        }
        let dst = instr.op0_register();
        if !(dst.is_gpr32() || dst.is_gpr64()) {
            return None;
        }
        let width = if dst.is_gpr32() { 32 } else { 64 };
        // 3-operand immediate multiply: `imul dst, src, 2|4|8`.
        if instr.mnemonic() == Mnemonic::Imul
            && instr.op_count() == 3
            && instr.op1_kind() == OpKind::Register
            && ((dst.is_gpr64() && instr.op1_register().is_gpr64())
                || (dst.is_gpr32() && instr.op1_register().is_gpr32()))
            && let Ok(imm) = instr.try_immediate(2)
            && let Some(factor) = match imm {
                2 => Some(2u32),
                4 => Some(4u32),
                8 => Some(8u32),
                _ => None,
            }
        {
            let src = instr.op1_register();
            if factor <= 4
                && let Some((orig, orig_at, orig_w, s, d)) = self.scaled_index(src, at, depth + 1)
                && s.checked_mul(factor).is_some_and(|total| total <= 8)
                && let Some(nd) = d.checked_mul(i64::from(factor))
            {
                return Some((orig, orig_at, orig_w.min(width), s * factor, nd));
            }
            return Some((src.full_register(), at, width, factor, 0));
        }
        if instr.op_count() != 2 {
            return None;
        }
        match (instr.mnemonic(), instr.op1_kind()) {
            (Mnemonic::Mov, OpKind::Register)
                if dst.is_gpr64() && instr.op1_register().is_gpr64() =>
            {
                self.scaled_index(instr.op1_register(), at, depth + 1)
            }
            (Mnemonic::Mov, OpKind::Register)
                if dst.is_gpr32() && instr.op1_register().is_gpr32() =>
            {
                let (orig, orig_at, orig_w, s, d) =
                    self.scaled_index(instr.op1_register(), at, depth + 1)?;
                Some((orig, orig_at, orig_w.min(32), s, d))
            }
            (Mnemonic::Movsxd, OpKind::Register)
                if dst.is_gpr64() && instr.op1_register().is_gpr32() =>
            {
                let (orig, orig_at, orig_w, s, d) =
                    self.scaled_index(instr.op1_register(), at, depth + 1)?;
                Some((orig, orig_at, orig_w.min(32), s, d))
            }
            (Mnemonic::Shl, _) if instr.try_immediate(1).is_ok() => {
                let shift = instr.try_immediate(1).ok()?;
                if matches!(shift, 1..=3) {
                    let factor = 1u32 << shift;
                    if factor <= 4
                        && let Some((orig, orig_at, orig_w, s, d)) =
                            self.scaled_index(dst, at, depth + 1)
                        && s.checked_mul(factor).is_some_and(|total| total <= 8)
                        && let Some(nd) = d.checked_mul(i64::from(factor))
                    {
                        Some((orig, orig_at, orig_w.min(width), s * factor, nd))
                    } else {
                        Some((dst.full_register(), at, width, factor, 0))
                    }
                } else {
                    None
                }
            }
            (Mnemonic::Imul, _) if instr.try_immediate(1).is_ok() => {
                let factor = match instr.try_immediate(1).ok()? {
                    2 => 2u32,
                    4 => 4u32,
                    8 => 8u32,
                    _ => return None,
                };
                if factor <= 4
                    && let Some((orig, orig_at, orig_w, s, d)) =
                        self.scaled_index(dst, at, depth + 1)
                    && s.checked_mul(factor).is_some_and(|total| total <= 8)
                    && let Some(nd) = d.checked_mul(i64::from(factor))
                {
                    Some((orig, orig_at, orig_w.min(width), s * factor, nd))
                } else {
                    Some((dst.full_register(), at, width, factor, 0))
                }
            }
            (Mnemonic::Add, OpKind::Register) if dst == instr.op1_register() => {
                if let Some((orig, orig_at, orig_w, s, d)) = self.scaled_index(dst, at, depth + 1)
                    && s <= 4
                    && let Some(nd) = d.checked_mul(2)
                {
                    Some((orig, orig_at, orig_w.min(width), s * 2, nd))
                } else {
                    Some((dst.full_register(), at, width, 2, 0))
                }
            }
            (Mnemonic::Lea, OpKind::Memory)
                if !instr.is_ip_rel_memory_operand()
                    && !matches!(instr.memory_segment(), Register::FS | Register::GS)
                    && instr.memory_base().is_gpr64()
                    && instr.memory_index() == instr.memory_base()
                    && instr.memory_index_scale() == 1 =>
            {
                let base = instr.memory_base();
                let disp = sign_extend(instr.memory_displacement64(), width);
                if let Some((orig, orig_at, orig_w, s, d)) = self.scaled_index(base, at, depth + 1)
                    && s <= 4
                    && let Some(nd) = d.checked_mul(2).and_then(|v| v.checked_add(disp))
                {
                    Some((orig, orig_at, orig_w.min(width), s * 2, nd))
                } else {
                    Some((base.full_register(), at, width, 2, disp))
                }
            }
            (Mnemonic::Lea, OpKind::Memory)
                if !instr.is_ip_rel_memory_operand()
                    && !matches!(instr.memory_segment(), Register::FS | Register::GS)
                    && instr.memory_base() == Register::None
                    && instr.memory_index().is_gpr64()
                    && matches!(instr.memory_index_scale(), 2 | 4 | 8) =>
            {
                let idx = instr.memory_index();
                let scale = instr.memory_index_scale();
                let disp = sign_extend(instr.memory_displacement64(), width);
                if scale <= 4
                    && let Some((orig, orig_at, orig_w, s, d)) =
                        self.scaled_index(idx, at, depth + 1)
                    && s.checked_mul(scale).is_some_and(|total| total <= 8)
                    && let Some(nd) = d
                        .checked_mul(i64::from(scale))
                        .and_then(|v| v.checked_add(disp))
                {
                    Some((orig, orig_at, orig_w.min(width), s * scale, nd))
                } else {
                    Some((idx.full_register(), at, width, scale, disp))
                }
            }
            _ => None,
        }
    }

    /// Match an `element`-byte table read in operand `mem_op` of the instruction at `at`.
    pub(super) fn table_load(&mut self, at: usize, mem_op: u32, element: u32, depth: u32) -> Option<Load> {
        if depth > MAX_SLICE_DEPTH || !self.consume_step() {
            return None;
        }
        let instr = self.trace.get(at)?.instr;
        if instr.op_kind(mem_op) != OpKind::Memory
            || instr.is_ip_rel_memory_operand()
            || instr.memory_size().size() != element as usize
        {
            return None;
        }
        let segment = instr.memory_segment();
        if segment == Register::FS || segment == Register::GS {
            return None;
        }
        let base = instr.memory_base();
        let index = instr.memory_index();
        let scale = instr.memory_index_scale();
        let disp = instr.memory_displacement64();

        // Standard `[rBase + rIdx*element + disp]` (and swapped `[rIdx + rBase + disp]` for scale 1).
        if base.is_gpr64() && index.is_gpr64() && scale == element {
            if let Some(Value::Const(base_va)) = self.value(base, at, depth + 1)
                && let Some(table) = checked_disp_add(base_va, disp)
            {
                return Some(Load {
                    at,
                    table,
                    index: index.full_register(),
                    index_at: at,
                    index_width: 64,
                });
            }
            if element == 1
                && let Some(Value::Const(base_va)) = self.value(index, at, depth + 1)
                && let Some(table) = checked_disp_add(base_va, disp)
            {
                return Some(Load {
                    at,
                    table,
                    index: base.full_register(),
                    index_at: at,
                    index_width: 64,
                });
            }
        }

        // Pre-scaled index `[rBase + rScaled*scale + disp]` where `0 < scale < element`.
        if base.is_gpr64()
            && index.is_gpr64()
            && scale > 0
            && scale < element
            && element.is_multiple_of(scale)
        {
            let need = element / scale;
            let pairs: &[(Register, Register)] = if scale == 1 {
                &[(base, index), (index, base)]
            } else {
                &[(base, index)]
            };
            for &(b, idx) in pairs {
                if let Some(Value::Const(base_va)) = self.value(b, at, depth + 1)
                    && let Some(table) = checked_disp_add(base_va, disp)
                    && let Some((orig_idx, orig_at, orig_width, s, byte_disp)) =
                        self.scaled_index(idx, at, depth + 1)
                    && s == need
                    && let Some(scaled_disp) = byte_disp.checked_mul(i64::from(scale))
                    && let Some(table) = table.checked_add_signed(scaled_disp)
                {
                    return Some(Load {
                        at,
                        table,
                        index: orig_idx,
                        index_at: orig_at,
                        index_width: orig_width,
                    });
                }
            }
        }

        // Pre-computed element pointer `[rPtr + disp]` (e.g. from `lea rPtr, [rBase + rIdx*4 + ...]`).
        if base.is_gpr64()
            && index == Register::None
            && let Some(Value::TablePtr {
                table: ptr_base,
                index: orig_idx,
                index_at,
                index_width,
                scale: ptr_scale,
            }) = self.value(base, at, depth + 1)
            && ptr_scale == element
            && let Some(table) = checked_disp_add(ptr_base, disp)
        {
            return Some(Load {
                at,
                table,
                index: orig_idx,
                index_at,
                index_width,
            });
        }

        // Base-less absolute table `[rIdx*element + table_va]` (low-address image).
        if base == Register::None
            && index.is_gpr64()
            && scale == element
            && self.image.contains(disp)
        {
            return Some(Load {
                at,
                table: disp,
                index: index.full_register(),
                index_at: at,
                index_width: 64,
            });
        }

        None
    }
}
