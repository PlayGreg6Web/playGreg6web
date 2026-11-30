//! Per-instruction dispatch (`lift_instruction`) covering core data-movement, extensions, `lea`,
//! `xchg`, x87 control/status plumbing, `setcc`/`cmovcc`, `push`/`pop`/`leave`, and delegation to
//! SIMD, extended integer, ALU, shift, multiply/divide, and call lowerings.

use iced_x86::{Code, Instruction, Mnemonic, OpKind, Register};

use super::{
    Alu, FunctionLifter, R, RBP, RSP, RegRef, Shift, imm, integer, mask, memory_access, reg_ref,
    simd, unsupported,
};

impl FunctionLifter<'_> {
    // ----- instructions --------------------------------------------------------------------------

    /// Lifts one non-terminating instruction (calls included).
    pub(super) fn lift_instruction(&mut self, ins: &Instruction) -> R<()> {
        use Mnemonic as M;
        self.carry_source = None;
        if ins.code() == Code::INVALID {
            return unsupported("invalid instruction encoding");
        }
        // Any instruction that can modify flags (or a call) invalidates the pending `FlagSource`
        // before it runs; fusable producers reinstall their own `FlagSource` after updating flags.
        // Carry-consuming non-locked instructions (`adc`/`sbb`/`adcx`/`cmc`/`rcl`/`rcr`) preserve
        // the prior `FlagSource` in `carry_source` so they can consume `CF` without touching `%cf`.
        if ins.rflags_modified() != 0 || ins.mnemonic() == M::Call {
            let prev = self.known.flag_source.take();
            if !ins.has_lock_prefix()
                && matches!(
                    ins.mnemonic(),
                    M::Adc | M::Sbb | M::Adcx | M::Cmc | M::Rcl | M::Rcr
                )
            {
                self.carry_source = prev;
            }
        }
        if simd::is_simd(ins) {
            return self.lift_simd(ins);
        }
        // String, bit, atomic and miscellaneous integer instructions (incl. every `lock` form).
        if let Some(result) = self.lift_integer(ins) {
            return result;
        }
        match ins.mnemonic() {
            M::Nop | M::Endbr64 => {}
            // x87 control/status plumbing that `setjmp`/`longjmp` and CRT startup use. No x87
            // arithmetic is modelled, so the unit stays in its reset state: control word 0x027F
            // (the Windows default, 53-bit precision), status word 0, nothing pending.
            M::Fnstcw | M::Fstcw => self.write_op(ins, 0, "639", 16)?,
            M::Fldcw => {
                // Read for the access check; the value does not change anything modelled.
                self.read_op(ins, 0, 16)?;
            }
            M::Fnstsw | M::Fstsw => self.write_op(ins, 0, "0", 16)?,
            M::Fnclex | M::Fclex | M::Fninit | M::Finit | M::Wait | M::Fnop => {}
            M::Mov => {
                let bits = self.op_bits(ins, 0)?;
                if ins.op_kind(0) == OpKind::Register && ins.op_kind(1) == OpKind::Register {
                    let r0 = ins.op_register(0);
                    let r1 = ins.op_register(1);
                    if r0 == r1 {
                        // 64/16/8-bit `mov r, r` is a pure no-op; 32-bit `mov r32, r32` is a no-op
                        // when the upper 32 bits are already known zero.
                        if bits != 32 {
                            return Ok(());
                        }
                        if let Ok(RegRef::Low(idx, 32)) = reg_ref(r0) {
                            let full = self.load_gpr(idx)?;
                            if (self.nonzero_bits(&full, 64) >> 32) == 0 {
                                return Ok(());
                            }
                        }
                    } else if bits == 32
                        && let (Ok(RegRef::Low(dst_idx, 32)), Ok(RegRef::Low(src_idx, 32))) =
                            (reg_ref(r0), reg_ref(r1))
                    {
                        let full = self.load_gpr(src_idx)?;
                        if (self.nonzero_bits(&full, 64) >> 32) == 0 {
                            return self.store_gpr(dst_idx, &full);
                        }
                    }
                }
                let v = self.read_op(ins, 1, bits)?;
                self.write_op(ins, 0, &v, bits)?;
            }
            M::Movzx | M::Movsx | M::Movsxd => {
                let dst_bits = self.op_bits(ins, 0)?;
                let src_bits = self.op_bits(ins, 1)?;
                if src_bits > dst_bits {
                    return unsupported("narrowing extension");
                }
                if ins.mnemonic() == M::Movzx
                    && ins.op_kind(0) == OpKind::Register
                    && matches!(dst_bits, 32 | 64)
                    && src_bits < 32
                {
                    let RegRef::Low(dst_idx, _) = reg_ref(ins.op_register(0))? else {
                        return unsupported("movzx destination");
                    };
                    // `movzx r32/r64, r8_low/r16`: mask the 64-bit source directly instead of
                    // `trunc -> zext -> zext`. Memory / high-byte sources extend straight to i64.
                    let wide = if ins.op_kind(1) == OpKind::Register
                        && let Ok(RegRef::Low(src_idx, sb)) = reg_ref(ins.op_register(1))
                        && sb == src_bits
                    {
                        let full = self.load_gpr(src_idx)?;
                        self.val(&format!("and i64 {full}, {}", mask(src_bits)))
                    } else {
                        let v = self.read_op(ins, 1, src_bits)?;
                        self.val(&format!("zext i{src_bits} {v} to i64"))
                    };
                    self.store_gpr(dst_idx, &wide)?;
                    return Ok(());
                }
                let v = self.read_op(ins, 1, src_bits)?;
                let v = if src_bits == dst_bits {
                    v
                } else {
                    let ext = if ins.mnemonic() == M::Movzx {
                        "zext"
                    } else {
                        "sext"
                    };
                    self.val(&format!("{ext} i{src_bits} {v} to i{dst_bits}"))
                };
                self.write_op(ins, 0, &v, dst_bits)?;
            }
            M::Lea => {
                let bits = self.op_bits(ins, 0)?;
                if ins.op_kind(1) != OpKind::Memory {
                    return unsupported("lea without memory operand");
                }
                // Identity 64-bit `lea r64, [r64 + 0]` is an architectural no-op (unlike 32-bit
                // `lea r32, [r32 + 0]`, which still zeroes the upper 32 bits of the 64-bit GPR).
                if bits == 64
                    && ins.op_kind(0) == OpKind::Register
                    && ins.memory_base() == ins.op_register(0)
                    && ins.memory_index() == Register::None
                    && ins.memory_displacement64() == 0
                {
                    return Ok(());
                }
                let addr = self.address(ins, false)?;
                if bits == 32 && ins.op_kind(0) == OpKind::Register {
                    let RegRef::Low(dst_idx, 32) = reg_ref(ins.op_register(0))? else {
                        return unsupported("lea destination");
                    };
                    let masked = if let Ok(c) = addr.parse::<i64>() {
                        imm((c as u64) & 0xFFFF_FFFF, 64)
                    } else {
                        self.val(&format!("and i64 {addr}, 4294967295"))
                    };
                    self.store_gpr(dst_idx, &masked)?;
                    return Ok(());
                }
                let v = if bits == 64 {
                    addr
                } else {
                    self.val(&format!("trunc i64 {addr} to i{bits}"))
                };
                self.write_op(ins, 0, &v, bits)?;
            }
            M::Xchg => {
                let bits = self.op_bits(ins, 0)?;
                if ins.op_kind(0) == OpKind::Register
                    && ins.op_kind(1) == OpKind::Register
                    && ins.op_register(0) == ins.op_register(1)
                {
                    if bits != 32 {
                        return Ok(());
                    }
                    if let Ok(RegRef::Low(idx, 32)) = reg_ref(ins.op_register(0)) {
                        let full = self.load_gpr(idx)?;
                        if (self.nonzero_bits(&full, 64) >> 32) == 0 {
                            return Ok(());
                        }
                    }
                    let v = self.read_op(ins, 0, 32)?;
                    return self.write_op(ins, 0, &v, 32);
                }
                let a = self.read_op(ins, 0, bits)?;
                let b = self.read_op(ins, 1, bits)?;
                self.write_op(ins, 0, &b, bits)?;
                self.write_op(ins, 1, &a, bits)?;
            }
            M::Add => self.alu(ins, Alu::Add)?,
            M::Adc => self.alu(ins, Alu::Adc)?,
            M::Sub => self.alu(ins, Alu::Sub)?,
            M::Sbb => self.alu(ins, Alu::Sbb)?,
            M::Cmp => self.alu(ins, Alu::Cmp)?,
            M::And => self.alu(ins, Alu::And)?,
            M::Or => self.alu(ins, Alu::Or)?,
            M::Xor => self.alu(ins, Alu::Xor)?,
            M::Test => self.alu(ins, Alu::Test)?,
            M::Inc | M::Dec | M::Neg | M::Not => self.unary(ins)?,
            M::Shl | M::Sal => self.shift(ins, Shift::Shl)?,
            M::Shr => self.shift(ins, Shift::Shr)?,
            M::Sar => self.shift(ins, Shift::Sar)?,
            M::Rol => self.shift(ins, Shift::Rol)?,
            M::Ror => self.shift(ins, Shift::Ror)?,
            M::Imul if ins.op_count() >= 2 => self.imul_truncating(ins)?,
            M::Imul | M::Mul => self.mul_widening(ins, ins.mnemonic() == M::Imul)?,
            M::Div | M::Idiv => self.divide(ins, ins.mnemonic() == M::Idiv)?,
            M::Cbw | M::Cwde | M::Cdqe => {
                let (src, dst, bits) = match ins.mnemonic() {
                    M::Cbw => (Register::AL, Register::AX, 16),
                    M::Cwde => (Register::AX, Register::EAX, 32),
                    _ => (Register::EAX, Register::RAX, 64),
                };
                let (v, src_bits) = self.read_reg(src)?;
                let ext = self.val(&format!("sext i{src_bits} {v} to i{bits}"));
                self.write_reg(dst, &ext, bits)?;
            }
            M::Cwd | M::Cdq | M::Cqo => {
                let (src, dst) = match ins.mnemonic() {
                    M::Cwd => (Register::AX, Register::DX),
                    M::Cdq => (Register::EAX, Register::EDX),
                    _ => (Register::RAX, Register::RDX),
                };
                let (v, bits) = self.read_reg(src)?;
                let sign = self.val(&format!("ashr i{bits} {v}, {}", bits - 1));
                self.write_reg(dst, &sign, bits)?;
                if matches!(bits, 32 | 64)
                    && let (Some(rdx64), Some(rax64)) = (
                        self.known.gprs[integer::RDX].clone(),
                        self.known.gprs[integer::RAX].clone(),
                    )
                {
                    self.known.sign_ext_rdx = Some((rdx64, rax64, bits));
                }
            }
            M::Seto
            | M::Setno
            | M::Setb
            | M::Setae
            | M::Sete
            | M::Setne
            | M::Setbe
            | M::Seta
            | M::Sets
            | M::Setns
            | M::Setp
            | M::Setnp
            | M::Setl
            | M::Setge
            | M::Setle
            | M::Setg => {
                let c = self.condition(ins.condition_code())?;
                let byte = match c.as_str() {
                    "true" => "1".to_string(),
                    "false" => "0".to_string(),
                    _ => self.val(&format!("zext i1 {c} to i8")),
                };
                self.write_op(ins, 0, &byte, 8)?;
            }
            M::Cmovo
            | M::Cmovno
            | M::Cmovb
            | M::Cmovae
            | M::Cmove
            | M::Cmovne
            | M::Cmovbe
            | M::Cmova
            | M::Cmovs
            | M::Cmovns
            | M::Cmovp
            | M::Cmovnp
            | M::Cmovl
            | M::Cmovge
            | M::Cmovle
            | M::Cmovg => {
                let bits = self.op_bits(ins, 0)?;
                if ins.op_kind(0) == OpKind::Register
                    && ins.op_kind(1) == OpKind::Register
                    && ins.op_register(0) == ins.op_register(1)
                {
                    // Same-register `cmovcc`: 64/16-bit is a pure no-op; 32-bit unconditionally
                    // zero-extends the 32-bit register into 64-bit regardless of flags.
                    if bits == 32 {
                        let RegRef::Low(dst_idx, 32) = reg_ref(ins.op_register(0))? else {
                            return unsupported("cmov destination");
                        };
                        let old64 = self.load_gpr(dst_idx)?;
                        if (self.nonzero_bits(&old64, 64) >> 32) == 0 {
                            return Ok(());
                        }
                        let wide = if let Some(c) = memory_access::const_addr(&old64) {
                            imm(c & mask(32), 64)
                        } else {
                            self.val(&format!("and i64 {old64}, 4294967295"))
                        };
                        self.store_gpr(dst_idx, &wide)?;
                    }
                    return Ok(());
                }
                let c = self.condition(ins.condition_code())?;
                if bits == 32
                    && ins.op_kind(0) == OpKind::Register
                    && ins.op_kind(1) == OpKind::Register
                {
                    let RegRef::Low(dst_idx, 32) = reg_ref(ins.op_register(0))? else {
                        return unsupported("cmov destination");
                    };
                    let RegRef::Low(src_idx, 32) = reg_ref(ins.op_register(1))? else {
                        return unsupported("cmov source");
                    };
                    let src64 = self.load_gpr(src_idx)?;
                    let old64 = self.load_gpr(dst_idx)?;
                    let sel = match c.as_str() {
                        "true" => src64,
                        "false" => old64,
                        _ if src64 == old64 => old64,
                        _ => self.val(&format!("select i1 {c}, i64 {src64}, i64 {old64}")),
                    };
                    // A 32-bit cmov zero-extends the destination even when the condition is false.
                    let wide = if (self.nonzero_bits(&sel, 64) >> 32) == 0 {
                        sel
                    } else if let Some(v) = memory_access::const_addr(&sel) {
                        imm(v & mask(32), 64)
                    } else {
                        self.val(&format!("and i64 {sel}, 4294967295"))
                    };
                    self.store_gpr(dst_idx, &wide)?;
                } else {
                    let src = self.read_op(ins, 1, bits)?;
                    let old = self.read_op(ins, 0, bits)?;
                    let v = match c.as_str() {
                        "true" => src.clone(),
                        "false" => old.clone(),
                        _ if src == old => old.clone(),
                        _ => {
                            let s = self.val(&format!("select i1 {c}, i{bits} {src}, i{bits} {old}"));
                            if bits == 64 {
                                self.propagate_stack_join(&src, &old, &s);
                            }
                            s
                        }
                    };
                    // A 32-bit cmov zero-extends the destination even when the condition is false.
                    self.write_op(ins, 0, &v, bits)?;
                }
            }
            M::Push => {
                let bits = match ins.stack_pointer_increment() {
                    -8 => 64,
                    -2 => 16,
                    other => return unsupported(format!("push adjusting rsp by {other}")),
                };
                if matches!(ins.op_kind(0), OpKind::Register | OpKind::Memory)
                    && self.op_bits(ins, 0)? != bits
                {
                    return unsupported("push operand size");
                }
                // The value is read before rsp changes (`push rsp`, `push [rsp+8]`).
                let v = self.read_op(ins, 0, bits)?;
                self.push(&v, bits)?;
            }
            M::Pop => {
                let bits = match ins.stack_pointer_increment() {
                    8 => 64,
                    2 => 16,
                    other => return unsupported(format!("pop adjusting rsp by {other}")),
                };
                if self.op_bits(ins, 0)? != bits {
                    return unsupported("pop operand size");
                }
                let rsp = self.load_gpr(RSP)?;
                let v = self.load_mem(&rsp, bits);
                let new_rsp = self.val(&format!("add i64 {rsp}, {}", bits / 8));
                self.propagate_stack_offset(&rsp, &new_rsp, i64::from(bits / 8));
                self.store_gpr(RSP, &new_rsp)?;
                // The destination is written (and a memory destination addressed) after the
                // increment, so `pop rsp` and `pop [rsp+8]` behave like on hardware.
                self.write_op(ins, 0, &v, bits)?;
            }
            M::Leave => {
                if ins.code() != Code::Leaveq {
                    return unsupported("16/32-bit leave");
                }
                let rbp = self.load_gpr(RBP)?;
                let saved = self.load_mem(&rbp, 64);
                let new_rsp = self.val(&format!("add i64 {rbp}, 8"));
                self.propagate_stack_offset(&rbp, &new_rsp, 8);
                self.store_gpr(RSP, &new_rsp)?;
                self.store_gpr(RBP, &saved)?;
            }
            M::Call => self.call(ins)?,
            m => return unsupported(format!("instruction {m:?} is not supported yet")),
        }
        Ok(())
    }
}
