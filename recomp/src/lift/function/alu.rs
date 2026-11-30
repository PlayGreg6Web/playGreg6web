//! Core integer ALU (`add`/`adc`/`sub`/`sbb`/`cmp`/`and`/`or`/`xor`/`test`), unary
//! (`inc`/`dec`/`neg`/`not`), and shift/rotate (`shl`/`shr`/`sar`/`rol`/`ror`) lowerings.

use iced_x86::{Instruction, Mnemonic, OpKind, Register};

use crate::lift::Support;

use super::{
    Alu, Flag, FlagSource, FunctionLifter, R, Shift, imm, integer, is_immediate, mask,
    memory_access, parse_const, ty, unsupported,
};

impl FunctionLifter<'_> {
    pub(super) fn alu(&mut self, ins: &Instruction, op: Alu) -> R<()> {
        let bits = self.op_bits(ins, 0)?;
        if ins.op_kind(0) == OpKind::Register
            && ins.op_kind(1) == OpKind::Register
            && ins.op_register(0) == ins.op_register(1)
        {
            match op {
                Alu::Xor | Alu::Sub | Alu::Cmp => {
                    self.set_flag(Flag::Cf, "false");
                    self.set_flag(Flag::Of, "false");
                    if !matches!(op, Alu::Xor) {
                        self.set_flag(Flag::Af, "false");
                    }
                    self.set_flag(Flag::Zf, "true");
                    self.set_flag(Flag::Sf, "false");
                    self.set_flag(Flag::Pf, "true");
                    if !matches!(op, Alu::Cmp) {
                        self.write_op(ins, 0, "0", bits)?;
                    }
                    self.known.flag_source = Some(FlagSource::ConstZero);
                    return Ok(());
                }
                Alu::And | Alu::Or | Alu::Test => {
                    let a = self.read_op(ins, 0, bits)?;
                    self.set_flag(Flag::Cf, "false");
                    self.set_flag(Flag::Of, "false");
                    self.set_zsp(&a, bits);
                    if !matches!(op, Alu::Test) {
                        self.write_op(ins, 0, &a, bits)?;
                    }
                    self.known.flag_source = Some(FlagSource::LogicZero { result: a, bits });
                    return Ok(());
                }
                Alu::Sbb => {
                    // `sbb r, r` computes `-CF` (`0` or all-ones): CF=c, OF=0, AF=c, ZF=!c, SF=c,
                    // PF=1 (both `0x00` and `0xFF` have even parity) without reading `r` (32/64b).
                    let c = self.take_carry_flag();
                    self.set_flag(Flag::Cf, &c);
                    self.set_flag(Flag::Of, "false");
                    self.set_flag(Flag::Af, &c);
                    if self.flag_live(Flag::Zf) {
                        let zf = self.negate_i1(&c);
                        self.set_flag(Flag::Zf, &zf);
                    }
                    self.set_flag(Flag::Sf, &c);
                    self.set_flag(Flag::Pf, "true");
                    let r = match c.as_str() {
                        "false" => "0".to_string(),
                        "true" => "-1".to_string(),
                        _ => self.val(&format!("sext i1 {c} to {}", ty(bits))),
                    };
                    self.known.flag_source = Some(FlagSource::SbbSelf { cf: c });
                    return self.write_op(ins, 0, &r, bits);
                }
                Alu::Add | Alu::Adc => {}
            }
        }
        let a = self.read_op(ins, 0, bits)?;
        let b = self.read_op(ins, 1, bits)?;
        let r = self.alu_value(op, &a, &b, bits);
        if !matches!(op, Alu::Cmp | Alu::Test) {
            self.write_op(ins, 0, &r, bits)?;
        }
        Ok(())
    }

    /// Computes `a <op> b` (reading CF for `adc`/`sbb`), sets every flag the operation defines
    /// and returns the result. Also used with the old value of an atomic read-modify-write.
    pub(super) fn alu_value(&mut self, op: Alu, a: &str, b: &str, bits: u32) -> String {
        let t = ty(bits);
        match op {
            Alu::Add => {
                let (src_a, b_const) = if let Some(cb) = parse_const(b, bits) {
                    (a, Some(cb))
                } else if let Some(ca) = parse_const(a, bits) {
                    (b, Some(ca))
                } else {
                    (a, None)
                };
                let r = if b == "0" || a == "0" {
                    self.set_flag(Flag::Cf, "false");
                    self.set_flag(Flag::Of, "false");
                    self.set_flag(Flag::Af, "false");
                    if b == "0" {
                        a.to_string()
                    } else {
                        b.to_string()
                    }
                } else {
                    let r = self.val(&format!("add {t} {a}, {b}"));
                    if self.flag_live(Flag::Cf) {
                        let cf = match b_const {
                            Some(c) if c != 0 => {
                                let neg_c = imm(0u64.wrapping_sub(c) & mask(bits), bits);
                                self.val(&format!("icmp uge {t} {src_a}, {neg_c}"))
                            }
                            _ => self.val(&format!("icmp ult {t} {r}, {a}")),
                        };
                        self.set_flag(Flag::Cf, &cf);
                    }
                    self.set_of_af_no_carry(a, b, Some(&r), bits, false);
                    r
                };
                self.set_zsp(&r, bits);
                if bits == 64
                    && let Some(c) = b_const
                {
                    self.propagate_stack_offset(src_a, &r, c as i64);
                }
                self.known.flag_source = Some(FlagSource::Add {
                    a: src_a.to_string(),
                    b_const,
                    result: r.clone(),
                    bits,
                });
                r
            }
            Alu::Adc => {
                // carry out of a + b + c: r < a, or r == a with a carry in.
                let c = self.take_carry_flag();
                if c == "false" {
                    return self.alu_value(Alu::Add, a, b, bits);
                }
                let r = if b == "0" {
                    let r = if c == "true" {
                        self.val(&format!("add {t} {a}, 1"))
                    } else {
                        let cz = self.val(&format!("zext i1 {c} to {t}"));
                        self.val(&format!("add {t} {a}, {cz}"))
                    };
                    if self.flag_live(Flag::Cf) {
                        let cf = self.val(&format!("icmp ult {t} {r}, {a}"));
                        self.set_flag(Flag::Cf, &cf);
                    }
                    r
                } else if c == "true" {
                    let s = self.val(&format!("add {t} {a}, {b}"));
                    let r = self.val(&format!("add {t} {s}, 1"));
                    if self.flag_live(Flag::Cf) {
                        let cf = self.val(&format!("icmp ule {t} {r}, {a}"));
                        self.set_flag(Flag::Cf, &cf);
                    }
                    r
                } else {
                    let cz = self.val(&format!("zext i1 {c} to {t}"));
                    let s = self.val(&format!("add {t} {a}, {b}"));
                    let r = self.val(&format!("add {t} {s}, {cz}"));
                    if self.flag_live(Flag::Cf) {
                        let lt = self.val(&format!("icmp ult {t} {r}, {a}"));
                        let eq = self.val(&format!("icmp eq {t} {r}, {a}"));
                        let ceq = self.val(&format!("and i1 {c}, {eq}"));
                        let cf = self.val(&format!("or i1 {lt}, {ceq}"));
                        self.set_flag(Flag::Cf, &cf);
                    }
                    r
                };
                self.set_of_af(a, b, &r, bits, false);
                self.set_zsp(&r, bits);
                self.known.flag_source = Some(FlagSource::ResultZeroSign {
                    result: r.clone(),
                    of_zero: false,
                    bits,
                });
                r
            }
            Alu::Cmp => {
                if a == b {
                    self.set_flag(Flag::Cf, "false");
                    self.set_flag(Flag::Of, "false");
                    self.set_flag(Flag::Af, "false");
                    self.set_flag(Flag::Zf, "true");
                    self.set_flag(Flag::Sf, "false");
                    self.set_flag(Flag::Pf, "true");
                    self.known.flag_source = Some(FlagSource::ConstZero);
                    return String::new();
                }
                let diff = if b == "0" {
                    self.set_flag(Flag::Cf, "false");
                    self.set_flag(Flag::Of, "false");
                    self.set_flag(Flag::Af, "false");
                    self.set_zsp(a, bits);
                    None
                } else {
                    if self.flag_live(Flag::Cf) {
                        let cf = self.val(&format!("icmp ult {t} {a}, {b}"));
                        self.set_flag(Flag::Cf, &cf);
                    }
                    if self.flag_live(Flag::Zf) {
                        let zf = self.val(&format!("icmp eq {t} {a}, {b}"));
                        self.set_flag(Flag::Zf, &zf);
                    }
                    let b_is_const = parse_const(b, bits).is_some();
                    if b_is_const {
                        self.set_of_af_no_carry(a, b, None, bits, true);
                    }
                    let need_diff = self.flag_live(Flag::Sf)
                        || self.flag_live(Flag::Pf)
                        || (!b_is_const && (self.flag_live(Flag::Of) || self.flag_live(Flag::Af)));
                    if need_diff {
                        let r = self.val(&format!("sub {t} {a}, {b}"));
                        if !b_is_const {
                            self.set_of_af(a, b, &r, bits, true);
                        }
                        if self.flag_live(Flag::Sf) {
                            let sf = self.msb(&r, bits);
                            self.set_flag(Flag::Sf, &sf);
                        }
                        if self.flag_live(Flag::Pf) {
                            let pf = self.parity(&r, bits);
                            self.set_flag(Flag::Pf, &pf);
                        }
                        Some(r)
                    } else {
                        None
                    }
                };
                self.known.flag_source = Some(FlagSource::Compare {
                    a: a.to_string(),
                    b: b.to_string(),
                    diff,
                    bits,
                });
                String::new()
            }
            Alu::Sub => {
                let r = if a == b {
                    self.set_flag(Flag::Cf, "false");
                    self.set_flag(Flag::Of, "false");
                    self.set_flag(Flag::Af, "false");
                    "0".to_string()
                } else if b == "0" {
                    self.set_flag(Flag::Cf, "false");
                    self.set_flag(Flag::Of, "false");
                    self.set_flag(Flag::Af, "false");
                    a.to_string()
                } else {
                    let r = self.val(&format!("sub {t} {a}, {b}"));
                    if self.flag_live(Flag::Cf) {
                        let cf = self.val(&format!("icmp ult {t} {a}, {b}"));
                        self.set_flag(Flag::Cf, &cf);
                    }
                    self.set_of_af_no_carry(a, b, Some(&r), bits, true);
                    r
                };
                self.set_zsp(&r, bits);
                if bits == 64
                    && let Some(c) = parse_const(b, 64)
                    && let Some(neg) = (c as i64).checked_neg()
                {
                    self.propagate_stack_offset(a, &r, neg);
                }
                self.known.flag_source = Some(FlagSource::Compare {
                    a: a.to_string(),
                    b: b.to_string(),
                    diff: Some(r.clone()),
                    bits,
                });
                r
            }
            Alu::Sbb => {
                // borrow out of a - b - c: a < b, or a == b with a borrow in.
                let c = self.take_carry_flag();
                if c == "false" {
                    return self.alu_value(Alu::Sub, a, b, bits);
                }
                let r = if b == "0" {
                    let r = if c == "true" {
                        self.val(&format!("sub {t} {a}, 1"))
                    } else {
                        let cz = self.val(&format!("zext i1 {c} to {t}"));
                        self.val(&format!("sub {t} {a}, {cz}"))
                    };
                    if self.flag_live(Flag::Cf) {
                        let cf = self.val(&format!("icmp ugt {t} {r}, {a}"));
                        self.set_flag(Flag::Cf, &cf);
                    }
                    r
                } else if c == "true" {
                    let d = self.val(&format!("sub {t} {a}, {b}"));
                    let r = self.val(&format!("sub {t} {d}, 1"));
                    if self.flag_live(Flag::Cf) {
                        let cf = self.val(&format!("icmp ule {t} {a}, {b}"));
                        self.set_flag(Flag::Cf, &cf);
                    }
                    r
                } else {
                    let cz = self.val(&format!("zext i1 {c} to {t}"));
                    let d = self.val(&format!("sub {t} {a}, {b}"));
                    let r = self.val(&format!("sub {t} {d}, {cz}"));
                    if self.flag_live(Flag::Cf) {
                        let lt = self.val(&format!("icmp ult {t} {a}, {b}"));
                        let eq = self.val(&format!("icmp eq {t} {a}, {b}"));
                        let ceq = self.val(&format!("and i1 {c}, {eq}"));
                        let cf = self.val(&format!("or i1 {lt}, {ceq}"));
                        self.set_flag(Flag::Cf, &cf);
                    }
                    r
                };
                self.set_of_af(a, b, &r, bits, true);
                self.set_zsp(&r, bits);
                self.known.flag_source = Some(FlagSource::ResultZeroSign {
                    result: r.clone(),
                    of_zero: false,
                    bits,
                });
                r
            }
            Alu::And | Alu::Or | Alu::Xor | Alu::Test => {
                let opcode = match op {
                    Alu::Or => "or",
                    Alu::Xor => "xor",
                    _ => "and",
                };
                let r = self.val(&format!("{opcode} {t} {a}, {b}"));
                // CF and OF are cleared; AF is undefined and left unchanged.
                self.set_flag(Flag::Cf, "false");
                self.set_flag(Flag::Of, "false");
                self.set_zsp(&r, bits);
                if matches!(op, Alu::And) && bits == 64 {
                    if let Some(c) = parse_const(b, 64) {
                        self.propagate_stack_align(a, &r, c);
                    } else if let Some(c) = parse_const(a, 64) {
                        self.propagate_stack_align(b, &r, c);
                    }
                }
                self.known.flag_source = Some(FlagSource::LogicZero {
                    result: r.clone(),
                    bits,
                });
                r
            }
        }
    }

    pub(super) fn unary(&mut self, ins: &Instruction) -> R<()> {
        let bits = self.op_bits(ins, 0)?;
        let a = self.read_op(ins, 0, bits)?;
        let r = self.unary_value(ins.mnemonic(), &a, bits);
        self.write_op(ins, 0, &r, bits)
    }

    /// Computes `inc`/`dec`/`neg`/`not` of `a`, sets the flags the operation defines and returns
    /// the result. Also used with the old value of an atomic read-modify-write.
    pub(super) fn unary_value(&mut self, mnemonic: Mnemonic, a: &str, bits: u32) -> String {
        let t = ty(bits);
        let min = imm(1u64 << (bits - 1), bits);
        let (r, source) = match mnemonic {
            Mnemonic::Not => {
                // `not` does not modify any flag.
                return self.val(&format!("xor {t} {a}, -1"));
            }
            Mnemonic::Inc => {
                // CF is preserved by inc/dec.
                let r = self.val(&format!("add {t} {a}, 1"));
                if bits == 64 {
                    self.propagate_stack_offset(a, &r, 1);
                }
                if self.flag_live(Flag::Of) {
                    let of = self.val(&format!("icmp eq {t} {r}, {min}"));
                    self.set_flag(Flag::Of, &of);
                }
                if self.flag_live(Flag::Af) {
                    let af = self.const_add_af(a, 1, bits);
                    self.set_flag(Flag::Af, &af);
                }
                let src = FlagSource::Inc {
                    a: a.to_string(),
                    result: r.clone(),
                    bits,
                };
                (r, src)
            }
            Mnemonic::Dec => {
                let r = self.val(&format!("sub {t} {a}, 1"));
                if bits == 64 {
                    self.propagate_stack_offset(a, &r, -1);
                }
                if self.flag_live(Flag::Of) {
                    let of = self.val(&format!("icmp eq {t} {a}, {min}"));
                    self.set_flag(Flag::Of, &of);
                }
                if self.flag_live(Flag::Af) {
                    let af = self.const_sub_af(a, 1, bits);
                    self.set_flag(Flag::Af, &af);
                }
                let src = FlagSource::Dec {
                    a: a.to_string(),
                    result: r.clone(),
                    bits,
                };
                (r, src)
            }
            _ => {
                // neg
                let r = self.val(&format!("sub {t} 0, {a}"));
                if self.flag_live(Flag::Cf) {
                    let cf = self.val(&format!("icmp ne {t} {a}, 0"));
                    self.set_flag(Flag::Cf, &cf);
                }
                if self.flag_live(Flag::Of) {
                    let of = self.val(&format!("icmp eq {t} {a}, {min}"));
                    self.set_flag(Flag::Of, &of);
                }
                if self.flag_live(Flag::Af) {
                    let low = self.val(&format!("and {t} {a}, 15"));
                    let af = self.val(&format!("icmp ne {t} {low}, 0"));
                    self.set_flag(Flag::Af, &af);
                }
                let src = FlagSource::Compare {
                    a: "0".to_string(),
                    b: a.to_string(),
                    diff: Some(r.clone()),
                    bits,
                };
                (r, src)
            }
        };
        self.set_zsp(&r, bits);
        self.known.flag_source = Some(source);
        r
    }

    /// Shifts and rotates. The count is masked to 5 bits (6 for 64-bit operands); a masked count
    /// of zero leaves all flags unchanged. OF is computed with the 1-bit formula for every count
    /// (it is architecturally undefined for counts > 1); AF is undefined and left unchanged.
    pub(super) fn shift(&mut self, ins: &Instruction, kind: Shift) -> R<()> {
        let bits = self.op_bits(ins, 0)?;
        let t = ty(bits);
        let count_mask: u64 = if bits == 64 { 63 } else { 31 };
        let a = self.read_op(ins, 0, bits)?;

        let want_cf = self.flag_live(Flag::Cf);
        let want_of = self.flag_live(Flag::Of);
        // Native count width: `i32` for 32-bit shifts/rotates, `i{bits}` for 8/16-bit rotates,
        // `i64` for 64-bit and for 8/16-bit shifts (which widen to i64 so counts 8..31 never poison).
        let cnt_bits = match (kind, bits) {
            (Shift::Rol | Shift::Ror, b) => b,
            (_, 32) => 32,
            _ => 64,
        };
        let need_count_mask = !matches!(kind, Shift::Rol | Shift::Ror) || want_cf || want_of;
        let (count, imm_count) = match ins.op_kind(1) {
            OpKind::Register if ins.op_register(1) == Register::CL => {
                let rcx = self.load_gpr(integer::RCX)?;
                if let Some(v) = memory_access::const_addr(&rcx) {
                    let c = v & count_mask;
                    (c.to_string(), Some(c))
                } else {
                    let raw = if cnt_bits == 64 {
                        rcx
                    } else {
                        self.val(&format!("trunc i64 {rcx} to i{cnt_bits}"))
                    };
                    if need_count_mask {
                        (
                            self.val(&format!("and i{cnt_bits} {raw}, {count_mask}")),
                            None,
                        )
                    } else {
                        // LLVM `fshl`/`fshr` reduce the shift amount modulo `bits`, and `bits`
                        // divides `count_mask + 1` (8|32, 16|32, 32|32, 64|64), so when neither
                        // CF nor OF is live no explicit count mask is needed.
                        (raw, None)
                    }
                }
            }
            kind if is_immediate(kind) => match ins.try_immediate(1) {
                Ok(v) => {
                    let c = v & count_mask;
                    (c.to_string(), Some(c))
                }
                Err(_) => return unsupported("unreadable shift count"),
            },
            kind => return unsupported(format!("shift count operand {kind:?}")),
        };

        // A masked immediate count of zero leaves all flags unchanged (still write_op for 32-bit zext).
        if imm_count == Some(0) {
            return self.write_op(ins, 0, &a, bits);
        }

        let (r, cf, of): (String, Option<String>, Option<String>) = match kind {
            Shift::Rol | Shift::Ror => {
                let r = if let (Some(va), Some(c)) = (parse_const(&a, bits), imm_count) {
                    let rot = (c as u32) % bits;
                    let rotated = match (kind, bits) {
                        (Shift::Rol, 8) => u64::from((va as u8).rotate_left(rot)),
                        (Shift::Rol, 16) => u64::from((va as u16).rotate_left(rot)),
                        (Shift::Rol, 32) => u64::from((va as u32).rotate_left(rot)),
                        (Shift::Rol, _) => va.rotate_left(rot),
                        (Shift::Ror, 8) => u64::from((va as u8).rotate_right(rot)),
                        (Shift::Ror, 16) => u64::from((va as u16).rotate_right(rot)),
                        (Shift::Ror, 32) => u64::from((va as u32).rotate_right(rot)),
                        (Shift::Ror, _) => va.rotate_right(rot),
                        _ => unreachable!(),
                    };
                    imm(rotated, bits)
                } else if imm_count.is_some_and(|c| (c as u32) % bits == 0) {
                    // Full-width rotation (e.g. `rol al, 8`, `ror ax, 16`) leaves the value
                    // unchanged while still updating CF/OF because the masked count is non-zero.
                    a.clone()
                } else {
                    // fshl/fshr take the amount modulo the width, like x86 rotates (after masking).
                    let rot_arg = match imm_count {
                        Some(c) => ((c as u32) % bits).to_string(),
                        None => count.clone(),
                    };
                    let (name, support) = if kind == Shift::Rol {
                        ("fshl", Support::Fshl(bits))
                    } else {
                        ("fshr", Support::Fshr(bits))
                    };
                    self.support.insert(support);
                    self.val(&format!(
                        "call {t} @llvm.{name}.{t}({t} {a}, {t} {a}, {t} {rot_arg})"
                    ))
                };
                if kind == Shift::Rol {
                    let cf =
                        (want_cf || want_of).then(|| self.val(&format!("trunc {t} {r} to i1")));
                    let of = if want_of {
                        let msb = self.msb(&r, bits);
                        Some(self.val(&format!("xor i1 {msb}, {}", cf.as_ref().unwrap())))
                    } else {
                        None
                    };
                    (r, cf.filter(|_| want_cf), of)
                } else {
                    let cf = want_cf.then(|| self.msb(&r, bits));
                    let of = if want_of {
                        let msb = self.msb(&r, bits);
                        let below = self.val(&format!("lshr {t} {r}, {}", bits - 2));
                        let below = self.val(&format!("trunc {t} {below} to i1"));
                        Some(self.val(&format!("xor i1 {msb}, {below}")))
                    } else {
                        None
                    };
                    (r, cf, of)
                }
            }
            _ => {
                let op = match kind {
                    Shift::Shl => "shl",
                    Shift::Shr => "lshr",
                    _ => "ashr",
                };
                if bits == 64 || bits == 32 || imm_count.is_some_and(|c| c < u64::from(bits)) {
                    // Native-width shift when count is provably in `0..bits` (never poisons).
                    let w = u64::from(bits);
                    let m = w - 1;
                    let r = self.val(&format!("{op} {t} {a}, {count}"));
                    match kind {
                        Shift::Shl => {
                            let cf = (want_cf || want_of).then(|| match imm_count {
                                Some(1) => self.msb(&a, bits),
                                Some(c) => {
                                    let out = self.val(&format!("lshr {t} {a}, {}", (w - c) & m));
                                    self.val(&format!("trunc {t} {out} to i1"))
                                }
                                None => {
                                    let back = self.val(&format!("sub {t} {w}, {count}"));
                                    let back = self.val(&format!("and {t} {back}, {m}"));
                                    let out = self.val(&format!("lshr {t} {a}, {back}"));
                                    self.val(&format!("trunc {t} {out} to i1"))
                                }
                            });
                            let of = if want_of {
                                let msb = self.msb(&r, bits);
                                Some(self.val(&format!("xor i1 {msb}, {}", cf.as_ref().unwrap())))
                            } else {
                                None
                            };
                            (r, cf.filter(|_| want_cf), of)
                        }
                        _ => {
                            let cf = want_cf.then(|| match imm_count {
                                Some(1) => self.val(&format!("trunc {t} {a} to i1")),
                                Some(c) => {
                                    let out = self.val(&format!("{op} {t} {a}, {}", c - 1));
                                    self.val(&format!("trunc {t} {out} to i1"))
                                }
                                None => {
                                    let prev = self.val(&format!("add {t} {count}, {m}"));
                                    let prev = self.val(&format!("and {t} {prev}, {m}"));
                                    let out = self.val(&format!("{op} {t} {a}, {prev}"));
                                    self.val(&format!("trunc {t} {out} to i1"))
                                }
                            });
                            let of = if kind == Shift::Shr {
                                want_of.then(|| self.msb(&a, bits))
                            } else {
                                want_of.then(|| "false".to_string())
                            };
                            (r, cf, of)
                        }
                    }
                } else {
                    // 8/16-bit operands are shifted in 64 bits so masked counts up to 31 never poison.
                    let prev = if !want_cf || kind == Shift::Shl {
                        String::new()
                    } else {
                        match imm_count {
                            Some(c) => (c - 1).to_string(),
                            None => {
                                let prev = self.val(&format!("add i64 {count}, 63"));
                                self.val(&format!("and i64 {prev}, 63"))
                            }
                        }
                    };
                    let ext = if kind == Shift::Sar { "sext" } else { "zext" };
                    let wide = self.val(&format!("{ext} {t} {a} to i64"));
                    let res = self.val(&format!("{op} i64 {wide}, {count}"));
                    let r = self.val(&format!("trunc i64 {res} to {t}"));
                    match kind {
                        Shift::Shl => {
                            let cf = (want_cf || want_of).then(|| {
                                let out = self.val(&format!("lshr i64 {res}, {bits}"));
                                self.val(&format!("trunc i64 {out} to i1"))
                            });
                            let of = if want_of {
                                let msb = self.msb(&r, bits);
                                Some(self.val(&format!("xor i1 {msb}, {}", cf.as_ref().unwrap())))
                            } else {
                                None
                            };
                            (r, cf.filter(|_| want_cf), of)
                        }
                        _ => {
                            let cf = want_cf.then(|| {
                                let out = self.val(&format!("{op} i64 {wide}, {prev}"));
                                self.val(&format!("trunc i64 {out} to i1"))
                            });
                            let of = if kind == Shift::Shr {
                                want_of.then(|| self.msb(&a, bits))
                            } else {
                                want_of.then(|| "false".to_string())
                            };
                            (r, cf, of)
                        }
                    }
                }
            }
        };

        // Flags only change when the masked count is non-zero.
        let mut updates: Vec<(Flag, String)> = Vec::new();
        updates.extend(cf.map(|v| (Flag::Cf, v)));
        updates.extend(of.map(|v| (Flag::Of, v)));
        if !matches!(kind, Shift::Rol | Shift::Ror) {
            if self.flag_live(Flag::Zf) {
                let zf = self.val(&format!("icmp eq i{bits} {r}, 0"));
                updates.push((Flag::Zf, zf));
            }
            if self.flag_live(Flag::Sf) {
                let sf = self.msb(&r, bits);
                updates.push((Flag::Sf, sf));
            }
            if self.flag_live(Flag::Pf) {
                let pf = self.parity(&r, bits);
                updates.push((Flag::Pf, pf));
            }
        }
        if !updates.is_empty() {
            if imm_count.is_some() {
                for (flag, new) in updates {
                    self.set_flag(flag, &new);
                }
            } else {
                let nonzero = self.val(&format!("icmp ne i{cnt_bits} {count}, 0"));
                for (flag, new) in updates {
                    let old = self.get_flag(flag);
                    let v = self.val(&format!("select i1 {nonzero}, i1 {new}, i1 {old}"));
                    self.set_flag(flag, &v);
                }
            }
        }
        if let Some(c) = imm_count {
            if matches!(kind, Shift::Rol | Shift::Ror) {
                self.known.flag_source = Some(FlagSource::BitTestBit {
                    val: r.clone(),
                    bit: if kind == Shift::Rol { 0 } else { bits - 1 },
                    bits,
                });
            } else if c < u64::from(bits) {
                let cf_bit = if kind == Shift::Shl {
                    bits - c as u32
                } else {
                    c as u32 - 1
                };
                self.known.flag_source = Some(FlagSource::ShiftImm {
                    result: r.clone(),
                    src: a,
                    cf_bit,
                    of_zero: kind == Shift::Sar,
                    bits,
                });
            } else {
                self.known.flag_source = Some(FlagSource::ResultZeroSign {
                    result: r.clone(),
                    of_zero: kind == Shift::Sar,
                    bits,
                });
            }
        }
        self.write_op(ins, 0, &r, bits)
    }
}
