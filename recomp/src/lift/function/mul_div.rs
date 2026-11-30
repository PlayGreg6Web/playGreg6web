//! Integer multiply (`mul`/`imul`, 64x64->128 helper) and divide (`div`/`idiv`, 128/64 helpers)
//! lowerings plus their inline LLVM IR support templates.

use iced_x86::{Instruction, Register};

use crate::lift::Support;

use super::{
    ColdTrapKind, Flag, FunctionLifter, R, imm, integer, mask, memory_access, parse_const,
    sign_extend_u64, ty, unsupported,
};

impl FunctionLifter<'_> {
    /// Full 64x64 -> 128-bit product as `(lo, hi)`; `signed` adjusts the high half.
    pub(super) fn mul128(&mut self, a: &str, b: &str, signed: bool) -> (String, String) {
        let ca = memory_access::const_addr(a);
        let cb = memory_access::const_addr(b);
        if ca == Some(0) || cb == Some(0) {
            return ("0".to_string(), "0".to_string());
        }
        if let (Some(va), Some(vb)) = (ca, cb) {
            let prod: u128 = if signed {
                (i128::from(va as i64) * i128::from(vb as i64)) as u128
            } else {
                u128::from(va) * u128::from(vb)
            };
            return (imm(prod as u64, 64), imm((prod >> 64) as u64, 64));
        }
        // `UMUL128_IR` places its inline-asm barrier on `%a1` (`a >> 32`); keeping a lift-time
        // constant in `%b` (e.g. MSVC's `mov rax, MAGIC; mul rcx`) lets LLVM constant-fold `%b0`
        // and `%b1`, cutting Wasm ops and `i64.mul` count in half.
        let (a, b, cb) = if ca.is_some() && cb.is_none() {
            (b, a, ca)
        } else {
            (a, b, cb)
        };
        if let Some(vb) = cb {
            if vb == 1 {
                let hi = if signed {
                    self.val(&format!("ashr i64 {a}, 63"))
                } else {
                    "0".to_string()
                };
                return (a.to_string(), hi);
            }
            if signed && vb == u64::MAX {
                let lo = self.val(&format!("sub i64 0, {a}"));
                let is_min = self.val(&format!("icmp eq i64 {a}, -9223372036854775808"));
                let sign = self.val(&format!("ashr i64 {lo}, 63"));
                let hi = self.val(&format!("select i1 {is_min}, i64 0, i64 {sign}"));
                return (lo, hi);
            }
            if vb.is_power_of_two() {
                let k = vb.trailing_zeros();
                if !signed && (1..64).contains(&k) {
                    let lo = self.val(&format!("shl i64 {a}, {k}"));
                    let hi = self.val(&format!("lshr i64 {a}, {}", 64 - k));
                    return (lo, hi);
                }
                if signed && (1..63).contains(&k) {
                    let lo = self.val(&format!("shl i64 {a}, {k}"));
                    let hi = self.val(&format!("ashr i64 {a}, {}", 64 - k));
                    return (lo, hi);
                }
            }
        }
        // Unsigned known-32-bit fast paths via `nonzero_bits`:
        // - Both operands fit in u32 -> single `mul i64` with `hi = 0`.
        // - One operand fits in u32 -> 2 multiplies, zero `@__playgta6_umul128` call/barrier.
        if !signed {
            let a_u32 = (self.nonzero_bits(a, 64) >> 32) == 0;
            let b_u32 = (self.nonzero_bits(b, 64) >> 32) == 0;
            if a_u32 && b_u32 {
                let lo = self.val(&format!("mul i64 {a}, {b}"));
                return (lo, "0".to_string());
            }
            if a_u32 || b_u32 {
                let (narrow, wide) = if a_u32 { (a, b) } else { (b, a) };
                let w0 = self.val(&format!("and i64 {wide}, 4294967295"));
                let w1 = self.val(&format!("lshr i64 {wide}, 32"));
                let p0 = self.val(&format!("mul i64 {narrow}, {w0}"));
                let p1 = self.val(&format!("mul i64 {narrow}, {w1}"));
                let p0h = self.val(&format!("lshr i64 {p0}, 32"));
                let p1l = self.val(&format!("and i64 {p1}, 4294967295"));
                let mid = self.val(&format!("add i64 {p0h}, {p1l}"));
                let midl = self.val(&format!("shl i64 {mid}, 32"));
                let p0l = self.val(&format!("and i64 {p0}, 4294967295"));
                let lo = self.val(&format!("or i64 {midl}, {p0l}"));
                let p1h = self.val(&format!("lshr i64 {p1}, 32"));
                let midh = self.val(&format!("lshr i64 {mid}, 32"));
                let hi = self.val(&format!("add i64 {p1h}, {midh}"));
                return (lo, hi);
            }
        }
        self.support.insert(Support::Umul128);
        let p = self.val(&format!(
            "call {{ i64, i64 }} @__playgta6_umul128(i64 {a}, i64 {b})"
        ));
        let lo = self.val(&format!("extractvalue {{ i64, i64 }} {p}, 0"));
        let mut hi = self.val(&format!("extractvalue {{ i64, i64 }} {p}, 1"));
        if signed {
            // signed_hi = unsigned_hi - (a < 0 ? b : 0) - (b < 0 ? a : 0)
            let sa = self.val(&format!("ashr i64 {a}, 63"));
            let fa = self.val(&format!("and i64 {sa}, {b}"));
            let sb = self.val(&format!("ashr i64 {b}, 63"));
            let fb = self.val(&format!("and i64 {sb}, {a}"));
            hi = self.val(&format!("sub i64 {hi}, {fa}"));
            hi = self.val(&format!("sub i64 {hi}, {fb}"));
        }
        (lo, hi)
    }

    /// `imul r, r/m` and `imul r, r/m, imm`: truncated product; CF = OF = signed overflow.
    pub(super) fn imul_truncating(&mut self, ins: &Instruction) -> R<()> {
        let bits = self.op_bits(ins, 0)?;
        let t = ty(bits);
        let (a, b) = if ins.op_count() == 3 {
            let src_bits = self.op_bits(ins, 1)?;
            if src_bits != bits {
                return unsupported("imul operand size");
            }
            (self.read_op(ins, 1, bits)?, self.read_op(ins, 2, bits)?)
        } else {
            (self.read_op(ins, 0, bits)?, self.read_op(ins, 1, bits)?)
        };
        let ca = parse_const(&a, bits);
        let cb = parse_const(&b, bits);
        if let (Some(va), Some(vb)) = (ca, cb) {
            let sa = i128::from(sign_extend_u64(va, bits) as i64);
            let sb = i128::from(sign_extend_u64(vb, bits) as i64);
            let prod = sa * sb;
            let trunc = (prod as u64) & mask(bits);
            let ov = i128::from(sign_extend_u64(trunc, bits) as i64) != prod;
            let ov_s = if ov { "true" } else { "false" };
            self.set_flag(Flag::Cf, ov_s);
            self.set_flag(Flag::Of, ov_s);
            return self.write_op(ins, 0, &imm(trunc, bits), bits);
        }
        if ca == Some(0) || cb == Some(0) {
            self.set_flag(Flag::Cf, "false");
            self.set_flag(Flag::Of, "false");
            return self.write_op(ins, 0, "0", bits);
        }
        if cb == Some(1) {
            self.set_flag(Flag::Cf, "false");
            self.set_flag(Flag::Of, "false");
            return self.write_op(ins, 0, &a, bits);
        }
        if ca == Some(1) {
            self.set_flag(Flag::Cf, "false");
            self.set_flag(Flag::Of, "false");
            return self.write_op(ins, 0, &b, bits);
        }
        if !self.flag_live(Flag::Cf) && !self.flag_live(Flag::Of) {
            let r = if bits == 64 {
                self.val(&format!("mul i64 {a}, {b}"))
            } else {
                self.val(&format!("mul {t} {a}, {b}"))
            };
            return self.write_op(ins, 0, &r, bits);
        }
        let (r, overflow) = if bits == 64 {
            // The truncated product is a plain `mul`: only CF/OF need the 128-bit high half, so
            // when they are dead (nearly always) the 32-bit-halves helper folds away entirely.
            let r = self.val(&format!("mul i64 {a}, {b}"));
            let (_, hi) = self.mul128(&a, &b, true);
            let sign = self.val(&format!("ashr i64 {r}, 63"));
            let ov = self.val(&format!("icmp ne i64 {hi}, {sign}"));
            (r, ov)
        } else {
            let wa = self.val(&format!("sext {t} {a} to i64"));
            let wb = self.val(&format!("sext {t} {b} to i64"));
            let p = self.val(&format!("mul i64 {wa}, {wb}"));
            let r = self.val(&format!("trunc i64 {p} to {t}"));
            let back = self.val(&format!("sext {t} {r} to i64"));
            let ov = self.val(&format!("icmp ne i64 {back}, {p}"));
            (r, ov)
        };
        // SF, ZF, AF and PF are undefined and left unchanged.
        self.set_flag(Flag::Cf, &overflow);
        self.set_flag(Flag::Of, &overflow);
        self.write_op(ins, 0, &r, bits)
    }

    /// One-operand `mul`/`imul`: `rdx:rax = rax * src` (AX = AL * src for bytes).
    pub(super) fn mul_widening(&mut self, ins: &Instruction, signed: bool) -> R<()> {
        let bits = self.op_bits(ins, 0)?;
        let t = ty(bits);
        let src = self.read_op(ins, 0, bits)?;
        let (acc, dst_hi) = match bits {
            8 => (Register::AL, Register::AH),
            16 => (Register::AX, Register::DX),
            32 => (Register::EAX, Register::EDX),
            _ => (Register::RAX, Register::RDX),
        };
        let (a, _) = self.read_reg(acc)?;
        let want_ov = self.flag_live(Flag::Cf) || self.flag_live(Flag::Of);
        let overflow = if bits == 64 {
            let (lo, hi) = self.mul128(&a, &src, signed);
            let ov = want_ov.then(|| {
                if signed {
                    let sign = self.val(&format!("ashr i64 {lo}, 63"));
                    self.val(&format!("icmp ne i64 {hi}, {sign}"))
                } else {
                    self.val(&format!("icmp ne i64 {hi}, 0"))
                }
            });
            self.write_reg(Register::RAX, &lo, 64)?;
            self.write_reg(Register::RDX, &hi, 64)?;
            ov
        } else {
            let ext = if signed { "sext" } else { "zext" };
            let wa = self.val(&format!("{ext} {t} {a} to i64"));
            let wb = self.val(&format!("{ext} {t} {src} to i64"));
            let p = self.val(&format!("mul i64 {wa}, {wb}"));
            let lo = self.val(&format!("trunc i64 {p} to {t}"));
            let high = (bits != 8 || (want_ov && !signed))
                .then(|| self.val(&format!("lshr i64 {p}, {bits}")));
            let ov = want_ov.then(|| {
                if signed {
                    let back = self.val(&format!("sext {t} {lo} to i64"));
                    self.val(&format!("icmp ne i64 {back}, {p}"))
                } else {
                    self.val(&format!("icmp ne i64 {}, 0", high.as_ref().unwrap()))
                }
            });
            if bits == 8 {
                let ax = self.val(&format!("trunc i64 {p} to i16"));
                self.write_reg(Register::AX, &ax, 16)?;
            } else {
                let hi = self.val(&format!("trunc i64 {} to {t}", high.unwrap()));
                self.write_reg(acc, &lo, bits)?;
                self.write_reg(dst_hi, &hi, bits)?;
            }
            ov
        };
        // SF, ZF, AF and PF are undefined and left unchanged.
        if let Some(overflow) = overflow {
            self.set_flag(Flag::Cf, &overflow);
            self.set_flag(Flag::Of, &overflow);
        }
        Ok(())
    }

    /// `div`/`idiv`: divides `rdx:rax` (AX for bytes) by the operand. Division by zero or a
    /// quotient that does not fit raises `#DE` through `__playgta6_divide_error`. All flags are
    /// undefined and left unchanged.
    pub(super) fn divide(&mut self, ins: &Instruction, signed: bool) -> R<()> {
        let bits = self.op_bits(ins, 0)?;
        let t = ty(bits);
        let divisor = self.read_op(ins, 0, bits)?;
        let ext = if signed { "sext" } else { "zext" };

        // Fast paths for compiler-standard `xor edx, edx; div` and `cdq`/`cqo; idiv` (32/64-bit):
        // emit native `udiv`/`urem`/`sdiv`/`srem i{bits}` directly, avoiding 32->64 widening and
        // 64-bit `@__playgta6_{u,s}div128` calls (`sret` shadow-stack spills + 64-iter loops).
        if matches!(bits, 32 | 64) {
            let (qreg, rreg) = if bits == 32 {
                (Register::EAX, Register::EDX)
            } else {
                (Register::RAX, Register::RDX)
            };
            if !signed
                && self.known.gprs[integer::RDX]
                    .as_deref()
                    .and_then(memory_access::const_addr)
                    .is_some_and(|v| (v & mask(bits)) == 0)
            {
                let (lo, _) = self.read_reg(qreg)?;
                let cd = parse_const(&divisor, bits);
                if cd != Some(0) {
                    if cd.is_none() {
                        let fault = self.val(&format!("icmp eq {t} {divisor}, 0"));
                        self.cold_trap_branch(&fault, ColdTrapKind::DivideError, ins.ip());
                    }
                    let q = self.val(&format!("udiv {t} {lo}, {divisor}"));
                    let r = self.val(&format!("urem {t} {lo}, {divisor}"));
                    self.write_reg(qreg, &q, bits)?;
                    return self.write_reg(rreg, &r, bits);
                }
                let fault = self.val(&format!("icmp eq {t} {divisor}, 0"));
                self.cold_trap_branch(&fault, ColdTrapKind::DivideError, ins.ip());
                let q = self.val(&format!("udiv {t} {lo}, {divisor}"));
                let r = self.val(&format!("urem {t} {lo}, {divisor}"));
                self.write_reg(qreg, &q, bits)?;
                return self.write_reg(rreg, &r, bits);
            }
            if signed
                && matches!(
                    &self.known.sign_ext_rdx,
                    Some((rdx64, rax64, b))
                        if *b == bits
                            && self.known.gprs[integer::RDX].as_deref() == Some(rdx64.as_str())
                            && self.known.gprs[integer::RAX].as_deref() == Some(rax64.as_str())
                )
            {
                let (lo, _) = self.read_reg(qreg)?;
                let cd = parse_const(&divisor, bits);
                let all_ones = mask(bits);
                match cd {
                    Some(v) if v != 0 && v != all_ones => {
                        // Non-zero, non-(-1) constant divisor can neither divide by zero nor
                        // trigger `INT_MIN / -1` overflow.
                    }
                    Some(v) if v == all_ones => {
                        let min_val = imm(1u64 << (bits - 1), bits);
                        let is_min = self.val(&format!("icmp eq {t} {lo}, {min_val}"));
                        self.cold_trap_branch(&is_min, ColdTrapKind::DivideError, ins.ip());
                    }
                    _ => {
                        let d_zero = self.val(&format!("icmp eq {t} {divisor}, 0"));
                        let min_val = imm(1u64 << (bits - 1), bits);
                        let is_min = self.val(&format!("icmp eq {t} {lo}, {min_val}"));
                        let is_neg1 = self.val(&format!("icmp eq {t} {divisor}, -1"));
                        let ov = self.val(&format!("and i1 {is_min}, {is_neg1}"));
                        let fault = self.val(&format!("or i1 {d_zero}, {ov}"));
                        self.cold_trap_branch(&fault, ColdTrapKind::DivideError, ins.ip());
                    }
                }
                let q = self.val(&format!("sdiv {t} {lo}, {divisor}"));
                let r = self.val(&format!("srem {t} {lo}, {divisor}"));
                self.write_reg(qreg, &q, bits)?;
                return self.write_reg(rreg, &r, bits);
            }
        }

        // 8/16/32-bit `div`/`idiv`: the 2N-bit dividend fits natively in `i64`, so lower straight
        // to Wasm64/native `udiv`/`sdiv`/`urem`/`srem i64` without calling the 128-bit helpers.
        if bits < 64 {
            let (dividend, hi_part) = if bits == 8 {
                let (ax, _) = self.read_reg(Register::AX)?;
                let div = self.val(&format!("{ext} i16 {ax} to i64"));
                let hi = (!signed).then(|| self.val(&format!("lshr i64 {div}, 8")));
                (div, hi)
            } else {
                let (hreg, lreg) = if bits == 16 {
                    (Register::DX, Register::AX)
                } else {
                    (Register::EDX, Register::EAX)
                };
                let (h, _) = self.read_reg(hreg)?;
                let (l, _) = self.read_reg(lreg)?;
                let h64 = self.val(&format!("zext {t} {h} to i64"));
                let l64 = self.val(&format!("zext {t} {l} to i64"));
                let hsh = self.val(&format!("shl i64 {h64}, {bits}"));
                let joined = self.val(&format!("or i64 {hsh}, {l64}"));
                let div = if signed && bits == 16 {
                    let narrow = self.val(&format!("trunc i64 {joined} to i32"));
                    self.val(&format!("sext i32 {narrow} to i64"))
                } else {
                    joined
                };
                (div, (!signed).then_some(h64))
            };
            let d = self.val(&format!("{ext} {t} {divisor} to i64"));
            let (q, r) = if !signed {
                // `d == 0` OR `floor(dividend / d) >= 2^bits` iff `hi_part >=u d`.
                let hi_part = hi_part.expect("unsigned hi_part");
                let fault = self.val(&format!("icmp uge i64 {hi_part}, {d}"));
                self.cold_trap_branch(&fault, ColdTrapKind::DivideError, ins.ip());
                let q64 = self.val(&format!("udiv i64 {dividend}, {d}"));
                let r64 = self.val(&format!("urem i64 {dividend}, {d}"));
                (
                    self.val(&format!("trunc i64 {q64} to {t}")),
                    self.val(&format!("trunc i64 {r64} to {t}")),
                )
            } else {
                let d_zero = self.val(&format!("icmp eq i64 {d}, 0"));
                let pre_fault = if bits == 32 {
                    // Guard LLVM/wasm `sdiv`/`srem` against `INT64_MIN / -1` (also #DE on x86).
                    let is_min = self.val(&format!("icmp eq i64 {dividend}, -9223372036854775808"));
                    let is_neg1 = self.val(&format!("icmp eq i64 {d}, -1"));
                    let sdiv_ov = self.val(&format!("and i1 {is_min}, {is_neg1}"));
                    self.val(&format!("or i1 {d_zero}, {sdiv_ov}"))
                } else {
                    d_zero
                };
                self.cold_trap_branch(&pre_fault, ColdTrapKind::DivideError, ins.ip());
                let q64 = self.val(&format!("sdiv i64 {dividend}, {d}"));
                let r64 = self.val(&format!("srem i64 {dividend}, {d}"));
                let qn = self.val(&format!("trunc i64 {q64} to {t}"));
                let rn = self.val(&format!("trunc i64 {r64} to {t}"));
                let back = self.val(&format!("sext {t} {qn} to i64"));
                let range = self.val(&format!("icmp ne i64 {back}, {q64}"));
                self.cold_trap_branch(&range, ColdTrapKind::DivideError, ins.ip());
                (qn, rn)
            };
            let (qreg, rreg) = match bits {
                8 => (Register::AL, Register::AH),
                16 => (Register::AX, Register::DX),
                _ => (Register::EAX, Register::EDX),
            };
            self.write_reg(qreg, &q, bits)?;
            return self.write_reg(rreg, &r, bits);
        }

        let (hi, _) = self.read_reg(Register::RDX)?;
        let (lo, _) = self.read_reg(Register::RAX)?;
        let helper = if signed {
            self.support.insert(Support::Sdiv128);
            "__playgta6_sdiv128"
        } else {
            self.support.insert(Support::Udiv128);
            "__playgta6_udiv128"
        };
        let res = self.val(&format!(
            "call {{ i64, i64, i1 }} @{helper}(i64 {hi}, i64 {lo}, i64 {divisor})"
        ));
        let q = self.val(&format!("extractvalue {{ i64, i64, i1 }} {res}, 0"));
        let r = self.val(&format!("extractvalue {{ i64, i64, i1 }} {res}, 1"));
        let fault = self.val(&format!("extractvalue {{ i64, i64, i1 }} {res}, 2"));
        self.cold_trap_branch(&fault, ColdTrapKind::DivideError, ins.ip());
        self.write_reg(Register::RAX, &q, 64)?;
        self.write_reg(Register::RDX, &r, 64)
    }
}

/// `{lo, hi} = a * b` (unsigned 64x64 -> 128) built from 32-bit halves, so no `i128` multiply
/// (and therefore no compiler-rt libcall) is needed on wasm64. The empty inline-asm copy of
/// `a`'s high half hides the pattern from LLVM's multiply-high recognition (LLVM 20+), which
/// would otherwise turn a high-half-only use (`mul` for a division by a constant, `mulx` with
/// equal destinations) back into an `i128` multiply, i.e. a `__multi3` import. The copy is
/// `readnone`, so it folds away with the rest of the helper when a caller drops both halves
/// (a truncating `imul` whose CF/OF are dead).
pub(in crate::lift) const UMUL128_IR: &str = "\
define internal { i64, i64 } @__playgta6_umul128(i64 %a, i64 %b) unnamed_addr nounwind readnone willreturn #0 {
entry:
  %a0 = and i64 %a, 4294967295
  %a1.raw = lshr i64 %a, 32
  %a1 = call i64 asm \"\", \"=r,0\"(i64 %a1.raw) nounwind readnone willreturn
  %b0 = and i64 %b, 4294967295
  %b1 = lshr i64 %b, 32
  %p00 = mul i64 %a0, %b0
  %p01 = mul i64 %a0, %b1
  %p10 = mul i64 %a1, %b0
  %p11 = mul i64 %a1, %b1
  %p00h = lshr i64 %p00, 32
  %p01l = and i64 %p01, 4294967295
  %p10l = and i64 %p10, 4294967295
  %mid0 = add i64 %p00h, %p01l
  %mid = add i64 %mid0, %p10l
  %midl = shl i64 %mid, 32
  %p00l = and i64 %p00, 4294967295
  %lo = or i64 %midl, %p00l
  %p01h = lshr i64 %p01, 32
  %p10h = lshr i64 %p10, 32
  %midh = lshr i64 %mid, 32
  %hi0 = add i64 %p11, %p01h
  %hi1 = add i64 %hi0, %p10h
  %hi = add i64 %hi1, %midh
  %r0 = insertvalue { i64, i64 } poison, i64 %lo, 0
  %r1 = insertvalue { i64, i64 } %r0, i64 %hi, 1
  ret { i64, i64 } %r1
}
";

/// `{q, r, fault} = (hi:lo) / d` (unsigned 128 / 64). `fault` is set when `d == 0` or the
/// quotient does not fit in 64 bits (`hi >= d`). Uses a single native `udiv`/`urem` when `hi == 0`
/// and Warren's 2-limb base-2^32 Knuth Algorithm D (`divlu2`, 2 native `udiv i64` ops, at most 2
/// correction steps per limb, zero 64-iteration restoring loop, zero `i128` libcalls, zero extra
/// intrinsic declarations) when `0 < hi < d`.
pub(in crate::lift) const UDIV128_IR: &str = "\
define internal { i64, i64, i1 } @__playgta6_udiv128(i64 %hi, i64 %lo, i64 %d) unnamed_addr nounwind readnone willreturn #0 {
entry:
  %fault = icmp uge i64 %hi, %d
  br i1 %fault, label %fail, label %ok, !prof !{!\"branch_weights\", i32 1, i32 2000}
fail:
  ret { i64, i64, i1 } { i64 0, i64 0, i1 true }
ok:
  %small = icmp eq i64 %hi, 0
  br i1 %small, label %fast, label %wide, !prof !{!\"branch_weights\", i32 2000, i32 1}
fast:
  %fq = udiv i64 %lo, %d
  %fr = urem i64 %lo, %d
  %f0 = insertvalue { i64, i64, i1 } { i64 0, i64 0, i1 false }, i64 %fq, 0
  %f1 = insertvalue { i64, i64, i1 } %f0, i64 %fr, 1
  ret { i64, i64, i1 } %f1
wide:
  %c32 = icmp ult i64 %d, 4294967296
  %d32 = shl i64 %d, 32
  %d0 = select i1 %c32, i64 %d32, i64 %d
  %s0 = select i1 %c32, i64 32, i64 0
  %c16 = icmp ult i64 %d0, 281474976710656
  %d16 = shl i64 %d0, 16
  %d1 = select i1 %c16, i64 %d16, i64 %d0
  %s1a = or i64 %s0, 16
  %s1 = select i1 %c16, i64 %s1a, i64 %s0
  %c8 = icmp ult i64 %d1, 72057594037927936
  %d8 = shl i64 %d1, 8
  %d2 = select i1 %c8, i64 %d8, i64 %d1
  %s2a = or i64 %s1, 8
  %s2 = select i1 %c8, i64 %s2a, i64 %s1
  %c4 = icmp ult i64 %d2, 1152921504606846976
  %d4 = shl i64 %d2, 4
  %d3 = select i1 %c4, i64 %d4, i64 %d2
  %s3a = or i64 %s2, 4
  %s3 = select i1 %c4, i64 %s3a, i64 %s2
  %c2 = icmp ult i64 %d3, 4611686018427387904
  %d2s = shl i64 %d3, 2
  %d4v = select i1 %c2, i64 %d2s, i64 %d3
  %s4a = or i64 %s3, 2
  %s4 = select i1 %c2, i64 %s4a, i64 %s3
  %c1 = icmp sge i64 %d4v, 0
  %d1s = shl i64 %d4v, 1
  %dn = select i1 %c1, i64 %d1s, i64 %d4v
  %s5a = or i64 %s4, 1
  %s = select i1 %c1, i64 %s5a, i64 %s4
  %hi.sh = shl i64 %hi, %s
  %lo.shr1 = lshr i64 %lo, 1
  %s.inv = xor i64 %s, 63
  %lo.top = lshr i64 %lo.shr1, %s.inv
  %un64 = or i64 %hi.sh, %lo.top
  %un10 = shl i64 %lo, %s
  %vn1 = lshr i64 %dn, 32
  %vn0 = and i64 %dn, 4294967295
  %un1 = lshr i64 %un10, 32
  %un0 = and i64 %un10, 4294967295
  %q1.init = udiv i64 %un64, %vn1
  %q1.mul = mul i64 %q1.init, %vn1
  %r1.init = sub i64 %un64, %q1.mul
  br label %adj1
adj1:
  %q1 = phi i64 [ %q1.init, %wide ], [ %q1.dec, %adj1.step ]
  %r1 = phi i64 [ %r1.init, %wide ], [ %r1.inc, %adj1.step ]
  %q1.big = icmp uge i64 %q1, 4294967296
  %q1.v0 = mul i64 %q1, %vn0
  %r1.sh = shl i64 %r1, 32
  %r1.u1 = or i64 %r1.sh, %un1
  %q1.over = icmp ugt i64 %q1.v0, %r1.u1
  %q1.bad = or i1 %q1.big, %q1.over
  br i1 %q1.bad, label %adj1.step, label %q0.start, !prof !{!\"branch_weights\", i32 1, i32 20}
adj1.step:
  %q1.dec = sub i64 %q1, 1
  %r1.inc = add i64 %r1, %vn1
  %r1.lt = icmp ult i64 %r1.inc, 4294967296
  br i1 %r1.lt, label %adj1, label %q0.start
q0.start:
  %q1.fin = phi i64 [ %q1, %adj1 ], [ %q1.dec, %adj1.step ]
  %un64.sh = shl i64 %un64, 32
  %un64.u1 = or i64 %un64.sh, %un1
  %q1.dn = mul i64 %q1.fin, %dn
  %un21 = sub i64 %un64.u1, %q1.dn
  %q0.init = udiv i64 %un21, %vn1
  %q0.mul = mul i64 %q0.init, %vn1
  %r0.init = sub i64 %un21, %q0.mul
  br label %adj0
adj0:
  %q0 = phi i64 [ %q0.init, %q0.start ], [ %q0.dec, %adj0.step ]
  %r0 = phi i64 [ %r0.init, %q0.start ], [ %r0.inc, %adj0.step ]
  %q0.big = icmp uge i64 %q0, 4294967296
  %q0.v0 = mul i64 %q0, %vn0
  %r0.sh = shl i64 %r0, 32
  %r0.u0 = or i64 %r0.sh, %un0
  %q0.over = icmp ugt i64 %q0.v0, %r0.u0
  %q0.bad = or i1 %q0.big, %q0.over
  br i1 %q0.bad, label %adj0.step, label %exit, !prof !{!\"branch_weights\", i32 1, i32 20}
adj0.step:
  %q0.dec = sub i64 %q0, 1
  %r0.inc = add i64 %r0, %vn1
  %r0.lt = icmp ult i64 %r0.inc, 4294967296
  br i1 %r0.lt, label %adj0, label %exit
exit:
  %q0.fin = phi i64 [ %q0, %adj0 ], [ %q0.dec, %adj0.step ]
  %q1.sh = shl i64 %q1.fin, 32
  %q = or i64 %q1.sh, %q0.fin
  %un21.sh = shl i64 %un21, 32
  %un21.u0 = or i64 %un21.sh, %un0
  %q0.dn = mul i64 %q0.fin, %dn
  %rn = sub i64 %un21.u0, %q0.dn
  %rem = lshr i64 %rn, %s
  %e0 = insertvalue { i64, i64, i1 } { i64 0, i64 0, i1 false }, i64 %q, 0
  %e1 = insertvalue { i64, i64, i1 } %e0, i64 %rem, 1
  ret { i64, i64, i1 } %e1
}
";

/// `{q, r, fault} = (hi:lo) / d` (signed 128 / 64, truncating). The remainder has the sign of the
/// dividend; `fault` is set for `d == 0` or a quotient outside the i64 range.
pub(in crate::lift) const SDIV128_IR: &str = "\
define internal { i64, i64, i1 } @__playgta6_sdiv128(i64 %hi, i64 %lo, i64 %d) unnamed_addr nounwind readnone willreturn #0 {
entry:
  %sign = ashr i64 %lo, 63
  %narrow = icmp eq i64 %hi, %sign
  %nz = icmp ne i64 %d, 0
  %is_min = icmp eq i64 %lo, -9223372036854775808
  %is_neg1 = icmp eq i64 %d, -1
  %ov = and i1 %is_min, %is_neg1
  %not_ov = xor i1 %ov, true
  %ok0 = and i1 %narrow, %nz
  %fast_ok = and i1 %ok0, %not_ov
  br i1 %fast_ok, label %fast, label %slow, !prof !{!\"branch_weights\", i32 2000, i32 1}
fast:
  %fq = sdiv i64 %lo, %d
  %fr = srem i64 %lo, %d
  %f0 = insertvalue { i64, i64, i1 } { i64 0, i64 0, i1 false }, i64 %fq, 0
  %f1 = insertvalue { i64, i64, i1 } %f0, i64 %fr, 1
  ret { i64, i64, i1 } %f1
slow:
  %nneg = icmp slt i64 %hi, 0
  %dneg = icmp slt i64 %d, 0
  %lo.neg = sub i64 0, %lo
  %lo.zero = icmp eq i64 %lo, 0
  %hi.not = xor i64 %hi, -1
  %hi.inc = zext i1 %lo.zero to i64
  %hi.neg = add i64 %hi.not, %hi.inc
  %ahi = select i1 %nneg, i64 %hi.neg, i64 %hi
  %alo = select i1 %nneg, i64 %lo.neg, i64 %lo
  %d.neg = sub i64 0, %d
  %ad = select i1 %dneg, i64 %d.neg, i64 %d
  %u = call { i64, i64, i1 } @__playgta6_udiv128(i64 %ahi, i64 %alo, i64 %ad)
  %uq = extractvalue { i64, i64, i1 } %u, 0
  %ur = extractvalue { i64, i64, i1 } %u, 1
  %ufault = extractvalue { i64, i64, i1 } %u, 2
  %qneg = xor i1 %nneg, %dneg
  %limit = select i1 %qneg, i64 -9223372036854775808, i64 9223372036854775807
  %range = icmp ugt i64 %uq, %limit
  %fault = or i1 %ufault, %range
  %q.neg = sub i64 0, %uq
  %q = select i1 %qneg, i64 %q.neg, i64 %uq
  %r.neg = sub i64 0, %ur
  %r = select i1 %nneg, i64 %r.neg, i64 %ur
  %s0 = insertvalue { i64, i64, i1 } poison, i64 %q, 0
  %s1 = insertvalue { i64, i64, i1 } %s0, i64 %r, 1
  %s2 = insertvalue { i64, i64, i1 } %s1, i1 %fault, 2
  ret { i64, i64, i1 } %s2
}
";
