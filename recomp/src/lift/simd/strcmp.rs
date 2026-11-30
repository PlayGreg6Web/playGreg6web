//! SSE4.2 string compares `pcmpistri/pcmpistrm/pcmpestri/pcmpestrm` (also VEX): all sixteen
//! format/aggregation/polarity combinations of the immediate through one helper
//! (`__playgta6_pcmpstr`, see [`helpers::PCMPSTR_IR`](super::helpers::PCMPSTR_IR)) that follows the
//! Intel SDM pseudo code, including the invalid-element rules and the flags (CF = result is
//! non-zero, ZF = second operand shorter than 16/8 elements, SF = first operand shorter, OF =
//! result bit 0; AF and PF are cleared).

use iced_x86::{Code, Instruction, Mnemonic};

use super::super::integer::{RAX, RCX, RDX};
use super::super::{Flag, FunctionLifter, R, parse_const};
use super::{Elem, Intr, Ty, same_reg};
use crate::lift::{BitIntrinsic, Support};

/// Whether [`FunctionLifter::lift_strcmp`] handles `m`.
pub(super) fn is_strcmp_supported(m: Mnemonic) -> bool {
    use Mnemonic as M;
    matches!(
        m,
        M::Pcmpistri
            | M::Vpcmpistri
            | M::Pcmpistrm
            | M::Vpcmpistrm
            | M::Pcmpestri
            | M::Pcmpestri64
            | M::Vpcmpestri
            | M::Vpcmpestri64
            | M::Pcmpestrm
            | M::Pcmpestrm64
            | M::Vpcmpestrm
            | M::Vpcmpestrm64
    )
}

impl FunctionLifter<'_> {
    pub(super) fn lift_strcmp(&mut self, ins: &Instruction, vex: bool) -> R<bool> {
        use Mnemonic as M;
        let m = ins.mnemonic();
        if !is_strcmp_supported(m) {
            return Ok(false);
        }
        let explicit = matches!(
            m,
            M::Pcmpestri
                | M::Pcmpestri64
                | M::Vpcmpestri
                | M::Vpcmpestri64
                | M::Pcmpestrm
                | M::Pcmpestrm64
                | M::Vpcmpestrm
                | M::Vpcmpestrm64
        );
        let index_form = matches!(
            m,
            M::Pcmpistri
                | M::Vpcmpistri
                | M::Pcmpestri
                | M::Pcmpestri64
                | M::Vpcmpestri
                | M::Vpcmpestri64
        );
        let imm = Self::imm8(ins)?;
        let n: u32 = if imm & 1 != 0 { 8 } else { 16 };
        let agg = (imm >> 2) & 3;
        let pol = (imm >> 4) & 3;
        let wide_len = explicit
            && matches!(
                ins.code(),
                Code::Pcmpestri64_xmm_xmmm128_imm8
                    | Code::Pcmpestrm64_xmm_xmmm128_imm8
                    | Code::VEX_Vpcmpestri64_xmm_xmmm128_imm8
                    | Code::VEX_Vpcmpestrm64_xmm_xmmm128_imm8
            );
        let res = if agg == 2 {
            // Inline SIMD128 fast path for `EqualEach` (`strcmp`/`strncmp`/`memcmp`): zero stack
            // allocas, zero call overhead, straight-line `i8x16`/`i16x8` eq + bitmask (~20 Wasm ops).
            self.strcmp_equal_each(ins, explicit, wide_len, imm & 1 != 0, pol)?
        } else {
            let a = self.v128(ins, 0, Elem::I64)?;
            let b = self.v128(ins, 1, Elem::I64)?;
            let (la, lb) = if explicit {
                let la = self.strcmp_explicit_raw(RAX, wide_len)?;
                let lb = self.strcmp_explicit_raw(RDX, wide_len)?;
                (la, lb)
            } else {
                ("0".to_string(), "0".to_string())
            };
            self.use_helper(Intr::PcmpStr);
            let r = self.val(&format!(
                "call {{ i32, i32 }} @__playgta6_pcmpstr(i32 {imm}, <2 x i64> {a}, <2 x i64> {b}, \
                 i64 {la}, i64 {lb}, i1 {})",
                !explicit
            ));
            let res = self.val(&format!("extractvalue {{ i32, i32 }} {r}, 0"));
            let any_flag = [Flag::Cf, Flag::Zf, Flag::Sf, Flag::Of]
                .into_iter()
                .any(|f| self.flag_live(f));
            if any_flag {
                let flags = self.val(&format!("extractvalue {{ i32, i32 }} {r}, 1"));
                for (flag, bit) in [(Flag::Cf, 0), (Flag::Zf, 1), (Flag::Sf, 2), (Flag::Of, 3)] {
                    if self.flag_live(flag) {
                        let sh = if bit == 0 {
                            flags.clone()
                        } else {
                            self.val(&format!("lshr i32 {flags}, {bit}"))
                        };
                        let t = self.val(&format!("trunc i32 {sh} to i1"));
                        self.set_flag(flag, &t);
                    }
                }
            }
            self.set_flag(Flag::Af, "false");
            self.set_flag(Flag::Pf, "false");
            res
        };
        if index_form {
            // Index of the least (or most) significant set bit of IntRes2, `n` when it is zero.
            let idx = if let Some(c) = parse_const(&res, 32) {
                let c32 = c as u32;
                let v = if c32 == 0 {
                    n
                } else if imm & 0x40 == 0 {
                    c32.trailing_zeros()
                } else {
                    31 - c32.leading_zeros()
                };
                v.to_string()
            } else if imm & 0x40 == 0 {
                let with_sentinel = self.val(&format!("or i32 {res}, {}", 1u32 << n));
                self.support
                    .insert(Support::BitIntrinsic(BitIntrinsic::Cttz, 32));
                self.val(&format!(
                    "call i32 @llvm.cttz.i32(i32 {with_sentinel}, i1 true)"
                ))
            } else {
                self.support
                    .insert(Support::BitIntrinsic(BitIntrinsic::Ctlz, 32));
                let lz = self.val(&format!("call i32 @llvm.ctlz.i32(i32 {res}, i1 false)"));
                let top = self.val(&format!("sub i32 31, {lz}"));
                let zero = self.val(&format!("icmp eq i32 {res}, 0"));
                self.val(&format!("select i1 {zero}, i32 {n}, i32 {top}"))
            };
            let wide = self.val(&format!("zext i32 {idx} to i64"));
            self.store_gpr(RCX, &wide)?;
        } else {
            let mask = if imm & 0x40 == 0 {
                let lo = self.val(&format!("zext i32 {res} to i64"));
                self.insert("zeroinitializer", Elem::I64, &lo, 0)
            } else if n == 16 {
                // Vectorized bit-to-byte mask expansion (5 Wasm SIMD128 ops vs ~125 scalarized
                // ops from `bitcast i16 to <16 x i1>; sext`, zero `__stack_pointer` touch).
                let bits = self.val(&format!("trunc i32 {res} to i16"));
                let sp = self.splat_value(&bits, Elem::I16);
                let b16 = self.cast(&sp, Ty::v(Elem::I16), Ty::v(Elem::I8));
                let bytes = self.shuffle(
                    &b16,
                    "poison",
                    Elem::I8,
                    &[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
                );
                let m = self.val(&format!(
                    "and <16 x i8> {bytes}, <i8 1, i8 2, i8 4, i8 8, i8 16, i8 32, i8 64, i8 -128, \
                     i8 1, i8 2, i8 4, i8 8, i8 16, i8 32, i8 64, i8 -128>"
                ));
                let c = self.val(&format!("icmp ne <16 x i8> {m}, zeroinitializer"));
                let e = self.val(&format!("sext <16 x i1> {c} to <16 x i8>"));
                self.cast(&e, Ty::v(Elem::I8), Ty::v(Elem::I64))
            } else {
                // Vectorized bit-to-word mask expansion (3 Wasm SIMD128 ops).
                let bits = self.val(&format!("trunc i32 {res} to i16"));
                let sp = self.splat_value(&bits, Elem::I16);
                let m = self.val(&format!(
                    "and <8 x i16> {sp}, <i16 1, i16 2, i16 4, i16 8, i16 16, i16 32, i16 64, i16 128>"
                ));
                let c = self.val(&format!("icmp ne <8 x i16> {m}, zeroinitializer"));
                let e = self.val(&format!("sext <8 x i1> {c} to <8 x i16>"));
                self.cast(&e, Ty::v(Elem::I16), Ty::v(Elem::I64))
            };
            self.xset_half(iced_x86::Register::XMM0, 0, &mask, Elem::I64)?;
            if vex {
                self.xset_half(iced_x86::Register::YMM0, 1, "zeroinitializer", Elem::I64)?;
            }
        }
        Ok(true)
    }

    fn strcmp_explicit_raw(&mut self, reg: usize, wide: bool) -> R<String> {
        let v = self.load_gpr(reg)?;
        Ok(if wide {
            v
        } else {
            let t = self.val(&format!("trunc i64 {v} to i32"));
            self.val(&format!("sext i32 {t} to i64"))
        })
    }

    fn strcmp_explicit_len(&mut self, reg: usize, wide: bool, n: u32) -> R<String> {
        let raw = self.strcmp_explicit_raw(reg, wide)?;
        if let Some(c) = parse_const(&raw, 64) {
            return Ok((c as i64).unsigned_abs().min(u64::from(n)).to_string());
        }
        let neg = self.val(&format!("icmp slt i64 {raw}, 0"));
        let negated = self.val(&format!("sub i64 0, {raw}"));
        let abs = self.val(&format!("select i1 {neg}, i64 {negated}, i64 {raw}"));
        let big = self.val(&format!("icmp ugt i64 {abs}, {n}"));
        let clamped = self.val(&format!("select i1 {big}, i64 {n}, i64 {abs}"));
        Ok(self.val(&format!("trunc i64 {clamped} to i32")))
    }

    fn strcmp_implicit_len(&mut self, v: &str, e: Elem) -> String {
        if v == "zeroinitializer" {
            return "0".to_string();
        }
        let n = e.lanes();
        let vt = Ty::v(e).ir();
        let z = self.val(&format!("icmp eq {vt} {v}, zeroinitializer"));
        let zm = self.val(&format!("sext <{n} x i1> {z} to {vt}"));
        let zbm = self.intr(Intr::Bitmask, Ty::v(e), &[&zm]);
        let with_sent = self.val(&format!("or i32 {zbm}, {}", 1u32 << n));
        self.support
            .insert(Support::BitIntrinsic(BitIntrinsic::Cttz, 32));
        self.val(&format!(
            "call i32 @llvm.cttz.i32(i32 {with_sent}, i1 true)"
        ))
    }

    /// Straight-line inline SIMD128 lowering for `EqualEach` (`agg == 2`: `strcmp`/`strncmp`/
    /// `memcmp`), matching Intel SDM bit-for-bit across all polarities, lengths, and flags.
    fn strcmp_equal_each(
        &mut self,
        ins: &Instruction,
        explicit: bool,
        wide_len: bool,
        is_word: bool,
        pol: u32,
    ) -> R<String> {
        let e = if is_word { Elem::I16 } else { Elem::I8 };
        let n = e.lanes();
        let all_mask = (1u32 << n) - 1;
        let vt = Ty::v(e).ir();
        let same = same_reg(ins, 0, 1);
        let a = self.v128(ins, 0, e)?;
        let b = if same {
            a.clone()
        } else {
            self.v128(ins, 1, e)?
        };
        let want_cf = self.flag_live(Flag::Cf);
        let want_zf = self.flag_live(Flag::Zf);
        let want_sf = self.flag_live(Flag::Sf);
        let want_of = self.flag_live(Flag::Of);

        let (la, lb, res) = if !explicit && same {
            // `a == b` and implicit lengths => `la == lb` and `IntRes1 == all_mask`.
            let need_len = pol == 3 || want_zf || want_sf;
            let len = if need_len {
                self.strcmp_implicit_len(&a, e)
            } else {
                String::new()
            };
            let res = match pol {
                0 | 2 => all_mask.to_string(),
                1 => "0".to_string(),
                _ => {
                    let sh = self.val(&format!("shl i32 1, {len}"));
                    let vb = self.val(&format!("sub i32 {sh}, 1"));
                    self.val(&format!("xor i32 {all_mask}, {vb}"))
                }
            };
            (len.clone(), len, res)
        } else {
            let (la, lb) = if explicit {
                (
                    self.strcmp_explicit_len(RAX, wide_len, n)?,
                    self.strcmp_explicit_len(RDX, wide_len, n)?,
                )
            } else {
                (
                    self.strcmp_implicit_len(&a, e),
                    self.strcmp_implicit_len(&b, e),
                )
            };
            let sha = self.val(&format!("shl i32 1, {la}"));
            let va = self.val(&format!("sub i32 {sha}, 1"));
            let shb = self.val(&format!("shl i32 1, {lb}"));
            let vb = self.val(&format!("sub i32 {shb}, 1"));
            let int_res1 = if same {
                let diff = self.val(&format!("xor i32 {va}, {vb}"));
                self.val(&format!("xor i32 {diff}, {all_mask}"))
            } else {
                let eq = self.val(&format!("icmp eq {vt} {a}, {b}"));
                let eqm = self.val(&format!("sext <{n} x i1> {eq} to {vt}"));
                let eq_mask = self.intr(Intr::Bitmask, Ty::v(e), &[&eqm]);
                let both_valid = self.val(&format!("and i32 {va}, {vb}"));
                let eq_valid = self.val(&format!("and i32 {eq_mask}, {both_valid}"));
                let either_valid = self.val(&format!("or i32 {va}, {vb}"));
                let both_invalid = self.val(&format!("xor i32 {either_valid}, {all_mask}"));
                self.val(&format!("or i32 {eq_valid}, {both_invalid}"))
            };
            let res = match pol {
                0 | 2 => int_res1,
                1 => self.val(&format!("xor i32 {int_res1}, {all_mask}")),
                _ => self.val(&format!("xor i32 {int_res1}, {vb}")),
            };
            (la, lb, res)
        };

        if want_cf {
            let cf = self.val(&format!("icmp ne i32 {res}, 0"));
            self.set_flag(Flag::Cf, &cf);
        }
        if want_zf {
            let zf = self.val(&format!("icmp ult i32 {lb}, {n}"));
            self.set_flag(Flag::Zf, &zf);
        }
        if want_sf {
            let sf = self.val(&format!("icmp ult i32 {la}, {n}"));
            self.set_flag(Flag::Sf, &sf);
        }
        if want_of {
            let of = self.val(&format!("trunc i32 {res} to i1"));
            self.set_flag(Flag::Of, &of);
        }
        self.set_flag(Flag::Af, "false");
        self.set_flag(Flag::Pf, "false");
        Ok(res)
    }
}
