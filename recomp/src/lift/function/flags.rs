//! Arithmetic flag slots (`CF`/`PF`/`AF`/`ZF`/`SF`/`OF`), flag-fusion metadata (`FlagSource`),
//! direct condition fusion (`try_fused_condition`), and x86 condition-code evaluation.

use iced_x86::ConditionCode;

use crate::lift::Support;

use super::{Flag, FunctionLifter, R, imm, mask, parse_const, sign_extend_u64, ty, unsupported};

/// High-level origin of the current block's live arithmetic flags, used to fuse
/// `cmp`/`test`/ALU/shift/bit-scan -> `jcc`/`setcc`/`cmovcc` into a single direct `icmp`
/// instead of materializing and combining individual flag slots.
#[derive(Clone, PartialEq, Eq)]
pub(in crate::lift) enum FlagSource {
    /// Constant zero flags (`xor r, r`, `sub r, r`, `cmp r, r`): `CF=0, OF=0, ZF=1, SF=0, PF=1`;
    /// all 16 x86 CCs lower to a boolean constant.
    ConstZero,
    /// `a - b` (`cmp`, `sub`, `neg`): all 10 relational CCs plus `s`/`ns` lower directly;
    /// when `b` is a lift-time constant (or `a == "0"` for `neg`), `o`/`no` also fuse to 1 `icmp`.
    Compare {
        a: String,
        b: String,
        diff: Option<String>,
        bits: u32,
    },
    /// Logical result (`test`, `and`, `or`, `xor`, `andn`): `CF = 0, OF = 0`, `ZF`/`SF` from
    /// `result`; all non-parity CCs lower directly to a constant or one `icmp <pred> result, 0`.
    LogicZero { result: String, bits: u32 },
    /// `add a, b` (`result = a + b`): `e`/`ne`/`s`/`ns` test `result` vs 0; `b`/`ae` test
    /// `result <u a` / `result >=u a`. When `b_const` is `Some(c)`, all 14 non-parity CCs
    /// (including `be`/`a`/`l`/`ge`/`le`/`g`/`o`/`no`) fuse to a single `icmp` or constant.
    Add {
        a: String,
        b_const: Option<u64>,
        result: String,
        bits: u32,
    },
    /// Immediate shift (`shl`/`shr`/`sar`, 32/64-bit `shld`/`shrd`, `1 <= c < bits`):
    /// `e`/`ne`/`s`/`ns` test `result` vs 0; `b`/`ae` test bit `cf_bit` of `src`.
    /// When `of_zero` is true (`sar`), `o`/`no`/`l`/`ge`/`le`/`g` also fuse directly.
    ShiftImm {
        result: String,
        src: String,
        cf_bit: u32,
        of_zero: bool,
        bits: u32,
    },
    /// Result (`adc`, `sbb`, overshifted imm `shl`/`shr`/`sar`, 16-bit `shld`/`shrd`):
    /// `e`/`ne`/`s`/`ns` lower directly to `icmp eq/ne/slt/sge result, 0`; when `of_zero` is
    /// true (overshifted imm `sar`), `o`/`no`/`l`/`ge`/`le`/`g` also fuse directly.
    ResultZeroSign {
        result: String,
        of_zero: bool,
        bits: u32,
    },
    /// Same-register `sbb r, r` (`-CF`): `CF=SF=AF=cf, ZF=!cf, OF=0, PF=1`; all 16 CCs fuse.
    SbbSelf { cf: String },
    /// `blsi` (`r = s & -s`): `OF=0`, `CF=(r!=0)`, `ZF=(r==0)`, `SF=msb(r)`.
    Blsi { result: String, bits: u32 },
    /// `blsr` (`r = s & (s - 1)`): `OF=0`, `CF=(src==0)`, `ZF=(r==0)`, `SF=msb(r)`.
    Blsr {
        src: String,
        result: String,
        bits: u32,
    },
    /// `blsmsk` (`r = s ^ (s - 1)`): `OF=0`, `ZF=0`, `CF=(src==0)`, `SF=msb(r)`.
    Blsmsk {
        src: String,
        result: String,
        bits: u32,
    },
    /// `bzhi`: `OF=0`, `ZF=(result==0)`, `SF=msb(result)`, `CF = cf_const.unwrap_or(n >= bits)`.
    Bzhi {
        result: String,
        n: Option<String>,
        cf_const: Option<bool>,
        bits: u32,
    },
    /// `dec a` (`result = a - 1`, preserving `CF`): `e`/`ne`/`s`/`ns` test `result` vs 0;
    /// `l`/`ge`/`le`/`g` test `a` vs 1; `o`/`no` test `a` vs `INT_MIN`.
    Dec {
        a: String,
        result: String,
        bits: u32,
    },
    /// `inc a` (`result = a + 1`, preserving `CF`): `e`/`ne`/`s`/`ns` test `result` vs 0;
    /// `l`/`ge`/`le`/`g` test `a` vs -1; `o`/`no` test `result` vs `INT_MIN`.
    Inc {
        a: String,
        result: String,
        bits: u32,
    },
    /// `ZF = (val == 0)` (`bextr`): `e`/`ne` test `val` vs 0.
    ZeroOnly { val: String, bits: u32 },
    /// `popcnt`: `ZF = (val == 0)` and `CF=OF=SF=AF=PF=0`; all 16 x86 CCs fuse directly.
    ZeroClearRest { val: String, bits: u32 },
    /// Precomputed `ZF = is_zero` (`bsf`, `bsr`, constant-zero `bextr`): `e` uses `is_zero`, `ne` negates it.
    ZeroBit { is_zero: String },
    /// `tzcnt`/`lzcnt`: `CF = (src == 0)`, `ZF = (lsb/msb(src) == 1)` (`lzcnt` also fuses `be`/`a`).
    BitCount {
        src: String,
        is_tzcnt: bool,
        bits: u32,
    },
    /// Precomputed `CF = cf` (`bt`/`bts`/`btr`/`btc` when CF is also live): `b` uses `cf`, `ae` negates it.
    CarryBit { cf: String },
    /// Lazy `CF = ((val & mask) != 0)` (`bts`/`btr`/`btc` with dynamic bit mask).
    BitTest {
        val: String,
        mask: String,
        bits: u32,
    },
    /// Lazy `CF = ((val >> index) & 1) != 0` (`bt` register with masked dynamic `index < bits`).
    BitTestShift {
        val: String,
        index: String,
        bits: u32,
    },
    /// Lazy `CF = ((val >> bit) & 1) != 0` (`bt*` with known bit index or imm `rol`/`ror`).
    BitTestBit { val: String, bit: u32, bits: u32 },
    /// `(v)(u)comis{s,d}` (`ZF/PF/CF = 111` unordered, `000` >, `001` <, `100` ==; `OF=SF=AF=0`):
    /// every x86 condition code lowers directly to a single `fcmp` or boolean constant.
    FloatCompare {
        a: String,
        b: String,
        scalar_ty: &'static str,
    },
    /// `(v)ptest` (`sign == None`) and `vtestp{s,d}` (`sign == Some(I32|I64)`):
    /// `ZF = (a & b) == 0`, `CF = (~a & b) == 0` (`CF = 1` when `same`), `OF=SF=AF=PF=0`.
    /// All 16 x86 CCs fuse directly without storing dead flag allocas or negating `icmp`.
    VecTest {
        a_lo: String,
        a_hi: Option<String>,
        b_lo: String,
        b_hi: Option<String>,
        sign: Option<super::simd::Elem>,
        same: bool,
    },
}

impl FunctionLifter<'_> {
    // ----- flags ---------------------------------------------------------------------------------

    /// False when the current instruction's value of `flag` is dead (see [`Self::dead_flags`]).
    pub(super) fn flag_live(&self, flag: Flag) -> bool {
        self.dead_flags & (1 << flag as usize) == 0
    }

    pub(super) fn set_flag(&mut self, flag: Flag, value: &str) {
        debug_assert!(self.flags[flag as usize], "flag {flag:?} was not tracked");
        self.known.flag_source = None;
        if !self.flag_live(flag) {
            return;
        }
        self.emit(&format!("store i1 {value}, ptr {}", flag.slot()));
        self.known.flags[flag as usize] = Some(value.to_string());
    }

    pub(super) fn get_flag(&mut self, flag: Flag) -> String {
        debug_assert!(self.flags[flag as usize], "flag {flag:?} was not tracked");
        self.load_flag(flag)
    }

    /// The flag's alloca value, forwarded from [`Self::known`] when the block already has it.
    pub(super) fn load_flag(&mut self, flag: Flag) -> String {
        if let Some(v) = &self.known.flags[flag as usize] {
            return v.clone();
        }
        let v = self.val(&format!("load i1, ptr {}", flag.slot()));
        self.known.flags[flag as usize] = Some(v.clone());
        v
    }

    pub(super) fn msb(&mut self, v: &str, bits: u32) -> String {
        if let Some(c) = parse_const(v, bits) {
            return if (c >> (bits - 1)) & 1 != 0 {
                "true"
            } else {
                "false"
            }
            .to_string();
        }
        self.val(&format!("icmp slt i{bits} {v}, 0"))
    }

    /// PF: set when the low byte of the result has an even number of 1 bits.
    pub(super) fn parity(&mut self, r: &str, bits: u32) -> String {
        if let Some(c) = parse_const(r, bits) {
            return if ((c as u8).count_ones() & 1) == 0 {
                "true"
            } else {
                "false"
            }
            .to_string();
        }
        let low = if bits == 8 {
            r.to_string()
        } else {
            self.val(&format!("trunc i{bits} {r} to i8"))
        };
        self.support.insert(Support::Ctpop8);
        let count = self.val(&format!("call i8 @llvm.ctpop.i8(i8 {low})"));
        let odd = self.val(&format!("trunc i8 {count} to i1"));
        self.val(&format!("xor i1 {odd}, true"))
    }

    /// AF: carry/borrow out of bit 3, `((a ^ b ^ r) & 0x10) != 0`.
    pub(super) fn aux_flag(&mut self, a: &str, b: &str, r: &str, bits: u32) -> String {
        let t = ty(bits);
        let x = self.val(&format!("xor {t} {a}, {b}"));
        let x = self.val(&format!("xor {t} {x}, {r}"));
        let x = self.val(&format!("and {t} {x}, 16"));
        self.val(&format!("icmp ne {t} {x}, 0"))
    }

    /// Computes and stores the live ones of ZF, SF and PF of `r`.
    pub(super) fn set_zsp(&mut self, r: &str, bits: u32) {
        if self.flag_live(Flag::Zf) {
            let zf = self.val(&format!("icmp eq i{bits} {r}, 0"));
            self.set_flag(Flag::Zf, &zf);
        }
        if self.flag_live(Flag::Sf) {
            let sf = self.msb(r, bits);
            self.set_flag(Flag::Sf, &sf);
        }
        if self.flag_live(Flag::Pf) {
            let pf = self.parity(r, bits);
            self.set_flag(Flag::Pf, &pf);
        }
    }

    /// Signed overflow (`OF`, or `!OF` when `negate`) of `a + c` for a constant `c`, as a single
    /// `icmp` (or constant when `c == 0`).
    pub(super) fn const_add_of(&mut self, a: &str, c: u64, bits: u32, negate: bool) -> String {
        let c = c & mask(bits);
        if c == 0 {
            return if negate { "true" } else { "false" }.to_string();
        }
        let t = ty(bits);
        let min_u = 1u64 << (bits - 1);
        let cs = sign_extend_u64(c, bits) as i64;
        let min_s = sign_extend_u64(min_u, bits) as i64;
        let max_s = (min_u - 1) as i64;
        if cs > 0 {
            let bound = imm(max_s.wrapping_sub(cs) as u64, bits);
            let pred = if negate { "sle" } else { "sgt" };
            self.val(&format!("icmp {pred} {t} {a}, {bound}"))
        } else {
            let bound = imm(min_s.wrapping_sub(cs) as u64, bits);
            let pred = if negate { "sge" } else { "slt" };
            self.val(&format!("icmp {pred} {t} {a}, {bound}"))
        }
    }

    /// Signed overflow (`OF`, or `!OF` when `negate`) of `a - c` for a constant `c`, as a single
    /// `icmp` (or constant when `c == 0`).
    pub(super) fn const_sub_of(&mut self, a: &str, c: u64, bits: u32, negate: bool) -> String {
        let c = c & mask(bits);
        if c == 0 {
            return if negate { "true" } else { "false" }.to_string();
        }
        let t = ty(bits);
        let min_u = 1u64 << (bits - 1);
        let cs = sign_extend_u64(c, bits) as i64;
        let min_s = sign_extend_u64(min_u, bits) as i64;
        let max_s = (min_u - 1) as i64;
        if c == min_u {
            let pred = if negate { "slt" } else { "sge" };
            self.val(&format!("icmp {pred} {t} {a}, 0"))
        } else if cs > 0 {
            let bound = imm(min_s.wrapping_add(cs) as u64, bits);
            let pred = if negate { "sge" } else { "slt" };
            self.val(&format!("icmp {pred} {t} {a}, {bound}"))
        } else {
            let bound = imm(max_s.wrapping_add(cs) as u64, bits);
            let pred = if negate { "sle" } else { "sgt" };
            self.val(&format!("icmp {pred} {t} {a}, {bound}"))
        }
    }

    /// Auxiliary carry (`AF`) of `a + c` (no carry-in) for constant `c`: `"false"` when
    /// `(c & 0xF) == 0`, otherwise `(a & 0xF) >= 16 - (c & 0xF)`.
    pub(super) fn const_add_af(&mut self, a: &str, c: u64, bits: u32) -> String {
        let clo = c & 0xF;
        if clo == 0 {
            return "false".to_string();
        }
        let t = ty(bits);
        let low = self.val(&format!("and {t} {a}, 15"));
        let threshold = 16 - clo;
        if threshold == 15 {
            self.val(&format!("icmp eq {t} {low}, 15"))
        } else {
            self.val(&format!("icmp uge {t} {low}, {threshold}"))
        }
    }

    /// Auxiliary borrow (`AF`) of `a - c` (no borrow-in) for constant `c`: `"false"` when
    /// `(c & 0xF) == 0`, otherwise `(a & 0xF) < (c & 0xF)`.
    pub(super) fn const_sub_af(&mut self, a: &str, c: u64, bits: u32) -> String {
        let clo = c & 0xF;
        if clo == 0 {
            return "false".to_string();
        }
        let t = ty(bits);
        let low = self.val(&format!("and {t} {a}, 15"));
        if clo == 1 {
            self.val(&format!("icmp eq {t} {low}, 0"))
        } else {
            self.val(&format!("icmp ult {t} {low}, {clo}"))
        }
    }

    /// Computes and stores OF and AF of `r = a + b` (or `a - b` when `sub`) without carry-in,
    /// using single-`icmp` / constant formulas when an operand is a lift-time constant.
    pub(super) fn set_of_af_no_carry(
        &mut self,
        a: &str,
        b: &str,
        r: Option<&str>,
        bits: u32,
        sub: bool,
    ) {
        let const_rhs = if !sub {
            parse_const(b, bits)
                .map(|c| (a, c))
                .or_else(|| parse_const(a, bits).map(|c| (b, c)))
        } else {
            parse_const(b, bits).map(|c| (a, c))
        };
        if let Some((dyn_op, c)) = const_rhs {
            if self.flag_live(Flag::Of) {
                let of = if sub {
                    self.const_sub_of(dyn_op, c, bits, false)
                } else {
                    self.const_add_of(dyn_op, c, bits, false)
                };
                self.set_flag(Flag::Of, &of);
            }
            if self.flag_live(Flag::Af) {
                let af = if sub {
                    self.const_sub_af(dyn_op, c, bits)
                } else {
                    self.const_add_af(dyn_op, c, bits)
                };
                self.set_flag(Flag::Af, &af);
            }
            return;
        }
        if let Some(r) = r {
            self.set_of_af(a, b, r, bits, sub);
        }
    }

    /// Computes and stores OF and AF of `r = a + b` (or `a - b` when `sub`) when they are live.
    pub(super) fn set_of_af(&mut self, a: &str, b: &str, r: &str, bits: u32, sub: bool) {
        let t = ty(bits);
        if self.flag_live(Flag::Of) {
            let (x, y) = if sub {
                // OF: operands differ in sign and the result's sign differs from a.
                (
                    self.val(&format!("xor {t} {a}, {b}")),
                    self.val(&format!("xor {t} {a}, {r}")),
                )
            } else {
                // OF: both inputs differ in sign from the result.
                (
                    self.val(&format!("xor {t} {a}, {r}")),
                    self.val(&format!("xor {t} {b}, {r}")),
                )
            };
            let xy = self.val(&format!("and {t} {x}, {y}"));
            let of = self.msb(&xy, bits);
            self.set_flag(Flag::Of, &of);
        }
        if self.flag_live(Flag::Af) {
            let af = self.aux_flag(a, b, r, bits);
            self.set_flag(Flag::Af, &af);
        }
    }

    pub(super) fn negate_i1(&mut self, v: &str) -> String {
        match v {
            "true" => "false".to_string(),
            "false" => "true".to_string(),
            _ => self.val(&format!("xor i1 {v}, true")),
        }
    }

    pub(super) fn or_i1(&mut self, a: &str, b: &str) -> String {
        match (a, b) {
            ("true", _) | (_, "true") => "true".to_string(),
            ("false", x) | (x, "false") => x.to_string(),
            _ => self.val(&format!("or i1 {a}, {b}")),
        }
    }

    pub(super) fn xor_i1(&mut self, a: &str, b: &str) -> String {
        match (a, b) {
            ("false", x) | (x, "false") => x.to_string(),
            ("true", x) | (x, "true") => self.negate_i1(x),
            _ => self.val(&format!("xor i1 {a}, {b}")),
        }
    }

    /// Evaluates `cc` directly from the current block's [`FlagSource`] as a single `icmp` (or
    /// constant), avoiding flag-slot loads and boolean flag chains.
    fn try_fused_condition(&mut self, cc: ConditionCode) -> Option<String> {
        use ConditionCode as C;
        let src = self.known.flag_source.clone()?;
        match src {
            FlagSource::ConstZero => match cc {
                C::o | C::b | C::ne | C::a | C::s | C::np | C::l | C::g => {
                    Some("false".to_string())
                }
                C::no | C::ae | C::e | C::be | C::ns | C::p | C::ge | C::le => {
                    Some("true".to_string())
                }
                C::None => None,
            },
            FlagSource::Compare { a, b, diff, bits } => {
                let t = ty(bits);
                match cc {
                    C::e | C::ne => {
                        let pred = if cc == C::e { "eq" } else { "ne" };
                        let direct = format!("icmp {pred} {t} {a}, {b}");
                        if let Some(folded) = self.try_fold_val(&direct) {
                            Some(folded)
                        } else if let Some(prev) = self.cse.get(&direct) {
                            Some(prev.clone())
                        } else {
                            Some(match diff {
                                Some(r) => self.val(&format!("icmp {pred} {t} {r}, 0")),
                                None => self.val(&direct),
                            })
                        }
                    }
                    C::b => Some(if b == "0" {
                        "false".to_string()
                    } else {
                        self.val(&format!("icmp ult {t} {a}, {b}"))
                    }),
                    C::ae => Some(if b == "0" {
                        "true".to_string()
                    } else {
                        self.val(&format!("icmp uge {t} {a}, {b}"))
                    }),
                    C::be => Some(self.val(&format!("icmp ule {t} {a}, {b}"))),
                    C::a => Some(self.val(&format!("icmp ugt {t} {a}, {b}"))),
                    C::l => Some(self.val(&format!("icmp slt {t} {a}, {b}"))),
                    C::ge => Some(self.val(&format!("icmp sge {t} {a}, {b}"))),
                    C::le => Some(self.val(&format!("icmp sle {t} {a}, {b}"))),
                    C::g => Some(self.val(&format!("icmp sgt {t} {a}, {b}"))),
                    C::s => {
                        let r = diff.unwrap_or_else(|| self.val(&format!("sub {t} {a}, {b}")));
                        Some(self.val(&format!("icmp slt {t} {r}, 0")))
                    }
                    C::ns => {
                        let r = diff.unwrap_or_else(|| self.val(&format!("sub {t} {a}, {b}")));
                        Some(self.val(&format!("icmp sge {t} {r}, 0")))
                    }
                    C::o | C::no => {
                        let negate = cc == C::no;
                        if let Some(c) = parse_const(&b, bits) {
                            Some(self.const_sub_of(&a, c, bits, negate))
                        } else if a == "0" {
                            let min = imm(1u64 << (bits - 1), bits);
                            let pred = if negate { "ne" } else { "eq" };
                            Some(self.val(&format!("icmp {pred} {t} {b}, {min}")))
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
            FlagSource::LogicZero { result, bits } => {
                let t = ty(bits);
                match cc {
                    C::o | C::b => Some("false".to_string()),
                    C::no | C::ae => Some("true".to_string()),
                    C::e | C::be => Some(self.val(&format!("icmp eq {t} {result}, 0"))),
                    C::ne | C::a => Some(self.val(&format!("icmp ne {t} {result}, 0"))),
                    C::s | C::l => Some(self.val(&format!("icmp slt {t} {result}, 0"))),
                    C::ns | C::ge => Some(self.val(&format!("icmp sge {t} {result}, 0"))),
                    C::le => Some(self.val(&format!("icmp sle {t} {result}, 0"))),
                    C::g => Some(self.val(&format!("icmp sgt {t} {result}, 0"))),
                    _ => None,
                }
            }
            FlagSource::Add {
                a,
                b_const,
                result,
                bits,
            } => {
                let t = ty(bits);
                if let Some(c) = b_const {
                    let c = c & mask(bits);
                    if c == 0 {
                        return match cc {
                            C::o | C::b => Some("false".to_string()),
                            C::no | C::ae => Some("true".to_string()),
                            C::e | C::be => Some(self.val(&format!("icmp eq {t} {result}, 0"))),
                            C::ne | C::a => Some(self.val(&format!("icmp ne {t} {result}, 0"))),
                            C::s | C::l => Some(self.val(&format!("icmp slt {t} {result}, 0"))),
                            C::ns | C::ge => Some(self.val(&format!("icmp sge {t} {result}, 0"))),
                            C::le => Some(self.val(&format!("icmp sle {t} {result}, 0"))),
                            C::g => Some(self.val(&format!("icmp sgt {t} {result}, 0"))),
                            _ => None,
                        };
                    }
                    let min_u = 1u64 << (bits - 1);
                    let neg_c = imm(0u64.wrapping_sub(c) & mask(bits), bits);
                    match cc {
                        C::e => Some(self.val(&format!("icmp eq {t} {result}, 0"))),
                        C::ne => Some(self.val(&format!("icmp ne {t} {result}, 0"))),
                        C::s => Some(self.val(&format!("icmp slt {t} {result}, 0"))),
                        C::ns => Some(self.val(&format!("icmp sge {t} {result}, 0"))),
                        // For `c != 0`: `a + c == 0 (mod 2^N)` implies `a == -c != 0`, so `CF == 1`;
                        // hence `CF | ZF == CF == (a >=u -c)`.
                        C::b | C::be => Some(self.val(&format!("icmp uge {t} {a}, {neg_c}"))),
                        C::ae | C::a => Some(self.val(&format!("icmp ult {t} {a}, {neg_c}"))),
                        C::o => Some(self.const_add_of(&a, c, bits, false)),
                        C::no => Some(self.const_add_of(&a, c, bits, true)),
                        C::l | C::le if c == min_u => Some("true".to_string()),
                        C::ge | C::g if c == min_u => Some("false".to_string()),
                        C::l => Some(self.val(&format!("icmp slt {t} {a}, {neg_c}"))),
                        C::ge => Some(self.val(&format!("icmp sge {t} {a}, {neg_c}"))),
                        C::le => Some(self.val(&format!("icmp sle {t} {a}, {neg_c}"))),
                        C::g => Some(self.val(&format!("icmp sgt {t} {a}, {neg_c}"))),
                        _ => None,
                    }
                } else {
                    match cc {
                        C::e => Some(self.val(&format!("icmp eq {t} {result}, 0"))),
                        C::ne => Some(self.val(&format!("icmp ne {t} {result}, 0"))),
                        C::s => Some(self.val(&format!("icmp slt {t} {result}, 0"))),
                        C::ns => Some(self.val(&format!("icmp sge {t} {result}, 0"))),
                        C::b => Some(self.val(&format!("icmp ult {t} {result}, {a}"))),
                        C::ae => Some(self.val(&format!("icmp uge {t} {result}, {a}"))),
                        _ => None,
                    }
                }
            }
            FlagSource::ShiftImm {
                result,
                src,
                cf_bit,
                of_zero,
                bits,
            } => {
                let t = ty(bits);
                match cc {
                    C::e => Some(self.val(&format!("icmp eq {t} {result}, 0"))),
                    C::ne => Some(self.val(&format!("icmp ne {t} {result}, 0"))),
                    C::s => Some(self.val(&format!("icmp slt {t} {result}, 0"))),
                    C::ns => Some(self.val(&format!("icmp sge {t} {result}, 0"))),
                    C::o if of_zero => Some("false".to_string()),
                    C::no if of_zero => Some("true".to_string()),
                    C::l if of_zero => Some(self.val(&format!("icmp slt {t} {result}, 0"))),
                    C::ge if of_zero => Some(self.val(&format!("icmp sge {t} {result}, 0"))),
                    C::le if of_zero => Some(self.val(&format!("icmp sle {t} {result}, 0"))),
                    C::g if of_zero => Some(self.val(&format!("icmp sgt {t} {result}, 0"))),
                    C::b => Some(if cf_bit == 0 {
                        self.val(&format!("trunc {t} {src} to i1"))
                    } else if cf_bit == bits - 1 {
                        self.msb(&src, bits)
                    } else {
                        let m = imm(1u64 << cf_bit, bits);
                        let hit = self.val(&format!("and {t} {src}, {m}"));
                        self.val(&format!("icmp ne {t} {hit}, 0"))
                    }),
                    C::ae => Some(if cf_bit == bits - 1 {
                        self.val(&format!("icmp sge {t} {src}, 0"))
                    } else {
                        let m = imm(1u64 << cf_bit, bits);
                        let hit = self.val(&format!("and {t} {src}, {m}"));
                        self.val(&format!("icmp eq {t} {hit}, 0"))
                    }),
                    _ => None,
                }
            }
            FlagSource::ResultZeroSign {
                result,
                of_zero,
                bits,
            } => {
                let t = ty(bits);
                match cc {
                    C::e => Some(self.val(&format!("icmp eq {t} {result}, 0"))),
                    C::ne => Some(self.val(&format!("icmp ne {t} {result}, 0"))),
                    C::s => Some(self.val(&format!("icmp slt {t} {result}, 0"))),
                    C::ns => Some(self.val(&format!("icmp sge {t} {result}, 0"))),
                    C::o if of_zero => Some("false".to_string()),
                    C::no if of_zero => Some("true".to_string()),
                    C::l if of_zero => Some(self.val(&format!("icmp slt {t} {result}, 0"))),
                    C::ge if of_zero => Some(self.val(&format!("icmp sge {t} {result}, 0"))),
                    C::le if of_zero => Some(self.val(&format!("icmp sle {t} {result}, 0"))),
                    C::g if of_zero => Some(self.val(&format!("icmp sgt {t} {result}, 0"))),
                    _ => None,
                }
            }
            FlagSource::SbbSelf { cf } => match cc {
                C::o | C::np | C::a | C::g => Some("false".to_string()),
                C::no | C::p | C::be | C::le => Some("true".to_string()),
                C::b | C::ne | C::s | C::l => Some(cf),
                C::ae | C::e | C::ns | C::ge => Some(self.negate_i1(&cf)),
                C::None => None,
            },
            FlagSource::Blsi { result, bits } => {
                let t = ty(bits);
                match cc {
                    C::o | C::a => Some("false".to_string()),
                    C::no | C::be => Some("true".to_string()),
                    C::e | C::ae => Some(self.val(&format!("icmp eq {t} {result}, 0"))),
                    C::ne | C::b => Some(self.val(&format!("icmp ne {t} {result}, 0"))),
                    C::s | C::l => Some(self.val(&format!("icmp slt {t} {result}, 0"))),
                    C::ns | C::ge => Some(self.val(&format!("icmp sge {t} {result}, 0"))),
                    C::le => Some(self.val(&format!("icmp sle {t} {result}, 0"))),
                    C::g => Some(self.val(&format!("icmp sgt {t} {result}, 0"))),
                    _ => None,
                }
            }
            FlagSource::Blsr { src, result, bits } => {
                let t = ty(bits);
                match cc {
                    C::o => Some("false".to_string()),
                    C::no => Some("true".to_string()),
                    C::b => Some(self.val(&format!("icmp eq {t} {src}, 0"))),
                    C::ae => Some(self.val(&format!("icmp ne {t} {src}, 0"))),
                    C::e | C::be => Some(self.val(&format!("icmp eq {t} {result}, 0"))),
                    C::ne | C::a => Some(self.val(&format!("icmp ne {t} {result}, 0"))),
                    C::s | C::l => Some(self.val(&format!("icmp slt {t} {result}, 0"))),
                    C::ns | C::ge => Some(self.val(&format!("icmp sge {t} {result}, 0"))),
                    C::le => Some(self.val(&format!("icmp sle {t} {result}, 0"))),
                    C::g => Some(self.val(&format!("icmp sgt {t} {result}, 0"))),
                    _ => None,
                }
            }
            FlagSource::Blsmsk { src, result, bits } => {
                let t = ty(bits);
                match cc {
                    C::o | C::e => Some("false".to_string()),
                    C::no | C::ne => Some("true".to_string()),
                    C::b | C::be => Some(self.val(&format!("icmp eq {t} {src}, 0"))),
                    C::ae | C::a => Some(self.val(&format!("icmp ne {t} {src}, 0"))),
                    C::s | C::l | C::le => Some(self.val(&format!("icmp slt {t} {result}, 0"))),
                    C::ns | C::ge | C::g => Some(self.val(&format!("icmp sge {t} {result}, 0"))),
                    _ => None,
                }
            }
            FlagSource::Bzhi {
                result,
                n,
                cf_const,
                bits,
            } => {
                let t = ty(bits);
                match cc {
                    C::o => Some("false".to_string()),
                    C::no => Some("true".to_string()),
                    C::e => Some(self.val(&format!("icmp eq {t} {result}, 0"))),
                    C::ne => Some(self.val(&format!("icmp ne {t} {result}, 0"))),
                    C::s | C::l => Some(self.val(&format!("icmp slt {t} {result}, 0"))),
                    C::ns | C::ge => Some(self.val(&format!("icmp sge {t} {result}, 0"))),
                    C::le => Some(self.val(&format!("icmp sle {t} {result}, 0"))),
                    C::g => Some(self.val(&format!("icmp sgt {t} {result}, 0"))),
                    C::b => match cf_const {
                        Some(v) => Some(if v { "true" } else { "false" }.to_string()),
                        None => {
                            let nv = n.expect("dynamic bzhi n");
                            Some(self.val(&format!("icmp uge {t} {nv}, {bits}")))
                        }
                    },
                    C::ae => match cf_const {
                        Some(v) => Some(if v { "false" } else { "true" }.to_string()),
                        None => {
                            let nv = n.expect("dynamic bzhi n");
                            Some(self.val(&format!("icmp ult {t} {nv}, {bits}")))
                        }
                    },
                    C::be => match cf_const {
                        Some(true) => Some("true".to_string()),
                        Some(false) => Some(self.val(&format!("icmp eq {t} {result}, 0"))),
                        None => {
                            let nv = n.expect("dynamic bzhi n");
                            let cf = self.val(&format!("icmp uge {t} {nv}, {bits}"));
                            let zf = self.val(&format!("icmp eq {t} {result}, 0"));
                            Some(self.or_i1(&cf, &zf))
                        }
                    },
                    C::a => match cf_const {
                        Some(true) => Some("false".to_string()),
                        Some(false) => Some(self.val(&format!("icmp ne {t} {result}, 0"))),
                        None => {
                            let nv = n.expect("dynamic bzhi n");
                            let ncf = self.val(&format!("icmp ult {t} {nv}, {bits}"));
                            let nzf = self.val(&format!("icmp ne {t} {result}, 0"));
                            Some(self.val(&format!("and i1 {ncf}, {nzf}")))
                        }
                    },
                    _ => None,
                }
            }
            FlagSource::Dec { a, result, bits } => {
                let t = ty(bits);
                let min = imm(1u64 << (bits - 1), bits);
                match cc {
                    C::o => Some(self.val(&format!("icmp eq {t} {a}, {min}"))),
                    C::no => Some(self.val(&format!("icmp ne {t} {a}, {min}"))),
                    C::e => Some(self.val(&format!("icmp eq {t} {result}, 0"))),
                    C::ne => Some(self.val(&format!("icmp ne {t} {result}, 0"))),
                    C::s => Some(self.val(&format!("icmp slt {t} {result}, 0"))),
                    C::ns => Some(self.val(&format!("icmp sge {t} {result}, 0"))),
                    C::l => Some(self.val(&format!("icmp slt {t} {a}, 1"))),
                    C::ge => Some(self.val(&format!("icmp sge {t} {a}, 1"))),
                    C::le => Some(self.val(&format!("icmp sle {t} {a}, 1"))),
                    C::g => Some(self.val(&format!("icmp sgt {t} {a}, 1"))),
                    _ => None,
                }
            }
            FlagSource::Inc { a, result, bits } => {
                let t = ty(bits);
                let min = imm(1u64 << (bits - 1), bits);
                match cc {
                    C::o => Some(self.val(&format!("icmp eq {t} {result}, {min}"))),
                    C::no => Some(self.val(&format!("icmp ne {t} {result}, {min}"))),
                    C::e => Some(self.val(&format!("icmp eq {t} {result}, 0"))),
                    C::ne => Some(self.val(&format!("icmp ne {t} {result}, 0"))),
                    C::s => Some(self.val(&format!("icmp slt {t} {result}, 0"))),
                    C::ns => Some(self.val(&format!("icmp sge {t} {result}, 0"))),
                    C::l => Some(self.val(&format!("icmp slt {t} {a}, -1"))),
                    C::ge => Some(self.val(&format!("icmp sge {t} {a}, -1"))),
                    C::le => Some(self.val(&format!("icmp sle {t} {a}, -1"))),
                    C::g => Some(self.val(&format!("icmp sgt {t} {a}, -1"))),
                    _ => None,
                }
            }
            FlagSource::ZeroOnly { val, bits } => {
                let t = ty(bits);
                match cc {
                    C::e => Some(self.val(&format!("icmp eq {t} {val}, 0"))),
                    C::ne => Some(self.val(&format!("icmp ne {t} {val}, 0"))),
                    _ => None,
                }
            }
            FlagSource::ZeroClearRest { val, bits } => {
                let t = ty(bits);
                match cc {
                    C::o | C::b | C::s | C::p | C::l => Some("false".to_string()),
                    C::no | C::ae | C::ns | C::np | C::ge => Some("true".to_string()),
                    C::e | C::be | C::le => Some(self.val(&format!("icmp eq {t} {val}, 0"))),
                    C::ne | C::a | C::g => Some(self.val(&format!("icmp ne {t} {val}, 0"))),
                    C::None => None,
                }
            }
            FlagSource::ZeroBit { is_zero } => match cc {
                C::e => Some(is_zero),
                C::ne => Some(self.negate_i1(&is_zero)),
                _ => None,
            },
            FlagSource::BitCount {
                src,
                is_tzcnt,
                bits,
            } => {
                let t = ty(bits);
                match cc {
                    C::e => Some(if is_tzcnt {
                        self.val(&format!("trunc {t} {src} to i1"))
                    } else {
                        self.msb(&src, bits)
                    }),
                    C::ne => Some(if is_tzcnt {
                        let hit = self.val(&format!("and {t} {src}, 1"));
                        self.val(&format!("icmp eq {t} {hit}, 0"))
                    } else {
                        self.val(&format!("icmp sge {t} {src}, 0"))
                    }),
                    C::b => Some(self.val(&format!("icmp eq {t} {src}, 0"))),
                    C::ae => Some(self.val(&format!("icmp ne {t} {src}, 0"))),
                    C::be if !is_tzcnt => Some(self.val(&format!("icmp sle {t} {src}, 0"))),
                    C::a if !is_tzcnt => Some(self.val(&format!("icmp sgt {t} {src}, 0"))),
                    _ => None,
                }
            }
            FlagSource::CarryBit { cf } => match cc {
                C::b => Some(cf),
                C::ae => Some(self.negate_i1(&cf)),
                _ => None,
            },
            FlagSource::BitTest { val, mask, bits } => {
                let t = ty(bits);
                match cc {
                    C::b => {
                        let hit = self.val(&format!("and {t} {val}, {mask}"));
                        Some(self.val(&format!("icmp ne {t} {hit}, 0")))
                    }
                    C::ae => {
                        let hit = self.val(&format!("and {t} {val}, {mask}"));
                        Some(self.val(&format!("icmp eq {t} {hit}, 0")))
                    }
                    _ => None,
                }
            }
            FlagSource::BitTestShift { val, index, bits } => {
                let t = ty(bits);
                match cc {
                    C::b => {
                        let shifted = self.val(&format!("lshr {t} {val}, {index}"));
                        Some(self.val(&format!("trunc {t} {shifted} to i1")))
                    }
                    C::ae => {
                        let shifted = self.val(&format!("lshr {t} {val}, {index}"));
                        let bit = self.val(&format!("trunc {t} {shifted} to i1"));
                        Some(self.negate_i1(&bit))
                    }
                    _ => None,
                }
            }
            FlagSource::BitTestBit { val, bit, bits } => {
                let t = ty(bits);
                match cc {
                    C::b => Some(if bit == 0 {
                        self.val(&format!("trunc {t} {val} to i1"))
                    } else if bit == bits - 1 {
                        self.msb(&val, bits)
                    } else {
                        let m = imm(1u64 << bit, bits);
                        let hit = self.val(&format!("and {t} {val}, {m}"));
                        self.val(&format!("icmp ne {t} {hit}, 0"))
                    }),
                    C::ae => Some(if bit == bits - 1 {
                        self.val(&format!("icmp sge {t} {val}, 0"))
                    } else {
                        let m = imm(1u64 << bit, bits);
                        let hit = self.val(&format!("and {t} {val}, {m}"));
                        self.val(&format!("icmp eq {t} {hit}, 0"))
                    }),
                    _ => None,
                }
            }
            FlagSource::FloatCompare { a, b, scalar_ty } => match cc {
                C::o | C::s | C::l => Some("false".to_string()),
                C::no | C::ns | C::ge => Some("true".to_string()),
                C::b => Some(self.val(&format!("fcmp ult {scalar_ty} {a}, {b}"))),
                C::ae => Some(self.val(&format!("fcmp oge {scalar_ty} {a}, {b}"))),
                C::e | C::le => Some(self.val(&format!("fcmp ueq {scalar_ty} {a}, {b}"))),
                C::ne | C::g => Some(self.val(&format!("fcmp one {scalar_ty} {a}, {b}"))),
                C::be => Some(self.val(&format!("fcmp ule {scalar_ty} {a}, {b}"))),
                C::a => Some(self.val(&format!("fcmp ogt {scalar_ty} {a}, {b}"))),
                C::p => Some(self.val(&format!("fcmp uno {scalar_ty} {a}, {b}"))),
                C::np => Some(self.val(&format!("fcmp ord {scalar_ty} {a}, {b}"))),
                C::None => None,
            },
            FlagSource::VecTest {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                sign,
                same,
            } => {
                let a_hi_ref = a_hi.as_deref();
                let b_hi_ref = b_hi.as_deref();
                match cc {
                    C::o | C::s | C::l | C::p => Some("false".to_string()),
                    C::no | C::ns | C::ge | C::np => Some("true".to_string()),
                    C::e | C::le => Some(self.vec_test_cond(
                        &a_lo, a_hi_ref, &b_lo, b_hi_ref, sign, same, false, false,
                    )),
                    C::ne | C::g => Some(self.vec_test_cond(
                        &a_lo, a_hi_ref, &b_lo, b_hi_ref, sign, same, false, true,
                    )),
                    C::b => Some(self.vec_test_cond(
                        &a_lo, a_hi_ref, &b_lo, b_hi_ref, sign, same, true, false,
                    )),
                    C::ae => Some(self.vec_test_cond(
                        &a_lo, a_hi_ref, &b_lo, b_hi_ref, sign, same, true, true,
                    )),
                    C::be => {
                        if same {
                            Some("true".to_string())
                        } else {
                            let cf = self.vec_test_cond(
                                &a_lo, a_hi_ref, &b_lo, b_hi_ref, sign, false, true, false,
                            );
                            let zf = self.vec_test_cond(
                                &a_lo, a_hi_ref, &b_lo, b_hi_ref, sign, false, false, false,
                            );
                            Some(self.or_i1(&cf, &zf))
                        }
                    }
                    C::a => {
                        if same {
                            Some("false".to_string())
                        } else {
                            let ncf = self.vec_test_cond(
                                &a_lo, a_hi_ref, &b_lo, b_hi_ref, sign, false, true, true,
                            );
                            let nzf = self.vec_test_cond(
                                &a_lo, a_hi_ref, &b_lo, b_hi_ref, sign, false, false, true,
                            );
                            Some(self.val(&format!("and i1 {ncf}, {nzf}")))
                        }
                    }
                    C::None => None,
                }
            }
        }
    }

    pub(super) fn condition(&mut self, cc: ConditionCode) -> R<String> {
        use ConditionCode as C;
        if let Some(fused) = self.try_fused_condition(cc) {
            return Ok(fused);
        }
        let (flag, negate) = match cc {
            C::o => (Flag::Of, false),
            C::no => (Flag::Of, true),
            C::b => (Flag::Cf, false),
            C::ae => (Flag::Cf, true),
            C::e => (Flag::Zf, false),
            C::ne => (Flag::Zf, true),
            C::s => (Flag::Sf, false),
            C::ns => (Flag::Sf, true),
            C::p => (Flag::Pf, false),
            C::np => (Flag::Pf, true),
            C::be | C::a => {
                let cf = self.get_flag(Flag::Cf);
                let zf = self.get_flag(Flag::Zf);
                let be = self.or_i1(&cf, &zf);
                return Ok(if cc == C::be { be } else { self.negate_i1(&be) });
            }
            C::l | C::ge => {
                let sf = self.get_flag(Flag::Sf);
                let of = self.get_flag(Flag::Of);
                let l = self.xor_i1(&sf, &of);
                return Ok(if cc == C::l { l } else { self.negate_i1(&l) });
            }
            C::le | C::g => {
                let sf = self.get_flag(Flag::Sf);
                let of = self.get_flag(Flag::Of);
                let zf = self.get_flag(Flag::Zf);
                let l = self.xor_i1(&sf, &of);
                let le = self.or_i1(&zf, &l);
                return Ok(if cc == C::le { le } else { self.negate_i1(&le) });
            }
            C::None => return unsupported("missing condition code"),
        };
        let v = self.get_flag(flag);
        Ok(if negate { self.negate_i1(&v) } else { v })
    }

    /// Reads the incoming carry flag (`CF`), preferring direct fusion from the immediately
    /// preceding producer's `FlagSource` (captured in `self.carry_source`) over loading `%cf`.
    pub(super) fn take_carry_flag(&mut self) -> String {
        if let Some(src) = self.carry_source.take() {
            let saved = self.known.flag_source.replace(src);
            let fused = self.try_fused_condition(ConditionCode::b);
            self.known.flag_source = saved;
            if let Some(cf) = fused {
                return cf;
            }
        }
        self.get_flag(Flag::Cf)
    }
}
