//! Arithmetic flag slots (`CF`/`PF`/`AF`/`ZF`/`SF`/`OF`), flag-fusion metadata (`FlagSource`),
//! direct condition fusion (`try_fused_condition`), and x86 condition-code evaluation.

use iced_x86::ConditionCode;

use crate::lift::Support;

use super::{Flag, FunctionLifter, R, imm, parse_const, ty, unsupported};

/// High-level origin of the current block's live arithmetic flags, used to fuse
/// `cmp`/`test`/ALU/shift/bit-scan -> `jcc`/`setcc`/`cmovcc` into a single direct `icmp`
/// instead of materializing and combining individual flag slots.
#[derive(Clone, PartialEq, Eq)]
pub(in crate::lift) enum FlagSource {
    /// Constant zero flags (`xor r, r`, `sub r, r`, `cmp r, r`): `CF=0, OF=0, ZF=1, SF=0, PF=1`;
    /// all 16 x86 CCs lower to a boolean constant.
    ConstZero,
    /// `a - b` (`cmp`, `sub`, `neg`): all 10 relational CCs plus `s`/`ns` lower directly.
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
    /// `result <u a` / `result >=u a`.
    Add {
        a: String,
        result: String,
        bits: u32,
    },
    /// Immediate shift (`shl`/`shr`/`sar`, 32/64-bit `shld`/`shrd`, `1 <= c < bits`):
    /// `e`/`ne`/`s`/`ns` test `result` vs 0; `b`/`ae` test bit `cf_bit` of `src`.
    ShiftImm {
        result: String,
        src: String,
        cf_bit: u32,
        bits: u32,
    },
    /// Result (`bzhi`, `adc`, `sbb`, overshifted imm `shl`/`shr`/`sar`, 16-bit `shld`/`shrd`):
    /// `e`/`ne`/`s`/`ns` lower directly to `icmp eq/ne/slt/sge result, 0`.
    ResultZeroSign { result: String, bits: u32 },
    /// `blsi` (`r = s & -s`): `OF=0`, `CF=(r!=0)`, `ZF=(r==0)`, `SF=msb(r)`.
    Blsi { result: String, bits: u32 },
    /// `blsr` (`r = s & (s - 1)`): `OF=0`, `CF=(src==0)`, `ZF=(r==0)`, `SF=msb(r)`.
    Blsr {
        src: String,
        result: String,
        bits: u32,
    },
    /// `dec a` (`result = a - 1`, preserving `CF`): `e`/`ne`/`s`/`ns` test `result` vs 0;
    /// `l`/`ge`/`le`/`g` test `a` vs 1.
    Dec {
        a: String,
        result: String,
        bits: u32,
    },
    /// `inc a` (`result = a + 1`, preserving `CF`): `e`/`ne`/`s`/`ns` test `result` vs 0;
    /// `l`/`ge`/`le`/`g` test `a` vs -1.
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
            FlagSource::Add { a, result, bits } => {
                let t = ty(bits);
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
            FlagSource::ShiftImm {
                result,
                src,
                cf_bit,
                bits,
            } => {
                let t = ty(bits);
                match cc {
                    C::e => Some(self.val(&format!("icmp eq {t} {result}, 0"))),
                    C::ne => Some(self.val(&format!("icmp ne {t} {result}, 0"))),
                    C::s => Some(self.val(&format!("icmp slt {t} {result}, 0"))),
                    C::ns => Some(self.val(&format!("icmp sge {t} {result}, 0"))),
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
            FlagSource::ResultZeroSign { result, bits } => {
                let t = ty(bits);
                match cc {
                    C::e => Some(self.val(&format!("icmp eq {t} {result}, 0"))),
                    C::ne => Some(self.val(&format!("icmp ne {t} {result}, 0"))),
                    C::s => Some(self.val(&format!("icmp slt {t} {result}, 0"))),
                    C::ns => Some(self.val(&format!("icmp sge {t} {result}, 0"))),
                    _ => None,
                }
            }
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
            FlagSource::Dec { a, result, bits } => {
                let t = ty(bits);
                match cc {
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
                match cc {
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
