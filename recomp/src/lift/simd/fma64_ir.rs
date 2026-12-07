//! Double-precision FMA3 IR helpers (`@__playgta6_fma_f64` and `@__playgta6_fma_v2f64`).
//!
//! Both helpers take the Boldo & Melquiond (2008, Theorem 3) single-rounded RNE fast path
//! (`TwoProd` via Veltkamp splitting + two Knuth `TwoSum`s + branchless `RoundToOdd` + final
//! `fadd`) whenever `|a|, |b| in [2^-480, 2^480)` and `|c| in [2^-960, 2^960)`:
//! - Veltkamp's `2^27 + 1` scaling never overflows (`< 2^508`);
//! - `a_lo * b_lo` is a multiple of `2^(E_a + E_b - 104) >= 2^-1064 >= 2^-1074`, so Dekker's
//!   `TwoProd` is exact even in the subnormal grid;
//! - `p + c`, `e_p + e_s`, and `s + u_odd` never overflow and never suffer subnormal
//!   double-rounding;
//! - no operand is `+-0.0`, subnormal, `+-Inf`, or `NaN`.
//!
//! Operands outside that exponent band fall back to the exact 128-bit integer implementation in
//! `@__playgta6_fma_f64` (with an inlined 53x53 -> 106-bit product and 3-op constant shift-by-1).

use std::fmt::Write as _;

/// Veltkamp splitting factor `2^27 + 1 = 134217729.0` for IEEE-754 binary64 (`p = 53`).
const SPLIT_F64: &str = "0x41A0000002000000";
const SPLIT_V2F64: &str = "<double 0x41A0000002000000, double 0x41A0000002000000>";

/// Fast-path exponent band bounds shifted into binary64 exponent bits `[62:52]`:
/// - `a, b`: biased exponent `543..=1502` (`|x| in [2^-480, 2^480)`)
/// - `c`: biased exponent `63..=1982` (`|c| in [2^-960, 2^960)`)
const EXP_MIN_AB: u64 = 543u64 << 52;
const EXP_SPAN_AB: u64 = 960u64 << 52;
const EXP_MIN_C: u64 = 63u64 << 52;
const EXP_SPAN_C: u64 = 1920u64 << 52;

/// Signed-comparison constants for `<2 x i64>` (`i64x2.add` + `i64x2.lt_s`, avoiding unsigned
/// `i64x2` emulation): for `mag in [0, 2^63 - 1]`, `mag + (INT64_MIN - MIN) <_s (INT64_MIN + SPAN)`
/// holds iff `MIN <= mag < MIN + SPAN`.
const V2_OFF_AB: i64 = (i64::MIN as u64).wrapping_sub(EXP_MIN_AB) as i64;
const V2_LIM_AB: i64 = (i64::MIN as u64).wrapping_add(EXP_SPAN_AB) as i64;
const V2_OFF_C: i64 = (i64::MIN as u64).wrapping_sub(EXP_MIN_C) as i64;
const V2_LIM_C: i64 = (i64::MIN as u64).wrapping_add(EXP_SPAN_C) as i64;

/// Straight-line LLVM IR builder for the FMA64 helpers.
struct Ir {
    out: String,
    n: u32,
}

impl Ir {
    fn new(header: &str) -> Self {
        Ir {
            out: format!("{header}\n"),
            n: 0,
        }
    }

    fn v(&mut self, rhs: &str) -> String {
        let name = format!("%v{}", self.n);
        self.n += 1;
        let _ = writeln!(self.out, "  {name} = {rhs}");
        name
    }

    fn line(&mut self, text: &str) {
        let _ = writeln!(self.out, "{text}");
    }

    fn sel(&mut self, c: &str, a: &str, b: &str) -> String {
        self.v(&format!("select i1 {c}, i64 {a}, i64 {b}"))
    }

    fn shl(&mut self, x: &str, n: &str) -> String {
        let m = self.v(&format!("and i64 {n}, 63"));
        self.v(&format!("shl i64 {x}, {m}"))
    }

    fn lshr(&mut self, x: &str, n: &str) -> String {
        let m = self.v(&format!("and i64 {n}, 63"));
        self.v(&format!("lshr i64 {x}, {m}"))
    }

    fn clz64(&mut self, x: &str) -> String {
        self.v(&format!("call i64 @llvm.ctlz.i64(i64 {x}, i1 false)"))
    }

    /// Leading zeros of the 128-bit value `h:l`.
    fn clz128(&mut self, h: &str, l: &str) -> String {
        let zh = self.clz64(h);
        let zl = self.clz64(l);
        let zl = self.v(&format!("add i64 {zl}, 64"));
        let hz = self.v(&format!("icmp eq i64 {h}, 0"));
        self.sel(&hz, &zl, &zh)
    }

    /// Exact 53x53 -> 106-bit unsigned product (`0 <= a, b < 2^53`) via four `i64` multiplies.
    ///
    /// Splitting at bit 32 leaves `a1, b1 < 2^21`, so `(p00 >> 32) + a0*b1 + a1*b0 < 2^54 < 2^64`
    /// never carries out of `i64`, avoiding carry comparisons and nested helper calls.
    fn mul53x53(&mut self, a: &str, b: &str) -> (String, String) {
        let a0 = self.v(&format!("and i64 {a}, 4294967295"));
        let a1 = self.v(&format!("lshr i64 {a}, 32"));
        let b0 = self.v(&format!("and i64 {b}, 4294967295"));
        let b1 = self.v(&format!("lshr i64 {b}, 32"));
        let p00 = self.v(&format!("mul i64 {a0}, {b0}"));
        let p01 = self.v(&format!("mul i64 {a0}, {b1}"));
        let p10 = self.v(&format!("mul i64 {a1}, {b0}"));
        let p11 = self.v(&format!("mul i64 {a1}, {b1}"));
        let p00_hi = self.v(&format!("lshr i64 {p00}, 32"));
        let mid0 = self.v(&format!("add i64 {p01}, {p10}"));
        let mid = self.v(&format!("add i64 {mid0}, {p00_hi}"));
        let p00_lo = self.v(&format!("and i64 {p00}, 4294967295"));
        let mid_lo = self.v(&format!("shl i64 {mid}, 32"));
        let pl = self.v(&format!("or i64 {p00_lo}, {mid_lo}"));
        let mid_hi = self.v(&format!("lshr i64 {mid}, 32"));
        let ph = self.v(&format!("add i64 {p11}, {mid_hi}"));
        (ph, pl)
    }

    /// `h:l << n` for `0 <= n < 128`.
    fn shl128(&mut self, h: &str, l: &str, n: &str) -> (String, String) {
        let big = self.v(&format!("icmp uge i64 {n}, 64"));
        let n0 = self.v(&format!("icmp eq i64 {n}, 0"));
        let lo_s = self.shl(l, n);
        let hi_s = self.shl(h, n);
        let back = self.v(&format!("sub i64 64, {n}"));
        let carry = self.lshr(l, &back);
        let carry = self.sel(&n0, "0", &carry);
        let hi_small = self.v(&format!("or i64 {hi_s}, {carry}"));
        let hi = self.sel(&big, &lo_s, &hi_small);
        let lo = self.sel(&big, "0", &lo_s);
        (hi, lo)
    }

    /// `h:l >> n` for any `n >= 0`, plus whether any set bits were shifted out.
    fn lshr128(&mut self, h: &str, l: &str, n: &str) -> (String, String, String) {
        let huge = self.v(&format!("icmp uge i64 {n}, 128"));
        let big = self.v(&format!("icmp uge i64 {n}, 64"));
        let n0 = self.v(&format!("icmp eq i64 {n}, 0"));
        let one = self.shl("1", n);
        let mask = self.v(&format!("sub i64 {one}, 1"));
        // n < 64
        let lo_a = self.lshr(l, n);
        let back = self.v(&format!("sub i64 64, {n}"));
        let up = self.shl(h, &back);
        let up = self.sel(&n0, "0", &up);
        let lo_small = self.v(&format!("or i64 {lo_a}, {up}"));
        let hi_small = self.lshr(h, n);
        let lost_small = self.v(&format!("and i64 {l}, {mask}"));
        // 64 <= n < 128 (masked shift amount is n - 64)
        let lo_big = self.lshr(h, n);
        let hm = self.v(&format!("and i64 {h}, {mask}"));
        let lost_big = self.v(&format!("or i64 {l}, {hm}"));
        let lo = self.sel(&big, &lo_big, &lo_small);
        let hi = self.sel(&big, "0", &hi_small);
        let lost = self.sel(&big, &lost_big, &lost_small);
        let all = self.v(&format!("or i64 {h}, {l}"));
        let lo = self.sel(&huge, "0", &lo);
        let hi = self.sel(&huge, "0", &hi);
        let lost = self.sel(&huge, &all, &lost);
        let lost = self.v(&format!("icmp ne i64 {lost}, 0"));
        (hi, lo, lost)
    }

    /// Low 64 bits of `(h:l) >> 1`.
    fn lshr128_by_1_lo(&mut self, h: &str, l: &str) -> String {
        let lo_s = self.v(&format!("lshr i64 {l}, 1"));
        let hi_c = self.v(&format!("shl i64 {h}, 63"));
        self.v(&format!("or i64 {lo_s}, {hi_c}"))
    }

    fn add128(&mut self, ah: &str, al: &str, bh: &str, bl: &str) -> (String, String) {
        let lo = self.v(&format!("add i64 {al}, {bl}"));
        let c = self.v(&format!("icmp ult i64 {lo}, {al}"));
        let c = self.v(&format!("zext i1 {c} to i64"));
        let hi = self.v(&format!("add i64 {ah}, {bh}"));
        let hi = self.v(&format!("add i64 {hi}, {c}"));
        (hi, lo)
    }

    fn sub128(&mut self, ah: &str, al: &str, bh: &str, bl: &str) -> (String, String) {
        let lo = self.v(&format!("sub i64 {al}, {bl}"));
        let b = self.v(&format!("icmp ult i64 {al}, {bl}"));
        let b = self.v(&format!("zext i1 {b} to i64"));
        let hi = self.v(&format!("sub i64 {ah}, {bh}"));
        let hi = self.v(&format!("sub i64 {hi}, {b}"));
        (hi, lo)
    }

    fn ult128(&mut self, ah: &str, al: &str, bh: &str, bl: &str) -> String {
        let hl = self.v(&format!("icmp ult i64 {ah}, {bh}"));
        let he = self.v(&format!("icmp eq i64 {ah}, {bh}"));
        let ll = self.v(&format!("icmp ult i64 {al}, {bl}"));
        let el = self.v(&format!("and i1 {he}, {ll}"));
        self.v(&format!("or i1 {hl}, {el}"))
    }

    /// Dekker / Veltkamp `TwoProd(a, b) -> (p, e_p)` with exact `a * b = p + e_p`.
    fn two_prod(&mut self, ty: &str, split_k: &str, a: &str, b: &str) -> (String, String) {
        let p = self.v(&format!("fmul {ty} {a}, {b}"));
        let ta = self.v(&format!("fmul {ty} {a}, {split_k}"));
        let da = self.v(&format!("fsub {ty} {ta}, {a}"));
        let ahi = self.v(&format!("fsub {ty} {ta}, {da}"));
        let alo = self.v(&format!("fsub {ty} {a}, {ahi}"));
        let tb = self.v(&format!("fmul {ty} {b}, {split_k}"));
        let db = self.v(&format!("fsub {ty} {tb}, {b}"));
        let bhi = self.v(&format!("fsub {ty} {tb}, {db}"));
        let blo = self.v(&format!("fsub {ty} {b}, {bhi}"));
        let hh = self.v(&format!("fmul {ty} {ahi}, {bhi}"));
        let hl = self.v(&format!("fmul {ty} {ahi}, {blo}"));
        let lh = self.v(&format!("fmul {ty} {alo}, {bhi}"));
        let ll = self.v(&format!("fmul {ty} {alo}, {blo}"));
        let t1 = self.v(&format!("fsub {ty} {hh}, {p}"));
        let t2 = self.v(&format!("fadd {ty} {t1}, {hl}"));
        let t3 = self.v(&format!("fadd {ty} {t2}, {lh}"));
        let ep = self.v(&format!("fadd {ty} {t3}, {ll}"));
        (p, ep)
    }

    /// Knuth `TwoSum(x, y) -> (s, e)` with exact `x + y = s + e`.
    fn two_sum(&mut self, ty: &str, x: &str, y: &str) -> (String, String) {
        let s = self.v(&format!("fadd {ty} {x}, {y}"));
        let bb = self.v(&format!("fsub {ty} {s}, {x}"));
        let t1 = self.v(&format!("fsub {ty} {s}, {bb}"));
        let e1 = self.v(&format!("fsub {ty} {x}, {t1}"));
        let e2 = self.v(&format!("fsub {ty} {y}, {bb}"));
        let e = self.v(&format!("fadd {ty} {e1}, {e2}"));
        (s, e)
    }

    /// Branchless scalar `RoundToOdd(u, v)`: if `u` has even LSB and `v != 0`, steps `u`'s
    /// magnitude by `+1` ULP when `sign(v) == sign(u)` and `-1` ULP when `sign(v) != sign(u)`.
    fn round_to_odd_f64(&mut self, u: &str, v: &str) -> String {
        let ubits = self.v(&format!("bitcast double {u} to i64"));
        let gt = self.v(&format!("fcmp ogt double {v}, 0x0000000000000000"));
        let lt = self.v(&format!("fcmp olt double {v}, 0x0000000000000000"));
        let gti = self.v(&format!("zext i1 {gt} to i64"));
        let lti = self.v(&format!("zext i1 {lt} to i64"));
        let d = self.v(&format!("sub i64 {gti}, {lti}"));
        let sneg_b = self.v(&format!("icmp slt i64 {ubits}, 0"));
        let sneg = self.v(&format!("sext i1 {sneg_b} to i64"));
        let dx = self.v(&format!("xor i64 {d}, {sneg}"));
        let ds = self.v(&format!("sub i64 {dx}, {sneg}"));
        let stepped = self.v(&format!("add i64 {ubits}, {ds}"));
        let is_odd = self.v(&format!("trunc i64 {ubits} to i1"));
        let u_odd_i = self.sel(&is_odd, &ubits, &stepped);
        self.v(&format!("bitcast i64 {u_odd_i} to double"))
    }

    /// Branchless `<2 x double>` `RoundToOdd(u, v)` using XOR-sign folding and `bitselect.v2i64`.
    fn round_to_odd_v2f64(&mut self, u: &str, v: &str) -> String {
        let ubits = self.v(&format!("bitcast <2 x double> {u} to <2 x i64>"));
        let u_sign = self.v(&format!(
            "and <2 x i64> {ubits}, <i64 -9223372036854775808, i64 -9223372036854775808>"
        ));
        let vbits = self.v(&format!("bitcast <2 x double> {v} to <2 x i64>"));
        let adj_b = self.v(&format!("xor <2 x i64> {vbits}, {u_sign}"));
        let adj_v = self.v(&format!("bitcast <2 x i64> {adj_b} to <2 x double>"));
        let gt = self.v(&format!("fcmp ogt <2 x double> {adj_v}, zeroinitializer"));
        let lt = self.v(&format!("fcmp olt <2 x double> {adj_v}, zeroinitializer"));
        let gti = self.v(&format!("sext <2 x i1> {gt} to <2 x i64>"));
        let lti = self.v(&format!("sext <2 x i1> {lt} to <2 x i64>"));
        let ds = self.v(&format!("sub <2 x i64> {lti}, {gti}"));
        let stepped = self.v(&format!("add <2 x i64> {ubits}, {ds}"));
        let lsb_top = self.v(&format!("shl <2 x i64> {ubits}, <i64 63, i64 63>"));
        let odd_m = self.v(&format!("ashr <2 x i64> {lsb_top}, <i64 63, i64 63>"));
        let u_odd_i = self.v(&format!(
            "call <2 x i64> @llvm.wasm.bitselect.v2i64(<2 x i64> {ubits}, <2 x i64> {stepped}, <2 x i64> {odd_m})"
        ));
        self.v(&format!("bitcast <2 x i64> {u_odd_i} to <2 x double>"))
    }
}

fn v2i64_splat(v: i64) -> String {
    format!("<i64 {v}, i64 {v}>")
}

/// `double __playgta6_fma_f64(double a, double b, double c)`: 100% IEEE-754 single-rounded RNE
/// `a * b + c` with a Boldo-Melquiond floating-point fast path and an exact 128-bit integer cold
/// fallback. Needs `@llvm.ctlz.i64`.
pub(super) fn fma_f64_ir() -> String {
    let mut f = Ir::new(
        "define internal double @__playgta6_fma_f64(double %a, double %b, double %c) unnamed_addr noinline nounwind readnone willreturn #0 {\nentry:",
    );
    let ba = f.v("bitcast double %a to i64");
    let bb = f.v("bitcast double %b to i64");
    let bc = f.v("bitcast double %c to i64");
    let maga = f.v(&format!("and i64 {ba}, 9223372036854775807"));
    let magb = f.v(&format!("and i64 {bb}, 9223372036854775807"));
    let magc = f.v(&format!("and i64 {bc}, 9223372036854775807"));
    let da = f.v(&format!("sub i64 {maga}, {EXP_MIN_AB}"));
    let db = f.v(&format!("sub i64 {magb}, {EXP_MIN_AB}"));
    let dc = f.v(&format!("sub i64 {magc}, {EXP_MIN_C}"));
    let oka = f.v(&format!("icmp ult i64 {da}, {EXP_SPAN_AB}"));
    let okb = f.v(&format!("icmp ult i64 {db}, {EXP_SPAN_AB}"));
    let okc = f.v(&format!("icmp ult i64 {dc}, {EXP_SPAN_C}"));
    let okab = f.v(&format!("and i1 {oka}, {okb}"));
    let fast = f.v(&format!("and i1 {okab}, {okc}"));
    f.line(&format!("  br i1 {fast}, label %fast_path, label %slow_path"));

    // Fast path: Boldo & Melquiond (2008) Theorem 3 in pure binary64 FP.
    f.line("fast_path:");
    let (p, ep) = f.two_prod("double", SPLIT_F64, "%a", "%b");
    let (s, es) = f.two_sum("double", &p, "%c");
    let (u, v) = f.two_sum("double", &ep, &es);
    let u_odd = f.round_to_odd_f64(&u, &v);
    let fast_res = f.v(&format!("fadd double {s}, {u_odd}"));
    f.line(&format!("  ret double {fast_res}"));

    // Cold fallback: exact 128-bit integer FMA for zeros, subnormals, extreme exponents, Inf, NaN.
    f.line("slow_path:");
    let mut parts = Vec::with_capacity(3);
    for (bits, mag) in [(&ba, &maga), (&bb, &magb), (&bc, &magc)] {
        let sign = f.v(&format!("lshr i64 {bits}, 63"));
        let e = f.v(&format!("lshr i64 {mag}, 52"));
        let m = f.v(&format!("and i64 {bits}, 4503599627370495"));
        let finite = f.v(&format!("icmp ne i64 {e}, 2047"));
        let zero = f.v(&format!("icmp eq i64 {mag}, 0"));
        let denormal = f.v(&format!("icmp eq i64 {e}, 0"));
        let mi = f.v(&format!("or i64 {m}, 4503599627370496"));
        let m = f.sel(&denormal, &m, &mi);
        let e = f.sel(&denormal, "1", &e);
        parts.push((sign, e, m, finite, zero));
    }
    let (sa, ea, ma, fa, za) = parts[0].clone();
    let (sb, eb, mb, fb, zb) = parts[1].clone();
    let (sc, ec, mc, fc, zc) = parts[2].clone();

    // Exact 106-bit product, normalised so that its top bit is bit 125.
    let (ph, pl) = f.mul53x53(&ma, &mb);
    let sp = f.v(&format!("xor i64 {sa}, {sb}"));
    let lzp = f.clz128(&ph, &pl);
    let shp = f.v(&format!("sub i64 {lzp}, 2"));
    let (ph, pl) = f.shl128(&ph, &pl, &shp);
    let ep = f.v(&format!("add i64 {ea}, {eb}"));
    let ep = f.v(&format!("sub i64 {ep}, 2150"));
    let ep = f.v(&format!("sub i64 {ep}, {shp}"));

    // Addend, also normalised with its top bit at bit 125.
    let lzc = f.clz64(&mc);
    let shc = f.v(&format!("add i64 {lzc}, 62"));
    let (ch, cl) = f.shl128("0", &mc, &shc);
    let ecx = f.v(&format!("sub i64 {ec}, 1075"));
    let ecx = f.v(&format!("sub i64 {ecx}, {shc}"));

    // Align the operand with the smaller exponent (sticky bit jammed into bit 0).
    let pbig = f.v(&format!("icmp sge i64 {ep}, {ecx}"));
    let bh = f.sel(&pbig, &ph, &ch);
    let bl = f.sel(&pbig, &pl, &cl);
    let be = f.sel(&pbig, &ep, &ecx);
    let bs = f.sel(&pbig, &sp, &sc);
    let xh = f.sel(&pbig, &ch, &ph);
    let xl = f.sel(&pbig, &cl, &pl);
    let xe = f.sel(&pbig, &ecx, &ep);
    let xs = f.sel(&pbig, &sc, &sp);
    let d = f.v(&format!("sub i64 {be}, {xe}"));
    let (xh, xl, lost) = f.lshr128(&xh, &xl, &d);
    let jam = f.v(&format!("zext i1 {lost} to i64"));
    let xl = f.v(&format!("or i64 {xl}, {jam}"));

    // Signed sum.
    let same = f.v(&format!("icmp eq i64 {bs}, {xs}"));
    let (sh, sl) = f.add128(&bh, &bl, &xh, &xl);
    let (dh, dl) = f.sub128(&bh, &bl, &xh, &xl);
    let (nh, nl) = f.sub128(&xh, &xl, &bh, &bl);
    let borrow = f.ult128(&bh, &bl, &xh, &xl);
    let rh = f.sel(&borrow, &nh, &dh);
    let rl = f.sel(&borrow, &nl, &dl);
    let rh = f.sel(&same, &sh, &rh);
    let rl = f.sel(&same, &sl, &rl);
    let rs = f.sel(&borrow, &xs, &bs);
    let rs = f.sel(&same, &bs, &rs);
    let rall = f.v(&format!("or i64 {rh}, {rl}"));
    let rzero = f.v(&format!("icmp eq i64 {rall}, 0"));

    // Round to 53 bits (or subnormal grid): rshift = max(k - 52, -1074 - E).
    let lz = f.clz128(&rh, &rl);
    let k = f.v(&format!("sub i64 127, {lz}"));
    let r1 = f.v(&format!("sub i64 {k}, 52"));
    let r2 = f.v(&format!("sub i64 -1074, {be}"));
    let r1_ge = f.v(&format!("icmp sge i64 {r1}, {r2}"));
    let rshift = f.sel(&r1_ge, &r1, &r2);
    let right = f.v(&format!("icmp sgt i64 {rshift}, 0"));

    // rshift > 0: t = R >> (rshift - 1); round bit = t & 1; q = t >> 1.
    let rm1 = f.v(&format!("sub i64 {rshift}, 1"));
    let rm1 = f.sel(&right, &rm1, "0");
    let (th, tl, sticky) = f.lshr128(&rh, &rl, &rm1);
    let round = f.v(&format!("and i64 {tl}, 1"));
    let ql = f.lshr128_by_1_lo(&th, &tl);
    let odd = f.v(&format!("and i64 {ql}, 1"));
    let st = f.v(&format!("zext i1 {sticky} to i64"));
    let so = f.v(&format!("or i64 {st}, {odd}"));
    let inc = f.v(&format!("and i64 {round}, {so}"));
    let qr = f.v(&format!("add i64 {ql}, {inc}"));

    // rshift <= 0: exact, R < 2^53 sits in rl.
    let left = f.v(&format!("sub i64 0, {rshift}"));
    let ql_exact = f.shl(&rl, &left);
    let q = f.sel(&right, &qr, &ql_exact);
    let scale = f.v(&format!("add i64 {be}, {rshift}"));
    let ebits = f.v(&format!("add i64 {scale}, 1074"));
    let ebits = f.v(&format!("shl i64 {ebits}, 52"));
    let bits = f.v(&format!("add i64 {ebits}, {q}"));
    let top = f.v(&format!("add i64 {k}, {be}"));
    let over1 = f.v(&format!("icmp sge i64 {top}, 1024"));
    let over2 = f.v(&format!("icmp uge i64 {bits}, 9218868437227405312"));
    let over = f.v(&format!("or i1 {over1}, {over2}"));
    let mag = f.sel(&over, "9218868437227405312", &bits);
    let mag = f.sel(&rzero, "0", &mag);
    let sbit = f.v(&format!("shl i64 {rs}, 63"));
    let sbit = f.sel(&rzero, "0", &sbit);
    let res = f.v(&format!("or i64 {mag}, {sbit}"));
    let general = f.v(&format!("bitcast i64 {res} to double"));

    // Special operands: zero or non-finite factors are exact through unfused ops; a non-finite
    // addend with finite factors is the result; a zero addend leaves the product.
    let prod = f.v("fmul double %a, %b");
    let simple = f.v(&format!("fadd double {prod}, %c"));
    let r = f.v(&format!("select i1 {zc}, double {prod}, double {general}"));
    let cnf = f.v(&format!("xor i1 {fc}, true"));
    let r = f.v(&format!("select i1 {cnf}, double %c, double {r}"));
    let ab_fin = f.v(&format!("and i1 {fa}, {fb}"));
    let ab_nz = f.v(&format!("or i1 {za}, {zb}"));
    let ab_nz = f.v(&format!("xor i1 {ab_nz}, true"));
    let general_ok = f.v(&format!("and i1 {ab_fin}, {ab_nz}"));
    let r = f.v(&format!("select i1 {general_ok}, double {r}, double {simple}"));
    f.line(&format!("  ret double {r}\n}}"));
    f.out
}

/// `<2 x double> __playgta6_fma_v2f64(<2 x double> a, <2 x double> b, <2 x double> c)`: vectorized
/// Wasm SIMD128 (`f64x2`) Boldo-Melquiond fast path with per-lane `@__playgta6_fma_f64` fallback.
/// Needs `@__playgta6_fma_f64`, `@llvm.wasm.bitmask.v2i64`, and `@llvm.wasm.bitselect.v2i64`.
pub(super) fn fma_v2f64_ir() -> String {
    let mut f = Ir::new(
        "define internal <2 x double> @__playgta6_fma_v2f64(<2 x double> %a, <2 x double> %b, <2 x double> %c) unnamed_addr noinline nounwind readnone willreturn #0 {\nentry:",
    );
    let mag_mask = v2i64_splat(i64::MAX);
    let off_ab = v2i64_splat(V2_OFF_AB);
    let lim_ab = v2i64_splat(V2_LIM_AB);
    let off_c = v2i64_splat(V2_OFF_C);
    let lim_c = v2i64_splat(V2_LIM_C);

    let ba = f.v("bitcast <2 x double> %a to <2 x i64>");
    let bb = f.v("bitcast <2 x double> %b to <2 x i64>");
    let bc = f.v("bitcast <2 x double> %c to <2 x i64>");
    let ma = f.v(&format!("and <2 x i64> {ba}, {mag_mask}"));
    let mb = f.v(&format!("and <2 x i64> {bb}, {mag_mask}"));
    let mc = f.v(&format!("and <2 x i64> {bc}, {mag_mask}"));
    let sa = f.v(&format!("add <2 x i64> {ma}, {off_ab}"));
    let sb = f.v(&format!("add <2 x i64> {mb}, {off_ab}"));
    let sc = f.v(&format!("add <2 x i64> {mc}, {off_c}"));
    let oka = f.v(&format!("icmp slt <2 x i64> {sa}, {lim_ab}"));
    let okb = f.v(&format!("icmp slt <2 x i64> {sb}, {lim_ab}"));
    let okc = f.v(&format!("icmp slt <2 x i64> {sc}, {lim_c}"));
    let oka64 = f.v(&format!("sext <2 x i1> {oka} to <2 x i64>"));
    let okb64 = f.v(&format!("sext <2 x i1> {okb} to <2 x i64>"));
    let okc64 = f.v(&format!("sext <2 x i1> {okc} to <2 x i64>"));
    let okab = f.v(&format!("and <2 x i64> {oka64}, {okb64}"));
    let ok = f.v(&format!("and <2 x i64> {okab}, {okc64}"));
    let mask = f.v(&format!("call i32 @llvm.wasm.bitmask.v2i64(<2 x i64> {ok})"));
    let fast = f.v(&format!("icmp eq i32 {mask}, 3"));
    f.line(&format!("  br i1 {fast}, label %fast_path, label %slow_path"));

    // Fast path: pure `<2 x double>` SIMD128 Boldo-Melquiond (zero calls, zero 128-bit integer ops).
    f.line("fast_path:");
    let (p, ep) = f.two_prod("<2 x double>", SPLIT_V2F64, "%a", "%b");
    let (s, es) = f.two_sum("<2 x double>", &p, "%c");
    let (u, v) = f.two_sum("<2 x double>", &ep, &es);
    let u_odd = f.round_to_odd_v2f64(&u, &v);
    let fast_res = f.v(&format!("fadd <2 x double> {s}, {u_odd}"));
    f.line(&format!("  ret <2 x double> {fast_res}"));

    // Cold fallback: dispatch each lane to `@__playgta6_fma_f64` (so a normal sibling lane still
    // takes the scalar Boldo-Melquiond fast path).
    f.line("slow_path:");
    let a0 = f.v("extractelement <2 x double> %a, i32 0");
    let b0 = f.v("extractelement <2 x double> %b, i32 0");
    let c0 = f.v("extractelement <2 x double> %c, i32 0");
    let r0 = f.v(&format!(
        "call double @__playgta6_fma_f64(double {a0}, double {b0}, double {c0})"
    ));
    let a1 = f.v("extractelement <2 x double> %a, i32 1");
    let b1 = f.v("extractelement <2 x double> %b, i32 1");
    let c1 = f.v("extractelement <2 x double> %c, i32 1");
    let r1 = f.v(&format!(
        "call double @__playgta6_fma_f64(double {a1}, double {b1}, double {c1})"
    ));
    let v0 = f.v(&format!("insertelement <2 x double> poison, double {r0}, i32 0"));
    let v1 = f.v(&format!("insertelement <2 x double> {v0}, double {r1}, i32 1"));
    f.line(&format!("  ret <2 x double> {v1}\n}}"));
    f.out
}
