//! Module-level helpers of the SIMD lifter: double-precision FMA in integer arithmetic,
//! carry-less multiplication and the AES S-boxes.

use std::fmt::Write as _;

/// Straight-line IR text builder for the helper definitions.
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

    /// `x << n` for `0 <= n < 64` given as a value that may be anything; amounts are masked.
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

    /// `h:l >> n` for any `n >= 0` (signed i64 known non-negative), plus whether set bits were
    /// shifted out.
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
        // 64 <= n < 128 (the masked amount is n - 64)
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

    /// `a < b` for 128-bit unsigned values.
    fn ult128(&mut self, ah: &str, al: &str, bh: &str, bl: &str) -> String {
        let hl = self.v(&format!("icmp ult i64 {ah}, {bh}"));
        let he = self.v(&format!("icmp eq i64 {ah}, {bh}"));
        let ll = self.v(&format!("icmp ult i64 {al}, {bl}"));
        let el = self.v(&format!("and i1 {he}, {ll}"));
        self.v(&format!("or i1 {hl}, {el}"))
    }
}

/// `double __playgta6_fma_f64(double a, double b, double c)`: `a * b + c` with a single
/// round-to-nearest-even rounding, in integer arithmetic (wasm has no FMA instruction). Needs
/// `@llvm.ctlz.i64` and `@__playgta6_umul128`.
pub(super) fn fma_f64_ir() -> String {
    let mut f = Ir::new(
        "define internal double @__playgta6_fma_f64(double %a, double %b, double %c) unnamed_addr noinline nounwind readnone willreturn #0 {\nentry:",
    );
    let mut parts = Vec::new();
    for x in ["%a", "%b", "%c"] {
        let bits = f.v(&format!("bitcast double {x} to i64"));
        let sign = f.v(&format!("lshr i64 {bits}, 63"));
        let e = f.v(&format!("lshr i64 {bits}, 52"));
        let e = f.v(&format!("and i64 {e}, 2047"));
        let m = f.v(&format!("and i64 {bits}, 4503599627370495"));
        let mag = f.v(&format!("and i64 {bits}, 9223372036854775807"));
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
    let p = f.v(&format!(
        "call {{ i64, i64 }} @__playgta6_umul128(i64 {ma}, i64 {mb})"
    ));
    let pl = f.v(&format!("extractvalue {{ i64, i64 }} {p}, 0"));
    let ph = f.v(&format!("extractvalue {{ i64, i64 }} {p}, 1"));
    let sp = f.v(&format!("xor i64 {sa}, {sb}"));
    let lzp = f.clz128(&ph, &pl);
    let shp = f.v(&format!("sub i64 {lzp}, 2"));
    let (ph, pl) = f.shl128(&ph, &pl, &shp);
    let ep = f.v(&format!("add i64 {ea}, {eb}"));
    let ep = f.v(&format!("sub i64 {ep}, 2150"));
    let ep = f.v(&format!("sub i64 {ep}, {shp}"));
    // The addend, also with its top bit at bit 125.
    let lzc = f.clz64(&mc);
    let shc = f.v(&format!("add i64 {lzc}, 62")); // 125 - (63 - lzc)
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
    // Round to 53 bits (or to the subnormal grid): rshift = max(k - 52, -1074 - E).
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
    let (_, ql, _) = f.lshr128(&th, &tl, "1");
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
    // Special operands: zero or non-finite factors are exact through the unfused operations; a
    // non-finite addend with finite factors is the result; a zero addend leaves the product.
    let prod = f.v("fmul double %a, %b");
    let simple = f.v(&format!("fadd double {prod}, %c"));
    let r = f.v(&format!("select i1 {zc}, double {prod}, double {general}"));
    let cnf = f.v(&format!("xor i1 {fc}, true"));
    let r = f.v(&format!("select i1 {cnf}, double %c, double {r}"));
    let ab_fin = f.v(&format!("and i1 {fa}, {fb}"));
    let ab_nz = f.v(&format!("or i1 {za}, {zb}"));
    let ab_nz = f.v(&format!("xor i1 {ab_nz}, true"));
    let general_ok = f.v(&format!("and i1 {ab_fin}, {ab_nz}"));
    let r = f.v(&format!(
        "select i1 {general_ok}, double {r}, double {simple}"
    ));
    f.line(&format!("  ret double {r}\n}}"));
    f.out
}

/// `{lo, hi} = __playgta6_clmul(a, b)`: carry-less 64 x 64 -> 128-bit product.
pub(super) const CLMUL_IR: &str = "\
define internal { i64, i64 } @__playgta6_clmul(i64 %a, i64 %b) unnamed_addr noinline nounwind readnone willreturn #0 {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %lo = phi i64 [ 0, %entry ], [ %lo.next, %loop ]
  %hi = phi i64 [ 0, %entry ], [ %hi.next, %loop ]
  %bit = lshr i64 %b, %i
  %bit1 = and i64 %bit, 1
  %set = icmp ne i64 %bit1, 0
  %sl = shl i64 %a, %i
  %back = sub i64 64, %i
  %back.m = and i64 %back, 63
  %sh0 = lshr i64 %a, %back.m
  %i.zero = icmp eq i64 %i, 0
  %sh = select i1 %i.zero, i64 0, i64 %sh0
  %xl = select i1 %set, i64 %sl, i64 0
  %xh = select i1 %set, i64 %sh, i64 0
  %lo.next = xor i64 %lo, %xl
  %hi.next = xor i64 %hi, %xh
  %i.next = add i64 %i, 1
  %done = icmp eq i64 %i.next, 64
  br i1 %done, label %exit, label %loop
exit:
  %r0 = insertvalue { i64, i64 } poison, i64 %lo.next, 0
  %r1 = insertvalue { i64, i64 } %r0, i64 %hi.next, 1
  ret { i64, i64 } %r1
}
";

/// The AES S-box (FIPS-197): the multiplicative inverse in GF(2^8) followed by the affine map.
pub(super) fn aes_sbox() -> [u8; 256] {
    let mul = |mut a: u8, mut b: u8| {
        let mut p = 0u8;
        while b != 0 {
            if b & 1 != 0 {
                p ^= a;
            }
            let hi = a & 0x80;
            a <<= 1;
            if hi != 0 {
                a ^= 0x1B;
            }
            b >>= 1;
        }
        p
    };
    let mut sbox = [0u8; 256];
    for (x, s) in sbox.iter_mut().enumerate() {
        let x = x as u8;
        let inv = if x == 0 {
            0
        } else {
            (1..=255u8).find(|&y| mul(x, y) == 1).unwrap_or(0)
        };
        *s = inv
            ^ inv.rotate_left(1)
            ^ inv.rotate_left(2)
            ^ inv.rotate_left(3)
            ^ inv.rotate_left(4)
            ^ 0x63;
    }
    sbox
}

/// `@__playgta6_aes_sbox` and `@__playgta6_aes_inv_sbox` (`[256 x i8]` constants).
pub(super) fn aes_tables_ir() -> String {
    let sbox = aes_sbox();
    let mut inv = [0u8; 256];
    for (i, &s) in sbox.iter().enumerate() {
        inv[s as usize] = i as u8;
    }
    let text = |t: &[u8; 256]| t.iter().map(|b| format!("\\{b:02X}")).collect::<String>();
    format!(
        "@__playgta6_aes_sbox = internal unnamed_addr constant [256 x i8] c\"{}\"\n\
         @__playgta6_aes_inv_sbox = internal unnamed_addr constant [256 x i8] c\"{}\"\n",
        text(&sbox),
        text(&inv)
    )
}

/// Outlined `<16 x i8> __playgta6_aes_{,inv_}sub_bytes(<16 x i8>)` helper (`noinline`), avoiding
/// 80-instruction inline S-box expansion at every `aesenc`/`aesdec`/`aeskeygenassist` round.
pub(super) fn aes_sub_bytes_ir(inverse: bool) -> String {
    let (name, table) = if inverse {
        ("@__playgta6_aes_inv_sub_bytes", "@__playgta6_aes_inv_sbox")
    } else {
        ("@__playgta6_aes_sub_bytes", "@__playgta6_aes_sbox")
    };
    let mut f = Ir::new(&format!(
        "define internal <16 x i8> {name}(<16 x i8> %s) unnamed_addr noinline nounwind readonly willreturn #0 {{\nentry:"
    ));
    let mut acc = "poison".to_string();
    for l in 0..16 {
        let b = f.v(&format!("extractelement <16 x i8> %s, i32 {l}"));
        let idx = f.v(&format!("zext i8 {b} to i64"));
        let ptr = f.v(&format!(
            "getelementptr inbounds [256 x i8], ptr {table}, i64 0, i64 {idx}"
        ));
        let x = f.v(&format!("load i8, ptr {ptr}"));
        acc = f.v(&format!("insertelement <16 x i8> {acc}, i8 {x}, i32 {l}"));
    }
    f.line(&format!("  ret <16 x i8> {acc}\n}}"));
    f.out
}

/// `{ result, flags } __playgta6_pcmpstr(imm8, a, b, len_a, len_b, implicit)`: the SSE4.2 string
/// compare core shared by `pcmp{i,e}str{i,m}` (Intel SDM "Packed Compare Implicit/Explicit Length
/// Strings"). `a` is the first operand, `b` the second (the string). With `implicit` the lengths
/// are the positions of the first zero element (or the element count); otherwise `len_a`/`len_b`
/// are the signed register values, taken as absolute values and clamped to the element count.
/// `result` is IntRes2 (one bit per element), `flags` holds CF (bit 0), ZF (1), SF (2), OF (3).
/// Vectorized with `@llvm.wasm.bitmask.v16i8` / `@llvm.wasm.bitmask.v8i16` (`O(la)` SIMD128 loops
/// with early exit on `EqualOrdered` and a single 16-byte stack spill for `a` instead of 256
/// scalar inner iterations). Needs `@llvm.cttz.i32` and `@llvm.wasm.bitmask.{v16i8,v8i16}`.
pub(super) const PCMPSTR_IR: &str = "\
define internal { i32, i32 } @__playgta6_pcmpstr(i32 %imm, <2 x i64> %a, <2 x i64> %b, i64 %la0, i64 %lb0, i1 %implicit) unnamed_addr noinline nounwind readnone willreturn #0 {
entry:
  %abuf = alloca <2 x i64>, align 16
  store <2 x i64> %a, ptr %abuf, align 16
  %w = and i32 %imm, 1
  %isword = icmp ne i32 %w, 0
  %sg = and i32 %imm, 2
  %issigned = icmp ne i32 %sg, 0
  %n = select i1 %isword, i32 8, i32 16
  %n64 = zext i32 %n to i64
  %aggs = lshr i32 %imm, 2
  %agg = and i32 %aggs, 3
  %pols = lshr i32 %imm, 4
  %pol = and i32 %pols, 3
  %a8 = bitcast <2 x i64> %a to <16 x i8>
  %a16 = bitcast <2 x i64> %a to <8 x i16>
  %b8 = bitcast <2 x i64> %b to <16 x i8>
  %b16 = bitcast <2 x i64> %b to <8 x i16>
  %nbit = shl i32 1, %n
  %nm1 = sub i32 %nbit, 1
  %za = icmp eq <16 x i8> %a8, zeroinitializer
  %zam8 = sext <16 x i1> %za to <16 x i8>
  %zab = call i32 @llvm.wasm.bitmask.v16i8(<16 x i8> %zam8)
  %zaw = icmp eq <8 x i16> %a16, zeroinitializer
  %zam16 = sext <8 x i1> %zaw to <8 x i16>
  %zawb = call i32 @llvm.wasm.bitmask.v8i16(<8 x i16> %zam16)
  %zam = select i1 %isword, i32 %zawb, i32 %zab
  %zal = or i32 %zam, %nbit
  %lai = call i32 @llvm.cttz.i32(i32 %zal, i1 true)
  %zb = icmp eq <16 x i8> %b8, zeroinitializer
  %zbm8 = sext <16 x i1> %zb to <16 x i8>
  %zbb = call i32 @llvm.wasm.bitmask.v16i8(<16 x i8> %zbm8)
  %zbw = icmp eq <8 x i16> %b16, zeroinitializer
  %zbm16 = sext <8 x i1> %zbw to <8 x i16>
  %zbwb = call i32 @llvm.wasm.bitmask.v8i16(<8 x i16> %zbm16)
  %zbm = select i1 %isword, i32 %zbwb, i32 %zbb
  %zbl = or i32 %zbm, %nbit
  %lbi = call i32 @llvm.cttz.i32(i32 %zbl, i1 true)
  %lan = icmp slt i64 %la0, 0
  %laneg = sub i64 0, %la0
  %laabs = select i1 %lan, i64 %laneg, i64 %la0
  %labig = icmp ugt i64 %laabs, %n64
  %lac = select i1 %labig, i64 %n64, i64 %laabs
  %lae = trunc i64 %lac to i32
  %la = select i1 %implicit, i32 %lai, i32 %lae
  %lbn = icmp slt i64 %lb0, 0
  %lbneg = sub i64 0, %lb0
  %lbabs = select i1 %lbn, i64 %lbneg, i64 %lb0
  %lbbig = icmp ugt i64 %lbabs, %n64
  %lbc = select i1 %lbbig, i64 %n64, i64 %lbabs
  %lbe = trunc i64 %lbc to i32
  %lb = select i1 %implicit, i32 %lbi, i32 %lbe
  %vb = shl i32 1, %lb
  %vm = sub i32 %vb, 1
  br i1 %isword, label %w_disp, label %b_disp
b_disp:
  switch i32 %agg, label %b_ord [
    i32 0, label %b_any
    i32 1, label %b_rng
    i32 2, label %b_each
  ]
b_any:
  %ba.z1 = icmp eq i32 %la, 0
  %ba.z2 = icmp eq i32 %vm, 0
  %ba.skip = or i1 %ba.z1, %ba.z2
  br i1 %ba.skip, label %fin, label %b_any_loop
b_any_loop:
  %ba.i = phi i32 [ 0, %b_any ], [ %ba.in, %b_any_loop ]
  %ba.acc = phi i32 [ 0, %b_any ], [ %ba.accn, %b_any_loop ]
  %ba.i64 = zext i32 %ba.i to i64
  %ba.p = getelementptr inbounds i8, ptr %abuf, i64 %ba.i64
  %ba.c = load i8, ptr %ba.p, align 1
  %ba.v0 = insertelement <16 x i8> poison, i8 %ba.c, i32 0
  %ba.vs = shufflevector <16 x i8> %ba.v0, <16 x i8> poison, <16 x i32> zeroinitializer
  %ba.eq = icmp eq <16 x i8> %ba.vs, %b8
  %ba.m = sext <16 x i1> %ba.eq to <16 x i8>
  %ba.bm = call i32 @llvm.wasm.bitmask.v16i8(<16 x i8> %ba.m)
  %ba.accn = or i32 %ba.acc, %ba.bm
  %ba.in = add nuw nsw i32 %ba.i, 1
  %ba.done = icmp eq i32 %ba.in, %la
  br i1 %ba.done, label %b_any_done, label %b_any_loop
b_any_done:
  %ba.res = and i32 %ba.accn, %vm
  br label %fin
b_rng:
  %br.pairs = and i32 %la, -2
  %br.z1 = icmp eq i32 %br.pairs, 0
  %br.z2 = icmp eq i32 %vm, 0
  %br.skip = or i1 %br.z1, %br.z2
  br i1 %br.skip, label %fin, label %b_rng_pre
b_rng_pre:
  %br.sb = select i1 %issigned, i8 -128, i8 0
  %br.sv0 = insertelement <16 x i8> poison, i8 %br.sb, i32 0
  %br.sv = shufflevector <16 x i8> %br.sv0, <16 x i8> poison, <16 x i32> zeroinitializer
  %br.badj = xor <16 x i8> %b8, %br.sv
  br label %b_rng_loop
b_rng_loop:
  %br.i = phi i32 [ 0, %b_rng_pre ], [ %br.in, %b_rng_loop ]
  %br.acc = phi i32 [ 0, %b_rng_pre ], [ %br.accn, %b_rng_loop ]
  %br.i64 = zext i32 %br.i to i64
  %br.p0 = getelementptr inbounds i8, ptr %abuf, i64 %br.i64
  %br.lo0 = load i8, ptr %br.p0, align 1
  %br.p1 = getelementptr inbounds i8, ptr %br.p0, i64 1
  %br.hi0 = load i8, ptr %br.p1, align 1
  %br.lo = xor i8 %br.lo0, %br.sb
  %br.hi = xor i8 %br.hi0, %br.sb
  %br.lv0 = insertelement <16 x i8> poison, i8 %br.lo, i32 0
  %br.lv = shufflevector <16 x i8> %br.lv0, <16 x i8> poison, <16 x i32> zeroinitializer
  %br.hv0 = insertelement <16 x i8> poison, i8 %br.hi, i32 0
  %br.hv = shufflevector <16 x i8> %br.hv0, <16 x i8> poison, <16 x i32> zeroinitializer
  %br.ge = icmp uge <16 x i8> %br.badj, %br.lv
  %br.le = icmp ule <16 x i8> %br.badj, %br.hv
  %br.inr = and <16 x i1> %br.ge, %br.le
  %br.m = sext <16 x i1> %br.inr to <16 x i8>
  %br.bm = call i32 @llvm.wasm.bitmask.v16i8(<16 x i8> %br.m)
  %br.accn = or i32 %br.acc, %br.bm
  %br.in = add nuw nsw i32 %br.i, 2
  %br.done = icmp eq i32 %br.in, %br.pairs
  br i1 %br.done, label %b_rng_done, label %b_rng_loop
b_rng_done:
  %br.res = and i32 %br.accn, %vm
  br label %fin
b_each:
  %be.eq = icmp eq <16 x i8> %a8, %b8
  %be.m = sext <16 x i1> %be.eq to <16 x i8>
  %be.bm = call i32 @llvm.wasm.bitmask.v16i8(<16 x i8> %be.m)
  %be.va0 = shl i32 1, %la
  %be.va = sub i32 %be.va0, 1
  %be.bv = and i32 %be.va, %vm
  %be.ev = and i32 %be.bm, %be.bv
  %be.or = or i32 %be.va, %vm
  %be.bi = xor i32 %be.or, 65535
  %be.res = or i32 %be.ev, %be.bi
  br label %fin
b_ord:
  %bo.skip = icmp eq i32 %la, 0
  br i1 %bo.skip, label %fin, label %b_ord_loop
b_ord_loop:
  %bo.i = phi i32 [ 0, %b_ord ], [ %bo.in, %b_ord_loop ]
  %bo.acc = phi i32 [ 65535, %b_ord ], [ %bo.accn, %b_ord_loop ]
  %bo.i64 = zext i32 %bo.i to i64
  %bo.p = getelementptr inbounds i8, ptr %abuf, i64 %bo.i64
  %bo.c = load i8, ptr %bo.p, align 1
  %bo.v0 = insertelement <16 x i8> poison, i8 %bo.c, i32 0
  %bo.vs = shufflevector <16 x i8> %bo.v0, <16 x i8> poison, <16 x i32> zeroinitializer
  %bo.eq = icmp eq <16 x i8> %bo.vs, %b8
  %bo.m = sext <16 x i1> %bo.eq to <16 x i8>
  %bo.bm = call i32 @llvm.wasm.bitmask.v16i8(<16 x i8> %bo.m)
  %bo.bmv = and i32 %bo.bm, %vm
  %bo.pad = or i32 %bo.bmv, -65536
  %bo.sh = lshr i32 %bo.pad, %bo.i
  %bo.accn = and i32 %bo.acc, %bo.sh
  %bo.in = add nuw nsw i32 %bo.i, 1
  %bo.zero = icmp eq i32 %bo.accn, 0
  %bo.end = icmp eq i32 %bo.in, %la
  %bo.done = or i1 %bo.zero, %bo.end
  br i1 %bo.done, label %fin, label %b_ord_loop
w_disp:
  switch i32 %agg, label %w_ord [
    i32 0, label %w_any
    i32 1, label %w_rng
    i32 2, label %w_each
  ]
w_any:
  %wa.z1 = icmp eq i32 %la, 0
  %wa.z2 = icmp eq i32 %vm, 0
  %wa.skip = or i1 %wa.z1, %wa.z2
  br i1 %wa.skip, label %fin, label %w_any_loop
w_any_loop:
  %wa.i = phi i32 [ 0, %w_any ], [ %wa.in, %w_any_loop ]
  %wa.acc = phi i32 [ 0, %w_any ], [ %wa.accn, %w_any_loop ]
  %wa.i64 = zext i32 %wa.i to i64
  %wa.p = getelementptr inbounds i16, ptr %abuf, i64 %wa.i64
  %wa.c = load i16, ptr %wa.p, align 2
  %wa.v0 = insertelement <8 x i16> poison, i16 %wa.c, i32 0
  %wa.vs = shufflevector <8 x i16> %wa.v0, <8 x i16> poison, <8 x i32> zeroinitializer
  %wa.eq = icmp eq <8 x i16> %wa.vs, %b16
  %wa.m = sext <8 x i1> %wa.eq to <8 x i16>
  %wa.bm = call i32 @llvm.wasm.bitmask.v8i16(<8 x i16> %wa.m)
  %wa.accn = or i32 %wa.acc, %wa.bm
  %wa.in = add nuw nsw i32 %wa.i, 1
  %wa.done = icmp eq i32 %wa.in, %la
  br i1 %wa.done, label %w_any_done, label %w_any_loop
w_any_done:
  %wa.res = and i32 %wa.accn, %vm
  br label %fin
w_rng:
  %wr.pairs = and i32 %la, -2
  %wr.z1 = icmp eq i32 %wr.pairs, 0
  %wr.z2 = icmp eq i32 %vm, 0
  %wr.skip = or i1 %wr.z1, %wr.z2
  br i1 %wr.skip, label %fin, label %w_rng_pre
w_rng_pre:
  %wr.sb = select i1 %issigned, i16 -32768, i16 0
  %wr.sv0 = insertelement <8 x i16> poison, i16 %wr.sb, i32 0
  %wr.sv = shufflevector <8 x i16> %wr.sv0, <8 x i16> poison, <8 x i32> zeroinitializer
  %wr.badj = xor <8 x i16> %b16, %wr.sv
  br label %w_rng_loop
w_rng_loop:
  %wr.i = phi i32 [ 0, %w_rng_pre ], [ %wr.in, %w_rng_loop ]
  %wr.acc = phi i32 [ 0, %w_rng_pre ], [ %wr.accn, %w_rng_loop ]
  %wr.i64 = zext i32 %wr.i to i64
  %wr.p0 = getelementptr inbounds i16, ptr %abuf, i64 %wr.i64
  %wr.lo0 = load i16, ptr %wr.p0, align 2
  %wr.p1 = getelementptr inbounds i16, ptr %wr.p0, i64 1
  %wr.hi0 = load i16, ptr %wr.p1, align 2
  %wr.lo = xor i16 %wr.lo0, %wr.sb
  %wr.hi = xor i16 %wr.hi0, %wr.sb
  %wr.lv0 = insertelement <8 x i16> poison, i16 %wr.lo, i32 0
  %wr.lv = shufflevector <8 x i16> %wr.lv0, <8 x i16> poison, <8 x i32> zeroinitializer
  %wr.hv0 = insertelement <8 x i16> poison, i16 %wr.hi, i32 0
  %wr.hv = shufflevector <8 x i16> %wr.hv0, <8 x i16> poison, <8 x i32> zeroinitializer
  %wr.ge = icmp uge <8 x i16> %wr.badj, %wr.lv
  %wr.le = icmp ule <8 x i16> %wr.badj, %wr.hv
  %wr.inr = and <8 x i1> %wr.ge, %wr.le
  %wr.m = sext <8 x i1> %wr.inr to <8 x i16>
  %wr.bm = call i32 @llvm.wasm.bitmask.v8i16(<8 x i16> %wr.m)
  %wr.accn = or i32 %wr.acc, %wr.bm
  %wr.in = add nuw nsw i32 %wr.i, 2
  %wr.done = icmp eq i32 %wr.in, %wr.pairs
  br i1 %wr.done, label %w_rng_done, label %w_rng_loop
w_rng_done:
  %wr.res = and i32 %wr.accn, %vm
  br label %fin
w_each:
  %we.eq = icmp eq <8 x i16> %a16, %b16
  %we.m = sext <8 x i1> %we.eq to <8 x i16>
  %we.bm = call i32 @llvm.wasm.bitmask.v8i16(<8 x i16> %we.m)
  %we.va0 = shl i32 1, %la
  %we.va = sub i32 %we.va0, 1
  %we.bv = and i32 %we.va, %vm
  %we.ev = and i32 %we.bm, %we.bv
  %we.or = or i32 %we.va, %vm
  %we.bi = xor i32 %we.or, 255
  %we.res = or i32 %we.ev, %we.bi
  br label %fin
w_ord:
  %wo.skip = icmp eq i32 %la, 0
  br i1 %wo.skip, label %fin, label %w_ord_loop
w_ord_loop:
  %wo.i = phi i32 [ 0, %w_ord ], [ %wo.in, %w_ord_loop ]
  %wo.acc = phi i32 [ 255, %w_ord ], [ %wo.accn, %w_ord_loop ]
  %wo.i64 = zext i32 %wo.i to i64
  %wo.p = getelementptr inbounds i16, ptr %abuf, i64 %wo.i64
  %wo.c = load i16, ptr %wo.p, align 2
  %wo.v0 = insertelement <8 x i16> poison, i16 %wo.c, i32 0
  %wo.vs = shufflevector <8 x i16> %wo.v0, <8 x i16> poison, <8 x i32> zeroinitializer
  %wo.eq = icmp eq <8 x i16> %wo.vs, %b16
  %wo.m = sext <8 x i1> %wo.eq to <8 x i16>
  %wo.bm = call i32 @llvm.wasm.bitmask.v8i16(<8 x i16> %wo.m)
  %wo.bmv = and i32 %wo.bm, %vm
  %wo.pad = or i32 %wo.bmv, 65280
  %wo.sh = lshr i32 %wo.pad, %wo.i
  %wo.accn = and i32 %wo.acc, %wo.sh
  %wo.in = add nuw nsw i32 %wo.i, 1
  %wo.zero = icmp eq i32 %wo.accn, 0
  %wo.end = icmp eq i32 %wo.in, %la
  %wo.done = or i1 %wo.zero, %wo.end
  br i1 %wo.done, label %fin, label %w_ord_loop
fin:
  %r1 = phi i32 [ 0, %b_any ], [ %ba.res, %b_any_done ], [ 0, %b_rng ], [ %br.res, %b_rng_done ], [ %be.res, %b_each ], [ 65535, %b_ord ], [ %bo.accn, %b_ord_loop ], [ 0, %w_any ], [ %wa.res, %w_any_done ], [ 0, %w_rng ], [ %wr.res, %w_rng_done ], [ %we.res, %w_each ], [ 255, %w_ord ], [ %wo.accn, %w_ord_loop ]
  %p1 = icmp eq i32 %pol, 1
  %p3 = icmp eq i32 %pol, 3
  %x3 = select i1 %p3, i32 %vm, i32 0
  %x = select i1 %p1, i32 %nm1, i32 %x3
  %res = xor i32 %r1, %x
  %cfb = icmp ne i32 %res, 0
  %cf = zext i1 %cfb to i32
  %zfb = icmp ult i32 %lb, %n
  %zf0 = zext i1 %zfb to i32
  %zf = shl i32 %zf0, 1
  %sfb = icmp ult i32 %la, %n
  %sf0 = zext i1 %sfb to i32
  %sf = shl i32 %sf0, 2
  %of0 = and i32 %res, 1
  %of = shl i32 %of0, 3
  %f1 = or i32 %cf, %zf
  %f2 = or i32 %f1, %sf
  %flags = or i32 %f2, %of
  %r.0 = insertvalue { i32, i32 } poison, i32 %res, 0
  %r.1 = insertvalue { i32, i32 } %r.0, i32 %flags, 1
  ret { i32, i32 } %r.1
}
";
