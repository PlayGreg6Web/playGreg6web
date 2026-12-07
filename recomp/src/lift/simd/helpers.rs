//! Module-level helpers of the SIMD lifter: carry-less multiplication (`@__playgta6_clmul`),
//! parallel bit-sliced AES S-boxes (`@__playgta6_aes_{,inv_}sub_bytes`), and SSE4.2 string
//! compare (`@__playgta6_pcmpstr`).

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

    fn v16_xor(&mut self, a: &str, b: &str) -> String {
        self.v(&format!("xor <16 x i8> {a}, {b}"))
    }

    fn v16_and(&mut self, a: &str, b: &str) -> String {
        self.v(&format!("and <16 x i8> {a}, {b}"))
    }

    fn v16_or(&mut self, a: &str, b: &str) -> String {
        self.v(&format!("or <16 x i8> {a}, {b}"))
    }

    fn v16_shl(&mut self, a: &str, n: u8) -> String {
        if n == 1 {
            self.v(&format!("add <16 x i8> {a}, {a}"))
        } else {
            self.v(&format!("shl <16 x i8> {a}, {}", v16_splat(n)))
        }
    }

    fn v16_lshr(&mut self, a: &str, n: u8) -> String {
        self.v(&format!("lshr <16 x i8> {a}, {}", v16_splat(n)))
    }
}

fn v16_splat(val: u8) -> String {
    let elem = format!("i8 {}", val as i8);
    let lanes = [elem.as_str(); 16].join(", ");
    format!("<{lanes}>")
}

/// `{lo, hi} = __playgta6_clmul(a, b)`: straight-line carry-less 64 x 64 -> 128-bit product.
///
/// Uses Karatsuba decomposition into three 32 x 32 -> 64 carry-less products (`lo`, `hi` in
/// parallel in `<2 x i64>`, and `mid` across `<2 x i64>` lanes), each computed via 4-bit-spaced
/// ordinary integer multiplications (`i64x2.mul`): with 4-bit spacing on 32-bit operands, at most
/// 8 bit products sum at any position (`8 <= 15`), so adjacent residue lanes never carry into one
/// another and `0x8888_8888^2 < 2^64` never overflows. Zero loops, zero branches, zero memory
/// accesses, and target-independent across Wasm64 SIMD128 and native x86-64.
pub(super) const CLMUL_IR: &str = "\
define internal { i64, i64 } @__playgta6_clmul(i64 %a, i64 %b) unnamed_addr noinline nounwind readnone willreturn #0 {
entry:
  %a.lo = and i64 %a, 4294967295
  %a.hi = lshr i64 %a, 32
  %a.v0 = insertelement <2 x i64> poison, i64 %a.lo, i32 0
  %a.v = insertelement <2 x i64> %a.v0, i64 %a.hi, i32 1
  %b.lo = and i64 %b, 4294967295
  %b.hi = lshr i64 %b, 32
  %b.v0 = insertelement <2 x i64> poison, i64 %b.lo, i32 0
  %b.v = insertelement <2 x i64> %b.v0, i64 %b.hi, i32 1
  %a0 = and <2 x i64> %a.v, <i64 286331153, i64 286331153>
  %a1 = and <2 x i64> %a.v, <i64 572662306, i64 572662306>
  %a2 = and <2 x i64> %a.v, <i64 1145324612, i64 1145324612>
  %a3 = and <2 x i64> %a.v, <i64 2290649224, i64 2290649224>
  %b0 = and <2 x i64> %b.v, <i64 286331153, i64 286331153>
  %b1 = and <2 x i64> %b.v, <i64 572662306, i64 572662306>
  %b2 = and <2 x i64> %b.v, <i64 1145324612, i64 1145324612>
  %b3 = and <2 x i64> %b.v, <i64 2290649224, i64 2290649224>
  %z0.0 = mul <2 x i64> %a0, %b0
  %z0.1 = mul <2 x i64> %a1, %b3
  %z0.2 = mul <2 x i64> %a2, %b2
  %z0.3 = mul <2 x i64> %a3, %b1
  %z0.a = xor <2 x i64> %z0.0, %z0.1
  %z0.b = xor <2 x i64> %z0.2, %z0.3
  %z0.c = xor <2 x i64> %z0.a, %z0.b
  %z0 = and <2 x i64> %z0.c, <i64 1229782938247303441, i64 1229782938247303441>
  %z1.0 = mul <2 x i64> %a0, %b1
  %z1.1 = mul <2 x i64> %a1, %b0
  %z1.2 = mul <2 x i64> %a2, %b3
  %z1.3 = mul <2 x i64> %a3, %b2
  %z1.a = xor <2 x i64> %z1.0, %z1.1
  %z1.b = xor <2 x i64> %z1.2, %z1.3
  %z1.c = xor <2 x i64> %z1.a, %z1.b
  %z1 = and <2 x i64> %z1.c, <i64 2459565876494606882, i64 2459565876494606882>
  %z2.0 = mul <2 x i64> %a0, %b2
  %z2.1 = mul <2 x i64> %a1, %b1
  %z2.2 = mul <2 x i64> %a2, %b0
  %z2.3 = mul <2 x i64> %a3, %b3
  %z2.a = xor <2 x i64> %z2.0, %z2.1
  %z2.b = xor <2 x i64> %z2.2, %z2.3
  %z2.c = xor <2 x i64> %z2.a, %z2.b
  %z2 = and <2 x i64> %z2.c, <i64 4919131752989213764, i64 4919131752989213764>
  %z3.0 = mul <2 x i64> %a0, %b3
  %z3.1 = mul <2 x i64> %a1, %b2
  %z3.2 = mul <2 x i64> %a2, %b1
  %z3.3 = mul <2 x i64> %a3, %b0
  %z3.a = xor <2 x i64> %z3.0, %z3.1
  %z3.b = xor <2 x i64> %z3.2, %z3.3
  %z3.c = xor <2 x i64> %z3.a, %z3.b
  %z3 = and <2 x i64> %z3.c, <i64 -8608480567731124088, i64 -8608480567731124088>
  %lh.0 = or <2 x i64> %z0, %z1
  %lh.1 = or <2 x i64> %z2, %z3
  %lh = or <2 x i64> %lh.0, %lh.1
  %lo = extractelement <2 x i64> %lh, i32 0
  %hi = extractelement <2 x i64> %lh, i32 1
  %am = xor i64 %a.lo, %a.hi
  %bm = xor i64 %b.lo, %b.hi
  %am.v0 = insertelement <2 x i64> poison, i64 %am, i32 0
  %am.v = shufflevector <2 x i64> %am.v0, <2 x i64> poison, <2 x i32> zeroinitializer
  %bm.v0 = insertelement <2 x i64> poison, i64 %bm, i32 0
  %bm.v = shufflevector <2 x i64> %bm.v0, <2 x i64> poison, <2 x i32> zeroinitializer
  %ma0 = and <2 x i64> %am.v, <i64 286331153, i64 286331153>
  %ma1 = and <2 x i64> %am.v, <i64 572662306, i64 572662306>
  %ma2 = and <2 x i64> %am.v, <i64 1145324612, i64 1145324612>
  %ma3 = and <2 x i64> %am.v, <i64 2290649224, i64 2290649224>
  %mb01 = and <2 x i64> %bm.v, <i64 286331153, i64 572662306>
  %mb23 = and <2 x i64> %bm.v, <i64 1145324612, i64 2290649224>
  %mb30 = shufflevector <2 x i64> %mb23, <2 x i64> %mb01, <2 x i32> <i32 1, i32 2>
  %mb12 = shufflevector <2 x i64> %mb01, <2 x i64> %mb23, <2 x i32> <i32 1, i32 2>
  %mp0 = mul <2 x i64> %ma0, %mb01
  %mp1 = mul <2 x i64> %ma1, %mb30
  %mp2 = mul <2 x i64> %ma2, %mb23
  %mp3 = mul <2 x i64> %ma3, %mb12
  %mpa = xor <2 x i64> %mp0, %mp1
  %mpb = xor <2 x i64> %mp2, %mp3
  %mpc = xor <2 x i64> %mpa, %mpb
  %mz01 = and <2 x i64> %mpc, <i64 1229782938247303441, i64 2459565876494606882>
  %mq0 = mul <2 x i64> %ma0, %mb23
  %mq1 = mul <2 x i64> %ma1, %mb12
  %mq2 = mul <2 x i64> %ma2, %mb01
  %mq3 = mul <2 x i64> %ma3, %mb30
  %mqa = xor <2 x i64> %mq0, %mq1
  %mqb = xor <2 x i64> %mq2, %mq3
  %mqc = xor <2 x i64> %mqa, %mqb
  %mz23 = and <2 x i64> %mqc, <i64 4919131752989213764, i64 -8608480567731124088>
  %mz = or <2 x i64> %mz01, %mz23
  %mz.l = extractelement <2 x i64> %mz, i32 0
  %mz.h = extractelement <2 x i64> %mz, i32 1
  %mid = or i64 %mz.l, %mz.h
  %m0 = xor i64 %mid, %lo
  %m = xor i64 %m0, %hi
  %m.shl = shl i64 %m, 32
  %m.shr = lshr i64 %m, 32
  %res.lo = xor i64 %lo, %m.shl
  %res.hi = xor i64 %hi, %m.shr
  %r0 = insertvalue { i64, i64 } poison, i64 %res.lo, 0
  %r1 = insertvalue { i64, i64 } %r0, i64 %res.hi, 1
  ret { i64, i64 } %r1
}
";

/// AES lookup tables are no longer needed: [`aes_sub_bytes_ir`] evaluates all 16 bytes in
/// parallel via pure SIMD128 GF(2^4)^2 tower-field arithmetic with zero memory loads.
pub(super) fn aes_tables_ir() -> String {
    String::new()
}

/// Linear part of the inverse AES affine map on all 16 bytes: `rotl8(v, 1) ^ rotl8(v, 3) ^ rotl8(v, 6)`.
fn aes_inv_affine_lin(f: &mut Ir, v: &str) -> String {
    let l1 = f.v16_shl(v, 1);
    let r7 = f.v16_lshr(v, 7);
    let rot1 = f.v16_or(&l1, &r7);
    let l3 = f.v16_shl(v, 3);
    let r5 = f.v16_lshr(v, 5);
    let rot3 = f.v16_or(&l3, &r5);
    let l6 = f.v16_shl(v, 6);
    let r2 = f.v16_lshr(v, 2);
    let rot6 = f.v16_or(&l6, &r2);
    let t = f.v16_xor(&rot1, &rot3);
    f.v16_xor(&t, &rot6)
}

/// Boyar-Peralta (2012) depth-16 bit-sliced GF(2^4)^2 AES S-box linear output (`SBox(v) ^ 0x63`),
/// computed across all 16 lanes of `<16 x i8>` simultaneously. Each intermediate holds its logic
/// value in bit 0 of every lane (upper bits 1..7 never affect bit 0 under bitwise `and`/`xor`)
/// and is packed back into `<16 x i8>` with a binary `or` tree.
fn aes_sbox_lin(f: &mut Ir, v: &str) -> String {
    let u0 = f.v16_lshr(v, 7);
    let u1 = f.v16_lshr(v, 6);
    let u2 = f.v16_lshr(v, 5);
    let u3 = f.v16_lshr(v, 4);
    let u4 = f.v16_lshr(v, 3);
    let u5 = f.v16_lshr(v, 2);
    let u6 = f.v16_lshr(v, 1);
    let u7 = v.to_string();

    // Top linear transformation (standard basis -> normal basis in GF((2^2)^2)^2).
    let y14 = f.v16_xor(&u3, &u5);
    let y13 = f.v16_xor(&u0, &u6);
    let y9 = f.v16_xor(&u0, &u3);
    let y8 = f.v16_xor(&u0, &u5);
    let t0 = f.v16_xor(&u1, &u2);
    let y1 = f.v16_xor(&t0, &u7);
    let y4 = f.v16_xor(&y1, &u3);
    let y12 = f.v16_xor(&y13, &y14);
    let y2 = f.v16_xor(&y1, &u0);
    let y5 = f.v16_xor(&y1, &u6);
    let y3 = f.v16_xor(&y5, &y8);
    let t1 = f.v16_xor(&u4, &y12);
    let y15 = f.v16_xor(&t1, &u5);
    let y20 = f.v16_xor(&t1, &u1);
    let y6 = f.v16_xor(&y15, &u7);
    let y10 = f.v16_xor(&y15, &t0);
    let y11 = f.v16_xor(&y20, &y9);
    let y7 = f.v16_xor(&u7, &y11);
    let y17 = f.v16_xor(&y10, &y11);
    let y19 = f.v16_xor(&y10, &y8);
    let y16 = f.v16_xor(&t0, &y11);
    let y21 = f.v16_xor(&y13, &y16);
    let y18 = f.v16_xor(&u0, &y16);

    // Middle nonlinear GF(2^8) inversion (32 AND + 30 XOR gates).
    let t2 = f.v16_and(&y12, &y15);
    let t3 = f.v16_and(&y3, &y6);
    let t4 = f.v16_xor(&t3, &t2);
    let t5 = f.v16_and(&y4, &u7);
    let t6 = f.v16_xor(&t5, &t2);
    let t7 = f.v16_and(&y13, &y16);
    let t8 = f.v16_and(&y5, &y1);
    let t9 = f.v16_xor(&t8, &t7);
    let t10 = f.v16_and(&y2, &y7);
    let t11 = f.v16_xor(&t10, &t7);
    let t12 = f.v16_and(&y9, &y11);
    let t13 = f.v16_and(&y14, &y17);
    let t14 = f.v16_xor(&t13, &t12);
    let t15 = f.v16_and(&y8, &y10);
    let t16 = f.v16_xor(&t15, &t12);
    let t17 = f.v16_xor(&t4, &t14);
    let t18 = f.v16_xor(&t6, &t16);
    let t19 = f.v16_xor(&t9, &t14);
    let t20 = f.v16_xor(&t11, &t16);
    let t21 = f.v16_xor(&t17, &y20);
    let t22 = f.v16_xor(&t18, &y19);
    let t23 = f.v16_xor(&t19, &y21);
    let t24 = f.v16_xor(&t20, &y18);
    let t25 = f.v16_xor(&t21, &t22);
    let t26 = f.v16_and(&t21, &t23);
    let t27 = f.v16_xor(&t24, &t26);
    let t28 = f.v16_and(&t25, &t27);
    let t29 = f.v16_xor(&t28, &t22);
    let t30 = f.v16_xor(&t23, &t24);
    let t31 = f.v16_xor(&t22, &t26);
    let t32 = f.v16_and(&t31, &t30);
    let t33 = f.v16_xor(&t32, &t24);
    let t34 = f.v16_xor(&t23, &t33);
    let t35 = f.v16_xor(&t27, &t33);
    let t36 = f.v16_and(&t24, &t35);
    let t37 = f.v16_xor(&t36, &t34);
    let t38 = f.v16_xor(&t27, &t36);
    let t39 = f.v16_and(&t29, &t38);
    let t40 = f.v16_xor(&t25, &t39);
    let t41 = f.v16_xor(&t40, &t37);
    let t42 = f.v16_xor(&t29, &t33);
    let t43 = f.v16_xor(&t29, &t40);
    let t44 = f.v16_xor(&t33, &t37);
    let t45 = f.v16_xor(&t42, &t41);
    let z0 = f.v16_and(&t44, &y15);
    let z1 = f.v16_and(&t37, &y6);
    let z2 = f.v16_and(&t33, &u7);
    let z3 = f.v16_and(&t43, &y16);
    let z4 = f.v16_and(&t40, &y1);
    let z5 = f.v16_and(&t29, &y7);
    let z6 = f.v16_and(&t42, &y11);
    let z7 = f.v16_and(&t45, &y17);
    let z8 = f.v16_and(&t41, &y10);
    let z9 = f.v16_and(&t44, &y12);
    let z10 = f.v16_and(&t37, &y3);
    let z11 = f.v16_and(&t33, &y4);
    let z12 = f.v16_and(&t43, &y13);
    let z13 = f.v16_and(&t40, &y5);
    let z14 = f.v16_and(&t29, &y2);
    let z15 = f.v16_and(&t42, &y9);
    let z16 = f.v16_and(&t45, &y14);
    let z17 = f.v16_and(&t41, &y8);

    // Bottom linear transformation (normal basis -> standard basis + linear AES affine).
    let t46 = f.v16_xor(&z15, &z16);
    let t47 = f.v16_xor(&z10, &z11);
    let t48 = f.v16_xor(&z5, &z13);
    let t49 = f.v16_xor(&z9, &z10);
    let t50 = f.v16_xor(&z2, &z12);
    let t51 = f.v16_xor(&z2, &z5);
    let t52 = f.v16_xor(&z7, &z8);
    let t53 = f.v16_xor(&z0, &z3);
    let t54 = f.v16_xor(&z6, &z7);
    let t55 = f.v16_xor(&z16, &z17);
    let t56 = f.v16_xor(&z12, &t48);
    let t57 = f.v16_xor(&t50, &t53);
    let t58 = f.v16_xor(&z4, &t46);
    let t59 = f.v16_xor(&z3, &t54);
    let t60 = f.v16_xor(&t46, &t57);
    let t61 = f.v16_xor(&z14, &t57);
    let t62 = f.v16_xor(&t52, &t58);
    let t63 = f.v16_xor(&t49, &t58);
    let t64 = f.v16_xor(&z4, &t59);
    let t65 = f.v16_xor(&t61, &t62);
    let t66 = f.v16_xor(&z1, &t63);
    let s0 = f.v16_xor(&t59, &t63);
    let s6 = f.v16_xor(&t56, &t62);
    let s7 = f.v16_xor(&t48, &t60);
    let t67 = f.v16_xor(&t64, &t65);
    let s3 = f.v16_xor(&t53, &t66);
    let s4 = f.v16_xor(&t51, &t66);
    let s5 = f.v16_xor(&t47, &t65);
    let s1 = f.v16_xor(&t64, &s3);
    let s2 = f.v16_xor(&t55, &t67);

    // Repack bit 0 of each plane `s0` (MSB) .. `s7` (LSB) into `<16 x i8>`.
    let one = v16_splat(1);
    let b7 = f.v16_shl(&s0, 7);
    let m6 = f.v16_and(&s1, &one);
    let b6 = f.v16_shl(&m6, 6);
    let m5 = f.v16_and(&s2, &one);
    let b5 = f.v16_shl(&m5, 5);
    let m4 = f.v16_and(&s3, &one);
    let b4 = f.v16_shl(&m4, 4);
    let m3 = f.v16_and(&s4, &one);
    let b3 = f.v16_shl(&m3, 3);
    let m2 = f.v16_and(&s5, &one);
    let b2 = f.v16_shl(&m2, 2);
    let m1 = f.v16_and(&s6, &one);
    let b1 = f.v16_shl(&m1, 1);
    let b0 = f.v16_and(&s7, &one);
    let o76 = f.v16_or(&b7, &b6);
    let o54 = f.v16_or(&b5, &b4);
    let o32 = f.v16_or(&b3, &b2);
    let o10 = f.v16_or(&b1, &b0);
    let ohi = f.v16_or(&o76, &o54);
    let olo = f.v16_or(&o32, &o10);
    f.v16_or(&ohi, &olo)
}

/// Outlined `<16 x i8> __playgta6_aes_{,inv_}sub_bytes(<16 x i8>)` helper (`noinline`, `readnone`):
/// evaluates all 16 bytes in parallel via the Boyar-Peralta GF(2^4)^2 circuit with zero memory
/// loads and zero scalar `extractelement`/`insertelement` traffic.
pub(super) fn aes_sub_bytes_ir(inverse: bool) -> String {
    let name = if inverse {
        "@__playgta6_aes_inv_sub_bytes"
    } else {
        "@__playgta6_aes_sub_bytes"
    };
    let mut f = Ir::new(&format!(
        "define internal <16 x i8> {name}(<16 x i8> %s) unnamed_addr noinline nounwind readnone willreturn #0 {{\nentry:"
    ));
    let res = if inverse {
        let x0 = f.v16_xor("%s", &v16_splat(0x63));
        let u = aes_inv_affine_lin(&mut f, &x0);
        let p = aes_sbox_lin(&mut f, &u);
        aes_inv_affine_lin(&mut f, &p)
    } else {
        let p = aes_sbox_lin(&mut f, "%s");
        f.v16_xor(&p, &v16_splat(0x63))
    };
    f.line(&format!("  ret <16 x i8> {res}\n}}"));
    f.out
}

/// `{ result, flags } __playgta6_pcmpstr(imm8, a, b, len_a, len_b, implicit)`: the SSE4.2 string
/// compare core shared by `pcmp{i,e}str{i,m}` (Intel SDM "Packed Compare Implicit/Explicit Length
/// Strings"). `a` is the first operand, `b` the second (the string). With `implicit` the lengths
/// are the positions of the first zero element (or the element count); otherwise `len_a`/`len_b`
/// are the signed register values, taken as absolute values and clamped to the element count.
/// `result` is IntRes2 (one bit per element), `flags` holds CF (bit 0), ZF (1), SF (2), OF (3).
/// Pure-register SIMD128 (`@llvm.wasm.bitmask.v16i8` / `@llvm.wasm.bitmask.v8i16`): zero stack
/// `alloca`s, rotating `shufflevector` over `a` in registers, width/mode-specialized length
/// computation, and early exit on `EqualOrdered`. Needs `@llvm.cttz.i32` and
/// `@llvm.wasm.bitmask.{v16i8,v8i16}`.
pub(super) const PCMPSTR_IR: &str = "\
define internal { i32, i32 } @__playgta6_pcmpstr(i32 %imm, <2 x i64> %a, <2 x i64> %b, i64 %la0, i64 %lb0, i1 %implicit) unnamed_addr noinline nounwind readnone willreturn #0 {
entry:
  %w = and i32 %imm, 1
  %isword = icmp ne i32 %w, 0
  %sg = and i32 %imm, 2
  %issigned = icmp ne i32 %sg, 0
  %aggs = lshr i32 %imm, 2
  %agg = and i32 %aggs, 3
  %pols = lshr i32 %imm, 4
  %pol = and i32 %pols, 3
  br i1 %isword, label %w_entry, label %b_entry
b_entry:
  %a8 = bitcast <2 x i64> %a to <16 x i8>
  %b8 = bitcast <2 x i64> %b to <16 x i8>
  br i1 %implicit, label %b_imp, label %b_exp
b_imp:
  %b.za = icmp eq <16 x i8> %a8, zeroinitializer
  %b.zam = sext <16 x i1> %b.za to <16 x i8>
  %b.zab = call i32 @llvm.wasm.bitmask.v16i8(<16 x i8> %b.zam)
  %b.zal = or i32 %b.zab, 65536
  %b.lai = call i32 @llvm.cttz.i32(i32 %b.zal, i1 true)
  %b.zb = icmp eq <16 x i8> %b8, zeroinitializer
  %b.zbm = sext <16 x i1> %b.zb to <16 x i8>
  %b.zbb = call i32 @llvm.wasm.bitmask.v16i8(<16 x i8> %b.zbm)
  %b.zbl = or i32 %b.zbb, 65536
  %b.lbi = call i32 @llvm.cttz.i32(i32 %b.zbl, i1 true)
  br label %b_disp
b_exp:
  %b.lan = icmp slt i64 %la0, 0
  %b.laneg = sub i64 0, %la0
  %b.laabs = select i1 %b.lan, i64 %b.laneg, i64 %la0
  %b.labig = icmp ugt i64 %b.laabs, 16
  %b.lac = select i1 %b.labig, i64 16, i64 %b.laabs
  %b.lae = trunc i64 %b.lac to i32
  %b.lbn = icmp slt i64 %lb0, 0
  %b.lbneg = sub i64 0, %lb0
  %b.lbabs = select i1 %b.lbn, i64 %b.lbneg, i64 %lb0
  %b.lbbig = icmp ugt i64 %b.lbabs, 16
  %b.lbc = select i1 %b.lbbig, i64 16, i64 %b.lbabs
  %b.lbe = trunc i64 %b.lbc to i32
  br label %b_disp
b_disp:
  %b.la = phi i32 [ %b.lai, %b_imp ], [ %b.lae, %b_exp ]
  %b.lb = phi i32 [ %b.lbi, %b_imp ], [ %b.lbe, %b_exp ]
  %b.vb = shl i32 1, %b.lb
  %b.vm = sub i32 %b.vb, 1
  switch i32 %agg, label %b_ord [
    i32 0, label %b_any
    i32 1, label %b_rng
    i32 2, label %b_each
  ]
b_any:
  %ba.z1 = icmp eq i32 %b.la, 0
  %ba.z2 = icmp eq i32 %b.vm, 0
  %ba.skip = or i1 %ba.z1, %ba.z2
  br i1 %ba.skip, label %b_fin, label %b_any_loop
b_any_loop:
  %ba.i = phi i32 [ 0, %b_any ], [ %ba.in, %b_any_loop ]
  %ba.acc = phi i32 [ 0, %b_any ], [ %ba.accn, %b_any_loop ]
  %ba.cur = phi <16 x i8> [ %a8, %b_any ], [ %ba.next, %b_any_loop ]
  %ba.vs = shufflevector <16 x i8> %ba.cur, <16 x i8> poison, <16 x i32> zeroinitializer
  %ba.eq = icmp eq <16 x i8> %ba.vs, %b8
  %ba.m = sext <16 x i1> %ba.eq to <16 x i8>
  %ba.bm = call i32 @llvm.wasm.bitmask.v16i8(<16 x i8> %ba.m)
  %ba.accn = or i32 %ba.acc, %ba.bm
  %ba.next = shufflevector <16 x i8> %ba.cur, <16 x i8> poison, <16 x i32> <i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15, i32 0>
  %ba.in = add nuw nsw i32 %ba.i, 1
  %ba.done = icmp eq i32 %ba.in, %b.la
  br i1 %ba.done, label %b_any_done, label %b_any_loop
b_any_done:
  %ba.res = and i32 %ba.accn, %b.vm
  br label %b_fin
b_rng:
  %br.pairs = and i32 %b.la, -2
  %br.z1 = icmp eq i32 %br.pairs, 0
  %br.z2 = icmp eq i32 %b.vm, 0
  %br.skip = or i1 %br.z1, %br.z2
  br i1 %br.skip, label %b_fin, label %b_rng_pre
b_rng_pre:
  %br.sv = select i1 %issigned, <16 x i8> <i8 -128, i8 -128, i8 -128, i8 -128, i8 -128, i8 -128, i8 -128, i8 -128, i8 -128, i8 -128, i8 -128, i8 -128, i8 -128, i8 -128, i8 -128, i8 -128>, <16 x i8> zeroinitializer
  %br.aadj = xor <16 x i8> %a8, %br.sv
  %br.badj = xor <16 x i8> %b8, %br.sv
  br label %b_rng_loop
b_rng_loop:
  %br.i = phi i32 [ 0, %b_rng_pre ], [ %br.in, %b_rng_loop ]
  %br.acc = phi i32 [ 0, %b_rng_pre ], [ %br.accn, %b_rng_loop ]
  %br.cur = phi <16 x i8> [ %br.aadj, %b_rng_pre ], [ %br.next, %b_rng_loop ]
  %br.lv = shufflevector <16 x i8> %br.cur, <16 x i8> poison, <16 x i32> zeroinitializer
  %br.hv = shufflevector <16 x i8> %br.cur, <16 x i8> poison, <16 x i32> <i32 1, i32 1, i32 1, i32 1, i32 1, i32 1, i32 1, i32 1, i32 1, i32 1, i32 1, i32 1, i32 1, i32 1, i32 1, i32 1>
  %br.ge = icmp uge <16 x i8> %br.badj, %br.lv
  %br.le = icmp ule <16 x i8> %br.badj, %br.hv
  %br.inr = and <16 x i1> %br.ge, %br.le
  %br.m = sext <16 x i1> %br.inr to <16 x i8>
  %br.bm = call i32 @llvm.wasm.bitmask.v16i8(<16 x i8> %br.m)
  %br.accn = or i32 %br.acc, %br.bm
  %br.next = shufflevector <16 x i8> %br.cur, <16 x i8> poison, <16 x i32> <i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15, i32 0, i32 1>
  %br.in = add nuw nsw i32 %br.i, 2
  %br.done = icmp eq i32 %br.in, %br.pairs
  br i1 %br.done, label %b_rng_done, label %b_rng_loop
b_rng_done:
  %br.res = and i32 %br.accn, %b.vm
  br label %b_fin
b_each:
  %be.eq = icmp eq <16 x i8> %a8, %b8
  %be.m = sext <16 x i1> %be.eq to <16 x i8>
  %be.bm = call i32 @llvm.wasm.bitmask.v16i8(<16 x i8> %be.m)
  %be.va0 = shl i32 1, %b.la
  %be.va = sub i32 %be.va0, 1
  %be.bv = and i32 %be.va, %b.vm
  %be.ev = and i32 %be.bm, %be.bv
  %be.or = or i32 %be.va, %b.vm
  %be.bi = xor i32 %be.or, 65535
  %be.res = or i32 %be.ev, %be.bi
  br label %b_fin
b_ord:
  %bo.skip = icmp eq i32 %b.la, 0
  br i1 %bo.skip, label %b_fin, label %b_ord_loop
b_ord_loop:
  %bo.i = phi i32 [ 0, %b_ord ], [ %bo.in, %b_ord_loop ]
  %bo.acc = phi i32 [ 65535, %b_ord ], [ %bo.accn, %b_ord_loop ]
  %bo.cur = phi <16 x i8> [ %a8, %b_ord ], [ %bo.next, %b_ord_loop ]
  %bo.vs = shufflevector <16 x i8> %bo.cur, <16 x i8> poison, <16 x i32> zeroinitializer
  %bo.eq = icmp eq <16 x i8> %bo.vs, %b8
  %bo.m = sext <16 x i1> %bo.eq to <16 x i8>
  %bo.bm = call i32 @llvm.wasm.bitmask.v16i8(<16 x i8> %bo.m)
  %bo.bmv = and i32 %bo.bm, %b.vm
  %bo.pad = or i32 %bo.bmv, -65536
  %bo.sh = lshr i32 %bo.pad, %bo.i
  %bo.accn = and i32 %bo.acc, %bo.sh
  %bo.next = shufflevector <16 x i8> %bo.cur, <16 x i8> poison, <16 x i32> <i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15, i32 0>
  %bo.in = add nuw nsw i32 %bo.i, 1
  %bo.zero = icmp eq i32 %bo.accn, 0
  %bo.end = icmp eq i32 %bo.in, %b.la
  %bo.done = or i1 %bo.zero, %bo.end
  br i1 %bo.done, label %b_fin, label %b_ord_loop
b_fin:
  %b.r1 = phi i32 [ 0, %b_any ], [ %ba.res, %b_any_done ], [ 0, %b_rng ], [ %br.res, %b_rng_done ], [ %be.res, %b_each ], [ 65535, %b_ord ], [ %bo.accn, %b_ord_loop ]
  br label %fin
w_entry:
  %a16 = bitcast <2 x i64> %a to <8 x i16>
  %b16 = bitcast <2 x i64> %b to <8 x i16>
  br i1 %implicit, label %w_imp, label %w_exp
w_imp:
  %w.za = icmp eq <8 x i16> %a16, zeroinitializer
  %w.zam = sext <8 x i1> %w.za to <8 x i16>
  %w.zab = call i32 @llvm.wasm.bitmask.v8i16(<8 x i16> %w.zam)
  %w.zal = or i32 %w.zab, 256
  %w.lai = call i32 @llvm.cttz.i32(i32 %w.zal, i1 true)
  %w.zb = icmp eq <8 x i16> %b16, zeroinitializer
  %w.zbm = sext <8 x i1> %w.zb to <8 x i16>
  %w.zbb = call i32 @llvm.wasm.bitmask.v8i16(<8 x i16> %w.zbm)
  %w.zbl = or i32 %w.zbb, 256
  %w.lbi = call i32 @llvm.cttz.i32(i32 %w.zbl, i1 true)
  br label %w_disp
w_exp:
  %w.lan = icmp slt i64 %la0, 0
  %w.laneg = sub i64 0, %la0
  %w.laabs = select i1 %w.lan, i64 %w.laneg, i64 %la0
  %w.labig = icmp ugt i64 %w.laabs, 8
  %w.lac = select i1 %w.labig, i64 8, i64 %w.laabs
  %w.lae = trunc i64 %w.lac to i32
  %w.lbn = icmp slt i64 %lb0, 0
  %w.lbneg = sub i64 0, %lb0
  %w.lbabs = select i1 %w.lbn, i64 %w.lbneg, i64 %lb0
  %w.lbbig = icmp ugt i64 %w.lbabs, 8
  %w.lbc = select i1 %w.lbbig, i64 8, i64 %w.lbabs
  %w.lbe = trunc i64 %w.lbc to i32
  br label %w_disp
w_disp:
  %w.la = phi i32 [ %w.lai, %w_imp ], [ %w.lae, %w_exp ]
  %w.lb = phi i32 [ %w.lbi, %w_imp ], [ %w.lbe, %w_exp ]
  %w.vb = shl i32 1, %w.lb
  %w.vm = sub i32 %w.vb, 1
  switch i32 %agg, label %w_ord [
    i32 0, label %w_any
    i32 1, label %w_rng
    i32 2, label %w_each
  ]
w_any:
  %wa.z1 = icmp eq i32 %w.la, 0
  %wa.z2 = icmp eq i32 %w.vm, 0
  %wa.skip = or i1 %wa.z1, %wa.z2
  br i1 %wa.skip, label %w_fin, label %w_any_loop
w_any_loop:
  %wa.i = phi i32 [ 0, %w_any ], [ %wa.in, %w_any_loop ]
  %wa.acc = phi i32 [ 0, %w_any ], [ %wa.accn, %w_any_loop ]
  %wa.cur = phi <8 x i16> [ %a16, %w_any ], [ %wa.next, %w_any_loop ]
  %wa.vs = shufflevector <8 x i16> %wa.cur, <8 x i16> poison, <8 x i32> zeroinitializer
  %wa.eq = icmp eq <8 x i16> %wa.vs, %b16
  %wa.m = sext <8 x i1> %wa.eq to <8 x i16>
  %wa.bm = call i32 @llvm.wasm.bitmask.v8i16(<8 x i16> %wa.m)
  %wa.accn = or i32 %wa.acc, %wa.bm
  %wa.next = shufflevector <8 x i16> %wa.cur, <8 x i16> poison, <8 x i32> <i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 0>
  %wa.in = add nuw nsw i32 %wa.i, 1
  %wa.done = icmp eq i32 %wa.in, %w.la
  br i1 %wa.done, label %w_any_done, label %w_any_loop
w_any_done:
  %wa.res = and i32 %wa.accn, %w.vm
  br label %w_fin
w_rng:
  %wr.pairs = and i32 %w.la, -2
  %wr.z1 = icmp eq i32 %wr.pairs, 0
  %wr.z2 = icmp eq i32 %w.vm, 0
  %wr.skip = or i1 %wr.z1, %wr.z2
  br i1 %wr.skip, label %w_fin, label %w_rng_pre
w_rng_pre:
  %wr.sv = select i1 %issigned, <8 x i16> <i16 -32768, i16 -32768, i16 -32768, i16 -32768, i16 -32768, i16 -32768, i16 -32768, i16 -32768>, <8 x i16> zeroinitializer
  %wr.aadj = xor <8 x i16> %a16, %wr.sv
  %wr.badj = xor <8 x i16> %b16, %wr.sv
  br label %w_rng_loop
w_rng_loop:
  %wr.i = phi i32 [ 0, %w_rng_pre ], [ %wr.in, %w_rng_loop ]
  %wr.acc = phi i32 [ 0, %w_rng_pre ], [ %wr.accn, %w_rng_loop ]
  %wr.cur = phi <8 x i16> [ %wr.aadj, %w_rng_pre ], [ %wr.next, %w_rng_loop ]
  %wr.lv = shufflevector <8 x i16> %wr.cur, <8 x i16> poison, <8 x i32> zeroinitializer
  %wr.hv = shufflevector <8 x i16> %wr.cur, <8 x i16> poison, <8 x i32> <i32 1, i32 1, i32 1, i32 1, i32 1, i32 1, i32 1, i32 1>
  %wr.ge = icmp uge <8 x i16> %wr.badj, %wr.lv
  %wr.le = icmp ule <8 x i16> %wr.badj, %wr.hv
  %wr.inr = and <8 x i1> %wr.ge, %wr.le
  %wr.m = sext <8 x i1> %wr.inr to <8 x i16>
  %wr.bm = call i32 @llvm.wasm.bitmask.v8i16(<8 x i16> %wr.m)
  %wr.accn = or i32 %wr.acc, %wr.bm
  %wr.next = shufflevector <8 x i16> %wr.cur, <8 x i16> poison, <8 x i32> <i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 0, i32 1>
  %wr.in = add nuw nsw i32 %wr.i, 2
  %wr.done = icmp eq i32 %wr.in, %wr.pairs
  br i1 %wr.done, label %w_rng_done, label %w_rng_loop
w_rng_done:
  %wr.res = and i32 %wr.accn, %w.vm
  br label %w_fin
w_each:
  %we.eq = icmp eq <8 x i16> %a16, %b16
  %we.m = sext <8 x i1> %we.eq to <8 x i16>
  %we.bm = call i32 @llvm.wasm.bitmask.v8i16(<8 x i16> %we.m)
  %we.va0 = shl i32 1, %w.la
  %we.va = sub i32 %we.va0, 1
  %we.bv = and i32 %we.va, %w.vm
  %we.ev = and i32 %we.bm, %we.bv
  %we.or = or i32 %we.va, %w.vm
  %we.bi = xor i32 %we.or, 255
  %we.res = or i32 %we.ev, %we.bi
  br label %w_fin
w_ord:
  %wo.skip = icmp eq i32 %w.la, 0
  br i1 %wo.skip, label %w_fin, label %w_ord_loop
w_ord_loop:
  %wo.i = phi i32 [ 0, %w_ord ], [ %wo.in, %w_ord_loop ]
  %wo.acc = phi i32 [ 255, %w_ord ], [ %wo.accn, %w_ord_loop ]
  %wo.cur = phi <8 x i16> [ %a16, %w_ord ], [ %wo.next, %w_ord_loop ]
  %wo.vs = shufflevector <8 x i16> %wo.cur, <8 x i16> poison, <8 x i32> zeroinitializer
  %wo.eq = icmp eq <8 x i16> %wo.vs, %b16
  %wo.m = sext <8 x i1> %wo.eq to <8 x i16>
  %wo.bm = call i32 @llvm.wasm.bitmask.v8i16(<8 x i16> %wo.m)
  %wo.bmv = and i32 %wo.bm, %w.vm
  %wo.pad = or i32 %wo.bmv, 65280
  %wo.sh = lshr i32 %wo.pad, %wo.i
  %wo.accn = and i32 %wo.acc, %wo.sh
  %wo.next = shufflevector <8 x i16> %wo.cur, <8 x i16> poison, <8 x i32> <i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 0>
  %wo.in = add nuw nsw i32 %wo.i, 1
  %wo.zero = icmp eq i32 %wo.accn, 0
  %wo.end = icmp eq i32 %wo.in, %w.la
  %wo.done = or i1 %wo.zero, %wo.end
  br i1 %wo.done, label %w_fin, label %w_ord_loop
w_fin:
  %w.r1 = phi i32 [ 0, %w_any ], [ %wa.res, %w_any_done ], [ 0, %w_rng ], [ %wr.res, %w_rng_done ], [ %we.res, %w_each ], [ 255, %w_ord ], [ %wo.accn, %w_ord_loop ]
  br label %fin
fin:
  %r1 = phi i32 [ %b.r1, %b_fin ], [ %w.r1, %w_fin ]
  %la = phi i32 [ %b.la, %b_fin ], [ %w.la, %w_fin ]
  %lb = phi i32 [ %b.lb, %b_fin ], [ %w.lb, %w_fin ]
  %vm = phi i32 [ %b.vm, %b_fin ], [ %w.vm, %w_fin ]
  %n = phi i32 [ 16, %b_fin ], [ 8, %w_fin ]
  %nm1 = phi i32 [ 65535, %b_fin ], [ 255, %w_fin ]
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
