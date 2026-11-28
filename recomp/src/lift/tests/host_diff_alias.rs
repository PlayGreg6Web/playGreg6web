//! Host-CPU differential tests for operand aliasing: forms whose destination is also one of the
//! sources (data, index, count, mask or control operand). Several instructions are lowered as
//! more than one partial write (one 128-bit lane or element at a time); a later part must not
//! read a source the earlier part already overwrote (`vpsrld ymm8, ymm9, xmm8`, #2267). See
//! [`simd_diff`](super::simd_diff) for the harness.

use iced_x86::code_asm::*;

use super::simd_diff::{Check, Feature, Kind, Op, check_ops, op};

const EXACT: Check = Check::Exact;
const N32: Check = Check::Nan(32);
const N64: Check = Check::Nan(64);
const AVX: Feature = Feature::Avx;
const AVX2: Feature = Feature::Avx2;

/// `vins ymm1, ymm2, ymm1`, `vins ymm1, ymm1, ymm2` and `vins ymm1, ymm1, ymm1`.
macro_rules! y3 {
    ($ops:ident, $f:expr, $k:expr, $c:expr, $vex:ident) => {{
        $ops.push(op($f, $k, $c, |a| a.$vex(ymm1, ymm2, ymm1)).cases(64));
        $ops.push(op($f, $k, $c, |a| a.$vex(ymm1, ymm1, ymm2)).cases(64));
        $ops.push(op($f, $k, $c, |a| a.$vex(ymm1, ymm1, ymm1)).cases(32));
    }};
}

/// `vins xmm1, xmm2, xmm1` plus the legacy `ins xmm1, xmm1`.
macro_rules! x3 {
    ($ops:ident, $f:expr, $k:expr, $c:expr, $leg:ident, $vex:ident) => {{
        $ops.push(op($f, $k, $c, |a| a.$leg(xmm1, xmm1)).cases(48));
        $ops.push(op(AVX, $k, $c, |a| a.$vex(xmm1, xmm2, xmm1)).cases(48));
    }};
}

const IMMS: [u32; 8] = [0x00, 0x01, 0x10, 0x1B, 0x4E, 0x8D, 0xE4, 0xFF];

#[test]
fn avx2_lane_split_forms_with_aliased_operands_match_the_host_cpu() {
    use Kind::{F32, F64, I8, I16, I32, I64};
    let mut ops: Vec<Op> = Vec::new();
    // Variable shifts: destination == count vector or == data.
    y3!(ops, AVX2, I32, EXACT, vpsllvd);
    y3!(ops, AVX2, I64, EXACT, vpsllvq);
    y3!(ops, AVX2, I32, EXACT, vpsrlvd);
    y3!(ops, AVX2, I64, EXACT, vpsrlvq);
    y3!(ops, AVX2, I32, EXACT, vpsravd);
    // Shifts by an XMM count, also with a VEX-128 destination == count.
    for sh in 0..8 {
        ops.push(
            op(AVX, I16, EXACT, move |a| match sh {
                0 => a.vpsllw(xmm1, xmm2, xmm1),
                1 => a.vpslld(xmm1, xmm2, xmm1),
                2 => a.vpsllq(xmm1, xmm2, xmm1),
                3 => a.vpsrlw(xmm1, xmm2, xmm1),
                4 => a.vpsrld(xmm1, xmm2, xmm1),
                5 => a.vpsrlq(xmm1, xmm2, xmm1),
                6 => a.vpsraw(xmm1, xmm2, xmm1),
                _ => a.vpsrad(xmm1, xmm2, xmm1),
            })
            .shift_count()
            .cases(42),
        );
    }
    // The same with in-range counts: a preceding shift leaves 0..31 in the count register.
    macro_rules! counted {
        ($($vex:ident),*) => {$(
            ops.push(
                op(AVX2, I32, EXACT, |a| {
                    a.vpsrlq(ymm1, ymm1, 59)?;
                    a.$vex(ymm1, ymm2, xmm1)
                })
                .cases(64),
            );
            ops.push(
                op(AVX, I32, EXACT, |a| {
                    a.vpsrlq(xmm1, xmm1, 59)?;
                    a.$vex(xmm1, xmm2, xmm1)
                })
                .cases(32),
            );
        )*};
    }
    counted!(
        vpsllw, vpslld, vpsllq, vpsrlw, vpsrld, vpsrlq, vpsraw, vpsrad
    );
    // Cross-lane permutes: destination == index / data / both.
    y3!(ops, AVX2, I32, EXACT, vpermd);
    y3!(ops, AVX2, F32, EXACT, vpermps);
    for imm in [
        0x00u32, 0x01, 0x10, 0x20, 0x21, 0x02, 0x13, 0x31, 0x03, 0x30, 0x88, 0x18, 0x81,
    ] {
        ops.push(
            op(AVX2, I64, EXACT, move |a| {
                a.vperm2i128(ymm1, ymm2, ymm1, imm)
            })
            .cases(8),
        );
        ops.push(
            op(AVX2, I64, EXACT, move |a| {
                a.vperm2i128(ymm1, ymm1, ymm2, imm)
            })
            .cases(8),
        );
        ops.push(
            op(AVX, I64, EXACT, move |a| {
                a.vperm2f128(ymm1, ymm2, ymm1, imm)
            })
            .cases(8),
        );
        ops.push(
            op(AVX, I64, EXACT, move |a| {
                a.vperm2f128(ymm1, ymm1, ymm1, imm)
            })
            .cases(8),
        );
    }
    for imm in IMMS {
        ops.push(op(AVX2, I64, EXACT, move |a| a.vpermq(ymm1, ymm1, imm)).cases(8));
        ops.push(op(AVX2, I64, EXACT, move |a| a.vpermpd(ymm1, ymm1, imm)).cases(8));
        ops.push(op(AVX2, I32, EXACT, move |a| a.vpshufd(ymm1, ymm1, imm)).cases(8));
        ops.push(op(AVX, F32, EXACT, move |a| a.vpermilps(ymm1, ymm1, imm)).cases(8));
        ops.push(op(AVX, F64, EXACT, move |a| a.vpermilpd(ymm1, ymm1, imm & 15)).cases(8));
        ops.push(op(AVX, F32, EXACT, move |a| a.vshufps(ymm1, ymm2, ymm1, imm)).cases(8));
        ops.push(
            op(AVX, F64, EXACT, move |a| {
                a.vshufpd(ymm1, ymm2, ymm1, imm & 15)
            })
            .cases(8),
        );
        ops.push(
            op(AVX2, I8, EXACT, move |a| {
                a.vpalignr(ymm1, ymm2, ymm1, imm & 31)
            })
            .cases(8),
        );
        ops.push(op(AVX2, I16, EXACT, move |a| a.vpblendw(ymm1, ymm2, ymm1, imm)).cases(8));
        ops.push(op(AVX2, I32, EXACT, move |a| a.vpblendd(ymm1, ymm2, ymm1, imm)).cases(8));
        ops.push(op(AVX2, I16, EXACT, move |a| a.vpshuflw(ymm1, ymm1, imm)).cases(8));
        ops.push(op(AVX2, I16, EXACT, move |a| a.vpshufhw(ymm1, ymm1, imm)).cases(8));
        ops.push(op(AVX2, I8, EXACT, move |a| a.vpslldq(ymm1, ymm1, imm & 31)).cases(4));
        ops.push(op(AVX2, I8, EXACT, move |a| a.vpsrldq(ymm1, ymm1, imm & 31)).cases(4));
        ops.push(op(AVX, F32, N32, move |a| a.vdpps(ymm1, ymm2, ymm1, imm)).cases(8));
    }
    y3!(ops, AVX, F32, EXACT, vpermilps);
    y3!(ops, AVX, F64, EXACT, vpermilpd);
    // Byte shuffle: destination == control.
    y3!(ops, AVX2, I8, EXACT, vpshufb);
    // Variable blends: destination == mask (and == a source).
    ops.push(op(AVX2, I8, EXACT, |a| a.vpblendvb(ymm1, ymm2, ymm3, ymm1)).cases(64));
    ops.push(op(AVX2, I8, EXACT, |a| a.vpblendvb(ymm1, ymm1, ymm2, ymm1)).cases(64));
    ops.push(op(AVX2, I8, EXACT, |a| a.vpblendvb(ymm1, ymm2, ymm1, ymm1)).cases(32));
    ops.push(op(AVX, F32, EXACT, |a| a.vblendvps(ymm1, ymm2, ymm3, ymm1)).cases(64));
    ops.push(op(AVX, F32, EXACT, |a| a.vblendvps(ymm1, ymm1, ymm2, ymm1)).cases(64));
    ops.push(op(AVX, F64, EXACT, |a| a.vblendvpd(ymm1, ymm2, ymm3, ymm1)).cases(64));
    ops.push(op(AVX, F64, EXACT, |a| a.vblendvpd(ymm1, ymm1, ymm2, ymm1)).cases(64));
    ops.push(op(AVX, I8, EXACT, |a| a.vpblendvb(xmm1, xmm2, xmm3, xmm1)).cases(32));
    ops.push(op(AVX, F32, EXACT, |a| a.vblendvps(xmm1, xmm2, xmm3, xmm1)).cases(32));
    // Masked loads: destination == mask.
    ops.push(
        op(AVX2, I32, EXACT, |a| {
            a.vpmaskmovd(ymm1, ymm1, ymmword_ptr(rbx))
        })
        .cases(64),
    );
    ops.push(
        op(AVX2, I64, EXACT, |a| {
            a.vpmaskmovq(ymm1, ymm1, ymmword_ptr(rbx))
        })
        .cases(64),
    );
    ops.push(
        op(AVX, I32, EXACT, |a| {
            a.vmaskmovps(ymm1, ymm1, ymmword_ptr(rbx))
        })
        .cases(64),
    );
    ops.push(
        op(AVX, I64, EXACT, |a| {
            a.vmaskmovpd(ymm1, ymm1, ymmword_ptr(rbx))
        })
        .cases(64),
    );
    ops.push(
        op(AVX2, I32, EXACT, |a| {
            a.vpmaskmovd(xmm1, xmm1, xmmword_ptr(rbx))
        })
        .cases(32),
    );
    // Widening/narrowing conversions: destination == source.
    ops.push(op(AVX, F32, N64, |a| a.vcvtps2pd(ymm1, xmm1)).cases(64));
    ops.push(op(AVX, I32, EXACT, |a| a.vcvtdq2pd(ymm1, xmm1)).cases(64));
    ops.push(op(AVX, F64, N32, |a| a.vcvtpd2ps(xmm1, ymm1)).cases(64));
    ops.push(op(AVX, F64, EXACT, |a| a.vcvtpd2dq(xmm1, ymm1)).cases(64));
    ops.push(op(AVX, F64, EXACT, |a| a.vcvttpd2dq(xmm1, ymm1)).cases(64));
    ops.push(op(Feature::F16c, Kind::F16, EXACT, |a| a.vcvtph2ps(ymm1, xmm1)).cases(64));
    for imm in [0u32, 1, 2, 3, 4] {
        ops.push(
            op(Feature::F16c, F32, EXACT, move |a| {
                a.vcvtps2ph(xmm1, ymm1, imm)
            })
            .cases(32),
        );
    }
    // Packs and unpacks: destination == second source.
    y3!(ops, AVX2, I16, EXACT, vpacksswb);
    y3!(ops, AVX2, I32, EXACT, vpackssdw);
    y3!(ops, AVX2, I16, EXACT, vpackuswb);
    y3!(ops, AVX2, I32, EXACT, vpackusdw);
    y3!(ops, AVX2, I8, EXACT, vpunpcklbw);
    y3!(ops, AVX2, I8, EXACT, vpunpckhbw);
    y3!(ops, AVX2, I16, EXACT, vpunpcklwd);
    y3!(ops, AVX2, I16, EXACT, vpunpckhwd);
    y3!(ops, AVX2, I32, EXACT, vpunpckldq);
    y3!(ops, AVX2, I32, EXACT, vpunpckhdq);
    y3!(ops, AVX2, I64, EXACT, vpunpcklqdq);
    y3!(ops, AVX2, I64, EXACT, vpunpckhqdq);
    y3!(ops, AVX, F32, EXACT, vunpcklps);
    y3!(ops, AVX, F32, EXACT, vunpckhps);
    y3!(ops, AVX, F64, EXACT, vunpcklpd);
    y3!(ops, AVX, F64, EXACT, vunpckhpd);
    // Horizontal ops: destination == second source.
    y3!(ops, AVX2, I16, EXACT, vphaddw);
    y3!(ops, AVX2, I32, EXACT, vphaddd);
    y3!(ops, AVX2, I16, EXACT, vphaddsw);
    y3!(ops, AVX2, I16, EXACT, vphsubw);
    y3!(ops, AVX2, I32, EXACT, vphsubd);
    y3!(ops, AVX2, I16, EXACT, vphsubsw);
    y3!(ops, AVX, F32, N32, vhaddps);
    y3!(ops, AVX, F64, N64, vhaddpd);
    y3!(ops, AVX, F32, N32, vhsubps);
    y3!(ops, AVX, F64, N64, vhsubpd);
    y3!(ops, AVX2, I8, EXACT, vpmaddubsw);
    y3!(ops, AVX2, I8, EXACT, vpsadbw);
    y3!(ops, AVX2, I64, EXACT, vpmuldq);
    y3!(ops, AVX2, I8, EXACT, vpsignb);
    // 128-bit inserts/extracts and broadcasts from a register: destination == source.
    for imm in [0u32, 1] {
        ops.push(
            op(AVX2, I64, EXACT, move |a| {
                a.vinserti128(ymm1, ymm1, xmm1, imm)
            })
            .cases(16),
        );
        ops.push(
            op(AVX2, I64, EXACT, move |a| {
                a.vinserti128(ymm1, ymm2, xmm1, imm)
            })
            .cases(16),
        );
        ops.push(
            op(AVX, I64, EXACT, move |a| {
                a.vinsertf128(ymm1, ymm2, xmm1, imm)
            })
            .cases(16),
        );
        ops.push(op(AVX2, I64, EXACT, move |a| a.vextracti128(xmm1, ymm1, imm)).cases(16));
        ops.push(op(AVX, I64, EXACT, move |a| a.vextractf128(xmm1, ymm1, imm)).cases(16));
    }
    ops.push(op(AVX2, I32, EXACT, |a| a.vbroadcastss(ymm1, xmm1)).cases(16));
    ops.push(op(AVX2, I64, EXACT, |a| a.vbroadcastsd(ymm1, xmm1)).cases(16));
    ops.push(op(AVX2, I8, EXACT, |a| a.vpbroadcastb(ymm1, xmm1)).cases(16));
    ops.push(op(AVX2, I16, EXACT, |a| a.vpbroadcastw(ymm1, xmm1)).cases(16));
    ops.push(op(AVX2, I32, EXACT, |a| a.vpbroadcastd(ymm1, xmm1)).cases(16));
    ops.push(op(AVX2, I64, EXACT, |a| a.vpbroadcastq(ymm1, xmm1)).cases(16));
    // Sign/zero extension: destination == source.
    ops.push(op(AVX2, I8, EXACT, |a| a.vpmovzxbw(ymm1, xmm1)).cases(16));
    ops.push(op(AVX2, I8, EXACT, |a| a.vpmovzxbd(ymm1, xmm1)).cases(16));
    ops.push(op(AVX2, I8, EXACT, |a| a.vpmovzxbq(ymm1, xmm1)).cases(16));
    ops.push(op(AVX2, I16, EXACT, |a| a.vpmovzxwd(ymm1, xmm1)).cases(16));
    ops.push(op(AVX2, I16, EXACT, |a| a.vpmovzxwq(ymm1, xmm1)).cases(16));
    ops.push(op(AVX2, I32, EXACT, |a| a.vpmovzxdq(ymm1, xmm1)).cases(16));
    ops.push(op(AVX2, I8, EXACT, |a| a.vpmovsxbw(ymm1, xmm1)).cases(16));
    ops.push(op(AVX2, I8, EXACT, |a| a.vpmovsxbd(ymm1, xmm1)).cases(16));
    ops.push(op(AVX2, I8, EXACT, |a| a.vpmovsxbq(ymm1, xmm1)).cases(16));
    ops.push(op(AVX2, I16, EXACT, |a| a.vpmovsxwd(ymm1, xmm1)).cases(16));
    ops.push(op(AVX2, I16, EXACT, |a| a.vpmovsxwq(ymm1, xmm1)).cases(16));
    ops.push(op(AVX2, I32, EXACT, |a| a.vpmovsxdq(ymm1, xmm1)).cases(16));
    // FMA: destination == every source position.
    ops.push(op(Feature::Fma, F32, N32, |a| a.vfmadd231ps(ymm1, ymm1, ymm1)).cases(32));
    ops.push(op(Feature::Fma, F64, N64, |a| a.vfmadd132pd(ymm1, ymm2, ymm1)).cases(32));
    check_ops(
        "avx2_lane_split_forms_with_aliased_operands_match_the_host_cpu",
        ops,
    );
}

#[test]
fn sse_forms_with_aliased_operands_match_the_host_cpu() {
    use Kind::{F32, F64, I8, I16, I32, I64};
    let (s2, s3, s41) = (Feature::Sse2, Feature::Ssse3, Feature::Sse41);
    let mut ops: Vec<Op> = Vec::new();
    x3!(ops, s3, I8, EXACT, pshufb, vpshufb);
    x3!(ops, s2, I16, EXACT, packsswb, vpacksswb);
    x3!(ops, s2, I32, EXACT, packssdw, vpackssdw);
    x3!(ops, s2, I16, EXACT, packuswb, vpackuswb);
    x3!(ops, s41, I32, EXACT, packusdw, vpackusdw);
    x3!(ops, s2, I8, EXACT, punpcklbw, vpunpcklbw);
    x3!(ops, s2, I8, EXACT, punpckhbw, vpunpckhbw);
    x3!(ops, s2, I16, EXACT, punpcklwd, vpunpcklwd);
    x3!(ops, s2, I32, EXACT, punpckhdq, vpunpckhdq);
    x3!(ops, s2, I64, EXACT, punpcklqdq, vpunpcklqdq);
    x3!(ops, s2, I64, EXACT, punpckhqdq, vpunpckhqdq);
    x3!(ops, s2, F32, EXACT, unpcklps, vunpcklps);
    x3!(ops, s2, F64, EXACT, unpckhpd, vunpckhpd);
    x3!(ops, s3, I16, EXACT, phaddw, vphaddw);
    x3!(ops, s3, I32, EXACT, phaddd, vphaddd);
    x3!(ops, s3, I16, EXACT, phsubsw, vphsubsw);
    x3!(ops, Feature::Sse3, F32, N32, haddps, vhaddps);
    x3!(ops, Feature::Sse3, F64, N64, hsubpd, vhsubpd);
    x3!(ops, s3, I8, EXACT, pmaddubsw, vpmaddubsw);
    x3!(ops, s2, I8, EXACT, psadbw, vpsadbw);
    x3!(ops, s41, I64, EXACT, pmuldq, vpmuldq);
    x3!(ops, s2, I64, EXACT, pmuludq, vpmuludq);
    x3!(ops, s2, I16, EXACT, pmaddwd, vpmaddwd);
    x3!(ops, s2, F32, EXACT, movhlps, vmovhlps);
    x3!(ops, s2, F32, EXACT, movlhps, vmovlhps);
    x3!(ops, s2, F32, EXACT, movss, vmovss_3);
    x3!(ops, s2, F64, EXACT, movsd_2, vmovsd_3);
    x3!(ops, s2, F32, N32, sqrtss, vsqrtss);
    x3!(ops, s2, F64, N64, cvtss2sd, vcvtss2sd);
    x3!(ops, s2, F64, N32, cvtsd2ss, vcvtsd2ss);
    ops.push(op(s2, F32, N64, |a| a.cvtps2pd(xmm1, xmm1)).cases(32));
    ops.push(op(s2, F64, N32, |a| a.cvtpd2ps(xmm1, xmm1)).cases(32));
    ops.push(op(s2, I32, EXACT, |a| a.cvtdq2pd(xmm1, xmm1)).cases(32));
    ops.push(op(s2, F64, EXACT, |a| a.cvtpd2dq(xmm1, xmm1)).cases(32));
    ops.push(op(AVX, F32, N64, |a| a.vcvtps2pd(xmm1, xmm1)).cases(32));
    ops.push(op(s41, I8, EXACT, |a| a.pmovzxbw(xmm1, xmm1)).cases(16));
    ops.push(op(s41, I8, EXACT, |a| a.pmovsxbd(xmm1, xmm1)).cases(16));
    ops.push(op(s41, I16, EXACT, |a| a.pmovzxwq(xmm1, xmm1)).cases(16));
    ops.push(op(s41, I32, EXACT, |a| a.pmovsxdq(xmm1, xmm1)).cases(16));
    ops.push(op(AVX, I8, EXACT, |a| a.vpmovzxbd(xmm1, xmm1)).cases(16));
    // Shift by an XMM count: destination == count.
    ops.push(op(s2, I16, EXACT, |a| a.psllw(xmm1, xmm1)).cases(16));
    ops.push(op(s2, I32, EXACT, |a| a.psrld(xmm1, xmm1)).cases(16));
    ops.push(op(s2, I64, EXACT, |a| a.psrlq(xmm1, xmm1)).cases(16));
    ops.push(op(s2, I32, EXACT, |a| a.psrad(xmm1, xmm1)).cases(16));
    // Variable blends with the implicit mask register as destination (`blendvps xmm0, xmm2`).
    ops.push(op(s41, I8, EXACT, |a| a.pblendvb(xmm0, xmm2)).cases(32));
    ops.push(op(s41, F32, EXACT, |a| a.blendvps(xmm0, xmm2)).cases(32));
    ops.push(op(s41, F64, EXACT, |a| a.blendvpd(xmm0, xmm2)).cases(32));
    ops.push(op(s41, F32, EXACT, |a| a.blendvps(xmm1, xmm0)).cases(32));
    for imm in IMMS {
        ops.push(op(s3, I8, EXACT, move |a| a.palignr(xmm1, xmm1, imm & 31)).cases(4));
        ops.push(
            op(AVX, I8, EXACT, move |a| {
                a.vpalignr(xmm1, xmm2, xmm1, imm & 31)
            })
            .cases(4),
        );
        ops.push(op(s41, F32, EXACT, move |a| a.insertps(xmm1, xmm1, imm)).cases(4));
        ops.push(op(AVX, F32, EXACT, move |a| a.vinsertps(xmm1, xmm2, xmm1, imm)).cases(4));
        ops.push(op(s2, F32, EXACT, move |a| a.shufps(xmm1, xmm1, imm)).cases(4));
        ops.push(op(s2, F64, EXACT, move |a| a.shufpd(xmm1, xmm1, imm & 3)).cases(4));
        ops.push(op(s2, I32, EXACT, move |a| a.pshufd(xmm1, xmm1, imm)).cases(4));
        ops.push(op(s2, I16, EXACT, move |a| a.pshuflw(xmm1, xmm1, imm)).cases(4));
        ops.push(op(s41, I16, EXACT, move |a| a.pblendw(xmm1, xmm1, imm)).cases(4));
        ops.push(op(s41, F32, N32, move |a| a.dpps(xmm1, xmm1, imm)).cases(4));
        ops.push(op(s41, F64, N64, move |a| a.dppd(xmm1, xmm1, imm | 0x30)).cases(4));
        ops.push(
            op(Feature::Pclmulqdq, I64, EXACT, move |a| {
                a.pclmulqdq(xmm1, xmm1, imm & 0x11)
            })
            .cases(4),
        );
        ops.push(op(s41, F32, N32, move |a| a.roundss(xmm1, xmm1, imm & 3)).cases(4));
        ops.push(op(s2, I8, EXACT, move |a| a.pslldq(xmm1, imm & 15)).cases(2));
    }
    for imm in [0u32, 7, 13, 15] {
        ops.push(op(s41, I8, EXACT, move |a| a.pinsrb(xmm1, eax, imm)).cases(8));
        ops.push(op(s2, I16, EXACT, move |a| a.pinsrw(xmm1, eax, imm & 7)).cases(8));
        ops.push(op(s41, I32, EXACT, move |a| a.pinsrd(xmm1, eax, imm & 3)).cases(8));
        ops.push(op(s41, I64, EXACT, move |a| a.pinsrq(xmm1, rax, imm & 1)).cases(8));
        ops.push(
            op(AVX, I32, EXACT, move |a| {
                a.vpinsrd(xmm1, xmm1, eax, imm & 3)
            })
            .cases(8),
        );
    }
    // String compares writing the mask to xmm0 (also a source).
    ops.push(op(Feature::Sse42, I8, EXACT, |a| a.pcmpistrm(xmm0, xmm0, 0x40)).cases(16));
    ops.push(op(Feature::Sse42, I8, EXACT, |a| a.pcmpistrm(xmm2, xmm0, 0x44)).cases(16));
    ops.push(op(Feature::Aes, I8, EXACT, |a| a.aesenc(xmm1, xmm1)).cases(8));
    ops.push(op(Feature::Aes, I8, EXACT, |a| a.aesdeclast(xmm1, xmm1)).cases(8));
    check_ops("sse_forms_with_aliased_operands_match_the_host_cpu", ops);
}
