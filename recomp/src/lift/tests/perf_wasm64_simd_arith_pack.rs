//! IR-shape, Wasm64 `opt -O2 | llc` assembly, Wasm64 Node execution, and x86-64 host-CPU
//! differential tests for Wasm64 SIMD128 arithmetic, pack/dot, variable-shift, FMA32, and AES
//! optimizations in `recomp/src/lift/simd/{int,float,crypto}.rs`.

use std::io::Write as _;
use std::process::{Command, Stdio};

use iced_x86::code_asm::*;

use super::asm_function;
use super::exec::{
    CODE_BASE, Case, DATA_ADDR, RCX, RDX, RSP, STACK_TOP, build, exec_or_skip, run,
};
use crate::lift::compile::{LlvmTool, find_llvm_tool};
use crate::lift::target::LiftTarget;
use crate::lift::lift_module;

fn compile_to_wasm64_asm(ir: &str) -> Option<String> {
    let LlvmTool::Llc { llc, opt: Some(opt) } = find_llvm_tool()? else {
        return None;
    };
    let mut opt_child = Command::new(opt)
        .args(["-S", "-O2"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    opt_child.stdin.take()?.write_all(ir.as_bytes()).ok()?;
    let opt_out = opt_child.wait_with_output().ok()?;
    assert!(
        opt_out.status.success(),
        "opt -S -O2 failed: {}",
        String::from_utf8_lossy(&opt_out.stderr)
    );
    let mut llc_child = Command::new(llc)
        .args(["-mtriple=wasm64-unknown-unknown", "-O2", "-filetype=asm"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    llc_child.stdin.take()?.write_all(&opt_out.stdout).ok()?;
    let llc_out = llc_child.wait_with_output().ok()?;
    assert!(
        llc_out.status.success(),
        "llc wasm64 failed: {}",
        String::from_utf8_lossy(&llc_out.stderr)
    );
    Some(String::from_utf8_lossy(&llc_out.stdout).into_owned())
}

fn fn_asm_body(asm: &str, fn_name: &str) -> String {
    let mut in_fn = false;
    let mut out = String::new();
    for line in asm.lines() {
        if line.starts_with(&format!("{fn_name}:")) {
            in_fn = true;
            continue;
        }
        if in_fn {
            if line.trim() == "end_function" {
                break;
            }
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

// ================================================================================================
// 1. IR-shape assertions & native retargeting cleanliness
// ================================================================================================

#[test]
fn perf_wasm64_simd_arith_pack_ir_shapes() {
    let cases: Vec<(&str, crate::cfg::Function)> = vec![
        (
            "pmaddubsw",
            asm_function(0x1000, |a| {
                a.pmaddubsw(xmm0, xmm1)?;
                a.vpmaddubsw(ymm2, ymm3, ymm4)?;
                a.pmaddubsw(xmm5, xmm5)?;
                a.ret()
            }),
        ),
        (
            "var_shifts_32",
            asm_function(0x1100, |a| {
                a.vpsllvd(xmm0, xmm1, xmm2)?;
                a.vpsrlvd(xmm3, xmm4, xmm5)?;
                a.vpsravd(ymm6, ymm7, ymm8)?;
                a.ret()
            }),
        ),
        (
            "var_shifts_64",
            asm_function(0x1200, |a| {
                a.vpsllvq(xmm0, xmm1, xmm2)?;
                a.vpsrlvq(ymm3, ymm4, ymm5)?;
                a.ret()
            }),
        ),
        (
            "psadbw_opt",
            asm_function(0x1300, |a| {
                a.psadbw(xmm0, xmm1)?;
                a.vxorps(xmm2, xmm2, xmm2)?;
                a.vpsadbw(xmm3, xmm4, xmm2)?; // zero operand skips umax/umin/sub
                a.ret()
            }),
        ),
        (
            "fma32_opt",
            asm_function(0x1400, |a| {
                a.vfmadd213ps(xmm0, xmm1, xmm2)?;
                a.vfmadd213ss(xmm3, xmm4, xmm5)?;
                a.ret()
            }),
        ),
        (
            "aes_and_pclmul_zero",
            asm_function(0x1500, |a| {
                a.aesenc(xmm0, xmm1)?;
                a.aesdec(xmm2, xmm3)?;
                a.aesimc(xmm4, xmm5)?;
                a.vxorps(xmm6, xmm6, xmm6)?;
                a.vpclmulqdq(xmm7, xmm8, xmm6, 0x11)?;
                a.ret()
            }),
        ),
        (
            "haddpd_same_and_pshufb_zero",
            asm_function(0x1600, |a| {
                a.haddpd(xmm0, xmm0)?;
                a.vxorps(xmm1, xmm1, xmm1)?;
                a.vpshufb(xmm2, xmm3, xmm1)?;
                a.ret()
            }),
        ),
        (
            "fp_zero_folds",
            asm_function(0x1700, |a| {
                a.vxorps(xmm0, xmm0, xmm0)?;
                a.vcvtps2dq(xmm1, xmm0)?;
                a.vcvttps2dq(xmm2, xmm0)?;
                a.vcvtpd2dq(xmm3, xmm0)?;
                a.vcvttpd2dq(xmm4, xmm0)?;
                a.vcvtps2pd(xmm5, xmm0)?;
                a.vcvtpd2ps(xmm6, xmm0)?;
                a.vroundps(xmm7, xmm0, 1)?;
                a.vroundpd(xmm8, xmm0, 2)?;
                a.vsqrtps(xmm9, xmm0)?;
                a.vsqrtpd(xmm10, xmm0)?;
                a.ret()
            }),
        ),
    ];

    let module = lift_module(cases.iter().map(|(_, f)| f)).expect("lift module");
    for ((name, _), f) in cases.iter().zip(&module.functions) {
        assert!(f.unsupported.is_empty(), "{name}: {:?}", f.unsupported);
        let ir = &f.ir;
        match *name {
            "pmaddubsw" => {
                assert!(ir.contains("zext <8 x i8>"), "{ir}");
                assert!(ir.contains("sext <8 x i8>"), "{ir}");
                assert!(ir.contains("mul nsw <8 x i16>"), "{ir}");
                assert!(ir.contains("@llvm.sadd.sat.v8i16("), "{ir}");
                assert!(
                    !ir.contains("lshr <8 x i16>")
                        && !ir.contains("ashr <8 x i16>")
                        && !ir.contains("shl <8 x i16>"),
                    "pmaddubsw must use extend_low/extend_high without shift sequences:\n{ir}"
                );
                assert!(
                    !ir.contains("<16 x i16>"),
                    "pmaddubsw must stay in 128-bit <8 x i16> halves:\n{ir}"
                );
            }
            "var_shifts_32" => {
                assert!(
                    !ir.contains("extractelement") && !ir.contains("insertelement"),
                    "32-bit variable shifts must not scalarize:\n{ir}"
                );
                assert!(ir.contains("fptoui <4 x float>"), "{ir}");
                assert!(ir.contains("mul <4 x i32>"), "{ir}");
                assert!(ir.contains("mul nuw <2 x i64>"), "{ir}");
                assert!(ir.contains("@llvm.umin.v4i32("), "{ir}");
                assert!(
                    !ir.contains("shl <4 x i32> %") || ir.contains("i32 23"),
                    "32-bit variable shift should only shift exponent by 23:\n{ir}"
                );
            }
            "var_shifts_64" => {
                assert!(
                    ir.contains("lshr <2 x i64>")
                        && ir.contains("<i64 6, i64 6>")
                        && ir.contains("icmp eq <2 x i64>"),
                    "64-bit variable shift should test (c >> 6) == 0 via native i64x2 ops:\n{ir}"
                );
                assert!(
                    !ir.contains("icmp ugt <2 x i64>"),
                    "64-bit variable shift must not emit scalarized icmp ugt <2 x i64>:\n{ir}"
                );
            }
            "psadbw_opt" => {
                assert!(
                    !ir.contains("lshr <2 x i64>"),
                    "psadbw should use parallel i32x4 pair-add instead of lshr <2 x i64>:\n{ir}"
                );
                assert!(ir.contains("add nuw <4 x i32>"), "{ir}");
                // Only the first `psadbw xmm0, xmm1` should emit umax/umin (second has zero op).
                assert_eq!(
                    ir.matches("@llvm.umax.v16i8(").count(),
                    1,
                    "psadbw with zero operand must skip umax/umin/sub:\n{ir}"
                );
            }
            "fma32_opt" => {
                assert!(
                    !ir.contains("icmp slt <2 x i64>"),
                    "vector fma32 should fold sign bit into err via xor instead of icmp slt <2 x i64>:\n{ir}"
                );
                assert!(
                    ir.contains("<i64 -9223372036854775808, i64 -9223372036854775808>"),
                    "vector fma32 should mask sign bit directly:\n{ir}"
                );
                assert!(
                    ir.contains("trunc i64 ") && ir.contains(" to i1"),
                    "scalar fma32 should test lsb via trunc to i1:\n{ir}"
                );
            }
            "aes_and_pclmul_zero" => {
                assert!(
                    !ir.contains("@__playgta6_clmul("),
                    "pclmulqdq with zero operand must fold to zero without helper call:\n{ir}"
                );
                assert!(
                    ir.contains("add <16 x i8>"),
                    "AES xtime should double with add <16 x i8>:\n{ir}"
                );
            }
            "haddpd_same_and_pshufb_zero" => {
                // `haddpd xmm0, xmm0` emits only 1 shuffle (`[1, 0]`) instead of 2 broadcasts.
                assert_eq!(
                    ir.matches("shufflevector <2 x double>").count(),
                    1,
                    "same-reg haddpd must emit 1 lane-swap shuffle:\n{ir}"
                );
                assert!(
                    !ir.contains("@llvm.wasm.swizzle("),
                    "pshufb with zero mask must fold to byte-0 broadcast shuffle:\n{ir}"
                );
                assert!(
                    ir.contains("shufflevector <16 x i8>"),
                    "pshufb zero mask must emit byte-0 broadcast shuffle:\n{ir}"
                );
            }
            "fp_zero_folds" => {
                assert!(
                    !ir.contains("@llvm.fptosi.sat")
                        && !ir.contains("@llvm.rint")
                        && !ir.contains("@llvm.floor")
                        && !ir.contains("@llvm.ceil")
                        && !ir.contains("@llvm.sqrt")
                        && !ir.contains("fpext")
                        && !ir.contains("fptrunc"),
                    "known +0.0 vector unary FP conversions/round/sqrt must fold to zeroinitializer:\n{ir}"
                );
            }
            _ => {}
        }
    }

    let native_ir = LiftTarget::native_host().retarget(module.ir);
    assert!(
        !native_ir.contains("llvm.wasm."),
        "wasm-only intrinsic leaked into native IR:\n{native_ir}"
    );
}

// ================================================================================================
// 2. Real Wasm64 `opt -O2 | llc` codegen assertions
// ================================================================================================

#[test]
fn perf_wasm64_simd_arith_pack_wasm64_codegen() {
    let cases: Vec<(&str, crate::cfg::Function)> = vec![
        ("pmaddubsw", asm_function(0x2000, |a| { a.pmaddubsw(xmm0, xmm1)?; a.ret() })),
        ("vpsllvd", asm_function(0x2010, |a| { a.vpsllvd(xmm0, xmm1, xmm2)?; a.ret() })),
        ("vpsrlvd", asm_function(0x2020, |a| { a.vpsrlvd(xmm0, xmm1, xmm2)?; a.ret() })),
        ("vpsravd", asm_function(0x2030, |a| { a.vpsravd(xmm0, xmm1, xmm2)?; a.ret() })),
        ("vpsllvq", asm_function(0x2040, |a| { a.vpsllvq(xmm0, xmm1, xmm2)?; a.ret() })),
        ("vpsrlvq", asm_function(0x2050, |a| { a.vpsrlvq(xmm0, xmm1, xmm2)?; a.ret() })),
        ("vfmadd213ps", asm_function(0x2060, |a| { a.vfmadd213ps(xmm0, xmm1, xmm2)?; a.ret() })),
        ("psadbw", asm_function(0x2070, |a| { a.psadbw(xmm0, xmm1)?; a.ret() })),
        ("aesenc", asm_function(0x2080, |a| { a.aesenc(xmm0, xmm1)?; a.ret() })),
        ("aesdec", asm_function(0x2090, |a| { a.aesdec(xmm0, xmm1)?; a.ret() })),
        ("aesimc", asm_function(0x20A0, |a| { a.aesimc(xmm0, xmm1)?; a.ret() })),
    ];

    let module = lift_module(cases.iter().map(|(_, f)| f)).expect("lift");
    let Some(asm) = compile_to_wasm64_asm(&module.ir) else {
        return;
    };

    for (name, f) in &cases {
        let body = fn_asm_body(&asm, &format!("sub_{:X}", f.entry));
        assert!(!body.is_empty(), "missing wasm64 asm for {name}");
        match *name {
            "pmaddubsw" => {
                assert!(
                    body.contains("i16x8.extend_low_i8x16_u")
                        && body.contains("i16x8.extend_low_i8x16_s")
                        && body.contains("i16x8.extend_high_i8x16_u")
                        && body.contains("i16x8.extend_high_i8x16_s")
                        && body.contains("i16x8.add_sat_s"),
                    "pmaddubsw must use native extend_low/high + mul + add_sat_s:\n{body}"
                );
                assert!(
                    !body.contains("v128.const")
                        && !body.contains("i16x8.shl")
                        && !body.contains("i16x8.shr_"),
                    "pmaddubsw must emit zero constants and zero shifts:\n{body}"
                );
            }
            "vpsllvd" => {
                assert!(
                    body.contains("i32x4.trunc_sat_f32x4_u") && body.contains("i32x4.mul"),
                    "vpsllvd must lower to f32 exponent + trunc_sat_u + mul:\n{body}"
                );
                assert!(
                    !body.contains("extract_lane") && !body.contains("replace_lane"),
                    "vpsllvd must not scalarize:\n{body}"
                );
            }
            "vpsrlvd" => {
                assert!(
                    body.contains("i32x4.trunc_sat_f32x4_u")
                        && body.contains("i64x2.extmul_low_i32x4_u")
                        && body.contains("i64x2.extmul_high_i32x4_u"),
                    "vpsrlvd must lower to extmul_u + shr_u 31:\n{body}"
                );
                assert!(
                    !body.contains("extract_lane") && !body.contains("replace_lane"),
                    "vpsrlvd must not scalarize:\n{body}"
                );
            }
            "vpsravd" => {
                assert!(
                    body.contains("i32x4.min_u")
                        && body.contains("i32x4.trunc_sat_f32x4_u")
                        && body.contains("i64x2.extmul_low_i32x4_u")
                        && body.contains("i64x2.extmul_high_i32x4_u"),
                    "vpsravd must lower via sign-xor + extmul_u + shr_u 31:\n{body}"
                );
                assert!(
                    !body.contains("extract_lane") && !body.contains("replace_lane"),
                    "vpsravd must not scalarize:\n{body}"
                );
            }
            "vpsllvq" | "vpsrlvq" => {
                assert!(
                    body.contains("i64x2.shr_u") && body.contains("i64x2.eq"),
                    "{name} must check (count >> 6) == 0 with native i64x2.shr_u + i64x2.eq:\n{body}"
                );
                assert!(
                    !body.contains("i64.lt_u") && !body.contains("i64.select"),
                    "{name} must not scalarize the >63 range check:\n{body}"
                );
            }
            "vfmadd213ps" => {
                assert!(
                    body.contains("f32x4.demote_f64x2_zero") && body.contains("v128.bitselect"),
                    "vfmadd213ps must emit demote_f64x2_zero + bitselect:\n{body}"
                );
                assert!(
                    !body.contains("i64x2.shr_u") && !body.contains("i64x2.shr_s"),
                    "vfmadd213ps must not emit i64x2 shift sign-negation:\n{body}"
                );
            }
            "psadbw" => {
                assert!(
                    body.contains("i16x8.extadd_pairwise_i8x16_u")
                        && body.contains("i32x4.extadd_pairwise_i16x8_u")
                        && body.contains("i32x4.add"),
                    "psadbw must emit extadd_pairwise + i32x4.add:\n{body}"
                );
                assert!(
                    !body.contains("i64x2.shr_u"),
                    "psadbw must not emit i64x2.shr_u:\n{body}"
                );
            }
            "aesenc" => {
                // ShiftRows + 2 MixColumns shuffles = 3 shuffles total (down from 4).
                assert_eq!(
                    body.matches("i8x16.shuffle").count(),
                    3,
                    "aesenc must emit 3 i8x16.shuffle (ShiftRows + 2 MixColumns):\n{body}"
                );
            }
            "aesdec" | "aesimc" => {
                let want_shuffles = if *name == "aesdec" { 4 } else { 3 };
                assert_eq!(
                    body.matches("i8x16.shuffle").count(),
                    want_shuffles,
                    "{name} shuffle count:\n{body}"
                );
            }
            _ => {}
        }
    }
}

// ================================================================================================
// 3. Wasm64 Node execution across edge cases (saturation, INT_MIN, NaN, -0.0, VEX vs legacy)
// ================================================================================================

#[test]
fn perf_wasm64_simd_arith_pack_exec_edge_cases() {
    if !exec_or_skip("perf_wasm64_simd_arith_pack_exec_edge_cases") {
        return;
    }

    // Input layout at [rcx]:
    //   +0..16   : pmaddubsw a (u8)
    //   +16..32  : pmaddubsw b (i8)
    //   +32..48  : shift32 values [INT_MIN, INT_MAX, -1, 0x8000_0001]
    //   +48..64  : shift32 counts A [0, 1, 31, 32]
    //   +64..80  : shift32 counts B [15, 30, 0x8000_0000, u32::MAX]
    //   +80..96  : shift64 values [i64::MIN, u64::MAX]
    //   +96..112 : shift64 counts A [0, 63]
    //   +112..128: shift64 counts B [1u64 << 32, 64] (hi!=0 && lo<=63 edge case!)
    //   +128..144: fma32 x
    //   +144..160: fma32 y
    //   +160..176: fma32 z
    //   +176..192: aes plaintext
    //   +192..208: aes round key
    //   +208..224: haddpd input [-0.0, -0.0]
    //   +224..240: pshufb input bytes
    //   +240..272: non-zero 256-bit sentinel for legacy-preservation vs VEX-128-zeroing check
    //
    // Output layout at [rdx]:
    //   +0..16   : pmaddubsw(a, b)
    //   +16..32  : pmaddubsw(a, a) (aliased)
    //   +32..48  : vpsllvd(val, cntA)
    //   +48..64  : vpsrlvd(val, cntA)
    //   +64..80  : vpsravd(val, cntA)
    //   +80..96  : vpsllvd(val, cntB)
    //   +96..112 : vpsrlvd(val, cntB)
    //   +112..128: vpsravd(val, cntB)
    //   +128..144: vpsllvq(val64, cnt64A)
    //   +144..160: vpsrlvq(val64, cnt64A)
    //   +160..176: vpsllvq(val64, cnt64B)
    //   +176..192: vpsrlvq(val64, cnt64B)
    //   +192..208: vfmadd213ps(x, y, z)
    //   +208..224: vfnmadd213ps(x, y, z) (tests negative-s round-to-odd!)
    //   +224..240: aes round-trip: aesdec(aesenc(pt, k), aesimc(k)) (should recover ShiftRows+SubBytes^-1? Wait: test MixColumns(InvMixColumns(x)) via aesimc+aesenc/aesdec!)
    //   +240..256: psadbw(a, 0) (zero-operand fast path)
    //   +256..272: haddpd(h, h) (same-reg [-0.0, -0.0])
    //   +272..288: vpshufb(p, 0) (zero-mask byte-0 broadcast)
    //   +288..320: legacy SSE pmaddubsw preserves upper 128 bits of ymm14
    //   +320..352: VEX-128 vpmaddubsw zeroes upper 128 bits of ymm15
    let f = asm_function(CODE_BASE, |a| {
        // 1. pmaddubsw (distinct + aliased)
        a.vmovdqu(xmm0, xmmword_ptr(rcx))?;
        a.vmovdqu(xmm1, xmmword_ptr(rcx + 16))?;
        a.vpmaddubsw(xmm2, xmm0, xmm1)?;
        a.vmovdqu(xmmword_ptr(rdx), xmm2)?;
        a.vpmaddubsw(xmm2, xmm0, xmm0)?;
        a.vmovdqu(xmmword_ptr(rdx + 16), xmm2)?;

        // 2. 32-bit variable shifts (cntA and cntB)
        a.vmovdqu(xmm3, xmmword_ptr(rcx + 32))?;
        a.vmovdqu(xmm4, xmmword_ptr(rcx + 48))?;
        a.vmovdqu(xmm5, xmmword_ptr(rcx + 64))?;
        a.vpsllvd(xmm6, xmm3, xmm4)?;
        a.vpsrlvd(xmm7, xmm3, xmm4)?;
        a.vpsravd(xmm8, xmm3, xmm4)?;
        a.vmovdqu(xmmword_ptr(rdx + 32), xmm6)?;
        a.vmovdqu(xmmword_ptr(rdx + 48), xmm7)?;
        a.vmovdqu(xmmword_ptr(rdx + 64), xmm8)?;
        a.vpsllvd(xmm6, xmm3, xmm5)?;
        a.vpsrlvd(xmm7, xmm3, xmm5)?;
        a.vpsravd(xmm8, xmm3, xmm5)?;
        a.vmovdqu(xmmword_ptr(rdx + 80), xmm6)?;
        a.vmovdqu(xmmword_ptr(rdx + 96), xmm7)?;
        a.vmovdqu(xmmword_ptr(rdx + 112), xmm8)?;

        // 3. 64-bit variable shifts (cnt64A and cnt64B including 1<<32!)
        a.vmovdqu(xmm3, xmmword_ptr(rcx + 80))?;
        a.vmovdqu(xmm4, xmmword_ptr(rcx + 96))?;
        a.vmovdqu(xmm5, xmmword_ptr(rcx + 112))?;
        a.vpsllvq(xmm6, xmm3, xmm4)?;
        a.vpsrlvq(xmm7, xmm3, xmm4)?;
        a.vmovdqu(xmmword_ptr(rdx + 128), xmm6)?;
        a.vmovdqu(xmmword_ptr(rdx + 144), xmm7)?;
        a.vpsllvq(xmm6, xmm3, xmm5)?;
        a.vpsrlvq(xmm7, xmm3, xmm5)?;
        a.vmovdqu(xmmword_ptr(rdx + 160), xmm6)?;
        a.vmovdqu(xmmword_ptr(rdx + 176), xmm7)?;

        // 4. FMA32 positive & negative round-to-odd edge cases
        a.vmovups(xmm6, xmmword_ptr(rcx + 128))?;
        a.vmovups(xmm7, xmmword_ptr(rcx + 144))?;
        a.vmovups(xmm8, xmmword_ptr(rcx + 160))?;
        a.vmovaps(xmm9, xmm6)?;
        a.vfmadd213ps(xmm9, xmm7, xmm8)?;
        a.vmovups(xmmword_ptr(rdx + 192), xmm9)?;
        a.vmovaps(xmm9, xmm6)?;
        a.vfnmadd213ps(xmm9, xmm7, xmm8)?;
        a.vmovups(xmmword_ptr(rdx + 208), xmm9)?;

        // 5. AES: encrypt 1 round (with key 0) + decrypt 1 round (with key 0) recovers plaintext!
        //    Specifically: aesenc(pt, k) = MixColumns(SubBytes(ShiftRows(pt))) ^ k;
        //    aesdec(aesenc(pt, k), aesimc(k)) = InvMixColumns(InvSubBytes(InvShiftRows(MixColumns(SubBytes(ShiftRows(pt))) ^ k))) ^ InvMixColumns(k)
        //    More directly: aesenclast(aesdeclast(x, 0), 0) == x, and
        //    aesdec(aesimc(aesenc(x, 0)), 0): wait — standard AES identity is
        //    InvSubBytes(InvShiftRows(InvMixColumns(MixColumns(SubBytes(ShiftRows(x)))))) == x!
        //    So `aesimc` on `aesenc(pt, 0)` undoes MixColumns, then `aesdeclast(..., 0)` undoes SubBytes+ShiftRows -> exact `pt`!
        a.vxorps(xmm10, xmm10, xmm10)?;
        a.vmovdqu(xmm11, xmmword_ptr(rcx + 176))?;
        a.vaesenc(xmm12, xmm11, xmm10)?;
        a.vaesimc(xmm12, xmm12)?;
        a.vaesdeclast(xmm12, xmm12, xmm10)?;
        a.vmovdqu(xmmword_ptr(rdx + 224), xmm12)?;

        // 6. psadbw with zero operand
        a.vpsadbw(xmm12, xmm0, xmm10)?;
        a.vmovdqu(xmmword_ptr(rdx + 240), xmm12)?;

        // 7. same-reg haddpd + zero-mask pshufb
        a.vmovupd(xmm12, xmmword_ptr(rcx + 208))?;
        a.haddpd(xmm12, xmm12)?;
        a.vmovupd(xmmword_ptr(rdx + 256), xmm12)?;
        a.vmovdqu(xmm13, xmmword_ptr(rcx + 224))?;
        a.vpshufb(xmm13, xmm13, xmm10)?;
        a.vmovdqu(xmmword_ptr(rdx + 272), xmm13)?;

        // 8. Legacy SSE upper-half preservation vs VEX-128 upper-half zeroing
        a.vmovdqu(ymm14, ymmword_ptr(rcx + 240))?;
        a.pmaddubsw(xmm14, xmm1)?; // legacy SSE: preserves ymm14[128..255]!
        a.vmovdqu(ymmword_ptr(rdx + 288), ymm14)?;
        a.vmovdqu(ymm15, ymmword_ptr(rcx + 240))?;
        a.vpmaddubsw(xmm15, xmm15, xmm1)?; // VEX-128: zeroes ymm15[128..255]!
        a.vmovdqu(ymmword_ptr(rdx + 320), ymm15)?;

        a.vzeroupper()?;
        a.ret()
    });

    let built = build("perf_wasm64_simd_arith_pack_exec", [&f]);

    let pm_a: [u8; 16] = [
        255, 255, 255, 255, 255, 255, 0, 128, 1, 2, 200, 100, 127, 128, 255, 0,
    ];
    let pm_b: [i8; 16] = [
        127, 127, -128, -128, -128, 127, 100, -1, 10, -20, 127, 127, -128, -128, 1, -128,
    ];
    let sh32_vals: [u32; 4] = [i32::MIN as u32, i32::MAX as u32, u32::MAX, 0x8000_0001];
    let sh32_cnt_a: [u32; 4] = [0, 1, 31, 32];
    let sh32_cnt_b: [u32; 4] = [15, 30, 0x8000_0000, u32::MAX];
    let sh64_vals: [u64; 2] = [i64::MIN as u64, u64::MAX];
    let sh64_cnt_a: [u64; 2] = [0, 63];
    let sh64_cnt_b: [u64; 2] = [1u64 << 32, 64];

    // FMA32 corner cases:
    // Lane 0: (1 + 2^-23) * (1 - 2^-23) + (-1.0) = -2^-46 (exact cancellation!)
    // Lane 1: round-to-odd tie-breaking (positive s, negative err):
    //         x = 1.0 + 2^-23, y = 1.0 + 2^-23, z = 2^24 -> exact = 2^24 + 1 + 2^-22 + 2^-46 -> rounds up to 2^24 + 2!
    // Lane 2: round-to-odd tie-breaking (negative s, negative err):
    //         x = -(1.0 + 2^-23), y = 1.0 + 2^-23, z = -2^24 -> exact = -(2^24 + 1 + 2^-22 + 2^-46) -> -(2^24 + 2)!
    // Lane 3: +0.0 * +0.0 + (-0.0) = +0.0, and for vfnmadd: -(+0.0 * +0.0) + (-0.0) = -0.0!
    let one_plus = f32::from_bits(0x3F80_0001);
    let one_minus = f32::from_bits(0x3F7F_FFFF);
    let fma_x: [f32; 4] = [one_plus, one_plus, -one_plus, 0.0];
    let fma_y: [f32; 4] = [one_minus, one_plus, one_plus, 0.0];
    let fma_z: [f32; 4] = [-1.0, (1u32 << 24) as f32, -((1u32 << 24) as f32), -0.0];

    let aes_pt: [u8; 16] = [
        0x32, 0x43, 0xF6, 0xA8, 0x88, 0x5A, 0x30, 0x8D, 0x31, 0x31, 0x98, 0xA2, 0xE0, 0x37, 0x07,
        0x34,
    ];
    let aes_key: [u8; 16] = [
        0x2B, 0x7E, 0x15, 0x16, 0x28, 0xAE, 0xD2, 0xA6, 0xAB, 0xF7, 0x15, 0x88, 0x09, 0xCF, 0x4F,
        0x3C,
    ];
    let hadd_in: [u64; 2] = [(-0.0f64).to_bits(), (-0.0f64).to_bits()];
    let pshuf_in: [u8; 16] = [
        0x5A, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    ];
    let mut sentinel256 = [0u8; 32];
    sentinel256[..16].copy_from_slice(&pm_a);
    sentinel256[16..32].copy_from_slice(&[0xDE; 16]);

    let mut input = Vec::with_capacity(272);
    input.extend_from_slice(&pm_a);
    input.extend(pm_b.iter().map(|&b| b as u8));
    for v in sh32_vals {
        input.extend_from_slice(&v.to_le_bytes());
    }
    for v in sh32_cnt_a {
        input.extend_from_slice(&v.to_le_bytes());
    }
    for v in sh32_cnt_b {
        input.extend_from_slice(&v.to_le_bytes());
    }
    for v in sh64_vals {
        input.extend_from_slice(&v.to_le_bytes());
    }
    for v in sh64_cnt_a {
        input.extend_from_slice(&v.to_le_bytes());
    }
    for v in sh64_cnt_b {
        input.extend_from_slice(&v.to_le_bytes());
    }
    for v in fma_x {
        input.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    for v in fma_y {
        input.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    for v in fma_z {
        input.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    input.extend_from_slice(&aes_pt);
    input.extend_from_slice(&aes_key);
    for v in hadd_in {
        input.extend_from_slice(&v.to_le_bytes());
    }
    input.extend_from_slice(&pshuf_in);
    input.extend_from_slice(&sentinel256);
    assert_eq!(input.len(), 272);

    let out_addr = DATA_ADDR + 0x1000;
    let case = Case::new(CODE_BASE)
        .reg(RCX, DATA_ADDR)
        .reg(RDX, out_addr)
        .mem(DATA_ADDR, &input)
        .read(out_addr, 352);
    let out = run(&built, &[case]);
    assert!(out[0].error.is_empty(), "trapped: {}", out[0].error);
    assert_eq!(out[0].regs[RSP], STACK_TOP);
    let got = &out[0].mem[0];

    let i16s = |off: usize| -> [i16; 8] {
        std::array::from_fn(|i| i16::from_le_bytes(got[off + 2 * i..off + 2 * i + 2].try_into().unwrap()))
    };
    let u32s = |off: usize| -> [u32; 4] {
        std::array::from_fn(|i| u32::from_le_bytes(got[off + 4 * i..off + 4 * i + 4].try_into().unwrap()))
    };
    let u64s = |off: usize| -> [u64; 2] {
        std::array::from_fn(|i| u64::from_le_bytes(got[off + 8 * i..off + 8 * i + 8].try_into().unwrap()))
    };

    // 1. pmaddubsw reference
    let ref_pmaddubsw = |a: &[u8; 16], b: &[i8; 16]| -> [i16; 8] {
        std::array::from_fn(|i| {
            let p0 = i32::from(a[2 * i]) * i32::from(b[2 * i]);
            let p1 = i32::from(a[2 * i + 1]) * i32::from(b[2 * i + 1]);
            (p0 + p1).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
        })
    };
    let pm_a_signed: [i8; 16] = std::array::from_fn(|i| pm_a[i] as i8);
    assert_eq!(i16s(0), ref_pmaddubsw(&pm_a, &pm_b), "vpmaddubsw saturation");
    assert_eq!(i16s(16), ref_pmaddubsw(&pm_a, &pm_a_signed), "vpmaddubsw aliased");

    // 2. 32-bit variable shifts
    let ref_shl32 = |v: [u32; 4], c: [u32; 4]| -> [u32; 4] {
        std::array::from_fn(|i| if c[i] < 32 { v[i] << c[i] } else { 0 })
    };
    let ref_shr32 = |v: [u32; 4], c: [u32; 4]| -> [u32; 4] {
        std::array::from_fn(|i| if c[i] < 32 { v[i] >> c[i] } else { 0 })
    };
    let ref_sar32 = |v: [u32; 4], c: [u32; 4]| -> [u32; 4] {
        std::array::from_fn(|i| ((v[i] as i32) >> c[i].min(31)) as u32)
    };
    assert_eq!(u32s(32), ref_shl32(sh32_vals, sh32_cnt_a), "vpsllvd A");
    assert_eq!(u32s(48), ref_shr32(sh32_vals, sh32_cnt_a), "vpsrlvd A");
    assert_eq!(u32s(64), ref_sar32(sh32_vals, sh32_cnt_a), "vpsravd A");
    assert_eq!(u32s(80), ref_shl32(sh32_vals, sh32_cnt_b), "vpsllvd B");
    assert_eq!(u32s(96), ref_shr32(sh32_vals, sh32_cnt_b), "vpsrlvd B");
    assert_eq!(u32s(112), ref_sar32(sh32_vals, sh32_cnt_b), "vpsravd B");

    // 3. 64-bit variable shifts (including 1<<32 where low 32 bits are 0 <= 63!)
    let ref_shl64 = |v: [u64; 2], c: [u64; 2]| -> [u64; 2] {
        std::array::from_fn(|i| if c[i] < 64 { v[i] << c[i] } else { 0 })
    };
    let ref_shr64 = |v: [u64; 2], c: [u64; 2]| -> [u64; 2] {
        std::array::from_fn(|i| if c[i] < 64 { v[i] >> c[i] } else { 0 })
    };
    assert_eq!(u64s(128), ref_shl64(sh64_vals, sh64_cnt_a), "vpsllvq A");
    assert_eq!(u64s(144), ref_shr64(sh64_vals, sh64_cnt_a), "vpsrlvq A");
    assert_eq!(u64s(160), ref_shl64(sh64_vals, sh64_cnt_b), "vpsllvq B (1<<32)");
    assert_eq!(u64s(176), ref_shr64(sh64_vals, sh64_cnt_b), "vpsrlvq B (1<<32)");

    // 4. FMA32 positive & negative round-to-odd exactness
    let want_fma: [u32; 4] = std::array::from_fn(|i| {
        (f64::from(fma_x[i]).mul_add(f64::from(fma_y[i]), f64::from(fma_z[i])) as f32).to_bits()
    });
    // Reference using exact rational/f64+round-to-odd via Rust's f32::mul_add:
    let want_fma_exact: [u32; 4] = std::array::from_fn(|i| fma_x[i].mul_add(fma_y[i], fma_z[i]).to_bits());
    let want_fnma_exact: [u32; 4] = std::array::from_fn(|i| (-fma_x[i]).mul_add(fma_y[i], fma_z[i]).to_bits());
    assert_eq!(u32s(192), want_fma_exact, "vfmadd213ps exact round-to-odd (f64 ref={want_fma:?})");
    assert_eq!(u32s(208), want_fnma_exact, "vfnmadd213ps exact negative round-to-odd & -0.0");

    // 5. AES round-trip via aesenc + aesimc + aesdeclast
    assert_eq!(&got[224..240], &aes_pt, "aesenc -> aesimc -> aesdeclast round-trip");

    // 6. psadbw(a, 0)
    let sad_lo: u64 = pm_a[..8].iter().map(|&b| u64::from(b)).sum();
    let sad_hi: u64 = pm_a[8..].iter().map(|&b| u64::from(b)).sum();
    assert_eq!(u64s(240), [sad_lo, sad_hi], "vpsadbw with zero operand");

    // 7. haddpd(-0.0, -0.0) = [-0.0, -0.0] and pshufb(p, 0) = [p[0]; 16]
    assert_eq!(u64s(256), hadd_in, "haddpd same-reg preserves -0.0");
    assert_eq!(&got[272..288], &[0x5Au8; 16], "vpshufb zero mask broadcasts byte 0");

    // 8. Legacy SSE preserves upper 128 bits, VEX-128 zeroes upper 128 bits
    assert_eq!(i16s(288), ref_pmaddubsw(&pm_a, &pm_b), "legacy pmaddubsw low");
    assert_eq!(&got[304..320], &[0xDEu8; 16], "legacy pmaddubsw preserves ymmh");
    assert_eq!(i16s(320), ref_pmaddubsw(&pm_a, &pm_b), "VEX-128 vpmaddubsw low");
    assert_eq!(&got[336..352], &[0u8; 16], "VEX-128 vpmaddubsw zeroes ymmh");
}

// ================================================================================================
// 4. x86-64 host-CPU differential verification (distinct, aliased, memory, 128-bit & 256-bit)
// ================================================================================================

#[cfg(target_arch = "x86_64")]
#[test]
fn host_diff_perf_wasm64_simd_arith_pack() {
    use super::simd_diff::{Check, Feature, Kind, Op, check_ops, op};

    let exact = Check::Exact;
    let n32 = Check::Nan(32);
    let n64 = Check::Nan(64);
    let ops: Vec<Op> = vec![
        // `pmaddubsw` / `vpmaddubsw` (legacy SSE, VEX-128, VEX-256, aliased, memory)
        op(Feature::Ssse3, Kind::I8, exact, |a| a.pmaddubsw(xmm1, xmm2)).pairs(false),
        op(Feature::Ssse3, Kind::I8, exact, |a| a.pmaddubsw(xmm1, xmm1)).cases(48),
        op(Feature::Ssse3, Kind::I8, exact, |a| a.pmaddubsw(xmm1, xmmword_ptr(rbx))).cases(48),
        op(Feature::Avx, Kind::I8, exact, |a| a.vpmaddubsw(xmm1, xmm3, xmm2)).cases(64),
        op(Feature::Avx, Kind::I8, exact, |a| a.vpmaddubsw(xmm1, xmm1, xmm1)).cases(32),
        op(Feature::Avx2, Kind::I8, exact, |a| a.vpmaddubsw(ymm1, ymm3, ymm2)).cases(64),
        op(Feature::Avx2, Kind::I8, exact, |a| a.vpmaddubsw(ymm1, ymm1, ymm1)).cases(32),
        // `vpsllvd` / `vpsrlvd` / `vpsravd` / `vpsllvq` / `vpsrlvq` (128 & 256, distinct, aliased, mem)
        op(Feature::Avx2, Kind::I32, exact, |a| a.vpsllvd(xmm1, xmm3, xmm2)).pairs(false),
        op(Feature::Avx2, Kind::I32, exact, |a| a.vpsllvd(ymm1, ymm3, ymm2)).cases(96),
        op(Feature::Avx2, Kind::I32, exact, |a| a.vpsllvd(ymm1, ymm1, ymm1)).cases(48),
        op(Feature::Avx2, Kind::I32, exact, |a| a.vpsrlvd(xmm1, xmm3, xmm2)).pairs(false),
        op(Feature::Avx2, Kind::I32, exact, |a| a.vpsrlvd(ymm1, ymm3, ymm2)).cases(96),
        op(Feature::Avx2, Kind::I32, exact, |a| a.vpsrlvd(ymm1, ymm1, ymm1)).cases(48),
        op(Feature::Avx2, Kind::I32, exact, |a| a.vpsravd(xmm1, xmm3, xmm2)).pairs(false),
        op(Feature::Avx2, Kind::I32, exact, |a| a.vpsravd(ymm1, ymm3, ymm2)).cases(96),
        op(Feature::Avx2, Kind::I32, exact, |a| a.vpsravd(ymm1, ymm1, ymm1)).cases(48),
        op(Feature::Avx2, Kind::I32, exact, |a| a.vpsravd(ymm1, ymm3, ymmword_ptr(rbx))).cases(64),
        op(Feature::Avx2, Kind::I64, exact, |a| a.vpsllvq(xmm1, xmm3, xmm2)).pairs(false),
        op(Feature::Avx2, Kind::I64, exact, |a| a.vpsllvq(ymm1, ymm3, ymm2)).cases(96),
        op(Feature::Avx2, Kind::I64, exact, |a| a.vpsllvq(ymm1, ymm1, ymm1)).cases(48),
        op(Feature::Avx2, Kind::I64, exact, |a| a.vpsrlvq(xmm1, xmm3, xmm2)).pairs(false),
        op(Feature::Avx2, Kind::I64, exact, |a| a.vpsrlvq(ymm1, ymm3, ymm2)).cases(96),
        op(Feature::Avx2, Kind::I64, exact, |a| a.vpsrlvq(ymm1, ymm1, ymm1)).cases(48),
        // `psadbw` / `vpsadbw`
        op(Feature::Sse2, Kind::I8, exact, |a| a.psadbw(xmm1, xmm2)).pairs(false),
        op(Feature::Avx2, Kind::I8, exact, |a| a.vpsadbw(ymm1, ymm3, ymm2)).cases(64),
        op(Feature::Avx, Kind::I8, exact, |a| a.vpsadbw(xmm1, xmm1, xmm1)).cases(32),
        // FMA3 binary32 (packed 128/256 & scalar, positive/negative, addsub, aliased)
        op(Feature::Fma, Kind::F32, n32, |a| a.vfmadd213ps(xmm1, xmm3, xmm2)).cases(128),
        op(Feature::Fma, Kind::F32, n32, |a| a.vfmadd213ps(ymm1, ymm3, ymm2)).cases(128),
        op(Feature::Fma, Kind::F32, n32, |a| a.vfmsub231ps(xmm1, xmm3, xmm2)).cases(96),
        op(Feature::Fma, Kind::F32, n32, |a| a.vfnmadd132ps(ymm1, ymm3, ymm2)).cases(96),
        op(Feature::Fma, Kind::F32, n32, |a| a.vfmaddsub213ps(xmm1, xmm3, xmm2)).cases(96),
        op(Feature::Fma, Kind::F32, n32, |a| a.vfmadd213ss(xmm1, xmm3, xmm2)).cases(128),
        op(Feature::Fma, Kind::F32, n32, |a| a.vfnmsub231ss(xmm1, xmm3, xmm2)).cases(96),
        op(Feature::Fma, Kind::F32, n32, |a| a.vfmadd213ps(xmm1, xmm1, xmm1)).cases(48),
        // AES-NI (`aesenc`/`aesdec`/`aesimc`, legacy & VEX)
        op(Feature::Aes, Kind::I8, exact, |a| a.aesenc(xmm1, xmm2)).cases(96),
        op(Feature::Aes, Kind::I8, exact, |a| a.aesdec(xmm1, xmm2)).cases(96),
        op(Feature::Aes, Kind::I8, exact, |a| a.aesimc(xmm1, xmm2)).cases(96),
        op(Feature::Avx, Kind::I8, exact, |a| a.vaesenc(xmm1, xmm3, xmm2)).cases(64),
        op(Feature::Avx, Kind::I8, exact, |a| a.vaesdec(xmm1, xmm3, xmm2)).cases(64),
        op(Feature::Avx, Kind::I8, exact, |a| a.vaesimc(xmm1, xmm2)).cases(64),
        // `haddpd` same-reg (legacy SSE, VEX-128, VEX-256)
        op(Feature::Sse3, Kind::F64, n64, |a| a.haddpd(xmm1, xmm1)).cases(64),
        op(Feature::Avx, Kind::F64, n64, |a| a.vhaddpd(xmm1, xmm3, xmm3)).cases(64),
        op(Feature::Avx, Kind::F64, n64, |a| a.vhaddpd(ymm1, ymm3, ymm3)).cases(64),
    ];

    check_ops("host_diff_perf_wasm64_simd_arith_pack", ops);
}
