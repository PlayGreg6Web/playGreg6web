//! IR-shape, Wasm64 codegen, Wasm64 execution, and host-differential tests for the Wasm64
//! lifter hot-path optimizations:
//! 1. Inline SIMD128 `EqualEach` + vectorized `PCMPSTR_IR` for `pcmp{i,e}str{i,m}`
//! 2. Native `@llvm.wasm.anytrue.v2i64` for `ptest`/`vptest` and zero-constant `vpermilpd`
//! 3. Slice-by-4 parallel table lookup + constant folding for SSE4.2 `crc32`
//! 4. SIMD-aware intra-block `mem_cache` survival, same-size `bitcast` forwarding, pure SIMD DCE & CSE
//! 5. Derived guest-pointer TBAA (`!tbaa !9004`) through `phi ptr`, `getelementptr`, `select`,
//!    and `@__playgta6_guest_read`/`@__playgta6_guest_scratch`

use std::io::Write as _;
use std::process::{Command, Stdio};

use iced_x86::code_asm::*;

use super::exec::{
    CODE_BASE, Case, DATA_ADDR, R8, R9, R10, RAX, RCX, RDX, STATE_ADDR, build, exec_or_skip, run,
};
use super::{Program, asm_function};
use crate::lift::compile::{LlvmTool, find_llvm_tool};
use crate::lift::memory::{Window, WindowCheck};
use crate::lift::target::LiftTarget;
use crate::lift::{
    GuestBase, MemoryModel, STATE_XMM_OFFSET, STATE_YMM_HI_OFFSET, TBAA_GUEST_TAG, TBAA_STATE_TAG,
    lift_function, lift_function_with, lift_module,
};

const XMM_STATE: u64 = STATE_ADDR + STATE_XMM_OFFSET;
const YMMH_STATE: u64 = STATE_ADDR + STATE_YMM_HI_OFFSET;

fn xmm_bytes(lo: u64, hi: u64) -> Vec<u8> {
    [lo.to_le_bytes(), hi.to_le_bytes()].concat()
}

fn i16s(xs: [i16; 8]) -> Vec<u8> {
    xs.into_iter().flat_map(i16::to_le_bytes).collect()
}

fn u32s(xs: [u32; 4]) -> Vec<u8> {
    xs.into_iter().flat_map(u32::to_le_bytes).collect()
}

fn native_retarget(ir: &str) -> String {
    LiftTarget::Native {
        triple: "x86_64-pc-windows-msvc".to_string(),
        cpu: "x86-64-v3".to_string(),
    }
    .retarget(ir.to_string())
}

fn ref_crc32c(mut crc: u32, mut data: u64, bytes: u32) -> u32 {
    for _ in 0..bytes {
        crc ^= (data & 0xFF) as u32;
        data >>= 8;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0x82F6_3B78
            } else {
                crc >> 1
            };
        }
    }
    crc
}

#[test]
fn ir_pcmpstr_equal_each_inlined_and_general_vectorized() {
    // 1. EqualEach (`agg == 2`, imm=0x08 / 0x18 / 0x39) is lowered inline with zero
    //    `@__playgta6_pcmpstr` call and zero stack allocas.
    let f_eq = asm_function(0x1000, |a| {
        a.pcmpistri(xmm1, xmm2, 0x18)?; // byte EqualEach negative polarity (strcmp)
        a.ret()
    });
    let m_eq = lift_module([&f_eq]).expect("lift EqualEach");
    assert!(m_eq.functions[0].unsupported.is_empty());
    assert!(
        !m_eq.ir.contains("@__playgta6_pcmpstr"),
        "EqualEach must lower inline without calling @__playgta6_pcmpstr:\n{}",
        m_eq.ir
    );
    assert!(
        m_eq.ir.contains("@llvm.wasm.bitmask.v16i8("),
        "byte EqualEach must use @llvm.wasm.bitmask.v16i8:\n{}",
        m_eq.ir
    );

    // 2. Aliased implicit EqualEach (`pcmpistri xmm1, xmm1, 0x18`) folds `res` to 0 -> `rcx = 16`.
    let f_same = asm_function(0x1100, |a| {
        a.pcmpistri(xmm1, xmm1, 0x18)?;
        a.ret()
    });
    let l_same = lift_function(&f_same).expect("lift aliased EqualEach");
    assert!(!l_same.ir.contains("@__playgta6_pcmpstr"));
    assert!(
        l_same.ir.contains("store i64 16, ptr %state.gpr1"),
        "aliased EqualEach neg-pol must fold index to constant 16:\n{}",
        l_same.ir
    );

    // 3. Word EqualEach uses `@llvm.wasm.bitmask.v8i16` and retargets cleanly to native x86-64.
    let f_word = asm_function(0x1200, |a| {
        a.pcmpestri(xmm1, xmm2, 0x09)?; // word EqualEach
        a.ret()
    });
    let m_word = lift_module([&f_word]).expect("lift word EqualEach");
    assert!(m_word.ir.contains("@llvm.wasm.bitmask.v8i16("));
    assert!(!m_word.ir.contains("@__playgta6_pcmpstr"));
    let native_word = native_retarget(&m_word.ir);
    assert!(
        !native_word.contains("llvm.wasm."),
        "native retarget leaked llvm.wasm.*:\n{native_word}"
    );
    assert!(native_word.contains("@__playgta6_bitmask_v8i16("));

    // 4. General `PCMPSTR_IR` (EqualOrdered `agg == 3`) uses vectorized SIMD128 loops with zero
    //    `[16 x i32]` allocas and zero `extractelement`, and retargets without duplicate declares.
    let f_ord = asm_function(0x1300, |a| {
        a.pcmpistri(xmm1, xmm2, 0x0C)?; // byte EqualOrdered
        a.ret()
    });
    let m_ord = lift_module([&f_ord]).expect("lift EqualOrdered");
    assert!(m_ord.ir.contains("@__playgta6_pcmpstr("));
    assert!(
        !m_ord.ir.contains("alloca [16 x i32]"),
        "PCMPSTR_IR must not allocate [16 x i32] stack arrays:\n{}",
        m_ord.ir
    );
    assert!(
        !m_ord.ir.contains("extractelement"),
        "PCMPSTR_IR must not use dynamic extractelement:\n{}",
        m_ord.ir
    );
    assert!(m_ord.ir.contains("@llvm.wasm.bitmask.v16i8("));
    assert!(m_ord.ir.contains("@llvm.wasm.bitmask.v8i16("));
    let native_ord = native_retarget(&m_ord.ir);
    assert!(!native_ord.contains("llvm.wasm."));
    assert_eq!(
        native_ord
            .matches("declare i32 @llvm.x86.sse2.pmovmskb.128(<16 x i8>)")
            .count(),
        1,
        "shared native declare must be deduplicated:\n{native_ord}"
    );
}

#[test]
fn ir_ptest_anytrue_and_vpermilpd_bitselect() {
    // 1. ptest/vptest emits `@llvm.wasm.anytrue.v2i64` and folds known-zero operand.
    let f_ptest = asm_function(0x2000, |a| {
        a.ptest(xmm1, xmm2)?;
        a.sete(al)?;
        a.ret()
    });
    let m_ptest = lift_module([&f_ptest]).expect("lift ptest");
    assert!(m_ptest.ir.contains("@llvm.wasm.anytrue.v2i64("));
    let native_ptest = native_retarget(&m_ptest.ir);
    assert!(!native_ptest.contains("llvm.wasm."));
    assert!(native_ptest.contains("@__playgta6_anytrue_v2i64("));
    assert!(native_ptest.contains("@llvm.x86.sse41.ptestz("));

    // Zero-operand folding for ptest while preserving memory-operand load.
    let f_ptest_zero = asm_function(0x2100, |a| {
        a.pxor(xmm1, xmm1)?;
        a.ptest(xmm1, xmmword_ptr(rcx))?;
        a.sete(al)?;
        a.setb(dl)?;
        a.ret()
    });
    let l_pz = lift_function(&f_ptest_zero).expect("lift zero ptest");
    assert!(
        l_pz.ir.contains("load <2 x i64>"),
        "zero-folded ptest must still load memory operand for #PF:\n{}",
        l_pz.ir
    );
    // ZF = (0 & mem) == 0 is constant true; CF = (~0 & mem) == 0 checks `mem` with anytrue.
    assert_eq!(
        l_pz.ir.matches("@llvm.wasm.anytrue.v2i64(").count(),
        1,
        "only CF needs anytrue when lhs is zero:\n{}",
        l_pz.ir
    );

    // 2. vpermilpd variable control uses `shl 62; ashr 63` + `@llvm.wasm.bitselect.v2i64`
    //    and folds zero control vector to a lane-0 shuffle.
    let f_perm = asm_function(0x2200, |a| {
        a.vpermilpd(xmm0, xmm1, xmm2)?;
        a.ret()
    });
    let l_perm = lift_function(&f_perm).expect("lift vpermilpd");
    assert!(l_perm.ir.contains("shl <2 x i64>"));
    assert!(l_perm.ir.contains("ashr <2 x i64>"));
    assert!(l_perm.ir.contains("@llvm.wasm.bitselect.v2i64("));
    assert!(!l_perm.ir.contains("and <2 x i64>"));

    let f_perm_zero = asm_function(0x2300, |a| {
        a.vpxor(xmm2, xmm2, xmm2)?;
        a.vpermilpd(xmm0, xmm1, xmm2)?;
        a.ret()
    });
    let l_pz_perm = lift_function(&f_perm_zero).expect("lift zero-ctl vpermilpd");
    assert!(!l_pz_perm.ir.contains("@llvm.wasm.bitselect.v2i64("));
    assert!(
        l_pz_perm.ir.contains("<i32 0, i32 0>"),
        "zero control must fold to lane-0 splat shuffle:\n{}",
        l_pz_perm.ir
    );
}

#[test]
fn ir_crc32_slice_by_4_and_constant_fold() {
    // 64-bit crc32 uses exactly 2 calls to `@__playgta6_crc32c_u32` (not 8 serial u8 calls).
    let f_64 = asm_function(0x3000, |a| {
        a.crc32(rax, rcx)?;
        a.ret()
    });
    let m_64 = lift_module([&f_64]).expect("lift crc32 r64, r64");
    assert_eq!(
        m_64.functions[0]
            .ir
            .matches("@__playgta6_crc32c_u32(")
            .count(),
        2,
        "64-bit crc32 must emit 2 parallel u32 calls:\n{}",
        m_64.functions[0].ir
    );
    assert!(!m_64.functions[0].ir.contains("@__playgta6_crc32c_u8("));
    assert!(m_64.ir.contains("@__playgta6_crc32c_tbl = internal"));
    assert!(m_64.ir.contains("@__playgta6_crc32c_tbl3 = internal"));

    // 8-bit-only module does not emit the wide tables (`tbl1..3`).
    let f_8 = asm_function(0x3100, |a| {
        a.crc32(eax, cl)?;
        a.ret()
    });
    let m_8 = lift_module([&f_8]).expect("lift crc32 r32, r8");
    assert!(m_8.ir.contains("@__playgta6_crc32c_u8("));
    assert!(
        !m_8.ir.contains("@__playgta6_crc32c_tbl1"),
        "8-bit-only crc32 module must not emit wide tables"
    );

    // Constant-folded crc32 emits zero helper calls.
    let f_const = asm_function(0x3200, |a| {
        a.mov(eax, 0x1234_5678)?;
        a.mov(rcx, 0xDEAD_BEEF_CAFE_BABEu64)?;
        a.crc32(rax, rcx)?;
        a.ret()
    });
    let m_const = lift_module([&f_const]).expect("lift const crc32");
    assert!(
        !m_const.ir.contains("@__playgta6_crc32c_"),
        "constant crc32 must fold completely:\n{}",
        m_const.ir
    );
    let expected = ref_crc32c(0x1234_5678, 0xDEAD_BEEF_CAFE_BABEu64, 8);
    assert!(
        m_const
            .functions[0]
            .ir
            .contains(&format!("store i64 {expected}, ptr %state.gpr0")),
        "constant-folded crc32 mismatch (want {expected}):\n{}",
        m_const.functions[0].ir
    );
}

#[test]
fn ir_simd_mem_cache_bitcast_forwarding_and_derived_tbaa() {
    // 1. Load from [rcx], run pure Wasm SIMD intrinsics (`pavgb`, `pshufb`), then reload [rcx]
    //    as `<4 x float>` (`addps`) -> forwarded via `bitcast` with only ONE guest memory load!
    let f_fwd = asm_function(0x4000, |a| {
        a.movdqu(xmm0, xmmword_ptr(rcx))?;
        a.pavgb(xmm0, xmm1)?;
        a.pshufb(xmm0, xmm2)?;
        a.addps(xmm0, xmmword_ptr(rcx))?;
        a.ret()
    });
    let l_fwd = lift_function(&f_fwd).expect("lift simd mem forward");
    let guest_loads = l_fwd
        .ir
        .lines()
        .filter(|l| l.contains("load ") && l.contains(TBAA_GUEST_TAG))
        .count();
    assert_eq!(
        guest_loads, 1,
        "second load of [rcx] after pavgb+pshufb must forward from mem_cache:\n{}",
        l_fwd.ir
    );

    // 2. Derived `phi ptr` from `WindowCheck::Branch` multi-byte load gets `!tbaa !9004`.
    let model = MemoryModel::Windowed(Window {
        base: 0x0001_0000_0000,
        size: 0x1000_0000,
        flat: GuestBase::Constant(0x1000_0000),
        check: WindowCheck::Branch,
        stack_flat: true,
        contiguous_runs: false,
    });
    let f_win = asm_function(0x4100, |a| {
        a.movdqu(xmm0, xmmword_ptr(rcx))?;
        a.paddd(xmm0, xmm1)?;
        a.ret()
    });
    let l_win = lift_function_with(&f_win, model).expect("lift windowed multi-byte load");
    let phi_guest_load = l_win
        .ir
        .lines()
        .any(|l| l.contains("load <2 x i64>, ptr %t") && l.contains(TBAA_GUEST_TAG));
    assert!(
        phi_guest_load,
        "multi-byte WindowCheck::Branch load through phi ptr must carry TBAA_GUEST_TAG:\n{}",
        l_win.ir
    );
    // State accesses keep TBAA_STATE_TAG and never get TBAA_GUEST_TAG.
    assert!(l_win.ir.contains(TBAA_STATE_TAG));
    for line in l_win.ir.lines() {
        if line.contains("%state.") && (line.contains("load ") || line.contains("store ")) {
            assert!(
                line.contains(TBAA_STATE_TAG) && !line.contains(TBAA_GUEST_TAG),
                "state access must keep only TBAA_STATE_TAG: {line}"
            );
        }
        if line.contains("@__playgta6_window_table") {
            assert!(
                !line.contains(TBAA_GUEST_TAG),
                "window table access must stay untagged: {line}"
            );
        }
    }
}

#[test]
fn wasm64_hotpaths_codegen_and_exec_bit_exact() {
    if !exec_or_skip("wasm64_hotpaths_codegen_and_exec_bit_exact") {
        return;
    }

    let f_pcmp_eq = CODE_BASE;
    let f_pcmp_all = CODE_BASE + 0x1000;
    let f_ptest_perm = CODE_BASE + 0x2000;
    let f_crc = CODE_BASE + 0x3000;
    let f_mem_fwd = CODE_BASE + 0x4000;

    let program = Program::new()
        // 1. Inline EqualEach (byte + word, implicit + explicit + 64-bit i64::MIN, aliased, VEX)
        .asm(f_pcmp_eq, |a| {
            // Byte implicit EqualEach neg-pol (`strcmp`): xmm1 vs xmm2 -> r8
            a.pcmpistri(xmm1, xmm2, 0x18)?;
            a.mov(r8, rcx)?;
            // Byte implicit EqualEach masked-neg-pol (`0x38`) aliased xmm1 vs xmm1 -> r9
            a.pcmpistri(xmm1, xmm1, 0x38)?;
            a.mov(r9, rcx)?;
            // Explicit 64-bit word EqualEach with rax=i64::MIN, rdx=-3 -> r10
            // (clamps la=8, lb=3; tests i64::MIN abs safety!)
            a.pcmpestri64(xmm3, xmm4, 0x09)?;
            a.mov(r10, rcx)?;
            // VEX-128 EqualEach unit mask (must zero ymmh0!)
            a.vpcmpistrm(xmm1, xmm2, 0x48)?;
            a.ret()
        })
        // 2. Vectorized PCMPSTR_IR: EqualAny (0), Ranges signed/unsigned (1), EqualOrdered (3)
        .asm(f_pcmp_all, |a| {
            // EqualAny byte (`strcspn`): needle in xmm1, haystack in xmm2 -> r8
            a.pcmpistri(xmm1, xmm2, 0x00)?;
            a.mov(r8, rcx)?;
            // Signed Ranges word (imm=0x07: word=1, signed=2, agg=1<<2=4): xmm3 ranges, xmm4 vals -> r9
            a.pcmpistri(xmm3, xmm4, 0x07)?;
            a.mov(r9, rcx)?;
            // EqualOrdered byte (`strstr`, partial suffix match at end of 16B): xmm5 in xmm6 -> r10
            a.pcmpistri(xmm5, xmm6, 0x0C)?;
            a.mov(r10, rcx)?;
            // EqualOrdered word with empty needle (la=0 via explicit rax=0) -> bitmask in xmm0 = 0xFF
            a.xor(eax, eax)?;
            a.mov(edx, 5)?;
            a.pcmpestrm(xmm3, xmm4, 0x0D)?;
            a.ret()
        })
        // 3. ptest/vptest (anytrue) + vpermilpd variable control (NaN payload + aliased + 256-bit)
        .asm(f_ptest_perm, |a| {
            a.ptest(xmm1, xmm2)?;
            a.sete(al)?;
            a.setb(ah)?;
            a.movzx(r8, ax)?;
            a.vptest(ymm3, ymm4)?;
            a.sete(al)?;
            a.setb(ah)?;
            a.movzx(r9, ax)?;
            // vpermilpd 256-bit variable control preserving exact NaN payload & -0.0
            a.vpermilpd(ymm0, ymm5, ymm6)?;
            a.ret()
        })
        // 4. Slice-by-4 crc32 (8, 16, 32, 64-bit, dynamic + r64 upper-32 zeroing)
        .asm(f_crc, |a| {
            a.crc32(rax, rcx)?; // 64-bit -> clears upper 32 bits of rax
            a.crc32(eax, edx)?; // 32-bit
            a.crc32(eax, r8w)?; // 16-bit
            a.crc32(eax, r9b)?; // 8-bit
            a.ret()
        })
        // 5. SIMD mem_cache survival across pavgb/pshufb + same-size bitcast forwarding
        //    + store invalidation
        .asm(f_mem_fwd, |a| {
            a.movdqu(xmm0, xmmword_ptr(rcx))?;
            a.pavgb(xmm0, xmm1)?;
            a.pshufb(xmm0, xmm2)?;
            a.addps(xmm0, xmmword_ptr(rcx))?; // forwarded via bitcast <2 x i64> -> <4 x float>
            // Overwrite [rcx] and reload to verify store invalidation works!
            a.movdqu(xmmword_ptr(rcx), xmm3)?;
            a.movaps(xmm4, xmmword_ptr(rcx))?;
            a.ret()
        });

    let functions = program.discover();
    let built = build("perf_wasm64_hotpaths", functions.values());

    // Case 0: Inline EqualEach
    let mut c0 = Case::new(f_pcmp_eq)
        .reg(RAX, i64::MIN as u64)
        .reg(RDX, (-3i64) as u64);
    let mut xmm0_in = vec![0u8; 5 * 16];
    xmm0_in[16..32].copy_from_slice(b"hello_world!\0xxx"); // xmm1: len=12
    xmm0_in[32..48].copy_from_slice(b"hello_World!\0yyy"); // xmm2: differs at idx 6
    xmm0_in[48..64].copy_from_slice(&i16s([10, 20, 30, 40, 50, 60, 70, 80])); // xmm3
    xmm0_in[64..80].copy_from_slice(&i16s([99, 20, 30, 40, 50, 60, 70, 80])); // xmm4: eq at idx 1,2 (lb=3)
    c0.mem.push((XMM_STATE, xmm0_in));
    c0.mem.push((YMMH_STATE, vec![0xEEu8; 16])); // verify vpcmpistrm zeroes ymmh0
    c0.read.push((XMM_STATE, 16));
    c0.read.push((YMMH_STATE, 16));

    // Case 1: Vectorized PCMPSTR_IR (EqualAny, signed word Ranges, EqualOrdered partial suffix & la=0)
    let mut c1 = Case::new(f_pcmp_all);
    let mut xmm1_in = vec![0u8; 7 * 16];
    xmm1_in[16..32].copy_from_slice(b"xyz\0____________"); // xmm1 needle: {'x','y','z'}
    xmm1_in[32..48].copy_from_slice(b"abcdefgyhijklmno"); // xmm2 haystack: 'y' at idx 7
    // xmm3 signed word ranges: [-10, -5], [100, 200] (la=4 because word 4 is 0)
    xmm1_in[48..64].copy_from_slice(&i16s([-10, -5, 100, 200, 0, 0, 0, 0]));
    // xmm4 signed words: 5 (no), -11 (no), -7 (yes! idx 2), 150 (yes idx 3), 0 (end)
    xmm1_in[64..80].copy_from_slice(&i16s([5, -11, -7, 150, 0, 1, 2, 3]));
    // xmm5 needle "abc" (len=3), xmm6 haystack "zzzzzzzzzzzzzzab" (len=16 -> partial suffix match at idx 14!)
    xmm1_in[80..96].copy_from_slice(b"abc\0____________");
    xmm1_in[96..112].copy_from_slice(b"zzzzzzzzzzzzzzab");
    c1.mem.push((XMM_STATE, xmm1_in));
    c1.read.push((XMM_STATE, 16)); // xmm0 from la=0 EqualOrdered

    // Case 2: ptest/vptest + vpermilpd variable control (NaN payload & -0.0)
    let mut c2 = Case::new(f_ptest_perm);
    let mut xmm2_in = vec![0u8; 7 * 16];
    let mut ymmh2_in = vec![0u8; 7 * 16];
    xmm2_in[16..32].copy_from_slice(&xmm_bytes(0x00FF, 0x0000)); // xmm1
    xmm2_in[32..48].copy_from_slice(&xmm_bytes(0x00FF, 0x0000)); // xmm2 -> a&b != 0 (ZF=0), ~a&b == 0 (CF=1)
    // ymm3 & ymm4: low halves disjoint, high halves overlap!
    xmm2_in[48..64].copy_from_slice(&xmm_bytes(0x0F, 0));
    ymmh2_in[48..64].copy_from_slice(&xmm_bytes(0, 0x8000));
    xmm2_in[64..80].copy_from_slice(&xmm_bytes(0xF0, 0));
    ymmh2_in[64..80].copy_from_slice(&xmm_bytes(0, 0x8000)); // ZF=0, CF=0 (low has ~a&b = 0xF0 != 0)
    // ymm5 data with distinct NaN payload and -0.0
    let nan_payload = 0x7FF8_1234_5678_9ABCu64;
    let neg_zero = (-0.0f64).to_bits();
    let v_hi0 = 0x7FF0_0000_0000_0001u64; // SNaN payload!
    let v_hi1 = 42.5f64.to_bits();
    xmm2_in[80..96].copy_from_slice(&xmm_bytes(nan_payload, neg_zero));
    ymmh2_in[80..96].copy_from_slice(&xmm_bytes(v_hi0, v_hi1));
    // ymm6 control: only bit 1 of each 64-bit lane selects! Include noise bits in all other bits.
    // lo: lane0 bit1=1 -> neg_zero, lane1 bit1=0 -> nan_payload
    // hi: lane0 bit1=0 -> v_hi0,    lane1 bit1=1 -> v_hi1
    xmm2_in[96..112].copy_from_slice(&xmm_bytes(0xFFFF_FFFF_FFFF_FFFE, 0xFFFF_FFFF_FFFF_FFFD));
    ymmh2_in[96..112].copy_from_slice(&xmm_bytes(0x8000_0000_0000_0001, 0x0000_0000_0000_0002));
    c2.mem.push((XMM_STATE, xmm2_in));
    c2.mem.push((YMMH_STATE, ymmh2_in));
    c2.read.push((XMM_STATE, 16));
    c2.read.push((YMMH_STATE, 16));

    // Case 3: Slice-by-4 crc32
    let c3 = Case::new(f_crc)
        .reg(RAX, 0xFFFF_FFFF_1234_5678u64) // upper 32 bits must be ignored & zeroed!
        .reg(RCX, 0x0123_4567_89AB_CDEFu64)
        .reg(RDX, 0xFEED_FACEu64)
        .reg(R8, 0xABCDu64)
        .reg(R9, 0x5Au64);

    // Case 4: SIMD mem_cache survival + bitcast forwarding + store invalidation
    let buf_va = DATA_ADDR;
    let mut c4 = Case::new(f_mem_fwd).reg(RCX, buf_va);
    let f_in: [u32; 4] = [
        1.5f32.to_bits(),
        2.5f32.to_bits(),
        3.5f32.to_bits(),
        4.5f32.to_bits(),
    ];
    let f_new: [u32; 4] = [10, 20, 30, 40];
    c4.mem.push((buf_va, u32s(f_in)));
    let mut xmm4_in = vec![0u8; 5 * 16];
    xmm4_in[16..32].copy_from_slice(&[0u8; 16]); // xmm1 = 0
    // xmm2 = identity byte shuffle [0..15]
    xmm4_in[32..48].copy_from_slice(&std::array::from_fn::<u8, 16, _>(|i| i as u8));
    xmm4_in[48..64].copy_from_slice(&u32s(f_new)); // xmm3
    c4.mem.push((XMM_STATE, xmm4_in));
    c4.read.push((XMM_STATE, 16)); // xmm0
    c4.read.push((XMM_STATE + 64, 16)); // xmm4

    let out = run(&built, &[c0, c1, c2, c3, c4]);
    for (i, o) in out.iter().enumerate() {
        assert!(o.error.is_empty(), "case {i} trapped: {}", o.error);
    }

    // Verify Case 0: Inline EqualEach
    assert_eq!(out[0].regs[R8], 6, "strcmp first mismatch at byte 6");
    assert_eq!(
        out[0].regs[R9], 12,
        "aliased EqualEach masked-neg-pol leaves invalid lanes 12..15 set -> cttz = 12"
    );
    assert_eq!(
        out[0].regs[R10], 1,
        "pcmpestri64 with i64::MIN & -3: first equal valid lane is 1"
    );
    let mut want_mask = [0xFFu8; 16];
    want_mask[6] = 0x00; // only byte 6 differs ('w' vs 'W'); bytes 12..15 are both invalid -> match!
    assert_eq!(out[0].mem[0], want_mask, "vpcmpistrm EqualEach unit mask");
    assert_eq!(out[0].mem[1], vec![0u8; 16], "vpcmpistrm zeroes ymmh0");

    // Verify Case 1: Vectorized PCMPSTR_IR
    assert_eq!(out[1].regs[R8], 7, "EqualAny 'y' at idx 7");
    assert_eq!(out[1].regs[R9], 2, "signed word Ranges -7 at idx 2");
    assert_eq!(out[1].regs[R10], 14, "EqualOrdered partial suffix at idx 14");
    assert_eq!(
        out[1].mem[0],
        xmm_bytes(0xFF, 0),
        "EqualOrdered la=0 yields all 8 word bits set"
    );

    // Verify Case 2: ptest/vptest + vpermilpd
    assert_eq!(out[2].regs[R8], 0x0100, "ptest: ZF=0, CF=1");
    assert_eq!(out[2].regs[R9], 0x0000, "vptest256: ZF=0, CF=0");
    assert_eq!(
        out[2].mem[0],
        xmm_bytes(neg_zero, nan_payload),
        "vpermilpd lo exact bits"
    );
    assert_eq!(
        out[2].mem[1],
        xmm_bytes(v_hi0, v_hi1),
        "vpermilpd hi exact SNaN bits"
    );

    // Verify Case 3: Slice-by-4 crc32
    let mut want_crc = ref_crc32c(0x1234_5678, 0x0123_4567_89AB_CDEFu64, 8);
    want_crc = ref_crc32c(want_crc, 0xFEED_FACE, 4);
    want_crc = ref_crc32c(want_crc, 0xABCD, 2);
    want_crc = ref_crc32c(want_crc, 0x5A, 1);
    assert_eq!(
        out[3].regs[RAX],
        u64::from(want_crc),
        "chained 64/32/16/8-bit crc32 mismatch"
    );

    // Verify Case 4: SIMD mem_cache bitcast forwarding + store invalidation
    let pavg_bytes: [u8; 16] = std::array::from_fn(|i| {
        let b = u32s(f_in)[i];
        ((u16::from(b) + 1) >> 1) as u8
    });
    let mut want_add = Vec::with_capacity(16);
    for l in 0..4 {
        let a = f32::from_le_bytes(pavg_bytes[l * 4..(l + 1) * 4].try_into().unwrap());
        let b = f32::from_bits(f_in[l]);
        want_add.extend_from_slice(&(a + b).to_le_bytes());
    }
    assert_eq!(out[4].mem[0], want_add, "forwarded addps after pavgb+pshufb");
    assert_eq!(
        out[4].mem[1],
        u32s(f_new),
        "movaps after overwriting [rcx] must observe stored value"
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn host_diff_aliased_pcmpstr_ptest_vpermilpd_and_crc32() {
    use super::simd_diff::{Check, Feature, Kind, Op, check_ops, op};

    let mut ops: Vec<Op> = Vec::new();
    let s42 = Feature::Sse42;
    let avx = Feature::Avx;
    let exact = Check::Exact;

    // Aliased `pcmp{i,e}str{i,m} xmm1, xmm1, imm` across all 4 aggregations & polarities
    // (including inline EqualEach and vectorized PCMPSTR_IR paths, bytes & words, LSB & MSB).
    for imm in [
        0x00, 0x01, 0x04, 0x07, 0x08, 0x09, 0x0C, 0x0D, 0x18, 0x19, 0x28, 0x38, 0x39, 0x48, 0x58,
        0x78, 0x79, 0x7C,
    ] {
        ops.push(op(s42, Kind::I8, exact, |a| a.pcmpistri(xmm1, xmm1, imm)).cases(24));
        ops.push(
            op(s42, Kind::I8, exact, |a| a.pcmpestri(xmm1, xmm1, imm))
                .lengths()
                .cases(24),
        );
        ops.push(op(s42, Kind::I8, exact, |a| a.pcmpistrm(xmm1, xmm1, imm)).cases(16));
        ops.push(
            op(s42, Kind::I8, exact, |a| a.pcmpestrm(xmm1, xmm1, imm))
                .lengths()
                .cases(16),
        );
        ops.push(op(avx, Kind::I8, exact, |a| a.vpcmpistrm(xmm1, xmm1, imm)).cases(16));
    }

    // `ptest` / `vptest` (128 & 256, distinct & aliased) via `@llvm.wasm.anytrue.v2i64`.
    ops.push(op(Feature::Sse41, Kind::I64, exact, |a| a.ptest(xmm1, xmm2)).cases(64));
    ops.push(op(Feature::Sse41, Kind::I64, exact, |a| a.ptest(xmm1, xmm1)).cases(32));
    ops.push(op(avx, Kind::I64, exact, |a| a.vptest(ymm1, ymm2)).cases(64));
    ops.push(op(avx, Kind::I64, exact, |a| a.vptest(ymm1, ymm1)).cases(32));

    // `vpermilpd` variable control (128 & 256, distinct & aliased, exact NaN bits).
    ops.push(op(avx, Kind::F64, exact, |a| a.vpermilpd(xmm1, xmm3, xmm2)).cases(64));
    ops.push(op(avx, Kind::F64, exact, |a| a.vpermilpd(xmm1, xmm1, xmm1)).cases(32));
    ops.push(op(avx, Kind::F64, exact, |a| a.vpermilpd(ymm1, ymm3, ymm2)).cases(64));
    ops.push(op(avx, Kind::F64, exact, |a| a.vpermilpd(ymm1, ymm1, ymm2)).cases(32));

    check_ops("host_diff_aliased_pcmpstr_ptest_vpermilpd_and_crc32", ops);
}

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

#[test]
fn wasm64_asm_codegen_verified_for_hotpaths() {
    let f_ptest = asm_function(0x5000, |a| {
        a.ptest(xmm1, xmm2)?;
        a.sete(al)?;
        a.ret()
    });
    let f_perm = asm_function(0x5100, |a| {
        a.vpermilpd(xmm0, xmm1, xmm2)?;
        a.ret()
    });
    let f_eq = asm_function(0x5200, |a| {
        a.pcmpistri(xmm1, xmm2, 0x18)?;
        a.ret()
    });
    let Some(asm_ptest) = compile_to_wasm64_asm(&lift_module([&f_ptest]).unwrap().ir) else {
        return;
    };
    let asm_perm = compile_to_wasm64_asm(&lift_module([&f_perm]).unwrap().ir).unwrap();
    let asm_eq = compile_to_wasm64_asm(&lift_module([&f_eq]).unwrap().ir).unwrap();

    // 1. ptest lowers directly to `v128.any_true` + `i32.eqz` (zero `v128.const`).
    assert!(
        asm_ptest.contains("v128.any_true") && asm_ptest.contains("i32.eqz"),
        "ptest must lower to v128.any_true + i32.eqz:\n{asm_ptest}"
    );
    assert!(
        !asm_ptest.contains("v128.const"),
        "ptest must not materialize v128.const:\n{asm_ptest}"
    );

    // 2. vpermilpd variable control lowers to `i64x2.shl 62; i64x2.shr_s 63; v128.bitselect`
    //    with no mask `v128.const` and no `i64x2.eq` (only VEX-128 `v128.const 0, 0` for ymmh0).
    assert!(
        asm_perm.contains("i64x2.shl")
            && asm_perm.contains("i64x2.shr_s")
            && asm_perm.contains("v128.bitselect"),
        "vpermilpd must lower to shl/shr_s/bitselect:\n{asm_perm}"
    );
    assert!(
        !asm_perm.contains("i64x2.eq") && !asm_perm.contains("v128.const\t2"),
        "vpermilpd must not materialize mask v128.const or i64x2.eq:\n{asm_perm}"
    );

    // 3. EqualEach pcmpistri lowers inline to `i8x16.bitmask` + `i32.ctz` with zero call / stack spill.
    assert!(
        asm_eq.contains("i8x16.bitmask") && asm_eq.contains("i32.ctz"),
        "EqualEach must lower to i8x16.bitmask + i32.ctz:\n{asm_eq}"
    );
    assert!(
        !asm_eq.contains("__playgta6_pcmpstr") && !asm_eq.contains("__stack_pointer"),
        "EqualEach must not call __playgta6_pcmpstr or spill to Wasm stack:\n{asm_eq}"
    );
}
