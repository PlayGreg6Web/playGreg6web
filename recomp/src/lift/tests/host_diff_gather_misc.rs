//! Host-CPU differential, `%state`-contract, and multi-memory-model tests for:
//! - AVX2 VSIB gathers (`vgather{d,q}p{s,d}`, `vpgather{d,q}{d,q}`, 128- and 256-bit);
//! - SSE4.1 / AVX2 `(v)mpsadbw` (128-bit legacy, VEX-128, AVX2 256-bit, plus aliased forms);
//! - SSE2 / AVX `(v)maskmovdqu` (zero, full, partial, and aliased masks);
//! - SSE4a `movntss` / `movntsd`.

use iced_x86::code_asm::*;
use iced_x86::IcedError;

use super::exec::{
    CODE_BASE, Case, DATA_ADDR, RAX, RBX, RDI, RSP, STACK_TOP, STATE_ADDR, build, exec_or_skip, run,
};
use super::ir::Lcg;
use super::memory_models::models;
use super::simd_diff::{Check, Feature, Kind, Op, check_ops, jit, op};
use super::{Program, assemble};
use crate::lift::{
    FlagSummaries, GuestBase, STATE_XMM_OFFSET, STATE_YMM_HI_OFFSET, lift_function_in,
    lift_module_with,
};

const EXACT: Check = Check::Exact;
const AVX: Feature = Feature::Avx;
const AVX2: Feature = Feature::Avx2;

#[test]
fn mpsadbw_and_vmpsadbw_match_the_host_cpu() {
    use Kind::I8;
    let mut ops: Vec<Op> = Vec::new();
    for i in 0..8u32 {
        ops.push(op(Feature::Sse41, I8, EXACT, move |a| a.mpsadbw(xmm1, xmm2, i)).cases(12));
        ops.push(
            op(Feature::Sse41, I8, EXACT, move |a| {
                a.mpsadbw(xmm1, xmmword_ptr(rbx), i)
            })
            .cases(6),
        );
        ops.push(op(Feature::Sse41, I8, EXACT, move |a| a.mpsadbw(xmm1, xmm1, i)).cases(6));
        ops.push(op(AVX, I8, EXACT, move |a| a.vmpsadbw(xmm1, xmm3, xmm2, i)).cases(8));
        ops.push(
            op(AVX, I8, EXACT, move |a| {
                a.vmpsadbw(xmm1, xmm3, xmmword_ptr(rbx), i)
            })
            .cases(6),
        );
        ops.push(op(AVX, I8, EXACT, move |a| a.vmpsadbw(xmm1, xmm2, xmm1, i)).cases(6));
        ops.push(op(AVX, I8, EXACT, move |a| a.vmpsadbw(xmm1, xmm1, xmm1, i)).cases(4));
    }
    // AVX2 256-bit: all 64 lane-pair immediate combinations (low lane imm[2:0], high lane imm[5:3]).
    for i in 0..64u32 {
        ops.push(op(AVX2, I8, EXACT, move |a| a.vmpsadbw(ymm1, ymm3, ymm2, i)).cases(4));
    }
    for i in [0u32, 0x05, 0x1A, 0x2F, 0x38, 0x3F] {
        ops.push(
            op(AVX2, I8, EXACT, move |a| {
                a.vmpsadbw(ymm1, ymm3, ymmword_ptr(rbx), i)
            })
            .cases(8),
        );
        ops.push(op(AVX2, I8, EXACT, move |a| a.vmpsadbw(ymm1, ymm1, ymm2, i)).cases(8));
        ops.push(op(AVX2, I8, EXACT, move |a| a.vmpsadbw(ymm1, ymm2, ymm1, i)).cases(8));
        ops.push(op(AVX2, I8, EXACT, move |a| a.vmpsadbw(ymm1, ymm1, ymm1, i)).cases(8));
    }
    check_ops("mpsadbw_and_vmpsadbw_match_the_host_cpu", ops);
}

#[test]
fn movntss_and_movntsd_preserve_exact_bits_including_nans() {
    if !exec_or_skip("movntss_and_movntsd_preserve_exact_bits_including_nans") {
        return;
    }
    let prog = Program::new()
        .asm(CODE_BASE, |a| {
            a.movntss(dword_ptr(rbx), xmm1)?;
            a.movntsd(qword_ptr(rbx + 8), xmm2)?;
            a.ret()
        })
        .discover();
    let wasm = build("movntss_sd", prog.values());

    // Signaling NaN with custom payload, -0.0, and non-zero upper lanes.
    let mut x1 = [0u8; 16];
    x1[0..4].copy_from_slice(&0x7F80_1234u32.to_le_bytes());
    x1[4..16].copy_from_slice(&[0xAA; 12]);
    let mut x2 = [0u8; 16];
    x2[0..8].copy_from_slice(&0xFFF0_0000_DEAD_BEEFu64.to_le_bytes());
    x2[8..16].copy_from_slice(&[0x55; 8]);

    let mut case = Case::new(CODE_BASE);
    case.regs[RBX] = DATA_ADDR;
    case.mem.push((STATE_ADDR + STATE_XMM_OFFSET + 16, x1.to_vec()));
    case.mem.push((STATE_ADDR + STATE_XMM_OFFSET + 32, x2.to_vec()));
    case.mem.push((DATA_ADDR, vec![0xCC; 32]));
    case.read.push((DATA_ADDR, 32));
    case.read.push((STATE_ADDR + STATE_XMM_OFFSET + 16, 32));

    let res = run(&wasm, &[case]);
    let mem = &res[0].mem[0];
    assert_eq!(&mem[0..4], &0x7F80_1234u32.to_le_bytes());
    assert_eq!(&mem[4..8], &[0xCC; 4]);
    assert_eq!(&mem[8..16], &0xFFF0_0000_DEAD_BEEFu64.to_le_bytes());
    assert_eq!(&mem[16..32], &[0xCC; 16]);
    // Source XMM registers are untouched.
    assert_eq!(&res[0].mem[1][0..16], &x1);
    assert_eq!(&res[0].mem[1][16..32], &x2);
}

/// `(base_offset, ymm0..3, mem_buf)` test vector for [`diff_custom_memory_op`].
type MemDiffCase = (usize, [[u8; 32]; 4], [u8; 64]);

/// Runs a single instruction form both natively on the host CPU and lifted to wasm64 across
/// custom `(ymm0..3, base_offset, mem_buf)` test cases, asserting bit-exact equality on full
/// 256-bit `ymm0..3` and the 64-byte memory buffer.
fn diff_custom_memory_op(
    name: &str,
    build_ins: impl FnOnce(&mut CodeAssembler) -> Result<(), IcedError>,
    base_reg: usize,
    cases_in: &[MemDiffCase],
) {
    if !exec_or_skip(name) {
        return;
    }
    let ins_bytes = assemble(CODE_BASE, build_ins);
    let Some(stub) = jit::stub(&ins_bytes) else {
        eprintln!("skipping {name}: no executable memory available");
        return;
    };
    let mut func_bytes = ins_bytes.clone();
    func_bytes.push(0xC3); // ret
    let prog = Program::new().bytes(CODE_BASE, &func_bytes).discover();
    let wasm = build(name, prog.values());

    let mut wasm_cases = Vec::with_capacity(cases_in.len());
    let mut native_results = Vec::with_capacity(cases_in.len());
    for &(base_off, ymms, mem_init) in cases_in {
        // Native host execution.
        let mut host_buf = mem_init;
        let mut ctx = jit::Ctx {
            mxcsr: 0x1F80,
            rflags: 0x202,
            ..Default::default()
        };
        ctx.ymm[..4].copy_from_slice(&ymms);
        ctx.gpr[base_reg] = if base_off == usize::MAX {
            0 // deliberate null pointer for zero-mask fault-isolation test
        } else {
            host_buf.as_mut_ptr() as u64 + base_off as u64
        };
        jit::run(stub, &mut ctx);
        native_results.push((ctx, host_buf));

        // Lifted wasm64 execution.
        let mut c = Case::new(CODE_BASE);
        c.regs[base_reg] = if base_off == usize::MAX {
            0
        } else {
            DATA_ADDR + base_off as u64
        };
        c.mem.push((DATA_ADDR, mem_init.to_vec()));
        for (r, ymm) in ymms.iter().enumerate() {
            c.mem
                .push((STATE_ADDR + STATE_XMM_OFFSET + (r as u64) * 16, ymm[0..16].to_vec()));
            c.mem
                .push((STATE_ADDR + STATE_YMM_HI_OFFSET + (r as u64) * 16, ymm[16..32].to_vec()));
        }
        c.read.push((STATE_ADDR + STATE_XMM_OFFSET, 64));
        c.read.push((STATE_ADDR + STATE_YMM_HI_OFFSET, 64));
        c.read.push((DATA_ADDR, 64));
        wasm_cases.push(c);
    }

    let wasm_results = run(&wasm, &wasm_cases);
    for (ci, ((native_ctx, native_buf), wres)) in
        native_results.iter().zip(wasm_results.iter()).enumerate()
    {
        assert!(
            wres.error.is_empty(),
            "{name} case {ci}: unexpected wasm trap {:?}",
            wres.error
        );
        for r in 0..4 {
            let mut got = [0u8; 32];
            got[0..16].copy_from_slice(&wres.mem[0][r * 16..(r + 1) * 16]);
            got[16..32].copy_from_slice(&wres.mem[1][r * 16..(r + 1) * 16]);
            assert_eq!(
                got, native_ctx.ymm[r],
                "{name} case {ci}: ymm{r} mismatch\n  lifted: {:02x?}\n  native: {:02x?}",
                got, native_ctx.ymm[r]
            );
        }
        assert_eq!(
            wres.mem[2].as_slice(),
            native_buf.as_slice(),
            "{name} case {ci}: memory mismatch"
        );
    }
}

/// Builds deterministic gather test cases: `ymm1` = pre-filled destination, `ymm2` = VSIB indices,
/// `ymm3` = mask. Masked-out lanes deliberately carry huge out-of-bounds indices so any spurious
/// memory access would immediately fault on both host and wasm!
fn gather_cases(
    idx_bytes: usize,
    data_bytes: usize,
    scale: i64,
    base_off: usize,
    disp: i64,
) -> Vec<MemDiffCase> {
    let mut rng = Lcg(0x6A74_3E21_9988_7766);
    let mut mem = [0u8; 64];
    for (i, b) in mem.iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(37)).wrapping_add(0x13);
    }

    // Valid element byte offsets in `0..=64 - data_bytes`.
    let max_byte = (64 - data_bytes) as i64;
    let pick_index = |rng: &mut Lcg, active: bool| -> i64 {
        if !active {
            // Deliberately unmapped / extreme index (must never be dereferenced!).
            if rng.next() & 1 == 0 {
                0x3FFF_0000
            } else {
                -0x3FFF_0000
            }
        } else {
            // Pick a target byte offset divisible by `scale` relative to `base_off + disp`,
            // testing both negative and positive indices when `base_off + disp > 0`.
            let origin = base_off as i64 + disp;
            let lo_idx = (-origin).div_euclid(scale) + i64::from((-origin).rem_euclid(scale) != 0);
            let hi_idx = (max_byte - origin).div_euclid(scale);
            let span = (hi_idx - lo_idx + 1).max(1) as u64;
            lo_idx + (rng.next() % span) as i64
        }
    };

    // Mask patterns over up to 8 lanes: all-1, all-0, alternating, single-lane, pseudo-random.
    let mask_patterns: &[u8] = &[
        0xFF, 0x00, 0xAA, 0x55, 0x01, 0x02, 0x04, 0x08, 0x10, 0x80, 0x03, 0xC3, 0x3C, 0xF0, 0x0F,
    ];
    let mut out = Vec::new();
    for (pi, &pat) in mask_patterns.iter().enumerate() {
        let mut ymms = [[0u8; 32]; 4];
        // Pre-fill all 4 YMM registers with distinctive non-zero bytes (checks upper-half
        // zeroing on VEX-128 dst & mask, and preservation of masked-out dst lanes).
        for ymm in &mut ymms {
            for b in ymm.iter_mut() {
                *b = (rng.next() & 0xFF) as u8 | 0x01;
            }
        }
        // Build index register (`ymm2`) and mask register (`ymm3`).
        let idx_lanes = 32 / idx_bytes;
        for l in 0..idx_lanes {
            let active = (pat >> (l % 8)) & 1 != 0;
            let val = pick_index(&mut rng, active);
            if idx_bytes == 4 {
                ymms[2][l * 4..(l + 1) * 4].copy_from_slice(&(val as i32).to_le_bytes());
            } else {
                ymms[2][l * 8..(l + 1) * 8].copy_from_slice(&val.to_le_bytes());
            }
        }
        let mask_lanes = 32 / data_bytes;
        for l in 0..mask_lanes {
            let active = (pat >> (l % 8)) & 1 != 0;
            if data_bytes == 4 {
                // Mix sign-bit-only (`0x8000_0000`) and all-ones (`0xFFFF_FFFF`) for active,
                // and `0x0000_0000` / `0x7FFF_FFFF` (positive non-zero!) for inactive.
                let m: u32 = match (active, (pi + l) & 1) {
                    (true, 0) => 0x8000_0000,
                    (true, _) => 0xFFFF_FFFF,
                    (false, 0) => 0x0000_0000,
                    (false, _) => 0x7FFF_FFFF,
                };
                ymms[3][l * 4..(l + 1) * 4].copy_from_slice(&m.to_le_bytes());
            } else {
                let m: u64 = match (active, (pi + l) & 1) {
                    (true, 0) => 0x8000_0000_0000_0000,
                    (true, _) => 0xFFFF_FFFF_FFFF_FFFF,
                    (false, 0) => 0x0000_0000_0000_0000,
                    (false, _) => 0x7FFF_FFFF_FFFF_FFFF,
                };
                ymms[3][l * 8..(l + 1) * 8].copy_from_slice(&m.to_le_bytes());
            }
        }
        // When all mask lanes are inactive (`pat == 0`), also test with a null base pointer to
        // prove zero memory accesses happen on all-zero masks.
        let eff_base = if pat == 0 && disp == 0 {
            usize::MAX
        } else {
            base_off
        };
        out.push((eff_base, ymms, mem));
    }
    out
}

#[test]
fn avx2_gathers_match_the_host_cpu() {
    if !is_x86_feature_detected!("avx2") {
        eprintln!("skipping avx2_gathers_match_the_host_cpu: host CPU lacks AVX2");
        return;
    }
    // 1. 32-bit data, 32-bit signed indices: vgatherdps / vpgatherdd (scales 1, 2, 4, 8 + disp).
    diff_custom_memory_op(
        "vgatherdps_128_s1",
        |a| a.vgatherdps_3(xmm1, dword_ptr(rbx + xmm2), xmm3),
        RBX,
        &gather_cases(4, 4, 1, 24, 0),
    );
    diff_custom_memory_op(
        "vgatherdps_256_s4_disp",
        |a| a.vgatherdps_3(ymm1, dword_ptr(rbx + ymm2 * 4 + 8), ymm3),
        RBX,
        &gather_cases(4, 4, 4, 16, 8),
    );
    diff_custom_memory_op(
        "vpgatherdd_128_s2",
        |a| a.vpgatherdd_3(xmm1, dword_ptr(rbx + xmm2 * 2), xmm3),
        RBX,
        &gather_cases(4, 4, 2, 20, 0),
    );
    diff_custom_memory_op(
        "vpgatherdd_256_s8",
        |a| a.vpgatherdd_3(ymm1, dword_ptr(rbx + ymm2 * 8), ymm3),
        RBX,
        &gather_cases(4, 4, 8, 24, 0),
    );

    // 2. 64-bit data, 32-bit signed indices: vgatherdpd / vpgatherdq (index is always xmm!).
    diff_custom_memory_op(
        "vgatherdpd_128_s8",
        |a| a.vgatherdpd_3(xmm1, qword_ptr(rbx + xmm2 * 8), xmm3),
        RBX,
        &gather_cases(4, 8, 8, 16, 0),
    );
    diff_custom_memory_op(
        "vgatherdpd_256_s1_disp",
        |a| a.vgatherdpd_3(ymm1, qword_ptr(rbx + xmm2 + 4), ymm3),
        RBX,
        &gather_cases(4, 8, 1, 20, 4),
    );
    diff_custom_memory_op(
        "vpgatherdq_128_s4",
        |a| a.vpgatherdq_3(xmm1, qword_ptr(rbx + xmm2 * 4), xmm3),
        RBX,
        &gather_cases(4, 8, 4, 16, 0),
    );
    diff_custom_memory_op(
        "vpgatherdq_256_s8_neg",
        |a| a.vpgatherdq_3(ymm1, qword_ptr(rbx + xmm2 * 8 - 8), ymm3),
        RBX,
        &gather_cases(4, 8, 8, 32, -8),
    );

    // 3. 32-bit data, 64-bit signed indices: vgatherqps / vpgatherqd (dst/mask always xmm; 128-bit
    //    zeroes dst[127:64]!).
    diff_custom_memory_op(
        "vgatherqps_128_s4",
        |a| a.vgatherqps_3(xmm1, dword_ptr(rbx + xmm2 * 4), xmm3),
        RBX,
        &gather_cases(8, 4, 4, 24, 0),
    );
    diff_custom_memory_op(
        "vgatherqps_256_s4_disp",
        |a| a.vgatherqps_3(xmm1, dword_ptr(rbx + ymm2 * 4 + 4), xmm3),
        RBX,
        &gather_cases(8, 4, 4, 16, 4),
    );
    diff_custom_memory_op(
        "vpgatherqd_128_s1",
        |a| a.vpgatherqd_3(xmm1, dword_ptr(rbx + xmm2), xmm3),
        RBX,
        &gather_cases(8, 4, 1, 24, 0),
    );
    diff_custom_memory_op(
        "vpgatherqd_256_s8",
        |a| a.vpgatherqd_3(xmm1, dword_ptr(rbx + ymm2 * 8), xmm3),
        RBX,
        &gather_cases(8, 4, 8, 24, 0),
    );

    // 4. 64-bit data, 64-bit signed indices: vgatherqpd / vpgatherqq.
    diff_custom_memory_op(
        "vgatherqpd_128_s8",
        |a| a.vgatherqpd_3(xmm1, qword_ptr(rbx + xmm2 * 8), xmm3),
        RBX,
        &gather_cases(8, 8, 8, 24, 0),
    );
    diff_custom_memory_op(
        "vgatherqpd_256_s4_disp",
        |a| a.vgatherqpd_3(ymm1, qword_ptr(rbx + ymm2 * 4 + 8), ymm3),
        RBX,
        &gather_cases(8, 8, 4, 16, 8),
    );
    diff_custom_memory_op(
        "vpgatherqq_128_s1",
        |a| a.vpgatherqq_3(xmm1, qword_ptr(rbx + xmm2), xmm3),
        RBX,
        &gather_cases(8, 8, 1, 24, 0),
    );
    diff_custom_memory_op(
        "vpgatherqq_256_s8",
        |a| a.vpgatherqq_3(ymm1, qword_ptr(rbx + ymm2 * 8), ymm3),
        RBX,
        &gather_cases(8, 8, 8, 24, 0),
    );

    // 5. Known-zero mask fast path (`vxorps ymm3, ymm3, ymm3` before gather).
    diff_custom_memory_op(
        "vgatherqps_128_known_zero_mask",
        |a| {
            a.vxorps(xmm3, xmm3, xmm3)?;
            a.vgatherqps_3(xmm1, dword_ptr(rbx + xmm2 * 4), xmm3)
        },
        RBX,
        &gather_cases(8, 4, 4, 24, 0)[..4],
    );
}

#[test]
fn maskmovdqu_and_vmaskmovdqu_match_the_host_cpu() {
    let mut rng = Lcg(0x4D41_534B_4D4F_5631);
    let mut mem = [0u8; 64];
    for (i, b) in mem.iter_mut().enumerate() {
        *b = 0xA0u8.wrapping_add(i as u8);
    }
    let byte_masks: &[[u8; 16]] = &[
        [0x00; 16], // all masked out (also tested with null RDI!)
        [0x7F; 16], // positive non-zero bytes -> all masked out!
        [0xFF; 16], // full 16-byte fast path
        [0x80; 16], // sign-bit-only full 16-byte fast path
        [
            0x80, 0x00, 0xFF, 0x7F, 0x01, 0x81, 0x00, 0xFE, 0x90, 0x10, 0x00, 0x80, 0x7E, 0xFF,
            0x00, 0x80,
        ],
        [
            0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00,
        ],
        [
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x80,
        ],
    ];
    let mut cases = Vec::new();
    for (i, bm) in byte_masks.iter().enumerate() {
        let mut ymms = [[0u8; 32]; 4];
        for ymm in &mut ymms {
            for b in ymm.iter_mut() {
                *b = (rng.next() & 0xFF) as u8 | 0x01;
            }
        }
        ymms[2][0..16].copy_from_slice(bm);
        // Hardware `maskmovdqu` may still check TLB permissions on `[rdi]` when the mask is all
        // zeros (Intel SDM), so pass a valid buffer address and verify zero bytes are modified.
        let off = (i * 3) % 40;
        cases.push((off, ymms, mem));
    }

    diff_custom_memory_op(
        "maskmovdqu_sse2",
        |a| a.maskmovdqu(xmm1, xmm2),
        RDI,
        &cases,
    );
    // Aliased `maskmovdqu xmm1, xmm1` (data == mask; only negative bytes get written).
    let mut alias_cases = Vec::new();
    for bm in byte_masks {
        let mut ymms = [[0u8; 32]; 4];
        for ymm in &mut ymms {
            for b in ymm.iter_mut() {
                *b = (rng.next() & 0xFF) as u8 | 0x01;
            }
        }
        ymms[1][0..16].copy_from_slice(bm);
        alias_cases.push((8, ymms, mem));
    }
    diff_custom_memory_op(
        "maskmovdqu_sse2_alias",
        |a| a.maskmovdqu(xmm1, xmm1),
        RDI,
        &alias_cases,
    );

    if is_x86_feature_detected!("avx") {
        // Also proves `vmaskmovdqu` does NOT zero `ymm1[255:128]` (reads-only op0)!
        diff_custom_memory_op(
            "vmaskmovdqu_avx",
            |a| a.vmaskmovdqu(xmm1, xmm2),
            RDI,
            &cases,
        );
        diff_custom_memory_op(
            "vmaskmovdqu_avx_alias",
            |a| a.vmaskmovdqu(xmm1, xmm1),
            RDI,
            &alias_cases,
        );
    }
}

/// Verifies `docs/LIFTER_STATE_CONTRACT.md` for AVX2 gathers and `(v)maskmovdqu`:
/// - valid gathers have precise summaries whose `written` covers BOTH `dst` (`xmm`+`ymmh`) and
///   `mask` (`xmm`+`ymmh`), and whose `touched` covers `vindex` and the base GPR;
/// - overlapping-register `#UD` gathers conservatively fall back to `ALL_STATE`;
/// - `vmaskmovdqu` does NOT mark `op0` (`xmm`/`ymmh`) as written, and marks `rdi` as touched;
/// - direct calls into gather/maskmovdqu callees preserve caller registers and lift cleanly
///   under every memory model (Flat, Windowed, PageTable).
#[test]
fn gather_and_maskmovdqu_state_contract_and_memory_models() {
    const ALL_STATE: u64 = (1u64 << 49) - 1;
    const XMM_SHIFT: u32 = 16;
    const YMMH_SHIFT: u32 = 32;
    let xmm_bit = |i: u32| 1u64 << (XMM_SHIFT + i);
    let ymmh_bit = |i: u32| 1u64 << (YMMH_SHIFT + i);

    const GATHER_128: u64 = CODE_BASE;
    const GATHER_QPS_256: u64 = CODE_BASE + 0x100;
    const GATHER_UD: u64 = CODE_BASE + 0x200;
    const VMASKMOVDQU_FN: u64 = CODE_BASE + 0x300;
    const CALLER: u64 = CODE_BASE + 0x400;

    let prog = Program::new()
        .asm(GATHER_128, |a| {
            a.vgatherdps_3(xmm1, dword_ptr(rax + xmm2 * 4), xmm3)?;
            a.ret()
        })
        .asm(GATHER_QPS_256, |a| {
            a.vgatherqps_3(xmm4, dword_ptr(rbx + ymm5 * 4), xmm6)?;
            a.ret()
        })
        .asm(GATHER_UD, |a| {
            a.vpgatherdd_3(xmm1, dword_ptr(rax + xmm1 * 4), xmm3)?;
            a.ret()
        })
        .asm(VMASKMOVDQU_FN, |a| {
            a.vmaskmovdqu(xmm1, xmm2)?;
            a.ret()
        })
        .asm(CALLER, |a| {
            a.call(GATHER_128)?;
            a.call(VMASKMOVDQU_FN)?;
            a.ret()
        })
        .discover();

    let summaries = FlagSummaries::compute(prog.values());

    // 128-bit vgatherdps xmm1, [rax + xmm2*4], xmm3:
    // written MUST include xmm1, ymmh1 (VEX-128), xmm3, ymmh3 (VEX-128 mask zeroing).
    let w128 = summaries.written(GATHER_128).expect("analysed");
    let t128 = summaries.touched(GATHER_128).expect("analysed");
    assert_ne!(w128, ALL_STATE, "valid gather should have precise summary");
    let expected_w128 = xmm_bit(1) | ymmh_bit(1) | xmm_bit(3) | ymmh_bit(3);
    assert_eq!(
        w128 & expected_w128,
        expected_w128,
        "128-bit gather written={w128:#x} must cover dst+mask xmm & ymmh"
    );
    assert_eq!(w128 & (xmm_bit(2) | ymmh_bit(2)), 0, "vindex is read-only");
    assert_ne!(t128 & xmm_bit(2), 0, "vindex xmm2 must be touched");
    assert_ne!(t128 & (1u64 << RAX), 0, "base GPR rax must be touched");

    // 256-bit-index vgatherqps xmm4, [rbx + ymm5*4], xmm6:
    let wqps = summaries.written(GATHER_QPS_256).expect("analysed");
    let tqps = summaries.touched(GATHER_QPS_256).expect("analysed");
    assert_ne!(wqps, ALL_STATE);
    let expected_wqps = xmm_bit(4) | ymmh_bit(4) | xmm_bit(6) | ymmh_bit(6);
    assert_eq!(wqps & expected_wqps, expected_wqps);
    assert_ne!(tqps & (xmm_bit(5) | ymmh_bit(5)), 0, "ymm5 index touched");
    assert_eq!(
        tqps & ymmh_bit(5),
        ymmh_bit(5),
        "ymm5 upper half must be touched"
    );

    // Overlapping-register #UD gather must conservatively mark ALL_STATE.
    assert_eq!(summaries.written(GATHER_UD).expect("analysed"), ALL_STATE);

    // vmaskmovdqu xmm1, xmm2: writes NO registers (op0 is read-only!).
    let wmm = summaries.written(VMASKMOVDQU_FN).expect("analysed");
    let tmm = summaries.touched(VMASKMOVDQU_FN).expect("analysed");
    assert_ne!(wmm, ALL_STATE);
    assert_eq!(
        wmm & (xmm_bit(1) | ymmh_bit(1) | xmm_bit(2) | ymmh_bit(2)),
        0,
        "vmaskmovdqu must not mark xmm1/ymmh1/xmm2/ymmh2 as written"
    );
    assert_ne!(tmm & (1u64 << RDI), 0, "vmaskmovdqu must touch rdi");
    assert_ne!(tmm & xmm_bit(1), 0);
    assert_ne!(tmm & xmm_bit(2), 0);

    // Every memory model (Flat, Windowed, PageTable, ...) lifts valid functions cleanly and
    // compiles to valid Wasm64 (when llvm/wasm-ld/node are available).
    let valid_prog: std::collections::BTreeMap<_, _> = prog
        .iter()
        .filter(|&(&va, _)| va != GATHER_UD)
        .map(|(&va, f)| (va, f.clone()))
        .collect();
    for (model_name, model) in models() {
        let lifted = lift_module_with(valid_prog.values(), model)
            .unwrap_or_else(|e| panic!("lift failed under {model_name}: {e:?}"));
        for f in &lifted.functions {
            assert!(
                f.unsupported.is_empty(),
                "{model_name} function {:#x} had unsupported instructions: {:?}",
                f.entry,
                f.unsupported
            );
        }
    }

    // End-to-end call-boundary execution test: caller holds live data in ymm1/ymm3/ymm7, calls
    // GATHER_128 (which mutates xmm1, zeroes ymmh1, zeroes xmm3+ymmh3) and VMASKMOVDQU_FN
    // (which stores bytes to [rdi] without touching ymm1's upper half).
    if !exec_or_skip("gather_and_maskmovdqu_state_contract_and_memory_models") {
        return;
    }
    let caller_ir = lift_function_in(&valid_prog[&CALLER], GuestBase::default(), &summaries)
        .expect("caller lifts");
    assert!(caller_ir.unsupported.is_empty());

    let wasm = build("gather_call_boundary", valid_prog.values());
    let mut data = vec![0u8; 64];
    for i in 0..16u32 {
        data[(i * 4) as usize..(i * 4 + 4) as usize]
            .copy_from_slice(&(0x1000_0000u32 + i).to_le_bytes());
    }
    let mut dst_in = [0u8; 16];
    for i in 0..4u32 {
        dst_in[(i * 4) as usize..(i * 4 + 4) as usize]
            .copy_from_slice(&(0xAAAA_0000u32 + i).to_le_bytes());
    }
    // Indices [3, 0x7FFF0000 (masked out), 1, 5]
    let mut idx_in = [0u8; 16];
    for (i, v) in [3i32, 0x7FFF_0000, 1, 5].iter().enumerate() {
        idx_in[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    // Mask: lanes 0, 2, 3 active; lane 1 inactive.
    let mut mask_in = [0u8; 16];
    for (i, v) in [0x8000_0000u32, 0x7FFF_FFFF, 0xFFFF_FFFF, 0x8000_0001]
        .iter()
        .enumerate()
    {
        mask_in[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }

    let mut case = Case::new(CALLER);
    case.regs[RAX] = DATA_ADDR;
    case.regs[RDI] = DATA_ADDR + 48; // maskmovdqu writes to DATA_ADDR+48 using xmm2 as mask
    case.regs[RSP] = STACK_TOP;
    case.mem.push((DATA_ADDR, data));
    case.mem
        .push((STATE_ADDR + STATE_XMM_OFFSET + 16, dst_in.to_vec()));
    case.mem
        .push((STATE_ADDR + STATE_YMM_HI_OFFSET + 16, vec![0xEE; 16]));
    case.mem
        .push((STATE_ADDR + STATE_XMM_OFFSET + 32, idx_in.to_vec()));
    case.mem
        .push((STATE_ADDR + STATE_XMM_OFFSET + 48, mask_in.to_vec()));
    case.mem
        .push((STATE_ADDR + STATE_YMM_HI_OFFSET + 48, vec![0xDD; 16]));
    case.read.push((STATE_ADDR + STATE_XMM_OFFSET + 16, 48)); // xmm1..3
    case.read.push((STATE_ADDR + STATE_YMM_HI_OFFSET + 16, 48)); // ymmh1..3

    let res = run(&wasm, &[case]);
    assert!(res[0].error.is_empty(), "unexpected trap: {:?}", res[0].error);
    let xmm1_out = &res[0].mem[0][0..16];
    let xmm3_out = &res[0].mem[0][32..48];
    let ymmh1_out = &res[0].mem[1][0..16];
    let ymmh3_out = &res[0].mem[1][32..48];
    // Lane 0 = data[3], lane 1 = preserved dst_in[1], lane 2 = data[1], lane 3 = data[5].
    let mut expected_xmm1 = [0u8; 16];
    expected_xmm1[0..4].copy_from_slice(&0x1000_0003u32.to_le_bytes());
    expected_xmm1[4..8].copy_from_slice(&0xAAAA_0001u32.to_le_bytes());
    expected_xmm1[8..12].copy_from_slice(&0x1000_0001u32.to_le_bytes());
    expected_xmm1[12..16].copy_from_slice(&0x1000_0005u32.to_le_bytes());
    assert_eq!(xmm1_out, &expected_xmm1);
    assert_eq!(ymmh1_out, &[0u8; 16], "VEX-128 gather must zero ymmh(dst)");
    assert_eq!(xmm3_out, &[0u8; 16], "gather must zero xmm(mask)");
    assert_eq!(ymmh3_out, &[0u8; 16], "VEX-128 gather must zero ymmh(mask)");
}
