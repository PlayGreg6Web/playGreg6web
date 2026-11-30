//! Focused unit, IR-regression, Wasm64 execution, and host-differential tests for the
//! provably-sound Wasm64 lifter hot-path and code-size optimizations:
//! 1. `(v)ptest` / `vtestp{s,d}` and `clc`/`stc`/`cmc` direct flag fusion + dead-flag elision
//! 2. Exact CFG-wide local-alloca DSE + unused alloca elimination (preserving all `%state.*` stores)
//! 3. SSA known-bits (`add`/`sub`/`mul`/`udiv`/`urem`/Wasm SIMD bitmask/anytrue) + algebraic,
//!    cast-chain, self-`fcmp`, and `select` folding
//! 4. Sub-element little-endian memory forwarding (scalar/XMM/YMM) with overlapping-store
//!    invalidation soundness + `mem_cache` survival across pure helpers + LLVM pure attributes
//! 5. Intra-block stack provenance propagation (`add`/`sub`/`and`/`inc`/`dec`/`cmov`/`pop`/`leave`/`enter`)
//! 6. Self-move / `xchg` / SIMD-move cleanup, known-32-bit `mov r32, r32`, and EBB `ymmh_zeroed`

use iced_x86::code_asm::*;

use super::exec::{
    CODE_BASE, Case, R8, R9, R10, RAX, RBX, RCX, RDX, RSI, RSP, STACK_TOP, STATE_ADDR, build,
    exec_or_skip, run,
};
use super::{Program, asm_function};
use crate::lift::memory::{Window, WindowCheck};
use crate::lift::{
    GuestBase, MemoryModel, STATE_XMM_OFFSET, STATE_YMM_HI_OFFSET, lift_function,
    lift_function_with, lift_module, lift_module_with,
};

const XMM_STATE: u64 = STATE_ADDR + STATE_XMM_OFFSET;
const YMMH_STATE: u64 = STATE_ADDR + STATE_YMM_HI_OFFSET;

fn block_ir<'a>(ir: &'a str, label: &str) -> &'a str {
    let marker = format!("\n{label}:\n");
    let start = ir
        .find(&marker)
        .unwrap_or_else(|| panic!("block {label} not found:\n{ir}"))
        + marker.len();
    let rest = &ir[start..];
    let end = rest
        .lines()
        .scan(0usize, |pos, line| {
            let line_start = *pos;
            *pos += line.len() + 1;
            Some((line_start, line))
        })
        .find(|(_, line)| !line.starts_with(' ') && !line.starts_with('\t'))
        .map_or(rest.len(), |(pos, _)| pos);
    &rest[..end]
}

fn ir_instruction_count(ir: &str) -> usize {
    ir.lines()
        .filter(|l| l.starts_with(' ') || l.starts_with('\t'))
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with(';') && !l.ends_with(':'))
        .count()
}

fn window_stack_model() -> MemoryModel {
    MemoryModel::Windowed(Window {
        base: 0x0000_0001_0000_0000,
        size: 0x0100_0000,
        flat: GuestBase::Symbol,
        check: WindowCheck::Branch,
        contiguous_runs: true,
        stack_flat: true,
    })
}

fn xmm_bytes(lo: u64, hi: u64) -> Vec<u8> {
    [lo.to_le_bytes(), hi.to_le_bytes()].concat()
}

#[test]
fn ir_vec_test_and_carry_flag_fusion() {
    // 1. `ptest xmm0, xmm1; jne` fuses directly to `icmp ne` on `@llvm.wasm.anytrue.v2i64`
    //    without storing `%zf`/`%cf` or negating an `icmp eq`.
    let f_ptest_jne = asm_function(0x1000, |a| {
        let mut nz = a.create_label();
        a.ptest(xmm0, xmm1)?;
        a.jne(nz)?;
        a.sub(eax, eax)?;
        a.ret()?;
        a.set_label(&mut nz)?;
        a.mov(eax, 1)?;
        a.sub(ecx, ecx)?;
        a.ret()
    });
    let ir = lift_function(&f_ptest_jne).expect("lifts").ir;
    let bb0 = block_ir(&ir, "bb_1000");
    assert!(
        bb0.contains("@llvm.wasm.anytrue.v2i64(")
            && bb0.contains("icmp ne i32 ")
            && !bb0.contains("icmp eq i32 ")
            && !bb0.contains("xor i1 ")
            && !bb0.contains("store i1 "),
        "ptest; jne must fuse directly to icmp ne without negation or flag stores:\n{ir}"
    );

    // 2. Aliased `vptest ymm0, ymm0; jb / jae / jbe / ja` folds CF=1 -> constant branches/sets!
    let f_same = asm_function(0x1100, |a| {
        a.vptest(ymm0, ymm0)?;
        a.setb(al)?; // CF = 1 -> 1
        a.setae(cl)?; // !CF = 0 -> 0
        a.setbe(dl)?; // CF | ZF = 1 -> 1
        a.seta(bl)?; // !CF & !ZF = 0 -> 0
        a.sub(r8d, r8d)?; // kill all 6 flags
        a.ret()
    });
    let ir_same = lift_function(&f_same).expect("lifts").ir;
    let bb_same = block_ir(&ir_same, "bb_1100");
    assert!(
        !bb_same.contains("@llvm.wasm.anytrue.v2i64(") && !bb_same.contains("store i1 "),
        "same-reg vptest CF/be/a consumers must fold to constants without anytrue or flag stores:\n{ir_same}"
    );

    // 3. `vtestps ymm0, ymm1; ja` (256-bit, distinct operands) fuses directly with bitmask
    //    and zero flag-alloca stores.
    let f_vtestps = asm_function(0x1200, |a| {
        let mut taken = a.create_label();
        a.vtestps(ymm0, ymm1)?;
        a.ja(taken)?;
        a.sub(eax, eax)?;
        a.ret()?;
        a.set_label(&mut taken)?;
        a.mov(eax, 7)?;
        a.sub(ecx, ecx)?;
        a.ret()
    });
    let ir_vt = lift_function(&f_vtestps).expect("lifts").ir;
    let bb_vt = block_ir(&ir_vt, "bb_1200");
    assert!(
        bb_vt.contains("@llvm.wasm.bitmask.v4i32(")
            && !bb_vt.contains("store i1 ")
            && !bb_vt.contains("load i1 "),
        "vtestps; ja must fuse with bitmask and zero flag alloca traffic:\n{ir_vt}"
    );

    // 4. `ptest xmm0, [rcx]` with all flags dead MUST still emit the guest memory read (#PF).
    let f_mem_dead = asm_function(0x1300, |a| {
        a.ptest(xmm0, xmmword_ptr(rcx))?;
        a.sub(eax, eax)?; // kills all 6 flags
        a.ret()
    });
    let ir_mem = lift_function(&f_mem_dead).expect("lifts").ir;
    let bb_mem = block_ir(&ir_mem, "bb_1300");
    assert!(
        bb_mem.contains("load <2 x i64>, ptr %t") && !bb_mem.contains("@llvm.wasm.anytrue"),
        "dead-flag ptest [mem] must preserve the memory load while eliding anytrue:\n{ir_mem}"
    );

    // 5. `clc`/`stc`/`cmc` fuse directly into `adc`/`setb`/`jb` without touching `%cf`.
    let f_carry = asm_function(0x1400, |a| {
        a.clc()?;
        a.adc(rax, rcx)?; // CF=0 -> plain add, no zext i1!
        a.stc()?;
        a.setb(dl)?; // CF=1 -> constant 1
        a.cmc()?;
        a.setb(bl)?; // !1 -> constant 0
        a.sub(r8d, r8d)?; // kill all 6 flags
        a.ret()
    });
    let ir_carry = lift_function(&f_carry).expect("lifts").ir;
    let bb_carry = block_ir(&ir_carry, "bb_1400");
    assert!(
        !bb_carry.contains("ptr %cf") && !bb_carry.contains("zext i1 "),
        "clc/stc/cmc consumers must fold constants directly without %cf traffic or zext i1:\n{ir_carry}"
    );
}

#[test]
fn ir_cfg_wide_local_alloca_dse_and_state_contract() {
    // 1. Leaf function: zero unused local allocas for write-only registers and flags,
    //    while EVERY `%state.*` store-back stays intact (LIFTER_STATE_CONTRACT.md).
    let f_leaf = asm_function(0x1000, |a| {
        a.lea(rax, ptr(rcx + rdx * 4 + 16))?;
        a.add(rax, r8)?;
        a.ret()
    });
    let ir_leaf = lift_function(&f_leaf).expect("lifts").ir;
    assert!(
        !ir_leaf.contains("%rax = alloca")
            && !ir_leaf.contains("%cf = alloca")
            && !ir_leaf.contains("%zf = alloca")
            && !ir_leaf.contains(", ptr %rax\n"),
        "leaf function must eliminate unused %rax and flag allocas:\n{ir_leaf}"
    );
    assert!(
        ir_leaf.contains("ptr %state.gpr0, !tbaa !9002\n")
            && ir_leaf.contains("ptr %state.gpr4, !tbaa !9002\n"),
        "state store-backs for rax and rsp must remain:\n{ir_leaf}"
    );
    for f in 0..6 {
        assert!(
            ir_leaf.contains(&format!("ptr %state.flag{f}, !tbaa !9002\n")),
            "state store-back for flag{f} must remain:\n{ir_leaf}"
        );
    }
    assert!(
        ir_instruction_count(&ir_leaf) <= 65,
        "leaf IR instruction count regression ({}):\n{ir_leaf}",
        ir_instruction_count(&ir_leaf)
    );

    // 2. Multi-block diamond: `rax` overwritten in both arms -> initial store to `%rax` in
    //    bb_1000 is dead across blocks and eliminated, while `%rax` stores feeding `ret_epilog`
    //    are strictly preserved.
    let f_diamond = asm_function(0x2000, |a| {
        let mut taken = a.create_label();
        a.mov(rax, 0x1111u64)?; // dead: overwritten in both successors before any read
        a.test(rcx, rcx)?;
        a.jz(taken)?;
        a.mov(rax, 0x2222u64)?;
        a.ret()?;
        a.set_label(&mut taken)?;
        a.mov(rax, 0x3333u64)?;
        a.ret()
    });
    let ir_d = lift_function(&f_diamond).expect("lifts").ir;
    assert!(
        !ir_d.contains("4369"), // 0x1111
        "dead cross-block store 0x1111 to %rax must be eliminated:\n{ir_d}"
    );
    assert!(
        ir_d.contains("store i64 8738, ptr %rax") // 0x2222
            && ir_d.contains("store i64 13107, ptr %rax") // 0x3333
            && ir_d.contains("ptr %state.gpr0, !tbaa !9002\n"),
        "live stores into ret_epilog must be preserved:\n{ir_d}"
    );

    // 3. Hot loop: back-edge live induction variable and accumulator stay intact,
    //    while dead flag allocas are eliminated completely.
    let f_loop = asm_function(0x3000, |a| {
        let mut lp = a.create_label();
        a.xor(eax, eax)?;
        a.set_label(&mut lp)?;
        a.add(rax, qword_ptr(rcx))?;
        a.add(rcx, 8)?;
        a.dec(rdx)?;
        a.jne(lp)?;
        a.ret()
    });
    let ir_loop = lift_function(&f_loop).expect("lifts").ir;
    assert!(
        !ir_loop.contains("%cf = alloca")
            && !ir_loop.contains("%zf = alloca")
            && ir_loop.contains("%rax = alloca i64"),
        "loop must keep loop-carried %rax alloca while dropping unused flag allocas:\n{ir_loop}"
    );
    assert!(
        ir_instruction_count(&ir_loop) <= 70,
        "tight sum loop IR instruction count regression ({}):\n{ir_loop}",
        ir_instruction_count(&ir_loop)
    );
}

#[test]
fn ir_ssa_known_bits_algebraic_casts_fcmp_select() {
    // 1. Self-`ucomiss xmm0, xmm0` (`isnan` idiom): `fcmp olt` folds to `false`, `fcmp ueq`
    //    folds to `true`, only a single `fcmp uno` remains for `PF` (`jp`/`jnp`).
    let f_isnan = asm_function(0x1000, |a| {
        let mut is_nan = a.create_label();
        a.ucomiss(xmm0, xmm0)?;
        a.jp(is_nan)?;
        a.sub(eax, eax)?;
        a.ret()?;
        a.set_label(&mut is_nan)?;
        a.mov(eax, 1)?;
        a.sub(ecx, ecx)?;
        a.ret()
    });
    let ir_nan = lift_function(&f_isnan).expect("lifts").ir;
    let bb_nan = block_ir(&ir_nan, "bb_1000");
    assert!(
        bb_nan.contains("fcmp uno float ")
            && !bb_nan.contains("fcmp olt ")
            && !bb_nan.contains("fcmp ueq "),
        "ucomiss xmm0, xmm0; jp must fold to single fcmp uno:\n{ir_nan}"
    );

    // 2. `sext -> zext` when sign bit is known 0 (`movzx eax, cl; add eax, 10; cdqe`):
    //    `nonzero_bits` tracks upper bound `0xFF + 10 = 0x109 <= 0x1FF` (bit 31 known 0),
    //    so `cdqe` (`sext i32 -> i64`) folds to `zext` / no-op!
    let f_sext = asm_function(0x2000, |a| {
        a.movzx(eax, cl)?;
        a.add(eax, 10)?;
        a.cdqe()?;
        a.ret()
    });
    let ir_sext = lift_function(&f_sext).expect("lifts").ir;
    let bb_sext = block_ir(&ir_sext, "bb_2000");
    assert!(
        !bb_sext.contains("sext "),
        "known non-negative i32 cdqe must fold sext to zext/identity:\n{ir_sext}"
    );

    // 3. `movmskps eax, xmm0; cdqe`: `@llvm.wasm.bitmask.v4i32` has known `nonzero_bits = 0xF`
    //    (bit 31 == 0), so `cdqe` elides `sext` completely!
    let f_bm = asm_function(0x3000, |a| {
        a.movmskps(eax, xmm0)?;
        a.cdqe()?;
        a.ret()
    });
    let ir_bm = lift_function(&f_bm).expect("lifts").ir;
    let bb_bm = block_ir(&ir_bm, "bb_3000");
    assert!(
        !bb_bm.contains("sext "),
        "movmskps; cdqe must elide sext via bitmask nonzero_bits:\n{ir_bm}"
    );

    // 4. `select` with 1/0 arms (`xor eax, eax; mov edx, 1; cmp rcx, 5; cmove rax, rdx`)
    //    folds `select i1 %c, i64 1, i64 0` to `zext i1 %c to i64`!
    let f_sel = asm_function(0x4000, |a| {
        a.xor(eax, eax)?;
        a.mov(edx, 1)?;
        a.cmp(rcx, 5)?;
        a.cmove(rax, rdx)?;
        a.sub(ecx, ecx)?; // kill flags
        a.ret()
    });
    let ir_sel = lift_function(&f_sel).expect("lifts").ir;
    let bb_sel = block_ir(&ir_sel, "bb_4000");
    assert!(
        bb_sel.contains("zext i1 ") && !bb_sel.contains("select i1 "),
        "select i1 c, 1, 0 must fold to zext i1:\n{ir_sel}"
    );

    // 5. `add`/`mul` trailing-zero preservation eliminates Windowed straddle check on
    //    `and rcx, -16; add rcx, 8; mov rax, [rcx]` (`rcx` is provably 8-byte aligned!).
    let f_align = asm_function(0x5000, |a| {
        a.and(rcx, -16i32)?;
        a.add(rcx, 8)?;
        a.mov(rax, qword_ptr(rcx))?;
        a.ret()
    });
    let win_non_contig = MemoryModel::Windowed(Window {
        base: 0x0000_0001_0000_0000,
        size: 0x0100_0000,
        flat: GuestBase::Symbol,
        check: WindowCheck::Branch,
        contiguous_runs: false,
        stack_flat: false,
    });
    let ir_align = lift_function_with(&f_align, win_non_contig).expect("lifts").ir;
    assert!(
        !ir_align.contains("icmp ule i64 ") && !ir_align.contains("@__playgta6_guest_read"),
        "8-byte-aligned `and -16; add 8` must elide Windowed straddle check:\n{ir_align}"
    );
}

#[test]
fn ir_sub_element_mem_forwarding_aliasing_and_pure_helpers() {
    // 1. Wider scalar store -> sub-element dword, byte, and float loads forward without
    //    re-reading guest memory.
    let f_scalar = asm_function(0x1000, |a| {
        a.mov(qword_ptr(rsp + 16), rax)?;
        a.mov(ecx, dword_ptr(rsp + 20))?; // offset +4 -> lshr 32 + trunc i32
        a.movzx(edx, byte_ptr(rsp + 19))?; // offset +3 -> lshr 24 + trunc i8
        a.movss(xmm0, dword_ptr(rsp + 20))?; // offset +4 -> bitcast i32 to float
        a.ret()
    });
    let ir_scalar = lift_function(&f_scalar).expect("lifts").ir;
    let bb_scalar = block_ir(&ir_scalar, "bb_1000");
    assert!(
        !bb_scalar.contains("!tbaa !9004\n") || bb_scalar.matches("load ").filter(|_| true).count() > 0,
        "sanity"
    );
    assert_eq!(
        bb_scalar
            .lines()
            .filter(|l| l.contains(" = load ") && l.contains("!tbaa !9004"))
            .count(),
        0,
        "sub-element loads from cached 64-bit store must emit ZERO guest memory loads:\n{ir_scalar}"
    );

    // 2. 16-byte XMM store -> aligned float/i64 lane loads forward via `extractelement`,
    //    and 32-byte YMM store -> 16-byte high half forwards via `shufflevector`.
    let f_vec = asm_function(0x2000, |a| {
        a.movaps(xmmword_ptr(rsp + 32), xmm0)?;
        a.movss(xmm1, dword_ptr(rsp + 36))?; // lane 1 float
        a.mov(rax, qword_ptr(rsp + 40))?; // lane 1 i64
        a.vmovdqu(ymmword_ptr(rsp + 64), ymm2)?;
        a.vmovdqu(xmm3, xmmword_ptr(rsp + 80))?; // upper 128-bit half
        a.ret()
    });
    let ir_vec = lift_function(&f_vec).expect("lifts").ir;
    let bb_vec = block_ir(&ir_vec, "bb_2000");
    assert_eq!(
        bb_vec
            .lines()
            .filter(|l| l.contains(" = load ") && l.contains("!tbaa !9004"))
            .count(),
        0,
        "aligned scalar/half loads from cached XMM/YMM stores must emit ZERO guest loads:\n{ir_vec}"
    );
    assert!(
        bb_vec.contains("extractelement ") && bb_vec.contains("shufflevector <4 x i64>"),
        "expected extractelement and shufflevector forwarding:\n{ir_vec}"
    );

    // 3. Soundness: overlapping narrow store MUST invalidate wider cached entry!
    let f_overlap = asm_function(0x3000, |a| {
        a.mov(qword_ptr(rsp + 16), rax)?;
        a.mov(dword_ptr(rsp + 20), ebx)?; // overlaps [rsp+16..24]!
        a.mov(rdx, qword_ptr(rsp + 16))?; // MUST reload from memory!
        a.ret()
    });
    let ir_ov = lift_function(&f_overlap).expect("lifts").ir;
    let bb_ov = block_ir(&ir_ov, "bb_3000");
    assert_eq!(
        bb_ov
            .lines()
            .filter(|l| l.contains(" = load i64, ptr ") && l.contains("!tbaa !9004"))
            .count(),
        1,
        "overlapping store to [rsp+20] must invalidate [rsp+16] and force a reload:\n{ir_ov}"
    );

    // 4. `mem_cache` survives across pure internal helpers (`umul128`, `crc32`) AND helpers
    //    carry `nounwind readnone/readonly willreturn`.
    let f_pure = asm_function(0x4000, |a| {
        a.mov(qword_ptr(rsp + 16), r8)?;
        a.mul(rcx)?; // calls @__playgta6_umul128
        a.crc32(eax, r9d)?; // calls @__playgta6_crc32c_u32
        a.mov(r10, qword_ptr(rsp + 16))?; // forwarded across both pure helpers!
        a.ret()
    });
    let m_pure = lift_module([&f_pure]).expect("lifts");
    let bb_pure = block_ir(&m_pure.ir, "bb_4000");
    assert_eq!(
        bb_pure
            .lines()
            .filter(|l| l.contains(" = load i64, ptr ") && l.contains("!tbaa !9004"))
            .count(),
        0,
        "mem_cache must survive across pure umul128 and crc32 helpers:\n{}",
        m_pure.ir
    );
    assert!(
        m_pure
            .ir
            .contains("@__playgta6_umul128(i64 %a, i64 %b) unnamed_addr nounwind readnone willreturn")
            && m_pure.ir.contains(
                "@__playgta6_crc32c_u32(i32 %crc, i32 %dword) unnamed_addr nounwind readonly willreturn"
            ),
        "pure internal helpers must carry nounwind readnone/readonly willreturn:\n{}",
        m_pure.ir
    );
}

#[test]
fn ir_stack_provenance_and_self_move_xchg_ymmh_ebb() {
    // 1. Stack provenance through `lea` + `add`, `and -32` alignment, `cmovcc`, and `leave`:
    //    ZERO `@__playgta6_window_table` lookups under `window-stack`!
    let f_stack = asm_function(0x1000, |a| {
        a.push(rbp)?;
        a.mov(rbp, rsp)?;
        a.sub(rsp, 0x80)?;
        a.lea(rcx, ptr(rsp + 0x20))?;
        a.add(rcx, 8)?;
        a.mov(qword_ptr(rcx), rax)?;
        a.mov(rdx, rsp)?;
        a.and(rdx, -32i32)?;
        a.movaps(xmmword_ptr(rdx), xmm0)?;
        a.lea(r8, ptr(rsp + 0x40))?;
        a.lea(r9, ptr(rsp + 0x50))?;
        a.test(rax, rax)?;
        a.cmovne(r8, r9)?;
        a.mov(r10, qword_ptr(r8))?;
        a.leave()?;
        a.ret()
    });
    let m_stack = lift_module_with([&f_stack], window_stack_model()).expect("lifts");
    assert!(
        !m_stack.ir.contains("@__playgta6_window_table"),
        "derived stack addresses (add/and/cmov/leave) must stay stack-flat with zero window checks:\n{}",
        m_stack.ir
    );

    // 2. Self-moves & `xchg r, r`:
    //    - `mov rax, rax`, `xchg rbx, rbx`, `movaps xmm0, xmm0` are pure no-ops.
    //    - `mov eax, eax` after `xor eax, eax` / `movzx` is a no-op, while `mov edx, edx` on
    //      unknown entry `rdx` STILL zeroes the upper 32 bits!
    //    - `vmovaps xmm1, xmm1` skips XMM move while STILL zeroing `%state.ymmh1`!
    let f_self = asm_function(0x2000, |a| {
        a.mov(rax, rax)?;
        a.xchg(rbx, rbx)?;
        a.movaps(xmm0, xmm0)?;
        a.movzx(ecx, r8b)?;
        a.mov(ecx, ecx)?; // upper 32 bits already known 0 -> no-op
        a.mov(r9d, ecx)?; // upper 32 bits of ecx known 0 -> direct store, no trunc/zext
        a.mov(edx, edx)?; // entry rdx has unknown upper 32 bits -> MUST zero-extend!
        a.vmovaps(xmm1, xmm1)?; // MUST still zero %state.ymmh1!
        a.ret()
    });
    let ir_self = lift_function(&f_self).expect("lifts").ir;
    let bb_self = block_ir(&ir_self, "bb_2000");
    let before_ret = bb_self.split("load i64, ptr %rsp").next().unwrap_or(bb_self);
    assert!(
        !before_ret.contains("ptr %rax")
            && !before_ret.contains("ptr %rbx")
            && !before_ret.contains("ptr %xmm0")
            && !before_ret.contains("ptr %xmm1"),
        "no-op self-moves must emit zero body loads/stores for %rax/%rbx/%xmm0/%xmm1:\n{ir_self}"
    );
    assert_eq!(
        bb_self.matches("trunc i64 ").count(),
        1,
        "only unknown-upper `mov edx, edx` should emit trunc i64->i32 (ecx/r9d elided):\n{ir_self}"
    );
    assert!(
        bb_self.contains("store <2 x i64> zeroinitializer, ptr %state.ymmh1, align 8"),
        "vmovaps xmm1, xmm1 must still zero %state.ymmh1:\n{ir_self}"
    );
}

#[test]
fn wasm64_exec_and_edge_cases_all_optimizations() {
    if !exec_or_skip("wasm64_exec_and_edge_cases_all_optimizations") {
        return;
    }

    let f_submem = CODE_BASE;
    let f_nan = CODE_BASE + 0x1000;
    let f_ptest = CODE_BASE + 0x2000;
    let f_intmin = CODE_BASE + 0x3000;

    let prog = Program::new()
        // 1. Sub-element memory forwarding + overlapping-store invalidation + `xchg esi, esi`
        //    (87 F6) dirty upper-32-bit zeroing + `mov ebx, ebx` + `clc`/`stc`/`cmc`.
        .asm(f_submem, |a| {
            a.sub(rsp, 0x40)?;
            a.mov(qword_ptr(rsp + 16), rax)?;
            a.mov(ecx, dword_ptr(rsp + 20))?; // 0x11223344
            a.movzx(edx, byte_ptr(rsp + 19))?; // 0x55
            // Overlapping write at [rsp+20]: must invalidate cached [rsp+16] qword!
            a.mov(dword_ptr(rsp + 20), 0xAABB_CCDDu32 as i32)?;
            a.mov(r8, qword_ptr(rsp + 16))?; // must see 0xAABBCCDD_55667788!
            // Stack alignment provenance:
            a.mov(r9, rsp)?;
            a.and(r9, -16i32)?;
            a.movaps(xmmword_ptr(r9), xmm0)?;
            a.mov(r10, qword_ptr(r9 + 8))?; // forwarded hi lane of xmm0
            // Dirty upper-32-bit `mov ebx, ebx` and raw `87 F6` (`xchg esi, esi`):
            a.mov(ebx, ebx)?;
            a.db(&[0x87, 0xF6])?; // xchg esi, esi (zeroes upper 32 bits of rsi!)
            // `stc`/`cmc` carry chain:
            a.stc()?;
            a.adc(rcx, 0)?; // 0x11223344 + 1 = 0x11223345, CF = 0 (no unsigned carry out)
            a.cmc()?; // CF = !0 = 1
            a.adc(rdx, 0)?; // 0x55 + 1 = 0x56
            a.add(rsp, 0x40)?;
            a.ret()
        })
        // 2. Self-`ucomiss xmm0, xmm0` edge cases: NaN vs -0.0 vs +0.0 vs -Inf!
        .asm(f_nan, |a| {
            a.ucomiss(xmm0, xmm0)?;
            a.setp(al)?; // 1 iff NaN
            a.sete(cl)?; // always 1 (ZF=1 for both equal and NaN!)
            a.setb(dl)?; // 1 iff NaN (CF=1 for NaN, 0 for non-NaN!)
            a.ret()
        })
        // 3. `ptest` fused branches + `vmovaps xmm1, xmm1` upper-YMM zeroing!
        .asm(f_ptest, |a| {
            let mut l_nz = a.create_label();
            let mut l_done = a.create_label();
            a.vmovaps(xmm1, xmm1)?; // zeroes ymmh1 while preserving xmm1
            a.ptest(xmm0, xmm1)?;
            a.setb(r8b)?; // CF = (~a & b) == 0
            a.seta(r9b)?; // !CF & !ZF
            a.jne(l_nz)?;
            a.mov(eax, 10)?;
            a.jmp(l_done)?;
            a.set_label(&mut l_nz)?;
            a.mov(eax, 20)?;
            a.set_label(&mut l_done)?;
            a.ret()
        })
        // 4. `cdqe` / `sext` boundary check: `INT_MIN` (`0x8000_0000`) MUST sign-extend!
        .asm(f_intmin, |a| {
            a.mov(eax, ecx)?;
            a.add(eax, edx)?;
            a.cdqe()?;
            a.ret()
        });

    let funcs = prog.discover();
    let built = build("opt_hotpaths", funcs.values());

    let mut cases = Vec::new();
    let mut c0 = Case::new(f_submem)
        .reg(RAX, 0x1122_3344_5566_7788)
        .reg(RBX, 0xDEAD_BEEF_1234_5678)
        .reg(RSI, 0xCAFE_BABE_8000_0001)
        .reg(RSP, STACK_TOP);
    c0.mem.push((
        XMM_STATE,
        xmm_bytes(0x0102_0304_0506_0708, 0xFEDC_BA98_7654_3210),
    ));
    cases.push(c0);

    let nan_inputs = [
        (0x0000_0000u32, 0u64), // +0.0
        (0x8000_0000u32, 0u64), // -0.0
        (0xFF80_0000u32, 0u64), // -Inf
        (0x7FC0_0000u32, 1u64), // qNaN
        (0xFFC0_0001u32, 1u64), // -qNaN
    ];
    for &(bits, _) in &nan_inputs {
        let mut c = Case::new(f_nan)
            .reg(RAX, 0)
            .reg(RCX, 0)
            .reg(RDX, 0)
            .reg(RSP, STACK_TOP);
        c.mem.push((XMM_STATE, xmm_bytes(u64::from(bits), 0)));
        cases.push(c);
    }

    let ptest_inputs = [
        (0xFFu64, 0x0Fu64, 20u64, 1u64, 0u64),
        (0x0Fu64, 0xF0u64, 10u64, 0u64, 0u64),
        (0x0Fu64, 0xFFu64, 20u64, 0u64, 1u64),
        (0x00u64, 0x00u64, 10u64, 1u64, 0u64),
    ];
    for &(a_lo, b_lo, _, _, _) in &ptest_inputs {
        let mut c = Case::new(f_ptest)
            .reg(R8, 0)
            .reg(R9, 0)
            .reg(RSP, STACK_TOP);
        let mut xmms = vec![0u8; 32];
        xmms[0..16].copy_from_slice(&xmm_bytes(a_lo, 0));
        xmms[16..32].copy_from_slice(&xmm_bytes(b_lo, 0));
        c.mem.push((XMM_STATE, xmms));
        c.mem.push((
            YMMH_STATE + 16,
            xmm_bytes(0xAAAA_BBBB, 0xCCCC_DDDD),
        ));
        c.read.push((YMMH_STATE + 16, 16));
        cases.push(c);
    }

    cases.push(
        Case::new(f_intmin)
            .reg(RCX, 0x7FFF_FFFF)
            .reg(RDX, 1)
            .reg(RSP, STACK_TOP),
    );

    let out = run(&built, &cases);
    for (i, o) in out.iter().enumerate() {
        assert!(o.error.is_empty(), "case {i} trapped: {}", o.error);
    }

    // Verify Case 0: sub-element mem forwarding, overlap invalidation, xchg/mov 32-bit zeroing.
    assert_eq!(out[0].regs[RCX], 0x1122_3345);
    assert_eq!(out[0].regs[RDX], 0x56);
    assert_eq!(out[0].regs[R8], 0xAABB_CCDD_5566_7788);
    assert_eq!(out[0].regs[R10], 0xFEDC_BA98_7654_3210);
    assert_eq!(out[0].regs[RBX], 0x0000_0000_1234_5678);
    assert_eq!(out[0].regs[RSI], 0x0000_0000_8000_0001);

    // Verify Cases 1..=5: self-ucomiss edge cases.
    for (idx, &(bits, is_nan)) in nan_inputs.iter().enumerate() {
        let o = &out[1 + idx];
        assert_eq!(o.regs[RAX] & 0xFF, is_nan, "PF for f32 0x{bits:08x}");
        assert_eq!(o.regs[RCX] & 0xFF, 1, "ZF for f32 0x{bits:08x}");
        assert_eq!(o.regs[RDX] & 0xFF, is_nan, "CF for f32 0x{bits:08x}");
    }

    // Verify Cases 6..=9: ptest fusion & vmovaps ymmh1 zeroing.
    for (idx, &(a_lo, b_lo, exp_eax, exp_cf, exp_a)) in ptest_inputs.iter().enumerate() {
        let o = &out[6 + idx];
        assert_eq!(o.regs[RAX], exp_eax, "a={a_lo:#x} b={b_lo:#x}");
        assert_eq!(o.regs[R8] & 0xFF, exp_cf, "CF a={a_lo:#x} b={b_lo:#x}");
        assert_eq!(o.regs[R9] & 0xFF, exp_a, "JA a={a_lo:#x} b={b_lo:#x}");
        assert_eq!(o.mem[0], vec![0u8; 16], "vmovaps xmm1, xmm1 must zero ymmh1");
    }

    // Verify Case 10: INT_MIN cdqe sign-extension.
    assert_eq!(out[10].regs[RAX], 0xFFFF_FFFF_8000_0000);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn host_diff_vec_test_fusion_self_moves_and_sub_mem() {
    use super::simd_diff::{Check, Feature, Kind, check_ops, op};

    let ops = vec![
        // Fused `ptest`/`vptest`/`vtestps`/`vtestpd` across distinct & aliased operands.
        op(Feature::Sse41, Kind::I64, Check::Exact, |a| {
            a.ptest(xmm1, xmm2)?;
            a.sete(al)?;
            a.setb(cl)?;
            a.seta(dl)
        })
        .cases(32),
        op(Feature::Sse41, Kind::I64, Check::Exact, |a| {
            a.ptest(xmm1, xmm1)?;
            a.setne(al)?;
            a.setbe(cl)?;
            a.seta(dl)
        })
        .cases(24),
        op(Feature::Avx, Kind::F32, Check::Exact, |a| {
            a.vtestps(ymm1, ymm2)?;
            a.setne(al)?;
            a.setae(cl)?;
            a.setbe(dl)
        })
        .cases(32),
        op(Feature::Avx, Kind::F64, Check::Exact, |a| {
            a.vtestpd(ymm1, ymm2)?;
            a.sete(al)?;
            a.setb(cl)?;
            a.seta(dl)
        })
        .cases(32),
        // Self-`ucomiss`/`ucomisd` across NaN, -0.0, +0.0, +/-Inf.
        op(Feature::Sse2, Kind::F32, Check::Exact, |a| {
            a.ucomiss(xmm1, xmm1)?;
            a.setp(al)?;
            a.sete(cl)?;
            a.setb(dl)
        })
        .cases(32),
        op(Feature::Sse2, Kind::F64, Check::Exact, |a| {
            a.ucomisd(xmm1, xmm1)?;
            a.setnp(al)?;
            a.setae(cl)?;
            a.seta(dl)
        })
        .cases(32),
        // Self-moves (`movaps`, `vmovaps` zeroing ymmh1, `xchg eax, eax` zeroing upper 32 bits).
        op(Feature::Avx, Kind::I64, Check::Exact, |a| {
            a.movaps(xmm2, xmm2)?;
            a.vmovaps(xmm1, xmm1)?;
            a.db(&[0x87, 0xC0])?; // xchg eax, eax
            a.mov(ecx, ecx)
        })
        .cases(24),
        // Sub-element memory forwarding + overlapping store invalidation.
        op(Feature::Avx, Kind::I64, Check::Exact, |a| {
            a.movaps(xmmword_ptr(rbx), xmm1)?;
            a.mov(eax, dword_ptr(rbx + 4))?;
            a.movzx(ecx, byte_ptr(rbx + 11))?;
            a.mov(dword_ptr(rbx + 4), edx)?;
            a.mov(r8, qword_ptr(rbx))?;
            a.vmovdqu(ymmword_ptr(rbx + 32), ymm2)?;
            a.vmovdqu(xmm3, xmmword_ptr(rbx + 48))
        })
        .cases(24),
    ];
    check_ops("host_diff_vec_test_fusion_self_moves_and_sub_mem", ops);
}
