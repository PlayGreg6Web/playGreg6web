//! End-to-end IR, Wasm64 `opt -O2 | llc` assembly, Wasm64 Node execution, and host-CPU x86-64
//! differential tests for Wasm64 scalar/flag-liveness/bit-ops/CFG optimizations:
//! 1. Extended-basic-block (EBB) cross-block `FlagSource` fusion & dead-flag elision
//! 2. Constant-operand `add r, imm` (all 14 non-parity CCs), `cmp`/`sub`/`inc`/`dec`/`neg`
//!    single-`icmp` `OF` & simplified `AF` (constant `false` when `(imm & 0xF) == 0`)
//! 3. `sbb r, r` (all 16 CCs), `blsmsk`, `bzhi`, `sar r, imm` (`OF = 0`), and `cmpxchg8b` fusion
//! 4. `rcl`/`rcr` flag-liveness modeling, carry-chain fusion (`shl; rcl; rcl; jc`), native count-1
//!    fast path, 64-bit count >= 2 single-shift, constant folding, and `pdep`/`pext` constant folds
//! 5. Whole-function dead entry-load elision (diamond GPR/flag overwrites + AVX2 `ymmh`), tail-call
//!    `live_in_state` sync-out pruning, `gs_base`/`cse` preservation across pure direct calls,
//!    constant-condition `jcc` & constant-target jump-table folding, and non-poisoning summaries for
//!    `rcl`/`rcr`/`xadd`/`cmpxchg`/`cmpxchg8b`/`lahf`/`sahf`/`enter`
//! 6. Strict preservation of `docs/LIFTER_STATE_CONTRACT.md` `%state` store-back invariants.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};
use std::{env, fs};

use iced_x86::code_asm::*;

use playgta6_recomp::cfg;
use playgta6_recomp::code_image::{CodeImage, CodeSection};
use playgta6_recomp::discover;
use playgta6_recomp::lift::compile::{
    LlvmTool, compile_to_wasm64_object, find_llvm_tool, find_on_path, rustc_tool_dir,
};
use playgta6_recomp::lift::{
    FlagSummaries, GUEST_BASE_SYMBOL, GuestBase, MemoryModel, STATE_FLAGS_OFFSET, STATE_GPR_OFFSET,
    STATE_GS_BASE_OFFSET, STATE_MXCSR_OFFSET, STATE_RESUME_RIP_OFFSET, STATE_SIZE,
    STATE_UNWIND_PENDING_OFFSET, STATE_XMM_OFFSET, STATE_YMM_HI_OFFSET, function_symbol,
    lift_function, lift_module, lift_module_with,
};

const RAX: usize = 0;
const RCX: usize = 1;
const RDX: usize = 2;
const RBX: usize = 3;
const RSP: usize = 4;
const RSI: usize = 6;
const RDI: usize = 7;
const R8: usize = 8;
const R9: usize = 9;
const R10: usize = 10;
const R11: usize = 11;

const STATE_ADDR: u64 = 0x10_0000;
const DATA_ADDR: u64 = 0x18_0000;
const STACK_TOP: u64 = 0x1F_0000;
const CODE_BASE: u64 = 0x30_0000;
const GUEST_BASE: u64 = 0x80_0000;
const MEMORY_BYTES: u64 = 16 << 20;

const RUNNER_JS_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/lift/tests/runner.js");

struct Program {
    sections: Vec<(u64, Vec<u8>)>,
    entries: Vec<u64>,
}

impl Program {
    fn new() -> Self {
        Self {
            sections: Vec::new(),
            entries: Vec::new(),
        }
    }

    fn asm(
        mut self,
        va: u64,
        build: impl FnOnce(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>,
    ) -> Self {
        let mut a = CodeAssembler::new(64).expect("assembler");
        build(&mut a).expect("assemble");
        let bytes = a.assemble(va).expect("encode");
        self.sections.push((va, bytes));
        self.entries.push(va);
        self
    }

    fn bytes(mut self, va: u64, bytes: &[u8]) -> Self {
        self.sections.push((va, bytes.to_vec()));
        self.entries.push(va);
        self
    }

    fn discover(&self) -> BTreeMap<u64, cfg::Function> {
        let sections = self
            .sections
            .iter()
            .map(|(va, data)| CodeSection::new(*va, data, true))
            .collect();
        let image = CodeImage::new(0, sections, self.entries.clone());
        discover::discover(&image).functions
    }

    fn function(&self, entry: u64) -> cfg::Function {
        self.discover()
            .remove(&entry)
            .unwrap_or_else(|| panic!("missing function {entry:#x}"))
    }
}

fn asm_fn(
    va: u64,
    build: impl FnOnce(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>,
) -> cfg::Function {
    Program::new().asm(va, build).function(va)
}

fn lift_ir(build: impl FnOnce(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>) -> String {
    let f = asm_fn(0x1000, build);
    let lifted = lift_function(&f).expect("lifts");
    assert!(lifted.unsupported.is_empty(), "{:?}", lifted.unsupported);
    lifted.ir
}

fn function_ir(ir: &str, va: u64) -> &str {
    ir.split("define ")
        .find(|f| f.contains(&format!("@{}(ptr noalias", function_symbol(va))))
        .unwrap_or_else(|| panic!("missing function {va:#x} in:\n{ir}"))
}

fn block_ir<'a>(ir: &'a str, label: &str) -> &'a str {
    let header = format!("{label}:\n");
    let start = ir
        .find(&header)
        .unwrap_or_else(|| panic!("missing block {label} in:\n{ir}"))
        + header.len();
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

// ================================================================================================
// 1. IR-shape & `%state` contract tests
// ================================================================================================

#[test]
fn ebb_cross_block_flag_fusion_and_state_contract_ir() {
    // 1. 3-way binary-search compare: `bb_1000: cmp eax, 5; je case_5`, fallthrough `bb_2: jl less_5`,
    //    all targets overwrite flags before returning. EBB fusion elides ALL flag materializations
    //    and `sub` in `bb_1000`, AND `bb_2` fuses `jl` directly to `icmp slt i32 ..., 5`!
    let ebb_dead = lift_ir(|a| {
        let mut eq = a.create_label();
        let mut lt = a.create_label();
        a.cmp(eax, 5)?;
        a.je(eq)?;
        a.jl(lt)?;
        a.mov(eax, 2)?;
        a.sub(ecx, ecx)?; // kills all 6 flags
        a.ret()?;
        a.set_label(&mut eq)?;
        a.mov(eax, 0)?;
        a.sub(ecx, ecx)?;
        a.ret()?;
        a.set_label(&mut lt)?;
        a.mov(eax, 1)?;
        a.sub(ecx, ecx)?;
        a.ret()
    });
    let bb0 = block_ir(&ebb_dead, "bb_1000");
    assert!(
        bb0.contains("icmp eq i32 ")
            && !bb0.contains("sub i32 ")
            && !bb0.contains("store i1 ")
            && !bb0.contains("load i1 "),
        "EBB bb_1000 must elide sub and all flag stores:\n{ebb_dead}"
    );
    let bb_jl = block_ir(&ebb_dead, "bb_1007");
    assert!(
        bb_jl.contains("icmp slt i32 ")
            && !bb_jl.contains("ptr %sf")
            && !bb_jl.contains("ptr %of")
            && !bb_jl.contains("load i1 "),
        "EBB fallthrough jl must fuse directly to icmp slt without touching %sf/%of:\n{ebb_dead}"
    );

    // 2. Soundness (LIFTER_STATE_CONTRACT): when any branch returns with live flags, `bb_1000`
    //    MUST still materialize and store all 6 flags back to `%state.flag0..5`!
    let ebb_live = lift_ir(|a| {
        let mut eq = a.create_label();
        let mut lt = a.create_label();
        a.cmp(eax, 5)?;
        a.je(eq)?;
        a.jl(lt)?;
        a.mov(eax, 2)?;
        a.ret()?; // flags from `cmp` stay live here!
        a.set_label(&mut eq)?;
        a.mov(eax, 0)?;
        a.sub(ecx, ecx)?;
        a.ret()?;
        a.set_label(&mut lt)?;
        a.mov(eax, 1)?;
        a.sub(ecx, ecx)?;
        a.ret()
    });
    for f in 0..6 {
        assert!(
            ebb_live.contains(&format!("ptr %state.flag{f}")),
            "live cmp flag{f} at ret must still sync back to %state:\n{ebb_live}"
        );
    }

    // 3. Soundness: unsupported CC (`jp`) in EBB fallthrough MUST keep `%pf` live in `bb_1000`,
    //    while STILL eliding dead `%cf`/`%of`/`%af`/`%zf`/`%sf`!
    let ebb_parity = lift_ir(|a| {
        let mut eq = a.create_label();
        let mut par = a.create_label();
        a.cmp(eax, 5)?;
        a.je(eq)?;
        a.jp(par)?;
        a.sub(ecx, ecx)?;
        a.ret()?;
        a.set_label(&mut eq)?;
        a.sub(ecx, ecx)?;
        a.ret()?;
        a.set_label(&mut par)?;
        a.sub(ecx, ecx)?;
        a.ret()
    });
    let bb0_p = block_ir(&ebb_parity, "bb_1000");
    assert!(
        bb0_p.contains("@llvm.ctpop.i8") && !bb0_p.contains(", ptr %pf"),
        "unsupported EBB jp must materialize PF in bb_1000 (and forward it to bb_1007 without dead %pf store):\n{ebb_parity}"
    );
    assert!(
        !bb0_p.contains(", ptr %of") && !bb0_p.contains(", ptr %sf") && !bb0_p.contains(", ptr %cf"),
        "dead OF/SF/CF in EBB with jp must stay elided:\n{ebb_parity}"
    );
}

#[test]
fn add_imm_compare_inc_dec_of_af_and_extended_fusion_ir() {
    // 1. `add eax, -1; jge loop` and `add ecx, -4; jbe switch` fuse directly to single `icmp`s
    //    with zero flag-alloca traffic or `xor`/`and` OF chains.
    let add_fused = lift_ir(|a| {
        let mut l1 = a.create_label();
        let mut l2 = a.create_label();
        a.add(eax, -1)?;
        a.jge(l1)?;
        a.add(ecx, -4)?;
        a.jbe(l2)?;
        a.sub(edx, edx)?;
        a.ret()?;
        a.set_label(&mut l1)?;
        a.sub(edx, edx)?;
        a.ret()?;
        a.set_label(&mut l2)?;
        a.sub(edx, edx)?;
        a.ret()
    });
    let add_bb0 = block_ir(&add_fused, "bb_1000");
    let add_bb1 = block_ir(&add_fused, "bb_1007");
    assert!(
        add_bb0.contains("icmp sge i32 ") && add_bb0.contains(", 1\n"),
        "add eax, -1; jge must fuse to icmp sge ..., 1:\n{add_fused}"
    );
    assert!(
        add_bb1.contains("icmp uge i32 ") && add_bb1.contains(", 4\n"),
        "add ecx, -4; jbe must fuse to icmp uge ..., 4:\n{add_fused}"
    );
    assert!(
        !add_bb0.contains("store i1 ")
            && !add_bb0.contains("load i1 ")
            && !add_bb1.contains("store i1 ")
            && !add_bb1.contains("load i1 "),
        "fused add imm branches must emit zero flag alloca traffic:\n{add_fused}"
    );

    // 2. `cmp rax, 42; seto`, `add rcx, 10; setno`, `inc r8; seto`, `dec r9; setno`, `neg r10; seto`:
    //    all fuse `o`/`no` to single `icmp` with ZERO `sub` for `cmp` and ZERO flag alloca loads!
    let ov_fused = lift_ir(|a| {
        a.cmp(rax, 42)?;
        a.seto(r11b)?;
        a.add(rcx, 10)?;
        a.setno(dl)?;
        a.inc(r8)?;
        a.seto(sil)?;
        a.dec(r9)?;
        a.setno(dil)?;
        a.neg(r10)?;
        a.seto(bl)?;
        a.sub(eax, eax)?; // kills all 6 flags
        a.ret()
    });
    let ov_bb = block_ir(&ov_fused, "bb_1000");
    assert!(
        !ov_bb.contains("load i1 ") && !ov_bb.contains("store i1 "),
        "fused o/no checks must emit zero flag alloca loads/stores (final sub eax, eax writes %state.flag0..5 directly):\n{ov_fused}"
    );
    for f in 0..6 {
        assert!(
            ov_bb.contains(&format!("ptr %state.flag{f},")),
            "final sub eax, eax must still write %state.flag{f}:\n{ov_fused}"
        );
    }
    assert!(
        !ov_bb.contains("sub i64 %t0, 42"),
        "cmp rax, 42 + seto must not compute sub:\n{ov_fused}"
    );

    // 3. Function epilogue `add rsp, 0x20; ret` (low nibble == 0): AF folds to constant `0`!
    //    And `OF` uses a single `icmp sgt` (no `xor`/`and` OF/AF chains)!
    let epilog_aligned = lift_ir(|a| {
        a.add(rsp, 0x20)?;
        a.ret()
    });
    assert!(
        epilog_aligned.contains("store i8 0, ptr %state.flag2"),
        "add rsp, 0x20; ret must store constant 0 for AF:\n{epilog_aligned}"
    );
    assert!(
        !epilog_aligned.contains("xor i64 "),
        "add rsp, 0x20; ret must compute OF/AF without xor chains:\n{epilog_aligned}"
    );

    // 4. `add rsp, 0x28; ret` (low nibble == 8): 2-op AF (`and 15; icmp uge 8`), 1-icmp OF!
    let epilog_28 = lift_ir(|a| {
        a.add(rsp, 0x28)?;
        a.ret()
    });
    assert!(
        epilog_28.contains("and i64 ")
            && epilog_28.contains(", 15\n")
            && epilog_28.contains("icmp uge i64 ")
            && !epilog_28.contains("xor i64 "),
        "add rsp, 0x28; ret must use 2-op AF and 1-icmp OF without xor chains:\n{epilog_28}"
    );

    // 5. `sbb r, r` (all 16 CCs), `blsmsk`, `bzhi`, `sar r, imm` (`OF = 0`), `cmpxchg8b`:
    //    all fuse with zero flag alloca stores/loads in `bb_1000`!
    let ext_fused = lift_ir(|a| {
        let mut l_gt = a.create_label();
        a.cmp(rcx, rdx)?;
        a.sbb(rax, rax)?;
        a.setl(r8b)?; // SF^OF = CF -> no flag load
        a.setle(r9b)?; // constant true
        a.blsmsk(r10, rcx)?;
        a.setg(r11b)?; // OF=0, ZF=0 -> r10 >=s 0
        a.bzhi(rdi, rcx, rdx)?;
        a.setle(sil)?; // OF=0 -> rdi <=s 0
        a.sar(rcx, 3)?;
        a.jg(l_gt)?; // OF=0 -> rcx >s 0
        a.sub(eax, eax)?;
        a.ret()?;
        a.set_label(&mut l_gt)?;
        a.sub(eax, eax)?;
        a.ret()
    });
    let ext_bb = block_ir(&ext_fused, "bb_1000");
    assert!(
        !ext_bb.contains("store i1 ") && !ext_bb.contains("load i1 "),
        "sbb r,r / blsmsk / bzhi / sar imm fusion must emit zero flag alloca traffic:\n{ext_fused}"
    );
}

#[test]
fn rcl_rcr_pdep_pext_and_non_poisoning_summaries_ir() {
    // 1. 128-bit shift chain: `shl rax, 1; rcl rdx, 1; rcl r8, 1; jc overflow`:
    //    ZERO `%cf` alloca store/load, ZERO `ctpop` parity, ZERO `OF` computation, native count-1!
    let rcl_chain = lift_ir(|a| {
        let mut ov = a.create_label();
        a.shl(rax, 1)?;
        a.rcl(rdx, 1)?;
        a.rcl(r8, 1)?;
        a.jb(ov)?;
        a.sub(ecx, ecx)?;
        a.ret()?;
        a.set_label(&mut ov)?;
        a.mov(eax, 1)?;
        a.sub(ecx, ecx)?;
        a.ret()
    });
    let rcl_bb = block_ir(&rcl_chain, "bb_1000");
    assert!(
        !rcl_bb.contains("store i1 ")
            && !rcl_bb.contains("load i1 ")
            && !rcl_bb.contains("ctpop")
            && !rcl_bb.contains("lshr i64 %"),
        "shl+rcl+rcl+jc chain must fuse carry cleanly with native count-1 fast path:\n{rcl_chain}"
    );

    // 2. 64-bit `rcl`/`rcr` with constant count >= 2 uses single `lshr`/`shl` by `65 - c`,
    //    and constant-input `rcl`/`rcr` folds completely!
    let rcl_const = lift_ir(|a| {
        a.stc()?;
        a.mov(eax, 0x1234_5678u32 as i32)?;
        a.rcl(eax, 5)?;
        a.rcl(rcx, 7)?;
        a.rcr(rdx, 9)?;
        a.sub(r8d, r8d)?;
        a.ret()
    });
    assert!(
        rcl_const.contains("lshr i64 ")
            && rcl_const.contains(", 58\n")
            && rcl_const.contains("shl i64 ")
            && rcl_const.contains(", 56\n"),
        "64-bit imm rcl 7 / rcr 9 must use single shift by 65-c (58 and 56):\n{rcl_const}"
    );

    // 3. `pdep`/`pext` constant-zero, `pdep(all_ones, mask)`, and constant-both Morton mask
    //    fold completely at lift time without emitting `@__playgta6_pdep` / `@__playgta6_pext`!
    let pdep_fold = lift_ir(|a| {
        a.xor(eax, eax)?;
        a.pdep(r8, rax, rcx)?; // src == 0 -> 0
        a.pext(r9, rax, rcx)?; // src == 0 -> 0
        a.mov(rdx, -1i64)?;
        a.pdep(r10, rdx, rcx)?; // pdep(all_ones, rcx) -> rcx
        a.mov(rsi, 0x5555_5555_5555_5555u64)?; // 32 runs (>4!)
        a.mov(rdi, 0x0123_4567_89AB_CDEFu64)?;
        a.pext(r11, rdi, rsi)?; // both constant -> folds!
        a.pdep(rax, r11, rsi)?; // both constant -> folds!
        a.add(rax, r8)?;
        a.add(rax, r9)?;
        a.add(rax, r10)?;
        a.ret()
    });
    assert!(
        !pdep_fold.contains("__playgta6_pdep") && !pdep_fold.contains("__playgta6_pext"),
        "constant-zero / all-ones / constant-both pdep/pext must fold without helper calls:\n{pdep_fold}"
    );

    // 4. `rcl`/`rcr`/`xadd`/`cmpxchg`/`cmpxchg8b`/`lahf`/`sahf`/`enter` do NOT poison
    //    interprocedural `FlagSummaries::touched` (caller keeps untouched `rbx` out of `%state`)!
    const CALLER: u64 = 0x1_4000_1000;
    const CALLEE: u64 = 0x1_4000_1100;
    let prog = Program::new()
        .asm(CALLER, |a| {
            a.mov(rbx, rdx)?;
            a.call(CALLEE)?;
            a.add(rax, rbx)?;
            a.ret()
        })
        .asm(CALLEE, |a| {
            a.enter(0, 0)?;
            a.rcl(rax, 1)?;
            a.rcr(rcx, cl)?;
            a.xadd(eax, ecx)?;
            a.cmpxchg(ecx, eax)?;
            a.lahf()?;
            a.sahf()?;
            a.leave()?;
            a.ret()
        });
    let funcs = prog.discover();
    let summaries = FlagSummaries::compute(funcs.values());
    let callee_touched = summaries.touched(CALLEE).expect("summary");
    assert_eq!(
        callee_touched & (1u64 << RBX),
        0,
        "rcl/rcr/xadd/cmpxchg/lahf/sahf/enter must not poison rbx in summary: {callee_touched:#x}"
    );
    let module = lift_module(funcs.values()).expect("lifts");
    let caller_ir = function_ir(&module.ir, CALLER);
    // `rbx` (%state.gpr3) only appears in `ret` sync_out (never around `call CALLEE`).
    assert_eq!(
        caller_ir.matches("ptr %state.gpr3").count(),
        1,
        "caller must not spill/reload untouched rbx around rcl/xadd/cmpxchg callee:\n{caller_ir}"
    );
}

#[test]
fn cfg_calls_tail_exits_and_dead_entry_loads_ir() {
    // 1. Whole-function dead entry-load elision:
    //    - Diamond `if/else` overwriting `eax` on BOTH arms elides `%state.gpr0` entry load!
    //    - AVX2 `vmovdqu ymm0, [rcx]` overwrites `ymmh0` and elides `%state.ymmh0` entry load!
    let diamond = lift_ir(|a| {
        let mut is_zero = a.create_label();
        a.vmovdqu(ymm0, ymmword_ptr(rcx))?;
        a.vpaddd(ymm0, ymm0, ymm0)?;
        a.test(rdx, rdx)?;
        a.jz(is_zero)?;
        a.mov(eax, 1)?;
        a.ret()?;
        a.set_label(&mut is_zero)?;
        a.xor(eax, eax)?;
        a.ret()
    });
    let entry = block_ir(&diamond, "entry");
    assert!(
        !entry.contains("load i64, ptr %state.gpr0"),
        "diamond-overwritten rax must elide entry load:\n{diamond}"
    );
    assert!(
        !entry.contains("load <2 x i64>, ptr %state.ymmh0"),
        "entry-overwritten ymmh0 must elide entry load:\n{diamond}"
    );
    // Exit store-backs MUST still be emitted!
    assert!(
        diamond.contains("ptr %state.gpr0") && diamond.contains("ptr %state.ymmh0"),
        "exit %state store-backs for rax and ymmh0 must remain intact:\n{diamond}"
    );

    // 2. Tail-call exit `ext_<target>` skips storing registers unconditionally overwritten by
    //    `target` (`!live_in_state(target)`), while keeping live-in registers!
    const TAIL_SRC: u64 = 0x1_4000_2000;
    const TAIL_OVERWRITES_RAX: u64 = 0x1_4000_2100;
    let tail_prog = Program::new()
        .asm(TAIL_SRC, |a| {
            a.mov(rax, 0x1234u64)?; // dead at TAIL_OVERWRITES_RAX!
            a.add(rcx, 1)?; // live at TAIL_OVERWRITES_RAX!
            a.jmp(TAIL_OVERWRITES_RAX)
        })
        .asm(TAIL_OVERWRITES_RAX, |a| {
            a.lea(rax, qword_ptr(rcx + 7))?;
            a.ret()
        });
    let tail_funcs = tail_prog.discover();
    let tail_mod = lift_module(tail_funcs.values()).expect("lifts");
    let tail_ir = function_ir(&tail_mod.ir, TAIL_SRC);
    let ext_blk = block_ir(tail_ir, &format!("ext_{TAIL_OVERWRITES_RAX:X}"));
    assert!(
        !ext_blk.contains("ptr %state.gpr0"),
        "tail exit must skip storing rax unconditionally overwritten by callee:\n{tail_ir}"
    );
    assert!(
        ext_blk.contains("ptr %state.gpr1"),
        "tail exit must still store live-in rcx:\n{tail_ir}"
    );

    // 3. `gs_base` (`%state.f4`) is preserved across a pure direct call (only 1 load of `%state.f4`)!
    const GS_CALLER: u64 = 0x1_4000_3000;
    const GS_CALLEE: u64 = 0x1_4000_3100;
    let gs_caller_bytes = [
        &[0x65, 0x48, 0x8B, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00][..], // mov rax, gs:[0x30]
        &[0xE8, 0xF2, 0x00, 0x00, 0x00][..],                         // call +0xF2 -> 0x140003100
        &[0x65, 0x48, 0x03, 0x04, 0x25, 0x60, 0x00, 0x00, 0x00][..], // add rax, gs:[0x60]
        &[0xC3][..],                                                 // ret
    ]
    .concat();
    let gs_prog = Program::new()
        .bytes(GS_CALLER, &gs_caller_bytes)
        .asm(GS_CALLEE, |a| {
            a.add(rcx, 1)?;
            a.ret()
        });
    let gs_funcs = gs_prog.discover();
    let gs_mod = lift_module(gs_funcs.values()).expect("lifts");
    let gs_ir = function_ir(&gs_mod.ir, GS_CALLER);
    assert_eq!(
        gs_ir.matches("load i64, ptr %state.f4").count(),
        1,
        "gs_base must be preserved across pure direct call (expected 1 load):\n{gs_ir}"
    );

    // 4. Constant-condition `jcc` (`xor eax, eax; jz taken`) emits unconditional `br label` (no `br i1`)!
    let const_jcc = lift_ir(|a| {
        let mut taken = a.create_label();
        a.xor(eax, eax)?;
        a.jz(taken)?;
        a.mov(eax, 99)?;
        a.ret()?;
        a.set_label(&mut taken)?;
        a.mov(eax, 7)?;
        a.ret()
    });
    let cj_bb = block_ir(&const_jcc, "bb_1000");
    assert!(
        !cj_bb.contains("br i1 ") && cj_bb.contains("br label %bb_"),
        "constant-condition jcc must fold to unconditional br label:\n{const_jcc}"
    );

    // 5. Constant-target resolved `indirect_jump` (`lea rax, [rip + dst]; jmp rax`) folds
    //    directly to `br label %bb_...` without `switch` or `__playgta6_indirect_call`!
    let mut const_ind_fn = asm_fn(0x2000, |a| {
        let mut dst = a.create_label();
        a.test(ecx, ecx)?;
        a.jz(dst)?;
        a.lea(rax, qword_ptr(dst))?;
        a.jmp(rax)?;
        a.set_label(&mut dst)?;
        a.mov(eax, 123)?;
        a.ret()
    });
    let dst_va = *const_ind_fn.blocks.keys().last().expect("dst block");
    let ind_va = *const_ind_fn
        .blocks
        .iter()
        .find(|(_, b)| b.terminator == cfg::Terminator::IndirectJump)
        .expect("indirect jump block")
        .0;
    const_ind_fn
        .blocks
        .get_mut(&ind_va)
        .expect("ind block")
        .successors
        .push(cfg::Edge::JumpTable(dst_va));
    let ind_ir = lift_function(&const_ind_fn).expect("lifts").ir;
    assert!(
        !ind_ir.contains("switch i64") && !ind_ir.contains("__playgta6_indirect_call"),
        "constant-target resolved indirect jump must fold to direct br label:\n{ind_ir}"
    );
}

// ================================================================================================
// 2. Real Wasm64 `opt -O2 | llc -mtriple=wasm64-unknown-unknown -O2` assembly assertions
// ================================================================================================

fn compile_to_wasm64_asm(ir: &str) -> Option<String> {
    let tool = find_llvm_tool()?;
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = env::temp_dir().join(format!(
        "pg6_perf_wasm_asm_{}_{}",
        std::process::id(),
        stamp
    ));
    fs::create_dir_all(&dir).ok()?;
    let ll = dir.join("m.ll");
    let opt_ll = dir.join("m.opt.ll");
    let asm_out = dir.join("m.s");
    fs::write(&ll, ir).ok()?;
    let ok = match tool {
        LlvmTool::Llc { llc, opt } => {
            let llc_in = if let Some(opt_bin) = opt {
                let s = Command::new(opt_bin)
                    .args(["-S", "-O2"])
                    .arg(&ll)
                    .arg("-o")
                    .arg(&opt_ll)
                    .status()
                    .ok()?;
                if !s.success() {
                    let _ = fs::remove_dir_all(&dir);
                    return None;
                }
                &opt_ll
            } else {
                &ll
            };
            Command::new(llc)
                .args([
                    "-mtriple=wasm64-unknown-unknown",
                    "-O2",
                    "-filetype=asm",
                ])
                .arg(llc_in)
                .arg("-o")
                .arg(&asm_out)
                .status()
                .ok()?
                .success()
        }
        LlvmTool::Clang(clang) => Command::new(clang)
            .args([
                "--target=wasm64-unknown-unknown",
                "-O2",
                "-S",
                "-x",
                "ir",
            ])
            .arg(&ll)
            .arg("-o")
            .arg(&asm_out)
            .status()
            .ok()?
            .success(),
    };
    let text = if ok { fs::read_to_string(&asm_out).ok() } else { None };
    let _ = fs::remove_dir_all(&dir);
    text
}

fn asm_fn_section<'a>(asm: &'a str, sym: &str) -> &'a str {
    let header = format!("{sym}:");
    let start = asm
        .find(&header)
        .unwrap_or_else(|| panic!("missing wasm64 symbol {sym} in:\n{asm}"));
    let rest = &asm[start..];
    let end = rest
        .find("\tend_function")
        .map_or(rest.len(), |i| i + "\tend_function".len());
    &rest[..end]
}

#[test]
fn wasm64_opt_llc_assembly_assertions() {
    const F_BITOPS: u64 = CODE_BASE;
    const F_RCL_CHAIN: u64 = CODE_BASE + 0x100;
    const F_ADD_LOOP: u64 = CODE_BASE + 0x200;
    const F_EBB_3WAY: u64 = CODE_BASE + 0x300;
    const F_EPILOG: u64 = CODE_BASE + 0x400;

    let prog = Program::new()
        .asm(F_BITOPS, |a| {
            a.rol(rax, 7)?;
            a.ror(ecx, 11)?;
            a.popcnt(r8, rax)?;
            a.tzcnt(r9, rdx)?;
            a.lzcnt(r10, rcx)?;
            a.add(rax, r8)?;
            a.add(rax, r9)?;
            a.add(rax, r10)?;
            a.sub(edx, edx)?;
            a.ret()
        })
        .asm(F_RCL_CHAIN, |a| {
            let mut ov = a.create_label();
            a.shl(rax, 1)?;
            a.rcl(rdx, 1)?;
            a.jb(ov)?;
            a.sub(ecx, ecx)?;
            a.ret()?;
            a.set_label(&mut ov)?;
            a.mov(eax, 1)?;
            a.sub(ecx, ecx)?;
            a.ret()
        })
        .asm(F_ADD_LOOP, |a| {
            let mut top = a.create_label();
            a.set_label(&mut top)?;
            a.add(ecx, 3)?;
            a.add(eax, -1)?;
            a.jge(top)?;
            a.sub(edx, edx)?;
            a.ret()
        })
        .asm(F_EBB_3WAY, |a| {
            let mut eq = a.create_label();
            let mut lt = a.create_label();
            a.cmp(eax, 5)?;
            a.je(eq)?;
            a.jl(lt)?;
            a.mov(eax, 2)?;
            a.sub(ecx, ecx)?;
            a.ret()?;
            a.set_label(&mut eq)?;
            a.mov(eax, 0)?;
            a.sub(ecx, ecx)?;
            a.ret()?;
            a.set_label(&mut lt)?;
            a.mov(eax, 1)?;
            a.sub(ecx, ecx)?;
            a.ret()
        })
        .asm(F_EPILOG, |a| {
            a.add(rsp, 0x20)?;
            a.ret()
        });

    let funcs = prog.discover();
    let lifted = lift_module(funcs.values()).expect("lifts");
    let Some(asm) = compile_to_wasm64_asm(&lifted.ir) else {
        eprintln!("skipping wasm64_opt_llc_assembly_assertions: no wasm64 LLVM tool found");
        return;
    };

    let s_bitops = asm_fn_section(&asm, &function_symbol(F_BITOPS));
    assert!(
        s_bitops.contains("i64.rotl")
            && (s_bitops.contains("i32.rotr") || s_bitops.contains("i32.rotl"))
            && s_bitops.contains("i64.popcnt")
            && s_bitops.contains("i64.ctz")
            && s_bitops.contains("i64.clz"),
        "bitops must lower to native Wasm64 rotl/rotr/popcnt/ctz/clz:\n{s_bitops}"
    );

    let s_rcl = asm_fn_section(&asm, &function_symbol(F_RCL_CHAIN));
    assert!(
        !s_rcl.contains("popcnt") && !s_rcl.contains("load8_u"),
        "fused shl+rcl+jc must have zero parity popcnt and zero flag byte loads:\n{s_rcl}"
    );

    let s_loop = asm_fn_section(&asm, &function_symbol(F_ADD_LOOP));
    assert!(
        !s_loop.contains("i32.xor") && !s_loop.contains("\tloop\t"),
        "fused add eax, -1; jge loop must eliminate OF xor chain and allow LLVM SCEV loop closure:\n{s_loop}"
    );

    let s_ebb = asm_fn_section(&asm, &function_symbol(F_EBB_3WAY));
    assert!(
        !s_ebb.contains("i32.sub") && !s_ebb.contains("i64.sub"),
        "EBB 3-way cmp+je+jl must emit zero sub in Wasm64:\n{s_ebb}"
    );

    let s_epilog = asm_fn_section(&asm, &function_symbol(F_EPILOG));
    let epilog_lines: Vec<&str> = s_epilog.lines().map(str::trim).collect();
    assert!(
        !s_epilog.contains("i64.xor")
            && s_epilog.contains("i64.gt_s")
            && s_epilog.contains("i64.gt_u")
            && epilog_lines
                .windows(2)
                .any(|w| w[0] == "i32.const\t0" && w[1] == "i32.store8\t138"),
        "add rsp, 0x20; ret must emit constant-0 AF, single i64.gt_s OF, single i64.gt_u CF, and zero i64.xor:\n{s_epilog}"
    );
}

// ================================================================================================
// 3. Wasm64 Node execution + x86-64 host-CPU differential verification
// ================================================================================================

struct Linker {
    program: PathBuf,
    flavor: bool,
}

struct ExecTools {
    llvm: LlvmTool,
    linker: Linker,
    node: PathBuf,
    node_flags: Vec<&'static str>,
}

fn exe_name(base: &str) -> String {
    if cfg!(windows) {
        format!("{base}.exe")
    } else {
        base.to_string()
    }
}

fn find_linker() -> Option<Linker> {
    if let Some(p) = find_on_path("wasm-ld") {
        return Some(Linker {
            program: p,
            flavor: false,
        });
    }
    if let Some(dir) = rustc_tool_dir() {
        let lld = dir.join(exe_name("rust-lld"));
        if lld.is_file() {
            return Some(Linker {
                program: lld,
                flavor: true,
            });
        }
    }
    None
}

fn exec_tools() -> Option<&'static ExecTools> {
    static TOOLS: OnceLock<Option<ExecTools>> = OnceLock::new();
    TOOLS
        .get_or_init(|| {
            let llvm = find_llvm_tool()?;
            let linker = find_linker()?;
            let node = find_on_path("node")?;
            let probe_js =
                "try { new WebAssembly.Memory({ initial: 1n, address: 'i64' }); process.exit(0); } catch { process.exit(1); }";
            let node_flags = if Command::new(&node)
                .args(["-e", probe_js])
                .status()
                .ok()
                .is_some_and(|s| s.success())
            {
                Vec::new()
            } else if Command::new(&node)
                .args(["--experimental-wasm-memory64", "-e", probe_js])
                .status()
                .ok()
                .is_some_and(|s| s.success())
            {
                vec!["--experimental-wasm-memory64"]
            } else {
                return None;
            };
            Some(ExecTools {
                llvm,
                linker,
                node,
                node_flags,
            })
        })
        .as_ref()
}

struct BuiltWasm {
    dir: PathBuf,
    wasm: PathBuf,
}

impl Drop for BuiltWasm {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

#[derive(Clone)]
struct Case {
    fn_va: u64,
    regs: [u64; 16],
    flags: [bool; 6],
    mem: Vec<(u64, Vec<u8>)>,
    read: Vec<(u64, usize)>,
}

impl Case {
    fn new(fn_va: u64) -> Self {
        let mut regs = [0u64; 16];
        regs[RSP] = STACK_TOP;
        Self {
            fn_va,
            regs,
            flags: [false; 6],
            mem: Vec::new(),
            read: Vec::new(),
        }
    }

    fn reg(mut self, idx: usize, val: u64) -> Self {
        self.regs[idx] = val;
        self
    }

    fn flags(mut self, flags: [bool; 6]) -> Self {
        self.flags = flags;
        self
    }
}

struct Outcome {
    regs: [u64; 16],
    flags: [bool; 6],
    mem: Vec<Vec<u8>>,
    error: String,
}

fn build_wasm<'a>(
    name: &str,
    funcs: impl IntoIterator<Item = &'a cfg::Function>,
) -> Option<BuiltWasm> {
    let tools = exec_tools()?;
    let funcs: Vec<&cfg::Function> = funcs.into_iter().collect();
    let lifted = lift_module_with(funcs.iter().copied(), MemoryModel::Base(GuestBase::Symbol))
        .expect("lifts");
    for f in &lifted.functions {
        assert!(
            f.unsupported.is_empty(),
            "{name}: {:#x} unsupported: {:?}",
            f.entry,
            f.unsupported
        );
    }
    let mut ir = lifted.ir;
    if !ir.contains(&format!("@{GUEST_BASE_SYMBOL} =")) {
        let _ = writeln!(ir, "@{GUEST_BASE_SYMBOL} = global i64 {GUEST_BASE}, align 8");
    } else {
        ir = ir.replace(
            &format!("@{GUEST_BASE_SYMBOL} = external global i64"),
            &format!("@{GUEST_BASE_SYMBOL} = global i64 {GUEST_BASE}, align 8"),
        );
    }
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = env::temp_dir().join(format!("pg6_perf_exec_{name}_{}_{}", std::process::id(), stamp));
    fs::create_dir_all(&dir).expect("mkdir");
    let ll = dir.join("m.ll");
    fs::write(&ll, &ir).expect("write m.ll");
    let obj = dir.join("m.o");
    let wasm = dir.join("m.wasm");
    compile_to_wasm64_object(&tools.llvm, &ll, &obj).expect("compile wasm64 object");

    let mut cmd = Command::new(&tools.linker.program);
    if tools.linker.flavor {
        cmd.args(["-flavor", "wasm"]);
    }
    cmd.args([
        "-mwasm64",
        "--no-entry",
        "--allow-undefined",
        "--export-memory",
        &format!("--initial-memory={MEMORY_BYTES}"),
        &format!("--max-memory={MEMORY_BYTES}"),
        &format!("--export={GUEST_BASE_SYMBOL}"),
    ]);
    for f in &funcs {
        cmd.arg(format!("--export={}", function_symbol(f.entry)));
    }
    cmd.arg(&obj).arg("-o").arg(&wasm);
    let out = cmd.output().expect("link wasm64");
    assert!(
        out.status.success(),
        "link failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    Some(BuiltWasm { dir, wasm })
}

fn run_wasm(built: &BuiltWasm, cases: &[Case]) -> Vec<Outcome> {
    let tools = exec_tools().expect("tools");
    let mut json = String::new();
    let _ = write!(
        json,
        "{{\"state\":\"{STATE_ADDR:#x}\",\"stateSize\":{STATE_SIZE},\"guestBase\":\"{GUEST_BASE:#x}\",\
         \"gprOffset\":{STATE_GPR_OFFSET},\"flagsOffset\":{STATE_FLAGS_OFFSET},\
         \"xmmOffset\":{STATE_XMM_OFFSET},\"mxcsrOffset\":{STATE_MXCSR_OFFSET},\
         \"resumeRipOffset\":{STATE_RESUME_RIP_OFFSET},\
         \"unwindPendingOffset\":{STATE_UNWIND_PENDING_OFFSET},\"cases\":["
    );
    for (ci, c) in cases.iter().enumerate() {
        if ci > 0 {
            json.push(',');
        }
        let _ = write!(json, "{{\"fn\":\"{}\",\"regs\":[", function_symbol(c.fn_va));
        let mut first = true;
        for (r, &v) in c.regs.iter().enumerate() {
            if v != 0 || r == RSP {
                if !first {
                    json.push(',');
                }
                first = false;
                let _ = write!(json, "[{r},\"{v:#x}\"]");
            }
        }
        json.push_str("],\"flags\":[");
        for (fi, &f) in c.flags.iter().enumerate() {
            if fi > 0 {
                json.push(',');
            }
            json.push(if f { '1' } else { '0' });
        }
        json.push_str("],\"mem\":[");
        for (mi, (addr, data)) in c.mem.iter().enumerate() {
            if mi > 0 {
                json.push(',');
            }
            let hex: String = data.iter().map(|b| format!("{b:02x}")).collect();
            let _ = write!(json, "[\"{addr:#x}\",\"{hex}\"]");
        }
        json.push_str("],\"read\":[");
        for (ri, (addr, len)) in c.read.iter().enumerate() {
            if ri > 0 {
                json.push(',');
            }
            let _ = write!(json, "[\"{addr:#x}\",{len}]");
        }
        json.push_str("],\"out\":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]}");
    }
    json.push_str("]}");
    let cases_path = built.dir.join("cases.json");
    fs::write(&cases_path, &json).expect("write cases.json");

    let out = Command::new(&tools.node)
        .args(&tools.node_flags)
        .arg(Path::new(RUNNER_JS_PATH))
        .arg(&built.wasm)
        .arg(&cases_path)
        .output()
        .expect("run node");
    assert!(
        out.status.success(),
        "node runner failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("utf8");
    let mut results = Vec::with_capacity(cases.len());
    for line in stdout.lines() {
        let parts: Vec<&str> = line.split('\t').collect();
        assert_eq!(parts.len(), 6, "malformed runner line: {line:?}");
        let mut regs = [0u64; 16];
        for (i, tok) in parts[1].split(',').enumerate() {
            let clean = tok.strip_prefix("0x").unwrap_or(tok);
            regs[i] = u64::from_str_radix(clean, 16).expect("hex reg");
        }
        let mut flags = [false; 6];
        for (i, byte) in parts[2].bytes().enumerate() {
            flags[i] = byte == b'1';
        }
        let mem = if parts[3].is_empty() {
            Vec::new()
        } else {
            parts[3]
                .split(',')
                .map(|hex| {
                    (0..hex.len())
                        .step_by(2)
                        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex byte"))
                        .collect()
                })
                .collect()
        };
        results.push(Outcome {
            regs,
            flags,
            mem,
            error: parts[5].to_string(),
        });
    }
    assert_eq!(results.len(), cases.len(), "case count mismatch");
    results
}

/// Emits a 16-bit mask of all 16 x86 CCs (`o, no, b, ae, e, ne, be, a, s, ns, p, np, l, ge, le, g`)
/// into `rax` without modifying flags between the `setcc` instructions (uses `shl` only after!).
fn pack_all_16_ccs_into_r10_r11(a: &mut CodeAssembler) -> Result<(), iced_x86::IcedError> {
    // Low 8 CCs into stack bytes [rsp-16..rsp-8], high 8 into [rsp-8..rsp]; none touch flags!
    a.seto(byte_ptr(rsp - 16))?;
    a.setno(byte_ptr(rsp - 15))?;
    a.setb(byte_ptr(rsp - 14))?;
    a.setae(byte_ptr(rsp - 13))?;
    a.sete(byte_ptr(rsp - 12))?;
    a.setne(byte_ptr(rsp - 11))?;
    a.setbe(byte_ptr(rsp - 10))?;
    a.seta(byte_ptr(rsp - 9))?;
    a.sets(byte_ptr(rsp - 8))?;
    a.setns(byte_ptr(rsp - 7))?;
    a.setp(byte_ptr(rsp - 6))?;
    a.setnp(byte_ptr(rsp - 5))?;
    a.setl(byte_ptr(rsp - 4))?;
    a.setge(byte_ptr(rsp - 3))?;
    a.setle(byte_ptr(rsp - 2))?;
    a.setg(byte_ptr(rsp - 1))?;
    a.mov(r10, qword_ptr(rsp - 16))?;
    a.mov(r11, qword_ptr(rsp - 8))?;
    Ok(())
}

/// Unpacks `[lo, hi]` (16 bytes of 0/1) into a 16-bit CC bitmask.
fn unpack_16_cc_mask(lo: u64, hi: u64) -> u16 {
    let mut mask = 0u16;
    for i in 0..8 {
        if ((lo >> (i * 8)) & 0xFF) != 0 {
            mask |= 1u16 << i;
        }
        if ((hi >> (i * 8)) & 0xFF) != 0 {
            mask |= 1u16 << (i + 8);
        }
    }
    mask
}

/// Computes the exact 16-bit CC mask from `[CF, PF, AF, ZF, SF, OF]`.
fn expected_cc_mask(f: [bool; 6]) -> u16 {
    let [cf, pf, _af, zf, sf, of] = f;
    let ccs = [
        of,
        !of,
        cf,
        !cf,
        zf,
        !zf,
        cf || zf,
        !cf && !zf,
        sf,
        !sf,
        pf,
        !pf,
        sf ^ of,
        !(sf ^ of),
        zf || (sf ^ of),
        !zf && !(sf ^ of),
    ];
    ccs.iter()
        .enumerate()
        .fold(0u16, |acc, (i, &b)| acc | (u16::from(b) << i))
}

#[cfg(target_arch = "x86_64")]
fn rflags_to_6(rflags: u64) -> [bool; 6] {
    [
        (rflags & (1 << 0)) != 0,  // CF
        (rflags & (1 << 2)) != 0,  // PF
        (rflags & (1 << 4)) != 0,  // AF
        (rflags & (1 << 6)) != 0,  // ZF
        (rflags & (1 << 7)) != 0,  // SF
        (rflags & (1 << 11)) != 0, // OF
    ]
}

#[test]
fn wasm64_execution_and_host_differential_verification() {
    if exec_tools().is_none() {
        eprintln!(
            "skipping wasm64_execution_and_host_differential_verification: missing wasm64 toolchain or node"
        );
        return;
    }

    // F1..F6: `add r32, imm` across all edge immediates (0, 1, -1, 0x20, 0x28, INT_MIN, INT_MAX)
    //         testing ALL 16 fused CCs AND exact live flags (incl. OF & AF) at `ret`!
    const F_ADD32_M1: u64 = CODE_BASE;
    const F_ADD32_M4: u64 = CODE_BASE + 0x100;
    const F_ADD32_MIN: u64 = CODE_BASE + 0x200;
    const F_ADD32_MAX: u64 = CODE_BASE + 0x300;
    const F_ADD64_20: u64 = CODE_BASE + 0x400;
    const F_ADD64_28: u64 = CODE_BASE + 0x500;
    const F_CMP64_IMM: u64 = CODE_BASE + 0x600;
    const F_INC_DEC_NEG: u64 = CODE_BASE + 0x700;
    const F_SBB_SELF: u64 = CODE_BASE + 0x800;
    const F_BLSMSK_BZHI_SAR: u64 = CODE_BASE + 0x900;
    const F_RCL_CHAIN: u64 = CODE_BASE + 0xA00;
    const F_RCL_VAR: u64 = CODE_BASE + 0xB00;
    const F_RCR_VAR: u64 = CODE_BASE + 0xC00;
    const F_RCL_IMM_MULTI: u64 = CODE_BASE + 0xD00;
    const F_PDEP_PEXT: u64 = CODE_BASE + 0xE00;
    const F_EBB_3WAY: u64 = CODE_BASE + 0xF00;
    const F_DIAMOND_YMM: u64 = CODE_BASE + 0x1000;
    const F_TAIL_SRC: u64 = CODE_BASE + 0x1100;
    const F_TAIL_DST: u64 = CODE_BASE + 0x1200;
    const F_GS_CALLER: u64 = CODE_BASE + 0x1300;
    const F_GS_CALLEE: u64 = CODE_BASE + 0x1400;

    let gs_caller_bytes = [
        &[0x65, 0x48, 0x8B, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00][..], // mov rax, gs:[0x0]
        &[0xE8, 0xF2, 0x00, 0x00, 0x00][..],                         // call +0xF2 -> F_GS_CALLEE
        &[0x65, 0x48, 0x03, 0x04, 0x25, 0x08, 0x00, 0x00, 0x00][..], // add rax, gs:[0x8]
        &[0xC3][..],                                                 // ret
    ]
    .concat();

    let prog = Program::new()
        .asm(F_ADD32_M1, |a| {
            a.mov(eax, ecx)?;
            a.add(eax, -1)?;
            pack_all_16_ccs_into_r10_r11(a)?;
            a.ret()
        })
        .asm(F_ADD32_M4, |a| {
            a.mov(eax, ecx)?;
            a.add(eax, -4)?;
            pack_all_16_ccs_into_r10_r11(a)?;
            a.ret()
        })
        .asm(F_ADD32_MIN, |a| {
            a.mov(eax, ecx)?;
            a.add(eax, i32::MIN)?;
            pack_all_16_ccs_into_r10_r11(a)?;
            a.ret()
        })
        .asm(F_ADD32_MAX, |a| {
            a.mov(eax, ecx)?;
            a.add(eax, i32::MAX)?;
            pack_all_16_ccs_into_r10_r11(a)?;
            a.ret()
        })
        .asm(F_ADD64_20, |a| {
            a.mov(rax, rcx)?;
            a.add(rax, 0x20)?;
            pack_all_16_ccs_into_r10_r11(a)?;
            a.ret()
        })
        .asm(F_ADD64_28, |a| {
            a.mov(rax, rcx)?;
            a.add(rax, 0x28)?;
            pack_all_16_ccs_into_r10_r11(a)?;
            a.ret()
        })
        .asm(F_CMP64_IMM, |a| {
            a.cmp(rcx, 42)?;
            pack_all_16_ccs_into_r10_r11(a)?;
            a.ret()
        })
        .asm(F_INC_DEC_NEG, |a| {
            // rcx -> inc (seto in r8b, AF in r9b via pushfq), rdx -> dec (seto in dil), rsi -> neg (seto in bl)
            a.inc(rcx)?;
            a.seto(r8b)?;
            a.pushfq()?;
            a.pop(r9)?;
            a.dec(rdx)?;
            a.seto(dil)?;
            a.neg(rsi)?;
            a.seto(bl)?;
            a.mov(rax, rcx)?;
            a.ret()
        })
        .asm(F_SBB_SELF, |a| {
            a.cmp(rcx, rdx)?;
            a.sbb(rax, rax)?;
            pack_all_16_ccs_into_r10_r11(a)?;
            a.ret()
        })
        .asm(F_BLSMSK_BZHI_SAR, |a| {
            // rcx -> blsmsk (all 16 CCs in r10/r11), rdx,r8 -> bzhi (setb al, setle ah), r9 -> sar 3 (setg bl, setle sil)
            a.blsmsk(rdi, rcx)?;
            pack_all_16_ccs_into_r10_r11(a)?;
            a.bzhi(rsi, rdx, r8)?;
            a.setb(al)?;
            a.setle(ah)?;
            a.sar(r9, 3)?;
            a.setg(bl)?;
            a.setle(r8b)?;
            a.ret()
        })
        .asm(F_RCL_CHAIN, |a| {
            // 128-bit shift left by 1 via `shl rax, 1; rcl rdx, 1; setb r8b` (with live CF/OF!)
            a.shl(rax, 1)?;
            a.rcl(rdx, 1)?;
            a.setb(r8b)?;
            a.ret()
        })
        .asm(F_RCL_VAR, |a| {
            a.rcl(rax, cl)?;
            a.ret()
        })
        .asm(F_RCR_VAR, |a| {
            a.rcr(rax, cl)?;
            a.ret()
        })
        .asm(F_RCL_IMM_MULTI, |a| {
            // Exercises count-1 (8/32/64), count-7 (64-bit), count-9 (8-bit mod 0), and constant-folded rcl!
            a.rcl(al, 1)?;
            a.setb(r8b)?;
            a.rcl(edx, 1)?;
            a.setb(r9b)?;
            a.rcl(rsi, 7)?;
            a.setb(r10b)?;
            a.rcr(rdi, 9)?;
            a.setb(r11b)?;
            a.stc()?;
            a.mov(ebx, 0x1234_5678u32 as i32)?;
            a.rcl(ebx, 5)?;
            a.ret()
        })
        .asm(F_PDEP_PEXT, |a| {
            a.xor(eax, eax)?;
            a.pdep(r8, rax, rcx)?;
            a.pext(r9, rax, rcx)?;
            a.mov(rdx, -1i64)?;
            a.pdep(r10, rdx, rcx)?;
            a.mov(rsi, 0x5555_5555_5555_5555u64)?;
            a.mov(rdi, 0x0123_4567_89AB_CDEFu64)?;
            a.pext(r11, rdi, rsi)?;
            a.pdep(rax, r11, rsi)?;
            a.ret()
        })
        .asm(F_EBB_3WAY, |a| {
            let mut eq = a.create_label();
            let mut lt = a.create_label();
            a.cmp(eax, 5)?;
            a.je(eq)?;
            a.jl(lt)?;
            a.mov(eax, 2)?;
            a.sub(ecx, ecx)?;
            a.ret()?;
            a.set_label(&mut eq)?;
            a.mov(eax, 0)?;
            a.sub(ecx, ecx)?;
            a.ret()?;
            a.set_label(&mut lt)?;
            a.mov(eax, 1)?;
            a.sub(ecx, ecx)?;
            a.ret()
        })
        .asm(F_DIAMOND_YMM, |a| {
            let mut z = a.create_label();
            a.vmovdqu(ymm0, ymmword_ptr(rcx))?;
            a.vpaddq(ymm0, ymm0, ymm0)?;
            a.test(rdx, rdx)?;
            a.jz(z)?;
            a.mov(eax, 11)?;
            a.ret()?;
            a.set_label(&mut z)?;
            a.xor(eax, eax)?;
            a.ret()
        })
        .asm(F_TAIL_SRC, |a| {
            a.mov(rax, 0xDEAD_BEEFu64)?;
            a.add(rcx, 3)?;
            a.jmp(F_TAIL_DST)
        })
        .asm(F_TAIL_DST, |a| {
            a.lea(rax, qword_ptr(rcx + 7))?;
            a.ret()
        })
        .bytes(F_GS_CALLER, &gs_caller_bytes)
        .asm(F_GS_CALLEE, |a| {
            a.add(rcx, 1)?;
            a.ret()
        });

    let funcs = prog.discover();
    let built = build_wasm("perf_flags_bitops_cfg", funcs.values()).expect("build wasm");

    let edge32: &[u32] = &[
        0,
        1,
        2,
        3,
        4,
        5,
        0xF,
        0x10,
        0x7FFF_FFFE,
        0x7FFF_FFFF,
        0x8000_0000,
        0x8000_0001,
        0xFFFF_FFFB,
        0xFFFF_FFFC,
        0xFFFF_FFFD,
        0xFFFF_FFFE,
        0xFFFF_FFFF,
    ];
    let edge64: &[u64] = &[
        0,
        1,
        7,
        8,
        15,
        16,
        41,
        42,
        43,
        i64::MAX as u64 - 0x28,
        i64::MAX as u64 - 0x20,
        i64::MAX as u64,
        i64::MIN as u64,
        i64::MIN as u64 + 41,
        i64::MIN as u64 + 42,
        u64::MAX,
    ];

    let mut cases = Vec::new();

    // 1. `add32` edge immediates (all 17 inputs * 4 funcs = 68 cases)
    let add32_start = cases.len();
    for &(va, _imm_val) in &[
        (F_ADD32_M1, -1i32),
        (F_ADD32_M4, -4i32),
        (F_ADD32_MIN, i32::MIN),
        (F_ADD32_MAX, i32::MAX),
    ] {
        for &x in edge32 {
            cases.push(Case::new(va).reg(RCX, u64::from(x)));
        }
    }

    // 2. `add64` 0x20 / 0x28 & `cmp64` 42 (16 * 3 = 48 cases)
    let add64_start = cases.len();
    for va in [F_ADD64_20, F_ADD64_28, F_CMP64_IMM] {
        for &x in edge64 {
            cases.push(Case::new(va).reg(RCX, x));
        }
    }

    // 3. `inc`/`dec`/`neg` OF + AF cases
    let inc_dec_start = cases.len();
    let inc_dec_inputs: &[(u64, u64, u64)] = &[
        (i64::MAX as u64, i64::MIN as u64, i64::MIN as u64),
        (0x0F, 0x10, 0x00),
        (0x0E, 0x01, 0x10),
        (u64::MAX, 0, 1),
    ];
    for &(c, d, s) in inc_dec_inputs {
        cases.push(Case::new(F_INC_DEC_NEG).reg(RCX, c).reg(RDX, d).reg(RSI, s));
    }

    // 4. `sbb r, r` (both CF=0 and CF=1)
    let sbb_start = cases.len();
    cases.push(Case::new(F_SBB_SELF).reg(RCX, 5).reg(RDX, 10)); // CF=1 -> rax=-1
    cases.push(Case::new(F_SBB_SELF).reg(RCX, 10).reg(RDX, 5)); // CF=0 -> rax=0
    cases.push(Case::new(F_SBB_SELF).reg(RCX, 7).reg(RDX, 7)); // CF=0 -> rax=0

    // 5. `blsmsk`, `bzhi`, `sar imm`
    let bmi_start = cases.len();
    let bmi_inputs: &[(u64, u64, u64, u64)] = &[
        (0, 0xDEAD_BEEF, 0, 0),
        (1, 0xDEAD_BEEF, 12, i64::MIN as u64),
        (1u64 << 63, 0xDEAD_BEEF, 64, 0x7FFF_FFFF_FFFF_FFFF),
        (0x10, 0x8000_0000_0000_0001, 63, 7),
        (0xFFFF_FFFF_FFFF_FFFF, 0xF000_0000_0000_0000, 255, 8),
    ];
    for &(c, d, r8v, r9v) in bmi_inputs {
        cases.push(
            Case::new(F_BLSMSK_BZHI_SAR)
                .reg(RCX, c)
                .reg(RDX, d)
                .reg(R8, r8v)
                .reg(R9, r9v),
        );
    }

    // 6. `shl rax, 1; rcl rdx, 1` chain (4 carry combinations)
    let rcl_chain_start = cases.len();
    for &(lo, hi) in &[
        (0u64, 0u64),
        (1u64 << 63, 0u64),
        (0u64, 1u64 << 63),
        (u64::MAX, 1u64 << 63),
    ] {
        cases.push(Case::new(F_RCL_CHAIN).reg(RAX, lo).reg(RDX, hi));
    }

    // 7. Dynamic `rcl`/`rcr` via `cl` across counts {0, 1, 2, 31, 63, 64} and CF={false, true}
    let rcl_var_start = cases.len();
    let rcl_vals: &[u64] = &[0x8000_0000_0000_0001, 0x0123_4567_89AB_CDEF];
    let rcl_counts: &[u64] = &[0, 1, 2, 31, 63, 64];
    for &va in &[F_RCL_VAR, F_RCR_VAR] {
        for &x in rcl_vals {
            for &cnt in rcl_counts {
                for cf in [false, true] {
                    cases.push(
                        Case::new(va)
                            .reg(RAX, x)
                            .reg(RCX, cnt)
                            .flags([cf, false, false, false, false, !cf]),
                    );
                }
            }
        }
    }

    // 8. `F_RCL_IMM_MULTI`, `F_PDEP_PEXT`, `F_EBB_3WAY` (lt/eq/gt), `F_DIAMOND_YMM`, `F_TAIL_SRC`, `F_GS_CALLER`
    let misc_start = cases.len();
    // 0: F_RCL_IMM_MULTI (incoming CF = true)
    cases.push(
        Case::new(F_RCL_IMM_MULTI)
            .reg(RAX, 0xAAAA_BBBB_CCCC_DD81)
            .reg(RDX, 0xFFFF_FFFF_8000_0002)
            .reg(RSI, 0xFE00_0000_0000_0001)
            .reg(RDI, 0x0000_0000_0000_01FF)
            .flags([true, false, false, false, false, false]),
    );
    // 1: F_PDEP_PEXT
    cases.push(Case::new(F_PDEP_PEXT).reg(RCX, 0xF0F0_0F0F_1234_5678));
    // 2..5: F_EBB_3WAY (INT_MIN, 4, 5, 6, INT_MAX)
    for &v in &[i32::MIN as u32, 4, 5, 6, i32::MAX as u32] {
        cases.push(Case::new(F_EBB_3WAY).reg(RAX, u64::from(v)));
    }
    // 7..9: F_DIAMOND_YMM (rdx = 0 and rdx = 1) reading 32 bytes from DATA_ADDR, checking state ymm0!
    let mut ymm_in = Vec::with_capacity(32);
    for lane in [10u64, 20, 30, 40] {
        ymm_in.extend_from_slice(&lane.to_le_bytes());
    }
    for rdx_v in [0u64, 1] {
        let mut c = Case::new(F_DIAMOND_YMM)
            .reg(RAX, 0xBAD0_BAD0_BAD0_BAD0)
            .reg(RCX, DATA_ADDR)
            .reg(RDX, rdx_v);
        c.mem.push((DATA_ADDR, ymm_in.clone()));
        c.mem.push((STATE_ADDR + STATE_YMM_HI_OFFSET, vec![0xAA; 16]));
        c.read.push((STATE_ADDR + STATE_XMM_OFFSET, 16));
        c.read.push((STATE_ADDR + STATE_YMM_HI_OFFSET, 16));
        cases.push(c);
    }
    // 9: F_TAIL_SRC
    cases.push(Case::new(F_TAIL_SRC).reg(RCX, 100));
    // 10: F_GS_CALLER (gs_base = DATA_ADDR, [DATA_ADDR+0]=1000, [DATA_ADDR+8]=234)
    {
        let mut c = Case::new(F_GS_CALLER).reg(RCX, 5);
        c.mem
            .push((STATE_ADDR + STATE_GS_BASE_OFFSET, DATA_ADDR.to_le_bytes().to_vec()));
        let mut gs_data = Vec::new();
        gs_data.extend_from_slice(&1000u64.to_le_bytes());
        gs_data.extend_from_slice(&234u64.to_le_bytes());
        c.mem.push((DATA_ADDR, gs_data));
        cases.push(c);
    }

    let outcomes = run_wasm(&built, &cases);
    for (i, o) in outcomes.iter().enumerate() {
        assert!(o.error.is_empty(), "case {i} trapped: {}", o.error);
        assert_eq!(o.regs[RSP], STACK_TOP, "case {i} rsp");
    }

    // --- Verify 1: `add32` edge immediates (all 16 fused CCs == live flags == host CPU!) ---
    let mut idx = add32_start;
    for imm_val in [-1i32, -4, i32::MIN, i32::MAX] {
        for &x in edge32 {
            let o = &outcomes[idx];
            idx += 1;
            let want_r = x.wrapping_add(imm_val as u32);
            assert_eq!(o.regs[RAX], u64::from(want_r), "add32({x:#x}, {imm_val})");
            let cc_mask = unpack_16_cc_mask(o.regs[R10], o.regs[R11]);
            assert_eq!(
                cc_mask,
                expected_cc_mask(o.flags),
                "add32({x:#x}, {imm_val}) fused 16 CCs vs live flags {:?}",
                o.flags
            );
            #[cfg(target_arch = "x86_64")]
            {
                let mut host_r = x;
                let host_rf: u64;
                unsafe {
                    std::arch::asm!(
                        "add {r:e}, {b:e}",
                        "pushfq",
                        "pop {f}",
                        r = inout(reg) host_r,
                        b = in(reg) imm_val as u32,
                        f = out(reg) host_rf,
                    );
                }
                assert_eq!(u64::from(host_r), o.regs[RAX], "host diff add32 result");
                let hf = rflags_to_6(host_rf);
                assert_eq!(
                    o.flags, hf,
                    "host diff add32({x:#x}, {imm_val}) flags: wasm={:?} host={:?}",
                    o.flags, hf
                );
                assert_eq!(
                    cc_mask,
                    expected_cc_mask(hf),
                    "host diff add32({x:#x}, {imm_val}) 16 CCs"
                );
            }
        }
    }

    // --- Verify 2: `add64` 0x20 / 0x28 & `cmp64` 42 ---
    idx = add64_start;
    for kind in 0..3 {
        for &x in edge64 {
            let o = &outcomes[idx];
            idx += 1;
            let cc_mask = unpack_16_cc_mask(o.regs[R10], o.regs[R11]);
            assert_eq!(
                cc_mask,
                expected_cc_mask(o.flags),
                "op64 kind={kind} x={x:#x} fused CCs vs live flags"
            );
            #[cfg(target_arch = "x86_64")]
            {
                let host_rf: u64;
                match kind {
                    0 => {
                        let mut r = x;
                        unsafe {
                            std::arch::asm!("add {r}, 0x20", "pushfq", "pop {f}", r = inout(reg) r, f = out(reg) host_rf);
                        }
                        assert_eq!(o.regs[RAX], r);
                    }
                    1 => {
                        let mut r = x;
                        unsafe {
                            std::arch::asm!("add {r}, 0x28", "pushfq", "pop {f}", r = inout(reg) r, f = out(reg) host_rf);
                        }
                        assert_eq!(o.regs[RAX], r);
                    }
                    _ => {
                        unsafe {
                            std::arch::asm!("cmp {r}, 42", "pushfq", "pop {f}", r = in(reg) x, f = out(reg) host_rf);
                        }
                    }
                }
                let hf = rflags_to_6(host_rf);
                assert_eq!(
                    o.flags, hf,
                    "host diff op64 kind={kind} x={x:#x}: wasm={:?} host={:?}",
                    o.flags, hf
                );
                assert_eq!(cc_mask, expected_cc_mask(hf));
            }
        }
    }

    // --- Verify 3: `inc`/`dec`/`neg` OF + AF ---
    for (k, &(c, d, s)) in inc_dec_inputs.iter().enumerate() {
        let o = &outcomes[inc_dec_start + k];
        assert_eq!(o.regs[R8] & 0xFF, u64::from(c == i64::MAX as u64), "inc OF");
        assert_eq!(
            (o.regs[R9] & (1 << 4)) != 0,
            (c & 0xF) == 0xF,
            "inc AF for {c:#x}"
        );
        assert_eq!(o.regs[RDI] & 0xFF, u64::from(d == i64::MIN as u64), "dec OF");
        assert_eq!(o.regs[RBX] & 0xFF, u64::from(s == i64::MIN as u64), "neg OF");
    }

    // --- Verify 4: `sbb r, r` (all 16 CCs!) ---
    for (k, &(c, d)) in [(5u64, 10u64), (10, 5), (7, 7)].iter().enumerate() {
        let o = &outcomes[sbb_start + k];
        let cf = c < d;
        assert_eq!(o.regs[RAX], if cf { u64::MAX } else { 0 });
        let expected_f = [cf, true, cf, !cf, cf, false];
        assert_eq!(o.flags, expected_f, "sbb r,r live flags ({c}, {d})");
        assert_eq!(
            unpack_16_cc_mask(o.regs[R10], o.regs[R11]),
            expected_cc_mask(expected_f),
            "sbb r,r 16 CCs ({c}, {d})"
        );
    }

    // --- Verify 5: `blsmsk`, `bzhi`, `sar 3` ---
    for (k, &(c, d, r8v, r9v)) in bmi_inputs.iter().enumerate() {
        let o = &outcomes[bmi_start + k];
        let blsmsk_r = c ^ c.wrapping_sub(1);
        assert_eq!(o.regs[RDI], blsmsk_r, "blsmsk({c:#x})");
        let blsmsk_f = [c == 0, false, false, false, (blsmsk_r as i64) < 0, false];
        // Mask out PF (bits 10, 11) since blsmsk leaves PF undefined.
        let non_parity = !(0b11u16 << 10);
        assert_eq!(
            unpack_16_cc_mask(o.regs[R10], o.regs[R11]) & non_parity,
            expected_cc_mask(blsmsk_f) & non_parity,
            "blsmsk({c:#x}) 14 non-parity CCs"
        );
        let n = (r8v & 0xFF) as u32;
        let bzhi_r = if n >= 64 {
            d
        } else if n == 0 {
            0
        } else {
            d & ((1u64 << n) - 1)
        };
        assert_eq!(o.regs[RSI], bzhi_r, "bzhi({d:#x}, {n})");
        assert_eq!(o.regs[RAX] & 0xFF, u64::from(n >= 64), "bzhi CF");
        assert_eq!(
            (o.regs[RAX] >> 8) & 0xFF,
            u64::from((bzhi_r as i64) <= 0),
            "bzhi le"
        );
        let sar_r = ((r9v as i64) >> 3) as u64;
        assert_eq!(o.regs[R9], sar_r, "sar({r9v:#x}, 3)");
        assert_eq!(o.regs[RBX] & 0xFF, u64::from((sar_r as i64) > 0), "sar jg");
        assert_eq!(o.regs[R8] & 0xFF, u64::from((sar_r as i64) <= 0), "sar jle");
    }

    // --- Verify 6: 128-bit `shl rax, 1; rcl rdx, 1` chain ---
    for (k, &(lo, hi)) in [
        (0u64, 0u64),
        (1u64 << 63, 0u64),
        (0u64, 1u64 << 63),
        (u64::MAX, 1u64 << 63),
    ]
    .iter()
    .enumerate()
    {
        let o = &outcomes[rcl_chain_start + k];
        let v128 = (u128::from(hi) << 64) | u128::from(lo);
        let shifted = v128 << 1;
        assert_eq!(o.regs[RAX], shifted as u64, "128-bit shl lo");
        assert_eq!(o.regs[RDX], (shifted >> 64) as u64, "128-bit rcl hi");
        let carry_out = (hi >> 63) != 0;
        assert_eq!(o.regs[R8] & 0xFF, u64::from(carry_out), "128-bit carry out");
        assert_eq!(o.flags[0], carry_out, "128-bit live CF");
    }

    // --- Verify 7: Dynamic `rcl`/`rcr` via `cl` against host x86-64 CPU! ---
    idx = rcl_var_start;
    for left in [true, false] {
        for &x in rcl_vals {
            for &cnt in rcl_counts {
                for cf in [false, true] {
                    let o = &outcomes[idx];
                    idx += 1;
                    #[cfg(target_arch = "x86_64")]
                    {
                        let mut host_r = x;
                        let host_rf: u64;
                        let init_of = !cf;
                        let init_rf: u64 = u64::from(cf) | (u64::from(init_of) << 11) | 0x202;
                        unsafe {
                            if left {
                                std::arch::asm!(
                                    "push {rf}",
                                    "popfq",
                                    "rcl {a}, cl",
                                    "pushfq",
                                    "pop {out_rf}",
                                    rf = in(reg) init_rf,
                                    a = inout(reg) host_r,
                                    in("cl") cnt as u8,
                                    out_rf = out(reg) host_rf,
                                );
                            } else {
                                std::arch::asm!(
                                    "push {rf}",
                                    "popfq",
                                    "rcr {a}, cl",
                                    "pushfq",
                                    "pop {out_rf}",
                                    rf = in(reg) init_rf,
                                    a = inout(reg) host_r,
                                    in("cl") cnt as u8,
                                    out_rf = out(reg) host_rf,
                                );
                            }
                        }
                        assert_eq!(
                            o.regs[RAX], host_r,
                            "host diff {}({x:#x}, cl={cnt}, cf={cf})",
                            if left { "rcl" } else { "rcr" }
                        );
                        let hf = rflags_to_6(host_rf);
                        assert_eq!(
                            o.flags[0], hf[0],
                            "host diff {} CF({x:#x}, cl={cnt}, cf={cf})",
                            if left { "rcl" } else { "rcr" }
                        );
                        // OF is architecturally defined for count == 0 (preserved) and count == 1.
                        if (cnt & 63) <= 1 {
                            assert_eq!(
                                o.flags[5], hf[5],
                                "host diff {} OF({x:#x}, cl={cnt}, cf={cf})",
                                if left { "rcl" } else { "rcr" }
                            );
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        let _ = (o, left, x, cnt, cf);
                    }
                }
            }
        }
    }

    // --- Verify 8: misc (`F_RCL_IMM_MULTI`, `F_PDEP_PEXT`, `F_EBB_3WAY`, `F_DIAMOND_YMM`, `F_TAIL_SRC`, `F_GS_CALLER`) ---
    // 0: F_RCL_IMM_MULTI
    {
        let o = &outcomes[misc_start];
        // al = 0x81, CF=1 -> rcl al, 1 = 0x03, CF=1 (upper bytes preserved!)
        assert_eq!(o.regs[RAX], 0xAAAA_BBBB_CCCC_DD03, "rcl al, 1");
        assert_eq!(o.regs[R8] & 0xFF, 1, "rcl al, 1 CF");
        // edx = 0x8000_0002, CF=1 -> rcl edx, 1 = 0x0000_0005 (zero-extended!), CF=1
        assert_eq!(o.regs[RDX], 0x0000_0005, "rcl edx, 1");
        assert_eq!(o.regs[R9] & 0xFF, 1, "rcl edx, 1 CF");
        // rsi = 0xFE00..0001, CF=1 -> rcl rsi, 7: v65 = (1<<64)|rsi; rot left 7
        let v65_l = (1u128 << 64) | 0xFE00_0000_0000_0001u128;
        let rot_l = ((v65_l << 7) | (v65_l >> 58)) & ((1u128 << 65) - 1);
        assert_eq!(o.regs[RSI], rot_l as u64, "rcl rsi, 7");
        assert_eq!(o.regs[R10] & 0xFF, ((rot_l >> 64) & 1) as u64, "rcl rsi, 7 CF");
        let cf_after_rsi = (rot_l >> 64) & 1;
        let v65_r = (cf_after_rsi << 64) | 0x01FFu128;
        let rot_r = ((v65_r >> 9) | (v65_r << 56)) & ((1u128 << 65) - 1);
        assert_eq!(o.regs[RDI], rot_r as u64, "rcr rdi, 9");
        assert_eq!(o.regs[R11] & 0xFF, ((rot_r >> 64) & 1) as u64, "rcr rdi, 9 CF");
        let v33 = (1u64 << 32) | 0x1234_5678u64;
        let rot33 = ((v33 << 5) | (v33 >> 28)) & ((1u64 << 33) - 1);
        assert_eq!(o.regs[RBX], rot33 & 0xFFFF_FFFF, "const-folded rcl ebx, 5");
    }
    // 1: F_PDEP_PEXT
    {
        let o = &outcomes[misc_start + 1];
        assert_eq!(o.regs[R8], 0, "pdep(0, mask)");
        assert_eq!(o.regs[R9], 0, "pext(0, mask)");
        assert_eq!(o.regs[R10], 0xF0F0_0F0F_1234_5678, "pdep(all_ones, mask)");
        // pdep(pext(x, m), m) == x & m!
        assert_eq!(
            o.regs[RAX],
            0x0123_4567_89AB_CDEFu64 & 0x5555_5555_5555_5555u64,
            "const Morton pdep(pext(x, m), m) == x & m"
        );
    }
    // 2..7: F_EBB_3WAY
    for (k, &want) in [1u64, 1, 0, 2, 2].iter().enumerate() {
        assert_eq!(outcomes[misc_start + 2 + k].regs[RAX], want, "EBB 3-way k={k}");
    }
    // 7..9: F_DIAMOND_YMM
    for (k, want_eax) in [0u64, 11].iter().enumerate() {
        let o = &outcomes[misc_start + 7 + k];
        assert_eq!(o.regs[RAX], *want_eax, "diamond eax k={k}");
        let mut want_lo = Vec::new();
        want_lo.extend_from_slice(&20u64.to_le_bytes());
        want_lo.extend_from_slice(&40u64.to_le_bytes());
        let mut want_hi = Vec::new();
        want_hi.extend_from_slice(&60u64.to_le_bytes());
        want_hi.extend_from_slice(&80u64.to_le_bytes());
        assert_eq!(o.mem[0], want_lo, "diamond xmm0 k={k}");
        assert_eq!(o.mem[1], want_hi, "diamond ymmh0 k={k}");
    }
    // 9: F_TAIL_SRC
    assert_eq!(outcomes[misc_start + 9].regs[RAX], 110, "tail call rax");
    assert_eq!(outcomes[misc_start + 9].regs[RCX], 103, "tail call rcx");
    // 10: F_GS_CALLER
    assert_eq!(
        outcomes[misc_start + 10].regs[RAX],
        1234,
        "gs_base preserved across pure direct call"
    );
    assert_eq!(outcomes[misc_start + 10].regs[RCX], 6, "gs callee rcx+1");
}
