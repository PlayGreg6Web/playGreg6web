//! End-to-end summary, IR-shape, Wasm64 Node execution, and host x86-64 differential tests for:
//! 1. Interprocedural `FlagSummaries::can_unwind` fixpoint analysis
//! 2. Non-poisoning `flag_liveness` modeling for supported `lock` atomics, `xchg [mem], reg`,
//!    and 64-bit string instructions (`movs`/`stos`/`lods`/`cmps`/`scas`), plus precise
//!    `own_written_state_and_flags` for `div`/`idiv`, `loop*`/`jrcxz`/`jecxz`, and cold traps
//! 3. `cmpxchg` `eq` reuse (avoiding redundant `icmp eq` / dead flags), `cmpxchg16b` 16-byte
//!    aligned `#GP` check elision, and `lock bts`/`btr`/`btc` `FlagSource` carry fusion.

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
    STATE_MXCSR_OFFSET, STATE_RESUME_RIP_OFFSET, STATE_SIZE, STATE_UNWIND_PENDING_OFFSET,
    STATE_XMM_OFFSET, function_symbol, lift_function, lift_module_with,
};

const ALL_STATE: u64 = (1u64 << 49) - 1;
const OTHER_STATE: u64 = 1u64 << 48;
const ALL_FLAGS: u8 = 0x3F;
const CF_BIT: u8 = 1 << 0;
const ZF_BIT: u8 = 1 << 3;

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
// 1. Interprocedural `FlagSummaries::can_unwind` tests
// ================================================================================================

#[test]
fn can_unwind_analysis_pure_transitive_indirect_external_and_helpers() {
    const PURE_LEAF: u64 = 0x1000;
    const PURE_MID: u64 = 0x1100;
    const PURE_TOP: u64 = 0x1200;
    const PURE_TAIL: u64 = 0x1300;
    const PURE_DIV_TRAP_ATOMIC: u64 = 0x1400;
    const INDIRECT_CALL: u64 = 0x1500;
    const CALLS_INDIRECT: u64 = 0x1600;
    const TAIL_TO_INDIRECT: u64 = 0x1700;
    const INDIRECT_JMP: u64 = 0x1800;
    const CALLS_INDIRECT_JMP: u64 = 0x1900;
    const EXTERNAL_CALL: u64 = 0x1A00;
    const CPUID_FN: u64 = 0x1B00;
    const CALLS_CPUID: u64 = 0x1C00;
    const RDTSC_FN: u64 = 0x1D00;
    const XGETBV_FN: u64 = 0x1E00;
    const UNANALYSED_TARGET: u64 = 0x9000;

    let mut prog = Program::new()
        .asm(PURE_LEAF, |a| {
            a.lea(rax, qword_ptr(rcx + rdx))?;
            a.ret()
        })
        .asm(PURE_MID, |a| {
            a.call(PURE_LEAF)?;
            a.add(rax, 1)?;
            a.ret()
        })
        .asm(PURE_TOP, |a| {
            a.call(PURE_MID)?;
            a.ret()
        })
        .asm(PURE_TAIL, |a| {
            a.add(rcx, 4)?;
            a.jmp(PURE_MID)
        })
        .asm(PURE_DIV_TRAP_ATOMIC, |a| {
            let mut ok = a.create_label();
            a.test(rcx, rcx)?;
            a.jnz(ok)?;
            a.int3()?;
            a.set_label(&mut ok)?;
            a.xor(edx, edx)?;
            a.div(rcx)?;
            a.lock().inc(qword_ptr(r8))?;
            a.rep().movsq()?;
            a.ret()
        })
        .asm(INDIRECT_CALL, |a| {
            a.call(rax)?;
            a.ret()
        })
        .asm(CALLS_INDIRECT, |a| {
            a.call(INDIRECT_CALL)?;
            a.ret()
        })
        .asm(TAIL_TO_INDIRECT, |a| a.jmp(INDIRECT_CALL))
        .asm(INDIRECT_JMP, |a| a.jmp(rax))
        .asm(CALLS_INDIRECT_JMP, |a| {
            a.call(INDIRECT_JMP)?;
            a.ret()
        })
        .asm(CPUID_FN, |a| {
            a.cpuid()?;
            a.ret()
        })
        .asm(CALLS_CPUID, |a| {
            a.call(CPUID_FN)?;
            a.ret()
        })
        .asm(RDTSC_FN, |a| {
            a.rdtsc()?;
            a.ret()
        })
        .asm(XGETBV_FN, |a| {
            a.xgetbv()?;
            a.ret()
        });

    // Direct call to UNANALYSED_TARGET (mapped so it is not a faulting call, then omitted from
    // the slice passed to `FlagSummaries::compute`).
    prog = prog
        .asm(EXTERNAL_CALL, |a| {
            a.call(UNANALYSED_TARGET)?;
            a.ret()
        })
        .asm(UNANALYSED_TARGET, |a| a.ret());

    let mut funcs = prog.discover();
    funcs.remove(&UNANALYSED_TARGET);
    let summaries = FlagSummaries::compute(funcs.values());

    for va in [PURE_LEAF, PURE_MID, PURE_TOP, PURE_TAIL, PURE_DIV_TRAP_ATOMIC] {
        assert_eq!(
            summaries.can_unwind(va),
            Some(false),
            "{va:#x} must be proven can_unwind == false"
        );
    }
    for va in [
        INDIRECT_CALL,
        CALLS_INDIRECT,
        TAIL_TO_INDIRECT,
        INDIRECT_JMP,
        CALLS_INDIRECT_JMP,
        EXTERNAL_CALL,
        CPUID_FN,
        CALLS_CPUID,
        RDTSC_FN,
        XGETBV_FN,
    ] {
        assert_eq!(
            summaries.can_unwind(va),
            Some(true),
            "{va:#x} must report can_unwind == true"
        );
    }
    assert_eq!(summaries.can_unwind(UNANALYSED_TARGET), None);
}

// ================================================================================================
// 2. Non-poisoning `flag_liveness` summaries & dead `ctpop.i8` elision
// ================================================================================================

#[test]
fn locked_atomics_xchg_and_string_ops_preserve_precise_summaries_and_elide_dead_flags() {
    const F_LOCK_INC_JZ: u64 = 0x2000;
    const F_LOCK_DEC_JZ: u64 = 0x2100;
    const F_LOCK_CMPXCHG_JNE: u64 = 0x2200;
    const F_LOCK_XADD: u64 = 0x2300;
    const F_LOCK_BTS_JC: u64 = 0x2400;
    const F_LOCK_ADC: u64 = 0x2500;
    const F_XCHG_MEM: u64 = 0x2600;
    const F_REP_MOVSQ: u64 = 0x2700;
    const F_REP_STOSQ: u64 = 0x2800;
    const F_REPE_CMPSB: u64 = 0x2900;
    const F_CMPXCHG16B: u64 = 0x2A00;
    const F_DIV: u64 = 0x2B00;
    const F_COLD_INT3: u64 = 0x2C00;
    const F_32BIT_MOVS: u64 = 0x2D00;

    let prog = Program::new()
        .asm(F_LOCK_INC_JZ, |a| {
            let mut z = a.create_label();
            a.lock().inc(dword_ptr(rcx))?;
            a.jz(z)?;
            a.mov(eax, 1)?;
            a.sub(edx, edx)?;
            a.ret()?;
            a.set_label(&mut z)?;
            a.xor(eax, eax)?;
            a.ret()
        })
        .asm(F_LOCK_DEC_JZ, |a| {
            let mut z = a.create_label();
            a.lock().dec(qword_ptr(rcx))?;
            a.jz(z)?;
            a.mov(eax, 1)?;
            a.sub(edx, edx)?;
            a.ret()?;
            a.set_label(&mut z)?;
            a.xor(eax, eax)?;
            a.ret()
        })
        .asm(F_LOCK_CMPXCHG_JNE, |a| {
            let mut retry = a.create_label();
            a.set_label(&mut retry)?;
            a.lock().cmpxchg(dword_ptr(rcx), edx)?;
            a.jne(retry)?;
            a.sub(r8d, r8d)?;
            a.ret()
        })
        .asm(F_LOCK_XADD, |a| {
            a.lock().xadd(qword_ptr(rcx), rax)?;
            a.sub(edx, edx)?;
            a.ret()
        })
        .asm(F_LOCK_BTS_JC, |a| {
            let mut set = a.create_label();
            a.lock().bts(qword_ptr(rcx), 3)?;
            a.jc(set)?;
            a.xor(eax, eax)?;
            a.ret()?;
            a.set_label(&mut set)?;
            a.mov(eax, 1)?;
            a.sub(edx, edx)?;
            a.ret()
        })
        .asm(F_LOCK_ADC, |a| {
            a.lock().adc(qword_ptr(rcx), rdx)?;
            a.ret()
        })
        .asm(F_XCHG_MEM, |a| {
            a.xchg(qword_ptr(rcx), rax)?;
            a.ret()
        })
        .asm(F_REP_MOVSQ, |a| {
            a.rep().movsq()?;
            a.ret()
        })
        .asm(F_REP_STOSQ, |a| {
            a.rep().stosq()?;
            a.ret()
        })
        .asm(F_REPE_CMPSB, |a| {
            let mut eq = a.create_label();
            a.repe().cmpsb()?;
            a.je(eq)?;
            a.mov(eax, 1)?;
            a.sub(edx, edx)?;
            a.ret()?;
            a.set_label(&mut eq)?;
            a.xor(eax, eax)?;
            a.ret()
        })
        .asm(F_CMPXCHG16B, |a| {
            a.lock().cmpxchg16b(xmmword_ptr(rcx))?;
            a.ret()
        })
        .asm(F_DIV, |a| {
            a.mov(rax, rsi)?;
            a.xor(edx, edx)?;
            a.div(rcx)?;
            a.ret()
        })
        .asm(F_COLD_INT3, |a| {
            let mut ok = a.create_label();
            a.test(rsi, rsi)?;
            a.jnz(ok)?;
            a.int3()?;
            a.set_label(&mut ok)?;
            a.mov(rax, rsi)?;
            a.ret()
        })
        // 0x67 0xF3 0x48 0xA5 = addr32 rep movsq (ESI/EDI — unsupported, must poison)
        .bytes(F_32BIT_MOVS, &[0x67, 0xF3, 0x48, 0xA5, 0xC3]);

    let funcs = prog.discover();
    let summaries = FlagSummaries::compute(funcs.values());

    // Supported lock atomics, xchg [mem], and 64-bit string ops must NOT poison FlagSummaries.
    for va in [
        F_LOCK_INC_JZ,
        F_LOCK_DEC_JZ,
        F_LOCK_CMPXCHG_JNE,
        F_LOCK_XADD,
        F_LOCK_BTS_JC,
        F_LOCK_ADC,
        F_XCHG_MEM,
        F_REP_MOVSQ,
        F_REP_STOSQ,
        F_REPE_CMPSB,
    ] {
        assert_ne!(
            summaries.written(va),
            Some(ALL_STATE),
            "{va:#x} must have a precise written state summary"
        );
        assert_ne!(
            summaries.touched(va),
            Some(ALL_STATE),
            "{va:#x} must have a precise touched state summary"
        );
    }

    // Exact flag & state checks:
    // - `lock adc` reads CF on entry and writes all 6 flags.
    assert_eq!(summaries.live_in(F_LOCK_ADC).unwrap() & CF_BIT, CF_BIT);
    assert_eq!(summaries.written_flags(F_LOCK_ADC), Some(ALL_FLAGS));
    // - `xchg [mem], reg` touches zero flags and writes only RAX (+ RSP from ret).
    assert_eq!(summaries.touched_flags(F_XCHG_MEM), Some(0));
    assert_eq!(summaries.written_flags(F_XCHG_MEM), Some(0));
    assert_eq!(
        summaries.written(F_XCHG_MEM),
        Some((1u64 << RAX) | (1u64 << RSP))
    );
    // - `rep movsq` / `rep stosq` touch OTHER_STATE (DF) and zero arithmetic flags.
    assert_eq!(summaries.touched_flags(F_REP_MOVSQ), Some(0));
    assert_eq!(summaries.written_flags(F_REP_MOVSQ), Some(0));
    assert_ne!(summaries.touched(F_REP_MOVSQ).unwrap() & OTHER_STATE, 0);
    assert_eq!(
        summaries.written(F_REP_MOVSQ),
        Some((1u64 << RSI) | (1u64 << RDI) | (1u64 << RCX) | (1u64 << RSP))
    );
    assert_eq!(summaries.touched_flags(F_REP_STOSQ), Some(0));
    assert_ne!(summaries.touched(F_REP_STOSQ).unwrap() & OTHER_STATE, 0);
    assert_eq!(
        summaries.written(F_REP_STOSQ),
        Some((1u64 << RDI) | (1u64 << RCX) | (1u64 << RSP))
    );
    // - `repe cmpsb` may write all flags, touches OTHER_STATE (DF), and does not kill incoming ZF.
    assert_eq!(summaries.written_flags(F_REPE_CMPSB), Some(ALL_FLAGS));
    assert_ne!(summaries.live_in(F_REPE_CMPSB).unwrap() & ZF_BIT, 0);
    assert_ne!(summaries.touched(F_REPE_CMPSB).unwrap() & OTHER_STATE, 0);

    // `lock cmpxchg16b`, `div`, cold `int3`, and 32-bit `rep movs` MUST remain ALL_STATE in
    // `FlagSummaries::written` so LIFTER_STATE_CONTRACT Rules 1-7 stay intact!
    for va in [F_CMPXCHG16B, F_DIV, F_COLD_INT3, F_32BIT_MOVS] {
        assert_eq!(
            summaries.written(va),
            Some(ALL_STATE),
            "{va:#x} must stay ALL_STATE in FlagSummaries::written"
        );
    }

    // Dead `ctpop.i8` (PF) MUST be completely eliminated for all flag-dead atomic/string functions.
    for va in [
        F_LOCK_INC_JZ,
        F_LOCK_DEC_JZ,
        F_LOCK_CMPXCHG_JNE,
        F_LOCK_XADD,
        F_LOCK_BTS_JC,
        F_REPE_CMPSB,
    ] {
        let ir = lift_function(&funcs[&va]).expect("lifts").ir;
        assert!(
            !ir.contains("@llvm.ctpop.i8"),
            "{va:#x} should eliminate dead PF ctpop.i8:\n{ir}"
        );
    }

    // `lock bts [rcx], 3; jc` must fuse CF without touching `%cf` alloca at all.
    let bts_ir = lift_function(&funcs[&F_LOCK_BTS_JC]).expect("lifts").ir;
    let bts_bb = block_ir(&bts_ir, "bb_2400");
    assert!(
        !bts_bb.contains("ptr %cf"),
        "lock bts; jc should fuse CarryOnly without storing/loading %cf:\n{bts_ir}"
    );

    // `div` and cold `int3` still have precise `own_written_state_and_flags`: read-only `rsi`
    // must NOT be stored back to `%state.gpr6` (only loaded in `entry:`)!
    let div_ir = lift_function(&funcs[&F_DIV]).expect("lifts").ir;
    assert!(
        !div_ir
            .lines()
            .any(|l| l.contains("store i64") && l.contains("ptr %state.gpr6")),
        "read-only rsi in function with div must skip %state.gpr6 store-back:\n{div_ir}"
    );
    let int3_ir = lift_function(&funcs[&F_COLD_INT3]).expect("lifts").ir;
    assert!(
        !int3_ir
            .lines()
            .any(|l| l.contains("store i64") && l.contains("ptr %state.gpr6")),
        "read-only rsi in function with cold int3 must skip %state.gpr6 store-back:\n{int3_ir}"
    );
}

#[test]
fn cmpxchg_reuses_eq_and_cmpxchg16b_elides_aligned_trap_ir() {
    // 1. `lock cmpxchg [rcx], edx; je done` (all flags dead via fusion): reuses `eq` directly
    //    from `cmpxchg` with ZERO redundant `icmp eq` and ZERO `ctpop.i8`!
    let cas_je = lift_ir(|a| {
        let mut done = a.create_label();
        a.lock().cmpxchg(dword_ptr(rcx), edx)?;
        a.je(done)?;
        a.mov(r8d, 1)?;
        a.sub(r9d, r9d)?;
        a.ret()?;
        a.set_label(&mut done)?;
        a.xor(r8d, r8d)?;
        a.ret()
    });
    let bb = block_ir(&cas_je, "bb_1000");
    assert!(
        bb.contains("cmpxchg ptr") && !bb.contains("icmp eq i32") && !cas_je.contains("ctpop.i8"),
        "lock cmpxchg; je must reuse cmpxchg eq bit directly without icmp eq or ctpop:\n{cas_je}"
    );

    // 2. Only ZF is live (`lock cmpxchg; sete al` across a call/ret or `cmpxchg` followed by
    //    `mov` then `ret` where only ZF matters via `lock cmpxchg; cmove` after `rep movsq`?
    //    Simpler: `lock cmpxchg` followed by `rep movsq; je` -> `rep movsq` clears `cur_prod`
    //    so `ZF` is live after `cmpxchg` while CF/PF/AF/SF/OF are dead!).
    let cas_zf_only = lift_ir(|a| {
        let mut eq = a.create_label();
        a.lock().cmpxchg(qword_ptr(r8), r9)?;
        a.rep().movsq()?; // clears FlagSource, keeps only ZF live for `je`!
        a.je(eq)?;
        a.mov(eax, 1)?;
        a.sub(edx, edx)?;
        a.ret()?;
        a.set_label(&mut eq)?;
        a.xor(eax, eax)?;
        a.ret()
    });
    let bb_zf = block_ir(&cas_zf_only, "bb_1000");
    assert!(
        bb_zf.contains("cmpxchg ptr")
            && !bb_zf.contains("icmp eq i64")
            && !cas_zf_only.contains("ctpop.i8"),
        "cmpxchg with only ZF live must store eq directly to %zf without icmp eq:\n{cas_zf_only}"
    );

    // 3. `lock adc` must NOT fuse `carry_source` from a prior `cmp` — prior `cmp` must compute CF
    //    (`icmp ult`) and feed it into `lock adc` (`zext i1 ... to i64`)!
    let lock_adc_cf = lift_ir(|a| {
        a.cmp(rax, r8)?;
        a.lock().adc(qword_ptr(rcx), rdx)?;
        a.sub(r9d, r9d)?;
        a.ret()
    });
    let bb_adc = block_ir(&lock_adc_cf, "bb_1000");
    assert!(
        bb_adc.contains("icmp ult i64")
            && bb_adc.contains("zext i1")
            && bb_adc.contains("atomicrmw add ptr"),
        "lock adc must keep prior cmp's CF materialized (no carry_source fusion):\n{lock_adc_cf}"
    );

    // 4. `cmpxchg16b` with provably 16-byte aligned address (`and rcx, -16` and `[rcx + 32]`):
    //    skips `#GP` alignment check and emits zero `cold_trap` / `__playgta6_trap`!
    let aligned_16b = lift_ir(|a| {
        a.and(rcx, -16)?;
        a.lock().cmpxchg16b(xmmword_ptr(rcx + 32))?;
        a.ret()
    });
    assert!(
        aligned_16b.contains("@__playgta6_cmpxchg16b")
            && !aligned_16b.contains("cold_trap")
            && !aligned_16b.contains("__playgta6_trap"),
        "16-byte aligned cmpxchg16b must elide #GP alignment trap:\n{aligned_16b}"
    );

    // 5. `cmpxchg16b` with dynamic (potentially unaligned) address MUST keep `#GP` alignment check!
    let unaligned_16b = lift_ir(|a| {
        a.lock().cmpxchg16b(xmmword_ptr(rsi))?;
        a.ret()
    });
    assert!(
        unaligned_16b.contains("and i64")
            && unaligned_16b.contains(", 15")
            && unaligned_16b.contains("cold_trap")
            && unaligned_16b.contains("__playgta6_trap"),
        "unaligned cmpxchg16b must keep #GP alignment trap:\n{unaligned_16b}"
    );
}

// ================================================================================================
// 3. Wasm64 execution & host x86-64 differential verification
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

    fn mem(mut self, addr: u64, bytes: &[u8]) -> Self {
        self.mem.push((addr, bytes.to_vec()));
        self
    }

    fn read(mut self, addr: u64, len: usize) -> Self {
        self.read.push((addr, len));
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
    let dir = env::temp_dir().join(format!(
        "pg6_perf_atomic_{name}_{}_{}",
        std::process::id(),
        stamp
    ));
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

#[cfg(target_arch = "x86_64")]
fn host_lock_cmpxchg64(mut mem: u64, mut expected: u64, new_val: u64) -> (u64, u64, [bool; 6]) {
    let rflags: u64;
    unsafe {
        std::arch::asm!(
            "lock cmpxchg [{}], {}",
            "pushfq",
            "pop {}",
            in(reg) &mut mem,
            in(reg) new_val,
            lateout(reg) rflags,
            inout("rax") expected,
            options(preserves_flags)
        );
    }
    (mem, expected, rflags_to_6(rflags))
}

#[cfg(target_arch = "x86_64")]
fn host_lock_adc64(mut mem: u64, rhs: u64, cf_in: bool) -> (u64, [bool; 6]) {
    let rflags: u64;
    unsafe {
        if cf_in {
            std::arch::asm!(
                "stc",
                "lock adc [{}], {}",
                "pushfq",
                "pop {}",
                in(reg) &mut mem,
                in(reg) rhs,
                lateout(reg) rflags,
            );
        } else {
            std::arch::asm!(
                "clc",
                "lock adc [{}], {}",
                "pushfq",
                "pop {}",
                in(reg) &mut mem,
                in(reg) rhs,
                lateout(reg) rflags,
            );
        }
    }
    (mem, rflags_to_6(rflags))
}

#[cfg(target_arch = "x86_64")]
fn host_lock_bts64(mut mem: u64, bit: u64) -> (u64, bool) {
    let cf: u8;
    unsafe {
        std::arch::asm!(
            "lock bts [{}], {}",
            "setc {}",
            in(reg) &mut mem,
            in(reg) bit,
            lateout(reg_byte) cf,
        );
    }
    (mem, cf != 0)
}

#[test]
fn wasm64_execution_and_host_diff_locked_atomics_string_ops_and_cmpxchg16b() {
    if exec_tools().is_none() {
        eprintln!(
            "skipping wasm64_execution_and_host_diff_locked_atomics_string_ops_and_cmpxchg16b: missing wasm64 toolchain or node"
        );
        return;
    }

    const F_CAS_JE: u64 = CODE_BASE;
    const F_CAS_ALL: u64 = CODE_BASE + 0x100;
    const F_CAS_REL: u64 = CODE_BASE + 0x200;
    const F_LOCK_INC_DEC: u64 = CODE_BASE + 0x300;
    const F_LOCK_ADC_AFTER_CMP: u64 = CODE_BASE + 0x400;
    const F_LOCK_BTS_FUSED: u64 = CODE_BASE + 0x500;
    const F_LOCK_BTS_DYN: u64 = CODE_BASE + 0x600;
    const F_XCHG_PRESERVES_FLAGS: u64 = CODE_BASE + 0x700;
    const F_MOVS_PRESERVES_FLAGS: u64 = CODE_BASE + 0x800;
    const F_REPE_CMPSB_EXEC: u64 = CODE_BASE + 0x900;
    const F_CMPXCHG16B_ALIGNED: u64 = CODE_BASE + 0xA00;
    const F_CMPXCHG16B_UNALIGNED: u64 = CODE_BASE + 0xB00;

    let prog = Program::new()
        // F_CAS_JE: lock cmpxchg [rcx], rdx; je hit -> returns r8 = 1 on hit, 0 on miss; kills flags
        .asm(F_CAS_JE, |a| {
            let mut hit = a.create_label();
            a.lock().cmpxchg(qword_ptr(rcx), rdx)?;
            a.je(hit)?;
            a.xor(r8d, r8d)?;
            a.ret()?;
            a.set_label(&mut hit)?;
            a.mov(r8d, 1)?;
            a.sub(r9d, r9d)?;
            a.ret()
        })
        // F_CAS_ALL: lock cmpxchg [rcx], rdx; ret (all 6 flags live at ret for host-diff!)
        .asm(F_CAS_ALL, |a| {
            a.lock().cmpxchg(qword_ptr(rcx), rdx)?;
            a.ret()
        })
        // F_CAS_REL: lock cmpxchg [rcx], rdx; setb r8b; setl r9b; sete r10b (tests non-ZF Compare fusion!)
        .asm(F_CAS_REL, |a| {
            a.lock().cmpxchg(qword_ptr(rcx), rdx)?;
            a.setb(r8b)?;
            a.setl(r9b)?;
            a.sete(r10b)?;
            a.sub(r11d, r11d)?;
            a.ret()
        })
        // F_LOCK_INC_DEC: lock inc [rcx]; setz r8b; seto r9b; lock dec [rdx]; setz r10b; sets r11b
        .asm(F_LOCK_INC_DEC, |a| {
            a.lock().inc(qword_ptr(rcx))?;
            a.setz(r8b)?;
            a.seto(r9b)?;
            a.lock().dec(qword_ptr(rdx))?;
            a.setz(r10b)?;
            a.sets(r11b)?;
            a.sub(esi, esi)?;
            a.ret()
        })
        // F_LOCK_ADC_AFTER_CMP: cmp r8, r9; lock adc [rcx], rdx; ret (must NOT fuse carry_source!)
        .asm(F_LOCK_ADC_AFTER_CMP, |a| {
            a.cmp(r8, r9)?;
            a.lock().adc(qword_ptr(rcx), rdx)?;
            a.ret()
        })
        // F_LOCK_BTS_FUSED: lock bts [rcx], 5; jc was_set -> rax = old bit
        .asm(F_LOCK_BTS_FUSED, |a| {
            let mut set = a.create_label();
            a.lock().bts(qword_ptr(rcx), 5)?;
            a.jc(set)?;
            a.xor(eax, eax)?;
            a.ret()?;
            a.set_label(&mut set)?;
            a.mov(eax, 1)?;
            a.sub(r8d, r8d)?;
            a.ret()
        })
        // F_LOCK_BTS_DYN: lock bts [rcx], rdx; setc al (dynamic bit index + fused setc!)
        .asm(F_LOCK_BTS_DYN, |a| {
            a.xor(eax, eax)?;
            a.lock().bts(qword_ptr(rcx), rdx)?;
            a.setc(al)?;
            a.sub(r8d, r8d)?;
            a.ret()
        })
        // F_XCHG_PRESERVES_FLAGS: cmp r8, r9; xchg [rcx], rax; sete dl
        .asm(F_XCHG_PRESERVES_FLAGS, |a| {
            a.cmp(r8, r9)?;
            a.xchg(qword_ptr(rcx), rax)?;
            a.sete(dl)?;
            a.sub(r10d, r10d)?;
            a.ret()
        })
        // F_MOVS_PRESERVES_FLAGS: cmp r8, r9; rep movsq; sete al (verifies cur_prod cleared!)
        .asm(F_MOVS_PRESERVES_FLAGS, |a| {
            a.xor(eax, eax)?;
            a.cmp(r8, r9)?;
            a.rep().movsq()?;
            a.sete(al)?;
            a.sub(r10d, r10d)?;
            a.ret()
        })
        // F_REPE_CMPSB_EXEC: repe cmpsb; sete al (preserves incoming ZF when rcx == 0!)
        .asm(F_REPE_CMPSB_EXEC, |a| {
            a.xor(eax, eax)?;
            a.repe().cmpsb()?;
            a.sete(al)?;
            a.sub(r10d, r10d)?;
            a.ret()
        })
        // F_CMPXCHG16B_ALIGNED: and r8, -16; lock cmpxchg16b [r8]; sete r9b
        .asm(F_CMPXCHG16B_ALIGNED, |a| {
            a.and(r8, -16)?;
            a.lock().cmpxchg16b(xmmword_ptr(r8))?;
            a.sete(r9b)?;
            a.ret()
        })
        // F_CMPXCHG16B_UNALIGNED: lock cmpxchg16b [rsi]; ret (must trap on misaligned rsi!)
        .asm(F_CMPXCHG16B_UNALIGNED, |a| {
            a.lock().cmpxchg16b(xmmword_ptr(rsi))?;
            a.ret()
        });

    let funcs = prog.discover();
    let built = build_wasm("atomic_flags", funcs.values()).expect("builds wasm64");

    let slot0 = DATA_ADDR;
    let slot1 = DATA_ADDR + 0x20;
    let slot2 = DATA_ADDR + 0x40;
    let src_buf = DATA_ADDR + 0x100;
    let dst_buf = DATA_ADDR + 0x200;

    let cases = vec![
        // 0: F_CAS_JE hit (mem == 42 == rax -> mem = 99, r8 = 1)
        Case::new(F_CAS_JE)
            .reg(RCX, slot0)
            .reg(RAX, 42)
            .reg(RDX, 99)
            .mem(slot0, &42u64.to_le_bytes())
            .read(slot0, 8),
        // 1: F_CAS_JE miss (mem == 7 != 42 -> mem = 7, rax = 7, r8 = 0)
        Case::new(F_CAS_JE)
            .reg(RCX, slot0)
            .reg(RAX, 42)
            .reg(RDX, 99)
            .mem(slot0, &7u64.to_le_bytes())
            .read(slot0, 8),
        // 2: F_CAS_ALL host-diff edge case (expected = INT_MIN, mem = 1 -> signed overflow!)
        Case::new(F_CAS_ALL)
            .reg(RCX, slot0)
            .reg(RAX, i64::MIN as u64)
            .reg(RDX, 0x1234)
            .mem(slot0, &1u64.to_le_bytes())
            .read(slot0, 8),
        // 3: F_CAS_ALL host-diff hit
        Case::new(F_CAS_ALL)
            .reg(RCX, slot0)
            .reg(RAX, 0xCAFE_BABE)
            .reg(RDX, 0xDEAD_BEEF)
            .mem(slot0, &0xCAFE_BABEu64.to_le_bytes())
            .read(slot0, 8),
        // 4: F_CAS_REL (expected = -5i64 as u64, mem = 3 -> unsigned > so b=0, signed < so l=1, e=0)
        Case::new(F_CAS_REL)
            .reg(RCX, slot0)
            .reg(RAX, (-5i64) as u64)
            .reg(RDX, 77)
            .mem(slot0, &3u64.to_le_bytes())
            .read(slot0, 8),
        // 5: F_LOCK_INC_DEC (inc INT_MAX -> OF=1, ZF=0; dec 1 -> ZF=1, SF=0)
        Case::new(F_LOCK_INC_DEC)
            .reg(RCX, slot0)
            .reg(RDX, slot1)
            .mem(slot0, &(i64::MAX as u64).to_le_bytes())
            .mem(slot1, &1u64.to_le_bytes())
            .read(slot0, 8)
            .read(slot1, 8),
        // 6: F_LOCK_ADC_AFTER_CMP with CF=1 (r8=1 < r9=2 -> CF=1; mem=u64::MAX-1 + 1 + 1 = 0, CF=1, ZF=1)
        Case::new(F_LOCK_ADC_AFTER_CMP)
            .reg(RCX, slot0)
            .reg(RDX, 1)
            .reg(R8, 1)
            .reg(R9, 2)
            .mem(slot0, &(u64::MAX - 1).to_le_bytes())
            .read(slot0, 8),
        // 7: F_LOCK_ADC_AFTER_CMP with CF=0 (r8=5 > r9=2 -> CF=0)
        Case::new(F_LOCK_ADC_AFTER_CMP)
            .reg(RCX, slot0)
            .reg(RDX, 10)
            .reg(R8, 5)
            .reg(R9, 2)
            .mem(slot0, &100u64.to_le_bytes())
            .read(slot0, 8),
        // 8: F_LOCK_BTS_FUSED bit 5 clear -> rax=0, mem has bit 5 set
        Case::new(F_LOCK_BTS_FUSED)
            .reg(RCX, slot0)
            .mem(slot0, &0u64.to_le_bytes())
            .read(slot0, 8),
        // 9: F_LOCK_BTS_FUSED bit 5 already set -> rax=1
        Case::new(F_LOCK_BTS_FUSED)
            .reg(RCX, slot0)
            .mem(slot0, &(1u64 << 5).to_le_bytes())
            .read(slot0, 8),
        // 10: F_LOCK_BTS_DYN bit 41 set -> al=1, mem unchanged
        Case::new(F_LOCK_BTS_DYN)
            .reg(RCX, slot0)
            .reg(RDX, 41)
            .mem(slot0, &(1u64 << 41).to_le_bytes())
            .read(slot0, 8),
        // 11: F_XCHG_PRESERVES_FLAGS (r8 == r9 -> dl = 1, rax <-> [slot0])
        Case::new(F_XCHG_PRESERVES_FLAGS)
            .reg(RCX, slot0)
            .reg(RAX, 0xAAAA)
            .reg(R8, 55)
            .reg(R9, 55)
            .mem(slot0, &0xBBBBu64.to_le_bytes())
            .read(slot0, 8),
        // 12: F_MOVS_PRESERVES_FLAGS (r8 == r9 -> ZF=1 survives rep movsq -> al=1!)
        Case::new(F_MOVS_PRESERVES_FLAGS)
            .reg(RSI, src_buf)
            .reg(RDI, dst_buf)
            .reg(RCX, 2)
            .reg(R8, 123)
            .reg(R9, 123)
            .mem(src_buf, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
            .mem(dst_buf, &[0; 16])
            .read(dst_buf, 16),
        // 13: F_REPE_CMPSB_EXEC with rcx == 0 and incoming ZF=1 -> must preserve ZF=1 (al=1)!
        Case::new(F_REPE_CMPSB_EXEC)
            .reg(RSI, src_buf)
            .reg(RDI, dst_buf)
            .reg(RCX, 0)
            .flags([false, false, false, true, false, false]),
        // 14: F_REPE_CMPSB_EXEC with rcx == 4 and mismatch -> al=0
        Case::new(F_REPE_CMPSB_EXEC)
            .reg(RSI, src_buf)
            .reg(RDI, dst_buf)
            .reg(RCX, 4)
            .mem(src_buf, b"abXd")
            .mem(dst_buf, b"abcd"),
        // 15: F_CMPXCHG16B_ALIGNED hit
        Case::new(F_CMPXCHG16B_ALIGNED)
            .reg(R8, slot2 + 7) // `and r8, -16` aligns to slot2!
            .reg(RAX, 0x1111_2222)
            .reg(RDX, 0x3333_4444)
            .reg(RBX, 0x5555_6666)
            .reg(RCX, 0x7777_8888)
            .mem(
                slot2,
                &[
                    0x1111_2222u64.to_le_bytes(),
                    0x3333_4444u64.to_le_bytes(),
                ]
                .concat(),
            )
            .read(slot2, 16),
        // 16: F_CMPXCHG16B_UNALIGNED misaligned -> must trap!
        Case::new(F_CMPXCHG16B_UNALIGNED).reg(RSI, slot2 + 8),
    ];

    let out = run_wasm(&built, &cases);
    for (i, o) in out.iter().enumerate() {
        if i == 16 {
            assert!(!o.error.is_empty(), "case 16 (misaligned cmpxchg16b) must trap");
        } else {
            assert!(o.error.is_empty(), "case {i} trapped unexpectedly: {}", o.error);
        }
    }

    // 0 & 1: F_CAS_JE
    assert_eq!(out[0].regs[R8], 1);
    assert_eq!(u64::from_le_bytes(out[0].mem[0].as_slice().try_into().unwrap()), 99);
    assert_eq!(out[1].regs[R8], 0);
    assert_eq!(out[1].regs[RAX], 7);
    assert_eq!(u64::from_le_bytes(out[1].mem[0].as_slice().try_into().unwrap()), 7);

    // 2 & 3: F_CAS_ALL host-differential check
    #[cfg(target_arch = "x86_64")]
    {
        let (m2, a2, f2) = host_lock_cmpxchg64(1, i64::MIN as u64, 0x1234);
        assert_eq!(u64::from_le_bytes(out[2].mem[0].as_slice().try_into().unwrap()), m2);
        assert_eq!(out[2].regs[RAX], a2);
        assert_eq!(out[2].flags, f2, "case 2 cmpxchg flags mismatch vs host CPU");

        let (m3, a3, f3) = host_lock_cmpxchg64(0xCAFE_BABE, 0xCAFE_BABE, 0xDEAD_BEEF);
        assert_eq!(u64::from_le_bytes(out[3].mem[0].as_slice().try_into().unwrap()), m3);
        assert_eq!(out[3].regs[RAX], a3);
        assert_eq!(out[3].flags, f3, "case 3 cmpxchg flags mismatch vs host CPU");
    }

    // 4: F_CAS_REL
    assert_eq!(out[4].regs[R8] & 0xFF, 0, "(-5u64 < 3u64) is false");
    assert_eq!(out[4].regs[R9] & 0xFF, 1, "(-5i64 < 3i64) is true");
    assert_eq!(out[4].regs[R10] & 0xFF, 0, "(-5 == 3) is false");

    // 5: F_LOCK_INC_DEC
    assert_eq!(out[5].regs[R8] & 0xFF, 0);
    assert_eq!(out[5].regs[R9] & 0xFF, 1);
    assert_eq!(out[5].regs[R10] & 0xFF, 1);
    assert_eq!(out[5].regs[R11] & 0xFF, 0);
    assert_eq!(
        u64::from_le_bytes(out[5].mem[0].as_slice().try_into().unwrap()),
        i64::MIN as u64
    );
    assert_eq!(u64::from_le_bytes(out[5].mem[1].as_slice().try_into().unwrap()), 0);

    // 6 & 7: F_LOCK_ADC_AFTER_CMP host-differential check
    #[cfg(target_arch = "x86_64")]
    {
        let (m6, f6) = host_lock_adc64(u64::MAX - 1, 1, true);
        assert_eq!(u64::from_le_bytes(out[6].mem[0].as_slice().try_into().unwrap()), m6);
        assert_eq!(out[6].flags, f6, "case 6 lock adc CF=1 flags mismatch vs host CPU");

        let (m7, f7) = host_lock_adc64(100, 10, false);
        assert_eq!(u64::from_le_bytes(out[7].mem[0].as_slice().try_into().unwrap()), m7);
        assert_eq!(out[7].flags, f7, "case 7 lock adc CF=0 flags mismatch vs host CPU");
    }
    assert_eq!(u64::from_le_bytes(out[6].mem[0].as_slice().try_into().unwrap()), 0);
    assert_eq!(u64::from_le_bytes(out[7].mem[0].as_slice().try_into().unwrap()), 110);

    // 8, 9, 10: F_LOCK_BTS_FUSED & F_LOCK_BTS_DYN
    #[cfg(target_arch = "x86_64")]
    {
        let (m8, cf8) = host_lock_bts64(0, 5);
        assert_eq!(u64::from_le_bytes(out[8].mem[0].as_slice().try_into().unwrap()), m8);
        assert_eq!(out[8].regs[RAX] != 0, cf8);
        let (m10, cf10) = host_lock_bts64(1u64 << 41, 41);
        assert_eq!(u64::from_le_bytes(out[10].mem[0].as_slice().try_into().unwrap()), m10);
        assert_eq!(out[10].regs[RAX] != 0, cf10);
    }
    assert_eq!(out[8].regs[RAX], 0);
    assert_eq!(out[9].regs[RAX], 1);
    assert_eq!(out[10].regs[RAX], 1);

    // 11: F_XCHG_PRESERVES_FLAGS
    assert_eq!(out[11].regs[RAX], 0xBBBB);
    assert_eq!(out[11].regs[RDX] & 0xFF, 1);
    assert_eq!(
        u64::from_le_bytes(out[11].mem[0].as_slice().try_into().unwrap()),
        0xAAAA
    );

    // 12: F_MOVS_PRESERVES_FLAGS
    assert_eq!(out[12].regs[RAX], 1);
    assert_eq!(
        out[12].mem[0],
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    );

    // 13 & 14: F_REPE_CMPSB_EXEC
    assert_eq!(out[13].regs[RAX], 1, "repe cmpsb with rcx==0 must preserve ZF=1");
    assert_eq!(out[14].regs[RAX], 0, "repe cmpsb mismatch must clear ZF");

    // 15: F_CMPXCHG16B_ALIGNED
    assert_eq!(out[15].regs[R9] & 0xFF, 1);
    assert_eq!(
        out[15].mem[0],
        [
            0x5555_6666u64.to_le_bytes(),
            0x7777_8888u64.to_le_bytes(),
        ]
        .concat()
    );
}
