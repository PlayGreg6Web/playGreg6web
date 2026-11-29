//! Expanded host-CPU differential tests (x86-64 hosts only) covering high-risk integer,
//! bit-manipulation, atomic/exchange, and repeated string instruction families (issue #2297):
//!
//! - **BMI1 / BMI2:** `ANDN`, `BEXTR`, `BLSI`, `BLSMSK`, `BLSR`, `BZHI`, `MULX`, `PDEP`, `PEXT`,
//!   `RORX`, `SARX`, `SHLX`, `SHRX` (32-bit with upper-32 zero-extension checks & 64-bit, all
//!   aliased operand forms including `dst == src1`, `dst == src2`, `dst == count`, `src1 == src2`,
//!   implicit `RDX` aliasing on `MULX`, `count >= 32/64` masking, memory sources, and constant
//!   folding / `try_const_pdep_pext` fast paths).
//! - **Bit-test:** `BT`, `BTS`, `BTR`, `BTC` (reg-reg, reg-imm8, mem-reg, mem-imm8, unlocked and
//!   `LOCK`-prefixed, negative signed bit offsets on memory operands, dirty upper 32 bits on
//!   32-bit index registers, exact `CF` output, preserved `ZF`, and `BT` vs `BTS`/`BTR`/`BTC`
//!   32-bit upper-half preservation/zeroing).
//! - **Exchange & Atomics:** `XCHG` (reg-reg including raw `0x87 0xC0` `xchg eax, eax`, reg-mem
//!   and mem-reg in both operand orders, `dst == src`, memory-index aliasing), `CMPXCHG` /
//!   `LOCK CMPXCHG` (equal & unequal paths, exact all-6 flags, `RAX` writeback vs preservation,
//!   memory update, all aliasing combinations), `XADD` / `LOCK XADD` (unaliased, `dst == src`,
//!   sub-register aliasing, memory-index aliasing, exact all-6 flags).
//! - **Repeated string ops:** `REP MOVSB`, `REP MOVSQ`, `REP STOSB`, `REP STOSQ`, `REPE CMPSB`,
//!   `REPNE SCASB` (both `DF=0` forward and `DF=1` backward — dynamic and via `cld`/`std`,
//!   `RCX=0` no-op edge case preserving all registers/flags/memory, overlapping copies in both
//!   directions, byte-splat vs non-splat `STOSQ` bulk dispatch, early/mid/last/no-match stops,
//!   and exact final `RSI`/`RDI`/`RCX`/flags/`DF`/memory).
//!
//! Every test unconditionally lifts all snippets (verifying discovery and zero unsupported
//! instructions) and runs native x86-64 execution on supported host CPU features. Full
//! lifted-Wasm64 vs. host-CPU differential comparison runs whenever an LLVM tool, wasm linker,
//! and Node with memory64 are available (unconditionally on Ubuntu CI; skips gracefully on hosts
//! without LLVM tools).

use iced_x86::code_asm::*;
use iced_x86::IcedError;

use super::exec::{
    build, exec_or_skip, run, shared_memory_or_skip, Case, CODE_BASE, DATA_ADDR, R10, R11, R8, R9,
    RAX, RBX, RCX, RDI, RDX, RSI, RSP, STACK_TOP, STATE_ADDR,
};
use super::ir::Lcg;
use super::{assemble, Program};
use crate::lift::{lift_function, lift_module, STATE_FLAGS_OFFSET};

/// Guest GPR index of each trampoline slot: `rax rcx rdx rbx rsi rdi r8 r9 r10 r11`.
const REGS: [usize; 10] = [RAX, RCX, RDX, RBX, RSI, RDI, R8, R9, R10, R11];
const REG_NAMES: [&str; 10] = [
    "rax", "rcx", "rdx", "rbx", "rsi", "rdi", "r8", "r9", "r10", "r11",
];

// Trampoline register slots.
const AX: usize = 0;
const CX: usize = 1;
const DX: usize = 2;
const BX: usize = 3;
const SI: usize = 4;
const DI: usize = 5;
const X8: usize = 6;
const X9: usize = 7;

// Flag indices in `[CF, PF, AF, ZF, SF, OF]`.
const CF: usize = 0;
const PF: usize = 1;
const AF: usize = 2;
const ZF: usize = 3;
const SF: usize = 4;
const OF: usize = 5;
const FLAG_NAMES: [&str; 6] = ["CF", "PF", "AF", "ZF", "SF", "OF"];
const FLAG_BITS: [u32; 6] = [0, 2, 4, 6, 7, 11];
const DF_ADDR: u64 = STATE_ADDR + STATE_FLAGS_OFFSET + 6;
const SLOT_STRIDE: usize = 128;

/// Native x86-64 execution trampoline (matches `host_diff_integer.rs`).
mod native {
    use std::arch::asm;
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Default)]
    pub struct Ctx {
        /// rax rcx rdx rbx rsi rdi r8 r9 r10 r11
        pub regs: [u64; 10],
        pub rflags: u64,
    }

    /// Allocates read/write/execute memory for synthetic snippets (process-lifetime).
    pub fn exec_memory(len: usize) -> Option<*mut u8> {
        #[cfg(windows)]
        let ptr = {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn VirtualAlloc(
                    addr: *mut c_void,
                    size: usize,
                    kind: u32,
                    protect: u32,
                ) -> *mut c_void;
            }
            // MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE
            // SAFETY: plain OS allocation call.
            unsafe { VirtualAlloc(std::ptr::null_mut(), len, 0x3000, 0x40) }
        };
        #[cfg(target_os = "linux")]
        let ptr = {
            unsafe extern "C" {
                fn mmap(
                    addr: *mut c_void,
                    len: usize,
                    prot: i32,
                    flags: i32,
                    fd: i32,
                    off: i64,
                ) -> *mut c_void;
            }
            // PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS
            // SAFETY: plain OS allocation call.
            let p = unsafe { mmap(std::ptr::null_mut(), len, 7, 0x22, -1, 0) };
            if p as isize == -1 {
                std::ptr::null_mut()
            } else {
                p
            }
        };
        #[cfg(not(any(windows, target_os = "linux")))]
        let ptr: *mut c_void = {
            let _ = len;
            std::ptr::null_mut()
        };
        (!ptr.is_null()).then_some(ptr.cast())
    }

    /// Executes `code` with GPRs and RFLAGS (including DF) from `ctx` and writes results back.
    ///
    /// # Safety
    /// `code` must be executable, end in `ret`, preserve `rsp`/`rbp`/`r12..r15`, and only access
    /// caller-owned memory.
    pub unsafe fn call(code: *const u8, ctx: &mut Ctx) {
        // SAFETY: see contract above; `rbx` and `r12` are saved/restored, and `cld` clears DF
        // after capturing post-snippet RFLAGS.
        unsafe {
            asm!(
                "push rbx",
                "push r12",
                "mov rax, [r12]",
                "mov rcx, [r12 + 8]",
                "mov rdx, [r12 + 16]",
                "mov rbx, [r12 + 24]",
                "mov rsi, [r12 + 32]",
                "mov rdi, [r12 + 40]",
                "mov r8, [r12 + 48]",
                "mov r9, [r12 + 56]",
                "mov r10, [r12 + 64]",
                "mov r11, [r12 + 72]",
                "push qword ptr [r12 + 80]",
                "popfq",
                "call r13",
                "pushfq",
                "mov r12, [rsp + 8]",
                "pop qword ptr [r12 + 80]",
                "mov [r12], rax",
                "mov [r12 + 8], rcx",
                "mov [r12 + 16], rdx",
                "mov [r12 + 24], rbx",
                "mov [r12 + 32], rsi",
                "mov [r12 + 40], rdi",
                "mov [r12 + 48], r8",
                "mov [r12 + 56], r9",
                "mov [r12 + 64], r10",
                "mov [r12 + 72], r11",
                "pop r12",
                "pop rbx",
                "cld",
                in("r12") ctx as *mut Ctx,
                in("r13") code,
                out("rax") _, out("rcx") _, out("rdx") _, out("rsi") _, out("rdi") _,
                out("r8") _, out("r9") _, out("r10") _, out("r11") _,
            );
        }
    }
}

#[derive(Clone, Debug)]
struct Input {
    regs: [u64; 10],
    /// Bitmask of trampoline register slots holding offsets into `mem`.
    ptrs: u16,
    flags: [bool; 6],
    df: bool,
    mem: Vec<u8>,
}

struct Op {
    name: String,
    code: Vec<u8>,
    feature: Option<&'static str>,
    cases: Vec<Input>,
    /// Flags left architecturally undefined per Intel SDM (skipped in comparison).
    undef_flags: [bool; 6],
}

struct Results {
    regs: [u64; 10],
    flags: [bool; 6],
    df: bool,
    mem: Vec<u8>,
}

fn host_has(feature: &str) -> bool {
    match feature {
        "bmi1" => is_x86_feature_detected!("bmi1"),
        "bmi2" => is_x86_feature_detected!("bmi2"),
        _ => false,
    }
}

fn undef_mask(list: &[usize]) -> [bool; 6] {
    let mut m = [false; 6];
    for &f in list {
        m[f] = true;
    }
    m
}

fn asm(build_fn: impl FnOnce(&mut CodeAssembler) -> Result<(), IcedError>) -> Vec<u8> {
    assemble(0x1000, build_fn)
}

fn op(
    name: impl Into<String>,
    code: Vec<u8>,
    feature: Option<&'static str>,
    cases: Vec<Input>,
    undef: &[usize],
) -> Op {
    Op {
        name: name.into(),
        code,
        feature,
        cases,
        undef_flags: undef_mask(undef),
    }
}

fn run_native(code: *const u8, input: &Input) -> Results {
    // 16-byte aligned buffer for atomic / wide memory operands.
    let mut buf = vec![0u128; input.mem.len().div_ceil(16) + 1];
    let base = buf.as_mut_ptr().cast::<u8>();
    if !input.mem.is_empty() {
        // SAFETY: `buf` is at least `input.mem.len()` bytes.
        unsafe { std::ptr::copy_nonoverlapping(input.mem.as_ptr(), base, input.mem.len()) };
    }
    let mut ctx = native::Ctx::default();
    for i in 0..10 {
        ctx.regs[i] = if (input.ptrs >> i) & 1 == 1 {
            (base as u64).wrapping_add(input.regs[i])
        } else {
            input.regs[i]
        };
    }
    ctx.rflags = 0x202 | (u64::from(input.df) << 10);
    for (k, &bit) in FLAG_BITS.iter().enumerate() {
        ctx.rflags |= u64::from(input.flags[k]) << bit;
    }
    // SAFETY: every snippet ends in `ret` and keeps memory accesses within `buf`.
    unsafe { native::call(code, &mut ctx) };
    let mut regs = ctx.regs;
    for (i, r) in regs.iter_mut().enumerate() {
        if (input.ptrs >> i) & 1 == 1 {
            *r = r.wrapping_sub(base as u64);
        }
    }
    let mut mem = vec![0u8; input.mem.len()];
    if !mem.is_empty() {
        // SAFETY: `buf` is at least `mem.len()` bytes.
        unsafe { std::ptr::copy_nonoverlapping(base, mem.as_mut_ptr(), mem.len()) };
    }
    Results {
        regs,
        flags: std::array::from_fn(|k| (ctx.rflags >> FLAG_BITS[k]) & 1 == 1),
        df: (ctx.rflags >> 10) & 1 == 1,
        mem,
    }
}

fn lifted_case(va: u64, input: &Input) -> Case {
    let mut c = Case::new(va);
    for (i, &gpr) in REGS.iter().enumerate() {
        c.regs[gpr] = if (input.ptrs >> i) & 1 == 1 {
            DATA_ADDR.wrapping_add(input.regs[i])
        } else {
            input.regs[i]
        };
    }
    c.regs[RSP] = STACK_TOP;
    c.flags = input.flags;
    c.out = REGS.to_vec();
    c.out.push(RSP);
    let mut c = c.mem(DF_ADDR, &[u8::from(input.df)]);
    if !input.mem.is_empty() {
        c = c
            .mem(DATA_ADDR, &input.mem)
            .read(DATA_ADDR, input.mem.len());
    }
    c.read(DF_ADDR, 1)
}

/// Verifies discovery + full IR lifting on *all* ops (unconditionally), executes supported ops
/// natively on the host CPU, and — when LLVM/wasm-ld/node are available — compiles to Wasm64 and
/// diffs every register, defined flag, DF, RSP, and memory byte against the real CPU.
fn run_differential(test: &str, label: &str, all_ops: Vec<Op>, needs_shared: bool) {
    assert!(!all_ops.is_empty(), "{test}: empty op list");

    // 1. Always verify discovery and lifting on ALL ops (even on hosts lacking LLVM or BMI1/2).
    let mut all_pieces = Vec::with_capacity(all_ops.len());
    for (i, op) in all_ops.iter().enumerate() {
        assert!(
            op.code.len() < SLOT_STRIDE - 1,
            "{test}: snippet `{}` too large ({} bytes)",
            op.name,
            op.code.len()
        );
        let va = CODE_BASE + (i as u64) * (SLOT_STRIDE as u64);
        let mut bytes = op.code.clone();
        bytes.push(0xC3); // ret
        all_pieces.push((va, bytes));
    }
    let all_program = all_pieces
        .iter()
        .fold(Program::new(), |p, (va, bytes)| p.bytes(*va, bytes));
    let all_funcs = all_program.discover();
    assert_eq!(all_funcs.len(), all_ops.len(), "{test}: function count");
    for (op, f) in all_ops.iter().zip(all_funcs.values()) {
        let lifted =
            lift_function(f).unwrap_or_else(|e| panic!("{test}: `{}` failed: {e}", op.name));
        assert!(
            lifted.unsupported.is_empty(),
            "{test}: `{}` unsupported: {:?}",
            op.name,
            lifted.unsupported
        );
    }
    let module = lift_module(all_funcs.values()).expect("lift_module");
    if needs_shared {
        assert!(
            module.requires_shared_memory(),
            "{test}: expected atomic/locked module to require shared memory"
        );
    }

    // 2. Filter to ops supported by this host CPU.
    let ops: Vec<Op> = all_ops
        .into_iter()
        .filter(|op| match op.feature {
            Some(f) if !host_has(f) => {
                println!("SKIP {test}: {} (host CPU lacks {f})", op.name);
                false
            }
            _ => true,
        })
        .collect();
    if ops.is_empty() {
        println!("SKIP {test}: no ops supported by host CPU");
        return;
    }

    // 3. Copy supported snippets into RX memory and run them natively on the host CPU.
    let mut code_mem = native::exec_memory(ops.len() * SLOT_STRIDE).expect("executable memory");
    let mut pieces = Vec::with_capacity(ops.len());
    let mut cases = Vec::new();
    let mut meta = Vec::new();
    let mut host_results = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        let va = CODE_BASE + (i as u64) * (SLOT_STRIDE as u64);
        let mut bytes = op.code.clone();
        bytes.push(0xC3);
        let slot_ptr = unsafe { code_mem.add(i * SLOT_STRIDE) };
        // SAFETY: `slot_ptr` lies within the `ops.len() * SLOT_STRIDE` allocation.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), slot_ptr, bytes.len()) };
        pieces.push((va, bytes));
        for (k, input) in op.cases.iter().enumerate() {
            host_results.push(run_native(slot_ptr, input));
            cases.push(lifted_case(va, input));
            meta.push((i, k));
        }
    }
    // Keep RX buffer alive until after all native calls finish.
    code_mem = code_mem.wrapping_add(0);
    let _ = code_mem;

    // 4. Gate Wasm64 compilation & Node execution on available toolchain.
    if !exec_or_skip(test) || (needs_shared && !shared_memory_or_skip(test)) {
        println!(
            "{label}: lifted {} ops and executed {} native cases (Wasm64 diff skipped without LLVM)",
            ops.len(),
            cases.len()
        );
        return;
    }

    // 5. Compile to Wasm64, run in Node, and compare every architectural output against host CPU.
    let program = pieces
        .iter()
        .fold(Program::new(), |p, (va, bytes)| p.bytes(*va, bytes));
    let functions = program.discover();
    assert_eq!(functions.len(), ops.len());
    let built = build(label, functions.values());
    let outcomes = run(&built, &cases);

    let mut mismatches = Vec::new();
    for ((o, host), &(i, k)) in outcomes.iter().zip(&host_results).zip(&meta) {
        let op = &ops[i];
        let input = &op.cases[k];
        let ctx_label = format!(
            "{} case {k} regs={:x?} df={} flags={:?}",
            op.name, input.regs, input.df, input.flags
        );
        if !o.error.is_empty() {
            mismatches.push(format!("{ctx_label}: trapped: {}", o.error));
            continue;
        }
        for r in 0..10 {
            let mut lifted = o.regs[REGS[r]];
            if (input.ptrs >> r) & 1 == 1 {
                lifted = lifted.wrapping_sub(DATA_ADDR);
            }
            if lifted != host.regs[r] {
                mismatches.push(format!(
                    "{ctx_label}: {} = {lifted:#x}, host {:#x}",
                    REG_NAMES[r], host.regs[r]
                ));
            }
        }
        for (f, &name) in FLAG_NAMES.iter().enumerate() {
            if !op.undef_flags[f] && o.flags[f] != host.flags[f] {
                mismatches.push(format!(
                    "{ctx_label}: {name} = {}, host {}",
                    o.flags[f], host.flags[f]
                ));
            }
        }
        let df = o.mem.last().is_some_and(|m| m.first() == Some(&1));
        if df != host.df {
            mismatches.push(format!("{ctx_label}: DF = {df}, host {}", host.df));
        }
        if !input.mem.is_empty() && o.mem[0] != host.mem {
            let at = o.mem[0]
                .iter()
                .zip(&host.mem)
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            let end = (at + 8).min(host.mem.len());
            mismatches.push(format!(
                "{ctx_label}: memory differs at offset {at}: {:02x?} vs host {:02x?}",
                &o.mem[0][at..end],
                &host.mem[at..end]
            ));
        }
        if o.regs[RSP] != STACK_TOP {
            mismatches.push(format!(
                "{ctx_label}: rsp not restored ({:#x})",
                o.regs[RSP]
            ));
        }
    }
    println!(
        "{label}: {} ops, {} cases, {} mismatches",
        ops.len(),
        cases.len(),
        mismatches.len()
    );
    assert!(
        mismatches.is_empty(),
        "{test}: {} mismatches, first ones:\n{}",
        mismatches.len(),
        mismatches
            .iter()
            .take(30)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

// ----- shared test data helpers -----------------------------------------------------------------

/// High-risk edge values (0, 1, -1, 32/64-bit sign boundaries, alternating bits, dirty upper 32).
const EDGE_VALUES: [u64; 14] = [
    0,
    1,
    2,
    0x7FFF_FFFF,
    0x8000_0000,
    0xFFFF_FFFF,
    0x8000_0000_0000_0000,
    0x7FFF_FFFF_FFFF_FFFF,
    u64::MAX,
    0x5555_5555_5555_5555,
    0xAAAA_AAAA_AAAA_AAAA,
    0xDEAD_BEEF_0000_0000,
    0xCAFE_BABE_8000_0001,
    0x0123_4567_89AB_CDEF,
];

/// Shift/index counts exercising 0, width-1, width, width+1, 8-bit saturation, and dirty upper bits.
const EDGE_COUNTS: [u64; 16] = [
    0,
    1,
    7,
    15,
    31,
    32,
    33,
    63,
    64,
    65,
    127,
    128,
    255,
    0x0000_0000_0000_0100,
    0xFFFF_FFFF_0000_0120,
    0xDEAD_BEEF_0000_0040,
];

fn base_input(rng: &mut Lcg, mem_len: usize) -> Input {
    Input {
        regs: std::array::from_fn(|_| rng.next() | 0xA500_0000_0000_0000),
        ptrs: 0,
        flags: std::array::from_fn(|_| rng.next() & 1 == 1),
        df: false,
        mem: (0..mem_len).map(|_| rng.next() as u8).collect(),
    }
}

fn put(mem: &mut [u8], at: usize, size: usize, v: u64) {
    for b in 0..size {
        mem[at + b] = (v >> (8 * b)) as u8;
    }
}

fn unary_cases(rng: &mut Lcg, slot: usize) -> Vec<Input> {
    let mut out = Vec::new();
    for (idx, &v) in EDGE_VALUES.iter().enumerate() {
        for flag_fill in [false, true] {
            let mut inp = base_input(rng, 0);
            inp.regs[slot] = v;
            inp.flags = [flag_fill; 6];
            // Also vary incoming ZF/CF independently on alternating rows.
            if idx % 2 == 1 {
                inp.flags[CF] = !flag_fill;
                inp.flags[ZF] = flag_fill;
            }
            out.push(inp);
        }
    }
    out
}

fn pair_cases(
    rng: &mut Lcg,
    s1: usize,
    v1: &[u64],
    s2: usize,
    v2: &[u64],
    cap: usize,
) -> Vec<Input> {
    let mut out = Vec::new();
    // Deterministic diagonal + edge pairings, then stratified cross-product up to `cap`.
    let total = v1.len() * v2.len();
    let step = (total / cap.max(1)).max(1);
    let mut idx = 0usize;
    for (i, &a) in v1.iter().enumerate() {
        for (j, &b) in v2.iter().enumerate() {
            let is_edge = i < 4 || j < 4 || i == j || idx.is_multiple_of(step);
            idx += 1;
            if !is_edge && out.len() >= cap {
                continue;
            }
            let mut inp = base_input(rng, 0);
            inp.regs[s1] = a;
            inp.regs[s2] = b;
            inp.flags = [(i + j) % 2 == 1; 6];
            inp.flags[CF] = i % 2 == 1;
            inp.flags[ZF] = j % 2 == 1;
            out.push(inp);
        }
    }
    out.truncate(cap.max(32));
    out
}

fn mem_slot_cases(
    rng: &mut Lcg,
    ptr_slot: usize,
    offset: u64,
    mem_len: usize,
    extra_slot: Option<(usize, &[u64])>,
    mem_vals: &[u64],
    width_bytes: usize,
) -> Vec<Input> {
    let mut out = Vec::new();
    let extras: &[u64] = extra_slot.map_or(&[0u64], |(_, s)| s);
    for (i, &mv) in mem_vals.iter().enumerate() {
        let ev = extras[i % extras.len()];
        for flag_fill in [false, true] {
            let mut inp = base_input(rng, mem_len);
            inp.ptrs = 1 << ptr_slot;
            inp.regs[ptr_slot] = offset;
            if let Some((slot, _)) = extra_slot {
                inp.regs[slot] = ev;
            }
            put(&mut inp.mem, offset as usize, width_bytes, mv);
            inp.flags = [flag_fill; 6];
            out.push(inp);
        }
    }
    out
}

// ================================================================================================
// 1. BMI1 & BMI2 (32-bit & 64-bit, aliasing, count >= 32/64 masking, memory sources, const paths)
// ================================================================================================

fn bextr_controls() -> Vec<u64> {
    let starts = [0u64, 1, 7, 15, 31, 32, 33, 63, 64, 128, 255];
    let lens = [0u64, 1, 8, 16, 31, 32, 33, 63, 64, 255];
    let mut out = Vec::new();
    for (i, &s) in starts.iter().enumerate() {
        for (j, &l) in lens.iter().enumerate() {
            if i == j || s == 0 || l == 0 || s == 32 || s == 64 || (i + j) % 5 == 0 {
                // Dirty upper bytes [63:16] must be ignored by BEXTR.
                let hi = if (i + j) % 2 == 0 {
                    0xBEEF_DEAD_1234_0000
                } else {
                    0
                };
                out.push(hi | (l << 8) | s);
            }
        }
    }
    out
}

fn bmi1_bmi2_ops(rng: &mut Lcg) -> Vec<Op> {
    let mut ops = Vec::new();
    let controls = bextr_controls();

    for bits in [32u32, 64] {
        let w = bits == 64;
        let wb = (bits / 8) as usize;
        let suf = if w { "64" } else { "32" };

        // --- ANDN (BMI1): CF=0, OF=0, ZF, SF defined; PF, AF undefined ---
        let andn_undef = &[PF, AF];
        for (tag, code) in [
            (
                "unaliased",
                asm(|a| {
                    if w {
                        a.andn(rdx, r8, r9)
                    } else {
                        a.andn(edx, r8d, r9d)
                    }
                }),
            ),
            (
                "dst==src1",
                asm(|a| {
                    if w {
                        a.andn(r8, r8, r9)
                    } else {
                        a.andn(r8d, r8d, r9d)
                    }
                }),
            ),
            (
                "dst==src2",
                asm(|a| {
                    if w {
                        a.andn(r9, r8, r9)
                    } else {
                        a.andn(r9d, r8d, r9d)
                    }
                }),
            ),
            (
                "src1==src2",
                asm(|a| {
                    if w {
                        a.andn(rdx, r8, r8)
                    } else {
                        a.andn(edx, r8d, r8d)
                    }
                }),
            ),
            (
                "dst==src1==src2",
                asm(|a| {
                    if w {
                        a.andn(r8, r8, r8)
                    } else {
                        a.andn(r8d, r8d, r8d)
                    }
                }),
            ),
        ] {
            let cases = pair_cases(rng, X8, &EDGE_VALUES, X9, &EDGE_VALUES, 36);
            ops.push(op(
                format!("andn{suf} {tag}"),
                code,
                Some("bmi1"),
                cases,
                andn_undef,
            ));
        }
        ops.push(op(
            format!("andn{suf} dst==src1,[m]"),
            asm(|a| {
                if w {
                    a.andn(r8, r8, qword_ptr(rsi))
                } else {
                    a.andn(r8d, r8d, dword_ptr(rsi))
                }
            }),
            Some("bmi1"),
            mem_slot_cases(rng, SI, 16, 48, Some((X8, &EDGE_VALUES)), &EDGE_VALUES, wb),
            andn_undef,
        ));
        // ANDN with dst aliasing the memory index register + flag fusion consumers.
        ops.push(op(
            format!("andn{suf} [rsi+r8]+fusion"),
            asm(|a| {
                if w {
                    a.andn(r8, r9, qword_ptr(rsi + r8))?;
                } else {
                    a.andn(r8d, r9d, dword_ptr(rsi + r8))?;
                }
                a.sete(al)?;
                a.sets(bl)?;
                a.setb(cl)?;
                a.seto(dil)?;
                a.cmovg(rdx, r9)
            }),
            Some("bmi1"),
            {
                let mut list = Vec::new();
                for &idx in &[0u64, 8, 16] {
                    for &v in &[0u64, 1, 0x8000_0000, u64::MAX, 0x5555_5555_5555_5555] {
                        let mut inp = base_input(rng, 48);
                        inp.ptrs = 1 << SI;
                        inp.regs[SI] = 8;
                        inp.regs[X8] = idx;
                        inp.regs[X9] = v;
                        put(&mut inp.mem, (8 + idx) as usize, wb, !v);
                        list.push(inp);
                    }
                }
                list
            },
            andn_undef,
        ));

        // --- BEXTR (BMI1): CF=0, OF=0, ZF defined; PF, AF, SF undefined ---
        let bextr_undef = &[PF, AF, SF];
        for (tag, code) in [
            (
                "unaliased",
                asm(|a| {
                    if w {
                        a.bextr(rdx, r8, r9)
                    } else {
                        a.bextr(edx, r8d, r9d)
                    }
                }),
            ),
            (
                "dst==src",
                asm(|a| {
                    if w {
                        a.bextr(r8, r8, r9)
                    } else {
                        a.bextr(r8d, r8d, r9d)
                    }
                }),
            ),
            (
                "dst==ctrl",
                asm(|a| {
                    if w {
                        a.bextr(r9, r8, r9)
                    } else {
                        a.bextr(r9d, r8d, r9d)
                    }
                }),
            ),
            (
                "src==ctrl",
                asm(|a| {
                    if w {
                        a.bextr(rdx, r8, r8)
                    } else {
                        a.bextr(edx, r8d, r8d)
                    }
                }),
            ),
            (
                "dst==src==ctrl",
                asm(|a| {
                    if w {
                        a.bextr(r8, r8, r8)
                    } else {
                        a.bextr(r8d, r8d, r8d)
                    }
                }),
            ),
        ] {
            let cases = if tag.contains("src==ctrl") {
                let mut list = unary_cases(rng, X8);
                for &ctrl in controls.iter().take(16) {
                    let mut inp = base_input(rng, 0);
                    inp.regs[X8] = ctrl;
                    list.push(inp);
                }
                list
            } else {
                pair_cases(rng, X8, &EDGE_VALUES, X9, &controls, 48)
            };
            ops.push(op(
                format!("bextr{suf} {tag}"),
                code,
                Some("bmi1"),
                cases,
                bextr_undef,
            ));
        }
        // BEXTR constant-control fast paths (zero len, start >= width, straddling width, full width).
        for &(cname, ctrl) in &[
            ("len0", 0x0004u32),
            ("start_oob", if w { 0x0840 } else { 0x0820 }),
            ("mid", 0x0C04),
            ("straddle", if w { 0x1038 } else { 0x1018 }),
            ("full", if w { 0x4000 } else { 0x2000 }),
        ] {
            ops.push(op(
                format!("bextr{suf} const_{cname}"),
                asm(|a| {
                    a.mov(r9d, ctrl as i32)?;
                    if w {
                        a.bextr(rdx, r8, r9)
                    } else {
                        a.bextr(edx, r8d, r9d)
                    }
                }),
                Some("bmi1"),
                unary_cases(rng, X8),
                bextr_undef,
            ));
        }
        ops.push(op(
            format!("bextr{suf} [m],dst==ctrl"),
            asm(|a| {
                if w {
                    a.bextr(r9, qword_ptr(rsi), r9)
                } else {
                    a.bextr(r9d, dword_ptr(rsi), r9d)
                }
            }),
            Some("bmi1"),
            mem_slot_cases(rng, SI, 16, 48, Some((X9, &controls)), &EDGE_VALUES, wb),
            bextr_undef,
        ));

        // --- BLSI, BLSMSK, BLSR (BMI1): CF, ZF, SF, OF=0 defined; PF, AF undefined ---
        let bls_undef = &[PF, AF];
        for name in ["blsi", "blsmsk", "blsr"] {
            for (tag, aliased) in [("unaliased", false), ("dst==src", true)] {
                let code = asm(|a| match (name, w, aliased) {
                    ("blsi", true, false) => a.blsi(rdx, r8),
                    ("blsi", false, false) => a.blsi(edx, r8d),
                    ("blsi", true, true) => a.blsi(r8, r8),
                    ("blsi", false, true) => a.blsi(r8d, r8d),
                    ("blsmsk", true, false) => a.blsmsk(rdx, r8),
                    ("blsmsk", false, false) => a.blsmsk(edx, r8d),
                    ("blsmsk", true, true) => a.blsmsk(r8, r8),
                    ("blsmsk", false, true) => a.blsmsk(r8d, r8d),
                    (_, true, false) => a.blsr(rdx, r8),
                    (_, false, false) => a.blsr(edx, r8d),
                    (_, true, true) => a.blsr(r8, r8),
                    (_, false, true) => a.blsr(r8d, r8d),
                });
                ops.push(op(
                    format!("{name}{suf} {tag}"),
                    code,
                    Some("bmi1"),
                    unary_cases(rng, X8),
                    bls_undef,
                ));
            }
            // Memory source + flag-fusion consumers (setb/sete/setbe/seta/sets/setle/setg).
            ops.push(op(
                format!("{name}{suf} [m]+fusion"),
                asm(|a| {
                    match (name, w) {
                        ("blsi", true) => a.blsi(rdx, qword_ptr(rsi))?,
                        ("blsi", false) => a.blsi(edx, dword_ptr(rsi))?,
                        ("blsmsk", true) => a.blsmsk(rdx, qword_ptr(rsi))?,
                        ("blsmsk", false) => a.blsmsk(edx, dword_ptr(rsi))?,
                        (_, true) => a.blsr(rdx, qword_ptr(rsi))?,
                        (_, false) => a.blsr(edx, dword_ptr(rsi))?,
                    }
                    a.setb(al)?;
                    a.sete(ah)?;
                    a.setbe(bl)?;
                    a.seta(bh)?;
                    a.setle(cl)?;
                    a.setg(ch)
                }),
                Some("bmi1"),
                mem_slot_cases(rng, SI, 16, 48, None, &EDGE_VALUES, wb),
                bls_undef,
            ));
        }

        // --- BZHI (BMI2): CF, ZF, SF, OF=0 defined; PF, AF undefined ---
        let bzhi_undef = &[PF, AF];
        for (tag, code) in [
            (
                "unaliased",
                asm(|a| {
                    if w {
                        a.bzhi(rdx, r8, r9)
                    } else {
                        a.bzhi(edx, r8d, r9d)
                    }
                }),
            ),
            (
                "dst==src",
                asm(|a| {
                    if w {
                        a.bzhi(r8, r8, r9)
                    } else {
                        a.bzhi(r8d, r8d, r9d)
                    }
                }),
            ),
            (
                "dst==count",
                asm(|a| {
                    if w {
                        a.bzhi(r9, r8, r9)
                    } else {
                        a.bzhi(r9d, r8d, r9d)
                    }
                }),
            ),
            (
                "src==count",
                asm(|a| {
                    if w {
                        a.bzhi(rdx, r8, r8)
                    } else {
                        a.bzhi(edx, r8d, r8d)
                    }
                }),
            ),
            (
                "dst==src==count",
                asm(|a| {
                    if w {
                        a.bzhi(r8, r8, r8)
                    } else {
                        a.bzhi(r8d, r8d, r8d)
                    }
                }),
            ),
        ] {
            let cases = if tag.contains("src==count") {
                let mut list = unary_cases(rng, X8);
                for &c in &EDGE_COUNTS {
                    let mut inp = base_input(rng, 0);
                    inp.regs[X8] = c;
                    list.push(inp);
                }
                list
            } else {
                pair_cases(rng, X8, &EDGE_VALUES, X9, &EDGE_COUNTS, 48)
            };
            ops.push(op(
                format!("bzhi{suf} {tag}"),
                code,
                Some("bmi2"),
                cases,
                bzhi_undef,
            ));
        }
        // BZHI constant-index fast paths (0, 13, width, 0x100 whose low byte is 0!).
        for &c in &[0u32, 13, bits, 0x100] {
            ops.push(op(
                format!("bzhi{suf} const_{c}"),
                asm(|a| {
                    a.mov(r9d, c as i32)?;
                    if w {
                        a.bzhi(rdx, r8, r9)
                    } else {
                        a.bzhi(edx, r8d, r9d)
                    }
                }),
                Some("bmi2"),
                unary_cases(rng, X8),
                bzhi_undef,
            ));
        }
        ops.push(op(
            format!("bzhi{suf} [m],dst==count"),
            asm(|a| {
                if w {
                    a.bzhi(r9, qword_ptr(rsi), r9)
                } else {
                    a.bzhi(r9d, dword_ptr(rsi), r9d)
                }
            }),
            Some("bmi2"),
            mem_slot_cases(rng, SI, 16, 48, Some((X9, &EDGE_COUNTS)), &EDGE_VALUES, wb),
            bzhi_undef,
        ));

        // --- MULX (BMI2): NO flags modified! All aliased forms + memory source ---
        for (tag, code) in [
            (
                "unaliased",
                asm(|a| {
                    if w {
                        a.mulx(rcx, r8, r9)
                    } else {
                        a.mulx(ecx, r8d, r9d)
                    }
                }),
            ),
            (
                "hi==lo",
                asm(|a| {
                    if w {
                        a.mulx(rcx, rcx, r9)
                    } else {
                        a.mulx(ecx, ecx, r9d)
                    }
                }),
            ),
            (
                "hi==rdx",
                asm(|a| {
                    if w {
                        a.mulx(rdx, r8, r9)
                    } else {
                        a.mulx(edx, r8d, r9d)
                    }
                }),
            ),
            (
                "lo==rdx",
                asm(|a| {
                    if w {
                        a.mulx(rcx, rdx, r9)
                    } else {
                        a.mulx(ecx, edx, r9d)
                    }
                }),
            ),
            (
                "hi==src",
                asm(|a| {
                    if w {
                        a.mulx(r9, r8, r9)
                    } else {
                        a.mulx(r9d, r8d, r9d)
                    }
                }),
            ),
            (
                "lo==src",
                asm(|a| {
                    if w {
                        a.mulx(rcx, r9, r9)
                    } else {
                        a.mulx(ecx, r9d, r9d)
                    }
                }),
            ),
            (
                "hi==lo==rdx==src",
                asm(|a| {
                    if w {
                        a.mulx(rdx, rdx, rdx)
                    } else {
                        a.mulx(edx, edx, edx)
                    }
                }),
            ),
        ] {
            let cases = if tag == "hi==lo==rdx==src" {
                unary_cases(rng, DX)
            } else {
                pair_cases(rng, DX, &EDGE_VALUES, X9, &EDGE_VALUES, 36)
            };
            ops.push(op(
                format!("mulx{suf} {tag}"),
                code,
                Some("bmi2"),
                cases,
                &[],
            ));
        }
        ops.push(op(
            format!("mulx{suf} [m]"),
            asm(|a| {
                if w {
                    a.mulx(rcx, r8, qword_ptr(rsi))
                } else {
                    a.mulx(ecx, r8d, dword_ptr(rsi))
                }
            }),
            Some("bmi2"),
            mem_slot_cases(rng, SI, 16, 48, Some((DX, &EDGE_VALUES)), &EDGE_VALUES, wb),
            &[],
        ));
        ops.push(op(
            format!("mulx{suf} hi==idx,[rsi+r8]"),
            asm(|a| {
                if w {
                    a.mulx(r8, r9, qword_ptr(rsi + r8))
                } else {
                    a.mulx(r8d, r9d, dword_ptr(rsi + r8))
                }
            }),
            Some("bmi2"),
            {
                let mut list = Vec::new();
                for &idx in &[0u64, 8, 16] {
                    for &d in &[0u64, 1, 0xFFFF_FFFF, 0x8000_0000_0000_0001, u64::MAX] {
                        let mut inp = base_input(rng, 48);
                        inp.ptrs = 1 << SI;
                        inp.regs[SI] = 8;
                        inp.regs[X8] = idx;
                        inp.regs[DX] = d;
                        put(
                            &mut inp.mem,
                            (8 + idx) as usize,
                            wb,
                            d ^ 0x5555_AAAA_3333_CCCC,
                        );
                        list.push(inp);
                    }
                }
                list
            },
            &[],
        ));

        // --- PDEP & PEXT (BMI2): NO flags modified! Aliased + memory + const-mask fast paths ---
        for name in ["pdep", "pext"] {
            for (tag, code) in [
                (
                    "unaliased",
                    asm(|a| match (name, w) {
                        ("pdep", true) => a.pdep(rdx, r8, r9),
                        ("pdep", false) => a.pdep(edx, r8d, r9d),
                        (_, true) => a.pext(rdx, r8, r9),
                        (_, false) => a.pext(edx, r8d, r9d),
                    }),
                ),
                (
                    "dst==src1",
                    asm(|a| match (name, w) {
                        ("pdep", true) => a.pdep(r8, r8, r9),
                        ("pdep", false) => a.pdep(r8d, r8d, r9d),
                        (_, true) => a.pext(r8, r8, r9),
                        (_, false) => a.pext(r8d, r8d, r9d),
                    }),
                ),
                (
                    "dst==src2",
                    asm(|a| match (name, w) {
                        ("pdep", true) => a.pdep(r9, r8, r9),
                        ("pdep", false) => a.pdep(r9d, r8d, r9d),
                        (_, true) => a.pext(r9, r8, r9),
                        (_, false) => a.pext(r9d, r8d, r9d),
                    }),
                ),
                (
                    "dst==src1==src2",
                    asm(|a| match (name, w) {
                        ("pdep", true) => a.pdep(r8, r8, r8),
                        ("pdep", false) => a.pdep(r8d, r8d, r8d),
                        (_, true) => a.pext(r8, r8, r8),
                        (_, false) => a.pext(r8d, r8d, r8d),
                    }),
                ),
            ] {
                let cases = if tag == "dst==src1==src2" {
                    unary_cases(rng, X8)
                } else {
                    pair_cases(rng, X8, &EDGE_VALUES, X9, &EDGE_VALUES, 36)
                };
                ops.push(op(
                    format!("{name}{suf} {tag}"),
                    code,
                    Some("bmi2"),
                    cases,
                    &[],
                ));
            }
            ops.push(op(
                format!("{name}{suf} [m]"),
                asm(|a| match (name, w) {
                    ("pdep", true) => a.pdep(r8, r8, qword_ptr(rsi)),
                    ("pdep", false) => a.pdep(r8d, r8d, dword_ptr(rsi)),
                    (_, true) => a.pext(r8, r8, qword_ptr(rsi)),
                    (_, false) => a.pext(r8d, r8d, dword_ptr(rsi)),
                }),
                Some("bmi2"),
                mem_slot_cases(rng, SI, 16, 48, Some((X8, &EDGE_VALUES)), &EDGE_VALUES, wb),
                &[],
            ));
            // Compile-time constant masks exercising `try_const_pdep_pext` (0, all1, 1..4 runs, 5+ fallback).
            let const_masks: &[(&str, u64)] = if w {
                &[
                    ("zero", 0),
                    ("all1", u64::MAX),
                    ("1run_hi", 0xFFFF_FFFF_0000_0000),
                    ("2run", 0x00F0_0000_0F00_00F0),
                    ("4run", 0x8000_00F0_000F_0F01),
                    ("alt_5plus", 0x5555_5555_5555_5555),
                ]
            } else {
                &[
                    ("zero", 0),
                    ("all1", 0xFFFF_FFFF),
                    ("1run_hi", 0xFFFF_0000),
                    ("2run", 0x00F0_0F00),
                    ("4run", 0x800F_0F01),
                    ("alt_5plus", 0xAAAA_AAAA),
                ]
            };
            for &(mtag, mask_val) in const_masks {
                ops.push(op(
                    format!("{name}{suf} const_{mtag}"),
                    asm(|a| {
                        if w {
                            a.mov(r9, mask_val)?;
                            if name == "pdep" {
                                a.pdep(rdx, r8, r9)
                            } else {
                                a.pext(rdx, r8, r9)
                            }
                        } else {
                            a.mov(r9d, mask_val as i32)?;
                            if name == "pdep" {
                                a.pdep(edx, r8d, r9d)
                            } else {
                                a.pext(edx, r8d, r9d)
                            }
                        }
                    }),
                    Some("bmi2"),
                    unary_cases(rng, X8),
                    &[],
                ));
            }
        }

        // --- RORX (BMI2): NO flags modified! Includes imm >= 32/64 masking, dst==src, [m] ---
        for &imm8 in &[0u32, 1, 7, 31, 32, 33, 63, 64, 65, 255] {
            ops.push(op(
                format!("rorx{suf} r,r,{imm8}"),
                asm(|a| {
                    if w {
                        a.rorx(rdx, r8, imm8)
                    } else {
                        a.rorx(edx, r8d, imm8)
                    }
                }),
                Some("bmi2"),
                unary_cases(rng, X8),
                &[],
            ));
            if matches!(imm8, 0 | 1 | 32 | 64 | 255) {
                ops.push(op(
                    format!("rorx{suf} dst==src,{imm8}"),
                    asm(|a| {
                        if w {
                            a.rorx(r8, r8, imm8)
                        } else {
                            a.rorx(r8d, r8d, imm8)
                        }
                    }),
                    Some("bmi2"),
                    unary_cases(rng, X8),
                    &[],
                ));
                ops.push(op(
                    format!("rorx{suf} [m],{imm8}"),
                    asm(|a| {
                        if w {
                            a.rorx(rdx, qword_ptr(rsi), imm8)
                        } else {
                            a.rorx(edx, dword_ptr(rsi), imm8)
                        }
                    }),
                    Some("bmi2"),
                    mem_slot_cases(rng, SI, 16, 48, None, &EDGE_VALUES, wb),
                    &[],
                ));
            }
        }

        // --- SHLX, SHRX, SARX (BMI2): NO flags modified! Aliased + count >= 32/64 + const count ---
        for name in ["shlx", "shrx", "sarx"] {
            for (tag, code) in [
                (
                    "unaliased",
                    asm(|a| match (name, w) {
                        ("shlx", true) => a.shlx(rdx, r8, r9),
                        ("shlx", false) => a.shlx(edx, r8d, r9d),
                        ("shrx", true) => a.shrx(rdx, r8, r9),
                        ("shrx", false) => a.shrx(edx, r8d, r9d),
                        (_, true) => a.sarx(rdx, r8, r9),
                        (_, false) => a.sarx(edx, r8d, r9d),
                    }),
                ),
                (
                    "dst==src",
                    asm(|a| match (name, w) {
                        ("shlx", true) => a.shlx(r8, r8, r9),
                        ("shlx", false) => a.shlx(r8d, r8d, r9d),
                        ("shrx", true) => a.shrx(r8, r8, r9),
                        ("shrx", false) => a.shrx(r8d, r8d, r9d),
                        (_, true) => a.sarx(r8, r8, r9),
                        (_, false) => a.sarx(r8d, r8d, r9d),
                    }),
                ),
                (
                    "dst==count",
                    asm(|a| match (name, w) {
                        ("shlx", true) => a.shlx(r9, r8, r9),
                        ("shlx", false) => a.shlx(r9d, r8d, r9d),
                        ("shrx", true) => a.shrx(r9, r8, r9),
                        ("shrx", false) => a.shrx(r9d, r8d, r9d),
                        (_, true) => a.sarx(r9, r8, r9),
                        (_, false) => a.sarx(r9d, r8d, r9d),
                    }),
                ),
                (
                    "dst==src==count",
                    asm(|a| match (name, w) {
                        ("shlx", true) => a.shlx(r8, r8, r8),
                        ("shlx", false) => a.shlx(r8d, r8d, r8d),
                        ("shrx", true) => a.shrx(r8, r8, r8),
                        ("shrx", false) => a.shrx(r8d, r8d, r8d),
                        (_, true) => a.sarx(r8, r8, r8),
                        (_, false) => a.sarx(r8d, r8d, r8d),
                    }),
                ),
            ] {
                let cases = if tag == "dst==src==count" {
                    let mut list = unary_cases(rng, X8);
                    for &c in &EDGE_COUNTS {
                        let mut inp = base_input(rng, 0);
                        inp.regs[X8] = c;
                        list.push(inp);
                    }
                    list
                } else {
                    pair_cases(rng, X8, &EDGE_VALUES, X9, &EDGE_COUNTS, 48)
                };
                ops.push(op(
                    format!("{name}{suf} {tag}"),
                    code,
                    Some("bmi2"),
                    cases,
                    &[],
                ));
            }
            // Memory source + constant-count fast paths (including count == width -> shift by 0!).
            ops.push(op(
                format!("{name}{suf} [m],dst==count"),
                asm(|a| match (name, w) {
                    ("shlx", true) => a.shlx(r9, qword_ptr(rsi), r9),
                    ("shlx", false) => a.shlx(r9d, dword_ptr(rsi), r9d),
                    ("shrx", true) => a.shrx(r9, qword_ptr(rsi), r9),
                    ("shrx", false) => a.shrx(r9d, dword_ptr(rsi), r9d),
                    (_, true) => a.sarx(r9, qword_ptr(rsi), r9),
                    (_, false) => a.sarx(r9d, dword_ptr(rsi), r9d),
                }),
                Some("bmi2"),
                mem_slot_cases(rng, SI, 16, 48, Some((X9, &EDGE_COUNTS)), &EDGE_VALUES, wb),
                &[],
            ));
            for &c in &[0u32, bits, bits + 1] {
                ops.push(op(
                    format!("{name}{suf} const_{c}"),
                    asm(|a| {
                        a.mov(r9d, c as i32)?;
                        match (name, w) {
                            ("shlx", true) => a.shlx(rdx, r8, r9),
                            ("shlx", false) => a.shlx(edx, r8d, r9d),
                            ("shrx", true) => a.shrx(rdx, r8, r9),
                            ("shrx", false) => a.shrx(edx, r8d, r9d),
                            (_, true) => a.sarx(rdx, r8, r9),
                            (_, false) => a.sarx(edx, r8d, r9d),
                        }
                    }),
                    Some("bmi2"),
                    unary_cases(rng, X8),
                    &[],
                ));
            }
        }
    }
    ops
}

#[test]
fn bmi1_and_bmi2_host_diff() {
    let mut rng = Lcg(0xB1_2297);
    let ops = bmi1_bmi2_ops(&mut rng);
    run_differential("bmi1_and_bmi2_host_diff", "hd_bmi", ops, false);
}

// ================================================================================================
// 2. Bit-test instructions: BT / BTS / BTR / BTC (reg-reg, reg-imm8, mem-reg, mem-imm8, LOCK)
// ================================================================================================

const MEM_BIT_OFFSETS: [i64; 29] = [
    -257, -256, -129, -128, -65, -64, -63, -33, -32, -31, -9, -8, -7, -1, 0, 1, 7, 8, 9, 31, 32,
    33, 63, 64, 65, 127, 128, 255, 256,
];

const BIT_IMMS: [u32; 8] = [0, 1, 7, 31, 32, 63, 128, 255];

fn bit_offset_reg(offset: i64, bits: u32, rng: &mut Lcg) -> u64 {
    if bits == 64 {
        offset as u64
    } else {
        // Deliberately populate upper 32 bits to prove 32-bit `bt* [m], r32` sign-extends r32 only.
        ((rng.next() | 0xDEAD_0001) << 32) | (offset as u32 as u64)
    }
}

fn bit_test_ops(rng: &mut Lcg, locked: bool) -> Vec<Op> {
    let mut ops = Vec::new();
    // Intel SDM: CF is set to the tested bit, ZF is UNAFFECTED; PF, AF, SF, OF are undefined.
    let bt_undef = &[PF, AF, SF, OF];
    let prefix = if locked { "lock " } else { "" };

    for (m, name) in [(0usize, "bt"), (1, "bts"), (2, "btr"), (3, "btc")] {
        if locked && m == 0 {
            continue;
        }
        for bits in [32u32, 64] {
            let w = bits == 64;
            let suf = if w { "64" } else { "32" };

            if !locked {
                // 1. reg, reg (unaliased + aliased dst==idx)
                for (tag, aliased) in [("r,r", false), ("r,r dst==idx", true)] {
                    let code = asm(|a| match (m, w, aliased) {
                        (0, true, false) => a.bt(rdx, r8),
                        (0, false, false) => a.bt(edx, r8d),
                        (0, true, true) => a.bt(rdx, rdx),
                        (0, false, true) => a.bt(edx, edx),
                        (1, true, false) => a.bts(rdx, r8),
                        (1, false, false) => a.bts(edx, r8d),
                        (1, true, true) => a.bts(rdx, rdx),
                        (1, false, true) => a.bts(edx, edx),
                        (2, true, false) => a.btr(rdx, r8),
                        (2, false, false) => a.btr(edx, r8d),
                        (2, true, true) => a.btr(rdx, rdx),
                        (2, false, true) => a.btr(edx, edx),
                        (_, true, false) => a.btc(rdx, r8),
                        (_, false, false) => a.btc(edx, r8d),
                        (_, true, true) => a.btc(rdx, rdx),
                        (_, false, true) => a.btc(edx, edx),
                    });
                    let reg_indices: [u64; 14] = [
                        0,
                        1,
                        31,
                        32,
                        33,
                        63,
                        64,
                        65,
                        u64::MAX,
                        (-32i64) as u64,
                        (-64i64) as u64,
                        0x8000_0000,
                        0x7FFF_FFFF,
                        0xDEAD_BEEF_0000_0007,
                    ];
                    let cases = if aliased {
                        unary_cases(rng, DX)
                    } else {
                        pair_cases(rng, DX, &EDGE_VALUES, X8, &reg_indices, 42)
                    };
                    ops.push(op(
                        format!("{name}{suf} {tag}"),
                        code,
                        None,
                        cases,
                        bt_undef,
                    ));
                }

                // 2. reg, imm8 (bit 0, msb, middle, >= width masking)
                for &imm8 in &BIT_IMMS {
                    let code = asm(|a| match (m, w) {
                        (0, true) => a.bt(rdx, imm8),
                        (0, false) => a.bt(edx, imm8),
                        (1, true) => a.bts(rdx, imm8),
                        (1, false) => a.bts(edx, imm8),
                        (2, true) => a.btr(rdx, imm8),
                        (2, false) => a.btr(edx, imm8),
                        (_, true) => a.btc(rdx, imm8),
                        (_, false) => a.btc(edx, imm8),
                    });
                    ops.push(op(
                        format!("{name}{suf} r,{imm8}"),
                        code,
                        None,
                        unary_cases(rng, DX),
                        bt_undef,
                    ));
                }

                // 3. Flag preservation (ZF across bt*) + CF consumer (setb/cmovb/adc).
                ops.push(op(
                    format!("{name}{suf} r,r+zf_preserve"),
                    asm(|a| {
                        a.cmp(r9, r10)?;
                        match (m, w) {
                            (0, true) => a.bt(rdx, r8)?,
                            (0, false) => a.bt(edx, r8d)?,
                            (1, true) => a.bts(rdx, r8)?,
                            (1, false) => a.bts(edx, r8d)?,
                            (2, true) => a.btr(rdx, r8)?,
                            (2, false) => a.btr(edx, r8d)?,
                            (_, true) => a.btc(rdx, r8)?,
                            (_, false) => a.btc(edx, r8d)?,
                        }
                        a.setb(al)?;
                        a.sete(ah)?;
                        a.cmovb(rbx, r9)
                    }),
                    None,
                    {
                        let mut list = pair_cases(rng, DX, &EDGE_VALUES, X8, &EDGE_COUNTS, 24);
                        for (i, c) in list.iter_mut().enumerate() {
                            if i % 2 == 0 {
                                c.regs[8] = c.regs[X9]; // R10 == R9 -> cmp sets ZF=1
                            }
                        }
                        list
                    },
                    bt_undef,
                ));
            }

            // 4. mem, reg (positive & negative signed bit offsets across byte/qword boundaries!)
            let code = asm(|a| {
                if locked {
                    let _ = a.lock();
                }
                match (m, w) {
                    (0, true) => a.bt(qword_ptr(rsi), r8),
                    (0, false) => a.bt(dword_ptr(rsi), r8d),
                    (1, true) => a.bts(qword_ptr(rsi), r8),
                    (1, false) => a.bts(dword_ptr(rsi), r8d),
                    (2, true) => a.btr(qword_ptr(rsi), r8),
                    (2, false) => a.btr(dword_ptr(rsi), r8d),
                    (_, true) => a.btc(qword_ptr(rsi), r8),
                    (_, false) => a.btc(dword_ptr(rsi), r8d),
                }
            });
            let mut cases = Vec::new();
            for (i, &off) in MEM_BIT_OFFSETS.iter().enumerate() {
                for zf in [false, true] {
                    let mut inp = base_input(rng, 512);
                    inp.ptrs = 1 << SI;
                    inp.regs[SI] = 256;
                    inp.regs[X8] = bit_offset_reg(off, bits, rng);
                    inp.flags[CF] = i % 2 == 0;
                    inp.flags[ZF] = zf;
                    cases.push(inp);
                }
            }
            ops.push(op(
                format!("{prefix}{name}{suf} [m],r"),
                code,
                None,
                cases,
                bt_undef,
            ));

            // 5. mem, constant-propagated negative & positive register offset fast path.
            for &const_off in &[-65i32, -9, -1, 0, 7, 135] {
                let code = asm(|a| {
                    if w {
                        a.mov(r8, i64::from(const_off))?;
                    } else {
                        a.mov(r8d, const_off)?;
                    }
                    if locked {
                        let _ = a.lock();
                    }
                    match (m, w) {
                        (0, true) => a.bt(qword_ptr(rsi), r8),
                        (0, false) => a.bt(dword_ptr(rsi), r8d),
                        (1, true) => a.bts(qword_ptr(rsi), r8),
                        (1, false) => a.bts(dword_ptr(rsi), r8d),
                        (2, true) => a.btr(qword_ptr(rsi), r8),
                        (2, false) => a.btr(dword_ptr(rsi), r8d),
                        (_, true) => a.btc(qword_ptr(rsi), r8),
                        (_, false) => a.btc(dword_ptr(rsi), r8d),
                    }
                });
                let mut cases = Vec::new();
                for pat in [0x00u8, 0xFF, 0x55, 0xAA] {
                    let mut inp = base_input(rng, 512);
                    inp.mem.fill(pat);
                    inp.ptrs = 1 << SI;
                    inp.regs[SI] = 256;
                    inp.flags[ZF] = pat & 1 == 1;
                    cases.push(inp);
                }
                ops.push(op(
                    format!("{prefix}{name}{suf} [m],const({const_off})"),
                    code,
                    None,
                    cases,
                    bt_undef,
                ));
            }

            // 6. mem, imm8 (masked modulo operand width; never reaches outside operand).
            for &imm8 in &[0u32, 7, 31, 32, 63, 128, 255] {
                let code = asm(|a| {
                    if locked {
                        let _ = a.lock();
                    }
                    match (m, w) {
                        (0, true) => a.bt(qword_ptr(rsi), imm8),
                        (0, false) => a.bt(dword_ptr(rsi), imm8),
                        (1, true) => a.bts(qword_ptr(rsi), imm8),
                        (1, false) => a.bts(dword_ptr(rsi), imm8),
                        (2, true) => a.btr(qword_ptr(rsi), imm8),
                        (2, false) => a.btr(dword_ptr(rsi), imm8),
                        (_, true) => a.btc(qword_ptr(rsi), imm8),
                        (_, false) => a.btc(dword_ptr(rsi), imm8),
                    }
                });
                let cases = mem_slot_cases(
                    rng,
                    SI,
                    16,
                    48,
                    None,
                    &[
                        0,
                        1,
                        0x8000_0000,
                        0x8000_0000_0000_0000,
                        0x5555_5555_5555_5555,
                        u64::MAX,
                    ],
                    (bits / 8) as usize,
                );
                ops.push(op(
                    format!("{prefix}{name}{suf} [m],{imm8}"),
                    code,
                    None,
                    cases,
                    bt_undef,
                ));
            }

            // 7. Indexed memory where bit-offset register is also the scaled address index.
            if !locked {
                let code = asm(|a| match (m, w) {
                    (0, true) => a.bt(qword_ptr(rsi + rdx * 8), rdx),
                    (0, false) => a.bt(dword_ptr(rsi + rdx * 4), edx),
                    (1, true) => a.bts(qword_ptr(rsi + rdx * 8), rdx),
                    (1, false) => a.bts(dword_ptr(rsi + rdx * 4), edx),
                    (2, true) => a.btr(qword_ptr(rsi + rdx * 8), rdx),
                    (2, false) => a.btr(dword_ptr(rsi + rdx * 4), edx),
                    (_, true) => a.btc(qword_ptr(rsi + rdx * 8), rdx),
                    (_, false) => a.btc(dword_ptr(rsi + rdx * 4), edx),
                });
                let mut cases = Vec::new();
                for &e in &[-65i64, -64, -32, -9, -1, 0, 1, 7, 31, 32, 63, 64] {
                    let mut inp = base_input(rng, 2048);
                    inp.ptrs = 1 << SI;
                    inp.regs[SI] = 1024;
                    inp.regs[DX] = e as u64;
                    cases.push(inp);
                }
                ops.push(op(
                    format!("{name}{suf} [rsi+rdx*s],rdx"),
                    code,
                    None,
                    cases,
                    bt_undef,
                ));
            }
        }
    }
    ops
}

#[test]
fn bit_test_unlocked_host_diff() {
    let mut rng = Lcg(0xB7_2297);
    let ops = bit_test_ops(&mut rng, false);
    run_differential("bit_test_unlocked_host_diff", "hd_bt", ops, false);
}

#[test]
fn bit_test_locked_host_diff() {
    let mut rng = Lcg(0xB7_10CC);
    let ops = bit_test_ops(&mut rng, true);
    run_differential("bit_test_locked_host_diff", "hd_lock_bt", ops, true);
}

// ================================================================================================
// 3. Exchange & Atomic instructions: XCHG, CMPXCHG / LOCK CMPXCHG, XADD / LOCK XADD
// ================================================================================================

fn cmpxchg_reg_cases(rng: &mut Lcg, dst_slot: usize, src_slot: usize, bits: u32) -> Vec<Input> {
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let mut out = Vec::new();
    for (i, &dst_v) in EDGE_VALUES.iter().enumerate() {
        let src_v = EDGE_VALUES[(i * 5 + 3) % EDGE_VALUES.len()];
        for equal in [true, false] {
            let mut inp = base_input(rng, 0);
            inp.regs[dst_slot] = dst_v;
            if src_slot != dst_slot {
                inp.regs[src_slot] = src_v;
            }
            if dst_slot != AX {
                // Keep dirty upper bits in RAX to check 32-bit zero-extension ONLY on failure.
                // Also covers `src == acc` (`cmpxchg dst, acc`) on both equal and unequal paths.
                let hi = (rng.next() | 0xBEEF_0001) & !mask;
                let acc_lo = if equal {
                    dst_v & mask
                } else {
                    (dst_v ^ 0x0001_0001_0001_0001) & mask
                };
                inp.regs[AX] = hi | acc_lo;
            }
            inp.flags = [equal; 6];
            out.push(inp);
        }
    }
    out
}

fn cmpxchg_mem_cases(rng: &mut Lcg, bits: u32, src_is_acc: bool, src_is_idx: bool) -> Vec<Input> {
    let wb = (bits / 8) as usize;
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let mut out = Vec::new();
    let idx_offsets = [0u64, 8, 16];
    for (i, &mem_v) in EDGE_VALUES.iter().enumerate() {
        let src_v = if src_is_idx {
            idx_offsets[i % idx_offsets.len()]
        } else {
            EDGE_VALUES[(i * 3 + 1) % EDGE_VALUES.len()]
        };
        for equal in [true, false] {
            let mut inp = base_input(rng, 64);
            inp.ptrs = 1 << SI;
            inp.regs[SI] = 16;
            let addr = if src_is_idx {
                inp.regs[X8] = src_v;
                (16 + src_v) as usize
            } else {
                if !src_is_acc {
                    inp.regs[X8] = src_v;
                }
                16
            };
            put(&mut inp.mem, addr, wb, mem_v);
            let hi = (rng.next() | 0xCAFE_0001) & !mask;
            let acc_lo = if equal {
                mem_v & mask
            } else {
                (mem_v ^ 0x1001_0001_0001_0001) & mask
            };
            inp.regs[AX] = hi | acc_lo;
            inp.flags = [!equal; 6];
            out.push(inp);
        }
    }
    out
}

fn exchange_atomics_unlocked_ops(rng: &mut Lcg) -> Vec<Op> {
    let mut ops = Vec::new();

    // --- XCHG reg, reg (no flags modified!) ---
    for (name, code, s1, s2) in [
        ("xchg8 r,r", asm(|a| a.xchg(al, bl)), AX, BX),
        ("xchg16 r,r", asm(|a| a.xchg(ax, bx)), AX, BX),
        ("xchg32 eax,ebx", asm(|a| a.xchg(eax, ebx)), AX, BX),
        ("xchg32 r8d,r9d", asm(|a| a.xchg(r8d, r9d)), X8, X9),
        ("xchg64 rax,rbx", asm(|a| a.xchg(rax, rbx)), AX, BX),
        ("xchg64 r8,r9", asm(|a| a.xchg(r8, r9)), X8, X9),
        // Same-reg `dst == src` forms (32-bit must zero upper 32 bits!).
        ("xchg8 al,al", asm(|a| a.xchg(al, al)), AX, AX),
        ("xchg16 ax,ax", asm(|a| a.xchg(ax, ax)), AX, AX),
        // Raw `0x87 0xC0`: true `xchg eax, eax` (NOT 0x90 NOP!) -> zeroes upper 32 bits of RAX!
        ("xchg32 eax,eax (87 C0)", vec![0x87, 0xC0], AX, AX),
        ("xchg32 ebx,ebx", asm(|a| a.xchg(ebx, ebx)), BX, BX),
        ("xchg32 r8d,r8d", asm(|a| a.xchg(r8d, r8d)), X8, X8),
        ("xchg64 rax,rax", asm(|a| a.xchg(rax, rax)), AX, AX),
        ("xchg64 r8,r8", asm(|a| a.xchg(r8, r8)), X8, X8),
        // High/low byte of the same register.
        ("xchg8 al,ah", asm(|a| a.xchg(al, ah)), AX, AX),
        ("xchg8 dl,dh", asm(|a| a.xchg(dl, dh)), DX, DX),
    ] {
        let cases = if s1 == s2 {
            unary_cases(rng, s1)
        } else {
            pair_cases(rng, s1, &EDGE_VALUES, s2, &EDGE_VALUES, 32)
        };
        ops.push(op(name, code, None, cases, &[]));
    }

    // --- Unlocked CMPXCHG (reg-reg & mem-reg; all 6 flags defined!) ---
    for bits in [8u32, 16, 32, 64] {
        let suf = bits;
        // reg-reg unaliased + all aliased combinations
        let forms: Vec<(&str, Vec<u8>, usize, usize)> = match bits {
            8 => vec![
                ("r,r", asm(|a| a.cmpxchg(dl, r8b)), DX, X8),
                ("dst==src", asm(|a| a.cmpxchg(dl, dl)), DX, DX),
                ("dst==acc", asm(|a| a.cmpxchg(al, r8b)), AX, X8),
                ("src==acc", asm(|a| a.cmpxchg(dl, al)), DX, AX),
                ("dst==src==acc", asm(|a| a.cmpxchg(al, al)), AX, AX),
            ],
            16 => vec![
                ("r,r", asm(|a| a.cmpxchg(dx, r8w)), DX, X8),
                ("dst==src", asm(|a| a.cmpxchg(dx, dx)), DX, DX),
                ("dst==acc", asm(|a| a.cmpxchg(ax, r8w)), AX, X8),
                ("src==acc", asm(|a| a.cmpxchg(dx, ax)), DX, AX),
                ("dst==src==acc", asm(|a| a.cmpxchg(ax, ax)), AX, AX),
            ],
            32 => vec![
                ("r,r", asm(|a| a.cmpxchg(edx, r8d)), DX, X8),
                ("dst==src", asm(|a| a.cmpxchg(edx, edx)), DX, DX),
                ("dst==acc", asm(|a| a.cmpxchg(eax, r8d)), AX, X8),
                ("src==acc", asm(|a| a.cmpxchg(edx, eax)), DX, AX),
                ("dst==src==acc", asm(|a| a.cmpxchg(eax, eax)), AX, AX),
            ],
            _ => vec![
                ("r,r", asm(|a| a.cmpxchg(rdx, r8)), DX, X8),
                ("dst==src", asm(|a| a.cmpxchg(rdx, rdx)), DX, DX),
                ("dst==acc", asm(|a| a.cmpxchg(rax, r8)), AX, X8),
                ("src==acc", asm(|a| a.cmpxchg(rdx, rax)), DX, AX),
                ("dst==src==acc", asm(|a| a.cmpxchg(rax, rax)), AX, AX),
            ],
        };
        for (tag, code, d, s) in forms {
            ops.push(op(
                format!("cmpxchg{suf} {tag}"),
                code,
                None,
                cmpxchg_reg_cases(rng, d, s, bits),
                &[],
            ));
        }

        // Unlocked mem-reg: unaliased, src==acc, src==mem index
        ops.push(op(
            format!("cmpxchg{suf} [m],r"),
            asm(|a| match bits {
                8 => a.cmpxchg(byte_ptr(rsi), r8b),
                16 => a.cmpxchg(word_ptr(rsi), r8w),
                32 => a.cmpxchg(dword_ptr(rsi), r8d),
                _ => a.cmpxchg(qword_ptr(rsi), r8),
            }),
            None,
            cmpxchg_mem_cases(rng, bits, false, false),
            &[],
        ));
        ops.push(op(
            format!("cmpxchg{suf} [m],acc"),
            asm(|a| match bits {
                8 => a.cmpxchg(byte_ptr(rsi), al),
                16 => a.cmpxchg(word_ptr(rsi), ax),
                32 => a.cmpxchg(dword_ptr(rsi), eax),
                _ => a.cmpxchg(qword_ptr(rsi), rax),
            }),
            None,
            cmpxchg_mem_cases(rng, bits, true, false),
            &[],
        ));
        if bits >= 32 {
            ops.push(op(
                format!("cmpxchg{suf} [rsi+r8],r8"),
                asm(|a| {
                    if bits == 64 {
                        a.cmpxchg(qword_ptr(rsi + r8), r8)
                    } else {
                        a.cmpxchg(dword_ptr(rsi + r8), r8d)
                    }
                }),
                None,
                cmpxchg_mem_cases(rng, bits, false, true),
                &[],
            ));
        }
    }

    // --- Unlocked XADD (reg-reg & mem-reg; all 6 flags defined!) ---
    for bits in [8u32, 16, 32, 64] {
        let wb = (bits / 8) as usize;
        ops.push(op(
            format!("xadd{bits} r,r"),
            asm(|a| match bits {
                8 => a.xadd(dl, r8b),
                16 => a.xadd(dx, r8w),
                32 => a.xadd(edx, r8d),
                _ => a.xadd(rdx, r8),
            }),
            None,
            pair_cases(rng, DX, &EDGE_VALUES, X8, &EDGE_VALUES, 36),
            &[],
        ));
        ops.push(op(
            format!("xadd{bits} dst==src"),
            asm(|a| match bits {
                8 => a.xadd(dl, dl),
                16 => a.xadd(dx, dx),
                32 => a.xadd(edx, edx),
                _ => a.xadd(rdx, rdx),
            }),
            None,
            unary_cases(rng, DX),
            &[],
        ));
        ops.push(op(
            format!("xadd{bits} [m],r"),
            asm(|a| match bits {
                8 => a.xadd(byte_ptr(rsi), r8b),
                16 => a.xadd(word_ptr(rsi), r8w),
                32 => a.xadd(dword_ptr(rsi), r8d),
                _ => a.xadd(qword_ptr(rsi), r8),
            }),
            None,
            mem_slot_cases(rng, SI, 16, 48, Some((X8, &EDGE_VALUES)), &EDGE_VALUES, wb),
            &[],
        ));
        if bits >= 32 {
            ops.push(op(
                format!("xadd{bits} [rsi+r8],r8"),
                asm(|a| {
                    if bits == 64 {
                        a.xadd(qword_ptr(rsi + r8), r8)
                    } else {
                        a.xadd(dword_ptr(rsi + r8), r8d)
                    }
                }),
                None,
                {
                    let mut list = Vec::new();
                    for &off in &[0u64, 8, 16] {
                        for &mv in &[0u64, 1, 0x7FFF_FFFF, 0xFFFF_FFFF, i64::MAX as u64, u64::MAX] {
                            let mut inp = base_input(rng, 64);
                            inp.ptrs = 1 << SI;
                            inp.regs[SI] = 16;
                            inp.regs[X8] = off;
                            put(&mut inp.mem, (16 + off) as usize, wb, mv);
                            list.push(inp);
                        }
                    }
                    list
                },
                &[],
            ));
        }
    }
    ops.push(op(
        "xadd8 dl,dh",
        asm(|a| a.xadd(dl, dh)),
        None,
        unary_cases(rng, DX),
        &[],
    ));
    ops.push(op(
        "xadd8 dh,dl",
        asm(|a| a.xadd(dh, dl)),
        None,
        unary_cases(rng, DX),
        &[],
    ));
    ops
}

fn exchange_atomics_locked_ops(rng: &mut Lcg) -> Vec<Op> {
    let mut ops = Vec::new();

    for bits in [8u32, 16, 32, 64] {
        let wb = (bits / 8) as usize;

        // --- XCHG [m], r AND XCHG r, [m] (both operand orders, implicit & explicit LOCK) ---
        for explicit_lock in [false, true] {
            let pfx = if explicit_lock { "lock " } else { "" };
            ops.push(op(
                format!("{pfx}xchg{bits} [m],r"),
                asm(|a| {
                    if explicit_lock {
                        let _ = a.lock();
                    }
                    match bits {
                        8 => a.xchg(byte_ptr(rsi), r8b),
                        16 => a.xchg(word_ptr(rsi), r8w),
                        32 => a.xchg(dword_ptr(rsi), r8d),
                        _ => a.xchg(qword_ptr(rsi), r8),
                    }
                }),
                None,
                mem_slot_cases(rng, SI, 16, 48, Some((X8, &EDGE_VALUES)), &EDGE_VALUES, wb),
                &[],
            ));
            // Accumulator form `xchg [m], al/ax/eax/rax` (implicitly atomic).
            if !explicit_lock {
                ops.push(op(
                    format!("xchg{bits} [m],acc"),
                    asm(|a| match bits {
                        8 => a.xchg(byte_ptr(rsi), al),
                        16 => a.xchg(word_ptr(rsi), ax),
                        32 => a.xchg(dword_ptr(rsi), eax),
                        _ => a.xchg(qword_ptr(rsi), rax),
                    }),
                    None,
                    mem_slot_cases(rng, SI, 16, 48, Some((AX, &EDGE_VALUES)), &EDGE_VALUES, wb),
                    &[],
                ));
            }
        }
        if bits >= 32 {
            // Aliased index register (`r8` is both address index and swapped register; aligned!).
            ops.push(op(
                format!("xchg{bits} [rsi+r8],r8"),
                asm(|a| {
                    if bits == 64 {
                        a.xchg(qword_ptr(rsi + r8), r8)
                    } else {
                        a.xchg(dword_ptr(rsi + r8), r8d)
                    }
                }),
                None,
                {
                    let mut list = Vec::new();
                    for &off in &[0u64, 8, 16] {
                        for &mv in &[0u64, 0x8000_0001, 0xDEAD_BEEF_CAFE_BABE, u64::MAX] {
                            let mut inp = base_input(rng, 64);
                            inp.ptrs = 1 << SI;
                            inp.regs[SI] = 16;
                            inp.regs[X8] = off;
                            put(&mut inp.mem, (16 + off) as usize, wb, mv);
                            list.push(inp);
                        }
                    }
                    list
                },
                &[],
            ));
        }

        // --- LOCK CMPXCHG [m], r (equal & unequal, src==acc, src==idx, flag consumer) ---
        ops.push(op(
            format!("lock cmpxchg{bits} [m],r"),
            asm(|a| {
                let _ = a.lock();
                match bits {
                    8 => a.cmpxchg(byte_ptr(rsi), r8b),
                    16 => a.cmpxchg(word_ptr(rsi), r8w),
                    32 => a.cmpxchg(dword_ptr(rsi), r8d),
                    _ => a.cmpxchg(qword_ptr(rsi), r8),
                }
            }),
            None,
            cmpxchg_mem_cases(rng, bits, false, false),
            &[],
        ));
        ops.push(op(
            format!("lock cmpxchg{bits} [m],acc"),
            asm(|a| {
                let _ = a.lock();
                match bits {
                    8 => a.cmpxchg(byte_ptr(rsi), al),
                    16 => a.cmpxchg(word_ptr(rsi), ax),
                    32 => a.cmpxchg(dword_ptr(rsi), eax),
                    _ => a.cmpxchg(qword_ptr(rsi), rax),
                }
            }),
            None,
            cmpxchg_mem_cases(rng, bits, true, false),
            &[],
        ));
        if bits >= 32 {
            ops.push(op(
                format!("lock cmpxchg{bits} [rsi+r8],r8"),
                asm(|a| {
                    let _ = a.lock();
                    if bits == 64 {
                        a.cmpxchg(qword_ptr(rsi + r8), r8)
                    } else {
                        a.cmpxchg(dword_ptr(rsi + r8), r8d)
                    }
                }),
                None,
                cmpxchg_mem_cases(rng, bits, false, true),
                &[],
            ));
            // Flag consumer sequence after `lock cmpxchg`.
            ops.push(op(
                format!("lock cmpxchg{bits} [m],r+fusion"),
                asm(|a| {
                    let _ = a.lock();
                    if bits == 64 {
                        a.cmpxchg(qword_ptr(rsi), r8)?;
                        a.sete(bl)?;
                        a.cmovne(r9, rax)
                    } else {
                        a.cmpxchg(dword_ptr(rsi), r8d)?;
                        a.sete(bl)?;
                        a.cmovne(r9d, eax)
                    }
                }),
                None,
                cmpxchg_mem_cases(rng, bits, false, false),
                &[],
            ));
        }

        // --- LOCK XADD [m], r (unaliased + src==idx + overflow/carry edge values) ---
        ops.push(op(
            format!("lock xadd{bits} [m],r"),
            asm(|a| {
                let _ = a.lock();
                match bits {
                    8 => a.xadd(byte_ptr(rsi), r8b),
                    16 => a.xadd(word_ptr(rsi), r8w),
                    32 => a.xadd(dword_ptr(rsi), r8d),
                    _ => a.xadd(qword_ptr(rsi), r8),
                }
            }),
            None,
            {
                let mut list =
                    mem_slot_cases(rng, SI, 16, 48, Some((X8, &EDGE_VALUES)), &EDGE_VALUES, wb);
                // Explicit flag-triggering sum pairs: overflow, carry, zero, sign, AF.
                for &(m_val, r_val) in &[
                    (0u64, 0u64),
                    (0x7FFF_FFFF, 1),
                    (0xFFFF_FFFF, 1),
                    (0x8000_0000, 0x8000_0000),
                    (i64::MAX as u64, 1),
                    (u64::MAX, 1),
                    (i64::MIN as u64, i64::MIN as u64),
                    (0x0F, 0x01),
                ] {
                    let mut inp = base_input(rng, 48);
                    inp.ptrs = 1 << SI;
                    inp.regs[SI] = 16;
                    inp.regs[X8] = r_val;
                    put(&mut inp.mem, 16, wb, m_val);
                    list.push(inp);
                }
                list
            },
            &[],
        ));
        if bits >= 32 {
            ops.push(op(
                format!("lock xadd{bits} [rsi+r8],r8"),
                asm(|a| {
                    let _ = a.lock();
                    if bits == 64 {
                        a.xadd(qword_ptr(rsi + r8), r8)
                    } else {
                        a.xadd(dword_ptr(rsi + r8), r8d)
                    }
                }),
                None,
                {
                    let mut list = Vec::new();
                    for &off in &[0u64, 8, 16] {
                        for &mv in &[0u64, 0x7FFF_FFFF, 0xFFFF_FFFF, i64::MAX as u64, u64::MAX] {
                            let mut inp = base_input(rng, 64);
                            inp.ptrs = 1 << SI;
                            inp.regs[SI] = 16;
                            inp.regs[X8] = off;
                            put(&mut inp.mem, (16 + off) as usize, wb, mv);
                            list.push(inp);
                        }
                    }
                    list
                },
                &[],
            ));
        }
    }
    ops
}

#[test]
fn exchange_and_atomics_unlocked_host_diff() {
    let mut rng = Lcg(0xA70_2297);
    let ops = exchange_atomics_unlocked_ops(&mut rng);
    run_differential(
        "exchange_and_atomics_unlocked_host_diff",
        "hd_atomics_u",
        ops,
        false,
    );
}

#[test]
fn exchange_and_atomics_locked_host_diff() {
    let mut rng = Lcg(0xA70_10CC);
    let ops = exchange_atomics_locked_ops(&mut rng);
    run_differential(
        "exchange_and_atomics_locked_host_diff",
        "hd_atomics_l",
        ops,
        true,
    );
}

// ================================================================================================
// 4. String instructions: REP MOVSB/MOVSQ, REP STOSB/STOSQ, REPE CMPSB, REPNE SCASB
// ================================================================================================

const STR_MEM: usize = 512;

fn step_offset(start: usize, elem: usize, elem_size: usize, df: bool) -> usize {
    if df {
        start - elem * elem_size
    } else {
        start + elem * elem_size
    }
}

fn movs_cases(rng: &mut Lcg, elem_size: usize, fixed_df: Option<bool>) -> Vec<Input> {
    let counts: &[u64] = if elem_size == 8 {
        &[0, 1, 2, 3, 7, 8, 9, 16]
    } else {
        &[0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 32]
    };
    let gaps: &[i64] = &[-64, -8, -4, -1, 0, 1, 4, 8, 64];
    let dfs: &[bool] = match fixed_df {
        Some(d) => {
            if d {
                &[true]
            } else {
                &[false]
            }
        }
        None => &[false, true],
    };
    let mut out = Vec::new();
    for &df in dfs {
        for &count in counts {
            for &gap in gaps {
                // Keep RCX=0 coverage complete and thin non-edge combos to stay fast.
                if count > 2 && !matches!(gap, -64 | -4 | -1 | 0 | 1 | 8 | 64) {
                    continue;
                }
                let mut inp = base_input(rng, STR_MEM);
                inp.df = if fixed_df.is_some() { !df } else { df };
                let src = (256 - gap / 2) as u64;
                let dst = (src as i64 + gap) as u64;
                inp.ptrs = (1 << SI) | (1 << DI);
                inp.regs[SI] = src;
                inp.regs[DI] = dst;
                inp.regs[CX] = count;
                inp.flags = [count == 0; 6];
                out.push(inp);
            }
        }
    }
    out
}

fn stos_cases(rng: &mut Lcg, elem_size: usize, fixed_df: Option<bool>) -> Vec<Input> {
    let counts: &[u64] = if elem_size == 8 {
        &[0, 1, 2, 3, 7, 8, 9, 16, 20]
    } else {
        &[0, 1, 2, 3, 7, 8, 9, 16, 17, 33]
    };
    // Exercise zero-splat, repeated-byte splat, and non-splat multi-byte fill loops!
    let values: &[u64] = &[
        0,
        0xA5A5_A5A5_A5A5_A5A5,
        u64::MAX,
        0x0123_4567_89AB_CDEF,
        0x8000_0000_0000_0001,
    ];
    let dfs: &[bool] = match fixed_df {
        Some(true) => &[true],
        Some(false) => &[false],
        None => &[false, true],
    };
    let mut out = Vec::new();
    for &df in dfs {
        for &count in counts {
            for (vi, &val) in values.iter().enumerate() {
                if elem_size == 1 && vi >= 3 {
                    continue;
                }
                let mut inp = base_input(rng, STR_MEM);
                inp.df = if fixed_df.is_some() { !df } else { df };
                inp.ptrs = 1 << DI;
                inp.regs[DI] = 256;
                inp.regs[CX] = count;
                inp.regs[AX] = val;
                inp.flags = [vi % 2 == 1; 6];
                out.push(inp);
            }
        }
    }
    out
}

fn cmpsb_cases(rng: &mut Lcg, fixed_df: Option<bool>) -> Vec<Input> {
    let dfs: &[bool] = match fixed_df {
        Some(true) => &[true],
        Some(false) => &[false],
        None => &[false, true],
    };
    // Signed/unsigned mismatch byte pairs exercising CF, OF, SF, AF, PF, ZF.
    let diff_pairs: [(u8, u8); 5] = [
        (0x00, 0xFF),
        (0x7F, 0x80),
        (0x80, 0x7F),
        (0x10, 0x0F),
        (0x42, 0x41),
    ];
    let mut out = Vec::new();
    for &df in dfs {
        // 1. RCX == 0 no-op: preserve incoming flags (both all-false and all-true, ZF=0 & ZF=1!).
        for flags in [
            [false; 6],
            [true; 6],
            [true, false, true, false, true, false],
            [false, true, false, true, false, true],
        ] {
            let mut inp = base_input(rng, STR_MEM);
            inp.df = if fixed_df.is_some() { !df } else { df };
            inp.ptrs = (1 << SI) | (1 << DI);
            inp.regs[SI] = 200;
            inp.regs[DI] = 300;
            inp.regs[CX] = 0;
            inp.flags = flags;
            out.push(inp);
        }

        // 2. Non-zero counts: all equal, mismatch at first / mid / last byte.
        for &count in &[1u64, 2, 5, 16, 33] {
            let n = count as usize;
            // All equal.
            {
                let mut inp = base_input(rng, STR_MEM);
                inp.df = if fixed_df.is_some() { !df } else { df };
                inp.ptrs = (1 << SI) | (1 << DI);
                let src = 160usize;
                let dst = 320usize;
                inp.regs[SI] = src as u64;
                inp.regs[DI] = dst as u64;
                inp.regs[CX] = count;
                for i in 0..n {
                    let b = inp.mem[step_offset(src, i, 1, df)];
                    inp.mem[step_offset(dst, i, 1, df)] = b;
                }
                inp.flags = [false; 6];
                out.push(inp);
            }
            // Mismatch at index 0, middle, and last (n - 1).
            for (pi, &stop_at) in [0usize, n / 2, n - 1].iter().enumerate() {
                let (sb, db) = diff_pairs[(n + pi) % diff_pairs.len()];
                let mut inp = base_input(rng, STR_MEM);
                inp.df = if fixed_df.is_some() { !df } else { df };
                inp.ptrs = (1 << SI) | (1 << DI);
                let src = 160usize;
                let dst = 320usize;
                inp.regs[SI] = src as u64;
                inp.regs[DI] = dst as u64;
                inp.regs[CX] = count;
                for i in 0..n {
                    let s_pos = step_offset(src, i, 1, df);
                    let d_pos = step_offset(dst, i, 1, df);
                    if i == stop_at {
                        inp.mem[s_pos] = sb;
                        inp.mem[d_pos] = db;
                    } else {
                        let b = inp.mem[s_pos];
                        inp.mem[d_pos] = b;
                    }
                }
                inp.flags = [true; 6];
                out.push(inp);
            }
        }

        // 3. Overlapping buffers (`gap = 0, +1, -1`).
        for &gap in &[0i64, 1, -1] {
            let mut inp = base_input(rng, STR_MEM);
            inp.df = if fixed_df.is_some() { !df } else { df };
            inp.ptrs = (1 << SI) | (1 << DI);
            inp.regs[SI] = 256;
            inp.regs[DI] = (256 + gap) as u64;
            inp.regs[CX] = 12;
            out.push(inp);
        }
    }
    out
}

fn scasb_cases(rng: &mut Lcg, fixed_df: Option<bool>) -> Vec<Input> {
    let dfs: &[bool] = match fixed_df {
        Some(true) => &[true],
        Some(false) => &[false],
        None => &[false, true],
    };
    let needle_pairs: [(u8, u8); 4] = [(0x00, 0xFF), (0x7F, 0x80), (0x80, 0x7F), (0x0F, 0x10)];
    let mut out = Vec::new();
    for &df in dfs {
        // 1. RCX == 0 no-op: preserve incoming flags verbatim.
        for flags in [
            [false; 6],
            [true; 6],
            [true, false, true, false, true, false],
            [false, true, false, true, false, true],
        ] {
            let mut inp = base_input(rng, STR_MEM);
            inp.df = if fixed_df.is_some() { !df } else { df };
            inp.ptrs = 1 << DI;
            inp.regs[DI] = 256;
            inp.regs[CX] = 0;
            inp.regs[AX] = 0xDEAD_BEEF_CAFE_0042;
            inp.flags = flags;
            out.push(inp);
        }

        // 2. Non-zero counts: match at index 0, mid, last, and no match anywhere.
        for &count in &[1u64, 2, 5, 16, 33] {
            let n = count as usize;
            for (vi, stop_at) in [Some(0usize), Some(n / 2), Some(n - 1), None]
                .into_iter()
                .enumerate()
            {
                let (needle, other) = needle_pairs[(n + vi) % needle_pairs.len()];
                let mut inp = base_input(rng, STR_MEM);
                inp.df = if fixed_df.is_some() { !df } else { df };
                inp.ptrs = 1 << DI;
                let dst = 256usize;
                inp.regs[DI] = dst as u64;
                inp.regs[CX] = count;
                inp.regs[AX] = (rng.next() & !0xFF) | u64::from(needle);
                for i in 0..n {
                    let pos = step_offset(dst, i, 1, df);
                    inp.mem[pos] = if stop_at == Some(i) { needle } else { other };
                }
                inp.flags = [vi % 2 == 0; 6];
                out.push(inp);
            }
        }
    }
    out
}

fn string_rep_ops(rng: &mut Lcg) -> Vec<Op> {
    // Dynamic-DF forms (exercises runtime DF=0 and DF=1 from entry RFLAGS).
    let mut ops = vec![
        op(
            "rep movsb",
            asm(|a| a.rep().movsb()),
            None,
            movs_cases(rng, 1, None),
            &[],
        ),
        op(
            "rep movsq",
            asm(|a| a.rep().movsq()),
            None,
            movs_cases(rng, 8, None),
            &[],
        ),
        op(
            "rep stosb",
            asm(|a| a.rep().stosb()),
            None,
            stos_cases(rng, 1, None),
            &[],
        ),
        op(
            "rep stosq",
            asm(|a| a.rep().stosq()),
            None,
            stos_cases(rng, 8, None),
            &[],
        ),
        op(
            "repe cmpsb",
            asm(|a| a.repe().cmpsb()),
            None,
            cmpsb_cases(rng, None),
            &[],
        ),
        op(
            "repne scasb",
            asm(|a| a.repne().scasb()),
            None,
            scasb_cases(rng, None),
            &[],
        ),
    ];

    // Explicit `cld` (DF=0) and `std` (DF=1) forms.
    for (df_name, df) in [("cld", false), ("std", true)] {
        ops.push(op(
            format!("{df_name}; rep movsb"),
            asm(|a| {
                if df {
                    a.std()?;
                } else {
                    a.cld()?;
                }
                a.rep().movsb()
            }),
            None,
            movs_cases(rng, 1, Some(df)),
            &[],
        ));
        ops.push(op(
            format!("{df_name}; rep movsq"),
            asm(|a| {
                if df {
                    a.std()?;
                } else {
                    a.cld()?;
                }
                a.rep().movsq()
            }),
            None,
            movs_cases(rng, 8, Some(df)),
            &[],
        ));
        ops.push(op(
            format!("{df_name}; rep stosb"),
            asm(|a| {
                if df {
                    a.std()?;
                } else {
                    a.cld()?;
                }
                a.rep().stosb()
            }),
            None,
            stos_cases(rng, 1, Some(df)),
            &[],
        ));
        ops.push(op(
            format!("{df_name}; rep stosq"),
            asm(|a| {
                if df {
                    a.std()?;
                } else {
                    a.cld()?;
                }
                a.rep().stosq()
            }),
            None,
            stos_cases(rng, 8, Some(df)),
            &[],
        ));
        ops.push(op(
            format!("{df_name}; repe cmpsb"),
            asm(|a| {
                if df {
                    a.std()?;
                } else {
                    a.cld()?;
                }
                a.repe().cmpsb()
            }),
            None,
            cmpsb_cases(rng, Some(df)),
            &[],
        ));
        ops.push(op(
            format!("{df_name}; repne scasb"),
            asm(|a| {
                if df {
                    a.std()?;
                } else {
                    a.cld()?;
                }
                a.repne().scasb()
            }),
            None,
            scasb_cases(rng, Some(df)),
            &[],
        ));
    }

    // Compile-time constant bulk fast paths in `string_ops.rs`:
    // static zero-fill (`xor eax, eax; rep stosq`), static non-splat (`mov rax, imm; rep stosq`),
    // static count (`mov ecx, 0/8; rep movsq`), and flag consumers after `repe cmpsb`/`repne scasb`.
    ops.push(op(
        "xor eax,eax; rep stosq",
        asm(|a| {
            a.xor(eax, eax)?;
            a.rep().stosq()
        }),
        None,
        stos_cases(rng, 8, None),
        // `xor eax, eax` leaves AF undefined, and `rep stosq` does not modify flags.
        &[AF],
    ));
    ops.push(op(
        "mov rax,nonsplat; rep stosq",
        asm(|a| {
            a.mov(rax, 0x0123_4567_89AB_CDEFu64)?;
            a.rep().stosq()
        }),
        None,
        stos_cases(rng, 8, None),
        &[],
    ));
    ops.push(op(
        "mov ecx,0; rep movsq",
        asm(|a| {
            a.mov(ecx, 0)?;
            a.rep().movsq()
        }),
        None,
        movs_cases(rng, 8, None),
        &[],
    ));
    ops.push(op(
        "mov ecx,8; rep movsq",
        asm(|a| {
            a.mov(ecx, 8)?;
            a.rep().movsq()
        }),
        None,
        movs_cases(rng, 8, None),
        &[],
    ));
    ops.push(op(
        "repe cmpsb+setcc",
        asm(|a| {
            a.repe().cmpsb()?;
            a.sete(al)?;
            a.setb(ah)?;
            a.setl(bl)
        }),
        None,
        cmpsb_cases(rng, None),
        &[],
    ));
    ops.push(op(
        "repne scasb+setcc",
        asm(|a| {
            a.repne().scasb()?;
            a.sete(bl)?;
            a.setb(bh)?;
            a.setl(dl)
        }),
        None,
        scasb_cases(rng, None),
        &[],
    ));

    ops
}

#[test]
fn string_rep_ops_host_diff() {
    let mut rng = Lcg(0x57A_2297);
    let ops = string_rep_ops(&mut rng);
    run_differential("string_rep_ops_host_diff", "hd_str_rep", ops, false);
}
