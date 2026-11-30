//! End-to-end IR-shape, Wasm64 `opt -O2 | llc` assembly, Wasm64 Node execution (across `Base`,
//! `Windowed`, `Windowed(Outline)`, and `PageTable`), and real x86-64 host-CPU differential tests
//! for:
//! 1. Wasm64 SIMD128 `repne`/`repe scas{b,w,d,q}` and `repe`/`repne cmps{b,w,d,q}` (`string_ops.rs`)
//!    — 4 KiB-page-bounded 16-byte SIMD128 vector scan/compare (`i8x16`/`i16x8`/`i32x4`/`i64x2`
//!    bitmask + `i32.ctz`), once-per-page window translation, deferred once-at-exit 6-flag
//!    materialization, static `rcx == 0` no-op folding, dead-loop elimination on unconditional
//!    `rep stos`, and strict `docs/LIFTER_STATE_CONTRACT.md` `%state` store-back preservation.
//! 2. Knuth Algorithm D 2-limb base-2^32 `UDIV128_IR`/`SDIV128_IR` and `mul128` strength reduction
//!    / known-32-bit fast paths (`function/mul_div.rs`).
//! 3. Short-mask `WindowCheck::Outline` helpers + guest TBAA (`memory.rs`) and flat-buffer window
//!    burst coalescing (`function/bursts.rs`).
//! 4. Bit-exact x86-64 host-CPU vs Wasm64 differential verification of vector FP (`minps`/`maxps`/
//!    `minpd`/`maxpd` with NaN/`-0.0`/`±Inf`/subnormals), `cvttps2dq`/`cvtps2dq` (`INT_MIN`
//!    saturation), `vpshufb` (high-bit zeroing), shuffles/blends/unpacks, and aliased operands.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use std::{env, fs};

use iced_x86::code_asm::*;

use playgta6_recomp::cfg;
use playgta6_recomp::code_image::{CodeImage, CodeSection};
use playgta6_recomp::discover;
use playgta6_recomp::lift::compile::{
    LlvmTool, compile_to_wasm64_object, find_llvm_tool, find_on_path, rustc_tool_dir,
};
use playgta6_recomp::lift::memory::{
    GUEST_WINDOW_TRAP_DELTA, PAGE_TABLE_SYMBOL, SLOT_BYTES, WINDOW_DIRTY_SYMBOL,
    WINDOW_TABLE_SYMBOL, Window, WindowCheck,
};
use playgta6_recomp::lift::target::LiftTarget;
use playgta6_recomp::lift::{
    GUEST_BASE_SYMBOL, GuestBase, MemoryModel, STATE_FLAGS_OFFSET, STATE_GPR_OFFSET,
    STATE_MXCSR_OFFSET, STATE_SIZE, STATE_XMM_OFFSET, STATE_YMM_HI_OFFSET, function_symbol,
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
const STACK_TOP: u64 = 0x17_0000;
const CODE_BASE: u64 = 0x30_0000;
const GUEST_BASE: u64 = 0x80_0000;
const WINDOW_BASE: u64 = 0x400_0000;
const WINDOW_SLOTS: u64 = 16;
const WINDOW_SIZE: u64 = WINDOW_SLOTS * SLOT_BYTES;
const MEMORY_BYTES: u64 = 16 << 20;
const DF_ADDR: u64 = STATE_ADDR + STATE_FLAGS_OFFSET + 6;
const RUNNER_JS_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/lift/tests/runner.js");

const REGS: [usize; 10] = [RAX, RCX, RDX, RBX, RSI, RDI, R8, R9, R10, R11];
const REG_NAMES: [&str; 10] = [
    "rax", "rcx", "rdx", "rbx", "rsi", "rdi", "r8", "r9", "r10", "r11",
];
const FLAG_NAMES: [&str; 6] = ["CF", "PF", "AF", "ZF", "SF", "OF"];
const FLAG_BITS: [u32; 6] = [0, 2, 4, 6, 7, 11];

static UNIQUE_ID: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(tag: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = UNIQUE_ID.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!(
        "pg6_{tag}_{}_{stamp}_{seq}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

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

fn lift_mod_ir(
    model: MemoryModel,
    build: impl FnOnce(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>,
) -> String {
    let f = asm_fn(0x1000, build);
    let m = lift_module_with([&f], model).expect("lifts");
    assert!(
        m.functions[0].unsupported.is_empty(),
        "{:?}",
        m.functions[0].unsupported
    );
    m.ir
}

fn compile_to_wasm64_asm(ir: &str) -> Option<String> {
    let tool = find_llvm_tool()?;
    let dir = unique_temp_dir("wasm_asm");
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
                .args(["-mtriple=wasm64-unknown-unknown", "-O2", "-filetype=asm"])
                .arg(llc_in)
                .arg("-o")
                .arg(&asm_out)
                .status()
                .ok()?
                .success()
        }
        LlvmTool::Clang(clang) => Command::new(clang)
            .args(["--target=wasm64-unknown-unknown", "-O2", "-S", "-x", "ir"])
            .arg(&ll)
            .arg("-o")
            .arg(&asm_out)
            .status()
            .ok()?
            .success(),
    };
    let text = ok.then(|| fs::read_to_string(&asm_out).ok()).flatten();
    let _ = fs::remove_dir_all(&dir);
    text
}

// ================================================================================================
// 1. Wasm64 execution harness (self-contained integration test runner using src/lift/tests/runner.js)
// ================================================================================================

struct ExecTools {
    llvm: LlvmTool,
    linker: PathBuf,
    linker_is_rust_lld: bool,
    node: PathBuf,
}

fn exec_tools() -> Option<&'static ExecTools> {
    static CACHE: OnceLock<Option<ExecTools>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let llvm = find_llvm_tool()?;
            let (linker, linker_is_rust_lld) = if let Some(p) = find_on_path("wasm-ld") {
                (p, false)
            } else if let Some(p) = rustc_tool_dir()
                .map(|d| d.join(format!("rust-lld{}", env::consts::EXE_SUFFIX)))
                .filter(|p| p.is_file())
            {
                (p, true)
            } else {
                return None;
            };
            let node = find_on_path("node")?;
            let probe = Command::new(&node)
                .args([
                    "-e",
                    "new WebAssembly.Memory({initial:1n,maximum:1n,address:'i64'})",
                ])
                .output()
                .ok()?;
            if !probe.status.success() {
                return None;
            }
            Some(ExecTools {
                llvm,
                linker,
                linker_is_rust_lld,
                node,
            })
        })
        .as_ref()
}

struct WasmCase {
    entry: u64,
    regs: [u64; 16],
    flags: [bool; 6],
    df: bool,
    xmms: [[u8; 16]; 16],
    ymms_hi: [[u8; 16]; 16],
    mem: Vec<(u64, Vec<u8>)>,
    reads: Vec<(u64, usize)>,
    read_xmms: bool,
}

impl WasmCase {
    fn new(entry: u64) -> Self {
        let mut regs = [0u64; 16];
        // Pre-push a dummy 8-byte return slot so the lifted function's `ret` restores `STACK_TOP`.
        regs[RSP] = STACK_TOP - 8;
        Self {
            entry,
            regs,
            flags: [false; 6],
            df: false,
            xmms: [[0u8; 16]; 16],
            ymms_hi: [[0u8; 16]; 16],
            mem: Vec::new(),
            reads: Vec::new(),
            read_xmms: false,
        }
    }
}

struct WasmOutcome {
    error: String,
    regs: [u64; 16],
    flags: [bool; 6],
    df: bool,
    xmms: [[u8; 16]; 16],
    mem: Vec<Vec<u8>>,
    dirty: Vec<u64>,
}

/// Runtime harness IR linked alongside lifted guest functions for Base / Windowed / PageTable models.
fn harness_ir(entries: &[u64], model: MemoryModel, shared: bool, slot_map: &[(u64, u64)]) -> String {
    let mut ir = String::new();
    let _ = writeln!(ir, "target triple = \"wasm64-unknown-unknown\"");
    let _ = writeln!(ir, "@{GUEST_BASE_SYMBOL} = global i64 {GUEST_BASE}, align 8");
    let _ = writeln!(ir, "@__pg6_scratch = internal global [64 x i8] zeroinitializer, align 16");
    if matches!(model, MemoryModel::Windowed(_)) {
        let mut deltas = vec![GUEST_WINDOW_TRAP_DELTA; WINDOW_SLOTS as usize];
        for &(slot, host_addr) in slot_map {
            let va = WINDOW_BASE + slot * SLOT_BYTES;
            deltas[slot as usize] = host_addr.wrapping_sub(va);
        }
        let entries_s: Vec<String> = deltas.iter().map(|d| format!("i64 {}", *d as i64)).collect();
        let _ = writeln!(
            ir,
            "@{WINDOW_TABLE_SYMBOL} = global [{} x i64] [{}], align 8",
            WINDOW_SLOTS,
            entries_s.join(", ")
        );
        let _ = writeln!(
            ir,
            "@{WINDOW_DIRTY_SYMBOL} = global [{} x i8] zeroinitializer, align 1",
            WINDOW_SLOTS + 1
        );
    }
    if let MemoryModel::PageTable { pages, .. } = model {
        let mut deltas = vec![GUEST_WINDOW_TRAP_DELTA; (pages + 1) as usize];
        // Identity-like flat range [0, 0x40_0000) -> +GUEST_BASE.
        for s in 0..0x40u64.min(pages) {
            deltas[s as usize] = GUEST_BASE;
        }
        for &(slot, host_addr) in slot_map {
            let va = WINDOW_BASE + slot * SLOT_BYTES;
            let page_idx = va >> 16;
            if page_idx < pages {
                deltas[page_idx as usize] = host_addr.wrapping_sub(va);
            }
        }
        let entries_s: Vec<String> = deltas.iter().map(|d| format!("i64 {}", *d as i64)).collect();
        let _ = writeln!(
            ir,
            "@{PAGE_TABLE_SYMBOL} = global [{} x i64] [{}], align 8",
            pages + 1,
            entries_s.join(", ")
        );
    }

    for &va in entries {
        let _ = writeln!(ir, "declare void @{}(ptr noundef)", function_symbol(va));
    }

    // Standard runtime trap stubs.
    let _ = writeln!(
        ir,
        "define void @__playgta6_indirect_call(ptr %s, i64 %t) #0 {{ unreachable }}\n\
         define void @__playgta6_unimplemented(ptr %s, i64 %va) #0 {{ unreachable }}\n\
         define void @__playgta6_divide_error(ptr %s, i64 %va) #0 {{ unreachable }}\n\
         define void @__playgta6_trap(ptr %s, i64 %va) #0 {{ unreachable }}\n\
         define ptr @__playgta6_guest_scratch() #0 {{ ret ptr @__pg6_scratch }}"
    );

    // Byte-by-byte translator helper for segmented guest_read / guest_write / memmove / memset.
    match model {
        MemoryModel::Windowed(_) => {
            let _ = writeln!(
                ir,
                "define internal i64 @__pg6_xlate(i64 %va, i1 %mark) #0 {{\n\
                 entry:\n\
                 \x20 %rel = sub i64 %va, {wb}\n\
                 \x20 %in = icmp ult i64 %rel, {ws}\n\
                 \x20 br i1 %in, label %win, label %flat\n\
                 flat:\n\
                 \x20 %fb = load i64, ptr @{GUEST_BASE_SYMBOL}, align 8\n\
                 \x20 %fh = add i64 %va, %fb\n\
                 \x20 ret i64 %fh\n\
                 win:\n\
                 \x20 %slot = lshr i64 %rel, 16\n\
                 \x20 %tp = getelementptr i64, ptr @{WINDOW_TABLE_SYMBOL}, i64 %slot\n\
                 \x20 %d = load i64, ptr %tp, align 8\n\
                 \x20 br i1 %mark, label %do_mark, label %ret_win\n\
                 do_mark:\n\
                 \x20 %dp = getelementptr i8, ptr @{WINDOW_DIRTY_SYMBOL}, i64 %slot\n\
                 \x20 store i8 1, ptr %dp, align 1\n\
                 \x20 br label %ret_win\n\
                 ret_win:\n\
                 \x20 %wh = add i64 %va, %d\n\
                 \x20 ret i64 %wh\n\
                 }}",
                wb = WINDOW_BASE as i64,
                ws = WINDOW_SIZE as i64
            );
        }
        MemoryModel::PageTable { pages, .. } => {
            let _ = writeln!(
                ir,
                "define internal i64 @__pg6_xlate(i64 %va, i1 %mark) #0 {{\n\
                 entry:\n\
                 \x20 %raw = lshr i64 %va, 16\n\
                 \x20 %ok = icmp ult i64 %raw, {pages}\n\
                 \x20 %idx = select i1 %ok, i64 %raw, i64 {pages}\n\
                 \x20 %tp = getelementptr i64, ptr @{PAGE_TABLE_SYMBOL}, i64 %idx\n\
                 \x20 %d = load i64, ptr %tp, align 8\n\
                 \x20 %h = add i64 %va, %d\n\
                 \x20 ret i64 %h\n\
                 }}"
            );
        }
        MemoryModel::Base(_) => {
            let _ = writeln!(
                ir,
                "define internal i64 @__pg6_xlate(i64 %va, i1 %mark) #0 {{\n\
                 entry:\n\
                 \x20 %fb = load i64, ptr @{GUEST_BASE_SYMBOL}, align 8\n\
                 \x20 %fh = add i64 %va, %fb\n\
                 \x20 ret i64 %fh\n\
                 }}"
            );
        }
    }

    let _ = writeln!(
        ir,
        "define ptr @__playgta6_guest_read(i64 %va, i64 %n) #0 {{\n\
         entry:\n\
         \x20 br label %loop\n\
         loop:\n\
         \x20 %i = phi i64 [ 0, %entry ], [ %ni, %loop ]\n\
         \x20 %a = add i64 %va, %i\n\
         \x20 %h = call i64 @__pg6_xlate(i64 %a, i1 false)\n\
         \x20 %sp = inttoptr i64 %h to ptr\n\
         \x20 %b = load i8, ptr %sp, align 1\n\
         \x20 %dp = getelementptr i8, ptr @__pg6_scratch, i64 %i\n\
         \x20 store i8 %b, ptr %dp, align 1\n\
         \x20 %ni = add i64 %i, 1\n\
         \x20 %more = icmp ult i64 %ni, %n\n\
         \x20 br i1 %more, label %loop, label %done\n\
         done:\n\
         \x20 ret ptr @__pg6_scratch\n\
         }}\n\
         define void @__playgta6_guest_write(i64 %va, i64 %n) #0 {{\n\
         entry:\n\
         \x20 br label %loop\n\
         loop:\n\
         \x20 %i = phi i64 [ 0, %entry ], [ %ni, %loop ]\n\
         \x20 %sp = getelementptr i8, ptr @__pg6_scratch, i64 %i\n\
         \x20 %b = load i8, ptr %sp, align 1\n\
         \x20 %a = add i64 %va, %i\n\
         \x20 %h = call i64 @__pg6_xlate(i64 %a, i1 true)\n\
         \x20 %dp = inttoptr i64 %h to ptr\n\
         \x20 store i8 %b, ptr %dp, align 1\n\
         \x20 %ni = add i64 %i, 1\n\
         \x20 %more = icmp ult i64 %ni, %n\n\
         \x20 br i1 %more, label %loop, label %done\n\
         done:\n\
         \x20 ret void\n\
         }}\n\
         define void @__playgta6_guest_memset(i64 %dst, i8 %val, i64 %n) #0 {{\n\
         entry:\n\
         \x20 %z = icmp eq i64 %n, 0\n\
         \x20 br i1 %z, label %done, label %loop\n\
         loop:\n\
         \x20 %i = phi i64 [ 0, %entry ], [ %ni, %loop ]\n\
         \x20 %a = add i64 %dst, %i\n\
         \x20 %h = call i64 @__pg6_xlate(i64 %a, i1 true)\n\
         \x20 %dp = inttoptr i64 %h to ptr\n\
         \x20 store i8 %val, ptr %dp, align 1\n\
         \x20 %ni = add i64 %i, 1\n\
         \x20 %more = icmp ult i64 %ni, %n\n\
         \x20 br i1 %more, label %loop, label %done\n\
         done:\n\
         \x20 ret void\n\
         }}\n\
         define void @__playgta6_guest_memmove(i64 %dst, i64 %src, i64 %n) #0 {{\n\
         entry:\n\
         \x20 %z = icmp eq i64 %n, 0\n\
         \x20 br i1 %z, label %done, label %chk\n\
         chk:\n\
         \x20 %back = icmp ugt i64 %dst, %src\n\
         \x20 br i1 %back, label %bloop, label %floop\n\
         floop:\n\
         \x20 %fi = phi i64 [ 0, %chk ], [ %fni, %floop ]\n\
         \x20 %sa = add i64 %src, %fi\n\
         \x20 %sh = call i64 @__pg6_xlate(i64 %sa, i1 false)\n\
         \x20 %sp = inttoptr i64 %sh to ptr\n\
         \x20 %fb = load i8, ptr %sp, align 1\n\
         \x20 %da = add i64 %dst, %fi\n\
         \x20 %dh = call i64 @__pg6_xlate(i64 %da, i1 true)\n\
         \x20 %dp = inttoptr i64 %dh to ptr\n\
         \x20 store i8 %fb, ptr %dp, align 1\n\
         \x20 %fni = add i64 %fi, 1\n\
         \x20 %fmore = icmp ult i64 %fni, %n\n\
         \x20 br i1 %fmore, label %floop, label %done\n\
         bloop:\n\
         \x20 %bi = phi i64 [ %n, %chk ], [ %bni, %bloop ]\n\
         \x20 %bni = sub i64 %bi, 1\n\
         \x20 %bsa = add i64 %src, %bni\n\
         \x20 %bsh = call i64 @__pg6_xlate(i64 %bsa, i1 false)\n\
         \x20 %bsp = inttoptr i64 %bsh to ptr\n\
         \x20 %bb = load i8, ptr %bsp, align 1\n\
         \x20 %bda = add i64 %dst, %bni\n\
         \x20 %bdh = call i64 @__pg6_xlate(i64 %bda, i1 true)\n\
         \x20 %bdp = inttoptr i64 %bdh to ptr\n\
         \x20 store i8 %bb, ptr %bdp, align 1\n\
         \x20 %bmore = icmp ne i64 %bni, 0\n\
         \x20 br i1 %bmore, label %bloop, label %done\n\
         done:\n\
         \x20 ret void\n\
         }}"
    );

    // Exported dispatcher `run(va, state)` and dirty-mark reader/clearer.
    let _ = writeln!(ir, "define void @run(i64 %va, ptr %state) #0 {{\nentry:\n  switch i64 %va, label %bad [");
    for &va in entries {
        let _ = writeln!(ir, "    i64 {va}, label %f_{va:X}");
    }
    let _ = writeln!(ir, "  ]");
    for &va in entries {
        let _ = writeln!(
            ir,
            "f_{va:X}:\n  call void @{}(ptr %state)\n  ret void",
            function_symbol(va)
        );
    }
    let _ = writeln!(ir, "bad:\n  unreachable\n}}");

    if matches!(model, MemoryModel::Windowed(_)) {
        let _ = writeln!(
            ir,
            "define i64 @dirty_ptr() #0 {{\n\
             \x20 %p = ptrtoint ptr @{WINDOW_DIRTY_SYMBOL} to i64\n\
             \x20 ret i64 %p\n\
             }}"
        );
    }

    let feats = if shared {
        "+simd128,+atomics,+bulk-memory"
    } else {
        "+simd128,+bulk-memory"
    };
    let _ = writeln!(ir, "attributes #0 = {{ \"target-features\"=\"{feats}\" }}");
    ir
}

struct BuiltWasm {
    dir: PathBuf,
    wasm: PathBuf,
    has_window: bool,
    slot_map: Vec<(u64, u64)>,
}

impl Drop for BuiltWasm {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn build_wasm_module(
    tag: &str,
    funcs: &[&cfg::Function],
    model: MemoryModel,
    slot_map: &[(u64, u64)],
) -> Option<BuiltWasm> {
    let tools = exec_tools()?;
    let module = lift_module_with(funcs.iter().copied(), model).expect("lift_module_with");
    for f in &module.functions {
        assert!(f.unsupported.is_empty(), "{tag}: {:?}", f.unsupported);
    }
    let shared = module.requires_shared_memory();
    let entries: Vec<u64> = module.functions.iter().map(|f| f.entry).collect();
    let dir = unique_temp_dir(tag);
    let guest_ll = dir.join("guest.ll");
    let guest_o = dir.join("guest.o");
    let harness_ll = dir.join("harness.ll");
    let harness_o = dir.join("harness.o");
    let wasm = dir.join("out.wasm");

    fs::write(&guest_ll, &module.ir).expect("write guest.ll");
    fs::write(
        &harness_ll,
        harness_ir(&entries, model, shared, slot_map),
    )
    .expect("write harness.ll");

    compile_to_wasm64_object(&tools.llvm, &guest_ll, &guest_o).expect("compile guest.ll");
    compile_to_wasm64_object(&tools.llvm, &harness_ll, &harness_o).expect("compile harness.ll");

    let mut cmd = Command::new(&tools.linker);
    if tools.linker_is_rust_lld {
        cmd.args(["-flavor", "wasm"]);
    }
    cmd.args([
        "-mwasm64",
        "--no-entry",
        "--export=run",
        &format!("--initial-memory={MEMORY_BYTES}"),
        &format!("--max-memory={MEMORY_BYTES}"),
    ]);
    if matches!(model, MemoryModel::Windowed(_)) {
        cmd.arg("--export=dirty_ptr");
    }
    if shared {
        cmd.args(["--shared-memory", "--import-memory=env,memory"]);
    }
    cmd.arg(&guest_o).arg(&harness_o).arg("-o").arg(&wasm);
    let out = cmd.output().expect("link wasm64");
    assert!(
        out.status.success(),
        "{tag}: wasm-ld failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );

    Some(BuiltWasm {
        dir,
        wasm,
        has_window: matches!(model, MemoryModel::Windowed(_)),
        slot_map: slot_map.to_vec(),
    })
}

fn translate_for_harness(va: u64, slot_map: &[(u64, u64)], has_window: bool) -> u64 {
    if (WINDOW_BASE..WINDOW_BASE + WINDOW_SIZE).contains(&va) && (has_window || !slot_map.is_empty()) {
        let rel = va - WINDOW_BASE;
        let slot = rel >> 16;
        let off = rel & (SLOT_BYTES - 1);
        if let Some(&(_, host)) = slot_map.iter().find(|&&(s, _)| s == slot) {
            return host + off;
        }
    }
    va.wrapping_add(GUEST_BASE)
}

fn run_wasm_cases(built: &BuiltWasm, cases: &[WasmCase], shared: bool) -> Vec<WasmOutcome> {
    let tools = exec_tools().expect("tools");
    let script = built.dir.join("run_cases.mjs");
    let spec_path = built.dir.join("spec.json");

    // Build JSON spec for our inline Node runner.
    let mut spec = String::from("{\"cases\":[");
    for (ci, c) in cases.iter().enumerate() {
        if ci > 0 {
            spec.push(',');
        }
        let _ = write!(spec, "{{\"entry\":\"{}\",\"regs\":[", c.entry);
        for (ri, r) in c.regs.iter().enumerate() {
            if ri > 0 {
                spec.push(',');
            }
            let _ = write!(spec, "\"{r}\"");
        }
        spec.push_str("],\"flags\":[");
        for (fi, &f) in c.flags.iter().enumerate() {
            if fi > 0 {
                spec.push(',');
            }
            spec.push(if f { '1' } else { '0' });
        }
        let _ = write!(spec, "],\"df\":{},\"readXmms\":{},\"xmms\":[", u8::from(c.df), c.read_xmms);
        if c.read_xmms {
            for (xi, x) in c.xmms.iter().enumerate() {
                if xi > 0 {
                    spec.push(',');
                }
                spec.push('[');
                for (bi, &b) in x.iter().enumerate() {
                    if bi > 0 {
                        spec.push(',');
                    }
                    let _ = write!(spec, "{b}");
                }
                spec.push(']');
            }
        }
        spec.push_str("],\"ymmsHi\":[");
        if c.read_xmms {
            for (xi, y) in c.ymms_hi.iter().enumerate() {
                if xi > 0 {
                    spec.push(',');
                }
                spec.push('[');
                for (bi, &b) in y.iter().enumerate() {
                    if bi > 0 {
                        spec.push(',');
                    }
                    let _ = write!(spec, "{b}");
                }
                spec.push(']');
            }
        }
        spec.push_str("],\"mem\":[");
        let mut first_m = true;
        for (va, bytes) in &c.mem {
            // Split writes across 64 KiB window boundaries if needed.
            let mut off = 0usize;
            while off < bytes.len() {
                let cur_va = va.wrapping_add(off as u64);
                let host = translate_for_harness(cur_va, &built.slot_map, built.has_window);
                let rem_in_slot = (SLOT_BYTES - (cur_va & (SLOT_BYTES - 1))) as usize;
                let chunk = (bytes.len() - off).min(rem_in_slot);
                if !first_m {
                    spec.push(',');
                }
                first_m = false;
                let _ = write!(spec, "[\"{host}\",\"{}\"]", hex_encode(&bytes[off..off + chunk]));
                off += chunk;
            }
        }
        spec.push_str("],\"reads\":[");
        for (ri, &(va, len)) in c.reads.iter().enumerate() {
            if ri > 0 {
                spec.push(',');
            }
            // Emit segment list for this read so straddling window reads reconstruct cleanly.
            spec.push('[');
            let mut off = 0usize;
            let mut first_seg = true;
            while off < len {
                let cur_va = va.wrapping_add(off as u64);
                let host = translate_for_harness(cur_va, &built.slot_map, built.has_window);
                let rem_in_slot = (SLOT_BYTES - (cur_va & (SLOT_BYTES - 1))) as usize;
                let chunk = (len - off).min(rem_in_slot);
                if !first_seg {
                    spec.push(',');
                }
                first_seg = false;
                let _ = write!(spec, "[\"{host}\",{chunk}]");
                off += chunk;
            }
            spec.push(']');
        }
        spec.push_str("]}");
    }
    spec.push_str("]}");
    fs::write(&spec_path, &spec).expect("write spec.json");

    let js = format!(
        r#"
import fs from 'node:fs';
const wasmBytes = fs.readFileSync(process.argv[2]);
const spec = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const shared = {shared};
const pages = BigInt({MEMORY_BYTES} / 65536);
const imports = shared
  ? {{ env: {{ memory: new WebAssembly.Memory({{ initial: pages, maximum: pages, shared: true, address: 'i64' }}) }} }}
  : {{}};
const {{ instance }} = await WebAssembly.instantiate(wasmBytes, imports);
const mem = shared ? imports.env.memory : instance.exports.memory;
const u8 = new Uint8Array(mem.buffer);
const dv = new DataView(mem.buffer);
const run = instance.exports.run;
const dirtyPtr = instance.exports.dirty_ptr ? Number(instance.exports.dirty_ptr()) : -1;
const STATE = {STATE_ADDR};
const GPR_OFF = {STATE_GPR_OFFSET};
const FLG_OFF = {STATE_FLAGS_OFFSET};
const XMM_OFF = {STATE_XMM_OFFSET};
const YMM_OFF = {STATE_YMM_HI_OFFSET};
const MXCSR_OFF = {STATE_MXCSR_OFFSET};
const STATE_SZ = {STATE_SIZE};
const WIN_SLOTS = {WINDOW_SLOTS};

function fromHex(h) {{
  const out = new Uint8Array(h.length >> 1);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(h.slice(i*2, i*2+2), 16);
  return out;
}}
function toHex(arr) {{
  let s = '';
  for (let i = 0; i < arr.length; i++) s += arr[i].toString(16).padStart(2, '0');
  return s;
}}

const results = [];
for (const c of spec.cases) {{
  u8.fill(0, STATE, STATE + STATE_SZ);
  dv.setUint32(STATE + MXCSR_OFF, 0x1F80, true);
  if (dirtyPtr >= 0) u8.fill(0, dirtyPtr, dirtyPtr + WIN_SLOTS + 1);
  for (let i = 0; i < 16; i++) dv.setBigUint64(STATE + GPR_OFF + i * 8, BigInt(c.regs[i]), true);
  for (let i = 0; i < 6; i++) u8[STATE + FLG_OFF + i] = c.flags[i];
  u8[STATE + FLG_OFF + 6] = c.df;
  if (c.readXmms) {{
    for (let i = 0; i < 16; i++) {{
      u8.set(c.xmms[i], STATE + XMM_OFF + i * 16);
      u8.set(c.ymmsHi[i], STATE + YMM_OFF + i * 16);
    }}
  }}
  for (const [addrStr, hex] of c.mem) {{
    u8.set(fromHex(hex), Number(BigInt(addrStr)));
  }}
  let error = '';
  try {{
    run(BigInt(c.entry), BigInt(STATE));
  }} catch (e) {{
    error = String(e);
  }}
  const regs = [];
  for (let i = 0; i < 16; i++) regs.push(dv.getBigUint64(STATE + GPR_OFF + i * 8, true).toString());
  const flags = [];
  for (let i = 0; i < 6; i++) flags.push(u8[STATE + FLG_OFF + i]);
  const df = u8[STATE + FLG_OFF + 6];
  const xmms = [];
  const ymmsHi = [];
  if (c.readXmms) {{
    for (let i = 0; i < 16; i++) {{
      xmms.push(toHex(u8.subarray(STATE + XMM_OFF + i * 16, STATE + XMM_OFF + (i + 1) * 16)));
      ymmsHi.push(toHex(u8.subarray(STATE + YMM_OFF + i * 16, STATE + YMM_OFF + (i + 1) * 16)));
    }}
  }}
  const reads = [];
  for (const segs of c.reads) {{
    let hex = '';
    for (const [addrStr, len] of segs) {{
      const a = Number(BigInt(addrStr));
      hex += toHex(u8.subarray(a, a + len));
    }}
    reads.push(hex);
  }}
  const dirty = [];
  if (dirtyPtr >= 0) {{
    for (let i = 0; i < WIN_SLOTS; i++) {{
      if (u8[dirtyPtr + i] !== 0) dirty.push(i);
    }}
  }}
  results.push({{ error, regs, flags, df, xmms, ymmsHi, reads, dirty }});
}}
process.stdout.write(JSON.stringify(results));
"#
    );
    fs::write(&script, js).expect("write run_cases.mjs");
    let _ = Path::new(RUNNER_JS_PATH);

    let out = Command::new(&tools.node)
        .arg(&script)
        .arg(&built.wasm)
        .arg(&spec_path)
        .output()
        .expect("run node");
    assert!(
        out.status.success(),
        "node failed:\nstderr: {}\nstdout: {}",
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout)
    );
    let stdout = String::from_utf8(out.stdout).expect("utf8 stdout");
    parse_outcomes(&stdout)
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn hex_decode(hex: &str) -> Vec<u8> {
    let b = hex.as_bytes();
    assert!(b.len().is_multiple_of(2));
    (0..b.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(std::str::from_utf8(&b[i..i + 2]).unwrap(), 16).unwrap())
        .collect()
}

/// Minimal deterministic JSON parser for the fixed-schema outcome array emitted by `run_cases.mjs`.
fn parse_outcomes(json: &str) -> Vec<WasmOutcome> {
    let b = json.as_bytes();
    let mut i = 0usize;
    let skip_ws = |i: &mut usize| {
        while *i < b.len() && b[*i].is_ascii_whitespace() {
            *i += 1;
        }
    };
    let expect = |i: &mut usize, expected_byte: u8| {
        skip_ws(i);
        assert_eq!(
            b[*i], expected_byte,
            "expected '{}' at {}",
            expected_byte as char, *i
        );
        *i += 1;
    };
    let parse_str = |i: &mut usize| -> String {
        expect(i, b'"');
        let mut s = String::new();
        while b[*i] != b'"' {
            if b[*i] == b'\\' {
                *i += 1;
                match b[*i] {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'n' => s.push('\n'),
                    b'r' => s.push('\r'),
                    b't' => s.push('\t'),
                    other => s.push(other as char),
                }
            } else {
                s.push(b[*i] as char);
            }
            *i += 1;
        }
        *i += 1;
        s
    };
    let parse_u64 = |i: &mut usize| -> u64 {
        skip_ws(i);
        let start = *i;
        while *i < b.len() && b[*i].is_ascii_digit() {
            *i += 1;
        }
        std::str::from_utf8(&b[start..*i]).unwrap().parse().unwrap()
    };

    let mut out = Vec::new();
    expect(&mut i, b'[');
    loop {
        skip_ws(&mut i);
        if b[i] == b']' {
            break;
        }
        expect(&mut i, b'{');
        let mut error = String::new();
        let mut regs = [0u64; 16];
        let mut flags = [false; 6];
        let mut df = false;
        let mut xmms = [[0u8; 16]; 16];
        let mut mem = Vec::new();
        let mut dirty = Vec::new();
        loop {
            skip_ws(&mut i);
            if b[i] == b'}' {
                i += 1;
                break;
            }
            let key = parse_str(&mut i);
            expect(&mut i, b':');
            match key.as_str() {
                "error" => error = parse_str(&mut i),
                "regs" => {
                    expect(&mut i, b'[');
                    for r in &mut regs {
                        *r = parse_str(&mut i).parse().unwrap();
                        skip_ws(&mut i);
                        if b[i] == b',' {
                            i += 1;
                        }
                    }
                    expect(&mut i, b']');
                }
                "flags" => {
                    expect(&mut i, b'[');
                    for f in &mut flags {
                        *f = parse_u64(&mut i) != 0;
                        skip_ws(&mut i);
                        if b[i] == b',' {
                            i += 1;
                        }
                    }
                    expect(&mut i, b']');
                }
                "df" => df = parse_u64(&mut i) != 0,
                "xmms" => {
                    expect(&mut i, b'[');
                    let mut xi = 0;
                    loop {
                        skip_ws(&mut i);
                        if b[i] == b']' {
                            i += 1;
                            break;
                        }
                        let bytes = hex_decode(&parse_str(&mut i));
                        xmms[xi].copy_from_slice(&bytes);
                        xi += 1;
                        skip_ws(&mut i);
                        if b[i] == b',' {
                            i += 1;
                        }
                    }
                }
                "ymmsHi" => {
                    expect(&mut i, b'[');
                    loop {
                        skip_ws(&mut i);
                        if b[i] == b']' {
                            i += 1;
                            break;
                        }
                        let _ = parse_str(&mut i);
                        skip_ws(&mut i);
                        if b[i] == b',' {
                            i += 1;
                        }
                    }
                }
                "reads" => {
                    expect(&mut i, b'[');
                    loop {
                        skip_ws(&mut i);
                        if b[i] == b']' {
                            i += 1;
                            break;
                        }
                        mem.push(hex_decode(&parse_str(&mut i)));
                        skip_ws(&mut i);
                        if b[i] == b',' {
                            i += 1;
                        }
                    }
                }
                "dirty" => {
                    expect(&mut i, b'[');
                    loop {
                        skip_ws(&mut i);
                        if b[i] == b']' {
                            i += 1;
                            break;
                        }
                        dirty.push(parse_u64(&mut i));
                        skip_ws(&mut i);
                        if b[i] == b',' {
                            i += 1;
                        }
                    }
                }
                other => panic!("unexpected key {other}"),
            }
            skip_ws(&mut i);
            if b[i] == b',' {
                i += 1;
            }
        }
        out.push(WasmOutcome {
            error,
            regs,
            flags,
            df,
            xmms,
            mem,
            dirty,
        });
        skip_ws(&mut i);
        if b[i] == b',' {
            i += 1;
        }
    }
    out
}

// ================================================================================================
// 2. Native x86-64 host-CPU execution trampolines (for host-differential verification)
// ================================================================================================

#[cfg(target_arch = "x86_64")]
mod host_native {
    use std::arch::asm;
    use std::ffi::c_void;

    #[repr(C, align(32))]
    #[derive(Clone)]
    pub struct GprCtx {
        /// rax rcx rdx rbx rsi rdi r8 r9 r10 r11
        pub regs: [u64; 10],
        pub rflags: u64,
    }

    impl Default for GprCtx {
        fn default() -> Self {
            Self {
                regs: [0; 10],
                rflags: 0x202,
            }
        }
    }

    #[repr(C, align(32))]
    #[derive(Clone, Default)]
    pub struct SimdCtx {
        pub xmms: [[u8; 16]; 8],
    }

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
            // SAFETY: allocates RWX test page for synthetic x86-64 snippets.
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
            // SAFETY: allocates RWX test page for synthetic x86-64 snippets.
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

    /// Executes a GPR/string/mul/div snippet ending in `ret`.
    ///
    /// # Safety
    /// `code` must be executable, end in `ret`, preserve `rsp`/`rbp`/`r12..r15`, and touch only
    /// caller-provided memory.
    pub unsafe fn call_gpr(code: *const u8, ctx: &mut GprCtx) {
        // SAFETY: saves/restores callee-saved rbx/r12 and clears DF after capturing post-RFLAGS.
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
                in("r12") ctx as *mut GprCtx,
                in("r13") code,
                out("rax") _, out("rcx") _, out("rdx") _, out("rsi") _, out("rdi") _,
                out("r8") _, out("r9") _, out("r10") _, out("r11") _,
            );
        }
    }

    /// Executes an XMM0..XMM7 snippet ending in `ret`.
    ///
    /// # Safety
    /// `code` must be executable, end in `ret`, preserve callee-saved GPRs and XMM8..XMM15.
    pub unsafe fn call_xmm(code: *const u8, ctx: &mut SimdCtx) {
        // SAFETY: saves/restores xmm6/xmm7 around snippet execution per Win64/SysV ABI.
        unsafe {
            asm!(
                "sub rsp, 40",
                "movdqu [rsp], xmm6",
                "movdqu [rsp + 16], xmm7",
                "movdqu xmm0, [r12 + 0]",
                "movdqu xmm1, [r12 + 16]",
                "movdqu xmm2, [r12 + 32]",
                "movdqu xmm3, [r12 + 48]",
                "movdqu xmm4, [r12 + 64]",
                "movdqu xmm5, [r12 + 80]",
                "movdqu xmm6, [r12 + 96]",
                "movdqu xmm7, [r12 + 112]",
                "call r13",
                "movdqu [r12 + 0], xmm0",
                "movdqu [r12 + 16], xmm1",
                "movdqu [r12 + 32], xmm2",
                "movdqu [r12 + 48], xmm3",
                "movdqu [r12 + 64], xmm4",
                "movdqu [r12 + 80], xmm5",
                "movdqu [r12 + 96], xmm6",
                "movdqu [r12 + 112], xmm7",
                "movdqu xmm6, [rsp]",
                "movdqu xmm7, [rsp + 16]",
                "add rsp, 40",
                in("r12") ctx as *mut SimdCtx,
                in("r13") code,
                out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _,
                out("xmm4") _, out("xmm5") _,
            );
        }
    }
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
}

// ================================================================================================
// 3. IR-shape, Wasm64 `opt -O2 | llc` assembly, and `%state` contract tests
// ================================================================================================

#[test]
fn simd128_scas_cmps_and_dead_rep_elision_ir_and_wasm64_asm() {
    // 1. Static `rcx == 0` folds to a pure no-op across all repeated string instructions.
    let zero_rcx = lift_ir(|a| {
        a.xor(ecx, ecx)?;
        a.rep().movsq()?;
        a.rep().stosq()?;
        a.repne().scasb()?;
        a.repe().cmpsb()?;
        a.ret()
    });
    assert!(
        !zero_rcx.contains("rep_head")
            && !zero_rcx.contains("rep_simd")
            && !zero_rcx.contains("@llvm.memmove")
            && !zero_rcx.contains("@llvm.memset"),
        "static rcx == 0 must fold all rep string ops to no-ops:\n{zero_rcx}"
    );

    // 2. Unconditional constant-count `rep stosq` skips emitting dead `rep_head`/`rep_body`.
    let const_stos = lift_ir(|a| {
        a.mov(ecx, 16)?;
        a.xor(eax, eax)?;
        a.rep().stosq()?;
        a.ret()
    });
    assert!(
        const_stos.contains("@llvm.memset.p0.i64(")
            && !const_stos.contains("rep_head")
            && !const_stos.contains("rep_body"),
        "unconditional constant-count rep stosq must omit dead scalar loop:\n{const_stos}"
    );

    // 3. SIMD128 `repne scas{b,w,d,q}` and `repe cmps{b,w,d,q}` with `cld`:
    //    - Emit native `<16 x i8>`, `<8 x i16>`, `<4 x i32>`, `<2 x i64>` vector IR
    //    - Portable `bitcast <N x i1> to iN` + `@llvm.cttz.i32` (zero `llvm.wasm.*` on native!)
    //    - Zero `rep_head` fallback when `cld` proves `DF == 0`
    //    - Preserve `%state` store-backs for rcx/rdi/rsi and all 6 flags!
    let f_scas8 = asm_fn(0x1000, |a| {
        a.cld()?;
        a.repne().scasb()?;
        a.ret()
    });
    let f_scas16 = asm_fn(0x1100, |a| {
        a.cld()?;
        a.repne().scasw()?;
        a.ret()
    });
    let f_scas32 = asm_fn(0x1200, |a| {
        a.cld()?;
        a.repe().scasd()?;
        a.ret()
    });
    let f_scas64 = asm_fn(0x1300, |a| {
        a.cld()?;
        a.repne().scasq()?;
        a.ret()
    });
    let f_cmps8 = asm_fn(0x1400, |a| {
        a.cld()?;
        a.repe().cmpsb()?;
        a.ret()
    });
    let f_cmps32 = asm_fn(0x1500, |a| {
        a.cld()?;
        a.repne().cmpsd()?;
        a.ret()
    });
    let m = lift_module([&f_scas8, &f_scas16, &f_scas32, &f_scas64, &f_cmps8, &f_cmps32])
        .expect("lifts");
    for (idx, expect_vec) in [
        (0, "icmp eq <16 x i8>"),
        (1, "icmp eq <8 x i16>"),
        (2, "icmp ne <4 x i32>"),
        (3, "icmp eq <2 x i64>"),
        (4, "icmp ne <16 x i8>"),
        (5, "icmp eq <4 x i32>"),
    ] {
        let ir = &m.functions[idx].ir;
        assert!(ir.contains(expect_vec), "fn {idx} missing `{expect_vec}`:\n{ir}");
        assert!(
            ir.contains("call i32 @llvm.cttz.i32("),
            "fn {idx} missing cttz.i32:\n{ir}"
        );
        assert!(
            ir.contains("ptr %state.gpr1") && ir.contains("ptr %state.gpr7"),
            "fn {idx} must preserve %state rcx/rdi store-backs:\n{ir}"
        );
        for fl in 0..6 {
            assert!(
                ir.contains(&format!("ptr %state.flag{fl}")),
                "fn {idx} must preserve %state.flag{fl} store-back:\n{ir}"
            );
        }
    }

    // Native x86-64 retargeting must remain free of wasm-only intrinsics.
    let native_ir = LiftTarget::native_host().retarget(m.ir.clone());
    assert!(
        !native_ir.contains("llvm.wasm."),
        "wasm-only intrinsic leaked into native IR"
    );

    // 4. Verify real Wasm64 `opt -O2 | llc` emits native SIMD128 bitmask + ctz instructions!
    if let Some(asm) = compile_to_wasm64_asm(&m.ir) {
        for insn in [
            "v128.load",
            "i8x16.bitmask",
            "i16x8.bitmask",
            "i32x4.bitmask",
            "i64x2.bitmask",
            "i32.ctz",
        ] {
            assert!(
                asm.contains(insn),
                "Wasm64 codegen for SIMD128 scas/cmps missing `{insn}`:\n{asm}"
            );
        }
    }
}

#[test]
fn udiv128_knuth_mul128_fastpaths_and_outline_short_mask_ir() {
    // 1. `UDIV128_IR` uses Knuth Algorithm D (2-limb base-2^32) with zero 64-iteration bit loop.
    let div_mod = lift_mod_ir(MemoryModel::default(), |a| {
        a.div(rcx)?;
        a.ret()
    });
    assert!(
        div_mod.contains("adj1:") && div_mod.contains("adj0:") && !div_mod.contains("icmp eq i32 %i.next, 64"),
        "UDIV128_IR must use 2-limb Knuth Algorithm D, not 64-iter loop:\n{div_mod}"
    );
    if let Some(asm) = compile_to_wasm64_asm(&div_mod) {
        assert!(
            asm.contains("i64.div_u"),
            "Wasm64 codegen for udiv128 must emit native i64.div_u:\n{asm}"
        );
    }

    // 2. `mul128` known-32-bit fast path (via `mulx` in `bit_ops.rs` calling `mul128`):
    //    Two 32-bit zero-extended operands emit a single `mul i64` and ZERO `@__playgta6_umul128`!
    let mulx_u32 = lift_mod_ir(MemoryModel::default(), |a| {
        a.mov(edx, ecx)?;
        a.mov(eax, r8d)?;
        a.mulx(r9, r10, rax)?;
        a.ret()
    });
    assert!(
        !mulx_u32.contains("@__playgta6_umul128"),
        "mulx on two known-u32 operands must avoid @__playgta6_umul128:\n{mulx_u32}"
    );

    // One known-u32 operand + one 64-bit operand emits 2 multiplies and ZERO `@__playgta6_umul128`!
    let mulx_mixed = lift_mod_ir(MemoryModel::default(), |a| {
        a.mov(edx, ecx)?;
        a.mulx(r9, r10, r8)?;
        a.ret()
    });
    assert!(
        !mulx_mixed.contains("@__playgta6_umul128"),
        "mulx with one known-u32 operand must avoid @__playgta6_umul128:\n{mulx_mixed}"
    );

    // Power-of-two `mulx` strength-reduces to shifts with ZERO `@__playgta6_umul128`!
    let mulx_pow2 = lift_mod_ir(MemoryModel::default(), |a| {
        a.mov(rdx, 1u64 << 17)?;
        a.mulx(r9, r10, r8)?;
        a.ret()
    });
    assert!(
        !mulx_pow2.contains("@__playgta6_umul128")
            && mulx_pow2.contains("shl i64 ")
            && mulx_pow2.contains("lshr i64 "),
        "mulx by 2^17 must strength-reduce to shl/lshr:\n{mulx_pow2}"
    );

    // 3. `WindowCheck::Outline` helpers in `memory.rs` emit short-mask table lookup + guest TBAA.
    let outline_mod = lift_mod_ir(
        MemoryModel::from_name("window-outline").expect("window-outline"),
        |a| {
            a.movdqu(xmm0, xmmword_ptr(rcx))?;
            a.movdqu(xmmword_ptr(rdx), xmm0)?;
            a.ret()
        },
    );
    assert!(
        outline_mod.contains("%sh = ashr i64 %rel, 13\n  %bo = and i64 %sh, -8\n  %e = getelementptr i8, ptr @__playgta6_window_table, i64 %bo"),
        "outlined window helpers must use short-mask byte offset:\n{outline_mod}"
    );
    assert!(
        outline_mod.contains(", align 1, !tbaa !9004"),
        "outlined window helpers must tag guest accesses with guest TBAA:\n{outline_mod}"
    );

    // 4. Multi-base + indexed window bursts (`bursts.rs`) coalesce cleanly under `window`.
    let burst_mod = lift_mod_ir(
        MemoryModel::from_name("window").expect("window"),
        |a| {
            a.mov(rax, qword_ptr(rcx))?;
            a.mov(r8, qword_ptr(rdx + r9 * 8))?;
            a.add(rax, qword_ptr(rcx + 8))?;
            a.add(r8, qword_ptr(rdx + r9 * 8 + 8))?;
            a.mov(qword_ptr(rcx + 16), rax)?;
            a.mov(qword_ptr(rdx + r9 * 8 + 16), r8)?;
            a.ret()
        },
    );
    assert!(
        burst_mod.contains("gbf") && burst_mod.contains("gbs"),
        "multi-base + indexed window accesses must coalesce into burst:\n{burst_mod}"
    );
}

// ================================================================================================
// 4. Wasm64 execution across memory models (`Base`, `Windowed(Branch)`, `Windowed(Outline)`,
//    `PageTable`) for SIMD128 `scas`/`cmps`, outlined window helpers, and multi-base bursts
// ================================================================================================

#[test]
fn simd128_scas_cmps_and_window_helpers_execute_across_models() {
    if exec_tools().is_none() {
        eprintln!("SKIP simd128_scas_cmps_and_window_helpers_execute_across_models: no LLVM/node");
        return;
    }

    // Slot 2 -> 0x48_0000, Slot 3 -> 0x4A_0000 (non-adjacent host pages to catch any straddle bug!).
    let slot_map = vec![(2u64, 0x48_0000u64), (3u64, 0x4A_0000u64)];
    let win_s2 = WINDOW_BASE + 2 * SLOT_BYTES;
    let win_s3 = WINDOW_BASE + 3 * SLOT_BYTES;

    let f_scasb = asm_fn(CODE_BASE, |a| {
        a.repne().scasb()?;
        a.ret()
    });
    let f_scasw = asm_fn(CODE_BASE + 0x100, |a| {
        a.repne().scasw()?;
        a.ret()
    });
    let f_cmpsb = asm_fn(CODE_BASE + 0x200, |a| {
        a.repe().cmpsb()?;
        a.ret()
    });
    let f_burst = asm_fn(CODE_BASE + 0x300, |a| {
        a.mov(rax, qword_ptr(rcx))?;
        a.mov(r8, qword_ptr(rdx + r9 * 8))?;
        a.add(rax, qword_ptr(rcx + 8))?;
        a.add(r8, qword_ptr(rdx + r9 * 8 + 8))?;
        a.mov(qword_ptr(rcx + 16), rax)?;
        a.mov(qword_ptr(rdx + r9 * 8 + 16), r8)?;
        a.ret()
    });
    let funcs = [&f_scasb, &f_scasw, &f_cmpsb, &f_burst];

    let models: Vec<(&str, MemoryModel)> = vec![
        ("base", MemoryModel::Base(GuestBase::Symbol)),
        (
            "window_branch",
            MemoryModel::Windowed(Window {
                flat: GuestBase::Symbol,
                base: WINDOW_BASE,
                size: WINDOW_SIZE,
                check: WindowCheck::Branch,
                stack_flat: true,
                contiguous_runs: false,
            }),
        ),
        (
            "window_outline",
            MemoryModel::Windowed(Window {
                flat: GuestBase::Symbol,
                base: WINDOW_BASE,
                size: WINDOW_SIZE,
                check: WindowCheck::Outline,
                stack_flat: true,
                contiguous_runs: false,
            }),
        ),
        (
            "page_table",
            MemoryModel::PageTable {
                pages: (WINDOW_BASE + WINDOW_SIZE) >> 16,
                stack: Some(GuestBase::Symbol),
                contiguous_runs: false,
            },
        ),
    ];

    for (name, model) in models {
        let m_check = lift_module_with(funcs, model).expect("lift");
        let shared = m_check.requires_shared_memory();
        let built = build_wasm_module(name, &funcs, model, &slot_map).expect("build");
        let (s2_addr, s3_addr) = if matches!(model, MemoryModel::Base(_)) {
            (DATA_ADDR + 0x2000, DATA_ADDR + 0x3000)
        } else {
            (win_s2, win_s3)
        };

        // Case 0: `repne scasb` (strlen idiom, rcx = u64::MAX) crossing a 4 KiB page boundary in flat mem!
        let page_edge = DATA_ADDR + 0x1000 - 11; // 11 bytes before 4 KiB boundary
        let mut s_page = vec![0x41u8; 77];
        s_page[76] = 0; // NUL at offset 76 (65 bytes into next 4 KiB page)
        let mut c0 = WasmCase::new(CODE_BASE);
        c0.regs[RDI] = page_edge;
        c0.regs[RAX] = 0;
        c0.regs[RCX] = u64::MAX;
        c0.mem.push((page_edge, s_page));

        // Case 1: `repne scasw` (wcslen) crossing the 64 KiB window slot 2 -> slot 3 boundary!
        let win_cross = s3_addr - 13; // odd address straddling slot 2 | slot 3!
        let mut w_buf = vec![0u8; 96];
        for i in 0..48 {
            let val: u16 = if i == 37 { 0x0000 } else { 0x1234 };
            w_buf[i * 2..i * 2 + 2].copy_from_slice(&val.to_le_bytes());
        }
        let mut c1 = WasmCase::new(CODE_BASE + 0x100);
        c1.regs[RDI] = win_cross;
        c1.regs[RAX] = 0;
        c1.regs[RCX] = u64::MAX;
        c1.mem.push((win_cross, w_buf));

        // Case 2: `repe cmpsb` comparing flat buffer vs window slot 2->3 straddling buffer!
        let flat_a = DATA_ADDR + 0x4000 + 3;
        let win_b = s3_addr - 29;
        let mut cmp_a: Vec<u8> = (0..120).map(|i| (i as u8).wrapping_mul(13) ^ 0x5A).collect();
        let mut cmp_b = cmp_a.clone();
        cmp_a[91] = 0x80;
        cmp_b[91] = 0x7F; // 0x80 - 0x7F = 1: OF=1, CF=0, ZF=0, SF=0, AF=1, PF=0
        let mut c2 = WasmCase::new(CODE_BASE + 0x200);
        c2.regs[RSI] = flat_a;
        c2.regs[RDI] = win_b;
        c2.regs[RCX] = 120;
        c2.mem.push((flat_a, cmp_a));
        c2.mem.push((win_b, cmp_b));

        // Case 3: multi-base + indexed burst straddling slot 2 | slot 3 (exercises bursts + outline)!
        let burst_rcx = s2_addr + 0x40;
        let burst_rdx = s3_addr - 24; // [rdx + 1*8 + 0..24] straddles slot 2 | slot 3!
        let mut b_in1 = [0u8; 24];
        b_in1[0..8].copy_from_slice(&100u64.to_le_bytes());
        b_in1[8..16].copy_from_slice(&23u64.to_le_bytes());
        let mut b_in2 = [0u8; 24];
        b_in2[0..8].copy_from_slice(&500u64.to_le_bytes());
        b_in2[8..16].copy_from_slice(&77u64.to_le_bytes());
        let mut c3 = WasmCase::new(CODE_BASE + 0x300);
        c3.regs[RCX] = burst_rcx;
        c3.regs[RDX] = burst_rdx;
        c3.regs[R9] = 1; // rdx + r9*8 = win_s3 - 16 -> [win_s3-16 .. win_s3+8] straddles!
        c3.mem.push((burst_rcx, b_in1.to_vec()));
        c3.mem.push((burst_rdx + 8, b_in2.to_vec()));
        c3.reads.push((burst_rcx + 16, 8));
        c3.reads.push((burst_rdx + 24, 8));

        let outcomes = run_wasm_cases(&built, &[c0, c1, c2, c3], shared);
        for (idx, o) in outcomes.iter().enumerate() {
            assert!(o.error.is_empty(), "{name}: case {idx} trapped: {}", o.error);
            assert_eq!(o.regs[RSP], STACK_TOP, "{name}: case {idx} rsp");
        }

        // Verify Case 0: matched NUL at offset 76 -> 77 iterations.
        assert_eq!(outcomes[0].regs[RDI], page_edge + 77, "{name}: c0 rdi");
        assert_eq!(outcomes[0].regs[RCX], u64::MAX - 77, "{name}: c0 rcx");
        assert_eq!(
            outcomes[0].flags,
            [false, true, false, true, false, false],
            "{name}: c0 flags (0 - 0)"
        );

        // Verify Case 1: matched NUL u16 at element 37 -> 38 iterations = 76 bytes across slot 2|3!
        assert_eq!(outcomes[1].regs[RDI], win_cross + 76, "{name}: c1 rdi");
        assert_eq!(outcomes[1].regs[RCX], u64::MAX - 38, "{name}: c1 rcx");
        assert_eq!(
            outcomes[1].flags,
            [false, true, false, true, false, false],
            "{name}: c1 flags"
        );
        assert!(
            outcomes[1].dirty.is_empty(),
            "{name}: read-only scasw must not mark any window slot dirty"
        );

        // Verify Case 2: mismatch at index 91 (92 iterations), 0x80 - 0x7F = 1.
        assert_eq!(outcomes[2].regs[RSI], flat_a + 92, "{name}: c2 rsi");
        assert_eq!(outcomes[2].regs[RDI], win_b + 92, "{name}: c2 rdi");
        assert_eq!(outcomes[2].regs[RCX], 120 - 92, "{name}: c2 rcx");
        assert_eq!(
            outcomes[2].flags,
            [false, false, true, false, false, true],
            "{name}: c2 flags (0x80 - 0x7F)"
        );

        // Verify Case 3: burst sums + exact dirty marks (slots 2 and 3).
        assert_eq!(
            u64::from_le_bytes(outcomes[3].mem[0].as_slice().try_into().unwrap()),
            123,
            "{name}: c3 sum1"
        );
        assert_eq!(
            u64::from_le_bytes(outcomes[3].mem[1].as_slice().try_into().unwrap()),
            577,
            "{name}: c3 sum2"
        );
        if matches!(model, MemoryModel::Windowed(_)) {
            assert_eq!(outcomes[3].dirty, vec![2, 3], "{name}: c3 dirty slots");
        }
    }
}

// ================================================================================================
// 5. Real x86-64 Host-CPU vs Wasm64 differential tests
// ================================================================================================

#[cfg(target_arch = "x86_64")]
#[test]
fn host_diff_string_scas_cmps_all_widths_and_edge_cases() {
    struct StrOp {
        name: &'static str,
        code: Vec<u8>,
        cases: Vec<StrInput>,
    }
    struct StrInput {
        regs: [u64; 10],
        ptrs: u16,
        flags: [bool; 6],
        df: bool,
        mem: Vec<u8>,
    }

    let asm_bytes = |build: fn(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>| -> Vec<u8> {
        let mut a = CodeAssembler::new(64).unwrap();
        build(&mut a).unwrap();
        a.ret().unwrap();
        a.assemble(0x1000).unwrap()
    };

    let mut rng = Lcg(0x5CA5_C001_CAFE_BABEu64);
    let make_scas_cases = |rng: &mut Lcg, elem_bytes: usize, is_repe: bool, fixed_df: Option<bool>| -> Vec<StrInput> {
        let buf_len = 8192usize; // spans TWO full 4 KiB pages!
        let mut out = Vec::new();
        let needle_vals: &[u64] = match elem_bytes {
            1 => &[0x00, 0x7F, 0x80, 0xFF, 0x42],
            2 => &[0x0000, 0x7FFF, 0x8000, 0xFFFF, 0xBEEF],
            4 => &[0x0000_0000, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF, 0x3F80_0000],
            _ => &[
                0,
                i64::MAX as u64,
                i64::MIN as u64,
                u64::MAX,
                0x0123_4567_89AB_CDEF,
            ],
        };
        let dfs: &[bool] = match fixed_df {
            Some(b) => &[b],
            None => &[false, true],
        };

        // Case A: rcx == 0 preserves all incoming flags, rdi, rcx, df!
        for &df in dfs {
            for &flag_val in &[false, true] {
                let mut regs = [0u64; 10];
                regs[0] = needle_vals[0]; // rax
                regs[1] = 0; // rcx == 0
                regs[5] = 123; // rdi offset
                out.push(StrInput {
                    regs,
                    ptrs: 1 << 5,
                    flags: [flag_val; 6],
                    df,
                    mem: vec![0xAA; 256],
                });
            }
        }

        // Case B: Comprehensive lengths, unaligned starts, 4 KiB boundary crossings, match positions.
        let configs: &[(usize, usize, Option<usize>)] = &[
            // (start_offset, count, match_or_mismatch_at_elem_idx)
            (0, 1, Some(0)),
            (0, 1, None),
            (1, 15, Some(0)),
            (3, 16, Some(15)),
            (5, 16, None),
            (7, 17, Some(16)),
            (0, 32, Some(31)),
            (0, 32, None),
            (1, 65, Some(33)),
            (4096 - 11, 40, Some(0)),
            (4096 - 11, 40, Some(10)),
            (4096 - 11, 40, Some(29)),
            (4096 - 11, 40, None),
            (4096 - 3, 25, Some(18)),
        ];
        for (ci, &(start_off, count, stop_at)) in configs.iter().enumerate() {
            let df = dfs[ci % dfs.len()];
            let needle = needle_vals[ci % needle_vals.len()];
            let other = needle_vals[(ci + 2) % needle_vals.len()];
            let fill = if is_repe { needle } else { other };
            let trigger = if is_repe { other } else { needle };
            let mut mem = vec![0x55u8; buf_len];
            let base = if df {
                // Start near end of buffer so walking downwards stays in bounds.
                4096 + 320
            } else {
                start_off
            };
            for k in 0..count {
                let off = if df {
                    base - k * elem_bytes
                } else {
                    base + k * elem_bytes
                };
                let val = if stop_at == Some(k) { trigger } else { fill };
                for b in 0..elem_bytes {
                    mem[off + b] = (val >> (8 * b)) as u8;
                }
            }
            let mut regs = [0u64; 10];
            regs[0] = needle | (rng.next() & !if elem_bytes == 8 { u64::MAX } else { (1u64 << (elem_bytes * 8)) - 1 });
            regs[1] = count as u64;
            regs[5] = base as u64;
            out.push(StrInput {
                regs,
                ptrs: 1 << 5,
                flags: std::array::from_fn(|k| ((ci + k) & 1) == 1),
                df,
                mem,
            });
        }
        out
    };

    let make_cmps_cases = |rng: &mut Lcg, elem_bytes: usize, is_repe: bool| -> Vec<StrInput> {
        let buf_len = 8192usize;
        let mut out = Vec::new();
        // rcx == 0 no-op
        for &df in &[false, true] {
            let mut regs = [0u64; 10];
            regs[1] = 0;
            regs[4] = 32;
            regs[5] = 64;
            out.push(StrInput {
                regs,
                ptrs: (1 << 4) | (1 << 5),
                flags: [df, !df, df, !df, df, !df],
                df,
                mem: vec![0x33; 128],
            });
        }
        let pairs: &[(usize, usize, usize, Option<usize>)] = &[
            (0, 2048, 1, Some(0)),
            (1, 2049, 16, Some(15)),
            (3, 2050, 16, None),
            (5, 2055, 33, Some(17)),
            (4096 - 9, 2000, 48, Some(31)),
            (4096 - 13, 4096 - 5, 40, Some(22)),
            (4096 - 13, 4096 - 5, 40, None),
        ];
        for (ci, &(s_off, d_off, count, stop_at)) in pairs.iter().enumerate() {
            for &df in &[false, true] {
                let mut mem = vec![0u8; buf_len];
                let sb = if df { 3000 } else { s_off };
                let db = if df { 7000 } else { d_off };
                for k in 0..count {
                    let v1 = rng.next();
                    let v2 = if is_repe {
                        if stop_at == Some(k) { v1 ^ 0x8000_0001_0000_0081 } else { v1 }
                    } else if stop_at == Some(k) {
                        v1
                    } else {
                        v1.wrapping_add(1)
                    };
                    let so = if df { sb - k * elem_bytes } else { sb + k * elem_bytes };
                    let doff = if df { db - k * elem_bytes } else { db + k * elem_bytes };
                    for b in 0..elem_bytes {
                        mem[so + b] = (v1 >> (8 * b)) as u8;
                        mem[doff + b] = (v2 >> (8 * b)) as u8;
                    }
                }
                let mut regs = [0u64; 10];
                regs[1] = count as u64;
                regs[4] = sb as u64;
                regs[5] = db as u64;
                out.push(StrInput {
                    regs,
                    ptrs: (1 << 4) | (1 << 5),
                    flags: std::array::from_fn(|k| ((ci + k) & 1) == 0),
                    df,
                    mem,
                });
            }
        }
        out
    };

    let ops = vec![
        StrOp {
            name: "repne scasb",
            code: asm_bytes(|a| a.repne().scasb()),
            cases: make_scas_cases(&mut rng, 1, false, None),
        },
        StrOp {
            name: "repe scasb",
            code: asm_bytes(|a| a.repe().scasb()),
            cases: make_scas_cases(&mut rng, 1, true, None),
        },
        StrOp {
            name: "cld; repne scasw",
            code: asm_bytes(|a| {
                a.cld()?;
                a.repne().scasw()
            }),
            cases: make_scas_cases(&mut rng, 2, false, Some(false)),
        },
        StrOp {
            name: "repe scasd",
            code: asm_bytes(|a| a.repe().scasd()),
            cases: make_scas_cases(&mut rng, 4, true, None),
        },
        StrOp {
            name: "repne scasq",
            code: asm_bytes(|a| a.repne().scasq()),
            cases: make_scas_cases(&mut rng, 8, false, None),
        },
        StrOp {
            name: "repe cmpsb",
            code: asm_bytes(|a| a.repe().cmpsb()),
            cases: make_cmps_cases(&mut rng, 1, true),
        },
        StrOp {
            name: "repne cmpsw",
            code: asm_bytes(|a| a.repne().cmpsw()),
            cases: make_cmps_cases(&mut rng, 2, false),
        },
        StrOp {
            name: "repe cmpsd",
            code: asm_bytes(|a| a.repe().cmpsd()),
            cases: make_cmps_cases(&mut rng, 4, true),
        },
        StrOp {
            name: "repne cmpsq",
            code: asm_bytes(|a| a.repne().cmpsq()),
            cases: make_cmps_cases(&mut rng, 8, false),
        },
    ];

    let mut prog = Program::new();
    let stride = 64u64;
    for (i, op) in ops.iter().enumerate() {
        prog = prog.bytes(CODE_BASE + (i as u64) * stride, &op.code);
    }
    let discovered = prog.discover();
    let func_refs: Vec<&cfg::Function> = discovered.values().collect();
    let Some(built) = build_wasm_module(
        "hd_str_simd",
        &func_refs,
        MemoryModel::Base(GuestBase::Symbol),
        &[],
    ) else {
        eprintln!("SKIP host_diff_string_scas_cmps: no LLVM/node");
        return;
    };

    let rx = host_native::exec_memory(ops.len() * stride as usize).expect("exec_memory");
    let mut wasm_cases = Vec::new();
    let mut host_results = Vec::new();
    let mut meta = Vec::new();

    for (oi, op) in ops.iter().enumerate() {
        let va = CODE_BASE + (oi as u64) * stride;
        let slot = unsafe { rx.add(oi * stride as usize) };
        unsafe { std::ptr::copy_nonoverlapping(op.code.as_ptr(), slot, op.code.len()) };

        for (ci, inp) in op.cases.iter().enumerate() {
            // Run on real x86-64 host CPU (page-aligned 8 KiB buffer so 4 KiB page crossings match!).
            let mut raw_buf = vec![0u8; inp.mem.len() + 4096];
            let mis = (raw_buf.as_ptr() as usize) & 4095;
            let base_off = (4096 - mis) & 4095;
            raw_buf[base_off..base_off + inp.mem.len()].copy_from_slice(&inp.mem);
            let base_ptr = unsafe { raw_buf.as_mut_ptr().add(base_off) };

            let mut ctx = host_native::GprCtx::default();
            for r in 0..10 {
                ctx.regs[r] = if (inp.ptrs >> r) & 1 == 1 {
                    (base_ptr as u64).wrapping_add(inp.regs[r])
                } else {
                    inp.regs[r]
                };
            }
            ctx.rflags = 0x202 | (u64::from(inp.df) << 10);
            for (k, &bit) in FLAG_BITS.iter().enumerate() {
                ctx.rflags |= u64::from(inp.flags[k]) << bit;
            }
            unsafe { host_native::call_gpr(slot, &mut ctx) };
            for r in 0..10 {
                if (inp.ptrs >> r) & 1 == 1 {
                    ctx.regs[r] = ctx.regs[r].wrapping_sub(base_ptr as u64);
                }
            }
            let h_flags: [bool; 6] = std::array::from_fn(|k| (ctx.rflags >> FLAG_BITS[k]) & 1 == 1);
            let h_df = (ctx.rflags >> 10) & 1 == 1;
            host_results.push((ctx.regs, h_flags, h_df));

            // Prepare matching Wasm64 case (DATA_ADDR is 64 KiB aligned -> 4 KiB aligned too).
            let mut wc = WasmCase::new(va);
            for (r, &gpr) in REGS.iter().enumerate() {
                wc.regs[gpr] = if (inp.ptrs >> r) & 1 == 1 {
                    DATA_ADDR.wrapping_add(inp.regs[r])
                } else {
                    inp.regs[r]
                };
            }
            wc.flags = inp.flags;
            wc.df = inp.df;
            wc.mem.push((DATA_ADDR, inp.mem.clone()));
            wasm_cases.push(wc);
            meta.push((oi, ci));
        }
    }

    let outcomes = run_wasm_cases(&built, &wasm_cases, false);
    let mut mismatches = Vec::new();
    for ((o, (h_regs, h_flags, h_df)), &(oi, ci)) in outcomes.iter().zip(&host_results).zip(&meta) {
        let op = &ops[oi];
        let inp = &op.cases[ci];
        if !o.error.is_empty() {
            mismatches.push(format!("{} case {ci}: trapped: {}", op.name, o.error));
            continue;
        }
        for r in 0..10 {
            let mut got = o.regs[REGS[r]];
            if (inp.ptrs >> r) & 1 == 1 {
                got = got.wrapping_sub(DATA_ADDR);
            }
            if got != h_regs[r] {
                mismatches.push(format!(
                    "{} case {ci} (df={}): {} = {got:#x}, host {:#x}",
                    op.name, inp.df, REG_NAMES[r], h_regs[r]
                ));
            }
        }
        for f in 0..6 {
            if o.flags[f] != h_flags[f] {
                mismatches.push(format!(
                    "{} case {ci} (df={}): {} = {}, host {}",
                    op.name, inp.df, FLAG_NAMES[f], o.flags[f], h_flags[f]
                ));
            }
        }
        if o.df != *h_df {
            mismatches.push(format!("{} case {ci}: DF = {}, host {h_df}", op.name, o.df));
        }
        if o.regs[RSP] != STACK_TOP {
            mismatches.push(format!("{} case {ci}: RSP corrupted ({:#x})", op.name, o.regs[RSP]));
        }
    }
    assert!(
        mismatches.is_empty(),
        "host_diff_string_scas_cmps: {} mismatches:\n{}",
        mismatches.len(),
        mismatches.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
    );
    let _ = DF_ADDR;
}

#[cfg(target_arch = "x86_64")]
#[test]
fn host_diff_knuth_udiv128_sdiv128_and_mul128() {
    let asm_bytes = |build: fn(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>| -> Vec<u8> {
        let mut a = CodeAssembler::new(64).unwrap();
        build(&mut a).unwrap();
        a.ret().unwrap();
        a.assemble(0x1000).unwrap()
    };

    let has_bmi2 = is_x86_feature_detected!("bmi2");
    type MulDivSnippet = (&'static str, Vec<u8>, Vec<(u64, u64, u64)>);
    let mut snippets: Vec<MulDivSnippet> = Vec::new();

    // 1. Unsigned 128/64 `div rcx`: exhaustive boundary cases for Warren's `divlu2`!
    let mut udiv_cases: Vec<(u64, u64, u64)> = vec![
        // (rdx=hi, rax=lo, rcx=d)
        (0, 0, 1),
        (0, u64::MAX, 1),
        (0, u64::MAX, u64::MAX),
        (0, 123456789012345, 97),
        // d = 2 (s = 62, maximum normalization shift)
        (1, 0, 2),
        (1, 1, 2),
        (1, u64::MAX, 2),
        // d = 2^63 (s = 0, zero normalization shift!)
        (1, 0, 1u64 << 63),
        ((1u64 << 63) - 1, u64::MAX, 1u64 << 63),
        ((1u64 << 63) - 1, 0, 1u64 << 63),
        // d = u64::MAX (s = 0, triggers q1 >= 2^32 adjustment!)
        (u64::MAX - 1, u64::MAX, u64::MAX),
        (u64::MAX - 1, 0, u64::MAX),
        (1, 0, u64::MAX),
        // Knuth double-adjustment worst case: vn1 = 2^31, vn0 = 2^32 - 1 (d = 0x8000_0000_FFFF_FFFF)
        (0x8000_0000_FFFF_FFFE, u64::MAX, 0x8000_0000_FFFF_FFFF),
        (0x8000_0000_FFFF_FFFE, 0, 0x8000_0000_FFFF_FFFF),
        (0x8000_0000_8000_0000, 0, 0x8000_0000_FFFF_FFFF),
        (0x8000_0000_8000_0000, 1, 0x8000_0000_FFFF_FFFF),
        (0x7FFF_FFFF_FFFF_FFFF, 0xFFFF_FFFF_FFFF_FFFF, 0x8000_0000_FFFF_FFFF),
        // Shifted Knuth double-adjustment cases (s = 1, 7, 15, 31, 32)
        (0x4000_0000_7FFF_FFFE, 0, 0x4000_0000_7FFF_FFFF),
        (0x0100_0000_01FF_FFFE, 0x1234, 0x0100_0000_01FF_FFFF),
        (0x0000_0001_0000_0000, 0xDEAD_BEEF_CAFE_BABE, 0x0000_0001_FFFF_FFFF),
        (0x0000_0000_7FFF_FFFF, u64::MAX, 0x0000_0000_8000_0000),
        (0x0000_0000_FFFF_FFFE, u64::MAX, 0x0000_0000_FFFF_FFFF),
    ];
    let mut rng = Lcg(0xD1F1_2800_C0DE_0001u64);
    for _ in 0..80 {
        let d = (rng.next() >> (rng.next() % 63)).max(2);
        let hi = rng.next() % d;
        let lo = rng.next();
        udiv_cases.push((hi, lo, d));
    }
    snippets.push(("div rcx (128/64)", asm_bytes(|a| a.div(rcx)), udiv_cases));

    // 2. Signed 128/64 `idiv rcx`: positive/negative/INT64_MIN/INT64_MAX + Knuth cases!
    let mut sdiv_cases: Vec<(u64, u64, u64)> = vec![
        (0, 0, 1),
        (0, 0, u64::MAX), // 0 / -1
        (0, i64::MAX as u64, 1),
        (u64::MAX, i64::MIN as u64, 1), // INT64_MIN / 1
        (u64::MAX, i64::MIN as u64, 2), // INT64_MIN / 2
        (u64::MAX, (i64::MIN + 1) as u64, u64::MAX), // (INT64_MIN + 1) / -1 = INT64_MAX
        // True 128-bit signed dividends where hi != sign_ext(lo):
        (0, u64::MAX, 2),
        (0, u64::MAX, (-2i64) as u64),
        (u64::MAX, 0, 2),
        (u64::MAX, 1, (-2i64) as u64),
        // Max valid positive & negative 128-bit dividends for `d = i64::MAX` and `d = i64::MIN`:
        (0x3FFF_FFFF_FFFF_FFFF, 0x7FFF_FFFF_FFFF_FFFF, i64::MAX as u64), // q = INT64_MAX, r = INT64_MAX - 1
        (0xC000_0000_0000_0000, 0x0000_0000_0000_0002, i64::MAX as u64), // q = INT64_MIN, r = -(INT64_MAX - 1)
        (0x4000_0000_0000_0000, 0, i64::MIN as u64), // (+2^126) / (-2^63) = -2^63 = INT64_MIN!
        (0xC000_0000_0000_0000, 1, i64::MIN as u64), // (-2^126 + 1) / (-2^63) = INT64_MAX!
    ];
    for _ in 0..64 {
        let mut d = (rng.next() as i64) >> (rng.next() % 60);
        if d == 0 {
            d = 7;
        }
        let q = rng.next() as i64;
        let rem_bound = d.unsigned_abs();
        let mut r = (rng.next() % rem_bound) as i128;
        if (q < 0) ^ (d < 0) {
            r = -r;
        }
        let num = i128::from(q) * i128::from(d) + r;
        sdiv_cases.push(((num >> 64) as u64, num as u64, d as u64));
    }
    snippets.push(("idiv rcx (128/64)", asm_bytes(|a| a.idiv(rcx)), sdiv_cases));

    // 3. `mul rcx`, `imul rcx`, and `mulx` (including known-u32 & power-of-two fast paths)!
    let mul_edges = [
        0u64,
        1,
        2,
        1u64 << 17,
        0xFFFF_FFFF,
        0x1_0000_0000,
        i64::MAX as u64,
        i64::MIN as u64,
        u64::MAX,
        0xAAAA_AAAA_AAAA_AAAB,
        0x0123_4567_89AB_CDEF,
    ];
    let mut mul_cases = Vec::new();
    for &a in &mul_edges {
        for &b in &mul_edges {
            mul_cases.push((0, a, b));
        }
    }
    snippets.push(("mul rcx", asm_bytes(|a| a.mul(rcx)), mul_cases.clone()));
    snippets.push(("imul rcx", asm_bytes(|a| a.imul(rcx)), mul_cases.clone()));
    if has_bmi2 {
        snippets.push((
            "mulx u32*u32",
            asm_bytes(|a| {
                a.mov(edx, eax)?;
                a.mov(r8d, ecx)?;
                a.mulx(rdx, rax, r8)
            }),
            mul_cases.clone(),
        ));
        snippets.push((
            "mulx u32*u64",
            asm_bytes(|a| {
                a.mov(edx, eax)?;
                a.mulx(rdx, rax, rcx)
            }),
            mul_cases.clone(),
        ));
        snippets.push((
            "mulx pow2",
            asm_bytes(|a| {
                a.mov(rdx, 1u64 << 17)?;
                a.mulx(rdx, rax, rcx)
            }),
            mul_cases,
        ));
    }

    let stride = 64u64;
    let mut prog = Program::new();
    for (i, (_, code, _)) in snippets.iter().enumerate() {
        prog = prog.bytes(CODE_BASE + (i as u64) * stride, code);
    }
    let discovered = prog.discover();
    let func_refs: Vec<&cfg::Function> = discovered.values().collect();
    let Some(built) = build_wasm_module(
        "hd_mul_div",
        &func_refs,
        MemoryModel::Base(GuestBase::Symbol),
        &[],
    ) else {
        eprintln!("SKIP host_diff_knuth_udiv128_sdiv128_and_mul128: no LLVM/node");
        return;
    };

    let rx = host_native::exec_memory(snippets.len() * stride as usize).expect("exec_memory");
    let mut wasm_cases = Vec::new();
    let mut host_results = Vec::new();
    let mut meta = Vec::new();

    for (snip_idx, (_, code, cases)) in snippets.iter().enumerate() {
        let va = CODE_BASE + (snip_idx as u64) * stride;
        let slot = unsafe { rx.add(snip_idx * stride as usize) };
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), slot, code.len()) };

        for (ci, &(rdx_v, rax_v, rcx_v)) in cases.iter().enumerate() {
            let mut ctx = host_native::GprCtx::default();
            ctx.regs[0] = rax_v;
            ctx.regs[1] = rcx_v;
            ctx.regs[2] = rdx_v;
            unsafe { host_native::call_gpr(slot, &mut ctx) };
            let h_cf = (ctx.rflags & 1) != 0;
            let h_of = ((ctx.rflags >> 11) & 1) != 0;
            host_results.push((ctx.regs[0], ctx.regs[2], h_cf, h_of));

            let mut wc = WasmCase::new(va);
            wc.regs[RAX] = rax_v;
            wc.regs[RCX] = rcx_v;
            wc.regs[RDX] = rdx_v;
            wasm_cases.push(wc);
            meta.push((snip_idx, ci));
        }
    }

    let outcomes = run_wasm_cases(&built, &wasm_cases, false);
    let mut mismatches = Vec::new();
    for ((o, &(h_rax, h_rdx, h_cf, h_of)), &(snip_idx, ci)) in
        outcomes.iter().zip(&host_results).zip(&meta)
    {
        let (name, _, cases) = &snippets[snip_idx];
        let (in_rdx, in_rax, in_rcx) = cases[ci];
        if !o.error.is_empty() {
            mismatches.push(format!(
                "{name} case {ci} ({in_rdx:#x}:{in_rax:#x}, {in_rcx:#x}): trapped: {}",
                o.error
            ));
            continue;
        }
        if o.regs[RAX] != h_rax || o.regs[RDX] != h_rdx {
            mismatches.push(format!(
                "{name} case {ci} ({in_rdx:#x}:{in_rax:#x}, {in_rcx:#x}): got ({:#x}, {:#x}), host ({h_rdx:#x}, {h_rax:#x})",
                o.regs[RDX], o.regs[RAX]
            ));
        }
        if (name.starts_with("mul ") || name.starts_with("imul "))
            && (o.flags[0] != h_cf || o.flags[5] != h_of)
        {
            mismatches.push(format!(
                "{name} case {ci}: CF/OF = ({}, {}), host ({h_cf}, {h_of})",
                o.flags[0], o.flags[5]
            ));
        }
    }
    assert!(
        mismatches.is_empty(),
        "host_diff_knuth_udiv128_sdiv128_and_mul128: {} mismatches:\n{}",
        mismatches.len(),
        mismatches.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn host_diff_vector_fp_shuffle_convert_and_blend_edge_cases() {
    if !is_x86_feature_detected!("ssse3") || !is_x86_feature_detected!("sse4.1") {
        eprintln!("SKIP host_diff_vector_fp_shuffle_convert_and_blend_edge_cases: host lacks SSE4.1");
        return;
    }

    let asm_bytes = |build: fn(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>| -> Vec<u8> {
        let mut a = CodeAssembler::new(64).unwrap();
        build(&mut a).unwrap();
        a.ret().unwrap();
        a.assemble(0x1000).unwrap()
    };

    let f32_vec = |lanes: [u32; 4]| -> [u8; 16] {
        let mut out = [0u8; 16];
        for (i, w) in lanes.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    };
    let f64_vec = |lanes: [u64; 2]| -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&lanes[0].to_le_bytes());
        out[8..16].copy_from_slice(&lanes[1].to_le_bytes());
        out
    };

    // Edge IEEE-754 f32 bit patterns: -0.0, +0.0, qNaN, +Inf, -Inf, subnormal, INT_MIN/MAX overflow.
    const POS_ZERO: u32 = 0x0000_0000;
    const NEG_ZERO: u32 = 0x8000_0000;
    const QNAN: u32 = 0x7FC0_0000;
    const POS_INF: u32 = 0x7F80_0000;
    const NEG_INF: u32 = 0xFF80_0000;
    const SUBNORM: u32 = 0x0000_0001;
    const NEG_SUBNORM: u32 = 0x8000_0001;
    const ONE_F: u32 = 0x3F80_0000;
    const NEG_HALF_F: u32 = 0xBF00_0000;
    const TWO_HALF_F: u32 = 0x4020_0000; // 2.5 -> ties-to-even = 2
    const HUGE_POS: u32 = 0x4F00_0000; // 2^31 (overflows i32 -> 0x80000000!)
    const HUGE_NEG: u32 = 0xCF00_0001; // < -2^31 (overflows i32 -> 0x80000000!)

    let f32_inputs = [
        f32_vec([NEG_ZERO, POS_ZERO, QNAN, ONE_F]),
        f32_vec([POS_ZERO, NEG_ZERO, ONE_F, QNAN]),
        f32_vec([POS_INF, NEG_INF, SUBNORM, NEG_SUBNORM]),
        f32_vec([HUGE_POS, HUGE_NEG, TWO_HALF_F, NEG_HALF_F]),
    ];
    let f64_inputs = [
        f64_vec([0x8000_0000_0000_0000, 0x7FF8_0000_0000_0000]), // -0.0, qNaN
        f64_vec([0x0000_0000_0000_0000, 0x3FF0_0000_0000_0000]), // +0.0, 1.0
        f64_vec([0x7FF0_0000_0000_0000, 0x0000_0000_0000_0001]), // +Inf, subnormal
    ];
    // Shuffle control bytes with high-bit zeroing (>= 0x80) and out-of-range low bits (0x10..0x7F).
    let shuf_masks = [
        [0, 15, 0x80, 0xFF, 0x10, 0x1F, 0x7F, 0x81, 3, 2, 1, 0, 0xF0, 0x25, 0x3E, 0x07],
        [0x80; 16],
        [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
    ];
    let blend_masks = [
        f32_vec([0x8000_0000, 0x7FFF_FFFF, 0xFFFF_FFFF, 0x0000_0000]),
        f32_vec([0x0000_0000, 0x8000_0001, 0x0000_0000, 0x8000_0000]),
    ];

    type SimdSnippet = (&'static str, Vec<u8>, Vec<[[u8; 16]; 4]>);
    let snippets: Vec<SimdSnippet> = vec![
        // minps / maxps with NaN, -0.0, +0.0, ±Inf, subnormals, plus aliased `minps xmm0, xmm0`.
        (
            "minps+maxps+alias",
            asm_bytes(|a| {
                a.movaps(xmm4, xmm0)?;
                a.minps(xmm0, xmm1)?;
                a.maxps(xmm4, xmm1)?;
                a.movaps(xmm2, xmm1)?;
                a.minps(xmm2, xmm2)?;
                a.movaps(xmm1, xmm4)
            }),
            f32_inputs
                .iter()
                .flat_map(|&a| f32_inputs.iter().map(move |&b| [a, b, [0; 16], [0; 16]]))
                .collect(),
        ),
        // minpd / maxpd with NaN, -0.0, +0.0, ±Inf, subnormals.
        (
            "minpd+maxpd",
            asm_bytes(|a| {
                a.movapd(xmm4, xmm0)?;
                a.minpd(xmm0, xmm1)?;
                a.maxpd(xmm4, xmm1)?;
                a.movapd(xmm1, xmm4)
            }),
            f64_inputs
                .iter()
                .flat_map(|&a| f64_inputs.iter().map(move |&b| [a, b, [0; 16], [0; 16]]))
                .collect(),
        ),
        // cvttps2dq + cvtps2dq (INT_MIN 0x80000000 saturation on overflow/NaN/Inf & ties-to-even).
        (
            "cvttps2dq+cvtps2dq",
            asm_bytes(|a| {
                a.cvttps2dq(xmm1, xmm0)?;
                a.cvtps2dq(xmm0, xmm0)
            }),
            f32_inputs
                .iter()
                .map(|&a| [a, [0; 16], [0; 16], [0; 16]])
                .collect(),
        ),
        // pshufb (high-bit zeroing + out-of-range index wrapping + aliased `pshufb xmm2, xmm2`).
        (
            "pshufb+alias",
            asm_bytes(|a| {
                a.pshufb(xmm0, xmm1)?;
                a.pshufb(xmm2, xmm2)
            }),
            shuf_masks
                .iter()
                .map(|&m| {
                    let src = [0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87, 0x98, 0xA9, 0xBA, 0xCB, 0xDC, 0xED, 0xFE, 0x0F];
                    [src, m, m, [0; 16]]
                })
                .collect(),
        ),
        // pshufd + shufps + unpcklps + unpckhps + blendvps (sign-bit mask selection).
        (
            "shuf+unpck+blendvps",
            asm_bytes(|a| {
                a.pshufd(xmm4, xmm0, 0x1B)?;
                a.shufps(xmm4, xmm1, 0x8D)?;
                a.movaps(xmm5, xmm0)?;
                a.unpcklps(xmm5, xmm1)?;
                a.movaps(xmm6, xmm0)?;
                a.unpckhps(xmm6, xmm1)?;
                // blendvps uses implicit xmm0 as mask!
                a.movaps(xmm0, xmm2)?;
                a.blendvps(xmm4, xmm5)?;
                a.movaps(xmm0, xmm4)?;
                a.movaps(xmm1, xmm6)
            }),
            blend_masks
                .iter()
                .flat_map(|&m| {
                    f32_inputs
                        .iter()
                        .take(2)
                        .map(move |&a| [a, f32_inputs[2], m, [0; 16]])
                })
                .collect(),
        ),
    ];

    let stride = 64u64;
    let mut prog = Program::new();
    for (i, (_, code, _)) in snippets.iter().enumerate() {
        prog = prog.bytes(CODE_BASE + (i as u64) * stride, code);
    }
    let discovered = prog.discover();
    let func_refs: Vec<&cfg::Function> = discovered.values().collect();
    let Some(built) = build_wasm_module(
        "hd_vec_fp_shuf",
        &func_refs,
        MemoryModel::Base(GuestBase::Symbol),
        &[],
    ) else {
        eprintln!("SKIP host_diff_vector_fp_shuffle_convert_and_blend_edge_cases: no LLVM/node");
        return;
    };

    let rx = host_native::exec_memory(snippets.len() * stride as usize).expect("exec_memory");
    let mut wasm_cases = Vec::new();
    let mut host_results = Vec::new();
    let mut meta = Vec::new();

    for (snip_idx, (_, code, cases)) in snippets.iter().enumerate() {
        let va = CODE_BASE + (snip_idx as u64) * stride;
        let slot = unsafe { rx.add(snip_idx * stride as usize) };
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), slot, code.len()) };

        for (ci, inp) in cases.iter().enumerate() {
            let mut ctx = host_native::SimdCtx::default();
            ctx.xmms[..4].copy_from_slice(inp);
            unsafe { host_native::call_xmm(slot, &mut ctx) };
            host_results.push([ctx.xmms[0], ctx.xmms[1], ctx.xmms[2]]);

            let mut wc = WasmCase::new(va);
            wc.read_xmms = true;
            wc.xmms[..4].copy_from_slice(inp);
            wasm_cases.push(wc);
            meta.push((snip_idx, ci));
        }
    }

    let outcomes = run_wasm_cases(&built, &wasm_cases, false);
    let mut mismatches = Vec::new();
    for ((o, h), &(snip_idx, ci)) in outcomes.iter().zip(&host_results).zip(&meta) {
        let name = snippets[snip_idx].0;
        if !o.error.is_empty() {
            mismatches.push(format!("{name} case {ci}: trapped: {}", o.error));
            continue;
        }
        for (reg, host_reg) in h.iter().enumerate().take(3) {
            if o.xmms[reg] != *host_reg {
                mismatches.push(format!(
                    "{name} case {ci}: xmm{reg} = {:02x?}, host {:02x?}",
                    o.xmms[reg], host_reg
                ));
            }
        }
    }
    assert!(
        mismatches.is_empty(),
        "host_diff_vector_fp_shuffle_convert_and_blend_edge_cases: {} mismatches:\n{}",
        mismatches.len(),
        mismatches.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
    );
}
