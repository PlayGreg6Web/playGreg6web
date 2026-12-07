//! IR-shape and end-to-end Wasm64 execution tests for:
//! 1. Dominated `mem_cache` survival across branching `Windowed` / `PageTable` loads and
//!    provably-disjoint stores (plus proper invalidation on aliasing and 64 KiB double-mapped
//!    physical-page aliasing).
//! 2. Sub-range slot cache hits (`single_slot_bytes`) in `CachedWindowAddr` / `CachedPageAddr`
//!    with sound dirty-bit tracking (both in-slot and straddling slot boundaries).
//! 3. `MemoryModel::PageTable` multi-base & indexed burst coalescing (fast path + cold straddle
//!    fallback).
//! 4. `MemoryModel::Windowed` stack-flat `rep stos`/`rep movs` (zero window overhead) and
//!    single-slot in-window `rep movs` (flat->window, window->flat, window->window, overlapping
//!    `memmove`, overlapping forward pattern-copy fallback, and cross-slot fallback).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;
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
use playgta6_recomp::lift::{
    GUEST_BASE_SYMBOL, GuestBase, MemoryModel, STATE_FLAGS_OFFSET, STATE_GPR_OFFSET,
    STATE_XMM_OFFSET, function_symbol, lift_module_with,
};

const RAX: usize = 0;
const RCX: usize = 1;
const RDX: usize = 2;
const RSP: usize = 4;
const RSI: usize = 6;
const RDI: usize = 7;

const STATE_ADDR: u64 = 0x10_0000;
const STACK_TOP: u64 = 0x17_0000;
const FLAT_DATA: u64 = 0x18_0000;
const CODE_BASE: u64 = 0x30_0000;
const GUEST_BASE: u64 = 0x80_0000;
const WINDOW_BASE: u64 = 0x400_0000;
const WINDOW_SLOTS: u64 = 16;
const WINDOW_SIZE: u64 = WINDOW_SLOTS * SLOT_BYTES;
const PAGE_TABLE_PAGES: u64 = (WINDOW_BASE + WINDOW_SIZE) >> 16;
const MEMORY_BYTES: u64 = 16 << 20;
const DF_ADDR: u64 = STATE_ADDR + STATE_FLAGS_OFFSET + 6;

static UNIQUE_ID: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(tag: &str) -> PathBuf {
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    let seq = UNIQUE_ID.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!("pg6_{tag}_{}_{stamp}_{seq}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

struct Program {
    sections: Vec<(u64, Vec<u8>)>,
    entries: Vec<u64>,
}

impl Program {
    fn new() -> Self {
        Self { sections: Vec::new(), entries: Vec::new() }
    }

    fn asm(
        mut self,
        va: u64,
        build: impl FnOnce(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>,
    ) -> Self {
        let mut a = CodeAssembler::new(64).expect("assembler");
        build(&mut a).expect("assemble");
        self.sections.push((va, a.assemble(va).expect("encode")));
        self.entries.push(va);
        self
    }

    fn discover(&self) -> BTreeMap<u64, cfg::Function> {
        let sections = self.sections.iter().map(|(va, data)| CodeSection::new(*va, data, true)).collect();
        discover::discover(&CodeImage::new(0, sections, self.entries.clone())).functions
    }

    fn function(&self, entry: u64) -> cfg::Function {
        self.discover().remove(&entry).unwrap_or_else(|| panic!("missing function {entry:#x}"))
    }
}

fn lift_mod_ir(
    model: MemoryModel,
    build: impl FnOnce(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>,
) -> String {
    let f = Program::new().asm(0x1000, build).function(0x1000);
    let m = lift_module_with([&f], model).expect("lifts");
    assert!(m.functions[0].unsupported.is_empty(), "{:?}", m.functions[0].unsupported);
    m.ir
}

fn window_model(check: WindowCheck, stack_flat: bool, contiguous_runs: bool) -> MemoryModel {
    MemoryModel::Windowed(Window {
        flat: GuestBase::Symbol,
        base: WINDOW_BASE,
        size: WINDOW_SIZE,
        check,
        stack_flat,
        contiguous_runs,
    })
}

fn page_model(stack_flat: bool, contiguous_runs: bool) -> MemoryModel {
    MemoryModel::PageTable {
        pages: PAGE_TABLE_PAGES,
        stack: stack_flat.then_some(GuestBase::Symbol),
        contiguous_runs,
    }
}

fn count_fn_lines(ir: &str, predicate: impl Fn(&str) -> bool) -> usize {
    let mut in_fn = false;
    let mut count = 0;
    for line in ir.lines() {
        if line.starts_with("define ") && line.contains("@sub_1000(") {
            in_fn = true;
            continue;
        }
        if in_fn {
            if line == "}" {
                break;
            }
            if predicate(line) {
                count += 1;
            }
        }
    }
    count
}

fn is_guest_i64_load(l: &str) -> bool {
    l.contains("load i64, ptr ")
        && !l.contains("%state")
        && !l.contains("%r")
        && !l.contains("@__playgta6_guest_base")
        && !l.contains("align 8")
}

// ================================================================================================
// 1. IR-shape tests
// ================================================================================================

#[test]
fn mem_cache_survives_branching_loads_and_disjoint_stores_across_models() {
    // 1. Stack spill `[rsp+8]` survives a branching heap load `[rcx]` and forwards to `[rsp+8]`.
    let stack_across_load = |a: &mut CodeAssembler| -> Result<(), iced_x86::IcedError> {
        a.mov(qword_ptr(rsp + 8), rax)?;
        a.mov(rdx, qword_ptr(rcx))?;
        a.add(rdx, qword_ptr(rsp + 8))?;
        a.mov(rax, rdx)?;
        a.ret()
    };
    for (name, model) in [
        ("window", window_model(WindowCheck::Branch, true, false)),
        ("window-runs", window_model(WindowCheck::Branch, true, true)),
        ("window-select", window_model(WindowCheck::Select, true, false)),
        ("window-outline", window_model(WindowCheck::Outline, true, false)),
        ("page", page_model(true, false)),
        ("page-runs", page_model(true, true)),
    ] {
        let ir = lift_mod_ir(model, stack_across_load);
        assert_eq!(
            count_fn_lines(&ir, is_guest_i64_load),
            1,
            "{name}: stack spill [rsp+8] must forward across branching [rcx] load:\n{ir}"
        );
    }

    // 2. Heap load `[rcx]` survives a provably-disjoint branching store `[rcx + 0x2000]`
    //    (span > BURST_MAX_SPAN so it exercises non-burst branching `guest_store` directly) across
    //    ALL memory models and forwards to the second read of `[rcx]` (1 guest load total).
    let disjoint_store = |a: &mut CodeAssembler| -> Result<(), iced_x86::IcedError> {
        a.mov(rax, qword_ptr(rcx))?;
        a.mov(qword_ptr(rcx + 0x2000), rdx)?;
        a.add(rax, qword_ptr(rcx))?;
        a.ret()
    };
    for (name, model) in [
        ("base", MemoryModel::default()),
        ("window", window_model(WindowCheck::Branch, true, false)),
        ("window-runs", window_model(WindowCheck::Branch, true, true)),
        ("window-select", window_model(WindowCheck::Select, true, false)),
        ("window-outline", window_model(WindowCheck::Outline, true, false)),
        ("page", page_model(true, false)),
        ("page-runs", page_model(true, true)),
    ] {
        let ir = lift_mod_ir(model, disjoint_store);
        assert_eq!(
            count_fn_lines(&ir, is_guest_i64_load),
            1,
            "{name}: [rcx] load must forward across disjoint branching [rcx+0x2000] store:\n{ir}"
        );
    }

    // 2b. Inside a coalesced burst (`[rcx]` + `[rcx+8]` + `[rcx]`), forwarding ALSO eliminates the
    //     second load in BOTH the fast arm (`gbf`) and slow arm (`gbs`), leaving 2 loads total
    //     (1 per arm) instead of 4.
    let burst_disjoint = |a: &mut CodeAssembler| -> Result<(), iced_x86::IcedError> {
        a.mov(rax, qword_ptr(rcx))?;
        a.mov(qword_ptr(rcx + 8), rdx)?;
        a.add(rax, qword_ptr(rcx))?;
        a.ret()
    };
    for (name, model) in [
        ("window", window_model(WindowCheck::Branch, true, false)),
        ("page", page_model(true, false)),
    ] {
        let ir = lift_mod_ir(model, burst_disjoint);
        assert_eq!(
            count_fn_lines(&ir, is_guest_i64_load),
            2,
            "{name}: burst [rcx] load must forward across [rcx+8] in both fast & slow arms:\n{ir}"
        );
    }

    // 3. Soundness: aliasing store `[rdx]` MUST invalidate `[rcx]` in `mem_cache`.
    let aliasing_store = |a: &mut CodeAssembler| -> Result<(), iced_x86::IcedError> {
        a.mov(rax, qword_ptr(rcx))?;
        a.mov(qword_ptr(rdx), r8)?;
        a.add(rax, qword_ptr(rcx))?;
        a.ret()
    };
    for (name, model) in [
        ("window", window_model(WindowCheck::Branch, true, false)),
        ("page", page_model(true, false)),
    ] {
        let ir = lift_mod_ir(model, aliasing_store);
        assert_eq!(
            count_fn_lines(&ir, is_guest_i64_load),
            2,
            "{name}: unknown-pointer store [rdx] must invalidate [rcx] in mem_cache:\n{ir}"
        );
    }

    // 4. Soundness: 64 KiB-separated store `[rcx + 0x10000]` MUST invalidate `[rcx]` under table
    //    models (two slots can alias the same 64 KiB physical page in a ring buffer).
    let page_alias_store = |a: &mut CodeAssembler| -> Result<(), iced_x86::IcedError> {
        a.mov(rax, qword_ptr(rcx))?;
        a.mov(qword_ptr(rcx + 0x1_0000), rdx)?;
        a.add(rax, qword_ptr(rcx))?;
        a.ret()
    };
    for (name, model) in [
        ("window", window_model(WindowCheck::Branch, true, false)),
        ("page", page_model(true, false)),
    ] {
        let ir = lift_mod_ir(model, page_alias_store);
        assert_eq!(
            count_fn_lines(&ir, is_guest_i64_load),
            2,
            "{name}: [rcx + 0x10000] store must invalidate [rcx] under table models:\n{ir}"
        );
    }
}

#[test]
fn subrange_slot_cache_hits_and_dirty_mark_soundness() {
    // 1. `movups xmm0, [rcx]; movss [rcx+12], xmm1`: shares ONE table lookup, emits dirty mark.
    let load16_store4 = |a: &mut CodeAssembler| -> Result<(), iced_x86::IcedError> {
        a.movups(xmm0, xmmword_ptr(rcx))?;
        a.movss(dword_ptr(rcx + 12), xmm1)?;
        a.ret()
    };
    for (name, model, sym, expect_dirty) in [
        ("window", window_model(WindowCheck::Branch, true, false), WINDOW_TABLE_SYMBOL, true),
        ("window-runs", window_model(WindowCheck::Branch, true, true), WINDOW_TABLE_SYMBOL, true),
        ("page", page_model(true, false), PAGE_TABLE_SYMBOL, false),
        ("page-runs", page_model(true, true), PAGE_TABLE_SYMBOL, false),
    ] {
        let ir = lift_mod_ir(model, load16_store4);
        assert_eq!(
            count_fn_lines(&ir, |l| l.contains(&format!("@{sym}"))),
            1,
            "{name}: movups [rcx] + movss [rcx+12] must share ONE {sym} lookup:\n{ir}"
        );
        if expect_dirty {
            assert!(
                count_fn_lines(&ir, |l| l.contains("store atomic i8 1, ptr ")) >= 1,
                "{name}: sub-range store after load must emit dirty mark:\n{ir}"
            );
        }
    }

    // 2. `movups [rcx], xmm0; movss [rcx+12], xmm1`: shares ONE lookup AND reuses dirty mark.
    let store16_store4 = |a: &mut CodeAssembler| -> Result<(), iced_x86::IcedError> {
        a.movups(xmmword_ptr(rcx), xmm0)?;
        a.movss(dword_ptr(rcx + 12), xmm1)?;
        a.ret()
    };
    for (name, runs) in [("window", false), ("window-runs", true)] {
        let ir = lift_mod_ir(window_model(WindowCheck::Branch, true, runs), store16_store4);
        assert_eq!(
            count_fn_lines(&ir, |l| l.contains(&format!("@{WINDOW_TABLE_SYMBOL}"))),
            1,
            "{name}: store16 + sub-range store4 must share ONE window_table lookup:\n{ir}"
        );
        assert_eq!(
            count_fn_lines(&ir, |l| l.contains("load atomic i8, ptr ")),
            1,
            "{name}: sub-range store4 covered by prior store16 dirty mark must NOT re-mark:\n{ir}"
        );
    }

    // 3. `mov rax, [rcx]; mov [rcx+4], edx`: 8-byte load + 4-byte store at +4 reuses 1 lookup.
    let load8_store4 = |a: &mut CodeAssembler| -> Result<(), iced_x86::IcedError> {
        a.mov(rax, qword_ptr(rcx))?;
        a.mov(dword_ptr(rcx + 4), edx)?;
        a.ret()
    };
    for (name, model, sym) in [
        ("window", window_model(WindowCheck::Branch, true, false), WINDOW_TABLE_SYMBOL),
        ("page", page_model(true, false), PAGE_TABLE_SYMBOL),
    ] {
        let ir = lift_mod_ir(model, load8_store4);
        assert_eq!(
            count_fn_lines(&ir, |l| l.contains(&format!("@{sym}"))),
            1,
            "{name}: mov rax, [rcx]; mov [rcx+4], edx must share ONE {sym} lookup:\n{ir}"
        );
    }

    // 4. Soundness: 4-byte load `[rcx]` followed by 4-byte load `[rcx+4]` MUST NOT hit
    //    `single_slot_bytes = 4` (2 table lookups).
    let out_of_range = |a: &mut CodeAssembler| -> Result<(), iced_x86::IcedError> {
        a.mov(eax, dword_ptr(rcx))?;
        a.add(eax, dword_ptr(rcx + 4))?;
        a.ret()
    };
    for (name, model, sym) in [
        ("window-runs", window_model(WindowCheck::Branch, true, true), WINDOW_TABLE_SYMBOL),
        ("page-runs", page_model(true, true), PAGE_TABLE_SYMBOL),
    ] {
        let ir = lift_mod_ir(model, out_of_range);
        assert_eq!(
            count_fn_lines(&ir, |l| l.contains(&format!("@{sym}"))),
            2,
            "{name}: [rcx+4] after 4-byte load [rcx] must NOT hit single_slot_bytes=4:\n{ir}"
        );
    }
}

#[test]
fn page_table_burst_coalescing_ir_shape() {
    let struct_burst = |a: &mut CodeAssembler| -> Result<(), iced_x86::IcedError> {
        a.mov(rax, qword_ptr(rcx))?;
        a.add(rax, qword_ptr(rcx + 8))?;
        a.add(rax, qword_ptr(rcx + 16))?;
        a.mov(qword_ptr(rcx + 24), rax)?;
        a.ret()
    };
    for (name, runs) in [("page", false), ("page-runs", true)] {
        let ir = lift_mod_ir(page_model(true, runs), struct_burst);
        assert_eq!(ir.matches("\ngbf").count(), 1, "{name}:\n{ir}");
        assert_eq!(ir.matches("\ngbs").count(), 1, "{name}:\n{ir}");
        assert_eq!(
            count_fn_lines(&ir, |l| l.contains(&format!("@{PAGE_TABLE_SYMBOL}"))),
            1,
            "{name}: 4-access PageTable burst must emit ONE page_table lookup:\n{ir}"
        );
        assert!(ir.contains("@__playgta6_guest_read") && ir.contains("@__playgta6_slow_store8"));
    }

    // Dual-base interleaved burst: 1 `gbf`/`gbs`, 2 page_table lookups.
    let dual_ir = lift_mod_ir(page_model(true, false), |a| {
        for k in 0..4i32 {
            let off = k * 16;
            a.vmovdqu(xmm0, xmmword_ptr(rcx + off))?;
            a.vpaddd(xmm0, xmm0, xmm0)?;
            a.vmovdqu(xmmword_ptr(rdx + off), xmm0)?;
        }
        a.ret()
    });
    assert_eq!(dual_ir.matches("\ngbf").count(), 1, "{dual_ir}");
    assert_eq!(count_fn_lines(&dual_ir, |l| l.contains(&format!("@{PAGE_TABLE_SYMBOL}"))), 2);

    // Indexed `[rcx + rsi*8 + disp]` burst: 1 `gbf`, 1 page_table lookup.
    let idx_ir = lift_mod_ir(page_model(true, false), |a| {
        a.mov(rax, qword_ptr(rcx + rsi * 8))?;
        a.add(rax, qword_ptr(rcx + rsi * 8 + 8))?;
        a.add(rax, qword_ptr(rcx + rsi * 8 + 16))?;
        a.mov(qword_ptr(rcx + rsi * 8 + 24), rax)?;
        a.ret()
    });
    assert_eq!(idx_ir.matches("\ngbf").count(), 1, "{idx_ir}");
    assert_eq!(count_fn_lines(&idx_ir, |l| l.contains(&format!("@{PAGE_TABLE_SYMBOL}"))), 1);

    // Stack-flat `rbp` dropped from dual-base PageTable burst when `stack: Some(_)`.
    let sdual_ir = lift_mod_ir(page_model(true, false), |a| {
        a.push(rbp)?;
        a.mov(rbp, rsp)?;
        a.sub(rsp, 0x40)?;
        a.vmovdqu(xmm0, xmmword_ptr(rcx))?;
        a.vmovdqu(xmmword_ptr(rbp - 0x10), xmm0)?;
        a.vmovdqu(xmm1, xmmword_ptr(rcx + 16))?;
        a.vmovdqu(xmmword_ptr(rbp - 0x20), xmm1)?;
        a.add(rsp, 0x40)?;
        a.pop(rbp)?;
        a.ret()
    });
    assert_eq!(count_fn_lines(&sdual_ir, |l| l.contains(&format!("@{PAGE_TABLE_SYMBOL}"))), 1);
}

#[test]
fn stack_flat_and_single_slot_window_rep_movs_stos_ir_shape() {
    // 1. Stack-flat `rep stosq` (with and without `cld`): zero window overhead, emits llvm.memset.
    for with_cld in [true, false] {
        let stack_stos = |a: &mut CodeAssembler| -> Result<(), iced_x86::IcedError> {
            a.sub(rsp, 0x80)?;
            if with_cld {
                a.cld()?;
            }
            a.lea(rdi, qword_ptr(rsp + 0x20))?;
            a.xor(eax, eax)?;
            a.mov(ecx, 8)?;
            a.rep().stosq()?;
            a.add(rsp, 0x80)?;
            a.ret()
        };
        for (name, check) in [
            ("window", WindowCheck::Branch),
            ("window-outline", WindowCheck::Outline),
            ("window-select", WindowCheck::Select),
        ] {
            let ir = lift_mod_ir(window_model(check, true, false), stack_stos);
            assert!(
                !ir.contains(WINDOW_TABLE_SYMBOL)
                    && !ir.contains(WINDOW_DIRTY_SYMBOL)
                    && !ir.contains("__playgta6_guest_memset")
                    && ir.contains("@llvm.memset.p0.i64("),
                "{name} (cld={with_cld}): stack-flat rep stosq failed:\n{ir}"
            );
        }
    }

    // 2. Stack-flat non-splat `rep stosd`: pure `rep_fill`, zero window overhead, zero slow loop.
    let fill_ir = lift_mod_ir(window_model(WindowCheck::Branch, true, false), |a| {
        a.sub(rsp, 0x80)?;
        a.lea(rdi, qword_ptr(rsp + 0x20))?;
        a.mov(eax, 0x3F80_0000)?;
        a.mov(ecx, 8)?;
        a.rep().stosd()?;
        a.add(rsp, 0x80)?;
        a.ret()
    });
    assert!(
        !fill_ir.contains(WINDOW_TABLE_SYMBOL)
            && !fill_ir.contains(WINDOW_DIRTY_SYMBOL)
            && !fill_ir.contains("rep_head:")
            && fill_ir.contains("rep_fill"),
        "{fill_ir}"
    );

    // 3. Stack-to-stack `rep movsq` (with & without `cld`): zero window overhead, emits llvm.memmove.
    for with_cld in [true, false] {
        let ir = lift_mod_ir(window_model(WindowCheck::Branch, true, false), |a| {
            a.sub(rsp, 0x80)?;
            if with_cld {
                a.cld()?;
            }
            a.lea(rsi, qword_ptr(rsp + 0x10))?;
            a.lea(rdi, qword_ptr(rsp + 0x40))?;
            a.mov(ecx, 4)?;
            a.rep().movsq()?;
            a.add(rsp, 0x80)?;
            a.ret()
        });
        assert!(
            !ir.contains(WINDOW_TABLE_SYMBOL)
                && !ir.contains(WINDOW_DIRTY_SYMBOL)
                && !ir.contains("__playgta6_guest_memmove")
                && ir.contains("@llvm.memmove.p0.p0.i64("),
            "stack-to-stack rep movsq (cld={with_cld}):\n{ir}"
        );
    }

    // 4. Soundness: dynamic count `rcx` MUST still check window bounds.
    let dyn_ir = lift_mod_ir(window_model(WindowCheck::Branch, true, false), |a| {
        a.sub(rsp, 0x80)?;
        a.lea(rdi, qword_ptr(rsp + 0x20))?;
        a.xor(eax, eax)?;
        a.rep().stosq()?;
        a.add(rsp, 0x80)?;
        a.ret()
    });
    assert!(dyn_ir.contains(WINDOW_TABLE_SYMBOL), "{dyn_ir}");

    // 5. Non-stack `rep movsq`: single-slot in-window fast path + conditional dst dirty mark.
    let movs_ir = lift_mod_ir(window_model(WindowCheck::Branch, true, false), |a| {
        a.rep().movsq()?;
        a.ret()
    });
    assert!(
        movs_ir.contains("rep_mwin")
            && movs_ir.contains("rep_mmdirty")
            && movs_ir.contains("@llvm.memmove.p0.p0.i64(")
            && movs_ir.contains("@__playgta6_guest_memmove("),
        "{movs_ir}"
    );
    assert_eq!(count_fn_lines(&movs_ir, |l| l.contains("store atomic i8 1, ptr ")), 1);

    // 6. Half-stack `rep movsq` (`dst` stack-flat, `src` dynamic): zero dirty marks.
    let h2s_ir = lift_mod_ir(window_model(WindowCheck::Branch, true, false), |a| {
        a.sub(rsp, 0x80)?;
        a.lea(rdi, qword_ptr(rsp + 0x20))?;
        a.mov(ecx, 4)?;
        a.rep().movsq()?;
        a.add(rsp, 0x80)?;
        a.ret()
    });
    assert!(
        !h2s_ir.contains("rep_mmdirty")
            && !h2s_ir.contains(WINDOW_DIRTY_SYMBOL)
            && h2s_ir.contains("@llvm.memmove.p0.p0.i64("),
        "{h2s_ir}"
    );
}

// ================================================================================================
// 2. Wasm64 Node execution harness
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
            let ok = Command::new(&node)
                .args(["-e", "new WebAssembly.Memory({initial:1n,maximum:1n,address:'i64'})"])
                .output()
                .ok()?
                .status
                .success();
            ok.then_some(ExecTools { llvm, linker, linker_is_rust_lld, node })
        })
        .as_ref()
}

struct WasmCase {
    entry: u64,
    regs: [u64; 16],
    df: bool,
    xmms: [[u8; 16]; 16],
    mem: Vec<(u64, Vec<u8>)>,
    reads: Vec<(u64, usize)>,
}

impl WasmCase {
    fn new(entry: u64) -> Self {
        let mut regs = [0u64; 16];
        regs[RSP] = STACK_TOP - 8;
        Self { entry, regs, df: false, xmms: [[0u8; 16]; 16], mem: Vec::new(), reads: Vec::new() }
    }
}

struct WasmOutcome {
    error: String,
    regs: [u64; 16],
    xmms: [[u8; 16]; 16],
    mem: Vec<Vec<u8>>,
    dirty: Vec<u64>,
}

fn harness_ir(entries: &[u64], model: MemoryModel, shared: bool, slot_map: &[(u64, u64)]) -> String {
    let mut ir = format!(
        "target triple = \"wasm64-unknown-unknown\"\n\
         @{GUEST_BASE_SYMBOL} = global i64 {GUEST_BASE}, align 8\n\
         @__pg6_scratch = internal global [64 x i8] zeroinitializer, align 16\n"
    );
    if matches!(model, MemoryModel::Windowed(_)) {
        let mut deltas = vec![GUEST_WINDOW_TRAP_DELTA; WINDOW_SLOTS as usize];
        for &(slot, host_addr) in slot_map {
            deltas[slot as usize] = host_addr.wrapping_sub(WINDOW_BASE + slot * SLOT_BYTES);
        }
        let s: Vec<String> = deltas.iter().map(|d| format!("i64 {}", *d as i64)).collect();
        let _ = writeln!(ir, "@{WINDOW_TABLE_SYMBOL} = global [{WINDOW_SLOTS} x i64] [{}], align 8", s.join(", "));
        let _ = writeln!(ir, "@{WINDOW_DIRTY_SYMBOL} = global [{} x i8] zeroinitializer, align 1", WINDOW_SLOTS + 1);
    }
    if let MemoryModel::PageTable { pages, .. } = model {
        let mut deltas = vec![GUEST_WINDOW_TRAP_DELTA; (pages + 1) as usize];
        for s in 0..0x40u64.min(pages) {
            deltas[s as usize] = GUEST_BASE;
        }
        for &(slot, host_addr) in slot_map {
            let va = WINDOW_BASE + slot * SLOT_BYTES;
            let idx = va >> 16;
            if idx < pages {
                deltas[idx as usize] = host_addr.wrapping_sub(va);
            }
        }
        let s: Vec<String> = deltas.iter().map(|d| format!("i64 {}", *d as i64)).collect();
        let _ = writeln!(ir, "@{PAGE_TABLE_SYMBOL} = global [{} x i64] [{}], align 8", pages + 1, s.join(", "));
    }
    for &va in entries {
        let _ = writeln!(ir, "declare void @{}(ptr noundef)", function_symbol(va));
    }
    ir.push_str(
        "define void @__playgta6_indirect_call(ptr %s, i64 %t) #0 { unreachable }\n\
         define void @__playgta6_unimplemented(ptr %s, i64 %va) #0 { unreachable }\n\
         define void @__playgta6_divide_error(ptr %s, i64 %va) #0 { unreachable }\n\
         define void @__playgta6_trap(ptr %s, i64 %va) #0 { unreachable }\n\
         define ptr @__playgta6_guest_scratch() #0 { ret ptr @__pg6_scratch }\n",
    );
    match model {
        MemoryModel::Windowed(_) => {
            let _ = writeln!(
                ir,
                "define internal i64 @__pg6_xlate(i64 %va, i1 %mark) #0 {{\n\
                 entry: %rel = sub i64 %va, {wb}\n %in = icmp ult i64 %rel, {ws}\n br i1 %in, label %win, label %flat\n\
                 flat: %fb = load i64, ptr @{GUEST_BASE_SYMBOL}, align 8\n %fh = add i64 %va, %fb\n ret i64 %fh\n\
                 win: %slot = lshr i64 %rel, 16\n %tp = getelementptr i64, ptr @{WINDOW_TABLE_SYMBOL}, i64 %slot\n\
                 %d = load i64, ptr %tp, align 8\n br i1 %mark, label %dm, label %rw\n\
                 dm: %dp = getelementptr i8, ptr @{WINDOW_DIRTY_SYMBOL}, i64 %slot\n store i8 1, ptr %dp, align 1\n br label %rw\n\
                 rw: %wh = add i64 %va, %d\n ret i64 %wh\n}}",
                wb = WINDOW_BASE as i64,
                ws = WINDOW_SIZE as i64
            );
        }
        MemoryModel::PageTable { pages, .. } => {
            let _ = writeln!(
                ir,
                "define internal i64 @__pg6_xlate(i64 %va, i1 %mark) #0 {{\n\
                 entry: %raw = lshr i64 %va, 16\n %ok = icmp ult i64 %raw, {pages}\n\
                 %idx = select i1 %ok, i64 %raw, i64 {pages}\n\
                 %tp = getelementptr i64, ptr @{PAGE_TABLE_SYMBOL}, i64 %idx\n\
                 %d = load i64, ptr %tp, align 8\n %h = add i64 %va, %d\n ret i64 %h\n}}"
            );
        }
        MemoryModel::Base(_) => {
            let _ = writeln!(
                ir,
                "define internal i64 @__pg6_xlate(i64 %va, i1 %mark) #0 {{\n\
                 entry: %fb = load i64, ptr @{GUEST_BASE_SYMBOL}, align 8\n %fh = add i64 %va, %fb\n ret i64 %fh\n}}"
            );
        }
    }
    ir.push_str(
        "define ptr @__playgta6_guest_read(i64 %va, i64 %n) #0 {\n\
         entry: br label %L\n\
         L: %i = phi i64 [ 0, %entry ], [ %ni, %L ]\n %a = add i64 %va, %i\n\
         %h = call i64 @__pg6_xlate(i64 %a, i1 false)\n %sp = inttoptr i64 %h to ptr\n\
         %b = load i8, ptr %sp, align 1\n %dp = getelementptr i8, ptr @__pg6_scratch, i64 %i\n\
         store i8 %b, ptr %dp, align 1\n %ni = add i64 %i, 1\n %m = icmp ult i64 %ni, %n\n br i1 %m, label %L, label %D\n\
         D: ret ptr @__pg6_scratch\n}\n\
         define void @__playgta6_guest_write(i64 %va, i64 %n) #0 {\n\
         entry: br label %L\n\
         L: %i = phi i64 [ 0, %entry ], [ %ni, %L ]\n %sp = getelementptr i8, ptr @__pg6_scratch, i64 %i\n\
         %b = load i8, ptr %sp, align 1\n %a = add i64 %va, %i\n\
         %h = call i64 @__pg6_xlate(i64 %a, i1 true)\n %dp = inttoptr i64 %h to ptr\n\
         store i8 %b, ptr %dp, align 1\n %ni = add i64 %i, 1\n %m = icmp ult i64 %ni, %n\n br i1 %m, label %L, label %D\n\
         D: ret void\n}\n\
         define void @__playgta6_guest_memset(i64 %dst, i8 %val, i64 %n) #0 {\n\
         entry: %z = icmp eq i64 %n, 0\n br i1 %z, label %D, label %L\n\
         L: %i = phi i64 [ 0, %entry ], [ %ni, %L ]\n %a = add i64 %dst, %i\n\
         %h = call i64 @__pg6_xlate(i64 %a, i1 true)\n %dp = inttoptr i64 %h to ptr\n\
         store i8 %val, ptr %dp, align 1\n %ni = add i64 %i, 1\n %m = icmp ult i64 %ni, %n\n br i1 %m, label %L, label %D\n\
         D: ret void\n}\n\
         define void @__playgta6_guest_memmove(i64 %dst, i64 %src, i64 %n) #0 {\n\
         entry: %z = icmp eq i64 %n, 0\n br i1 %z, label %D, label %C\n\
         C: %bk = icmp ugt i64 %dst, %src\n br i1 %bk, label %B, label %F\n\
         F: %fi = phi i64 [ 0, %C ], [ %fni, %F ]\n %sa = add i64 %src, %fi\n\
         %sh = call i64 @__pg6_xlate(i64 %sa, i1 false)\n %sp = inttoptr i64 %sh to ptr\n\
         %fb = load i8, ptr %sp, align 1\n %da = add i64 %dst, %fi\n\
         %dh = call i64 @__pg6_xlate(i64 %da, i1 true)\n %dp = inttoptr i64 %dh to ptr\n\
         store i8 %fb, ptr %dp, align 1\n %fni = add i64 %fi, 1\n %fm = icmp ult i64 %fni, %n\n br i1 %fm, label %F, label %D\n\
         B: %bi = phi i64 [ %n, %C ], [ %bni, %B ]\n %bni = sub i64 %bi, 1\n %bsa = add i64 %src, %bni\n\
         %bsh = call i64 @__pg6_xlate(i64 %bsa, i1 false)\n %bsp = inttoptr i64 %bsh to ptr\n\
         %bb = load i8, ptr %bsp, align 1\n %bda = add i64 %dst, %bni\n\
         %bdh = call i64 @__pg6_xlate(i64 %bda, i1 true)\n %bdp = inttoptr i64 %bdh to ptr\n\
         store i8 %bb, ptr %bdp, align 1\n %bm = icmp ne i64 %bni, 0\n br i1 %bm, label %B, label %D\n\
         D: ret void\n}\n",
    );
    ir.push_str("define void @run(i64 %va, ptr %state) #0 {\nentry: switch i64 %va, label %bad [\n");
    for &va in entries {
        let _ = writeln!(ir, "  i64 {va}, label %f_{va:X}");
    }
    ir.push_str("]\n");
    for &va in entries {
        let _ = writeln!(ir, "f_{va:X}: call void @{}(ptr %state)\n ret void", function_symbol(va));
    }
    ir.push_str("bad: unreachable\n}\n");
    if matches!(model, MemoryModel::Windowed(_)) {
        let _ = writeln!(
            ir,
            "define i64 @dirty_ptr() #0 {{ %p = ptrtoint ptr @{WINDOW_DIRTY_SYMBOL} to i64\n ret i64 %p }}"
        );
    }
    let feats = if shared { "+simd128,+atomics,+bulk-memory" } else { "+simd128,+bulk-memory" };
    let _ = writeln!(ir, "attributes #0 = {{ \"target-features\"=\"{feats}\" }}");
    ir
}

struct BuiltWasm {
    dir: PathBuf,
    wasm: PathBuf,
    has_window: bool,
    shared: bool,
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
    let (guest_ll, guest_o) = (dir.join("guest.ll"), dir.join("guest.o"));
    let (harness_ll, harness_o) = (dir.join("harness.ll"), dir.join("harness.o"));
    let wasm = dir.join("out.wasm");
    fs::write(&guest_ll, &module.ir).expect("write guest.ll");
    fs::write(&harness_ll, harness_ir(&entries, model, shared, slot_map)).expect("write harness.ll");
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
    let out = cmd.arg(&guest_o).arg(&harness_o).arg("-o").arg(&wasm).output().expect("link");
    assert!(out.status.success(), "{tag}: wasm-ld failed:\n{}", String::from_utf8_lossy(&out.stderr));
    Some(BuiltWasm {
        dir,
        wasm,
        has_window: matches!(model, MemoryModel::Windowed(_)),
        shared,
        slot_map: slot_map.to_vec(),
    })
}

fn translate_for_harness(va: u64, slot_map: &[(u64, u64)]) -> u64 {
    if (WINDOW_BASE..WINDOW_BASE + WINDOW_SIZE).contains(&va) {
        let rel = va - WINDOW_BASE;
        if let Some(&(_, host)) = slot_map.iter().find(|&&(s, _)| s == (rel >> 16)) {
            return host + (rel & (SLOT_BYTES - 1));
        }
    }
    va.wrapping_add(GUEST_BASE)
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().fold(String::with_capacity(bytes.len() * 2), |mut s, &b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

fn hex_decode(s: &str) -> Vec<u8> {
    s.as_bytes()
        .chunks_exact(2)
        .map(|c| (((c[0] as char).to_digit(16).expect("hex") as u8) << 4) | ((c[1] as char).to_digit(16).expect("hex") as u8))
        .collect()
}

fn run_wasm_cases(built: &BuiltWasm, cases: &[WasmCase]) -> Vec<WasmOutcome> {
    let tools = exec_tools().expect("tools");
    let (script, spec_path) = (built.dir.join("run.mjs"), built.dir.join("spec.json"));
    let mut spec = String::from("{\"cases\":[");
    for (ci, c) in cases.iter().enumerate() {
        if ci > 0 {
            spec.push(',');
        }
        let regs_s: Vec<String> = c.regs.iter().map(|r| format!("\"{r}\"")).collect();
        let xmms_s: Vec<String> = c.xmms.iter().map(|x| format!("\"{}\"", hex_encode(x))).collect();
        let _ = write!(
            spec,
            "{{\"entry\":\"{}\",\"regs\":[{}],\"df\":{},\"xmms\":[{}],\"mem\":[",
            c.entry,
            regs_s.join(","),
            u8::from(c.df),
            xmms_s.join(","),
        );
        let mut first_m = true;
        for (va, bytes) in &c.mem {
            let mut off = 0usize;
            while off < bytes.len() {
                let cur = va.wrapping_add(off as u64);
                let host = translate_for_harness(cur, &built.slot_map);
                let chunk = (bytes.len() - off).min((SLOT_BYTES - (cur & (SLOT_BYTES - 1))) as usize);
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
            spec.push('[');
            let (mut off, mut first) = (0usize, true);
            while off < len {
                let cur = va.wrapping_add(off as u64);
                let host = translate_for_harness(cur, &built.slot_map);
                let chunk = (len - off).min((SLOT_BYTES - (cur & (SLOT_BYTES - 1))) as usize);
                if !first {
                    spec.push(',');
                }
                first = false;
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
        r#"import fs from 'node:fs';
const spec = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const shared = {shared}, hasW = {has_w}, pages = BigInt({MEMORY_BYTES} / 65536);
const imports = shared ? {{ env: {{ memory: new WebAssembly.Memory({{ initial: pages, maximum: pages, shared: true, address: 'i64' }}) }} }} : {{}};
const {{ instance }} = await WebAssembly.instantiate(fs.readFileSync(process.argv[2]), imports);
const mem = shared ? imports.env.memory : instance.exports.memory;
const u8 = new Uint8Array(mem.buffer), dv = new DataView(mem.buffer);
const dBase = hasW ? Number(instance.exports.dirty_ptr()) : 0;
const h2b = h => Uint8Array.from({{ length: h.length / 2 }}, (_, i) => parseInt(h.slice(i * 2, i * 2 + 2), 16));
const b2h = b => Array.from(b, x => x.toString(16).padStart(2, '0')).join('');
for (const c of spec.cases) {{
  u8.fill(0, {STATE_ADDR}, {STATE_ADDR} + 1024);
  if (hasW) u8.fill(0, dBase, dBase + {WINDOW_SLOTS} + 1);
  for (let i = 0; i < 16; i++) dv.setBigUint64({STATE_ADDR} + {STATE_GPR_OFFSET} + i * 8, BigInt(c.regs[i]), true);
  u8[{DF_ADDR}] = c.df;
  for (let i = 0; i < 16; i++) u8.set(h2b(c.xmms[i]), {STATE_ADDR} + {STATE_XMM_OFFSET} + i * 16);
  for (const [a, h] of c.mem) u8.set(h2b(h), Number(BigInt(a)));
  let error = '';
  try {{ instance.exports.run(BigInt(c.entry), BigInt({STATE_ADDR})); }} catch (e) {{ error = String(e); }}
  const regs = Array.from({{ length: 16 }}, (_, i) => dv.getBigUint64({STATE_ADDR} + {STATE_GPR_OFFSET} + i * 8, true).toString());
  const xmms = Array.from({{ length: 16 }}, (_, i) => b2h(u8.subarray({STATE_ADDR} + {STATE_XMM_OFFSET} + i * 16, {STATE_ADDR} + {STATE_XMM_OFFSET} + i * 16 + 16)));
  const reads = c.reads.map(segs => segs.map(([a, n]) => b2h(u8.subarray(Number(BigInt(a)), Number(BigInt(a)) + n))).join(''));
  const dirty = hasW ? Array.from({{ length: {WINDOW_SLOTS} }}, (_, s) => s).filter(s => u8[dBase + s] !== 0) : [];
  console.log(JSON.stringify({{ error, regs, xmms, reads, dirty }}));
}}"#,
        shared = built.shared,
        has_w = built.has_window,
    );
    fs::write(&script, js).expect("write runner");
    let out = Command::new(&tools.node).arg(&script).arg(&built.wasm).arg(&spec_path).output().expect("node");
    assert!(out.status.success(), "node failed:\n{}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).lines().filter(|l| !l.trim().is_empty()).map(parse_outcome).collect()
}

fn parse_outcome(line: &str) -> WasmOutcome {
    let field = |k: &str, open: char, close: char| -> &str {
        let pat = format!("\"{k}\":{open}");
        let rest = &line[line.find(&pat).expect("key") + pat.len()..];
        &rest[..rest.find(close).expect("close")]
    };
    let error = field("error", '"', '"').to_string();
    let mut regs = [0u64; 16];
    for (i, t) in field("regs", '[', ']').split(',').enumerate() {
        regs[i] = t.trim_matches('"').parse().expect("u64");
    }
    let mut xmms = [[0u8; 16]; 16];
    for (i, t) in field("xmms", '[', ']').split(',').enumerate() {
        xmms[i].copy_from_slice(&hex_decode(t.trim_matches('"')));
    }
    let r_raw = field("reads", '[', ']');
    let mem = if r_raw.is_empty() { vec![] } else { r_raw.split(',').map(|t| hex_decode(t.trim_matches('"'))).collect() };
    let d_raw = field("dirty", '[', ']');
    let dirty = if d_raw.is_empty() { vec![] } else { d_raw.split(',').map(|t| t.trim().parse().expect("slot")).collect() };
    WasmOutcome { error, regs, xmms, mem, dirty }
}

/// Slots 0 & 1 intentionally share host page `0xB0_0000` (ring-buffer double-mapping);
/// slots 2..5 map to scrambled non-adjacent pages to catch any broken straddle handling.
fn scrambled_slot_map() -> Vec<(u64, u64)> {
    vec![(0, 0xB0_0000), (1, 0xB0_0000), (2, 0xC4_0000), (3, 0xB4_0000), (4, 0xD0_0000), (5, 0xBC_0000)]
}

fn contiguous_slot_map() -> Vec<(u64, u64)> {
    vec![(0, 0xB0_0000), (1, 0xB0_0000), (2, 0xC0_0000), (3, 0xC1_0000), (4, 0xC2_0000), (5, 0xC3_0000)]
}

#[test]
fn exec_mem_cache_and_subrange_slot_cache_across_models() {
    if exec_tools().is_none() {
        return;
    }
    let (f_cache, f_alias, f_page_alias) = (CODE_BASE, CODE_BASE + 0x100, CODE_BASE + 0x200);
    let (f_sub_ld16, f_sub_st16, f_sub_ld8) = (CODE_BASE + 0x300, CODE_BASE + 0x400, CODE_BASE + 0x500);
    let prog = Program::new()
        .asm(f_cache, |a| {
            a.sub(rsp, 0x20)?;
            a.mov(qword_ptr(rsp + 8), rax)?;
            a.mov(rdx, qword_ptr(rcx))?;
            a.mov(qword_ptr(rcx + 8), r8)?;
            a.add(rdx, qword_ptr(rcx))?;
            a.add(rdx, qword_ptr(rsp + 8))?;
            a.mov(rax, rdx)?;
            a.add(rsp, 0x20)?;
            a.ret()
        })
        .asm(f_alias, |a| {
            a.mov(rax, qword_ptr(rcx))?;
            a.mov(qword_ptr(rdx), r8)?;
            a.add(rax, qword_ptr(rcx))?;
            a.ret()
        })
        .asm(f_page_alias, |a| {
            a.mov(rax, qword_ptr(rcx))?;
            a.mov(qword_ptr(rcx + 0x1_0000), rdx)?;
            a.mov(r8, qword_ptr(rcx))?;
            a.xor(rax, r8)?;
            a.ret()
        })
        .asm(f_sub_ld16, |a| {
            a.movups(xmm0, xmmword_ptr(rcx))?;
            a.movss(dword_ptr(rcx + 12), xmm1)?;
            a.ret()
        })
        .asm(f_sub_st16, |a| {
            a.movups(xmmword_ptr(rcx), xmm0)?;
            a.movss(dword_ptr(rcx + 12), xmm1)?;
            a.ret()
        })
        .asm(f_sub_ld8, |a| {
            a.mov(rax, qword_ptr(rcx))?;
            a.mov(dword_ptr(rcx + 4), edx)?;
            a.ret()
        });
    let funcs_map = prog.discover();
    let funcs: Vec<&cfg::Function> = funcs_map.values().collect();

    let slot2_in = WINDOW_BASE + 2 * SLOT_BYTES + 0x100;
    let slot2_str16 = WINDOW_BASE + 2 * SLOT_BYTES + SLOT_BYTES - 8;
    let slot2_str8 = WINDOW_BASE + 2 * SLOT_BYTES + SLOT_BYTES - 4;
    let slot0_va = WINDOW_BASE + 0x200;
    let orig16: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let patch4: [u8; 4] = [0xAA, 0xBB, 0xCC, 0xDD];
    let mut want16 = orig16;
    want16[12..16].copy_from_slice(&patch4);

    for (name, model, slot_map, has_dirty) in [
        ("window", window_model(WindowCheck::Branch, true, false), scrambled_slot_map(), true),
        ("window-runs", window_model(WindowCheck::Branch, true, true), contiguous_slot_map(), true),
        ("window-select", window_model(WindowCheck::Select, true, false), scrambled_slot_map(), true),
        ("window-outline", window_model(WindowCheck::Outline, true, false), scrambled_slot_map(), true),
        ("page", page_model(true, false), scrambled_slot_map(), false),
        ("page-runs", page_model(true, true), contiguous_slot_map(), false),
    ] {
        let built = build_wasm_module(&format!("mc_{name}"), &funcs, model, &slot_map).expect("build");

        let mut c0 = WasmCase::new(f_cache);
        c0.regs[RAX] = 0x1111_2222_3333_4444;
        c0.regs[RCX] = slot2_in;
        c0.regs[8] = 0xDEAD_BEEF_CAFE_BABE;
        c0.mem.push((slot2_in, 0x0102_0304_0506_0708u64.to_le_bytes().to_vec()));
        c0.reads.push((slot2_in + 8, 8));

        let mut c1 = WasmCase::new(f_alias);
        c1.regs[RCX] = slot2_in;
        c1.regs[RDX] = slot2_in;
        c1.regs[8] = 0x1234;
        c1.mem.push((slot2_in, 0x10u64.to_le_bytes().to_vec()));

        let mut c2 = WasmCase::new(f_page_alias);
        c2.regs[RCX] = slot0_va;
        c2.regs[RDX] = 0xAABB_CCDD_EEFF_0011;
        c2.mem.push((slot0_va, 0x1122_3344_5566_7788u64.to_le_bytes().to_vec()));

        let mut c3 = WasmCase::new(f_sub_ld16);
        c3.regs[RCX] = slot2_in;
        c3.xmms[1][..4].copy_from_slice(&patch4);
        c3.mem.push((slot2_in, orig16.to_vec()));
        c3.reads.push((slot2_in, 16));

        let mut c4 = WasmCase::new(f_sub_ld16);
        c4.regs[RCX] = slot2_str16;
        c4.xmms[1][..4].copy_from_slice(&patch4);
        c4.mem.push((slot2_str16, orig16.to_vec()));
        c4.reads.push((slot2_str16, 16));

        let mut c5 = WasmCase::new(f_sub_st16);
        c5.regs[RCX] = slot2_str16;
        c5.xmms[0] = orig16;
        c5.xmms[1][..4].copy_from_slice(&patch4);
        c5.reads.push((slot2_str16, 16));

        let mut c6 = WasmCase::new(f_sub_ld8);
        c6.regs[RCX] = slot2_str8;
        c6.regs[RDX] = 0xCAFE_BABE;
        c6.mem.push((slot2_str8, 0x8877_6655_4433_2211u64.to_le_bytes().to_vec()));
        c6.reads.push((slot2_str8, 8));

        let o = run_wasm_cases(&built, &[c0, c1, c2, c3, c4, c5, c6]);
        for (i, r) in o.iter().enumerate() {
            assert!(r.error.is_empty(), "{name} c{i} trapped: {}", r.error);
        }
        assert_eq!(o[0].regs[RAX], 0x0102_0304_0506_0708u64.wrapping_mul(2).wrapping_add(0x1111_2222_3333_4444), "{name} c0");
        assert_eq!(o[0].mem[0], 0xDEAD_BEEF_CAFE_BABEu64.to_le_bytes(), "{name} c0 mem");
        assert_eq!(o[1].regs[RAX], 0x10 + 0x1234, "{name} c1 aliasing");
        assert_eq!(o[2].regs[RAX], 0x1122_3344_5566_7788u64 ^ 0xAABB_CCDD_EEFF_0011u64, "{name} c2 page-alias");
        assert_eq!(o[3].xmms[0], orig16, "{name} c3 xmm0");
        assert_eq!(o[3].mem[0], want16, "{name} c3 mem");
        assert_eq!(o[4].xmms[0], orig16, "{name} c4 straddle xmm0");
        assert_eq!(o[4].mem[0], want16, "{name} c4 straddle mem");
        assert_eq!(o[5].mem[0], want16, "{name} c5 straddle mem");
        assert_eq!(o[6].regs[RAX], 0x8877_6655_4433_2211, "{name} c6 rax");
        assert_eq!(o[6].mem[0], 0xCAFE_BABE_4433_2211u64.to_le_bytes(), "{name} c6 mem");
        if has_dirty {
            assert_eq!(o[0].dirty, vec![2], "{name} c0 dirty");
            assert_eq!(o[3].dirty, vec![2], "{name} c3 dirty");
            assert!(o[4].dirty.contains(&3), "{name} c4 dirty {:?}", o[4].dirty);
            assert_eq!(o[5].dirty, vec![2, 3], "{name} c5 dirty");
            assert!(o[6].dirty.contains(&3), "{name} c6 dirty {:?}", o[6].dirty);
        }
    }
}

#[test]
fn exec_page_table_burst_fast_and_straddle_fallback() {
    if exec_tools().is_none() {
        return;
    }
    let (f_single, f_dual, f_indexed) = (CODE_BASE, CODE_BASE + 0x100, CODE_BASE + 0x200);
    let prog = Program::new()
        .asm(f_single, |a| {
            a.mov(rax, qword_ptr(rcx))?;
            a.add(rax, qword_ptr(rcx + 8))?;
            a.xor(rax, qword_ptr(rcx + 16))?;
            a.mov(qword_ptr(rcx + 24), rax)?;
            a.ret()
        })
        .asm(f_dual, |a| {
            a.vmovdqu(xmm0, xmmword_ptr(rcx))?;
            a.vmovdqu(xmm1, xmmword_ptr(rcx + 16))?;
            a.vpaddd(xmm2, xmm0, xmm1)?;
            a.vmovdqu(xmmword_ptr(rdx), xmm2)?;
            a.vpxor(xmm3, xmm0, xmm1)?;
            a.vmovdqu(xmmword_ptr(rdx + 16), xmm3)?;
            a.ret()
        })
        .asm(f_indexed, |a| {
            a.mov(rax, qword_ptr(rcx + rsi * 8))?;
            a.add(rax, qword_ptr(rcx + rsi * 8 + 8))?;
            a.add(rax, qword_ptr(rcx + rsi * 8 + 16))?;
            a.mov(qword_ptr(rcx + rsi * 8 + 24), rax)?;
            a.ret()
        });
    let funcs_map = prog.discover();
    let funcs: Vec<&cfg::Function> = funcs_map.values().collect();
    let vals3: Vec<u8> = [0x1000u64, 0x2000, 0x0555].iter().flat_map(|v| v.to_le_bytes()).collect();
    let want_single = (0x1000u64 + 0x2000) ^ 0x0555;
    let want_idx = 0x1000u64 + 0x2000 + 0x0555;
    let src32: Vec<u8> = [10u32, 20, 30, 40, 1, 2, 3, 4].iter().flat_map(|x| x.to_le_bytes()).collect();
    let want_dual: Vec<u8> = [11u32, 22, 33, 44, 10 ^ 1, 20 ^ 2, 30 ^ 3, 40 ^ 4]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();

    for (name, runs, slot_map) in [
        ("page", false, scrambled_slot_map()),
        ("page-runs", true, contiguous_slot_map()),
    ] {
        let built = build_wasm_module(&format!("ptb_{name}"), &funcs, page_model(true, runs), &slot_map).expect("build");
        let (in_a, in_b) = (WINDOW_BASE + 2 * SLOT_BYTES + 0x200, WINDOW_BASE + 4 * SLOT_BYTES + 0x300);
        let (str_a, str_b) = (WINDOW_BASE + 2 * SLOT_BYTES + SLOT_BYTES - 12, WINDOW_BASE + 4 * SLOT_BYTES + SLOT_BYTES - 20);

        let mut c0 = WasmCase::new(f_single);
        c0.regs[RCX] = in_a;
        c0.mem.push((in_a, vals3.clone()));
        c0.reads.push((in_a + 24, 8));

        let mut c1 = WasmCase::new(f_single);
        c1.regs[RCX] = str_a;
        c1.mem.push((str_a, vals3.clone()));
        c1.reads.push((str_a + 24, 8));

        let mut c2 = WasmCase::new(f_dual);
        c2.regs[RCX] = in_a;
        c2.regs[RDX] = in_b;
        c2.mem.push((in_a, src32.clone()));
        c2.reads.push((in_b, 32));

        let mut c3 = WasmCase::new(f_dual);
        c3.regs[RCX] = str_a;
        c3.regs[RDX] = str_b;
        c3.mem.push((str_a, src32.clone()));
        c3.reads.push((str_b, 32));

        let mut c4 = WasmCase::new(f_indexed);
        c4.regs[RCX] = in_a;
        c4.regs[RSI] = 4;
        c4.mem.push((in_a + 32, vals3.clone()));
        c4.reads.push((in_a + 56, 8));

        let mut c5 = WasmCase::new(f_indexed);
        c5.regs[RCX] = str_a - 32;
        c5.regs[RSI] = 4;
        c5.mem.push((str_a, vals3.clone()));
        c5.reads.push((str_a + 24, 8));

        let o = run_wasm_cases(&built, &[c0, c1, c2, c3, c4, c5]);
        for (i, r) in o.iter().enumerate() {
            assert!(r.error.is_empty(), "{name} c{i} trapped: {}", r.error);
        }
        assert_eq!(o[0].regs[RAX], want_single, "{name} c0");
        assert_eq!(o[0].mem[0], want_single.to_le_bytes(), "{name} c0 mem");
        assert_eq!(o[1].regs[RAX], want_single, "{name} c1 straddle");
        assert_eq!(o[1].mem[0], want_single.to_le_bytes(), "{name} c1 straddle mem");
        assert_eq!(o[2].mem[0], want_dual, "{name} c2 dual fast");
        assert_eq!(o[3].mem[0], want_dual, "{name} c3 dual straddle");
        assert_eq!(o[4].regs[RAX], want_idx, "{name} c4 idx fast");
        assert_eq!(o[4].mem[0], want_idx.to_le_bytes(), "{name} c4 idx fast mem");
        assert_eq!(o[5].regs[RAX], want_idx, "{name} c5 idx straddle");
        assert_eq!(o[5].mem[0], want_idx.to_le_bytes(), "{name} c5 idx straddle mem");
    }
}

#[test]
fn exec_stack_flat_and_single_slot_window_rep_movs_and_stos() {
    if exec_tools().is_none() {
        return;
    }
    let (f_stack_bulk, f_movsq, f_movsb) = (CODE_BASE, CODE_BASE + 0x100, CODE_BASE + 0x200);
    let prog = Program::new()
        .asm(f_stack_bulk, |a| {
            a.sub(rsp, 0x100)?;
            a.lea(rdi, qword_ptr(rsp + 0x20))?;
            a.xor(eax, eax)?;
            a.mov(ecx, 4)?;
            a.rep().stosq()?;
            a.lea(rdi, qword_ptr(rsp + 0x40))?;
            a.mov(eax, 0x1234_5678)?;
            a.mov(ecx, 8)?;
            a.rep().stosd()?;
            a.lea(rsi, qword_ptr(rsp + 0x40))?;
            a.lea(rdi, qword_ptr(rsp + 0x80))?;
            a.mov(ecx, 4)?;
            a.rep().movsq()?;
            a.mov(rax, qword_ptr(rsp + 0x20))?;
            a.mov(rdx, qword_ptr(rsp + 0x88))?;
            a.add(rsp, 0x100)?;
            a.ret()
        })
        .asm(f_movsq, |a| {
            a.rep().movsq()?;
            a.ret()
        })
        .asm(f_movsb, |a| {
            a.rep().movsb()?;
            a.ret()
        });
    let funcs_map = prog.discover();
    let funcs: Vec<&cfg::Function> = funcs_map.values().collect();
    let pat64: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(7).wrapping_add(3)).collect();
    let (flat_src, flat_dst) = (FLAT_DATA + 0x100, FLAT_DATA + 0x400);
    let win_s2 = WINDOW_BASE + 2 * SLOT_BYTES + 0x100;
    let win_s3 = WINDOW_BASE + 3 * SLOT_BYTES + 0x200;
    let win_s4 = WINDOW_BASE + 4 * SLOT_BYTES + 0x300;
    let str_s23 = WINDOW_BASE + 2 * SLOT_BYTES + SLOT_BYTES - 24;
    let str_s45 = WINDOW_BASE + 4 * SLOT_BYTES + SLOT_BYTES - 32;

    for (name, runs, slot_map) in [
        ("window", false, scrambled_slot_map()),
        ("window-runs", true, contiguous_slot_map()),
    ] {
        let built = build_wasm_module(
            &format!("bw_{name}"),
            &funcs,
            window_model(WindowCheck::Branch, true, runs),
            &slot_map,
        )
        .expect("build");

        let mk_copy = |entry: u64, src: u64, dst: u64, n: u64, df: bool, init_va: u64, data: Vec<u8>, rd_va: u64, rd_len: usize| {
            let mut c = WasmCase::new(entry);
            c.df = df;
            c.regs[RSI] = src;
            c.regs[RDI] = dst;
            c.regs[RCX] = n;
            c.mem.push((init_va, data));
            c.reads.push((rd_va, rd_len));
            c
        };

        let cases = [
            WasmCase::new(f_stack_bulk),
            mk_copy(f_movsq, flat_src, win_s2, 8, false, flat_src, pat64.clone(), win_s2, 64),
            mk_copy(f_movsq, win_s3, flat_dst, 8, false, win_s3, pat64.clone(), flat_dst, 64),
            mk_copy(f_movsq, win_s3, win_s4, 8, false, win_s3, pat64.clone(), win_s4, 64),
            mk_copy(f_movsb, win_s2 + 8, win_s2, 48, false, win_s2, pat64.clone(), win_s2, 48),
            mk_copy(f_movsb, win_s2 + 47, win_s2 + 55, 48, true, win_s2, pat64.clone(), win_s2 + 8, 48),
            mk_copy(f_movsb, win_s2, win_s2 + 4, 20, false, win_s2, vec![0xDE, 0xAD, 0xBE, 0xEF], win_s2, 24),
            mk_copy(f_movsq, str_s23, str_s45, 8, false, str_s23, pat64.clone(), str_s45, 64),
            mk_copy(f_movsq, str_s23, flat_dst, 8, false, str_s23, pat64.clone(), flat_dst, 64),
        ];

        let o = run_wasm_cases(&built, &cases);
        for (i, r) in o.iter().enumerate() {
            assert!(r.error.is_empty(), "{name} c{i} trapped: {}", r.error);
        }
        assert_eq!(o[0].regs[RAX], 0, "{name} c0 stack zero");
        assert_eq!(o[0].regs[RDX], 0x1234_5678_1234_5678, "{name} c0 stack fill+movsq");
        assert!(o[0].dirty.is_empty(), "{name} c0 dirty");

        assert_eq!(o[1].mem[0], pat64, "{name} c1 flat->win");
        assert_eq!((o[1].regs[RCX], o[1].regs[RSI], o[1].regs[RDI]), (0, flat_src + 64, win_s2 + 64));
        assert_eq!(o[1].dirty, vec![2], "{name} c1 dirty");

        assert_eq!(o[2].mem[0], pat64, "{name} c2 win->flat");
        assert!(o[2].dirty.is_empty(), "{name} c2 dirty");

        assert_eq!(o[3].mem[0], pat64, "{name} c3 win->win");
        assert_eq!(o[3].dirty, vec![4], "{name} c3 dirty");

        assert_eq!(o[4].mem[0], pat64[8..56], "{name} c4 overlap fwd");
        assert_eq!(o[4].dirty, vec![2], "{name} c4 dirty");

        assert_eq!(o[5].mem[0], pat64[0..48], "{name} c5 overlap bwd");
        assert_eq!(o[5].dirty, vec![2], "{name} c5 dirty");

        let want_rep: Vec<u8> = [0xDE, 0xAD, 0xBE, 0xEF].iter().copied().cycle().take(24).collect();
        assert_eq!(o[6].mem[0], want_rep, "{name} c6 pattern replication");
        assert_eq!(o[6].dirty, vec![2], "{name} c6 dirty");

        assert_eq!(o[7].mem[0], pat64, "{name} c7 straddle->straddle");
        assert_eq!(o[7].dirty, vec![4, 5], "{name} c7 dirty");

        assert_eq!(o[8].mem[0], pat64, "{name} c8 straddle->flat");
        assert!(o[8].dirty.is_empty(), "{name} c8 dirty");
    }
}
