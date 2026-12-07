//! End-to-end IR, algorithm verification, Wasm64 `opt -O2 | llc` assembly, and Wasm64 Node
//! execution tests for branch-free `O(log 64)` 6-stage parallel-prefix `pdep`/`pext` helpers
//! (`@__playgta6_pdep` / `@__playgta6_pext`) and compile-time constant-mask inline butterfly
//! specialization for `>4`-run masks (such as 2D/3D Morton masks).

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
    GUEST_BASE_SYMBOL, GuestBase, MemoryModel, STATE_FLAGS_OFFSET, STATE_GPR_OFFSET,
    STATE_MXCSR_OFFSET, STATE_RESUME_RIP_OFFSET, STATE_SIZE, STATE_UNWIND_PENDING_OFFSET,
    STATE_XMM_OFFSET, function_symbol, lift_module, lift_module_with,
};

const RAX: usize = 0;
const RCX: usize = 1;
const RDX: usize = 2;
const RSP: usize = 4;
const R8: usize = 8;
const R9: usize = 9;
const R10: usize = 10;

const STATE_ADDR: u64 = 0x10_0000;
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

    fn discover(&self) -> BTreeMap<u64, cfg::Function> {
        let sections = self
            .sections
            .iter()
            .map(|(va, data)| CodeSection::new(*va, data, true))
            .collect();
        let image = CodeImage::new(0, sections, self.entries.clone());
        discover::discover(&image).functions
    }
}

fn lift_single_module(
    build: impl FnOnce(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>,
) -> String {
    let funcs = Program::new().asm(CODE_BASE, build).discover();
    let lifted = lift_module(funcs.values()).expect("lifts");
    for f in &lifted.functions {
        assert!(f.unsupported.is_empty(), "{:?}", f.unsupported);
    }
    lifted.ir
}

fn helper_def_ir<'a>(module_ir: &'a str, symbol: &str) -> &'a str {
    let header = format!("define internal i64 @{symbol}(");
    let start = module_ir
        .find(&header)
        .unwrap_or_else(|| panic!("missing helper @{symbol} in:\n{module_ir}"));
    let rest = &module_ir[start..];
    let end = rest
        .find("\n}\n")
        .map_or(rest.len(), |i| i + "\n}\n".len());
    &rest[..end]
}

fn ref_pdep(src: u64, mask: u64, bits: u32) -> u64 {
    let full = if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let mut m = mask & full;
    let mut s = src & full;
    let mut res = 0u64;
    while m != 0 {
        let low = m & m.wrapping_neg();
        if (s & 1) != 0 {
            res |= low;
        }
        m ^= low;
        s >>= 1;
    }
    res & full
}

fn ref_pext(src: u64, mask: u64, bits: u32) -> u64 {
    let full = if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let mut m = mask & full;
    let s = src & full;
    let mut res = 0u64;
    let mut k = 1u64;
    while m != 0 {
        let low = m & m.wrapping_neg();
        if (s & low) != 0 {
            res |= k;
        }
        m ^= low;
        k <<= 1;
    }
    res & full
}

/// Exact Rust mirror of the 6-stage parallel-prefix `PEXT_IR` (`@__playgta6_pext`).
fn parallel_prefix_pext64(mut x: u64, mut m: u64) -> u64 {
    x &= m;
    let mut mk = (!m) << 1;
    for i in 0..6u32 {
        let mut mp = mk ^ (mk << 1);
        mp ^= mp << 2;
        mp ^= mp << 4;
        mp ^= mp << 8;
        mp ^= mp << 16;
        mp ^= mp << 32;
        let mv = mp & m;
        let s = 1u32 << i;
        let t = x & mv;
        x = (x ^ t) | (t >> s);
        if i < 5 {
            m = (m ^ mv) | (mv >> s);
            mk &= !mp;
        }
    }
    x
}

/// Exact Rust mirror of the 6-stage parallel-prefix `PDEP_IR` (`@__playgta6_pdep`).
fn parallel_prefix_pdep64(mut x: u64, mut m: u64) -> u64 {
    let m0 = m;
    let mut mk = (!m) << 1;
    let mut mvs = [0u64; 6];
    for (i, slot) in mvs.iter_mut().enumerate() {
        let mut mp = mk ^ (mk << 1);
        mp ^= mp << 2;
        mp ^= mp << 4;
        mp ^= mp << 8;
        mp ^= mp << 16;
        mp ^= mp << 32;
        let mv = mp & m;
        *slot = mv;
        if i < 5 {
            let s = 1u32 << i;
            m = (m ^ mv) | (mv >> s);
            mk &= !mp;
        }
    }
    for i in (0..6u32).rev() {
        let s = 1u32 << i;
        let mv = mvs[i as usize];
        let sh = x << s;
        x ^= (x ^ sh) & mv;
    }
    x & m0
}

/// Exact Rust mirror of the precomputed-stage constant-mask butterfly in `try_const_pdep_pext`.
fn const_stage_butterfly(is_pdep: bool, src: u64, m_val: u64, bits: u32) -> u64 {
    let full = if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let m_val = m_val & full;
    let mut m = m_val;
    let mut mk = (!m) << 1;
    let stage_count = if bits == 32 { 5 } else { 6 };
    let mut stages = [(0u64, 0u64); 6];
    for (i, slot) in stages.iter_mut().enumerate().take(stage_count) {
        let mut mp = mk ^ (mk << 1);
        mp ^= mp << 2;
        mp ^= mp << 4;
        mp ^= mp << 8;
        mp ^= mp << 16;
        mp ^= mp << 32;
        let mv = mp & m;
        *slot = (mv, m);
        if i + 1 < stage_count {
            let s = 1u32 << i;
            m = (m ^ mv) | (mv >> s);
            mk &= !mp;
        }
    }
    let mut x = src & full;
    if is_pdep {
        let mut active = [(0u32, 0u64); 6];
        let mut active_len = 0usize;
        for i in (0..stage_count).rev() {
            let mv = stages[i].0;
            if mv != 0 {
                active[active_len] = (1u32 << i, mv);
                active_len += 1;
            }
        }
        for (idx, &(s, mv)) in active[..active_len].iter().enumerate() {
            let is_last = idx + 1 == active_len;
            let moved_mask = if is_last { mv & m_val } else { mv };
            let keep_mask = if is_last {
                (!mv) & m_val
            } else {
                (!mv) & full
            };
            let moved = ((x << s) & full) & moved_mask;
            x = if keep_mask == 0 {
                moved
            } else {
                (x & keep_mask) | moved
            };
        }
        if active_len == 0 {
            x &= m_val;
        }
    } else {
        let mut masked_src = false;
        for (i, &(mv, stage_m)) in stages[..stage_count].iter().enumerate() {
            if mv == 0 {
                continue;
            }
            let s = 1u32 << i;
            if !masked_src {
                masked_src = true;
                if mv == m_val {
                    x = (x & m_val) >> s;
                } else {
                    let t_val = x & mv;
                    let moved = t_val >> s;
                    let kept = x & (m_val & !mv);
                    x = kept | moved;
                }
            } else if mv == stage_m {
                x >>= s;
            } else {
                let t_val = x & mv;
                let moved = t_val >> s;
                let kept = x ^ t_val;
                x = kept | moved;
            }
        }
        if !masked_src {
            x &= m_val;
        }
    }
    x & full
}

// ================================================================================================
// 1. IR structure tests: branch-free helpers & constant Morton inline specialization
// ================================================================================================

#[test]
fn pdep_pext_helpers_are_branch_free_single_block_ir() {
    let ir = lift_single_module(|a| {
        a.pdep(rax, rcx, rdx)?;
        a.pext(r8, rcx, rdx)?;
        a.pdep(r9d, ecx, edx)?;
        a.pext(r10d, ecx, edx)?;
        a.ret()
    });

    for sym in ["__playgta6_pdep", "__playgta6_pext"] {
        let def = helper_def_ir(&ir, sym);
        assert!(
            def.contains("unnamed_addr nounwind readnone willreturn #0 {"),
            "@{sym} must retain readnone nounwind willreturn #0 attributes:\n{def}"
        );
        assert!(
            !def.contains("br i1")
                && !def.contains("br label")
                && !def.contains("phi ")
                && !def.contains("icmp ")
                && !def.contains("select ")
                && !def.contains("load ")
                && !def.contains("store "),
            "@{sym} must be branch-free, loop-free, zero-memory straight-line IR:\n{def}"
        );
        assert_eq!(
            def.matches(":\n").count(),
            1,
            "@{sym} must have exactly one basic block (entry:):\n{def}"
        );
    }
}

#[test]
fn const_morton_and_many_run_masks_inline_without_helper_calls() {
    // 64-bit Morton even (`0x5555...`, 32 runs), 64-bit Morton odd (`0xAAAA...`, 32 runs),
    // 32-bit Morton even (`0x55555555`, 16 runs), 32-bit Morton odd (`0xAAAAAAAA`, 16 runs),
    // 64-bit 3D Morton (`0x1249...`, 21 runs), and 64-bit high-half Morton (`0x55555555_00000000`).
    let ir = lift_single_module(|a| {
        a.mov(r8, 0x5555_5555_5555_5555u64)?;
        a.pdep(rax, rcx, r8)?;
        a.pext(rdx, rcx, r8)?;

        a.mov(r9, 0xAAAA_AAAA_AAAA_AAAAu64)?;
        a.pdep(r10, rcx, r9)?;
        a.pext(r11, rcx, r9)?;

        a.mov(ebx, 0x5555_5555u32)?;
        a.pdep(esi, ecx, ebx)?;
        a.pext(edi, ecx, ebx)?;

        a.mov(ebx, 0xAAAA_AAAAu32)?;
        a.pdep(r8d, ecx, ebx)?;
        a.pext(r9d, ecx, ebx)?;

        a.mov(rbx, 0x1249_2492_4924_9249u64)?;
        a.pdep(rbx, rcx, rbx)?;
        a.add(rax, rdx)?;
        a.add(rax, r10)?;
        a.add(rax, r11)?;
        a.add(rax, rsi)?;
        a.add(rax, rdi)?;
        a.add(rax, r8)?;
        a.add(rax, r9)?;
        a.add(rax, rbx)?;
        a.ret()
    });

    assert!(
        !ir.contains("__playgta6_pdep") && !ir.contains("__playgta6_pext"),
        "constant Morton / >4-run masks must inline completely with ZERO @__playgta6_pdep/@__playgta6_pext calls:\n{ir}"
    );
    for line in ir.lines() {
        assert!(
            !(line.contains("shl i32 ") && line.ends_with(", 32"))
                && !(line.contains("lshr i32 ") && line.ends_with(", 32")),
            "32-bit constant butterfly must never emit shift-by-32 poison: {line}"
        );
    }
}

// ================================================================================================
// 2. Exhaustive & 10,000+ randomized bit-exactness verification in Rust
// ================================================================================================

#[test]
fn parallel_prefix_6stage_matches_bit_by_bit_reference_10k() {
    let mut corners = vec![
        0u64,
        1,
        2,
        3,
        u64::MAX,
        u64::from(u32::MAX),
        1u64 << 63,
        1u64 << 31,
        0x5555_5555_5555_5555,
        0xAAAA_AAAA_AAAA_AAAA,
        0x0000_0000_5555_5555,
        0x0000_0000_AAAA_AAAA,
        0x5555_5555_0000_0000,
        0xAAAA_AAAA_0000_0000,
        0x3333_3333_3333_3333,
        0xCCCC_CCCC_CCCC_CCCC,
        0x0F0F_0F0F_0F0F_0F0F,
        0xF0F0_F0F0_F0F0_F0F0,
        0x00FF_00FF_00FF_00FF,
        0xFF00_FF00_FF00_FF00,
        0x1249_2492_4924_9249,
        0x9249_2492_4924_9249,
        0x0123_4567_89AB_CDEF,
        0xFEDC_BA98_7654_3210,
        0x8000_0000_0000_0001,
        0x7FFF_FFFF_FFFF_FFFE,
        0x0101_0101_0101_0101,
        0x8080_8080_8080_8080,
    ];
    for b in 0..64u32 {
        corners.push(1u64 << b);
    }

    let check_pair = |src: u64, mask: u64| {
        assert_eq!(
            parallel_prefix_pdep64(src, mask),
            ref_pdep(src, mask, 64),
            "6-stage pdep64 mismatch: src={src:#x} mask={mask:#x}"
        );
        assert_eq!(
            parallel_prefix_pext64(src, mask),
            ref_pext(src, mask, 64),
            "6-stage pext64 mismatch: src={src:#x} mask={mask:#x}"
        );
        assert_eq!(
            const_stage_butterfly(true, src, mask, 64),
            ref_pdep(src, mask, 64),
            "const butterfly pdep64 mismatch: src={src:#x} mask={mask:#x}"
        );
        assert_eq!(
            const_stage_butterfly(false, src, mask, 64),
            ref_pext(src, mask, 64),
            "const butterfly pext64 mismatch: src={src:#x} mask={mask:#x}"
        );
        assert_eq!(
            const_stage_butterfly(true, src, mask, 32),
            ref_pdep(src, mask, 32),
            "const butterfly pdep32 mismatch: src={src:#x} mask={mask:#x}"
        );
        assert_eq!(
            const_stage_butterfly(false, src, mask, 32),
            ref_pext(src, mask, 32),
            "const butterfly pext32 mismatch: src={src:#x} mask={mask:#x}"
        );
        // Zero-extended 32-bit through 64-bit helper must equal 32-bit reference.
        let s32 = src & 0xFFFF_FFFF;
        let m32 = mask & 0xFFFF_FFFF;
        assert_eq!(
            parallel_prefix_pdep64(s32, m32),
            ref_pdep(s32, m32, 32),
            "6-stage pdep32-via-64 mismatch: src={s32:#x} mask={m32:#x}"
        );
        assert_eq!(
            parallel_prefix_pext64(s32, m32),
            ref_pext(s32, m32, 32),
            "6-stage pext32-via-64 mismatch: src={s32:#x} mask={m32:#x}"
        );
    };

    for &s in &corners[..28] {
        for &m in &corners {
            check_pair(s, m);
        }
    }

    // 12,000 deterministic SplitMix64 randomized pairs across uniform, sparse, dense,
    // upper-half, and 32-bit masks.
    let mut rng = 0x5EED_BEEF_CAFE_BABEu64;
    let mut next_u64 = || -> u64 {
        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    for i in 0..12_000usize {
        let src = next_u64();
        let mask = match i % 5 {
            0 => next_u64(),
            1 => next_u64() & next_u64() & next_u64(), // sparse
            2 => next_u64() | next_u64(),              // dense
            3 => next_u64() << 32,                     // high half only
            _ => next_u64() & 0xFFFF_FFFF,             // low 32 bits only
        };
        check_pair(src, mask);
    }
}

// ================================================================================================
// 3. Wasm64 `opt -O2 | llc -mtriple=wasm64-unknown-unknown -O2` assembly assertions
// ================================================================================================

fn compile_to_wasm64_asm(ir: &str) -> Option<String> {
    let tool = find_llvm_tool()?;
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = env::temp_dir().join(format!(
        "pg6_perf_pdep_asm_{}_{}",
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
    let text = if ok {
        fs::read_to_string(&asm_out).ok()
    } else {
        None
    };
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
fn wasm64_opt_llc_pdep_pext_branch_free_assembly() {
    const F_DYN: u64 = CODE_BASE;
    const F_MORTON: u64 = CODE_BASE + 0x100;

    let funcs = Program::new()
        .asm(F_DYN, |a| {
            a.pdep(rax, rcx, rdx)?;
            a.pext(r8, rcx, rdx)?;
            a.add(rax, r8)?;
            a.ret()
        })
        .asm(F_MORTON, |a| {
            a.mov(r8, 0x5555_5555_5555_5555u64)?;
            a.pdep(rax, rcx, r8)?;
            a.pext(rdx, rcx, r8)?;
            a.mov(r9d, 0x5555_5555u32)?;
            a.pdep(esi, ecx, r9d)?;
            a.add(rax, rdx)?;
            a.add(rax, rsi)?;
            a.ret()
        })
        .discover();

    let lifted = lift_module(funcs.values()).expect("lifts");
    let Some(asm) = compile_to_wasm64_asm(&lifted.ir) else {
        eprintln!("skipping wasm64_opt_llc_pdep_pext_branch_free_assembly: no wasm64 LLVM tool found");
        return;
    };

    assert!(
        !asm.contains("\tloop\t") && !asm.contains("br_if"),
        "branch-free pdep/pext module must emit zero Wasm64 loops or br_if:\n{asm}"
    );
    let s_morton = asm_fn_section(&asm, &function_symbol(F_MORTON));
    assert!(
        !s_morton.contains("__playgta6_pdep") && !s_morton.contains("__playgta6_pext"),
        "constant Morton pdep/pext must emit zero helper calls in Wasm64 assembly:\n{s_morton}"
    );
}

// ================================================================================================
// 4. Live Wasm64 Node execution verification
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
}

impl Case {
    fn new(fn_va: u64) -> Self {
        let mut regs = [0u64; 16];
        regs[RSP] = STACK_TOP;
        Self {
            fn_va,
            regs,
            flags: [false; 6],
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
        "pg6_perf_pdep_exec_{name}_{}_{}",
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
        json.push_str("],\"mem\":[],\"read\":[],\"out\":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]}");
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
        results.push(Outcome {
            regs,
            flags,
            error: parts[5].to_string(),
        });
    }
    assert_eq!(results.len(), cases.len(), "case count mismatch");
    results
}

#[test]
fn wasm64_node_exec_pdep_pext_dynamic_and_const_masks() {
    const F_DYN: u64 = CODE_BASE;
    const F_CONST_MORTON64: u64 = CODE_BASE + 0x100;
    const F_CONST_MORTON32: u64 = CODE_BASE + 0x200;
    const F_CONST_SPARSE64: u64 = CODE_BASE + 0x300;

    let funcs = Program::new()
        // Dynamic mask (exercises @__playgta6_pdep and @__playgta6_pext):
        // rax = pdep64(rcx, rdx), r8 = pext64(rcx, rdx),
        // r9 = zext(pdep32(ecx, edx)), r10 = zext(pext32(ecx, edx))
        .asm(F_DYN, |a| {
            a.pdep(rax, rcx, rdx)?;
            a.pext(r8, rcx, rdx)?;
            a.pdep(r9d, ecx, edx)?;
            a.pext(r10d, ecx, edx)?;
            a.ret()
        })
        // Constant 64-bit Morton masks (`0x5555...` and `0xAAAA...`):
        .asm(F_CONST_MORTON64, |a| {
            a.mov(rbx, 0x5555_5555_5555_5555u64)?;
            a.pdep(rax, rcx, rbx)?;
            a.pext(rdx, rcx, rbx)?;
            a.mov(rbx, 0xAAAA_AAAA_AAAA_AAAAu64)?;
            a.pdep(r8, rcx, rbx)?;
            a.pext(r9, rcx, rbx)?;
            a.ret()
        })
        // Constant 32-bit Morton masks (`0x5555_5555` and `0xAAAA_AAAA`, verifying 32->64 zext):
        .asm(F_CONST_MORTON32, |a| {
            a.mov(ebx, 0x5555_5555u32)?;
            a.pdep(eax, ecx, ebx)?;
            a.pext(edx, ecx, ebx)?;
            a.mov(ebx, 0xAAAA_AAAAu32)?;
            a.pdep(r8d, ecx, ebx)?;
            a.pext(r9d, ecx, ebx)?;
            a.ret()
        })
        // Constant 64-bit 3D Morton & high-half Morton masks:
        .asm(F_CONST_SPARSE64, |a| {
            a.mov(rbx, 0x1249_2492_4924_9249u64)?;
            a.pdep(rax, rcx, rbx)?;
            a.pext(rdx, rcx, rbx)?;
            a.mov(rbx, 0x5555_5555_0000_0000u64)?;
            a.pdep(r8, rcx, rbx)?;
            a.pext(r9, rcx, rbx)?;
            a.ret()
        })
        .discover();

    let Some(built) = build_wasm("pdep_pext", funcs.values()) else {
        eprintln!("skipping wasm64_node_exec_pdep_pext_dynamic_and_const_masks: wasm64 exec tools unavailable");
        return;
    };

    let init_flags = [true, false, true, true, false, true];
    let dyn_pairs: &[(u64, u64)] = &[
        (0, 0),
        (u64::MAX, 0),
        (0, u64::MAX),
        (0x0123_4567_89AB_CDEF, u64::MAX),
        (1, 0x8000_0000_0000_0000),
        (u64::MAX, 0x8000_0000_0000_0000),
        (0x5555_5555_5555_5555, 0x5555_5555_5555_5555),
        (0xDEAD_BEEF_CAFE_BABE, 0xAAAA_AAAA_AAAA_AAAA),
        (0xFEDC_BA98_7654_3210, 0x1249_2492_4924_9249),
        (0x8000_0001_8000_0001, 0x8000_0000_8000_0001),
        (0x1357_9BDF_2468_ACE0, 0x00FF_00FF_0F0F_3355),
    ];

    let mut cases = Vec::new();
    for &(src, mask) in dyn_pairs {
        cases.push(
            Case::new(F_DYN)
                .reg(RCX, src)
                .reg(RDX, mask)
                .reg(R9, 0xDEAD_BEEF_FFFF_FFFF)
                .reg(R10, 0xCAFE_BABE_FFFF_FFFF)
                .flags(init_flags),
        );
    }

    let const_srcs: &[u64] = &[
        0,
        1,
        u64::MAX,
        0x0123_4567_89AB_CDEF,
        0xDEAD_BEEF_CAFE_BABE,
        0x5555_5555_AAAA_AAAA,
        0x8000_0000_8000_0001,
    ];
    for &src in const_srcs {
        cases.push(Case::new(F_CONST_MORTON64).reg(RCX, src).flags(init_flags));
        cases.push(
            Case::new(F_CONST_MORTON32)
                .reg(RCX, src)
                .reg(RAX, 0xDEAD_BEEF_0000_0000)
                .reg(RDX, 0xDEAD_BEEF_0000_0000)
                .reg(R8, 0xDEAD_BEEF_0000_0000)
                .reg(R9, 0xDEAD_BEEF_0000_0000)
                .flags(init_flags),
        );
        cases.push(Case::new(F_CONST_SPARSE64).reg(RCX, src).flags(init_flags));
    }

    let outcomes = run_wasm(&built, &cases);
    let mut idx = 0usize;

    for &(src, mask) in dyn_pairs {
        let o = &outcomes[idx];
        idx += 1;
        assert!(o.error.is_empty(), "F_DYN error: {}", o.error);
        assert_eq!(o.flags, init_flags, "pdep/pext must preserve flags");
        assert_eq!(o.regs[RAX], ref_pdep(src, mask, 64), "dyn pdep64({src:#x}, {mask:#x})");
        assert_eq!(o.regs[R8], ref_pext(src, mask, 64), "dyn pext64({src:#x}, {mask:#x})");
        assert_eq!(o.regs[R9], ref_pdep(src, mask, 32), "dyn pdep32({src:#x}, {mask:#x})");
        assert_eq!(o.regs[R10], ref_pext(src, mask, 32), "dyn pext32({src:#x}, {mask:#x})");
    }

    for &src in const_srcs {
        let o64 = &outcomes[idx];
        idx += 1;
        assert!(o64.error.is_empty(), "F_CONST_MORTON64 error: {}", o64.error);
        assert_eq!(o64.flags, init_flags, "const morton64 must preserve flags");
        assert_eq!(o64.regs[RAX], ref_pdep(src, 0x5555_5555_5555_5555, 64));
        assert_eq!(o64.regs[RDX], ref_pext(src, 0x5555_5555_5555_5555, 64));
        assert_eq!(o64.regs[R8], ref_pdep(src, 0xAAAA_AAAA_AAAA_AAAA, 64));
        assert_eq!(o64.regs[R9], ref_pext(src, 0xAAAA_AAAA_AAAA_AAAA, 64));

        let o32 = &outcomes[idx];
        idx += 1;
        assert!(o32.error.is_empty(), "F_CONST_MORTON32 error: {}", o32.error);
        assert_eq!(o32.flags, init_flags, "const morton32 must preserve flags");
        assert_eq!(o32.regs[RAX], ref_pdep(src, 0x5555_5555, 32));
        assert_eq!(o32.regs[RDX], ref_pext(src, 0x5555_5555, 32));
        assert_eq!(o32.regs[R8], ref_pdep(src, 0xAAAA_AAAA, 32));
        assert_eq!(o32.regs[R9], ref_pext(src, 0xAAAA_AAAA, 32));

        let osp = &outcomes[idx];
        idx += 1;
        assert!(osp.error.is_empty(), "F_CONST_SPARSE64 error: {}", osp.error);
        assert_eq!(osp.flags, init_flags, "const sparse64 must preserve flags");
        assert_eq!(osp.regs[RAX], ref_pdep(src, 0x1249_2492_4924_9249, 64));
        assert_eq!(osp.regs[RDX], ref_pext(src, 0x1249_2492_4924_9249, 64));
        assert_eq!(osp.regs[R8], ref_pdep(src, 0x5555_5555_0000_0000, 64));
        assert_eq!(osp.regs[R9], ref_pext(src, 0x5555_5555_0000_0000, 64));
    }
    assert_eq!(idx, outcomes.len());
}
