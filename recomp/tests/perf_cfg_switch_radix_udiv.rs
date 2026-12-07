//! End-to-end IR, LLVM Wasm64 compilation, and Node Wasm64 execution tests for:
//! 1. Exact DFS `back_edges()` loop barriers + reverse-postorder (RPO) block lifting
//! 2. Range-reduced `switch i32` + `!prof` branch weights + shared cold indirect-jump dispatch sink
//! 3. Two-level radix-64 shard dispatcher (>64 functions) + `IC_DISPATCH_IR` merged atomic header
//!    load & `!prof` weights
//! 4. `UDIV128_IR` native `@llvm.ctlz.i64` / `@llvm.fshl.i64` normalization & edge-case execution
//! 5. `ir_postpass` dead-value pruning of pure internal helpers (`pdep`, `pext`, `crc32c`, `umul128`).

use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};
use std::{env, fs};

use iced_x86::code_asm::*;

use playgta6_recomp::cfg::{BasicBlock, Edge, Function, Terminator};
use playgta6_recomp::code_image::{CodeImage, CodeSection};
use playgta6_recomp::discover;
use playgta6_recomp::lift::compile::{
    LlvmTool, compile_to_wasm64_object, find_llvm_tool, find_on_path, rustc_tool_dir,
};
use playgta6_recomp::lift::{
    FlagSummaries, GUEST_BASE_SYMBOL, GuestBase, HELPER_INDIRECT_CALL, IC_DISPATCH, LOOP_BARRIER,
    LiftOptions, MemoryModel, STATE_FLAGS_OFFSET, STATE_GPR_OFFSET, STATE_MXCSR_OFFSET,
    STATE_RESUME_RIP_OFFSET, STATE_SIZE, STATE_UNWIND_PENDING_OFFSET, STATE_XMM_OFFSET,
    ShardDispatch, emit_module, emit_module_with_dispatch, function_symbol, lift_function,
    lift_function_with_options, lift_module, lift_module_with,
};

const RAX: usize = 0;
const RCX: usize = 1;
const RDX: usize = 2;
const RSP: usize = 4;

const STATE_ADDR: u64 = 0x10_0000;
const STACK_TOP: u64 = 0x1F_0000;
const GUEST_BASE: u64 = 0x80_0000;
const MEMORY_BYTES: u64 = 16 << 20;

const RUNNER_JS_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/lift/tests/runner.js");

fn assemble(
    va: u64,
    build: impl FnOnce(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>,
) -> Vec<u8> {
    let mut a = CodeAssembler::new(64).expect("assembler");
    build(&mut a).expect("assemble");
    a.assemble(va).expect("encode")
}

fn decode_block(
    va: u64,
    bytes: &[u8],
    terminator: Terminator,
    successors: Vec<Edge>,
) -> BasicBlock {
    let mut decoder = iced_x86::Decoder::with_ip(64, bytes, va, iced_x86::DecoderOptions::NONE);
    let mut instructions = Vec::new();
    while decoder.can_decode() {
        instructions.push(decoder.decode());
    }
    BasicBlock {
        start: va,
        end: va + bytes.len() as u64,
        instructions,
        terminator,
        successors,
        calls: Vec::new(),
        diagnostics: Vec::new(),
    }
}

fn asm_fn(
    va: u64,
    build: impl FnOnce(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>,
) -> Function {
    let bytes = assemble(va, build);
    let image = CodeImage::new(0, vec![CodeSection::new(va, &bytes, true)], vec![va]);
    discover::discover(&image)
        .functions
        .remove(&va)
        .expect("discovered function")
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

fn temp_dir(tag: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = env::temp_dir().join(format!("pg6_r3_{tag}_{}_{}", std::process::id(), stamp));
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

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
    fn_name: String,
    regs: [u64; 16],
}

impl Case {
    fn new(fn_va: u64) -> Self {
        let mut regs = [0u64; 16];
        regs[RSP] = STACK_TOP;
        Self {
            fn_name: function_symbol(fn_va),
            regs,
        }
    }

    fn named(fn_name: impl Into<String>) -> Self {
        let mut regs = [0u64; 16];
        regs[RSP] = STACK_TOP;
        Self {
            fn_name: fn_name.into(),
            regs,
        }
    }

    fn reg(mut self, idx: usize, val: u64) -> Self {
        self.regs[idx] = val;
        self
    }
}

struct Outcome {
    regs: [u64; 16],
    error: String,
}

fn compile_and_link_ir(name: &str, mut ir: String, exports: &[String]) -> Option<BuiltWasm> {
    let tools = exec_tools()?;
    if !ir.contains(&format!("@{GUEST_BASE_SYMBOL} =")) {
        let _ = writeln!(ir, "@{GUEST_BASE_SYMBOL} = global i64 {GUEST_BASE}, align 8");
    } else {
        ir = ir.replace(
            &format!("@{GUEST_BASE_SYMBOL} = external global i64"),
            &format!("@{GUEST_BASE_SYMBOL} = global i64 {GUEST_BASE}, align 8"),
        );
    }
    let dir = temp_dir(name);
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
    for sym in exports {
        cmd.arg(format!("--export={sym}"));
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

fn build_wasm<'a>(
    name: &str,
    funcs: impl IntoIterator<Item = &'a Function>,
) -> Option<BuiltWasm> {
    let funcs: Vec<&Function> = funcs.into_iter().collect();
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
    let exports: Vec<String> = funcs.iter().map(|f| function_symbol(f.entry)).collect();
    compile_and_link_ir(name, lifted.ir, &exports)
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
        let _ = write!(json, "{{\"fn\":\"{}\",\"regs\":[", c.fn_name);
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
        json.push_str("],\"flags\":[0,0,0,0,0,0],\"mem\":[],\"read\":[],\"out\":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]}");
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
        "runner failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut results = Vec::new();
    for line in stdout.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        assert_eq!(parts.len(), 6, "malformed runner line: {line:?}");
        let mut regs = [0u64; 16];
        for (idx, hex) in parts[1].split(',').enumerate() {
            if idx < 16 && !hex.is_empty() {
                let h = hex.strip_prefix("0x").unwrap_or(hex);
                regs[idx] = u64::from_str_radix(h, 16).expect("hex reg");
            }
        }
        let error = parts[5].to_string();
        results.push(Outcome { regs, error });
    }
    assert_eq!(results.len(), cases.len(), "output count mismatch:\n{stdout}");
    results
}

// ================================================================================================
// 1. Exact DFS back_edges() for LOOP_BARRIER + RPO Block Lifting
// ================================================================================================

#[test]
fn dfs_back_edges_omits_barrier_on_non_loop_lower_va_merge_and_emits_on_true_loop() {
    // Acyclic PGO/hot-cold diamond whose merge block sits at a LOWER VA (0x1010) than both
    // the entry (0x1020) and the cold arm (0x1040):
    //   0x1020 (entry): test ecx, ecx; jnz 0x1040 (fallthrough 0x1010)
    //   0x1040 (cold):  add eax, 10; jmp 0x1010
    //   0x1010 (merge): add eax, 1; ret
    let b_entry = decode_block(
        0x1020,
        &assemble(0x1020, |a| {
            a.test(ecx, ecx)?;
            a.jne(0x1040u64)
        }),
        Terminator::Branch,
        vec![Edge::Taken(0x1040), Edge::Fallthrough(0x1010)],
    );
    let b_cold = decode_block(
        0x1040,
        &assemble(0x1040, |a| {
            a.add(eax, 10)?;
            a.jmp(0x1010u64)
        }),
        Terminator::Jump,
        vec![Edge::Jump(0x1010)],
    );
    let b_merge = decode_block(
        0x1010,
        &assemble(0x1010, |a| {
            a.add(eax, 1)?;
            a.ret()
        }),
        Terminator::Return,
        Vec::new(),
    );
    let acyclic = Function::from_blocks(0x1020, [b_merge, b_entry, b_cold]);
    assert!(acyclic.back_edges().is_empty(), "diamond has no back edges");

    let lifted_acyclic = lift_function(&acyclic).expect("lift acyclic diamond");
    assert!(
        !lifted_acyclic.ir.contains(LOOP_BARRIER),
        "non-loop lower-VA merge block must NOT get LOOP_BARRIER:\n{}",
        lifted_acyclic.ir
    );

    // RPO ordering check: entry (bb_1020) is emitted BEFORE lower-VA merge (bb_1010).
    let pos_entry = lifted_acyclic.ir.find("bb_1020:\n").expect("bb_1020");
    let pos_merge = lifted_acyclic.ir.find("bb_1010:\n").expect("bb_1010");
    assert!(
        pos_entry < pos_merge,
        "RPO must emit entry bb_1020 before lower-VA merge bb_1010:\n{}",
        lifted_acyclic.ir
    );

    // Single-predecessor higher-VA -> lower-VA EBB:
    //   0x1020 (entry): mov eax, ecx; add eax, 7; cmp eax, 10; jmp 0x1010
    //   0x1010 (succ):  je 0x1040 (fallthrough 0x1050)
    //   0x1040:         mov eax, 100; ret
    //   0x1050:         add eax, 3; ret
    let ebb_entry = decode_block(
        0x1020,
        &assemble(0x1020, |a| {
            a.mov(eax, ecx)?;
            a.add(eax, 7)?;
            a.cmp(eax, 10)?;
            a.jmp(0x1010u64)
        }),
        Terminator::Jump,
        vec![Edge::Jump(0x1010)],
    );
    let ebb_lower = decode_block(
        0x1010,
        &assemble(0x1010, |a| a.je(0x1040u64)),
        Terminator::Branch,
        vec![Edge::Taken(0x1040), Edge::Fallthrough(0x1050)],
    );
    let ebb_eq = decode_block(
        0x1040,
        &assemble(0x1040, |a| {
            a.mov(eax, 100)?;
            a.ret()
        }),
        Terminator::Return,
        Vec::new(),
    );
    let ebb_ne = decode_block(
        0x1050,
        &assemble(0x1050, |a| {
            a.add(eax, 3)?;
            a.ret()
        }),
        Terminator::Return,
        Vec::new(),
    );
    let ebb_fn = Function::from_blocks(0x1020, [ebb_lower, ebb_entry, ebb_eq, ebb_ne]);
    let lifted_ebb = lift_function(&ebb_fn).expect("lift lower-VA EBB");
    assert!(
        !lifted_ebb.ir.contains(LOOP_BARRIER),
        "lower-VA EBB must NOT emit LOOP_BARRIER:\n{}",
        lifted_ebb.ir
    );
    let bb_lower_ir = block_ir(&lifted_ebb.ir, "bb_1010");
    assert!(
        bb_lower_ir.contains("icmp eq i32 ") && !bb_lower_ir.contains("load i1, ptr %zf"),
        "RPO EBB should forward dominating FlagSource to lower-VA single-pred block:\n{}",
        lifted_ebb.ir
    );

    // True loop: entry 0x1000 -> loop head 0x1010 -> body 0x1020 -> back-edge 0x1010, exit 0x1030.
    let loop_fn = asm_fn(0x1000, |a| {
        let mut head = a.create_label();
        let mut done = a.create_label();
        a.xor(eax, eax)?;
        a.set_label(&mut head)?;
        a.test(ecx, ecx)?;
        a.jz(done)?;
        a.add(eax, ecx)?;
        a.dec(ecx)?;
        a.jmp(head)?;
        a.set_label(&mut done)?;
        a.ret()
    });
    let back = loop_fn.back_edges();
    assert_eq!(back.len(), 1, "expected 1 back-edge: {back:?}");
    let head_va = back[0].1;
    let lifted_loop = lift_function(&loop_fn).expect("lift true loop");
    let head_ir = block_ir(&lifted_loop.ir, &format!("bb_{head_va:X}"));
    assert!(
        head_ir.contains(LOOP_BARRIER),
        "true loop header bb_{head_va:X} MUST emit LOOP_BARRIER:\n{}",
        lifted_loop.ir
    );
    assert_eq!(
        lifted_loop.ir.matches(LOOP_BARRIER).count(),
        1,
        "only the true loop header gets LOOP_BARRIER:\n{}",
        lifted_loop.ir
    );

    // Wasm64 execution soundness check for the lower-VA EBB + acyclic diamond.
    if let Some(built) = build_wasm("rpo_ebb_sound", [&ebb_fn, &loop_fn]) {
        let out = run_wasm(
            &built,
            &[
                Case::new(0x1020).reg(RCX, 3),  // 3 + 7 == 10 -> 100
                Case::new(0x1020).reg(RCX, 5),  // 5 + 7 == 12 != 10 -> 15
                Case::new(0x1000).reg(RCX, 10), // sum 1..=10 = 55
            ],
        );
        assert_eq!(out[0].error, "");
        assert_eq!(out[0].regs[RAX], 100);
        assert_eq!(out[1].error, "");
        assert_eq!(out[1].regs[RAX], 15);
        assert_eq!(out[2].error, "");
        assert_eq!(out[2].regs[RAX], 55);
    }
}

// ================================================================================================
// 2. Range-Reduced `switch i32` + `!prof` + Shared Cold Dispatch Sink
// ================================================================================================

fn make_switch_fn(entry: u64, cases: &[u64]) -> Function {
    let mut blocks = Vec::new();
    let jmp_bytes = assemble(entry, |a| a.jmp(rcx));
    blocks.push(decode_block(
        entry,
        &jmp_bytes,
        Terminator::IndirectJump,
        cases.iter().map(|&c| Edge::JumpTable(c)).collect(),
    ));
    for (idx, &case_va) in cases.iter().enumerate() {
        let val = (idx as u32 + 1) * 11;
        let bytes = assemble(case_va, |a| {
            a.mov(eax, val)?;
            a.ret()
        });
        blocks.push(decode_block(case_va, &bytes, Terminator::Return, Vec::new()));
    }
    Function::from_blocks(entry, blocks)
}

#[test]
fn range_reduced_switch_i32_prof_and_shared_cold_dispatch_sink() {
    // 1. Single IndirectJump with 3 cases spanning 0x20 bytes -> range-reduced `switch i32`,
    //    `!prof` weights, and NO `cold_dispatch:` block.
    let single = make_switch_fn(0x2000, &[0x2010, 0x2020, 0x2030]);
    let lifted_single = lift_function(&single).expect("lift single switch");
    assert!(
        lifted_single.ir.contains("sub i64 "),
        "expected min_case subtraction:\n{}",
        lifted_single.ir
    );
    assert!(
        lifted_single.ir.contains("icmp ugt i64 ") && lifted_single.ir.contains(", 32\n"),
        "expected unsigned range check against span 0x20 (32):\n{}",
        lifted_single.ir
    );
    assert!(
        lifted_single.ir.contains("trunc i64 ") && lifted_single.ir.contains(" to i32\n"),
        "expected trunc to i32:\n{}",
        lifted_single.ir
    );
    assert!(
        lifted_single.ir.contains("switch i32 ")
            && lifted_single
                .ir
                .contains("!prof !{!\"branch_weights\", i32 1, i32 2000, i32 2000, i32 2000}"),
        "expected switch i32 with cold default !prof weights:\n{}",
        lifted_single.ir
    );
    assert!(
        !lifted_single.ir.contains("cold_dispatch:"),
        "single-IndirectJump function should stay inline without cold_dispatch:\n{}",
        lifted_single.ir
    );

    // 2. Span > u32::MAX stays `switch i64` with cold `!prof` default.
    let wide = make_switch_fn(0x1_0000_0000, &[0x1_0000_0020, 0x3_0000_0020]);
    let lifted_wide = lift_function(&wide).expect("lift wide switch");
    assert!(
        lifted_wide.ir.contains("switch i64 ")
            && lifted_wide
                .ir
                .contains("!prof !{!\"branch_weights\", i32 1, i32 2000, i32 2000}"),
        "span > u32::MAX must stay switch i64 with !prof:\n{}",
        lifted_wide.ir
    );

    // 3. Multi-IndirectJump function (two resolved switches + one unresolved jmp rdx):
    //    must share a single `cold_dispatch:` sink with phi(target) and phi(site) under IC!
    let b_entry = decode_block(
        0x3000,
        &assemble(0x3000, |a| {
            a.cmp(eax, 1)?;
            a.je(0x3020u64)
        }),
        Terminator::Branch,
        vec![Edge::Taken(0x3020), Edge::Fallthrough(0x3010)],
    );
    let b_sw1 = decode_block(
        0x3010,
        &assemble(0x3010, |a| a.jmp(rcx)),
        Terminator::IndirectJump,
        vec![Edge::JumpTable(0x3040), Edge::JumpTable(0x3050)],
    );
    let b_sw2 = decode_block(
        0x3020,
        &assemble(0x3020, |a| {
            a.cmp(eax, 2)?;
            a.je(0x3030u64)
        }),
        Terminator::Branch,
        vec![Edge::Taken(0x3030), Edge::Fallthrough(0x3028)],
    );
    let b_sw2_jmp = decode_block(
        0x3028,
        &assemble(0x3028, |a| a.jmp(rcx)),
        Terminator::IndirectJump,
        vec![Edge::JumpTable(0x3060), Edge::JumpTable(0x3070)],
    );
    let b_unres = decode_block(
        0x3030,
        &assemble(0x3030, |a| a.jmp(rdx)),
        Terminator::IndirectJump,
        Vec::new(),
    );
    let mut multi_blocks = vec![b_entry, b_sw1, b_sw2, b_sw2_jmp, b_unres];
    for (idx, va) in [0x3040u64, 0x3050, 0x3060, 0x3070].into_iter().enumerate() {
        let val = 100 + idx as u32;
        multi_blocks.push(decode_block(
            va,
            &assemble(va, |a| {
                a.mov(eax, val)?;
                a.ret()
            }),
            Terminator::Return,
            Vec::new(),
        ));
    }
    let multi = Function::from_blocks(0x3000, multi_blocks);

    // Without IC:
    let lifted_multi = lift_function(&multi).expect("lift multi switch");
    assert_eq!(
        lifted_multi
            .ir
            .matches(&format!("tail call void @{HELPER_INDIRECT_CALL}("))
            .count(),
        1,
        "all 3 IndirectJump blocks must share a single cold_dispatch tail call:\n{}",
        lifted_multi.ir
    );
    let sink_plain = block_ir(&lifted_multi.ir, "cold_dispatch");
    assert!(
        sink_plain.contains("phi i64 "),
        "shared cold_dispatch must phi target:\n{sink_plain}"
    );

    // With IC enabled:
    let summaries = FlagSummaries::compute([&multi]);
    let lifted_multi_ic = lift_function_with_options(
        &multi,
        GuestBase::default(),
        &summaries,
        LiftOptions {
            indirect_call_cache: true,
        },
    )
    .expect("lift multi switch with IC");
    assert_eq!(lifted_multi_ic.ic_sites, 3, "each IndirectJump owns its own IC site word");
    assert_eq!(
        lifted_multi_ic
            .ir
            .matches(&format!("tail call void @{IC_DISPATCH}("))
            .count(),
        1,
        "all 3 IndirectJump blocks must share one IC_DISPATCH call:\n{}",
        lifted_multi_ic.ir
    );
    let sink_ic = block_ir(&lifted_multi_ic.ir, "cold_dispatch");
    assert!(
        sink_ic.contains("phi i64 ") && sink_ic.contains("phi ptr "),
        "shared cold_dispatch under IC must phi both target and site ptr:\n{sink_ic}"
    );

    // Compile both plain and IC modules through LLVM to prove IR validity.
    if let Some(tool) = find_llvm_tool() {
        let dir = temp_dir("switch_sink");
        for (name, lifted) in [("plain", lifted_multi), ("ic", lifted_multi_ic)] {
            let mod_ir = emit_module(&[lifted]).expect("emit module");
            let ll = dir.join(format!("{name}.ll"));
            let obj = dir.join(format!("{name}.o"));
            fs::write(&ll, &mod_ir).expect("write ll");
            compile_to_wasm64_object(&tool, &ll, &obj)
                .unwrap_or_else(|e| panic!("{name} switch sink failed LLVM compile: {e}"));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    // Wasm64 execution test for range-reduced switch: in-range hits + below-min, gap, above-max misses.
    if let Some(built) = build_wasm("switch_i32_exec", [&single]) {
        let out = run_wasm(
            &built,
            &[
                Case::new(0x2000).reg(RCX, 0x2010), // case 0 -> 11
                Case::new(0x2000).reg(RCX, 0x2020), // case 1 -> 22
                Case::new(0x2000).reg(RCX, 0x2030), // case 2 -> 33
                Case::new(0x2000).reg(RCX, 0x2008), // below min -> dispatch fallback
                Case::new(0x2000).reg(RCX, 0x2018), // in-range gap -> dispatch fallback
                Case::new(0x2000).reg(RCX, 0x2040), // above max -> dispatch fallback
            ],
        );
        assert_eq!(out[0].regs[RAX], 11);
        assert_eq!(out[1].regs[RAX], 22);
        assert_eq!(out[2].regs[RAX], 33);
        assert!(!out[3].error.is_empty(), "below-min must hit runtime dispatcher");
        assert!(!out[4].error.is_empty(), "in-range gap must hit runtime dispatcher");
        assert!(!out[5].error.is_empty(), "above-max must hit runtime dispatcher");
    }
}

// ================================================================================================
// 3. Two-Level Radix-64 Shard Dispatcher + IC_DISPATCH_IR Merged Load & !prof
// ================================================================================================

#[test]
fn radix64_shard_dispatcher_and_ic_dispatch_ir_optimizations() {
    // A. <= 64 functions stays flat single-level switch.
    let small_lifted: Vec<_> = (0..64u64)
        .map(|i| {
            let va = 0x10_0000 + i * 0x10;
            let f = asm_fn(va, |a| {
                a.mov(eax, i as u32)?;
                a.ret()
            });
            lift_function(&f).expect("lift small")
        })
        .collect();
    let empty_ext = HashSet::new();
    let small_ir = emit_module_with_dispatch(
        &small_lifted,
        Some(ShardDispatch {
            dispatcher_symbol: "__playgta6_dispatch_small",
            external_entries: &empty_ext,
        }),
    )
    .expect("emit small shard");
    assert!(
        !small_ir.contains("__playgta6_dispatch_small_b0"),
        "<=64 functions must keep flat dispatcher:\n{small_ir}"
    );

    // B. 130 functions (>64 -> 3 radix-64 buckets: 64 + 64 + 2).
    let count = 130u64;
    let big_lifted: Vec<_> = (0..count)
        .map(|i| {
            let va = 0x20_0000 + i * 0x10;
            let val = (i as u32) * 3 + 7;
            let f = asm_fn(va, |a| {
                a.mov(eax, val)?;
                a.ret()
            });
            lift_function(&f).expect("lift big")
        })
        .collect();
    let disp = "__playgta6_dispatch_radix";
    let radix_ir = emit_module_with_dispatch(
        &big_lifted,
        Some(ShardDispatch {
            dispatcher_symbol: disp,
            external_entries: &empty_ext,
        }),
    )
    .expect("emit radix64 shard");
    for g in 0..3 {
        assert!(
            radix_ir.contains(&format!(
                "define internal void @{disp}_b{g}(i32 noundef %slot, ptr noundef %state) unnamed_addr noinline #0 {{"
            )),
            "missing radix-64 bucket helper b{g}"
        );
    }
    assert!(
        !radix_ir.contains(&format!("@{disp}_b3(")),
        "130 functions must emit exactly 3 buckets (0..2)"
    );
    assert!(
        radix_ir.contains("%group = lshr i32 %local_idx, 6")
            && radix_ir.contains("%slot = and i32 %local_idx, 63")
            && radix_ir.contains("switch i32 %group, label %invalid ["),
        "top-level dispatcher must shift/mask by radix 64"
    );

    // Compile and execute the radix-64 dispatcher on Wasm64 via thin wrapper `@call_disp`.
    let mut exec_ir = radix_ir.clone();
    exec_ir.push_str(
        "\ndefine void @call_disp(ptr noundef %state) #0 {\n\
         entry:\n\
           %idx_ptr = getelementptr inbounds i8, ptr %state, i64 8\n\
           %idx64 = load i64, ptr %idx_ptr, align 8\n\
           %idx = trunc i64 %idx64 to i32\n\
           tail call void @__playgta6_dispatch_radix(i32 noundef %idx, ptr noundef %state)\n\
           ret void\n\
         }\n",
    );
    if let Some(built) =
        compile_and_link_ir("radix64_exec", exec_ir, &["call_disp".to_string()])
    {
        let valid_indices = [0u64, 1, 63, 64, 65, 127, 128, 129];
        let invalid_indices = [130u64, 192, u64::from(u32::MAX)];
        let mut cases: Vec<Case> = valid_indices
            .iter()
            .chain(invalid_indices.iter())
            .map(|&idx| Case::named("call_disp").reg(RCX, idx))
            .collect();
        let out = run_wasm(&built, &cases);
        for (i, &idx) in valid_indices.iter().enumerate() {
            assert_eq!(out[i].error, "", "valid idx {idx} must not trap");
            assert_eq!(out[i].regs[RAX], idx * 3 + 7, "wrong result for idx {idx}");
        }
        for (j, &idx) in invalid_indices.iter().enumerate() {
            let o = &out[valid_indices.len() + j];
            assert!(!o.error.is_empty(), "invalid idx {idx} must trap");
        }
        cases.clear();
    }

    // C. `IC_DISPATCH_IR` merged 64-bit monotonic header load + `!prof` on all 7 branches.
    let ic_fn = asm_fn(0x30_0000, |a| a.jmp(rax));
    let summaries = FlagSummaries::compute([&ic_fn]);
    let lifted_ic = lift_function_with_options(
        &ic_fn,
        GuestBase::default(),
        &summaries,
        LiftOptions {
            indirect_call_cache: true,
        },
    )
    .expect("lift IC fn");
    let ic_mod = emit_module(&[lifted_ic]).expect("emit IC module");
    let ic_body_start = ic_mod
        .find(&format!("define internal void @{IC_DISPATCH}("))
        .expect("IC_DISPATCH definition");
    let ic_body_end = ic_mod[ic_body_start..]
        .find("\n}\n")
        .expect("end of IC_DISPATCH")
        + ic_body_start
        + 3;
    let ic_body = &ic_mod[ic_body_start..ic_body_end];
    assert!(
        ic_body.contains("load atomic i64, ptr %table monotonic, align 8"),
        "IC_DISPATCH must merge epoch+record into one 64-bit monotonic load:\n{ic_body}"
    );
    assert!(
        !ic_body.contains("load atomic i32, ptr %table")
            && !ic_body.contains("getelementptr inbounds i8, ptr %table, i64 4"),
        "separate 32-bit epoch/record loads must be gone:\n{ic_body}"
    );
    let cond_branches: Vec<&str> = ic_body
        .lines()
        .filter(|l| l.trim_start().starts_with("br i1 "))
        .collect();
    assert_eq!(cond_branches.len(), 7, "expected 7 conditional branches in IC_DISPATCH");
    for br in cond_branches {
        assert!(
            br.contains("!prof !{!\"branch_weights\","),
            "every conditional branch in IC_DISPATCH must carry !prof:\n{br}"
        );
    }
    if let Some(tool) = find_llvm_tool() {
        let dir = temp_dir("ic_dispatch");
        let ll = dir.join("ic.ll");
        let obj = dir.join("ic.o");
        fs::write(&ll, &ic_mod).expect("write ic.ll");
        compile_to_wasm64_object(&tool, &ll, &obj)
            .unwrap_or_else(|e| panic!("IC_DISPATCH module failed LLVM compile: {e}"));
        let _ = fs::remove_dir_all(&dir);
    }
}

// ================================================================================================
// 4. `UDIV128_IR` Native `@llvm.ctlz.i64` / `@llvm.fshl.i64` + Edge-Case Execution
// ================================================================================================

#[test]
fn udiv128_uses_native_ctlz_fshl_and_passes_edge_cases() {
    let f_udiv = asm_fn(0x40_0000, |a| {
        a.div(rcx)?;
        a.ret()
    });
    let f_sdiv = asm_fn(0x40_0100, |a| {
        a.idiv(rcx)?;
        a.ret()
    });

    // Module with only `div rcx` declares ctlz.i64 + fshl.i64 and uses them in UDIV128_IR.
    let udiv_mod = lift_module([&f_udiv]).expect("lift udiv module");
    assert!(
        udiv_mod.ir.contains("declare i64 @llvm.ctlz.i64(i64, i1)"),
        "UDIV128 must auto-declare @llvm.ctlz.i64"
    );
    assert!(
        udiv_mod.ir.contains("declare i64 @llvm.fshl.i64(i64, i64, i64)"),
        "UDIV128 must auto-declare @llvm.fshl.i64"
    );
    assert!(
        udiv_mod
            .ir
            .contains("%s = call i64 @llvm.ctlz.i64(i64 %d, i1 true)")
            && udiv_mod.ir.contains("%dn = shl i64 %d, %s")
            && udiv_mod
                .ir
                .contains("%un64 = call i64 @llvm.fshl.i64(i64 %hi, i64 %lo, i64 %s)"),
        "UDIV128_IR must normalize via @llvm.ctlz.i64 + @llvm.fshl.i64"
    );
    assert!(
        !udiv_mod.ir.contains("%c32 = icmp ult i64 %d, 4294967296"),
        "legacy 29-op manual CLZ chain must be removed"
    );

    // Module with only `idiv rcx` (Sdiv128 -> Udiv128) ALSO auto-declares ctlz + fshl!
    let sdiv_mod = lift_module([&f_sdiv]).expect("lift sdiv module");
    assert!(
        sdiv_mod.ir.contains("declare i64 @llvm.ctlz.i64(i64, i1)")
            && sdiv_mod.ir.contains("declare i64 @llvm.fshl.i64(i64, i64, i64)"),
        "Sdiv128 -> Udiv128 must auto-declare ctlz.i64 and fshl.i64"
    );

    // Wasm64 execution over edge cases: s == 0, s == 1, s == 31, s == 32, s == 62, max dividend,
    // fast path (hi == 0, d == 1 where ctlz would be 63), and overflow / div-by-zero traps!
    if let Some(built) = build_wasm("udiv128_edges", [&f_udiv, &f_sdiv]) {
        let udiv_ok: &[(u64, u64, u64)] = &[
            // Fast path: hi == 0, d == 1 (s == 63 case)
            (0, u64::MAX, 1),
            (0, 0xDEAD_BEEF_CAFE_BABE, 0x1_0000_0001),
            // s == 0 (d has bit 63 set):
            (0x7FFF_FFFF_FFFF_FFFF, u64::MAX, 0x8000_0000_0000_0000),
            (0x7FFF_FFFF_FFFF_FFFF, u64::MAX, 0x8000_0000_0000_0001),
            (u64::MAX - 1, u64::MAX, u64::MAX),
            (0x8000_0000_0000_0000, 0x1234_5678_9ABC_DEF0, 0xFFFF_FFFF_0000_0001),
            // s == 1:
            (0x3FFF_FFFF_FFFF_FFFF, u64::MAX, 0x4000_0000_0000_0001),
            // s == 31 / 32 / 33 (limb boundary transitions):
            (0x0000_0001_0000_0000, 0xFFFF_FFFF_FFFF_FFFF, 0x0000_0001_0000_0001),
            (0x0000_0000_FFFF_FFFE, 0xFFFF_FFFF_FFFF_FFFF, 0x0000_0000_FFFF_FFFF),
            (0x0000_0000_7FFF_FFFE, 0x1234_5678_9ABC_DEF0, 0x0000_0000_7FFF_FFFF),
            // s == 62 (smallest wide divisor d = 2, max non-overflowing hi = 1):
            (1, u64::MAX, 2),
            (1, 0, 2),
            // Correction-step stress cases (qhat initially >= 2^32 or overestimates by 2):
            (0x0000_0000_0000_0002, 0xFFFF_FFFF_FFFF_FFFF, 0x0000_0000_0000_0003),
            (0x7FFF_FFFF_0000_0000, 0x0000_0000_0000_0000, 0x7FFF_FFFF_FFFF_FFFF),
        ];
        let udiv_trap: &[(u64, u64, u64)] = &[
            (0, 1, 0),            // div by zero
            (5, 0, 5),            // hi == d -> quotient == 2^64 (overflow)
            (6, 0, 5),            // hi > d (overflow)
            (u64::MAX, u64::MAX, u64::MAX),
        ];
        let sdiv_ok: &[(i64, u64, i64)] = &[
            (0x3FFF_FFFF_FFFF_FFFE, u64::MAX, i64::MAX), // q = i64::MAX, r = i64::MAX - 1
            (-0x3FFF_FFFF_FFFF_FFFF, 0, i64::MIN),       // q = 2^63 - 2, r = 0
            (-1, 0xFFFF_FFFF_FFFF_FFFC, 3),              // -4 / 3 = -1 rem -1
            (1, 0x0000_0000_0000_0005, -7),
        ];
        let sdiv_trap: &[(i64, u64, i64)] = &[
            (0x3FFF_FFFF_FFFF_FFFF, u64::MAX, i64::MAX), // q = 2^63 + 1 > i64::MAX
            (-0x4000_0000_0000_0000, 0, i64::MIN),       // q = +2^63 > i64::MAX
            (-1, i64::MIN as u64, -1),                   // INT64_MIN / -1
            (0, 1, 0),                                   // div by zero
        ];

        let mut cases = Vec::new();
        for &(hi, lo, d) in udiv_ok {
            cases.push(Case::new(0x40_0000).reg(RDX, hi).reg(RAX, lo).reg(RCX, d));
        }
        for &(hi, lo, d) in udiv_trap {
            cases.push(Case::new(0x40_0000).reg(RDX, hi).reg(RAX, lo).reg(RCX, d));
        }
        for &(hi, lo, d) in sdiv_ok {
            cases.push(
                Case::new(0x40_0100)
                    .reg(RDX, hi as u64)
                    .reg(RAX, lo)
                    .reg(RCX, d as u64),
            );
        }
        for &(hi, lo, d) in sdiv_trap {
            cases.push(
                Case::new(0x40_0100)
                    .reg(RDX, hi as u64)
                    .reg(RAX, lo)
                    .reg(RCX, d as u64),
            );
        }

        let out = run_wasm(&built, &cases);
        let mut cursor = 0usize;
        for &(hi, lo, d) in udiv_ok {
            let n = (u128::from(hi) << 64) | u128::from(lo);
            let want_q = (n / u128::from(d)) as u64;
            let want_r = (n % u128::from(d)) as u64;
            assert_eq!(out[cursor].error, "", "udiv ({hi:#x}:{lo:#x})/{d:#x}");
            assert_eq!(out[cursor].regs[RAX], want_q, "q mismatch for ({hi:#x}:{lo:#x})/{d:#x}");
            assert_eq!(out[cursor].regs[RDX], want_r, "r mismatch for ({hi:#x}:{lo:#x})/{d:#x}");
            cursor += 1;
        }
        for &(hi, lo, d) in udiv_trap {
            assert!(
                !out[cursor].error.is_empty(),
                "udiv ({hi:#x}:{lo:#x})/{d:#x} must trap"
            );
            cursor += 1;
        }
        for &(hi, lo, d) in sdiv_ok {
            let n = (i128::from(hi) << 64) | i128::from(lo);
            let want_q = (n / i128::from(d)) as i64 as u64;
            let want_r = (n % i128::from(d)) as i64 as u64;
            assert_eq!(out[cursor].error, "", "sdiv ({hi:#x}:{lo:#x})/{d:#x}");
            assert_eq!(out[cursor].regs[RAX], want_q, "sq mismatch for ({hi:#x}:{lo:#x})/{d:#x}");
            assert_eq!(out[cursor].regs[RDX], want_r, "sr mismatch for ({hi:#x}:{lo:#x})/{d:#x}");
            cursor += 1;
        }
        for &(hi, lo, d) in sdiv_trap {
            assert!(
                !out[cursor].error.is_empty(),
                "sdiv ({hi:#x}:{lo:#x})/{d:#x} must trap"
            );
            cursor += 1;
        }
    }
}

// ================================================================================================
// 5. `ir_postpass` Pure Helper Pruning (`pdep`, `pext`, `crc32c`, `umul128`)
// ================================================================================================

#[test]
fn ir_postpass_prunes_unused_pure_internal_helpers() {
    // Every result (`rax`, `rdx`) is overwritten before returning, and flags are killed by `sub`,
    // so `drop_overwritten_slot_stores` + `drop_unused_values` must prune all 6 pure helper calls!
    let f = asm_fn(0x50_0000, |a| {
        a.pdep(rax, rcx, rdx)?;
        a.pext(rax, rcx, rdx)?;
        a.crc32(eax, cl)?;
        a.crc32(eax, cx)?;
        a.crc32(eax, ecx)?;
        a.crc32(rax, rcx)?;
        a.mul(rcx)?;
        a.xor(eax, eax)?;
        a.xor(edx, edx)?;
        a.ret()
    });
    let lifted = lift_function(&f).expect("lift dead pure helpers");
    assert!(lifted.unsupported.is_empty(), "{:?}", lifted.unsupported);
    for helper in [
        "@__playgta6_pdep(",
        "@__playgta6_pext(",
        "@__playgta6_crc32c_u8(",
        "@__playgta6_crc32c_u16(",
        "@__playgta6_crc32c_u32(",
        "@__playgta6_umul128(",
    ] {
        assert!(
            !lifted.ir.contains(helper),
            "unused pure helper call {helper} must be pruned by ir_postpass:\n{}",
            lifted.ir
        );
    }
}
