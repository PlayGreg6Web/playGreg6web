//! End-to-end IR-shape, Wasm64 `opt -O2 | llc` assembly, Native retargeting, and Wasm64 Node
//! execution tests for the Pure-Register `PCMPSTR_IR` + SIMD128 Cleanup Wave:
//! 1. Pure-register `@__playgta6_pcmpstr` (`helpers.rs`): zero stack `alloca`s, zero memory
//!    loads/stores, rotating `<16 x i8>` / `<8 x i16>` `shufflevector` loops, and width/mode-
//!    specialized length computation inside `%isword`/`%implicit` branches.
//! 2. Native `<2 x i64>` overshift check for `vpsllvq`/`vpsrlvq` (`int.rs`):
//!    `(c >> 6) == 0` via `lshr <2 x i64> %c, <i64 6, i64 6>`, `icmp eq`, `sext`, `and`.
//! 3. Native `@llvm.wasm.bitmask.v8i16` + `@llvm.cttz.i32` for `phminposuw`/`vphminposuw`
//!    (`crypto.rs`).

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
use playgta6_recomp::lift::target::LiftTarget;
use playgta6_recomp::lift::{
    GUEST_BASE_SYMBOL, GuestBase, MemoryModel, STATE_FLAGS_OFFSET, STATE_GPR_OFFSET,
    STATE_MXCSR_OFFSET, STATE_RESUME_RIP_OFFSET, STATE_SIZE, STATE_UNWIND_PENDING_OFFSET,
    STATE_XMM_OFFSET, function_symbol, lift_function, lift_module, lift_module_with,
};

const RAX: usize = 0;
const RCX: usize = 1;
const RDX: usize = 2;
const RSP: usize = 4;
const R8: usize = 8;

const STATE_ADDR: u64 = 0x10_0000;
const DATA_ADDR: u64 = 0x18_0000;
const STACK_TOP: u64 = 0x1F_0000;
const CODE_BASE: u64 = 0x30_0000;
const GUEST_BASE: u64 = 0x80_0000;
const MEMORY_BYTES: u64 = 16 << 20;

const RUNNER_JS_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/lift/tests/runner.js");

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

fn helper_def<'a>(ir: &'a str, name: &str) -> &'a str {
    let needle = format!("@{name}(");
    let mut offset = 0usize;
    let line_start = loop {
        let rel = ir[offset..]
            .find(&needle)
            .unwrap_or_else(|| panic!("missing definition for @{name} in:\n{ir}"));
        let pos = offset + rel;
        let ls = ir[..pos].rfind('\n').map_or(0, |i| i + 1);
        if ir[ls..].starts_with("define ") {
            break ls;
        }
        offset = pos + needle.len();
    };
    let rest = &ir[line_start..];
    let end = rest
        .find("\n}\n")
        .map_or(rest.len(), |i| i + "\n}\n".len());
    &rest[..end]
}

// ================================================================================================
// 1. IR-shape and Native retargeting tests
// ================================================================================================

#[test]
fn pcmpstr_ir_pure_register_zero_alloca_and_specialized_entries() {
    let f = asm_fn(0x1000, |a| {
        a.pcmpistri(xmm0, xmm1, 0x00)?; // byte EqualAny
        a.pcmpestri(xmm0, xmm1, 0x04)?; // byte Ranges
        a.pcmpistrm(xmm0, xmm1, 0x0D)?; // word EqualOrdered
        a.pcmpestrm(xmm0, xmm1, 0x15)?; // word Ranges negative polarity
        a.ret()
    });
    let module = lift_module([&f]).expect("lifts");
    assert!(module.functions[0].unsupported.is_empty());

    let def = helper_def(&module.ir, "__playgta6_pcmpstr");
    assert!(
        def.contains(" noinline ") && def.contains(" readnone "),
        "__playgta6_pcmpstr must remain noinline readnone:\n{def}"
    );
    assert!(
        !def.contains("alloca")
            && !def.contains("load ")
            && !def.contains("store ")
            && !def.contains("getelementptr ")
            && !def.contains("extractelement "),
        "__playgta6_pcmpstr must be 100% pure-register with zero alloca/load/store/gep/extract:\n{def}"
    );
    for label in ["b_entry:", "b_imp:", "b_exp:", "w_entry:", "w_imp:", "w_exp:"] {
        assert!(
            def.contains(label),
            "__playgta6_pcmpstr must specialize width & implicit/explicit entry ({label}):\n{def}"
        );
    }
    assert!(
        def.contains("phi <16 x i8>") && def.contains("phi <8 x i16>"),
        "__playgta6_pcmpstr must carry rotating vector PHIs in registers:\n{def}"
    );
    assert!(
        def.contains("shufflevector <16 x i8>") && def.contains("shufflevector <8 x i16>"),
        "__playgta6_pcmpstr must splat and rotate via shufflevector:\n{def}"
    );
    assert!(
        def.contains("@llvm.wasm.bitmask.v16i8(")
            && def.contains("@llvm.wasm.bitmask.v8i16(")
            && def.contains("@llvm.cttz.i32("),
        "__playgta6_pcmpstr must use wasm bitmask + cttz.i32:\n{def}"
    );

    let native_ir = LiftTarget::native_host().retarget(module.ir);
    assert!(
        !native_ir.contains("llvm.wasm."),
        "wasm intrinsic leaked into native IR:\n{native_ir}"
    );
}

#[test]
fn vpsllvq_vpsrlvq_ir_uses_native_i64x2_lshr6_overshift_check() {
    let f = asm_fn(0x1000, |a| {
        a.vpsllvq(xmm0, xmm1, xmm2)?;
        a.vpsrlvq(xmm3, xmm4, xmm5)?;
        a.vpsllvq(ymm6, ymm7, ymm8)?;
        a.vpsrlvq(ymm9, ymm10, ymm11)?;
        a.ret()
    });
    let lifted = lift_function(&f).expect("lifts");
    assert!(lifted.unsupported.is_empty());
    let ir = &lifted.ir;

    // 1 + 1 + 2 + 2 = 6 128-bit <2 x i64> variable shifts.
    assert_eq!(
        ir.matches("lshr <2 x i64> ").filter(|_| true).count() >= 6,
        true,
        "expected <2 x i64> lshr for overshift check:\n{ir}"
    );
    assert_eq!(
        ir.matches("<i64 6, i64 6>").count(),
        6,
        "each 128-bit lane must check overshift via lshr <2 x i64> by <i64 6, i64 6>:\n{ir}"
    );
    assert_eq!(
        ir.matches("icmp eq <2 x i64> ").count(),
        6,
        "each 128-bit lane must compare (c >> 6) == 0:\n{ir}"
    );
    assert_eq!(
        ir.matches("sext <2 x i1> ").count(),
        6,
        "each 128-bit lane must sext <2 x i1> to <2 x i64>:\n{ir}"
    );
    assert!(
        !ir.contains("<i32 63, i32 0, i32 63, i32 0>")
            && !ir.contains("icmp ugt <4 x i32>")
            && !ir.contains("icmp ugt <2 x i64>"),
        "vpsllvq/vpsrlvq must not use legacy <4 x i32> compare or scalarized i64 ugt:\n{ir}"
    );
}

#[test]
fn phminposuw_ir_uses_native_bitmask_v8i16_and_cttz_i32() {
    let f = asm_fn(0x1000, |a| {
        a.phminposuw(xmm0, xmm1)?;
        a.vphminposuw(xmm2, xmm3)?;
        a.phminposuw(xmm4, xmmword_ptr(rcx))?;
        a.ret()
    });
    let module = lift_module([&f]).expect("lifts");
    assert!(module.functions[0].unsupported.is_empty());
    let ir = &module.functions[0].ir;

    assert_eq!(
        ir.matches("sext <8 x i1> ").count(),
        3,
        "phminposuw must sext <8 x i1> eq to <8 x i16>:\n{ir}"
    );
    assert_eq!(
        ir.matches("call i32 @llvm.wasm.bitmask.v8i16(<8 x i16> ").count(),
        3,
        "phminposuw must use @llvm.wasm.bitmask.v8i16:\n{ir}"
    );
    assert_eq!(
        ir.matches("call i32 @llvm.cttz.i32(i32 ").count(),
        3,
        "phminposuw must use @llvm.cttz.i32:\n{ir}"
    );
    assert_eq!(
        ir.matches("trunc i32 ").count(),
        3,
        "phminposuw must trunc i32 cttz result to i16:\n{ir}"
    );
    assert!(
        !ir.contains("bitcast <8 x i1>") && !ir.contains("@llvm.cttz.i16("),
        "phminposuw must not use legacy bitcast <8 x i1> or @llvm.cttz.i16:\n{ir}"
    );

    let native_ir = LiftTarget::native_host().retarget(module.ir);
    assert!(
        !native_ir.contains("llvm.wasm."),
        "wasm intrinsic leaked into native IR:\n{native_ir}"
    );
}

// ================================================================================================
// 2. Wasm64 `opt -O2 | llc` assembly assertions & Node execution harness
// ================================================================================================

fn compile_to_wasm64_asm(ir: &str) -> Option<String> {
    let tool = find_llvm_tool()?;
    let dir = unique_temp_dir("pcmpstr_asm");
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
fn wasm64_opt_llc_assembly_pcmpstr_shift64_minpos() {
    let f_pcmp_b = asm_fn(CODE_BASE, |a| {
        a.pcmpistri(xmm0, xmm1, 0x0C)?;
        a.ret()
    });
    let f_pcmp_w = asm_fn(CODE_BASE + 0x80, |a| {
        a.pcmpistri(xmm0, xmm1, 0x0D)?;
        a.ret()
    });
    let f_shl64 = asm_fn(CODE_BASE + 0x100, |a| {
        a.vpsllvq(xmm0, xmm1, xmm2)?;
        a.ret()
    });
    let f_shr64 = asm_fn(CODE_BASE + 0x200, |a| {
        a.vpsrlvq(xmm0, xmm1, xmm2)?;
        a.ret()
    });
    let f_minpos = asm_fn(CODE_BASE + 0x300, |a| {
        a.phminposuw(xmm0, xmm1)?;
        a.ret()
    });

    let lifted = lift_module([&f_pcmp_b, &f_pcmp_w, &f_shl64, &f_shr64, &f_minpos]).expect("lifts");
    let Some(asm) = compile_to_wasm64_asm(&lifted.ir) else {
        eprintln!("skipping wasm64_opt_llc_assembly_pcmpstr_shift64_minpos: no wasm64 LLVM tool");
        return;
    };

    let s_pcmp = asm_fn_section(&asm, "__playgta6_pcmpstr");
    assert!(
        !s_pcmp.contains("__stack_pointer") && !s_pcmp.contains(".load"),
        "__playgta6_pcmpstr must have zero shadow-stack frame and zero memory loads:\n{s_pcmp}"
    );
    assert!(
        s_pcmp.contains("i8x16.shuffle")
            && s_pcmp.contains("i8x16.bitmask")
            && s_pcmp.contains("i16x8.bitmask")
            && s_pcmp.contains("i32.ctz"),
        "__playgta6_pcmpstr must lower to SIMD128 shuffle + bitmask + ctz:\n{s_pcmp}"
    );

    for (label, va) in [("vpsllvq", CODE_BASE + 0x100), ("vpsrlvq", CODE_BASE + 0x200)] {
        let s = asm_fn_section(&asm, &function_symbol(va));
        assert!(
            s.contains("i64x2.shr_u") && s.contains("i64x2.eq") && s.contains("v128.and"),
            "{label} must lower overshift check to i64x2.shr_u + i64x2.eq + v128.and:\n{s}"
        );
        assert!(
            !s.contains("i32x4.gt_u") && !s.contains("i64.lt_u") && !s.contains("i64.select"),
            "{label} must not emit i32x4.gt_u or scalarized i64.lt_u/i64.select:\n{s}"
        );
    }

    let s_minpos = asm_fn_section(&asm, &function_symbol(CODE_BASE + 0x300));
    assert!(
        s_minpos.contains("i16x8.min_u")
            && s_minpos.contains("i16x8.eq")
            && s_minpos.contains("i16x8.bitmask")
            && s_minpos.contains("i32.ctz"),
        "phminposuw must lower to i16x8.min_u + i16x8.eq + i16x8.bitmask + i32.ctz:\n{s_minpos}"
    );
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

struct Case {
    fn_va: u64,
    regs: [u64; 16],
    flags: [u8; 6],
    mem: Vec<(u64, Vec<u8>)>,
    read: Vec<(u64, usize)>,
    out: Vec<usize>,
}

impl Case {
    fn new(fn_va: u64) -> Self {
        let mut regs = [0u64; 16];
        regs[RSP] = STACK_TOP;
        Self {
            fn_va,
            regs,
            flags: [0; 6],
            mem: Vec::new(),
            read: Vec::new(),
            out: vec![RCX],
        }
    }

    fn reg(mut self, idx: usize, val: u64) -> Self {
        self.regs[idx] = val;
        self
    }

    fn flags(mut self, flags: [u8; 6]) -> Self {
        self.flags = flags;
        self
    }

    fn mem(mut self, addr: u64, data: Vec<u8>) -> Self {
        self.mem.push((addr, data));
        self
    }

    fn read(mut self, addr: u64, len: usize) -> Self {
        self.read.push((addr, len));
        self
    }

    fn out(mut self, regs: Vec<usize>) -> Self {
        self.out = regs;
        self
    }
}

struct Outcome {
    regs: Vec<u64>,
    flags: [u8; 6],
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
    let dir = unique_temp_dir(&format!("exec_{name}"));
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
        let _ = write!(
            json,
            "],\"flags\":[{},{},{},{},{},{}],\"mem\":[",
            c.flags[0], c.flags[1], c.flags[2], c.flags[3], c.flags[4], c.flags[5]
        );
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
        json.push_str("],\"out\":[");
        for (oi, &r) in c.out.iter().enumerate() {
            if oi > 0 {
                json.push(',');
            }
            let _ = write!(json, "{r}");
        }
        json.push_str("]}");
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
        let regs = if parts[1].is_empty() {
            Vec::new()
        } else {
            parts[1]
                .split(',')
                .map(|hex| u64::from_str_radix(hex.trim_start_matches("0x"), 16).expect("reg hex"))
                .collect()
        };
        let fl_bytes: Vec<u8> = parts[2]
            .bytes()
            .map(|b| match b {
                b'0' => 0,
                b'1' => 1,
                _ => panic!("invalid flag char in {:?}", parts[2]),
            })
            .collect();
        assert_eq!(fl_bytes.len(), 6, "expected 6 flags in {line:?}");
        let flags = [
            fl_bytes[0],
            fl_bytes[1],
            fl_bytes[2],
            fl_bytes[3],
            fl_bytes[4],
            fl_bytes[5],
        ];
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

// ================================================================================================
// 3. Intel SDM SSE4.2 PCMPSTR reference oracle & exhaustive Wasm64 execution tests
// ================================================================================================

/// Exact Intel SDM pseudo-code reference for `pcmp{i,e}str{i,m}`.
/// Returns `(index_rcx, mask_xmm0, flags [CF, PF, AF, ZF, SF, OF])`.
fn pcmpstr_ref(
    imm: u8,
    a: [u8; 16],
    b: [u8; 16],
    la_raw: i64,
    lb_raw: i64,
    explicit: bool,
) -> (u32, [u8; 16], [u8; 6]) {
    let is_word = (imm & 1) != 0;
    let is_signed = (imm & 2) != 0;
    let agg = (imm >> 2) & 3;
    let pol = (imm >> 4) & 3;
    let ctrl = (imm >> 6) & 1;
    let n: usize = if is_word { 8 } else { 16 };

    let elem_u = |buf: &[u8; 16], idx: usize| -> u16 {
        if is_word {
            u16::from_le_bytes([buf[2 * idx], buf[2 * idx + 1]])
        } else {
            buf[idx] as u16
        }
    };
    let elem_s = |buf: &[u8; 16], idx: usize| -> i32 {
        if is_word {
            i16::from_le_bytes([buf[2 * idx], buf[2 * idx + 1]]) as i32
        } else {
            (buf[idx] as i8) as i32
        }
    };

    let clamp_len = |raw: i64| -> usize {
        let abs = raw.unsigned_abs();
        abs.min(n as u64) as usize
    };
    let implicit_len = |buf: &[u8; 16]| -> usize {
        (0..n).find(|&i| elem_u(buf, i) == 0).unwrap_or(n)
    };
    let la = if explicit {
        clamp_len(la_raw)
    } else {
        implicit_len(&a)
    };
    let lb = if explicit {
        clamp_len(lb_raw)
    } else {
        implicit_len(&b)
    };

    // Build raw comparison matrix `res[i][j]` (`i` = a index, `j` = b index), then apply invalid
    // element overrides per Intel SDM Table 4-1.
    let mut int_res1: u32 = 0;
    match agg {
        0 => {
            // EqualAny
            for j in 0..n {
                if j >= lb {
                    continue;
                }
                let mut hit = false;
                for i in 0..la {
                    if elem_u(&a, i) == elem_u(&b, j) {
                        hit = true;
                        break;
                    }
                }
                if hit {
                    int_res1 |= 1 << j;
                }
            }
        }
        1 => {
            // Ranges
            let pairs = la / 2;
            for j in 0..n {
                if j >= lb {
                    continue;
                }
                let mut hit = false;
                for p in 0..pairs {
                    let lo_i = 2 * p;
                    let hi_i = 2 * p + 1;
                    let in_rng = if is_signed {
                        let bv = elem_s(&b, j);
                        bv >= elem_s(&a, lo_i) && bv <= elem_s(&a, hi_i)
                    } else {
                        let bv = elem_u(&b, j);
                        bv >= elem_u(&a, lo_i) && bv <= elem_u(&a, hi_i)
                    };
                    if in_rng {
                        hit = true;
                        break;
                    }
                }
                if hit {
                    int_res1 |= 1 << j;
                }
            }
        }
        2 => {
            // EqualEach
            for i in 0..n {
                let va = i < la;
                let vb = i < lb;
                let eq = match (va, vb) {
                    (false, false) => true,
                    (true, true) => elem_u(&a, i) == elem_u(&b, i),
                    _ => false,
                };
                if eq {
                    int_res1 |= 1 << i;
                }
            }
        }
        3 => {
            // EqualOrdered
            for j in 0..n {
                let mut ok = true;
                for i in 0..la {
                    let k = j + i;
                    if k >= n {
                        // Partial suffix past register end is treated as match in EqualOrdered.
                        break;
                    }
                    if k >= lb || elem_u(&a, i) != elem_u(&b, k) {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    int_res1 |= 1 << j;
                }
            }
        }
        _ => unreachable!(),
    }

    let full_mask = (1u32 << n) - 1;
    let valid_b_mask = (1u32 << lb) - 1;
    let int_res2 = match pol {
        0 | 2 => int_res1,
        1 => int_res1 ^ full_mask,
        3 => int_res1 ^ valid_b_mask,
        _ => unreachable!(),
    };

    let idx = if int_res2 == 0 {
        n as u32
    } else if ctrl == 0 {
        int_res2.trailing_zeros()
    } else {
        31 - int_res2.leading_zeros()
    };

    let mut mask_xmm0 = [0u8; 16];
    if ctrl == 0 {
        let bits = (int_res2 as u16).to_le_bytes();
        mask_xmm0[0] = bits[0];
        mask_xmm0[1] = bits[1];
    } else if is_word {
        for j in 0..8 {
            if (int_res2 >> j) & 1 != 0 {
                mask_xmm0[2 * j] = 0xFF;
                mask_xmm0[2 * j + 1] = 0xFF;
            }
        }
    } else {
        for j in 0..16 {
            if (int_res2 >> j) & 1 != 0 {
                mask_xmm0[j] = 0xFF;
            }
        }
    }

    let cf = u8::from(int_res2 != 0);
    let zf = u8::from(lb < n);
    let sf = u8::from(la < n);
    let of = (int_res2 & 1) as u8;
    // Flag order in runner.js: [CF, PF, AF, ZF, SF, OF]
    let flags = [cf, 0, 0, zf, sf, of];
    (idx, mask_xmm0, flags)
}

#[derive(Clone, Copy)]
enum PcmpOp {
    Istri,
    Estri,
    Estri64,
    Istrm,
    Estrm,
}

#[test]
fn wasm64_exec_pcmpstr_bit_exact_all_modes_widths_lengths_polarities() {
    // Emit one tiny guest function per (op, imm) combination covering:
    // - All 4 aggregation modes (EqualAny=0, Ranges=1, EqualEach=2, EqualOrdered=3)
    // - Byte (0) & Word (1)
    // - Unsigned (0) & Signed (2)
    // - All 4 polarities (0x00, 0x10, 0x20, 0x30)
    // - LSB/bitmask (0x00) & MSB/unitmask (0x40)
    // - Implicit (`pcmpistri`/`pcmpistrm`) & Explicit (`pcmpestri`/`pcmpestrm`/64-bit)
    let configs: &[(PcmpOp, u8)] = &[
        // Byte EqualAny: implicit + explicit, positive/negative/masked, LSB/MSB, mask forms
        (PcmpOp::Istri, 0x00), (PcmpOp::Istri, 0x10), (PcmpOp::Istri, 0x30), (PcmpOp::Istri, 0x40),
        (PcmpOp::Estri, 0x00), (PcmpOp::Estri64, 0x30), (PcmpOp::Istrm, 0x00), (PcmpOp::Estrm, 0x40),
        // Word EqualAny
        (PcmpOp::Istri, 0x01), (PcmpOp::Istri, 0x11), (PcmpOp::Istri, 0x31),
        (PcmpOp::Estri, 0x41), (PcmpOp::Istrm, 0x41), (PcmpOp::Estrm, 0x11),
        // Byte Ranges: unsigned & signed, implicit & explicit, all polarities
        (PcmpOp::Istri, 0x04), (PcmpOp::Istri, 0x06), (PcmpOp::Istri, 0x16), (PcmpOp::Istri, 0x34),
        (PcmpOp::Estri, 0x04), (PcmpOp::Estri, 0x06), (PcmpOp::Estri64, 0x36), (PcmpOp::Estrm, 0x46),
        // Word Ranges: unsigned & signed, implicit & explicit
        (PcmpOp::Istri, 0x05), (PcmpOp::Istri, 0x07), (PcmpOp::Istri, 0x37),
        (PcmpOp::Estri, 0x05), (PcmpOp::Estri, 0x47), (PcmpOp::Estrm, 0x47),
        // EqualEach (byte & word, implicit & explicit)
        (PcmpOp::Istri, 0x08), (PcmpOp::Estri, 0x18), (PcmpOp::Istri, 0x09), (PcmpOp::Estrm, 0x49),
        // Byte EqualOrdered: implicit & explicit, all polarities, LSB/MSB, mask forms
        (PcmpOp::Istri, 0x0C), (PcmpOp::Istri, 0x1C), (PcmpOp::Istri, 0x2C), (PcmpOp::Istri, 0x3C),
        (PcmpOp::Istri, 0x4C), (PcmpOp::Estri, 0x0C), (PcmpOp::Estri64, 0x3C),
        (PcmpOp::Istrm, 0x4C), (PcmpOp::Estrm, 0x0C),
        // Word EqualOrdered: implicit & explicit
        (PcmpOp::Istri, 0x0D), (PcmpOp::Istri, 0x3D), (PcmpOp::Estri, 0x0D),
        (PcmpOp::Estri, 0x4D), (PcmpOp::Estrm, 0x4D),
    ];

    let mut prog = Program::new();
    let mut vas = Vec::with_capacity(configs.len());
    for (idx, &(op, imm)) in configs.iter().enumerate() {
        let va = CODE_BASE + (idx as u64) * 0x40;
        vas.push(va);
        prog = prog.asm(va, |a| {
            // Input: R8 points to [a: 16B, b: 16B, out_xmm0: 16B]. RAX = la, RDX = lb.
            a.movdqu(xmm1, xmmword_ptr(r8))?;
            a.movdqu(xmm2, xmmword_ptr(r8 + 16))?;
            // Pre-fill xmm0 with non-zero pattern to catch stale upper bits in mask forms.
            a.pcmpeqd(xmm0, xmm0)?;
            match op {
                PcmpOp::Istri => a.pcmpistri(xmm1, xmm2, imm as i32)?,
                PcmpOp::Estri => a.pcmpestri(xmm1, xmm2, imm as i32)?,
                PcmpOp::Estri64 => a.pcmpestri64(xmm1, xmm2, imm as i32)?,
                PcmpOp::Istrm => a.pcmpistrm(xmm1, xmm2, imm as i32)?,
                PcmpOp::Estrm => a.pcmpestrm(xmm1, xmm2, imm as i32)?,
            }
            a.movdqu(xmmword_ptr(r8 + 32), xmm0)?;
            a.ret()
        });
    }

    let discovered = prog.discover();
    let funcs: Vec<&cfg::Function> = vas.iter().map(|va| &discovered[va]).collect();
    let Some(built) = build_wasm("pcmpstr", funcs) else {
        eprintln!("skipping wasm64_exec_pcmpstr: wasm64 toolchain/node unavailable");
        return;
    };

    // Representative (a, b) test vectors covering nulls, full 16B/8W strings, signed extremes,
    // inverted ranges, partial suffix matches at lane 14/15 (byte) and 6/7 (word), and empties.
    let pairs: &[([u8; 16], [u8; 16])] = &[
        // 0: ASCII substring & set match with trailing NULs
        (*b"abc\0xxxxxxxxxxxx", *b"zzab_abc_end\0zzz"),
        // 1: Full 16-byte non-zero needle & haystack with suffix partial match at end
        (*b"0123456789ABCDEF", *b"xxxxxxxxxxxx0123"),
        // 2: Empty A (leading NUL), non-empty B
        (*b"\0abcdefghijklmno", *b"hello world!\0xxx"),
        // 3: Non-empty A, empty B
        (*b"abc\0xxxxxxxxxxxx", *b"\0zzzzzzzzzzzzzzz"),
        // 4: Both empty
        ([0u8; 16], [0u8; 16]),
        // 5: Byte ranges: ['a','z'], ['0','9'], [0x80, 0x7F] (signed full / unsigned empty!)
        (
            [
                b'a', b'z', b'0', b'9', 0x80, 0x7F, 0xFE, 0x02, b'A', b'F', 0x70, 0x80, 0x01, 0x01,
                0xFF, 0xFF,
            ],
            [
                b'm', b'5', 0x80, 0x7F, 0xFF, 0x00, 0x01, b'Z', b'C', 0x75, 0x85, b'a', b'z', 0x02,
                0xFE, 0x40,
            ],
        ),
        // 6: Word ranges & signed/unsigned boundaries + odd word count with NUL at word 5
        (
            [
                0x00, 0x80, 0xFF, 0x7F, // [-32768, 32767] signed / [0x8000, 0x7FFF] empty unsigned
                0xF0, 0xFF, 0x10, 0x00, // [-16, +16] signed / [0xFFF0, 0x0010] empty unsigned
                0x05, 0x00, 0x00, 0x00, // odd trailing element + NUL word
                0x11, 0x22, 0x33, 0x44,
            ],
            [
                0x00, 0x80, 0xFF, 0x7F, 0xF8, 0xFF, 0x08, 0x00, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xFF,
                0x01, 0x00,
            ],
        ),
        // 7: Word EqualOrdered full 8 words with partial suffix match at words 6..8
        (
            [
                0x34, 0x12, 0x78, 0x56, 0xBC, 0x9A, 0xF0, 0xDE, 0x11, 0x11, 0x22, 0x22, 0x33, 0x33,
                0x44, 0x44,
            ],
            [
                0x01, 0x00, 0x34, 0x12, 0x78, 0x56, 0x02, 0x00, 0x03, 0x00, 0x04, 0x00, 0x34, 0x12,
                0x78, 0x56,
            ],
        ),
    ];

    // Edge explicit lengths: 0, 1, 3 (odd for Ranges), 7, 8, 9 (>8 for words), 15, 16, 17 (>16),
    // negative values (-1, -5, -16, -20), i32::MIN, i64::MIN.
    let explicit_lens: &[(i64, i64)] = &[
        (0, 0), (0, 16), (16, 0), (1, 1), (3, 15),
        (7, 8), (8, 9), (15, 16), (16, 16), (17, 100),
        (-1, -15), (-5, -16), (-16, -17), (i32::MIN as i64, -7), (i64::MIN, 16),
    ];

    let mut cases = Vec::new();
    let mut expected = Vec::new();

    for (ci, &(op, imm)) in configs.iter().enumerate() {
        let va = vas[ci];
        let explicit = matches!(op, PcmpOp::Estri | PcmpOp::Estri64 | PcmpOp::Estrm);
        let index_form = matches!(op, PcmpOp::Istri | PcmpOp::Estri | PcmpOp::Estri64);
        let wide_len = matches!(op, PcmpOp::Estri64);

        for (pi, &(a, b)) in pairs.iter().enumerate() {
            let lens_to_run: &[(i64, i64)] = if explicit {
                // Run full explicit-length edge matrix on pairs 0, 1, 5, 6, 7 and core subset on rest.
                if matches!(pi, 0 | 1 | 5 | 6 | 7) {
                    explicit_lens
                } else {
                    &[(0, 0), (1, 16), (3, 15), (-16, 17)]
                }
            } else {
                &[(0, 0)]
            };

            for &(la_raw, lb_raw) in lens_to_run {
                // For 32-bit explicit forms (`pcmpestri`/`pcmpestrm`), CPU reads EAX/EDX (sign-
                // extended 32-bit); skip `i64::MIN` on non-64-bit forms where low 32 bits are 0.
                let (eff_la, eff_lb) = if explicit && !wide_len {
                    ((la_raw as i32) as i64, (lb_raw as i32) as i64)
                } else {
                    (la_raw, lb_raw)
                };
                let mut buf = Vec::with_capacity(48);
                buf.extend_from_slice(&a);
                buf.extend_from_slice(&b);
                buf.extend_from_slice(&[0xAA; 16]);

                // Pre-set PF=1 and AF=1 to verify pcmpstr always clears AF and PF!
                let c = Case::new(va)
                    .reg(RAX, la_raw as u64)
                    .reg(RDX, lb_raw as u64)
                    .reg(R8, DATA_ADDR)
                    .flags([1, 1, 1, 1, 1, 1])
                    .mem(DATA_ADDR, buf)
                    .read(DATA_ADDR + 32, 16)
                    .out(vec![RCX]);
                cases.push(c);

                let (exp_idx, exp_mask, exp_flags) =
                    pcmpstr_ref(imm, a, b, eff_la, eff_lb, explicit);
                expected.push((ci, imm, pi, eff_la, eff_lb, index_form, exp_idx, exp_mask, exp_flags));
            }
        }
    }

    let outcomes = run_wasm(&built, &cases);
    for (out, &(ci, imm, pi, la, lb, index_form, exp_idx, exp_mask, exp_flags)) in
        outcomes.iter().zip(&expected)
    {
        assert!(out.error.is_empty(), "runner error: {}", out.error);
        if index_form {
            assert_eq!(
                out.regs[0] as u32, exp_idx,
                "pcmpstr index mismatch cfg={ci} imm={imm:#04x} pair={pi} la={la} lb={lb}"
            );
        } else {
            assert_eq!(
                out.mem[0].as_slice(),
                &exp_mask,
                "pcmpstr mask mismatch cfg={ci} imm={imm:#04x} pair={pi} la={la} lb={lb}"
            );
        }
        assert_eq!(
            out.flags, exp_flags,
            "pcmpstr flags [CF,PF,AF,ZF,SF,OF] mismatch cfg={ci} imm={imm:#04x} pair={pi} la={la} lb={lb}"
        );
    }
}

// ================================================================================================
// 4. Bit-exact `vpsllvq`/`vpsrlvq` Wasm64 execution tests (counts 0..=128 + u64::MAX)
// ================================================================================================

fn ref_shl64(v: u64, c: u64) -> u64 {
    if c >= 64 { 0 } else { v << c }
}

fn ref_shr64(v: u64, c: u64) -> u64 {
    if c >= 64 { 0 } else { v >> c }
}

#[test]
fn wasm64_exec_vpsllvq_vpsrlvq_bit_exact_all_shift_counts() {
    let f_xmm = CODE_BASE;
    let f_ymm = CODE_BASE + 0x100;
    let f_alias = CODE_BASE + 0x200;

    let prog = Program::new()
        .asm(f_xmm, |a| {
            // [r8+0..16]=v, [r8+16..32]=c -> [r8+32..48]=shl, [r8+48..64]=shr
            a.vmovdqu(xmm1, xmmword_ptr(r8))?;
            a.vmovdqu(xmm2, xmmword_ptr(r8 + 16))?;
            a.vpsllvq(xmm0, xmm1, xmm2)?;
            a.vmovdqu(xmmword_ptr(r8 + 32), xmm0)?;
            a.vpsrlvq(xmm0, xmm1, xmm2)?;
            a.vmovdqu(xmmword_ptr(r8 + 48), xmm0)?;
            a.ret()
        })
        .asm(f_ymm, |a| {
            // [r8+0..32]=v, [r8+32..64]=c -> [r8+64..96]=shl, [r8+96..128]=shr
            a.vmovdqu(ymm1, ymmword_ptr(r8))?;
            a.vmovdqu(ymm2, ymmword_ptr(r8 + 32))?;
            a.vpsllvq(ymm0, ymm1, ymm2)?;
            a.vmovdqu(ymmword_ptr(r8 + 64), ymm0)?;
            a.vpsrlvq(ymm0, ymm1, ymm2)?;
            a.vmovdqu(ymmword_ptr(r8 + 96), ymm0)?;
            a.ret()
        })
        .asm(f_alias, |a| {
            // Aliased: dst == src1 == src2
            a.vmovdqu(xmm0, xmmword_ptr(r8))?;
            a.vpsllvq(xmm0, xmm0, xmm0)?;
            a.vmovdqu(xmmword_ptr(r8 + 16), xmm0)?;
            a.vmovdqu(xmm0, xmmword_ptr(r8))?;
            a.vpsrlvq(xmm0, xmm0, xmm0)?;
            a.vmovdqu(xmmword_ptr(r8 + 32), xmm0)?;
            a.ret()
        });

    let discovered = prog.discover();
    let Some(built) = build_wasm(
        "varshift64",
        [&discovered[&f_xmm], &discovered[&f_ymm], &discovered[&f_alias]],
    ) else {
        eprintln!("skipping wasm64_exec_vpsllvq_vpsrlvq: wasm64 toolchain/node unavailable");
        return;
    };

    let mut counts: Vec<u64> = (0..=128u64).collect();
    counts.extend_from_slice(&[
        255, 256, 0xFFFF_FFFF, 1u64 << 32, (1u64 << 32) | 1, (1u64 << 32) | 63,
        0xFFFF_FFFF_0000_0000, 1u64 << 63, (1u64 << 63) | 7, u64::MAX - 1, u64::MAX,
    ]);

    let vals: [u64; 8] = [
        0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210, u64::MAX, 0x8000_0000_0000_0000,
        0x7FFF_FFFF_FFFF_FFFF, 1, 0, 0xA5A5_5A5A_C3C3_3C3C,
    ];

    let mut cases = Vec::new();
    let mut xmm_exp: Vec<([u64; 2], [u64; 2], [u64; 2], [u64; 2])> = Vec::new();

    // 1. Exhaustive 128-bit pairs across every shift count in `counts`
    for i in (0..counts.len()).step_by(2) {
        let c0 = counts[i];
        let c1 = counts[(i + 1) % counts.len()];
        let v0 = vals[i % vals.len()];
        let v1 = vals[(i + 3) % vals.len()];
        let mut buf = Vec::with_capacity(32);
        buf.extend_from_slice(&v0.to_le_bytes());
        buf.extend_from_slice(&v1.to_le_bytes());
        buf.extend_from_slice(&c0.to_le_bytes());
        buf.extend_from_slice(&c1.to_le_bytes());
        cases.push(
            Case::new(f_xmm)
                .reg(R8, DATA_ADDR)
                .mem(DATA_ADDR, buf)
                .read(DATA_ADDR + 32, 16)
                .read(DATA_ADDR + 48, 16),
        );
        xmm_exp.push((
            [v0, v1],
            [c0, c1],
            [ref_shl64(v0, c0), ref_shl64(v1, c1)],
            [ref_shr64(v0, c0), ref_shr64(v1, c1)],
        ));
    }

    let xmm_count = cases.len();

    // 2. 256-bit `ymm` boundary tests (mixing valid <64 and overshift >=64 across all 4 lanes)
    let ymm_tests: &[([u64; 4], [u64; 4])] = &[
        (
            [vals[0], vals[1], vals[2], vals[3]],
            [0, 1, 63, 64],
        ),
        (
            [vals[4], vals[5], vals[6], vals[7]],
            [65, 1u64 << 32, (1u64 << 32) | 5, u64::MAX],
        ),
        (
            [vals[2], vals[3], vals[0], vals[7]],
            [63, 64, 1u64 << 63, 31],
        ),
    ];
    for &(v, c) in ymm_tests {
        let mut buf = Vec::with_capacity(64);
        for x in v {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        for x in c {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        cases.push(
            Case::new(f_ymm)
                .reg(R8, DATA_ADDR)
                .mem(DATA_ADDR, buf)
                .read(DATA_ADDR + 64, 32)
                .read(DATA_ADDR + 96, 32),
        );
    }

    // 3. Aliased `vpsllvq/vpsrlvq xmm0, xmm0, xmm0`
    let alias_inputs: &[[u64; 2]] = &[
        [0, 63],
        [1, 64],
        [5, u64::MAX],
    ];
    for &v in alias_inputs {
        let mut buf = Vec::with_capacity(16);
        buf.extend_from_slice(&v[0].to_le_bytes());
        buf.extend_from_slice(&v[1].to_le_bytes());
        cases.push(
            Case::new(f_alias)
                .reg(R8, DATA_ADDR)
                .mem(DATA_ADDR, buf)
                .read(DATA_ADDR + 16, 16)
                .read(DATA_ADDR + 32, 16),
        );
    }

    let outcomes = run_wasm(&built, &cases);
    let to_u64x2 = |b: &[u8]| -> [u64; 2] {
        [
            u64::from_le_bytes(b[0..8].try_into().unwrap()),
            u64::from_le_bytes(b[8..16].try_into().unwrap()),
        ]
    };
    let to_u64x4 = |b: &[u8]| -> [u64; 4] {
        [
            u64::from_le_bytes(b[0..8].try_into().unwrap()),
            u64::from_le_bytes(b[8..16].try_into().unwrap()),
            u64::from_le_bytes(b[16..24].try_into().unwrap()),
            u64::from_le_bytes(b[24..32].try_into().unwrap()),
        ]
    };

    for (out, &(v, c, exp_shl, exp_shr)) in outcomes[..xmm_count].iter().zip(&xmm_exp) {
        assert!(out.error.is_empty(), "runner error: {}", out.error);
        assert_eq!(to_u64x2(&out.mem[0]), exp_shl, "vpsllvq xmm v={v:#x?} c={c:#x?}");
        assert_eq!(to_u64x2(&out.mem[1]), exp_shr, "vpsrlvq xmm v={v:#x?} c={c:#x?}");
    }

    let ymm_start = xmm_count;
    let ymm_end = ymm_start + ymm_tests.len();
    for (out, &(v, c)) in outcomes[ymm_start..ymm_end].iter().zip(ymm_tests) {
        assert!(out.error.is_empty(), "runner error: {}", out.error);
        let exp_shl = [
            ref_shl64(v[0], c[0]),
            ref_shl64(v[1], c[1]),
            ref_shl64(v[2], c[2]),
            ref_shl64(v[3], c[3]),
        ];
        let exp_shr = [
            ref_shr64(v[0], c[0]),
            ref_shr64(v[1], c[1]),
            ref_shr64(v[2], c[2]),
            ref_shr64(v[3], c[3]),
        ];
        assert_eq!(to_u64x4(&out.mem[0]), exp_shl, "vpsllvq ymm v={v:#x?} c={c:#x?}");
        assert_eq!(to_u64x4(&out.mem[1]), exp_shr, "vpsrlvq ymm v={v:#x?} c={c:#x?}");
    }

    for (out, &v) in outcomes[ymm_end..].iter().zip(alias_inputs) {
        assert!(out.error.is_empty(), "runner error: {}", out.error);
        assert_eq!(
            to_u64x2(&out.mem[0]),
            [ref_shl64(v[0], v[0]), ref_shl64(v[1], v[1])],
            "aliased vpsllvq v={v:#x?}"
        );
        assert_eq!(
            to_u64x2(&out.mem[1]),
            [ref_shr64(v[0], v[0]), ref_shr64(v[1], v[1])],
            "aliased vpsrlvq v={v:#x?}"
        );
    }
}

// ================================================================================================
// 5. Bit-exact `phminposuw`/`vphminposuw` Wasm64 execution tests
// ================================================================================================

fn ref_phminposuw(lanes: [u16; 8]) -> [u16; 8] {
    let mut min_val = lanes[0];
    let mut min_idx = 0u16;
    for (i, &v) in lanes.iter().enumerate().skip(1) {
        if v < min_val {
            min_val = v;
            min_idx = i as u16;
        }
    }
    [min_val, min_idx, 0, 0, 0, 0, 0, 0]
}

#[test]
fn wasm64_exec_phminposuw_bit_exact_ties_and_extremes() {
    let f_sse = CODE_BASE;
    let f_vex = CODE_BASE + 0x100;
    let f_alias = CODE_BASE + 0x200;

    let prog = Program::new()
        .asm(f_sse, |a| {
            a.pcmpeqd(xmm0, xmm0)?; // seed dst with all-1s to verify upper lanes zeroed
            a.movdqu(xmm1, xmmword_ptr(r8))?;
            a.phminposuw(xmm0, xmm1)?;
            a.movdqu(xmmword_ptr(r8 + 16), xmm0)?;
            a.ret()
        })
        .asm(f_vex, |a| {
            a.pcmpeqd(xmm0, xmm0)?;
            a.vmovdqu(xmm1, xmmword_ptr(r8))?;
            a.vphminposuw(xmm0, xmm1)?;
            a.vmovdqu(xmmword_ptr(r8 + 16), xmm0)?;
            a.ret()
        })
        .asm(f_alias, |a| {
            a.movdqu(xmm0, xmmword_ptr(r8))?;
            a.phminposuw(xmm0, xmm0)?;
            a.movdqu(xmmword_ptr(r8 + 16), xmm0)?;
            a.ret()
        });

    let discovered = prog.discover();
    let Some(built) = build_wasm(
        "phminposuw",
        [&discovered[&f_sse], &discovered[&f_vex], &discovered[&f_alias]],
    ) else {
        eprintln!("skipping wasm64_exec_phminposuw: wasm64 toolchain/node unavailable");
        return;
    };

    let mut vectors: Vec<[u16; 8]> = vec![
        [0x0000; 8],
        [0xFFFF; 8],
        [0x8000; 8],
        [0x7FFF; 8],
        // Unsigned comparison boundaries (0x7FFF < 0x8000 < 0xFFFF)
        [0xFFFF, 0xFFFE, 0x8001, 0x8000, 0x8002, 0x9000, 0xAAAA, 0xFFFF],
        [0x8000, 0xFFFF, 0x7FFF, 0x8001, 0x7FFE, 0x0000, 0x7FFF, 0x8000],
        // Tie-breaking across multiple lanes -> must pick lowest index
        [100, 50, 7, 200, 300, 7, 400, 7],
        [0xFFFF, 0xFFFF, 0xFFFF, 0x4242, 0xFFFF, 0xFFFF, 0x4242, 0x4242],
        [0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0000, 0x0000],
        [0x1234, 0x5678, 0x9ABC, 0xDEF0, 0x0001, 0x0001, 0xFFFF, 0x0001],
    ];
    // Unique minimum placed in every single lane 0..8
    for pos in 0..8 {
        let mut v = [0x9999u16; 8];
        v[pos] = 0x1234 + pos as u16;
        vectors.push(v);
        let mut v_zero = [0xFFFFu16; 8];
        v_zero[pos] = 0x0000;
        vectors.push(v_zero);
    }

    let mut cases = Vec::new();
    let mut expected = Vec::new();
    for &(label, va) in [("sse", f_sse), ("vex", f_vex), ("alias", f_alias)].iter() {
        for &vec in &vectors {
            let mut bytes = Vec::with_capacity(16);
            for w in vec {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            cases.push(
                Case::new(va)
                    .reg(R8, DATA_ADDR)
                    .mem(DATA_ADDR, bytes)
                    .read(DATA_ADDR + 16, 16),
            );
            expected.push((label, vec, ref_phminposuw(vec)));
        }
    }

    let outcomes = run_wasm(&built, &cases);
    for (out, &(label, input, exp)) in outcomes.iter().zip(&expected) {
        assert!(out.error.is_empty(), "runner error: {}", out.error);
        let got: [u16; 8] = std::array::from_fn(|i| {
            u16::from_le_bytes(out.mem[0][2 * i..2 * i + 2].try_into().unwrap())
        });
        assert_eq!(got, exp, "phminposuw ({label}) mismatch for {input:#06x?}");
    }
}
