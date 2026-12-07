//! End-to-end IR, Wasm64 `opt -O2 | llc` assembly, Native retargeting, and Wasm64 Node execution
//! tests for SIMD128 crypto helpers and zero-alloc FMA dispatch:
//! 1. Zero-allocation `fma()` dispatch across all 60 FMA3 mnemonics (`Vfmadd*`, `Vfmsub*`,
//!    `Vfnmadd*`, `Vfnmsub*`, `Vfmaddsub*`, `Vfmsubadd*`) in 128-bit and 256-bit forms.
//! 2. Straight-line Karatsuba `<2 x i64>` (`i64x2.mul`) `@__playgta6_clmul` with zero loops,
//!    zero branches, zero memory accesses, and bit-exact 64x64 -> 128 carry-less multiplication.
//! 3. Parallel 16-byte bit-sliced GF(2^4)^2 `@__playgta6_aes_sub_bytes` and
//!    `@__playgta6_aes_inv_sub_bytes` (`readnone`, zero memory loads, zero extract/insert, zero
//!    `.rodata` S-box tables), exhaustively verified across all 256 byte values `0x00..=0xFF`.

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
use playgta6_recomp::lift::target::LiftTarget;
use playgta6_recomp::lift::{
    GUEST_BASE_SYMBOL, GuestBase, MemoryModel, STATE_FLAGS_OFFSET, STATE_GPR_OFFSET,
    STATE_MXCSR_OFFSET, STATE_RESUME_RIP_OFFSET, STATE_SIZE, STATE_UNWIND_PENDING_OFFSET,
    STATE_XMM_OFFSET, function_symbol, lift_function, lift_module, lift_module_with,
};

const RCX: usize = 1;
const RDX: usize = 2;
const RSP: usize = 4;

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

fn clmul_ref(a: u64, b: u64) -> (u64, u64) {
    let mut lo = 0u64;
    let mut hi = 0u64;
    for i in 0..64u32 {
        if (b >> i) & 1 != 0 {
            lo ^= a << i;
            if i > 0 {
                hi ^= a >> (64 - i);
            }
        }
    }
    (lo, hi)
}

fn aes_sbox_ref() -> ([u8; 256], [u8; 256]) {
    let gf_mul = |mut a: u8, mut b: u8| {
        let mut p = 0u8;
        while b != 0 {
            if b & 1 != 0 {
                p ^= a;
            }
            let hi = a & 0x80;
            a <<= 1;
            if hi != 0 {
                a ^= 0x1B;
            }
            b >>= 1;
        }
        p
    };
    let mut sbox = [0u8; 256];
    let mut inv_sbox = [0u8; 256];
    for (x, s) in sbox.iter_mut().enumerate() {
        let x = x as u8;
        let inv = if x == 0 {
            0
        } else {
            (1..=255u8).find(|&y| gf_mul(x, y) == 1).unwrap_or(0)
        };
        *s = inv
            ^ inv.rotate_left(1)
            ^ inv.rotate_left(2)
            ^ inv.rotate_left(3)
            ^ inv.rotate_left(4)
            ^ 0x63;
        inv_sbox[*s as usize] = x;
    }
    (sbox, inv_sbox)
}

fn shift_rows_ref(block: &[u8; 16], inverse: bool) -> [u8; 16] {
    let mut out = [0u8; 16];
    for i in 0..16 {
        let (col, row) = (i / 4, i % 4);
        let src_col = if inverse {
            (col + 4 - row) % 4
        } else {
            (col + row) % 4
        };
        out[i] = block[4 * src_col + row];
    }
    out
}

// ================================================================================================
// 1. IR-shape, zero-alloc FMA dispatch, and Native retargeting tests
// ================================================================================================

#[test]
fn fma_zero_alloc_dispatch_covers_all_60_fma3_mnemonics_ir() {
    macro_rules! check_packed {
        ($($name:ident => $is_f64:expr),* $(,)?) => {
            $(
                for wide in [false, true] {
                    let f = asm_fn(0x1000, |a| {
                        if wide {
                            a.$name(ymm0, ymm1, ymm2)?;
                        } else {
                            a.$name(xmm0, xmm1, xmm2)?;
                        }
                        a.ret()
                    });
                    let lifted = lift_function(&f).expect("lifts");
                    assert!(
                        lifted.unsupported.is_empty(),
                        "{} (wide={wide}) unsupported: {:?}",
                        stringify!($name),
                        lifted.unsupported
                    );
                    if $is_f64 {
                        assert!(
                            lifted.ir.contains("call <2 x double> @__playgta6_fma_v2f64("),
                            "{} must call @__playgta6_fma_v2f64:\n{}",
                            stringify!($name),
                            lifted.ir
                        );
                    } else {
                        assert!(
                            !lifted.ir.contains("@__playgta6_fma_f64")
                                && lifted.ir.contains("fpext <2 x float>"),
                            "{} must lower via fma32 double-widening:\n{}",
                            stringify!($name),
                            lifted.ir
                        );
                    }
                }
            )*
        };
    }

    macro_rules! check_scalar {
        ($($name:ident => $is_f64:expr),* $(,)?) => {
            $(
                let f = asm_fn(0x1000, |a| {
                    a.$name(xmm0, xmm1, xmm2)?;
                    a.ret()
                });
                let lifted = lift_function(&f).expect("lifts");
                assert!(
                    lifted.unsupported.is_empty(),
                    "{} unsupported: {:?}",
                    stringify!($name),
                    lifted.unsupported
                );
                if $is_f64 {
                    assert!(
                        lifted.ir.contains("call double @__playgta6_fma_f64("),
                        "{} must call @__playgta6_fma_f64:\n{}",
                        stringify!($name),
                        lifted.ir
                    );
                } else {
                    assert!(
                        !lifted.ir.contains("@__playgta6_fma_f64")
                            && lifted.ir.contains("fpext float"),
                        "{} must lower via scalar fma32 double-widening:\n{}",
                        stringify!($name),
                        lifted.ir
                    );
                }
            )*
        };
    }

    check_packed!(
        vfmadd132ps => false, vfmadd213ps => false, vfmadd231ps => false,
        vfmsub132ps => false, vfmsub213ps => false, vfmsub231ps => false,
        vfnmadd132ps => false, vfnmadd213ps => false, vfnmadd231ps => false,
        vfnmsub132ps => false, vfnmsub213ps => false, vfnmsub231ps => false,
        vfmaddsub132ps => false, vfmaddsub213ps => false, vfmaddsub231ps => false,
        vfmsubadd132ps => false, vfmsubadd213ps => false, vfmsubadd231ps => false,
        vfmadd132pd => true, vfmadd213pd => true, vfmadd231pd => true,
        vfmsub132pd => true, vfmsub213pd => true, vfmsub231pd => true,
        vfnmadd132pd => true, vfnmadd213pd => true, vfnmadd231pd => true,
        vfnmsub132pd => true, vfnmsub213pd => true, vfnmsub231pd => true,
        vfmaddsub132pd => true, vfmaddsub213pd => true, vfmaddsub231pd => true,
        vfmsubadd132pd => true, vfmsubadd213pd => true, vfmsubadd231pd => true,
    );
    check_scalar!(
        vfmadd132ss => false, vfmadd213ss => false, vfmadd231ss => false,
        vfmsub132ss => false, vfmsub213ss => false, vfmsub231ss => false,
        vfnmadd132ss => false, vfnmadd213ss => false, vfnmadd231ss => false,
        vfnmsub132ss => false, vfnmsub213ss => false, vfnmsub231ss => false,
        vfmadd132sd => true, vfmadd213sd => true, vfmadd231sd => true,
        vfmsub132sd => true, vfmsub213sd => true, vfmsub231sd => true,
        vfnmadd132sd => true, vfnmadd213sd => true, vfnmadd231sd => true,
        vfnmsub132sd => true, vfnmsub213sd => true, vfnmsub231sd => true,
    );
}

#[test]
fn clmul_and_aes_sub_bytes_straight_line_simd128_ir_and_native_retarget() {
    let f = asm_fn(0x1000, |a| {
        a.pclmulqdq(xmm0, xmm1, 0x00)?;
        a.vpclmulqdq(ymm2, ymm3, ymm4, 0x11)?;
        a.aesenclast(xmm5, xmm6)?;
        a.aesdeclast(xmm7, xmm8)?;
        a.aesenc(xmm9, xmm10)?;
        a.aesdec(xmm11, xmm12)?;
        a.aeskeygenassist(xmm13, xmm14, 0x1B)?;
        a.ret()
    });
    let module = lift_module([&f]).expect("lifts");
    assert!(module.functions[0].unsupported.is_empty());

    // 1. `@__playgta6_clmul`: straight-line SIMD128 `<2 x i64>` Karatsuba, zero loops/memory.
    let clmul = helper_def(&module.ir, "__playgta6_clmul");
    assert!(
        clmul.contains(" noinline ") && clmul.contains(" readnone "),
        "clmul must remain noinline readnone:\n{clmul}"
    );
    assert!(
        !clmul.contains("phi ")
            && !clmul.contains("br ")
            && !clmul.contains("loop:")
            && !clmul.contains("load ")
            && !clmul.contains("alloca "),
        "clmul must be straight-line with zero loops or memory accesses:\n{clmul}"
    );
    assert!(
        clmul.matches("mul <2 x i64>").count() >= 16,
        "clmul must use <2 x i64> SIMD128 multiplications:\n{clmul}"
    );

    // 2. `@__playgta6_aes_sub_bytes` & `@__playgta6_aes_inv_sub_bytes`: parallel 16-byte SIMD128
    //    GF(2^4)^2 tower-field evaluation, `readnone`, zero memory loads, zero extract/insert.
    assert!(
        !module.ir.contains("@__playgta6_aes_sbox")
            && !module.ir.contains("@__playgta6_aes_inv_sbox"),
        "AES S-box lookup tables should no longer be emitted:\n{}",
        module.ir
    );
    for helper in ["__playgta6_aes_sub_bytes", "__playgta6_aes_inv_sub_bytes"] {
        let def = helper_def(&module.ir, helper);
        assert!(
            def.contains(" noinline ") && def.contains(" readnone "),
            "{helper} must be noinline readnone:\n{def}"
        );
        assert!(
            !def.contains(" readonly ")
                && !def.contains("load ")
                && !def.contains("getelementptr ")
                && !def.contains("extractelement ")
                && !def.contains("insertelement ")
                && !def.contains("phi ")
                && !def.contains("br "),
            "{helper} must have zero memory loads, extract/insert, or loops:\n{def}"
        );
        assert!(
            def.contains("xor <16 x i8>") && def.contains("and <16 x i8>"),
            "{helper} must evaluate all 16 bytes in parallel in <16 x i8>:\n{def}"
        );
    }

    // 3. Native retargeting must keep zero `@llvm.wasm.` intrinsics.
    let native_ir = LiftTarget::native_host().retarget(module.ir);
    assert!(
        !native_ir.contains("llvm.wasm."),
        "wasm-only intrinsic leaked into native IR:\n{native_ir}"
    );
}

// ================================================================================================
// 2. Wasm64 `opt -O2 | llc` assembly assertions & Node execution harness
// ================================================================================================

fn compile_to_wasm64_asm(ir: &str) -> Option<String> {
    let tool = find_llvm_tool()?;
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = env::temp_dir().join(format!(
        "pg6_crypto_wasm_asm_{}_{}",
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
fn wasm64_crypto_opt_llc_assembly_assertions() {
    let f = asm_fn(CODE_BASE, |a| {
        a.pclmulqdq(xmm0, xmm1, 0x00)?;
        a.aesenclast(xmm2, xmm3)?;
        a.aesdeclast(xmm4, xmm5)?;
        a.ret()
    });
    let lifted = lift_module([&f]).expect("lifts");
    let Some(asm) = compile_to_wasm64_asm(&lifted.ir) else {
        eprintln!("skipping wasm64_crypto_opt_llc_assembly_assertions: no wasm64 LLVM tool found");
        return;
    };

    let s_clmul = asm_fn_section(&asm, "__playgta6_clmul");
    assert!(
        s_clmul.contains("i64x2.mul") && !s_clmul.contains("\tloop\t") && !s_clmul.contains(".load"),
        "__playgta6_clmul must lower to straight-line i64x2.mul with zero loops or loads:\n{s_clmul}"
    );

    for sym in ["__playgta6_aes_sub_bytes", "__playgta6_aes_inv_sub_bytes"] {
        let s = asm_fn_section(&asm, sym);
        assert!(
            s.contains("v128.xor")
                && s.contains("v128.and")
                && !s.contains("load8_u")
                && !s.contains("extract_lane")
                && !s.contains("replace_lane")
                && !s.contains("\tloop\t"),
            "{sym} must lower to parallel SIMD128 v128.xor/and with zero loads or lane extract/replace:\n{s}"
        );
    }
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
            mem: Vec::new(),
            read: Vec::new(),
        }
    }

    fn reg(mut self, idx: usize, val: u64) -> Self {
        self.regs[idx] = val;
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
}

struct Outcome {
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
    let dir = env::temp_dir().join(format!("pg6_crypto_exec_{name}_{}_{}", std::process::id(), stamp));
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
        json.push_str("],\"flags\":[0,0,0,0,0,0],\"mem\":[");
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
        json.push_str("],\"out\":[0]}");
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
            mem,
            error: parts[5].to_string(),
        });
    }
    assert_eq!(results.len(), cases.len(), "case count mismatch");
    results
}

// ================================================================================================
// 3. Exhaustive Wasm64 execution tests: CLMUL, all 256 AES S-box/InvS-box bytes, FMA3 variants
// ================================================================================================

#[test]
fn wasm64_exec_clmul_edges_and_random() {
    const F_CLMUL_00: u64 = CODE_BASE;
    const F_CLMUL_11: u64 = CODE_BASE + 0x100;
    let prog = Program::new()
        .asm(F_CLMUL_00, |a| {
            // [rcx] = a (16B), [rcx+16] = b (16B) -> [rdx] = pclmulqdq(a, b, 0x00)
            a.movdqu(xmm0, xmmword_ptr(rcx))?;
            a.movdqu(xmm1, xmmword_ptr(rcx + 16))?;
            a.pclmulqdq(xmm0, xmm1, 0x00)?;
            a.movdqu(xmmword_ptr(rdx), xmm0)?;
            a.ret()
        })
        .asm(F_CLMUL_11, |a| {
            a.movdqu(xmm0, xmmword_ptr(rcx))?;
            a.movdqu(xmm1, xmmword_ptr(rcx + 16))?;
            a.pclmulqdq(xmm0, xmm1, 0x11)?;
            a.movdqu(xmmword_ptr(rdx), xmm0)?;
            a.ret()
        });
    let funcs = prog.discover();
    let Some(built) = build_wasm("clmul", funcs.values()) else {
        eprintln!("skipping wasm64_exec_clmul_edges_and_random: missing wasm64 toolchain or node");
        return;
    };

    let edges: [u64; 13] = [
        0,
        1,
        2,
        3,
        0xFFFF_FFFF,
        0xFFFF_FFFF_0000_0000,
        1u64 << 63,
        u64::MAX,
        0x1111_1111_1111_1111,
        0x5555_5555_5555_5555,
        0xAAAA_AAAA_AAAA_AAAA,
        0x8888_8888_8888_8888,
        0x0123_4567_89AB_CDEF,
    ];
    let mut pairs: Vec<(u64, u64)> = Vec::new();
    for &a in &edges {
        for &b in &edges {
            pairs.push((a, b));
        }
    }
    let mut rng = 0xD1B5_4A32_D192_ED03u64;
    let mut next_u64 = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng ^ (rng >> 17)
    };
    for _ in 0..128 {
        pairs.push((next_u64(), next_u64()));
    }

    let in_addr = DATA_ADDR;
    let out_addr = DATA_ADDR + 0x100;
    let mut cases = Vec::with_capacity(pairs.len() + 4);
    for &(a, b) in &pairs {
        let mut buf = Vec::with_capacity(32);
        buf.extend_from_slice(&a.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&b.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        cases.push(
            Case::new(F_CLMUL_00)
                .reg(RCX, in_addr)
                .reg(RDX, out_addr)
                .mem(in_addr, buf)
                .read(out_addr, 16),
        );
    }
    // Also test high-lane imm8 = 0x11.
    let hi_pairs = [
        (u64::MAX, u64::MAX),
        (1u64 << 63, 1u64 << 63),
        (0xFEDC_BA98_7654_3210, 0x0123_4567_89AB_CDEF),
        (0x8888_8888_8888_8888, 0x1111_1111_1111_1111),
    ];
    for &(a, b) in &hi_pairs {
        let mut buf = Vec::with_capacity(32);
        buf.extend_from_slice(&0xDEAD_BEEFu64.to_le_bytes());
        buf.extend_from_slice(&a.to_le_bytes());
        buf.extend_from_slice(&0xCAFE_BABEu64.to_le_bytes());
        buf.extend_from_slice(&b.to_le_bytes());
        cases.push(
            Case::new(F_CLMUL_11)
                .reg(RCX, in_addr)
                .reg(RDX, out_addr)
                .mem(in_addr, buf)
                .read(out_addr, 16),
        );
    }

    let results = run_wasm(&built, &cases);
    for (idx, (&(a, b), res)) in pairs.iter().chain(hi_pairs.iter()).zip(&results).enumerate() {
        assert!(res.error.is_empty(), "case {idx} trapped: {}", res.error);
        let got_lo = u64::from_le_bytes(res.mem[0][0..8].try_into().unwrap());
        let got_hi = u64::from_le_bytes(res.mem[0][8..16].try_into().unwrap());
        let (want_lo, want_hi) = clmul_ref(a, b);
        assert_eq!(
            (got_lo, got_hi),
            (want_lo, want_hi),
            "clmul({a:#018x}, {b:#018x}) mismatch"
        );
    }
}

#[test]
fn wasm64_exec_aes_sub_bytes_all_256_bytes_and_roundtrip() {
    const F_FWD: u64 = CODE_BASE;
    const F_INV: u64 = CODE_BASE + 0x100;
    const F_RT: u64 = CODE_BASE + 0x200;
    let prog = Program::new()
        .asm(F_FWD, |a| {
            // `aesenclast(x, 0) = SubBytes(ShiftRows(x))`
            a.movdqu(xmm0, xmmword_ptr(rcx))?;
            a.pxor(xmm1, xmm1)?;
            a.aesenclast(xmm0, xmm1)?;
            a.movdqu(xmmword_ptr(rdx), xmm0)?;
            a.ret()
        })
        .asm(F_INV, |a| {
            // `aesdeclast(x, 0) = InvSubBytes(InvShiftRows(x))`
            a.movdqu(xmm0, xmmword_ptr(rcx))?;
            a.pxor(xmm1, xmm1)?;
            a.aesdeclast(xmm0, xmm1)?;
            a.movdqu(xmmword_ptr(rdx), xmm0)?;
            a.ret()
        })
        .asm(F_RT, |a| {
            // `aesdeclast(aesenclast(x, 0), 0) = InvSubBytes(SubBytes(x)) = x`
            a.movdqu(xmm0, xmmword_ptr(rcx))?;
            a.pxor(xmm1, xmm1)?;
            a.aesenclast(xmm0, xmm1)?;
            a.aesdeclast(xmm0, xmm1)?;
            a.movdqu(xmmword_ptr(rdx), xmm0)?;
            a.ret()
        });
    let funcs = prog.discover();
    let Some(built) = build_wasm("aes_sbox_256", funcs.values()) else {
        eprintln!(
            "skipping wasm64_exec_aes_sub_bytes_all_256_bytes_and_roundtrip: missing wasm64 toolchain or node"
        );
        return;
    };

    let (sbox, inv_sbox) = aes_sbox_ref();
    let in_addr = DATA_ADDR;
    let out_addr = DATA_ADDR + 0x100;

    let mut cases = Vec::with_capacity(48);
    let mut blocks = Vec::with_capacity(16);
    for chunk in 0..16u8 {
        let mut block = [0u8; 16];
        for lane in 0..16u8 {
            block[lane as usize] = chunk * 16 + lane;
        }
        blocks.push(block);
        for fn_va in [F_FWD, F_INV, F_RT] {
            cases.push(
                Case::new(fn_va)
                    .reg(RCX, in_addr)
                    .reg(RDX, out_addr)
                    .mem(in_addr, block.to_vec())
                    .read(out_addr, 16),
            );
        }
    }

    let results = run_wasm(&built, &cases);
    for (ci, block) in blocks.iter().enumerate() {
        let r_fwd = &results[ci * 3];
        let r_inv = &results[ci * 3 + 1];
        let r_rt = &results[ci * 3 + 2];
        assert!(r_fwd.error.is_empty(), "fwd chunk {ci}: {}", r_fwd.error);
        assert!(r_inv.error.is_empty(), "inv chunk {ci}: {}", r_inv.error);
        assert!(r_rt.error.is_empty(), "rt chunk {ci}: {}", r_rt.error);

        let shifted_fwd = shift_rows_ref(block, false);
        let want_fwd: Vec<u8> = shifted_fwd.iter().map(|&b| sbox[b as usize]).collect();
        assert_eq!(
            r_fwd.mem[0], want_fwd,
            "forward SubBytes mismatch on bytes {:#04x}..={:#04x}",
            ci * 16,
            ci * 16 + 15
        );

        let shifted_inv = shift_rows_ref(block, true);
        let want_inv: Vec<u8> = shifted_inv.iter().map(|&b| inv_sbox[b as usize]).collect();
        assert_eq!(
            r_inv.mem[0], want_inv,
            "inverse InvSubBytes mismatch on bytes {:#04x}..={:#04x}",
            ci * 16,
            ci * 16 + 15
        );

        assert_eq!(
            r_rt.mem[0],
            block.as_slice(),
            "InvSubBytes(SubBytes(x)) != x on bytes {:#04x}..={:#04x}",
            ci * 16,
            ci * 16 + 15
        );
    }
}

#[test]
fn wasm64_exec_fma_sign_and_order_verification() {
    const F_FMA: u64 = CODE_BASE;
    let prog = Program::new().asm(F_FMA, |a| {
        // Inputs at [rcx]: A (+0, 16B), B (+16, 16B), C (+32, 16B) as f32x4;
        // D (+48, 16B), E (+64, 16B), F (+80, 16B) as f64x2.
        // Outputs at [rdx]:
        //   +0:  vfmadd132ps(A, B, C)    = A*C + B
        //   +16: vfmsub213ps(A, B, C)    = B*A - C
        //   +32: vfnmadd231ps(A, B, C)   = -(B*C) + A
        //   +48: vfnmsub132ps(A, B, C)   = -(A*C) - B
        //   +64: vfmaddsub213ps(A, B, C) = even: B*A - C, odd: B*A + C
        //   +80: vfmsubadd231ps(A, B, C) = even: B*C + A, odd: B*C - A
        //   +96: vfmadd213sd(D, E, F)    = lane0: E*D + F, lane1: D[1]
        //  +112: vfnmsub231sd(D, E, F)   = lane0: -(E*F) - D, lane1: D[1]
        a.vmovups(xmm3, xmmword_ptr(rcx))?;
        a.vmovups(xmm4, xmmword_ptr(rcx + 16))?;
        a.vmovups(xmm5, xmmword_ptr(rcx + 32))?;

        a.vmovaps(xmm0, xmm3)?;
        a.vfmadd132ps(xmm0, xmm4, xmm5)?;
        a.vmovups(xmmword_ptr(rdx), xmm0)?;

        a.vmovaps(xmm0, xmm3)?;
        a.vfmsub213ps(xmm0, xmm4, xmm5)?;
        a.vmovups(xmmword_ptr(rdx + 16), xmm0)?;

        a.vmovaps(xmm0, xmm3)?;
        a.vfnmadd231ps(xmm0, xmm4, xmm5)?;
        a.vmovups(xmmword_ptr(rdx + 32), xmm0)?;

        a.vmovaps(xmm0, xmm3)?;
        a.vfnmsub132ps(xmm0, xmm4, xmm5)?;
        a.vmovups(xmmword_ptr(rdx + 48), xmm0)?;

        a.vmovaps(xmm0, xmm3)?;
        a.vfmaddsub213ps(xmm0, xmm4, xmm5)?;
        a.vmovups(xmmword_ptr(rdx + 64), xmm0)?;

        a.vmovaps(xmm0, xmm3)?;
        a.vfmsubadd231ps(xmm0, xmm4, xmm5)?;
        a.vmovups(xmmword_ptr(rdx + 80), xmm0)?;

        a.vmovupd(xmm6, xmmword_ptr(rcx + 48))?;
        a.vmovupd(xmm7, xmmword_ptr(rcx + 64))?;
        a.vmovupd(xmm8, xmmword_ptr(rcx + 80))?;

        a.vmovapd(xmm0, xmm6)?;
        a.vfmadd213sd(xmm0, xmm7, xmm8)?;
        a.vmovupd(xmmword_ptr(rdx + 96), xmm0)?;

        a.vmovapd(xmm0, xmm6)?;
        a.vfnmsub231sd(xmm0, xmm7, xmm8)?;
        a.vmovupd(xmmword_ptr(rdx + 112), xmm0)?;

        a.ret()
    });
    let funcs = prog.discover();
    let Some(built) = build_wasm("fma_dispatch", funcs.values()) else {
        eprintln!(
            "skipping wasm64_exec_fma_sign_and_order_verification: missing wasm64 toolchain or node"
        );
        return;
    };

    let a_f32: [f32; 4] = [2.0, -3.5, 4.25, 0.5];
    let b_f32: [f32; 4] = [5.0, 1.5, -2.0, 7.0];
    let c_f32: [f32; 4] = [3.0, 2.0, 6.0, -4.0];
    let d_f64: [f64; 2] = [1.5, 99.25];
    let e_f64: [f64; 2] = [-2.25, 11.0];
    let f_f64: [f64; 2] = [8.5, -3.0];

    let mut input = Vec::with_capacity(96);
    for v in a_f32.iter().chain(&b_f32).chain(&c_f32) {
        input.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    for v in d_f64.iter().chain(&e_f64).chain(&f_f64) {
        input.extend_from_slice(&v.to_bits().to_le_bytes());
    }

    let in_addr = DATA_ADDR;
    let out_addr = DATA_ADDR + 0x100;
    let results = run_wasm(
        &built,
        &[Case::new(F_FMA)
            .reg(RCX, in_addr)
            .reg(RDX, out_addr)
            .mem(in_addr, input)
            .read(out_addr, 128)],
    );
    assert!(results[0].error.is_empty(), "{}", results[0].error);
    let got = &results[0].mem[0];
    let read_f32x4 = |off: usize| -> [u32; 4] {
        std::array::from_fn(|i| u32::from_le_bytes(got[off + i * 4..off + i * 4 + 4].try_into().unwrap()))
    };
    let read_f64x2 = |off: usize| -> [u64; 2] {
        std::array::from_fn(|i| u64::from_le_bytes(got[off + i * 8..off + i * 8 + 8].try_into().unwrap()))
    };

    let want_madd132: [u32; 4] =
        std::array::from_fn(|i| a_f32[i].mul_add(c_f32[i], b_f32[i]).to_bits());
    let want_msub213: [u32; 4] =
        std::array::from_fn(|i| b_f32[i].mul_add(a_f32[i], -c_f32[i]).to_bits());
    let want_nmadd231: [u32; 4] =
        std::array::from_fn(|i| (-b_f32[i]).mul_add(c_f32[i], a_f32[i]).to_bits());
    let want_nmsub132: [u32; 4] =
        std::array::from_fn(|i| (-a_f32[i]).mul_add(c_f32[i], -b_f32[i]).to_bits());
    let want_maddsub213: [u32; 4] = std::array::from_fn(|i| {
        let z = if i % 2 == 0 { -c_f32[i] } else { c_f32[i] };
        b_f32[i].mul_add(a_f32[i], z).to_bits()
    });
    let want_msubadd231: [u32; 4] = std::array::from_fn(|i| {
        let z = if i % 2 == 0 { a_f32[i] } else { -a_f32[i] };
        b_f32[i].mul_add(c_f32[i], z).to_bits()
    });
    let want_madd213sd = [e_f64[0].mul_add(d_f64[0], f_f64[0]).to_bits(), d_f64[1].to_bits()];
    let want_nmsub231sd = [(-e_f64[0]).mul_add(f_f64[0], -d_f64[0]).to_bits(), d_f64[1].to_bits()];

    assert_eq!(read_f32x4(0), want_madd132, "vfmadd132ps");
    assert_eq!(read_f32x4(16), want_msub213, "vfmsub213ps");
    assert_eq!(read_f32x4(32), want_nmadd231, "vfnmadd231ps");
    assert_eq!(read_f32x4(48), want_nmsub132, "vfnmsub132ps");
    assert_eq!(read_f32x4(64), want_maddsub213, "vfmaddsub213ps");
    assert_eq!(read_f32x4(80), want_msubadd231, "vfmsubadd231ps");
    assert_eq!(read_f64x2(96), want_madd213sd, "vfmadd213sd");
    assert_eq!(read_f64x2(112), want_nmsub231sd, "vfnmsub231sd");
}
