//! Verification & differential bit-exactness suite for Boldo-Melquiond double-precision FMA3
//! (`@__playgta6_fma_f64` and vectorized `<2 x double>` `@__playgta6_fma_v2f64`).
//!
//! 1. IR-shape, native-retarget cleanliness, and Wasm64 `llc` SIMD128 codegen checks.
//! 2. Unconditional direct LLVM IR interpreter executing all 14,000+ triples through both emitted
//!    helpers bit-for-bit against `f64::mul_add`, with exact fast/slow/mixed-lane routing checks.
//! 3. End-to-end Wasm64 Node execution (tool-gated on `llc`/`clang` + `wasm-ld` + `node`) across
//!    all 14,000+ bulk triples and all 40 FMA3 variants (`vfmadd`, `vfmsub`, `vfnmadd`, `vfnmsub`,
//!    `vfmaddsub`, `vfmsubadd`, 128-bit `xmm`, 256-bit `ymm`, scalar `sd`, and aliased operands).

use std::collections::{BTreeMap, HashMap};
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
use playgta6_recomp::lift::target::LiftTarget;
use playgta6_recomp::lift::{
    GUEST_BASE_SYMBOL, STATE_GPR_OFFSET, STATE_MXCSR_OFFSET, STATE_XMM_OFFSET,
    STATE_YMM_HI_OFFSET, function_symbol, lift_function, lift_module,
};

const RCX: usize = 1;
const RDX: usize = 2;
const RSP: usize = 4;
const RSI: usize = 6;
const RDI: usize = 7;
const R8: usize = 8;

const STATE_ADDR: u64 = 0x0010_0000;
const STACK_TOP: u64 = 0x0017_0000;
const CODE_BASE: u64 = 0x0030_0000;
const GUEST_BASE: u64 = 0x0040_0000;
const MEMORY_BYTES: u64 = 32 << 20;
const BUF_A_VA: u64 = 0x0050_0000;
const BUF_B_VA: u64 = 0x0058_0000;
const BUF_C_VA: u64 = 0x0060_0000;
const BUF_OUT_VA: u64 = 0x0068_0000;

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
        let secs = self.sections.iter().map(|(va, d)| CodeSection::new(*va, d, true)).collect();
        discover::discover(&CodeImage::new(0, secs, self.entries.clone())).functions
    }

    fn function(&self, entry: u64) -> cfg::Function {
        self.discover().remove(&entry).unwrap_or_else(|| panic!("missing function {entry:#x}"))
    }
}

fn asm_fn(
    va: u64,
    build: impl FnOnce(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>,
) -> cfg::Function {
    Program::new().asm(va, build).function(va)
}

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

fn compile_to_wasm64_asm(ir: &str) -> Option<String> {
    let tool = find_llvm_tool()?;
    let dir = unique_temp_dir("fma64_asm");
    let (ll, opt_ll, asm_out) = (dir.join("m.ll"), dir.join("m.opt.ll"), dir.join("m.s"));
    fs::write(&ll, ir).ok()?;
    let ok = match tool {
        LlvmTool::Llc { llc, opt } => {
            let llc_in = if let Some(opt_bin) = opt {
                let s = Command::new(opt_bin).args(["-S", "-O2"]).arg(&ll).arg("-o").arg(&opt_ll).status().ok()?;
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
                .arg(llc_in).arg("-o").arg(&asm_out).status().ok()?.success()
        }
        LlvmTool::Clang(clang) => Command::new(clang)
            .args(["--target=wasm64-unknown-unknown", "-O2", "-S", "-x", "ir"])
            .arg(&ll).arg("-o").arg(&asm_out).status().ok()?.success(),
    };
    let text = ok.then(|| fs::read_to_string(&asm_out).ok()).flatten();
    let _ = fs::remove_dir_all(&dir);
    text
}

fn harness_ir(entries: &[u64]) -> String {
    let mut ir = format!(
        "target triple = \"wasm64-unknown-unknown\"\n\
         @{GUEST_BASE_SYMBOL} = global i64 {GUEST_BASE}, align 8\n"
    );
    for &va in entries {
        let _ = writeln!(ir, "declare void @{}(ptr noundef)", function_symbol(va));
    }
    ir.push_str(
        "define void @__playgta6_indirect_call(ptr %s, i64 %t) #0 { unreachable }\n\
         define void @__playgta6_unimplemented(ptr %s, i64 %va) #0 { unreachable }\n\
         define void @__playgta6_divide_error(ptr %s, i64 %va) #0 { unreachable }\n\
         define void @__playgta6_trap(ptr %s, i64 %va) #0 { unreachable }\n\
         define void @run(i64 %va, ptr %state) #0 {\nentry:\n  switch i64 %va, label %bad [\n",
    );
    for &va in entries {
        let _ = writeln!(ir, "    i64 {va}, label %f_{va:X}");
    }
    ir.push_str("  ]\n");
    for &va in entries {
        let _ = writeln!(ir, "f_{va:X}:\n  call void @{}(ptr %state)\n  ret void", function_symbol(va));
    }
    ir.push_str(
        "bad:\n  unreachable\n}\n\
         attributes #0 = { \"target-features\"=\"+simd128,+bulk-memory\" }\n",
    );
    ir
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

fn build_wasm_module(tag: &str, funcs: &[&cfg::Function]) -> Option<BuiltWasm> {
    let tools = exec_tools()?;
    let module = lift_module(funcs.iter().copied()).expect("lift_module");
    for f in &module.functions {
        assert!(f.unsupported.is_empty(), "{tag}: {:?}", f.unsupported);
    }
    let entries: Vec<u64> = module.functions.iter().map(|f| f.entry).collect();
    let dir = unique_temp_dir(tag);
    let (guest_ll, guest_o) = (dir.join("guest.ll"), dir.join("guest.o"));
    let (harness_ll, harness_o) = (dir.join("harness.ll"), dir.join("harness.o"));
    let wasm = dir.join("out.wasm");
    fs::write(&guest_ll, &module.ir).expect("write guest.ll");
    fs::write(&harness_ll, harness_ir(&entries)).expect("write harness.ll");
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
    ])
    .arg(&guest_o).arg(&harness_o).arg("-o").arg(&wasm);
    let out = cmd.output().expect("link wasm64");
    assert!(out.status.success(), "{tag}: wasm-ld failed:\n{}", String::from_utf8_lossy(&out.stderr));
    Some(BuiltWasm { dir, wasm })
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn f64_with_exp(&mut self, biased_exp: u64) -> f64 {
        let r = self.next_u64();
        f64::from_bits((r & (1u64 << 63)) | (biased_exp << 52) | (r & 0x000F_FFFF_FFFF_FFFF))
    }

    fn f64_in_exp_range(&mut self, lo: u64, hi_inclusive: u64) -> f64 {
        let exp = lo + (self.next_u64() % (hi_inclusive - lo + 1));
        self.f64_with_exp(exp)
    }
}

fn assert_f64_bitexact(got: f64, expected: f64, ctx: &str) {
    if expected.is_nan() {
        assert!(got.is_nan(), "{ctx}: expected NaN, got {got:?} ({:#018x})", got.to_bits());
    } else {
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "{ctx}: bit mismatch: got {got:?} ({:#018x}), expected {expected:?} ({:#018x})",
            got.to_bits(),
            expected.to_bits()
        );
    }
}

fn extract_def<'a>(ir: &'a str, name: &str) -> &'a str {
    let start = ir.find(name).unwrap_or_else(|| panic!("missing definition {name}"));
    let rest = &ir[start..];
    &rest[..rest.find("\n}\n").map(|i| i + 3).unwrap_or(rest.len())]
}

// ================================================================================================
// 1. IR shape, native retarget, and Wasm64 SIMD128 assembly verification
// ================================================================================================

#[test]
fn ir_shape_and_wasm64_asm_for_fma64_boldo() {
    let f_128 = asm_fn(0x1000, |a| { a.vfmadd213pd(xmm0, xmm1, xmm2)?; a.ret() });
    let f_256 = asm_fn(0x2000, |a| { a.vfmadd231pd(ymm0, ymm1, ymm2)?; a.ret() });
    let f_sd = asm_fn(0x3000, |a| { a.vfmadd213sd(xmm0, xmm1, xmm2)?; a.ret() });

    let l128 = lift_function(&f_128).expect("lift 128-bit vfmadd213pd");
    assert!(l128.unsupported.is_empty(), "{:?}", l128.unsupported);
    assert_eq!(l128.ir.matches("call <2 x double> @__playgta6_fma_v2f64(").count(), 1, "{}", l128.ir);
    assert_eq!(l128.ir.matches("@__playgta6_fma_f64(").count(), 0, "{}", l128.ir);

    let l256 = lift_function(&f_256).expect("lift 256-bit vfmadd231pd");
    assert!(l256.unsupported.is_empty(), "{:?}", l256.unsupported);
    assert_eq!(l256.ir.matches("call <2 x double> @__playgta6_fma_v2f64(").count(), 2, "{}", l256.ir);
    assert_eq!(l256.ir.matches("@__playgta6_fma_f64(").count(), 0, "{}", l256.ir);

    let lsd = lift_function(&f_sd).expect("lift scalar vfmadd213sd");
    assert!(lsd.unsupported.is_empty(), "{:?}", lsd.unsupported);
    assert_eq!(lsd.ir.matches("call double @__playgta6_fma_f64(").count(), 1, "{}", lsd.ir);

    let module = lift_module([&f_128, &f_256, &f_sd]).expect("lift module");
    let v2_def = extract_def(&module.ir, "define internal <2 x double> @__playgta6_fma_v2f64(");
    for needle in [
        " noinline ",
        "fast_path:",
        "slow_path:",
        "0x41A0000002000000",
        "@llvm.wasm.bitmask.v2i64(",
        "@llvm.wasm.bitselect.v2i64(",
    ] {
        assert!(v2_def.contains(needle), "fma_v2f64 missing `{needle}`:\n{v2_def}");
    }

    let f64_def = extract_def(&module.ir, "define internal double @__playgta6_fma_f64(");
    for needle in [" noinline ", "fast_path:", "slow_path:", "0x41A0000002000000", ", 63"] {
        assert!(f64_def.contains(needle), "fma_f64 missing `{needle}`:\n{f64_def}");
    }
    assert!(!f64_def.contains("@__playgta6_umul128("), "fma_f64 must inline 53x53 mul");

    let native_ir = LiftTarget::native_host().retarget(module.ir.clone());
    assert!(!native_ir.contains("llvm.wasm."), "wasm intrinsic leaked into native IR");

    if let Some(asm) = compile_to_wasm64_asm(&module.ir) {
        let s = asm.find("__playgta6_fma_v2f64:").expect("missing __playgta6_fma_v2f64 in asm");
        let e = asm[s..].find(".Lfunc_end").map(|i| s + i).unwrap_or(asm.len());
        let v2_asm = &asm[s..e];
        for op in ["f64x2.mul", "f64x2.add", "f64x2.sub", "i64x2.bitmask", "v128.bitselect"] {
            assert!(v2_asm.contains(op), "missing `{op}` in __playgta6_fma_v2f64:\n{v2_asm}");
        }
    }
}

#[test]
fn ir_shape_all_fma64_variants() {
    type BuildFn = fn(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>;
    let packed_128: &[(&str, BuildFn, Option<&str>)] = &[
        ("vfmadd132pd", |a| a.vfmadd132pd(xmm0, xmm1, xmm2), None),
        ("vfmadd213pd", |a| a.vfmadd213pd(xmm0, xmm1, xmm2), None),
        ("vfmadd231pd", |a| a.vfmadd231pd(xmm0, xmm1, xmm2), None),
        ("vfmsub132pd", |a| a.vfmsub132pd(xmm0, xmm1, xmm2), Some("fneg <2 x double>")),
        ("vfmsub213pd", |a| a.vfmsub213pd(xmm0, xmm1, xmm2), Some("fneg <2 x double>")),
        ("vfmsub231pd", |a| a.vfmsub231pd(xmm0, xmm1, xmm2), Some("fneg <2 x double>")),
        ("vfnmadd132pd", |a| a.vfnmadd132pd(xmm0, xmm1, xmm2), Some("fneg <2 x double>")),
        ("vfnmadd213pd", |a| a.vfnmadd213pd(xmm0, xmm1, xmm2), Some("fneg <2 x double>")),
        ("vfnmadd231pd", |a| a.vfnmadd231pd(xmm0, xmm1, xmm2), Some("fneg <2 x double>")),
        ("vfnmsub132pd", |a| a.vfnmsub132pd(xmm0, xmm1, xmm2), Some("fneg <2 x double>")),
        ("vfnmsub213pd", |a| a.vfnmsub213pd(xmm0, xmm1, xmm2), Some("fneg <2 x double>")),
        ("vfnmsub231pd", |a| a.vfnmsub231pd(xmm0, xmm1, xmm2), Some("fneg <2 x double>")),
        ("vfmaddsub132pd", |a| a.vfmaddsub132pd(xmm0, xmm1, xmm2), Some("<i64 -9223372036854775808, i64 0>")),
        ("vfmaddsub213pd", |a| a.vfmaddsub213pd(xmm0, xmm1, xmm2), Some("<i64 -9223372036854775808, i64 0>")),
        ("vfmaddsub231pd", |a| a.vfmaddsub231pd(xmm0, xmm1, xmm2), Some("<i64 -9223372036854775808, i64 0>")),
        ("vfmsubadd132pd", |a| a.vfmsubadd132pd(xmm0, xmm1, xmm2), Some("<i64 0, i64 -9223372036854775808>")),
        ("vfmsubadd213pd", |a| a.vfmsubadd213pd(xmm0, xmm1, xmm2), Some("<i64 0, i64 -9223372036854775808>")),
        ("vfmsubadd231pd", |a| a.vfmsubadd231pd(xmm0, xmm1, xmm2), Some("<i64 0, i64 -9223372036854775808>")),
    ];
    for &(name, build, needle) in packed_128 {
        let l = lift_function(&asm_fn(0x1000, |a| { build(a)?; a.ret() })).expect(name);
        assert!(l.unsupported.is_empty(), "{name}: {:?}", l.unsupported);
        assert_eq!(l.ir.matches("call <2 x double> @__playgta6_fma_v2f64(").count(), 1, "{name}");
        assert_eq!(l.ir.matches("@__playgta6_fma_f64(").count(), 0, "{name}");
        if let Some(pat) = needle {
            assert!(l.ir.contains(pat), "{name} missing `{pat}`");
        }
    }

    let packed_256: &[(&str, BuildFn)] = &[
        ("vfmadd213pd_ymm", |a| a.vfmadd213pd(ymm0, ymm1, ymm2)),
        ("vfmsub132pd_ymm", |a| a.vfmsub132pd(ymm0, ymm1, ymm2)),
        ("vfnmadd231pd_ymm", |a| a.vfnmadd231pd(ymm0, ymm1, ymm2)),
        ("vfnmsub213pd_ymm", |a| a.vfnmsub213pd(ymm0, ymm1, ymm2)),
        ("vfmaddsub213pd_ymm", |a| a.vfmaddsub213pd(ymm0, ymm1, ymm2)),
        ("vfmsubadd231pd_ymm", |a| a.vfmsubadd231pd(ymm0, ymm1, ymm2)),
    ];
    for &(name, build) in packed_256 {
        let l = lift_function(&asm_fn(0x2000, |a| { build(a)?; a.ret() })).expect(name);
        assert!(l.unsupported.is_empty(), "{name}: {:?}", l.unsupported);
        assert_eq!(l.ir.matches("call <2 x double> @__playgta6_fma_v2f64(").count(), 2, "{name}");
        assert_eq!(l.ir.matches("@__playgta6_fma_f64(").count(), 0, "{name}");
    }

    let scalar_sd: &[(&str, BuildFn)] = &[
        ("vfmadd132sd", |a| a.vfmadd132sd(xmm0, xmm1, xmm2)),
        ("vfmadd213sd", |a| a.vfmadd213sd(xmm0, xmm1, xmm2)),
        ("vfmadd231sd", |a| a.vfmadd231sd(xmm0, xmm1, xmm2)),
        ("vfmsub213sd", |a| a.vfmsub213sd(xmm0, xmm1, xmm2)),
        ("vfnmadd213sd", |a| a.vfnmadd213sd(xmm0, xmm1, xmm2)),
        ("vfnmsub213sd", |a| a.vfnmsub213sd(xmm0, xmm1, xmm2)),
    ];
    for &(name, build) in scalar_sd {
        let l = lift_function(&asm_fn(0x3000, |a| { build(a)?; a.ret() })).expect(name);
        assert!(l.unsupported.is_empty(), "{name}: {:?}", l.unsupported);
        assert_eq!(l.ir.matches("call double @__playgta6_fma_f64(").count(), 1, "{name}");
        assert_eq!(l.ir.matches("@__playgta6_fma_v2f64(").count(), 0, "{name}");
    }
}

// ================================================================================================
// 2. Comprehensive test corpus (14,000+ triples)
// ================================================================================================

fn build_bulk_test_vectors() -> Vec<(f64, f64, f64)> {
    let mut cases = Vec::with_capacity(15_000);
    let mut rng = Rng(0x6D2B_79F5_F64A_0001);

    // (A) 10,500 randomized fast-path normals across varied exponent spreads & Veltkamp bits.
    for i in 0..10_500usize {
        let triple = match i % 7 {
            0 => (rng.f64_in_exp_range(1000, 1046), rng.f64_in_exp_range(1000, 1046), rng.f64_in_exp_range(990, 1060)),
            1 => (rng.f64_in_exp_range(543, 1502), rng.f64_in_exp_range(543, 1502), rng.f64_in_exp_range(63, 1982)),
            2 => {
                let (a, b) = (rng.f64_in_exp_range(600, 1400), rng.f64_in_exp_range(600, 1400));
                let tweak = (rng.next_u64() & 0xF) as i64 - 8;
                (a, b, f64::from_bits(((a * b).to_bits() ^ (1u64 << 63)).wrapping_add(tweak as u64)))
            }
            3 => {
                let (a, b) = (rng.f64_in_exp_range(700, 1300), rng.f64_in_exp_range(700, 1300));
                let p_exp = ((a * b).to_bits() >> 52) & 0x7FF;
                let deltas = [51i64, 52, 53, 54, 55, 104, 105, 106, -52, -53, -54];
                let ec = (p_exp as i64 + deltas[(rng.next_u64() as usize) % deltas.len()]).clamp(63, 1982) as u64;
                (a, b, rng.f64_with_exp(ec))
            }
            4 => (rng.f64_in_exp_range(543, 555), rng.f64_in_exp_range(543, 555), rng.f64_in_exp_range(63, 120)),
            5 => (rng.f64_in_exp_range(1490, 1502), rng.f64_in_exp_range(1490, 1502), rng.f64_in_exp_range(1960, 1982)),
            _ => {
                let pat = [0u64, 1, 0x03FF_FFFF, 0x0400_0000, 0x07FF_FFFF, 0x0800_0000, 0x000F_FFFF_FFFF_FFFF, 0x000F_FFFF_F800_0001];
                let mk = |rng: &mut Rng, lo: u64, span: u64| {
                    let e = lo + (rng.next_u64() % span);
                    let m = pat[(rng.next_u64() as usize) % pat.len()];
                    let s = (rng.next_u64() & 1) << 63;
                    f64::from_bits(s | (e << 52) | m)
                };
                (mk(&mut rng, 543, 960), mk(&mut rng, 543, 960), mk(&mut rng, 63, 1920))
            }
        };
        cases.push(triple);
    }

    // (B) Halfway ties and double-rounding killers across both signs, even/odd LSBs, and 2^k edges.
    for &sign_c in &[1.0f64, -1.0f64] {
        for &sign_p in &[1.0f64, -1.0f64] {
            for &lsb in &[0u64, 1u64] {
                let c_base = f64::from_bits((if sign_c < 0.0 { 1u64 << 63 } else { 0 }) | (1076u64 << 52) | lsb);
                cases.push((sign_p * 1.0, 1.0, c_base));
                cases.push((sign_p * (1.0 + f64::EPSILON), 1.0, c_base));
                cases.push((sign_p * (1.0 - f64::EPSILON * 0.5), 1.0, c_base));
                cases.push((sign_p * (1.0 + f64::EPSILON), 1.0 - f64::EPSILON, c_base));
                cases.push((sign_p * (1.0 + 2f64.powi(-27)), 1.0 + 2f64.powi(-26), sign_c * (2f64.powi(53) + (lsb as f64) * 2.0)));
                cases.push((sign_p * (1.0 + 2f64.powi(-52)), 1.0 + 2f64.powi(-52), sign_c * (2f64.powi(53) + (lsb as f64) * 2.0)));
                cases.push((sign_p * (0.5 + 2f64.powi(-53)), 2.0 - 2f64.powi(-51), c_base));
                cases.push((sign_p * (1.0 + 2f64.powi(-52)), 1.0 - 2f64.powi(-53), sign_c * (1.0 + (lsb as f64) * f64::EPSILON)));
                cases.push((sign_p * (1.0 + 2f64.powi(-52)), 1.0 - 2f64.powi(-53), sign_c * (-(1.0 + 2f64.powi(-52)))));
                let a_tiny = 2f64.powi(-27) * (1.0 + 2f64.powi(-52));
                cases.push((sign_p * a_tiny, 2f64.powi(-27) * (1.0 - 2f64.powi(-52)), sign_c * 1.0));
                cases.push((sign_p * a_tiny, 2f64.powi(-27) * (1.0 + 2f64.powi(-52)), sign_c * 1.0));
                cases.push((sign_p * a_tiny, 2f64.powi(-27), sign_c * 1.0));
            }
        }
    }

    // (C) Sterbenz cancellation & exact zero (checks +0.0 vs -0.0 and subnormal residual e_p).
    let sterbenz = [
        1.0f64, -1.0, 1.5, -1.5, 1.0 + f64::EPSILON, -(1.0 + f64::EPSILON),
        1.0 + 2f64.powi(-26) + 2f64.powi(-52), 2f64.powi(-480), -2f64.powi(-480),
        f64::from_bits((543u64 << 52) | 0x000F_FFFF_FFFF_FFFF),
        f64::from_bits((543u64 << 52) | 1),
        f64::from_bits((1502u64 << 52) | 0x000F_FFFF_FFFF_FFFF),
        std::f64::consts::PI, -std::f64::consts::E,
    ];
    for &a in &sterbenz {
        for &b in &sterbenz {
            let neg_p = -(a * b);
            cases.push((a, b, neg_p));
            for delta in [-2i64, -1, 1, 2] {
                cases.push((a, b, f64::from_bits(neg_p.to_bits().wrapping_add(delta as u64))));
            }
        }
    }

    // (D) Exponent boundaries right inside and right outside [543..=1502] and [63..=1982].
    let ab_exps = [0u64, 1, 542, 543, 544, 1501, 1502, 1503, 2046];
    let c_exps = [0u64, 1, 62, 63, 64, 1981, 1982, 1983, 2046];
    let mants = [0u64, 1, 0x0008_0000_0000_0001, 0x000F_FFFF_FFFF_FFFF];
    for &ea in &ab_exps {
        for &eb in &ab_exps {
            for &ec in &[62u64, 63, 1023, 1982, 1983] {
                let a = f64::from_bits((ea << 52) | mants[((ea + eb) as usize) % mants.len()]);
                let b = f64::from_bits((eb << 52) | mants[((eb + ec) as usize) % mants.len()]);
                let c = f64::from_bits((ec << 52) | mants[((ea + ec) as usize) % mants.len()]);
                cases.push((a, b, c));
                cases.push((a, -b, c));
                cases.push((-a, b, -c));
            }
        }
    }
    for &ec in &c_exps {
        for &m in &mants {
            let c = f64::from_bits((ec << 52) | m);
            cases.push((1.5, -2.25, c));
            cases.push((f64::from_bits((543u64 << 52) | 1), f64::from_bits((543u64 << 52) | 1), -c));
        }
    }

    // (E) Mixed-lane pairs (lane 0 fast, lane 1 slow, and vice versa).
    if cases.len() % 2 == 1 {
        cases.push((1.25, 2.5, 3.75));
    }
    for &s in &[
        0.0f64, -0.0, f64::from_bits(1), f64::from_bits(0x000F_FFFF_FFFF_FFFF),
        f64::from_bits(0x0010_0000_0000_0000), f64::MAX, -f64::MAX,
        f64::INFINITY, f64::NEG_INFINITY, f64::NAN,
    ] {
        cases.push((1.3, 2.7, -3.51));
        cases.push((s, 1.5, -0.5));
        cases.push((1.5, s, -0.5));
        cases.push((1.3, -2.7, 3.51));
        cases.push((std::f64::consts::PI, std::f64::consts::E, -8.5));
        cases.push((1.5, 2.5, s));
    }

    // (F) Special values: subnormals, overflow, underflow, ±0.0, ±Inf, NaN, unfused-overflow saves.
    let specials = [
        0.0f64, -0.0, f64::from_bits(1), f64::from_bits(0x8000_0000_0000_0001),
        f64::from_bits(0x000F_FFFF_FFFF_FFFF), f64::from_bits(0x0010_0000_0000_0000),
        2f64.powi(-537), 2f64.powi(-511), -2f64.powi(-511), 1.0, -1.0, 2.0, -2.0,
        2f64.powi(512), f64::MAX, -f64::MAX, f64::INFINITY, f64::NEG_INFINITY,
        f64::NAN, f64::from_bits(0x7FF8_0000_0000_0042),
    ];
    for &a in &specials {
        for &b in &specials {
            for &c in &[0.0f64, -0.0, f64::from_bits(1), -f64::MAX, f64::INFINITY, f64::NAN, -1.0] {
                cases.push((a, b, c));
            }
        }
    }
    cases.extend_from_slice(&[
        (f64::MAX, 2.0, -f64::MAX),
        (-f64::MAX, 2.0, f64::MAX),
        (f64::MAX, 1.5, -f64::MAX),
        (f64::from_bits(0x7FE0_0000_0000_0001), 2.0, -f64::MAX),
        (2f64.powi(-538), 2f64.powi(-537), f64::from_bits(1)),
        (2f64.powi(-538), 2f64.powi(-537), f64::from_bits(2)),
        (2f64.powi(-538), 2f64.powi(-537), f64::from_bits(3)),
        (-2f64.powi(-538), 2f64.powi(-537), -0.0),
        (2f64.powi(-538), 2f64.powi(-537), -0.0),
    ]);
    if cases.len() % 2 == 1 {
        cases.push((1.0, 2.0, 3.0));
    }
    cases
}

// ================================================================================================
// 3. Direct LLVM IR interpreter (unconditionally verifies emitted IR bit-exactness + routing)
// ================================================================================================

mod ir_eval {
    use super::HashMap;

    #[derive(Debug, Clone, Copy)]
    pub enum Val {
        I1(bool),
        I32(u32),
        I64(u64),
        F64(f64),
        V2I1([bool; 2]),
        V2I64([u64; 2]),
        V2F64([f64; 2]),
    }

    pub struct ParsedFunc {
        blocks: HashMap<String, Vec<String>>,
    }

    impl ParsedFunc {
        pub fn parse(def: &str) -> Self {
            let mut blocks: HashMap<String, Vec<String>> = HashMap::new();
            let mut cur = String::new();
            for line in def.lines().map(str::trim) {
                if line.is_empty() || line.starts_with("define ") || line == "}" || line.starts_with(';') {
                    continue;
                }
                if let Some(lbl) = line.strip_suffix(':') {
                    cur = lbl.to_string();
                    blocks.entry(cur.clone()).or_default();
                } else {
                    blocks.entry(cur.clone()).or_default().push(line.to_string());
                }
            }
            assert!(blocks.contains_key("entry"), "missing entry block");
            Self { blocks }
        }
    }

    #[derive(Debug, Default)]
    pub struct Trace {
        pub f64_fast: usize,
        pub f64_slow: usize,
        pub v2_fast: usize,
        pub v2_slow: usize,
    }

    fn parse_i64(tok: &str) -> u64 {
        tok.parse::<i64>().map(|v| v as u64).unwrap_or_else(|_| tok.parse::<u64>().unwrap_or_else(|e| panic!("bad i64 `{tok}`: {e}")))
    }

    fn parse_f64(tok: &str) -> f64 {
        if let Some(hex) = tok.strip_prefix("0x") {
            f64::from_bits(u64::from_str_radix(hex, 16).unwrap_or_else(|e| panic!("bad hex f64 `{tok}`: {e}")))
        } else {
            tok.parse::<f64>().unwrap_or_else(|e| panic!("bad f64 `{tok}`: {e}"))
        }
    }

    fn eval_val(env: &HashMap<String, Val>, ty: &str, tok: &str) -> Val {
        let tok = tok.trim();
        if let Some(&v) = env.get(tok) {
            return v;
        }
        match ty {
            "i1" => Val::I1(match tok { "true" => true, "false" => false, _ => panic!("bad i1 `{tok}`") }),
            "i32" => Val::I32(parse_i64(tok) as u32),
            "i64" => Val::I64(parse_i64(tok)),
            "double" => Val::F64(parse_f64(tok)),
            "<2 x i64>" => {
                if tok == "zeroinitializer" || tok == "poison" { return Val::V2I64([0, 0]); }
                let (l0, l1) = tok.strip_prefix('<').and_then(|s| s.strip_suffix('>')).expect("v2i64").split_once(',').expect("lanes");
                Val::V2I64([
                    parse_i64(l0.trim().strip_prefix("i64 ").expect("i64").trim()),
                    parse_i64(l1.trim().strip_prefix("i64 ").expect("i64").trim()),
                ])
            }
            "<2 x double>" => {
                if tok == "zeroinitializer" || tok == "poison" { return Val::V2F64([0.0, 0.0]); }
                let (l0, l1) = tok.strip_prefix('<').and_then(|s| s.strip_suffix('>')).expect("v2f64").split_once(',').expect("lanes");
                Val::V2F64([
                    parse_f64(l0.trim().strip_prefix("double ").expect("double").trim()),
                    parse_f64(l1.trim().strip_prefix("double ").expect("double").trim()),
                ])
            }
            _ => panic!("unsupported ty `{ty}` for `{tok}`"),
        }
    }

    fn split_ty_two_ops(s: &str) -> (&str, &str, &str) {
        let s = s.trim();
        let (ty, rest) = ["<2 x double> ", "<2 x i64> ", "<2 x i1> ", "double ", "i64 ", "i32 ", "i1 "]
            .into_iter()
            .find_map(|p| s.strip_prefix(p).map(|r| (p.trim_end(), r)))
            .unwrap_or_else(|| panic!("bad type in `{s}`"));
        let (mut depth, mut idx) = (0i32, None);
        for (i, ch) in rest.char_indices() {
            match ch {
                '<' => depth += 1,
                '>' => depth -= 1,
                ',' if depth == 0 => { idx = Some(i); break; }
                _ => {}
            }
        }
        let i = idx.unwrap_or_else(|| panic!("missing comma in `{s}`"));
        (ty, rest[..i].trim(), rest[i + 1..].trim())
    }

    pub fn run_fma_f64(f64_fn: &ParsedFunc, a: f64, b: f64, c: f64, trace: &mut Trace) -> f64 {
        let mut env = HashMap::with_capacity(192);
        env.insert("%a".into(), Val::F64(a));
        env.insert("%b".into(), Val::F64(b));
        env.insert("%c".into(), Val::F64(c));
        match run_func(f64_fn, None, &mut env, trace, false) {
            Val::F64(v) => v,
            other => panic!("expected f64, got {other:?}"),
        }
    }

    pub fn run_fma_v2f64(
        v2_fn: &ParsedFunc,
        f64_fn: &ParsedFunc,
        a: [f64; 2],
        b: [f64; 2],
        c: [f64; 2],
        trace: &mut Trace,
    ) -> [f64; 2] {
        let mut env = HashMap::with_capacity(96);
        env.insert("%a".into(), Val::V2F64(a));
        env.insert("%b".into(), Val::V2F64(b));
        env.insert("%c".into(), Val::V2F64(c));
        match run_func(v2_fn, Some(f64_fn), &mut env, trace, true) {
            Val::V2F64(v) => v,
            other => panic!("expected v2f64, got {other:?}"),
        }
    }

    fn run_func(
        func: &ParsedFunc,
        scalar: Option<&ParsedFunc>,
        env: &mut HashMap<String, Val>,
        trace: &mut Trace,
        is_vec: bool,
    ) -> Val {
        let mut block = "entry".to_string();
        loop {
            match (block.as_str(), is_vec) {
                ("fast_path", true) => trace.v2_fast += 1,
                ("slow_path", true) => trace.v2_slow += 1,
                ("fast_path", false) => trace.f64_fast += 1,
                ("slow_path", false) => trace.f64_slow += 1,
                _ => {}
            }
            for line in func.blocks.get(&block).unwrap_or_else(|| panic!("unknown block `{block}`")) {
                if let Some(rest) = line.strip_prefix("br i1 ") {
                    let p: Vec<&str> = rest.split(',').map(str::trim).collect();
                    let Val::I1(cond) = eval_val(env, "i1", p[0]) else { unreachable!() };
                    block = (if cond { p[1] } else { p[2] }).strip_prefix("label %").expect("label").into();
                    break;
                }
                if let Some(rest) = line.strip_prefix("ret ") {
                    let (ty, tok) = if let Some(r) = rest.strip_prefix("<2 x double> ") {
                        ("<2 x double>", r)
                    } else {
                        ("double", rest.strip_prefix("double ").expect("ret double"))
                    };
                    return eval_val(env, ty, tok);
                }
                let (lhs, rhs) = line.split_once(" = ").unwrap_or_else(|| panic!("bad insn `{line}`"));
                let v = eval_insn(rhs.trim(), env, scalar, trace);
                env.insert(lhs.trim().into(), v);
            }
        }
    }

    fn eval_i64_op(op: &str, a: u64, b: u64) -> u64 {
        match op {
            "and" => a & b,
            "or" => a | b,
            "xor" => a ^ b,
            "add" => a.wrapping_add(b),
            "sub" => a.wrapping_sub(b),
            "mul" => a.wrapping_mul(b),
            "shl" => { assert!(b < 64); a << b }
            "lshr" => { assert!(b < 64); a >> b }
            "ashr" => { assert!(b < 64); ((a as i64) >> b) as u64 }
            _ => panic!("unsupported i64 op `{op}`"),
        }
    }

    fn eval_f64_op(op: &str, a: f64, b: f64) -> f64 {
        match op {
            "fadd" => a + b,
            "fsub" => a - b,
            "fmul" => a * b,
            _ => panic!("unsupported f64 op `{op}`"),
        }
    }

    fn eval_insn(rhs: &str, env: &HashMap<String, Val>, scalar: Option<&ParsedFunc>, trace: &mut Trace) -> Val {
        if let Some(rest) = rhs.strip_prefix("bitcast ") {
            let (src, dst) = rest.split_once(" to ").expect("bitcast");
            let (sty, tok) = ["<2 x double> ", "<2 x i64> ", "double ", "i64 "]
                .into_iter()
                .find_map(|p| src.strip_prefix(p).map(|r| (p.trim_end(), r)))
                .unwrap_or_else(|| panic!("bad bitcast `{rhs}`"));
            return match (eval_val(env, sty, tok), dst.trim()) {
                (Val::F64(x), "i64") => Val::I64(x.to_bits()),
                (Val::I64(x), "double") => Val::F64(f64::from_bits(x)),
                (Val::V2F64([a, b]), "<2 x i64>") => Val::V2I64([a.to_bits(), b.to_bits()]),
                (Val::V2I64([a, b]), "<2 x double>") => Val::V2F64([f64::from_bits(a), f64::from_bits(b)]),
                _ => panic!("bad bitcast `{rhs}`"),
            };
        }
        if let Some(rest) = rhs.strip_prefix("zext i1 ") {
            let (tok, _) = rest.split_once(" to ").expect("zext");
            let Val::I1(b) = eval_val(env, "i1", tok) else { unreachable!() };
            return Val::I64(b as u64);
        }
        if let Some(rest) = rhs.strip_prefix("sext ") {
            let (src, _) = rest.split_once(" to ").expect("sext");
            if let Some(tok) = src.strip_prefix("i1 ") {
                let Val::I1(b) = eval_val(env, "i1", tok) else { unreachable!() };
                return Val::I64(if b { u64::MAX } else { 0 });
            }
            let Val::V2I1([a, b]) = eval_val(env, "<2 x i1>", src.strip_prefix("<2 x i1> ").expect("sext")) else { unreachable!() };
            return Val::V2I64([if a { u64::MAX } else { 0 }, if b { u64::MAX } else { 0 }]);
        }
        if let Some(rest) = rhs.strip_prefix("trunc i64 ") {
            let (tok, _) = rest.split_once(" to ").expect("trunc");
            let Val::I64(x) = eval_val(env, "i64", tok) else { unreachable!() };
            return Val::I1((x & 1) != 0);
        }
        if let Some(rest) = rhs.strip_prefix("select i1 ") {
            let p: Vec<&str> = rest.split(',').map(str::trim).collect();
            let Val::I1(c) = eval_val(env, "i1", p[0]) else { unreachable!() };
            let (ty, tok) = (if c { p[1] } else { p[2] }).split_once(' ').expect("select op");
            return eval_val(env, ty, tok);
        }
        if let Some(rest) = rhs.strip_prefix("extractelement <2 x double> ") {
            let (vt, ip) = rest.split_once(',').expect("extractelement");
            let Val::V2F64(v) = eval_val(env, "<2 x double>", vt) else { unreachable!() };
            return Val::F64(v[ip.trim().strip_prefix("i32 ").unwrap().parse::<usize>().unwrap()]);
        }
        if let Some(rest) = rhs.strip_prefix("insertelement <2 x double> ") {
            let p: Vec<&str> = rest.split(',').map(str::trim).collect();
            let Val::V2F64(mut v) = eval_val(env, "<2 x double>", p[0]) else { unreachable!() };
            let Val::F64(e) = eval_val(env, "double", p[1].strip_prefix("double ").unwrap()) else { unreachable!() };
            v[p[2].strip_prefix("i32 ").unwrap().parse::<usize>().unwrap()] = e;
            return Val::V2F64(v);
        }
        if let Some(rest) = rhs.strip_prefix("call ") {
            if let Some(args) = rest.strip_prefix("i64 @llvm.ctlz.i64(").and_then(|s| s.strip_suffix(')')) {
                let Val::I64(x) = eval_val(env, "i64", args.split_once(',').unwrap().0.strip_prefix("i64 ").unwrap()) else { unreachable!() };
                return Val::I64(x.leading_zeros() as u64);
            }
            if let Some(args) = rest.strip_prefix("i32 @llvm.wasm.bitmask.v2i64(").and_then(|s| s.strip_suffix(')')) {
                let Val::V2I64(v) = eval_val(env, "<2 x i64>", args.strip_prefix("<2 x i64> ").unwrap()) else { unreachable!() };
                return Val::I32((((v[0] >> 63) & 1) | (((v[1] >> 63) & 1) << 1)) as u32);
            }
            if let Some(args) = rest.strip_prefix("<2 x i64> @llvm.wasm.bitselect.v2i64(").and_then(|s| s.strip_suffix(')')) {
                let p: Vec<&str> = args.split(',').map(str::trim).collect();
                let Val::V2I64(a) = eval_val(env, "<2 x i64>", p[0].strip_prefix("<2 x i64> ").unwrap()) else { unreachable!() };
                let Val::V2I64(b) = eval_val(env, "<2 x i64>", p[1].strip_prefix("<2 x i64> ").unwrap()) else { unreachable!() };
                let Val::V2I64(c) = eval_val(env, "<2 x i64>", p[2].strip_prefix("<2 x i64> ").unwrap()) else { unreachable!() };
                return Val::V2I64([(a[0] & c[0]) | (b[0] & !c[0]), (a[1] & c[1]) | (b[1] & !c[1])]);
            }
            if let Some(args) = rest.strip_prefix("double @__playgta6_fma_f64(").and_then(|s| s.strip_suffix(')')) {
                let p: Vec<&str> = args.split(',').map(str::trim).collect();
                let Val::F64(a) = eval_val(env, "double", p[0].strip_prefix("double ").unwrap()) else { unreachable!() };
                let Val::F64(b) = eval_val(env, "double", p[1].strip_prefix("double ").unwrap()) else { unreachable!() };
                let Val::F64(c) = eval_val(env, "double", p[2].strip_prefix("double ").unwrap()) else { unreachable!() };
                return Val::F64(run_fma_f64(scalar.expect("scalar helper"), a, b, c, trace));
            }
            panic!("unsupported call `{rhs}`");
        }
        if let Some(rest) = rhs.strip_prefix("icmp ") {
            let (pred, tail) = rest.split_once(' ').expect("icmp");
            let (ty, at, bt) = split_ty_two_ops(tail);
            let cmp = |x: u64, y: u64| match pred {
                "eq" => x == y, "ne" => x != y, "ult" => x < y, "uge" => x >= y,
                "slt" => (x as i64) < (y as i64), "sge" => (x as i64) >= (y as i64), "sgt" => (x as i64) > (y as i64),
                _ => panic!("bad icmp `{pred}`"),
            };
            return match (eval_val(env, ty, at), eval_val(env, ty, bt)) {
                (Val::I32(a), Val::I32(b)) => Val::I1(cmp(a as u64, b as u64)),
                (Val::I64(a), Val::I64(b)) => Val::I1(cmp(a, b)),
                (Val::V2I64(a), Val::V2I64(b)) => Val::V2I1([cmp(a[0], b[0]), cmp(a[1], b[1])]),
                _ => panic!("bad icmp `{rhs}`"),
            };
        }
        if let Some(rest) = rhs.strip_prefix("fcmp ") {
            let (pred, tail) = rest.split_once(' ').expect("fcmp");
            let (ty, at, bt) = split_ty_two_ops(tail);
            let cmp = |x: f64, y: f64| match pred { "ogt" => x > y, "olt" => x < y, _ => panic!("bad fcmp `{pred}`") };
            return match (eval_val(env, ty, at), eval_val(env, ty, bt)) {
                (Val::F64(a), Val::F64(b)) => Val::I1(cmp(a, b)),
                (Val::V2F64(a), Val::V2F64(b)) => Val::V2I1([cmp(a[0], b[0]), cmp(a[1], b[1])]),
                _ => panic!("bad fcmp `{rhs}`"),
            };
        }
        let (op, tail) = rhs.split_once(' ').expect("binop");
        let (ty, at, bt) = split_ty_two_ops(tail);
        match (eval_val(env, ty, at), eval_val(env, ty, bt)) {
            (Val::I1(a), Val::I1(b)) => Val::I1(match op { "and" => a & b, "or" => a | b, "xor" => a ^ b, _ => panic!("bad i1 `{op}`") }),
            (Val::I64(a), Val::I64(b)) => Val::I64(eval_i64_op(op, a, b)),
            (Val::V2I64(a), Val::V2I64(b)) => Val::V2I64([eval_i64_op(op, a[0], b[0]), eval_i64_op(op, a[1], b[1])]),
            (Val::F64(a), Val::F64(b)) => Val::F64(eval_f64_op(op, a, b)),
            (Val::V2F64(a), Val::V2F64(b)) => Val::V2F64([eval_f64_op(op, a[0], b[0]), eval_f64_op(op, a[1], b[1])]),
            _ => panic!("bad binop `{rhs}`"),
        }
    }
}

#[test]
fn ir_exec_fma64_boldo_bitexact_bulk_and_routing() {
    let f = asm_fn(0x1000, |a| { a.vfmadd213pd(xmm0, xmm1, xmm2)?; a.ret() });
    let module = lift_module([&f]).expect("lift module");
    let v2_fn = ir_eval::ParsedFunc::parse(extract_def(&module.ir, "define internal <2 x double> @__playgta6_fma_v2f64("));
    let f64_fn = ir_eval::ParsedFunc::parse(extract_def(&module.ir, "define internal double @__playgta6_fma_f64("));

    // Exact in-band exponent boundaries: e_a,e_b in {543, 1502}, e_c in {63, 1982}.
    for &(a, b, c) in &[
        (f64::from_bits(543u64 << 52), f64::from_bits(543u64 << 52), f64::from_bits(63u64 << 52)),
        (f64::from_bits((1502u64 << 52) | 0x000F_FFFF_FFFF_FFFF), f64::from_bits((1502u64 << 52) | 0x000F_FFFF_FFFF_FFFF), f64::from_bits((1982u64 << 52) | 0x000F_FFFF_FFFF_FFFF)),
        (-f64::from_bits(543u64 << 52), -f64::from_bits((1502u64 << 52) | 1), -f64::from_bits(63u64 << 52)),
    ] {
        let mut tr = ir_eval::Trace::default();
        assert_f64_bitexact(ir_eval::run_fma_f64(&f64_fn, a, b, c, &mut tr), a.mul_add(b, c), "in-band scalar");
        assert_eq!((tr.f64_fast, tr.f64_slow), (1, 0));

        let mut tr_v = ir_eval::Trace::default();
        let gv = ir_eval::run_fma_v2f64(&v2_fn, &f64_fn, [a, a], [b, b], [c, c], &mut tr_v);
        assert_f64_bitexact(gv[0], a.mul_add(b, c), "in-band v2 lane 0");
        assert_f64_bitexact(gv[1], a.mul_add(b, c), "in-band v2 lane 1");
        assert_eq!((tr_v.v2_fast, tr_v.v2_slow, tr_v.f64_fast, tr_v.f64_slow), (1, 0, 0, 0));
    }

    // Exact out-of-band exponent boundaries + mixed-lane routing.
    for &(a, b, c) in &[
        (f64::from_bits((542u64 << 52) | 0x000F_FFFF_FFFF_FFFF), 1.0, 1.0),
        (f64::from_bits(1503u64 << 52), 1.0, 1.0),
        (1.0, f64::from_bits((542u64 << 52) | 0x000F_FFFF_FFFF_FFFF), 1.0),
        (1.0, f64::from_bits(1503u64 << 52), 1.0),
        (1.0, 1.0, f64::from_bits((62u64 << 52) | 0x000F_FFFF_FFFF_FFFF)),
        (1.0, 1.0, f64::from_bits(1983u64 << 52)),
        (0.0, 1.0, 1.0), (1.0, 1.0, -0.0), (f64::from_bits(1), 1.0, 1.0), (f64::INFINITY, 1.0, 1.0), (f64::NAN, 1.0, 1.0),
    ] {
        let mut tr = ir_eval::Trace::default();
        assert_f64_bitexact(ir_eval::run_fma_f64(&f64_fn, a, b, c, &mut tr), a.mul_add(b, c), "out-of-band scalar");
        assert_eq!((tr.f64_fast, tr.f64_slow), (0, 1));

        let mut tr_m = ir_eval::Trace::default();
        let gm = ir_eval::run_fma_v2f64(&v2_fn, &f64_fn, [1.5, a], [2.25, b], [-3.0, c], &mut tr_m);
        assert_f64_bitexact(gm[0], 1.5f64.mul_add(2.25, -3.0), "mixed lane 0");
        assert_f64_bitexact(gm[1], a.mul_add(b, c), "mixed lane 1");
        assert_eq!((tr_m.v2_fast, tr_m.v2_slow, tr_m.f64_fast, tr_m.f64_slow), (0, 1, 1, 1));
    }

    // All 14,000+ bulk triples through both emitted IR helpers vs f64::mul_add.
    let cases = build_bulk_test_vectors();
    let (mut trace_v2, mut trace_s) = (ir_eval::Trace::default(), ir_eval::Trace::default());
    for (pair_idx, chunk) in cases.chunks_exact(2).enumerate() {
        let ((a0, b0, c0), (a1, b1, c1)) = (chunk[0], chunk[1]);
        let gv = ir_eval::run_fma_v2f64(&v2_fn, &f64_fn, [a0, a1], [b0, b1], [c0, c1], &mut trace_v2);
        let gs0 = ir_eval::run_fma_f64(&f64_fn, a0, b0, c0, &mut trace_s);
        let gs1 = ir_eval::run_fma_f64(&f64_fn, a1, b1, c1, &mut trace_s);
        let (e0, e1) = (a0.mul_add(b0, c0), a1.mul_add(b1, c1));
        assert_f64_bitexact(gv[0], e0, &format!("IR v2f64 #{}", pair_idx * 2));
        assert_f64_bitexact(gv[1], e1, &format!("IR v2f64 #{}", pair_idx * 2 + 1));
        assert_f64_bitexact(gs0, e0, &format!("IR f64 #{}", pair_idx * 2));
        assert_f64_bitexact(gs1, e1, &format!("IR f64 #{}", pair_idx * 2 + 1));
    }
    assert!(trace_v2.v2_fast >= 5_000 && trace_v2.v2_slow >= 500, "{trace_v2:?}");
    assert!(trace_s.f64_fast >= 10_000 && trace_s.f64_slow >= 1_000, "{trace_s:?}");
}

// ================================================================================================
// 4. End-to-end Wasm64 execution tests (tool-gated on llc/clang + wasm-ld + node)
// ================================================================================================

#[test]
fn wasm64_fma64_boldo_bitexact_bulk() {
    let Some(tools) = exec_tools() else {
        eprintln!("skipping wasm64_fma64_boldo_bitexact_bulk: llvm/wasm-ld/node unavailable");
        return;
    };
    let (f_v2, f_s) = (CODE_BASE, CODE_BASE + 0x1000);
    let program = Program::new()
        .asm(f_v2, |a| {
            let (mut lp, mut done) = (a.create_label(), a.create_label());
            a.test(r8, r8)?; a.jz(done)?;
            a.set_label(&mut lp)?;
            a.vmovupd(xmm0, xmmword_ptr(rdi))?; a.vmovupd(xmm1, xmmword_ptr(rsi))?; a.vmovupd(xmm2, xmmword_ptr(rdx))?;
            a.vfmadd213pd(xmm0, xmm1, xmm2)?;
            a.vmovupd(xmmword_ptr(rcx), xmm0)?;
            a.add(rdi, 16)?; a.add(rsi, 16)?; a.add(rdx, 16)?; a.add(rcx, 16)?;
            a.dec(r8)?; a.jnz(lp)?;
            a.set_label(&mut done)?; a.ret()
        })
        .asm(f_s, |a| {
            let (mut lp, mut done) = (a.create_label(), a.create_label());
            a.test(r8, r8)?; a.jz(done)?;
            a.set_label(&mut lp)?;
            a.vmovsd(xmm0, qword_ptr(rdi))?; a.vmovsd(xmm1, qword_ptr(rsi))?; a.vmovsd(xmm2, qword_ptr(rdx))?;
            a.vfmadd213sd(xmm0, xmm1, xmm2)?;
            a.vmovsd(qword_ptr(rcx), xmm0)?;
            a.add(rdi, 8)?; a.add(rsi, 8)?; a.add(rdx, 8)?; a.add(rcx, 8)?;
            a.dec(r8)?; a.jnz(lp)?;
            a.set_label(&mut done)?; a.ret()
        });
    let funcs = program.discover();
    let f_list: Vec<&cfg::Function> = funcs.values().collect();
    let built = build_wasm_module("fma64_bulk", &f_list).expect("build bulk wasm");

    let cases = build_bulk_test_vectors();
    let n = cases.len();
    let (mut ba, mut bb, mut bc) = (Vec::with_capacity(n * 8), Vec::with_capacity(n * 8), Vec::with_capacity(n * 8));
    for &(a, b, c) in &cases {
        ba.extend_from_slice(&a.to_le_bytes());
        bb.extend_from_slice(&b.to_le_bytes());
        bc.extend_from_slice(&c.to_le_bytes());
    }
    let (pa, pb, pc) = (built.dir.join("a.bin"), built.dir.join("b.bin"), built.dir.join("c.bin"));
    let (pout_v2, pout_s) = (built.dir.join("out_v2.bin"), built.dir.join("out_s.bin"));
    fs::write(&pa, &ba).unwrap(); fs::write(&pb, &bb).unwrap(); fs::write(&pc, &bc).unwrap();

    let script = built.dir.join("run_bulk.mjs");
    fs::write(&script, format!(
        r#"import fs from 'fs';
const [wasmPath, aPath, bPath, cPath, outV2Path, outSPath] = process.argv.slice(2);
const {{ instance }} = await WebAssembly.instantiate(fs.readFileSync(wasmPath), {{}});
const mem = new Uint8Array(instance.exports.memory.buffer);
const dv = new DataView(instance.exports.memory.buffer);
const [bufA, bufB, bufC] = [fs.readFileSync(aPath), fs.readFileSync(bPath), fs.readFileSync(cPath)];
const count = bufA.byteLength / 8;
mem.set(bufA, {GUEST_BASE} + {BUF_A_VA});
mem.set(bufB, {GUEST_BASE} + {BUF_B_VA});
mem.set(bufC, {GUEST_BASE} + {BUF_C_VA});
function invoke(entry, nIter) {{
  mem.fill(0, {STATE_ADDR}, {STATE_ADDR} + 1024);
  dv.setUint32({STATE_ADDR} + {STATE_MXCSR_OFFSET}, 0x1F80, true);
  dv.setBigUint64({STATE_ADDR} + {STATE_GPR_OFFSET} + {RSP} * 8, {STACK_TOP}n - 8n, true);
  dv.setBigUint64({STATE_ADDR} + {STATE_GPR_OFFSET} + {RDI} * 8, {BUF_A_VA}n, true);
  dv.setBigUint64({STATE_ADDR} + {STATE_GPR_OFFSET} + {RSI} * 8, {BUF_B_VA}n, true);
  dv.setBigUint64({STATE_ADDR} + {STATE_GPR_OFFSET} + {RDX} * 8, {BUF_C_VA}n, true);
  dv.setBigUint64({STATE_ADDR} + {STATE_GPR_OFFSET} + {RCX} * 8, {BUF_OUT_VA}n, true);
  dv.setBigUint64({STATE_ADDR} + {STATE_GPR_OFFSET} + {R8} * 8, BigInt(nIter), true);
  mem.fill(0, {GUEST_BASE} + {BUF_OUT_VA}, {GUEST_BASE} + {BUF_OUT_VA} + count * 8);
  instance.exports.run(BigInt(entry), {STATE_ADDR}n);
  return Buffer.from(mem.subarray({GUEST_BASE} + {BUF_OUT_VA}, {GUEST_BASE} + {BUF_OUT_VA} + count * 8));
}}
fs.writeFileSync(outV2Path, invoke({f_v2}, count / 2));
fs.writeFileSync(outSPath, invoke({f_s}, count));"#
    )).unwrap();

    let output = Command::new(&tools.node)
        .args([&script, &built.wasm, &pa, &pb, &pc, &pout_v2, &pout_s])
        .output()
        .expect("run node bulk");
    assert!(output.status.success(), "node failed:\n{}", String::from_utf8_lossy(&output.stderr));

    let (out_v2, out_s) = (fs::read(&pout_v2).unwrap(), fs::read(&pout_s).unwrap());
    for (i, &(a, b, c)) in cases.iter().enumerate() {
        let exp = a.mul_add(b, c);
        let got_v = f64::from_le_bytes(out_v2[i * 8..(i + 1) * 8].try_into().unwrap());
        let got_s = f64::from_le_bytes(out_s[i * 8..(i + 1) * 8].try_into().unwrap());
        assert_f64_bitexact(got_v, exp, &format!("wasm64 v2f64 #{i}"));
        assert_f64_bitexact(got_s, exp, &format!("wasm64 f64 #{i}"));
    }
}

type ExpectedFn = fn([f64; 4], [f64; 4], [f64; 4]) -> [f64; 4];

fn fma_eval(op0: [f64; 4], op1: [f64; 4], op2: [f64; 4], order: u16, neg_prod: bool, neg_add: [bool; 2], lanes: usize) -> [f64; 4] {
    let mut out = [0.0f64; 4];
    for i in 0..lanes {
        let (x, y, z) = match order { 132 => (op0[i], op2[i], op1[i]), 213 => (op1[i], op0[i], op2[i]), _ => (op1[i], op2[i], op0[i]) };
        let x = if neg_prod { -x } else { x };
        let z = if neg_add[i & 1] { -z } else { z };
        out[i] = x.mul_add(y, z);
    }
    if lanes == 1 { out[1] = op0[1]; }
    out
}

#[test]
fn wasm64_fma64_all_variants() {
    let Some(tools) = exec_tools() else {
        eprintln!("skipping wasm64_fma64_all_variants: llvm/wasm-ld/node unavailable");
        return;
    };
    struct Variant { name: &'static str, va: u64, expected: ExpectedFn }
    let (mut prog, mut variants) = (Program::new(), Vec::new());

    macro_rules! add_v {
        ($name:expr, $asm_fn:expr, $exp_fn:expr) => {{
            let va = CODE_BASE + (variants.len() as u64) * 0x100;
            prog = prog.asm(va, |a| { $asm_fn(a)?; a.ret() });
            variants.push(Variant { name: $name, va, expected: $exp_fn });
        }};
    }

    // 18 packed 128-bit xmm variants
    add_v!("vfmadd132pd_xmm", |a: &mut CodeAssembler| a.vfmadd132pd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 132, false, [false, false], 2));
    add_v!("vfmadd213pd_xmm", |a: &mut CodeAssembler| a.vfmadd213pd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 213, false, [false, false], 2));
    add_v!("vfmadd231pd_xmm", |a: &mut CodeAssembler| a.vfmadd231pd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 231, false, [false, false], 2));
    add_v!("vfmsub132pd_xmm", |a: &mut CodeAssembler| a.vfmsub132pd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 132, false, [true, true], 2));
    add_v!("vfmsub213pd_xmm", |a: &mut CodeAssembler| a.vfmsub213pd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 213, false, [true, true], 2));
    add_v!("vfmsub231pd_xmm", |a: &mut CodeAssembler| a.vfmsub231pd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 231, false, [true, true], 2));
    add_v!("vfnmadd132pd_xmm", |a: &mut CodeAssembler| a.vfnmadd132pd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 132, true, [false, false], 2));
    add_v!("vfnmadd213pd_xmm", |a: &mut CodeAssembler| a.vfnmadd213pd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 213, true, [false, false], 2));
    add_v!("vfnmadd231pd_xmm", |a: &mut CodeAssembler| a.vfnmadd231pd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 231, true, [false, false], 2));
    add_v!("vfnmsub132pd_xmm", |a: &mut CodeAssembler| a.vfnmsub132pd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 132, true, [true, true], 2));
    add_v!("vfnmsub213pd_xmm", |a: &mut CodeAssembler| a.vfnmsub213pd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 213, true, [true, true], 2));
    add_v!("vfnmsub231pd_xmm", |a: &mut CodeAssembler| a.vfnmsub231pd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 231, true, [true, true], 2));
    add_v!("vfmaddsub132pd_xmm", |a: &mut CodeAssembler| a.vfmaddsub132pd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 132, false, [true, false], 2));
    add_v!("vfmaddsub213pd_xmm", |a: &mut CodeAssembler| a.vfmaddsub213pd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 213, false, [true, false], 2));
    add_v!("vfmaddsub231pd_xmm", |a: &mut CodeAssembler| a.vfmaddsub231pd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 231, false, [true, false], 2));
    add_v!("vfmsubadd132pd_xmm", |a: &mut CodeAssembler| a.vfmsubadd132pd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 132, false, [false, true], 2));
    add_v!("vfmsubadd213pd_xmm", |a: &mut CodeAssembler| a.vfmsubadd213pd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 213, false, [false, true], 2));
    add_v!("vfmsubadd231pd_xmm", |a: &mut CodeAssembler| a.vfmsubadd231pd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 231, false, [false, true], 2));
    // 10 packed 256-bit ymm + alias variants
    add_v!("vfmadd132pd_ymm", |a: &mut CodeAssembler| a.vfmadd132pd(ymm0, ymm1, ymm2), |o0, o1, o2| fma_eval(o0, o1, o2, 132, false, [false, false], 4));
    add_v!("vfmadd213pd_ymm", |a: &mut CodeAssembler| a.vfmadd213pd(ymm0, ymm1, ymm2), |o0, o1, o2| fma_eval(o0, o1, o2, 213, false, [false, false], 4));
    add_v!("vfmadd231pd_ymm", |a: &mut CodeAssembler| a.vfmadd231pd(ymm0, ymm1, ymm2), |o0, o1, o2| fma_eval(o0, o1, o2, 231, false, [false, false], 4));
    add_v!("vfmsub213pd_ymm", |a: &mut CodeAssembler| a.vfmsub213pd(ymm0, ymm1, ymm2), |o0, o1, o2| fma_eval(o0, o1, o2, 213, false, [true, true], 4));
    add_v!("vfnmadd213pd_ymm", |a: &mut CodeAssembler| a.vfnmadd213pd(ymm0, ymm1, ymm2), |o0, o1, o2| fma_eval(o0, o1, o2, 213, true, [false, false], 4));
    add_v!("vfnmsub213pd_ymm", |a: &mut CodeAssembler| a.vfnmsub213pd(ymm0, ymm1, ymm2), |o0, o1, o2| fma_eval(o0, o1, o2, 213, true, [true, true], 4));
    add_v!("vfmaddsub213pd_ymm", |a: &mut CodeAssembler| a.vfmaddsub213pd(ymm0, ymm1, ymm2), |o0, o1, o2| fma_eval(o0, o1, o2, 213, false, [true, false], 4));
    add_v!("vfmsubadd231pd_ymm", |a: &mut CodeAssembler| a.vfmsubadd231pd(ymm0, ymm1, ymm2), |o0, o1, o2| fma_eval(o0, o1, o2, 231, false, [false, true], 4));
    add_v!("vfmadd213pd_ymm_alias0", |a: &mut CodeAssembler| a.vfmadd213pd(ymm0, ymm0, ymm2), |o0, _, o2| fma_eval(o0, o0, o2, 213, false, [false, false], 4));
    add_v!("vfmadd132pd_ymm_alias2", |a: &mut CodeAssembler| a.vfmadd132pd(ymm0, ymm1, ymm0), |o0, o1, _| fma_eval(o0, o1, o0, 132, false, [false, false], 4));
    // 12 scalar sd variants
    add_v!("vfmadd132sd", |a: &mut CodeAssembler| a.vfmadd132sd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 132, false, [false, false], 1));
    add_v!("vfmadd213sd", |a: &mut CodeAssembler| a.vfmadd213sd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 213, false, [false, false], 1));
    add_v!("vfmadd231sd", |a: &mut CodeAssembler| a.vfmadd231sd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 231, false, [false, false], 1));
    add_v!("vfmsub132sd", |a: &mut CodeAssembler| a.vfmsub132sd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 132, false, [true, true], 1));
    add_v!("vfmsub213sd", |a: &mut CodeAssembler| a.vfmsub213sd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 213, false, [true, true], 1));
    add_v!("vfmsub231sd", |a: &mut CodeAssembler| a.vfmsub231sd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 231, false, [true, true], 1));
    add_v!("vfnmadd132sd", |a: &mut CodeAssembler| a.vfnmadd132sd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 132, true, [false, false], 1));
    add_v!("vfnmadd213sd", |a: &mut CodeAssembler| a.vfnmadd213sd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 213, true, [false, false], 1));
    add_v!("vfnmadd231sd", |a: &mut CodeAssembler| a.vfnmadd231sd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 231, true, [false, false], 1));
    add_v!("vfnmsub132sd", |a: &mut CodeAssembler| a.vfnmsub132sd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 132, true, [true, true], 1));
    add_v!("vfnmsub213sd", |a: &mut CodeAssembler| a.vfnmsub213sd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 213, true, [true, true], 1));
    add_v!("vfnmsub231sd", |a: &mut CodeAssembler| a.vfnmsub231sd(xmm0, xmm1, xmm2), |o0, o1, o2| fma_eval(o0, o1, o2, 231, true, [true, true], 1));

    let funcs = prog.discover();
    let f_list: Vec<&cfg::Function> = funcs.values().collect();
    let built = build_wasm_module("fma64_variants", &f_list).expect("build variants wasm");

    let input_sets: [([f64; 4], [f64; 4], [f64; 4]); 4] = [
        ([1.3, -2.7, std::f64::consts::PI, -0.125], [2.5, 4.125, -std::f64::consts::E, 16.75], [-3.25, 11.1375, 8.539734222673566, 2.09375]),
        ([1.0 + f64::EPSILON, 1.0 + 2f64.powi(-27), -1.0 - f64::EPSILON, 1.5], [1.0 - f64::EPSILON, 1.0 + 2f64.powi(-26), 1.0 - f64::EPSILON, -1.5], [2f64.powi(53) + 2.0, -2f64.powi(53), 2f64.powi(53), 2.25]),
        ([1.75, 0.0, f64::from_bits(1), 2f64.powi(-480)], [-2.25, -0.0, 2.0, 2f64.powi(-480)], [3.9375, -0.0, f64::from_bits(1), -2f64.powi(-960)]),
        ([f64::MAX, f64::INFINITY, f64::NAN, -f64::MAX], [2.0, 0.0, 1.0, 2.0], [-f64::MAX, 1.0, 2.0, f64::MAX]),
    ];

    let mut job_bytes = Vec::with_capacity(variants.len() * input_sets.len() * 13 * 8);
    for v in &variants {
        for &(o0, o1, o2) in &input_sets {
            job_bytes.extend_from_slice(&v.va.to_le_bytes());
            for x in o0.iter().chain(o1.iter()).chain(o2.iter()) {
                job_bytes.extend_from_slice(&x.to_bits().to_le_bytes());
            }
        }
    }
    let (jobs_path, res_path) = (built.dir.join("jobs.bin"), built.dir.join("res.bin"));
    fs::write(&jobs_path, &job_bytes).unwrap();
    let script = built.dir.join("run_variants.mjs");
    fs::write(&script, format!(
        r#"import fs from 'fs';
const [wasmPath, jobsPath, resPath] = process.argv.slice(2);
const {{ instance }} = await WebAssembly.instantiate(fs.readFileSync(wasmPath), {{}});
const mem = new Uint8Array(instance.exports.memory.buffer);
const dv = new DataView(instance.exports.memory.buffer);
const jobs = fs.readFileSync(jobsPath);
const jdv = new DataView(jobs.buffer, jobs.byteOffset, jobs.byteLength);
const nJobs = jobs.byteLength / (13 * 8);
const out = Buffer.alloc(nJobs * 4 * 8);
const odv = new DataView(out.buffer, out.byteOffset, out.byteLength);
for (let i = 0; i < nJobs; i++) {{
  const base = i * 13 * 8;
  mem.fill(0, {STATE_ADDR}, {STATE_ADDR} + 1024);
  dv.setUint32({STATE_ADDR} + {STATE_MXCSR_OFFSET}, 0x1F80, true);
  dv.setBigUint64({STATE_ADDR} + {STATE_GPR_OFFSET} + {RSP} * 8, {STACK_TOP}n - 8n, true);
  for (let r = 0; r < 3; r++) {{
    const rb = base + (1 + r * 4) * 8;
    dv.setBigUint64({STATE_ADDR} + {STATE_XMM_OFFSET} + r * 16, jdv.getBigUint64(rb, true), true);
    dv.setBigUint64({STATE_ADDR} + {STATE_XMM_OFFSET} + r * 16 + 8, jdv.getBigUint64(rb + 8, true), true);
    dv.setBigUint64({STATE_ADDR} + {STATE_YMM_HI_OFFSET} + r * 16, jdv.getBigUint64(rb + 16, true), true);
    dv.setBigUint64({STATE_ADDR} + {STATE_YMM_HI_OFFSET} + r * 16 + 8, jdv.getBigUint64(rb + 24, true), true);
  }}
  instance.exports.run(jdv.getBigUint64(base, true), {STATE_ADDR}n);
  const ob = i * 4 * 8;
  odv.setBigUint64(ob, dv.getBigUint64({STATE_ADDR} + {STATE_XMM_OFFSET}, true), true);
  odv.setBigUint64(ob + 8, dv.getBigUint64({STATE_ADDR} + {STATE_XMM_OFFSET} + 8, true), true);
  odv.setBigUint64(ob + 16, dv.getBigUint64({STATE_ADDR} + {STATE_YMM_HI_OFFSET}, true), true);
  odv.setBigUint64(ob + 24, dv.getBigUint64({STATE_ADDR} + {STATE_YMM_HI_OFFSET} + 8, true), true);
}}
fs.writeFileSync(resPath, out);"#
    )).unwrap();

    let output = Command::new(&tools.node)
        .args([&script, &built.wasm, &jobs_path, &res_path])
        .output()
        .expect("run node variants");
    assert!(output.status.success(), "node failed:\n{}", String::from_utf8_lossy(&output.stderr));

    let res = fs::read(&res_path).unwrap();
    let mut job_idx = 0usize;
    for v in &variants {
        for (set_idx, &(o0, o1, o2)) in input_sets.iter().enumerate() {
            let exp = (v.expected)(o0, o1, o2);
            let base = job_idx * 4 * 8;
            for lane in 0..4 {
                let got = f64::from_le_bytes(res[base + lane * 8..base + (lane + 1) * 8].try_into().unwrap());
                assert_f64_bitexact(got, exp[lane], &format!("{} set#{set_idx} lane#{lane}", v.name));
            }
            job_idx += 1;
        }
    }
    assert_eq!(job_idx, variants.len() * input_sets.len());
}
