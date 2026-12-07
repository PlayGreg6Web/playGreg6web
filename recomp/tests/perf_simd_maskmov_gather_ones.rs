//! IR-shape, Wasm64 codegen, and Wasm64 Node execution (including page-boundary fault-safety)
//! tests for:
//! 1. Constant all-ones vector folding in `cast` (`vpcmpeq*` -> `known.xmms`/`ymmhs` -> `vblendv*`,
//!    `ptest`, `vmaskmov*`, `vgather*`).
//! 2. `vmaskmovps`/`vmaskmovpd`/`vpmaskmovd`/`vpmaskmovq` static all-ones (single 16-byte `v128`
//!    load/store per half, zero per-lane branches), static all-zeros (zero memory ops), and
//!    dynamic `bm == 0` / `bm == full_mask` fast paths + fault-safe per-lane partial fallback.
//! 3. `vgather*`/`vpgather*` static all-ones straight-line fast path (zero per-lane branches/phis,
//!    dead `dst` elision, inactive upper-lane zeroing on 128-bit `vgatherqps`/`vpgatherqd`, full
//!    256-bit mask zeroing) + partial dynamic mask lane preservation and fault-safety.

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
    STATE_MXCSR_OFFSET, STATE_SIZE, STATE_XMM_OFFSET, STATE_YMM_HI_OFFSET, function_symbol,
    lift_function, lift_module_with,
};

const RAX: usize = 0;
const RCX: usize = 1;
const RDX: usize = 2;
const RSP: usize = 4;
const R8: usize = 8;

const STATE_ADDR: u64 = 0x10_0000;
const STACK_TOP: u64 = 0x17_0000;
const DATA_ADDR: u64 = 0x18_0000;
const CODE_BASE: u64 = 0x30_0000;
const GUEST_BASE: u64 = 0x80_0000;
const WINDOW_BASE: u64 = 0x400_0000;
const WINDOW_SLOTS: u64 = 8;
const WINDOW_SIZE: u64 = WINDOW_SLOTS * SLOT_BYTES;
const MEMORY_BYTES: u64 = 16 << 20;

static UNIQUE_ID: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(tag: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = UNIQUE_ID.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!(
        "pg6_r6_{tag}_{}_{stamp}_{seq}",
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

fn body_after_entry(ir: &str) -> &str {
    ir.split("bb_1000:")
        .nth(1)
        .unwrap_or_else(|| panic!("missing bb_1000 in IR:\n{ir}"))
}

// ================================================================================================
// 1. All-Ones Constant Vector Folding (`cast` / `known.xmms` / `known.ymmhs`)
// ================================================================================================

#[test]
fn all_ones_folding_through_cast_known_blendv_and_ptest_ir() {
    // `vpcmpeqd xmm1, xmm1, xmm1` -> folds `<4 x i32> -1` to `<2 x i64> -1` in `known.xmms[1]`,
    // propagates through `vmovaps`, and casts back to `<4 x i32> -1` for `vblendvps` with zero
    // bitcasts and zero reloads of `%xmm1`.
    let ir_blend = lift_ir(|a| {
        a.vpcmpeqd(xmm1, xmm1, xmm1)?;
        a.vmovaps(xmm2, xmm1)?;
        a.vblendvps(xmm0, xmm3, xmm4, xmm1)?;
        a.ret()
    });
    let body = body_after_entry(&ir_blend);
    assert!(
        !body.contains("bitcast <4 x i32> <i32 -1"),
        "vpcmpeqd all-ones should fold cast <4 x i32> -> <2 x i64>:\n{ir_blend}"
    );
    assert!(
        !body.contains("bitcast <2 x i64> <i64 -1"),
        "vblendvps all-ones should fold cast <2 x i64> -> <4 x i32>:\n{ir_blend}"
    );
    assert!(
        body.contains("store <2 x i64> <i64 -1, i64 -1>, ptr %state.xmm1")
            || body.contains("store <2 x i64> <i64 -1, i64 -1>, ptr %xmm1"),
        "known.xmms[1] should receive folded <2 x i64> -1:\n{ir_blend}"
    );
    assert!(
        body.contains("store <2 x i64> <i64 -1, i64 -1>, ptr %state.xmm2")
            || body.contains("store <2 x i64> <i64 -1, i64 -1>, ptr %xmm2"),
        "vmovaps should forward folded <2 x i64> -1 from known.xmms[1]:\n{ir_blend}"
    );
    assert!(
        !body.contains("load <2 x i64>, ptr %xmm1"),
        "known.xmms[1] forwarding must avoid reloading %xmm1:\n{ir_blend}"
    );
    assert!(
        body.contains(
            "ashr <4 x i32> <i32 -1, i32 -1, i32 -1, i32 -1>, <i32 31, i32 31, i32 31, i32 31>"
        ),
        "vblendvps should receive folded <4 x i32> -1 mask:\n{ir_blend}"
    );

    // Byte-element `vpcmpeqb` -> `vpblendvb` folds `<16 x i8> -1` <-> `<2 x i64> -1`.
    let ir_byte = lift_ir(|a| {
        a.vpcmpeqb(xmm1, xmm1, xmm1)?;
        a.vpblendvb(xmm0, xmm2, xmm3, xmm1)?;
        a.ret()
    });
    let body_b = body_after_entry(&ir_byte);
    assert!(
        !body_b.contains("bitcast <16 x i8> <i8 -1"),
        "vpcmpeqb all-ones should fold cast <16 x i8> -> <2 x i64>:\n{ir_byte}"
    );
    assert!(
        !body_b.contains("bitcast <2 x i64> <i64 -1"),
        "vpblendvb all-ones should fold cast <2 x i64> -> <16 x i8>:\n{ir_byte}"
    );
    assert!(
        body_b.contains("ashr <16 x i8> <i8 -1,"),
        "vpblendvb should receive folded <16 x i8> -1 mask:\n{ir_byte}"
    );

    // Word-element `vpcmpeqw` -> `ptest` forwards `<2 x i64> -1` directly into `ptest`.
    let ir_ptest = lift_ir(|a| {
        a.vpcmpeqw(xmm1, xmm1, xmm1)?;
        a.ptest(xmm0, xmm1)?;
        a.setz(al)?;
        a.setc(dl)?;
        a.ret()
    });
    let body_p = body_after_entry(&ir_ptest);
    assert!(
        !body_p.contains("bitcast <8 x i16> <i16 -1"),
        "vpcmpeqw all-ones should fold cast <8 x i16> -> <2 x i64>:\n{ir_ptest}"
    );
    assert!(
        !body_p.contains("load <2 x i64>, ptr %xmm1"),
        "ptest should read <i64 -1, i64 -1> from known.xmms[1] without reload:\n{ir_ptest}"
    );
    assert!(
        body_p.contains("<i64 -1, i64 -1>"),
        "ptest should directly consume <i64 -1, i64 -1>:\n{ir_ptest}"
    );

    // 256-bit `vpcmpeqd ymm1, ymm1, ymm1` -> folds both `known.xmms[1]` and `known.ymmhs[1]`.
    let ir_256 = lift_ir(|a| {
        a.vpcmpeqd(ymm1, ymm1, ymm1)?;
        a.vblendvpd(ymm0, ymm2, ymm3, ymm1)?;
        a.ret()
    });
    let body_256 = body_after_entry(&ir_256);
    assert!(
        !body_256.contains("bitcast <4 x i32> <i32 -1"),
        "256-bit vpcmpeqd should fold both halves without bitcast:\n{ir_256}"
    );
    assert!(
        (body_256.contains("store <2 x i64> <i64 -1, i64 -1>, ptr %state.xmm1")
            || body_256.contains("store <2 x i64> <i64 -1, i64 -1>, ptr %xmm1"))
            && (body_256.contains("store <2 x i64> <i64 -1, i64 -1>, ptr %state.ymmh1")
                || body_256.contains("store <2 x i64> <i64 -1, i64 -1>, ptr %ymmh1")),
        "both xmm1 and ymmh1 should store folded <i64 -1, i64 -1>:\n{ir_256}"
    );
    assert!(
        !body_256.contains("load <2 x i64>, ptr %xmm1")
            && !body_256.contains("load <2 x i64>, ptr %ymmh1"),
        "vblendvpd should forward both halves from known without reload:\n{ir_256}"
    );
}

// ================================================================================================
// 2. `vmaskmovps`/`vmaskmovpd`/`vpmaskmovd`/`vpmaskmovq` IR Fast Paths
// ================================================================================================

#[test]
fn vmaskmov_static_all_ones_and_all_zeros_ir() {
    // 128-bit load static all-ones: 1x 16-byte `load <4 x i32>`, zero per-lane branches or bitmask.
    let ir_l128_all = lift_ir(|a| {
        a.vpcmpeqd(xmm1, xmm1, xmm1)?;
        a.vmaskmovps(xmm0, xmm1, xmmword_ptr(rcx))?;
        a.ret()
    });
    let b = body_after_entry(&ir_l128_all);
    assert!(
        !b.contains("mact") && !b.contains("mm_nz") && !b.contains("@llvm.wasm.bitmask"),
        "128-bit all-ones vmaskmovps load must emit zero branches/bitmask:\n{ir_l128_all}"
    );
    assert_eq!(
        b.matches("load <4 x i32>").count(),
        1,
        "128-bit all-ones vmaskmovps load must emit 1x 16-byte load:\n{ir_l128_all}"
    );

    // 128-bit store static all-ones: 1x 16-byte `store <4 x i32>`, zero branches.
    let ir_s128_all = lift_ir(|a| {
        a.vpcmpeqd(xmm1, xmm1, xmm1)?;
        a.vpmaskmovd(xmmword_ptr(rcx), xmm1, xmm2)?;
        a.ret()
    });
    let b = body_after_entry(&ir_s128_all);
    assert!(
        !b.contains("mact") && !b.contains("mm_nz") && !b.contains("@llvm.wasm.bitmask"),
        "128-bit all-ones vpmaskmovd store must emit zero branches/bitmask:\n{ir_s128_all}"
    );
    assert_eq!(
        b.matches("store <4 x i32>").count(),
        1,
        "128-bit all-ones vpmaskmovd store must emit 1x 16-byte store:\n{ir_s128_all}"
    );

    // 256-bit load static all-ones: 2x 16-byte `load <4 x i32>`, zero branches.
    let ir_l256_all = lift_ir(|a| {
        a.vpcmpeqd(ymm1, ymm1, ymm1)?;
        a.vmaskmovps(ymm0, ymm1, ymmword_ptr(rcx))?;
        a.ret()
    });
    let b = body_after_entry(&ir_l256_all);
    assert!(
        !b.contains("mact") && !b.contains("mm_nz") && !b.contains("@llvm.wasm.bitmask"),
        "256-bit all-ones vmaskmovps load must emit zero branches/bitmask:\n{ir_l256_all}"
    );
    assert_eq!(
        b.matches("load <4 x i32>").count(),
        2,
        "256-bit all-ones vmaskmovps load must emit 2x 16-byte loads:\n{ir_l256_all}"
    );

    // 256-bit store static all-ones (`vpmaskmovq`): 2x 16-byte `store <2 x i64>`, zero branches.
    let ir_s256_all = lift_ir(|a| {
        a.vpcmpeqq(ymm1, ymm1, ymm1)?;
        a.vpmaskmovq(ymmword_ptr(rcx), ymm1, ymm2)?;
        a.ret()
    });
    let b = body_after_entry(&ir_s256_all);
    assert!(
        !b.contains("mact") && !b.contains("mm_nz") && !b.contains("@llvm.wasm.bitmask"),
        "256-bit all-ones vpmaskmovq store must emit zero branches/bitmask:\n{ir_s256_all}"
    );
    assert_eq!(
        b.matches("store <2 x i64> %t").count(),
        2,
        "256-bit all-ones vpmaskmovq store must emit 2x 16-byte guest stores:\n{ir_s256_all}"
    );

    // Mixed 256-bit static (VEX-128 `vpcmpeqd xmm1, xmm1, xmm1` -> lo=AllOnes, hi=Zero):
    // exactly 1x 16-byte load for lo half, zero memory ops + `zeroinitializer` for hi half.
    let ir_mixed = lift_ir(|a| {
        a.vpcmpeqd(xmm1, xmm1, xmm1)?;
        a.vmaskmovps(ymm0, ymm1, ymmword_ptr(rcx))?;
        a.ret()
    });
    let b = body_after_entry(&ir_mixed);
    assert!(
        !b.contains("mact") && !b.contains("mm_nz") && !b.contains("@llvm.wasm.bitmask"),
        "mixed static all-ones/zero 256-bit vmaskmovps must emit zero branches:\n{ir_mixed}"
    );
    assert_eq!(
        b.matches("load <4 x i32>").count(),
        1,
        "mixed static all-ones/zero 256-bit vmaskmovps must load only the lo half:\n{ir_mixed}"
    );
    assert!(
        b.contains("store <2 x i64> zeroinitializer, ptr %state.ymmh0")
            || b.contains("store <2 x i64> zeroinitializer, ptr %ymmh0"),
        "mixed static all-ones/zero 256-bit vmaskmovps must zero hi half:\n{ir_mixed}"
    );

    // Static all-zeros loads & stores (128-bit & 256-bit): ZERO guest memory ops!
    let ir_zero_l = lift_ir(|a| {
        a.vpxor(ymm1, ymm1, ymm1)?;
        a.vpmaskmovd(ymm0, ymm1, ymmword_ptr(rcx))?;
        a.ret()
    });
    let b = body_after_entry(&ir_zero_l);
    assert!(
        !b.contains("inttoptr") && !b.contains("mact") && !b.contains("@llvm.wasm.bitmask"),
        "all-zero vpmaskmovd load must emit zero guest memory accesses:\n{ir_zero_l}"
    );
    assert!(
        b.contains("store <2 x i64> zeroinitializer, ptr %state.xmm0")
            || b.contains("store <2 x i64> zeroinitializer, ptr %xmm0"),
        "all-zero vpmaskmovd load must produce zeroinitializer:\n{ir_zero_l}"
    );

    let ir_zero_s = lift_ir(|a| {
        a.vpxor(xmm1, xmm1, xmm1)?;
        a.vmaskmovpd(xmmword_ptr(rcx), xmm1, xmm2)?;
        a.ret()
    });
    let b = body_after_entry(&ir_zero_s);
    assert!(
        !b.contains("inttoptr") && !b.contains("mact") && !b.contains("@llvm.wasm.bitmask"),
        "all-zero vmaskmovpd store must emit zero guest memory accesses:\n{ir_zero_s}"
    );
}

#[test]
fn vmaskmov_dynamic_fast_paths_across_memory_models_ir() {
    let models = [
        MemoryModel::Base(GuestBase::Symbol),
        MemoryModel::Windowed(Window {
            flat: GuestBase::Symbol,
            base: WINDOW_BASE,
            size: WINDOW_SIZE,
            check: WindowCheck::Branch,
            stack_flat: true,
            contiguous_runs: false,
        }),
        MemoryModel::PageTable {
            pages: 1024,
            stack: None,
            contiguous_runs: false,
        },
    ];
    for model in models {
        let ir = lift_mod_ir(model, |a| {
            a.vmaskmovps(ymm0, ymm1, ymmword_ptr(rcx))?;
            a.vpmaskmovq(ymmword_ptr(rdx), ymm2, ymm3)?;
            a.ret()
        });
        assert!(ir.contains("@llvm.wasm.bitmask.v4i32("), "{model:?}:\n{ir}");
        assert!(ir.contains("@llvm.wasm.bitmask.v2i64("), "{model:?}:\n{ir}");
        assert!(ir.contains("icmp eq i32"), "{model:?}:\n{ir}");
        assert!(
            ir.contains(", 0\n") && ir.contains(", 15\n") && ir.contains(", 3\n"),
            "dynamic vmaskmov must check bm == 0 and bm == full_mask (15 for I32, 3 for I64):\n{ir}"
        );
        assert!(ir.contains("mm_full"), "{model:?}:\n{ir}");
        assert!(ir.contains("mm_part"), "{model:?}:\n{ir}");
        assert!(ir.contains("mm_done"), "{model:?}:\n{ir}");
        assert!(ir.contains("load <4 x i32>"), "{model:?}:\n{ir}");
        assert!(ir.contains("store <2 x i64>"), "{model:?}:\n{ir}");
        assert!(
            !ir.contains("<8 x i32>") && !ir.contains("<4 x i64>"),
            "256-bit vmaskmov must stay 128-bit per half:\n{ir}"
        );
    }
}

// ================================================================================================
// 3. `vgather*` / `vpgather*` Static All-Ones & Dynamic IR Verification
// ================================================================================================

#[test]
fn vgather_static_all_ones_straight_line_and_dynamic_ir() {
    // 128-bit `vgatherdps` with `vpcmpeqd`: 4 straight-line i32 loads, zero branch diamonds/phis,
    // no `@llvm.wasm.bitmask`, no `dst` reload, and full 256-bit mask zeroed.
    let ir_dps128 = lift_ir(|a| {
        a.vpcmpeqd(xmm2, xmm2, xmm2)?;
        a.vgatherdps_3(xmm0, dword_ptr(rax + xmm1 * 4), xmm2)?;
        a.ret()
    });
    let b = body_after_entry(&ir_dps128);
    assert!(
        !b.contains("gact")
            && !b.contains("gcont")
            && !b.contains("phi ")
            && !b.contains("@llvm.wasm.bitmask"),
        "all-ones vgatherdps 128-bit must emit straight-line loads without branches/phis:\n{ir_dps128}"
    );
    assert_eq!(
        b.matches("load i32,").count(),
        4,
        "128-bit vgatherdps must emit 4 straight-line i32 loads:\n{ir_dps128}"
    );
    assert!(
        !b.contains("load <2 x i64>, ptr %xmm0"),
        "all-ones vgatherdps must not read dead dst xmm0 in body:\n{ir_dps128}"
    );
    assert!(
        b.contains("store <2 x i64> zeroinitializer, ptr %xmm2")
            || b.contains("store <2 x i64> zeroinitializer, ptr %state.xmm2"),
        "vgatherdps must zero mask xmm2:\n{ir_dps128}"
    );

    // 256-bit `vpgatherdd` with `vpcmpeqd`: 8 straight-line i32 loads, zero branch diamonds/phis.
    let ir_dd256 = lift_ir(|a| {
        a.vpcmpeqd(ymm2, ymm2, ymm2)?;
        a.vpgatherdd_3(ymm0, dword_ptr(rax + ymm1 * 4), ymm2)?;
        a.ret()
    });
    let b = body_after_entry(&ir_dd256);
    assert!(
        !b.contains("gact")
            && !b.contains("gcont")
            && !b.contains("phi ")
            && !b.contains("@llvm.wasm.bitmask"),
        "all-ones 256-bit vpgatherdd must emit straight-line loads without branches/phis:\n{ir_dd256}"
    );
    assert_eq!(
        b.matches("load i32,").count(),
        8,
        "256-bit vpgatherdd must emit 8 straight-line i32 loads:\n{ir_dd256}"
    );

    // 128-bit `vgatherqps`: only 2 active lanes -> must start from `zeroinitializer` so upper
    // lanes 2..3 are zeroed, with zero branches/phis and 2 straight-line loads.
    let ir_qps128 = lift_ir(|a| {
        a.vpcmpeqd(xmm2, xmm2, xmm2)?;
        a.vgatherqps_3(xmm0, dword_ptr(rax + xmm1 * 4), xmm2)?;
        a.ret()
    });
    let b = body_after_entry(&ir_qps128);
    assert!(
        !b.contains("gact")
            && !b.contains("gcont")
            && !b.contains("phi ")
            && !b.contains("@llvm.wasm.bitmask"),
        "all-ones 128-bit vgatherqps must emit straight-line loads without branches/phis:\n{ir_qps128}"
    );
    assert_eq!(
        b.matches("load i32,").count(),
        2,
        "128-bit vgatherqps must emit 2 straight-line i32 loads:\n{ir_qps128}"
    );
    assert!(
        b.contains("insertelement <4 x i32> zeroinitializer, i32 "),
        "128-bit vgatherqps must zero inactive upper lanes 2..3:\n{ir_qps128}"
    );

    // 256-bit `vgatherqpd`: 4 straight-line i64 loads, zero branches/phis.
    let ir_qpd256 = lift_ir(|a| {
        a.vpcmpeqq(ymm2, ymm2, ymm2)?;
        a.vgatherqpd_3(ymm0, qword_ptr(rax + ymm1 * 8), ymm2)?;
        a.ret()
    });
    let b = body_after_entry(&ir_qpd256);
    assert!(
        !b.contains("gact")
            && !b.contains("gcont")
            && !b.contains("phi ")
            && !b.contains("@llvm.wasm.bitmask"),
        "all-ones 256-bit vgatherqpd must emit straight-line loads without branches/phis:\n{ir_qpd256}"
    );
    assert_eq!(
        b.matches("load i64, ptr %t").count(),
        4,
        "256-bit vgatherqpd must emit 4 straight-line guest i64 loads:\n{ir_qpd256}"
    );

    // Partial dynamic mask: must still use `@llvm.wasm.bitmask` + per-lane `gact`/`gcont` + `phi`.
    let ir_dyn = lift_ir(|a| {
        a.vgatherdps_3(xmm0, dword_ptr(rax + xmm1 * 4), xmm2)?;
        a.ret()
    });
    let b = body_after_entry(&ir_dyn);
    assert!(
        b.contains("@llvm.wasm.bitmask.v4i32(")
            && b.contains("gact")
            && b.contains("gcont")
            && b.contains("phi i32"),
        "dynamic vgatherdps must preserve per-lane fault-safe diamonds and phis:\n{ir_dyn}"
    );

    // Overlapping registers (`dst == mask`) after `vpcmpeqd` MUST still raise `#UD` (`@__playgta6_trap`).
    let f_ud = asm_fn(0x1000, |a| {
        a.vpcmpeqd(xmm2, xmm2, xmm2)?;
        a.vgatherdps_3(xmm2, dword_ptr(rax + xmm1 * 4), xmm2)?;
        a.ret()
    });
    let lifted_ud = lift_function(&f_ud).expect("lifts with trap");
    assert!(
        lifted_ud.ir.contains("@__playgta6_trap") || !lifted_ud.unsupported.is_empty(),
        "overlapping-register gather must remain rejected (#UD):\n{}",
        lifted_ud.ir
    );
}

// ================================================================================================
// 4. End-to-End Wasm64 + Node Execution & Page-Boundary Fault-Safety Verification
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

fn harness_ir(entries: &[u64], model: MemoryModel, mapped_pages: &[u64]) -> String {
    let mut ir = String::new();
    let _ = writeln!(ir, "target triple = \"wasm64-unknown-unknown\"");
    let _ = writeln!(ir, "@{GUEST_BASE_SYMBOL} = global i64 {GUEST_BASE}, align 8");
    let _ = writeln!(
        ir,
        "@__pg6_scratch = internal global [64 x i8] zeroinitializer, align 16"
    );
    if let MemoryModel::PageTable { pages, .. } = model {
        let mut deltas = vec![GUEST_WINDOW_TRAP_DELTA; (pages + 1) as usize];
        for &p in mapped_pages {
            if p < pages {
                deltas[p as usize] = GUEST_BASE;
            }
        }
        let entries_s: Vec<String> = deltas.iter().map(|d| format!("i64 {}", *d as i64)).collect();
        let _ = writeln!(
            ir,
            "@{PAGE_TABLE_SYMBOL} = global [{} x i64] [{}], align 8",
            pages + 1,
            entries_s.join(", ")
        );
    } else if matches!(model, MemoryModel::Windowed(_)) {
        let deltas = vec![format!("i64 {}", GUEST_WINDOW_TRAP_DELTA as i64); WINDOW_SLOTS as usize];
        let _ = writeln!(
            ir,
            "@{WINDOW_TABLE_SYMBOL} = global [{} x i64] [{}], align 8",
            WINDOW_SLOTS,
            deltas.join(", ")
        );
        let _ = writeln!(
            ir,
            "@{WINDOW_DIRTY_SYMBOL} = global [{} x i8] zeroinitializer, align 1",
            WINDOW_SLOTS + 1
        );
    }

    for &va in entries {
        let _ = writeln!(ir, "declare void @{}(ptr noundef)", function_symbol(va));
    }

    let _ = writeln!(
        ir,
        "define void @__playgta6_indirect_call(ptr %s, i64 %t) #0 {{ unreachable }}\n\
         define void @__playgta6_unimplemented(ptr %s, i64 %va) #0 {{ unreachable }}\n\
         define void @__playgta6_divide_error(ptr %s, i64 %va) #0 {{ unreachable }}\n\
         define void @__playgta6_trap(ptr %s, i64 %va) #0 {{ unreachable }}\n\
         define ptr @__playgta6_guest_scratch() #0 {{ ret ptr @__pg6_scratch }}"
    );

    if let MemoryModel::PageTable { pages, .. } = model {
        let _ = writeln!(
            ir,
            "define internal i64 @__pg6_xlate(i64 %va) #0 {{\n\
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
    } else {
        let _ = writeln!(
            ir,
            "define internal i64 @__pg6_xlate(i64 %va) #0 {{\n\
             entry:\n\
             \x20 %fb = load i64, ptr @{GUEST_BASE_SYMBOL}, align 8\n\
             \x20 %h = add i64 %va, %fb\n\
             \x20 ret i64 %h\n\
             }}"
        );
    }

    let _ = writeln!(
        ir,
        "define ptr @__playgta6_guest_read(i64 %va, i64 %n) #0 {{\n\
         entry:\n\
         \x20 br label %loop\n\
         loop:\n\
         \x20 %i = phi i64 [ 0, %entry ], [ %ni, %loop ]\n\
         \x20 %a = add i64 %va, %i\n\
         \x20 %h = call i64 @__pg6_xlate(i64 %a)\n\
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
         \x20 %h = call i64 @__pg6_xlate(i64 %a)\n\
         \x20 %dp = inttoptr i64 %h to ptr\n\
         \x20 store i8 %b, ptr %dp, align 1\n\
         \x20 %ni = add i64 %i, 1\n\
         \x20 %more = icmp ult i64 %ni, %n\n\
         \x20 br i1 %more, label %loop, label %done\n\
         done:\n\
         \x20 ret void\n\
         }}"
    );

    let _ = writeln!(
        ir,
        "define void @run(i64 %va, ptr %state) #0 {{\nentry:\n  switch i64 %va, label %bad ["
    );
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
    let _ = writeln!(
        ir,
        "bad:\n  unreachable\n}}\n\
         attributes #0 = {{ \"target-features\"=\"+simd128,+bulk-memory\" }}"
    );
    ir
}

struct WasmCase {
    entry: u64,
    regs: [u64; 16],
    xmms: [[u8; 16]; 16],
    ymms_hi: [[u8; 16]; 16],
    mem: Vec<(u64, Vec<u8>)>,
    reads: Vec<(u64, usize)>,
}

impl WasmCase {
    fn new(entry: u64) -> Self {
        let mut regs = [0u64; 16];
        regs[RSP] = STACK_TOP - 8;
        Self {
            entry,
            regs,
            xmms: [[0u8; 16]; 16],
            ymms_hi: [[0u8; 16]; 16],
            mem: Vec::new(),
            reads: Vec::new(),
        }
    }
}

struct WasmOutcome {
    error: String,
    xmms: [[u8; 16]; 16],
    ymms_hi: [[u8; 16]; 16],
    mem: Vec<Vec<u8>>,
}

fn run_wasm_module(
    tag: &str,
    funcs: &[&cfg::Function],
    model: MemoryModel,
    mapped_pages: &[u64],
    cases: &[WasmCase],
) -> Option<Vec<WasmOutcome>> {
    let tools = exec_tools()?;
    let module = lift_module_with(funcs.iter().copied(), model).expect("lift_module_with");
    for f in &module.functions {
        assert!(f.unsupported.is_empty(), "{tag}: {:?}", f.unsupported);
    }
    let entries: Vec<u64> = module.functions.iter().map(|f| f.entry).collect();
    let dir = unique_temp_dir(tag);
    let guest_ll = dir.join("guest.ll");
    let guest_o = dir.join("guest.o");
    let harness_ll = dir.join("harness.ll");
    let harness_o = dir.join("harness.o");
    let wasm = dir.join("out.wasm");
    let spec_path = dir.join("spec.json");
    let runner_path = dir.join("run.mjs");

    fs::write(&guest_ll, &module.ir).expect("write guest.ll");
    fs::write(&harness_ll, harness_ir(&entries, model, mapped_pages)).expect("write harness.ll");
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
    .arg(&guest_o)
    .arg(&harness_o)
    .arg("-o")
    .arg(&wasm);
    let link_out = cmd.output().expect("link wasm64");
    assert!(
        link_out.status.success(),
        "{tag}: wasm-ld failed:\n{}",
        String::from_utf8_lossy(&link_out.stderr)
    );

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
        spec.push_str("],\"xmms\":[");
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
        spec.push_str("],\"ymmsHi\":[");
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
        spec.push_str("],\"mem\":[");
        for (mi, (va, data)) in c.mem.iter().enumerate() {
            if mi > 0 {
                spec.push(',');
            }
            let _ = write!(spec, "{{\"va\":\"{va}\",\"bytes\":[");
            for (bi, &b) in data.iter().enumerate() {
                if bi > 0 {
                    spec.push(',');
                }
                let _ = write!(spec, "{b}");
            }
            spec.push_str("]}");
        }
        spec.push_str("],\"reads\":[");
        for (ri, (va, len)) in c.reads.iter().enumerate() {
            if ri > 0 {
                spec.push(',');
            }
            let _ = write!(spec, "[\"{va}\",{len}]");
        }
        spec.push_str("]}");
    }
    spec.push_str("]}");
    fs::write(&spec_path, &spec).expect("write spec.json");

    let runner_js = format!(
        r#"import fs from 'node:fs';
const wasmBytes = fs.readFileSync(process.argv[2]);
const spec = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const {{ instance }} = await WebAssembly.instantiate(wasmBytes, {{}});
const mem = instance.exports.memory;
const run = instance.exports.run;
const STATE = {STATE_ADDR};
const GPR = STATE + {STATE_GPR_OFFSET};
const FLAGS = STATE + {STATE_FLAGS_OFFSET};
const XMM = STATE + {STATE_XMM_OFFSET};
const YMMH = STATE + {STATE_YMM_HI_OFFSET};
const MXCSR = STATE + {STATE_MXCSR_OFFSET};
const GBASE = {GUEST_BASE}n;
const results = [];
for (const c of spec.cases) {{
  const u8 = new Uint8Array(mem.buffer);
  const dv = new DataView(mem.buffer);
  u8.fill(0, STATE, STATE + {STATE_SIZE});
  dv.setUint32(MXCSR, 0x1F80, true);
  for (let i = 0; i < 16; i++) dv.setBigUint64(GPR + i * 8, BigInt(c.regs[i]), true);
  for (let i = 0; i < 16; i++) {{
    u8.set(c.xmms[i], XMM + i * 16);
    u8.set(c.ymmsHi[i], YMMH + i * 16);
  }}
  for (const m of c.mem) {{
    const host = Number(BigInt(m.va) + GBASE);
    u8.set(m.bytes, host);
  }}
  let error = '';
  try {{
    run(BigInt(c.entry), BigInt(STATE));
  }} catch (e) {{
    error = String(e && e.message ? e.message : e).replace(/[\t\r\n]+/g, ' ');
  }}
  const hex = (slice) => Array.from(slice, (b) => b.toString(16).padStart(2, '0')).join('');
  const xmmsHex = hex(u8.slice(XMM, XMM + 16 * 16));
  const ymmsHex = hex(u8.slice(YMMH, YMMH + 16 * 16));
  const memHex = c.reads.map(([va, len]) => {{
    const host = Number(BigInt(va) + GBASE);
    return hex(u8.slice(host, host + len));
  }}).join(',');
  results.push(`${{error}}\t${{xmmsHex}}\t${{ymmsHex}}\t${{memHex}}`);
}}
process.stdout.write(results.join('\n'));
"#
    );
    fs::write(&runner_path, runner_js).expect("write run.mjs");

    let node_out = Command::new(&tools.node)
        .arg(&runner_path)
        .arg(&wasm)
        .arg(&spec_path)
        .output()
        .expect("run node");
    let _ = fs::remove_dir_all(&dir);
    assert!(
        node_out.status.success(),
        "{tag}: node failed:\n{}",
        String::from_utf8_lossy(&node_out.stderr)
    );
    let stdout = String::from_utf8(node_out.stdout).expect("utf8");
    Some(parse_outcomes(&stdout))
}

fn parse_hex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0, "odd hex length: {s}");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex byte"))
        .collect()
}

fn parse_outcomes(stdout: &str) -> Vec<WasmOutcome> {
    stdout
        .lines()
        .map(|line| {
            let mut parts = line.split('\t');
            let error = parts.next().unwrap_or("").to_string();
            let xmms_raw = parse_hex(parts.next().expect("xmms hex"));
            let ymms_raw = parse_hex(parts.next().expect("ymms hex"));
            let mem_part = parts.next().unwrap_or("");
            let mut xmms = [[0u8; 16]; 16];
            let mut ymms_hi = [[0u8; 16]; 16];
            for i in 0..16 {
                xmms[i].copy_from_slice(&xmms_raw[i * 16..(i + 1) * 16]);
                ymms_hi[i].copy_from_slice(&ymms_raw[i * 16..(i + 1) * 16]);
            }
            let mem = if mem_part.is_empty() {
                Vec::new()
            } else {
                mem_part.split(',').map(parse_hex).collect()
            };
            WasmOutcome {
                error,
                xmms,
                ymms_hi,
                mem,
            }
        })
        .collect()
}

fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i32_bytes(vals: &[i32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u64_bytes(vals: &[u64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i64_bytes(vals: &[i64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn wasm64_exec_vmaskmov_vgather_and_fault_safety() {
    if exec_tools().is_none() {
        eprintln!("skipping wasm64_exec_vmaskmov_vgather_and_fault_safety (LLVM/node unavailable)");
        return;
    }

    let f_mm_static_load = CODE_BASE;
    let f_mm_static_store = CODE_BASE + 0x100;
    let f_mm_static_zero = CODE_BASE + 0x200;
    let f_mm_dyn_load256 = CODE_BASE + 0x300;
    let f_mm_dyn_store256 = CODE_BASE + 0x400;
    let f_gather_all_dps = CODE_BASE + 0x500;
    let f_gather_all_qps128 = CODE_BASE + 0x600;
    let f_gather_all_qpd256 = CODE_BASE + 0x700;
    let f_gather_dyn_dps = CODE_BASE + 0x800;

    let prog = Program::new()
        .asm(f_mm_static_load, |a| {
            a.vpcmpeqd(ymm1, ymm1, ymm1)?;
            a.vmaskmovps(ymm0, ymm1, ymmword_ptr(rcx))?;
            a.ret()
        })
        .asm(f_mm_static_store, |a| {
            a.vpcmpeqd(ymm1, ymm1, ymm1)?;
            a.vpmaskmovd(ymmword_ptr(rcx), ymm1, ymm2)?;
            a.ret()
        })
        .asm(f_mm_static_zero, |a| {
            a.vpxor(ymm1, ymm1, ymm1)?;
            a.vmaskmovps(ymm0, ymm1, ymmword_ptr(rcx))?;
            a.vpmaskmovd(ymmword_ptr(rdx), ymm1, ymm2)?;
            a.ret()
        })
        .asm(f_mm_dyn_load256, |a| {
            // Tests dst == mask aliasing as well as all-zero, all-ones, and partial masks.
            a.vmaskmovps(ymm1, ymm1, ymmword_ptr(rcx))?;
            a.ret()
        })
        .asm(f_mm_dyn_store256, |a| {
            a.vpmaskmovd(ymmword_ptr(rcx), ymm1, ymm2)?;
            a.ret()
        })
        .asm(f_gather_all_dps, |a| {
            a.vpcmpeqd(ymm2, ymm2, ymm2)?;
            a.vpgatherdd_3(ymm0, dword_ptr(rax + ymm1 * 4), ymm2)?;
            a.ret()
        })
        .asm(f_gather_all_qps128, |a| {
            a.vpcmpeqd(xmm2, xmm2, xmm2)?;
            a.vgatherqps_3(xmm0, dword_ptr(rax + xmm1 * 4), xmm2)?;
            a.ret()
        })
        .asm(f_gather_all_qpd256, |a| {
            a.vpcmpeqq(ymm2, ymm2, ymm2)?;
            a.vgatherqpd_3(ymm0, qword_ptr(rax + ymm1 * 8), ymm2)?;
            a.ret()
        })
        .asm(f_gather_dyn_dps, |a| {
            a.vgatherdps_3(xmm0, dword_ptr(rax + xmm1 * 4), xmm2)?;
            a.ret()
        });

    let funcs_map = prog.discover();
    let funcs: Vec<&cfg::Function> = funcs_map.values().collect();

    // PageTable model: map ONLY stack page (0x16 = 0x16_0000..0x17_0000) and DATA_ADDR page
    // (0x18 = 0x18_0000..0x19_0000). Page 0x0 and page 0x19 (0x19_0000..) are UNMAPPED and trap!
    let mapped_pages = [0x16u64, 0x18u64];
    let unmapped_va = 0x19_0000u64;
    let boundary_va = unmapped_va - 8; // lanes 0..1 mapped, lanes 2..7 UNMAPPED!

    // Case 0: static all-ones 256-bit vmaskmovps load.
    let mut c0 = WasmCase::new(f_mm_static_load);
    c0.regs[RCX] = DATA_ADDR;
    c0.mem.push((DATA_ADDR, u32_bytes(&[10, 20, 30, 40, 50, 60, 70, 80])));

    // Case 1: static all-ones 256-bit vpmaskmovd store.
    let mut c1 = WasmCase::new(f_mm_static_store);
    c1.regs[RCX] = DATA_ADDR + 0x100;
    c1.xmms[2].copy_from_slice(&u32_bytes(&[1, 2, 3, 4]));
    c1.ymms_hi[2].copy_from_slice(&u32_bytes(&[5, 6, 7, 8]));
    c1.reads.push((DATA_ADDR + 0x100, 32));

    // Case 2: static all-zeros load & store at UNMAPPED page 0x0 (must NOT fault!).
    let mut c2 = WasmCase::new(f_mm_static_zero);
    c2.regs[RCX] = 0;
    c2.regs[RDX] = unmapped_va;
    c2.xmms[0] = [0xAA; 16];
    c2.ymms_hi[0] = [0xBB; 16];

    // Case 3: dynamic all-ones load (hits `mm_full`, dst == mask aliasing).
    let mut c3 = WasmCase::new(f_mm_dyn_load256);
    c3.regs[RCX] = DATA_ADDR + 0x200;
    c3.xmms[1].copy_from_slice(&u32_bytes(&[0x8000_0000; 4]));
    c3.ymms_hi[1].copy_from_slice(&u32_bytes(&[0xFFFF_FFFF; 4]));
    c3.mem.push((
        DATA_ADDR + 0x200,
        u32_bytes(&[11, 22, 33, 44, 55, 66, 77, 88]),
    ));

    // Case 4: dynamic all-zeros load at UNMAPPED address (hits `mm_done`, must NOT fault!).
    let mut c4 = WasmCase::new(f_mm_dyn_load256);
    c4.regs[RCX] = unmapped_va;
    c4.xmms[1].copy_from_slice(&u32_bytes(&[0x7FFF_FFFF; 4]));
    c4.ymms_hi[1].copy_from_slice(&u32_bytes(&[0; 4]));

    // Case 5: dynamic partial load straddling mapped -> UNMAPPED page boundary (`boundary_va`).
    // Only lanes 0 & 1 have sign bit 1; lanes 2..7 are unmapped and MUST NOT fault!
    let mut c5 = WasmCase::new(f_mm_dyn_load256);
    c5.regs[RCX] = boundary_va;
    c5.xmms[1].copy_from_slice(&u32_bytes(&[0x8000_0000, 0x8000_0001, 0, 0x7FFF_FFFF]));
    c5.ymms_hi[1].copy_from_slice(&u32_bytes(&[0; 4]));
    c5.mem.push((boundary_va, u32_bytes(&[0xDEAD_BEEF, 0xCAFE_BABE])));

    // Case 6: dynamic partial store straddling page boundary (only lane 1 active).
    let mut c6 = WasmCase::new(f_mm_dyn_store256);
    c6.regs[RCX] = boundary_va;
    c6.xmms[1].copy_from_slice(&u32_bytes(&[0, 0x8000_0000, 0, 0]));
    c6.ymms_hi[1].copy_from_slice(&u32_bytes(&[0; 4]));
    c6.xmms[2].copy_from_slice(&u32_bytes(&[0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444]));
    c6.mem.push((boundary_va, u32_bytes(&[0x5555_5555, 0x6666_6666])));
    c6.reads.push((boundary_va, 8));

    // Case 7: static all-ones 256-bit `vpgatherdd` with signed negative + positive indices.
    let mut c7 = WasmCase::new(f_gather_all_dps);
    let table_base = DATA_ADDR + 0x400;
    c7.regs[RAX] = table_base + 16; // allow negative indices -4..-1
    c7.xmms[0] = [0xCC; 16];
    c7.ymms_hi[0] = [0xDD; 16];
    c7.xmms[1].copy_from_slice(&i32_bytes(&[-4, -1, 0, 3]));
    c7.ymms_hi[1].copy_from_slice(&i32_bytes(&[2, -2, 1, -3]));
    c7.mem.push((
        table_base,
        u32_bytes(&[100, 101, 102, 103, 104, 105, 106, 107]),
    ));

    // Case 8: static all-ones 128-bit `vgatherqps` (upper 64 bits of xmm0 + ymmh0 + ymm2 zeroed).
    let mut c8 = WasmCase::new(f_gather_all_qps128);
    c8.regs[RAX] = table_base;
    c8.xmms[0] = [0xEE; 16];
    c8.ymms_hi[0] = [0xEE; 16];
    c8.xmms[1].copy_from_slice(&i64_bytes(&[7, 2]));
    c8.mem.push((
        table_base,
        u32_bytes(&[100, 101, 102, 103, 104, 105, 106, 107]),
    ));

    // Case 9: static all-ones 256-bit `vgatherqpd`.
    let mut c9 = WasmCase::new(f_gather_all_qpd256);
    let qtable = DATA_ADDR + 0x500;
    c9.regs[RAX] = qtable;
    c9.xmms[1].copy_from_slice(&i64_bytes(&[3, 0]));
    c9.ymms_hi[1].copy_from_slice(&i64_bytes(&[1, 2]));
    c9.mem.push((
        qtable,
        u64_bytes(&[0x1001, 0x2002, 0x3003, 0x4004]),
    ));

    // Case 10: dynamic partial `vgatherdps` where masked-out lanes point to UNMAPPED addresses!
    let mut c10 = WasmCase::new(f_gather_dyn_dps);
    c10.regs[RAX] = table_base;
    c10.regs[R8] = 0;
    c10.xmms[0].copy_from_slice(&u32_bytes(&[900, 901, 902, 903]));
    c10.ymms_hi[0] = [0xAA; 16];
    // Lanes 0 and 2 point far into unmapped memory (0x10_0000 * 4), but mask sign bits are 0.
    c10.xmms[1].copy_from_slice(&i32_bytes(&[0x10_0000, 5, 0x10_0000, 1]));
    c10.xmms[2].copy_from_slice(&u32_bytes(&[0, 0x8000_0000, 0x7FFF_FFFF, 0xFFFF_FFFF]));
    c10.ymms_hi[2] = [0xFF; 16];
    c10.mem.push((
        table_base,
        u32_bytes(&[100, 101, 102, 103, 104, 105, 106, 107]),
    ));

    let out = run_wasm_module(
        "maskmov_gather_pt",
        &funcs,
        MemoryModel::PageTable {
            pages: 64,
            stack: None,
            contiguous_runs: false,
        },
        &mapped_pages,
        &[c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10],
    )
    .expect("tools available");

    for (i, o) in out.iter().enumerate() {
        assert!(o.error.is_empty(), "case {i} trapped unexpectedly: {}", o.error);
    }

    // Verify Case 0
    assert_eq!(out[0].xmms[0].as_slice(), u32_bytes(&[10, 20, 30, 40]));
    assert_eq!(out[0].ymms_hi[0].as_slice(), u32_bytes(&[50, 60, 70, 80]));
    // Verify Case 1
    assert_eq!(out[1].mem[0], u32_bytes(&[1, 2, 3, 4, 5, 6, 7, 8]));
    // Verify Case 2 (static all-zero at unmapped address)
    assert_eq!(out[2].xmms[0], [0u8; 16]);
    assert_eq!(out[2].ymms_hi[0], [0u8; 16]);
    // Verify Case 3 (dynamic all-ones load, dst == mask)
    assert_eq!(out[3].xmms[1].as_slice(), u32_bytes(&[11, 22, 33, 44]));
    assert_eq!(out[3].ymms_hi[1].as_slice(), u32_bytes(&[55, 66, 77, 88]));
    // Verify Case 4 (dynamic all-zeros load at unmapped address)
    assert_eq!(out[4].xmms[1], [0u8; 16]);
    assert_eq!(out[4].ymms_hi[1], [0u8; 16]);
    // Verify Case 5 (partial load at page boundary)
    assert_eq!(
        out[5].xmms[1].as_slice(),
        u32_bytes(&[0xDEAD_BEEF, 0xCAFE_BABE, 0, 0])
    );
    assert_eq!(out[5].ymms_hi[1], [0u8; 16]);
    // Verify Case 6 (partial store at page boundary: lane 0 untouched, lane 1 overwritten)
    assert_eq!(out[6].mem[0], u32_bytes(&[0x5555_5555, 0x2222_2222]));
    // Verify Case 7 (all-ones 256-bit vpgatherdd + mask zeroed)
    assert_eq!(out[7].xmms[0].as_slice(), u32_bytes(&[100, 103, 104, 107]));
    assert_eq!(out[7].ymms_hi[0].as_slice(), u32_bytes(&[106, 102, 105, 101]));
    assert_eq!(out[7].xmms[2], [0u8; 16]);
    assert_eq!(out[7].ymms_hi[2], [0u8; 16]);
    // Verify Case 8 (all-ones 128-bit vgatherqps: upper lanes 2..3 + ymmh0 + ymm2 zeroed)
    assert_eq!(out[8].xmms[0].as_slice(), u32_bytes(&[107, 102, 0, 0]));
    assert_eq!(out[8].ymms_hi[0], [0u8; 16]);
    assert_eq!(out[8].xmms[2], [0u8; 16]);
    assert_eq!(out[8].ymms_hi[2], [0u8; 16]);
    // Verify Case 9 (all-ones 256-bit vgatherqpd + mask zeroed)
    assert_eq!(out[9].xmms[0].as_slice(), u64_bytes(&[0x4004, 0x1001]));
    assert_eq!(out[9].ymms_hi[0].as_slice(), u64_bytes(&[0x2002, 0x3003]));
    assert_eq!(out[9].xmms[2], [0u8; 16]);
    assert_eq!(out[9].ymms_hi[2], [0u8; 16]);
    // Verify Case 10 (partial dynamic vgatherdps: untouched lanes preserved, unmapped lanes skipped, mask zeroed)
    assert_eq!(out[10].xmms[0].as_slice(), u32_bytes(&[900, 105, 902, 101]));
    assert_eq!(out[10].ymms_hi[0], [0u8; 16]);
    assert_eq!(out[10].xmms[2], [0u8; 16]);
    assert_eq!(out[10].ymms_hi[2], [0u8; 16]);
}
