//! Integration tests verifying 100% deterministic, byte-identical output and edge-case
//! correctness across the optimized non-lifter recompilation modules:
//! - PE32+ parsing, RVA-to-file-offset lookup, import/delay-import sorting, and export aliases
//! - `.pdata` exception directory & `.reloc` base-relocation parsing
//! - CFG canonicalization, predecessors, dominators, back-edges, and jump-table deduplication
//! - Multi-threaded discovery & refinement (jump tables, `.pdata` gap pointers, `DIR64` runs)
//! - LLVM IR registration tables (table & shard dispatch modes), native retargeting, and sharded
//!   pipeline manifests / import bridge rendering.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use iced_x86::{Decoder, DecoderOptions};
use playgta6_recomp::cfg::{
    BasicBlock, CallSite, CallTarget, Edge, Function, JumpTable, Terminator,
};
use playgta6_recomp::code_image::{CodeImage, CodeSection};
use playgta6_recomp::discover::{discover, discover_with_threads};
use playgta6_recomp::image::{self, ImageOptions};
use playgta6_recomp::lift::target::LiftTarget;
use playgta6_recomp::lift::{WASM64_DATALAYOUT, WASM64_TRIPLE, function_symbol};
use playgta6_recomp::pdata::{DIR_EXCEPTION, ExceptionDirectory, PdataDiagnosticKind};
use playgta6_recomp::pe::{
    DIR_EXPORT, DIR_IMPORT, DOS_MAGIC, IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_READ,
    IMAGE_SCN_MEM_WRITE, ImportedSymbol, PE_SIGNATURE, PE32_PLUS_MAGIC, Pe64,
};
use playgta6_recomp::pipeline::{
    self, IndirectDispatch, PipelineOptions, REGISTER_FUNCTION_PREFIX, REGISTRATION_ENTRY_TYPE,
    RUNTIME_REGISTER_FUNCTION, SHARD_DISPATCH_VERSION, SHARD_ENTRY_TYPE, SHARD_TABLE_TYPE,
    registration_symbols, shard_dispatch_table_symbol, shard_dispatcher_symbol,
    write_registration_table, write_shard_registration_table,
};
use playgta6_recomp::reloc::{BaseRelocSite, BaseRelocTable, BaseRelocType};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!(
            "playgta6-recomp-perf-test-{}-{}-{id}",
            tag,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn put_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn put_bytes(buf: &mut [u8], off: usize, src: &[u8]) {
    buf[off..off + src.len()].copy_from_slice(src);
}

/// Builds a synthetic PE32+ image with `.text`, `.rdata` (imports + aliased/forwarded exports +
/// `.pdata` + unwind info), `.data` (relocated code pointers), and `.reloc` (`DIR64` + `HIGHLOW`).
fn build_rich_synthetic_pe(unsorted_pdata: bool) -> Vec<u8> {
    const IMAGE_BASE: u64 = 0x1_4000_0000;
    const TEXT_RVA: u32 = 0x1000;
    const RDATA_RVA: u32 = 0x2000;
    const DATA_RVA: u32 = 0x3000;
    const RELOC_RVA: u32 = 0x4000;
    const SIZE_OF_IMAGE: u32 = 0x5000;

    const TEXT_OFF: usize = 0x400;
    const RDATA_OFF: usize = 0x1400;
    const DATA_OFF: usize = 0x2400;
    const RELOC_OFF: usize = 0x3400;
    const TOTAL_LEN: usize = 0x3800;

    let mut buf = vec![0u8; TOTAL_LEN];

    // DOS header + PE signature + COFF header
    put_bytes(&mut buf, 0, &DOS_MAGIC);
    let e_lfanew: usize = 0x80;
    put_u32(&mut buf, 0x3C, e_lfanew as u32);
    put_bytes(&mut buf, e_lfanew, &PE_SIGNATURE);

    let coff = e_lfanew + 4;
    put_u16(&mut buf, coff, 0x8664); // AMD64
    put_u16(&mut buf, coff + 2, 4); // 4 sections
    put_u16(&mut buf, coff + 16, 240); // SizeOfOptionalHeader
    put_u16(&mut buf, coff + 18, 0x0022); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

    let opt = coff + 20;
    put_u16(&mut buf, opt, PE32_PLUS_MAGIC);
    put_u32(&mut buf, opt + 16, TEXT_RVA); // AddressOfEntryPoint
    put_u32(&mut buf, opt + 20, TEXT_RVA); // BaseOfCode
    put_u64(&mut buf, opt + 24, IMAGE_BASE);
    put_u32(&mut buf, opt + 32, 0x1000); // SectionAlignment
    put_u32(&mut buf, opt + 36, 0x200); // FileAlignment
    put_u32(&mut buf, opt + 56, SIZE_OF_IMAGE);
    put_u32(&mut buf, opt + 60, 0x400); // SizeOfHeaders
    put_u16(&mut buf, opt + 68, 3); // WINDOWS_CUI
    put_u32(&mut buf, opt + 108, 16); // NumberOfRvaAndSizes

    let dirs = opt + 112;
    let set_dir = |buf: &mut [u8], idx: usize, rva: u32, size: u32| {
        put_u32(buf, dirs + idx * 8, rva);
        put_u32(buf, dirs + idx * 8 + 4, size);
    };

    // Section headers (4 x 40 bytes)
    let sec_base = opt + 240;
    let sections = [
        (
            &b".text\0\0\0"[..],
            0x1000u32,
            TEXT_RVA,
            0x1000u32,
            TEXT_OFF as u32,
            IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_EXECUTE | 0x20,
        ),
        (
            &b".rdata\0\0"[..],
            0x1000u32,
            RDATA_RVA,
            0x1000u32,
            RDATA_OFF as u32,
            IMAGE_SCN_MEM_READ | 0x40,
        ),
        (
            &b".data\0\0\0"[..],
            0x1000u32,
            DATA_RVA,
            0x1000u32,
            DATA_OFF as u32,
            IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE | 0x40,
        ),
        (
            &b".reloc\0\0"[..],
            0x400u32,
            RELOC_RVA,
            0x400u32,
            RELOC_OFF as u32,
            IMAGE_SCN_MEM_READ | 0x0200_0000,
        ),
    ];
    for (i, &(name, vsz, va, rsz, roff, chars)) in sections.iter().enumerate() {
        let s = sec_base + i * 40;
        put_bytes(&mut buf, s, name);
        put_u32(&mut buf, s + 8, vsz);
        put_u32(&mut buf, s + 12, va);
        put_u32(&mut buf, s + 16, rsz);
        put_u32(&mut buf, s + 20, roff);
        put_u32(&mut buf, s + 36, chars);
    }

    // --- .text: several functions + int3-padded leaf gap function ---
    // Fill `.text` with int3 (0xCC) padding so gap-pointer discovery can spot aligned leaf starts.
    buf[TEXT_OFF..TEXT_OFF + 0x1000].fill(0xCC);
    // Function 0 at +0x00 (VA 0x1_4000_1000): call func1 (+0x20); ret
    // E8 1B 00 00 00 C3
    put_bytes(&mut buf, TEXT_OFF, &[0xE8, 0x1B, 0x00, 0x00, 0x00, 0xC3]);
    // Function 1 at +0x20 (VA 0x1_4000_1020): xor eax, eax; inc eax; ret
    put_bytes(&mut buf, TEXT_OFF + 0x20, &[0x31, 0xC0, 0xFF, 0xC0, 0xC3]);
    // Function 2 at +0x40 (VA 0x1_4000_1040): mov eax, 42; ret (target of relocated .data ptrs)
    put_bytes(
        &mut buf,
        TEXT_OFF + 0x40,
        &[0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3],
    );
    // Leaf gap function at +0x80 (VA 0x1_4000_1080, outside .pdata, preceded by 0xCC): mov eax, 7; ret
    put_bytes(
        &mut buf,
        TEXT_OFF + 0x80,
        &[0xB8, 0x07, 0x00, 0x00, 0x00, 0xC3],
    );

    // --- .rdata: Imports (2 DLLs with mixed case), Exports (multi-name alias + ordinal-only + forwarder), .pdata ---
    // Import directory at RDATA + 0x000 (3 descriptors: 2 DLLs + null terminator = 60 bytes)
    // Put "zeta.dll" before "Alpha.dll" to test canonical ASCII case-insensitive sorting.
    let imp_ilt0 = 0x060usize;
    let imp_iat0 = 0x080usize;
    let imp_ilt1 = 0x0A0usize;
    let imp_iat1 = 0x0C0usize;
    let dll0_off = 0x100usize;
    let dll1_off = 0x120usize;
    let hn0_off = 0x140usize;
    let hn1_off = 0x160usize;

    put_bytes(&mut buf, RDATA_OFF + dll0_off, b"zeta.dll\0");
    put_bytes(&mut buf, RDATA_OFF + dll1_off, b"Alpha.dll\0");
    put_u16(&mut buf, RDATA_OFF + hn0_off, 1);
    put_bytes(&mut buf, RDATA_OFF + hn0_off + 2, b"ZetaCall\0");
    put_u16(&mut buf, RDATA_OFF + hn1_off, 2);
    put_bytes(&mut buf, RDATA_OFF + hn1_off + 2, b"AlphaCall\0");

    // Descriptor 0: zeta.dll (1 named + 1 ordinal)
    put_u32(&mut buf, RDATA_OFF, RDATA_RVA + imp_ilt0 as u32);
    put_u32(&mut buf, RDATA_OFF + 12, RDATA_RVA + dll0_off as u32);
    put_u32(&mut buf, RDATA_OFF + 16, RDATA_RVA + imp_iat0 as u32);
    put_u64(
        &mut buf,
        RDATA_OFF + imp_ilt0,
        u64::from(RDATA_RVA + hn0_off as u32),
    );
    put_u64(&mut buf, RDATA_OFF + imp_ilt0 + 8, (1u64 << 63) | 7);
    put_u64(
        &mut buf,
        RDATA_OFF + imp_iat0,
        u64::from(RDATA_RVA + hn0_off as u32),
    );
    put_u64(&mut buf, RDATA_OFF + imp_iat0 + 8, (1u64 << 63) | 7);

    // Descriptor 1: Alpha.dll (1 named)
    put_u32(&mut buf, RDATA_OFF + 20, RDATA_RVA + imp_ilt1 as u32);
    put_u32(&mut buf, RDATA_OFF + 32, RDATA_RVA + dll1_off as u32);
    put_u32(&mut buf, RDATA_OFF + 36, RDATA_RVA + imp_iat1 as u32);
    put_u64(
        &mut buf,
        RDATA_OFF + imp_ilt1,
        u64::from(RDATA_RVA + hn1_off as u32),
    );
    put_u64(
        &mut buf,
        RDATA_OFF + imp_iat1,
        u64::from(RDATA_RVA + hn1_off as u32),
    );
    set_dir(&mut buf, DIR_IMPORT, RDATA_RVA, 60);

    // Export directory at RDATA + 0x200 (size 0x180)
    let exp_off = 0x200usize;
    let exp_rva = RDATA_RVA + exp_off as u32;
    let exp_eat = exp_off + 0x40;
    let exp_names = exp_off + 0x60;
    let exp_ords = exp_off + 0x80;
    let exp_str_mod = exp_off + 0xA0;
    let exp_str_z = exp_off + 0xB0;
    let exp_str_a = exp_off + 0xC0;
    let exp_str_fwd = exp_off + 0xD0;

    put_bytes(&mut buf, RDATA_OFF + exp_str_mod, b"sample.exe\0");
    put_bytes(&mut buf, RDATA_OFF + exp_str_z, b"ZAlias\0");
    put_bytes(&mut buf, RDATA_OFF + exp_str_a, b"AAlias\0");
    put_bytes(&mut buf, RDATA_OFF + exp_str_fwd, b"KERNEL32.Sleep\0");

    put_u32(
        &mut buf,
        RDATA_OFF + exp_off + 12,
        RDATA_RVA + exp_str_mod as u32,
    ); // Name
    put_u32(&mut buf, RDATA_OFF + exp_off + 16, 10); // OrdinalBase
    put_u32(&mut buf, RDATA_OFF + exp_off + 20, 3); // NumberOfFunctions
    put_u32(&mut buf, RDATA_OFF + exp_off + 24, 2); // NumberOfNames (both alias EAT[0])
    put_u32(
        &mut buf,
        RDATA_OFF + exp_off + 28,
        RDATA_RVA + exp_eat as u32,
    );
    put_u32(
        &mut buf,
        RDATA_OFF + exp_off + 32,
        RDATA_RVA + exp_names as u32,
    );
    put_u32(
        &mut buf,
        RDATA_OFF + exp_off + 36,
        RDATA_RVA + exp_ords as u32,
    );

    // EAT[0] = func0 (aliased by ZAlias & AAlias), EAT[1] = func1 (ordinal-only), EAT[2] = forwarder
    put_u32(&mut buf, RDATA_OFF + exp_eat, TEXT_RVA);
    put_u32(&mut buf, RDATA_OFF + exp_eat + 4, TEXT_RVA + 0x20);
    put_u32(
        &mut buf,
        RDATA_OFF + exp_eat + 8,
        RDATA_RVA + exp_str_fwd as u32,
    );
    // Name ptrs: ZAlias -> idx 0, AAlias -> idx 0 (must be sorted as AAlias then ZAlias)
    put_u32(
        &mut buf,
        RDATA_OFF + exp_names,
        RDATA_RVA + exp_str_z as u32,
    );
    put_u32(
        &mut buf,
        RDATA_OFF + exp_names + 4,
        RDATA_RVA + exp_str_a as u32,
    );
    put_u16(&mut buf, RDATA_OFF + exp_ords, 0);
    put_u16(&mut buf, RDATA_OFF + exp_ords + 2, 0);
    set_dir(&mut buf, DIR_EXPORT, exp_rva, 0x180);

    // UNWIND_INFO at RDATA + 0x400 (version 1, 0 codes, no flags)
    let unw_rva = RDATA_RVA + 0x400;
    put_bytes(&mut buf, RDATA_OFF + 0x400, &[0x01, 0x00, 0x00, 0x00]);

    // .pdata at RDATA + 0x500: 2 valid entries (+ optional unsorted swap)
    let pdata_off = 0x500usize;
    let pdata_records = if unsorted_pdata {
        [
            (TEXT_RVA + 0x20, TEXT_RVA + 0x25, unw_rva),
            (TEXT_RVA, TEXT_RVA + 0x06, unw_rva),
        ]
    } else {
        [
            (TEXT_RVA, TEXT_RVA + 0x06, unw_rva),
            (TEXT_RVA + 0x20, TEXT_RVA + 0x25, unw_rva),
        ]
    };
    for (i, &(begin, end, unw)) in pdata_records.iter().enumerate() {
        let o = RDATA_OFF + pdata_off + i * 12;
        put_u32(&mut buf, o, begin);
        put_u32(&mut buf, o + 4, end);
        put_u32(&mut buf, o + 8, unw);
    }
    set_dir(
        &mut buf,
        DIR_EXCEPTION,
        RDATA_RVA + pdata_off as u32,
        (pdata_records.len() * 12) as u32,
    );

    // --- .data: two consecutive 64-bit code pointers to func2 (VA 0x1_4000_1040) ---
    put_u64(&mut buf, DATA_OFF, IMAGE_BASE + u64::from(TEXT_RVA + 0x40));
    put_u64(
        &mut buf,
        DATA_OFF + 8,
        IMAGE_BASE + u64::from(TEXT_RVA + 0x40),
    );

    // --- .reloc: DIR64 entries for DATA + 0 and DATA + 8, plus ABSOLUTE padding ---
    put_u32(&mut buf, RELOC_OFF, DATA_RVA);
    put_u32(&mut buf, RELOC_OFF + 4, 16); // header (8) + 4 u16 entries (8)
    put_u16(&mut buf, RELOC_OFF + 8, 10u16 << 12); // DIR64 at DATA+0
    put_u16(&mut buf, RELOC_OFF + 10, (10u16 << 12) | 0x008); // DIR64 at DATA+8
    put_u16(&mut buf, RELOC_OFF + 12, 0); // ABSOLUTE padding
    put_u16(&mut buf, RELOC_OFF + 14, 0); // ABSOLUTE padding
    set_dir(&mut buf, 5, RELOC_RVA, 16);

    buf
}

fn ref_write_registration_table(module: &str, entries: &[u64]) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let ty = REGISTRATION_ENTRY_TYPE;
    let (table, count_symbol) = registration_symbols(module);
    writeln!(
        out,
        "; playgta6 recomp: lifted function registration table (generated file)"
    )
    .unwrap();
    writeln!(
        out,
        "; @{table}: {{ i64 guest_va, ptr fn }} sorted by guest_va; @{count_symbol}: entry count"
    )
    .unwrap();
    writeln!(out, "target datalayout = \"{WASM64_DATALAYOUT}\"").unwrap();
    writeln!(out, "target triple = \"{WASM64_TRIPLE}\"").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "{ty} = type {{ i64, ptr }}").unwrap();
    writeln!(out).unwrap();
    for &va in entries {
        writeln!(out, "declare void @{}(ptr)", function_symbol(va)).unwrap();
    }
    if !entries.is_empty() {
        writeln!(out).unwrap();
    }
    let count = entries.len();
    if entries.is_empty() {
        writeln!(
            out,
            "@{table} = constant [0 x {ty}] zeroinitializer, align 8"
        )
        .unwrap();
    } else {
        writeln!(out, "@{table} = constant [{count} x {ty}] [").unwrap();
        for (i, &va) in entries.iter().enumerate() {
            let sep = if i + 1 == count { "" } else { "," };
            writeln!(
                out,
                "  {ty} {{ i64 {}, ptr @{} }}{sep}",
                va as i64,
                function_symbol(va)
            )
            .unwrap();
        }
        writeln!(out, "], align 8").unwrap();
    }
    writeln!(out, "@{count_symbol} = constant i64 {count}, align 8").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "declare i32 @{RUNTIME_REGISTER_FUNCTION}(ptr, i64)").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "define i32 @{REGISTER_FUNCTION_PREFIX}{module}() {{").unwrap();
    writeln!(out, "entry:").unwrap();
    writeln!(
        out,
        "  %ok = call i32 @{RUNTIME_REGISTER_FUNCTION}(ptr @{table}, i64 {count})"
    )
    .unwrap();
    writeln!(out, "  ret i32 %ok").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

fn ref_write_shard_registration_table(
    module: &str,
    shard_count: usize,
    entries: &[(u64, u32, u32)],
) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let dispatch_table = shard_dispatch_table_symbol(module);
    let dispatchers = format!("__playgta6_shard_dispatchers_{module}");
    let shard_entries = format!("__playgta6_shard_entries_{module}");
    let (legacy_table, legacy_count) = registration_symbols(module);
    writeln!(
        out,
        "; playgta6 recomp: shard-level lifted function dispatch table (generated file)"
    )
    .unwrap();
    writeln!(
        out,
        "; @{dispatch_table}: Pg6ShardDispatchTable (version {SHARD_DISPATCH_VERSION})"
    )
    .unwrap();
    writeln!(out, "target datalayout = \"{WASM64_DATALAYOUT}\"").unwrap();
    writeln!(out, "target triple = \"{WASM64_TRIPLE}\"").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "{SHARD_ENTRY_TYPE} = type {{ i64, i32, i32 }}").unwrap();
    writeln!(
        out,
        "{SHARD_TABLE_TYPE} = type {{ i32, i32, i64, ptr, ptr }}"
    )
    .unwrap();
    writeln!(out, "{REGISTRATION_ENTRY_TYPE} = type {{ i64, ptr }}").unwrap();
    writeln!(out).unwrap();
    for idx in 0..shard_count {
        writeln!(
            out,
            "declare void @{}(i32, ptr)",
            shard_dispatcher_symbol(module, idx)
        )
        .unwrap();
    }
    if shard_count > 0 {
        writeln!(out).unwrap();
    }
    if shard_count == 0 {
        writeln!(
            out,
            "@{dispatchers} = internal constant [0 x ptr] zeroinitializer, align 8"
        )
        .unwrap();
    } else {
        writeln!(
            out,
            "@{dispatchers} = internal constant [{shard_count} x ptr] ["
        )
        .unwrap();
        for idx in 0..shard_count {
            let sep = if idx + 1 == shard_count { "" } else { "," };
            writeln!(out, "  ptr @{}{sep}", shard_dispatcher_symbol(module, idx)).unwrap();
        }
        writeln!(out, "], align 8").unwrap();
    }
    writeln!(out).unwrap();
    let entry_count = entries.len();
    if entries.is_empty() {
        writeln!(
            out,
            "@{shard_entries} = internal constant [0 x {SHARD_ENTRY_TYPE}] zeroinitializer, align 8"
        )
        .unwrap();
    } else {
        writeln!(
            out,
            "@{shard_entries} = internal constant [{entry_count} x {SHARD_ENTRY_TYPE}] ["
        )
        .unwrap();
        for (i, &(va, shard_idx, local_idx)) in entries.iter().enumerate() {
            let sep = if i + 1 == entry_count { "" } else { "," };
            writeln!(
                out,
                "  {SHARD_ENTRY_TYPE} {{ i64 {}, i32 {shard_idx}, i32 {local_idx} }}{sep}",
                va as i64
            )
            .unwrap();
        }
        writeln!(out, "], align 8").unwrap();
    }
    writeln!(out).unwrap();
    let shards_ptr = if shard_count == 0 {
        "null".to_string()
    } else {
        format!("@{dispatchers}")
    };
    let entries_ptr = if entries.is_empty() {
        "null".to_string()
    } else {
        format!("@{shard_entries}")
    };
    writeln!(
        out,
        "@{dispatch_table} = constant {SHARD_TABLE_TYPE} {{ i32 {SHARD_DISPATCH_VERSION}, i32 {shard_count}, i64 {entry_count}, ptr {shards_ptr}, ptr {entries_ptr} }}, align 8"
    )
    .unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "@{legacy_table} = constant [0 x {REGISTRATION_ENTRY_TYPE}] zeroinitializer, align 8"
    )
    .unwrap();
    writeln!(out, "@{legacy_count} = constant i64 0, align 8").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "declare i32 @{RUNTIME_REGISTER_FUNCTION}(ptr, i64)").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "define i32 @{REGISTER_FUNCTION_PREFIX}{module}() {{").unwrap();
    writeln!(out, "entry:").unwrap();
    writeln!(
        out,
        "  %ok = call i32 @{RUNTIME_REGISTER_FUNCTION}(ptr @{legacy_table}, i64 0)"
    )
    .unwrap();
    writeln!(out, "  ret i32 %ok").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

#[test]
fn pe_parsing_imports_exports_and_pdata_are_deterministic() {
    let bytes_sorted = build_rich_synthetic_pe(false);
    let pe = Pe64::parse(&bytes_sorted).expect("parse synthetic PE");

    // Case-insensitive DLL sort order: Alpha.dll before zeta.dll
    let sorted_imports = pe.imports_sorted();
    assert_eq!(sorted_imports.len(), 2);
    assert_eq!(sorted_imports[0].dll_name, "Alpha.dll");
    assert_eq!(sorted_imports[1].dll_name, "zeta.dll");
    assert_eq!(
        sorted_imports[1].symbols,
        vec![
            ImportedSymbol::ByName {
                hint: 1,
                name: "ZetaCall".to_string()
            },
            ImportedSymbol::ByOrdinal { ordinal: 7 },
        ]
    );

    // Export aliases must be canonically sorted (AAlias before ZAlias) with ordinal-only & forwarder preserved.
    let exports = pe.exports.as_ref().expect("export table");
    assert_eq!(exports.module_name.as_deref(), Some("sample.exe"));
    let summary: Vec<(Option<&str>, u32, Option<&str>)> = exports
        .symbols
        .iter()
        .map(|s| (s.name.as_deref(), s.ordinal, s.forwarder.as_deref()))
        .collect();
    assert_eq!(
        summary,
        vec![
            (Some("AAlias"), 10, None),
            (Some("ZAlias"), 10, None),
            (None, 11, None),
            (None, 12, Some("KERNEL32.Sleep")),
        ]
    );

    // RVA-to-file-offset lookups match section boundaries.
    assert_eq!(pe.rva_to_file_offset(0x1000), Some(0x400));
    assert_eq!(pe.rva_to_file_offset(0x2000), Some(0x1400));
    assert_eq!(pe.rva_range_to_file_offset(0x3000, 16), Some(0x2400));
    assert_eq!(pe.rva_to_file_offset(0x4FFF), None);

    // Unsorted .pdata produces identical sorted entries plus the Unsorted diagnostic.
    let bytes_unsorted = build_rich_synthetic_pe(true);
    let pe_unsorted = Pe64::parse(&bytes_unsorted).expect("parse unsorted-pdata PE");
    let pdata_sorted = ExceptionDirectory::from_pe(&pe, &bytes_sorted);
    let pdata_unsorted = ExceptionDirectory::from_pe(&pe_unsorted, &bytes_unsorted);
    assert_eq!(pdata_sorted.entries, pdata_unsorted.entries);
    assert!(pdata_sorted.diagnostics.is_empty());
    assert_eq!(pdata_unsorted.diagnostics.len(), 1);
    assert_eq!(
        pdata_unsorted.diagnostics[0].kind,
        PdataDiagnosticKind::Unsorted
    );

    // Base relocations parse identically across both parsers.
    let reloc_table = BaseRelocTable::from_pe(&pe, &bytes_sorted).expect("reloc table");
    assert_eq!(
        reloc_table.sites(),
        &[
            BaseRelocSite {
                rva: 0x3000,
                kind: BaseRelocType::Dir64
            },
            BaseRelocSite {
                rva: 0x3008,
                kind: BaseRelocType::Dir64
            },
        ]
    );
}

#[test]
fn base_reloc_table_dedup_and_permutation_invariance() {
    // Two relocation blocks in opposite orders, with duplicate entries and trailing zero padding.
    let mut blk_a = Vec::new();
    blk_a.extend_from_slice(&0x2000u32.to_le_bytes());
    blk_a.extend_from_slice(&16u32.to_le_bytes());
    blk_a.extend_from_slice(&((10u16 << 12) | 0x010).to_le_bytes()); // DIR64 @ 0x2010
    blk_a.extend_from_slice(&((10u16 << 12) | 0x010).to_le_bytes()); // duplicate DIR64 @ 0x2010
    blk_a.extend_from_slice(&((3u16 << 12) | 0x004).to_le_bytes()); // HIGHLOW @ 0x2004
    blk_a.extend_from_slice(&0u16.to_le_bytes()); // ABSOLUTE

    let mut blk_b = Vec::new();
    blk_b.extend_from_slice(&0x1000u32.to_le_bytes());
    blk_b.extend_from_slice(&12u32.to_le_bytes());
    blk_b.extend_from_slice(&(10u16 << 12).to_le_bytes()); // DIR64 @ 0x1000
    blk_b.extend_from_slice(&0u16.to_le_bytes());

    let mut order_ab = Vec::new();
    order_ab.extend_from_slice(&blk_a);
    order_ab.extend_from_slice(&blk_b);
    order_ab.extend_from_slice(&[0u8; 16]);

    let mut order_ba = Vec::new();
    order_ba.extend_from_slice(&blk_b);
    order_ba.extend_from_slice(&blk_a);
    order_ba.extend_from_slice(&[0u8; 8]);

    let t1 = BaseRelocTable::parse_bytes(&order_ab).expect("parse AB");
    let t2 = BaseRelocTable::parse_bytes(&order_ba).expect("parse BA");
    assert_eq!(t1, t2);
    assert_eq!(t1.len(), 3);
    assert_eq!(t1.diagnostics().len(), 1);

    let g1 = image::parse_base_relocations(&order_ab).expect("image parse AB");
    let g2 = image::parse_base_relocations(&order_ba).expect("image parse BA");
    assert_eq!(g1.relocations, g2.relocations);
    assert_eq!(g1.diagnostics, g2.diagnostics);
}

#[test]
fn cfg_analysis_diamond_loop_and_permutation_determinism() {
    let make_block =
        |start: u64, end: u64, term: Terminator, succs: Vec<Edge>, calls: Vec<CallSite>| {
            let mut b = BasicBlock::new(start);
            b.end = end;
            b.terminator = term;
            b.successors = succs;
            b.calls = calls;
            b
        };

    // Diamond + loop + self-loop + tail call + jump-table edges.
    let blocks = vec![
        make_block(
            0x1000,
            0x1008,
            Terminator::Branch,
            vec![
                Edge::Fallthrough(0x1010),
                Edge::Taken(0x1020),
                Edge::Taken(0x1020),
            ],
            vec![CallSite {
                site: 0x1002,
                target: CallTarget::Direct(0x2000),
            }],
        ),
        make_block(
            0x1010,
            0x1018,
            Terminator::Jump,
            vec![Edge::Jump(0x1030)],
            vec![],
        ),
        make_block(
            0x1020,
            0x1028,
            Terminator::Branch,
            vec![Edge::Taken(0x1020), Edge::Fallthrough(0x1030)],
            vec![],
        ),
        make_block(
            0x1030,
            0x1038,
            Terminator::Branch,
            vec![Edge::Taken(0x1000), Edge::TailCall(0x3000)],
            vec![],
        ),
        // Unreachable cycle
        make_block(
            0x1040,
            0x1048,
            Terminator::Jump,
            vec![Edge::Jump(0x1040)],
            vec![],
        ),
    ];

    let f_fwd = Function::from_blocks(0x1000, blocks.clone());
    let mut rev = blocks;
    rev.reverse();
    let f_rev = Function::from_blocks(0x1000, rev);

    assert_eq!(f_fwd, f_rev);
    assert!(f_fwd.validate().is_empty());
    assert_eq!(f_fwd.canonical_tail_calls(), vec![0x3000]);
    assert_eq!(
        f_fwd.reachable_blocks(),
        vec![0x1000, 0x1010, 0x1020, 0x1030]
    );
    assert_eq!(
        f_fwd.reverse_postorder(),
        vec![0x1000, 0x1020, 0x1010, 0x1030]
    );

    let preds = f_fwd.predecessors();
    assert_eq!(preds.get(&0x1000), Some(&vec![0x1030]));
    assert_eq!(preds.get(&0x1030), Some(&vec![0x1010, 0x1020]));
    assert_eq!(f_fwd.predecessors_of(0x1030), vec![0x1010, 0x1020]);

    let idoms = f_fwd.immediate_dominators();
    assert_eq!(
        idoms,
        BTreeMap::from([(0x1010, 0x1000), (0x1020, 0x1000), (0x1030, 0x1000)])
    );
    assert!(f_fwd.dominates(0x1000, 0x1030));
    assert!(!f_fwd.dominates(0x1010, 0x1030));
    assert_eq!(f_fwd.dominator_chain(0x1030), vec![0x1000, 0x1030]);
    assert_eq!(
        f_fwd.back_edges(),
        vec![(0x1020, 0x1020), (0x1030, 0x1000), (0x1040, 0x1040)]
    );
    assert!(f_fwd.has_cycle());

    // JumpTable::unique_targets across primary + alternates.
    let jt = JumpTable {
        site: 0x1000,
        load_site: 0x1000,
        table: 0x2000,
        targets: vec![0x1030, 0x1010, 0x1030],
        index: None,
        inferred: false,
        alternates: vec![JumpTable {
            site: 0x1000,
            load_site: 0x1000,
            table: 0x2100,
            targets: vec![0x1020, 0x1010],
            index: None,
            inferred: false,
            alternates: vec![],
        }],
    };
    assert_eq!(jt.unique_targets(), vec![0x1010, 0x1020, 0x1030]);
}

#[test]
fn discovery_thread_invariance_and_switch_diamond() {
    // Function with a bounded switch across a diamond merge (exercises reach + jump_table::cfg).
    // Base = 0x1_4000_0000, .text = 0x1_4000_1000, .rdata = 0x1_4000_2000 (jump table of 3 RVAs).
    const BASE: u64 = 0x1_4000_0000;
    const TEXT: u64 = BASE + 0x1000;
    const RDATA: u64 = BASE + 0x2000;

    let mut code = vec![0x90u8; 0x100];
    // 0x00: cmp ecx, 2          (83 F9 02)
    // 0x03: ja  +0x27 -> 0x2C   (77 27)
    // 0x05: test edx, edx       (85 D2)
    // 0x07: je  +0x04 -> 0x0D   (74 04)
    // 0x09: mov r8d, 1          (41 B8 01 00 00 00) -> wait: 6 bytes -> 0x09..0x0F, so je +6 -> 0x0F
    // Let's lay out exact bytes and verify with iced_x86!
    let mut pos = 0usize;
    let push = |buf: &mut [u8], pos: &mut usize, bytes: &[u8]| -> usize {
        let start = *pos;
        buf[start..start + bytes.len()].copy_from_slice(bytes);
        *pos += bytes.len();
        start
    };
    push(&mut code, &mut pos, &[0x83, 0xF9, 0x02]); // cmp ecx, 2
    let ja_pos = push(&mut code, &mut pos, &[0x77, 0x00]); // ja default (patched below)
    push(&mut code, &mut pos, &[0x85, 0xD2]); // test edx, edx
    let je_pos = push(&mut code, &mut pos, &[0x74, 0x00]); // je merge (patched below)
    push(&mut code, &mut pos, &[0x41, 0xB8, 0x01, 0x00, 0x00, 0x00]); // mov r8d, 1 (clobbers r8, not ecx)
    let merge_pos = pos;
    code[je_pos + 1] = (merge_pos - (je_pos + 2)) as u8;
    // movsxd rax, ecx                           (48 63 C1)
    push(&mut code, &mut pos, &[0x48, 0x63, 0xC1]);
    // lea rdx, [rip + (BASE - next_ip)]         (48 8D 15 disp32)
    let lea_base = push(&mut code, &mut pos, &[0x48, 0x8D, 0x15, 0, 0, 0, 0]);
    let disp_base = (BASE.wrapping_sub(TEXT + pos as u64) as i64) as i32;
    code[lea_base + 3..lea_base + 7].copy_from_slice(&disp_base.to_le_bytes());
    // mov ecx, dword ptr [rdx + rax*4 + 0x2000] (8B 8C 82 00 20 00 00)
    push(
        &mut code,
        &mut pos,
        &[0x8B, 0x8C, 0x82, 0x00, 0x20, 0x00, 0x00],
    );
    // add rcx, rdx                              (48 01 D1)
    push(&mut code, &mut pos, &[0x48, 0x01, 0xD1]);
    // jmp rcx                                   (FF E1)
    push(&mut code, &mut pos, &[0xFF, 0xE1]);

    let default_pos = pos;
    code[ja_pos + 1] = (default_pos - (ja_pos + 2)) as u8;
    push(&mut code, &mut pos, &[0x31, 0xC0, 0xC3]); // xor eax, eax; ret

    let case0 = push(&mut code, &mut pos, &[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);
    let case1 = push(&mut code, &mut pos, &[0xB8, 0x02, 0x00, 0x00, 0x00, 0xC3]);
    let case2 = push(&mut code, &mut pos, &[0xB8, 0x03, 0x00, 0x00, 0x00, 0xC3]);

    // Sanity check decoding of our synthetic switch function.
    let mut dec = Decoder::with_ip(64, &code[..pos], TEXT, DecoderOptions::NONE);
    while dec.can_decode() {
        assert!(!dec.decode().is_invalid());
    }

    let mut rdata = Vec::new();
    for c in [case0, case1, case2] {
        rdata.extend_from_slice(&(0x1000u32 + c as u32).to_le_bytes());
    }

    let image = CodeImage::new(
        BASE,
        vec![
            CodeSection::new(TEXT, &code[..pos], true),
            CodeSection::new(RDATA, &rdata, false),
        ],
        vec![TEXT],
    );

    let a1 = discover_with_threads(&image, 1);
    let a4 = discover_with_threads(&image, 4);
    assert_eq!(a1, a4, "discovery must be identical across thread counts");
    assert_eq!(a1.jump_tables.len(), 1, "diamond switch must resolve");
    let jt = a1.jump_tables.values().next().unwrap();
    assert_eq!(
        jt.targets,
        vec![
            TEXT + case0 as u64,
            TEXT + case1 as u64,
            TEXT + case2 as u64,
        ]
    );
    assert_eq!(discover(&image), a1);
}

#[test]
fn registration_table_emitters_are_byte_identical_to_reference() {
    // Edge-case VAs including 0, small hex, high bit / i64::MIN / i64::MAX / u64::MAX.
    let edge_entries = vec![
        0u64,
        1,
        0xF,
        0x10,
        0x1_4000_1000,
        0x1_4000_ABCD,
        i64::MAX as u64,
        (i64::MAX as u64) + 1, // wraps to i64::MIN as i64
        u64::MAX - 1,
        u64::MAX,
    ];

    // Empty table
    let mut empty_out = Vec::new();
    write_registration_table("main", &[], &mut empty_out).unwrap();
    assert_eq!(
        String::from_utf8(empty_out).unwrap(),
        ref_write_registration_table("main", &[])
    );

    // Edge-case table
    let mut edge_out = Vec::new();
    write_registration_table("mod_edge", &edge_entries, &mut edge_out).unwrap();
    assert_eq!(
        String::from_utf8(edge_out).unwrap(),
        ref_write_registration_table("mod_edge", &edge_entries)
    );

    // Large table spanning multiple 64 KiB flush chunks (~2,500 functions -> >200 KiB IR)
    let large_entries: Vec<u64> = (0..2500u64).map(|i| 0x1_4000_1000 + i * 0x10).collect();
    let mut large_out = Vec::new();
    write_registration_table("game_main", &large_entries, &mut large_out).unwrap();
    let large_str = String::from_utf8(large_out).unwrap();
    assert_eq!(
        large_str,
        ref_write_registration_table("game_main", &large_entries)
    );
    assert!(large_str.len() > 150_000, "exercise multi-chunk flushing");

    // Shard registration table: empty
    let mut shard_empty = Vec::new();
    write_shard_registration_table("main", 0, &[], &mut shard_empty).unwrap();
    assert_eq!(
        String::from_utf8(shard_empty).unwrap(),
        ref_write_shard_registration_table("main", 0, &[])
    );

    // Shard registration table: edge-case VAs + 125 shards + >2,500 entries (multi-chunk)
    let shard_count = 125usize;
    let mut shard_entries: Vec<(u64, u32, u32)> = Vec::with_capacity(2500 + edge_entries.len());
    for (i, &va) in edge_entries.iter().enumerate() {
        if va < 0x1_4000_1000 {
            shard_entries.push((va, 0, i as u32));
        }
    }
    for (i, &va) in large_entries.iter().enumerate() {
        let s = (i / 20) as u32;
        let l = (i % 20) as u32;
        shard_entries.push((va, s, l));
    }
    shard_entries.push((i64::MAX as u64, 124, 0));
    shard_entries.push(((i64::MAX as u64) + 1, 124, 1));
    shard_entries.push((u64::MAX, 124, 2));

    let mut shard_out = Vec::new();
    write_shard_registration_table("game_main", shard_count, &shard_entries, &mut shard_out)
        .unwrap();
    let shard_str = String::from_utf8(shard_out).unwrap();
    assert_eq!(
        shard_str,
        ref_write_shard_registration_table("game_main", shard_count, &shard_entries)
    );
    assert!(
        shard_str.len() > 150_000,
        "exercise multi-chunk shard flushing"
    );
}

#[test]
fn pipeline_end_to_end_determinism_streaming_hash_and_native_retarget() {
    let pe_bytes = build_rich_synthetic_pe(false);
    let tmp = TempDir::new("e2e");
    let pe_path = tmp.path().join("sample.exe");
    fs::write(&pe_path, &pe_bytes).expect("write synthetic PE");

    // 1. Table dispatch: jobs = 1 vs jobs = 4 must produce byte-identical outputs.
    let out_j1 = tmp.path().join("out_j1");
    let out_j4 = tmp.path().join("out_j4");
    let mut opts1 = PipelineOptions::new(&pe_path, &out_j1);
    opts1.jobs = 1;
    opts1.shard_size = 1;
    opts1.image = ImageOptions::default();

    let mut opts4 = opts1.clone();
    opts4.out_dir = out_j4.clone();
    opts4.jobs = 4;

    let r1 = pipeline::run(&opts1).expect("run jobs=1");
    let r4 = pipeline::run(&opts4).expect("run jobs=4");
    assert_eq!(r1.manifest, r4.manifest);
    assert_eq!(r1.report, r4.report);
    assert_eq!(r1.files, r4.files);
    // Expect func0, func1, func2 (relocated .data ptr), and leaf gap function at +0x80!
    assert_eq!(
        r1.function_entries,
        vec![0x1_4000_1000, 0x1_4000_1020, 0x1_4000_1040, 0x1_4000_1080,]
    );

    // Every file on disk must match between jobs=1 and jobs=4 AND match its recorded FNV-1a 64 hash.
    for file in &r1.files {
        let b1 = fs::read(opts1.module_dir().join(&file.path)).expect("read j1 file");
        let b4 = fs::read(opts4.module_dir().join(&file.path)).expect("read j4 file");
        assert_eq!(b1, b4, "file {} differs across jobs", file.path);
        assert_eq!(
            b1.len() as u64,
            file.size,
            "size mismatch for {}",
            file.path
        );
        assert_eq!(
            image::fnv1a_64(&b1),
            file.hash,
            "streaming hash mismatch for {}",
            file.path
        );
    }

    // 2. Native target registration table must be 100% byte-identical to `target.retarget(wasm64)`.
    let native = LiftTarget::parse("native:x86_64-unknown-linux-gnu", Some("znver2")).unwrap();
    for dispatch in [IndirectDispatch::Table, IndirectDispatch::Shard] {
        let dir_wasm = tmp.path().join(format!("wasm_{}", dispatch.as_str()));
        let dir_nat = tmp.path().join(format!("nat_{}", dispatch.as_str()));

        let mut o_wasm = PipelineOptions::new(&pe_path, &dir_wasm);
        o_wasm.jobs = 2;
        o_wasm.shard_size = 2;
        o_wasm.indirect_dispatch = dispatch;
        let rep_wasm = pipeline::run(&o_wasm).expect("run wasm64");

        let mut o_nat = o_wasm.clone();
        o_nat.out_dir = dir_nat;
        o_nat.target = native.clone();
        let rep_nat = pipeline::run(&o_nat).expect("run native");

        let wasm_reg = fs::read_to_string(o_wasm.module_dir().join("lift/functions.ll"))
            .expect("read wasm reg");
        let nat_reg =
            fs::read_to_string(o_nat.module_dir().join("lift/functions.ll")).expect("read nat reg");
        assert_eq!(
            nat_reg,
            native.retarget(wasm_reg),
            "direct native registration table must be byte-identical to retarget(wasm64) for {dispatch:?}"
        );
        assert_eq!(
            image::fnv1a_64(nat_reg.as_bytes()),
            rep_nat.lift.registration_ll.hash
        );
        assert_eq!(rep_wasm.function_entries, rep_nat.function_entries);
    }

    // 3. Shard cache function_key / shard_key determinism.
    let seeded = pipeline::seed(&Pe64::parse(&pe_bytes).unwrap(), &pe_bytes);
    let analysis = discover(&seeded.image);
    let funcs: Vec<&Function> = analysis.functions.values().collect();
    let summaries = playgta6_recomp::lift::FlagSummaries::compute(funcs.iter().copied());
    let keys_a: Vec<u128> = funcs
        .iter()
        .map(|f| pipeline::shard_lift::function_key(f, &summaries))
        .collect();
    let keys_b: Vec<u128> = funcs
        .iter()
        .map(|f| pipeline::shard_lift::function_key(f, &summaries))
        .collect();
    assert_eq!(keys_a, keys_b);
    let probes = BTreeSet::new();
    let ctx = pipeline::shard_lift::ShardContext {
        target: &LiftTarget::Wasm64,
        memory: &Default::default(),
        dispatch: None,
        probes: &probes,
        options: Default::default(),
    };
    assert_eq!(
        pipeline::shard_lift::shard_key(&ctx, &funcs, &keys_a),
        pipeline::shard_lift::shard_key(&ctx, &funcs, &keys_b)
    );
}

#[test]
fn overlapping_pe_sections_fallback_and_stubs_bridge_determinism() {
    let pe_bytes = build_rich_synthetic_pe(false);
    let pe = Pe64::parse(&pe_bytes).expect("parse PE for stubs");
    let cat = playgta6_recomp::stubs::Catalogue::default();
    let plan_a = playgta6_recomp::stubs::plan_bridge(&pe, &cat);
    let plan_b = playgta6_recomp::stubs::plan_bridge(&pe, &cat);
    assert_eq!(plan_a, plan_b);
    let bridge_a = playgta6_recomp::stubs::render_bridge(&plan_a, &cat);
    let bridge_b = playgta6_recomp::stubs::render_bridge(&plan_b, &cat);
    assert_eq!(bridge_a, bridge_b);
    assert!(bridge_a.manifest.contains("\"ZetaCall\""));
    assert!(bridge_a.manifest.contains("\"AlphaCall\""));
    assert!(bridge_a.source.contains("ZetaCall"));
    assert!(bridge_a.source.contains("AlphaCall"));

    // Build a minimal 2-section PE whose sections intentionally overlap at RVA 0x1000..0x1800:
    // section 0 maps [0x1000, 0x2000) -> file 0x400 (bytes 0x11)
    // section 1 maps [0x1400, 0x2400) -> file 0x1400 (bytes 0x22)
    // RVA 0x1400 MUST resolve to section 0 (file 0x800, byte 0x11) per first-match PE semantics,
    // while RVA 0x2000 MUST resolve to section 1 (file 0x2000, byte 0x22).
    let mut ov = vec![0u8; 0x2400];
    put_bytes(&mut ov, 0, &DOS_MAGIC);
    put_u32(&mut ov, 0x3C, 0x80);
    put_bytes(&mut ov, 0x80, &PE_SIGNATURE);
    let coff = 0x84;
    put_u16(&mut ov, coff, 0x8664);
    put_u16(&mut ov, coff + 2, 2);
    put_u16(&mut ov, coff + 16, 240);
    put_u16(&mut ov, coff + 18, 0x0022);
    let opt = coff + 20;
    put_u16(&mut ov, opt, PE32_PLUS_MAGIC);
    put_u32(&mut ov, opt + 16, 0x1000);
    put_u64(&mut ov, opt + 24, 0x1_4000_0000);
    put_u32(&mut ov, opt + 32, 0x1000);
    put_u32(&mut ov, opt + 36, 0x200);
    put_u32(&mut ov, opt + 56, 0x3000);
    put_u32(&mut ov, opt + 60, 0x400);
    put_u32(&mut ov, opt + 108, 16);
    let sec = opt + 240;
    // Section 0: .s0 [0x1000, 0x2000) -> raw 0x400..0x1400
    put_bytes(&mut ov, sec, b".s0\0\0\0\0\0");
    put_u32(&mut ov, sec + 8, 0x1000);
    put_u32(&mut ov, sec + 12, 0x1000);
    put_u32(&mut ov, sec + 16, 0x1000);
    put_u32(&mut ov, sec + 20, 0x400);
    put_u32(
        &mut ov,
        sec + 36,
        IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_EXECUTE,
    );
    // Section 1: .s1 [0x1400, 0x2400) -> raw 0x1400..0x2400
    let s1 = sec + 40;
    put_bytes(&mut ov, s1, b".s1\0\0\0\0\0");
    put_u32(&mut ov, s1 + 8, 0x1000);
    put_u32(&mut ov, s1 + 12, 0x1400);
    put_u32(&mut ov, s1 + 16, 0x1000);
    put_u32(&mut ov, s1 + 20, 0x1400);
    put_u32(&mut ov, s1 + 36, IMAGE_SCN_MEM_READ);

    ov[0x400..0x1400].fill(0x11);
    ov[0x1400..0x2400].fill(0x22);

    let ov_pe = Pe64::parse(&ov).expect("parse overlapping-section PE");
    assert_eq!(ov_pe.rva_to_file_offset(0x1400), Some(0x800));
    assert_eq!(ov[ov_pe.rva_to_file_offset(0x1400).unwrap()], 0x11);
    assert_eq!(ov_pe.rva_to_file_offset(0x2000), Some(0x2000));
    assert_eq!(ov[ov_pe.rva_to_file_offset(0x2000).unwrap()], 0x22);
    // Also exercise ExceptionDirectory::from_pe on overlapping sections (empty dir).
    let ed = ExceptionDirectory::from_pe(&ov_pe, &ov);
    assert!(ed.entries.is_empty());
}
