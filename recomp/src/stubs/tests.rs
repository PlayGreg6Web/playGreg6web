use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use super::*;
use crate::pe::test_util::build_synthetic_pe64;
use crate::pe::{ImportModule, ImportedSymbol, Pe64};

pub(in crate::stubs) use super::tests_cxx::{compile, find_cxx};
pub(in crate::stubs) use super::tests_runtime::{checkout_catalogue, runtime_root};

pub(in crate::stubs) const MINI_INCLUDE: &str = "mini/pg6_test_shims.h";

/// Miniature shim surface: every type and declaration form the scanner must handle, plus
/// decoys it must ignore. It is also compiled by the tool-gated tests.
pub(in crate::stubs) const MINI_HEADER: &str = r#"// Miniature runtime shim header for generator tests.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

#define PG6_MACRO_DECOY(x) \
    extern "C" void pg6_win32_macro_decoy(void);

struct Pg6Opaque;
struct Pg6Pair {
    uint32_t a;
    uint32_t b;
};
using Pg6Hr = int32_t;
typedef uint64_t Pg6Handle;
using Pg6OpaqueHandle = Pg6Opaque*;
using Pg6Cb = void (*)(void* context, bool canceled);
typedef void (*Pg6OldCb)(int);
enum class Pg6Mode : uint32_t { A = 0, B = 1 };

namespace pg6_decoy {
using Pg6Hr = double;
extern "C" void pg6_win32_namespace_decoy(void);
inline int helper() { return 1; }
}  // namespace pg6_decoy

// extern "C" void pg6_win32_comment_decoy(void);
/* extern "C" void pg6_win32_block_comment_decoy(void); */

extern "C" {

uint64_t pg6_win32_virtual_alloc(uint64_t address,
                                 uint64_t size,
                                 uint32_t allocation_type,
                                 uint32_t protect);
uint32_t pg6_win32_get_tick_count(void);
void pg6_win32_sleep(uint32_t milliseconds);
double pg6_win32_mix_args(int32_t a, double b, const char* c, float d, uint64_t e, float f,
                          int8_t g, Pg6OpaqueHandle h);
float pg6_win32_scale(float x, bool flag);
Pg6Opaque* pg6_win32_echo_ptr(Pg6Opaque* p);
Pg6Handle pg6_win32_open_thing(const char16_t* name, unsigned int flags, std::size_t len);
int pg6_win32_printf_like(const char* format, ...);
Pg6Pair pg6_win32_get_pair(void);
void pg6_win32_take_pair(Pg6Pair pair);
void pg6_win32_with_callback(Pg6OldCb callback);
void pg6_win32_mystery(std::string_view text);
int32_t pg6_win32_dup_a(void);
int32_t pg6_win32_dupa(void);

Pg6Hr pg6_gdk_xtask_queue_create(Pg6Mode work_mode, Pg6Mode completion_mode, Pg6OpaqueHandle* queue);
Pg6Hr pg6_gdk_xtask_queue_submit_callback(Pg6OpaqueHandle queue, uint32_t port, void* context,
                                          Pg6Cb callback);

Pg6Hr pg6_d3d12_d3d12_create_device(void* adapter, uint32_t feature_level, const void* riid,
                                    void** device);

}  // extern "C"

extern "C" uint32_t pg6_gdk_single_decl(uint8_t x = 0) noexcept;
"#;

pub(in crate::stubs) fn mini_headers() -> Vec<ShimHeader> {
    vec![ShimHeader {
        include: MINI_INCLUDE.to_string(),
        text: MINI_HEADER.to_string(),
    }]
}

pub(in crate::stubs) fn mini_catalogue() -> Catalogue {
    Catalogue::scan(&mini_headers())
}

/// The shared synthetic PE with its delay-load IAT field filled in (the fixture leaves it
/// 0): the delay descriptor sits at `.rdata + 0x180` (file offset 0x580), the IAT address
/// at +12, and the table at the free `.rdata + 0x240` (RVA 0x2240).
pub(super) fn synthetic_pe(delay_use_va: bool) -> Pe64 {
    let mut bytes = build_synthetic_pe64(delay_use_va);
    let addr: u32 = if delay_use_va {
        0x0040_0000 + 0x2240
    } else {
        0x2240
    };
    bytes[0x58C..0x590].copy_from_slice(&addr.to_le_bytes());
    Pe64::parse(&bytes).expect("synthetic PE parses")
}

pub(super) fn named(names: &[&str]) -> Vec<ImportedSymbol> {
    names
        .iter()
        .map(|n| ImportedSymbol::ByName {
            hint: 0,
            name: (*n).to_string(),
        })
        .collect()
}

const RICH_API_SET: [&str; 13] = [
    "GetTickCount",
    "Sleep",
    "MixArgs",
    "Scale",
    "EchoPtr",
    "OpenThing",
    "PrintfLike",
    "GetPair",
    "TakePair",
    "WithCallback",
    "Mystery",
    "DupA",
    "NotThere",
];

/// Synthetic PE plus extra modules covering every resolution path.
pub(super) fn rich_pe() -> Pe64 {
    let mut pe = synthetic_pe(false);
    pe.imports.push(ImportModule {
        dll_name: "api-ms-win-core-test-l1-1-0.dll".to_string(),
        iat_rva: 0x3000,
        symbols: named(&RICH_API_SET),
    });
    pe.imports.push(ImportModule {
        dll_name: "XGameRuntime.DLL".to_string(),
        iat_rva: 0x3100,
        symbols: named(&["XTaskQueueSubmitCallback", "SingleDecl"]),
    });
    pe.imports.push(ImportModule {
        dll_name: "unknown.dll".to_string(),
        iat_rva: 0x3200,
        symbols: named(&["Foo"]),
    });
    pe.imports.push(ImportModule {
        dll_name: "KERNEL32".to_string(),
        iat_rva: 0,
        symbols: named(&["VirtualAlloc"]),
    });
    pe
}

pub(super) fn find<'a>(plan: &'a BridgePlan, label: &str) -> &'a ImportBinding {
    plan.imports
        .iter()
        .find(|i| i.label() == label)
        .unwrap_or_else(|| panic!("import {label} missing from plan"))
}

pub(super) fn kinds(shim: &ShimDecl) -> Vec<TypeKind> {
    shim.params.iter().map(|p| p.kind).collect()
}

pub(in crate::stubs) fn temp_dir(tag: &str) -> PathBuf {
    let dir = env::temp_dir().join(format!(
        "playgta6_stubs_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn scanner_reads_extern_c_declarations_and_kinds() {
    use TypeKind::*;
    let catalogue = mini_catalogue();
    let names: Vec<&str> = catalogue.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(catalogue.len(), 18, "{names:?}");
    for decoy in [
        "macro_decoy",
        "namespace_decoy",
        "comment_decoy",
        "block_comment_decoy",
    ] {
        assert!(
            catalogue.get(&format!("pg6_win32_{decoy}")).is_none(),
            "{decoy}"
        );
    }
    assert!(
        catalogue.diagnostics.is_empty(),
        "{:?}",
        catalogue.diagnostics
    );

    let alloc = catalogue.get("pg6_win32_virtual_alloc").unwrap();
    assert_eq!(alloc.include, MINI_INCLUDE);
    assert_eq!(kinds(alloc), [Int, Int, Int, Int]);
    assert_eq!(
        alloc.params[2].spelling, "uint32_t",
        "parameter name stripped"
    );

    let mix = catalogue.get("pg6_win32_mix_args").unwrap();
    assert_eq!(kinds(mix), [Int, F64, Ptr, F32, Int, F32, Int, Ptr]);
    assert_eq!(mix.ret.kind, F64);
    assert_eq!(mix.params[2].spelling, "const char*");
    assert_eq!(mix.params[7].spelling, "Pg6OpaqueHandle");

    let open = catalogue.get("pg6_win32_open_thing").unwrap();
    let spellings: Vec<&str> = open.params.iter().map(|p| p.spelling.as_str()).collect();
    assert_eq!(
        spellings,
        ["const char16_t*", "unsigned int", "std::size_t"]
    );
    assert_eq!(kinds(open), [Ptr, Int, Int]);
    assert_eq!(open.ret.kind, Int, "typedef alias resolved");

    let tick = catalogue.get("pg6_win32_get_tick_count").unwrap();
    assert!(tick.params.is_empty(), "(void) means no parameters");
    assert_eq!(catalogue.get("pg6_win32_sleep").unwrap().ret.kind, Void);
    assert_eq!(catalogue.get("pg6_win32_echo_ptr").unwrap().ret.kind, Ptr);

    let create = catalogue.get("pg6_gdk_xtask_queue_create").unwrap();
    assert_eq!(kinds(create), [Int, Int, Ptr], "enum class is an integer");
    assert_eq!(
        create.ret.kind, Int,
        "global alias wins over the namespaced decoy"
    );

    let single = catalogue.get("pg6_gdk_single_decl").unwrap();
    assert_eq!(kinds(single), [Int]);
    assert_eq!(
        single.params[0].spelling, "uint8_t",
        "default argument stripped"
    );

    let submit = catalogue
        .get("pg6_gdk_xtask_queue_submit_callback")
        .unwrap();
    assert_eq!(kinds(submit), [Ptr, Int, Ptr, FnPtr]);
    assert!(
        submit
            .unsupported_reason()
            .unwrap()
            .contains("parameter 3 `Pg6Cb`")
    );
    let callback = catalogue.get("pg6_win32_with_callback").unwrap();
    assert_eq!(kinds(callback), [FnPtr], "typedef function pointer");

    let printf = catalogue.get("pg6_win32_printf_like").unwrap();
    assert!(printf.variadic);
    assert_eq!(kinds(printf), [Ptr]);
    assert_eq!(
        printf.unsupported_reason().as_deref(),
        Some("variadic parameter list")
    );
    let pair = catalogue.get("pg6_win32_get_pair").unwrap();
    assert_eq!(pair.ret.kind, Struct);
    assert_eq!(
        pair.unsupported_reason().as_deref(),
        Some("returns `Pg6Pair` by value")
    );
    assert_eq!(
        kinds(catalogue.get("pg6_win32_take_pair").unwrap()),
        [Struct]
    );
    assert_eq!(
        kinds(catalogue.get("pg6_win32_mystery").unwrap()),
        [Unknown]
    );
    assert_eq!(alloc.unsupported_reason(), None);
    assert_eq!(mix.unsupported_reason(), None);
}

#[test]
fn scanner_reports_conflicting_redeclarations() {
    let headers = [
        ShimHeader {
            include: "a.h".to_string(),
            text: "extern \"C\" int pg6_win32_f(int x);\n".to_string(),
        },
        ShimHeader {
            include: "b.h".to_string(),
            text: "extern \"C\" { int pg6_win32_f(int); long pg6_win32_g(void); }\n\
                   extern \"C\" double pg6_win32_f(double y);\n"
                .to_string(),
        },
    ];
    let catalogue = Catalogue::scan(&headers);
    assert_eq!(catalogue.len(), 2);
    assert_eq!(catalogue.header_count, 2);
    assert_eq!(catalogue.get("pg6_win32_f").unwrap().include, "a.h");
    assert_eq!(
        catalogue.diagnostics.len(),
        1,
        "{:?}",
        catalogue.diagnostics
    );
    assert!(catalogue.diagnostics[0].contains("pg6_win32_f"));
}

#[test]
fn dll_families_and_name_keys() {
    for dll in [
        "KERNEL32.dll",
        "kernel32.DLL",
        "kernel32",
        "KernelBase.dll",
        "api-ms-win-core-synch-l1-2-0.dll",
        "API-MS-WIN-CORE-FILE-L1-1-0.DLL",
        "ext-ms-win-ntuser-window-l1-1-0.dll",
        "WINHTTP.dll",
        "ADVAPI32.dll",
        "bcrypt.dll",
        "USER32.dll",
        "combase.dll",
        "ole32.dll",
    ] {
        assert_eq!(shim_prefix_for_dll(dll), Some("pg6_win32_"), "{dll}");
    }
    assert_eq!(
        shim_prefix_for_dll("WS2_32.dll"),
        Some("pg6_ws2_"),
        "the Winsock ordinal family first, pg6_win32_ second"
    );
    assert_eq!(shim_prefix_for_dll("XGameRuntime.dll"), Some("pg6_gdk_"));
    assert_eq!(
        shim_prefix_for_dll("Microsoft.Xbox.Services.141.GDK.C.Thunks.dll"),
        Some("pg6_gdk_")
    );
    assert_eq!(shim_prefix_for_dll("d3d12_xs.dll"), Some("pg6_d3d12_"));
    assert_eq!(shim_prefix_for_dll("D3D12_X.DLL"), Some("pg6_d3d12_"));
    assert_eq!(shim_prefix_for_dll("gdi32.dll"), None);
    assert_eq!(shim_prefix_for_dll("kernel32.dll.bak"), None);

    assert_eq!(name_key("CreateFileW"), name_key("create_file_w"));
    assert_eq!(name_key("GetTickCount64"), name_key("get_tick_count64"));
    assert_eq!(
        name_key("InitializeSRWLock"),
        name_key("initialize_srw_lock")
    );
    assert_eq!(name_key("XTaskQueueCreate"), name_key("xtask_queue_create"));
    assert_ne!(name_key("CreateEventA"), name_key("create_event_w"));
}

#[test]
fn plan_binds_synthetic_imports_and_delay_imports() {
    let catalogue = mini_catalogue();
    for delay_use_va in [false, true] {
        let plan = plan_bridge(&synthetic_pe(delay_use_va), &catalogue);
        let summary: Vec<(String, Option<u32>, bool, Option<&str>)> = plan
            .imports
            .iter()
            .map(|i| (i.label(), i.slot_rva, i.delay_load, i.bound_shim()))
            .collect();
        assert_eq!(
            summary,
            [
                (
                    "KERNEL32.dll!VirtualAlloc".to_string(),
                    Some(0x20C0),
                    false,
                    Some("pg6_win32_virtual_alloc")
                ),
                ("KERNEL32.dll!#42".to_string(), Some(0x20C8), false, None),
                (
                    "xgameruntime.dll!XTaskQueueCreate".to_string(),
                    Some(0x20E0),
                    false,
                    Some("pg6_gdk_xtask_queue_create")
                ),
                (
                    "d3d12_xs.dll!D3D12CreateDevice".to_string(),
                    Some(0x2240),
                    true,
                    Some("pg6_d3d12_d3d12_create_device")
                ),
                ("d3d12_xs.dll!#99".to_string(), Some(0x2248), true, None),
            ],
            "delay_use_va = {delay_use_va}"
        );
        assert_eq!(
            find(&plan, "KERNEL32.dll!#42").resolution,
            Resolution::Unresolved(Unresolved::ByOrdinal)
        );
        assert_eq!(plan.bound_count(), 3);
        assert_eq!(plan.unresolved_count(), 2);
        let indices: Vec<usize> = plan.imports.iter().map(|i| i.index).collect();
        assert_eq!(indices, [0, 1, 2, 3, 4]);
    }
}

#[test]
fn plan_reports_every_unresolved_reason() {
    let plan = plan_bridge(&rich_pe(), &mini_catalogue());
    let api = "api-ms-win-core-test-l1-1-0.dll";
    for (name, shim) in [
        ("GetTickCount", "pg6_win32_get_tick_count"),
        ("Sleep", "pg6_win32_sleep"),
        ("MixArgs", "pg6_win32_mix_args"),
        ("Scale", "pg6_win32_scale"),
        ("EchoPtr", "pg6_win32_echo_ptr"),
        ("OpenThing", "pg6_win32_open_thing"),
    ] {
        assert_eq!(
            find(&plan, &format!("{api}!{name}")).bound_shim(),
            Some(shim)
        );
    }
    let unresolved = |label: &str| match &find(&plan, label).resolution {
        Resolution::Unresolved(why) => why.clone(),
        Resolution::Bound { shim } => panic!("{label} unexpectedly bound to {shim}"),
    };
    for name in [
        "PrintfLike",
        "GetPair",
        "TakePair",
        "WithCallback",
        "Mystery",
    ] {
        assert_eq!(
            unresolved(&format!("{api}!{name}")).code(),
            "unmarshalable",
            "{name}"
        );
    }
    assert_eq!(
        unresolved(&format!("{api}!DupA")),
        Unresolved::Ambiguous {
            candidates: vec!["pg6_win32_dup_a".to_string(), "pg6_win32_dupa".to_string()]
        }
    );
    assert_eq!(
        unresolved(&format!("{api}!NotThere")),
        Unresolved::NoShim {
            prefix: "pg6_win32_"
        }
    );
    assert_eq!(
        unresolved("XGameRuntime.DLL!XTaskQueueSubmitCallback"),
        Unresolved::Unmarshalable {
            shim: "pg6_gdk_xtask_queue_submit_callback".to_string(),
            reason: "parameter 3 `Pg6Cb` is a host function pointer (guest callbacks need \
                     a trampoline)"
                .to_string()
        }
    );
    assert_eq!(
        find(&plan, "XGameRuntime.DLL!SingleDecl").bound_shim(),
        Some("pg6_gdk_single_decl"),
        "DLL names are case-insensitive"
    );
    assert_eq!(unresolved("unknown.dll!Foo"), Unresolved::UnknownDll);
    let slotless = find(&plan, "KERNEL32!VirtualAlloc");
    assert_eq!(slotless.slot_rva, None);
    assert_eq!(slotless.bound_shim(), Some("pg6_win32_virtual_alloc"));
    assert_eq!(
        find(&plan, &format!("{api}!NotThere")).slot_rva,
        Some(0x3060)
    );

    assert_eq!(plan.imports.len(), 5 + 13 + 2 + 1 + 1);
    assert_eq!(plan.bound_count(), 3 + 6 + 1 + 1);
    let coverage = plan.coverage_by_dll();
    assert_eq!(
        coverage
            .iter()
            .find(|(d, _, _)| d == "KERNEL32.dll")
            .map(|(_, b, u)| (*b, *u)),
        Some((2, 1)),
        "KERNEL32.dll and KERNEL32 merge: {coverage:?}"
    );
    assert_eq!(coverage.len(), 5, "{coverage:?}");
}

#[test]
fn guest_state_thunks_bind_by_export_table_and_ordinal() {
    let mut headers = mini_headers();
    headers.push(ShimHeader {
        include: "os/xbox_scarlett_guest.h".to_string(),
        text: "extern \"C\" {
               void pg6_gthunk_dstorage_get_factory(void* state);
               void pg6_gthunk_game_input_create(void* state);
               void pg6_gthunk_only_in_table(void* state);
               }
"
        .to_string(),
    });
    // The guest-callable registration table (xbox_scarlett_guest.cpp shape).
    headers.push(ShimHeader {
        include: "os/xbox_scarlett_guest.cpp".to_string(),
        text: "static const GuestExport kExports[] = {
               {\"XCRDAPI.dll\", \"DStorageGetFactory\", 0, &pg6_gthunk_dstorage_get_factory},
               {\"GameInput.dll\", \"GameInputCreate\", 1, &pg6_gthunk_game_input_create},
               {\"Console.dll\", \"OnlyInTable\", 0, &pg6_gthunk_only_in_table},
               };
               extern \"C\" void pg6_gthunk_not_a_decl_in_a_source(void* state) {}
"
        .to_string(),
    });
    let catalogue = Catalogue::scan(&headers);
    assert!(
        catalogue.get("pg6_gthunk_not_a_decl_in_a_source").is_none(),
        "sources are scanned for tables only"
    );
    assert_eq!(
        catalogue.ordinal_import_name("GAMEINPUT", 1),
        Some("GameInputCreate")
    );
    assert_eq!(catalogue.ordinal_import_name("GameInput.dll", 2), None);
    assert_eq!(catalogue.ordinal_import_name("KERNEL32.dll", 1), None);
    let mut pe = synthetic_pe(false);
    pe.imports.push(ImportModule {
        dll_name: "GameInput.dll".to_string(),
        iat_rva: 0x3200,
        symbols: vec![
            ImportedSymbol::ByOrdinal { ordinal: 1 },
            ImportedSymbol::ByOrdinal { ordinal: 2 },
        ],
    });
    pe.imports.push(ImportModule {
        dll_name: "XCRDAPI.dll".to_string(),
        iat_rva: 0x3000,
        symbols: named(&["DStorageGetFactory", "DStorageSomethingElse"]),
    });
    pe.imports.push(ImportModule {
        dll_name: "xmem.dll".to_string(),
        iat_rva: 0x3100,
        symbols: named(&["DStorageGetFactory"]),
    });
    pe.imports.push(ImportModule {
        dll_name: "Console.dll".to_string(),
        iat_rva: 0x3300,
        symbols: named(&["OnlyInTable", "DStorageGetFactory"]),
    });
    let plan = plan_bridge(&pe, &catalogue);
    assert_eq!(
        find(&plan, "XCRDAPI.dll!DStorageGetFactory").bound_shim(),
        Some("pg6_gthunk_dstorage_get_factory")
    );
    assert_eq!(
        find(&plan, "XCRDAPI.dll!DStorageSomethingElse").resolution,
        Resolution::Unresolved(Unresolved::NoShim {
            prefix: "pg6_xbox_"
        })
    );
    assert_eq!(
        find(&plan, "xmem.dll!DStorageGetFactory").bound_shim(),
        Some("pg6_gthunk_dstorage_get_factory"),
        "a DLL with a shim family binds guest-state thunks by name key"
    );
    assert_eq!(
        find(&plan, "Console.dll!OnlyInTable").bound_shim(),
        Some("pg6_gthunk_only_in_table"),
        "a table entry binds its guest-state thunk under exactly its DLL, family or not"
    );
    assert_eq!(
        find(&plan, "Console.dll!DStorageGetFactory").resolution,
        Resolution::Unresolved(Unresolved::UnknownDll),
        "no name-key thunks for a DLL without a family"
    );
    assert_eq!(
        find(&plan, "GameInput.dll!#1").bound_shim(),
        Some("pg6_gthunk_game_input_create"),
        "GameInput ordinal 1 is GameInputCreate (from the table)"
    );
    assert_eq!(
        find(&plan, "GameInput.dll!#2").resolution,
        Resolution::Unresolved(Unresolved::ByOrdinal)
    );
}

#[test]
fn guest_state_thunks_take_precedence_over_shims() {
    let mut headers = mini_headers();
    headers.push(ShimHeader {
        include: "guest/cb.h".to_string(),
        text: "extern \"C\" {\n\
               void pg6_gthunk_xtask_queue_submit_callback(void* state);\n\
               void pg6_gthunk_with_callback(void* state);\n\
               int pg6_gthunk_sleep(void* state);\n\
               void pg6_gthunk_not_imported(void* state);\n\
               }\n"
        .to_string(),
    });
    let catalogue = Catalogue::scan(&headers);
    let plan = plan_bridge(&rich_pe(), &catalogue);
    let api = "api-ms-win-core-test-l1-1-0.dll";
    assert_eq!(
        find(&plan, "XGameRuntime.DLL!XTaskQueueSubmitCallback").bound_shim(),
        Some("pg6_gthunk_xtask_queue_submit_callback"),
        "function-pointer shim replaced by the guest-state thunk"
    );
    assert_eq!(
        find(&plan, &format!("{api}!WithCallback")).bound_shim(),
        Some("pg6_gthunk_with_callback")
    );
    assert_eq!(
        find(&plan, &format!("{api}!Sleep")).bound_shim(),
        Some("pg6_win32_sleep"),
        "only `void (void*)` declarations are guest-state thunks"
    );
    assert_eq!(plan.bound_count(), 3 + 6 + 1 + 1 + 2);

    let source = render_bridge(&plan, &catalogue).source;
    let name = find(&plan, "XGameRuntime.DLL!XTaskQueueSubmitCallback").thunk_name();
    let start = source
        .find(&format!("void {name}(void* state) {{"))
        .expect("forwarding thunk");
    let end = start + source[start..].find("\n}\n").expect("thunk end");
    assert_eq!(
        &source[start..end],
        format!("void {name}(void* state) {{\n    pg6_gthunk_xtask_queue_submit_callback(state);")
    );
    assert!(source.contains("#include \"guest/cb.h\""));
}

#[test]
fn guest_state_thunks_sharing_a_name_key_bind_by_exact_name() {
    let mut headers = mini_headers();
    headers.push(ShimHeader {
        include: "guest/cb.h".to_string(),
        text: "extern \"C\" {\n\
               void pg6_gthunk_exit(void* state);\n\
               void pg6_gthunk__exit(void* state);\n\
               void pg6_gthunk__cexit(void* state);\n\
               void pg6_gthunk__c_exit(void* state);\n\
               void pg6_gthunk_crt_atexit(void* state);\n\
               void pg6_gthunk_foo_bar(void* state);\n\
               void pg6_gthunk_foobar_(void* state);\n\
               }\n"
        .to_string(),
    });
    let catalogue = Catalogue::scan(&headers);
    let mut pe = synthetic_pe(false);
    pe.imports.push(ImportModule {
        dll_name: "api-ms-win-crt-runtime-l1-1-0.dll".to_string(),
        iat_rva: 0x3000,
        symbols: named(&[
            "exit",
            "_exit",
            "_cexit",
            "_c_exit",
            "_crt_atexit",
            "FooBar",
        ]),
    });
    let plan = plan_bridge(&pe, &catalogue);
    let dll = "api-ms-win-crt-runtime-l1-1-0.dll";
    for (import, thunk) in [
        ("exit", "pg6_gthunk_exit"),
        ("_exit", "pg6_gthunk__exit"),
        ("_cexit", "pg6_gthunk__cexit"),
        ("_c_exit", "pg6_gthunk__c_exit"),
        ("_crt_atexit", "pg6_gthunk_crt_atexit"),
    ] {
        assert_eq!(
            find(&plan, &format!("{dll}!{import}")).bound_shim(),
            Some(thunk),
            "{import}"
        );
    }
    // The runtime's real declarations scan the same way.
    let runtime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../runtime");
    let header = load_shim_header(
        &runtime.join("guest").join("guest_callbacks.h"),
        Some(&runtime),
    )
    .expect("guest_callbacks.h");
    let real = Catalogue::scan(&[header]);
    assert!(real.diagnostics.is_empty(), "{:?}", real.diagnostics);
    let real_plan = plan_bridge(&pe, &real);
    for import in ["exit", "_exit", "_cexit", "_c_exit", "_crt_atexit"] {
        let bound = find(&real_plan, &format!("{dll}!{import}"))
            .bound_shim()
            .map(str::to_string);
        assert_eq!(
            bound,
            Some(format!("pg6_gthunk_{import}").replace("pg6_gthunk__crt", "pg6_gthunk_crt")),
            "{import}"
        );
    }

    let foo = find(&plan, &format!("{dll}!FooBar"));
    assert_eq!(foo.bound_shim(), None);
    assert!(
        matches!(
            &foo.resolution,
            Resolution::Unresolved(Unresolved::Ambiguous { candidates }) if candidates.len() == 2
        ),
        "{:?}",
        foo.resolution
    );
}

#[test]
fn thunks_marshal_win64_registers_stack_and_xmm() {
    let catalogue = mini_catalogue();
    let plan = plan_bridge(&rich_pe(), &catalogue);
    let source = render_bridge(&plan, &catalogue).source;
    let thunk = |label: &str| -> String {
        let name = find(&plan, label).thunk_name();
        let start = source
            .find(&format!("void {name}(void* state) {{"))
            .unwrap_or_else(|| panic!("thunk for {label} missing"));
        let end = start + source[start..].find("\n}\n").expect("thunk end");
        source[start..end].to_string()
    };
    let api = "api-ms-win-core-test-l1-1-0.dll";

    // 0 args, integer result.
    let t = thunk(&format!("{api}!GetTickCount"));
    assert!(
        t.contains("const auto result = pg6_win32_get_tick_count();"),
        "{t}"
    );
    assert!(
        t.contains("pg6_seam_set_gpr(state, 0, pg6_ret_int(result));"),
        "{t}"
    );
    assert!(t.contains("pg6_seam_return(state);"), "{t}");
    assert!(!t.contains("rsp"), "{t}");
    // A guest exception raised inside the shim returns before the result store and the pop.
    let check = t
        .find(
            "if (pg6_seam_unwind_pending(state)) {
        return;
    }",
        )
        .unwrap_or_else(|| {
            panic!(
                "unwind check in
{t}"
            )
        });
    assert!(check < t.find("pg6_seam_set_gpr(state, 0").unwrap(), "{t}");

    // 1 arg, void result leaves rax alone.
    let t = thunk(&format!("{api}!Sleep"));
    assert!(
        t.contains("pg6_win32_sleep(\n        pg6_arg_int<uint32_t>(pg6_seam_get_gpr(state, 1)));"),
        "{t}"
    );
    assert!(!t.contains("set_gpr(state, 0"), "{t}");
    assert!(
        t.find("pg6_seam_unwind_pending(state)").unwrap()
            < t.find("pg6_seam_return(state)").unwrap(),
        "{t}"
    );

    // 4 integer args: rcx rdx r8 r9.
    let t = thunk("KERNEL32.dll!VirtualAlloc");
    for (i, reg) in [(0, 1), (1, 2), (2, 8), (3, 9)] {
        let ty = if i < 2 { "uint64_t" } else { "uint32_t" };
        assert!(
            t.contains(&format!(
                "pg6_arg_int<{ty}>(pg6_seam_get_gpr(state, {reg}))"
            )),
            "{t}"
        );
    }
    assert!(!t.contains("rsp"), "{t}");

    // 8 mixed args: positional xmm for floats, stack slots past the shadow space.
    let t = thunk(&format!("{api}!MixArgs"));
    let expected = [
        "const uint64_t rsp = pg6_seam_get_gpr(state, 4);",
        "pg6_arg_int<int32_t>(pg6_seam_get_gpr(state, 1))",
        "pg6_f64_from_bits(pg6_seam_get_xmm_lo(state, 1))",
        "pg6_arg_ptr<const char*>(pg6_seam_get_gpr(state, 8))",
        "pg6_f32_from_bits(pg6_seam_get_xmm_lo(state, 3))",
        "pg6_arg_int<uint64_t>(pg6_seam_load_u64(rsp + kPg6SeamStackArgOffset + 0))",
        "pg6_f32_from_bits(pg6_seam_load_u64(rsp + kPg6SeamStackArgOffset + 8))",
        "pg6_arg_int<int8_t>(pg6_seam_load_u64(rsp + kPg6SeamStackArgOffset + 16))",
        "pg6_arg_ptr<Pg6OpaqueHandle>(pg6_seam_load_u64(rsp + kPg6SeamStackArgOffset + 24))",
        "pg6_seam_set_xmm_lo(state, 0, pg6_bits_from_f64(result));",
    ];
    let mut pos = 0;
    for line in expected {
        let found = t[pos..]
            .find(line)
            .unwrap_or_else(|| panic!("{line} in\n{t}"));
        pos += found + line.len();
    }

    let t = thunk(&format!("{api}!Scale"));
    assert!(
        t.contains("pg6_f32_from_bits(pg6_seam_get_xmm_lo(state, 0))"),
        "{t}"
    );
    assert!(
        t.contains("pg6_arg_int<bool>(pg6_seam_get_gpr(state, 2))"),
        "{t}"
    );
    assert!(t.contains("pg6_bits_from_f32(result)"), "{t}");

    let t = thunk(&format!("{api}!EchoPtr"));
    assert!(
        t.contains("pg6_seam_set_gpr(state, 0, pg6_seam_guest_addr(result));"),
        "{t}"
    );
}

#[test]
fn unresolved_imports_get_logging_trap_stubs() {
    let catalogue = mini_catalogue();
    let plan = plan_bridge(&rich_pe(), &catalogue);
    let out = render_bridge(&plan, &catalogue);

    let foo = find(&plan, "unknown.dll!Foo");
    assert!(out.source.contains(&format!(
        "void {}(void* state) {{\n    static std::atomic<bool> logged{{false}};\n    \
         pg6_unresolved(state, logged, \"unresolved import unknown.dll!Foo (slot 0x3200): \
         no runtime shim family for this DLL\");\n}}",
        foo.thunk_name()
    )));
    assert!(out.source.contains(
        "\"unresolved import KERNEL32.dll!#42 (slot 0x20c8): imported by ordinal; no runtime \
         export table declares this ordinal\""
    ));
    assert!(
        out.source
            .contains("if (!logged.exchange(true)) {\n        pg6_seam_log(message);")
    );
    assert!(out.source.contains("pg6_seam_trap_unresolved(state);"));
    assert!(
        out.seam
            .contains("[[noreturn]] inline void pg6_seam_trap_unresolved")
    );
    assert!(out.seam.contains("std::abort();"));
    assert!(out.seam.contains("playgta6::os::log(message);"));
    // Pointers use the lifter's translation (host = base + VA), null maps to null.
    let base = crate::lift::GUEST_BASE_SYMBOL;
    assert!(out.seam.contains("#include \"abi/playgta6_abi.h\""));
    assert!(
        out.seam
            .contains(&format!("static_cast<uintptr_t>({base} + guest_va)"))
    );
    assert!(
        out.seam
            .contains(&format!("reinterpret_cast<uintptr_t>(host)) - {base}"))
    );
    assert!(out.seam.contains("return guest_va == 0 ? nullptr"));
    assert!(out.seam.contains("return host == nullptr"));

    // Imports without an IAT slot appear in the manifest only.
    let slotless = find(&plan, "KERNEL32!VirtualAlloc");
    assert!(!out.source.contains(&format!("{}(", slotless.thunk_name())));
    assert!(out.manifest.contains(&format!(
        "\"index\": {}, \"dll\": \"KERNEL32\", \"name\": \"VirtualAlloc\", \"ordinal\": null, \
         \"slot_rva\": null, \"delay_load\": false, \"thunk\": null, \"status\": \"bound\"",
        slotless.index
    )));
}

#[test]
fn table_is_sorted_by_slot_and_flags_entries() {
    let catalogue = mini_catalogue();
    let mut pe = rich_pe();
    // Move a module below the others so table order differs from plan order.
    pe.imports.push(ImportModule {
        dll_name: "kernel32.dll".to_string(),
        iat_rva: 0x1800,
        symbols: named(&["Sleep"]),
    });
    let plan = plan_bridge(&pe, &catalogue);
    let source = render_bridge(&plan, &catalogue).source;
    let table = &source[source.find("const Pg6ImportThunk kThunks[] = {").unwrap()..];
    let table = &table[..table.find("};").unwrap()];
    let slots: Vec<u32> = table
        .lines()
        .filter_map(|l| l.trim().strip_prefix("{0x"))
        .map(|l| u32::from_str_radix(&l[..8], 16).unwrap())
        .collect();
    assert_eq!(
        slots.len(),
        plan.imports.iter().filter(|i| i.slot_rva.is_some()).count()
    );
    assert!(slots.windows(2).all(|w| w[0] < w[1]), "{slots:x?}");
    assert_eq!(slots[0], 0x1800);
    assert!(table.contains(
        "{0x000020c0u, kPg6ImportBound, 0u, \"KERNEL32.dll\", \"VirtualAlloc\", \
         \"pg6_win32_virtual_alloc\", &pg6_import_0},"
    ));
    assert!(table.contains(
        "{0x000020c8u, kPg6ImportByOrdinal, 42u, \"KERNEL32.dll\", nullptr, nullptr, \
         &pg6_import_1},"
    ));
    assert!(table.contains(&format!(
        "{{0x00002248u, kPg6ImportDelayLoad | kPg6ImportByOrdinal, 99u, \"d3d12_xs.dll\", \
         nullptr, nullptr, &{}}},",
        find(&plan, "d3d12_xs.dll!#99").thunk_name()
    )));
    assert!(source.contains(&format!("pg6_import_thunk_count = {};", slots.len())));
}

#[test]
fn output_is_deterministic() {
    let headers = vec![
        ShimHeader {
            include: "os/a.h".to_string(),
            text: "extern \"C\" void pg6_win32_sleep(uint32_t ms);\n".to_string(),
        },
        ShimHeader {
            include: "os/b.h".to_string(),
            text: "extern \"C\" uint64_t pg6_win32_virtual_alloc(uint64_t a, uint64_t s, \
                   uint32_t t, uint32_t p);\n"
                .to_string(),
        },
    ];
    let mut reversed = headers.clone();
    reversed.reverse();
    let pe = rich_pe();
    let render = |h: &[ShimHeader]| {
        let catalogue = Catalogue::scan(h);
        render_bridge(&plan_bridge(&pe, &catalogue), &catalogue)
    };
    let first = render(&headers);
    assert_eq!(first, render(&headers));
    assert_eq!(first, render(&reversed), "header order does not matter");
    assert!(
        first
            .source
            .contains("#include \"os/a.h\"\n#include \"os/b.h\"\n")
    );

    let dir = temp_dir("determinism");
    let written = first.write_to(&dir.join("one")).expect("write");
    let rewritten = render(&headers).write_to(&dir.join("two")).expect("write");
    assert_eq!(written.len(), 4);
    for (a, b) in written.iter().zip(&rewritten) {
        assert_eq!(a.file_name(), b.file_name());
        assert_eq!(
            fs::read(a).unwrap(),
            fs::read(b).unwrap(),
            "{}",
            a.display()
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn manifest_and_coverage_list_names_only() {
    let catalogue = mini_catalogue();
    let plan = plan_bridge(&rich_pe(), &catalogue);
    let out = render_bridge(&plan, &catalogue);
    let manifest = &out.manifest;
    assert!(manifest.starts_with("{\n  \"format\": \"playgta6-import-bridge\",\n"));
    assert!(manifest.contains("\"catalogue\": {\"headers\": 1, \"shims\": 18},"));
    assert!(
        manifest.contains("\"summary\": {\"imports\": 22, \"bound\": 11, \"unresolved\": 11},")
    );
    assert!(manifest.contains(
        "{\"index\": 0, \"dll\": \"KERNEL32.dll\", \"name\": \"VirtualAlloc\", \"ordinal\": null, \
         \"slot_rva\": \"0x20c0\", \"delay_load\": false, \"thunk\": \"pg6_import_0\", \
         \"status\": \"bound\", \"shim\": \"pg6_win32_virtual_alloc\", \
         \"header\": \"mini/pg6_test_shims.h\", \"params\": [\"int\", \"int\", \"int\", \"int\"], \
         \"ret\": \"int\"}"
    ));
    assert!(manifest.contains(&format!(
        "\"name\": null, \"ordinal\": 99, \"slot_rva\": \"0x2248\", \"delay_load\": true, \
         \"thunk\": \"{}\", \"status\": \"unresolved\", \"reason\": \"ordinal\"",
        find(&plan, "d3d12_xs.dll!#99").thunk_name()
    )));
    assert!(manifest.contains("\"reason\": \"ambiguous\""));
    assert!(manifest.contains("\"reason\": \"unknown_dll\""));
    assert!(manifest.contains("\"reason\": \"no_shim\""));
    assert!(manifest.contains("\"params\": [\"int\", \"f64\", \"ptr\", \"f32\", \"int\", \"f32\", \"int\", \"ptr\"], \"ret\": \"f64\""));
    let opens = manifest.matches('{').count();
    assert_eq!(opens, manifest.matches('}').count());
    assert_eq!(manifest.matches('[').count(), manifest.matches(']').count());

    let coverage = render_coverage(&plan, &catalogue);
    assert!(coverage.starts_with(
        "Import bridge: 22 imports, 11 bound, 11 unresolved (18 shims from 1 headers)\n"
    ));
    assert!(coverage.contains("unknown.dll!Foo: no runtime shim family for this DLL\n"));
    let row = |dll: &str| -> Vec<&str> {
        coverage
            .lines()
            .find(|l| l.trim_start().starts_with(&format!("{dll} ")))
            .map(|l| l.split_whitespace().collect())
            .unwrap_or_default()
    };
    assert_eq!(
        row("xgameruntime.dll"),
        ["xgameruntime.dll", "2", "1"],
        "{coverage}"
    );
    assert_eq!(
        row("KERNEL32.dll"),
        ["KERNEL32.dll", "2", "1"],
        "{coverage}"
    );
}

#[test]
fn escapes_hostile_symbol_names() {
    let mut pe = synthetic_pe(false);
    pe.imports.push(ImportModule {
        dll_name: "evil\".dll".to_string(),
        iat_rva: 0x4000,
        symbols: named(&["a\\b\n*/\u{e9}"]),
    });
    let catalogue = mini_catalogue();
    let out = render_bridge(&plan_bridge(&pe, &catalogue), &catalogue);
    assert!(
        out.source
            .contains("// evil\".dll!a?b?*/? -> unresolved (slot 0x4000)\n")
    );
    assert!(
        out.source
            .contains("\"evil\\\".dll\", \"a\\\\b\\012*/\\303\\251\"")
    );
    assert!(
        out.manifest
            .contains("\"dll\": \"evil\\\".dll\", \"name\": \"a\\\\b\\n*/\u{e9}\"")
    );
}

#[test]
fn empty_import_table_still_renders() {
    let mut pe = synthetic_pe(false);
    pe.imports.clear();
    pe.delay_imports.clear();
    let catalogue = mini_catalogue();
    let out = render_bridge(&plan_bridge(&pe, &catalogue), &catalogue);
    assert!(
        out.source
            .contains("const Pg6ImportThunk* const pg6_import_thunks = nullptr;")
    );
    assert!(out.source.contains("pg6_import_thunk_count = 0;"));
    assert!(
        out.manifest
            .contains("\"dlls\": [],\n  \"imports\": []\n}\n")
    );
}
