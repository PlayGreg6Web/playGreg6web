use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use super::tests::{
    MINI_HEADER, MINI_INCLUDE, find, mini_catalogue, rich_pe, synthetic_pe, temp_dir,
};
use super::tests_runtime::{checkout_catalogue, real_catalogue_and_pe, runtime_root};
use super::*;
use crate::pe::ImportModule;

pub(in crate::stubs) enum Cxx {
    Gnu(String),
    Msvc(String),
}

/// `$CXX`, else the first of `c++`, `g++`, `clang++`, `cl` that runs.
pub(in crate::stubs) fn find_cxx() -> Option<Cxx> {
    let candidates: Vec<String> = match env::var("CXX") {
        Ok(cxx) if !cxx.trim().is_empty() => vec![cxx],
        _ => ["c++", "g++", "clang++", "cl"].map(String::from).to_vec(),
    };
    candidates.into_iter().find_map(|cxx| {
        let msvc = Path::new(&cxx)
            .file_stem()
            .is_some_and(|s| s.eq_ignore_ascii_case("cl"));
        let probe = if msvc {
            Command::new(&cxx).arg("/?").output()
        } else {
            Command::new(&cxx).arg("--version").output()
        };
        let cxx = if msvc { Cxx::Msvc(cxx) } else { Cxx::Gnu(cxx) };
        probe.is_ok_and(|o| o.status.success()).then_some(cxx)
    })
}

/// Compile `sources`; link into `exe` when given, otherwise check syntax only.
pub(in crate::stubs) fn compile(
    cxx: &Cxx,
    sources: &[PathBuf],
    includes: &[PathBuf],
    exe: Option<&Path>,
    strict: bool,
    work_dir: &Path,
) {
    let mut cmd = match cxx {
        Cxx::Gnu(c) => {
            let mut cmd = Command::new(c);
            cmd.arg("-std=c++20");
            if strict {
                cmd.args(["-Wall", "-Wextra", "-Werror"]);
            }
            for inc in includes {
                cmd.arg(format!("-I{}", inc.display()));
            }
            cmd.args(sources);
            match exe {
                Some(exe) => cmd.arg("-o").arg(exe),
                None => cmd.arg("-fsyntax-only"),
            };
            cmd
        }
        Cxx::Msvc(c) => {
            let mut cmd = Command::new(c);
            cmd.args(["/nologo", "/std:c++20", "/EHsc"]);
            if strict {
                cmd.args(["/W4", "/WX"]);
            }
            for inc in includes {
                cmd.arg(format!("/I{}", inc.display()));
            }
            cmd.args(sources);
            match exe {
                Some(exe) => cmd.arg(format!("/Fe{}", exe.display())),
                None => cmd.arg("/Zs"),
            };
            cmd
        }
    };
    let output = cmd
        .current_dir(work_dir)
        .output()
        .expect("run C++ compiler");
    assert!(
        output.status.success(),
        "C++ compile failed:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

const HARNESS: &str = r#"// Executes generated import thunks against host-side fake shims.
#include "pg6_import_thunks.h"
#include "pg6_guest_seam.h"
#include "mini/pg6_test_shims.h"

#include <cstdio>
#include <cstring>
#include <string_view>
#ifdef _MSC_VER
#include <stdlib.h>
#endif

namespace playgta6::os {
void log(std::string_view message) {
    std::fprintf(stderr, "LOG: %.*s\n", static_cast<int>(message.size()), message.data());
    std::fflush(stderr);
}
}  // namespace playgta6::os

// The runtime's guest -> host translation base. Identity, like the browser build: the fake shims
// store host pointers through out-parameters (`*queue = &g_marker`), which the bridge does not
// translate (see "Guest-state seam" in stubs.rs).
extern "C" {
uint64_t __playgta6_guest_base = 0;
}

namespace {
int g_failures = 0;
#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__, #cond);   \
            ++g_failures;                                                             \
        }                                                                             \
    } while (0)

alignas(16) unsigned char g_state[704];
bool g_raise = false;
uint64_t g_stack[32];
const char g_text[] = "hi";
const char16_t g_wide[] = u"ok";
int g_marker = 0;
uint32_t g_slept = 0;
uint64_t g_alloc[4];

uint64_t addr(const void* p) { return pg6_seam_guest_addr(p); }
uint64_t f32_bits(float v) { uint32_t b; std::memcpy(&b, &v, 4); return b; }
uint64_t f64_bits(double v) { uint64_t b; std::memcpy(&b, &v, 8); return b; }
uint64_t rax() { return pg6_seam_get_gpr(g_state, 0); }

void reset() {
    std::memset(g_state, 0, sizeof g_state);
    std::memset(g_stack, 0, sizeof g_stack);
    g_stack[8] = 0x1400010FFull;  // return address pushed by the guest call
    pg6_seam_set_gpr(g_state, 4, addr(&g_stack[8]));
}

void call_slot(uint32_t slot) {
    const Pg6ImportThunk* thunk = pg6_find_import_thunk(slot);
    CHECK(thunk != nullptr);
    if (thunk == nullptr) {
        return;
    }
    const uint64_t rsp = pg6_seam_get_gpr(g_state, 4);
    thunk->thunk(g_state);
    CHECK(pg6_seam_get_gpr(g_state, 4) == rsp + 8);
}
}  // namespace

extern "C" uint64_t pg6_win32_virtual_alloc(uint64_t address, uint64_t size, uint32_t type,
                                            uint32_t protect) {
    g_alloc[0] = address;
    g_alloc[1] = size;
    g_alloc[2] = type;
    g_alloc[3] = protect;
    return 0x7000000u;
}
extern "C" uint32_t pg6_win32_get_tick_count(void) {
    if (g_raise) {
        // A nested guest call raised: the state holds the restored context.
        pg6_seam_set_gpr(g_state, 0, 0xC0FFEEu);
        pg6_seam_set_gpr(g_state, 4, 0x5000u);
        g_state[kPg6SeamUnwindPendingOffset] = 1;
    }
    return 0xFFFFFFF0u;
}
extern "C" void pg6_win32_sleep(uint32_t milliseconds) { g_slept = milliseconds; }
extern "C" double pg6_win32_mix_args(int32_t a, double b, const char* c, float d, uint64_t e,
                                     float f, int8_t g, Pg6OpaqueHandle h) {
    CHECK(a == -5);
    CHECK(b == 2.5);
    CHECK(c == g_text);
    CHECK(d == 1.25f);
    CHECK(e == 0x1122334455667788ull);
    CHECK(f == -3.5f);
    CHECK(g == -2);
    CHECK(h == reinterpret_cast<Pg6OpaqueHandle>(&g_marker));
    return 42.75;
}
extern "C" float pg6_win32_scale(float x, bool flag) { return flag ? x * 2.0f : x; }
extern "C" Pg6Opaque* pg6_win32_echo_ptr(Pg6Opaque* p) { return p; }
extern "C" Pg6Handle pg6_win32_open_thing(const char16_t* name, unsigned int flags,
                                          std::size_t len) {
    return (name == g_wide && flags == 3u && len == 2u) ? 0x55u : 0u;
}
extern "C" Pg6Hr pg6_gdk_xtask_queue_create(Pg6Mode work_mode, Pg6Mode completion_mode,
                                            Pg6OpaqueHandle* queue) {
    CHECK(work_mode == Pg6Mode::B);
    CHECK(completion_mode == Pg6Mode::A);
    *queue = reinterpret_cast<Pg6OpaqueHandle>(&g_marker);
    return static_cast<Pg6Hr>(0x80004005u);
}
extern "C" Pg6Hr pg6_d3d12_d3d12_create_device(void* adapter, uint32_t feature_level,
                                               const void* riid, void** device) {
    CHECK(riid == nullptr);
    *device = adapter;
    return feature_level == 0xC000u ? 0 : -1;
}
extern "C" uint32_t pg6_gdk_single_decl(uint8_t x) noexcept { return x; }

int main(int argc, char** argv) {
#ifdef _MSC_VER
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
#endif
    if (argc > 1 && std::strcmp(argv[1], "unresolved") == 0) {
        reset();
        call_slot(SLOT_UNKNOWN_FOO);
        std::puts("RETURNED");
        return 0;
    }

    // Table: sorted, searchable, flagged.
    CHECK(pg6_import_thunk_count == EXPECTED_COUNT);
    for (std::size_t i = 1; i < pg6_import_thunk_count; ++i) {
        CHECK(pg6_import_thunks[i - 1].slot_rva < pg6_import_thunks[i].slot_rva);
    }
    CHECK(pg6_find_import_thunk(0x1u) == nullptr);
    CHECK(pg6_find_import_thunk(0xFFFFFFFFu) == nullptr);
    CHECK(pg6_find_import_thunk(0x20C0u)->flags == kPg6ImportBound);
    CHECK(std::strcmp(pg6_find_import_thunk(0x20C0u)->shim, "pg6_win32_virtual_alloc") == 0);
    CHECK(pg6_find_import_thunk(0x2248u)->flags == (kPg6ImportDelayLoad | kPg6ImportByOrdinal));
    CHECK(pg6_find_import_thunk(0x2248u)->ordinal == 99u);
    CHECK(pg6_find_import_thunk(0x2248u)->symbol == nullptr);

    // 4 integer args in rcx rdx r8 r9; u32 parameters see only the low 32 bits.
    reset();
    pg6_seam_set_gpr(g_state, 1, 0x10000u);
    pg6_seam_set_gpr(g_state, 2, 0x2000u);
    pg6_seam_set_gpr(g_state, 8, 0xDEADBEEF00003000ull);
    pg6_seam_set_gpr(g_state, 9, 0xFFFFFFFF00000004ull);
    call_slot(0x20C0u);
    CHECK(g_alloc[0] == 0x10000u && g_alloc[1] == 0x2000u);
    CHECK(g_alloc[2] == 0x3000u && g_alloc[3] == 4u);
    CHECK(rax() == 0x7000000u);

    // 0 args: unsigned result zero-extended into rax.
    reset();
    pg6_seam_set_gpr(g_state, 0, 0x1234u);
    call_slot(SLOT_GET_TICK_COUNT);
    CHECK(rax() == 0xFFFFFFF0u);

    // A guest exception raised inside the shim: no result store, no `ret` pop.
    reset();
    g_raise = true;
    {
        const Pg6ImportThunk* thunk = pg6_find_import_thunk(SLOT_GET_TICK_COUNT);
        CHECK(thunk != nullptr);
        if (thunk != nullptr) {
            thunk->thunk(g_state);
        }
    }
    g_raise = false;
    CHECK(rax() == 0xC0FFEEu);
    CHECK(pg6_seam_get_gpr(g_state, 4) == 0x5000u);
    CHECK(pg6_seam_unwind_pending(g_state));

    // 1 arg, void result: rax untouched.
    reset();
    pg6_seam_set_gpr(g_state, 0, 0x77u);
    pg6_seam_set_gpr(g_state, 1, 0xAAAAAAAA00000064ull);
    call_slot(SLOT_SLEEP);
    CHECK(g_slept == 100u);
    CHECK(rax() == 0x77u);

    // 8 mixed args: floats by position in xmm1/xmm3, then stack slots past the shadow space.
    reset();
    pg6_seam_set_gpr(g_state, 1, 0x12345678FFFFFFFBull);
    pg6_seam_set_gpr(g_state, 2, 0x9999u);
    pg6_seam_set_xmm_lo(g_state, 1, f64_bits(2.5));
    pg6_seam_set_gpr(g_state, 8, addr(g_text));
    pg6_seam_set_xmm_lo(g_state, 3, 0xCCCCCCCC00000000ull | f32_bits(1.25f));
    g_stack[8 + 5] = 0x1122334455667788ull;
    g_stack[8 + 6] = 0xAAAAAAAA00000000ull | f32_bits(-3.5f);
    g_stack[8 + 7] = 0x55555555555555FEull;
    g_stack[8 + 8] = addr(&g_marker);
    call_slot(SLOT_MIX_ARGS);
    CHECK(pg6_seam_get_xmm_lo(g_state, 0) == f64_bits(42.75));

    // float in xmm0, bool from the low byte of rdx, float result in xmm0.
    reset();
    pg6_seam_set_xmm_lo(g_state, 0, f32_bits(1.5f));
    pg6_seam_set_gpr(g_state, 2, 0x100u);
    call_slot(SLOT_SCALE);
    CHECK(static_cast<uint32_t>(pg6_seam_get_xmm_lo(g_state, 0)) == f32_bits(1.5f));
    reset();
    pg6_seam_set_xmm_lo(g_state, 0, f32_bits(1.5f));
    pg6_seam_set_gpr(g_state, 2, 0xFF01u);
    call_slot(SLOT_SCALE);
    CHECK(static_cast<uint32_t>(pg6_seam_get_xmm_lo(g_state, 0)) == f32_bits(3.0f));

    // Pointer in and out; null stays null.
    reset();
    pg6_seam_set_gpr(g_state, 1, addr(&g_marker));
    call_slot(SLOT_ECHO_PTR);
    CHECK(rax() == addr(&g_marker));
    reset();
    pg6_seam_set_gpr(g_state, 0, 0x99u);
    call_slot(SLOT_ECHO_PTR);
    CHECK(rax() == 0u);

    // Aliased types.
    reset();
    pg6_seam_set_gpr(g_state, 1, addr(g_wide));
    pg6_seam_set_gpr(g_state, 2, 3u);
    pg6_seam_set_gpr(g_state, 8, 2u);
    call_slot(SLOT_OPEN_THING);
    CHECK(rax() == 0x55u);

    // Enum args, out-pointer, negative HRESULT sign-extended.
    reset();
    uint64_t queue = 0;
    pg6_seam_set_gpr(g_state, 1, 1u);
    pg6_seam_set_gpr(g_state, 2, 0u);
    pg6_seam_set_gpr(g_state, 8, addr(&queue));
    call_slot(0x20E0u);
    CHECK(queue == addr(&g_marker));
    CHECK(rax() == 0xFFFFFFFF80004005ull);

    // Delay-load slot.
    reset();
    uint64_t device = 0;
    pg6_seam_set_gpr(g_state, 1, addr(&g_marker));
    pg6_seam_set_gpr(g_state, 2, 0xC000u);
    pg6_seam_set_gpr(g_state, 9, addr(&device));
    call_slot(0x2240u);
    CHECK(device == addr(&g_marker));
    CHECK(rax() == 0u);

    // uint8_t parameter with a default argument in the declaration.
    reset();
    pg6_seam_set_gpr(g_state, 1, 0x1FFu);
    call_slot(SLOT_SINGLE_DECL);
    CHECK(rax() == 0xFFu);

    if (g_failures == 0) {
        std::puts("PG6_THUNKS_OK");
    }
    return g_failures == 0 ? 0 : 1;
}
"#;

#[test]
fn generated_bridge_compiles_and_marshals_tool_gated() {
    let Some(cxx) = find_cxx() else {
        println!("note: no C++ compiler found ($CXX, c++, g++, clang++, cl); skipping");
        return;
    };
    let catalogue = mini_catalogue();
    let plan = plan_bridge(&rich_pe(), &catalogue);
    let dir = temp_dir("compile_run");
    let out_dir = dir.join("out");
    render_bridge(&plan, &catalogue)
        .write_to(&out_dir)
        .expect("write bridge");
    fs::create_dir_all(dir.join("mini")).unwrap();
    fs::write(dir.join(MINI_INCLUDE), MINI_HEADER).unwrap();

    let slot = |label: &str| format!("0x{:X}u", find(&plan, label).slot_rva.unwrap());
    let api = "api-ms-win-core-test-l1-1-0.dll";
    let mut harness = HARNESS.to_string();
    for (key, label) in [
        ("SLOT_UNKNOWN_FOO", "unknown.dll!Foo".to_string()),
        ("SLOT_GET_TICK_COUNT", format!("{api}!GetTickCount")),
        ("SLOT_SLEEP", format!("{api}!Sleep")),
        ("SLOT_MIX_ARGS", format!("{api}!MixArgs")),
        ("SLOT_SCALE", format!("{api}!Scale")),
        ("SLOT_ECHO_PTR", format!("{api}!EchoPtr")),
        ("SLOT_OPEN_THING", format!("{api}!OpenThing")),
        (
            "SLOT_SINGLE_DECL",
            "XGameRuntime.DLL!SingleDecl".to_string(),
        ),
    ] {
        harness = harness.replace(key, &slot(&label));
    }
    let tabled = plan.imports.iter().filter(|i| i.slot_rva.is_some()).count();
    harness = harness.replace("EXPECTED_COUNT", &format!("{tabled}u"));
    let main_cpp = dir.join("harness.cpp");
    fs::write(&main_cpp, harness).unwrap();

    let exe = dir.join(if cfg!(windows) {
        "harness.exe"
    } else {
        "harness"
    });
    compile(
        &cxx,
        &[out_dir.join(SOURCE_FILE), main_cpp],
        &[out_dir.clone(), dir.clone(), runtime_root()],
        Some(&exe),
        true,
        &dir,
    );

    let run = Command::new(&exe).output().expect("run harness");
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "harness failed:\n{stdout}\n{stderr}");
    assert!(stdout.contains("PG6_THUNKS_OK"), "{stdout}\n{stderr}");

    // Unresolved import: logged, then trapped (never returns).
    let run = Command::new(&exe)
        .arg("unresolved")
        .output()
        .expect("run harness");
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(!run.status.success(), "unresolved import must trap");
    assert!(!stdout.contains("RETURNED"), "{stdout}");
    assert!(
        stderr.contains(
            "LOG: unresolved import unknown.dll!Foo (slot 0x3200): no runtime shim family \
             for this DLL"
        ),
        "{stderr}"
    );
    println!("compiled and ran generated thunks with the host C++ compiler");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn generated_bridge_for_real_headers_compiles_tool_gated() {
    let Some(cxx) = find_cxx() else {
        println!("note: no C++ compiler found ($CXX, c++, g++, clang++, cl); skipping");
        return;
    };
    let (catalogue, pe) = real_catalogue_and_pe();
    let plan = plan_bridge(&pe, &catalogue);
    let dir = temp_dir("compile_real");
    render_bridge(&plan, &catalogue)
        .write_to(&dir)
        .expect("write bridge");
    compile(
        &cxx,
        &[dir.join(SOURCE_FILE)],
        &[dir.clone(), runtime_root()],
        None,
        false,
        &dir,
    );
    println!(
        "generated thunks for {} real shims compile against runtime/ headers",
        plan.bound_count()
    );
    let _ = fs::remove_dir_all(&dir);
}

/// The bridge for the executable's real import list (docs/imports_required.md) against the
/// checkout's default shim set: every family header the bound shims come from is included
/// into one translation unit, as in the program build.
#[test]
fn generated_bridge_for_imports_required_compiles_tool_gated() {
    let Some(cxx) = find_cxx() else {
        println!("note: no C++ compiler found ($CXX, c++, g++, clang++, cl); skipping");
        return;
    };
    let catalogue = checkout_catalogue();
    let doc = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("docs")
        .join("imports_required.md");
    let imports = parse_import_list(&fs::read_to_string(doc).expect("read imports doc"));
    let mut pe = synthetic_pe(false);
    pe.imports.clear();
    pe.delay_imports.clear();
    let mut iat = 0x10_000u32;
    for (dll, symbol) in imports {
        match pe.imports.last_mut() {
            Some(module) if module.dll_name == dll => module.symbols.push(symbol),
            _ => {
                iat += 0x1000;
                pe.imports.push(ImportModule {
                    dll_name: dll,
                    iat_rva: iat,
                    symbols: vec![symbol],
                });
            }
        }
    }
    let plan = plan_bridge(&pe, &catalogue);
    let includes: BTreeSet<&str> = plan
        .imports
        .iter()
        .filter_map(|i| catalogue.get(i.bound_shim()?))
        .map(|s| s.include.as_str())
        .collect();
    assert!(includes.contains("os/ucrt_bridge.h"), "{includes:?}");
    assert!(includes.contains("os/xbox_scarlett.h"), "{includes:?}");
    let dir = temp_dir("compile_doc");
    render_bridge(&plan, &catalogue)
        .write_to(&dir)
        .expect("write bridge");
    compile(
        &cxx,
        &[dir.join(SOURCE_FILE)],
        &[dir.clone(), runtime_root()],
        None,
        false,
        &dir,
    );
    println!(
        "generated thunks for {} imports_required.md bindings compile ({} headers)",
        plan.bound_count(),
        includes.len()
    );
    let _ = fs::remove_dir_all(&dir);
}
