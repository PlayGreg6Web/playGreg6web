#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "abi/playgta6_abi.h"
#include "guest/export_thunks.h"
#include "guest/guest_probe.h"
#include "guest/guest_watch.h"
#include "guest/guest_runtime.h"
#include "guest/memory_model.h"
#include "guest/shard_dispatch.h"
#include "os/xgameruntime_provider.h"
#include "os/image_loader.h"
#include "os/vmem.h"

// Guest boot sequence: starts a recompiled guest executable the way the Windows loader starts a
// statically linked x64 EXE, then runs it until it exits or hits the first thing the runtime does
// not support, and describes that point in one structured report.
//
// A boot takes a list of guest modules (BootConfig::modules): modules[0] is the executable, any
// further entries are guest DLLs loaded with it (guest/program_loader.h builds the list from a
// recompiled program). Each module brings its PGIM image, lifted-function table(s) and import
// table.
//
// Sequence (run_boot)
// -------------------
//  1. Load every PGIM image (os/image_loader.h) at its preferred base; modules[0] is registered as
//     the main module (O7 module registry). Guest DLLs are registered with O7 by the program
//     loader through BootConfig::after_load; imports of one module bound to another module's
//     exports are pre-filled in the images at build time.
//  2. Register the lifted-function tables and bind every IAT slot (guest_runtime.h): slots whose
//     import resolved to a runtime shim get the generated thunk; unresolved slots get the boot's
//     own thunk, which reports `DLL!symbol` as an "unresolved_import" fault (or, in survey mode,
//     logs it and returns 0, see below). The startup summary counts functions and imports (bound
//     and unresolved, per DLL).
//  3. Create the process block (PEB + RTL_USER_PROCESS_PARAMETERS) and the main guest thread:
//     guest stack, TEB, implicit TLS (layouts below). gs_base = TEB, mxcsr = 0x1F80.
//  4. Implicit TLS from each module's PE TLS directory (data directory 9 of the mapped PE headers,
//     or BootModule::tls_directory_rva): every module with a TLS directory gets the next TLS index
//     in module order (the executable gets 0, like on Windows), written to its AddressOfIndex. Per
//     thread each such module gets a block = template [StartAddressOfRawData, EndAddressOfRawData)
//     + SizeOfZeroFill zero bytes, aligned as the directory's Characteristics (IMAGE_SCN_ALIGN_*,
//     at least 16) ask; TEB.ThreadLocalStoragePointer points at the vector of block pointers, so
//     the inline MSVC sequence `mov rax, gs:[0x58]; mov rax, [rax + idx*8]` reaches the block.
//  5. Run the TLS callbacks (AddressOfCallBacks, null-terminated) with
//     (image_base, DLL_PROCESS_ATTACH, nullptr) - the DLLs' first (modules[1..] in order, each
//     followed by its DllMain when BootConfig::call_dll_entry_points is set), the executable's
//     last - then call the executable's entry point with
//     rcx = PEB (what RtlUserThreadStart passes) through call_guest.
//  6. The run ends when the entry point returns (exit code = eax; the guest exit handlers run
//     first), when the guest calls the CRT exit/_exit (guest/guest_crt_exit.h runs the guest
//     exit handlers, then the ucrt_bridge exit hook the boot installs stops the run;
//     pg6_guest_boot_request_exit is the same path for other shims, and TerminateProcess of the
//     current process takes it through win32::set_process_exit_handler), on the first fault, or
//     at a run bound. Every outcome produces one JSON report plus a human-readable summary and a distinct
//     BootStatus; the host process is never aborted by a guest fault.
//
// Progress is logged through os::log in the line format of W40's boot tracer
// (web/telemetry/boot_tracer.js): `[boot] PGIM_LOAD ...`, `[boot] TLS_INIT ...`,
// `[boot] ENTRY_CALL ...` for milestones, the stopping fault as `[trap] <TRAP_KIND> at 0x<va> ...`
// and survey hits as `[import] unresolved import DLL!symbol ...`.
//
// Faults and the report
// ---------------------
// While a boot runs it owns the guest runtime's fault handler and dispatch observer. Faults
// (FaultKind of guest_runtime.h, unresolved imports, CRT abort/terminate, run bounds, and host
// faults reported by the harness through report_host_fault) stop the run by unwinding out of the
// guest with a C++ exception (builds without exception support abort after recording the
// report). The report records: fault kind, guest VA, the containing lifted function (nearest
// registered entry at or below the VA + offset), DLL!symbol for imports, the 16 GPRs plus rip,
// gs_base and mxcsr, a guest backtrace, counters (indirect dispatches, import calls by name with
// counts, the last `recent_import_count` imports in order) and the startup summary.
//
// Guest backtrace: each loaded image's .pdata is registered with R11's unwinder
// (guest_exceptions.h, register_image_from_headers), and the backtrace walks the guest stack with
// RtlVirtualUnwind from the fault ("rtl-virtual-unwind", or "rtl-virtual-unwind-partial" when the
// walk stops before call_guest's return sentinel). For code without .pdata the boot scans the
// guest stack from rsp to the stack top and reports every 8-byte word that is the address right
// after a `call` instruction inside a registered lifted function ("stack-scan-call-verified": the
// bytes before it decode as `call rel32` or `call r/m64`; "stack-scan-unverified" when the
// image's executable bytes are omitted). A scan can report stale return addresses left in dead
// stack slots; it never misses a live frame below the stack top.
//
// Runtime services wired by the boot: register_all_shim_exports (O7/O11, incl. the O16
// xgameruntime.dll provider), R11's exception exports (imports the bridge left unresolved but R11
// implements as runtime thunks - RaiseException, RtlVirtualUnwind, ... - are bound to them), the
// guest command line (GetCommandLineA/W), GetCurrentThreadStackLimits = the guest stack, O15's
// TerminateProcess exit handler, and O16's guest memory (= the boot's arena).
// Optionally (BootConfig::capture_host_stack) host return addresses are mapped back to lifted
// functions too ("host_frames"): with native lifted code every guest call is a host call, so
// this chain is exact up to inlining.
//
// Registers in a report are those in GuestState at the fault. Helper calls write every live
// register back first, so they are exact for faults raised by the runtime helpers; for host
// faults inside lifted code they are as of the last call boundary.
//
// Survey mode (diagnostic, UNSAFE)
// --------------------------------
// BootConfig::survey makes calls to unresolved imports log once, return
// BootConfig::survey_return (default 0) in rax, pop the return address and continue, so one run lists many missing imports in the order they are first called
// (report "survey.unresolved_called"). The guest then runs on made-up results: everything after
// the first unresolved call is suspect. Off by default. Bound the run with max_dispatches and/or
// max_wall_ms (checked on every indirect dispatch; a loop without calls is not interrupted - the
// native harness adds a watchdog for that).
//
// JSON report (schema "playgta6-boot-report", schema_version 2; version 2 only adds fields to
// version 1: milestones[].import_seq, first_present and the extension's members, see below)
// -------------------------------------------------------------
// Top-level keys in order: schema, schema_version, status (BootStatus name), status_code,
// exit_code (number or null), phase (setup step or "tls_callback"/"entry"), message,
// milestones ([{milestone, elapsed_ms, import_seq (import calls made so far)}]: the W40 BOOT_MILESTONES reached - PGIM_LOAD, TLS_INIT,
// ENTRY_CALL), fault (null or {kind, trap_kind (W40 TRAP_KIND name or null), va, detail,
// function {entry, offset} | null, import {dll, symbol, slot_rva, delay_load, module} | null,
// host_address, host_pc}), registers ({rax..r15, rip, gs_base,
// fs_base, mxcsr} or null), backtrace {method, frames [{stack_address, return_address, function,
// offset}]}, host_frames ([{host_pc, function, offset}] or null), counters {dispatches,
// import_calls, imports [{dll, symbol, resolved, count}] (sorted by count, descending), recent
// [{seq, dll, symbol}]}, survey {enabled, unresolved_called [{dll, symbol, first_seq, count}]},
// startup {image_base, entry_point (of modules[0]), modules [{name, image_base, image_size,
// entry_point, rebased, lifted_tables, imports {total, bound, unresolved}, tls {present, index,
// template_start, template_size, zero_fill, alignment, index_va, callbacks [va], callbacks_run}}],
// lifted_tables, functions_registered, imports {total, bound, unresolved, by_dll [{dll, bound,
// unresolved}]}, process {peb, process_parameters}, main_thread {teb, stack_base, stack_limit,
// tls_vector, tls_block}}, memory {model, cpu_window {maps, neighbour_pairs,
// neighbour_pairs_contiguous, neighbour_pairs_reversed, run_kept, run_moves, run_breaks,
// run_relocations, run_bytes_moved, regions [{base, size, translated, mapped_slots, aliased_slots, runs,
// longest_run, adjacent_pairs, aliased_pairs, contiguous_pairs}]} (os/xbox_scarlett.h
// XMemWindowContiguity), window {enabled, mapped_slots,
// contiguous_pairs, split_pairs, map_calls} (os/guest_window.h)}, first_present (null until
// mark_first_present was called, else {import_seq, elapsed_ms, imports [{thread, dll, symbol,
// count}]}: the import calls made up to the first Present per guest thread id and import), the
// members of the report extension (the harness adds "presents": the per-Present samples of the
// GPU capture, see gpu/frame_capture.h), elapsed_ms. Addresses are "0x..." strings (null when absent); counts
// are numbers. Fault kinds: trap, unimplemented, unimplemented_slot, divide_error, unknown_target,
// stack_imbalance, bad_stack, unresolved_import, crt_abort, crt_terminate, crt_invalid_parameter,
// crt_purecall, cxx_throw, longjmp, dispatch_limit, wall_time_limit, and the harness's host_*
// kinds.
//
// Guest TEB / PEB layout (x64 Windows, written by the boot; offsets checked below)
// --------------------------------------------------------------------------------
// TEB (0x2000 bytes reserved, zero except):
//   0x000 NtTib.ExceptionList (0)            0x008 NtTib.StackBase (stack top)
//   0x010 NtTib.StackLimit (lowest committed) 0x020 NtTib.FiberData (0)
//   0x030 NtTib.Self (TEB VA)                0x040 ClientId.UniqueProcess
//   0x048 ClientId.UniqueThread              0x058 ThreadLocalStoragePointer (TLS vector or 0)
//   0x060 ProcessEnvironmentBlock            0x068 LastErrorValue (shared with GetLastError)
//   0x1250 LastStatusValue (0)               0x1478 DeallocationStack (stack reservation base)
//   0x1480 TlsSlots[64] (0; TlsAlloc/TlsGetValue keep their own table, O3)
//   0x1780 TlsExpansionSlots (0)
// PEB (one page, zero except):
//   0x002 BeingDebugged (0)                  0x010 ImageBaseAddress
//   0x018 Ldr (null: no PEB_LDR_DATA module list yet; code that walks it sees no modules)
//   0x020 ProcessParameters                  0x030 ProcessHeap (O7 GetProcessHeap handle)
//   0x0B8 NumberOfProcessors                 0x0BC NtGlobalFlag (0)
//   0x118 OSMajorVersion 10, 0x11C OSMinorVersion 0, 0x120 OSBuildNumber, 0x124 OSPlatformId 2
//   0x128 ImageSubsystem (from the PE header when mapped)
// RTL_USER_PROCESS_PARAMETERS (minimal): MaximumLength/Length, Flags = NORMALIZED,
//   0x38 CurrentDirectory.DosPath, 0x60 ImagePathName, 0x70 CommandLine (UTF-16 copies of the
//   config strings), 0x80 Environment (empty block: two NUL characters). No console handles.
// Not modelled: KUSER_SHARED_DATA (0x7FFE0000), PEB_LDR_DATA, activation contexts, fibers.

namespace playgta6::guest::win64 {

inline constexpr uint64_t kTebSize = 0x2000;
inline constexpr uint64_t kPebSize = 0x1000;
inline constexpr uint64_t kTebTlsSlotCount = 64;
inline constexpr uint32_t kDllProcessAttach = 1;
inline constexpr uint32_t kDllThreadAttach = 2;
inline constexpr uint32_t kDllThreadDetach = 3;
inline constexpr uint32_t kDllProcessDetach = 0;

struct NtTib64 {
    uint64_t exception_list;
    uint64_t stack_base;
    uint64_t stack_limit;
    uint64_t sub_system_tib;
    uint64_t fiber_data;
    uint64_t arbitrary_user_pointer;
    uint64_t self;
};

struct Teb64 {
    NtTib64 nt_tib;                         // 0x000
    uint64_t environment_pointer;           // 0x038
    uint64_t unique_process;                // 0x040 ClientId
    uint64_t unique_thread;                 // 0x048
    uint64_t active_rpc_handle;             // 0x050
    uint64_t thread_local_storage_pointer;  // 0x058
    uint64_t process_environment_block;     // 0x060
    uint32_t last_error_value;              // 0x068
    uint32_t count_of_owned_critical_sections;  // 0x06C
    uint8_t reserved_070[0x1250 - 0x070];
    uint32_t last_status_value;             // 0x1250
    uint8_t reserved_1254[0x1478 - 0x1254];
    uint64_t deallocation_stack;            // 0x1478
    uint64_t tls_slots[kTebTlsSlotCount];   // 0x1480
    uint64_t tls_links[2];                  // 0x1680
    uint8_t reserved_1690[0x1780 - 0x1690];
    uint64_t tls_expansion_slots;           // 0x1780
    uint8_t reserved_1788[kTebSize - 0x1788];
};

struct UnicodeString64 {
    uint16_t length;          // bytes, without the terminator
    uint16_t maximum_length;  // bytes, with the terminator
    uint32_t pad;
    uint64_t buffer;
};

struct ProcessParameters64 {
    uint32_t maximum_length;            // 0x00
    uint32_t length;                    // 0x04
    uint32_t flags;                     // 0x08
    uint32_t debug_flags;               // 0x0C
    uint64_t console_handle;            // 0x10
    uint32_t console_flags;             // 0x18
    uint32_t pad_1c;
    uint64_t standard_input;            // 0x20
    uint64_t standard_output;           // 0x28
    uint64_t standard_error;            // 0x30
    UnicodeString64 current_directory;  // 0x38 CurrentDirectory.DosPath
    uint64_t current_directory_handle;  // 0x48
    UnicodeString64 dll_path;           // 0x50
    UnicodeString64 image_path_name;    // 0x60
    UnicodeString64 command_line;       // 0x70
    uint64_t environment;               // 0x80
    uint8_t reserved_088[0x400 - 0x088];
};

inline constexpr uint32_t kProcessParametersNormalized = 1;

struct Peb64 {
    uint8_t inherited_address_space;       // 0x000
    uint8_t read_image_file_exec_options;  // 0x001
    uint8_t being_debugged;                // 0x002
    uint8_t bit_field;                     // 0x003
    uint32_t pad_004;
    uint64_t mutant;                       // 0x008
    uint64_t image_base_address;           // 0x010
    uint64_t ldr;                          // 0x018
    uint64_t process_parameters;           // 0x020
    uint64_t sub_system_data;              // 0x028
    uint64_t process_heap;                 // 0x030
    uint8_t reserved_038[0x0B8 - 0x038];
    uint32_t number_of_processors;         // 0x0B8
    uint32_t nt_global_flag;               // 0x0BC
    uint8_t reserved_0c0[0x118 - 0x0C0];
    uint32_t os_major_version;             // 0x118
    uint32_t os_minor_version;             // 0x11C
    uint16_t os_build_number;              // 0x120
    uint16_t os_csd_version;               // 0x122
    uint32_t os_platform_id;               // 0x124
    uint32_t image_subsystem;              // 0x128
    uint32_t image_subsystem_major_version;  // 0x12C
    uint32_t image_subsystem_minor_version;  // 0x130
    uint8_t reserved_134[kPebSize - 0x134];
};

// IMAGE_TLS_DIRECTORY64 (VAs, relocated with the image).
struct TlsDirectory64 {
    uint64_t start_address_of_raw_data;
    uint64_t end_address_of_raw_data;
    uint64_t address_of_index;
    uint64_t address_of_callbacks;
    uint32_t size_of_zero_fill;
    uint32_t characteristics;
};

static_assert(sizeof(NtTib64) == 0x38);
static_assert(offsetof(Teb64, nt_tib) + offsetof(NtTib64, stack_base) == 0x08);
static_assert(offsetof(Teb64, nt_tib) + offsetof(NtTib64, stack_limit) == 0x10);
static_assert(offsetof(Teb64, nt_tib) + offsetof(NtTib64, fiber_data) == 0x20);
static_assert(offsetof(Teb64, nt_tib) + offsetof(NtTib64, self) == 0x30);
static_assert(offsetof(Teb64, unique_process) == 0x40);
static_assert(offsetof(Teb64, unique_thread) == 0x48);
static_assert(offsetof(Teb64, thread_local_storage_pointer) == 0x58);
static_assert(offsetof(Teb64, process_environment_block) == 0x60);
static_assert(offsetof(Teb64, last_error_value) == 0x68);
static_assert(offsetof(Teb64, last_status_value) == 0x1250);
static_assert(offsetof(Teb64, deallocation_stack) == 0x1478);
static_assert(offsetof(Teb64, tls_slots) == 0x1480);
static_assert(offsetof(Teb64, tls_links) == 0x1680);
static_assert(offsetof(Teb64, tls_expansion_slots) == 0x1780);
static_assert(sizeof(Teb64) == kTebSize);
static_assert(sizeof(UnicodeString64) == 16);
static_assert(offsetof(ProcessParameters64, current_directory) == 0x38);
static_assert(offsetof(ProcessParameters64, dll_path) == 0x50);
static_assert(offsetof(ProcessParameters64, image_path_name) == 0x60);
static_assert(offsetof(ProcessParameters64, command_line) == 0x70);
static_assert(offsetof(ProcessParameters64, environment) == 0x80);
static_assert(offsetof(Peb64, being_debugged) == 0x002);
static_assert(offsetof(Peb64, image_base_address) == 0x010);
static_assert(offsetof(Peb64, ldr) == 0x018);
static_assert(offsetof(Peb64, process_parameters) == 0x020);
static_assert(offsetof(Peb64, process_heap) == 0x030);
static_assert(offsetof(Peb64, number_of_processors) == 0x0B8);
static_assert(offsetof(Peb64, nt_global_flag) == 0x0BC);
static_assert(offsetof(Peb64, os_major_version) == 0x118);
static_assert(offsetof(Peb64, os_build_number) == 0x120);
static_assert(offsetof(Peb64, os_platform_id) == 0x124);
static_assert(offsetof(Peb64, image_subsystem) == 0x128);
static_assert(sizeof(Peb64) == kPebSize);
static_assert(sizeof(TlsDirectory64) == 40);

}  // namespace playgta6::guest::win64

// One import slot of the guest image. Same layout as the import bridge's generated
// `Pg6ImportThunk` (recomp/src/stubs.rs, pg6_import_thunks.h), so its table can be passed as is.
struct Pg6BootImport {
    uint32_t slot_rva;
    uint32_t flags;    // kPg6BootImport* bits
    uint32_t ordinal;  // set when kPg6BootImportByOrdinal
    const char* dll;
    const char* symbol;  // null for ordinal imports
    const char* shim;    // null when unresolved
    Pg6HostThunkFn thunk;
};

inline constexpr uint32_t kPg6BootImportBound = 1u;      // thunk calls a runtime shim
inline constexpr uint32_t kPg6BootImportDelayLoad = 2u;  // slot belongs to a delay-load IAT
inline constexpr uint32_t kPg6BootImportByOrdinal = 4u;

// BootStatus values (also the C-ABI result codes).
enum Pg6GuestBootStatus : int32_t {
    PG6_BOOT_EXITED = 0,         // entry returned or the guest exited; exit_code is valid
    PG6_BOOT_BAD_CONFIG = 1,
    PG6_BOOT_LOAD_FAILED = 2,    // PGIM image could not be loaded
    PG6_BOOT_REGISTER_FAILED = 3,  // lifted tables rejected or import binding failed
    PG6_BOOT_PROCESS_SETUP_FAILED = 4,  // PEB / TLS directory / main thread setup
    PG6_BOOT_FAULT = 5,          // the guest faulted (see the report)
    PG6_BOOT_GUEST_ABORT = 6,    // abort/terminate/purecall/... through the CRT
    PG6_BOOT_LIMIT_REACHED = 7,  // max_dispatches / max_wall_ms
};

// Records of a boot run that the C ABI and the harness read.
struct Pg6GuestBootStats {
    int32_t status;     // Pg6GuestBootStatus
    int32_t exit_code;  // valid when status == PG6_BOOT_EXITED
    uint64_t image_base;
    uint64_t entry_point;
    uint64_t functions_registered;
    uint64_t imports_total;
    uint64_t imports_bound;
    uint64_t imports_unresolved;
    uint64_t tls_callbacks;      // in the image
    uint64_t tls_callbacks_run;  // returned normally
    uint64_t dispatches;         // __playgta6_indirect_call invocations
    uint64_t import_calls;
    uint64_t unresolved_called;  // distinct unresolved imports called (survey mode)
    uint32_t entry_started;      // 1 once the entry point was called
    uint32_t reserved;
};

// A prepared guest thread: CPU state + stack (guest_runtime.h) plus TEB and implicit TLS.
struct Pg6GuestThreadContext {
    Pg6GuestThread thread;
    uint64_t teb;
    uint64_t tls_vector;   // TEB.ThreadLocalStoragePointer (0 if no module has TLS)
    uint64_t tls_block;    // this thread's block of the first module with TLS (0 if none)
    uint64_t block_reservation;  // arena reservation holding TEB, TLS vector and block
    uint32_t thread_id;
    uint32_t reserved;
};

namespace playgta6::guest {

using BootImport = Pg6BootImport;
using GuestThreadContext = Pg6GuestThreadContext;
using BootStats = Pg6GuestBootStats;

enum class BootStatus : int32_t {
    Exited = PG6_BOOT_EXITED,
    BadConfig = PG6_BOOT_BAD_CONFIG,
    LoadFailed = PG6_BOOT_LOAD_FAILED,
    RegisterFailed = PG6_BOOT_REGISTER_FAILED,
    ProcessSetupFailed = PG6_BOOT_PROCESS_SETUP_FAILED,
    Fault = PG6_BOOT_FAULT,
    GuestAbort = PG6_BOOT_GUEST_ABORT,
    LimitReached = PG6_BOOT_LIMIT_REACHED,
};

const char* boot_status_name(BootStatus status);

// Captures host return addresses of the calling thread (innermost first). Returns the count.
using CaptureHostStackFn = size_t (*)(void** frames, size_t max_frames);
using HostFunctionStartFn = uint64_t (*)(uint64_t host_pc);
using OffThreadFaultFn = void (*)();
// Called on a guest thread's own host thread when it becomes a guest thread (the boot thread
// for the main thread), with its guest thread id: lets a harness keep host handles for sampling.
using GuestThreadStartedFn = void (*)(uint32_t thread_id);

struct BootModule {
    os::pgim::ImageReader* image = nullptr;  // required
    std::string name;                        // e.g. "game.exe" (empty: "game.exe" / "module<i>.dll")
    std::string path;                        // may be empty
    // This module's lifted functions (the generated `__playgta6_lifted_functions_<module>` table).
    std::vector<std::span<const LiftedFunctionEntry>> lifted_tables;
    // Optional shard-level dispatch tables (R37, Pg6ShardDispatchTable).
    std::vector<const Pg6ShardDispatchTable*> shard_dispatch_tables;
    std::span<const BootImport> imports;  // this image's IAT slots
    // TLS directory RVA override when the PE headers are not mapped (0 = read the headers).
    uint32_t tls_directory_rva = 0;
    uint32_t tls_directory_size = 0;
};

// Console-mode values (BootConfig::console_mode).
inline constexpr uint32_t kConsoleModeSeriesX = 0x60;
inline constexpr uint32_t kConsoleModeDevKit = 0x64;

// Default value for BootConfig::present_pacing (#2419): off on Emscripten/browser builds because
// Chrome's OffscreenCanvas compositor already paces swapchain presentation (avoiding synthetic
// 60 Hz wall-clock double-pacing that locks 45-55 FPS scenes down to <= 30 FPS). Native builds
// keep true so native executor timing and tests remain unchanged.
constexpr bool default_present_pacing(bool is_emscripten) noexcept {
    return !is_emscripten;
}
#ifdef __EMSCRIPTEN__
inline constexpr bool kDefaultPresentPacing = default_present_pacing(true);
#else
inline constexpr bool kDefaultPresentPacing = default_present_pacing(false);
#endif

// Parses an explicit present-pacing CLI flag ("--present-pacing", "--present-pacing=1|true",
// "--present-pacing=0|false", or "--no-present-pacing"). Returns false for unrelated arguments.
constexpr bool parse_present_pacing_arg(std::string_view arg, bool& out) noexcept {
    if (arg == "--present-pacing" || arg == "--present-pacing=1" || arg == "--present-pacing=true") {
        out = true;
        return true;
    }
    if (arg == "--no-present-pacing" || arg == "--present-pacing=0" || arg == "--present-pacing=false") {
        out = false;
        return true;
    }
    return false;
}

struct BootConfig {
    // modules[0] is the executable (entry point, main module, TLS index 0); at least one.
    std::vector<BootModule> modules;
    // Guest memory; nullptr = os::win32::get_vmem_arena() (the arena the shims use).
    os::VirtualMemoryArena* arena = nullptr;
    std::string command_line;       // UTF-8
    std::string working_directory;  // UTF-8
    uint64_t stack_size = 0;  // 0: the executable's SizeOfStackReserve (1 MiB if unavailable)
    bool run_tls_callbacks = true;
    bool call_entry = true;
    bool survey = false;            // see "Survey mode" above
    uint64_t survey_return = 0;     // rax returned by unresolved imports in survey mode
    uint64_t max_dispatches = 0;    // 0 = unbounded
    uint64_t max_wall_ms = 0;       // 0 = unbounded
    size_t recent_import_count = 32;
    size_t max_backtrace_frames = 32;
    CaptureHostStackFn capture_host_stack = nullptr;
    // Record up to this many import calls (name, thread, first five integer arguments) for
    // import_trace_text(); 0 = off.
    size_t import_trace_limit = 0;
    // Address-space events kept in the report's address_space.log (all are counted).
    size_t arena_log_limit = 4096;
    // Emulated console type: the console-mode value the title reads at startup (REG_DWORD
    // "ConsoleMode" under HKLM\Software\Microsoft\Windows NT\CurrentVersion\OEM), seeded into the
    // runtime registry before the entry point runs. 0 leaves the registry untouched.
    uint32_t console_mode = kConsoleModeSeriesX;
    // Emulated console's Xbox Live sandbox (environment configuration next to the console mode):
    // what XSystemGetXboxLiveSandboxId reports. A retail console reports "RETAIL"; empty = no
    // sandbox (E_NOTIMPL). The runtime stays offline either way: no user, network or store.
    std::string sandbox_id = "RETAIL";
    // The local user's age group (an attribute of the person using the runtime, set by them):
    // what XUserGetAgeGroup reports. Default Unknown (no account data offline).
    os::gdk::provider::UserAgeGroup user_age_group = os::gdk::provider::UserAgeGroup::Unknown;
    // Start address of the host function containing a code address (0 if unknown), e.g. from the
    // host's unwind tables; makes host-frame -> lifted-function mapping exact.
    HostFunctionStartFn host_function_start = nullptr;
    // A guest fault on a thread other than the boot thread (a CreateThread worker, a pool
    // callback) cannot unwind into the boot. With this hook the boot records it like a boot-thread
    // fault (status Fault, fault record with that thread's registers, finished report) and then
    // calls the hook, which must not return (the harness writes its outputs and terminates).
    // nullptr: such faults go to the default fault handler (log and abort).
    OffThreadFaultFn off_thread_fault = nullptr;
    GuestThreadStartedFn guest_thread_started = nullptr;
    // Compact fault record (report "fault_record" + a "[fault]" log line; tools/fault_report.py):
    // guest rip, containing function and nearest export, indirect call source, registers, call
    // stack, the last 64 dispatched function entries of the faulting thread, elapsed time and the
    // newest present's draws. Off: the entry ring keeps one slot and no record is written.
    bool fault_record = true;
    // Native only (guest/browser_parity_limit.h, #2633): a crossed Chrome Wasm64 ceiling stops the
    // boot (fault kind "browser_parity_limit"). Off: the crossing is logged once per metric and
    // reported (browser_parity.peaks.*.first_over_ms) and the boot continues. The harness sets it
    // for --browser-profile / PG6_BROWSER_PROFILE=1.
    bool browser_parity_hard_stop = false;
    // Inline cache of lifted indirect call sites (guest_runtime.h set_indirect_call_ic_enabled);
    // off: every site goes through __playgta6_indirect_call (A/B runs). Boot option
    // "indirect_call_cache".
    bool indirect_call_cache = true;
    // `--watch-guest-va`: guest ranges whose runtime-side commit / decommit / release / MEM_RESET /
    // checked writes are logged, with a snapshot of their contents at each `--probe-functions`
    // entry and at the fault (guest/guest_watch.h). Empty: off.
    std::vector<WatchRange> watch_guest_va;
    // `--probe` specs (guest/guest_probe.h) and the JSONL file their hits are written to (empty: the
    // report's "guest_probes" counters only). Empty specs: off.
    std::vector<std::string> probe_specs;
    std::string probe_out;
    // Also log every probe line as "[probe-hit] {...}" (boot option "probes": the browser boot has no
    // file to write the hits to).
    bool probe_to_log = false;
    // Watched sections (guest/section_tracker.h, #2419): entry VAs (main-executable link VAs) of a
    // title's paired open / close functions, both in the build's `--probe-functions` list; 0: off.
    // Sections open at least `section_report_ms` are listed in the report / runtime diagnostics.
    uint64_t section_open_va = 0;
    uint64_t section_close_va = 0;
    uint64_t section_report_ms = 30000;
    // #2419: > 0 keeps a per-guest-call-site Sleep / WaitFor* / condvar profile in windows of this
    // many ms (os::win32::wait_profile_keep_windows), exported as runtime diagnostics `wait_profile`.
    uint32_t wait_profile_ms = 0;
    // #2419: > 0 logs `[bink-rate]` lines (lifted Bink export calls, presents, guest vs. wall clock,
    // FrameNum/Frames of the handles passed) at most this often, from the Bink export calls.
    uint64_t bink_rate_log_ms = 0;
    // B4 bink_skip (guest/bink_skip.h): leave the guest Bink2Scarlett.dll out and let the shim end
    // every movie at once, so dev boots skip Bink2 decoding. Boot option "bink_skip", `--bink-skip`.
    bool bink_skip = false;
    // #2419: record the XMem event ring (os/xmem_event_ring.h) from this many ms after boot start;
    // UINT64_MAX: off. Probes with `ring=REG` dump it, and a guest fault dumps its tail.
    uint64_t xmem_ring_start_ms = UINT64_MAX;
    // #2419: bind-group id lifecycle trace (gpu/bind_group_trace.h), `[bg_trace_rt]` lines. Boot
    // option "bind_group_trace".
    bool bind_group_trace = false;
    // Non-empty: append every distinct (call site, target) pair of guest code the run dispatched
    // through the indirect-call path to this file (guest/indirect_targets.h), at the end of the
    // run and at a fault. Feed it back with `playgta6-recomp build-program --seed-targets`.
    std::string record_indirect_targets;
    bool log_progress = true;       // phase lines through os::log
    // The generated export table (`pg6_export_thunks`, guest/export_thunks.h): guest-callable
    // entries for every shim export, registered after the IAT slots are bound so that
    // GetProcAddress finds them. Empty = none (exports without a static import then have no
    // guest-callable entry).
    std::span<const Pg6BootExport> export_thunks;
    // Runs once every image is mapped, its lifted tables are registered and its IAT slots are
    // bound, before the process block is created (R12's program loader registers the guest DLLs,
    // their exports and function tables here). Returning false ends the boot with
    // RegisterFailed and `error` as the message.
    std::function<bool(os::VirtualMemoryArena& arena, std::string& error)> after_load;
    // Call every DLL's entry point (modules[1..], in order, each right after its own TLS
    // callbacks) as DllMain(image_base, DLL_PROCESS_ATTACH, nullptr) before the executable's
    // entry point. A DllMain returning FALSE ends the boot with ProcessSetupFailed.
    bool call_dll_entry_points = false;
    // How the lifted code translates guest addresses (guest/memory_model.h; the program
    // descriptor's Pg6Program::memory). Zero = flat, the default. The boot sets up what the model
    // needs before loading any image and ends with BadConfig if this runtime cannot serve it.
    Pg6GuestMemoryModel memory{};
    // O36: receives the finished report JSON (the same text as BootResult::report_json, also for a
    // fault on another thread, which never returns to the caller of run_boot). For a boot with no
    // file to write it to: the browser boot logs it (log_report_json). Empty = not called.
    std::function<void(std::string_view report_json)> report_sink;
    // O37: readers that use the translated window's write marks also compare the unmarked slots
    // and count the changes found there (report: memory.window.write_mark_misses).
    bool verify_window_marks = false;
    // O36 / #2419: presents wait for the title's sync interval on a 60 Hz display
    // (gpu/present_pacing.h); defaults to false on Emscripten/browser builds (the browser
    // compositor already paces swapchain frames) and true on native builds (report: present_pacing).
    // Override explicitly via "present_pacing": true|false in boot-options.json or --present-pacing[=0|1].
    bool present_pacing = kDefaultPresentPacing;
    // Title-driven present gap: false = 1 vblank minimum (60 fps menus), true = the title's sync
    // interval in vblanks (console 30 fps menus). --present-interval honor|min1; report: present_pacing.present_interval.
    bool present_honor_interval = false;
    // Backlog 37 / 34 (gpu/texture_budget.h, gpu/descriptor_heap.h): host GPU memory budget in MiB
    // (0 = unknown: only the base cap applies), base size cap in texels for streamed block-compressed
    // 2D textures (0 = none; tighter caps of 512 / 256 apply at 70 / 85 percent of the budget), and
    // the soft per-cache bind-group slot budget (0 = unlimited; exceeding it only counts).
    uint32_t gpu_memory_budget_mb = 0;
    // Where a non-zero gpu_memory_budget_mb came from, for the [texture_budget] boot log (#2419):
    // null = boot-options.json; "override" / "adaptive" = the page's --gpu-budget-mb[-force] argv.
    const char* gpu_memory_budget_source = nullptr;
    uint32_t texture_size_cap = 0;
    uint32_t bind_group_slot_budget = 0;
    // #2419: soft bounds of the storage relocation home cache (gpu/reloc_eviction_policy.h): MiB of
    // homes (0 = 512, at most 1024) and homes (0 = 12288, at most 65536). Its `[reloc_homes]` log
    // line shows whether misses are capacity evictions that a higher bound would keep (guest/boot_ro_pack.h).
    uint32_t storage_reloc_cap_mb = 0;
    uint32_t storage_reloc_max_entries = 0;
    // G71 (#663, #1508): optional cap on PresentX sync interval in 60 Hz vblanks (0 = no clamp,
    // honor the title's SetFrameIntervalX interval; > 0 clamps interval = min(interval, cap),
    // e.g. 1 for 60 Hz cap).
    uint32_t present_max_interval = 0;
    // #2419 debug: quarantine of compute read-back scratch buffers in ms (gpu/readback_scratch_guard.h:
    // canaries, poison on release, logs out-of-order completions and late writes). 0 = off (default);
    // env PG6_READBACK_GUARD_MS sets it where no boot option does.
    uint32_t readback_guard_ms = 0;
    // #2419: throttle of speculative compute-texture read-backs (gpu/compute_readback_dedup.h): each
    // texture at most once every N present epochs (0/1 = every epoch) and at most M KiB per present
    // epoch (0 = no budget). Both 0 = unchanged (default). Report: gpu_readback compute_*.
    uint32_t compute_readback_min_presents = 0;
    uint32_t compute_readback_kb_per_present = 0;
    // #2419: read-back kinds (bit 1 << ReadbackKind: 1 buffer copy, 2 texture copy, 4 occlusion
    // resolve, 8 timestamp resolve, 128 other resolve) that never hold queue signals
    // (DeviceOptions::readback_nonblocking_kinds). 0 = every read-back holds (default).
    uint32_t readback_nonblocking_kinds = 0;
    // #2419: `[rb_hold]` read-back hold-attribution line at most this often in ms (0 = off).
    uint32_t readback_hold_trace_ms = 0;
    // #2419 mitigation: at most this many ms of guest time between two presents; the guest clock
    // holds until the next present once a frame used it (os/win32_kernel.h SetGuestClockPresentCap).
    // 0 = off (default). Report: guest_clock.
    uint32_t guest_clock_max_per_present_ms = 0;
    // #2419 debug: ExecuteIndirect argument writer trace (gpu/indirect_writer_trace.h): N sampled
    // commands get their record read back and classified against the writable bindings before
    // them, logged as [i105w]. 0 = off (default); env PG6_INDIRECT_WRITER_TRACE where no option does.
    uint32_t indirect_writer_trace = 0;
    // No samples before this many ms after boot (late world frames); env PG6_INDIRECT_WRITER_TRACE_FROM_MS.
    uint32_t indirect_writer_trace_from_ms = 0;
    // Only these type-105 compute shaders ("hex,hex"); env PG6_INDIRECT_WRITER_TRACE_CS.
    std::string indirect_writer_trace_cs;
    // #2419 prototype: dynamic descriptor heap view for `dyn_heap` stages (gpu/dyn_heap_bridge.h,
    // docs/DYNAMIC_DESCRIPTOR_ABI.md). Off by default; env PG6_DYNAMIC_DESCRIPTORS=1 where no option
    // does. `dynamic_descriptors_mb`: arena size (default 256, at most 512).
    bool dynamic_descriptors = false;
    uint32_t dynamic_descriptors_mb = 0;
    // #2419: create each PSO's predicted WebGPU pipeline at PSO creation instead of at its first draw
    // (gpu/eager_pso.h, `[eager_pso]` hit / miss lines). Off by default; env PG6_EAGER_PSO=1 where no option does.
    bool eager_pso = false;
    // `ro_pack_uncapped`: copy packed read-only views up to 128 MiB instead of cutting them at 4 MiB
    // (gpu/ro_pack_cap.h; default on for lossless rendering, env PG6_RO_PACK_UNCAPPED=0|1).
    bool ro_pack_uncapped = true;
    // `ro_pack_reuse`: leave out copies of ro_pack sets already built and unchanged (gpu/ro_pack_reuse.h;
    // default on; `"ro_pack_reuse": false` or env PG6_RO_PACK_REUSE=0 turns it off).
    bool ro_pack_reuse = true;
    // `ro_pack_reuse_mb`: cap of the reuse store's slabs in MiB (16..1024, default 128; slabs are
    // added as needed; env PG6_RO_PACK_REUSE_MB overrides).
    uint32_t ro_pack_reuse_mb = 128;
    // O36: runtime switches mirroring the playgta6_boot harness flags (A/B runs of a browser
    // regression without a rebuild). All on by default, except the fence publish lag (#663): queue
    // fence values publish at issue unless it is on; its frames / cap apply only then.
    bool fence_publish_lag = false;           // d3d12 DeviceOptions::fence_publish_lag (--fence-lag)
    uint32_t fence_publish_lag_frames = 1;    // G69/G71: DeviceOptions::fence_publish_lag_frames
    uint32_t fence_publish_cap_ms = 33;       // G69/G71: DeviceOptions::fence_publish_cap_ms
    bool defer_gpu_objects = true;            // d3d12 DeviceOptions::defer_gpu_objects (--eager-gpu-objects)
    bool xmem_shared_pages = true;            // os::win32::set_process_shared_zone (--no-xmem-shared-pages)
    bool present_frame_waits = true;          // WaitFrameEventX(PRESENT, token) waits for the token's present
    bool audio_endpoint = true;               // CLSID_MMDeviceEnumerator resolves (default render endpoint)
    // Optional pipeline/shader dump directory (e.g. "/pg6_dump" in browser MEMFS); empty preserves
    // any pre-configured DeviceOptions::dump_dir (native --dump-pipelines / PG6_DUMP_PIPELINES).
    std::string dump_pipelines_dir;
};

struct BootResult {
    BootStatus status = BootStatus::BadConfig;
    BootStats stats{};
    std::string report_json;  // always set
    std::string summary;      // human-readable, always set
};

// Runs the boot sequence on the calling host thread. Only one boot may run at a time per process;
// a previous boot's state is released first (see reset_boot).
BootResult run_boot(const BootConfig& config);

// O36/G71: run options of a boot that has no command line (the browser boot), as a JSON object:
//   {"max_wall_ms": 300000, "max_dispatches": 0, "arena_log_limit": 4096,
//    "import_trace_limit": 0, "report_to_log": true, "verify_window_marks": false,
//    "present_pacing": false, "present_interval": "min1", "gpu_memory_budget_mb": 0,
//    "texture_size_cap": 0, "bind_group_slot_budget": 0, "present_max_interval": 0, "readback_guard_ms": 0,
//    "storage_reloc_cap_mb": 0, "storage_reloc_max_entries": 0,
//    "readback_nonblocking_kinds": 0, "readback_hold_trace_ms": 0,
//    "guest_clock_max_per_present_ms": 0,
//    "fence_publish_lag": false, "fence_publish_lag_frames": 1, "fence_publish_cap_ms": 33,
//    "defer_gpu_objects": true, "xmem_shared_pages": true, "present_frame_waits": true,
//    "audio_endpoint": true, "dump_pipelines_dir": "/pg6_dump", "section_open_va": 0,
//    "section_close_va": 0, "section_report_ms": 30000, "wait_profile_ms": 0,
//    "bink_rate_log_ms": 0, "bink_skip": false,
//    "indirect_call_cache": true, "xmem_ring_start_ms": 250000, "bind_group_trace": false}
// Every key is optional, unknown keys are ignored; "report_to_log" sets report_sink to
// log_report_json. False (config unchanged) if `json` is not a JSON object.
bool apply_boot_options_json(std::string_view json, BootConfig& config);

// O36: writes a report through os::log as lines "[boot-report <i>/<n>] <chunk>" (chunks of at
// most `chunk_bytes`, split on UTF-8 boundaries); concatenating the chunks in order gives the
// report back. `write` replaces os::log (tests).
void log_report_json(std::string_view report_json,
                     size_t chunk_bytes = 8192,
                     const std::function<void(std::string_view)>& write = {});

// O36: the browser boot's one call: reads `path` through `read` (absent = nothing to do) and
// applies it with apply_boot_options_json. False only for a file that is not a JSON object.
using BootFileReader = std::function<bool(const std::string& path, std::vector<uint8_t>& out)>;
bool load_boot_options(BootConfig& config,
                       const BootFileReader& read,
                       const std::string& path = "boot/boot-options.json");

// Releases everything the last boot created (image, PEB, threads), restores the fault handler,
// the dispatch observer and the CRT exit hook, and resets the guest runtime registries
// (reset_guest_runtime). Not safe while guest code runs.
void reset_boot();

// Allocates a TEB + implicit TLS block (template copied, zero-fill zeroed, vector in
// TEB.ThreadLocalStoragePointer) and a guest stack for a new guest thread of the booted process.
// Guest threads that O16 (com_bridge.h) creates lazily for host threads - CreateThread start
// routines, task-queue and pool callbacks - get the same TEB/TLS setup automatically: from the
// main thread's setup until reset_boot the boot owns com::set_guest_thread_init_hook, which also
// binds the thread's last-error slot and runs the TLS callbacks with DLL_THREAD_ATTACH. `thread_id` 0 takes os::win32::GetCurrentThreadId(). Requires a boot whose
// process setup succeeded (the process block stays alive after run_boot returns).
bool prepare_guest_thread(uint64_t stack_size, uint32_t thread_id, GuestThreadContext& out);
void release_guest_thread(GuestThreadContext& context);

// Binds `context` to the calling host thread: GetLastError/SetLastError use its TEB slot and
// fault reports use its stack. nullptr unbinds. Returns the previous context.
GuestThreadContext* activate_guest_thread(GuestThreadContext* context);

// Runs every module's TLS callbacks (DLLs first, the executable last) for `reason` on `context`
// (e.g. kDllThreadAttach for a new thread). Returns the number that ran.
size_t run_tls_callbacks(GuestThreadContext& context, uint32_t reason);

// Ends the running boot as if the guest exited with `exit_code` (never returns while a boot runs
// on this thread; returns false otherwise).
bool request_exit(int32_t exit_code);

// Host-level fault inside guest code (access violation, stack overflow), reported by the native
// harness from its exception/signal handler. Builds the report of the boot running on this
// thread ("host_access_violation" etc.; `host_pc` is mapped to a lifted function), stores it as
// the last report and returns false if no boot is active. The harness then writes the report and
// terminates the process: execution cannot resume after a host fault.
bool report_host_fault(const char* kind, uint64_t host_address, uint64_t host_pc);

// True when the calling thread is a guest thread other than the boot's main thread and the boot
// has already ended (run bound, stop request, exit, fault): the outcome is decided, so a fault of
// a thread that outlives it (e.g. the title's frame watchdog firing because the main thread was
// stopped while the harness tears down) is logged and must not replace it. The caller parks the
// thread instead of reporting the fault. False otherwise (report as usual).
bool late_guest_fault(const char* kind);

// Asks the running boot to stop cleanly (thread-safe, any thread, e.g. the live window's close):
// the boot thread stops at its next dispatch like a bound (status limit, kind "stop_requested")
// and the harness writes the normal report. Sticky until the process ends.
void request_boot_stop();

// Like request_boot_stop, for a host-side failure the run cannot continue past (e.g. the native
// executor's unrecoverable GPU device loss): the boot stops at its next dispatch with status fault,
// fault kind `kind` (a string literal) and `message`, instead of a clean stop_requested bound.
void request_boot_stop_fault(const char* kind, const std::string& message);

// Called on the faulting thread at the end of capturing a fault record (guest traps, unresolved
// imports, indirect misses ...) with the fault_record JSON object, so the harness can write a
// minidump while that thread's stack is still live. Null clears it.
using FaultHookFn = void (*)(const std::string& fault_record_json);
void set_fault_hook(FaultHookFn hook);

// Saved CPU state and stack of one guest thread, for crash dumps (guest/minidump.h).
struct GuestThreadSnapshot {
    uint32_t thread_id = 0;
    uint64_t rsp = 0;
    uint64_t stack_limit = 0;
    uint64_t stack_top = 0;
    uint64_t gpr[16] = {};
};
// Snapshots the boot's guest threads (best effort: racy reads of running threads, and it gives up
// on a lock another thread holds instead of blocking in a fault path). Returns the count written.
size_t snapshot_guest_threads(GuestThreadSnapshot* out, size_t max);
// The boot arena's geometry: host address = guest_base + guest VA, valid VAs are
// [space_base, space_base + space_size). False without a valid arena.
bool guest_address_space(uint64_t* guest_base, uint64_t* space_base, uint64_t* space_size);

// Report / summary of the last boot (also after report_host_fault).
std::string last_report_json();

// Reports that the title presented its first frame: the report's first_present records the import
// calls made so far per guest thread and import. Later calls are ignored; reset by the next boot.
void mark_first_present();

// Milliseconds since the boot started (the clock of the report's elapsed_ms / frame_times).
uint64_t boot_elapsed_ms();

// The boot milestones reached so far as `[{"name": "FIRST_PRESENT", "t_ms": 1234}, ...]` on the boot_elapsed_ms() clock
// (the browser's io timeline reports them so its rows can be placed between two milestones).
std::string boot_milestones_json();

// Frames the title has presented so far.
uint64_t boot_present_count();

// Source of extra top-level report members: returns `"name": value[, ...]` text (no braces, no
// trailing comma; empty for none), called whenever the report is built. nullptr removes it.
using ReportExtension = std::string (*)();
void set_report_extension(ReportExtension extension);
// Whole-process counters the report's `frame_breakdown` samples at every present, from outside the
// guest library (the live executor): time inside the executor (and its split), packet bytes handed
// to it. nullptr (the default) samples zeros.
struct FrameCounters {
    uint64_t executor_ns = 0;
    uint64_t submitted_bytes = 0;
    uint64_t executor_encode_ns = 0;       // of executor_ns: command encoding + queue submit
    uint64_t executor_bind_groups_ns = 0;  // ... bind group creation
    uint64_t executor_textures_ns = 0;     // ... texture creation
    uint64_t executor_events_ns = 0;       // ... callbacks / housekeeping after each batch
};
using FrameCounterSource = void (*)(FrameCounters* out);
void set_frame_counter_source(FrameCounterSource source);
// Build metadata (a JSON object: source commit, dirty flag, recomp hash, profile, executor) the report
// carries as `build`. Set once before boot by the harness / wasm entry; empty means no block.
void set_build_info_json(std::string json);
std::string last_summary();

// The import trace of the last boot (BootConfig::import_trace_limit): one line per import call,
// "seq thread dll!symbol arg0 arg1 arg2 arg3 arg4" (hex arguments: rcx rdx r8 r9 [rsp+0x28]).
std::string import_trace_text();

// Dispatched calls and import calls of the running (or last) boot so far; safe from any thread.
struct LiveCounters {
    uint64_t dispatches = 0;
    uint64_t import_calls = 0;
    uint64_t arena_events = 0;  // reserve / commit / release events of the boot arena
};
LiveCounters live_counters();

// The running boot's dispatch observer takes the lean path for lifted targets (only counts the
// dispatch and checks the stop bounds, except for Bink / audio probe addresses): no fault record,
// indirect-target recording, wall bound or event trace is on. Fixed for the whole run.
bool dispatch_observer_lean();

// The live present state of the running boot (the newest `present_samples` entry): presents so
// far, draws of the newest present, wall ms of the newest present. Safe from any thread; drives
// the input script's `wait` steps (guest/input_script.h).
struct PresentStatus {
    uint64_t presents = 0;
    uint64_t draws_per_frame = 0;
    uint64_t wall_ms = 0;
    uint64_t draws_avg = 0;  // mean draws per present over the last 1000 ms (rounded)
};
PresentStatus present_status();

// Lifted function containing a host code address (exact only for natively compiled lifted code:
// nearest lifted function pointer at or below `host_pc`). 0 if unknown.
uint64_t guest_function_for_host_pc(uint64_t host_pc, uint64_t* offset = nullptr);

// "dll!symbol" of the last import the guest thread `thread_id` called ("" if none or unknown).
std::string guest_thread_last_import(uint32_t thread_id);

// Bounded, sanitized JSON array of live guest threads (up to 64) for runtime diagnostics:
// thread_id, rip, rsp, last_import {name, seq, return_address, args[0..1]}, stack_scan (up to 8).
// When `drain_threads_out` is non-null, populates it with guest thread IDs currently inside the
// streaming drain loop. Thread-safe and safe on windowed [16 GiB, 40 GiB) stacks.
std::string live_threads_diagnostics_json(std::vector<uint32_t>* drain_threads_out = nullptr);

// Watched sections (BootConfig::section_open_va, guest/section_tracker.h) as a JSON object: counts
// and every section open at least section_report_ms, with thread, caller and open time. "" when off.
std::string watched_sections_json();

// Estimated host bytes of the shader pack key index and the parsed stage reflection (boot report,
// memory_budget.process); set once by the harness after it loads them, 0 until then.
void note_host_table_bytes(uint64_t shader_pack_index, uint64_t stage_reflection);
uint64_t host_shader_pack_index_bytes();
uint64_t host_stage_reflection_bytes();

}  // namespace playgta6::guest

namespace playgta6::gpu::d3d12_guest::xbox {

// G71 (#663, #1508): process-wide cap on PresentX sync interval in 60 Hz vblanks (0 = no clamp,
// honor the title's SetFrameIntervalX interval; > 0 clamps interval = min(interval, cap),
// e.g. 1 for 60 Hz cap). Defined in runtime/gpu/d3d12_xs_xbox.cpp.
void set_present_max_interval(uint32_t max_interval);
uint32_t present_max_interval();

}  // namespace playgta6::gpu::d3d12_guest::xbox

// ---------------------------------------------------------------------------
// C ABI (guest memory = os::win32::get_vmem_arena())
// ---------------------------------------------------------------------------

extern "C" {

typedef int32_t (*Pg6BootReadFn)(void* context, uint64_t offset, void* dst, uint64_t len);
typedef size_t (*Pg6BootCaptureHostStackFn)(void** frames, size_t max_frames);

struct Pg6GuestBootModule {
    // Image: either an in-memory container (image_bytes/image_size) or a reader callback.
    const uint8_t* image_bytes;
    uint64_t image_size;
    Pg6BootReadFn image_read;  // used when image_bytes is null
    void* image_read_context;
    const char* name;  // may be null
    const char* path;  // may be null
    const Pg6LiftedFunctionEntry* const* lifted_tables;
    const size_t* lifted_table_counts;
    size_t lifted_table_count;
    const Pg6BootImport* imports;
    size_t import_count;
    const Pg6ShardDispatchTable* const* shard_dispatch_tables;
    size_t shard_dispatch_table_count;
};

struct Pg6GuestBootConfig {
    const struct Pg6GuestBootModule* modules;  // modules[0] = the executable
    size_t module_count;
    const char* command_line;       // may be null
    const char* working_directory;  // may be null
    uint64_t stack_size;
    uint64_t max_dispatches;
    uint64_t max_wall_ms;
    uint32_t survey;            // nonzero = survey mode
    uint32_t skip_tls_callbacks;
    uint32_t skip_entry;
    uint32_t quiet;
    Pg6BootCaptureHostStackFn capture_host_stack;
};

// Runs the boot; fills `stats` (may be null). Returns the Pg6GuestBootStatus.
int32_t pg6_guest_boot_run(const struct Pg6GuestBootConfig* config, struct Pg6GuestBootStats* stats);
// Copies the last report / summary (NUL-terminated, truncated to size); returns the full length.
size_t pg6_guest_boot_report_json(char* buffer, size_t size);
size_t pg6_guest_boot_summary(char* buffer, size_t size);
void pg6_guest_boot_reset(void);
int32_t pg6_guest_boot_prepare_thread(struct Pg6GuestThreadContext* context, uint64_t stack_size);
void pg6_guest_boot_release_thread(struct Pg6GuestThreadContext* context);
struct Pg6GuestThreadContext* pg6_guest_boot_activate_thread(struct Pg6GuestThreadContext* context);
int32_t pg6_guest_boot_request_exit(int32_t exit_code);
int32_t pg6_guest_boot_report_host_fault(const char* kind, uint64_t host_address, uint64_t host_pc);

}  // extern "C"
