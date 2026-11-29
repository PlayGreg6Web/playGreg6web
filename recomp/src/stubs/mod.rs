//! Import thunk and runtime call-bridge generator.
//!
//! Recompiled guest code reaches imported functions through IAT slots (`call [rip+slot]`,
//! `jmp [rip+slot]`). This module binds every import of a parsed [`Pe64`](crate::pe::Pe64) to the C-ABI shim of
//! the runtime that implements it and emits the glue that calls that shim from guest state:
//!
//! 1. [`Catalogue::scan`] reads the runtime shim headers and records every `extern "C"`
//!    function with its parameter and return kinds.
//! 2. [`plan_bridge`] resolves each import (normal and delay-load) to a shim or to an
//!    [`Unresolved`] reason.
//! 3. [`render_bridge`] emits a C++ header + source (one thunk per import plus a table sorted by
//!    IAT slot RVA), the default guest-state seam header and a JSON manifest. Output is
//!    deterministic: identical inputs give byte-identical files.
//!
//! # Shim catalogue
//! The catalogue is scanned from the headers passed in, not from a checked-in list: the
//! declarations are the single source of truth for both the set of shims and their signatures
//! (which the marshaling depends on), so the catalogue cannot drift from the runtime. The
//! scanner is a small tokenizer, not a C++ parser. It reads `extern "C" { ... }` blocks and
//! `extern "C"` declarations at global scope, skips namespaces, class bodies and preprocessor
//! lines, and resolves global `using`/`typedef` aliases, `struct`/`enum` names and builtin
//! types to a [`TypeKind`]. Anything it cannot classify becomes [`TypeKind::Unknown`] and makes
//! that shim unbindable instead of guessing.
//!
//! # Name mapping
//! The DLL picks the shim families that may implement it, in priority order
//! ([`shim_families_for_dll`]; DLL names compare case-insensitively, `.dll` optional):
//!
//! | DLL | Families | Name rule | Audited |
//! | :--- | :--- | :--- | :--- |
//! | API sets `api-ms-win-crt-*`, `ucrtbase`, `vcruntime140`, `vcruntime140_1` | `pg6_crt_` | tables only | yes |
//! | `ws2_32` | `pg6_ws2_`, then `pg6_win32_` | tables only / tables, then key | yes / no |
//! | `kernel32`, `kernelbase`, `advapi32`, `winhttp`, `bcrypt`, `user32`, `combase`, `ole32`, other API sets `api-ms-win-*` / `ext-ms-win-*` | `pg6_win32_` | tables, then key | no |
//! | `xgameruntime`, Xbox Live (`microsoft.xbox.services*`) | `pg6_gdk_` | tables, then key | no |
//! | `d3d12`, `d3d12_x`, `d3d12_xs` | `pg6_d3d12_` | tables, then key | no |
//! | `xmem`, `xcrdapi`, `xg_xs`, `gameinput` | `pg6_xbox_` | tables only | yes |
//! | `libhttpclient.gdk`, `bink2scarlett`, `acphal`, `xapu`, `chad`, `amd_fidelityfx_loader_xbox`, `xboxbvhbuilder`, `mfplat`, `mfreadwrite` | `pg6_mw_` | tables only | yes |
//!
//! **Export tables** are authoritative. Every file passed in (headers and `.cpp` sources) is
//! scanned for the runtime's export-registration tables ([`scan_tables`]): the `(DLL, export
//! name, ordinal, symbol)` tuples the runtime registers in the module registry for
//! `GetProcAddress` (`E(TAG, "Name", symbol)` X-macros, `{kDll, "Name", proc_address(&symbol)}`
//! arrays, `export_entry("Name", &symbol, ordinal)` lists). An import binds the family symbol a
//! table registers under its exact name: the entry under the import's own DLL when there is one,
//! else the entry under another DLL of the family (`ucrtbase.dll!malloc` takes the
//! `api-ms-win-crt-heap` entry). This is exact where name keys are not (`_exit` / `exit`,
//! C++-decorated `??0XboxBvhBuilder@@QEAA@...`, `__stdio_common_vsprintf`).
//! **Name keys** (families with "tables, then key"): when no table entry exists, the import name
//! and the shim name (prefix stripped) are compared with case and underscores ignored, so
//! `CreateFileW` binds `pg6_win32_create_file_w` and `XTaskQueueCreate` binds
//! `pg6_gdk_xtask_queue_create`. Two shims with the same key make the import ambiguous.
//! **Ordinals**: an ordinal import resolves under the export name a table registers for that
//! (DLL, ordinal) ([`Catalogue::ordinal_import_name`]: `WS2_32.dll` #3 = `closesocket` from
//! `winsock_ordinals.cpp`, `GameInput.dll` #1 = `GameInputCreate`); without one it is unresolved.
//! **Families in order**: the first family with a bindable shim wins; if none has one the first
//! family's reason is reported.
//!
//! # Shim audit
//! A shim that can be marshaled is not necessarily correct when recompiled MSVC code calls it
//! (variadic `va_list` arguments, MSVC struct layouts, host pointers returned into guest memory,
//! callbacks). Every shim of an audited family needs a row in `PG6_SHIM_AUDIT`
//! (`runtime/os/shim_audit.h`): `ok` binds; `deny` and `pending` leave the import a logging
//! thunk whose message carries the recorded reason ([`Unresolved::Denied`],
//! [`Unresolved::PendingAudit`]). `PG6_IMPORT_GAPS` records imports that knowingly have no shim
//! ([`Unresolved::Gap`]). [`Unresolved::recorded`] is the explicit reason an import stays
//! unbound; the manifest carries it as `recorded`.
//!
//! # Marshaling (Win64 ABI)
//! Parameter `i < 4` comes from `rcx rdx r8 r9` (integer and pointer kinds) or from the low lane
//! of `xmm<i>` (`float`/`double`); parameter `i >= 4` is the 8-byte stack slot at
//! `rsp + 40 + 8 * (i - 4)` (return address plus 32-byte shadow space). Integer arguments are
//! truncated to the declared type (only the low bits of a Win64 argument are defined; `bool`
//! tests the low byte), pointers are translated with `pg6_seam_host_ptr`. Results go to `rax`
//! (integers sign- or zero-extended per the declared type, pointers via `pg6_seam_guest_addr`)
//! or to the low lane of `xmm0`; `void` leaves `rax` untouched. The thunk then pops the return
//! address like `ret`. Shims that cannot be called this way are not bound: variadic functions,
//! structs passed or returned by value, unknown types and host function-pointer parameters
//! (guest callbacks would need a reverse guest trampoline).
//!
//! # Guest-state thunks
//! The runtime can implement an import completely in C++ as `extern "C" void
//! pg6_gthunk_<name>(void* state)` (`runtime/guest/guest_callbacks.h`: imports that take guest
//! callbacks, such as `CreateThread`, `qsort` or `_initterm`). For an import of a DLL with a
//! shim family whose name key matches such a guest-state thunk, the thunk takes precedence over
//! the family's shim: the generated `pg6_import_<n>` just forwards the guest state to it (it
//! marshals its own arguments and pops the return address itself). When several guest-state
//! thunks share a name key (`pg6_gthunk_exit` / `pg6_gthunk__exit`), the one whose name after
//! the prefix equals the import name binds; without such a thunk the import is ambiguous. An
//! export table entry that registers a guest-state thunk under exactly the import's DLL and name
//! (`{"GameInput.dll", "GameInputCreate", 1, &pg6_gthunk_game_input_create}` in
//! `xbox_scarlett_guest.cpp`) binds first, also for a DLL without a shim family. Guest-state
//! thunks are never audit-gated: they are written for guest callers.
//!
//! # Export thunks (dynamic `GetProcAddress` coverage)
//! The thunks above exist only for a module's static imports. Guest code that resolves an API
//! with `GetModuleHandle` + `GetProcAddress` needs a guest-callable entry for every export the
//! runtime registers, imported or not: [`plan_exports`] binds each `(DLL, export name)` of the
//! runtime's export tables under exactly the rules of a static import of it (family table,
//! export tables, audit verdict, marshalability, guest-state thunk precedence) and
//! [`render_exports`] emits one table `{dll, name, ordinal, flags, shim, thunk, reason}` with one
//! marshaling thunk per distinct shim (`playgta6-recomp export-thunks`; `build-program` emits it
//! once per program under `exports/`). Exports with no bindable shim carry the reason instead of
//! a thunk. See the `exports` module docs for the output files and `guest/export_thunks.h` for
//! the runtime side.
//!
//! # Unresolved imports
//! Every unresolved import still gets a thunk. On its first call it logs
//! `unresolved import DLL!symbol (slot 0x...)` plus the reason once through `pg6_seam_log`
//! (the runtime's `playgta6::os::log`), then calls the `[[noreturn]]`
//! `pg6_seam_trap_unresolved`, which aborts by default. An unresolved import is therefore fatal
//! on first use and harmless if never called; it never returns a made-up value, because no
//! single return value is a failure for every signature.
//!
//! # Guest-state seam
//! Everything that depends on the guest CPU state layout, guest memory or the runtime is behind
//! the functions of `pg6_guest_seam.h`. The generator writes a default seam matching the
//! lifter's `%playgta6.GuestState` (16 GPRs in x86 encoding order at offset 0, `xmm0..15` at
//! offset 160 with a 16-byte stride, guest addresses translated like lifted code does:
//! `host = __playgta6_guest_base + VA`, see `docs/wasm_abi.md` "Guest Address Space"). Only
//! top-level pointer arguments and pointer results are translated; pointers a shim stores into
//! guest memory (out-parameters, structures) are host pointers and are valid guest addresses only
//! under the identity mapping (the browser build) or when they point into the guest arena. Building the
//! thunks with `-DPG6_GUEST_SEAM_HEADER="<header>"` swaps in another seam without regenerating.
//! A seam provides `pg6_seam_get_gpr`/`pg6_seam_set_gpr`, `pg6_seam_get_xmm_lo`/
//! `pg6_seam_set_xmm_lo`, `pg6_seam_load_u64`, `pg6_seam_host_ptr`/`pg6_seam_guest_addr`
//! (null must map to null), `kPg6SeamStackArgOffset`, `pg6_seam_return`, `pg6_seam_log` and
//! `pg6_seam_trap_unresolved`.
//!
//! Code lifted with the translated CPU window (`MemoryModel::Windowed`, O29;
//! [`render_bridge_for`], [`render_exports_for`]) gets a seam that translates through the
//! runtime's `os/guest_window.h`, and thunks that marshal guest buffers ([`param_marshal`]): a
//! data pointer with a neighbouring length parameter (by name: `size`, `count`, `*_bytes`, ...;
//! the length after a run of pointers belongs to each of them, also past a fill value for a
//! buffer-named pointer as in `memset`, a count before the last pointer to it), a read-only C
//! string, a string destination without a length (`strcpy` / `strcat`: room for both strings),
//! or one pointee. A window buffer whose slots sit on adjacent host pages is passed in place; any
//! other window buffer as a bounce copy that is copied back after the call (non-const pointees),
//! and pointer results into a bounce copy map back to the guest address. Outside the window
//! nothing changes but one compare per pointer. The writable strings that remain one character
//! (`strtok` keeps its pointer, `itoa` has no source) are correct only when the window keeps runs
//! contiguous (see `runtime/guest/memory_model.h`).
//!
//! The loader fills each IAT slot with a value its indirect-call helper
//! (`__playgta6_indirect_call(state, target)`) maps back to the slot; `pg6_find_import_thunk`
//! then returns the thunk to run. Delay-load slots are bound the same way, so the guest's
//! delay-load helper never runs.

mod catalogue;
mod exports;
mod marshal;
mod render;
mod resolve;
mod scanner;
mod tables;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_cxx;
#[cfg(test)]
mod tests_runtime;

/// Generated thunk table header.
pub const HEADER_FILE: &str = "pg6_import_thunks.h";
/// Generated thunks and slot table.
pub const SOURCE_FILE: &str = "pg6_import_thunks.cpp";
/// Default guest-state seam header.
pub const SEAM_FILE: &str = "pg6_guest_seam.h";
/// Machine-readable binding manifest.
pub const MANIFEST_FILE: &str = "pg6_import_manifest.json";

/// Byte offset of the 16 GPRs in the default seam's guest state (lifter layout).
pub const SEAM_GPR_OFFSET: u64 = crate::lift::STATE_GPR_OFFSET;
/// Byte offset of `xmm0..xmm15` in the default seam's guest state (lifter layout).
pub const SEAM_XMM_OFFSET: u64 = crate::lift::STATE_XMM_OFFSET;
/// Distance between two XMM registers in the default seam's guest state.
pub const SEAM_XMM_STRIDE: u64 = crate::lift::STATE_XMM_STRIDE;
/// Byte offset of the `unwind_pending` flag in the default seam's guest state (lifter layout).
pub const SEAM_UNWIND_PENDING_OFFSET: u64 = crate::lift::STATE_UNWIND_PENDING_OFFSET;
/// Offset of the fifth argument from `rsp` at callee entry: return address + shadow space.
pub const STACK_ARG_OFFSET: u64 = crate::lift::CALLEE_STACK_ARG_OFFSET;

/// Runtime-written import thunks taking the guest state (`void pg6_gthunk_<name>(void* state)`).
const PREFIX_GTHUNK: &str = "pg6_gthunk_";

pub use catalogue::{CType, Catalogue, ShimDecl, ShimHeader, TypeKind, load_shim_header};
pub use exports::{
    EXPORT_HEADER_FILE, EXPORT_MANIFEST_FILE, EXPORT_SOURCE_FILE, ExportBinding, ExportCounts,
    ExportOutput, ExportPlan, ExportRow, plan_exports, render_export_coverage, render_exports,
    render_exports_for,
};
pub use marshal::{ParamMarshal, param_marshal, render_seam_for};
pub use render::{
    BridgeOutput, render_bridge, render_bridge_for, render_bridge_namespaced, render_coverage,
};
pub use resolve::{
    BridgePlan, GuestTarget, ImportBinding, Resolution, ShimResolver, Unresolved, name_key,
    plan_bridge, plan_import_list, shim_prefix_for_dll,
};
pub use tables::{
    AuditEntry, ExportEntry, GapEntry, NameRule, PREFIX_CRT, PREFIX_D3D12, PREFIX_GDK, PREFIX_MW,
    PREFIX_WIN32, PREFIX_WS2, PREFIX_XBOX, SHIM_FAMILIES, ShimFamily, Verdict, family,
    family_of_symbol, parse_import_list, scan_tables, shim_families_for_dll,
};

use self::marshal::{SOURCE_HELPERS, render_bound_thunk};
use self::render::{comment_text, cpp_str, json_str};
use self::resolve::{ShimIndex, dll_key, is_guest_state_thunk};
use self::scanner::{Tok, tokenize_keep_directives};
