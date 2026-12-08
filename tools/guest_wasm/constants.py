"""Shared constants, compiler/linker flags, V8 limits, and regexes for guest Wasm64 builds."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Callable


SCHEMA_VERSION = 1

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_CACHE_DIR_REL = Path("work") / "wasm_obj_cache"

DEFAULT_OUT_DIR_REL = Path("web") / "dist"

DEFAULT_RUNTIME_LIB_REL = Path("runtime") / "build-wasm64" / "libplaygta6_core.a"

EMSDK_UPSTREAM_REL = Path("work") / "emsdk" / "upstream" / "emscripten"

RUNTIME_JS = "runtime.js"

RUNTIME_WASM = "runtime.wasm"

RUNTIME_SYMBOLS = "runtime.js.symbols"

GUEST_MANIFEST_FILE = "guest_manifest.json"

BUILD_MANIFEST_FILE = "build-manifest.json"

PROGRAM_MANIFEST_FILE = "program-manifest.json"

RESPONSE_FILE_NAME = "link_objects.rsp"

RESPONSE_FILE_THRESHOLD = 32

BOOT_LINKED_GUEST_DEFINE = "-DPG6_BOOT_LINKED_GUEST=1"

BOOT_PROGRAM_DEFINE = "-DPG6_BOOT_PROGRAM=1"

DEFAULT_GUEST_BOOT_ENTRY_REL = Path("runtime") / "main.cpp"

DEFAULT_WASM_BOOT_REL = Path("runtime") / "wasm_boot.cpp"

PROGRAM_LEVEL_UNITS: tuple[str, ...] = (
    "exports/pg6_export_thunks.cpp",
    "program_modules.cpp",
    "pg6_program.cpp",
)

SOURCE_SUFFIXES: frozenset[str] = frozenset({".ll", ".c", ".cc", ".cpp", ".cxx"})

IR_SUFFIXES: frozenset[str] = frozenset({".ll"})

CXX_SUFFIXES: frozenset[str] = frozenset({".cc", ".cpp", ".cxx"})

HEADER_SUFFIXES: frozenset[str] = frozenset({".h", ".hpp", ".inl"})

SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        "node_modules",
        "target",
        "local-data",
    }
)

# Bump whenever retarget_wasm64_ir changes its output (salted into .ll cache keys).
WASM64_IR_RETARGET_VERSION = 2

WASM64_SOURCE_TRIPLE = "wasm64-unknown-unknown"

WASM64_EMSCRIPTEN_TRIPLE = "wasm64-unknown-emscripten"

# Compile flags applied to every translation unit (plus `-O*` from --opt).
COMPILE_WASM_FLAGS: tuple[str, ...] = ("-sMEMORY64=1", "-pthread")

# Target features every object of the shared-memory pthread build must carry (what `emcc -pthread` implies).
# Passed explicitly to every compile, and merged into the `"target-features"` attribute of lifted IR (function
# attributes REPLACE the command-line features), so wasm-ld's feature check passes without --no-check-features.
SHARED_MEMORY_TARGET_FEATURES: tuple[str, ...] = ("+atomics", "+bulk-memory", "+mutable-globals")

SHARED_MEMORY_COMPILE_FLAGS: tuple[str, ...] = ("-matomics", "-mbulk-memory", "-mmutable-globals")

_IR_TARGET_FEATURES_RE = re.compile(r'"target-features"="([^"]*)"')

# Link flags matching runtime/CMakeLists.txt EMSCRIPTEN target_link_options.
LINK_FLAGS: tuple[str, ...] = (
    "-pthread",
    "-sMEMORY64=1",
    "-sPTHREAD_POOL_SIZE=4",
    "-sMODULARIZE=1",
    "-sEXPORT_NAME=createRuntimeModule",
    "-sALLOW_MEMORY_GROWTH=1",
    # Guest address space (runtime/os/vmem.h): identity-mapped guest pool in linear memory
    # [4 GiB, 16 GiB), runtime heap fenced below it.
    "-sMAXIMUM_MEMORY=16GB",
    "-Wl,--wrap=sbrk",
    # Stall poller (runtime/os/thread_state_table.h): which address each thread blocks on.
    "-Wl,--wrap=emscripten_futex_wait",
    "-sENVIRONMENT=worker",
    "-sERROR_ON_UNDEFINED_SYMBOLS=0",
    "-lexports.js",
    "-Wl,--undefined=__playgta6_indirect_call",
    "-Wl,--undefined=__playgta6_trap",
    "-Wl,--undefined=__playgta6_unimplemented",
    "-Wl,--undefined=__playgta6_divide_error",
)

STRIP_ALL_LINK_FLAG = "-Wl,--strip-all"

STRIP_LINK_FLAGS: tuple[str, ...] = (
    STRIP_ALL_LINK_FLAG,
    "-sASSERTIONS=0",
)

EMIT_SYMBOL_MAP_FLAG = "--emit-symbol-map"

PTHREAD_POOL_SIZE_PREFIX = "-sPTHREAD_POOL_SIZE="

LINK_OPT_LEVELS: frozenset[str] = frozenset({"Os", "Oz"})

WASM_EXCEPTIONS_FLAG = "-fwasm-exceptions"

INITIAL_MEMORY_PREFIX = "-sINITIAL_MEMORY="

STACK_SIZE_PREFIX = "-sSTACK_SIZE="

DEFAULT_PTHREAD_STACK_SIZE_PREFIX = "-sDEFAULT_PTHREAD_STACK_SIZE="

ASSERTIONS_PREFIX = "-sASSERTIONS="

# `arguments` carries the page's runtime argv (web/loader.js: --gpu-budget-mb[-force]=N from
# ?gpuBudgetMb= or the adaptive tier); without it Emscripten drops Module.arguments and main()
# sees no flags (#2419: the texture budget stayed at the 768 MiB default).
BROWSER_BOOT_INCOMING_MODULE_JS_API = (
    "arguments,locateFile,instantiateWasm,mainScriptUrlOrBlob,print,printErr,"
    "preRun,onRuntimeInitialized,noInitialRun,setStatus,onExit"
)

SPLIT_INCOMING_MODULE_JS_API = (
    f"{BROWSER_BOOT_INCOMING_MODULE_JS_API},dynamicLibraries"
)

BROWSER_BOOT_EXPORTED_RUNTIME_METHODS = (
    "wasmMemory,FS,HEAPU8,addRunDependency,removeRunDependency"
)

BROWSER_BOOT_EXPORTED_FUNCTIONS = (
    "_main,_playgta6_get_input_state_ptr,_playgta6_audio_ring,"
    "_playgta6_storage_generation,_playgta6_storage_take_changed"
)

BROWSER_BOOT_EXPORT_LINK_FLAGS: tuple[str, ...] = (
    f"-sINCOMING_MODULE_JS_API={BROWSER_BOOT_INCOMING_MODULE_JS_API}",
    f"-sEXPORTED_RUNTIME_METHODS={BROWSER_BOOT_EXPORTED_RUNTIME_METHODS}",
    f"-sEXPORTED_FUNCTIONS={BROWSER_BOOT_EXPORTED_FUNCTIONS}",
)

# Chrome/V8 enforces hard WebAssembly instantiation and per-function limits:
#   - kV8MaxWasmModuleSize = 1 GiB (1,073,741,824 bytes)
#   - kV8MaxWasmFunctionSize = 7,654,321 bytes (~7.65 MB / ~7.30 MiB)
#   - kV8MaxWasmFunctionLocals = 50,000 locals per function
V8_MAX_WASM_MODULE_BYTES = 1024 * 1024 * 1024

V8_MAX_WASM_FUNCTION_BYTES = 7_654_321

V8_MAX_WASM_FUNCTION_LOCALS = 50_000

LARGE_FUNC_BODY_THRESHOLD_BYTES = 1024 * 1024

V8_MODULE_WARN_FRACTION = 0.90

V8_FUNC_BODY_WARN_FRACTION = 0.75

V8_FUNC_LOCALS_WARN_FRACTION = 0.80

# Split-module dynamic linking (R28/R31/R37e): -fPIC + -sMAIN_MODULE=1 + -sSIDE_MODULE=1
# (default) or -sSIDE_MODULE=2 (asymmetric / pruned), with registration tables in an extra
# side module, filtered whole-archive runtime lib, growable 16 GiB linear memory, and
# Module.dynamicLibraries loaded by web/loader.js.
PIC_FLAG = "-fPIC"

MAIN_MODULE_FLAG = "-sMAIN_MODULE=1"

SIDE_MODULE_FLAG = "-sSIDE_MODULE=1"

SIDE_MODULE_PRUNED_FLAG = "-sSIDE_MODULE=2"

SPLIT_DEFAULT_INITIAL_MEMORY = "64MB"

# Pre-warm 16 em-pthread workers for split-module browser builds instead of 48: each
# pre-spawned V8 Isolate consumes ~100-150 MiB of Chrome private commit immediately at boot
# (48 workers = ~5-7 GiB upfront), while Emscripten spawns additional workers on demand for
# 43+ guest threads. Callers can still override via --pthread-pool-size N.
SPLIT_DEFAULT_PTHREAD_POOL_SIZE = 16

SPLIT_RUNTIME_ARCHIVE_EXCLUDES: tuple[str, ...] = ("wasm_boot.cpp.o", "main.cpp.o")

SIDE_MODULE_CTOR_EXPORT_FLAG = "-Wl,--export-if-defined=__wasm_call_ctors"

SIDE_MODULE_LINK_FLAGS: tuple[str, ...] = (
    "-sMEMORY64=1",
    "-pthread",
    SIDE_MODULE_FLAG,
)

SIDE_MODULE_PRUNED_LINK_FLAGS: tuple[str, ...] = (
    "-sMEMORY64=1",
    "-pthread",
    SIDE_MODULE_PRUNED_FLAG,
    SIDE_MODULE_CTOR_EXPORT_FLAG,
)

SIDE_MODULE_NAME_TEMPLATE = "guest_part_{index}.wasm"

_SIDE_MODULE_FILENAME_RE = re.compile(r"^guest_part_(\d+)\.wasm$")

SIDE_RESPONSE_FILE_TEMPLATE = "side_part_{index}.rsp"

SIDE_EXPORTS_RESPONSE_FILE_TEMPLATE = "side_part_{index}_exports.rsp"

LLVM_NM_DEFINED_GLOBAL_TYPES: frozenset[str] = frozenset({"T", "W", "D", "B", "R", "C", "V"})

LLVM_NM_UNDEFINED_TYPES: frozenset[str] = frozenset({"U", "w"})

LLVM_NM_MAX_CMD_CHARS = 16_384

SIDE_MODULE_MIN_INPUT_BYTES_FOR_SIZE_GUARD = 64 * 1024  # 64 KiB

SIDE_MODULE_MIN_OUTPUT_BYTES = 4096  # 4 KiB (catches ~676 B stripped side modules)

SIDE_MODULE_REQUIRED_EXPORT_NAMES: frozenset[str] = frozenset(
    {
        "__wasm_call_ctors",
        "pg6_import_thunks",
        "pg6_import_thunk_count",
        "pg6_export_thunks",
        "pg6_export_thunk_count",
    }
)

SPLIT_STRATEGIES: frozenset[str] = frozenset({"balanced", "contiguous", "asymmetric", "capped"})

DEFAULT_SPLIT_STRATEGY = "balanced"

# Proven Chrome two-part ceiling: pack part_0 up to ~994 MiB so part_1 lands near ~171 MiB.
DEFAULT_MAX_SIDE_MODULE_MIB = 994

# `capped` strategy: every part stays <= this many MiB of `.o` estimate (#2419). Sized so the whole
# guest fits ONE code part: cross-part calls then stay internal instead of needing ~88k exported
# JSFunctions per pthread isolate in V8's shared 4 GiB cage (per-pthread heap ~46 -> ~12 MB). The
# `.o` estimate runs ~7% above the linked size (968 MiB -> 905 MiB at -O1), so a part at the cap
# links to ~935 MiB, under the loader/V8 1024 MiB limit; a larger guest splits into 2 parts again.
DEFAULT_CAPPED_SIDE_MODULE_MIB = 1000

MAX_SIDE_MODULE_MIB_LIMIT = V8_MAX_WASM_MODULE_BYTES // (1024 * 1024)

DEFAULT_SPLIT_NODE_MAX_OLD_SPACE_MB = 16384

PROXY_TO_PTHREAD_FLAG = "-sPROXY_TO_PTHREAD=1"

# Each in-flight CMD_LOAD instantiates the guest parts in a new isolate; all isolates share V8's 4 GiB
# pointer-compression cage. 8 survived warm relaunches with lazy GOT entries (#2419); 16 overflowed it before them
# but fits since the one-module guest (#2942, ~12 MB V8 heap per thread).
DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS = 16

DEFAULT_MAX_IDLE_PTHREAD_WORKERS = 4

SPLIT_PTHREAD_OPT_MARKER = "/* __playgta6_split_pthread_opt_v1__ */"

# Shard-level indirect-call dispatch (R37: Pg6ShardDispatchTable).
INDIRECT_DISPATCH_MODES: frozenset[str] = frozenset({"table", "shard"})

DEFAULT_INDIRECT_DISPATCH = "table"

SHARD_DISPATCH_FN_PREFIX = "__playgta6_dispatch_shard_"

SHARD_DISPATCH_TABLE_PREFIX = "__playgta6_shard_dispatch_"

SIDE_MODULE_REQUIRED_EXPORT_PREFIXES: tuple[str, ...] = (
    "pg6_register_",
    "pg6_dispatch_",
    "pg6_entry_",
    "pg6_import_thunks_",
    "pg6_import_thunk_count_",
    "pg6_export_thunks_",
    "pg6_export_thunk_count_",
    "__playgta6_register_lifted_functions_",
    "__playgta6_lifted_functions_",
    "__playgta6_lifted_function_count_",
    SHARD_DISPATCH_FN_PREFIX,
    SHARD_DISPATCH_TABLE_PREFIX,
)

LEGACY_TABLE_BASELINE_ENTRIES = 437_813

# Pure-Python WebAssembly binary inspection constants (Wasm Core + Memory64 + dylink.0).
WASM_MAGIC = b"\x00asm"

WASM_VERSION = 1

WASM_SECTION_CUSTOM = 0

WASM_SECTION_IMPORT = 2

WASM_SECTION_TABLE = 4

WASM_SECTION_EXPORT = 7

WASM_SECTION_CODE = 10

WASM_KNOWN_SECTION_IDS: frozenset[int] = frozenset(range(0, 14))

WASM_DYLINK_MEM_INFO = 1

WASM_REFTYPE_FUNCREF = 0x70

WASM_LIMITS_FLAG_HAS_MAX = 0x01

WASM_LIMITS_FLAG_MEMORY64 = 0x04

WASM_TABLE_EXTENDED_PREFIX = 0x40

VERIFY_FLAGS: tuple[str, ...] = (
    "--require-memory64",
    "--require-shared-memory",
    "--require-host-imports",
)

OPT_LEVELS: frozenset[str] = frozenset({"O0", "O1", "O2", "O3", "Os", "Oz"})

_SIZE_TOKEN_RE = re.compile(r"^([0-9]+)([A-Za-z]*)$")

_NODE_MAX_OLD_SPACE_RE = re.compile(
    r"(?:^|\s+)--max[-_]old[-_]space[-_]size(?:=\S+|\s+\S+)(?=\s|$)"
)

_WINDOWS_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s\"'<>|,;()\[\]]+")

_UNC_PATH_RE = re.compile(r"\\\\[^\s\"'<>|,;()\[\]]+")

_POSIX_PATH_RE = re.compile(
    r"/(?:Users|home|tmp|var|opt|root|mnt|private|etc|usr|Library|Volumes)/[^\s\"'<>|,;()\[\]]*"
)

_TARGET_DATALAYOUT_RE = re.compile(r"^[ \t]*target[ \t]+datalayout[ \t]*=")

_TARGET_TRIPLE_WASM64_RE = re.compile(
    r'^([ \t]*target[ \t]+triple[ \t]*=[ \t]*)"wasm64-unknown-unknown"([ \t]*(?:;.*)?)$'
)

_TARGET_DATALAYOUT_LINE_RE = re.compile(
    r"^[ \t]*target[ \t]+datalayout[ \t]*=[^\r\n]*(?:\r\n|\n|$)",
    re.MULTILINE,
)

_TARGET_TRIPLE_WASM64_LINE_RE = re.compile(
    r'^([ \t]*target[ \t]+triple[ \t]*=[ \t]*)"wasm64-unknown-unknown"([ \t]*(?:;[^\r\n]*)?)(?=\r\n|\n|$)',
    re.MULTILINE,
)

_LOCAL_INCLUDE_RE = re.compile(rb'^[ \t]*#[ \t]*include[ \t]*"([^"\r\n]+)"', re.MULTILINE)

CommandRunner = Callable[..., "CommandResult"]

WhichFn = Callable[[str], str | None]

_EMCC_NAMES: tuple[str, ...] = ("emcc", "emcc.bat", "emcc.cmd", "emcc.exe", "emcc.py")

_EMXX_NAMES: tuple[str, ...] = (
    "em++",
    "em++.bat",
    "em++.cmd",
    "em++.exe",
    "em++.py",
    "emxx",
    "emxx.bat",
    "emxx.cmd",
)

_EMAR_NAMES: tuple[str, ...] = ("emar", "emar.bat", "emar.cmd", "emar.exe", "emar.py")

_LLVM_NM_NAMES: tuple[str, ...] = (
    ("llvm-nm.exe", "llvm-nm", "llvm-nm.bat", "llvm-nm.cmd")
    if os.name == "nt"
    else ("llvm-nm", "llvm-nm.exe", "llvm-nm.bat", "llvm-nm.cmd")
)

KEY_STAMP_FILE_NAME = "key-stamps-v1.json"

# The lifted indirect-call inline cache was only proven with the guest linked as one module: with
# the old two-part link Chrome's renderer died ~36 s into a boot (V8 cage pressure, #2419).
INDIRECT_CALL_CACHE_SPLIT_WARNING = (
    "guest linked into {parts} code parts: the indirect-call inline cache is only proven with one "
    "part (#2419); run_browser_boot.py boots this build with boot option indirect_call_cache=false "
    "(relift with --no-indirect-call-cache to drop it from the code)"
)

LINK_CACHE_DIR_NAME = "linked"

LINK_CACHE_KEEP_PER_LABEL = 2

DEFAULT_LINK_JOBS = 2

WASM_METRICS_STAMP_FILE_NAME = "wasm-metrics-v1.json"

SIDE_MODULES_FINGERPRINT_VERSION = "playgta6-side-modules-fp-v2"
