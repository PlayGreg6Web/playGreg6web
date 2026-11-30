#!/usr/bin/env python3
"""Native first-boot harness builder (Track 1 / R14).

Turns one module of a `playgta6-recomp build --target native` output directory into a host
executable that boots the guest in an ordinary, debuggable process
(`runtime/guest/boot_main.cpp`, boot sequence in `runtime/guest/boot.h`):

1. every lifted shard (`lift/shard-NNNNN.ll`) and the registration table (`lift/functions.ll`) is
   compiled to a host object with the LLVM tools (`opt -O<n>` then `llc -O<n>`), in parallel,
   cached by content: the cache key is SHA-256 over the IR (or the build manifest's FNV-1a hash
   of it, which lets `--delete-ir` drop compiled IR and still rebuild nothing), the flags,
   the tool versions and the retargeting code. The cache is machine-wide and shared by every
   checkout (see "Object cache" below). A wasm64 build is accepted too: its IR is retargeted on the fly exactly like
   `playgta6-recomp build --target native` would emit it (`recomp/src/lift/target.rs`: the
   datalayout line is dropped, the triple replaced, `attributes #0` set to
   `uwtable "target-cpu"="<cpu>"`).
2. a small CMake project (`<out>/harness/`) builds the host runtime library from `runtime/`
   (`add_subdirectory`, only the needed targets), the generated import bridge
   (`stubs/pg6_import_thunks.cpp`) and `boot_main.cpp` (`PG6_BOOT_LINKED_GUEST`), and links them
   with all objects into `<out>/bin/playgta6_boot[.exe]`.

Toolchains: LLVM `opt`/`llc` from `--llvm-bin`, `PLAYGTA6_LLVM_BIN`, `PATH` or the rustup
`llvm-tools` component (`rustup component add llvm-tools`). C++ compiler and linker are whatever
CMake picks for the host: on Windows the Visual Studio generator (MSVC `cl`/`link`, no vcvars
needed), elsewhere the default C++ compiler (`-relocation-model=pic` objects, PIE link).
Linker notes for multi-GB object sets: the MSVC link uses `/INCREMENTAL:NO`, `/OPT:NOREF,NOICF`
(reference elimination over a whole game's code costs minutes and saves nothing here) and
`/DEBUG:NONE` unless `--debug-info`. The harness image is linked at a fixed high base
(`/BASE:0x7E0000000000 /DYNAMICBASE:NO`) so it never sits in the guest address space
(the game wants 0x1'4000'0000, MSVC's default EXE base; the runtime's guest space starts at
4 GiB). Objects are passed as CMake external-object sources (MSBuild hands them to `link`
through its own response file). C++ sources compile with `/MP` (MSBuild is otherwise serial
within a project), and `--delete-ir` drops the IR of cache hits too.

Object cache: `--cache-dir`, else `PLAYGTA6_OBJ_CACHE`, else `<cache root>/objcache` (`PLAYGTA6_CACHE_ROOT`, default
`%LOCALAPPDATA%/playgta6/cache`; `$XDG_CACHE_HOME`/`~/.cache` elsewhere): outside every
checkout (game-derived objects never land in a repository), so agent worktrees reuse each
other's objects. Entries are `<sha256 key>.obj|.o`, written to a unique temporary and renamed
into place; a `<entry>.lock` file (kept fresh by a heartbeat, broken when stale) makes
concurrent builds in other processes wait for an entry being compiled instead of compiling it
twice. A hit refreshes the entry's access time. After a build, and with `--cache-trim` alone,
the least recently used entries are removed until the cache fits `--cache-max-gb` (default
40, `PLAYGTA6_OBJ_CACHE_MAX_GB`; 0 = never trim); entries used in the last 6 hours are kept
(another build may be linking them).

Pure Python 3 standard library. Usage:

    python tools/build_native_boot.py <recomp-out>/<module> [--out <dir>] [-O t|f|0..3] [--jobs N]
        [--cpu x86-64-v3] [--triple <t>] [--llvm-bin <dir>] [--cache-dir <dir>] [--sample N]
        [--cache-max-gb N] [--delete-ir] [--no-link] [--debug-info] [--keep-going] [--json]
    python tools/build_native_boot.py --cache-trim [--cache-dir <dir>] [--cache-max-gb N]

Outputs go to `<module-dir>/native/` by default (inside the gitignored build output). Prints
progress with per-shard timings and an ETA, a summary with object bytes and times, and the
command to run the harness. `--sample N` compiles only N evenly spread shards and extrapolates
time and size for the whole set (nothing is linked).
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import inspect
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

SCHEMA_VERSION = 1
# Bump whenever retarget_ir changes its output (part of the object cache key).
RETARGET_VERSION = 2
REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_DEFAULT_CPU = "x86-64-v3"
# "t" (tuned, the default): the lifter's IR is per-register allocas, so opt only needs the passes that
# turn them into SSA and clean up (sroa, early-cse, instcombine, simplifycfg: ~10x faster than `opt -O1`,
# same object size) and llc runs at -O1. "f" (fast): "t" plus llc -fast-isel -regalloc=basic (about
# half the llc time again, objects ~15% larger; for throwaway local builds). "0".."3": plain
# `opt -O<n>` + `llc -O<n>`.
DEFAULT_OPT_LEVEL = "t"
TUNED_OPT_PASSES = "-passes=sroa,early-cse,instcombine<no-verify-fixpoint>,simplifycfg"
FAST_CODEGEN_FLAGS = ("-fast-isel", "-regalloc=basic")
WINDOWS_HARNESS_BASE = "0x7E0000000000"
HARNESS_TARGET = "playgta6_boot_guest"
HARNESS_OUTPUT = "playgta6_boot"
MANIFEST_FILE = "build-manifest.json"
PROGRAM_MANIFEST_FILE = "program-manifest.json"
WASM64_TRIPLE = "wasm64-unknown-unknown"
CMAKE_FALLBACKS = (Path(r"C:\Program Files\CMake\bin\cmake.exe"),)


class NativeBootError(Exception):
    """User-facing configuration or build failure."""


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


# (argv, stdin bytes or None) -> result
CommandRunner = Callable[[Sequence[str], "bytes | None"], CommandResult]


def run_command(argv: Sequence[str], stdin: bytes | None = None) -> CommandResult:
    proc = subprocess.run(list(argv), input=stdin, capture_output=True, check=False)
    return CommandResult(
        proc.returncode,
        proc.stdout.decode("utf-8", "replace"),
        proc.stderr.decode("utf-8", "replace"),
    )


# ---------------------------------------------------------------------------
# Targets and IR
# ---------------------------------------------------------------------------


def host_triple() -> str:
    if sys.platform == "win32":
        return "x86_64-pc-windows-msvc"
    if sys.platform == "darwin":
        return "x86_64-apple-darwin"
    return "x86_64-unknown-linux-gnu"


WASM_SWIZZLE_CALL = "@llvm.wasm.swizzle("
NATIVE_SWIZZLE_CALL = "@__playgta6_swizzle("
_V16 = "<" + ", ".join(["i8 16"] * 16) + ">"
_VNEG = "<" + ", ".join(["i8 -128"] * 16) + ">"
NATIVE_SWIZZLE_IR = (
    "define internal <16 x i8> @__playgta6_swizzle(<16 x i8> %a, <16 x i8> %idx) #0 {\n"
    f"  %big = icmp uge <16 x i8> %idx, {_V16}\n"
    f"  %sel = select <16 x i1> %big, <16 x i8> {_VNEG}, <16 x i8> %idx\n"
    "  %r = call <16 x i8> @llvm.x86.ssse3.pshuf.b.128(<16 x i8> %a, <16 x i8> %sel)\n"
    "  ret <16 x i8> %r\n"
    "}\n"
    "declare <16 x i8> @llvm.x86.ssse3.pshuf.b.128(<16 x i8>, <16 x i8>)\n"
)


_RETARGET_LINE_RE = re.compile(
    r"^(?:target (?:datalayout|triple) = |attributes #0 = |@[^\r\n]*? = linkonce_odr )[^\r\n]*(?:\r?\n|$)",
    re.MULTILINE,
)
_RETARGET_SWIZZLE_LINE_RE = re.compile(
    r"^(?:(?:target (?:datalayout|triple) = |attributes #0 = |@[^\r\n]*? = linkonce_odr )[^\r\n]*|[^\r\n]*@llvm\.wasm\.swizzle\([^\r\n]*)(?:\r?\n|$)",
    re.MULTILINE,
)
_CACHE_KEY_RE = re.compile(r"^[0-9a-f]{64}$")
_HOSTNAME = socket.gethostname()


def _linkonce_global_with_comdat(body: str) -> str | None:
    """`@x = linkonce_odr ...` globals get their own COMDAT (COFF cannot merge them otherwise)."""
    if not body.startswith("@") or " = " not in body:
        return None
    name, definition = body[1:].split(" = ", 1)
    if not definition.startswith("linkonce_odr ") or "comdat" in definition:
        return None
    at = definition.rfind(", align ")
    definition = definition[:at] + ", comdat" + definition[at:] if at >= 0 else definition + ", comdat"
    return f"${name} = comdat any\n@{name} = {definition}\n"


def retarget_ir(text: str, triple: str, cpu: str) -> str:
    """Rewrites the target lines of a lifted module (mirrors `LiftTarget::retarget`, including
    the native replacement of the wasm-only `llvm.wasm.swizzle` intrinsic)."""
    swizzle = WASM_SWIZZLE_CALL in text
    triple_line = f'target triple = "{triple}"\n'
    attr_line = f'attributes #0 = {{ uwtable "target-cpu"="{cpu}" }}\n'
    pattern = _RETARGET_SWIZZLE_LINE_RE if swizzle else _RETARGET_LINE_RE

    def _replace(match: re.Match[str]) -> str:
        line = match.group(0)
        if line.startswith("target datalayout = "):
            return ""
        if swizzle and WASM_SWIZZLE_CALL in line:
            if line.startswith("declare "):
                return NATIVE_SWIZZLE_IR
            return line.replace(WASM_SWIZZLE_CALL, NATIVE_SWIZZLE_CALL)
        if line.startswith("@"):
            comdat = _linkonce_global_with_comdat(line.rstrip("\r\n"))
            return comdat if comdat is not None else line
        if line.startswith("target triple = "):
            return triple_line
        if line.startswith("attributes #0 = "):
            return attr_line
        return line

    return pattern.sub(_replace, text)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Unit:
    """One IR module to compile."""

    name: str  # e.g. shard-00012 / functions
    ll: Path
    manifest_hash: str | None  # FNV-1a 64 of the .ll from the build manifest
    instructions: int = 0


@dataclass
class ModuleInputs:
    module_dir: Path
    module: str
    target: str  # "wasm64" or "native:<triple>"
    units: list[Unit]
    stubs_dir: Path
    pgim: Path
    manifest: dict = field(default_factory=dict)


def load_module(module_dir: Path) -> ModuleInputs:
    module_dir = module_dir.resolve()
    manifest_path = module_dir / MANIFEST_FILE
    if not manifest_path.is_file():
        raise NativeBootError(
            f"{manifest_path.name} not found in {module_dir} (pass the module directory of a "
            "`playgta6-recomp build` output, e.g. <out>/main)"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        raise NativeBootError(f"cannot read {manifest_path.name}: {err}") from err
    if manifest.get("schema") != "playgta6-recomp-build":
        raise NativeBootError(f"{manifest_path.name} is not a playgta6-recomp build manifest")
    hashes = {f["path"]: f.get("fnv1a64") for f in manifest.get("files", []) if "path" in f}
    lift = manifest.get("lift", {})
    units: list[Unit] = []
    for shard in lift.get("shards", []):
        rel = shard["ll"]
        units.append(
            Unit(
                name=Path(rel).stem,
                ll=module_dir / rel,
                manifest_hash=hashes.get(rel),
                instructions=int(shard.get("instructions", 0)),
            )
        )
    registration = lift.get("registration", {})
    if registration.get("ll"):
        rel = registration["ll"]
        units.append(Unit(Path(rel).stem, module_dir / rel, hashes.get(rel)))
    if not units:
        raise NativeBootError("the manifest lists no lifted shards")
    target = manifest.get("options", {}).get("target", "wasm64")
    return ModuleInputs(
        module_dir=module_dir,
        module=str(manifest.get("module", "main")),
        target=target,
        units=units,
        stubs_dir=module_dir / "stubs",
        pgim=module_dir / "image" / "guest.pgim",
        manifest=manifest,
    )


# ---------------------------------------------------------------------------
# LLVM tools
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LlvmTools:
    opt: Path
    llc: Path
    version: str


def _exe(name: str) -> str:
    return name + (".exe" if sys.platform == "win32" else "")


def _try_llvm_dir(directory: Path, runner: CommandRunner) -> LlvmTools | None:
    opt = directory / _exe("opt")
    llc = directory / _exe("llc")
    if opt.is_file() and llc.is_file():
        res = runner([str(llc), "--version"], None)
        version = next(
            (l.strip() for l in res.stdout.splitlines() if "version" in l.lower()), "unknown"
        )
        return LlvmTools(opt, llc, version)
    return None


def find_llvm_tools(llvm_bin: Path | None, runner: CommandRunner = run_command) -> LlvmTools:
    """Locate LLVM `opt` and `llc` lazily, avoiding `rustc` subprocess probes unless needed."""
    if llvm_bin is not None:
        found = _try_llvm_dir(llvm_bin, runner)
        if found is not None:
            return found
    env_bin = os.environ.get("PLAYGTA6_LLVM_BIN")
    if env_bin:
        found = _try_llvm_dir(Path(env_bin), runner)
        if found is not None:
            return found
    on_path = shutil.which("llc")
    if on_path:
        found = _try_llvm_dir(Path(on_path).parent, runner)
        if found is not None:
            return found
    try:
        sysroot = subprocess.run(
            ["rustc", "--print", "sysroot"], capture_output=True, text=True, check=False
        ).stdout.strip()
        if sysroot:
            found = _try_llvm_dir(Path(sysroot) / "lib" / "rustlib" / host_triple() / "bin", runner)
            if found is not None:
                return found
    except OSError:
        pass
    raise NativeBootError(
        "no LLVM opt/llc found (pass --llvm-bin, set PLAYGTA6_LLVM_BIN, put llc on PATH or run "
        "`rustup component add llvm-tools`)"
    )


# ---------------------------------------------------------------------------
# Object cache (machine-wide, shared by all checkouts)
# ---------------------------------------------------------------------------

CACHE_ENV = "PLAYGTA6_OBJ_CACHE"
CACHE_MAX_ENV = "PLAYGTA6_OBJ_CACHE_MAX_GB"
DEFAULT_CACHE_MAX_GB = 40.0
OBJ_SUFFIXES = (".obj", ".o")
LOCK_SUFFIX = ".lock"
TMP_MARK = ".tmp"
LOCK_HEARTBEAT_S = 15.0  # a held lock's mtime is refreshed this often...
LOCK_STALE_S = 120.0  # ...so one older than this belongs to a dead process
LOCK_POLL_S = 0.5
TRIM_GRACE_S = 6 * 3600.0  # entries used this recently are never trimmed (a build may be linking them)
TMP_STALE_S = 24 * 3600.0  # temporaries of a killed compile are removed by a trim after this


def default_cache_dir(env: Mapping[str, str] | None = None, windows: bool | None = None) -> Path:
    """`PLAYGTA6_OBJ_CACHE`, else `<cache root>/objcache` (tools/cache_root.py: `PLAYGTA6_CACHE_ROOT`,
    default `%LOCALAPPDATA%/playgta6/cache`, `$XDG_CACHE_HOME`/`~/.cache` elsewhere)."""
    import cache_root  # noqa: PLC0415
    return cache_root.obj_cache(env, windows)


def default_cache_max_gb(env: Mapping[str, str] | None = None) -> float:
    env = os.environ if env is None else env
    raw = env.get(CACHE_MAX_ENV)
    if not raw:
        return DEFAULT_CACHE_MAX_GB
    try:
        return float(raw)
    except ValueError as err:
        raise NativeBootError(f"{CACHE_MAX_ENV}={raw!r} is not a number") from err


def cache_entry_path(cache_dir: Path, key: str, suffix: str) -> Path:
    """The cache file of `key` (a SHA-256 hex digest) with an object suffix."""
    if not _CACHE_KEY_RE.fullmatch(key):
        raise ValueError(f"not a cache key: {key!r}")
    if suffix not in OBJ_SUFFIXES:
        raise ValueError(f"not an object suffix: {suffix!r}")
    return cache_dir / f"{key}{suffix}"


def publish(tmp: Path, dest: Path) -> bool:
    """Moves a finished temporary into the cache under its final name (atomic rename). Returns
    False when another writer published the key first: its file (same content) is kept and
    `tmp` dropped, so a reader never sees a partial object or one replaced while it links."""
    try:
        if not dest.exists():
            os.replace(tmp, dest)
            return True
    except OSError:
        if not dest.is_file():
            tmp.unlink(missing_ok=True)
            raise
    tmp.unlink(missing_ok=True)
    return False


def _mark_used_and_size(path: Path) -> int | None:
    """Refresh access time (keeping mtime) and return `st_size` from the single `stat()`."""
    try:
        st = path.stat()
        os.utime(path, (time.time(), st.st_mtime))
        return st.st_size
    except OSError:
        return None


def mark_used(path: Path) -> None:
    """Refreshes the access time (the LRU clock); the mtime, which link steps watch, is kept."""
    _mark_used_and_size(path)


class _LockHeartbeat:
    """Refreshes the mtime of every lock this process holds, so other processes can tell the
    lock of a live compile from one left behind by a killed process."""

    def __init__(self) -> None:
        self._paths: set[Path] = set()
        self._guard = threading.Lock()
        self._thread: threading.Thread | None = None

    def add(self, path: Path) -> None:
        with self._guard:
            self._paths.add(path)
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="objcache-heartbeat", daemon=True)
                self._thread.start()

    def discard(self, path: Path) -> None:
        with self._guard:
            self._paths.discard(path)

    def _run(self) -> None:
        while True:
            time.sleep(LOCK_HEARTBEAT_S)
            with self._guard:
                paths = list(self._paths)
            for path in paths:
                try:
                    os.utime(path)
                except OSError:
                    pass


_HEARTBEAT = _LockHeartbeat()


def try_lock(lock: Path, stale_s: float | None = None) -> bool:
    """Creates `lock` exclusively. False when another process holds it; a stale lock (its
    heartbeat stopped) is removed so that the next attempt can take it."""
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            age = time.time() - lock.stat().st_mtime
        except OSError:
            return False  # released meanwhile: the caller looks again
        if age > (LOCK_STALE_S if stale_s is None else stale_s):
            try:
                lock.unlink()
            except OSError:
                pass
        return False
    except PermissionError:  # Windows: the previous lock file is still being deleted
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(f"{os.getpid()} {_HOSTNAME}\n")
    _HEARTBEAT.add(lock)
    return True


def release_lock(lock: Path) -> None:
    _HEARTBEAT.discard(lock)
    try:
        lock.unlink()
    except OSError:
        pass


@dataclass(frozen=True)
class TrimResult:
    entries: int
    bytes_before: int
    removed: int
    bytes_removed: int
    recent_kept: int  # entries kept over the cap because they were used within the grace period

    @property
    def bytes_after(self) -> int:
        return self.bytes_before - self.bytes_removed


def trim_cache(
    cache_dir: Path, max_bytes: int, grace_s: float = TRIM_GRACE_S, now: float | None = None
) -> TrimResult:
    """Removes the least recently used entries (by the newer of access time and mtime) until the
    cache holds at most `max_bytes`. Entries used within `grace_s` and files in use (Windows)
    are kept. Also removes temporaries and locks left behind by killed compiles."""
    now = time.time() if now is None else now
    if not cache_dir.is_dir():
        return TrimResult(0, 0, 0, 0, 0)
    entries: list[tuple[float, int, str]] = []
    before = 0
    with os.scandir(cache_dir) as it:
        for entry in it:
            try:
                if not entry.is_file(follow_symlinks=False):
                    continue
                st = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            name = entry.name
            if name.endswith(LOCK_SUFFIX) or TMP_MARK in name:
                if now - st.st_mtime > (LOCK_STALE_S if name.endswith(LOCK_SUFFIX) else TMP_STALE_S):
                    try:
                        os.unlink(entry.path)
                    except OSError:
                        pass
                continue
            if name.endswith(OBJ_SUFFIXES):
                size = st.st_size
                before += size
                entries.append((max(st.st_atime, st.st_mtime), size, entry.path))
    if before <= max_bytes:
        return TrimResult(len(entries), before, 0, 0, 0)
    entries.sort(key=lambda e: e[0])
    total = before
    removed = bytes_removed = recent = 0
    for i, (used, size, path_str) in enumerate(entries):
        if total <= max_bytes:
            break
        if now - used < grace_s:
            recent = len(entries) - i  # oldest first: all the rest is newer still
            break
        try:
            os.unlink(path_str)
        except OSError:
            continue  # in use (being linked) or already removed by another trim
        total -= size
        removed += 1
        bytes_removed += size
    return TrimResult(len(entries), before, removed, bytes_removed, recent)


# ---------------------------------------------------------------------------
# Compilation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompileConfig:
    triple: str
    cpu: str
    opt_level: str
    cache_dir: Path
    log_dir: Path
    tools: LlvmTools
    delete_ir: bool = False

    @property
    def obj_suffix(self) -> str:
        return ".obj" if "windows" in self.triple else ".o"

    @property
    def pic(self) -> bool:
        return "windows" not in self.triple

    def flags(self) -> list[str]:
        return [self.triple, self.cpu, f"O{self.opt_level}", "pic" if self.pic else "static"]


@dataclass
class UnitResult:
    unit: Unit
    obj: Path | None
    cached: bool
    seconds: float
    error: str | None = None
    _obj_size: int | None = field(default=None, repr=False, compare=False)

    @property
    def obj_bytes(self) -> int:
        if self._obj_size is not None:
            return self._obj_size
        return self.obj.stat().st_size if self.obj is not None and self.obj.is_file() else 0


def _retarget_fingerprint() -> str:
    """Hash of the retargeting code: the shared cache outlives branches, so a retarget_ir change
    without a RETARGET_VERSION bump must not reuse objects built by another checkout."""
    try:
        parts = [inspect.getsource(retarget_ir), inspect.getsource(_linkonce_global_with_comdat)]
    except (OSError, TypeError):
        parts = []
    parts += [NATIVE_SWIZZLE_IR, WASM_SWIZZLE_CALL, NATIVE_SWIZZLE_CALL]
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()[:16]


RETARGET_FINGERPRINT = _retarget_fingerprint()
_CACHE_KEY_HEADER = (
    f"playgta6-native-obj v{SCHEMA_VERSION} retarget {RETARGET_VERSION} {RETARGET_FINGERPRINT}\n"
).encode()


@functools.lru_cache(maxsize=64)
def _cache_key_prefix(triple: str, cpu: str, opt_level: str, tool_version: str) -> bytes:
    pic = "pic" if "windows" not in triple else "static"
    return _CACHE_KEY_HEADER + f"{triple}\n{cpu}\nO{opt_level}\n{pic}\n{tool_version}\n".encode()


def cache_key(unit: Unit, cfg: CompileConfig, content: bytes | None) -> str:
    h = hashlib.sha256(_cache_key_prefix(cfg.triple, cfg.cpu, cfg.opt_level, cfg.tools.version))
    if content is not None:
        h.update(hashlib.sha256(content).digest())
    elif unit.manifest_hash is not None:
        h.update(f"fnv1a64:{unit.manifest_hash}".encode())
    else:
        raise NativeBootError(f"{unit.ll} is missing and the manifest has no hash for it")
    return h.hexdigest()


def compile_unit(unit: Unit, cfg: CompileConfig, runner: CommandRunner = run_command) -> UnitResult:
    start = time.monotonic()
    # The manifest hash is the content identity when present (cheap, and survives --delete-ir).
    content = None if unit.manifest_hash is not None else _read(unit.ll)
    key = cache_key(unit, cfg, content)
    # Units with the same content share a cache key (identical shards in different modules): one
    # compiles, the others wait for it and take the cached object.
    with _key_lock(key):
        return _compile_keyed(unit, cfg, runner, key, start, content)


_KEY_LOCKS: dict[str, threading.Lock] = {}
_KEY_LOCKS_GUARD = threading.Lock()


def _key_lock(key: str) -> threading.Lock:
    with _KEY_LOCKS_GUARD:
        return _KEY_LOCKS.setdefault(key, threading.Lock())


def _compile_keyed(
    unit: Unit,
    cfg: CompileConfig,
    runner: CommandRunner,
    key: str,
    start: float,
    content: bytes | None = None,
) -> UnitResult:
    obj = cache_entry_path(cfg.cache_dir, key, cfg.obj_suffix)
    lock = obj.with_name(obj.name + LOCK_SUFFIX)
    # Another process (another checkout) may be compiling the same key: wait for its object.
    while not obj.is_file():
        if try_lock(lock):
            try:
                if not obj.is_file():  # not published between the check and the lock
                    return _compile_locked(unit, cfg, runner, key, obj, start, content)
            finally:
                release_lock(lock)
            break
        time.sleep(LOCK_POLL_S)
    obj_size = _mark_used_and_size(obj)
    # --delete-ir also on a hit: the object is cached, the IR (GiBs per program) is dead weight.
    if cfg.delete_ir and unit.manifest_hash is not None:
        unit.ll.unlink(missing_ok=True)
    return UnitResult(unit, obj, True, time.monotonic() - start, _obj_size=obj_size)


def _compile_locked(
    unit: Unit,
    cfg: CompileConfig,
    runner: CommandRunner,
    key: str,
    obj: Path,
    start: float,
    content: bytes | None = None,
) -> UnitResult:
    if content is None:
        if not unit.ll.is_file():
            return UnitResult(
                unit, None, False, 0.0,
                f"{unit.ll.name} is missing and its object is not cached (IR deleted by --delete-ir and the "
                "object trimmed from the cache?): regenerate the program (run_native_boot.py --rebuild)",
            )
        raw_ir = _read(unit.ll)
    else:
        raw_ir = content
    # Idempotent: wasm64 IR is retargeted, native IR gets the requested CPU.
    text = retarget_ir(raw_ir.decode("utf-8"), cfg.triple, cfg.cpu)
    del raw_ir, content
    # Unique temporaries: a writer in another process never shares them.
    token = secrets.token_hex(6)
    bc = cfg.cache_dir / f"{key}.{token}{TMP_MARK}.bc"
    tmp_obj = cfg.cache_dir / f"{key}.{token}{TMP_MARK}{cfg.obj_suffix}"
    opt_flag = TUNED_OPT_PASSES if cfg.opt_level in ("t", "f") else f"-O{cfg.opt_level}"
    opt = runner([str(cfg.tools.opt), opt_flag, "-", "-o", str(bc)], text.encode("utf-8"))
    del text
    if opt.returncode != 0:
        return _failed(unit, cfg, start, "opt", opt, bc, tmp_obj)
    llc_argv = [
        str(cfg.tools.llc),
        f"-mtriple={cfg.triple}",
        f"-mcpu={cfg.cpu}",
        "-O1" if cfg.opt_level in ("t", "f") else f"-O{cfg.opt_level}",
        "-filetype=obj",
    ]
    if cfg.opt_level == "f":
        llc_argv.extend(FAST_CODEGEN_FLAGS)
    if cfg.pic:
        llc_argv.append("-relocation-model=pic")
    llc = runner(llc_argv + [str(bc), "-o", str(tmp_obj)], None)
    if llc.returncode != 0:
        return _failed(unit, cfg, start, "llc", llc, bc, tmp_obj)
    bc.unlink(missing_ok=True)
    publish(tmp_obj, obj)
    obj_size = _mark_used_and_size(obj)
    if cfg.delete_ir and unit.manifest_hash is not None:
        unit.ll.unlink(missing_ok=True)
    return UnitResult(unit, obj, False, time.monotonic() - start, _obj_size=obj_size)


def _read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as err:
        raise NativeBootError(f"cannot read {path}: {err}") from err


def _failed(
    unit: Unit, cfg: CompileConfig, start: float, tool: str, res: CommandResult, *tmp: Path
) -> UnitResult:
    for path in tmp:
        path.unlink(missing_ok=True)
    cfg.log_dir.mkdir(parents=True, exist_ok=True)
    log = cfg.log_dir / f"{unit.name}.{tool}.log"
    log.write_text(res.stdout + res.stderr, encoding="utf-8")
    first = next((l for l in (res.stderr or res.stdout).splitlines() if l.strip()), "")
    return UnitResult(
        unit, None, False, time.monotonic() - start,
        f"{tool} failed (exit {res.returncode}): {first[:300]} [log: {log}]",
    )


def compile_all(
    units: Sequence[Unit],
    cfg: CompileConfig,
    jobs: int,
    runner: CommandRunner = run_command,
    keep_going: bool = False,
    progress: Callable[[str], None] | None = None,
) -> list[UnitResult]:
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    total = len(units)
    ordered: list[UnitResult | None] = [None] * total
    stop = threading.Event()
    start = time.monotonic()

    def work(unit: Unit) -> UnitResult:
        if stop.is_set():
            return UnitResult(unit, None, False, 0.0, "skipped after an earlier failure")
        res = compile_unit(unit, cfg, runner)
        if res.error is not None and not keep_going:
            stop.set()
        return res

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        future_to_idx = {pool.submit(work, u): idx for idx, u in enumerate(units)}
        for fut in as_completed(future_to_idx):
            res = fut.result()
            ordered[future_to_idx[fut]] = res
            done += 1
            if progress is not None:
                elapsed = time.monotonic() - start
                eta = elapsed / done * (total - done) if done else 0.0
                state = "cached" if res.cached else ("FAILED" if res.error else f"{res.seconds:.1f}s")
                progress(
                    f"[{done}/{total}] {res.unit.name} {state} "
                    f"(elapsed {elapsed:.0f}s, eta {eta:.0f}s)"
                )
    return [r for r in ordered if r is not None]


def sample_units(units: Sequence[Unit], count: int) -> list[Unit]:
    """`count` shards spread evenly over the set (the registration table is not sampled)."""
    shards = [u for u in units if Path(u.name).name.startswith("shard-")]
    if count >= len(shards):
        return list(shards)
    step = len(shards) / count
    return [shards[int(i * step)] for i in range(count)]


# ---------------------------------------------------------------------------
# Harness project
# ---------------------------------------------------------------------------


def _cmake_path(path: Path) -> str:
    return path.resolve().as_posix()


@dataclass
class BuildInputs:
    """What to compile and link: one module build, or a program build (several modules)."""

    root: Path  # module directory or program directory
    label: str
    target: str  # "wasm64" or "native:<triple>" (of the first module)
    units: list[Unit]
    sources: list[Path]  # C++ sources of the harness besides boot_main.cpp
    include_dirs: list[Path]
    defines: list[str]
    run_args: str  # how the harness finds its images


def module_inputs(inputs: ModuleInputs) -> BuildInputs:
    return BuildInputs(
        root=inputs.module_dir,
        label=f"module {inputs.module}",
        target=inputs.target,
        units=list(inputs.units),
        sources=[inputs.stubs_dir / "pg6_import_thunks.cpp"],
        include_dirs=[inputs.stubs_dir],
        defines=["PG6_BOOT_LINKED_GUEST", f"PG6_BOOT_MODULE={inputs.module}"],
        run_args=f"--pgim {inputs.pgim}",
    )


def load_program(program_dir: Path) -> BuildInputs:
    """A `playgta6-recomp build-program` output: every module's shards, the generated program
    descriptor (`pg6_program.cpp`), every module's import bridge and the program's export thunk
    table (`exports/pg6_export_thunks.cpp`)."""
    program_dir = program_dir.resolve()
    path = program_dir / PROGRAM_MANIFEST_FILE
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        raise NativeBootError(f"cannot read {path.name}: {err}") from err
    if manifest.get("schema") != "playgta6-recomp-program":
        raise NativeBootError(f"{path.name} is not a playgta6-recomp program manifest")
    modules = [load_module(program_dir / str(m["module"])) for m in manifest.get("modules", [])]
    if not modules:
        raise NativeBootError("the program manifest lists no modules")
    units = [
        dataclasses.replace(u, name=f"{m.module}/{u.name}") for m in modules for u in m.units
    ]
    targets = {m.target for m in modules}
    if len(targets) != 1:
        raise NativeBootError(f"modules were built for different targets: {sorted(targets)}")
    # The program-level export thunk table (R18): present in every program build; the descriptor
    # references it, so it must be linked when it exists.
    export_table = program_dir / "exports" / "pg6_export_thunks.cpp"
    return BuildInputs(
        root=program_dir,
        label=f"program ({len(modules)} modules)",
        target=modules[0].target,
        units=units,
        sources=[program_dir / "pg6_program.cpp"]
        + [m.stubs_dir / "pg6_import_thunks.cpp" for m in modules]
        + ([export_table] if export_table.is_file() else []),
        include_dirs=[program_dir],
        defines=["PG6_BOOT_PROGRAM"],
        run_args=f"--program-dir {program_dir}",
    )


def load_inputs(path: Path) -> BuildInputs:
    if (path / PROGRAM_MANIFEST_FILE).is_file():
        return load_program(path)
    return module_inputs(load_module(path))


def _cmake_paths(paths: Sequence[Path]) -> list[str]:
    """Resolve paths to POSIX strings, caching resolved parent directories for large object sets."""
    resolved_parents: dict[Path, str] = {}
    out: list[str] = []
    for p in paths:
        parent = p.parent
        name = p.name
        if name and name not in (".", "..") and not os.path.islink(p):
            parent_str = resolved_parents.get(parent)
            if parent_str is None:
                parent_str = parent.resolve().as_posix().rstrip("/")
                resolved_parents[parent] = parent_str
            out.append(f"{parent_str}/{name}")
        else:
            out.append(p.resolve().as_posix())
    return out


def harness_cmakelists(
    repo_root: Path,
    inputs: BuildInputs,
    objects: Sequence[Path],
    bin_dir: Path,
    debug_info: bool,
) -> str:
    objs = "\n".join(f'    "{p}"' for p in _cmake_paths(objects))
    sources = "\n".join(f'    "{p}"' for p in _cmake_paths(inputs.sources))
    includes = " ".join(f'"{p}"' for p in _cmake_paths(inputs.include_dirs))
    defines = " ".join(inputs.defines)
    msvc_debug = "/DEBUG" if debug_info else "/DEBUG:NONE"
    bin_dir_cmake = _cmake_path(bin_dir)
    runtime_dir_cmake = _cmake_path(repo_root / "runtime")
    return f"""# Generated by tools/build_native_boot.py. Do not edit.
cmake_minimum_required(VERSION 3.24)
project(playgta6_native_boot LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# MSBuild compiles the sources of one project serially unless cl gets /MP: without it the
# runtime (~70 translation units) is a ~3 minute single-core compile in a fresh build dir.
if(MSVC)
    add_compile_options(/MP)
endif()

add_subdirectory("{runtime_dir_cmake}" runtime EXCLUDE_FROM_ALL)

add_executable({HARNESS_TARGET}
    "{runtime_dir_cmake}/guest/boot_main.cpp"
    "{runtime_dir_cmake}/os/audio_out_wasapi.cpp"
{sources}
{objs}
)
set_source_files_properties(
{objs}
    PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
target_compile_definitions({HARNESS_TARGET} PRIVATE {defines})
target_include_directories({HARNESS_TARGET} PRIVATE {includes} "${{CMAKE_CURRENT_SOURCE_DIR}}")
target_link_libraries({HARNESS_TARGET} PRIVATE playgta6_core)
if(WIN32)
    target_link_libraries({HARNESS_TARGET} PRIVATE ole32)
endif()
# --window (live play through the Dawn-backed native executor): only with -DPLAYGTA6_NATIVE_EXECUTOR=ON.
if(TARGET playgta6_native_exec)
    target_link_libraries({HARNESS_TARGET} PRIVATE playgta6_native_exec)
    target_compile_definitions({HARNESS_TARGET} PRIVATE PLAYGTA6_NATIVE_EXECUTOR=1)
    # dxc_prebuilt_SOURCE_DIR is set in runtime/'s scope only: read the FetchContent property here.
    if(WIN32)
        FetchContent_GetProperties(dxc_prebuilt SOURCE_DIR _pg6_dxc_dir)
    endif()
    if(WIN32 AND _pg6_dxc_dir)
        add_custom_command(TARGET {HARNESS_TARGET} POST_BUILD
            COMMAND ${{CMAKE_COMMAND}} -E copy_if_different
                "${{_pg6_dxc_dir}}/bin/x64/dxcompiler.dll"
                "${{_pg6_dxc_dir}}/bin/x64/dxil.dll"
                "$<TARGET_FILE_DIR:{HARNESS_TARGET}>")
    endif()
endif()
set_target_properties({HARNESS_TARGET} PROPERTIES
    OUTPUT_NAME {HARNESS_OUTPUT}
    RUNTIME_OUTPUT_DIRECTORY "{bin_dir_cmake}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "{bin_dir_cmake}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "{bin_dir_cmake}")
if(MSVC)
    target_compile_options({HARNESS_TARGET} PRIVATE /bigobj)
    target_link_options({HARNESS_TARGET} PRIVATE
        /INCREMENTAL:NO /OPT:NOREF /OPT:NOICF {msvc_debug}
        /DYNAMICBASE:NO /BASE:{WINDOWS_HARNESS_BASE})
endif()
"""


def find_cmake() -> str:
    found = shutil.which("cmake")
    if found:
        return found
    for candidate in CMAKE_FALLBACKS:
        if candidate.is_file():
            return str(candidate)
    raise NativeBootError("cmake not found (put it on PATH)")


def _harness_steps(
    cmake: str, project: Path, build: Path, config: str, native_executor: bool, jobs: int, *targets: str
) -> list[list[str]]:
    return [
        [cmake, "-S", str(project), "-B", str(build), f"-DCMAKE_BUILD_TYPE={config}",
         f"-DPLAYGTA6_NATIVE_EXECUTOR={'ON' if native_executor else 'OFF'}"],
        [cmake, "--build", str(build), "--config", config, "--target", *targets,
         "--parallel", str(max(1, jobs))],
    ]


def prebuild_runtime(
    out_dir: Path,
    repo_root: Path,
    inputs: BuildInputs,
    debug_info: bool,
    jobs: int,
    runner: CommandRunner = run_command,
    native_executor: bool = False,
) -> float:
    """Configure the harness project and build the runtime libraries (everything but the harness
    link) without the shard objects, so it can overlap with the shard compile: the objects are
    only needed by the final link, and the runtime does not depend on them. The harness CMakeLists
    is rewritten with the objects afterwards; cmake regenerates, the up-to-date libraries stay.
    Returns the seconds taken; raises NativeBootError on failure (callers may ignore it, the
    final build repeats whatever is missing)."""
    t0 = time.monotonic()
    project = out_dir / "harness"
    build = out_dir / "harness-build"
    project.mkdir(parents=True, exist_ok=True)
    text = harness_cmakelists(repo_root, inputs, [], out_dir / "bin", debug_info)
    cml = project / "CMakeLists.txt"
    if not cml.is_file() or cml.read_text(encoding="utf-8") != text:
        cml.write_text(text, encoding="utf-8")
    config = "RelWithDebInfo" if debug_info else "Release"
    targets = ["playgta6_core"] + (["playgta6_native_exec"] if native_executor else [])
    for argv in _harness_steps(find_cmake(), project, build, config, native_executor, jobs, *targets):
        res = runner(argv, None)
        if res.returncode != 0:
            tail = "\n".join((res.stdout + res.stderr).splitlines()[-10:])
            raise NativeBootError(f"runtime prebuild failed:\n{tail}")
    return time.monotonic() - t0


BUILD_INFO_HEADER = "pg6_build_info.h"
BUILD_INFO_JSON = "build-info.json"


def _git(repo_root: Path, *args: str) -> str | None:
    try:
        res = subprocess.run(["git", "-C", str(repo_root), *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout.strip() if res.returncode == 0 else None


def recomp_hash(inputs: BuildInputs) -> str | None:
    """sha256 (first 16 hex) over the recompiler build manifests the harness links: identifies the lift."""
    h = hashlib.sha256()
    found = False
    program_manifest = inputs.root / PROGRAM_MANIFEST_FILE
    extra_files: list[Path] = [inputs.root / MANIFEST_FILE]

    if program_manifest.is_file():
        try:
            raw = program_manifest.read_bytes()
        except OSError:
            raw = None
        if raw is not None:
            h.update(raw)
            found = True
            try:
                for m in json.loads(raw.decode("utf-8")).get("modules", []):
                    extra_files.append(inputs.root / str(m["module"]) / MANIFEST_FILE)
            except (UnicodeDecodeError, ValueError, KeyError, TypeError):
                pass

    for f in extra_files:
        if f.is_file():
            with f.open("rb") as fh:
                while chunk := fh.read(1 << 20):
                    h.update(chunk)
            found = True
    return h.hexdigest()[:16] if found else None


def _git_head_and_dirty(repo_root: Path) -> tuple[str | None, bool | None]:
    """Read HEAD commit SHA and tracked-file dirty state in a single `git` invocation."""
    raw = _git(repo_root, "status", "--porcelain=v2", "--branch", "--untracked-files=no")
    if raw is not None:
        commit: str | None = None
        dirty = False
        for line in raw.splitlines():
            if line.startswith("# branch.oid "):
                oid = line[13:].strip()
                if oid and oid != "(initial)":
                    commit = oid
            elif line and not line.startswith("#"):
                dirty = True
        if commit is not None:
            return commit, dirty
        return None, None
    commit = _git(repo_root, "rev-parse", "HEAD")
    status = _git(repo_root, "status", "--porcelain", "--untracked-files=no") if commit else None
    return commit, (bool(status) if status is not None else None)


def build_info(repo_root: Path, inputs: BuildInputs, debug_info: bool, native_executor: bool) -> dict:
    """Metadata the harness embeds into boot-report.json's `build` block (tools/run_history.py groups by it)."""
    commit, dirty = _git_head_and_dirty(repo_root)
    return {
        "source_commit": commit,
        "dirty": dirty,
        "recomp_hash": recomp_hash(inputs),
        "profile": "RelWithDebInfo" if debug_info else "Release",
        "executor": bool(native_executor),
        "target": inputs.target,
    }


def write_build_info(project: Path, bin_dir: Path, info: dict) -> None:
    """The generated header (compiled into the harness) and a JSON copy beside the exe."""
    body = json.dumps(info, sort_keys=True)
    header = f'// Generated by tools/build_native_boot.py. Do not edit.\n#define PG6_BUILD_INFO_JSON R"pg6bi({body})pg6bi"\n'
    hp = project / BUILD_INFO_HEADER
    if not hp.is_file() or hp.read_text(encoding="utf-8") != header:
        hp.write_text(header, encoding="utf-8")
    bin_dir.mkdir(parents=True, exist_ok=True)
    (bin_dir / BUILD_INFO_JSON).write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_harness(
    out_dir: Path,
    repo_root: Path,
    inputs: BuildInputs,
    objects: Sequence[Path],
    debug_info: bool,
    jobs: int,
    runner: CommandRunner = run_command,
    progress: Callable[[str], None] | None = None,
    native_executor: bool = False,
) -> Path:
    project = out_dir / "harness"
    build = out_dir / "harness-build"
    bin_dir = out_dir / "bin"
    project.mkdir(parents=True, exist_ok=True)
    text = harness_cmakelists(repo_root, inputs, objects, bin_dir, debug_info)
    cml = project / "CMakeLists.txt"
    if not cml.is_file() or cml.read_text(encoding="utf-8") != text:
        cml.write_text(text, encoding="utf-8")
    write_build_info(project, bin_dir, build_info(repo_root, inputs, debug_info, native_executor))
    cmake = find_cmake()
    config = "RelWithDebInfo" if debug_info else "Release"
    steps = _harness_steps(cmake, project, build, config, native_executor, jobs, HARNESS_TARGET)
    for argv in steps:
        if progress is not None:
            progress("$ " + " ".join(argv[:4]) + " ...")
        res = runner(argv, None)
        if res.returncode != 0:
            log = out_dir / "harness-build.log"
            log.write_text(res.stdout + res.stderr, encoding="utf-8")
            tail = "\n".join((res.stdout + res.stderr).splitlines()[-25:])
            raise NativeBootError(f"harness build failed (see {log}):\n{tail}")
    exe = bin_dir / (_exe(HARNESS_OUTPUT))
    if not exe.is_file():
        raise NativeBootError(f"harness build reported success but {exe} is missing")
    return exe


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class _Prebuild:
    """Runs `fn` on a background thread; `join()` reports how it went (never raises)."""

    def __init__(self, fn: Callable[[], float]) -> None:
        self._fn = fn
        self._msg = "runtime prebuild: not finished"
        self._thread = threading.Thread(target=self._run, name="runtime-prebuild", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            self._msg = f"runtime prebuild (overlapped with the shard compile): {self._fn():.0f}s"
        except Exception as err:  # noqa: BLE001 - advisory; the harness build repeats it
            self._msg = f"runtime prebuild skipped ({err}); the harness build will do it"

    def join(self) -> str:
        self._thread.join()
        return self._msg


def _mib(n: int) -> str:
    return f"{n / (1 << 20):.1f} MiB"


def _trim(cache_dir: Path, max_gb: float, say: Callable[[str], None], verbose: bool = False) -> dict | None:
    """Trims the cache to `max_gb` (<= 0: never) and says what was removed."""
    if max_gb <= 0:
        if verbose:
            say(f"cache {cache_dir}: no size cap (--cache-max-gb {max_gb:g}), nothing trimmed")
        return None
    res = trim_cache(cache_dir, int(max_gb * (1 << 30)))
    if verbose or res.removed or res.recent_kept:
        kept = f"; {res.recent_kept} recently used entries kept over the cap" if res.recent_kept else ""
        say(f"cache {cache_dir}: {res.entries} entries, {_mib(res.bytes_before)}; removed {res.removed} "
            f"least recently used ({_mib(res.bytes_removed)}), {_mib(res.bytes_after)} left "
            f"(cap {max_gb:g} GB){kept}")
    return {**dataclasses.asdict(res), "bytes_after": res.bytes_after, "max_gb": max_gb}


def main(argv: Sequence[str] | None = None, runner: CommandRunner = run_command) -> int:
    parser = argparse.ArgumentParser(
        description="Compile a native-target recomp build and link the first-boot harness."
    )
    parser.add_argument(
        "module_dir", type=Path, nargs="?",
        help="<recomp-out>/<module> of `build`, or the <out> directory of `build-program`",
    )
    parser.add_argument("--out", type=Path, help="output directory (default <input-dir>/native)")
    parser.add_argument("-O", dest="opt_level", default=DEFAULT_OPT_LEVEL, choices=["t", "f", "0", "1", "2", "3"],
                        help="t = tuned pass list + llc -O1 (default), f = t with fast-isel/basic regalloc, "
                        "0-3 = opt/llc -O<n>")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--cpu", default=NATIVE_DEFAULT_CPU)
    parser.add_argument("--triple", default=None, help="default: the build's native triple or the host's")
    parser.add_argument("--llvm-bin", type=Path, default=None)
    parser.add_argument(
        "--cache-dir", type=Path, default=None,
        help=f"object cache shared by all checkouts (default ${CACHE_ENV}, else "
        "%%LOCALAPPDATA%%/playgta6/objcache on Windows, ~/.cache/playgta6/objcache elsewhere)",
    )
    parser.add_argument(
        "--cache-max-gb", type=float, default=None,
        help=f"trim the cache to this size after a build (default ${CACHE_MAX_ENV} or "
        f"{DEFAULT_CACHE_MAX_GB:g}; 0 = never)",
    )
    parser.add_argument("--cache-trim", action="store_true", help="only trim the cache to --cache-max-gb, then exit")
    parser.add_argument("--sample", type=int, default=0, help="compile N spread shards and extrapolate")
    parser.add_argument("--delete-ir", action="store_true", help="delete each .ll once compiled")
    parser.add_argument("--no-link", action="store_true")
    parser.add_argument("--native-executor", action="store_true",
                        help="build the harness with --window support (Dawn-backed native GPU executor)")
    parser.add_argument("--debug-info", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument("--json", action="store_true", help="print a JSON summary")
    args = parser.parse_args(argv)

    def say(msg: str) -> None:
        print(msg, file=sys.stderr, flush=True)

    try:
        cache_dir = (args.cache_dir or default_cache_dir()).resolve()
        import cache_root  # noqa: PLC0415
        cache_root.legacy_hint(os.environ, say, explicit=args.cache_dir is not None)
        max_gb = args.cache_max_gb if args.cache_max_gb is not None else default_cache_max_gb()
        if args.cache_trim:
            trimmed = _trim(cache_dir, max_gb, say, verbose=True)
            if args.json:
                print(json.dumps({"cache": {"dir": str(cache_dir), "trim": trimmed}}, indent=2))
            return 0
        if args.module_dir is None:
            parser.error("module_dir is required (unless --cache-trim)")
        if runner is run_command:  # not in the unit tests, which pass a fake runner
            import trim_caches  # noqa: PLC0415
            trim_caches.auto_trim_if_low(os.environ, cache_dir, say, extra_objs=[cache_dir])
        inputs = load_inputs(args.module_dir)
        triple = args.triple
        if triple is None:
            triple = inputs.target.split(":", 1)[1] if inputs.target.startswith("native:") else host_triple()
        if not triple.startswith("x86_64-"):
            raise NativeBootError(f"triple {triple} is not x86_64")
        out_dir = (args.out or inputs.root / "native").resolve()
        tools = find_llvm_tools(args.llvm_bin, runner)
        cfg = CompileConfig(
            triple=triple,
            cpu=args.cpu,
            opt_level=args.opt_level,
            cache_dir=cache_dir,
            log_dir=out_dir / "logs",
            tools=tools,
            delete_ir=args.delete_ir,
        )
        units = sample_units(inputs.units, args.sample) if args.sample > 0 else inputs.units
        say(
            f"{inputs.label} ({inputs.target}): {len(units)} unit(s) -> {triple} "
            f"cpu {args.cpu} -O{args.opt_level}, {args.jobs} job(s); {tools.version}; cache {cache_dir}"
        )
        t0 = time.monotonic()
        prebuild = None
        if args.sample == 0 and not args.no_link:
            # The runtime libraries do not depend on the shard objects: build them while the shards
            # compile (the tail of the shard compile leaves cores idle, a warm cache leaves all idle).
            prebuild = _Prebuild(
                lambda: prebuild_runtime(out_dir, REPO_ROOT, inputs, args.debug_info, args.jobs, runner,
                                         args.native_executor))
        results = compile_all(units, cfg, args.jobs, runner, args.keep_going, say)
        compile_s = time.monotonic() - t0
        if prebuild is not None:
            say(prebuild.join())
        trimmed = _trim(cache_dir, max_gb, say)
        failed = [r for r in results if r.error]
        built = [r for r in results if not r.error and not r.cached]
        obj_bytes = sum(r.obj_bytes for r in results)
        summary: dict = {
            "schema": "playgta6-native-boot-build",
            "schema_version": SCHEMA_VERSION,
            "inputs": inputs.label,
            "units": len(units),
            "compiled": len(built),
            "cached": sum(1 for r in results if r.cached),
            "failed": [{"unit": r.unit.name, "error": r.error} for r in failed],
            "compile_seconds": round(compile_s, 1),
            "cpu_seconds": round(sum(r.seconds for r in results), 1),
            "object_bytes": obj_bytes,
            "cache": {"dir": str(cache_dir), "trim": trimmed},
        }
        say(
            f"compiled {len(built)}, cached {summary['cached']}, failed {len(failed)} in "
            f"{compile_s:.0f}s wall ({summary['cpu_seconds']:.0f}s summed); objects {_mib(obj_bytes)}"
        )
        for r in failed[:20]:
            say(f"  {r.unit.name}: {r.error}")
        if args.sample > 0:
            all_instr = sum(u.instructions for u in inputs.units)
            sample_instr = sum(r.unit.instructions for r in results) or 1
            # Time only from shards compiled now (cached ones took no time).
            built_instr = sum(r.unit.instructions for r in built) or 1
            cpu = sum(r.seconds for r in built) * all_instr / built_instr if built else 0.0
            summary["extrapolated"] = {
                "object_bytes": int(obj_bytes * all_instr / sample_instr),
                "cpu_seconds": round(cpu, 1),
                "wall_seconds_at_jobs": round(cpu / max(1, args.jobs), 1),
            }
            say(
                f"sample covers {sample_instr} of {all_instr} instructions: full build ~"
                f"{_mib(summary['extrapolated']['object_bytes'])} of objects, ~"
                f"{summary['extrapolated']['wall_seconds_at_jobs']:.0f}s at {args.jobs} jobs"
            )
        elif failed:
            raise NativeBootError(f"{len(failed)} unit(s) failed to compile (logs in {cfg.log_dir})")
        elif not args.no_link:
            t1 = time.monotonic()
            objects = [r.obj for r in results if r.obj is not None]
            exe = build_harness(out_dir, REPO_ROOT, inputs, objects, args.debug_info, args.jobs, runner, say,
                                 native_executor=args.native_executor)
            summary["link_seconds"] = round(time.monotonic() - t1, 1)
            harness_bytes = exe.stat().st_size
            summary["harness"] = str(exe)
            summary["harness_bytes"] = harness_bytes
            say(f"linked {exe} ({_mib(harness_bytes)}) in {summary['link_seconds']:.0f}s")
            say(f"run: {exe} {inputs.run_args} --name <exe name> --game-dir <game dir> --report boot-report.json")
        if args.json:
            print(json.dumps(summary, indent=2))
        return 1 if failed and args.sample == 0 else 0
    except NativeBootError as err:
        say(f"error: {err}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
