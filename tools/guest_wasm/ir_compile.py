"""LLVM IR retargeting, header fingerprinting, compile cache keys, and unit compilation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from .constants import (
    COMPILE_WASM_FLAGS,
    CommandRunner,
    DEFAULT_REPO_ROOT,
    HEADER_SUFFIXES,
    PIC_FLAG,
    RUNTIME_WASM,
    SHARED_MEMORY_COMPILE_FLAGS,
    SHARED_MEMORY_TARGET_FEATURES,
    SKIP_DIR_NAMES,
    VERIFY_FLAGS,
    WASM64_EMSCRIPTEN_TRIPLE,
    WASM64_IR_RETARGET_VERSION,
    WASM64_SOURCE_TRIPLE,
    WASM_EXCEPTIONS_FLAG,
    _IR_TARGET_FEATURES_RE,
    _LOCAL_INCLUDE_RE,
    _TARGET_DATALAYOUT_LINE_RE,
    _TARGET_TRIPLE_WASM64_LINE_RE,
)
from .models import (
    SourceUnit,
    UnitBuildResult,
)
from .toolchain import (
    _stat_file_size,
    sanitize_argv,
    sanitize_text,
)


def _merge_ir_target_features(match: "re.Match[str]") -> str:
    present = [f for f in match.group(1).split(",") if f]
    for feature in SHARED_MEMORY_TARGET_FEATURES:
        if feature not in present:
            present.append(feature)
    return '"target-features"="' + ",".join(present) + '"'

def retarget_wasm64_ir(text: str) -> str:
    """Normalize lifted wasm64 LLVM IR for Emscripten 7 / LLVM 24 `emcc`.

    Drops any hardcoded `target datalayout = ...` line so `emcc` supplies the
    active LLVM backend's DataLayout, and rewrites
    `target triple = "wasm64-unknown-unknown"` to `"wasm64-unknown-emscripten"`.
    Every `"target-features"` attribute also gains the shared-memory pthread features
    (`+atomics,+bulk-memory,+mutable-globals`) so shards without atomic ops still link.
    """
    if '"target-features"=' in text:
        text = _IR_TARGET_FEATURES_RE.sub(_merge_ir_target_features, text)
    if "datalayout" in text:
        text = _TARGET_DATALAYOUT_LINE_RE.sub("", text)
    if WASM64_SOURCE_TRIPLE in text:
        text = _TARGET_TRIPLE_WASM64_LINE_RE.sub(
            rf'\g<1>"{WASM64_EMSCRIPTEN_TRIPLE}"\g<2>',
            text,
        )
    return text

# Lifted shards at -O1 (the dev and prebuilt pipeline, tools/run_browser_boot.py) compile in two steps: the
# -O1 IR pipeline to bitcode, then wasm code generation at -O2. The wasm backend colours virtual registers
# into shared locals only at -O2 and above; at -O1 a giant lifted function keeps one local per register
# (~10k locals, ~118 KB of V8 frame for one game function), so a few levels of guest recursion overflow a
# browser worker's ~1 MB stack (#2419). -O2 code generation is also faster on such functions and emits
# ~8-10% smaller objects.
SPLIT_CODEGEN_OPT_FLAG = "-O1"
SPLIT_CODEGEN_FLAGS: tuple[str, ...] = ("-O2", "-Xclang", "-disable-llvm-optzns")


def splits_codegen(kind: str, flags: Sequence[str]) -> bool:
    """Whether a unit of `kind` compiled with `flags` takes the two-step -O1 IR / -O2 codegen path."""
    return kind == "ll" and SPLIT_CODEGEN_OPT_FLAG in flags


def compile_argvs(
    compiler: Path | str,
    source: Path,
    output: Path,
    flags: Sequence[str],
    *,
    kind: str,
) -> tuple[tuple[str, ...], ...]:
    """The commands that compile `source` into `output`, run in order (see `splits_codegen`)."""
    if not splits_codegen(kind, flags):
        return (build_compile_argv(compiler, source, output, flags),)
    bitcode = output.with_name(output.name + ".o1.bc")
    codegen = [f for f in flags if f != SPLIT_CODEGEN_OPT_FLAG]
    codegen.extend(SPLIT_CODEGEN_FLAGS)
    return (
        build_compile_argv(compiler, source, bitcode, (*flags, "-emit-llvm")),
        build_compile_argv(compiler, bitcode, output, codegen),
    )


def _display_argv(argvs: Sequence[Sequence[str]]) -> tuple[str, ...]:
    joined: list[str] = []
    for argv in argvs:
        if joined:
            joined.append("&&")
        joined.extend(argv)
    return tuple(sanitize_argv(joined))


def compile_flags_for(
    *,
    opt: str,
    kind: str,
    include_dirs: Sequence[Path] = (),
    extra_flags: Sequence[str] = (),
    wasm_exceptions: bool = False,
    pic: bool = False,
) -> tuple[str, ...]:
    flags: list[str] = [*COMPILE_WASM_FLAGS, *SHARED_MEMORY_COMPILE_FLAGS, f"-{opt}"]
    if pic and PIC_FLAG not in flags:
        flags.append(PIC_FLAG)
    flags.extend(extra_flags)
    if kind == "ll":
        if "-msimd128" not in flags:
            flags.append("-msimd128")
        flags.extend(["-x", "ir"])
    elif kind == "cpp":
        flags.append("-std=c++20")
        if wasm_exceptions and WASM_EXCEPTIONS_FLAG not in flags:
            flags.append(WASM_EXCEPTIONS_FLAG)
    flags.append("-c")
    if kind != "ll":
        for include in include_dirs:
            flags.extend(["-I", str(include)])
    return tuple(flags)

def _should_skip_header_dir(dir_name: str) -> bool:
    """Return True for build, target, hidden, or VCS directories excluded from header hashing."""
    if not dir_name or dir_name.startswith("."):
        return True
    lowered = dir_name.lower()
    if lowered.startswith("build"):
        return True
    return dir_name in SKIP_DIR_NAMES or lowered in SKIP_DIR_NAMES

def _iter_header_files(root: Path) -> list[tuple[str, Path]]:
    """Collect `(posix_rel, path)` for all headers under `root`, sorted deterministically."""
    if not root.is_dir():
        return []
    entries: list[tuple[str, Path]] = []
    stack: list[tuple[Path, str]] = [(root, "")]
    while stack:
        cur_dir, rel_prefix = stack.pop()
        try:
            with os.scandir(cur_dir) as it:
                for entry in it:
                    name = entry.name
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if not _should_skip_header_dir(name):
                                sub_prefix = f"{rel_prefix}/{name}" if rel_prefix else name
                                stack.append((cur_dir / name, sub_prefix))
                            continue
                        dot = name.rfind(".")
                        if dot < 0 or name[dot:].lower() not in HEADER_SUFFIXES:
                            continue
                        if not entry.is_file():
                            continue
                    except OSError:
                        continue
                    rel = f"{rel_prefix}/{name}" if rel_prefix else name
                    entries.append((rel, cur_dir / name))
        except OSError:
            continue
    entries.sort(key=lambda item: item[0])
    return entries

def compute_runtime_headers_fingerprint(
    repo_root: Path | None = None,
    *,
    header_roots: Sequence[Path] | None = None,
) -> str:
    """Return a deterministic SHA-256 hex digest of `runtime/` headers (or explicit `header_roots`).

    Walks `repo_root / "runtime"` (or each directory in `header_roots`) in sorted POSIX
    relative path order, skipping `build*`, `target`, hidden directories, and `SKIP_DIR_NAMES`.
    Hashes every `*.h`, `*.hpp`, and `*.inl` file's relative path and raw bytes into one
    SHA-256 hex digest. Computed once per build and salted into C/C++ `.o` cache keys only
    (never `.ll` LLVM IR shards).
    """
    if header_roots is not None:
        roots = [Path(p) for p in header_roots]
    elif repo_root is not None:
        roots = [Path(repo_root) / "runtime"]
    else:
        roots = [DEFAULT_REPO_ROOT / "runtime"]

    digest = hashlib.sha256()
    digest.update(b"playgta6-runtime-headers-v1\0")
    multi_root = len(roots) > 1
    for root_index, root in enumerate(roots):
        if multi_root:
            digest.update(f"root:{root_index}\0".encode("ascii"))
        for rel, header_path in _iter_header_files(root):
            data = header_path.read_bytes()
            digest.update(rel.encode("utf-8"))
            digest.update(b"\0")
            digest.update(str(len(data)).encode("ascii"))
            digest.update(b"\0")
            digest.update(data)
            digest.update(b"\0")
    return digest.hexdigest()

def _dir_headers_fingerprint(directory: Path, *, tag: bytes) -> bytes:
    """Return a deterministic SHA-256 digest of direct-child headers in `directory`, or `b""`."""
    if not directory.is_dir():
        return b""
    headers = sorted(
        (
            entry
            for entry in directory.iterdir()
            if entry.is_file() and entry.suffix.lower() in HEADER_SUFFIXES
        ),
        key=lambda p: p.name,
    )
    if not headers:
        return b""
    digest = hashlib.sha256()
    digest.update(tag)
    for header in headers:
        data = header.read_bytes()
        digest.update(header.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(len(data)).encode("ascii"))
        digest.update(b"\0")
        digest.update(data)
        digest.update(b"\0")
    return digest.digest()

def sibling_headers_fingerprint(source_path: Path) -> bytes:
    """Return a deterministic SHA-256 digest of same-directory `.h`/`.hpp`/`.inl` headers, or `b""`."""
    return _dir_headers_fingerprint(source_path.parent, tag=b"playgta6-sibling-headers-v1\0")

def source_root_headers_fingerprint(source_root: Path) -> bytes:
    """Return a deterministic SHA-256 digest of top-level generated headers in `source_root`, or `b""`."""
    return _dir_headers_fingerprint(source_root, tag=b"playgta6-source-root-headers-v1\0")

def _included_source_root_headers_fingerprint(
    content: bytes,
    source_root: Path | None,
) -> bytes:
    """Hash any local `#include "..."` headers resolved under `source_root` (transitively)."""
    if source_root is None or not source_root.is_dir():
        return b""
    resolved_root = source_root.resolve()
    matched: dict[str, bytes] = {}
    queue: list[tuple[Path, bytes]] = [(resolved_root, content)]
    while queue:
        base_dir, text = queue.pop()
        for match in _LOCAL_INCLUDE_RE.finditer(text):
            raw_inc = match.group(1).decode("utf-8", errors="ignore").replace("\\", "/").strip()
            if not raw_inc or raw_inc.startswith("/"):
                continue
            for search_dir in (base_dir, resolved_root):
                candidate = (search_dir / raw_inc).resolve()
                try:
                    rel = candidate.relative_to(resolved_root).as_posix()
                except ValueError:
                    continue
                if rel in matched:
                    break
                if candidate.suffix.lower() in HEADER_SUFFIXES and candidate.is_file():
                    data = candidate.read_bytes()
                    matched[rel] = data
                    queue.append((candidate.parent, data))
                    break
    if not matched:
        return b""
    digest = hashlib.sha256()
    digest.update(b"playgta6-included-source-headers-v1\0")
    for rel in sorted(matched):
        data = matched[rel]
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(len(data)).encode("ascii"))
        digest.update(b"\0")
        digest.update(data)
        digest.update(b"\0")
    return digest.digest()

_ANY_INCLUDE_RE = re.compile(rb'^[ \t]*#[ \t]*include[ \t]*[<"]([^>"\r\n]+)[>"]', re.MULTILINE)

class IncludeClosure:
    """Per-unit fingerprint of the project headers a C/C++ unit really includes (transitively).

    Replaces the global `runtime/` header hash in `.o` cache keys: a header edit anywhere under
    `runtime/` no longer recompiles tiny generated units (`pg6_program.cpp`, import/export thunks)
    that never include it. Includes are resolved against the including file's directory, then
    `include_dirs` (conditional includes are over-approximated; unresolved ones are system headers).
    Header hashes and include lists are memoized for the lifetime of the object (one build).
    """

    def __init__(self, include_dirs: Sequence[Path]) -> None:
        self._dirs = [Path(d).resolve() for d in include_dirs]
        self._memo: dict[Path, tuple[bytes, tuple[str, ...]]] = {}
        self._resolve_memo: dict[tuple[Path, str], Path | None] = {}
        self._label_memo: dict[Path, str] = {}

    @staticmethod
    def _names(data: bytes) -> tuple[str, ...]:
        return tuple(
            m.group(1).decode("utf-8", errors="ignore").replace("\\", "/").strip()
            for m in _ANY_INCLUDE_RE.finditer(data)
        )

    def _header(self, path: Path) -> tuple[bytes, tuple[str, ...]]:
        cached = self._memo.get(path)
        if cached is None:
            data = path.read_bytes()
            cached = (hashlib.sha256(data).digest(), self._names(data))
            self._memo[path] = cached
        return cached

    def _resolve(self, base_dir: Path, name: str) -> Path | None:
        if not name or name.startswith("/"):
            return None
        cache_key = (base_dir, name)
        if cache_key in self._resolve_memo:
            return self._resolve_memo[cache_key]
        result: Path | None = None
        for directory in (base_dir, *self._dirs):
            candidate = directory / name
            try:
                if candidate.suffix.lower() in HEADER_SUFFIXES and candidate.is_file():
                    result = candidate.resolve()
                    break
            except OSError:
                continue
        self._resolve_memo[cache_key] = result
        return result

    def _label(self, path: Path) -> str:
        cached = self._label_memo.get(path)
        if cached is not None:
            return cached
        label = path.as_posix()
        for directory in self._dirs:
            try:
                label = path.relative_to(directory).as_posix()
                break
            except ValueError:
                continue
        self._label_memo[path] = label
        return label

    def fingerprint(self, source: Path, content: bytes) -> str:
        seen: dict[str, bytes] = {}
        queue: list[tuple[Path, tuple[str, ...]]] = [(source.resolve().parent, self._names(content))]
        while queue:
            base_dir, pending = queue.pop()
            for name in pending:
                resolved = self._resolve(base_dir, name)
                if resolved is None:
                    continue
                label = self._label(resolved)
                if label in seen:
                    continue
                digest, inner = self._header(resolved)
                seen[label] = digest
                queue.append((resolved.parent, inner))
        out = hashlib.sha256()
        out.update(b"playgta6-include-closure-v1\0")
        for label in sorted(seen):
            out.update(label.encode("utf-8"))
            out.update(b"\0")
            out.update(seen[label])
        return out.hexdigest()

def _extra_fingerprint_for_unit(
    unit: SourceUnit,
    *,
    content: bytes | None = None,
    source_root: Path | None = None,
    source_root_headers_fp: bytes = b"",
) -> bytes:
    if unit.kind not in {"c", "cpp"}:
        return b""
    sibling_fp = sibling_headers_fingerprint(unit.path)
    included_fp = (
        _included_source_root_headers_fingerprint(content, source_root)
        if content is not None and source_root is not None
        else b""
    )
    if not source_root_headers_fp and not included_fp:
        return sibling_fp
    digest = hashlib.sha256()
    digest.update(b"playgta6-unit-extra-headers-v1\0")
    for label, part in (
        (b"sibling", sibling_fp),
        (b"source-root", source_root_headers_fp),
        (b"included", included_fp),
    ):
        if part:
            digest.update(label)
            digest.update(b"\0")
            digest.update(str(len(part)).encode("ascii"))
            digest.update(b"\0")
            digest.update(part)
            digest.update(b"\0")
    return digest.digest()

def _cache_key_prefix(
    flags: Sequence[str],
    *,
    kind: str,
    retarget_version: int | str | None = None,
    extra_fingerprint: bytes = b"",
    runtime_headers_fingerprint: str = "",
) -> "hashlib._Hash":
    """Everything in the cache key except the unit content (see `cache_key_for`)."""
    digest = hashlib.sha256()
    digest.update(b"playgta6-guest-wasm-v1\0")
    digest.update(kind.encode("utf-8"))
    digest.update(b"\0")
    if kind == "ll":
        version = WASM64_IR_RETARGET_VERSION if retarget_version is None else retarget_version
        digest.update(b"retarget-v")
        digest.update(str(version).encode("utf-8"))
        digest.update(b"\0")
        if splits_codegen(kind, flags):
            digest.update(b"codegen-O2\0")
    after_include = False
    for flag in flags:
        # Include-dir paths are machine/worktree specific; header contents are hashed separately
        # (include closure), so the path itself must not make keys unstable across checkouts.
        text = "<include-dir>" if after_include else flag
        after_include = flag == "-I"
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")
    if kind in {"c", "cpp"} and runtime_headers_fingerprint:
        rt_fp_bytes = runtime_headers_fingerprint.encode("utf-8")
        digest.update(b"runtime-headers\0")
        digest.update(str(len(rt_fp_bytes)).encode("ascii"))
        digest.update(b"\0")
        digest.update(rt_fp_bytes)
        digest.update(b"\0")
    if extra_fingerprint:
        digest.update(b"extra\0")
        digest.update(str(len(extra_fingerprint)).encode("ascii"))
        digest.update(b"\0")
        digest.update(extra_fingerprint)
        digest.update(b"@0")
    return digest

def cache_key_for(
    content: bytes,
    flags: Sequence[str],
    *,
    kind: str,
    retarget_version: int | str | None = None,
    extra_fingerprint: bytes = b"",
    runtime_headers_fingerprint: str = "",
) -> str:
    digest = _cache_key_prefix(
        flags,
        kind=kind,
        retarget_version=retarget_version,
        extra_fingerprint=extra_fingerprint,
        runtime_headers_fingerprint=runtime_headers_fingerprint,
    )
    digest.update(content)
    return digest.hexdigest()

class KeyStampCache:
    """Remembers `cache_key_for` results for big `.ll` units by (path, size, mtime_ns, key prefix).

    Keys stay byte-identical to `cache_key_for`; the stamp only skips re-reading and re-hashing
    multi-hundred-MiB shards that did not change since the last build (make-style heuristic).
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._entries: dict[str, list[Any]] = {}
        self._dirty = False
        self._prefix_cache: dict[tuple[str, tuple[str, ...], str], tuple[Any, str]] = {}
        self._read_buf: bytearray | None = None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._entries = {k: v for k, v in raw.items() if isinstance(v, list) and len(v) == 3}
        except (OSError, ValueError):
            self._entries = {}

    def _get_prefix(
        self,
        flags: Sequence[str],
        *,
        kind: str,
        runtime_headers_fingerprint: str = "",
    ) -> tuple[Any, str]:
        flags_tuple = flags if isinstance(flags, tuple) else tuple(flags)
        rt_fp = runtime_headers_fingerprint if kind in {"c", "cpp"} else ""
        pkey = (kind, flags_tuple, rt_fp)
        cached = self._prefix_cache.get(pkey)
        if cached is None:
            prefix = _cache_key_prefix(
                flags_tuple, kind=kind, runtime_headers_fingerprint=rt_fp
            )
            cached = (prefix, prefix.hexdigest())
            self._prefix_cache[pkey] = cached
        return cached

    @staticmethod
    def hash_file_with_prefix(
        file_path: Path,
        prefix: Any,
        buf: bytearray | None = None,
    ) -> str:
        digest = prefix.copy()
        work_buf = buf if buf is not None else bytearray(8 * 1024 * 1024)
        mv = memoryview(work_buf)
        with file_path.open("rb") as fh:
            readinto = fh.readinto
            while True:
                n = readinto(mv)
                if not n:
                    break
                digest.update(mv[:n])
        return digest.hexdigest()

    def lookup_stamp(
        self,
        file_path: Path,
        flags: Sequence[str],
        *,
        kind: str,
        runtime_headers_fingerprint: str = "",
    ) -> tuple[str | None, str, int, int, Any]:
        """Return `(cached_key_or_none, stamp_id, size, mtime_ns, prefix_hash_obj)`."""
        prefix, prefix_hex = self._get_prefix(
            flags, kind=kind, runtime_headers_fingerprint=runtime_headers_fingerprint
        )
        st = file_path.stat()
        stamp_id = f"{file_path}|{prefix_hex}"
        entry = self._entries.get(stamp_id)
        if entry is not None and entry[0] == st.st_size and entry[1] == st.st_mtime_ns:
            return str(entry[2]), stamp_id, st.st_size, st.st_mtime_ns, prefix
        return None, stamp_id, st.st_size, st.st_mtime_ns, prefix

    def record_key(self, stamp_id: str, size: int, mtime_ns: int, key: str) -> None:
        self._entries[stamp_id] = [size, mtime_ns, key]
        self._dirty = True

    def key_for_file(
        self,
        file_path: Path,
        flags: Sequence[str],
        *,
        kind: str,
        runtime_headers_fingerprint: str = "",
    ) -> str:
        cached_key, stamp_id, size, mtime_ns, prefix = self.lookup_stamp(
            file_path,
            flags,
            kind=kind,
            runtime_headers_fingerprint=runtime_headers_fingerprint,
        )
        if cached_key is not None:
            return cached_key
        if self._read_buf is None:
            self._read_buf = bytearray(8 * 1024 * 1024)
        key = self.hash_file_with_prefix(file_path, prefix, self._read_buf)
        self.record_key(stamp_id, size, mtime_ns, key)
        return key

    def save(self) -> None:
        if not self._dirty:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._entries), encoding="utf-8")
            os.replace(tmp, self._path)
        except OSError:
            pass

def cache_object_path(cache_dir: Path, key: str, unit_id: str) -> Path:
    stem = Path(unit_id.replace("/", "__")).stem
    return cache_dir / key[:2] / f"{stem}-{key[:16]}.o"

def cache_retargeted_ir_path(cache_dir: Path, key: str, unit_id: str | None = None) -> Path:
    if unit_id:
        stem = Path(unit_id.replace("/", "__")).stem
        return cache_dir / key[:2] / f"{stem}-{key[:16]}.retargeted.ll"
    return cache_dir / f"{key}.retargeted.ll"

def build_compile_argv(
    compiler: Path | str,
    source: Path,
    output: Path,
    flags: Sequence[str],
) -> tuple[str, ...]:
    return (str(compiler), *flags, str(source), "-o", str(output))

def compile_unit(
    unit: SourceUnit,
    *,
    compiler: Path,
    flags: Sequence[str],
    cache_dir: Path,
    dry_run: bool,
    run_command: CommandRunner,
    runtime_headers_fingerprint: str = "",
    source_root: Path | None = None,
    source_root_headers_fp: bytes = b"",
    include_closure: "IncludeClosure | None" = None,
    precomputed_key: str | None = None,
    precomputed_content: bytes | None = None,
) -> UnitBuildResult:
    started = time.monotonic()
    content: bytes | None = precomputed_content
    if precomputed_key is not None:
        key = precomputed_key
    else:
        if content is None:
            content = unit.path.read_bytes()
        if include_closure is not None and unit.kind in {"c", "cpp"}:
            runtime_headers_fingerprint = include_closure.fingerprint(unit.path, content)
        extra_fp = _extra_fingerprint_for_unit(
            unit,
            content=content,
            source_root=source_root,
            source_root_headers_fp=source_root_headers_fp,
        )
        key = cache_key_for(
            content,
            flags,
            kind=unit.kind,
            extra_fingerprint=extra_fp,
            runtime_headers_fingerprint=runtime_headers_fingerprint,
        )
    object_path = cache_object_path(cache_dir, key, unit.unit_id)
    argvs = compile_argvs(compiler, unit.path, object_path, flags, kind=unit.kind)
    display_argv = _display_argv(argvs)

    hit_size = _stat_file_size(object_path)
    if hit_size is not None:
        return UnitBuildResult(
            unit=unit,
            cache_key=key,
            cache_hit=True,
            object_path=object_path,
            argv=display_argv,
            status="hit",
            seconds=time.monotonic() - started,
            object_bytes=hit_size,
        )

    if dry_run:
        return UnitBuildResult(
            unit=unit,
            cache_key=key,
            cache_hit=False,
            object_path=object_path,
            argv=display_argv,
            status="planned",
            seconds=time.monotonic() - started,
        )

    object_path.parent.mkdir(parents=True, exist_ok=True)
    retarget_path: Path | None = None
    if unit.kind == "ll":
        if content is None:
            content = unit.path.read_bytes()
        ir_text = content.decode("utf-8", errors="surrogateescape")
        retargeted_text = retarget_wasm64_ir(ir_text)
        if retargeted_text != ir_text:
            retarget_path = cache_retargeted_ir_path(cache_dir, key, unit.unit_id)
            retarget_path.parent.mkdir(parents=True, exist_ok=True)
            retarget_path.write_bytes(retargeted_text.encode("utf-8", errors="surrogateescape"))
            argvs = compile_argvs(compiler, retarget_path, object_path, flags, kind=unit.kind)
            display_argv = _display_argv(argvs)
    try:
        for argv in argvs:
            result = run_command(argv)
            if result.returncode != 0:
                break
    finally:
        # Intermediate outputs (the -O1 bitcode of a split compile) and the retargeted IR.
        temporaries = [Path(argv[-1]) for argv in argvs[:-1]]
        if retarget_path is not None:
            temporaries.append(retarget_path)
        for path in temporaries:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
    elapsed = time.monotonic() - started
    if result.returncode != 0:
        err = sanitize_text((result.stderr or result.stdout or "compile failed").strip())
        return UnitBuildResult(
            unit=unit,
            cache_key=key,
            cache_hit=False,
            object_path=None,
            argv=display_argv,
            status="error",
            returncode=result.returncode,
            error=f"{unit.unit_id}: {err}",
            seconds=elapsed,
        )
    out_size = _stat_file_size(object_path)
    if out_size is None:
        return UnitBuildResult(
            unit=unit,
            cache_key=key,
            cache_hit=False,
            object_path=None,
            argv=display_argv,
            status="error",
            returncode=1,
            error=f"{unit.unit_id}: compiler exited 0 but did not write object file",
            seconds=elapsed,
        )
    return UnitBuildResult(
        unit=unit,
        cache_key=key,
        cache_hit=False,
        object_path=object_path,
        argv=display_argv,
        status="compiled",
        seconds=elapsed,
        object_bytes=out_size,
    )

def run_verify(
    wasm_path: Path,
    *,
    run_command: CommandRunner | None = None,
    python_executable: str | None = None,
    tools_dir: Path | None = None,
) -> dict[str, Any]:
    """Run tools/check_wasm_exports.py with the required Wasm64/ABI flags."""
    checker = (tools_dir or DEFAULT_REPO_ROOT / "tools") / "check_wasm_exports.py"
    argv = [
        python_executable or sys.executable,
        str(checker),
        str(wasm_path),
        *VERIFY_FLAGS,
        "--json",
    ]
    if run_command is not None:
        result = run_command(argv)
        payload: dict[str, Any]
        try:
            payload = json.loads(result.stdout) if result.stdout.strip() else {}
        except json.JSONDecodeError:
            payload = {}
        ok = result.returncode == 0 and bool(payload.get("ok", False))
        errors = payload.get("errors") if isinstance(payload.get("errors"), list) else []
        if result.returncode != 0 and not errors:
            errors = [sanitize_text((result.stderr or "verify failed").strip())]
        return {
            "ok": ok,
            "returncode": result.returncode,
            "argv": sanitize_argv(argv),
            "errors": [sanitize_text(str(e)) for e in errors],
        }

    tools_parent = str((tools_dir or DEFAULT_REPO_ROOT / "tools"))
    if tools_parent not in sys.path:
        sys.path.insert(0, tools_parent)
    import check_wasm_exports  # noqa: WPS433 — local tools/ import

    report = check_wasm_exports.validate_wasm_file(
        wasm_path,
        require_memory64=True,
        require_shared_memory=True,
        require_host_imports=True,
    )
    data = report.to_dict()
    data["path"] = RUNTIME_WASM
    data["argv"] = sanitize_argv(argv)
    return {
        "ok": report.ok,
        "returncode": 0 if report.ok else 1,
        "argv": sanitize_argv(argv),
        "errors": [sanitize_text(e) for e in report.errors],
        "is_memory64": report.is_memory64,
        "is_shared_memory": report.is_shared_memory,
        "all_host_imports_ok": report.all_host_imports_ok,
    }
