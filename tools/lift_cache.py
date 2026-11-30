"""Content-keyed cache of `playgta6-recomp build-program` output (shard IR plus metadata).

Shared by `tools/run_native_boot.py` (`--target native`) and `tools/run_browser_boot.py`
(`--target wasm64 --memory-model window-runs --indirect-dispatch shard`). An entry is keyed by
content hashes of the recompiler sources, the exe, the offered DLLs, the shim headers and the
lift options, so the native and the browser lift of the same inputs are separate entries in the
same cache directory (`<object cache>-lift`, or `PLAYGTA6_LIFT_CACHE`; `off` disables). Entries
are hard-linked in and out (copied across volumes); the `keep` most recent are kept. Only hashes
are kept outside the cache entries: never any game bytes.

When the whole-program entry misses (any recompiler source changed), `build-program` still reuses
every shard whose functions and lifter version are unchanged from the shard lift cache
(`build-program --lift-cache`, recomp `pipeline::shard_lift`): `<lift cache>-shards`, or
`PLAYGTA6_SHARD_LIFT_CACHE` (`off` disables), trimmed to `PLAYGTA6_SHARD_LIFT_CACHE_GB` (default
24) least recently used first. See docs/BUILD_CACHING.md.
"""

from __future__ import annotations

import errno
import hashlib
import os
import re
import shutil
import time
from pathlib import Path
from typing import Iterable, Mapping, Sequence

LIFT_CACHE_ENV = "PLAYGTA6_LIFT_CACHE"  # directory, or "off"
LIFT_CACHE_KEEP_ENV = "PLAYGTA6_LIFT_CACHE_KEEP"
LIFT_CACHE_KEEP = 2  # entries are GiBs of IR each
LIFT_CACHE_VERSION = 1
LIFT_STAMP = ".lift-key"
SHARD_CACHE_ENV = "PLAYGTA6_SHARD_LIFT_CACHE"  # directory, or "off"
SHARD_CACHE_GB_ENV = "PLAYGTA6_SHARD_LIFT_CACHE_GB"
SHARD_CACHE_GB = 24.0  # about three full sets of shard IR of the game executable
SHARD_TRIM_GRACE_S = 3600.0  # never trim entries used within the last hour (a build in flight)
PROGRAM_KEEP = frozenset({"native", LIFT_STAMP})  # the harness build below the program dir is not lift output
_DIGEST_CHUNK = 1 << 20
_WORKSPACE_MEMBERS_RE = re.compile(r"members\s*=\s*\[(.*?)\]", re.S)
_QUOTED_STR_RE = re.compile(r'"([^"]+)"')


def workspace_dirs(repo: Path) -> list[Path]:
    """Crate directories of the cargo workspace (the root Cargo.toml `members`), else `recomp`."""
    manifest = repo / "Cargo.toml"
    members: list[str] = []
    if manifest.is_file():
        text = manifest.read_text(encoding="utf-8", errors="replace")
        block = _WORKSPACE_MEMBERS_RE.search(text)
        if block:
            members = _QUOTED_STR_RE.findall(block.group(1))
    return [repo / m for m in members if "*" not in m] or [repo / "recomp"]


def shim_inputs(repo: Path) -> list[Path]:
    """The runtime files `build-program` scans to bind imports (recomp `checkout_shim_headers`):
    `runtime/os/*.h` and `*.cpp` (export tables, `pg6_gthunk_*` registrations),
    `runtime/gpu/d3d12_xs.h`, `runtime/gpu/d3d12_xs_exports.*`, `runtime/guest/guest_callbacks.h`."""
    runtime = repo / "runtime"
    headers: list[Path] = []
    cpps: list[Path] = []
    os_dir = runtime / "os"
    try:
        with os.scandir(os_dir) as it:
            for e in it:
                name = e.name
                if name.endswith(".h"):
                    headers.append(Path(e.path))
                elif name.endswith(".cpp"):
                    cpps.append(Path(e.path))
    except OSError:
        pass
    headers.sort()
    cpps.sort()
    files = headers + cpps
    files.append(runtime / "gpu" / "d3d12_xs.h")
    files.append(runtime / "guest" / "guest_callbacks.h")
    gpu_exports: list[Path] = []
    try:
        with os.scandir(runtime / "gpu") as it:
            for e in it:
                if e.name.startswith("d3d12_xs_exports."):
                    gpu_exports.append(Path(e.path))
    except OSError:
        pass
    gpu_exports.sort()
    files.extend(gpu_exports)
    return files


def file_digest(path: Path) -> str:
    with path.open("rb") as fh:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(fh, "sha256").hexdigest()
        h = hashlib.sha256()
        buf = bytearray(_DIGEST_CHUNK)
        mv = memoryview(buf)
        while True:
            n = fh.readinto(buf)
            if not n:
                break
            h.update(mv[:n])
        return h.hexdigest()


def lift_key(recomp_sources: Mapping[str, str], exe_hash: str, dll_hashes: Mapping[str, str],
             shim_hashes: Mapping[str, str], options: Sequence[str]) -> str:
    """Cache key of a `build-program` output: content hashes of the recompiler sources, the exe,
    the offered DLLs and the shim headers (name -> sha256), plus the lift options (so a native and
    a wasm64 lift of the same inputs never share an entry)."""
    h = hashlib.sha256(f"playgta6-lift v{LIFT_CACHE_VERSION}\n".encode())
    for tag, table in (("src", recomp_sources), ("dll", dll_hashes), ("shim", shim_hashes)):
        for name in sorted(table):
            h.update(f"{tag} {name} {table[name]}\n".encode())
    h.update(f"exe {exe_hash}\n".encode())
    h.update(("opt " + "\0".join(options) + "\n").encode())
    return h.hexdigest()[:32]


def _walk_files_sorted(root: Path) -> list[Path]:
    """Recursively collect regular files under root in deterministic sorted order via os.scandir."""
    out: list[Path] = []
    stack = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                entries = list(it)
        except OSError:
            continue
        dirs: list[Path] = []
        files: list[Path] = []
        for e in entries:
            try:
                if e.is_dir(follow_symlinks=False):
                    dirs.append(Path(e.path))
                elif e.is_file(follow_symlinks=True):
                    files.append(Path(e.path))
            except OSError:
                continue
        files.sort()
        out.extend(files)
        dirs.sort(reverse=True)
        stack.extend(dirs)
    return out


def recomp_source_files(repo: Path) -> list[Path]:
    """The files the recompiler binary is built from: every workspace crate's `src/`, manifest and
    build script, and the root Cargo.toml / Cargo.lock."""
    files: list[Path] = []
    for p in (repo / "Cargo.toml", repo / "Cargo.lock"):
        if p.is_file():
            files.append(p)
    for crate in workspace_dirs(repo):
        for p in (crate / "Cargo.toml", crate / "build.rs"):
            if p.is_file():
                files.append(p)
        files.extend(_walk_files_sorted(crate / "src"))
    return files


def lift_inputs_key(repo: Path, exe: Path, game_dir: Path | None, options: Sequence[str]) -> str:
    def rel(f: Path) -> str:
        return f.relative_to(repo).as_posix()

    sources = {rel(f): file_digest(f) for f in recomp_source_files(repo)}
    shims = {rel(f): file_digest(f) for f in shim_inputs(repo) + [repo / "runtime" / "abi" / "playgta6_abi.h"]
             if f.is_file()}
    dlls: dict[str, str] = {}
    if game_dir is not None:
        try:
            with os.scandir(game_dir) as it:
                dll_entries = sorted(
                    (e for e in it if e.name.lower().endswith(".dll") and e.is_file()),
                    key=lambda e: e.name,
                )
            for e in dll_entries:
                dlls[e.name.lower()] = file_digest(Path(e.path))
        except OSError:
            pass
    return lift_key(sources, file_digest(exe), dlls, shims, options)


def lift_cache_dir(cache_dir: Path | None, env: Mapping[str, str]) -> Path | None:
    """`PLAYGTA6_LIFT_CACHE` ("off" disables), else `<object cache>-lift` beside the object cache."""
    value = env.get(LIFT_CACHE_ENV)
    if value:
        return None if value.lower() in ("0", "off", "no") else Path(value).expanduser().resolve()
    import build_native_boot  # noqa: PLC0415 (only for the default object cache location)
    obj = (cache_dir if cache_dir is not None else build_native_boot.default_cache_dir(env)).resolve()
    return obj.with_name(obj.name + "-lift")


def lift_cache_keep(env: Mapping[str, str]) -> int:
    return int(env.get(LIFT_CACHE_KEEP_ENV) or LIFT_CACHE_KEEP)


def _link_file(src: "str | os.PathLike[str]", dst: "str | os.PathLike[str]") -> None:
    try:
        os.link(src, dst)
    except OSError:  # another volume
        shutil.copy2(src, dst)


def _link_tree(src: Path, dst: Path) -> None:
    """Hard-links (copies across volumes) every file below `src` to `dst`."""
    cross_device = False
    stack = [(str(src), str(dst))]
    while stack:
        cur_src, cur_dst = stack.pop()
        os.makedirs(cur_dst, exist_ok=True)
        with os.scandir(cur_src) as it:
            for e in it:
                target = os.path.join(cur_dst, e.name)
                if e.is_dir(follow_symlinks=False):
                    stack.append((e.path, target))
                elif cross_device:
                    shutil.copy2(e.path, target)
                else:
                    try:
                        os.link(e.path, target)
                    except OSError as exc:
                        if exc.errno == errno.EXDEV or getattr(exc, "winerror", None) == 17:
                            cross_device = True
                        shutil.copy2(e.path, target)


def _write_stamp(program: Path, key: str) -> None:
    """Atomically write LIFT_STAMP inside program so interrupted runs never leave partial stamps."""
    stamp = program / LIFT_STAMP
    tmp = program / f"{LIFT_STAMP}.tmp-{os.getpid()}"
    try:
        tmp.write_text(key + "\n", encoding="utf-8")
        os.replace(tmp, stamp)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def clear_program(program: Path, keep: Iterable[str] = PROGRAM_KEEP) -> None:
    """Removes the lift output from `program` (keeps the names in `keep`). Its files may be hard
    links into the lift cache, so they are unlinked before a lift, never rewritten in place."""
    import prebuilt_guard  # noqa: PLC0415
    prebuilt_guard.refuse_inside_prebuilt(program, "clear the program in")
    keep_set = set(keep) - {LIFT_STAMP}
    try:
        with os.scandir(program) as it:
            for e in it:
                if e.name in keep_set:
                    continue
                if e.is_dir(follow_symlinks=False):
                    shutil.rmtree(e.path)
                else:
                    os.unlink(e.path)
    except FileNotFoundError:
        return
    except NotADirectoryError:
        return


def lift_cache_restore(cache: Path, key: str, program: Path, keep: Iterable[str] = PROGRAM_KEEP) -> None:
    clear_program(program, keep)
    entry = cache / key
    _link_tree(entry, program)
    os.utime(entry)
    _write_stamp(program, key)


def lift_cache_store(cache: Path, key: str, program: Path, keep: int = LIFT_CACHE_KEEP,
                     skip: Iterable[str] = PROGRAM_KEEP) -> None:
    """Links the fresh lift output (minus `skip`) into `cache/key` and keeps the `keep` most recent entries."""
    skip_set = set(skip) | {LIFT_STAMP}
    entry = cache / key
    if not entry.is_dir():
        tmp = cache / f"{key}.tmp-{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        with os.scandir(program) as it:
            for item in it:
                if item.name in skip_set:
                    continue
                if item.is_dir(follow_symlinks=False):
                    _link_tree(Path(item.path), tmp / item.name)
                else:
                    _link_file(item.path, os.path.join(tmp, item.name))
        try:
            tmp.rename(entry)
        except OSError:  # another checkout stored the same key meanwhile
            shutil.rmtree(tmp, ignore_errors=True)
    _write_stamp(program, key)
    entries: list[tuple[float, str, str]] = []
    try:
        with os.scandir(cache) as it:
            for e in it:
                if ".tmp-" in e.name:
                    continue
                try:
                    if e.is_dir(follow_symlinks=False):
                        entries.append((e.stat(follow_symlinks=False).st_mtime, e.name, e.path))
                except OSError:
                    continue
    except OSError:
        return
    entries.sort(key=lambda item: item[0], reverse=True)
    for _, old_name, old_path in entries[max(keep, 1):]:
        if old_name != key:
            shutil.rmtree(old_path, ignore_errors=True)


def read_stamp(program: Path) -> str | None:
    try:
        return (program / LIFT_STAMP).read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


# ---------------------------------------------------------------------------------------------
# Shard lift cache (build-program --lift-cache)
# ---------------------------------------------------------------------------------------------


def shard_cache_dir(lift_cache: Path | None, env: Mapping[str, str]) -> Path | None:
    """`PLAYGTA6_SHARD_LIFT_CACHE` ("off" disables), else `<lift cache>-shards` (none when the
    lift cache itself is off)."""
    value = env.get(SHARD_CACHE_ENV)
    if value:
        return None if value.lower() in ("0", "off", "no") else Path(value).expanduser().resolve()
    return None if lift_cache is None else lift_cache.with_name(lift_cache.name + "-shards")


def shard_cache_max_bytes(env: Mapping[str, str]) -> int:
    return int(float(env.get(SHARD_CACHE_GB_ENV) or SHARD_CACHE_GB) * (1 << 30))


def shard_cache_args(cache: Path | None) -> list[str]:
    """The `build-program` arguments that use `cache` (not part of any cache key: the shard
    cache never changes the output)."""
    return [] if cache is None else ["--lift-cache", str(cache)]


def trim_shard_cache(cache: Path, max_bytes: int, grace_s: float = SHARD_TRIM_GRACE_S,
                     now: float | None = None) -> tuple[int, int]:
    """Removes the least recently used entries (`<key>.ll` + `<key>.meta`, by the newest mtime of
    the pair; a hit touches both) until the cache holds at most `max_bytes`; entries used within
    `grace_s` are kept. Stale temporaries (older than `grace_s`) always go. Returns (entries
    removed, bytes left)."""
    now = time.time() if now is None else now
    entries: dict[str, list] = {}
    total = 0
    try:
        with os.scandir(cache) as it:
            for item in it:
                name = item.name
                try:
                    if not item.is_file(follow_symlinks=False):
                        continue
                    st = item.stat(follow_symlinks=False)
                except OSError:
                    continue
                if name.endswith(".tmp"):
                    if now - st.st_mtime > grace_s:
                        try:
                            os.unlink(item.path)
                        except OSError:
                            pass
                    continue
                stem, _, ext = name.rpartition(".")
                if ext not in ("ll", "meta"):
                    continue
                e = entries.get(stem)
                if e is None:
                    e = [st.st_mtime, st.st_size, [(ext != "meta", item.path)]]
                    entries[stem] = e
                else:
                    if st.st_mtime > e[0]:
                        e[0] = st.st_mtime
                    e[1] += st.st_size
                    e[2].append((ext != "meta", item.path))
                total += st.st_size
    except OSError:
        return 0, 0
    removed = 0
    for used, size, files in sorted(entries.values(), key=lambda v: v[0]):
        if total <= max_bytes:
            break
        if now - used < grace_s:
            continue
        files.sort()  # .meta first (False < True): no half entry counts
        for _, fpath in files:
            try:
                os.unlink(fpath)
            except OSError:
                pass
        total -= size
        removed += 1
    return removed, total
