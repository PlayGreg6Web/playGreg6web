#!/usr/bin/env python3
"""Reports and trims every build cache of the project to a size budget (least recently used first).

DRY RUN by default: nothing is deleted without `--apply`. Only the known cache roots below are ever
looked at; entries are removed one whole cache entry at a time (a file, an `.ll`+`.meta` pair, or a key
directory), never the root itself and never anything in a protected set:

  - entries used within the grace period (default 6 h: a build may be linking them),
  - the newest entry of every cache (the generation in use), and
  - anything holding a fresh lock (`*.lock`, `.build.lock`, #1639) or being written (`.tmp*`).

Caches (kind: root, entry, default budget):
  obj      object cache (<cache root>/objcache, PLAYGTA6_OBJ_CACHE, --cache-dir, <drive>:/pg6nb-objcache*)   file      40 GB
  lift     <obj>-lift, PLAYGTA6_LIFT_CACHE (#1475)                                    key dir   20 GB
  shard    <obj>-lift-shards, PLAYGTA6_SHARD_LIFT_CACHE (#1885)                       .ll pair  24 GB
  recomp   <obj>-recomp, PLAYGTA6_RECOMP_CACHE (#1639)                                key dir    5 GB
  targets  <obj>-targets (indirect-target records, #1654)                             key dir    1 GB
  wasm     work/(browser-boot/)wasm_obj_cache of the repo, prebuilt-web builds        file      20 GB
  dawn     %LOCALAPPDATA%/playgta6/dawn-cache (#1750)                                 file       2 GB
  dawnbuild <cache root>/dawn, PLAYGTA6_DAWN_CACHE_DIR (patched Dawn builds)          key dir    - (total cap only)
  fc       <cache root>/fc: a CMake FetchContent base dir (-DFETCHCONTENT_BASE_DIR=..., see
           docs/BUILD_CACHING.md); one entry per fetched dependency (<name>-src/-build/-subbuild together),
           downloaded again by the next configure; only after 7 days idle             dep group  - (total cap only)

Run directories (kind `runs`) are not caches: they hold the reports of finished boots. They follow a
retention rule instead of a size: per runs root, everything beyond the newest `PLAYGTA6_RUNS_KEEP` (default 20)
AND older than `PLAYGTA6_RUNS_KEEP_DAYS` (default 7) goes. Roots: `<repo>/work/{native-boot,browser-boot}/runs`,
`<repo>/work/boot-ab`, `<data root>/runs/<prebuilt>`, `<data root>/nb-*/runs`, and `runs` of every drive-root
directory carrying the `.playgta6-build-dir` marker (never anything inside a prebuilt). They do not count
toward `PLAYGTA6_CACHE_MAX_GB`.

Usage:
    python tools/trim_caches.py [--apply] [--budget kind=GB ...] [--grace-h H] [--root DIR ...] [--json]
                                [--runs-keep N] [--runs-days D] [--runs-root DIR ...]

The builders call `auto_trim_if_low()` when the free disk space drops under `PLAYGTA6_MIN_FREE_GB`
(default 20; 0 disables), and `enforce_total_cap()` at the end of each run: when all the caches together
exceed `PLAYGTA6_CACHE_MAX_GB` (default 40; 0 disables) the least recently used entries of any cache go first,
but only entries unused for more than 1 h, so concurrent builds keep what they are using. The same call
applies the run directory retention (`PLAYGTA6_RUNS_KEEP`, `PLAYGTA6_RUNS_KEEP_DAYS`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_root  # noqa: E402

GB = 1 << 30
DEFAULT_BUDGET_GB = {"obj": 40.0, "lift": 20.0, "shard": 24.0, "recomp": 5.0, "targets": 1.0,
                     "wasm": 20.0, "dawn": 2.0}
GRACE_S = 6 * 3600.0
LOCK_FRESH_S = 24 * 3600.0
MIN_FREE_ENV = "PLAYGTA6_MIN_FREE_GB"
DEFAULT_MIN_FREE_GB = 20.0
CAP_ENV = "PLAYGTA6_CACHE_MAX_GB"
DEFAULT_CAP_GB = 40.0
CAP_GRACE_S = 3600.0
MIN_IDLE_S = {"fc": 7 * 86400.0}  # entries other build trees point into: never removed sooner
RUNS_KEEP_ENV = "PLAYGTA6_RUNS_KEEP"
DEFAULT_RUNS_KEEP = 20
RUNS_DAYS_ENV = "PLAYGTA6_RUNS_KEEP_DAYS"
DEFAULT_RUNS_DAYS = 7.0
RUNS_GRACE_S = 3600.0
BUILD_MARKER = ".playgta6-build-dir"  # tools/clean_build_dirs.py
FC_PARTS = ("-subbuild", "-build", "-src")
OBJ_SUFFIXES = (".obj", ".o")
LOCK_NAMES = frozenset({".build.lock"})
_REPARSE_FLAG = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
_IS_WINDOWS = os.name == "nt"
REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class CacheRoot:
    kind: str
    path: Path


@dataclass
class Entry:
    paths: list
    size: int
    used: float  # newest atime/mtime
    locked: bool = False


@dataclass
class Report:
    root: CacheRoot
    budget: int
    entries: int = 0
    size: int = 0
    victims: list = field(default_factory=list)
    freed: int = 0
    kept_protected: int = 0
    label: str = ""  # replaces the budget column (run directories have a retention rule, not a budget)


# ----------------------------------------------------------------------------------------------
# Discovery: only these roots are ever touched
# ----------------------------------------------------------------------------------------------

def _off(value: str) -> bool:
    return value.lower() in ("0", "off", "no")


def _siblings(obj: Path) -> list:
    name = obj.name
    return [CacheRoot("lift", obj.with_name(name + "-lift")),
            CacheRoot("shard", obj.with_name(name + "-lift-shards")),
            CacheRoot("recomp", obj.with_name(name + "-recomp")),
            CacheRoot("targets", obj.with_name(name + "-targets"))]


def _is_obj_name(name: str) -> bool:
    return name.startswith("pg6nb-objcache") and not name.endswith(("-lift", "-lift-shards", "-recomp", "-targets"))


def _app_dir(env: Mapping[str, str]) -> Path:
    """`PLAYGTA6_DATA_ROOT`, else `<LOCALAPPDATA | XDG_CACHE_HOME | ~/.cache>/playgta6`."""
    local = env.get("LOCALAPPDATA")
    base = Path(local) if local else (Path(env["XDG_CACHE_HOME"]) if env.get("XDG_CACHE_HOME")
                                      else Path.home() / ".cache")
    return data_root.data_root(env) or base / "playgta6"


def discover(env: Mapping[str, str], repo: Path = REPO_ROOT, extra_objs: Sequence[Path] = (),
             scan_dirs: Sequence[Path] | None = None) -> list:
    """The known cache roots that exist on disk (deduplicated)."""
    objs = [Path(p) for p in extra_objs]
    if env.get("PLAYGTA6_OBJ_CACHE"):
        objs.append(Path(env["PLAYGTA6_OBJ_CACHE"]).expanduser())
    else:
        import build_native_boot  # noqa: PLC0415
        objs.append(build_native_boot.default_cache_dir(env))
    for scan in (scan_dirs if scan_dirs is not None else [Path(repo.anchor or "/")]):
        try:
            with os.scandir(scan) as it:
                for e in it:
                    if _is_obj_name(e.name):
                        try:
                            if e.is_dir():
                                objs.append(Path(e.path))
                        except OSError:
                            pass
        except OSError:
            pass
    roots = []
    for obj in objs:
        roots.append(CacheRoot("obj", obj))
        roots += _siblings(obj)
    for kind, var in (("lift", "PLAYGTA6_LIFT_CACHE"), ("shard", "PLAYGTA6_SHARD_LIFT_CACHE"),
                      ("recomp", "PLAYGTA6_RECOMP_CACHE")):
        if env.get(var) and not _off(env[var]):
            roots.append(CacheRoot(kind, Path(env[var]).expanduser()))
    if env.get("PLAYGTA6_INDIRECT_TARGETS") and not _off(env["PLAYGTA6_INDIRECT_TARGETS"]):
        roots.append(CacheRoot("targets", Path(env["PLAYGTA6_INDIRECT_TARGETS"]).expanduser().parent.parent))
    for rel in ("work/browser-boot/wasm_obj_cache", "work/wasm_obj_cache"):
        roots.append(CacheRoot("wasm", repo / rel))
    import cache_root  # noqa: PLC0415
    roots.append(CacheRoot("wasm", cache_root.wasm_cache(env)))
    for legacy in cache_root.legacy_roots(env):  # earlier default locations (deduplicated by path below)
        if legacy.name == "objcache":
            roots.append(CacheRoot("obj", legacy))
            roots += _siblings(legacy)
    app = _app_dir(env)
    roots.append(CacheRoot("dawn", app / "dawn-cache"))
    roots.append(CacheRoot("fc", cache_root.cache_root(env) / cache_root.FC_NAME))
    roots.append(CacheRoot("dawnbuild", Path(env["PLAYGTA6_DAWN_CACHE_DIR"]).expanduser()
                           if env.get("PLAYGTA6_DAWN_CACHE_DIR") else cache_root.cache_root(env) / "dawn"))
    pw = app / "prebuilt-web"
    try:
        with os.scandir(pw) as it:
            roots.append(CacheRoot("wasm", pw / "build" / "wasm_obj_cache"))
            for e in it:
                try:
                    if e.is_dir():
                        roots.append(CacheRoot("wasm", Path(e.path) / "build" / "wasm_obj_cache"))
                except OSError:
                    pass
    except OSError:
        pass
    seen = set()
    out = []
    for r in roots:
        try:
            resolved = r.path.resolve()
            key = str(resolved).lower()
            if key in seen or not resolved.is_dir():
                continue
        except OSError:
            continue
        seen.add(key)
        out.append(CacheRoot(r.kind, resolved))
    return out


# ----------------------------------------------------------------------------------------------
# Scanning
# ----------------------------------------------------------------------------------------------

def _used(st: os.stat_result) -> float:
    return max(st.st_atime, st.st_mtime)


def _is_lock(name: str) -> bool:
    return name.endswith(".lock") or name in LOCK_NAMES


def _is_reparse(st: os.stat_result) -> bool:
    return stat.S_ISLNK(st.st_mode) or (_IS_WINDOWS and bool(getattr(st, "st_file_attributes", 0) & _REPARSE_FLAG))


def _tree(path: "Path | str", now: float | None = None):
    """(bytes, newest use, holds a fresh lock) of a directory tree; symlinks/reparse points are never followed."""
    size = 0
    used = 0.0
    lock = False
    if now is None:
        now = time.time()
    stack = [str(path)]
    s_isdir = stat.S_ISDIR
    s_islnk = stat.S_ISLNK
    is_win = _IS_WINDOWS
    reparse_flag = _REPARSE_FLAG
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for e in it:
                    try:
                        st = e.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    mode = st.st_mode
                    if s_islnk(mode) or (is_win and (getattr(st, "st_file_attributes", 0) & reparse_flag)):
                        continue
                    if s_isdir(mode):
                        stack.append(e.path)
                        continue
                    size += st.st_size
                    u = st.st_atime if st.st_atime > st.st_mtime else st.st_mtime
                    if u > used:
                        used = u
                    if not lock and _is_lock(e.name) and now - st.st_mtime < LOCK_FRESH_S:
                        lock = True
        except OSError:
            pass
    return size, used, lock


def scan(root: CacheRoot) -> list:
    """The trimmable entries of a root, in no particular order."""
    entries = []
    now = time.time()
    if root.kind in ("lift", "recomp", "targets", "dawnbuild"):
        try:
            with os.scandir(root.path) as it:
                for c in it:
                    try:
                        st = c.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if _is_reparse(st) or not stat.S_ISDIR(st.st_mode):
                        continue
                    size, used, lock = _tree(c.path, now)
                    if st.st_mtime > used:  # not atime: listing a dir touches it
                        used = st.st_mtime
                    entries.append(Entry([Path(c.path)], size, used, lock or ".tmp" in c.name))
        except OSError:
            return entries
    elif root.kind == "fc":  # <name>-src / -build / -subbuild of one dependency are one entry
        fc_groups: dict[str, Entry] = {}
        try:
            with os.scandir(root.path) as it:
                for c in it:
                    name = c.name
                    part = next((x for x in FC_PARTS if name.endswith(x)), None)
                    if part is None:
                        continue  # not a FetchContent directory: not ours to remove
                    try:
                        st = c.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if _is_reparse(st) or not stat.S_ISDIR(st.st_mode):
                        continue
                    size, used, lock = _tree(c.path, now)
                    e = fc_groups.setdefault(name[:-len(part)], Entry([], 0, 0.0))
                    e.paths.append(Path(c.path))
                    e.size += size
                    e.used = max(e.used, used, st.st_mtime)
                    e.locked = e.locked or lock
        except OSError:
            return entries
        entries = list(fc_groups.values())
    elif root.kind == "runs":
        entries = scan_runs(root)
    elif root.kind == "shard":
        groups: dict[str, Entry] = {}
        try:
            with os.scandir(root.path) as it:
                for c in it:
                    name = c.name
                    stem, _, ext = name.rpartition(".")
                    if ext not in ("ll", "meta", "tmp"):
                        continue
                    try:
                        if not c.is_file(follow_symlinks=False):
                            continue
                        st = c.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    key = stem if ext != "tmp" else name
                    e = groups.get(key)
                    if e is None:
                        e = Entry([], 0, 0.0)
                        groups[key] = e
                    e.paths.append(Path(c.path))
                    e.size += st.st_size
                    if st.st_mtime > e.used:
                        e.used = st.st_mtime
                    if ext == "tmp":
                        e.locked = True
        except OSError:
            return entries
        entries = list(groups.values())
    elif root.kind == "obj":
        try:
            with os.scandir(root.path) as it:
                for c in it:
                    name = c.name
                    busy = _is_lock(name) or ".tmp" in name
                    if not (busy or name.endswith(OBJ_SUFFIXES)):
                        continue
                    try:
                        if not c.is_file(follow_symlinks=False):
                            continue
                        st = c.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    entries.append(Entry([Path(c.path)], st.st_size, _used(st), busy and now - st.st_mtime < LOCK_FRESH_S))
        except OSError:
            return entries
    else:  # wasm, dawn: single files (may nest)
        stack = [str(root.path)]
        s_isdir = stat.S_ISDIR
        s_islnk = stat.S_ISLNK
        is_win = _IS_WINDOWS
        reparse_flag = _REPARSE_FLAG
        while stack:
            cur = stack.pop()
            try:
                with os.scandir(cur) as it:
                    for c in it:
                        try:
                            st = c.stat(follow_symlinks=False)
                        except OSError:
                            continue
                        mode = st.st_mode
                        if s_islnk(mode) or (is_win and (getattr(st, "st_file_attributes", 0) & reparse_flag)):
                            continue
                        if s_isdir(mode):
                            stack.append(c.path)
                            continue
                        name = c.name
                        busy = _is_lock(name) or ".tmp" in name
                        entries.append(Entry([Path(c.path)], st.st_size, _used(st), busy and now - st.st_mtime < LOCK_FRESH_S))
            except OSError:
                pass
    return entries


def plan(root: CacheRoot, budget_bytes: int, grace_s: float = GRACE_S, now: float | None = None) -> Report:
    now = time.time() if now is None else now
    grace_s = max(grace_s, MIN_IDLE_S.get(root.kind, 0.0))
    entries = scan(root)
    rep = Report(root, budget_bytes, len(entries), sum(e.size for e in entries))
    if budget_bytes <= 0:
        return rep
    order = sorted(entries, key=lambda e: e.used)
    live = [e for e in order if not e.locked]
    newest = live[-1] if live else None
    total = rep.size
    for e in order:
        if total <= budget_bytes:
            break
        if e is newest or e.locked or now - e.used < grace_s:
            rep.kept_protected += 1
            continue
        rep.victims.append(e)
        total -= e.size
    rep.freed = rep.size - total
    return rep


def _inside_resolved(path: Path, root_resolved: Path) -> bool:
    try:
        pr = path.resolve()
        return pr != root_resolved and pr.relative_to(root_resolved) is not None
    except (ValueError, OSError):
        return False


def _inside(path: Path, root: Path) -> bool:
    try:
        return _inside_resolved(path, root.resolve())
    except OSError:
        return False


def apply_plan(rep: Report) -> int:
    """Deletes the planned victims (only paths strictly below the cache root). Returns bytes freed."""
    try:
        root_resolved = rep.root.path.resolve()
    except OSError:
        rep.freed = 0
        return 0
    freed = 0
    for e in rep.victims:
        ok = True
        for p in e.paths:
            if not _inside_resolved(p, root_resolved):
                ok = False
                continue
            try:
                if p.is_dir() and not p.is_symlink():
                    shutil.rmtree(p)
                else:
                    p.unlink()
            except OSError:
                ok = False  # in use or already gone
        if ok:
            freed += e.size
    rep.freed = freed
    return freed


def run(roots: Sequence[CacheRoot], budgets_gb: Mapping[str, float], apply: bool, grace_s: float = GRACE_S,
        scale: float = 1.0) -> list:
    reps = []
    for r in roots:
        rep = plan(r, int(budgets_gb.get(r.kind, 0) * scale * GB), grace_s)
        if apply and rep.victims:
            apply_plan(rep)
        reps.append(rep)
    return reps


def _size(n: int) -> str:
    return f"{n / GB:.2f} GB" if n >= GB else f"{n / (1 << 20):.1f} MiB"


def format_reports(reps: Sequence[Report], apply: bool) -> str:
    lines = [f"{'kind':8} {'entries':>7} {'size':>10} {'budget':>8} {'freed' if apply else 'would free':>11}  root"]
    for r in reps:
        lines.append(f"{r.root.kind:8} {r.entries:>7} {_size(r.size):>10} {r.label or format(r.budget / GB, '.0f') + 'GB':>8} "
                     f"{_size(r.freed):>11}  {r.root.path}"
                     + (f"  ({r.kept_protected} protected)" if r.kept_protected else ""))
    lines.append(f"total {_size(sum(r.size for r in reps))}; {'freed' if apply else 'would free'} "
                 f"{_size(sum(r.freed for r in reps))}" + ("" if apply else " (dry run: --apply to delete)"))
    return "\n".join(lines)


def budgets_from(env: Mapping[str, str], overrides: Mapping[str, float] | None = None) -> dict:
    b = dict(DEFAULT_BUDGET_GB)
    for kind, var in (("obj", "PLAYGTA6_OBJ_CACHE_MAX_GB"), ("shard", "PLAYGTA6_SHARD_LIFT_CACHE_GB")):
        if env.get(var):
            try:
                b[kind] = float(env[var])
            except ValueError:
                pass
    b.update(overrides or {})
    return b


# ----------------------------------------------------------------------------------------------
# Builders: trim when the disk runs low
# ----------------------------------------------------------------------------------------------

def min_free_bytes(env: Mapping[str, str]) -> int:
    try:
        return int(float(env.get(MIN_FREE_ENV) or DEFAULT_MIN_FREE_GB) * GB)
    except ValueError:
        return int(DEFAULT_MIN_FREE_GB * GB)


def auto_trim_if_low(env: Mapping[str, str], probe: Path, say: Callable[[str], None] | None = None,
                     extra_objs: Sequence[Path] = (), repo: Path = REPO_ROOT,
                     scan_dirs: Sequence[Path] | None = None,
                     free_fn: Callable[[Path], int] | None = None) -> int:
    """When the free space of `probe`'s volume is below `PLAYGTA6_MIN_FREE_GB` (default 20), trims the
    known caches to their budgets (then to half of them). Logs one line. Returns bytes freed."""
    say = say or (lambda m: print(m, file=sys.stderr, flush=True))
    limit = min_free_bytes(env)
    if limit <= 0:
        return 0
    free_fn = free_fn or (lambda p: shutil.disk_usage(p).free)
    try:
        p = probe if probe.exists() else next(a for a in probe.parents if a.exists())
        free = free_fn(p)
    except (OSError, StopIteration):
        return 0
    if free >= limit:
        return 0
    roots = discover(env, repo, extra_objs, scan_dirs)
    budgets = budgets_from(env)
    freed = sum(r.freed for r in run(roots, budgets, True))
    if free + freed < limit:
        freed += sum(r.freed for r in run(roots, budgets, True, scale=0.5))
    say(f"disk low: {free / GB:.1f} GB free < {limit / GB:.0f} GB ({MIN_FREE_ENV}); trimmed the build caches "
        f"to their budgets, freed {_size(freed)} (python tools/trim_caches.py to inspect)")
    return freed


# ----------------------------------------------------------------------------------------------
# Builders: one size cap over all the caches together
# ----------------------------------------------------------------------------------------------

def total_cap_bytes(env: Mapping[str, str]) -> int:
    """`PLAYGTA6_CACHE_MAX_GB` in bytes (default 40; 0 or a negative value disables the cap)."""
    try:
        return int(float(env.get(CAP_ENV) or DEFAULT_CAP_GB) * GB)
    except ValueError:
        return int(DEFAULT_CAP_GB * GB)


def enforce_total_cap(env: Mapping[str, str], say: Callable[[str], None] | None = None,
                      extra_objs: Sequence[Path] = (), repo: Path = REPO_ROOT,
                      scan_dirs: Sequence[Path] | None = None, grace_s: float = CAP_GRACE_S,
                      now: float | None = None, extra_runs: Sequence[Path] = ()) -> int:
    """When all the known caches together exceed `PLAYGTA6_CACHE_MAX_GB` (default 40), removes the least
    recently used entries, across every cache, until the total fits. Only entries unused for more than
    `grace_s` (1 h; a `fc` dependency 7 days) go, never locks/temporaries and never the newest entry of a
    cache, so a concurrent build keeps what it uses; a file that vanishes or is held open is skipped.
    Logs one line when something was removed. Also applies the run directory retention
    (`enforce_runs_retention`), which does not count toward the cap. Returns bytes freed."""
    say = say or (lambda m: print(m, file=sys.stderr, flush=True))
    now = time.time() if now is None else now
    runs_freed = enforce_runs_retention(env, say, extra_runs, repo, scan_dirs, now)
    cap = total_cap_bytes(env)
    if cap <= 0:
        return runs_freed
    scanned = []
    total = 0
    for root in discover(env, repo, extra_objs, scan_dirs):
        entries = scan(root)
        total += sum(e.size for e in entries)
        live = [e for e in entries if not e.locked]
        newest = max(live, key=lambda e: e.used) if live else None
        scanned.append((root, entries, newest))
    if total <= cap:
        return runs_freed
    cands = sorted(((e.used, i, e) for i, (root, entries, newest) in enumerate(scanned) for e in entries
                    if e is not newest and not e.locked
                    and now - e.used >= max(grace_s, MIN_IDLE_S.get(root.kind, 0.0))), key=lambda t: t[:2])
    victims = [[] for _ in scanned]
    left = total
    for _, i, e in cands:
        if left <= cap:
            break
        victims[i].append(e)
        left -= e.size
    freed = 0
    for (root, entries, _), vs in zip(scanned, victims):
        if vs:
            freed += apply_plan(Report(root, 0, len(entries), sum(e.size for e in entries), vs))
    say(f"cache cap: {_size(total)} in the build caches > {cap / GB:g} GB ({CAP_ENV}); removed the least "
        f"recently used entries, freed {_size(freed)}"
        + (f" ({_size(left)} would remain; the rest was used within {grace_s / 3600:g} h)" if left > cap else "")
        + " (python tools/trim_caches.py to inspect)")
    return freed + runs_freed


# ----------------------------------------------------------------------------------------------
# Run directories: a retention rule, not a size budget
# ----------------------------------------------------------------------------------------------

def runs_limits(env: Mapping[str, str]) -> tuple:
    """(`PLAYGTA6_RUNS_KEEP`, `PLAYGTA6_RUNS_KEEP_DAYS`); keep <= 0 disables the retention, days <= 0 drops the age test."""
    def num(var: str, default: float) -> float:
        try:
            return float(env.get(var) or default)
        except ValueError:
            return default
    return int(num(RUNS_KEEP_ENV, DEFAULT_RUNS_KEEP)), num(RUNS_DAYS_ENV, DEFAULT_RUNS_DAYS)


def _marked_runs(scan_dirs: Sequence[Path]) -> list:
    out = []
    for scan_dir in scan_dirs:
        try:
            with os.scandir(scan_dir) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False) and os.path.isfile(os.path.join(e.path, BUILD_MARKER)):
                            out.append(Path(e.path) / "runs")
                    except OSError:
                        pass
        except OSError:
            pass
    return out


def _child_dirs(path: Path, prefix: str = "") -> list:
    out = []
    try:
        with os.scandir(path) as it:
            for e in it:
                try:
                    if e.name.startswith(prefix) and e.is_dir(follow_symlinks=False):
                        out.append(Path(e.path))
                except OSError:
                    pass
    except OSError:
        pass
    return out


def discover_runs(env: Mapping[str, str], repo: Path = REPO_ROOT, extra: Sequence[Path] = (),
                  scan_dirs: Sequence[Path] | None = None) -> list:
    """The run directory roots (directories whose children are runs) that exist, deduplicated; never one
    inside a prebuilt."""
    import prebuilt_guard  # noqa: PLC0415
    app = _app_dir(env)
    cands = [Path(p) for p in extra]
    cands += [repo / "work" / "native-boot" / "runs", repo / "work" / "browser-boot" / "runs", repo / "work" / "boot-ab"]
    cands += _child_dirs(app / "runs")  # <data root>/runs/<prebuilt name>/<run>
    cands += [d / "runs" for d in _child_dirs(app, "nb-")]
    cands += _marked_runs([Path(repo.anchor or "/")] if scan_dirs is None else scan_dirs)
    seen = set()
    out = []
    for p in cands:
        try:
            resolved = p.resolve()
            key = str(resolved).lower()
            if key in seen or not resolved.is_dir() or prebuilt_guard.containing_prebuilt(resolved) is not None:
                continue
        except OSError:
            continue
        seen.add(key)
        out.append(CacheRoot("runs", resolved))
    return out


def scan_runs(root: CacheRoot) -> list:
    """One entry per run directory of a runs root (loose files such as stops_seen.json are left alone)."""
    entries = []
    now = time.time()
    try:
        with os.scandir(root.path) as it:
            for c in it:
                try:
                    st = c.stat(follow_symlinks=False)
                except OSError:
                    continue
                if _is_reparse(st) or not stat.S_ISDIR(st.st_mode):
                    continue
                size, used, lock = _tree(c.path, now)
                entries.append(Entry([Path(c.path)], size, max(used, st.st_mtime), lock or ".tmp" in c.name))
    except OSError:
        pass
    return entries


def plan_runs(root: CacheRoot, keep: int, days: float, now: float | None = None) -> Report:
    """Victims: every run beyond the newest `keep` that is also older than `days` (and than 1 h), never a locked one."""
    now = time.time() if now is None else now
    entries = scan_runs(root)
    rep = Report(root, 0, len(entries), sum(e.size for e in entries), label=f"keep {keep}, {days:g} d")
    if keep <= 0:
        return rep
    min_idle = max(days * 86400.0, RUNS_GRACE_S)
    for e in sorted(entries, key=lambda e: e.used, reverse=True)[keep:]:
        if e.locked or now - e.used < min_idle:
            rep.kept_protected += 1
        else:
            rep.victims.append(e)
            rep.freed += e.size
    return rep


def run_runs(roots: Sequence[CacheRoot], keep: int, days: float, apply: bool, now: float | None = None) -> list:
    reps = []
    for r in roots:
        rep = plan_runs(r, keep, days, now)
        if apply and rep.victims:
            apply_plan(rep)
        reps.append(rep)
    return reps


def enforce_runs_retention(env: Mapping[str, str], say: Callable[[str], None] | None = None,
                           extra: Sequence[Path] = (), repo: Path = REPO_ROOT,
                           scan_dirs: Sequence[Path] | None = None, now: float | None = None) -> int:
    """Removes the run directories beyond the newest `PLAYGTA6_RUNS_KEEP` (default 20) of a runs root that are
    also older than `PLAYGTA6_RUNS_KEEP_DAYS` (default 7; 0 = no age test); `PLAYGTA6_RUNS_KEEP=0` disables it.
    The run that is being written is the newest, so it is never touched. Logs one line when something was
    removed. Returns bytes freed."""
    keep, days = runs_limits(env)
    if keep <= 0:
        return 0
    reps = run_runs(discover_runs(env, repo, extra, scan_dirs), keep, days, True, now)
    freed = sum(r.freed for r in reps)
    gone = sum(len(r.victims) for r in reps)
    if gone:
        say = say or (lambda m: print(m, file=sys.stderr, flush=True))
        say(f"run retention: removed {gone} old run dir(s) beyond the newest {keep} per runs root and older than "
            f"{days:g} d ({RUNS_KEEP_ENV}, {RUNS_DAYS_ENV}), freed {_size(freed)} (python tools/trim_caches.py to inspect)")
    return freed


def main(argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    env = os.environ if env is None else env
    ap = argparse.ArgumentParser(description="Reports and trims the project's build caches (dry run unless --apply).")
    ap.add_argument("--apply", action="store_true", help="delete (default: dry run)")
    ap.add_argument("--budget", action="append", default=[], metavar="KIND=GB")
    ap.add_argument("--grace-h", type=float, default=GRACE_S / 3600)
    ap.add_argument("--root", action="append", default=[], type=Path, metavar="OBJ_DIR",
                    help="an additional object cache (its -lift/-lift-shards/-recomp/-targets siblings follow)")
    ap.add_argument("--no-scan", action="store_true", help="do not look for <drive>:/pg6nb-objcache*")
    ap.add_argument("--runs-keep", type=int, default=None, metavar="N",
                    help=f"run dirs: keep the newest N per runs root (default ${RUNS_KEEP_ENV}, {DEFAULT_RUNS_KEEP}; 0 = leave them)")
    ap.add_argument("--runs-days", type=float, default=None, metavar="D",
                    help=f"run dirs: ...and anything younger than D days (default ${RUNS_DAYS_ENV}, {DEFAULT_RUNS_DAYS:g})")
    ap.add_argument("--runs-root", action="append", default=[], type=Path, metavar="DIR",
                    help="an additional directory whose children are run directories")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    over = {}
    for item in args.budget:
        kind, _, gb = item.partition("=")
        if kind not in DEFAULT_BUDGET_GB:
            ap.error(f"unknown cache kind {kind!r} (one of {', '.join(DEFAULT_BUDGET_GB)})")
        over[kind] = float(gb)
    roots = discover(env, REPO_ROOT, args.root, [] if args.no_scan else None)
    reps = run(roots, budgets_from(env, over), args.apply, args.grace_h * 3600)
    keep, days = runs_limits(env)
    keep = keep if args.runs_keep is None else args.runs_keep
    days = days if args.runs_days is None else args.runs_days
    reps += run_runs(discover_runs(env, REPO_ROOT, args.runs_root, [] if args.no_scan else None), keep, days, args.apply)
    if args.json:
        print(json.dumps([{"kind": r.root.kind, "root": str(r.root.path), "entries": r.entries, "bytes": r.size,
                           "budget": r.budget, "freed": r.freed, "protected": r.kept_protected} for r in reps],
                         indent=2))
    else:
        print(format_reports(reps, args.apply))
    return 0


if __name__ == "__main__":
    sys.exit(main())
