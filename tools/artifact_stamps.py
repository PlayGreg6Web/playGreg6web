#!/usr/bin/env python3
"""Git-tree build stamps & staleness checks for local Wasm and shader pack artifacts.

Prevents accidentally booting the local dev server against stale `web/dist/runtime.wasm`
(`runtime/` or `recomp/` out of date) or a stale real shader pack (`shaders/` out of date),
while keeping pure `web/`, `server/`, `docs/`, and `tests/` edits instant.

Schemas (zero game files, zero host paths):
  - `build-stamp.json` (next to `runtime.wasm`):
      schema_version, git_head, runtime_tree, recomp_tree, built_at, has_guest_modules
  - `<pack>.stamp.json` (next to `*.wgsl.pack`):
      schema_version, git_head, shaders_tree, manifest_used, built_at
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Callable, Mapping, Sequence

SCHEMA_VERSION = 1
WASM_STAMP_FILENAME = "build-stamp.json"
SHADER_STAMP_SUFFIX = ".stamp.json"
REFLECT_SIDECAR_SUFFIX = ".reflect.json"
MIN_REFLECT_SIDECAR_VERSION = 3
_REFLECT_HEADER_PEEK_BYTES = 512
RUNTIME_WASM_FILENAME = "runtime.wasm"
RUNTIME_JS_FILENAME = "runtime.js"
GUEST_MANIFEST_FILENAME = "guest_manifest.json"
FALLBACK_SHADER_PACK_NAME = "fallback.wgsl.pack"
SHADER_PACK_REAL_MIN_BYTES = 1024 * 1024  # 1 MiB threshold for real vs synthetic packs
ALL_STAGES: tuple[str, ...] = ("runtime", "recomp", "shaders")

_NO_MANIFEST_STALE_REASON = (
    "built without --manifest "
    "(missing MRT typing, FSSM inter-stage reflection, and mesh-compute pairing)"
)

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent

STAGE_METADATA: dict[str, dict[str, str]] = {
    "runtime": {
        "dir": "runtime",
        "estimated_cost": "fast (~15s relink)",
        "rebuild_command": r".\tools\play_local.ps1",
    },
    "recomp": {
        "dir": "recomp",
        "estimated_cost": "slow (guest Wasm rebuild)",
        "rebuild_command": r".\tools\play_local.ps1",
    },
    "shaders": {
        "dir": "shaders",
        "estimated_cost": "medium (shader pack rebuild)",
        "rebuild_command": r".\tools\build_shader_pack.ps1",
    },
}

_HEX_SHA_RE = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$", re.IGNORECASE)
_JSON_INT_TOKEN_RE = re.compile(r"(-?\d+)(?=\s*[,}\r\n]|$)")
_GIT_TIMEOUT_S = 15.0
_MAX_UNTRACKED_HASH_BYTES = 2 * 1024 * 1024  # 2 MiB per untracked source file cap

GitRunner = Callable[[Path, Sequence[str]], tuple[int, str]]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _is_hex_sha(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX_SHA_RE.match(value.strip()))


def _clean_sha(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip().lower()
    return stripped if _HEX_SHA_RE.match(stripped) else None


def _default_git_runner(repo_root: Path, args: Sequence[str]) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_GIT_TIMEOUT_S,
        )
        return proc.returncode, proc.stdout
    except (OSError, subprocess.SubprocessError):
        return 127, ""


def _git_stdout(
    repo_root: Path,
    args: Sequence[str],
    *,
    git_runner: GitRunner | None = None,
) -> str | None:
    runner = git_runner or _default_git_runner
    rc, stdout = runner(repo_root, args)
    if rc != 0:
        return None
    return stdout


def _is_inside_dir(path: Path, parent: Path) -> bool:
    try:
        return path.resolve().is_relative_to(parent.resolve())
    except (OSError, ValueError):
        return False


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2) + "\n"
    fd, tmp_str = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_str)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def _read_stamp_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Read a stamp JSON object, distinguishing absent vs unreadable/corrupt stamp files."""
    if not path.is_file():
        return None, None
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError:
        return None, "unreadable stamp file"
    try:
        raw = json.loads(text)
    except ValueError:
        return None, "corrupt stamp JSON"
    if not isinstance(raw, dict):
        return None, "invalid stamp JSON root"
    return raw, None


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    raw, _err = _read_stamp_json(path)
    return raw


def _read_shader_build_info_flags(pack_path: Path) -> dict[str, bool]:
    """Extract sanitized boolean lineage flags (`delta_pack`, `merged`) from sibling build-info.json."""
    out: dict[str, bool] = {
        "delta_pack": False,
        "merged": pack_path.name.lower() == "merged.wgsl.pack",
    }
    candidates = [pack_path.parent / "build-info.json"]
    if pack_path.parent.name.lower() == "parts":
        candidates.append(pack_path.parent.parent / "build-info.json")
    for info_path in candidates:
        doc = _read_json_dict(info_path)
        if doc is None:
            continue
        flags = doc.get("flags")
        if isinstance(flags, dict):
            if flags.get("delta_pack") is True:
                out["delta_pack"] = True
            if flags.get("prefer_first") is True and pack_path.name.lower() == "merged.wgsl.pack":
                out["merged"] = True
        break
    return out


def _inspect_guest_manifest(out_dir: Path) -> dict[str, Any]:
    """Inspect `guest_manifest.json` without leaking host paths."""
    manifest_path = out_dir / GUEST_MANIFEST_FILENAME
    if not manifest_path.is_file():
        return {
            "present": False,
            "valid": False,
            "fingerprint": None,
            "side_modules_ready": False,
        }
    doc = _read_json_dict(manifest_path)
    if doc is None:
        return {
            "present": True,
            "valid": False,
            "fingerprint": None,
            "side_modules_ready": False,
        }
    fp_raw = doc.get("sideModulesFingerprint")
    fingerprint = fp_raw.strip() if isinstance(fp_raw, str) and fp_raw.strip() else None
    side_modules = doc.get("sideModules")
    ready = False
    if isinstance(side_modules, list) and side_modules:
        ready = True
        for entry in side_modules:
            if not isinstance(entry, str) or not entry.strip() or "/" in entry or "\\" in entry:
                ready = False
                break
            if not (out_dir / entry).is_file():
                ready = False
                break
    return {
        "present": True,
        "valid": True,
        "fingerprint": fingerprint,
        "side_modules_ready": ready,
    }


def _compute_dirty_digest(
    repo_root: Path,
    stage_dir: str,
    status_lines: Sequence[str],
    *,
    git_runner: GitRunner | None = None,
) -> str:
    """Compute a deterministic digest for uncommitted changes inside `stage_dir`."""
    h = hashlib.sha256()
    has_tracked_changes = False
    for line in sorted(status_lines):
        h.update(line.encode("utf-8", errors="replace"))
        h.update(b"\n")
        if not line.startswith("?? "):
            has_tracked_changes = True
    if has_tracked_changes:
        diff_out = _git_stdout(
            repo_root,
            ["diff", "--no-ext-diff", "--no-textconv", "HEAD", "--", stage_dir],
            git_runner=git_runner,
        )
        if diff_out:
            h.update(b"--diff--\n")
            h.update(diff_out.encode("utf-8", errors="replace"))
    for line in sorted(status_lines):
        if not line.startswith("?? "):
            continue
        rel = line[3:].strip().strip('"')
        candidate = repo_root / rel
        if _is_inside_dir(candidate, repo_root) and candidate.is_file():
            h.update(b"--untracked:")
            h.update(rel.encode("utf-8", errors="replace"))
            h.update(b"\n")
            try:
                st = candidate.stat()
                h.update(f"{st.st_size}:".encode("ascii"))
                if st.st_size <= _MAX_UNTRACKED_HASH_BYTES:
                    h.update(candidate.read_bytes())
                else:
                    h.update(f"{st.st_mtime_ns}".encode("ascii"))
            except OSError:
                pass
    return f"dirty:{h.hexdigest()[:16]}"


def get_git_tree_state(
    repo_root: Path,
    *,
    stages: Sequence[str] = ALL_STAGES,
    git_runner: GitRunner | None = None,
) -> dict[str, Any]:
    """Query current `HEAD`, tree hashes for requested stages, and dirty digests.

    Degrades gracefully (`git_available=False`) outside a git repository or when `git` is missing.
    """
    active_stages = tuple(dict.fromkeys(s for s in stages if s in STAGE_METADATA)) or ALL_STAGES
    trees: dict[str, str | None] = {"runtime": None, "recomp": None, "shaders": None}
    dirty_digests: dict[str, str | None] = {"runtime": None, "recomp": None, "shaders": None}

    batched = _git_stdout(
        repo_root,
        ["rev-parse", "HEAD", *(f"HEAD:{stage}" for stage in active_stages)],
        git_runner=git_runner,
    )
    git_head: str | None = None
    if batched is not None:
        lines = [line.strip() for line in batched.splitlines() if line.strip()]
        if len(lines) == 1 + len(active_stages) and _is_hex_sha(lines[0]):
            git_head = _clean_sha(lines[0])
            for idx, stage in enumerate(active_stages, start=1):
                trees[stage] = _clean_sha(lines[idx])

    if git_head is None:
        head_out = _git_stdout(repo_root, ["rev-parse", "HEAD"], git_runner=git_runner)
        git_head = _clean_sha(head_out) if head_out is not None else None
        if git_head is None:
            return {
                "git_available": False,
                "git_head": None,
                "trees": trees,
                "dirty_digests": dirty_digests,
            }
        for stage in active_stages:
            out = _git_stdout(repo_root, ["rev-parse", f"HEAD:{stage}"], git_runner=git_runner)
            trees[stage] = _clean_sha(out) if out is not None else None

    porcelain = _git_stdout(
        repo_root,
        ["status", "--porcelain", "-uall", "--", *active_stages],
        git_runner=git_runner,
    )
    if porcelain:
        grouped: dict[str, list[str]] = {stage: [] for stage in active_stages}
        for raw_line in porcelain.splitlines():
            if len(raw_line) < 4:
                continue
            path_part = raw_line[3:].strip()
            if " -> " in path_part:
                path_part = path_part.split(" -> ", 1)[1].strip()
            path_part = path_part.strip('"').replace("\\", "/")
            top = path_part.split("/", 1)[0]
            if top in grouped:
                grouped[top].append(raw_line)
        for stage, lines in grouped.items():
            if lines:
                dirty_digests[stage] = _compute_dirty_digest(
                    repo_root, stage, lines, git_runner=git_runner
                )

    return {
        "git_available": True,
        "git_head": git_head,
        "trees": trees,
        "dirty_digests": dirty_digests,
    }


def _count_commits_behind(
    repo_root: Path,
    stamp_commit: str | None,
    stage_dir: str,
    *,
    git_runner: GitRunner | None = None,
) -> int | None:
    clean = _clean_sha(stamp_commit)
    if clean is None:
        return None
    out = _git_stdout(
        repo_root,
        ["rev-list", "--count", f"{clean}..HEAD", "--", stage_dir],
        git_runner=git_runner,
    )
    if out is None:
        return None
    stripped = out.strip()
    if stripped.isdigit():
        return int(stripped)
    return None


def _detect_has_guest_modules(out_dir: Path) -> bool:
    if not out_dir.is_dir():
        return False
    if (out_dir / GUEST_MANIFEST_FILENAME).is_file():
        return True
    try:
        for entry in out_dir.iterdir():
            name = entry.name.lower()
            if entry.is_file() and name.startswith("guest_part_") and name.endswith(".wasm"):
                return True
    except OSError:
        return False
    return False


def wasm_stamp_path(out_dir_or_wasm: Path) -> Path:
    """Return `<dir>/build-stamp.json` for either an output dir or `runtime.wasm` path."""
    if out_dir_or_wasm.name.lower().endswith(".wasm"):
        return out_dir_or_wasm.parent / WASM_STAMP_FILENAME
    return out_dir_or_wasm / WASM_STAMP_FILENAME


def shader_pack_stamp_path(pack_path: Path) -> Path:
    """Return `<pack>.stamp.json` next to `pack_path`."""
    return Path(f"{pack_path}{SHADER_STAMP_SUFFIX}")


_INTERSTAGE_EXTRACTOR_CACHE: tuple[tuple[str, int] | None, Callable[[Path], bytes] | None] = (
    None,
    None,
)


def write_wasm_stamp(
    out_dir_or_wasm: Path,
    repo_root: Path | None = None,
    *,
    has_guest_modules: bool | None = None,
    built_at: str | None = None,
    git_runner: GitRunner | None = None,
) -> Path:
    """Write `build-stamp.json` next to `runtime.wasm`."""
    effective_repo = repo_root if repo_root is not None else DEFAULT_REPO_ROOT
    stamp_file = wasm_stamp_path(out_dir_or_wasm)
    out_dir = stamp_file.parent
    git_state = get_git_tree_state(
        effective_repo, stages=("runtime", "recomp"), git_runner=git_runner
    )

    guest_flag = (
        bool(has_guest_modules)
        if has_guest_modules is not None
        else _detect_has_guest_modules(out_dir)
    )
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "git_head": git_state["git_head"],
        "runtime_tree": git_state["trees"]["runtime"],
        "recomp_tree": git_state["trees"]["recomp"],
        "built_at": built_at or _utc_now_iso(),
        "has_guest_modules": guest_flag,
    }
    if git_state["dirty_digests"]["runtime"] is not None:
        payload["runtime_dirty_digest"] = git_state["dirty_digests"]["runtime"]
    if git_state["dirty_digests"]["recomp"] is not None:
        payload["recomp_dirty_digest"] = git_state["dirty_digests"]["recomp"]
    return _atomic_write_json(stamp_file, payload)


def _load_interstage_extractor(serve_local_path: Path) -> Callable[[Path], bytes] | None:
    global _INTERSTAGE_EXTRACTOR_CACHE
    try:
        key = (str(serve_local_path.resolve()), serve_local_path.stat().st_mtime_ns)
    except OSError:
        return None
    cached_key, cached_fn = _INTERSTAGE_EXTRACTOR_CACHE
    if cached_key == key and cached_fn is not None:
        return cached_fn
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location("_playgta6_serve_local_interstage", serve_local_path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, "extract_interstage_sidecar_bytes", None)
        if not callable(fn):
            return None
    except Exception:
        return None
    _INTERSTAGE_EXTRACTOR_CACHE = (key, fn)
    return fn


def write_interstage_sidecar_if_present(pack_path: Path) -> Path | None:
    """Write `<pack>.interstage.json` next to `pack_path` when `<pack>.reflect.json` exists."""
    reflect_path = Path(f"{pack_path}.reflect.json")
    if not reflect_path.is_file():
        return None
    serve_local_path = DEFAULT_REPO_ROOT / "server" / "serve_local.py"
    if not serve_local_path.is_file():
        return None
    extractor = _load_interstage_extractor(serve_local_path)
    if extractor is None:
        return None
    try:
        data: bytes = extractor(reflect_path)
    except Exception:
        return None
    out_path = Path(f"{pack_path}.interstage.json")
    fd, tmp_str = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=out_path.parent)
    tmp_path = Path(tmp_str)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def merged_source_git_heads(sources: Sequence[Path]) -> list[str]:
    """Translator commits of every entry a merged pack can hold: each source pack's stamp `git_head` and the
    `source_git_heads` it inherited (a delta merged onto an older merge keeps that older merge's entries)."""
    heads: list[str] = []
    for source in sources:
        stamp, _err = _read_stamp_json(shader_pack_stamp_path(Path(source)))
        if not stamp:
            continue
        inherited = stamp.get("source_git_heads")
        for head in [stamp.get("git_head"), *(inherited if isinstance(inherited, list) else [])]:
            sha = _clean_sha(head)
            if sha and sha not in heads:
                heads.append(sha)
    return heads


def write_shader_pack_stamp(
    pack_path: Path,
    repo_root: Path | None = None,
    *,
    manifest_used: bool = False,
    allow_no_manifest: bool = False,
    delta_pack: bool | None = None,
    merged: bool | None = None,
    merged_from: Sequence[Path] = (),
    built_at: str | None = None,
    git_runner: GitRunner | None = None,
) -> Path:
    """Write `<pack>.stamp.json` next to a built `.wgsl.pack` file. `merged_from`: the packs merged into it, whose
    translator commits are recorded as `source_git_heads` (tools/shader_pack_freshness.py checks each)."""
    effective_repo = repo_root if repo_root is not None else DEFAULT_REPO_ROOT
    stamp_file = shader_pack_stamp_path(pack_path)
    git_state = get_git_tree_state(effective_repo, stages=("shaders",), git_runner=git_runner)

    info_flags = _read_shader_build_info_flags(pack_path) if (delta_pack is None or merged is None) else {}
    effective_delta = bool(delta_pack) if delta_pack is not None else bool(info_flags.get("delta_pack", False))
    effective_merged = bool(merged) if merged is not None else bool(info_flags.get("merged", False))

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "git_head": git_state["git_head"],
        "shaders_tree": git_state["trees"]["shaders"],
        "manifest_used": bool(manifest_used),
        "built_at": built_at or _utc_now_iso(),
    }
    if allow_no_manifest:
        payload["allow_no_manifest"] = True
    if effective_delta:
        payload["delta_pack"] = True
    if effective_merged:
        payload["merged"] = True
    source_heads = merged_source_git_heads(merged_from)
    if source_heads:
        payload["source_git_heads"] = source_heads
    if git_state["dirty_digests"]["shaders"] is not None:
        payload["shaders_dirty_digest"] = git_state["dirty_digests"]["shaders"]
    return _atomic_write_json(stamp_file, payload)


def is_real_repo_shader_pack(repo_root: Path, shader_pack_path: Path | None) -> bool:
    """Return True only for a real non-fallback `*.wgsl.pack` > 1 MiB located under `repo_root`."""
    if shader_pack_path is None:
        return False
    name_lower = shader_pack_path.name.lower()
    if not name_lower.endswith(".wgsl.pack") or name_lower == FALLBACK_SHADER_PACK_NAME:
        return False
    if not _is_inside_dir(shader_pack_path, repo_root):
        return False
    try:
        st = shader_pack_path.stat()
    except OSError:
        return False
    if not shader_pack_path.is_file():
        return False
    return st.st_size > SHADER_PACK_REAL_MIN_BYTES


def find_latest_pipeline_dump(repo_root: Path) -> Path | None:
    """Auto-detect the newest `work/pipeline_dump_*` directory under `repo_root`."""
    work_dir = repo_root / "work"
    if not work_dir.is_dir():
        return None
    candidates: list[tuple[int, float, str, Path]] = []
    try:
        for entry in work_dir.iterdir():
            if not entry.is_dir() or not entry.name.lower().startswith("pipeline_dump_"):
                continue
            has_manifest = 1 if (entry / "manifest.json").is_file() else 0
            try:
                mtime = entry.stat().st_mtime
            except OSError:
                mtime = 0.0
            candidates.append((has_manifest, mtime, entry.name, entry))
    except OSError:
        return None
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return candidates[0][3]


def _read_shader_pack_stamp(pack_path: Path) -> tuple[dict[str, Any] | None, str | None]:
    primary_stamp = shader_pack_stamp_path(pack_path)
    shader_stamp, stamp_err = _read_stamp_json(primary_stamp)
    if shader_stamp is None and stamp_err is None:
        alt_stamp = pack_path.with_suffix(SHADER_STAMP_SUFFIX)
        if alt_stamp != primary_stamp:
            shader_stamp, stamp_err = _read_stamp_json(alt_stamp)
    return shader_stamp, stamp_err


def check_wasm_stamp_staleness(
    repo_root: Path,
    out_dir_or_wasm: Path,
    *,
    git_runner: GitRunner | None = None,
) -> dict[str, Any]:
    """Check `<out_dir>/build-stamp.json` against `HEAD:runtime` + `HEAD:recomp` (plus dirty checks).

    Reports `guestManifestPresent`, `sideModulesReady`, and `canReuseSideModules` so callers such
    as `tools/play_local.ps1` can run fast `--reuse-side-modules` incremental runtime relinks.
    All returned fields are strictly sanitized (zero host paths).
    """
    stamp_file = wasm_stamp_path(out_dir_or_wasm)
    out_dir = stamp_file.parent
    runtime_wasm_present = (out_dir / RUNTIME_WASM_FILENAME).is_file()
    runtime_js_present = (out_dir / RUNTIME_JS_FILENAME).is_file()
    manifest_info = _inspect_guest_manifest(out_dir)
    missing_files: list[str] = []
    if not runtime_wasm_present:
        missing_files.append(RUNTIME_WASM_FILENAME)
    if not runtime_js_present:
        missing_files.append(RUNTIME_JS_FILENAME)

    stages: dict[str, dict[str, Any]] = {
        "runtime": _skipped_stage("runtime"),
        "recomp": _skipped_stage("recomp"),
    }
    git_state = get_git_tree_state(
        repo_root, stages=("runtime", "recomp"), git_runner=git_runner
    )
    if git_state["git_available"]:
        wasm_stamp, stamp_err = _read_stamp_json(stamp_file)
        stages["runtime"] = _evaluate_stage(
            stage="runtime",
            repo_root=repo_root,
            stamp=wasm_stamp,
            tree_field="runtime_tree",
            dirty_field="runtime_dirty_digest",
            current_tree=git_state["trees"]["runtime"],
            current_dirty=git_state["dirty_digests"]["runtime"],
            stamp_error=stamp_err,
            git_runner=git_runner,
        )
        stages["recomp"] = _evaluate_stage(
            stage="recomp",
            repo_root=repo_root,
            stamp=wasm_stamp,
            tree_field="recomp_tree",
            dirty_field="recomp_dirty_digest",
            current_tree=git_state["trees"]["recomp"],
            current_dirty=git_state["dirty_digests"]["recomp"],
            stamp_error=stamp_err,
            git_runner=git_runner,
        )
        if wasm_stamp is not None and isinstance(wasm_stamp.get("has_guest_modules"), bool):
            stages["recomp"]["hasGuestModules"] = wasm_stamp["has_guest_modules"]
        else:
            stages["recomp"]["hasGuestModules"] = _detect_has_guest_modules(out_dir)
    else:
        stages["recomp"]["hasGuestModules"] = _detect_has_guest_modules(out_dir)

    can_reuse_side = bool(manifest_info["present"] and stages["recomp"]["status"] != "stale")

    if missing_files:
        return {
            "checked": True,
            "gitAvailable": bool(git_state["git_available"]),
            "gitHead": git_state["git_head"],
            "ok": False,
            "stale": True,
            "status": "missing",
            "staleStages": ["runtime"],
            "missingFiles": missing_files,
            "runtimeWasmPresent": runtime_wasm_present,
            "runtimeJsPresent": runtime_js_present,
            "guestManifestPresent": bool(manifest_info["present"]),
            "sideModulesReady": bool(manifest_info["side_modules_ready"]),
            "sideModulesFingerprint": manifest_info["fingerprint"],
            "canReuseSideModules": can_reuse_side,
            "stages": stages,
            "warning": (
                f"Missing Wasm build artifact(s): {', '.join(missing_files)}. "
                r"Rebuild with .\tools\play_local.ps1."
            ),
        }

    if not git_state["git_available"]:
        return {
            "checked": False,
            "gitAvailable": False,
            "gitHead": None,
            "ok": True,
            "stale": False,
            "status": "skipped",
            "staleStages": [],
            "missingFiles": [],
            "runtimeWasmPresent": runtime_wasm_present,
            "runtimeJsPresent": runtime_js_present,
            "guestManifestPresent": bool(manifest_info["present"]),
            "sideModulesReady": bool(manifest_info["side_modules_ready"]),
            "sideModulesFingerprint": manifest_info["fingerprint"],
            "canReuseSideModules": can_reuse_side,
            "stages": stages,
            "warning": None,
        }

    stale_stages = [
        name
        for name in ("runtime", "recomp")
        if stages[name]["checked"] and stages[name]["status"] in ("stale", "unstamped")
    ]
    checked_any = any(bool(stages[name]["checked"]) for name in ("runtime", "recomp"))
    if not checked_any:
        overall_status = "skipped"
    elif not stale_stages:
        overall_status = "fresh"
    elif any(stages[name]["status"] == "stale" for name in stale_stages):
        overall_status = "stale"
    else:
        overall_status = "unstamped"

    warning: str | None = None
    if stale_stages:
        details = "; ".join(_describe_stage_brief(name, stages[name]) for name in stale_stages)
        warning = (
            f"Stale or unstamped Wasm build ({details}). "
            r"Rebuild with .\tools\play_local.ps1."
        )

    return {
        "checked": checked_any,
        "gitAvailable": True,
        "gitHead": git_state["git_head"],
        "ok": len(stale_stages) == 0,
        "stale": len(stale_stages) > 0,
        "status": overall_status,
        "staleStages": stale_stages,
        "missingFiles": [],
        "runtimeWasmPresent": runtime_wasm_present,
        "runtimeJsPresent": runtime_js_present,
        "guestManifestPresent": bool(manifest_info["present"]),
        "sideModulesReady": bool(manifest_info["side_modules_ready"]),
        "sideModulesFingerprint": manifest_info["fingerprint"],
        "canReuseSideModules": can_reuse_side,
        "stages": stages,
        "warning": warning,
    }


def _legacy_reflect_stale_reason(version: int) -> str:
    return (
        f"legacy v{version} reflect.json "
        "(missing mesh_output / FSSM inter-stage reflection; rebuild with current pack-rdna2)"
    )


def _parse_top_level_json_int_field(text: str, field_name: str) -> int | None:
    """Parse a top-level integer field from a JSON object prefix without full JSON parsing."""
    n = len(text)
    i = 0
    while i < n and text[i] in " \t\r\n":
        i += 1
    if i >= n or text[i] != "{":
        return None
    depth = 1
    i += 1
    while i < n and depth > 0:
        ch = text[i]
        if ch == '"':
            start = i + 1
            i += 1
            escaped = False
            while i < n:
                c = text[i]
                if escaped:
                    escaped = False
                elif c == "\\":
                    escaped = True
                elif c == '"':
                    break
                i += 1
            if i >= n:
                return None
            raw_str = text[start:i]
            i += 1
            if depth == 1:
                j = i
                while j < n and text[j] in " \t\r\n":
                    j += 1
                if j < n and text[j] == ":":
                    k = j + 1
                    while k < n and text[k] in " \t\r\n":
                        k += 1
                    if raw_str == field_name:
                        m = _JSON_INT_TOKEN_RE.match(text, k)
                        return int(m.group(1)) if m is not None else None
                    i = k
                    continue
        elif ch in "{[":
            depth += 1
            i += 1
        elif ch in "}]":
            depth -= 1
            i += 1
        else:
            i += 1
    return None


def peek_reflect_sidecar_version(pack_path: Path) -> int | None:
    """Inspect only the first 512 bytes of `<pack>.reflect.json` for its top-level integer `"version"`."""
    reflect_path = Path(f"{pack_path}{REFLECT_SIDECAR_SUFFIX}")
    if not reflect_path.is_file():
        return None
    try:
        with reflect_path.open("rb") as fh:
            head = fh.read(_REFLECT_HEADER_PEEK_BYTES)
    except OSError:
        return None
    text = head.decode("utf-8-sig", errors="replace")
    return _parse_top_level_json_int_field(text, "version")


def _apply_shader_pack_guards(
    stage: dict[str, Any],
    pack_path: Path,
    shader_stamp: Mapping[str, Any] | None,
    *,
    allow_no_manifest: bool = False,
) -> list[str]:
    """Apply fast O(1) shader-pack freshness guards (no-manifest real pack & legacy <v3 reflect.json)."""
    guard_reasons: list[str] = []
    try:
        pack_size = pack_path.stat().st_size
    except OSError:
        pack_size = 0
    is_real_size = pack_size > SHADER_PACK_REAL_MIN_BYTES
    manifest_opt_out = bool(allow_no_manifest) or (
        shader_stamp is not None and shader_stamp.get("allow_no_manifest") is True
    )
    if (
        is_real_size
        and shader_stamp is not None
        and shader_stamp.get("manifest_used") is False
        and not manifest_opt_out
    ):
        guard_reasons.append(_NO_MANIFEST_STALE_REASON)

    reflect_version = peek_reflect_sidecar_version(pack_path)
    if reflect_version is not None:
        stage["reflectVersion"] = reflect_version
        if reflect_version < MIN_REFLECT_SIDECAR_VERSION:
            guard_reasons.append(_legacy_reflect_stale_reason(reflect_version))

    if guard_reasons:
        stage["staleReasons"] = list(guard_reasons)
        stage["checked"] = True
        if stage.get("status") not in ("stale", "unstamped"):
            stage["status"] = "stale"
    return guard_reasons


def _evaluate_shader_stage(
    *,
    repo_root: Path,
    pack_path: Path,
    current_tree: str | None,
    current_dirty: str | None,
    allow_no_manifest: bool = False,
    git_runner: GitRunner | None = None,
) -> dict[str, Any]:
    shader_stamp, stamp_err = _read_shader_pack_stamp(pack_path)
    stage = _evaluate_stage(
        stage="shaders",
        repo_root=repo_root,
        stamp=shader_stamp,
        tree_field="shaders_tree",
        dirty_field="shaders_dirty_digest",
        current_tree=current_tree,
        current_dirty=current_dirty,
        stamp_error=stamp_err,
        git_runner=git_runner,
    )
    stage["packName"] = pack_path.name
    if shader_stamp is not None:
        if isinstance(shader_stamp.get("manifest_used"), bool):
            stage["manifestUsed"] = shader_stamp["manifest_used"]
        if isinstance(shader_stamp.get("delta_pack"), bool):
            stage["deltaPack"] = shader_stamp["delta_pack"]
        if isinstance(shader_stamp.get("merged"), bool):
            stage["merged"] = shader_stamp["merged"]
    _apply_shader_pack_guards(
        stage,
        pack_path,
        shader_stamp,
        allow_no_manifest=allow_no_manifest,
    )
    return stage


def check_shader_pack_staleness(
    repo_root: Path,
    pack_path: Path,
    *,
    allow_no_manifest: bool = False,
    git_runner: GitRunner | None = None,
) -> dict[str, Any]:
    """Check one explicit shader pack's `<pack>.stamp.json` against `HEAD:shaders` (plus dirty check).

    Also enforces O(1) guards for real packs (> 1 MiB) built without `--manifest` and legacy
    `<pack>.reflect.json` sidecars with top-level `"version" < 3`.
    Skips `fallback.wgsl.pack` and degrades gracefully outside git repos.
    """
    if pack_path.name.lower() == FALLBACK_SHADER_PACK_NAME:
        stage = _skipped_stage("shaders")
        stage["packName"] = pack_path.name
        return {
            "checked": False,
            "gitAvailable": None,
            "gitHead": None,
            "ok": True,
            "stale": False,
            "status": "skipped",
            "stage": stage,
            "warning": None,
            "autoPipelineDump": None,
        }

    auto_dump = find_latest_pipeline_dump(repo_root)
    if not pack_path.is_file():
        stage = _skipped_stage("shaders")
        stage["packName"] = pack_path.name
        return {
            "checked": False,
            "gitAvailable": None,
            "gitHead": None,
            "ok": False,
            "stale": True,
            "status": "missing",
            "stage": stage,
            "warning": (
                f"Shader pack '{pack_path.name}' not found. "
                r"Build one with .\tools\build_shader_pack.ps1."
            ),
            "autoPipelineDump": str(auto_dump) if auto_dump is not None else None,
        }

    git_state = get_git_tree_state(repo_root, stages=("shaders",), git_runner=git_runner)
    if not git_state["git_available"]:
        stage = _skipped_stage("shaders")
        stage["packName"] = pack_path.name
        return {
            "checked": False,
            "gitAvailable": False,
            "gitHead": None,
            "ok": True,
            "stale": False,
            "status": "skipped",
            "stage": stage,
            "warning": None,
            "autoPipelineDump": str(auto_dump) if auto_dump is not None else None,
        }

    stage = _evaluate_shader_stage(
        repo_root=repo_root,
        pack_path=pack_path,
        current_tree=git_state["trees"]["shaders"],
        current_dirty=git_state["dirty_digests"]["shaders"],
        allow_no_manifest=allow_no_manifest,
        git_runner=git_runner,
    )

    is_stale = bool(stage["checked"] and stage["status"] in ("stale", "unstamped"))
    warning: str | None = None
    if is_stale:
        detail = _describe_stage_brief("shaders", stage)
        warning = (
            f"Stale or unstamped shader pack '{pack_path.name}' ({detail}). "
            r"Rebuild with .\tools\build_shader_pack.ps1."
        )
    return {
        "checked": bool(stage["checked"]),
        "gitAvailable": True,
        "gitHead": git_state["git_head"],
        "ok": not is_stale,
        "stale": is_stale,
        "status": stage["status"],
        "stage": stage,
        "warning": warning,
        "autoPipelineDump": str(auto_dump) if auto_dump is not None else None,
    }


def _skipped_stage(stage: str) -> dict[str, Any]:
    meta = STAGE_METADATA[stage]
    out: dict[str, Any] = {
        "checked": False,
        "status": "skipped",
        "commitsBehind": None,
        "dirty": False,
        "stampGitHead": None,
        "stampTree": None,
        "currentTree": None,
        "builtAt": None,
        "estimatedRebuildCost": meta["estimated_cost"],
        "rebuildCommand": meta["rebuild_command"],
    }
    if stage == "recomp":
        out["hasGuestModules"] = None
    if stage == "shaders":
        out["manifestUsed"] = None
        out["packName"] = None
    return out


def _evaluate_stage(
    *,
    stage: str,
    repo_root: Path,
    stamp: dict[str, Any] | None,
    tree_field: str,
    dirty_field: str,
    current_tree: str | None,
    current_dirty: str | None,
    stamp_error: str | None = None,
    git_runner: GitRunner | None = None,
) -> dict[str, Any]:
    meta = STAGE_METADATA[stage]
    info = _skipped_stage(stage)
    info["currentTree"] = current_tree
    if current_tree is None:
        # Repo does not contain this directory in git HEAD (e.g. minimal test repo).
        return info

    info["checked"] = True
    if stamp is None:
        info["status"] = "unstamped"
        info["dirty"] = current_dirty is not None
        if stamp_error:
            info["stampError"] = stamp_error
        return info

    stamp_head = _clean_sha(stamp.get("git_head"))
    stamp_tree = _clean_sha(stamp.get(tree_field))
    stamp_dirty = stamp.get(dirty_field) if isinstance(stamp.get(dirty_field), str) else None
    built_at = stamp.get("built_at") if isinstance(stamp.get("built_at"), str) else None

    info["stampGitHead"] = stamp_head
    info["stampTree"] = stamp_tree
    info["builtAt"] = built_at

    if stamp_tree is None:
        info["status"] = "unstamped"
        info["dirty"] = current_dirty is not None
        info["stampError"] = f"missing {tree_field}"
        return info

    tree_matches = stamp_tree == current_tree
    dirty_matches = stamp_dirty == current_dirty
    if tree_matches and dirty_matches:
        info["status"] = "fresh"
        info["commitsBehind"] = 0
        info["dirty"] = False
        return info

    commits_behind = (
        0
        if tree_matches
        else _count_commits_behind(repo_root, stamp_head, meta["dir"], git_runner=git_runner)
    )
    info["status"] = "stale"
    info["commitsBehind"] = commits_behind
    info["dirty"] = not dirty_matches and (current_dirty is not None or stamp_dirty is not None)
    return info


def _describe_stage_brief(stage: str, stage_info: Mapping[str, Any]) -> str:
    status = stage_info.get("status")
    extra_reasons = [
        r for r in (stage_info.get("staleReasons") or ()) if isinstance(r, str) and r
    ]
    if status == "unstamped":
        stamp_error = stage_info.get("stampError")
        parts_u: list[str] = []
        if isinstance(stamp_error, str) and stamp_error:
            parts_u.append(f"unstamped: {stamp_error}")
        else:
            parts_u.append("unstamped")
        parts_u.extend(extra_reasons)
        return f"{stage} ({'; '.join(parts_u)})"
    commits = stage_info.get("commitsBehind")
    dirty = bool(stage_info.get("dirty"))
    parts: list[str] = []
    if isinstance(commits, int) and commits > 0:
        noun = "commit" if commits == 1 else "commits"
        parts.append(f"{commits} {noun} behind")
    elif stage_info.get("stampTree") != stage_info.get("currentTree"):
        parts.append("tree mismatch")
    if dirty:
        parts.append("uncommitted changes")
    parts.extend(extra_reasons)
    if not parts:
        detail = "stale"
    elif extra_reasons and len(parts) > 1:
        detail = "; ".join(parts)
    else:
        detail = ", ".join(parts)
    return f"{stage} ({detail})"


def check_repo_artifacts_staleness(
    repo_root: Path,
    web_dir: Path | None,
    shader_pack_path: Path | None = None,
    *,
    allow_no_manifest: bool = False,
    git_runner: GitRunner | None = None,
) -> dict[str, Any]:
    """Check staleness of repo-local `web/dist/runtime.wasm` and real shader packs (> 1 MiB).

    Never blocks synthetic temp directories, missing artifacts, tiny `fallback.wgsl.pack`,
    or non-git workspaces. All returned fields are strictly sanitized (zero host paths).
    """
    stages: dict[str, dict[str, Any]] = {
        "runtime": _skipped_stage("runtime"),
        "recomp": _skipped_stage("recomp"),
        "shaders": _skipped_stage("shaders"),
    }

    check_wasm = False
    wasm_path: Path | None = None
    if web_dir is not None and _is_inside_dir(web_dir, repo_root):
        candidate_wasm = web_dir / "dist" / RUNTIME_WASM_FILENAME
        if candidate_wasm.is_file():
            check_wasm = True
            wasm_path = candidate_wasm

    check_shaders = is_real_repo_shader_pack(repo_root, shader_pack_path)

    if not check_wasm and not check_shaders:
        return {
            "checked": False,
            "gitAvailable": None,
            "gitHead": None,
            "ok": True,
            "hasStale": False,
            "staleStages": [],
            "stages": stages,
            "wasmStaleWarning": None,
            "shaderPackStaleWarning": None,
        }

    needed_stages: list[str] = []
    if check_wasm:
        needed_stages.extend(("runtime", "recomp"))
    if check_shaders:
        needed_stages.append("shaders")

    git_state = get_git_tree_state(repo_root, stages=needed_stages, git_runner=git_runner)
    if not git_state["git_available"]:
        return {
            "checked": False,
            "gitAvailable": False,
            "gitHead": None,
            "ok": True,
            "hasStale": False,
            "staleStages": [],
            "stages": stages,
            "wasmStaleWarning": None,
            "shaderPackStaleWarning": None,
        }

    if check_wasm and wasm_path is not None:
        wasm_stamp, wasm_stamp_err = _read_stamp_json(wasm_stamp_path(wasm_path))
        stages["runtime"] = _evaluate_stage(
            stage="runtime",
            repo_root=repo_root,
            stamp=wasm_stamp,
            tree_field="runtime_tree",
            dirty_field="runtime_dirty_digest",
            current_tree=git_state["trees"]["runtime"],
            current_dirty=git_state["dirty_digests"]["runtime"],
            stamp_error=wasm_stamp_err,
            git_runner=git_runner,
        )
        stages["recomp"] = _evaluate_stage(
            stage="recomp",
            repo_root=repo_root,
            stamp=wasm_stamp,
            tree_field="recomp_tree",
            dirty_field="recomp_dirty_digest",
            current_tree=git_state["trees"]["recomp"],
            current_dirty=git_state["dirty_digests"]["recomp"],
            stamp_error=wasm_stamp_err,
            git_runner=git_runner,
        )
        if wasm_stamp is not None and isinstance(wasm_stamp.get("has_guest_modules"), bool):
            stages["recomp"]["hasGuestModules"] = wasm_stamp["has_guest_modules"]
        else:
            stages["recomp"]["hasGuestModules"] = _detect_has_guest_modules(wasm_path.parent)

    if check_shaders and shader_pack_path is not None:
        stages["shaders"] = _evaluate_shader_stage(
            repo_root=repo_root,
            pack_path=shader_pack_path,
            current_tree=git_state["trees"]["shaders"],
            current_dirty=git_state["dirty_digests"]["shaders"],
            allow_no_manifest=allow_no_manifest,
            git_runner=git_runner,
        )

    checked_any = any(bool(info["checked"]) for info in stages.values())
    stale_stages = [
        name
        for name in ("runtime", "recomp", "shaders")
        if stages[name]["checked"] and stages[name]["status"] in ("stale", "unstamped")
    ]

    wasm_bad = [name for name in ("runtime", "recomp") if name in stale_stages]
    wasm_warning: str | None = None
    if wasm_bad:
        details = "; ".join(_describe_stage_brief(name, stages[name]) for name in wasm_bad)
        wasm_warning = (
            f"Stale or unstamped Wasm build ({details}). "
            r"Rebuild with .\tools\play_local.ps1."
        )

    shader_warning: str | None = None
    if "shaders" in stale_stages:
        pack_label = stages["shaders"].get("packName") or "shader pack"
        detail = _describe_stage_brief("shaders", stages["shaders"])
        shader_warning = (
            f"Stale or unstamped shader pack '{pack_label}' ({detail}). "
            r"Rebuild with .\tools\build_shader_pack.ps1."
        )

    return {
        "checked": checked_any,
        "gitAvailable": True,
        "gitHead": git_state["git_head"],
        "ok": len(stale_stages) == 0,
        "hasStale": len(stale_stages) > 0,
        "staleStages": stale_stages,
        "stages": stages,
        "wasmStaleWarning": wasm_warning,
        "shaderPackStaleWarning": shader_warning,
    }


def format_staleness_error(report: Mapping[str, Any]) -> str:
    """Format a crisp, actionable startup error message for stale/unstamped local artifacts."""
    stale_stages = list(report.get("staleStages") or [])
    stages = report.get("stages") or {}
    lines = [
        "[stale-artifacts] Refusing to start local dev server against stale or unstamped build artifacts:",
    ]
    commands: list[str] = []
    for name in stale_stages:
        info = stages.get(name) or {}
        brief = _describe_stage_brief(name, info)
        cost = info.get("estimatedRebuildCost") or ""
        cmd = info.get("rebuildCommand") or ""
        cost_suffix = f" [cost: {cost}]" if cost else ""
        if name == "shaders" and info.get("packName"):
            lines.append(f"  - {brief} (pack: {info['packName']}){cost_suffix}")
        else:
            lines.append(f"  - {brief}{cost_suffix}")
        if cmd and cmd not in commands:
            commands.append(cmd)

    if commands:
        lines.append("Rebuild fresh artifacts with:")
        for cmd in commands:
            lines.append(f"  {cmd}")
    lines.append(
        "If you are intentionally iterating on pure web/ UI without rebuilding Wasm or shaders, "
        "pass --allow-stale explicitly."
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Write or check git-tree build stamps for local Wasm and shader pack artifacts."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_wasm = sub.add_parser("write-wasm-stamp", help="Write build-stamp.json next to runtime.wasm.")
    p_wasm.add_argument("--out-dir", type=Path, required=True, help="Directory containing runtime.wasm.")
    p_wasm.add_argument("--repo", type=Path, default=DEFAULT_REPO_ROOT, help="Repository root.")
    guest_group = p_wasm.add_mutually_exclusive_group()
    guest_group.add_argument("--has-guest-modules", action="store_true", default=None)
    guest_group.add_argument("--no-guest-modules", action="store_true", default=False)

    p_shader = sub.add_parser(
        "write-shader-stamp", help="Write <pack>.stamp.json next to a built .wgsl.pack."
    )
    p_shader.add_argument("--pack", type=Path, required=True, help="Path to the .wgsl.pack file.")
    p_shader.add_argument("--repo", type=Path, default=DEFAULT_REPO_ROOT, help="Repository root.")
    p_shader.add_argument(
        "--manifest-used",
        action="store_true",
        help="Record that pack-rdna2 was run with a dump manifest.json.",
    )
    p_shader.add_argument(
        "--allow-no-manifest",
        action="store_true",
        help="Explicitly opt out of the no-manifest freshness guard in the written stamp.",
    )
    p_shader.add_argument(
        "--delta-pack",
        action="store_true",
        default=None,
        help="Record that the pack was built via a delta allowlist (-FromReport / --only-hashes-file).",
    )
    p_shader.add_argument(
        "--merged-from",
        type=Path,
        nargs="+",
        default=[],
        help="Packs merged into --pack: their translator commits are recorded as source_git_heads.",
    )
    p_shader.add_argument(
        "--emit-interstage",
        action="store_true",
        help="Also generate <pack>.interstage.json from <pack>.reflect.json when present.",
    )

    p_check = sub.add_parser("check", help="Check repo-local Wasm and shader pack staleness.")
    p_check.add_argument("--repo", type=Path, default=DEFAULT_REPO_ROOT, help="Repository root.")
    p_check.add_argument("--web-dir", type=Path, default=None, help="Web directory (default: <repo>/web).")
    p_check.add_argument("--shader-pack", type=Path, default=None, help="Shader pack path to check.")
    p_check.add_argument(
        "--allow-no-manifest",
        action="store_true",
        help="Opt out of flagging real (>1 MiB) shader packs stamped with manifest_used=false.",
    )
    p_check.add_argument("--json", action="store_true", help="Emit structured JSON report.")

    p_check_wasm = sub.add_parser(
        "check-wasm-stamp",
        help="Check <out-dir>/build-stamp.json against HEAD:runtime and HEAD:recomp.",
    )
    p_check_wasm.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory containing runtime.wasm and build-stamp.json (default: <repo>/web/dist).",
    )
    p_check_wasm.add_argument("--repo", type=Path, default=DEFAULT_REPO_ROOT, help="Repository root.")
    p_check_wasm.add_argument("--json", action="store_true", help="Emit structured JSON report.")

    for shader_check_cmd in ("check-shader-stamp", "check-shader-pack"):
        p_check_shader = sub.add_parser(
            shader_check_cmd,
            help="Check an explicit shader pack's <pack>.stamp.json against HEAD:shaders.",
        )
        p_check_shader.add_argument("--pack", type=Path, required=True, help="Path to the .wgsl.pack file.")
        p_check_shader.add_argument("--repo", type=Path, default=DEFAULT_REPO_ROOT, help="Repository root.")
        p_check_shader.add_argument(
            "--allow-no-manifest",
            action="store_true",
            help="Opt out of flagging real (>1 MiB) shader packs stamped with manifest_used=false.",
        )
        p_check_shader.add_argument("--json", action="store_true", help="Emit structured JSON report.")

    args = parser.parse_args(argv)

    if args.command == "write-wasm-stamp":
        has_guest: bool | None = None
        if args.has_guest_modules:
            has_guest = True
        elif args.no_guest_modules:
            has_guest = False
        out = write_wasm_stamp(args.out_dir, repo_root=args.repo, has_guest_modules=has_guest)
        print(f"[stamp] wrote {out.name}")
        return 0

    if args.command == "write-shader-stamp":
        out = write_shader_pack_stamp(
            args.pack,
            repo_root=args.repo,
            manifest_used=bool(args.manifest_used),
            allow_no_manifest=bool(args.allow_no_manifest),
            delta_pack=args.delta_pack,
            merged_from=args.merged_from,
        )
        print(f"[stamp] wrote {out.name}")
        if args.emit_interstage:
            interstage = write_interstage_sidecar_if_present(args.pack)
            if interstage is not None:
                print(f"[stamp] wrote {interstage.name}")
        return 0

    if args.command == "check":
        web_dir = args.web_dir if args.web_dir is not None else (args.repo / "web")
        report = check_repo_artifacts_staleness(
            args.repo,
            web_dir,
            args.shader_pack,
            allow_no_manifest=bool(args.allow_no_manifest),
        )
        if args.json:
            print(json.dumps(report, indent=2))
        elif report["hasStale"]:
            print(format_staleness_error(report), file=sys.stderr)
        else:
            print("[stamp] all checked local artifacts are fresh")
        return 1 if report["hasStale"] else 0

    if args.command == "check-wasm-stamp":
        out_dir = args.out_dir if args.out_dir is not None else (args.repo / "web" / "dist")
        report = check_wasm_stamp_staleness(args.repo, out_dir)
        if args.json:
            print(json.dumps(report, indent=2))
        elif report["stale"]:
            print(report["warning"] or "[stamp] Wasm build is stale", file=sys.stderr)
        else:
            print(f"[stamp] Wasm build in '{out_dir.name}' is {report['status']}")
        return 1 if report["stale"] else 0

    if args.command in ("check-shader-stamp", "check-shader-pack"):
        report = check_shader_pack_staleness(
            args.repo,
            args.pack,
            allow_no_manifest=bool(args.allow_no_manifest),
        )
        if args.json:
            print(json.dumps(report, indent=2))
        elif report["stale"]:
            print(report["warning"] or "[stamp] shader pack is stale", file=sys.stderr)
        else:
            print(f"[stamp] shader pack '{args.pack.name}' is {report['status']}")
        return 1 if report["stale"] else 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
