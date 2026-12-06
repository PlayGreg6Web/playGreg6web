"""Link output cache, reusable side-module fingerprinting/validation, and stale cleanup."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

from .constants import (
    BUILD_MANIFEST_FILE,
    GUEST_MANIFEST_FILE,
    LINK_CACHE_DIR_NAME,
    LINK_CACHE_KEEP_PER_LABEL,
    PROGRAM_MANIFEST_FILE,
    SIDE_EXPORTS_RESPONSE_FILE_TEMPLATE,
    SIDE_MODULES_FINGERPRINT_VERSION,
    SIDE_MODULE_NAME_TEMPLATE,
    SIDE_RESPONSE_FILE_TEMPLATE,
    WASM_MAGIC,
    _SIDE_MODULE_FILENAME_RE,
)
from .models import (
    SideModuleResult,
    UnitBuildResult,
)
from .toolchain import (
    _object_bytes,
    _resolved_path_key,
    _stat_file_size,
    _tool_label,
)
from .discovery import _sanitize_guest_module_name
from .link_plan import check_side_module_not_empty


def cleanup_stale_side_modules(
    output_dir: Path,
    active_side_names: Sequence[str],
    *,
    dry_run: bool = False,
) -> list[str]:
    """Remove (or report in dry-run) stale `guest_part_<N>.wasm` files not in `active_side_names`.

    Scans top-level entries in `output_dir` matching `_SIDE_MODULE_FILENAME_RE` (only files
    or symlinks, never directories, never `runtime.wasm` or unrelated `.wasm` files).
    Returns stale filenames sorted naturally by part index.
    """
    if not output_dir.is_dir():
        return []
    active = set(active_side_names)
    stale: list[tuple[int, str, Path]] = []
    try:
        entries = list(output_dir.iterdir())
    except OSError:
        return []
    for entry in entries:
        match = _SIDE_MODULE_FILENAME_RE.match(entry.name)
        if match is None or entry.name in active:
            continue
        is_link = entry.is_symlink()
        if not is_link and not entry.is_file():
            continue
        if entry.is_dir() and not is_link:
            continue
        stale.append((int(match.group(1)), entry.name, entry))
    stale.sort(key=lambda item: (item[0], item[1]))
    removed: list[str] = []
    for _, name, path in stale:
        if not dry_run:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                continue
        removed.append(name)
    return removed

def _file_sha256_hex(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()

def link_cache_key(
    label: str,
    *,
    linker: Path | None,
    flags: Sequence[str],
    objects: Sequence[Path],
    content_hashed_files: Sequence[Path] = (),
    extra_text: str = "",
    object_sizes: Mapping[Path, int] | None = None,
) -> str:
    """Content key for one link step.

    Compiled objects are named `<stem>-<key16>.o` after their own content key, so name + size
    identify them without re-reading hundreds of MiB; archives and loose inputs are hashed.
    The toolchain is identified by the linker's size/mtime plus its `emscripten-version.txt`.
    """
    digest = hashlib.sha256()
    digest.update(f"playgta6-link-cache-v1:{label}".encode("utf-8"))
    digest.update(b"\0")
    if linker is not None:
        try:
            st = linker.stat()
            digest.update(f"{linker.name}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
        except OSError:
            digest.update(b"linker-missing")
        for version_file in (
            linker.parent / "emscripten-version.txt",
            linker.parent.parent / "emscripten" / "emscripten-version.txt",
        ):
            try:
                digest.update(version_file.read_bytes())
                break
            except OSError:
                continue
    digest.update(b"\0")
    for flag in flags:
        digest.update(flag.encode("utf-8"))
        digest.update(b"\0")
    digest.update(b"objects\0")
    for obj in objects:
        known_size = object_sizes.get(obj) if object_sizes is not None else None
        if known_size is not None:
            size = known_size
        else:
            try:
                size = obj.stat().st_size
            except OSError:
                size = -1
        digest.update(f"{obj.name}:{size}".encode("utf-8"))
        digest.update(b"\0")
    digest.update(b"files\0")
    for path in content_hashed_files:
        try:
            digest.update(f"{path.name}:{_file_sha256_hex(path)}".encode("utf-8"))
        except OSError:
            digest.update(f"{path.name}:missing".encode("utf-8"))
        digest.update(b"\0")
    digest.update(extra_text.encode("utf-8"))
    return digest.hexdigest()

def _link_cache_entry(cache_root: Path, label: str, key: str, suffix: str) -> Path:
    return cache_root / LINK_CACHE_DIR_NAME / f"{label}-{key[:32]}{suffix}"

def _same_file(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False

def restore_cached_link_output(cached: Path, dest: Path, *, hardlink: bool) -> bool:
    """Make `dest` identical to `cached` (hard link when allowed, else copy). False on miss."""
    if not cached.is_file():
        return False
    if dest.is_file() and hardlink and _same_file(cached, dest):
        return True
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            dest.unlink()
        if hardlink:
            try:
                os.link(cached, dest)
                return True
            except OSError:
                pass
        shutil.copyfile(cached, dest)
        return True
    except OSError:
        return False

def store_link_output(cached: Path, produced: Path, *, hardlink: bool) -> None:
    """Publish a freshly linked output into the link cache (best effort)."""
    try:
        cached.parent.mkdir(parents=True, exist_ok=True)
        if cached.exists():
            cached.unlink()
        if hardlink:
            try:
                os.link(produced, cached)
                return
            except OSError:
                pass
        shutil.copyfile(produced, cached)
    except OSError:
        pass

def prune_link_cache(cache_root: Path, label: str, *, keep: int = LINK_CACHE_KEEP_PER_LABEL) -> None:
    """Keep only the newest `keep` cached outputs for `label` (parts are hundreds of MiB each)."""
    directory = cache_root / LINK_CACHE_DIR_NAME
    try:
        entries = [
            p for p in directory.iterdir() if p.is_file() and p.name.startswith(f"{label}-")
        ]
        entries.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
        for old in entries[keep:]:
            old.unlink()
    except OSError:
        pass

def _toolchain_version_token(linker: Path | None) -> str:
    """Return a stable Emscripten toolchain version token independent of binary mtime.

    Reads `emscripten-version.txt` alongside `linker` (or in `../emscripten/`). Never
    hashes `st_mtime_ns` so reinstalling the same Emscripten version or touching `em++`
    does not invalidate reusable `guest_part_*.wasm` side modules.
    """
    if linker is None:
        return "linker-missing"
    tool_name = _tool_label(linker.name)
    for version_file in (
        linker.parent / "emscripten-version.txt",
        linker.parent.parent / "emscripten" / "emscripten-version.txt",
    ):
        try:
            version_text = version_file.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if version_text:
            return f"{tool_name}:ver:{version_text}"
    if linker.is_file():
        return f"{tool_name}:unversioned"
    return f"{tool_name}:missing"

def compute_side_modules_source_fingerprint(
    *,
    linker: Path | None,
    side_link_flags: Sequence[str],
    indirect_dispatch: str,
    split_modules: int,
    split_strategy: str,
    max_side_module_mib: int,
    side_module_mode: int,
    collapse_single_side_module: bool,
    guest_dll_modules: Sequence[str],
    source_root: Path,
    manifest_path: Path | None,
    manifest_required_exports: Sequence[str],
    side_shard_keys: Sequence[tuple[str, str]],
    registration_keys: Sequence[tuple[str, str]],
    non_shard_guest_keys: Sequence[tuple[str, str]],
    extra_objects: Sequence[Path],
) -> str:
    """Compute a source-level fingerprint covering every input that affects `guest_part_*.wasm`.

    Computable BEFORE compiling any `.ll` shard: hashes the Emscripten version string (not
    binary mtime), split configuration, side-module link flags, `program-manifest.json` /
    `build-manifest.json`, required cross-exports, guest DLL list, `.ll` shard & registration
    content/flag cache keys (via `KeyStampCache`), non-boot guest C/C++ cache keys, and any
    extra `.o` inputs. Deliberately excludes `--runtime-lib` (`libplaygta6_core.a`), `boot`
    C++ units (`runtime/main.cpp`, `runtime/wasm_boot.cpp`), and compiled `.o` byte sizes so
    `--reuse-side-modules` works even on a completely cold `.o` cache.
    """
    digest = hashlib.sha256()
    digest.update(SIDE_MODULES_FINGERPRINT_VERSION.encode("utf-8"))
    digest.update(b"\0")
    digest.update(_toolchain_version_token(linker).encode("utf-8"))
    digest.update(b"\0")

    digest.update(
        (
            f"dispatch={indirect_dispatch}\0"
            f"split={split_modules}\0"
            f"strategy={split_strategy}\0"
            f"max_mib={max_side_module_mib}\0"
            f"mode={side_module_mode}\0"
            f"collapse={int(bool(collapse_single_side_module))}\0"
        ).encode("utf-8")
    )
    for flag in side_link_flags:
        digest.update(flag.encode("utf-8"))
        digest.update(b"\0")

    digest.update(b"dlls\0")
    for mod in guest_dll_modules:
        digest.update(str(mod).encode("utf-8"))
        digest.update(b"\0")

    digest.update(b"manifests\0")
    manifest_candidates: list[Path] = []
    if manifest_path is not None and manifest_path.is_file():
        manifest_candidates.append(manifest_path)
    for default_name in (PROGRAM_MANIFEST_FILE, BUILD_MANIFEST_FILE):
        cand = source_root / default_name
        if cand.is_file() and all(_resolved_path_key(cand) != _resolved_path_key(p) for p in manifest_candidates):
            manifest_candidates.append(cand)
    for mpath in manifest_candidates:
        try:
            digest.update(f"{mpath.name}:{_file_sha256_hex(mpath)}".encode("utf-8"))
        except OSError:
            digest.update(f"{mpath.name}:missing".encode("utf-8"))
        digest.update(b"\0")

    digest.update(b"required_exports\0")
    for sym in sorted(set(manifest_required_exports)):
        digest.update(sym.encode("utf-8"))
        digest.update(b"\0")

    digest.update(b"side_shards\0")
    for unit_id, cache_key in sorted(side_shard_keys):
        digest.update(f"{unit_id}:{cache_key}\0".encode("utf-8"))

    digest.update(b"registration\0")
    for unit_id, cache_key in sorted(registration_keys):
        digest.update(f"{unit_id}:{cache_key}\0".encode("utf-8"))

    digest.update(b"guest_non_shard\0")
    for unit_id, cache_key in sorted(non_shard_guest_keys):
        digest.update(f"{unit_id}:{cache_key}\0".encode("utf-8"))

    digest.update(b"extra_objects\0")
    for extra in extra_objects:
        if extra.suffix.lower() != ".o":
            continue
        try:
            digest.update(f"{extra.name}:{_file_sha256_hex(extra)}".encode("utf-8"))
        except OSError:
            digest.update(f"{extra.name}:missing".encode("utf-8"))
        digest.update(b"\0")

    return digest.hexdigest()

def compute_side_modules_fingerprint(
    *,
    linker: Path | None,
    side_link_flags: Sequence[str],
    indirect_dispatch: str,
    split_modules: int,
    split_strategy: str,
    max_side_module_mib: int,
    side_module_mode: int,
    collapse_single_side_module: bool,
    guest_dll_modules: Sequence[str],
    source_root: Path,
    manifest_path: Path | None,
    manifest_required_exports: Sequence[str],
    all_side_buckets: Sequence[tuple[str, Sequence[UnitBuildResult]]],
    non_shard_guest_items: Sequence[UnitBuildResult],
    extra_objects: Sequence[Path],
) -> str:
    """Compute the side-modules fingerprint from bucketed `UnitBuildResult` lists.

    Delegates directly to `compute_side_modules_source_fingerprint` so pre-compile and
    post-compile fingerprints are byte-identical and independent of compiled `.o` sizes or
    linker mtime.
    """
    side_shard_keys: list[tuple[str, str]] = []
    registration_keys: list[tuple[str, str]] = []
    for role, bucket in all_side_buckets:
        target = registration_keys if role == "registration" else side_shard_keys
        for item in bucket:
            target.append((item.unit.unit_id, item.cache_key))
    non_shard_guest_keys = [
        (item.unit.unit_id, item.cache_key)
        for item in non_shard_guest_items
        if item.unit.module != "boot"
    ]
    return compute_side_modules_source_fingerprint(
        linker=linker,
        side_link_flags=side_link_flags,
        indirect_dispatch=indirect_dispatch,
        split_modules=split_modules,
        split_strategy=split_strategy,
        max_side_module_mib=max_side_module_mib,
        side_module_mode=side_module_mode,
        collapse_single_side_module=collapse_single_side_module,
        guest_dll_modules=guest_dll_modules,
        source_root=source_root,
        manifest_path=manifest_path,
        manifest_required_exports=manifest_required_exports,
        side_shard_keys=side_shard_keys,
        registration_keys=registration_keys,
        non_shard_guest_keys=non_shard_guest_keys,
        extra_objects=extra_objects,
    )

def _starts_with_wasm_magic(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.read(len(WASM_MAGIC)) == WASM_MAGIC
    except OSError:
        return False

def _sanitized_dll_list(guest_dll_modules: Sequence[str]) -> list[str]:
    expected_dlls: list[str] = []
    seen_dlls: set[str] = set()
    for raw_mod in guest_dll_modules:
        clean_mod = _sanitize_guest_module_name(raw_mod)
        if clean_mod and clean_mod not in seen_dlls:
            seen_dlls.add(clean_mod)
            expected_dlls.append(clean_mod)
    return expected_dlls

def validate_reusable_side_modules_from_source(
    *,
    output_dir: Path,
    expected_fingerprint: str,
    split_count: int,
    split_strategy: str,
    max_side_module_mib: int,
    side_module_mode: int,
    indirect_dispatch: str,
    guest_dll_modules: Sequence[str],
    expected_side_shard_ids: Sequence[str],
    expected_registration_ids: Sequence[str],
    link_cache: bool = True,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Pre-compile check whether existing `guest_part_*.wasm` + `guest_manifest.json` can be reused.

    Runs BEFORE compiling `.ll` shards or registration units. Returns
    `(can_reuse, reason, parsed_manifest_or_none)`. Any missing manifest, missing or mismatched
    fingerprint, changed split flag, missing/truncated/corrupted `guest_part_*.wasm`, shard set
    mismatch, or `--no-link-cache` returns `(False, <reason>, None)` so the caller falls back
    cleanly to the full shard compile + split-module link flow.
    """
    if not expected_side_shard_ids and not expected_registration_ids:
        return False, "no_side_plans", None

    manifest_path = output_dir / GUEST_MANIFEST_FILE
    if not manifest_path.is_file():
        return False, "missing_guest_manifest", None

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, "invalid_guest_manifest", None
    if not isinstance(manifest, dict):
        return False, "invalid_guest_manifest", None

    saved_fp = manifest.get("sideModulesFingerprint")
    if not isinstance(saved_fp, str) or not saved_fp:
        return False, "missing_side_modules_fingerprint", None

    if manifest.get("splitModules") != split_count:
        return False, "split_modules_mismatch", None
    if manifest.get("splitStrategy") != split_strategy:
        return False, "split_strategy_mismatch", None
    if manifest.get("sideModuleMode") != side_module_mode:
        return False, "side_module_mode_mismatch", None
    if "maxSideModuleMiB" in manifest and manifest.get("maxSideModuleMiB") != max_side_module_mib:
        return False, "max_side_module_mib_mismatch", None
    if manifest.get("indirectDispatch") != indirect_dispatch:
        return False, "indirect_dispatch_mismatch", None
    if manifest.get("guest_dll_modules", []) != _sanitized_dll_list(guest_dll_modules):
        return False, "guest_dll_modules_mismatch", None

    if saved_fp != expected_fingerprint:
        return False, "fingerprint_mismatch", None

    raw_names = manifest.get("sideModules")
    if not isinstance(raw_names, list) or not raw_names:
        return False, "side_module_list_mismatch", None

    raw_sizes = manifest.get("sideModuleSizes")
    if not isinstance(raw_sizes, list) or len(raw_sizes) != len(raw_names):
        return False, "side_module_sizes_mismatch", None

    seen_shard_ids: list[str] = []
    seen_reg_ids: list[str] = []
    seen_all_units: set[str] = set()

    for idx, entry in enumerate(raw_sizes):
        expected_name = SIDE_MODULE_NAME_TEMPLATE.format(index=idx)
        if not isinstance(entry, dict):
            return False, f"invalid_side_manifest_entry:{expected_name}", None
        listed_name = raw_names[idx]
        if (
            not isinstance(listed_name, str)
            or listed_name != expected_name
            or entry.get("name") != expected_name
        ):
            return False, f"side_name_mismatch:{expected_name}", None
        role = entry.get("role")
        if role not in ("shards", "registration"):
            return False, f"side_role_mismatch:{expected_name}", None
        if entry.get("sideModuleMode") != side_module_mode:
            return False, f"side_mode_mismatch:{expected_name}", None
        shards = entry.get("shards")
        if not isinstance(shards, list) or not shards or not all(isinstance(s, str) and s for s in shards):
            return False, f"side_shards_mismatch:{expected_name}", None
        for shard_id in shards:
            if shard_id in seen_all_units:
                return False, f"side_shards_duplicate:{expected_name}", None
            seen_all_units.add(shard_id)
            if role == "registration":
                seen_reg_ids.append(shard_id)
            else:
                seen_shard_ids.append(shard_id)

        expected_bytes = entry.get("wasmBytes")
        if not isinstance(expected_bytes, int) or isinstance(expected_bytes, bool) or expected_bytes <= 0:
            return False, f"invalid_side_size:{expected_name}", None
        side_wasm_path = output_dir / expected_name
        disk_size = _stat_file_size(side_wasm_path)
        if disk_size is None:
            return False, f"missing_side_module:{expected_name}", None
        if disk_size != expected_bytes:
            return False, f"side_size_changed:{expected_name}", None
        if not _starts_with_wasm_magic(side_wasm_path):
            return False, f"invalid_side_wasm_magic:{expected_name}", None

        est_bytes = entry.get("estimatedBytes")
        if isinstance(est_bytes, int) and not isinstance(est_bytes, bool) and est_bytes > 0:
            empty_err = check_side_module_not_empty(
                disk_size,
                input_object_bytes=est_bytes,
                module_name=expected_name,
                side_module_mode=side_module_mode,
            )
            if empty_err is not None:
                return False, f"side_module_too_small:{expected_name}", None

    if sorted(seen_shard_ids) != sorted(expected_side_shard_ids):
        return False, "side_shards_mismatch", None
    if sorted(seen_reg_ids) != sorted(expected_registration_ids):
        return False, "side_registration_mismatch", None

    if not link_cache:
        return False, "link_cache_disabled", None

    return True, "reused", manifest

def side_modules_from_reused_manifest(
    manifest: Mapping[str, Any],
    *,
    output_dir: Path,
    side_module_mode: int,
    use_response_file: bool,
) -> list[SideModuleResult]:
    """Reconstruct `SideModuleResult` entries from a validated reusable `guest_manifest.json`."""
    raw_sizes = manifest.get("sideModuleSizes") or []
    results: list[SideModuleResult] = []
    use_pruned_side = side_module_mode == 2
    for idx, entry in enumerate(raw_sizes):
        if not isinstance(entry, Mapping):
            continue
        name = str(entry["name"])
        role = str(entry.get("role", "shards"))
        shards = tuple(str(s) for s in (entry.get("shards") or ()))
        raw_est = entry.get("estimatedBytes", 0)
        estimated_bytes = (
            raw_est
            if isinstance(raw_est, int) and not isinstance(raw_est, bool) and raw_est >= 0
            else 0
        )
        raw_exp = entry.get("exportedSymbolCount")
        exported_symbol_count = (
            raw_exp
            if isinstance(raw_exp, int) and not isinstance(raw_exp, bool) and raw_exp >= 0
            else None
        )
        side_rsp_name = SIDE_RESPONSE_FILE_TEMPLATE.format(index=idx) if use_response_file else None
        side_exports_rsp_name = (
            SIDE_EXPORTS_RESPONSE_FILE_TEMPLATE.format(index=idx) if use_pruned_side else None
        )
        results.append(
            SideModuleResult(
                index=idx,
                name=name,
                shards=shards,
                response_file=side_rsp_name,
                exports_response_file=side_exports_rsp_name,
                exported_symbol_count=exported_symbol_count,
                link_argv=(),
                wasm_bytes=_object_bytes(output_dir / name),
                role=role,
                estimated_bytes=estimated_bytes,
                side_module_mode=side_module_mode,
                link_cache_hit=True,
                reused=True,
            )
        )
    return results

def validate_reusable_side_modules(
    *,
    output_dir: Path,
    side_plans: Sequence[tuple[SideModuleResult, Path, list[Path], Path | None, Path | None, tuple[str, ...]]],
    all_side_buckets: Sequence[tuple[str, Sequence[UnitBuildResult]]],
    expected_fingerprint: str,
    split_count: int,
    split_strategy: str,
    side_module_mode: int,
    indirect_dispatch: str,
    guest_dll_modules: Sequence[str],
    known_object_sizes: Mapping[Path, int],
) -> tuple[bool, str, dict[str, Any] | None]:
    """Check whether existing `guest_part_*.wasm` + `guest_manifest.json` in `output_dir` can be safely reused.

    Returns `(can_reuse, reason, parsed_manifest_or_none)`. Any missing file, manifest mismatch,
    changed guest shard, truncated binary, or fingerprint mismatch returns `(False, <reason>, None)`
    so the caller falls back cleanly to the full split-module link flow.
    """
    if not side_plans:
        return False, "no_side_plans", None

    manifest_path = output_dir / GUEST_MANIFEST_FILE
    if not manifest_path.is_file():
        return False, "missing_guest_manifest", None

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, "invalid_guest_manifest", None
    if not isinstance(manifest, dict):
        return False, "invalid_guest_manifest", None

    saved_fp = manifest.get("sideModulesFingerprint")
    if not isinstance(saved_fp, str) or not saved_fp:
        return False, "missing_side_modules_fingerprint", None
    if saved_fp != expected_fingerprint:
        return False, "fingerprint_mismatch", None

    if manifest.get("splitModules") != split_count:
        return False, "split_modules_mismatch", None
    if manifest.get("splitStrategy") != split_strategy:
        return False, "split_strategy_mismatch", None
    if manifest.get("sideModuleMode") != side_module_mode:
        return False, "side_module_mode_mismatch", None
    if manifest.get("indirectDispatch") != indirect_dispatch:
        return False, "indirect_dispatch_mismatch", None

    expected_dlls: list[str] = []
    seen_dlls: set[str] = set()
    for raw_mod in guest_dll_modules:
        clean_mod = _sanitize_guest_module_name(raw_mod)
        if clean_mod and clean_mod not in seen_dlls:
            seen_dlls.add(clean_mod)
            expected_dlls.append(clean_mod)
    if manifest.get("guest_dll_modules", []) != expected_dlls:
        return False, "guest_dll_modules_mismatch", None

    expected_names = [plan[0].name for plan in side_plans]
    if manifest.get("sideModules") != expected_names:
        return False, "side_module_list_mismatch", None

    raw_sizes = manifest.get("sideModuleSizes")
    if not isinstance(raw_sizes, list) or len(raw_sizes) != len(side_plans):
        return False, "side_module_sizes_mismatch", None

    for idx, (side_result, side_wasm_path, bucket_objects, _rsp, _exp_rsp, _argv) in enumerate(side_plans):
        entry = raw_sizes[idx]
        if not isinstance(entry, dict):
            return False, f"invalid_side_manifest_entry:{side_result.name}", None
        if entry.get("name") != side_result.name:
            return False, f"side_name_mismatch:{side_result.name}", None
        if entry.get("role") != side_result.role:
            return False, f"side_role_mismatch:{side_result.name}", None
        if entry.get("sideModuleMode") != side_result.side_module_mode:
            return False, f"side_mode_mismatch:{side_result.name}", None
        if entry.get("shards") != list(side_result.shards):
            return False, f"side_shards_mismatch:{side_result.name}", None
        expected_bytes = entry.get("wasmBytes")
        if not isinstance(expected_bytes, int) or isinstance(expected_bytes, bool) or expected_bytes <= 0:
            return False, f"invalid_side_size:{side_result.name}", None
        disk_size = _stat_file_size(side_wasm_path)
        if disk_size is None:
            return False, f"missing_side_module:{side_result.name}", None
        if disk_size != expected_bytes:
            return False, f"side_size_changed:{side_result.name}", None
        if not _starts_with_wasm_magic(side_wasm_path):
            return False, f"invalid_side_wasm_magic:{side_result.name}", None

        input_obj_bytes = sum(
            known_object_sizes.get(obj_path) or _object_bytes(obj_path)
            for obj_path in bucket_objects
        )
        empty_err = check_side_module_not_empty(
            disk_size,
            input_object_bytes=input_obj_bytes,
            module_name=side_result.name,
            side_module_mode=side_result.side_module_mode,
        )
        if empty_err is not None:
            return False, f"side_module_too_small:{side_result.name}", None

    # Double-check that no side-module shard was newly compiled with a different key.
    for _role, bucket in all_side_buckets:
        for item in bucket:
            if item.status == "error":
                return False, "side_shard_compile_error", None

    return True, "reused", manifest
