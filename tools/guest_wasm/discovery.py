"""Source unit discovery, program/build manifest loading, and indirect dispatch detection."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from .constants import (
    BUILD_MANIFEST_FILE,
    CXX_SUFFIXES,
    DEFAULT_INDIRECT_DISPATCH,
    INDIRECT_DISPATCH_MODES,
    IR_SUFFIXES,
    PROGRAM_LEVEL_UNITS,
    PROGRAM_MANIFEST_FILE,
    SHARD_DISPATCH_FN_PREFIX,
    SHARD_DISPATCH_TABLE_PREFIX,
    SKIP_DIR_NAMES,
)
from .models import (
    BuildGuestWasmError,
    IndirectDispatchDetection,
    SourceUnit,
)
from .toolchain import (
    _object_bytes,
    posix_rel,
)


def _kind_for_suffix(suffix: str) -> str | None:
    lowered = suffix.lower()
    if lowered in IR_SUFFIXES:
        return "ll"
    if lowered == ".c":
        return "c"
    if lowered in CXX_SUFFIXES:
        return "cpp"
    return None

def _collect_manifest_paths(data: Any) -> list[str]:
    paths: list[str] = []

    def take(item: Any) -> None:
        if isinstance(item, str) and item.strip():
            paths.append(item.strip().replace("\\", "/"))
        elif isinstance(item, Mapping):
            for key in ("path", "file", "source", "ll", "cpp", "c"):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    paths.append(value.strip().replace("\\", "/"))
                    return

    if isinstance(data, list):
        for item in data:
            take(item)
        return paths
    if not isinstance(data, Mapping):
        return paths

    for key in (
        "sources",
        "files",
        "shards",
        "units",
        "translation_units",
        "ll",
        "c",
        "cpp",
        "cxx",
    ):
        value = data.get(key)
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            for item in value:
                take(item)
        else:
            take(value)
    # R9 `playgta6-recomp build` nests shard paths under lift.shards[].ll and files[].path.
    for nested_key in ("build", "outputs", "lift", "registration"):
        nested = data.get(nested_key)
        if isinstance(nested, Mapping):
            paths.extend(_collect_manifest_paths(nested))
        elif isinstance(nested, list):
            paths.extend(_collect_manifest_paths(nested))
    return paths

def load_build_manifest(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))

def resolve_source_root(source: Path) -> Path:
    """Accept a recomp output directory or a direct path to a manifest JSON file."""
    if source.is_file() and source.name in {BUILD_MANIFEST_FILE, PROGRAM_MANIFEST_FILE}:
        return source.parent
    return source

def _instruction_counts(data: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not isinstance(data, Mapping):
        return counts
    lift = data.get("lift")
    if not isinstance(lift, Mapping):
        return counts
    shards = lift.get("shards")
    if not isinstance(shards, list):
        return counts
    for shard in shards:
        if not isinstance(shard, Mapping):
            continue
        rel = shard.get("ll") or shard.get("path")
        instr = shard.get("instructions")
        if isinstance(rel, str) and isinstance(instr, int):
            counts[rel.replace("\\", "/")] = instr
    return counts

def _module_name_from_entry(item: Any) -> str | None:
    if isinstance(item, str) and item.strip():
        return item.strip().replace("\\", "/").rstrip("/")
    if not isinstance(item, Mapping):
        return None
    for key in ("module", "name", "dir"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            text = value.strip().replace("\\", "/").rstrip("/")
            if text.endswith(f"/{BUILD_MANIFEST_FILE}"):
                text = text[: -len(BUILD_MANIFEST_FILE)].rstrip("/")
            return text
    return None

def is_shard_unit(unit: SourceUnit) -> bool:
    name = Path(unit.unit_id.replace("\\", "/")).name
    return unit.kind == "ll" and name.startswith("shard-")

def is_registration_unit(unit: SourceUnit) -> bool:
    """Return True for lifted function registration tables (`functions.ll`)."""
    name = Path(unit.unit_id.replace("\\", "/")).name
    return unit.kind == "ll" and name == "functions.ll"

def is_side_shard_unit(unit: SourceUnit) -> bool:
    """Return True for any lifted LLVM IR `.ll` unit that belongs in a shard side module.

    Includes standard `shard-*.ll` units and any non-registration guest DLL `.ll` file
    (e.g. `bink2scarlett/*.ll` or `bink2scarlett/lift/*.ll` other than `functions.ll`)
    so lifted guest DLL IR is never dropped or misclassified into `runtime.wasm`.
    """
    return unit.kind == "ll" and not is_registration_unit(unit)

def sample_units(units: Sequence[SourceUnit], count: int) -> list[SourceUnit]:
    """`count` shards spread evenly over the set (registration / thunks are not sampled)."""
    shards = [unit for unit in units if is_shard_unit(unit)]
    if count <= 0:
        return list(units)
    if not shards:
        return []
    if count >= len(shards):
        return list(shards)
    step = len(shards) / count
    picked: list[SourceUnit] = []
    seen: set[str] = set()
    for index in range(count):
        unit = shards[int(index * step)]
        if unit.unit_id in seen:
            continue
        seen.add(unit.unit_id)
        picked.append(unit)
    return picked

def select_shrink_shards(units: Sequence[SourceUnit], count: int) -> frozenset[str]:
    """Return unit_ids of the top-`count` largest `.ll` shard units to compile at `-Oz`.

    Prefers `shard-*.ll` units when present (excluding registration/thunks) and falls back
    to all `.ll` units otherwise. Ranks by manifest instruction count when available,
    otherwise by source file byte size, deterministically tie-broken by `unit_id`.
    """
    if count <= 0:
        return frozenset()
    candidates = [unit for unit in units if is_shard_unit(unit)]
    if not candidates:
        candidates = [unit for unit in units if unit.kind == "ll"]
    if not candidates:
        return frozenset()
    use_instructions = any(unit.instructions > 0 for unit in candidates)
    if use_instructions:
        ranked = sorted(
            candidates,
            key=lambda u: (-u.instructions, u.unit_id),
        )
    else:
        ranked = sorted(
            candidates,
            key=lambda u: (-_object_bytes(u.path), u.unit_id),
        )
    return frozenset(unit.unit_id for unit in ranked[:count])

def _discover_tree_sources(
    root: Path,
    *,
    manifest_name: str = BUILD_MANIFEST_FILE,
    module: str | None = None,
) -> list[SourceUnit]:
    resolved_root = root.resolve()
    found: dict[str, SourceUnit] = {}
    instructions: dict[str, int] = {}

    def add_resolved_file(path: Path) -> None:
        kind = _kind_for_suffix(path.suffix)
        if kind is None:
            return
        if not path.is_file():
            return
        resolved = path.resolve()
        try:
            rel = resolved.relative_to(resolved_root).as_posix()
        except ValueError:
            return
        found[rel] = SourceUnit(
            unit_id=rel,
            path=resolved,
            kind=kind,
            module=module,
            instructions=instructions.get(rel, 0),
        )

    manifest_path = resolved_root / manifest_name
    if manifest_path.is_file():
        try:
            data = load_build_manifest(manifest_path)
        except (OSError, json.JSONDecodeError) as exc:
            raise BuildGuestWasmError(f"invalid {manifest_name}: {exc}") from exc
        instructions.update(_instruction_counts(data))
        for rel in _collect_manifest_paths(data):
            rel_path = Path(rel)
            add_resolved_file((resolved_root / rel_path) if not rel_path.is_absolute() else rel_path)

    # Walk with os.scandir to reuse directory-entry metadata without per-file stat()/resolve()
    # syscalls for regular non-symlink files (2,200+ shards on NTFS/APFS).
    stack: list[tuple[Path, str]] = [(resolved_root, "")]
    while stack:
        cur_dir, rel_prefix = stack.pop()
        try:
            with os.scandir(cur_dir) as it:
                for entry in it:
                    name = entry.name
                    try:
                        is_link = entry.is_symlink()
                    except OSError:
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if name not in SKIP_DIR_NAMES:
                            sub_prefix = f"{rel_prefix}/{name}" if rel_prefix else name
                            stack.append((cur_dir / name, sub_prefix))
                        continue
                    dot = name.rfind(".")
                    if dot < 0:
                        continue
                    kind = _kind_for_suffix(name[dot:])
                    if kind is None:
                        continue
                    unit_id = f"{rel_prefix}/{name}" if rel_prefix else name
                    if not is_link:
                        if unit_id in found:
                            continue
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        found[unit_id] = SourceUnit(
                            unit_id=unit_id,
                            path=cur_dir / name,
                            kind=kind,
                            module=module,
                            instructions=instructions.get(unit_id, 0),
                        )
                    else:
                        add_resolved_file(cur_dir / name)
        except OSError:
            continue

    units = list(found.values())
    units.sort(key=lambda u: u.unit_id)
    return units

def discover_program_sources(root: Path, data: Any) -> list[SourceUnit]:
    """Discover every module plus program-level export / descriptor sources."""
    found: dict[str, SourceUnit] = {}
    modules: list[str] = []
    if isinstance(data, Mapping):
        raw_modules = data.get("modules")
        if isinstance(raw_modules, list):
            for item in raw_modules:
                name = _module_name_from_entry(item)
                if name and name not in modules:
                    modules.append(name)

    for name in modules:
        module_dir = root / name
        if not module_dir.is_dir():
            continue
        for unit in _discover_tree_sources(module_dir.resolve(), module=name):
            unit_id = f"{name}/{unit.unit_id}"
            found[unit_id] = SourceUnit(
                unit_id=unit_id,
                path=unit.path,
                kind=unit.kind,
                module=name,
                instructions=unit.instructions,
            )

    program_rels: list[str] = []
    for rel in PROGRAM_LEVEL_UNITS:
        if rel not in program_rels:
            program_rels.append(rel)
    if isinstance(data, Mapping):
        module_prefixes = tuple(f"{name}/" for name in modules)
        for rel in _collect_manifest_paths(data):
            if rel in modules or rel.startswith(module_prefixes):
                continue
            if rel not in program_rels:
                program_rels.append(rel)

    resolved_root = root.resolve()
    for rel in program_rels:
        path = (root / rel).resolve() if not Path(rel).is_absolute() else Path(rel)
        if not path.is_file():
            continue
        kind = _kind_for_suffix(path.suffix)
        if kind is None:
            continue
        try:
            path.relative_to(resolved_root)
        except ValueError:
            continue
        unit_id = posix_rel(path, resolved_root)
        found[unit_id] = SourceUnit(
            unit_id=unit_id,
            path=path,
            kind=kind,
            module="program",
        )

    units = list(found.values())
    units.sort(key=lambda u: u.unit_id)
    return units

def discover_sources(source_dir: Path, *, manifest_name: str = BUILD_MANIFEST_FILE) -> list[SourceUnit]:
    """Discover sharded `.ll` / `.c` / `.cpp` units from a recomp output directory."""
    root = resolve_source_root(source_dir)
    if not root.is_dir():
        raise BuildGuestWasmError(f"source directory not found: {root.name}")

    resolved = root.resolve()
    program_path = resolved / PROGRAM_MANIFEST_FILE
    if source_dir.is_file() and source_dir.name == PROGRAM_MANIFEST_FILE:
        program_path = source_dir.resolve()
    if program_path.is_file():
        try:
            data = load_build_manifest(program_path)
        except (OSError, json.JSONDecodeError) as exc:
            raise BuildGuestWasmError(f"invalid {PROGRAM_MANIFEST_FILE}: {exc}") from exc
        return discover_program_sources(resolved, data)

    return _discover_tree_sources(resolved, manifest_name=manifest_name)

def is_program_build(source_root: Path, units: Sequence[SourceUnit]) -> bool:
    """Return True when building a multi-module R12 program tree."""
    if (source_root / PROGRAM_MANIFEST_FILE).is_file():
        return True
    for unit in units:
        if Path(unit.unit_id.replace("\\", "/")).name == "pg6_program.cpp":
            return True
    return False

_SAFE_MODULE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

def _load_program_manifest_data(
    source_root: Path,
    *,
    manifest_path: Path | None = None,
) -> Mapping[str, Any] | None:
    """Load `program-manifest.json` as a mapping if present and valid JSON."""
    prog_manifest = (
        manifest_path
        if manifest_path is not None and manifest_path.name == PROGRAM_MANIFEST_FILE
        else (source_root / PROGRAM_MANIFEST_FILE)
    )
    if not prog_manifest.is_file():
        return None
    try:
        data = load_build_manifest(prog_manifest)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, Mapping) else None

def _sanitize_guest_module_name(raw: Any) -> str | None:
    """Sanitize a guest module name so host paths, usernames, or traversal never leak."""
    if not isinstance(raw, str):
        return None
    text = raw.strip().replace("\\", "/").rstrip("/")
    if not text:
        return None
    if text.endswith(f"/{BUILD_MANIFEST_FILE}"):
        text = text[: -len(BUILD_MANIFEST_FILE)].rstrip("/")
    if "/" in text:
        text = text.rsplit("/", 1)[-1]
    if ":" in text:
        text = text.rsplit(":", 1)[-1]
    text = _SAFE_MODULE_NAME_RE.sub("", text).strip(".")
    if not text or text in {".", ".."}:
        return None
    return text

def _is_guest_dll_entry(item: Any, module_name: str) -> bool:
    """Return True when a `program-manifest.json` module entry is a lifted guest DLL."""
    if isinstance(item, Mapping):
        role = item.get("role")
        if isinstance(role, str) and role.strip():
            role_lower = role.strip().lower()
            if role_lower in {"exe", "main"}:
                return False
            if role_lower == "dll":
                return True
        for key in ("file", "dll"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                lowered = val.strip().lower()
                if lowered.endswith(".exe"):
                    return False
                if lowered.endswith(".dll"):
                    return True
    lowered_name = module_name.lower()
    if lowered_name in {"main", "program", "boot"} or lowered_name.endswith(".exe"):
        return False
    return True

def discover_guest_dll_modules(
    source_root: Path,
    *,
    manifest_path: Path | None = None,
) -> tuple[str, ...]:
    """Return the sanitized, manifest-ordered tuple of lifted guest DLL module names.

    Reads `program-manifest.json` (`modules[]`), excludes the main executable (`role == "exe"`,
    `.exe` file, or `main`), strips any path components, and preserves deterministic order
    (e.g. `("vcruntime140", "bink2scarlett")`). Returns `()` for single-module builds.
    """
    data = _load_program_manifest_data(source_root, manifest_path=manifest_path)
    if data is None:
        return ()
    raw_modules = data.get("modules")
    if not isinstance(raw_modules, list):
        return ()
    dll_modules: list[str] = []
    seen: set[str] = set()
    for item in raw_modules:
        raw_name = _module_name_from_entry(item)
        if not raw_name:
            continue
        clean_name = _sanitize_guest_module_name(raw_name)
        if not clean_name or not _is_guest_dll_entry(item, clean_name):
            continue
        if clean_name not in seen:
            seen.add(clean_name)
            dll_modules.append(clean_name)
    return tuple(dll_modules)

def _parse_manifest_va(raw: Any) -> int | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return raw if raw > 0 else None
    if isinstance(raw, str):
        token = raw.strip()
        if not token:
            return None
        try:
            value = int(token, 16) if token.lower().startswith("0x") else int(token, 10)
        except ValueError:
            return None
        return value if value > 0 else None
    return None

def _add_va_function_symbols(target: set[str], raw_va: Any) -> None:
    va = _parse_manifest_va(raw_va)
    if va is None:
        return
    target.add(f"sub_{va:X}")
    target.add(f"sub_{va:x}")

def extract_program_required_exports(
    source_root: Path,
    *,
    manifest_path: Path | None = None,
) -> frozenset[str]:
    """Extract required cross-module / guest-DLL export symbols from `program-manifest.json`.

    Retains every lifted module's registration/dispatch/import-bridge symbols, explicit
    `required_exports` / `exports.symbols` names, and lifted entry-point / TLS / guest-bound
    IAT target `sub_<VA>` symbols so `-sSIDE_MODULE=2` pruning never drops live guest DLL
    entries (e.g. `bink2scarlett`, `vcruntime140`).
    """
    data = _load_program_manifest_data(source_root, manifest_path=manifest_path)
    if data is None:
        return frozenset()

    symbols: set[str] = set()

    def _take_sym(val: Any) -> None:
        if isinstance(val, str):
            tok = val.strip()
            if tok:
                symbols.add(tok)

    raw_top_req = data.get("required_exports")
    if isinstance(raw_top_req, list):
        for sym in raw_top_req:
            _take_sym(sym)

    raw_modules = data.get("modules")
    if isinstance(raw_modules, list):
        for mod in raw_modules:
            if not isinstance(mod, Mapping):
                continue
            mod_name = _sanitize_guest_module_name(_module_name_from_entry(mod))
            if mod_name:
                symbols.update(
                    {
                        f"__playgta6_register_lifted_functions_{mod_name}",
                        f"__playgta6_lifted_functions_{mod_name}",
                        f"__playgta6_lifted_function_count_{mod_name}",
                        f"{SHARD_DISPATCH_TABLE_PREFIX}{mod_name}",
                        f"pg6_import_thunks_{mod_name}",
                        f"pg6_import_thunk_count_{mod_name}",
                    }
                )
            for key in (
                "shard_dispatch",
                "shard_dispatch_symbol",
                "shard_dispatch_table",
                "registration_symbol",
            ):
                _take_sym(mod.get(key))

            reg = mod.get("registration")
            if isinstance(reg, Mapping):
                for key in (
                    "register_function",
                    "table_symbol",
                    "count_symbol",
                    "shard_dispatch_symbol",
                    "shard_dispatch",
                    "shard_dispatch_table",
                ):
                    _take_sym(reg.get(key))

            bridge = mod.get("bridge")
            if isinstance(bridge, Mapping):
                for key in ("thunks_symbol", "thunk_count_symbol"):
                    _take_sym(bridge.get(key))

            _add_va_function_symbols(symbols, mod.get("entry_point"))

            tls = mod.get("tls")
            if isinstance(tls, Mapping):
                callbacks = tls.get("callbacks")
                if isinstance(callbacks, list):
                    for cb in callbacks:
                        _add_va_function_symbols(symbols, cb)

            iat_prefill = mod.get("iat_prefill")
            if isinstance(iat_prefill, list):
                for entry in iat_prefill:
                    if isinstance(entry, Mapping):
                        _add_va_function_symbols(symbols, entry.get("value"))

            mod_exports = mod.get("exports")
            if isinstance(mod_exports, Mapping):
                for list_key in ("symbols", "functions"):
                    sym_list = mod_exports.get(list_key)
                    if isinstance(sym_list, list):
                        for item in sym_list:
                            if isinstance(item, str):
                                if item.strip().lower().startswith("0x"):
                                    _add_va_function_symbols(symbols, item)
                                else:
                                    _take_sym(item)
                            elif isinstance(item, Mapping):
                                _take_sym(item.get("symbol"))
                                _add_va_function_symbols(symbols, item.get("va") or item.get("target"))

            mod_req = mod.get("required_exports")
            if isinstance(mod_req, list):
                for sym in mod_req:
                    _take_sym(sym)

    raw_imports = data.get("imports")
    if isinstance(raw_imports, list):
        for imp in raw_imports:
            if not isinstance(imp, Mapping):
                continue
            if imp.get("binding") == "guest" and imp.get("kind") != "data":
                _add_va_function_symbols(symbols, imp.get("target"))

    return frozenset(symbols)

def _normalize_dispatch_token(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    token = raw.strip().lower()
    if token in INDIRECT_DISPATCH_MODES:
        return token
    return None

def _extract_manifest_indirect_dispatch(data: Any) -> str | None:
    """Inspect a `program-manifest.json` or `build-manifest.json` object for dispatch mode."""
    if not isinstance(data, Mapping):
        return None

    direct = _normalize_dispatch_token(data.get("indirect_dispatch"))
    if direct is not None:
        return direct

    options = data.get("options")
    if isinstance(options, Mapping):
        opt_mode = _normalize_dispatch_token(options.get("indirect_dispatch"))
        if opt_mode is not None:
            return opt_mode
        opt_build = options.get("build")
        if isinstance(opt_build, Mapping):
            opt_build_mode = _normalize_dispatch_token(opt_build.get("indirect_dispatch"))
            if opt_build_mode is not None:
                return opt_build_mode

    lift = data.get("lift")
    if isinstance(lift, Mapping):
        lift_mode = _normalize_dispatch_token(lift.get("indirect_dispatch"))
        if lift_mode is not None:
            return lift_mode
        reg = lift.get("registration")
        if isinstance(reg, Mapping):
            for key in ("indirect_dispatch", "mode"):
                reg_mode = _normalize_dispatch_token(reg.get(key))
                if reg_mode is not None:
                    return reg_mode
            for key in ("symbol", "table", "shard_dispatch", "shard_dispatch_symbol"):
                sym = reg.get(key)
                if isinstance(sym, str) and sym.startswith(SHARD_DISPATCH_TABLE_PREFIX):
                    return "shard"

    modules = data.get("modules")
    if isinstance(modules, list):
        seen_table = False
        for mod in modules:
            if not isinstance(mod, Mapping):
                continue
            mod_mode = _normalize_dispatch_token(mod.get("indirect_dispatch"))
            if mod_mode == "shard":
                return "shard"
            if mod_mode == "table":
                seen_table = True
            for key in (
                "shard_dispatch",
                "shard_dispatch_symbol",
                "shard_dispatch_table",
                "registration_symbol",
            ):
                sym = mod.get(key)
                if isinstance(sym, str) and sym.startswith(SHARD_DISPATCH_TABLE_PREFIX):
                    return "shard"
            reg = mod.get("registration")
            if isinstance(reg, Mapping):
                for key in (
                    "shard_dispatch",
                    "shard_dispatch_symbol",
                    "shard_dispatch_table",
                ):
                    sym = reg.get(key)
                    if isinstance(sym, str) and sym.startswith(SHARD_DISPATCH_TABLE_PREFIX):
                        return "shard"
        if seen_table:
            return "table"

    return None

def _file_head_tail_contains(
    path: Path,
    needles: Sequence[bytes],
    *,
    window_bytes: int = 262_144,
) -> bool:
    """Check head and tail slices of a file for any marker without loading huge IR files."""
    if not path.is_file():
        return False
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size <= window_bytes * 2:
                blob = fh.read()
                return any(needle in blob for needle in needles)
            head = fh.read(window_bytes)
            if any(needle in head for needle in needles):
                return True
            fh.seek(max(0, size - window_bytes))
            tail = fh.read(window_bytes)
            return any(needle in tail for needle in needles)
    except OSError:
        return False

def detect_indirect_dispatch(
    source_root: Path,
    units: Sequence[SourceUnit],
    *,
    manifest_path: Path | None = None,
) -> IndirectDispatchDetection:
    """Auto-detect `shard` (`Pg6ShardDispatchTable`) vs legacy `table` indirect dispatch.

    Checks in deterministic order:
      1. `program-manifest.json` (`indirect_dispatch`, `options.indirect_dispatch`, or module entries).
      2. Root and per-module `build-manifest.json`.
      3. `pg6_program.cpp` (`__playgta6_shard_dispatch_` or `Pg6ShardDispatchTable`).
      4. `functions.ll` registration units (`__playgta6_shard_dispatch_` / `__playgta6_dispatch_shard_`).
      5. Sampled `shard-*.ll` units (`__playgta6_dispatch_shard_`).
      6. Fallback: `"table"` (legacy).
    """
    prog_manifest = (
        manifest_path
        if manifest_path is not None and manifest_path.name == PROGRAM_MANIFEST_FILE
        else (source_root / PROGRAM_MANIFEST_FILE)
    )
    if prog_manifest.is_file():
        try:
            prog_data = load_build_manifest(prog_manifest)
        except (OSError, json.JSONDecodeError):
            prog_data = None
        prog_mode = _extract_manifest_indirect_dispatch(prog_data)
        if prog_mode is not None:
            return IndirectDispatchDetection(mode=prog_mode, source=PROGRAM_MANIFEST_FILE)

    build_manifests: list[Path] = []
    if manifest_path is not None and manifest_path.name == BUILD_MANIFEST_FILE:
        build_manifests.append(manifest_path)
    root_build_manifest = source_root / BUILD_MANIFEST_FILE
    if root_build_manifest.is_file() and root_build_manifest not in build_manifests:
        build_manifests.append(root_build_manifest)
    seen_mod_dirs: set[str] = set()
    for unit in units:
        mod = unit.module
        if not mod or mod in {"program", "boot"} or mod in seen_mod_dirs:
            continue
        seen_mod_dirs.add(mod)
        mod_manifest = source_root / mod / BUILD_MANIFEST_FILE
        if mod_manifest.is_file() and mod_manifest not in build_manifests:
            build_manifests.append(mod_manifest)

    saw_build_table = False
    for bm_path in build_manifests:
        try:
            bm_data = load_build_manifest(bm_path)
        except (OSError, json.JSONDecodeError):
            continue
        bm_mode = _extract_manifest_indirect_dispatch(bm_data)
        if bm_mode == "shard":
            return IndirectDispatchDetection(mode="shard", source=BUILD_MANIFEST_FILE)
        if bm_mode == "table":
            saw_build_table = True
    if saw_build_table:
        return IndirectDispatchDetection(mode="table", source=BUILD_MANIFEST_FILE)

    program_cpp_paths: list[Path] = [
        unit.path
        for unit in units
        if Path(unit.unit_id.replace("\\", "/")).name == "pg6_program.cpp"
    ]
    root_prog_cpp = source_root / "pg6_program.cpp"
    if root_prog_cpp.is_file() and root_prog_cpp.resolve() not in {p.resolve() for p in program_cpp_paths}:
        program_cpp_paths.append(root_prog_cpp)
    for cpp_path in program_cpp_paths:
        if _file_head_tail_contains(
            cpp_path,
            (SHARD_DISPATCH_TABLE_PREFIX.encode("ascii"), b"Pg6ShardDispatchTable"),
        ):
            return IndirectDispatchDetection(mode="shard", source="pg6_program.cpp")

    reg_needles = (
        SHARD_DISPATCH_TABLE_PREFIX.encode("ascii"),
        SHARD_DISPATCH_FN_PREFIX.encode("ascii"),
    )
    for unit in units:
        if is_registration_unit(unit) and _file_head_tail_contains(unit.path, reg_needles):
            return IndirectDispatchDetection(mode="shard", source="functions.ll")

    shard_needles = (SHARD_DISPATCH_FN_PREFIX.encode("ascii"),)
    checked_shards = 0
    for unit in units:
        if not is_shard_unit(unit):
            continue
        if _file_head_tail_contains(unit.path, shard_needles):
            return IndirectDispatchDetection(mode="shard", source="shard-ir")
        checked_shards += 1
        if checked_shards >= 4:
            break

    return IndirectDispatchDetection(mode=DEFAULT_INDIRECT_DISPATCH, source="default")
