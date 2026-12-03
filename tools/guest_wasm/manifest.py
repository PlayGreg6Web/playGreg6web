"""guest_manifest.json writer and Wasm build metrics formatting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from .constants import (
    GUEST_MANIFEST_FILE,
    LEGACY_TABLE_BASELINE_ENTRIES,
    RUNTIME_JS,
    RUNTIME_WASM,
    SCHEMA_VERSION,
    V8_MAX_WASM_FUNCTION_BYTES,
    V8_MAX_WASM_FUNCTION_LOCALS,
)
from .models import (
    SideModuleResult,
    WasmBuildMetrics,
)
from .discovery import _sanitize_guest_module_name


def guest_code_parts(side_modules: Sequence[SideModuleResult]) -> int:
    """Number of shard side modules (guest code parts) of a build."""
    return sum(1 for side in side_modules if side.role == "shards")

def write_guest_manifest(
    output_dir: Path,
    *,
    indirect_dispatch: str,
    split_modules: int,
    split_strategy: str,
    side_modules: Sequence[SideModuleResult],
    wasm_metrics: WasmBuildMetrics | None,
    max_side_module_mib: int | None = None,
    side_module_mode: int | None = None,
    guest_dll_modules: Sequence[str] = (),
    side_modules_fingerprint: str | None = None,
) -> Path:
    """Write or update `guest_manifest.json` with backwards-compatible fields + `wasmMetrics`."""
    manifest_path = output_dir / GUEST_MANIFEST_FILE
    payload: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                payload.update(existing)
        except (OSError, json.JSONDecodeError):
            payload = {}

    sanitized_dlls: list[str] = []
    seen_dlls: set[str] = set()
    for raw_mod in guest_dll_modules:
        clean_mod = _sanitize_guest_module_name(raw_mod)
        if clean_mod and clean_mod not in seen_dlls:
            seen_dlls.add(clean_mod)
            sanitized_dlls.append(clean_mod)

    payload["schemaVersion"] = SCHEMA_VERSION
    payload["runtimeJs"] = RUNTIME_JS
    payload["runtimeWasm"] = RUNTIME_WASM
    payload["indirectDispatch"] = indirect_dispatch
    payload["splitModules"] = split_modules
    payload["splitStrategy"] = split_strategy
    if max_side_module_mib is not None:
        payload["maxSideModuleMiB"] = max_side_module_mib
    if side_module_mode is not None:
        payload["sideModuleMode"] = side_module_mode
    payload["guest_dll_modules"] = sanitized_dlls
    # Keep the legacy name list for loaders; also emit sized telemetry for each part.
    payload["sideModules"] = [side.name for side in side_modules]
    payload["sideModuleSizes"] = [side.to_manifest_dict() for side in side_modules]
    # Guest code parts (shard side modules). More than one: run_browser_boot.py boots with the
    # indirect-call inline cache off (see INDIRECT_CALL_CACHE_SPLIT_WARNING).
    payload["codeParts"] = guest_code_parts(side_modules)
    if side_modules_fingerprint is not None:
        payload["sideModulesFingerprint"] = side_modules_fingerprint
    elif split_modules <= 1:
        payload.pop("sideModulesFingerprint", None)
    if wasm_metrics is not None:
        payload["wasmMetrics"] = wasm_metrics.to_manifest_dict()

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return manifest_path

def format_wasm_metrics_lines(metrics: WasmBuildMetrics) -> list[str]:
    """Render a crisp aligned Wasm module telemetry table and shard-dispatch banner."""
    lines: list[str] = ["  Wasm module telemetry:"]
    name_width = max(
        len("Module"),
        len("TOTAL"),
        *(len(m.name) for m in metrics.modules),
    )
    header = (
        f"    {'Module':<{name_width}}  {'Size (MiB)':>10}  {'Func Imp':>8}  "
        f"{'GOT.func':>8}  {'Func Exp':>8}  {'TableSize':>9}"
    )
    lines.append(header)
    for mod in metrics.modules:
        mib = mod.wasm_bytes / (1024 * 1024)
        lines.append(
            f"    {mod.name:<{name_width}}  {mib:>10.2f}  {mod.func_imports:>8}  "
            f"{mod.got_func_imports:>8}  {mod.func_exports:>8}  {mod.table_size:>9}"
        )
    if len(metrics.modules) > 1:
        total_mib = metrics.total_wasm_bytes / (1024 * 1024)
        lines.append(
            f"    {'TOTAL':<{name_width}}  {total_mib:>10.2f}  {metrics.total_func_imports:>8}  "
            f"{metrics.total_got_func_imports:>8}  {metrics.total_func_exports:>8}  "
            f"{metrics.total_table_size:>9}"
        )
    lines.append(
        f"  Table / GOT.func footprint: wasmTable={metrics.total_table_size} "
        f"(main={metrics.main_table_size}, side={metrics.side_table_size}), "
        f"GOT.func={metrics.total_got_func_imports}"
    )
    max_mod_label = metrics.max_module_name or "n/a"
    headroom_status = "OK" if metrics.within_all_limits else "OVER LIMIT"
    max_body_mb = metrics.max_func_body_bytes / 1_000_000
    v8_body_mb = V8_MAX_WASM_FUNCTION_BYTES / 1_000_000
    lines.append(
        f"  V8 headroom [{headroom_status}]: "
        f"max module {max_mod_label}={metrics.max_module_mib:.2f} / 1024.00 MiB "
        f"(headroom {metrics.min_module_headroom_mib:.2f} MiB), "
        f"largest func={metrics.max_func_body_bytes:,} B ({max_body_mb:.2f} / {v8_body_mb:.2f} MB), "
        f"max locals={metrics.max_func_locals:,} / {V8_MAX_WASM_FUNCTION_LOCALS:,}, "
        f"bodies >1 MiB={metrics.large_func_bodies_over_1mib} "
        f"(code funcs={metrics.total_code_func_count:,}), "
        f"GOT.func={metrics.total_got_func_imports}, wasmTable={metrics.total_table_size}"
    )
    if metrics.indirect_dispatch == "shard":
        effective = (
            max(metrics.total_got_func_imports, metrics.side_table_size)
            if metrics.side_module_count > 0
            else metrics.total_table_size
        )
        if 0 < effective < LEGACY_TABLE_BASELINE_ENTRIES:
            ratio = LEGACY_TABLE_BASELINE_ENTRIES / effective
            reduction_note = (
                f"vs {LEGACY_TABLE_BASELINE_ENTRIES:,} legacy per-function entries; "
                f"~{ratio:,.1f}x reduction"
            )
        elif effective == 0:
            reduction_note = (
                f"0 guest table/GOT.func entries vs {LEGACY_TABLE_BASELINE_ENTRIES:,} legacy"
            )
        else:
            reduction_note = f"vs {LEGACY_TABLE_BASELINE_ENTRIES:,} legacy baseline"
        lines.append(
            f"  [shard-dispatch] Active: GOT.func={metrics.total_got_func_imports}, "
            f"side tableSize={metrics.side_table_size}, "
            f"dispatchers={metrics.shard_dispatch_exports} ({reduction_note})"
        )
    return lines
