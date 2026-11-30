#!/usr/bin/env python3
"""Standalone Chrome / Browser Wasm64 boot diff & pipeline regression analyzer.

Compares two browser boot runs produced by `tools/run_browser_boot.py` — either
two run directories containing `boot-report.json` (plus optional sibling
`telemetry.json`) or two direct `boot-report.json` paths — and emits a
strictly-sanitized side-by-side diff covering:

  * Boot milestones (`PGIM_LOAD`, `D3D12_CREATE_DEVICE`, `FIRST_PRESENT`,
    `BINK_OPEN`, `FIRST_VISIBLE_FRAME`, `black_loading_s`, plus any extra
    milestones present in either run) with absolute deltas and speedup ratios;
  * Frame pacing & health (`present_fps_avg`, `fps_p50_window`,
    `fps_steady_avg`, `windows_ge_30fps_pct`, `draws_real_pack`,
    `fallback_draws`, `gpu_validation_errors`, `page_errors`,
    `deviceLostCount`, `coalescedPresents`, `oversizedWgslFallbacks`,
    `gpu_memory.total_live`, `js_heap_mb.used`);
  * IO & OPFS streaming metrics (`bytesFetched`, `bytesTransferred`,
    read amplification, OPFS hit rate, `slabCacheHits`/`slabCacheMisses`,
    `syncFastPathHits`, `avgReadMs`);
  * Render-state counters & per-pipeline diagnostics (#2415 / #2433 / #2444
    Native Dawn parity), including new/missing/regressed/improved render and
    compute pipelines and sanitized new/resolved warnings;
  * Optional `--fail-on-regression` gate for CI and local verification.

Pure Python 3.12 standard library; zero third-party dependencies.
Never leaks host paths or OS usernames in text, Markdown, JSON, or errors.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DIFF_SCHEMA = "playgta6-browser-boot-diff"
DIFF_SCHEMA_VERSION = 1
EXPECTED_REPORT_SCHEMA = "playgta6-boot-report"

CORE_MILESTONES: tuple[str, ...] = (
    "PGIM_LOAD",
    "D3D12_CREATE_DEVICE",
    "FIRST_PRESENT",
    "BINK_OPEN",
    "FIRST_VISIBLE_FRAME",
    "black_loading_s",
)

CORE_RENDER_STATE_COUNTERS: tuple[str, ...] = (
    "autoLayoutFallbacks",
    "bindGroupValidationFallbacks",
    "bindGroupKindMismatches",
    "missingResourceFallbacks",
    "undersizedBufferZeroPads",
    "paddedBufferWriteSyncs",
    "interstagePatchedPipelines",
    "interstageLocationRemapFixes",
    "asyncPipelineFailures",
    "pendingAsyncPipelineSkips",
    "attachmentProxiesUsed",
    "viewDimDummySubstitutions",
    "remapLayoutsOverLimits",
)

PIPELINE_SUMMARY_COUNTERS: tuple[str, ...] = (
    "liveRenderPipelines",
    "liveComputePipelines",
    "drawnRenderPipelines",
    "dispatchedComputePipelines",
    "autoLayoutRenderPipelines",
    "interstagePatchedPipelines",
    "fallbackRenderPipelines",
    "pipelinesWithDummyDraws",
    "pipelinesWithZeroPadDraws",
    "pipelinesWithSkippedDraws",
)

BYTES_PER_MB = 1024.0 * 1024.0
BYTES_PER_GB = 1024.0 * 1024.0 * 1024.0

_FILE_URL_RE = re.compile(r"file://[^\s\"'<>|,;()\[\]]+", re.IGNORECASE)
_UNC_BS_PATH_RE = re.compile(r"\\\\[^\s\"'<>|,;()\[\]]+")
_UNC_FS_PATH_RE = re.compile(r"(?<!:)//[^\s\"'<>|,;()\[\]]+")
_WINDOWS_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s\"'<>|,;()\[\]]*")
_POSIX_PATH_RE = re.compile(
    r"/(?:Users|home|tmp|var|opt|root|mnt|private|etc|usr|Library|Volumes)/[^\s\"'<>|,;()\[\]]*"
)


class InputError(Exception):
    """Unusable input file, missing report, or malformed JSON (exit code 2)."""


@dataclass(frozen=True)
class BrowserRunData:
    """Loaded, sanitized inputs for a single browser boot run."""

    label: str
    report: dict[str, Any]
    telemetry: dict[str, Any] | None = None

    @property
    def has_telemetry(self) -> bool:
        return isinstance(self.telemetry, Mapping) and bool(self.telemetry)


@dataclass(frozen=True)
class RegressionConfig:
    """Thresholds for `--fail-on-regression` evaluation."""

    time_tolerance: float = 0.15
    time_floor_ms: float = 0.0
    fps_tolerance: float = 0.10
    allow_validation_errors: bool = False
    allow_page_errors: bool = False
    allow_device_lost: bool = False
    allow_pipeline_regressions: bool = False


# ---------------------------------------------------------------------------
# Strict sanitization (zero host paths / usernames)
# ---------------------------------------------------------------------------


def _current_usernames() -> list[str]:
    names: list[str] = []
    for candidate in (
        os.environ.get("USERNAME", ""),
        os.environ.get("USER", ""),
        os.environ.get("LOGNAME", ""),
    ):
        cleaned = candidate.strip()
        if len(cleaned) >= 3 and cleaned not in names:
            names.append(cleaned)
    try:
        home_name = Path.home().name.strip()
        if len(home_name) >= 3 and home_name not in names:
            names.append(home_name)
    except (OSError, RuntimeError):
        pass
    return names


def sanitize_text(raw: str | None) -> str:
    """Strip Windows/POSIX/UNC/file:// host paths and active OS usernames."""
    if raw is None:
        return ""
    text = str(raw)
    text = _FILE_URL_RE.sub("<path>", text)
    text = _UNC_BS_PATH_RE.sub("<path>", text)
    text = text.replace("\\", "/")
    text = _WINDOWS_PATH_RE.sub("<path>", text)
    text = _UNC_FS_PATH_RE.sub("<path>", text)
    text = _POSIX_PATH_RE.sub("<path>", text)
    for username in _current_usernames():
        pattern = re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(username)}(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        text = pattern.sub("<user>", text)
    text = re.sub(r"[\r\n\t]+", " ", text).strip()
    return text


def sanitize_value(value: Any) -> Any:
    """Recursively sanitize nested dicts/lists/strings/Paths."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<bytes:{len(value)}>"
    if isinstance(value, str):
        return sanitize_text(value)
    if isinstance(value, Path):
        return derive_run_label(value, "path")
    if isinstance(value, Mapping):
        return {sanitize_text(str(k)): sanitize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_value(v) for v in value]
    return value


def _basename_only(source: str | Path | None) -> str:
    if source is None:
        return ""
    raw = str(source).strip().rstrip("/\\")
    if not raw:
        return ""
    parts = [p for p in re.split(r"[/\\]+", raw) if p]
    if not parts:
        return ""
    base = parts[-1]
    if len(base) == 2 and base[1] == ":":
        return ""
    return base


def derive_run_label(source: str | Path | None, fallback: str = "run") -> str:
    """Derive a compact, path-free label for a run directory or report file."""
    if source is None:
        return sanitize_text(fallback) or "run"
    raw = str(source).strip().rstrip("/\\")
    if not raw:
        return sanitize_text(fallback) or "run"
    parts = [p for p in re.split(r"[/\\]+", raw) if p]
    if not parts:
        return sanitize_text(fallback) or "run"
    tail = parts[-1]
    lower_tail = tail.lower()
    if lower_tail in ("boot-report.json", "telemetry.json") and len(parts) >= 2:
        candidate = parts[-2]
    elif lower_tail.endswith(".json"):
        candidate = tail[:-5]
    else:
        candidate = tail
    if not candidate or (len(candidate) == 2 and candidate[1] == ":"):
        candidate = fallback
    cleaned = sanitize_text(candidate)
    if not cleaned or cleaned in ("<path>", "<user>"):
        cleaned = sanitize_text(fallback) or "run"
    return cleaned[:64]


# ---------------------------------------------------------------------------
# Numeric & extraction helpers
# ---------------------------------------------------------------------------


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    if not math.isfinite(val):
        return None
    return val


def _as_non_neg_float(value: Any, digits: int | None = None) -> float | None:
    val = _as_float(value)
    if val is None or val < 0.0:
        return None
    if digits is not None:
        val = round(val, digits)
    return 0.0 if val == 0.0 else val


def _as_non_neg_int(value: Any) -> int | None:
    val = _as_float(value)
    if val is None or val < 0.0:
        return None
    return int(math.floor(val))


def _round_clean(value: float, digits: int = 3) -> float:
    out = round(value, digits)
    return 0.0 if out == 0.0 else out


def _first_present(*values: Any) -> Any:
    for v in values:
        if v is not None:
            return v
    return None


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _lookup_nested(root: Mapping[str, Any], *paths: tuple[str, ...]) -> Any:
    for path in paths:
        cur: Any = root
        ok = True
        for key in path:
            if isinstance(cur, Mapping) and key in cur:
                cur = cur[key]
            else:
                ok = False
                break
        if ok and cur is not None:
            return cur
    return None


def _normalize_hash(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    trimmed = value.strip().lower()
    if not trimmed:
        return None
    if re.fullmatch(r"0x[0-9a-f]{1,16}", trimmed):
        return trimmed
    if re.fullmatch(r"[0-9a-f]{8,16}", trimmed):
        return f"0x{trimmed}"
    return sanitize_text(trimmed)[:24] or None


def _normalize_token(value: Any, max_len: int = 40) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = sanitize_text(value)
    return cleaned[:max_len] if cleaned else None


# ---------------------------------------------------------------------------
# Input loading
# ---------------------------------------------------------------------------


def _read_json_dict(path: Path, *, kind: str) -> dict[str, Any]:
    label = derive_run_label(path, kind)
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise InputError(f"cannot read {kind} ({label}): {sanitize_text(str(exc))}") from exc
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise InputError(f"{kind} ({label}) is not valid JSON: {sanitize_text(str(exc))}") from exc
    if not isinstance(parsed, dict):
        raise InputError(f"{kind} ({label}) must contain a JSON object")
    return parsed


def load_browser_run(
    path: str | Path,
    *,
    label: str | None = None,
    default_label: str = "run",
) -> BrowserRunData:
    """Load a browser run from either a run directory or a `boot-report.json` path.

    Optionally loads sibling `telemetry.json` when present alongside `boot-report.json`.
    """
    target = Path(path)
    cleaned_label = sanitize_text(label)[:64] if label is not None else ""
    if cleaned_label in ("", "<path>", "<user>"):
        resolved_label = derive_run_label(target, default_label)
    else:
        resolved_label = cleaned_label

    if not target.exists():
        raise InputError(f"input path does not exist ({resolved_label})")

    telemetry_path: Path | None = None
    if target.is_dir():
        report_path = target / "boot-report.json"
        if not report_path.is_file():
            raise InputError(f"missing boot-report.json in run directory ({resolved_label})")
        candidate_tel = target / "telemetry.json"
        if candidate_tel.is_file():
            telemetry_path = candidate_tel
    elif target.is_file():
        report_path = target
        if target.name.lower() != "telemetry.json":
            sibling_tel = target.parent / "telemetry.json"
            if sibling_tel.is_file():
                telemetry_path = sibling_tel
    else:
        raise InputError(f"input is neither a file nor directory ({resolved_label})")

    report = _read_json_dict(report_path, kind="boot-report.json")
    schema = report.get("schema")
    if schema is not None and schema != EXPECTED_REPORT_SCHEMA:
        raise InputError(
            f"unexpected boot report schema {sanitize_text(str(schema))!r} in ({resolved_label}); "
            f"expected {EXPECTED_REPORT_SCHEMA!r}"
        )

    telemetry: dict[str, Any] | None = None
    if telemetry_path is not None:
        telemetry = _read_json_dict(telemetry_path, kind="telemetry.json")

    return BrowserRunData(label=resolved_label, report=report, telemetry=telemetry)


def _coerce_run_data(
    source: BrowserRunData | Mapping[str, Any] | str | Path,
    *,
    label: str | None,
    default_label: str,
) -> BrowserRunData:
    if isinstance(source, BrowserRunData):
        final_label = sanitize_text(label)[:64] if label else source.label
        return BrowserRunData(
            label=final_label or default_label,
            report=dict(source.report),
            telemetry=dict(source.telemetry) if isinstance(source.telemetry, Mapping) else None,
        )
    if isinstance(source, (str, Path)):
        return load_browser_run(source, label=label, default_label=default_label)
    if isinstance(source, Mapping):
        if "report" in source and isinstance(source.get("report"), Mapping):
            rep = dict(source["report"])
            tel = dict(source["telemetry"]) if isinstance(source.get("telemetry"), Mapping) else None
            lbl = label or (str(source["label"]) if source.get("label") else default_label)
            return BrowserRunData(label=sanitize_text(lbl)[:64] or default_label, report=rep, telemetry=tel)
        return BrowserRunData(
            label=sanitize_text(label)[:64] if label else default_label,
            report=dict(source),
            telemetry=None,
        )
    raise InputError(f"unsupported browser run input type for {default_label}")


# ---------------------------------------------------------------------------
# Metric extraction from legacy + #2415/#2433/#2444 reports & telemetry.json
# ---------------------------------------------------------------------------


def _extract_overview(run: BrowserRunData) -> dict[str, Any]:
    rep = run.report
    summary = _as_mapping(rep.get("summary"))
    tel = _as_mapping(run.telemetry)
    gpu_adapter = _first_present(
        rep.get("gpu_adapter"),
        summary.get("gpu_adapter"),
        tel.get("gpu_adapter"),
        _lookup_nested(tel, ("boot_state", "gpuAdapter"), ("boot_state", "gpu", "gpuAdapter")),
    )
    playability = _first_present(
        rep.get("playabilityState"),
        summary.get("playabilityState"),
        tel.get("playabilityState"),
    )
    fault = rep.get("fault") if isinstance(rep.get("fault"), Mapping) else None
    return {
        "label": run.label,
        "status": sanitize_text(str(rep.get("status"))) if rep.get("status") is not None else None,
        "phase": sanitize_text(str(rep.get("phase"))) if rep.get("phase") is not None else None,
        "mode": sanitize_text(str(rep.get("mode"))) if rep.get("mode") is not None else None,
        "preset": sanitize_text(str(rep.get("preset"))) if rep.get("preset") is not None else None,
        "exit_code": _as_non_neg_int(rep.get("exit_code")),
        "elapsed_ms": _as_non_neg_float(rep.get("elapsed_ms"), digits=2),
        "playability_state": sanitize_text(str(playability)) if playability is not None else None,
        "gpu_adapter": sanitize_text(str(gpu_adapter))[:96] if gpu_adapter is not None else None,
        "has_fault": fault is not None,
        "fault_kind": sanitize_text(str(fault.get("kind"))) if fault and fault.get("kind") else None,
        "has_telemetry": run.has_telemetry,
    }


def _extract_milestones(run: BrowserRunData) -> dict[str, float]:
    """Return milestone -> elapsed_ms (and `black_loading_s` stored in seconds under key `black_loading_s`)."""
    rep = run.report
    summary = _as_mapping(rep.get("summary"))
    tel = _as_mapping(run.telemetry)
    boot_state = _as_mapping(tel.get("boot_state"))
    boot_gpu = _as_mapping(boot_state.get("gpu"))

    ms_map: dict[str, float] = {}

    core_upper_map = {m.upper(): m for m in CORE_MILESTONES}

    def _record_ms(name: str, raw_ms: Any) -> None:
        val = _as_non_neg_float(raw_ms, digits=2)
        if val is None:
            return
        stripped = name.strip()
        if not stripped:
            return
        canonical = core_upper_map.get(stripped.upper(), stripped)
        if canonical not in ms_map:
            ms_map[canonical] = val

    # 1. Primary milestones list in boot-report.json
    raw_list = rep.get("milestones")
    if isinstance(raw_list, list):
        for item in raw_list:
            if isinstance(item, Mapping) and item.get("milestone"):
                _record_ms(str(item["milestone"]), item.get("elapsed_ms"))

    # 2. Fallback: boot_tracer.milestones in telemetry.json
    tracer_ms = _lookup_nested(tel, ("boot_tracer", "milestones"))
    if isinstance(tracer_ms, list):
        for item in tracer_ms:
            if isinstance(item, Mapping) and item.get("reached") is True and item.get("milestone"):
                _record_ms(str(item["milestone"]), _first_present(item.get("elapsedMs"), item.get("elapsed_ms")))

    # 3. M4 milestones dict
    for src in (rep.get("m4_milestones"), summary.get("m4_milestones"), tel.get("m4_milestones")):
        if isinstance(src, Mapping):
            for k, v in src.items():
                _record_ms(str(k), v)

    # 4. FIRST_PRESENT fallbacks
    if "FIRST_PRESENT" not in ms_map:
        fp = _first_present(
            _lookup_nested(rep, ("first_present", "elapsed_ms")),
            tel.get("first_present_ms"),
        )
        _record_ms("FIRST_PRESENT", fp)

    # 5. FIRST_VISIBLE_FRAME fallbacks (seconds -> ms)
    if "FIRST_VISIBLE_FRAME" not in ms_map:
        fvf_ms = _as_non_neg_float(
            _first_present(
                summary.get("first_visible_frame_ms"),
                boot_state.get("firstVisibleFrameMs"),
                boot_gpu.get("firstVisibleFrameMs"),
            ),
            digits=2,
        )
        if fvf_ms is None:
            fvf_s = _as_non_neg_float(
                _first_present(
                    rep.get("first_visible_frame_s"),
                    summary.get("first_visible_frame_s"),
                    tel.get("first_visible_frame_s"),
                ),
                digits=3,
            )
            if fvf_s is not None:
                fvf_ms = _round_clean(fvf_s * 1000.0, 2)
        if fvf_ms is not None:
            ms_map["FIRST_VISIBLE_FRAME"] = fvf_ms

    # 6. black_loading_s (stored in ms here so diffing is uniform, converted to s on output)
    black_s = _as_non_neg_float(
        _first_present(
            rep.get("black_loading_s"),
            summary.get("black_loading_s"),
            tel.get("black_loading_s"),
        ),
        digits=3,
    )
    if black_s is None:
        black_ms = _as_non_neg_float(
            _first_present(
                summary.get("black_loading_ms"),
                summary.get("blackLoadingMs"),
                boot_state.get("blackLoadingMs"),
                boot_gpu.get("blackLoadingMs"),
            ),
            digits=2,
        )
        if black_ms is not None:
            black_s = _round_clean(black_ms / 1000.0, 3)
    if black_s is not None:
        ms_map["black_loading_s"] = _round_clean(black_s * 1000.0, 2)

    return ms_map


def _extract_gpu_memory_total_live_bytes(run: BrowserRunData) -> int | None:
    rep = run.report
    summary = _as_mapping(rep.get("summary"))
    tel = _as_mapping(run.telemetry)
    sources = (
        rep.get("gpu_memory"),
        summary.get("gpu_memory"),
        _lookup_nested(rep, ("memory_stats", "gpu")),
        _lookup_nested(summary, ("memory_stats", "gpu")),
        tel.get("gpu_memory"),
        _lookup_nested(tel, ("summary", "gpu_memory")),
        _lookup_nested(tel, ("boot_state", "gpuMemory")),
        _lookup_nested(tel, ("boot_state", "gpu", "gpuMemory")),
        _lookup_nested(tel, ("diagnostics", "gpuMemory")),
    )
    for src in sources:
        if not isinstance(src, Mapping):
            continue
        for key in ("totalLiveGpuBytes", "total_live_gpu_bytes", "total_live_bytes", "total_live"):
            val = _as_non_neg_int(src.get(key))
            if val is not None:
                return val
        parts = [
            _as_non_neg_int(src.get(k))
            for k in ("liveBufferBytes", "liveTextureBytes", "stagingPoolBytes")
        ]
        if any(p is not None for p in parts):
            return sum(p or 0 for p in parts)
    return None


def _extract_js_heap_used_mb(run: BrowserRunData) -> float | None:
    rep = run.report
    summary = _as_mapping(rep.get("summary"))
    tel = _as_mapping(run.telemetry)
    mb_val = _first_present(
        rep.get("js_heap_used_mb"),
        summary.get("js_heap_used_mb"),
        _lookup_nested(rep, ("js_heap_mb", "used")),
        _lookup_nested(summary, ("js_heap_mb", "used")),
        _lookup_nested(rep, ("renderer_memory", "jsHeapUsedMb")),
        _lookup_nested(summary, ("renderer_memory", "jsHeapUsedMb")),
        tel.get("js_heap_used_mb"),
        _lookup_nested(tel, ("js_heap_mb", "used")),
        _lookup_nested(tel, ("renderer_memory", "jsHeapUsedMb")),
        _lookup_nested(tel, ("boot_state", "jsHeapUsedMb")),
        _lookup_nested(tel, ("diagnostics", "jsHeapUsedMb")),
    )
    out = _as_non_neg_float(mb_val, digits=2)
    if out is not None:
        return out
    bytes_val = _as_non_neg_int(
        _first_present(
            _lookup_nested(rep, ("renderer_memory", "jsHeapUsedBytes")),
            _lookup_nested(tel, ("renderer_memory", "jsHeapUsedBytes")),
        )
    )
    if bytes_val is not None:
        return _round_clean(bytes_val / BYTES_PER_MB, 2)
    return None


def _extract_health_metrics(run: BrowserRunData) -> dict[str, int | float | None]:
    rep = run.report
    summary = _as_mapping(rep.get("summary"))
    counters = _as_mapping(rep.get("counters"))
    tel = _as_mapping(run.telemetry)
    tel_summary = _as_mapping(tel.get("summary"))
    boot_state = _as_mapping(tel.get("boot_state"))
    boot_gpu = _as_mapping(boot_state.get("gpu"))

    def _pick_float(*vals: Any, digits: int = 2) -> float | None:
        for v in vals:
            out = _as_non_neg_float(v, digits=digits)
            if out is not None:
                return out
        return None

    def _pick_int(*vals: Any) -> int | None:
        for v in vals:
            out = _as_non_neg_int(v)
            if out is not None:
                return out
        return None

    gpu_live_bytes = _extract_gpu_memory_total_live_bytes(run)
    gpu_live_mb = _round_clean(gpu_live_bytes / BYTES_PER_MB, 2) if gpu_live_bytes is not None else None

    return {
        "present_fps_avg": _pick_float(rep.get("present_fps_avg"), summary.get("present_fps_avg"), tel.get("present_fps_avg")),
        "fps_p50_window": _pick_float(rep.get("fps_p50_window"), summary.get("fps_p50_window"), tel.get("fps_p50_window")),
        "fps_steady_avg": _pick_float(rep.get("fps_steady_avg"), summary.get("fps_steady_avg"), tel.get("fps_steady_avg")),
        "windows_ge_30fps_pct": _pick_float(
            rep.get("windows_ge_30fps_pct"),
            summary.get("windows_ge_30fps_pct"),
            tel.get("windows_ge_30fps_pct"),
            digits=1,
        ),
        "draws_real_pack": _pick_int(
            counters.get("real_pack_draws"),
            summary.get("realPackDrawCount"),
            tel_summary.get("realPackDrawCount"),
            boot_state.get("realPackDrawCount"),
            boot_gpu.get("realPackDrawCount"),
        ),
        "fallback_draws": _pick_int(
            counters.get("fallback_draws"),
            summary.get("fallbackDrawCount"),
            tel_summary.get("fallbackDrawCount"),
            boot_state.get("fallbackDrawCount"),
            boot_gpu.get("fallbackDrawCount"),
        ),
        "gpu_validation_errors": _pick_int(
            counters.get("gpu_validation_errors"),
            summary.get("validationErrorCount"),
            tel_summary.get("validationErrorCount"),
            boot_state.get("validationErrorCount"),
            boot_gpu.get("validationErrorCount"),
        ),
        "page_errors": _pick_int(
            counters.get("page_errors"),
            tel.get("page_error_count"),
        ),
        "deviceLostCount": _pick_int(
            rep.get("deviceLostCount"),
            summary.get("deviceLostCount"),
            tel.get("deviceLostCount"),
            tel_summary.get("deviceLostCount"),
            boot_state.get("deviceLostCount"),
            boot_gpu.get("deviceLostCount"),
        ),
        "coalescedPresents": _pick_int(
            rep.get("coalescedPresents"),
            summary.get("coalescedPresents"),
            tel.get("coalescedPresents"),
            tel_summary.get("coalescedPresents"),
            boot_state.get("coalescedPresents"),
            boot_gpu.get("coalescedPresents"),
        ),
        "oversizedWgslFallbacks": _pick_int(
            rep.get("oversizedWgslFallbacks"),
            summary.get("oversizedWgslFallbacks"),
            tel.get("oversizedWgslFallbacks"),
            tel_summary.get("oversizedWgslFallbacks"),
            boot_state.get("oversizedWgslFallbacks"),
            boot_gpu.get("oversizedWgslFallbacks"),
        ),
        "gpu_memory.total_live_bytes": gpu_live_bytes,
        "gpu_memory.total_live": gpu_live_mb,
        "js_heap_mb.used": _extract_js_heap_used_mb(run),
    }


def _extract_io_stats(run: BrowserRunData) -> dict[str, int | float | None]:
    rep = run.report
    summary = _as_mapping(rep.get("summary"))
    tel = _as_mapping(run.telemetry)

    io_candidates = (
        tel.get("ioWorkerStats"),
        _lookup_nested(tel, ("boot_state", "ioWorkerStats")),
        _lookup_nested(tel, ("boot_state", "io", "ioWorkerStats")),
        _lookup_nested(tel, ("diagnostics", "ioWorkerStats")),
        _lookup_nested(tel, ("diagnostics", "bootDiagnostics", "ioWorkerStats")),
        _lookup_nested(tel, ("summary", "ioWorkerStats")),
        rep.get("ioWorkerStats"),
        summary.get("ioWorkerStats"),
    )
    io_src: Mapping[str, Any] = {}
    for cand in io_candidates:
        if isinstance(cand, Mapping) and cand:
            io_src = cand
            break

    opfs_candidates = (
        rep.get("opfs"),
        summary.get("opfs"),
        tel.get("opfs"),
        _lookup_nested(tel, ("summary", "opfs")),
        _lookup_nested(tel, ("boot_state", "preloadTelemetry")),
        _lookup_nested(tel, ("diagnostics", "preloadTelemetry")),
    )
    opfs_src: Mapping[str, Any] = {}
    for cand in opfs_candidates:
        if isinstance(cand, Mapping) and cand:
            opfs_src = cand
            break

    mailbox = _as_mapping(io_src.get("mailbox"))
    streaming = _as_mapping(io_src.get("streaming"))
    imm = _as_mapping(io_src.get("immutableCache"))

    bytes_fetched = _as_non_neg_int(io_src.get("bytesFetched"))
    bytes_transferred = _as_non_neg_int(
        _first_present(io_src.get("bytesTransferred"), streaming.get("bytesTransferred"))
    )
    opfs_hits = _as_non_neg_int(_first_present(io_src.get("opfsHits"), opfs_src.get("opfsHits")))
    opfs_misses = _as_non_neg_int(_first_present(io_src.get("opfsMisses"), opfs_src.get("opfsMisses")))
    slab_hits = _as_non_neg_int(_first_present(io_src.get("slabCacheHits"), imm.get("slabCacheHits")))
    slab_misses = _as_non_neg_int(_first_present(io_src.get("slabCacheMisses"), imm.get("slabCacheMisses")))
    sync_fast = _as_non_neg_int(
        _first_present(io_src.get("syncFastPathHits"), mailbox.get("syncFastPathHits"))
    )
    avg_read_ms = _as_non_neg_float(
        _first_present(io_src.get("avgReadMs"), streaming.get("avgReadMs")),
        digits=3,
    )

    read_amp: float | None = None
    if bytes_fetched is not None and bytes_transferred is not None and bytes_transferred > 0:
        read_amp = _round_clean(bytes_fetched / float(bytes_transferred), 3)

    bytes_fetched_gb = _round_clean(bytes_fetched / BYTES_PER_GB, 3) if bytes_fetched is not None else None
    bytes_transferred_gb = (
        _round_clean(bytes_transferred / BYTES_PER_GB, 3) if bytes_transferred is not None else None
    )

    opfs_hit_rate_pct: float | None = None
    if opfs_hits is not None and opfs_misses is not None and (opfs_hits + opfs_misses) > 0:
        opfs_hit_rate_pct = _round_clean((opfs_hits / float(opfs_hits + opfs_misses)) * 100.0, 2)
    else:
        explicit_rate = _as_non_neg_float(
            _first_present(opfs_src.get("opfsHitRatePct"), opfs_src.get("opfs_hit_rate_pct")),
            digits=2,
        )
        if explicit_rate is not None:
            opfs_hit_rate_pct = explicit_rate

    return {
        "bytesFetched": bytes_fetched,
        "bytes_fetched_gb": bytes_fetched_gb,
        "bytesTransferred": bytes_transferred,
        "bytes_transferred_gb": bytes_transferred_gb,
        "read_amplification": read_amp,
        "opfsHits": opfs_hits,
        "opfsMisses": opfs_misses,
        "opfs_hit_rate_pct": opfs_hit_rate_pct,
        "slabCacheHits": slab_hits,
        "slabCacheMisses": slab_misses,
        "syncFastPathHits": sync_fast,
        "avgReadMs": avg_read_ms,
    }


def _extract_render_state(run: BrowserRunData) -> dict[str, Any] | None:
    rep = run.report
    tel = _as_mapping(run.telemetry)
    candidates = (
        rep.get("render_state"),
        _lookup_nested(rep, ("summary", "render_state")),
        _lookup_nested(tel, ("render_state",)),
        _lookup_nested(tel, ("boot_state", "gpu", "renderStateStats")),
        _lookup_nested(tel, ("boot_state", "gpu", "renderStateDiagnostics")),
        _lookup_nested(tel, ("diagnostics", "renderStateStats")),
        _lookup_nested(tel, ("diagnostics", "renderStateDiagnostics")),
        _lookup_nested(tel, ("diagnostics", "bootDiagnostics", "gpuTelemetry", "renderStateStats")),
    )
    for cand in candidates:
        if isinstance(cand, Mapping) and cand:
            return dict(cand)
    return None


def _extract_pipeline_diagnostics(run: BrowserRunData) -> dict[str, Any] | None:
    rep = run.report
    tel = _as_mapping(run.telemetry)
    candidates = (
        rep.get("pipeline_diagnostics"),
        _lookup_nested(rep, ("summary", "pipeline_diagnostics")),
        _lookup_nested(tel, ("pipeline_diagnostics",)),
        _lookup_nested(tel, ("boot_state", "gpu", "pipelineDiagnostics")),
        _lookup_nested(tel, ("diagnostics", "pipelineDiagnostics")),
        _lookup_nested(tel, ("diagnostics", "bootDiagnostics", "gpuTelemetry", "pipelineDiagnostics")),
    )
    for cand in candidates:
        if isinstance(cand, Mapping) and cand:
            return dict(cand)
    return None


# ---------------------------------------------------------------------------
# Diff helpers (speedup, metrics, render-state, per-pipeline joins)
# ---------------------------------------------------------------------------


def _speedup_info(baseline_ms: float | None, candidate_ms: float | None) -> tuple[float | None, str]:
    if baseline_ms is None and candidate_ms is None:
        return None, "n/a"
    if baseline_ms is None:
        return None, "added"
    if candidate_ms is None:
        return None, "missing"
    if baseline_ms <= 0.0 or candidate_ms <= 0.0:
        if baseline_ms == candidate_ms:
            return 1.0, "1.00x (same)"
        return None, "n/a"
    ratio = baseline_ms / candidate_ms
    if abs(ratio - 1.0) < 0.005:
        return 1.0, "1.00x (same)"
    if ratio > 1.0:
        return _round_clean(ratio, 2), f"{ratio:.2f}x faster"
    slowdown = candidate_ms / baseline_ms
    return _round_clean(ratio, 2), f"{slowdown:.2f}x slower"


def _diff_scalar(
    baseline: int | float | None,
    candidate: int | float | None,
    *,
    direction: str,
    digits: int = 2,
) -> dict[str, Any]:
    delta: int | float | None = None
    delta_pct: float | None = None
    status = "n/a"
    if baseline is not None and candidate is not None:
        if isinstance(baseline, int) and isinstance(candidate, int):
            delta = candidate - baseline
        else:
            delta = _round_clean(float(candidate) - float(baseline), digits)
        if float(baseline) != 0.0:
            delta_pct = _round_clean(((float(candidate) - float(baseline)) / float(baseline)) * 100.0, 2)
        if delta == 0:
            status = "unchanged"
        elif direction == "higher_is_better":
            status = "improved" if delta > 0 else "regressed"
        elif direction == "lower_is_better":
            status = "improved" if delta < 0 else "regressed"
        else:
            status = "changed"
    elif baseline is None and candidate is not None:
        status = "added"
    elif baseline is not None and candidate is None:
        status = "missing"
    return {
        "baseline": baseline,
        "candidate": candidate,
        "delta": delta,
        "delta_pct": delta_pct,
        "direction": direction,
        "status": status,
    }


def _diff_milestones(base_ms: Mapping[str, float], cand_ms: Mapping[str, float]) -> dict[str, Any]:
    extra_keys = sorted((set(base_ms) | set(cand_ms)) - set(CORE_MILESTONES))
    ordered_keys = list(CORE_MILESTONES) + extra_keys
    entries: dict[str, dict[str, Any]] = {}
    for key in ordered_keys:
        b_ms = base_ms.get(key)
        c_ms = cand_ms.get(key)
        if key not in CORE_MILESTONES and b_ms is None and c_ms is None:
            continue
        b_s = _round_clean(b_ms / 1000.0, 3) if b_ms is not None else None
        c_s = _round_clean(c_ms / 1000.0, 3) if c_ms is not None else None
        delta_ms = _round_clean(c_ms - b_ms, 2) if (b_ms is not None and c_ms is not None) else None
        delta_s = _round_clean(delta_ms / 1000.0, 3) if delta_ms is not None else None
        delta_pct = (
            _round_clean((delta_ms / b_ms) * 100.0, 2)
            if (delta_ms is not None and b_ms is not None and b_ms > 0.0)
            else None
        )
        speedup, speedup_label = _speedup_info(b_ms, c_ms)
        if delta_ms is None:
            status = "added" if (b_ms is None and c_ms is not None) else ("missing" if b_ms is not None else "n/a")
        elif delta_ms == 0.0:
            status = "unchanged"
        else:
            status = "improved" if delta_ms < 0.0 else "regressed"
        entries[key] = {
            "unit": "s" if key == "black_loading_s" else "ms",
            "baseline_ms": b_ms,
            "candidate_ms": c_ms,
            "delta_ms": delta_ms,
            "baseline_s": b_s,
            "candidate_s": c_s,
            "delta_s": delta_s,
            "delta_pct": delta_pct,
            "speedup": speedup,
            "speedup_label": speedup_label,
            "status": status,
        }
    return entries


def _diff_health(base_h: Mapping[str, Any], cand_h: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    specs: tuple[tuple[str, str, int], ...] = (
        ("present_fps_avg", "higher_is_better", 2),
        ("fps_p50_window", "higher_is_better", 2),
        ("fps_steady_avg", "higher_is_better", 2),
        ("windows_ge_30fps_pct", "higher_is_better", 1),
        ("draws_real_pack", "neutral", 0),
        ("fallback_draws", "lower_is_better", 0),
        ("gpu_validation_errors", "lower_is_better", 0),
        ("page_errors", "lower_is_better", 0),
        ("deviceLostCount", "lower_is_better", 0),
        ("coalescedPresents", "neutral", 0),
        ("oversizedWgslFallbacks", "lower_is_better", 0),
        ("gpu_memory.total_live", "lower_is_better", 2),
        ("js_heap_mb.used", "lower_is_better", 2),
    )
    out: dict[str, dict[str, Any]] = {}
    for key, direction, digits in specs:
        entry = _diff_scalar(base_h.get(key), cand_h.get(key), direction=direction, digits=digits)
        if key == "gpu_memory.total_live":
            entry["unit"] = "MB"
            entry["baseline_bytes"] = base_h.get("gpu_memory.total_live_bytes")
            entry["candidate_bytes"] = cand_h.get("gpu_memory.total_live_bytes")
            if entry["baseline_bytes"] is not None and entry["candidate_bytes"] is not None:
                entry["delta_bytes"] = int(entry["candidate_bytes"]) - int(entry["baseline_bytes"])
            else:
                entry["delta_bytes"] = None
        elif key == "js_heap_mb.used":
            entry["unit"] = "MB"
        elif key == "windows_ge_30fps_pct":
            entry["unit"] = "%"
        elif "fps" in key:
            entry["unit"] = "fps"
        out[key] = entry
    return out


def _diff_io(base_io: Mapping[str, Any], cand_io: Mapping[str, Any]) -> dict[str, Any]:
    available = any(v is not None for v in base_io.values()) or any(v is not None for v in cand_io.values())
    specs: tuple[tuple[str, str, int, str | None], ...] = (
        ("read_amplification", "lower_is_better", 3, "x"),
        ("bytes_fetched_gb", "lower_is_better", 3, "GB"),
        ("bytesFetched", "lower_is_better", 0, "B"),
        ("bytes_transferred_gb", "neutral", 3, "GB"),
        ("bytesTransferred", "neutral", 0, "B"),
        ("opfs_hit_rate_pct", "higher_is_better", 2, "%"),
        ("opfsHits", "higher_is_better", 0, None),
        ("opfsMisses", "lower_is_better", 0, None),
        ("slabCacheHits", "higher_is_better", 0, None),
        ("slabCacheMisses", "lower_is_better", 0, None),
        ("syncFastPathHits", "higher_is_better", 0, None),
        ("avgReadMs", "lower_is_better", 3, "ms"),
    )
    metrics: dict[str, dict[str, Any]] = {}
    for key, direction, digits, unit in specs:
        entry = _diff_scalar(base_io.get(key), cand_io.get(key), direction=direction, digits=digits)
        if unit is not None:
            entry["unit"] = unit
        metrics[key] = entry
    return {
        "available": available,
        "metrics": metrics,
    }


def _extract_sanitized_warnings(render_state: Mapping[str, Any] | None) -> list[str]:
    if not isinstance(render_state, Mapping):
        return []
    raw = render_state.get("warnings")
    if not isinstance(raw, list):
        return []
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        clean = sanitize_text(str(item)) if item is not None else ""
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def _diff_render_state(
    base_rs: Mapping[str, Any] | None,
    cand_rs: Mapping[str, Any] | None,
) -> dict[str, Any]:
    base_avail = isinstance(base_rs, Mapping) and bool(base_rs)
    cand_avail = isinstance(cand_rs, Mapping) and bool(cand_rs)
    comparable = base_avail and cand_avail

    extra_keys: list[str] = []
    all_raw_keys: set[str] = set()
    if base_avail:
        all_raw_keys.update(k for k, v in base_rs.items() if _as_non_neg_int(v) is not None)
    if cand_avail:
        all_raw_keys.update(k for k, v in cand_rs.items() if _as_non_neg_int(v) is not None)
    extra_keys = sorted(all_raw_keys - set(CORE_RENDER_STATE_COUNTERS))

    counters: dict[str, dict[str, Any]] = {}
    for key in list(CORE_RENDER_STATE_COUNTERS) + extra_keys:
        b_val = _as_non_neg_int(base_rs.get(key)) if base_avail else None
        c_val = _as_non_neg_int(cand_rs.get(key)) if cand_avail else None
        if base_avail and b_val is None and key in CORE_RENDER_STATE_COUNTERS:
            # Missing counter on a report that has render_state (e.g. older #2415 before #2433/#2444)
            b_val = None
        if cand_avail and c_val is None and key in CORE_RENDER_STATE_COUNTERS:
            c_val = None
        if key not in CORE_RENDER_STATE_COUNTERS and b_val is None and c_val is None:
            continue
        direction = (
            "neutral"
            if key in ("computeDispatchCount", "computePipelineCount", "rootSigGroup0Layouts", "interstageRemapCacheHits", "asyncPipelineCompiles")
            else "lower_is_better"
        )
        counters[key] = _diff_scalar(b_val, c_val, direction=direction, digits=0)

    base_warnings = _extract_sanitized_warnings(base_rs)
    cand_warnings = _extract_sanitized_warnings(cand_rs)
    base_warn_set = set(base_warnings)
    cand_warn_set = set(cand_warnings)
    new_warnings = [w for w in cand_warnings if w not in base_warn_set]
    resolved_warnings = [w for w in base_warnings if w not in cand_warn_set]

    return {
        "baseline_available": base_avail,
        "candidate_available": cand_avail,
        "comparable": comparable,
        "counters": counters,
        "warnings": {
            "baseline_count": len(base_warnings),
            "candidate_count": len(cand_warnings),
            "new": new_warnings,
            "resolved": resolved_warnings,
        },
    }


RenderPipelineKey = tuple[str | None, str | None, str | None, bool, str | None]


def _render_pipeline_key_dict(key: RenderPipelineKey) -> dict[str, Any]:
    return {
        "vsHash": key[0],
        "fsHash": key[1],
        "format": key[2],
        "hasDepth": key[3],
        "topology": key[4],
    }


def _format_render_key(key: RenderPipelineKey) -> str:
    vs = key[0] or "none"
    fs = key[1] or "none"
    fmt = key[2] or "?"
    depth = "depth" if key[3] else "nodepth"
    topo = key[4] or "?"
    return f"vs={vs} fs={fs} fmt={fmt} {depth} topo={topo}"


def _extract_skipped_draws(entry: Mapping[str, Any]) -> int:
    val = _first_present(entry.get("drawsWithSkippedDraws"), entry.get("skippedDraws"))
    return _as_non_neg_int(val) or 0


def _aggregate_render_pipelines(pd: Mapping[str, Any] | None) -> dict[RenderPipelineKey, dict[str, Any]]:
    """Merge `topRenderPipelines` and `topIssuePipelines` without double-counting same `id`."""
    if not isinstance(pd, Mapping):
        return {}
    by_id: dict[int, dict[str, Any]] = {}
    no_id_entries: list[dict[str, Any]] = []

    for list_key in ("topRenderPipelines", "topIssuePipelines"):
        raw_list = pd.get(list_key)
        if not isinstance(raw_list, list):
            continue
        for item in raw_list:
            if not isinstance(item, Mapping):
                continue
            normalized = {
                "id": _as_non_neg_int(item.get("id")),
                "vsHash": _normalize_hash(item.get("vsHash")),
                "fsHash": _normalize_hash(item.get("fsHash")),
                "format": _normalize_token(item.get("format"), 32),
                "hasDepth": bool(item.get("hasDepth", False)),
                "topology": _normalize_token(item.get("topology"), 24),
                "draws": _as_non_neg_int(item.get("draws")) or 0,
                "skippedDraws": _extract_skipped_draws(item),
                "drawsWithDummyBindings": _as_non_neg_int(item.get("drawsWithDummyBindings")) or 0,
                "drawsWithZeroPadCbv": _as_non_neg_int(item.get("drawsWithZeroPadCbv")) or 0,
                "isRealPack": bool(item.get("isRealPack", False)),
                "isFallback": bool(item.get("isFallback", False)),
                "autoLayoutRemap": bool(item.get("autoLayoutRemap", False)),
                "interstagePatched": bool(item.get("interstagePatched", False)),
                "fallbackProfile": _normalize_token(item.get("fallbackProfile"), 40),
            }
            pid = normalized["id"]
            if pid is not None:
                prev = by_id.get(pid)
                if prev is None:
                    by_id[pid] = normalized
                else:
                    prev["draws"] = max(prev["draws"], normalized["draws"])
                    prev["skippedDraws"] = max(prev["skippedDraws"], normalized["skippedDraws"])
                    prev["drawsWithDummyBindings"] = max(
                        prev["drawsWithDummyBindings"], normalized["drawsWithDummyBindings"]
                    )
                    prev["drawsWithZeroPadCbv"] = max(
                        prev["drawsWithZeroPadCbv"], normalized["drawsWithZeroPadCbv"]
                    )
                    prev["isRealPack"] = prev["isRealPack"] or normalized["isRealPack"]
                    prev["isFallback"] = prev["isFallback"] or normalized["isFallback"]
                    prev["autoLayoutRemap"] = prev["autoLayoutRemap"] or normalized["autoLayoutRemap"]
                    prev["interstagePatched"] = prev["interstagePatched"] or normalized["interstagePatched"]
                    if not prev["vsHash"] and normalized["vsHash"]:
                        prev["vsHash"] = normalized["vsHash"]
                    if not prev["fsHash"] and normalized["fsHash"]:
                        prev["fsHash"] = normalized["fsHash"]
                    if not prev["format"] and normalized["format"]:
                        prev["format"] = normalized["format"]
                    if not prev["topology"] and normalized["topology"]:
                        prev["topology"] = normalized["topology"]
            else:
                no_id_entries.append(normalized)

    deduped = list(by_id.values()) + no_id_entries
    by_key: dict[RenderPipelineKey, dict[str, Any]] = {}
    for rec in deduped:
        key: RenderPipelineKey = (
            rec["vsHash"],
            rec["fsHash"],
            rec["format"],
            rec["hasDepth"],
            rec["topology"],
        )
        agg = by_key.get(key)
        if agg is None:
            by_key[key] = {
                "key": _render_pipeline_key_dict(key),
                "label": _format_render_key(key),
                "draws": rec["draws"],
                "skippedDraws": rec["skippedDraws"],
                "drawsWithSkippedDraws": rec["skippedDraws"],
                "drawsWithDummyBindings": rec["drawsWithDummyBindings"],
                "drawsWithZeroPadCbv": rec["drawsWithZeroPadCbv"],
                "isRealPack": rec["isRealPack"],
                "isFallback": rec["isFallback"],
                "autoLayoutRemap": rec["autoLayoutRemap"],
                "interstagePatched": rec["interstagePatched"],
                "fallbackProfile": rec["fallbackProfile"],
            }
        else:
            agg["draws"] += rec["draws"]
            agg["skippedDraws"] += rec["skippedDraws"]
            agg["drawsWithSkippedDraws"] = agg["skippedDraws"]
            agg["drawsWithDummyBindings"] += rec["drawsWithDummyBindings"]
            agg["drawsWithZeroPadCbv"] += rec["drawsWithZeroPadCbv"]
            agg["isRealPack"] = agg["isRealPack"] or rec["isRealPack"]
            agg["isFallback"] = agg["isFallback"] or rec["isFallback"]
            agg["autoLayoutRemap"] = agg["autoLayoutRemap"] or rec["autoLayoutRemap"]
            agg["interstagePatched"] = agg["interstagePatched"] or rec["interstagePatched"]
            if not agg["fallbackProfile"] and rec["fallbackProfile"]:
                agg["fallbackProfile"] = rec["fallbackProfile"]
    return by_key


def _render_issue_flags(rec: Mapping[str, Any]) -> list[str]:
    reasons: list[str] = []
    if (rec.get("drawsWithDummyBindings") or 0) > 0:
        reasons.append(f"drawsWithDummyBindings={rec['drawsWithDummyBindings']}")
    if (rec.get("drawsWithZeroPadCbv") or 0) > 0:
        reasons.append(f"drawsWithZeroPadCbv={rec['drawsWithZeroPadCbv']}")
    skipped = rec.get("skippedDraws") or 0
    if skipped > 0:
        reasons.append(f"drawsWithSkippedDraws={skipped}")
    if rec.get("isFallback"):
        reasons.append("isFallback=true")
    if rec.get("autoLayoutRemap"):
        reasons.append("autoLayoutRemap=true")
    return reasons


def _aggregate_compute_pipelines(pd: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not isinstance(pd, Mapping):
        return {}
    raw_list = pd.get("topComputePipelines")
    if not isinstance(raw_list, list):
        return {}
    by_id: dict[int, dict[str, Any]] = {}
    no_id_entries: list[dict[str, Any]] = []
    for item in raw_list:
        if not isinstance(item, Mapping):
            continue
        rec = {
            "id": _as_non_neg_int(item.get("id")),
            "csHash": _normalize_hash(item.get("csHash")) or "unknown",
            "dispatches": _as_non_neg_int(item.get("dispatches")) or 0,
            "skippedDispatches": _as_non_neg_int(item.get("skippedDispatches")) or 0,
            "autoLayoutRemap": bool(item.get("autoLayoutRemap", False)),
        }
        pid = rec["id"]
        if pid is not None:
            prev = by_id.get(pid)
            if prev is None:
                by_id[pid] = rec
            else:
                prev["dispatches"] = max(prev["dispatches"], rec["dispatches"])
                prev["skippedDispatches"] = max(prev["skippedDispatches"], rec["skippedDispatches"])
                prev["autoLayoutRemap"] = prev["autoLayoutRemap"] or rec["autoLayoutRemap"]
        else:
            no_id_entries.append(rec)

    by_hash: dict[str, dict[str, Any]] = {}
    for rec in list(by_id.values()) + no_id_entries:
        cs_hash = rec["csHash"]
        agg = by_hash.get(cs_hash)
        if agg is None:
            by_hash[cs_hash] = {
                "csHash": cs_hash,
                "dispatches": rec["dispatches"],
                "skippedDispatches": rec["skippedDispatches"],
                "autoLayoutRemap": rec["autoLayoutRemap"],
            }
        else:
            agg["dispatches"] += rec["dispatches"]
            agg["skippedDispatches"] += rec["skippedDispatches"]
            agg["autoLayoutRemap"] = agg["autoLayoutRemap"] or rec["autoLayoutRemap"]
    return by_hash


def _compute_issue_flags(rec: Mapping[str, Any]) -> list[str]:
    reasons: list[str] = []
    if (rec.get("skippedDispatches") or 0) > 0:
        reasons.append(f"skippedDispatches={rec['skippedDispatches']}")
    if rec.get("autoLayoutRemap"):
        reasons.append("autoLayoutRemap=true")
    return reasons


def _diff_pipeline_diagnostics(
    base_pd: Mapping[str, Any] | None,
    cand_pd: Mapping[str, Any] | None,
) -> dict[str, Any]:
    base_avail = isinstance(base_pd, Mapping) and bool(base_pd)
    cand_avail = isinstance(cand_pd, Mapping) and bool(cand_pd)
    comparable = base_avail and cand_avail

    summary_counters: dict[str, dict[str, Any]] = {}
    for key in PIPELINE_SUMMARY_COUNTERS:
        b_val = _as_non_neg_int(base_pd.get(key)) if base_avail else None
        c_val = _as_non_neg_int(cand_pd.get(key)) if cand_avail else None
        direction = (
            "lower_is_better"
            if key in (
                "autoLayoutRenderPipelines",
                "fallbackRenderPipelines",
                "pipelinesWithDummyDraws",
                "pipelinesWithZeroPadDraws",
                "pipelinesWithSkippedDraws",
            )
            else "neutral"
        )
        summary_counters[key] = _diff_scalar(b_val, c_val, direction=direction, digits=0)

    base_render = _aggregate_render_pipelines(base_pd)
    cand_render = _aggregate_render_pipelines(cand_pd)
    base_compute = _aggregate_compute_pipelines(base_pd)
    cand_compute = _aggregate_compute_pipelines(cand_pd)

    new_render: list[dict[str, Any]] = []
    missing_render: list[dict[str, Any]] = []
    regressed_render: list[dict[str, Any]] = []
    improved_render: list[dict[str, Any]] = []

    if comparable:
        for key in sorted(cand_render.keys(), key=lambda k: (-cand_render[k]["draws"], _format_render_key(k))):
            c_rec = cand_render[key]
            if key not in base_render:
                issues = _render_issue_flags(c_rec)
                entry = {**c_rec, "issues": issues}
                new_render.append(entry)
                if issues:
                    regressed_render.append(
                        {
                            "key": c_rec["key"],
                            "label": c_rec["label"],
                            "change": "new_with_issues",
                            "reasons": issues,
                            "baseline": None,
                            "candidate": c_rec,
                        }
                    )
                continue

            b_rec = base_render[key]
            new_issues: list[str] = []
            fixed_issues: list[str] = []

            for field_name, label_name in (
                ("drawsWithDummyBindings", "drawsWithDummyBindings"),
                ("drawsWithZeroPadCbv", "drawsWithZeroPadCbv"),
                ("skippedDraws", "drawsWithSkippedDraws"),
            ):
                b_n = int(b_rec[field_name])
                c_n = int(c_rec[field_name])
                if b_n == 0 and c_n > 0:
                    new_issues.append(f"{label_name}: 0 -> {c_n}")
                elif b_n > 0 and c_n == 0:
                    fixed_issues.append(f"{label_name}: {b_n} -> 0")

            for bool_field in ("isFallback", "autoLayoutRemap"):
                b_flag = bool(b_rec[bool_field])
                c_flag = bool(c_rec[bool_field])
                if not b_flag and c_flag:
                    new_issues.append(f"{bool_field}: false -> true")
                elif b_flag and not c_flag:
                    fixed_issues.append(f"{bool_field}: true -> false")

            if new_issues:
                regressed_render.append(
                    {
                        "key": c_rec["key"],
                        "label": c_rec["label"],
                        "change": "newly_dirty",
                        "reasons": new_issues,
                        "baseline": b_rec,
                        "candidate": c_rec,
                    }
                )
            elif fixed_issues:
                improved_render.append(
                    {
                        "key": c_rec["key"],
                        "label": c_rec["label"],
                        "resolved": fixed_issues,
                        "baseline": b_rec,
                        "candidate": c_rec,
                    }
                )

        for key in sorted(base_render.keys(), key=lambda k: (-base_render[k]["draws"], _format_render_key(k))):
            if key not in cand_render:
                b_rec = base_render[key]
                missing_render.append({**b_rec, "issues": _render_issue_flags(b_rec)})

    new_compute: list[dict[str, Any]] = []
    missing_compute: list[dict[str, Any]] = []
    regressed_compute: list[dict[str, Any]] = []
    improved_compute: list[dict[str, Any]] = []

    if comparable:
        for cs_hash in sorted(cand_compute.keys(), key=lambda h: (-cand_compute[h]["dispatches"], h)):
            c_rec = cand_compute[cs_hash]
            if cs_hash not in base_compute:
                issues = _compute_issue_flags(c_rec)
                new_compute.append({**c_rec, "issues": issues})
                if issues:
                    regressed_compute.append(
                        {
                            "csHash": cs_hash,
                            "change": "new_with_issues",
                            "reasons": issues,
                            "baseline": None,
                            "candidate": c_rec,
                        }
                    )
                continue

            b_rec = base_compute[cs_hash]
            new_issues = []
            fixed_issues = []
            b_skip, c_skip = int(b_rec["skippedDispatches"]), int(c_rec["skippedDispatches"])
            if b_skip == 0 and c_skip > 0:
                new_issues.append(f"skippedDispatches: 0 -> {c_skip}")
            elif b_skip > 0 and c_skip == 0:
                fixed_issues.append(f"skippedDispatches: {b_skip} -> 0")
            if not b_rec["autoLayoutRemap"] and c_rec["autoLayoutRemap"]:
                new_issues.append("autoLayoutRemap: false -> true")
            elif b_rec["autoLayoutRemap"] and not c_rec["autoLayoutRemap"]:
                fixed_issues.append("autoLayoutRemap: true -> false")

            if new_issues:
                regressed_compute.append(
                    {
                        "csHash": cs_hash,
                        "change": "newly_dirty",
                        "reasons": new_issues,
                        "baseline": b_rec,
                        "candidate": c_rec,
                    }
                )
            elif fixed_issues:
                improved_compute.append(
                    {
                        "csHash": cs_hash,
                        "resolved": fixed_issues,
                        "baseline": b_rec,
                        "candidate": c_rec,
                    }
                )

        for cs_hash in sorted(base_compute.keys(), key=lambda h: (-base_compute[h]["dispatches"], h)):
            if cs_hash not in cand_compute:
                b_rec = base_compute[cs_hash]
                missing_compute.append({**b_rec, "issues": _compute_issue_flags(b_rec)})

    candidate_only_issues: list[dict[str, Any]] = []
    if not comparable and cand_avail:
        for key, c_rec in cand_render.items():
            issues = _render_issue_flags(c_rec)
            if issues:
                candidate_only_issues.append({**c_rec, "issues": issues})

    return {
        "baseline_available": base_avail,
        "candidate_available": cand_avail,
        "comparable": comparable,
        "summary_counters": summary_counters,
        "render": {
            "baseline_count": len(base_render),
            "candidate_count": len(cand_render),
            "new": new_render,
            "missing": missing_render,
            "regressed": regressed_render,
            "improved": improved_render,
            "candidate_only_issues": candidate_only_issues,
        },
        "compute": {
            "baseline_count": len(base_compute),
            "candidate_count": len(cand_compute),
            "new": new_compute,
            "missing": missing_compute,
            "regressed": regressed_compute,
            "improved": improved_compute,
        },
    }


# ---------------------------------------------------------------------------
# Regression gate evaluation
# ---------------------------------------------------------------------------


def _evaluate_regressions(
    overview_base: Mapping[str, Any],
    overview_cand: Mapping[str, Any],
    milestones: Mapping[str, Mapping[str, Any]],
    health: Mapping[str, Mapping[str, Any]],
    pipelines: Mapping[str, Any],
    config: RegressionConfig,
) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []

    # 1. Status / fatal fault regression
    b_status = overview_base.get("status")
    c_status = overview_cand.get("status")
    if c_status in ("fault", "error") and b_status not in ("fault", "error"):
        failures.append(
            {
                "code": "status_regression",
                "metric": "status",
                "baseline": b_status,
                "candidate": c_status,
                "message": f"run status regressed: {b_status} -> {c_status}",
            }
        )

    # 2. New gpu_validation_errors
    if not config.allow_validation_errors:
        gve = health.get("gpu_validation_errors", {})
        b_v, c_v = gve.get("baseline"), gve.get("candidate")
        if b_v is not None and c_v is not None and c_v > b_v:
            failures.append(
                {
                    "code": "gpu_validation_errors",
                    "metric": "gpu_validation_errors",
                    "baseline": b_v,
                    "candidate": c_v,
                    "message": f"new GPU validation errors: {b_v} -> {c_v} (+{c_v - b_v})",
                }
            )

    # 3. New page_errors
    if not config.allow_page_errors:
        pe = health.get("page_errors", {})
        b_p, c_p = pe.get("baseline"), pe.get("candidate")
        if b_p is not None and c_p is not None and c_p > b_p:
            failures.append(
                {
                    "code": "page_errors",
                    "metric": "page_errors",
                    "baseline": b_p,
                    "candidate": c_p,
                    "message": f"new page errors: {b_p} -> {c_p} (+{c_p - b_p})",
                }
            )

    # 4. New deviceLostCount
    if not config.allow_device_lost:
        dl = health.get("deviceLostCount", {})
        b_d, c_d = dl.get("baseline"), dl.get("candidate")
        if b_d is not None and c_d is not None and c_d > b_d:
            failures.append(
                {
                    "code": "device_lost",
                    "metric": "deviceLostCount",
                    "baseline": b_d,
                    "candidate": c_d,
                    "message": f"new WebGPU device-lost events: {b_d} -> {c_d} (+{c_d - b_d})",
                }
            )

    # 5. FIRST_VISIBLE_FRAME regression > --time-tolerance
    fvf = milestones.get("FIRST_VISIBLE_FRAME")
    if isinstance(fvf, Mapping):
        b_ms = fvf.get("baseline_ms")
        c_ms = fvf.get("candidate_ms")
        if b_ms is not None and c_ms is None:
            failures.append(
                {
                    "code": "first_visible_frame_missing",
                    "metric": "FIRST_VISIBLE_FRAME",
                    "baseline": b_ms,
                    "candidate": None,
                    "message": f"FIRST_VISIBLE_FRAME vanished (baseline {b_ms:.1f} ms -> missing)",
                }
            )
        elif b_ms is not None and c_ms is not None and b_ms > 0.0:
            delta_ms = c_ms - b_ms
            rel_slowdown = delta_ms / b_ms
            allowed_ms = max(config.time_floor_ms, b_ms * config.time_tolerance)
            if delta_ms > allowed_ms:
                failures.append(
                    {
                        "code": "first_visible_frame",
                        "metric": "FIRST_VISIBLE_FRAME",
                        "baseline": b_ms,
                        "candidate": c_ms,
                        "delta_ms": _round_clean(delta_ms, 2),
                        "rel_change": _round_clean(rel_slowdown, 4),
                        "tolerance": config.time_tolerance,
                        "message": (
                            f"FIRST_VISIBLE_FRAME regressed by +{delta_ms / 1000.0:.2f}s "
                            f"(+{rel_slowdown * 100.0:.1f}% > {config.time_tolerance * 100.0:.1f}% tolerance; "
                            f"{b_ms / 1000.0:.2f}s -> {c_ms / 1000.0:.2f}s)"
                        ),
                    }
                )

    # 6. FPS drop > --fps-tolerance
    for fps_key in ("present_fps_avg", "fps_steady_avg", "fps_p50_window"):
        entry = health.get(fps_key, {})
        b_fps = entry.get("baseline")
        c_fps = entry.get("candidate")
        if b_fps is not None and c_fps is not None and b_fps > 0.0:
            rel_drop = (b_fps - c_fps) / b_fps
            if rel_drop > config.fps_tolerance:
                failures.append(
                    {
                        "code": "fps_drop",
                        "metric": fps_key,
                        "baseline": b_fps,
                        "candidate": c_fps,
                        "rel_drop": _round_clean(rel_drop, 4),
                        "tolerance": config.fps_tolerance,
                        "message": (
                            f"{fps_key} dropped by -{rel_drop * 100.0:.1f}% "
                            f"(> {config.fps_tolerance * 100.0:.1f}% tolerance; "
                            f"{b_fps:.2f} -> {c_fps:.2f} fps)"
                        ),
                    }
                )

    # 7. Newly regressed issue pipelines (render + compute) when comparable
    if not config.allow_pipeline_regressions and pipelines.get("comparable"):
        for reg in pipelines.get("render", {}).get("regressed", []):
            reasons_txt = ", ".join(reg.get("reasons") or ())
            failures.append(
                {
                    "code": "pipeline_regression",
                    "metric": "render_pipeline",
                    "pipeline": reg.get("label"),
                    "change": reg.get("change"),
                    "reasons": list(reg.get("reasons") or ()),
                    "message": f"render pipeline regressed ({reg.get('label')}): {reasons_txt}",
                }
            )
        for reg in pipelines.get("compute", {}).get("regressed", []):
            reasons_txt = ", ".join(reg.get("reasons") or ())
            failures.append(
                {
                    "code": "pipeline_regression",
                    "metric": "compute_pipeline",
                    "pipeline": f"cs={reg.get('csHash')}",
                    "change": reg.get("change"),
                    "reasons": list(reg.get("reasons") or ()),
                    "message": f"compute pipeline regressed (cs={reg.get('csHash')}): {reasons_txt}",
                }
            )

    return {
        "failed": bool(failures),
        "failure_count": len(failures),
        "config": {
            "time_tolerance": config.time_tolerance,
            "time_floor_ms": config.time_floor_ms,
            "fps_tolerance": config.fps_tolerance,
            "allow_validation_errors": config.allow_validation_errors,
            "allow_page_errors": config.allow_page_errors,
            "allow_device_lost": config.allow_device_lost,
            "allow_pipeline_regressions": config.allow_pipeline_regressions,
        },
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Main diff entry point
# ---------------------------------------------------------------------------


def diff_browser_runs(
    baseline: BrowserRunData | Mapping[str, Any] | str | Path,
    candidate: BrowserRunData | Mapping[str, Any] | str | Path,
    *,
    baseline_label: str | None = None,
    candidate_label: str | None = None,
    regression_config: RegressionConfig | None = None,
    time_tolerance: float | None = None,
    time_floor_ms: float | None = None,
    fps_tolerance: float | None = None,
) -> dict[str, Any]:
    """Compute a complete, strictly-sanitized side-by-side diff of two Chrome boot runs."""
    base_run = _coerce_run_data(baseline, label=baseline_label, default_label="baseline")
    cand_run = _coerce_run_data(candidate, label=candidate_label, default_label="candidate")

    cfg = regression_config or RegressionConfig()
    if time_tolerance is not None or time_floor_ms is not None or fps_tolerance is not None:
        cfg = RegressionConfig(
            time_tolerance=cfg.time_tolerance if time_tolerance is None else float(time_tolerance),
            time_floor_ms=cfg.time_floor_ms if time_floor_ms is None else float(time_floor_ms),
            fps_tolerance=cfg.fps_tolerance if fps_tolerance is None else float(fps_tolerance),
            allow_validation_errors=cfg.allow_validation_errors,
            allow_page_errors=cfg.allow_page_errors,
            allow_device_lost=cfg.allow_device_lost,
            allow_pipeline_regressions=cfg.allow_pipeline_regressions,
        )

    overview_base = _extract_overview(base_run)
    overview_cand = _extract_overview(cand_run)
    milestones = _diff_milestones(_extract_milestones(base_run), _extract_milestones(cand_run))
    health = _diff_health(_extract_health_metrics(base_run), _extract_health_metrics(cand_run))
    io_diff = _diff_io(_extract_io_stats(base_run), _extract_io_stats(cand_run))
    render_state = _diff_render_state(_extract_render_state(base_run), _extract_render_state(cand_run))
    pipelines = _diff_pipeline_diagnostics(
        _extract_pipeline_diagnostics(base_run),
        _extract_pipeline_diagnostics(cand_run),
    )

    notes: list[str] = []
    if (
        overview_base.get("gpu_adapter")
        and overview_cand.get("gpu_adapter")
        and overview_base["gpu_adapter"] != overview_cand["gpu_adapter"]
    ):
        notes.append(
            f"GPU adapter differs: {overview_base['gpu_adapter']} vs {overview_cand['gpu_adapter']}"
        )
    if render_state["baseline_available"] != render_state["candidate_available"]:
        missing_side = "baseline" if not render_state["baseline_available"] else "candidate"
        notes.append(f"render_state telemetry unavailable on {missing_side} (legacy pre-#2415 report)")
    if pipelines["baseline_available"] != pipelines["candidate_available"]:
        missing_side = "baseline" if not pipelines["baseline_available"] else "candidate"
        notes.append(f"pipeline_diagnostics unavailable on {missing_side} (legacy pre-#2415 report)")

    regression = _evaluate_regressions(
        overview_base,
        overview_cand,
        milestones,
        health,
        pipelines,
        cfg,
    )

    result = {
        "schema": DIFF_SCHEMA,
        "schema_version": DIFF_SCHEMA_VERSION,
        "baseline": overview_base,
        "candidate": overview_cand,
        "notes": notes,
        "milestones": milestones,
        "health": health,
        "io": io_diff,
        "render_state": render_state,
        "pipeline_diagnostics": pipelines,
        "regression": regression,
    }
    return sanitize_value(result)


# ---------------------------------------------------------------------------
# Formatters (text, Markdown, JSON)
# ---------------------------------------------------------------------------


def _fmt_num(val: Any, unit: str = "", digits: int = 2) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, int) and not isinstance(val, bool):
        return f"{val:,}{(' ' + unit) if unit and unit not in ('%', 'x') else unit}"
    if isinstance(val, float):
        if unit in ("%", "x"):
            return f"{val:.{digits}f}{unit}"
        return f"{val:.{digits}f}{(' ' + unit) if unit else ''}"
    return sanitize_text(str(val))


def _fmt_signed(val: Any, unit: str = "", digits: int = 2) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, int) and not isinstance(val, bool):
        sign = "+" if val > 0 else ""
        suffix = f" {unit}" if unit and unit not in ("%", "x", "pp") else unit
        return f"{sign}{val:,}{suffix}"
    if isinstance(val, float):
        sign = "+" if val > 0.0 else ""
        suffix = f" {unit}" if unit and unit not in ("%", "x", "pp") else unit
        return f"{sign}{val:.{digits}f}{suffix}"
    return sanitize_text(str(val))


def _fmt_time_pair(entry: Mapping[str, Any]) -> tuple[str, str, str]:
    unit = entry.get("unit", "ms")
    if unit == "s":
        b_str = f"{entry['baseline_s']:.2f}s" if entry.get("baseline_s") is not None else "n/a"
        c_str = f"{entry['candidate_s']:.2f}s" if entry.get("candidate_s") is not None else "n/a"
        d_str = _fmt_signed(entry.get("delta_s"), "s", digits=2) if entry.get("delta_s") is not None else "n/a"
        return b_str, c_str, d_str
    b_ms, c_ms, d_ms = entry.get("baseline_ms"), entry.get("candidate_ms"), entry.get("delta_ms")
    use_s = max(abs(b_ms or 0.0), abs(c_ms or 0.0)) >= 1000.0
    if use_s:
        b_str = f"{b_ms / 1000.0:.2f}s" if b_ms is not None else "n/a"
        c_str = f"{c_ms / 1000.0:.2f}s" if c_ms is not None else "n/a"
        d_str = _fmt_signed(d_ms / 1000.0, "s", digits=2) if d_ms is not None else "n/a"
    else:
        b_str = f"{b_ms:.1f}ms" if b_ms is not None else "n/a"
        c_str = f"{c_ms:.1f}ms" if c_ms is not None else "n/a"
        d_str = _fmt_signed(d_ms, "ms", digits=1) if d_ms is not None else "n/a"
    return b_str, c_str, d_str


def _render_ascii_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    fmt = "  ".join(f"{{:<{w}}}" if i == 0 else f"{{:>{w}}}" for i, w in enumerate(widths))
    sep = "  ".join("-" * w for w in widths)
    lines = [fmt.format(*headers), sep]
    for row in rows:
        lines.append(fmt.format(*row))
    return lines


def _escape_md(text: str) -> str:
    return sanitize_text(text).replace("|", "\\|")


def _render_md_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    aligns = [":---" if i == 0 else "---:" for i in range(len(headers))]
    lines = [
        "| " + " | ".join(_escape_md(h) for h in headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_escape_md(c) for c in row) + " |")
    return lines


def _health_rows(diff: Mapping[str, Any]) -> list[tuple[str, str, str, str, str]]:
    health = diff.get("health") or {}
    rows: list[tuple[str, str, str, str, str]] = []
    display_specs = (
        ("present_fps_avg", "fps", 2),
        ("fps_p50_window", "fps", 2),
        ("fps_steady_avg", "fps", 2),
        ("windows_ge_30fps_pct", "%", 1),
        ("draws_real_pack", "", 0),
        ("fallback_draws", "", 0),
        ("gpu_validation_errors", "", 0),
        ("page_errors", "", 0),
        ("deviceLostCount", "", 0),
        ("coalescedPresents", "", 0),
        ("oversizedWgslFallbacks", "", 0),
        ("gpu_memory.total_live", "MB", 2),
        ("js_heap_mb.used", "MB", 2),
    )
    for key, unit, digits in display_specs:
        entry = health.get(key) or {}
        if entry.get("baseline") is None and entry.get("candidate") is None:
            continue
        delta_unit = "pp" if unit == "%" else unit
        rows.append(
            (
                key,
                _fmt_num(entry.get("baseline"), unit, digits),
                _fmt_num(entry.get("candidate"), unit, digits),
                _fmt_signed(entry.get("delta"), delta_unit, digits),
                str(entry.get("status") or "n/a"),
            )
        )
    return rows


def _io_rows(diff: Mapping[str, Any]) -> list[tuple[str, str, str, str, str]]:
    io_block = diff.get("io") or {}
    metrics = io_block.get("metrics") or {}
    rows: list[tuple[str, str, str, str, str]] = []
    display_specs = (
        ("read_amplification", "x", 2, "x"),
        ("bytes_fetched_gb", "GB", 3, "GB"),
        ("bytes_transferred_gb", "GB", 3, "GB"),
        ("opfs_hit_rate_pct", "%", 1, "pp"),
        ("opfsHits", "", 0, ""),
        ("opfsMisses", "", 0, ""),
        ("slabCacheHits", "", 0, ""),
        ("slabCacheMisses", "", 0, ""),
        ("syncFastPathHits", "", 0, ""),
        ("avgReadMs", "ms", 2, "ms"),
    )
    for key, unit, digits, delta_unit in display_specs:
        entry = metrics.get(key) or {}
        if entry.get("baseline") is None and entry.get("candidate") is None:
            continue
        rows.append(
            (
                key,
                _fmt_num(entry.get("baseline"), unit, digits),
                _fmt_num(entry.get("candidate"), unit, digits),
                _fmt_signed(entry.get("delta"), delta_unit, digits),
                str(entry.get("status") or "n/a"),
            )
        )
    return rows


def _render_state_rows(diff: Mapping[str, Any]) -> list[tuple[str, str, str, str, str]]:
    rs = diff.get("render_state") or {}
    counters = rs.get("counters") or {}
    rows: list[tuple[str, str, str, str, str]] = []
    for key, entry in counters.items():
        b_v = entry.get("baseline")
        c_v = entry.get("candidate")
        if b_v is None and c_v is None:
            continue
        # Always include non-zero or changed counters; omit all-zero core counters only if not changed
        if key not in CORE_RENDER_STATE_COUNTERS and (b_v or 0) == 0 and (c_v or 0) == 0:
            continue
        rows.append(
            (
                key,
                _fmt_num(b_v, "", 0),
                _fmt_num(c_v, "", 0),
                _fmt_signed(entry.get("delta"), "", 0),
                str(entry.get("status") or "n/a"),
            )
        )
    return rows


def format_text(diff: Mapping[str, Any]) -> str:
    """Render a compact terminal-friendly diff table."""
    base = diff.get("baseline") or {}
    cand = diff.get("candidate") or {}
    b_lbl = sanitize_text(str(base.get("label") or "baseline"))
    c_lbl = sanitize_text(str(cand.get("label") or "candidate"))
    reg = diff.get("regression") or {}
    verdict = "FAIL" if reg.get("failed") else "PASS"

    lines: list[str] = [
        f"Browser Boot Diff: {b_lbl} -> {c_lbl}  [gate: {verdict}]",
        (
            f"  baseline : status={sanitize_text(str(base.get('status')))} "
            f"phase={sanitize_text(str(base.get('phase')))} "
            f"mode={sanitize_text(str(base.get('mode')))} "
            f"adapter={sanitize_text(str(base.get('gpu_adapter') or 'n/a'))}"
        ),
        (
            f"  candidate: status={sanitize_text(str(cand.get('status')))} "
            f"phase={sanitize_text(str(cand.get('phase')))} "
            f"mode={sanitize_text(str(cand.get('mode')))} "
            f"adapter={sanitize_text(str(cand.get('gpu_adapter') or 'n/a'))}"
        ),
    ]
    for note in diff.get("notes") or ():
        lines.append(f"  note: {sanitize_text(str(note))}")

    # Milestones
    ms_rows: list[tuple[str, str, str, str, str]] = []
    for key, entry in (diff.get("milestones") or {}).items():
        if entry.get("baseline_ms") is None and entry.get("candidate_ms") is None:
            continue
        b_s, c_s, d_s = _fmt_time_pair(entry)
        ms_rows.append((key, b_s, c_s, d_s, str(entry.get("speedup_label") or "n/a")))
    if ms_rows:
        lines.append("")
        lines.append("Milestones:")
        lines.extend(_render_ascii_table(("Milestone", b_lbl, c_lbl, "Delta", "Speedup"), ms_rows))

    # Frame pacing & health
    h_rows = _health_rows(diff)
    if h_rows:
        lines.append("")
        lines.append("Frame Pacing & Health:")
        lines.extend(_render_ascii_table(("Metric", b_lbl, c_lbl, "Delta", "Status"), h_rows))

    # IO & OPFS
    io_rows = _io_rows(diff)
    if io_rows:
        lines.append("")
        lines.append("IO & OPFS:")
        lines.extend(_render_ascii_table(("Metric", b_lbl, c_lbl, "Delta", "Status"), io_rows))

    # Render state
    rs = diff.get("render_state") or {}
    rs_rows = _render_state_rows(diff)
    if rs_rows or (rs.get("warnings") or {}).get("new") or (rs.get("warnings") or {}).get("resolved"):
        lines.append("")
        lines.append("Render-State Diagnostics:")
        if rs_rows:
            lines.extend(_render_ascii_table(("Counter", b_lbl, c_lbl, "Delta", "Status"), rs_rows))
        warns = rs.get("warnings") or {}
        if warns.get("new"):
            lines.append(f"  New warnings ({len(warns['new'])}):")
            for w in warns["new"]:
                lines.append(f"    + {sanitize_text(str(w))}")
        if warns.get("resolved"):
            lines.append(f"  Resolved warnings ({len(warns['resolved'])}):")
            for w in warns["resolved"]:
                lines.append(f"    - {sanitize_text(str(w))}")

    # Pipeline diagnostics
    pd = diff.get("pipeline_diagnostics") or {}
    if pd.get("baseline_available") or pd.get("candidate_available"):
        lines.append("")
        lines.append("Pipeline Diagnostics:")
        r_block = pd.get("render") or {}
        c_block = pd.get("compute") or {}
        lines.append(
            f"  render pipelines : baseline={r_block.get('baseline_count', 0)}, "
            f"candidate={r_block.get('candidate_count', 0)}, "
            f"new={len(r_block.get('new') or ())}, "
            f"missing={len(r_block.get('missing') or ())}, "
            f"regressed={len(r_block.get('regressed') or ())}, "
            f"improved={len(r_block.get('improved') or ())}"
        )
        lines.append(
            f"  compute pipelines: baseline={c_block.get('baseline_count', 0)}, "
            f"candidate={c_block.get('candidate_count', 0)}, "
            f"new={len(c_block.get('new') or ())}, "
            f"missing={len(c_block.get('missing') or ())}, "
            f"regressed={len(c_block.get('regressed') or ())}, "
            f"improved={len(c_block.get('improved') or ())}"
        )
        for item in r_block.get("regressed") or ():
            lines.append(f"  [REGRESSED render] {item['label']} -> {', '.join(item.get('reasons') or ())}")
        for item in r_block.get("improved") or ():
            lines.append(f"  [IMPROVED render]  {item['label']} -> {', '.join(item.get('resolved') or ())}")
        for item in r_block.get("new") or ():
            tag = f" (issues: {', '.join(item['issues'])})" if item.get("issues") else ""
            lines.append(f"  [NEW render]       {item['label']} draws={item.get('draws', 0)}{tag}")
        for item in r_block.get("missing") or ():
            lines.append(f"  [MISSING render]   {item['label']} draws={item.get('draws', 0)}")
        for item in c_block.get("regressed") or ():
            lines.append(f"  [REGRESSED compute] cs={item['csHash']} -> {', '.join(item.get('reasons') or ())}")
        for item in c_block.get("improved") or ():
            lines.append(f"  [IMPROVED compute]  cs={item['csHash']} -> {', '.join(item.get('resolved') or ())}")
        for item in c_block.get("new") or ():
            lines.append(f"  [NEW compute]       cs={item['csHash']} dispatches={item.get('dispatches', 0)}")
        for item in c_block.get("missing") or ():
            lines.append(f"  [MISSING compute]   cs={item['csHash']} dispatches={item.get('dispatches', 0)}")

    # Regression summary
    if reg.get("failures"):
        lines.append("")
        lines.append(f"Regressions ({len(reg['failures'])}):")
        for fail in reg["failures"]:
            lines.append(f"  - {sanitize_text(str(fail.get('message') or fail.get('code')))}")

    return "\n".join(lines) + "\n"


def format_markdown(diff: Mapping[str, Any]) -> str:
    """Render GitHub-PR-ready sanitized Markdown tables."""
    base = diff.get("baseline") or {}
    cand = diff.get("candidate") or {}
    b_lbl = _escape_md(str(base.get("label") or "baseline"))
    c_lbl = _escape_md(str(cand.get("label") or "candidate"))
    reg = diff.get("regression") or {}
    verdict = "FAIL" if reg.get("failed") else "PASS"

    lines: list[str] = [
        f"### Browser Boot Diff: `{b_lbl}` -> `{c_lbl}` ({verdict})",
        "",
        (
            f"- **Baseline:** status=`{_escape_md(str(base.get('status')))}`, "
            f"phase=`{_escape_md(str(base.get('phase')))}`, "
            f"adapter=`{_escape_md(str(base.get('gpu_adapter') or 'n/a'))}`"
        ),
        (
            f"- **Candidate:** status=`{_escape_md(str(cand.get('status')))}`, "
            f"phase=`{_escape_md(str(cand.get('phase')))}`, "
            f"adapter=`{_escape_md(str(cand.get('gpu_adapter') or 'n/a'))}`"
        ),
    ]
    for note in diff.get("notes") or ():
        lines.append(f"- **Note:** {sanitize_text(str(note))}")

    # Milestones
    ms_rows: list[tuple[str, str, str, str, str]] = []
    for key, entry in (diff.get("milestones") or {}).items():
        if entry.get("baseline_ms") is None and entry.get("candidate_ms") is None:
            continue
        b_s, c_s, d_s = _fmt_time_pair(entry)
        ms_rows.append((f"`{key}`", b_s, c_s, d_s, str(entry.get("speedup_label") or "n/a")))
    if ms_rows:
        lines.extend(["", "#### Milestones", ""])
        lines.extend(_render_md_table(("Milestone", b_lbl, c_lbl, "Delta", "Speedup"), ms_rows))

    # Frame pacing & health
    h_rows = _health_rows(diff)
    if h_rows:
        lines.extend(["", "#### Frame Pacing & Health", ""])
        md_h = [(f"`{r[0]}`", r[1], r[2], r[3], r[4]) for r in h_rows]
        lines.extend(_render_md_table(("Metric", b_lbl, c_lbl, "Delta", "Status"), md_h))

    # IO & OPFS
    io_rows = _io_rows(diff)
    if io_rows:
        lines.extend(["", "#### IO & OPFS", ""])
        md_io = [(f"`{r[0]}`", r[1], r[2], r[3], r[4]) for r in io_rows]
        lines.extend(_render_md_table(("Metric", b_lbl, c_lbl, "Delta", "Status"), md_io))

    # Render state
    rs = diff.get("render_state") or {}
    rs_rows = _render_state_rows(diff)
    warns = rs.get("warnings") or {}
    if rs_rows or warns.get("new") or warns.get("resolved"):
        lines.extend(["", "#### Render-State Diagnostics", ""])
        if rs_rows:
            md_rs = [(f"`{r[0]}`", r[1], r[2], r[3], r[4]) for r in rs_rows]
            lines.extend(_render_md_table(("Counter", b_lbl, c_lbl, "Delta", "Status"), md_rs))
        if warns.get("new"):
            lines.append("")
            lines.append(f"**New warnings ({len(warns['new'])}):**")
            for w in warns["new"]:
                lines.append(f"- `{_escape_md(str(w))}`")
        if warns.get("resolved"):
            lines.append("")
            lines.append(f"**Resolved warnings ({len(warns['resolved'])}):**")
            for w in warns["resolved"]:
                lines.append(f"- `{_escape_md(str(w))}`")

    # Pipeline diagnostics
    pd = diff.get("pipeline_diagnostics") or {}
    if pd.get("baseline_available") or pd.get("candidate_available"):
        r_block = pd.get("render") or {}
        c_block = pd.get("compute") or {}
        lines.extend(["", "#### Pipeline Diagnostics", ""])
        lines.append(
            f"- **Render pipelines:** baseline `{r_block.get('baseline_count', 0)}` -> "
            f"candidate `{r_block.get('candidate_count', 0)}` "
            f"(new: `{len(r_block.get('new') or ())}`, missing: `{len(r_block.get('missing') or ())}`, "
            f"regressed: `{len(r_block.get('regressed') or ())}`, improved: `{len(r_block.get('improved') or ())}`)"
        )
        lines.append(
            f"- **Compute pipelines:** baseline `{c_block.get('baseline_count', 0)}` -> "
            f"candidate `{c_block.get('candidate_count', 0)}` "
            f"(new: `{len(c_block.get('new') or ())}`, missing: `{len(c_block.get('missing') or ())}`, "
            f"regressed: `{len(c_block.get('regressed') or ())}`, improved: `{len(c_block.get('improved') or ())}`)"
        )
        for item in r_block.get("regressed") or ():
            lines.append(f"- **Regressed render:** `{_escape_md(item['label'])}` ({_escape_md(', '.join(item.get('reasons') or ()))})")
        for item in r_block.get("improved") or ():
            lines.append(f"- **Improved render:** `{_escape_md(item['label'])}` ({_escape_md(', '.join(item.get('resolved') or ()))})")
        for item in r_block.get("new") or ():
            issues_suffix = f" (issues: {_escape_md(', '.join(item['issues']))})" if item.get("issues") else ""
            lines.append(f"- **New render:** `{_escape_md(item['label'])}` (draws=`{item.get('draws', 0)}`){issues_suffix}")
        for item in r_block.get("missing") or ():
            lines.append(f"- **Missing render:** `{_escape_md(item['label'])}` (baseline draws=`{item.get('draws', 0)}`)")
        for item in c_block.get("regressed") or ():
            lines.append(f"- **Regressed compute:** `cs={_escape_md(item['csHash'])}` ({_escape_md(', '.join(item.get('reasons') or ()))})")
        for item in c_block.get("improved") or ():
            lines.append(f"- **Improved compute:** `cs={_escape_md(item['csHash'])}` ({_escape_md(', '.join(item.get('resolved') or ()))})")
        for item in c_block.get("new") or ():
            lines.append(f"- **New compute:** `cs={_escape_md(item['csHash'])}` (dispatches=`{item.get('dispatches', 0)}`)")
        for item in c_block.get("missing") or ():
            lines.append(f"- **Missing compute:** `cs={_escape_md(item['csHash'])}` (baseline dispatches=`{item.get('dispatches', 0)}`)")

    if reg.get("failures"):
        lines.extend(["", f"#### Regression Gate Failures ({len(reg['failures'])})", ""])
        for fail in reg["failures"]:
            lines.append(f"- {_escape_md(str(fail.get('message') or fail.get('code')))}")

    return "\n".join(lines) + "\n"


def format_json(diff: Mapping[str, Any]) -> str:
    """Render sanitized, deterministic JSON."""
    return json.dumps(sanitize_value(diff), indent=2, sort_keys=False) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="browser_boot_diff.py",
        description=(
            "Side-by-side Chrome / Browser Wasm64 boot diff & pipeline regression analyzer "
            "(accepts two run directories or two boot-report.json paths)."
        ),
    )
    parser.add_argument(
        "baseline",
        type=Path,
        help="Baseline run directory (containing boot-report.json) or path to boot-report.json",
    )
    parser.add_argument(
        "candidate",
        type=Path,
        help="Candidate run directory (containing boot-report.json) or path to boot-report.json",
    )
    parser.add_argument(
        "--format",
        choices=("text", "markdown", "json"),
        default="text",
        help="Output format (default: text)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output file path (UTF-8); prints to stdout when omitted",
    )
    parser.add_argument(
        "--baseline-label",
        type=str,
        default=None,
        help="Optional sanitized display label for baseline run",
    )
    parser.add_argument(
        "--candidate-label",
        type=str,
        default=None,
        help="Optional sanitized display label for candidate run",
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 1 when any configured regression threshold fails",
    )
    parser.add_argument(
        "--time-tolerance",
        type=float,
        default=0.15,
        metavar="REL",
        help="Relative slowdown tolerance for FIRST_VISIBLE_FRAME (default: 0.15 = 15%%)",
    )
    parser.add_argument(
        "--time-floor-ms",
        type=float,
        default=0.0,
        metavar="MS",
        help="Optional absolute timing floor in ms for FIRST_VISIBLE_FRAME (default: 0.0)",
    )
    parser.add_argument(
        "--fps-tolerance",
        type=float,
        default=0.10,
        metavar="REL",
        help="Relative FPS drop tolerance for FPS metrics (default: 0.10 = 10%%)",
    )
    parser.add_argument(
        "--allow-pipeline-regressions",
        action="store_true",
        help="Do not fail regression gate on newly regressed issue pipelines",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code in (0, None) else 2

    if args.time_tolerance < 0.0 or args.time_floor_ms < 0.0 or args.fps_tolerance < 0.0:
        print("error: tolerances must be non-negative", file=sys.stderr)
        return 2
    if not (math.isfinite(args.time_tolerance) and math.isfinite(args.time_floor_ms) and math.isfinite(args.fps_tolerance)):
        print("error: tolerances must be finite numbers", file=sys.stderr)
        return 2

    try:
        base_run = load_browser_run(args.baseline, label=args.baseline_label, default_label="baseline")
        cand_run = load_browser_run(args.candidate, label=args.candidate_label, default_label="candidate")
    except InputError as exc:
        print(f"error: {sanitize_text(str(exc))}", file=sys.stderr)
        return 2

    cfg = RegressionConfig(
        time_tolerance=args.time_tolerance,
        time_floor_ms=args.time_floor_ms,
        fps_tolerance=args.fps_tolerance,
        allow_pipeline_regressions=bool(args.allow_pipeline_regressions),
    )
    diff = diff_browser_runs(base_run, cand_run, regression_config=cfg)

    if args.format == "json":
        rendered = format_json(diff)
    elif args.format == "markdown":
        rendered = format_markdown(diff)
    else:
        rendered = format_text(diff)

    if args.out is not None:
        try:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(rendered, encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write output file: {sanitize_text(str(exc))}", file=sys.stderr)
            return 2
    else:
        sys.stdout.write(rendered)

    if args.fail_on_regression and diff["regression"]["failed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
