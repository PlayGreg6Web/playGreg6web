#!/usr/bin/env python3
"""Sanitized runtime-diagnostics summarizer for browser boot reports and digests.

Pure-Python stdlib-only helper that extracts `runtimeDiagnostics` from browser
telemetry/probe payloads and produces:
  1. A compact, strictly sanitized dict for `boot-report.json` (`runtime_diagnostics`).
  2. Concise human-readable lines for `digest.txt` and runner stdout.

All host paths and active usernames are stripped, and partial or malformed fields
are handled gracefully without raising.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Mapping, Sequence
try:
    from .wasm_symbol_resolver import format_linear_memory_extra_lines as _format_lm_extra
except ImportError:  # pragma: no cover
    from wasm_symbol_resolver import format_linear_memory_extra_lines as _format_lm_extra

MAX_BLOCKED_WAITS = 5
MAX_BLOCKED_SYNC = 5
# Every blocked wait / sync wait (with caller) goes into "all" when there are more than the top 5
# (#2419: the stuck one was among the dropped ones); bounded like the runtime's census.
MAX_BLOCKED_ALL = 64
MAX_WATCHED_SECTIONS = 64
# Per-second I/O and wait timeline (runtime `io_timeline`, runtime/os/io_timeline.h): the runtime caps its series
# at 600 rows; the same bound here keeps a hostile or corrupt payload from growing the report.
MAX_IO_TIMELINE_ROWS = 600
MAX_IO_TIMELINE_MILESTONES = 64
MAX_PENDING_CATEGORIES = 5
MAX_ACTIVE_THREADS = 16
MAX_GPU_TABLE_ENTRIES = 5
MAX_REASON_KEYS = 16
MAX_DEBUG_STATE_LEN = 256
MAX_LABEL_LEN = 128

_GPU_SECTION_KEYS: frozenset[str] = frozenset(
    {
        "texture_budget",
        "textureBudget",
        "binding_fallbacks",
        "bindingFallbacks",
        "gpu_drop_table",
        "gpuDropTable",
        "ro_pack",
        "roPack",
        "st_spill",
        "stSpill",
        "rect_list",
        "rectList",
        "layout_over_limit",
        "layoutOverLimit",
        "shader_module_lru",
        "shaderModuleLru",
        "indirect_skips",
        "indirectSkips",
    }
)

_SECTION_KEYS: frozenset[str] = frozenset(
    {
        "dstorage",
        "streaming_drain",
        "guest_window",
        "blocked_waits",
        "blocked_sync",
        "live_threads",
        "worker_error",
        "workerError",
        "gpu_readback",
        "io_timeline",
        "linear_memory",
        *_GPU_SECTION_KEYS,
    }
)

_UNC_BS_PATH_RE = re.compile(r"\\\\[^\s\"'<>|,;()\[\]]+")
_UNC_FS_PATH_RE = re.compile(r"(?<!:)//[^\s\"'<>|,;()\[\]]+")
_WINDOWS_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s\"'<>|,;()\[\]]*")
_POSIX_PATH_RE = re.compile(
    r"/(?:Users|home|tmp|var|opt|root|mnt|private|etc|usr|Library|Volumes)/[^\s\"'<>|,;()\[\]]*"
)
_CTRL_AND_WS_RE = re.compile(r"[\x00-\x1f\x7f\s]+")

_OOM_ERROR_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:Uncaught\s+)?RangeError:\s*Array buffer allocation failed[^\r\n]*", re.IGNORECASE),
    re.compile(r"Array buffer allocation failed[^\r\n]*", re.IGNORECASE),
    re.compile(
        r"(?:Uncaught\s+)?RangeError:\s*WebAssembly\.Memory\b[^\r\n]*(?:could not allocate|out of memory|allocation failed)[^\r\n]*",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:WebAssembly(?:\.Memory)?|Wasm64|SharedArrayBuffer|ArrayBuffer|JS heap)\b[^\r\n]*(?:out of memory|allocation failed|could not allocate)[^\r\n]*",
        re.IGNORECASE,
    ),
    re.compile(r"(?:Uncaught\s+)?(?:RangeError|FatalError|Error):\s*[^\r\n]*out of memory[^\r\n]*", re.IGNORECASE),
)

_FATAL_WORKER_LOG_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"loader worker error:\s*(.+)", re.IGNORECASE),
    re.compile(r"pthread worker error:\s*(.+)", re.IGNORECASE),
    re.compile(r"(?:fatal|wasm)\s+worker\s+error(?::\s*|\s+)(.+)", re.IGNORECASE),
    re.compile(r"Wasm64 loader worker error[^\r\n]*", re.IGNORECASE),
    re.compile(r"Uncaught\s+(?:RangeError|TypeError|ReferenceError|RuntimeError|Error):\s*[^\r\n]+", re.IGNORECASE),
    re.compile(r"\bworker\s+(?:crashed|terminated unexpectedly)\b[^\r\n]*", re.IGNORECASE),
)

_WORKER_ERROR_STATUS_RE = re.compile(r"\bworker\s+error\b", re.IGNORECASE)
_UNCAUGHT_PREFIX_RE = re.compile(r"^Uncaught\s+", re.IGNORECASE)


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
    """Strip Windows/POSIX/UNC host paths and active host usernames."""
    if raw is None:
        return ""
    text = str(raw)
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
    return text


def _sanitize_inline(raw: Any, *, max_len: int = MAX_LABEL_LEN) -> str:
    if raw is None or isinstance(raw, (bytes, bytearray, memoryview)):
        return ""
    if not isinstance(raw, str):
        return ""
    cleaned = _CTRL_AND_WS_RE.sub(" ", sanitize_text(raw)).strip()
    if len(cleaned) > max_len:
        return cleaned[: max(0, max_len - 3)].rstrip() + "..."
    return cleaned


def _coerce_non_neg_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val if val >= 0 else None
    if isinstance(val, float):
        if math.isfinite(val) and val >= 0.0 and val.is_integer():
            return int(val)
        return None
    return None


def _coerce_non_neg_float(val: Any, *, digits: int = 2) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        if not math.isfinite(fval) or fval < 0.0:
            return None
        return round(fval, digits)
    return None


def _coerce_bool(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    return None


def _sanitize_hex_or_label(raw: Any, *, max_len: int = 64) -> str | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return hex(raw) if raw >= 0 else None
    if isinstance(raw, str):
        cleaned = _sanitize_inline(raw, max_len=max_len)
        return cleaned or None
    return None


def _pick_first_present(mapping: Mapping[str, Any], keys: Sequence[str]) -> tuple[bool, Any]:
    for key in keys:
        if key in mapping:
            return True, mapping[key]
    return False, None


def extract_runtime_diagnostics(payload: Any) -> Mapping[str, Any] | None:
    """Locate `runtimeDiagnostics` inside a telemetry dict, probe dict, or raw snapshot."""
    if not isinstance(payload, Mapping):
        return None

    containers: list[Mapping[str, Any]] = []
    for parent_key in ("boot_state", "bootState", "diagnostics", "bootDiagnostics"):
        sub = payload.get(parent_key)
        if isinstance(sub, Mapping):
            containers.append(sub)

    for container in containers:
        for diag_key in ("runtimeDiagnostics", "runtime_diagnostics"):
            cand = container.get(diag_key)
            if isinstance(cand, Mapping):
                return cand

    for diag_key in ("runtimeDiagnostics", "runtime_diagnostics"):
        cand = payload.get(diag_key)
        if isinstance(cand, Mapping):
            return cand

    if any(key in payload for key in _SECTION_KEYS):
        return payload

    return None


def _summarize_dstorage(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping) or not raw:
        return None
    counter_keys = (
        "requests_completed", "requests_failed", "bytes_delivered",
        "submits", "bcpack_requests", "bcpack_decoded",
    )
    valid_seen = False
    out: dict[str, Any] = {}
    for key in counter_keys:
        parsed = _coerce_non_neg_int(raw.get(key))
        valid_seen = valid_seen or parsed is not None
        out[key] = parsed if parsed is not None else 0
    for key in ("requests_submitted", "physical_page_requests", "decompressed_requests"):
        parsed = _coerce_non_neg_int(raw.get(key))
        if parsed is not None:
            valid_seen = True
            out[key] = parsed
    loaded = _coerce_bool(raw.get("bcpack_tables_loaded"))
    if loaded is not None:
        valid_seen = True
        out["bcpack_tables_loaded"] = loaded
    raw_fmts = raw.get("bcpack_formats")
    if isinstance(raw_fmts, str):
        valid_seen = True
        out["bcpack_formats"] = _sanitize_inline(raw_fmts, max_len=MAX_LABEL_LEN)
    raw_debug = raw.get("debug_state")
    if isinstance(raw_debug, str):
        valid_seen = True
        out["debug_state"] = _sanitize_inline(raw_debug, max_len=MAX_DEBUG_STATE_LEN)
    else:
        out["debug_state"] = ""
    if not valid_seen:
        for secondary in ("requests_cancelled", "file_reads", "coalesced_requests", "live_queues"):
            if _coerce_non_neg_int(raw.get(secondary)) is not None:
                valid_seen = True
                break
    return out if valid_seen else None


def _summarize_streaming_drain(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping) or not raw:
        return None

    valid_seen = False
    avail = _coerce_bool(raw.get("available"))
    if avail is not None:
        valid_seen = True
    else:
        avail = False

    all_sum = _coerce_non_neg_int(raw.get("all_sum"))
    if all_sum is not None:
        valid_seen = True
    else:
        raw_all = raw.get("all")
        if isinstance(raw_all, list):
            all_vals = [_coerce_non_neg_int(v) for v in raw_all]
            valid_vals = [v for v in all_vals if v is not None]
            if valid_vals or len(raw_all) == 0:
                valid_seen = True
                all_sum = sum(valid_vals)
        if all_sum is None:
            all_sum = 0

    threads_in_drain_count = 0
    raw_threads = raw.get("threads_in_drain")
    if isinstance(raw_threads, list):
        valid_seen = True
        threads_in_drain_count = sum(1 for item in raw_threads if _coerce_non_neg_int(item) is not None)
    else:
        explicit_count = _coerce_non_neg_int(raw.get("threads_in_drain_count"))
        if explicit_count is not None:
            valid_seen = True
            threads_in_drain_count = explicit_count

    parsed_categories: list[dict[str, Any]] = []
    raw_pending = raw.get("pending_categories")
    if isinstance(raw_pending, list):
        valid_seen = True
        for item in raw_pending:
            if not isinstance(item, Mapping):
                continue
            cat_idx = _coerce_non_neg_int(item.get("index"))
            if cat_idx is None:
                cat_idx = _coerce_non_neg_int(item.get("category"))
            if cat_idx is None:
                continue
            raw_counters = item.get("counters")
            counters: list[int] = []
            cat_sum: int | None = None
            if isinstance(raw_counters, list):
                counters = [_coerce_non_neg_int(c) or 0 for c in raw_counters]
                cat_sum = sum(counters)
            else:
                cat_sum = _coerce_non_neg_int(item.get("sum"))
                if cat_sum is None:
                    cat_sum = _coerce_non_neg_int(item.get("count"))
            if cat_sum is None or cat_sum <= 0:
                continue
            entry: dict[str, Any] = {"index": cat_idx, "sum": cat_sum}
            if counters:
                entry["counters"] = counters
            parsed_categories.append(entry)

    if not valid_seen:
        return None

    parsed_categories.sort(key=lambda c: (-c["sum"], c["index"]))
    return {
        "available": avail,
        "all_sum": all_sum,
        "threads_in_drain_count": threads_in_drain_count,
        "pending_category_count": len(parsed_categories),
        "pending_categories": parsed_categories[:MAX_PENDING_CATEGORIES],
    }


def _summarize_guest_window(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping) or not raw:
        return None

    valid_seen = False
    enabled = _coerce_bool(raw.get("enabled"))
    if enabled is not None:
        valid_seen = True
    else:
        enabled = False

    int_specs: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("active_write_pins", ("active_write_pins", "activeWritePins")),
        ("suspended_write_pins", ("suspended_write_pins", "suspendedWritePins")),
        ("pin_waiters", ("pin_waiters", "pinWaiters")),
        ("pin_wait_count", ("pin_wait_count", "pinWaitCount")),
    )
    out: dict[str, Any] = {"enabled": enabled}
    for canonical, aliases in int_specs:
        _, val = _pick_first_present(raw, aliases)
        parsed = _coerce_non_neg_int(val)
        if parsed is not None:
            valid_seen = True
            out[canonical] = parsed
        else:
            out[canonical] = 0

    _, raw_wait_ms = _pick_first_present(raw, ("max_pin_wait_ms", "maxPinWaitMs"))
    max_wait_ms = _coerce_non_neg_float(raw_wait_ms, digits=2)
    if max_wait_ms is None:
        _, raw_wait_us = _pick_first_present(raw, ("max_pin_wait_us", "maxPinWaitUs"))
        us_val = _coerce_non_neg_float(raw_wait_us, digits=6)
        if us_val is not None:
            max_wait_ms = round(us_val / 1000.0, 2)
    if max_wait_ms is None:
        _, raw_wait_ns = _pick_first_present(raw, ("max_pin_wait_ns", "maxPinWaitNs"))
        ns_val = _coerce_non_neg_float(raw_wait_ns, digits=6)
        if ns_val is not None:
            max_wait_ms = round(ns_val / 1_000_000.0, 2)

    if max_wait_ms is not None:
        valid_seen = True
        out["max_pin_wait_ms"] = max_wait_ms
    else:
        out["max_pin_wait_ms"] = 0.0

    return out if valid_seen else None


def _extract_list_entries(raw: Any, fallback_keys: Sequence[str]) -> tuple[list[Any] | None, int | None]:
    if isinstance(raw, list):
        return raw, None
    if isinstance(raw, Mapping):
        explicit_total = _coerce_non_neg_int(raw.get("total"))
        for key in fallback_keys:
            items = raw.get(key)
            if isinstance(items, list):
                return items, explicit_total
    return None, None


def _summarize_blocked_waits(raw: Any) -> tuple[dict[str, Any] | None, set[int]]:
    items, explicit_total = _extract_list_entries(raw, ("entries", "waits", "longest"))
    if items is None:
        return None, set()

    entries: list[dict[str, Any]] = []
    blocked_tids: set[int] = set()
    for item in items:
        if not isinstance(item, Mapping):
            continue
        tid = _coerce_non_neg_int(item.get("thread_id"))
        if tid is None:
            tid = _coerce_non_neg_int(item.get("tid"))

        blocked_ms = _coerce_non_neg_float(item.get("blocked_ms"), digits=1)
        if blocked_ms is None:
            blocked_ms = _coerce_non_neg_float(item.get("wait_ms"), digits=1)

        first_obj: Mapping[str, Any] = {}
        raw_objs = item.get("objects")
        if isinstance(raw_objs, list) and raw_objs and isinstance(raw_objs[0], Mapping):
            first_obj = raw_objs[0]

        handle = _sanitize_hex_or_label(first_obj.get("handle"))
        if handle is None:
            handle = _sanitize_hex_or_label(item.get("handle"))

        wait_type = ""
        for cand in (
            first_obj.get("type"),
            first_obj.get("kind"),
            item.get("type"),
            item.get("kind"),
        ):
            cleaned = _sanitize_inline(cand, max_len=64)
            if cleaned:
                wait_type = cleaned
                break

        if tid is None and blocked_ms is None and handle is None and not wait_type:
            continue

        if tid is not None:
            blocked_tids.add(tid)

        entry: dict[str, Any] = {
            "thread_id": tid,
            "blocked_ms": blocked_ms if blocked_ms is not None else 0.0,
            "handle": handle,
            "type": wait_type or "unknown",
        }
        _add_wait_origin(entry, item)
        name = _sanitize_inline(first_obj.get("name"), max_len=64)
        if name:
            entry["name"] = name
        if isinstance(raw_objs, list) and len(raw_objs) > 1:
            more = [
                f"{_sanitize_inline(o.get('type'), max_len=16) or '?'}@{_sanitize_hex_or_label(o.get('handle')) or '?'}"
                for o in raw_objs[1:8]
                if isinstance(o, Mapping)
            ]
            if more:
                entry["more_objects"] = more
        entries.append(entry)

    entries.sort(
        key=lambda e: (
            -float(e["blocked_ms"]),
            e["thread_id"] if e["thread_id"] is not None else (1 << 63),
        )
    )
    total = max(len(entries), explicit_total) if explicit_total is not None else len(entries)
    out: dict[str, Any] = {"total": total, "longest": entries[:MAX_BLOCKED_WAITS]}
    if len(entries) > MAX_BLOCKED_WAITS:
        out["all"] = entries[:MAX_BLOCKED_ALL]
    return out, blocked_tids


def _summarize_blocked_sync(raw: Any) -> dict[str, Any] | None:
    items, explicit_total = _extract_list_entries(raw, ("entries", "waits", "longest"))
    if items is None:
        return None

    entries: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        tid = _coerce_non_neg_int(item.get("tid"))
        if tid is None:
            tid = _coerce_non_neg_int(item.get("thread_id"))

        kind = ""
        for cand in (item.get("kind"), item.get("type"), item.get("primitive")):
            cleaned = _sanitize_inline(cand, max_len=64)
            if cleaned:
                kind = cleaned
                break

        key_val: str | None = None
        for cand_key in ("key", "address", "addr", "va", "handle"):
            key_val = _sanitize_hex_or_label(item.get(cand_key))
            if key_val is not None:
                break

        blocked_ms = _coerce_non_neg_float(item.get("blocked_ms"), digits=1)
        if blocked_ms is None:
            blocked_ms = _coerce_non_neg_float(item.get("wait_ms"), digits=1)

        if tid is None and not kind and key_val is None and blocked_ms is None:
            continue

        entry = {
            "tid": tid,
            "kind": kind or "unknown",
            "key": key_val,
            "blocked_ms": blocked_ms if blocked_ms is not None else 0.0,
        }
        _add_wait_origin(entry, item)
        entries.append(entry)

    entries.sort(
        key=lambda e: (
            -float(e["blocked_ms"]),
            e["tid"] if e["tid"] is not None else (1 << 63),
        )
    )
    total = max(len(entries), explicit_total) if explicit_total is not None else len(entries)
    out: dict[str, Any] = {"total": total, "longest": entries[:MAX_BLOCKED_SYNC]}
    if len(entries) > MAX_BLOCKED_SYNC:
        out["all"] = entries[:MAX_BLOCKED_ALL]
    return out


_GPU_READBACK_KEYS: tuple[str, ...] = (
    "issued",
    "completed",
    "pending",
    "pending_high_water",
    "signals_held",
    "signals_pending",
    "timeouts",
    "readback_timeouts_released",
    "abandoned",
    "abandoned_outstanding",
    "release_after_ms",
    "ring_capacity",
    "ring_issue_slot",
    "ring_done_slot",
    "ring_overflows",
    "ranges_evicted",
    "parked_overflows",
)


def _summarize_gpu_readback(raw: Any) -> dict[str, Any] | None:
    """GPU read-back gate (runtime `gpu_readback`, #2419): counters, timed-out releases, ring positions."""
    if not isinstance(raw, Mapping):
        return None
    out: dict[str, Any] = {}
    for key in _GPU_READBACK_KEYS:
        val = _coerce_non_neg_int(raw.get(key))
        if val is not None:
            out[key] = val
    holding = _coerce_bool(raw.get("holding"))
    if holding is not None:
        out["holding"] = holding
    return out or None


def _sanitize_numeric_tree(raw: Any, depth: int = 0) -> Any:
    """Non-negative ints, hex/label strings and bounded lists/maps of them; anything else is dropped."""
    if depth > 4:
        return None
    if isinstance(raw, Mapping):
        out: dict[str, Any] = {}
        for key, val in list(raw.items())[:64]:
            clean = _sanitize_numeric_tree(val, depth + 1)
            if isinstance(key, str) and clean is not None:
                out[key[:64]] = clean
        return out
    if isinstance(raw, list):
        return [c for c in (_sanitize_numeric_tree(v, depth + 1) for v in raw[:64]) if c is not None]
    if isinstance(raw, str):
        return _sanitize_hex_or_label(raw)
    return _coerce_non_neg_int(raw)


def _summarize_linear_memory(raw: Any) -> dict[str, Any] | None:
    """What the wasm linear memory is made of (runtime `linear_memory`, #2419): kept as reported."""
    if not isinstance(raw, Mapping):
        return None
    out = _sanitize_numeric_tree({k: v for k, v in raw.items() if k != "heap_growth"})
    # Who grew the runtime heap: the first frames above the allocator (function names, up to 640 chars).
    growth = raw.get("heap_growth")
    sites: list[dict[str, Any]] = []
    for item in growth[:64] if isinstance(growth, list) else []:
        if not isinstance(item, Mapping):
            continue
        bytes_ = _coerce_non_neg_int(item.get("bytes"))
        if bytes_ is None:
            continue
        sites.append({
            "bytes": bytes_,
            "calls": _coerce_non_neg_int(item.get("calls")) or 0,
            "frames": _sanitize_inline(item.get("frames"), max_len=640) if isinstance(item.get("frames"), str) else "",
        })
    if sites:
        out["heap_growth"] = sorted(sites, key=lambda site: -site["bytes"])
    return out or None


def _format_linear_memory_digest(lm: Mapping[str, Any], *, symbol_map: Any = None) -> list[str]:
    def mb(v: Any) -> str:
        return f"{(_coerce_non_neg_int(v) or 0) / (1024 * 1024):.1f}MB"
    rt = lm.get("runtime") if isinstance(lm.get("runtime"), Mapping) else {}
    pool = lm.get("pool") if isinstance(lm.get("pool"), Mapping) else {}
    owners = lm.get("owners") if isinstance(lm.get("owners"), Mapping) else {}
    gh = owners.get("guest_heap") if isinstance(owners.get("guest_heap"), Mapping) else {}
    xm = owners.get("xmem") if isinstance(owners.get("xmem"), Mapping) else {}
    cs = owners.get("compact_slabs") if isinstance(owners.get("compact_slabs"), Mapping) else {}
    extra = _format_lm_extra(lm, symbol_map=symbol_map)
    return [
        f"  linear_memory: heap={mb(lm.get('heap_size'))}; runtime region={mb(rt.get('region'))} "
        f"break={mb(rt.get('break'))} malloc used={mb(rt.get('malloc_used'))} free={mb(rt.get('malloc_free'))} "
        f"shadows={mb(rt.get('shadow_resident'))}; pool span={mb(pool.get('span'))} "
        f"committed={mb(pool.get('committed'))} touched={mb(pool.get('touched'))} "
        f"decommitted_resident={mb(pool.get('decommitted_resident'))} never_touched={mb(pool.get('never_touched'))} "
        f"top={pool.get('highest_committed_end')}",
        f"  linear_memory owners: guest_heap committed={mb(gh.get('committed'))} live={mb(gh.get('live'))}; "
        f"xmem heap={mb(xm.get('heap'))} virtual={mb(xm.get('virtual_committed'))} "
        f"pages resident={mb(xm.get('pages_resident'))}/{mb(xm.get('pages_nominal'))}; "
        f"compact_slabs={mb(cs.get('bytes'))} x{cs.get('count', 0)} max_end={cs.get('max_end')} "
        f"retired={cs.get('retired', 0)} forced={cs.get('retired_forced', 0)} "
        f"over_limit_grows={cs.get('over_limit_grows', 0)}",
        *extra,
    ]


def _summarize_watched_sections(raw: Any) -> dict[str, Any] | None:
    """Watched sections (runtime `watched_sections`, #2419): counts plus every long-open section."""
    if not isinstance(raw, Mapping):
        return None
    out: dict[str, Any] = {}
    for key in ("open_va", "close_va"):
        val = _sanitize_hex_or_label(raw.get(key))
        if val is not None:
            out[key] = val
    for key in ("opens", "closes", "unmatched_closes", "open_now", "report_min_ms", "oldest_open_ms"):
        val = _coerce_non_neg_int(raw.get(key))
        if val is not None:
            out[key] = val
    rows: list[dict[str, Any]] = []
    raw_open = raw.get("open")
    for item in raw_open if isinstance(raw_open, list) else []:
        if not isinstance(item, Mapping):
            continue
        row: dict[str, Any] = {"thread": _coerce_non_neg_int(item.get("thread"))}
        _add_wait_origin(row, item)
        for key in ("opened_ms", "open_ms", "depth"):
            val = _coerce_non_neg_int(item.get(key))
            if val is not None:
                row[key] = val
        rows.append(row)
        if len(rows) >= MAX_WATCHED_SECTIONS:
            break
    out["open"] = rows
    return out if len(out) > 1 else None


WAIT_PROFILE_KINDS = ("sleep", "wait", "waitm", "cv")


def _summarize_wait_profile(raw: Any) -> dict[str, Any] | None:
    """Per-site wait profile windows (runtime `wait_profile`, boot option `wait_profile_ms`, #2419)."""
    if not isinstance(raw, Mapping) or not isinstance(raw.get("windows"), list):
        return None
    windows: list[dict[str, Any]] = []
    for item in raw["windows"][:64]:
        if not isinstance(item, Mapping):
            continue
        window: dict[str, Any] = {}
        for key in ("from_ms", "to_ms", "sites"):
            val = _coerce_non_neg_int(item.get(key))
            if val is not None:
                window[key] = val
        rows: list[dict[str, Any]] = []
        top = item.get("top")
        for site in top[:12] if isinstance(top, list) else []:
            if not isinstance(site, Mapping) or site.get("kind") not in WAIT_PROFILE_KINDS:
                continue
            row: dict[str, Any] = {"kind": site["kind"]}
            for key in ("site", "signaler"):
                val = _sanitize_inline(site.get(key), max_len=64)
                if val:
                    row[key] = val
            for key in ("calls", "timeouts", "parked"):
                val = _coerce_non_neg_int(site.get(key))
                if val is not None:
                    row[key] = val
            for key in ("total_ms", "requested_ms", "wake_avg_ms"):
                val = _coerce_non_neg_float(site.get(key), digits=3)
                if val is not None:
                    row[key] = val
            rows.append(row)
        window["top"] = rows
        windows.append(window)
    return {"interval_ms": _coerce_non_neg_int(raw.get("interval_ms")) or 0, "windows": windows}


def _wait_profile_digest(wp: Mapping[str, Any]) -> str:
    """One line: the busiest call sites over all kept windows (calls, timeouts, ms)."""
    totals: dict[tuple[str, str], list[float]] = {}
    windows = [w for w in (wp.get("windows") or []) if isinstance(w, Mapping)]
    for window in windows:
        for row in window.get("top") or []:
            if not isinstance(row, Mapping):
                continue
            t = totals.setdefault((str(row.get("kind")), str(row.get("site", "?"))), [0, 0, 0.0])
            t[0] += row.get("calls", 0)
            t[1] += row.get("timeouts", 0)
            t[2] += row.get("total_ms", 0.0)
    ranked = sorted(totals.items(), key=lambda kv: kv[1][0], reverse=True)[:6]
    items = [f"{kind} {site} n={int(t[0])} to={int(t[1])} {t[2]:.0f}ms" for (kind, site), t in ranked]
    return f"  wait_profile: {len(windows)} windows x {wp.get('interval_ms', 0)}ms, busiest=[{', '.join(items)}]"


def _add_wait_origin(entry: dict[str, Any], item: Mapping[str, Any]) -> None:
    """Copies a waiter's guest caller (address, `sub_X+0x..`) and start (boot ms) when present."""
    caller = _sanitize_hex_or_label(item.get("caller"))
    if caller is not None and caller not in ("0x0", "0"):
        entry["caller"] = caller
    caller_fn = _sanitize_inline(item.get("caller_fn"), max_len=64)
    if caller_fn:
        entry["caller_fn"] = caller_fn
    since_ms = _coerce_non_neg_int(item.get("since_ms"))
    if since_ms is not None:
        entry["since_ms"] = since_ms


def _summarize_last_import(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, str):
        name = _sanitize_inline(raw, max_len=MAX_LABEL_LEN)
        return {"name": name, "seq": None} if name else None
    if not isinstance(raw, Mapping):
        return None

    name = _sanitize_inline(raw.get("name"), max_len=MAX_LABEL_LEN)
    if not name:
        module = _sanitize_inline(raw.get("module"), max_len=64)
        symbol = _sanitize_inline(raw.get("symbol"), max_len=96)
        if module and symbol:
            name = _sanitize_inline(f"{module}!{symbol}", max_len=MAX_LABEL_LEN)
        elif symbol:
            name = symbol
    seq = _coerce_non_neg_int(raw.get("seq"))
    if not name and seq is None:
        return None
    return {"name": name or None, "seq": seq}


def _summarize_live_threads(raw: Any, blocked_wait_tids: set[int]) -> dict[str, Any] | None:
    items, explicit_total = _extract_list_entries(raw, ("threads", "entries", "not_in_blocked_waits"))
    if items is None:
        return None

    valid_count = 0
    unblocked: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        tid = _coerce_non_neg_int(item.get("thread_id"))
        if tid is None:
            tid = _coerce_non_neg_int(item.get("tid"))
        rip = _sanitize_hex_or_label(item.get("rip"))
        last_import = _summarize_last_import(item.get("last_import"))
        if tid is None and rip is None and last_import is None:
            continue
        valid_count += 1
        if tid is not None and tid in blocked_wait_tids:
            continue
        unblocked.append(
            {
                "thread_id": tid,
                "rip": rip,
                "last_import": last_import,
            }
        )

    unblocked.sort(key=lambda t: t["thread_id"] if t["thread_id"] is not None else (1 << 63))
    total = max(valid_count, explicit_total) if explicit_total is not None else valid_count
    return {
        "total": total,
        "not_in_blocked_waits_count": len(unblocked),
        "not_in_blocked_waits": unblocked[:MAX_ACTIVE_THREADS],
    }


def _collect_gpu_fallback_containers(payload: Any) -> list[Mapping[str, Any]]:
    """Collect secondary mappings where Native-parity GPU fields may live in probes/reports."""
    if not isinstance(payload, Mapping):
        return []
    out: list[Mapping[str, Any]] = []
    seen_ids: set[int] = set()

    def _add(mapping: Any) -> None:
        if isinstance(mapping, Mapping):
            obj_id = id(mapping)
            if obj_id not in seen_ids:
                seen_ids.add(obj_id)
                out.append(mapping)

    def _add_nested_gpu_children(container: Mapping[str, Any]) -> None:
        for child_key in ("pipelineDiagnostics", "bridgeStats", "bridge_stats", "renderStateStats"):
            _add(container.get(child_key))

    for parent_key in ("boot_state", "bootState", "diagnostics", "bootDiagnostics"):
        sub = payload.get(parent_key)
        if isinstance(sub, Mapping):
            gpu = sub.get("gpu")
            if isinstance(gpu, Mapping):
                _add(gpu)
                _add_nested_gpu_children(gpu)
            gpu_tel = sub.get("gpuTelemetry")
            if isinstance(gpu_tel, Mapping):
                _add(gpu_tel)
                _add_nested_gpu_children(gpu_tel)
            _add_nested_gpu_children(sub)
            _add(sub)
    for key in ("gpu", "gpuTelemetry", "native_executor", "nativeExecutor"):
        sub = payload.get(key)
        if isinstance(sub, Mapping):
            _add(sub)
            _add_nested_gpu_children(sub)
    _add_nested_gpu_children(payload)
    _add(payload)
    return out


def _pick_section_value(
    primary: Mapping[str, Any] | None,
    fallbacks: Sequence[Mapping[str, Any]],
    keys: Sequence[str],
) -> Any:
    if isinstance(primary, Mapping):
        found, val = _pick_first_present(primary, keys)
        if found and val is not None:
            return val
    for container in fallbacks:
        if container is primary:
            continue
        found, val = _pick_first_present(container, keys)
        if found and val is not None:
            return val
    return None


def _coerce_mb_field(
    raw: Mapping[str, Any],
    mb_keys: Sequence[str],
    byte_keys: Sequence[str] = (),
) -> float | None:
    _, mb_val = _pick_first_present(raw, mb_keys)
    parsed_mb = _coerce_non_neg_float(mb_val, digits=2)
    if parsed_mb is not None:
        return parsed_mb
    if byte_keys:
        _, b_val = _pick_first_present(raw, byte_keys)
        parsed_b = _coerce_non_neg_float(b_val, digits=6)
        if parsed_b is not None:
            return round(parsed_b / (1024.0 * 1024.0), 2)
    return None


def _sanitize_reason_counts(raw: Any, *, max_keys: int = MAX_REASON_KEYS) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return {}
    pairs: list[tuple[str, int]] = []
    for key, val in raw.items():
        clean_key = _sanitize_inline(key, max_len=64)
        count = _coerce_non_neg_int(val)
        if clean_key and count is not None and count > 0:
            pairs.append((clean_key, count))
    pairs.sort(key=lambda item: (-item[1], item[0]))
    out: dict[str, int] = {}
    for k, v in pairs[:max_keys]:
        out[k] = out.get(k, 0) + v
    return out


def _summarize_texture_budget(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping) or not raw:
        return None

    mb_specs: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
        ("budget_mb", ("budget_mb", "budgetMb"), ("budget_bytes", "budgetBytes")),
        ("used_mb", ("used_mb", "usedMb"), ("used_bytes", "usedBytes")),
        ("peak_used_mb", ("peak_used_mb", "peakUsedMb"), ("peak_used_bytes", "peakUsedBytes")),
        ("pending_mb", ("pending_mb", "pendingMb"), ("pending_bytes", "pendingBytes")),
        (
            "lru_bytes_reclaimed_mb",
            ("lru_bytes_reclaimed_mb", "lruBytesReclaimedMb"),
            ("lru_bytes_reclaimed", "lruBytesReclaimed"),
        ),
        ("evictable_mb", ("evictable_mb", "evictableMb"), ("evictable_bytes", "evictableBytes")),
        ("pinned_mb", ("pinned_mb", "pinnedMb"), ("pinned_bytes", "pinnedBytes")),
        (
            "non_evictable_unpinned_mb",
            ("non_evictable_unpinned_mb", "nonEvictableUnpinnedMb"),
            ("non_evictable_unpinned_bytes", "nonEvictableUnpinnedBytes"),
        ),
    )

    valid_seen = False
    out: dict[str, Any] = {}
    for canonical, mb_keys, byte_keys in mb_specs:
        parsed = _coerce_mb_field(raw, mb_keys, byte_keys)
        if parsed is not None:
            valid_seen = True
            out[canonical] = parsed
        else:
            out[canonical] = 0.0

    _, lru_ev_raw = _pick_first_present(raw, ("lru_evictions", "lruEvictions"))
    lru_ev = _coerce_non_neg_int(lru_ev_raw)
    if lru_ev is not None:
        valid_seen = True
        out["lru_evictions"] = lru_ev
    else:
        out["lru_evictions"] = 0

    optional_int_specs: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("pending_textures", ("pending_textures", "pendingTextures")),
        ("evictable_count", ("evictable_count", "evictableCount")),
        ("pinned_count", ("pinned_count", "pinnedCount")),
        ("non_evictable_unpinned_count", ("non_evictable_unpinned_count", "nonEvictableUnpinnedCount")),
        ("textures_capped", ("textures_capped", "texturesCapped")),
        ("mips_dropped", ("mips_dropped", "mipsDropped")),
        ("sync_copied_mb", ("sync_copied_mb", "syncCopiedMb")),
        ("sync_unchanged_mb", ("sync_unchanged_mb", "syncUnchangedMb")),
        ("sync_unchanged_in_window_mb", ("sync_unchanged_in_window_mb", "syncUnchangedInWindowMb")),
        ("sync_unchanged_non_window_mb", ("sync_unchanged_non_window_mb", "syncUnchangedNonWindowMb")),
    )
    for canonical, aliases in optional_int_specs:
        found, val = _pick_first_present(raw, aliases)
        if found:
            parsed_i = _coerce_non_neg_int(val)
            if parsed_i is not None:
                valid_seen = True
                out[canonical] = parsed_i

    return out if valid_seen else None


def _summarize_hash_reason_table(
    raw: Any,
    *,
    include_unresolved_reasons: bool = False,
) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping) or not raw:
        return None

    valid_seen = False
    tracked = _coerce_non_neg_int(raw.get("tracked"))
    if tracked is not None:
        valid_seen = True
    evicted = _coerce_non_neg_int(raw.get("evicted"))
    if evicted is not None:
        valid_seen = True
    else:
        evicted = 0

    other = raw.get("other") if isinstance(raw.get("other"), Mapping) else {}
    other_draws = _coerce_non_neg_int(other.get("draws"))
    other_dispatches = _coerce_non_neg_int(other.get("dispatches"))
    if other_draws is not None or other_dispatches is not None:
        valid_seen = True
    total_draws = other_draws or 0
    total_dispatches = other_dispatches or 0

    agg_reasons: dict[str, int] = _sanitize_reason_counts(other.get("reasons"), max_keys=64)
    if agg_reasons:
        valid_seen = True

    parsed_entries: list[dict[str, Any]] = []
    raw_entries = raw.get("entries")
    if isinstance(raw_entries, list):
        valid_seen = True
        for item in raw_entries:
            if not isinstance(item, Mapping):
                continue
            h = _sanitize_hex_or_label(item.get("hash"), max_len=64)
            draws = _coerce_non_neg_int(item.get("draws"))
            dispatches = _coerce_non_neg_int(item.get("dispatches"))
            reasons = _sanitize_reason_counts(item.get("reasons"))
            if h is None and draws is None and dispatches is None and not reasons:
                continue
            d_val = draws or 0
            disp_val = dispatches or 0
            total_draws += d_val
            total_dispatches += disp_val
            for rk, rv in reasons.items():
                agg_reasons[rk] = agg_reasons.get(rk, 0) + rv
            entry: dict[str, Any] = {
                "hash": h or "unknown",
                "draws": d_val,
                "dispatches": disp_val,
                "total": d_val + disp_val,
                "reasons": reasons,
            }
            undercount = _coerce_non_neg_int(item.get("undercount_max"))
            if undercount is not None and undercount > 0:
                entry["undercount_max"] = undercount
            parsed_entries.append(entry)

    # Also accept pre-aggregated totals if `entries` was omitted.
    _, exp_draws_raw = _pick_first_present(raw, ("total_draws", "totalDraws", "draws"))
    exp_draws = _coerce_non_neg_int(exp_draws_raw)
    if exp_draws is not None:
        valid_seen = True
        total_draws = max(total_draws, exp_draws)
    _, exp_disp_raw = _pick_first_present(
        raw, ("total_dispatches", "totalDispatches", "dispatches")
    )
    exp_disp = _coerce_non_neg_int(exp_disp_raw)
    if exp_disp is not None:
        valid_seen = True
        total_dispatches = max(total_dispatches, exp_disp)

    top_reasons = _sanitize_reason_counts(raw.get("reasons"))
    for rk, rv in top_reasons.items():
        if rk not in agg_reasons:
            valid_seen = True
            agg_reasons[rk] = rv

    unresolved_reasons: dict[str, int] = {}
    if include_unresolved_reasons:
        _, raw_unres = _pick_first_present(raw, ("unresolved_reasons", "unresolvedReasons"))
        if isinstance(raw_unres, Mapping):
            valid_seen = True
            unresolved_reasons = _sanitize_reason_counts(raw_unres)

    if not valid_seen:
        return None

    parsed_entries.sort(key=lambda e: (-e["total"], e["hash"]))
    sorted_reasons = dict(sorted(agg_reasons.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_REASON_KEYS])

    out: dict[str, Any] = {
        "tracked": max(tracked or 0, len(parsed_entries)),
        "evicted": evicted,
        "total_draws": total_draws,
        "total_dispatches": total_dispatches,
        "reasons": sorted_reasons,
        "top_entries": parsed_entries[:MAX_GPU_TABLE_ENTRIES],
    }
    if include_unresolved_reasons:
        out["unresolved_reasons"] = unresolved_reasons
    return out


def _summarize_pool_bridge(
    raw: Any,
    *,
    extra_int_specs: Sequence[tuple[str, tuple[str, ...]]],
) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping) or not raw:
        return None

    core_specs: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("slices_allocated", ("slices_allocated", "slicesAllocated", "slices")),
        ("buffers_created", ("buffers_created", "buffersCreated")),
        ("buffers_retired", ("buffers_retired", "buffersRetired")),
        ("pool_wraps", ("pool_wraps", "poolWraps", "wraps")),
        ("frame_resets", ("frame_resets", "frameResets")),
        ("live_slabs", ("live_slabs", "liveSlabs")),
    )
    valid_seen = False
    out: dict[str, Any] = {}
    for canonical, aliases in core_specs:
        _, val = _pick_first_present(raw, aliases)
        parsed = _coerce_non_neg_int(val)
        if parsed is not None:
            valid_seen = True
            out[canonical] = parsed
        else:
            out[canonical] = 0

    live_mb = _coerce_mb_field(raw, ("live_mb", "liveMb"), ("live_bytes", "liveBytes"))
    if live_mb is not None:
        valid_seen = True
        out["live_mb"] = live_mb
    else:
        out["live_mb"] = 0.0

    for canonical, aliases in extra_int_specs:
        found, val = _pick_first_present(raw, aliases)
        if found:
            parsed = _coerce_non_neg_int(val)
            if parsed is not None:
                valid_seen = True
                out[canonical] = parsed

    return out if valid_seen else None


def _summarize_ro_pack(raw: Any) -> dict[str, Any] | None:
    return _summarize_pool_bridge(
        raw,
        extra_int_specs=(
            ("pipelines", ("pipelines", "shaders_packed", "shadersPacked")),
            ("draws", ("draws",)),
            ("dispatches", ("dispatches",)),
            ("copy_dispatches", ("copy_dispatches", "copyDispatches")),
            ("copy_bytes", ("copy_bytes", "copyBytes")),
            ("fallbacks", ("fallbacks",)),
        ),
    )


def _summarize_st_spill(raw: Any) -> dict[str, Any] | None:
    return _summarize_pool_bridge(
        raw,
        extra_int_specs=(
            ("pipelines", ("pipelines", "shaders_spilled", "shadersSpilled")),
            ("dispatches", ("dispatches",)),
            ("scatter_dispatches", ("scatter_dispatches", "scatterDispatches")),
            ("clear_dispatches", ("clear_dispatches", "clearDispatches")),
            ("inline_clears", ("inline_clears", "inlineClears")),
            ("render_outs", ("render_outs", "renderOuts")),
        ),
    )


def _summarize_rect_list(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        count = _coerce_non_neg_int(raw)
        if count is None:
            return None
        return {
            "expanded": count,
            "skipped": 0,
            "indirect_skipped": 0,
            "pipelines": 0,
            "vertices_expanded": 0,
        }
    if not isinstance(raw, Mapping) or not raw:
        return None

    specs: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("expanded", ("expanded", "draws_expanded", "drawsExpanded", "draws_rect_list", "drawsRectList")),
        ("skipped", ("skipped", "draws_skipped", "drawsSkipped")),
        ("indirect_skipped", ("indirect_skipped", "indirectSkipped")),
        ("pipelines", ("pipelines", "rect_list_pipelines", "rectListPipelines")),
        ("vertices_expanded", ("vertices_expanded", "verticesExpanded")),
    )
    valid_seen = False
    out: dict[str, Any] = {}
    for canonical, aliases in specs:
        _, val = _pick_first_present(raw, aliases)
        parsed = _coerce_non_neg_int(val)
        if parsed is not None:
            valid_seen = True
            out[canonical] = parsed
        else:
            out[canonical] = 0

    _, raw_reasons = _pick_first_present(raw, ("unsupported_reasons", "unsupportedReasons", "reasons"))
    if isinstance(raw_reasons, Mapping):
        reasons = _sanitize_reason_counts(raw_reasons)
        if reasons:
            valid_seen = True
            out["unsupported_reasons"] = reasons

    return out if valid_seen else None


MAX_INDIRECT_SKIP_SAMPLES = 16
_INDIRECT_SKIP_SAMPLE_INTS = (
    "sig_type",
    "sig_args",
    "stride",
    "constants",
    "args_buffer",
    "args_offset",
    "count_buffer",
    "count_offset",
    "max_count",
)


def _summarize_indirect_skips(raw: Any) -> dict[str, Any] | None:
    """ExecuteIndirect skips by reason (runtime/gpu/indirect_skip_table.h), #2419."""
    if not isinstance(raw, Mapping) or not raw:
        return None
    out: dict[str, Any] = {"skipped": _coerce_non_neg_int(raw.get("skipped")) or 0}
    for key in ("commands", "truncated_executions", "truncated_commands"):
        out[key] = _coerce_non_neg_int(raw.get(key)) or 0
    for key in ("executed", "skipped_by_kind", "reasons"):
        counts = _sanitize_reason_counts(raw.get(key), max_keys=48)
        if counts:
            out[key] = counts
    samples: list[dict[str, Any]] = []
    raw_samples = raw.get("samples")
    if isinstance(raw_samples, list):
        for entry in raw_samples:
            if len(samples) >= MAX_INDIRECT_SKIP_SAMPLES:
                break
            if not isinstance(entry, Mapping):
                continue
            row: dict[str, Any] = {
                "reason": _sanitize_inline(entry.get("reason"), max_len=64),
                "kind": _sanitize_inline(entry.get("kind"), max_len=32),
            }
            for key in _INDIRECT_SKIP_SAMPLE_INTS:
                row[key] = _coerce_non_neg_int(entry.get(key)) or 0
            pipeline = _sanitize_inline(entry.get("pipeline"), max_len=24)
            if pipeline:
                row["pipeline"] = pipeline
            samples.append(row)
    if samples:
        out["samples"] = samples
    if out["skipped"] == 0 and "executed" not in out and "reasons" not in out:
        return None
    return out


def _summarize_layout_over_limit(raw: Any) -> dict[str, Any] | None:
    items: list[Any] | None = None
    explicit_rows: int | None = None
    explicit_pipelines: int | None = None
    dropped = 0
    valid_seen = False

    if isinstance(raw, list):
        items = raw
        if raw:
            valid_seen = True
    elif isinstance(raw, Mapping) and raw:
        for key in ("rows", "entries", "top_rows", "topRows"):
            cand = raw.get(key)
            if isinstance(cand, list):
                items = cand
                valid_seen = True
                break
        _, r_cnt = _pick_first_present(raw, ("total_rows", "totalRows", "rows_count", "rowsCount"))
        explicit_rows = _coerce_non_neg_int(r_cnt)
        if explicit_rows is not None:
            valid_seen = True
        _, p_cnt = _pick_first_present(
            raw, ("total_pipelines", "totalPipelines", "pipelines", "layout_over_limit_pipelines")
        )
        explicit_pipelines = _coerce_non_neg_int(p_cnt)
        if explicit_pipelines is not None:
            valid_seen = True
        _, d_cnt = _pick_first_present(raw, ("dropped", "rows_dropped", "rowsDropped"))
        parsed_d = _coerce_non_neg_int(d_cnt)
        if parsed_d is not None:
            valid_seen = True
            dropped = parsed_d
    else:
        return None

    parsed_rows: list[dict[str, Any]] = []
    sum_pipelines = 0
    if items is not None:
        for item in items:
            if not isinstance(item, Mapping):
                continue
            stage = _sanitize_inline(item.get("stage"), max_len=32)
            cls_type = _sanitize_inline(item.get("type") or item.get("kind"), max_len=48)
            needed = _coerce_non_neg_int(item.get("needed"))
            limit = _coerce_non_neg_int(item.get("limit"))
            over = _coerce_non_neg_int(item.get("over"))
            if over is None and needed is not None and limit is not None and needed >= limit:
                over = needed - limit
            source = _sanitize_inline(item.get("source"), max_len=32)
            pipelines = _coerce_non_neg_int(item.get("pipelines")) or 0
            cs = _sanitize_hex_or_label(item.get("cs"), max_len=64)
            vs = _sanitize_hex_or_label(item.get("vs"), max_len=64)
            fs = _sanitize_hex_or_label(item.get("fs"), max_len=64)
            if not stage and not cls_type and needed is None and cs is None and vs is None:
                continue
            valid_seen = True
            sum_pipelines += pipelines
            row: dict[str, Any] = {
                "stage": stage or "unknown",
                "type": cls_type or "unknown",
                "needed": needed or 0,
                "limit": limit or 0,
                "over": over or 0,
                "source": source or "layout",
                "pipelines": pipelines,
            }
            if cs is not None:
                row["cs"] = cs
            else:
                if vs is not None:
                    row["vs"] = vs
                if fs is not None:
                    row["fs"] = fs
            parsed_rows.append(row)

    if not valid_seen:
        return None

    parsed_rows.sort(
        key=lambda r: (
            -int(r["over"]),
            -int(r["needed"]),
            str(r.get("cs") or r.get("vs") or ""),
            str(r["stage"]),
            str(r["type"]),
        )
    )
    return {
        "total_rows": max(explicit_rows or 0, len(parsed_rows)),
        "total_pipelines": max(explicit_pipelines or 0, sum_pipelines),
        "dropped": dropped,
        "top_rows": parsed_rows[:MAX_GPU_TABLE_ENTRIES],
    }


def _summarize_shader_module_lru(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping) or not raw:
        return None

    specs: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("max_live", ("max_live", "maxLive", "capacity", "maxEntries", "max_entries")),
        ("live_count", ("live_count", "liveCount", "live", "residentCount", "resident_count", "size")),
        ("peak_live_count", ("peak_live_count", "peakLiveCount", "peakLive", "peak_live", "peak")),
        ("pinned_count", ("pinned_count", "pinnedCount", "pinned")),
        ("evictions", ("evictions", "evicted")),
        ("rematerializations", ("rematerializations",)),
        ("evicted_pending_count", ("evicted_pending_count", "evictedPendingCount")),
    )
    valid_seen = False
    out: dict[str, Any] = {}
    for canonical, aliases in specs:
        _, val = _pick_first_present(raw, aliases)
        parsed = _coerce_non_neg_int(val)
        if parsed is not None:
            valid_seen = True
            out[canonical] = parsed
        else:
            out[canonical] = 0

    optional_specs: tuple[tuple[str, tuple[str, ...]], ...] = (
        (
            "wgsl_bytes",
            (
                "wgsl_bytes",
                "wgslBytes",
                "live_wgsl_bytes",
                "liveWgslBytes",
                "resident_wgsl_bytes",
                "residentWgslBytes",
                "resident_bytes",
                "residentBytes",
            ),
        ),
        ("max_wgsl_bytes", ("max_wgsl_bytes", "maxWgslBytes", "max_bytes", "maxBytes")),
        ("peak_wgsl_bytes", ("peak_wgsl_bytes", "peakWgslBytes", "peak_bytes", "peakBytes")),
        ("hits", ("hits",)),
        ("misses", ("misses",)),
    )
    for canonical, aliases in optional_specs:
        found, val = _pick_first_present(raw, aliases)
        if found:
            parsed = _coerce_non_neg_int(val)
            if parsed is not None:
                valid_seen = True
                out[canonical] = parsed

    return out if valid_seen else None


def _is_inactive_shader_module_lru(lru: Mapping[str, Any] | None) -> bool:
    """Return True when an LRU summary is an unpopulated/inactive placeholder (e.g. C++ live=0, capacity=0 on Browser)."""
    if not isinstance(lru, Mapping) or not lru:
        return True
    return (
        (_coerce_non_neg_int(lru.get("live_count")) or 0) == 0
        and (_coerce_non_neg_int(lru.get("max_live")) or 0) == 0
        and (_coerce_non_neg_int(lru.get("peak_live_count")) or 0) == 0
        and (_coerce_non_neg_int(lru.get("pinned_count")) or 0) == 0
        and (_coerce_non_neg_int(lru.get("evictions")) or 0) == 0
        and (_coerce_non_neg_int(lru.get("rematerializations")) or 0) == 0
        and (_coerce_non_neg_int(lru.get("wgsl_bytes")) or 0) == 0
        and (_coerce_non_neg_int(lru.get("max_wgsl_bytes")) or 0) == 0
    )


def _select_shader_module_lru(
    primary: Mapping[str, Any] | None,
    fallbacks: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Select shader_module_lru, preferring live Browser shaderModuleLru over an inactive C++ 0/0 stub."""
    keys = ("shader_module_lru", "shaderModuleLru")
    primary_summary: dict[str, Any] | None = None
    if isinstance(primary, Mapping):
        found, val = _pick_first_present(primary, keys)
        if found and val is not None:
            primary_summary = _summarize_shader_module_lru(val)
            if primary_summary is not None and not _is_inactive_shader_module_lru(primary_summary):
                return primary_summary

    first_valid_fallback: dict[str, Any] | None = None
    for container in fallbacks:
        if container is primary:
            continue
        found, val = _pick_first_present(container, keys)
        if not found or val is None:
            continue
        cand = _summarize_shader_module_lru(val)
        if cand is None:
            continue
        if not _is_inactive_shader_module_lru(cand):
            return cand
        if first_valid_fallback is None:
            first_valid_fallback = cand

    return primary_summary if primary_summary is not None else first_valid_fallback


def _match_worker_error_text(raw_text: Any, *, allow_status_keyword: bool = False) -> tuple[str, str] | None:
    """Return `(reason, sanitized_detail)` when `raw_text` indicates a fatal worker error or OOM."""
    if not isinstance(raw_text, str):
        return None
    cleaned = _sanitize_inline(raw_text, max_len=MAX_DEBUG_STATE_LEN)
    if not cleaned:
        return None
    for pat in _OOM_ERROR_RES:
        m = pat.search(cleaned)
        if m:
            detail = _UNCAUGHT_PREFIX_RE.sub("", m.group(0)).strip()
            return "oom", _sanitize_inline(detail, max_len=MAX_DEBUG_STATE_LEN) or cleaned
    for pat in _FATAL_WORKER_LOG_RES:
        m = pat.search(cleaned)
        if m:
            extracted = m.group(1) if m.lastindex else m.group(0)
            extracted = _UNCAUGHT_PREFIX_RE.sub("", extracted).strip()
            # Re-check extracted payload for OOM so "loader worker error: RangeError: Array buffer..."
            # is tagged as reason="oom".
            for oom_pat in _OOM_ERROR_RES:
                om = oom_pat.search(extracted)
                if om:
                    oom_detail = _UNCAUGHT_PREFIX_RE.sub("", om.group(0)).strip()
                    return "oom", _sanitize_inline(oom_detail, max_len=MAX_DEBUG_STATE_LEN) or extracted
            return "worker_error", _sanitize_inline(extracted, max_len=MAX_DEBUG_STATE_LEN) or cleaned
    if allow_status_keyword and _WORKER_ERROR_STATUS_RE.search(cleaned):
        return "worker_error", cleaned
    return None


def _summarize_worker_error_obj(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping) or not raw:
        return None
    detail = _sanitize_inline(raw.get("detail") or raw.get("message"), max_len=MAX_DEBUG_STATE_LEN)
    kind = _sanitize_inline(raw.get("kind"), max_len=32) or "WORKER_ERROR"
    reason = _sanitize_inline(raw.get("reason"), max_len=32)
    source = _sanitize_inline(raw.get("source"), max_len=32)
    if not detail:
        return None
    if not reason:
        matched = _match_worker_error_text(detail, allow_status_keyword=True)
        reason = matched[0] if matched else "worker_error"
    out: dict[str, Any] = {
        "kind": kind if kind else "WORKER_ERROR",
        "reason": reason,
        "detail": detail,
    }
    if source:
        out["source"] = source
    return out


def _iter_log_lines(raw_logs: Any) -> list[str]:
    if isinstance(raw_logs, str):
        return raw_logs.splitlines()
    if isinstance(raw_logs, Sequence) and not isinstance(raw_logs, (bytes, bytearray, memoryview)):
        return [item for item in raw_logs if isinstance(item, str)]
    return []


def detect_worker_error(
    payload: Any = None,
    *,
    message: str | None = None,
    boot_log_lines: Sequence[str] | str | None = None,
) -> dict[str, Any] | None:
    """Detect fatal mid-run Worker error / OOM signals from a probe, report, message, or boot.log."""
    # 1. Explicit pre-summarized worker_error inside payload/runtime_diagnostics.
    if isinstance(payload, Mapping):
        for container in (
            payload.get("runtime_diagnostics"),
            payload.get("runtimeDiagnostics"),
            payload,
        ):
            if isinstance(container, Mapping):
                for key in ("worker_error", "workerError"):
                    existing = _summarize_worker_error_obj(container.get(key))
                    if existing is not None:
                        return existing

    # 2. Scan specific log streams first so an OOM root cause (e.g. RangeError: Array buffer allocation failed)
    #    is preferred over a generic "Worker error" HUD/message string.
    log_sources: list[tuple[str, list[str]]] = []
    if boot_log_lines is not None:
        lines = _iter_log_lines(boot_log_lines)
        if lines:
            log_sources.append(("boot_log", lines))

    if isinstance(payload, Mapping):
        for key, src_name in (
            ("boot_log", "boot_log"),
            ("bootLog", "boot_log"),
            ("page_errors", "page_errors"),
            ("pageErrors", "page_errors"),
            ("console_lines", "console_log"),
            ("consoleLines", "console_log"),
        ):
            lines = _iter_log_lines(payload.get(key))
            if lines:
                log_sources.append((src_name, lines))

        for hud_container in (
            payload.get("hud"),
            payload.get("bootState", {}).get("hud") if isinstance(payload.get("bootState"), Mapping) else None,
            payload.get("boot_state", {}).get("hud") if isinstance(payload.get("boot_state"), Mapping) else None,
        ):
            if isinstance(hud_container, Mapping):
                lines = _iter_log_lines(hud_container.get("logLines") or hud_container.get("log_lines"))
                if lines:
                    log_sources.append(("hud_log", lines))

    first_non_oom: dict[str, Any] | None = None
    for src_name, lines in log_sources:
        for line in lines:
            matched = _match_worker_error_text(line, allow_status_keyword=False)
            if matched is None:
                continue
            reason, detail = matched
            cand = {
                "kind": "WORKER_ERROR",
                "reason": reason,
                "detail": detail,
                "source": src_name,
            }
            if reason == "oom":
                return cand
            if first_non_oom is None:
                first_non_oom = cand

    # 3. Check structured diagnostics.errors / recentErrors (from CrashReporter).
    if isinstance(payload, Mapping):
        error_lists: list[Any] = []
        for parent_key in ("diagnostics", "bootDiagnostics", "bootState", "boot_state"):
            sub = payload.get(parent_key)
            if isinstance(sub, Mapping):
                for err_key in ("errors", "recentErrors", "recent_errors"):
                    if isinstance(sub.get(err_key), list):
                        error_lists.append(sub[err_key])
        for err_key in ("errors", "recentErrors", "recent_errors"):
            if isinstance(payload.get(err_key), list):
                error_lists.append(payload[err_key])
        for err_list in error_lists:
            for entry in err_list:
                if not isinstance(entry, Mapping):
                    continue
                if entry.get("fatal") is False:
                    continue
                category = _sanitize_inline(entry.get("category") or entry.get("kind"), max_len=32).lower()
                msg = entry.get("message") or entry.get("detail") or entry.get("error")
                matched = _match_worker_error_text(msg, allow_status_keyword=(category == "worker_error"))
                if matched is not None:
                    reason, detail = matched
                    cand = {
                        "kind": "WORKER_ERROR",
                        "reason": reason,
                        "detail": detail,
                        "source": "diagnostics_errors",
                    }
                    if reason == "oom":
                        return cand
                    if first_non_oom is None:
                        first_non_oom = cand
                elif category == "worker_error":
                    clean_msg = _sanitize_inline(msg, max_len=MAX_DEBUG_STATE_LEN) or "Worker error"
                    if first_non_oom is None:
                        first_non_oom = {
                            "kind": "WORKER_ERROR",
                            "reason": "worker_error",
                            "detail": clean_msg,
                            "source": "diagnostics_errors",
                        }

    if first_non_oom is not None:
        return first_non_oom

    # 4. Fall back to top-level `message` or `hud.status` indicating a Worker error / OOM.
    status_candidates: list[tuple[str, Any]] = []
    if message is not None:
        status_candidates.append(("message", message))
    if isinstance(payload, Mapping):
        if "message" in payload:
            status_candidates.append(("message", payload.get("message")))
        for hud_container in (
            payload.get("hud"),
            payload.get("bootState", {}).get("hud") if isinstance(payload.get("bootState"), Mapping) else None,
            payload.get("boot_state", {}).get("hud") if isinstance(payload.get("boot_state"), Mapping) else None,
        ):
            if isinstance(hud_container, Mapping) and "status" in hud_container:
                status_candidates.append(("hud_status", hud_container.get("status")))

    for src_name, raw_msg in status_candidates:
        matched = _match_worker_error_text(raw_msg, allow_status_keyword=True)
        if matched is not None:
            reason, detail = matched
            return {
                "kind": "WORKER_ERROR",
                "reason": reason,
                "detail": detail,
                "source": src_name,
            }

    return None


def classify_stop_fault(
    report: Mapping[str, Any] | None,
    *,
    boot_log_lines: Sequence[str] | str | None = None,
) -> dict[str, Any] | None:
    """Return the effective stop fault for a boot report, promoting fatal Worker errors / OOM."""
    if isinstance(report, Mapping):
        existing_fault = report.get("fault")
        if isinstance(existing_fault, Mapping) and (
            existing_fault.get("kind") or existing_fault.get("trap_kind")
        ):
            return dict(existing_fault)

    worker_err = detect_worker_error(
        report,
        message=report.get("message") if isinstance(report, Mapping) else None,
        boot_log_lines=boot_log_lines,
    )
    if worker_err is not None:
        return {
            "kind": "WORKER_ERROR",
            "reason": worker_err.get("reason", "worker_error"),
            "detail": worker_err.get("detail", "Worker error"),
            "source": worker_err.get("source", "message"),
        }
    return None


def format_stop_line(
    report: Mapping[str, Any] | None,
    *,
    boot_log_lines: Sequence[str] | str | None = None,
) -> str:
    """Format the digest `stop:` line, reporting `stop: WORKER_ERROR (...)` on fatal worker errors/OOM."""
    fault = classify_stop_fault(report, boot_log_lines=boot_log_lines)
    if not isinstance(fault, Mapping):
        return "stop: no fault"
    kind = _sanitize_inline(fault.get("kind") or fault.get("trap_kind"), max_len=64) or "FAULT"
    detail = _sanitize_inline(fault.get("detail"), max_len=MAX_DEBUG_STATE_LEN) or "unknown"
    va = fault.get("va")
    if kind == "WORKER_ERROR" and (va is None or va == ""):
        return f"stop: WORKER_ERROR ({detail})"
    return f"stop: {kind} at {va} ({detail})"


def format_digest(
    report: Mapping[str, Any] | None,
    *,
    boot_log_lines: Sequence[str] | str | None = None,
    base_digest: str | None = None,
) -> str:
    """Format or post-process a browser boot digest so mid-run Worker errors/OOM surface cleanly."""
    has_existing_fault = bool(
        isinstance(report, Mapping)
        and isinstance(report.get("fault"), Mapping)
        and (report["fault"].get("kind") or report["fault"].get("trap_kind"))
    )
    effective_fault = classify_stop_fault(report, boot_log_lines=boot_log_lines)
    stop_line = format_stop_line(report, boot_log_lines=boot_log_lines)

    if base_digest is not None:
        lines = base_digest.splitlines()
        if effective_fault is not None and not has_existing_fault:
            if lines and lines[0].startswith("status: ok ("):
                lines[0] = "status: error (" + lines[0][len("status: ok (") :]
            replaced = False
            for idx in range(len(lines) - 1, -1, -1):
                if lines[idx].strip() == "stop: no fault":
                    lines[idx] = stop_line
                    replaced = True
                    break
            if not replaced:
                lines.append(stop_line)
        return "\n".join(lines)

    out_lines: list[str] = []
    if isinstance(report, Mapping):
        status = report.get("status")
        if effective_fault is not None and not has_existing_fault and status == "ok":
            status = "error"
        out_lines.append(
            f"status: {status} (phase {report.get('phase')}, mode {report.get('mode')}, "
            f"exit_code {report.get('exit_code')}), {report.get('elapsed_ms')} ms"
        )
        msg = _sanitize_inline(report.get("message"), max_len=MAX_DEBUG_STATE_LEN)
        if msg:
            out_lines.append(f"message: {msg}")
        rt = report.get("runtime_diagnostics")
        if isinstance(rt, Mapping) and rt:
            out_lines.extend(format_runtime_diagnostics_digest(rt))
    out_lines.append(stop_line)
    return "\n".join(out_lines)


# Columns of one io_timeline row (runtime/os/io_timeline.h). Per-second changes; `rd_max_inflight` is a peak.
_IO_TIMELINE_COLUMNS: tuple[str, ...] = (
    "t_ms",
    "dt_ms",
    "rd_n",
    "rd_bytes",
    "rd_lat_ms",
    "rd_max_inflight",
    "rd_err",
    "ds_sub",
    "ds_done",
    "ds_fail",
    "ds_bytes",
    "sl_n",
    "sl_req_ms",
    "sl_act_ms",
    "tw_n",
    "tw_req_ms",
    "tw_act_ms",
    "tw_timeout",
)
_IO_TIMELINE_PEAK_COLUMNS: frozenset[str] = frozenset({"rd_max_inflight"})
# The window a load analysis wants first: the title's load phase between the first present and the first Bink call.
IO_TIMELINE_WINDOWS: tuple[tuple[str, str], ...] = (("FIRST_PRESENT", "BINK_OPEN"),)


def _summarize_io_timeline(raw: Any) -> dict[str, Any] | None:
    """Per-second I/O and wait rows (runtime `io_timeline`) plus the milestones on the same clock, with run totals."""
    if not isinstance(raw, Mapping):
        return None
    raw_columns = raw.get("columns")
    raw_rows = raw.get("rows")
    if not isinstance(raw_columns, list) or not isinstance(raw_rows, list):
        return None
    columns = [c if isinstance(c, str) and c in _IO_TIMELINE_COLUMNS else None for c in raw_columns]
    if "t_ms" not in columns:
        return None
    rows: list[dict[str, int]] = []
    for item in raw_rows[:MAX_IO_TIMELINE_ROWS]:
        if not isinstance(item, list):
            continue
        row: dict[str, int] = {}
        for name, value in zip(columns, item):
            parsed = _coerce_non_neg_int(value)
            if name is not None and parsed is not None:
                row[name] = parsed
        if "t_ms" in row:
            rows.append(row)
    if not rows:
        return None
    kept = [c for c in _IO_TIMELINE_COLUMNS if c in columns]
    out: dict[str, Any] = {
        "interval_ms": _coerce_non_neg_int(raw.get("interval_ms")) or 1000,
        "columns": kept,
        "rows": [[row.get(c, 0) for c in kept] for row in rows],
        "dropped": _coerce_non_neg_int(raw.get("dropped")) or 0,
    }
    milestones: list[dict[str, Any]] = []
    raw_milestones = raw.get("milestones")
    for item in raw_milestones[:MAX_IO_TIMELINE_MILESTONES] if isinstance(raw_milestones, list) else []:
        if not isinstance(item, Mapping):
            continue
        name = _sanitize_inline(item.get("name"), max_len=48)
        t_ms = _coerce_non_neg_int(item.get("t_ms"))
        if name and t_ms is not None:
            milestones.append({"name": name, "t_ms": t_ms})
    if milestones:
        out["milestones"] = milestones
    out["totals"] = _io_timeline_window_totals(rows, 0, None)
    windows: list[dict[str, Any]] = []
    for start_name, end_name in IO_TIMELINE_WINDOWS:
        window = io_timeline_window(out, start_name, end_name)
        if window is not None:
            windows.append(window)
    if windows:
        out["windows"] = windows
    return out


def _io_timeline_window_totals(
    rows: Sequence[Mapping[str, int]], start_ms: float, end_ms: float | None
) -> dict[str, Any]:
    """Sums the rows' changes over [start_ms, end_ms] (open end: to the last row); partly covered rows count pro rata."""
    sums: dict[str, float] = {}
    peak = 0
    covered_ms = 0.0
    for row in rows:
        t_ms = row.get("t_ms", 0)
        dt_ms = row.get("dt_ms", 0)
        lo = max(t_ms - dt_ms, start_ms)
        hi = t_ms if end_ms is None else min(t_ms, end_ms)
        if hi <= lo or dt_ms <= 0:
            continue
        frac = (hi - lo) / dt_ms
        covered_ms += hi - lo
        for name in _IO_TIMELINE_COLUMNS:
            if name in ("t_ms", "dt_ms"):
                continue
            if name in _IO_TIMELINE_PEAK_COLUMNS:
                peak = max(peak, row.get(name, 0))
            else:
                sums[name] = sums.get(name, 0.0) + row.get(name, 0) * frac
    out: dict[str, Any] = {"covered_ms": int(round(covered_ms))}
    for name in _IO_TIMELINE_COLUMNS:
        if name in ("t_ms", "dt_ms"):
            continue
        out[name] = peak if name in _IO_TIMELINE_PEAK_COLUMNS else int(round(sums.get(name, 0.0)))
    return out


def io_timeline_window(
    timeline: Mapping[str, Any] | None, start_name: str, end_name: str | None
) -> dict[str, Any] | None:
    """Totals of the io_timeline between two boot milestones (`end_name` None: from start to the last row).

    The milestones come from the timeline itself (runtime boot clock, the clock of its rows). `None` when the
    timeline has no row or `start_name` is missing; a missing `end_name` ends the window at the last row and
    sets `end_reached` False. Rows are per-second changes, so a window edge inside a row counts that row pro rata.
    """
    if not isinstance(timeline, Mapping):
        return None
    columns = timeline.get("columns")
    raw_rows = timeline.get("rows")
    if not isinstance(columns, list) or not isinstance(raw_rows, list) or not raw_rows:
        return None
    rows = [
        {c: v for c, v in zip(columns, r) if isinstance(c, str) and isinstance(v, int)}
        for r in raw_rows
        if isinstance(r, list)
    ]
    marks = {
        m.get("name"): m.get("t_ms")
        for m in (timeline.get("milestones") or [])
        if isinstance(m, Mapping) and isinstance(m.get("t_ms"), int)
    }
    start_ms = marks.get(start_name)
    if start_ms is None:
        return None
    end_ms = marks.get(end_name) if end_name else None
    if end_ms is not None and end_ms <= start_ms:
        return None
    window: dict[str, Any] = {
        "from": start_name,
        "to": end_name,
        "start_ms": start_ms,
        "end_reached": end_name is None or end_ms is not None,
    }
    if end_ms is not None:
        window["end_ms"] = end_ms
    window.update(_io_timeline_window_totals(rows, start_ms, end_ms))
    return window


def summarize_runtime_diagnostics(payload: Any) -> dict[str, Any] | None:
    """Summarize `runtimeDiagnostics` from telemetry/probe into a compact sanitized dict.

    Returns `None` when `runtimeDiagnostics` is absent, empty, or contains no
    recognizable diagnostic sections so callers preserve full backwards compatibility.
    """
    raw = extract_runtime_diagnostics(payload)
    gpu_fallbacks = _collect_gpu_fallback_containers(payload)
    if raw is None and not gpu_fallbacks:
        return None

    summary: dict[str, Any] = {}

    if raw is not None:
        dstorage = _summarize_dstorage(raw.get("dstorage"))
        if dstorage is not None:
            summary["dstorage"] = dstorage

        streaming_drain = _summarize_streaming_drain(raw.get("streaming_drain"))
        if streaming_drain is not None:
            summary["streaming_drain"] = streaming_drain

        guest_window = _summarize_guest_window(raw.get("guest_window"))
        if guest_window is not None:
            summary["guest_window"] = guest_window

        blocked_waits, blocked_wait_tids = _summarize_blocked_waits(raw.get("blocked_waits"))
        if blocked_waits is not None:
            summary["blocked_waits"] = blocked_waits

        blocked_sync = _summarize_blocked_sync(raw.get("blocked_sync"))
        if blocked_sync is not None:
            summary["blocked_sync"] = blocked_sync

        watched_sections = _summarize_watched_sections(raw.get("watched_sections"))
        if watched_sections is not None:
            summary["watched_sections"] = watched_sections

        wait_profile = _summarize_wait_profile(raw.get("wait_profile"))
        if wait_profile is not None:
            summary["wait_profile"] = wait_profile

        gpu_readback = _summarize_gpu_readback(raw.get("gpu_readback"))
        if gpu_readback is not None:
            summary["gpu_readback"] = gpu_readback

        linear_memory = _summarize_linear_memory(raw.get("linear_memory"))
        if linear_memory is not None:
            summary["linear_memory"] = linear_memory

        io_timeline = _summarize_io_timeline(raw.get("io_timeline"))
        if io_timeline is not None:
            summary["io_timeline"] = io_timeline

        raw_live = raw.get("live_threads")
        if raw_live is None and isinstance(raw.get("threads"), list):
            raw_live = raw.get("threads")
        live_threads = _summarize_live_threads(raw_live, blocked_wait_tids)
        if live_threads is not None:
            summary["live_threads"] = live_threads

    texture_budget = _summarize_texture_budget(
        _pick_section_value(raw, gpu_fallbacks, ("texture_budget", "textureBudget"))
    )
    if texture_budget is not None:
        summary["texture_budget"] = texture_budget

    binding_fallbacks = _summarize_hash_reason_table(
        _pick_section_value(raw, gpu_fallbacks, ("binding_fallbacks", "bindingFallbacks")),
        include_unresolved_reasons=True,
    )
    if binding_fallbacks is not None:
        summary["binding_fallbacks"] = binding_fallbacks

    gpu_drop_table = _summarize_hash_reason_table(
        _pick_section_value(raw, gpu_fallbacks, ("gpu_drop_table", "gpuDropTable")),
        include_unresolved_reasons=False,
    )
    if gpu_drop_table is not None:
        summary["gpu_drop_table"] = gpu_drop_table

    ro_pack = _summarize_ro_pack(
        _pick_section_value(raw, gpu_fallbacks, ("ro_pack", "roPack"))
    )
    if ro_pack is not None:
        summary["ro_pack"] = ro_pack

    st_spill = _summarize_st_spill(
        _pick_section_value(raw, gpu_fallbacks, ("st_spill", "stSpill"))
    )
    if st_spill is not None:
        summary["st_spill"] = st_spill

    rect_list = _summarize_rect_list(
        _pick_section_value(raw, gpu_fallbacks, ("rect_list", "rectList"))
    )
    if rect_list is not None:
        summary["rect_list"] = rect_list

    layout_over_limit = _summarize_layout_over_limit(
        _pick_section_value(raw, gpu_fallbacks, ("layout_over_limit", "layoutOverLimit"))
    )
    if layout_over_limit is not None:
        summary["layout_over_limit"] = layout_over_limit

    shader_module_lru = _select_shader_module_lru(raw, gpu_fallbacks)
    if shader_module_lru is not None:
        summary["shader_module_lru"] = shader_module_lru

    indirect_skips = _summarize_indirect_skips(
        _pick_section_value(raw, gpu_fallbacks, ("indirect_skips", "indirectSkips"))
    )
    if indirect_skips is not None:
        summary["indirect_skips"] = indirect_skips

    worker_error = detect_worker_error(payload)
    if worker_error is not None:
        summary["worker_error"] = worker_error

    return summary if summary else None


def _format_io_timeline_totals(t: Mapping[str, Any]) -> str:
    """One line of what the guest waited on: file reads, DirectStorage, Sleep and finite timed waits."""

    def n(key: str) -> int:
        return _coerce_non_neg_int(t.get(key)) or 0

    rd_mb = n("rd_bytes") / (1024 * 1024)
    ds_mb = n("ds_bytes") / (1024 * 1024)
    return (
        f"reads={n('rd_n')} {rd_mb:.1f}MB lat={n('rd_lat_ms')}ms max_inflight={n('rd_max_inflight')} err={n('rd_err')}; "
        f"dstorage sub/done/fail={n('ds_sub')}/{n('ds_done')}/{n('ds_fail')} {ds_mb:.1f}MB; "
        f"sleep n={n('sl_n')} req={n('sl_req_ms')}ms act={n('sl_act_ms')}ms; "
        f"timed_wait n={n('tw_n')} req={n('tw_req_ms')}ms act={n('tw_act_ms')}ms timeouts={n('tw_timeout')}"
    )


def _format_io_timeline_digest(it: Mapping[str, Any]) -> list[str]:
    rows = it.get("rows") if isinstance(it.get("rows"), list) else []
    dropped = _coerce_non_neg_int(it.get("dropped")) or 0
    lines: list[str] = []
    totals = it.get("totals")
    head = f"  io_timeline: {len(rows)} rows" + (f" (+{dropped} dropped)" if dropped else "")
    if isinstance(totals, Mapping) and totals:
        head += f", total {_format_io_timeline_totals(totals)}"
    lines.append(head)
    windows = it.get("windows")
    for w in windows if isinstance(windows, list) else []:
        if not isinstance(w, Mapping):
            continue
        span = (
            f"{w.get('start_ms', 0)}-{w.get('end_ms')}ms"
            if w.get("end_ms") is not None
            else f"{w.get('start_ms', 0)}ms-end, end milestone not reached"
        )
        lines.append(
            f"  io_timeline {w.get('from')}->{w.get('to')} ({span}, {w.get('covered_ms', 0)}ms covered): "
            f"{_format_io_timeline_totals(w)}"
        )
    return lines


def format_runtime_diagnostics_digest(summary: Mapping[str, Any] | None, *, symbol_map: Any = None) -> list[str]:
    """Render concise human-readable digest lines from a summarized `runtime_diagnostics` dict."""
    if not isinstance(summary, Mapping) or not summary:
        return []

    body: list[str] = []

    ds = summary.get("dstorage")
    if isinstance(ds, Mapping) and ds:
        bc_str = f"bcpack={ds.get('bcpack_decoded', 0)}/{ds.get('bcpack_requests', 0)}"
        if "bcpack_tables_loaded" in ds or "bcpack_formats" in ds:
            fmts = (
                ",".join(p.strip() for p in _sanitize_inline(ds.get("bcpack_formats"), max_len=MAX_LABEL_LEN).split(",") if p.strip())
                if ds.get("bcpack_tables_loaded", True) else ""
            )
            bc_str += f" (tables={fmts or 'none'})"
        parts = [
            f"completed={ds.get('requests_completed', 0)}", f"failed={ds.get('requests_failed', 0)}",
            f"bytes={ds.get('bytes_delivered', 0)}", f"submits={ds.get('submits', 0)}", bc_str,
        ]
        for key, label in (("requests_submitted", "submitted"), ("physical_page_requests", "phys_pages"), ("decompressed_requests", "decompressed")):
            if key in ds:
                parts.append(f"{label}={ds[key]}")
        debug_state = _sanitize_inline(ds.get("debug_state"), max_len=MAX_DEBUG_STATE_LEN)
        if debug_state:
            parts.append(f'debug="{debug_state}"')
        body.append(f"  dstorage: {', '.join(parts)}")

    sd = summary.get("streaming_drain")
    if isinstance(sd, Mapping) and sd:
        avail = "true" if sd.get("available") else "false"
        sd_parts = [
            f"available={avail}",
            f"all_sum={sd.get('all_sum', 0)}",
            f"threads_in_drain={sd.get('threads_in_drain_count', 0)}",
        ]
        pending = sd.get("pending_categories")
        if isinstance(pending, list) and pending:
            cat_strs = [
                f"cat{c.get('index')}={c.get('sum')}"
                for c in pending
                if isinstance(c, Mapping) and c.get("index") is not None
            ]
            total_cats = _coerce_non_neg_int(sd.get("pending_category_count")) or len(cat_strs)
            if total_cats > len(cat_strs):
                cat_strs.append(f"+{total_cats - len(cat_strs)} more")
            if cat_strs:
                sd_parts.append(f"pending=[{', '.join(cat_strs)}]")
        body.append(f"  streaming_drain: {', '.join(sd_parts)}")

    gw = summary.get("guest_window")
    if isinstance(gw, Mapping) and gw:
        enabled = "true" if gw.get("enabled") else "false"
        max_wait = _coerce_non_neg_float(gw.get("max_pin_wait_ms"), digits=2)
        max_wait_str = f"{max_wait:.2f}" if max_wait is not None else "0.00"
        body.append(
            "  guest_window: "
            f"enabled={enabled}, "
            f"active_pins={gw.get('active_write_pins', 0)}, "
            f"suspended_pins={gw.get('suspended_write_pins', 0)}, "
            f"pin_waiters={gw.get('pin_waiters', 0)}, "
            f"pin_waits={gw.get('pin_wait_count', 0)}, "
            f"max_wait_ms={max_wait_str}"
        )

    bw = summary.get("blocked_waits")
    if isinstance(bw, Mapping) and bw:
        total = bw.get("total", 0)
        longest = bw.get("longest")
        if isinstance(longest, list) and longest:
            items_str: list[str] = []
            for entry in longest:
                if not isinstance(entry, Mapping):
                    continue
                tid = entry.get("thread_id")
                tid_str = f"tid={tid}" if tid is not None else "tid=?"
                bms = _coerce_non_neg_float(entry.get("blocked_ms"), digits=1)
                ms_str = f"{bms:.1f}ms" if bms is not None else "0.0ms"
                wtype = _sanitize_inline(entry.get("type"), max_len=64) or "unknown"
                handle = _sanitize_inline(entry.get("handle"), max_len=64)
                target = f"{wtype}@{handle}" if handle else wtype
                caller_fn = _sanitize_inline(entry.get("caller_fn"), max_len=64)
                if caller_fn:
                    target += f" from {caller_fn}"
                items_str.append(f"{tid_str} {ms_str} {target}")
            if items_str:
                body.append(f"  blocked_waits: total={total}, longest=[{', '.join(items_str)}]")
            else:
                body.append(f"  blocked_waits: total={total}")
        else:
            body.append(f"  blocked_waits: total={total}")

    bs = summary.get("blocked_sync")
    if isinstance(bs, Mapping) and bs:
        total = bs.get("total", 0)
        longest = bs.get("longest")
        if isinstance(longest, list) and longest:
            items_str = []
            for entry in longest:
                if not isinstance(entry, Mapping):
                    continue
                tid = entry.get("tid")
                tid_str = f"tid={tid}" if tid is not None else "tid=?"
                bms = _coerce_non_neg_float(entry.get("blocked_ms"), digits=1)
                ms_str = f"{bms:.1f}ms" if bms is not None else "0.0ms"
                kind = _sanitize_inline(entry.get("kind"), max_len=64) or "unknown"
                key = _sanitize_inline(entry.get("key"), max_len=64)
                target = f"{kind}@{key}" if key else kind
                caller_fn = _sanitize_inline(entry.get("caller_fn"), max_len=64)
                if caller_fn:
                    target += f" from {caller_fn}"
                items_str.append(f"{tid_str} {ms_str} {target}")
            if items_str:
                body.append(f"  blocked_sync: total={total}, longest=[{', '.join(items_str)}]")
            else:
                body.append(f"  blocked_sync: total={total}")
        else:
            body.append(f"  blocked_sync: total={total}")

    rb = summary.get("gpu_readback")
    if isinstance(rb, Mapping) and rb:
        body.append(
            "  gpu_readback: "
            f"issued={rb.get('issued', 0)}, completed={rb.get('completed', 0)}, "
            f"pending={rb.get('pending', 0)} (peak {rb.get('pending_high_water', 0)}), "
            f"signals_pending={rb.get('signals_pending', 0)}, timeouts={rb.get('timeouts', 0)}, "
            f"readback_timeouts_released={rb.get('readback_timeouts_released', 0)}, "
            f"abandoned={rb.get('abandoned', 0)} (outstanding {rb.get('abandoned_outstanding', 0)}), "
            f"ring={rb.get('ring_done_slot', 0)}..{rb.get('ring_issue_slot', 0)}/{rb.get('ring_capacity', 0)}"
        )

    it = summary.get("io_timeline")
    if isinstance(it, Mapping) and it:
        body.extend(_format_io_timeline_digest(it))

    lm = summary.get("linear_memory")
    if isinstance(lm, Mapping) and lm:
        body.extend(_format_linear_memory_digest(lm, symbol_map=symbol_map))

    ws = summary.get("watched_sections")
    if isinstance(ws, Mapping) and ws:
        rows = [r for r in (ws.get("open") or []) if isinstance(r, Mapping)]
        head = (
            f"  watched_sections: opens={ws.get('opens', 0)} closes={ws.get('closes', 0)} "
            f"open_now={ws.get('open_now', 0)} oldest_open_ms={ws.get('oldest_open_ms', 0)}"
        )
        if rows:
            items = [
                f"tid={r.get('thread')} {r.get('open_ms', 0)}ms from "
                f"{_sanitize_inline(r.get('caller_fn'), max_len=64) or r.get('caller') or '?'}"
                for r in rows[:MAX_BLOCKED_WAITS]
            ]
            head += f", long_open=[{', '.join(items)}]"
        body.append(head)

    wp = summary.get("wait_profile")
    if isinstance(wp, Mapping) and wp.get("windows"):
        body.append(_wait_profile_digest(wp))

    lt = summary.get("live_threads")
    if isinstance(lt, Mapping) and lt:
        total = lt.get("total", 0)
        unblocked_count = lt.get("not_in_blocked_waits_count", 0)
        unblocked = lt.get("not_in_blocked_waits")
        if isinstance(unblocked, list) and unblocked:
            t_strs: list[str] = []
            for entry in unblocked:
                if not isinstance(entry, Mapping):
                    continue
                tid = entry.get("thread_id")
                t_parts = [f"tid={tid}" if tid is not None else "tid=?"]
                rip = _sanitize_inline(entry.get("rip"), max_len=64)
                if rip:
                    t_parts.append(f"rip={rip}")
                last_imp = entry.get("last_import")
                if isinstance(last_imp, Mapping):
                    imp_name = _sanitize_inline(last_imp.get("name"), max_len=MAX_LABEL_LEN)
                    imp_seq = _coerce_non_neg_int(last_imp.get("seq"))
                    if imp_name and imp_seq is not None:
                        t_parts.append(f"last={imp_name}#{imp_seq}")
                    elif imp_name:
                        t_parts.append(f"last={imp_name}")
                    elif imp_seq is not None:
                        t_parts.append(f"last=#{imp_seq}")
                    else:
                        t_parts.append("last=none")
                else:
                    t_parts.append("last=none")
                t_strs.append(" ".join(t_parts))
            extra = (
                (_coerce_non_neg_int(unblocked_count) or len(t_strs)) - len(t_strs)
            )
            if extra > 0:
                t_strs.append(f"+{extra} more")
            body.append(
                f"  live_threads: total={total}, not_in_blocked_waits={unblocked_count} "
                f"[{', '.join(t_strs)}]"
            )
        else:
            body.append(f"  live_threads: total={total}, not_in_blocked_waits={unblocked_count}")

    tb = summary.get("texture_budget")
    if isinstance(tb, Mapping) and tb:
        used_mb = _coerce_non_neg_float(tb.get("used_mb"), digits=2) or 0.0
        budget_mb = _coerce_non_neg_float(tb.get("budget_mb"), digits=2) or 0.0
        peak_mb = _coerce_non_neg_float(tb.get("peak_used_mb"), digits=2) or 0.0
        pending_mb = _coerce_non_neg_float(tb.get("pending_mb"), digits=2) or 0.0
        lru_ev = _coerce_non_neg_int(tb.get("lru_evictions")) or 0
        reclaimed_mb = _coerce_non_neg_float(tb.get("lru_bytes_reclaimed_mb"), digits=2) or 0.0
        evictable_mb = _coerce_non_neg_float(tb.get("evictable_mb"), digits=2) or 0.0
        pinned_mb = _coerce_non_neg_float(tb.get("pinned_mb"), digits=2) or 0.0
        non_ev_mb = _coerce_non_neg_float(tb.get("non_evictable_unpinned_mb"), digits=2) or 0.0
        body.append(
            "  texture_budget: "
            f"used={used_mb:.1f}/{budget_mb:.1f}MB (peak {peak_mb:.1f}MB, pending={pending_mb:.1f}MB), "
            f"lru_evictions={lru_ev} (reclaimed={reclaimed_mb:.1f}MB), "
            f"evictable={evictable_mb:.1f}MB, pinned={pinned_mb:.1f}MB, "
            f"non_evictable_unpinned={non_ev_mb:.1f}MB"
        )
        if any(k in tb for k in ("sync_copied_mb", "sync_unchanged_mb", "sync_unchanged_in_window_mb", "sync_unchanged_non_window_mb")):
            split = (f" (in_window={_coerce_non_neg_int(tb.get('sync_unchanged_in_window_mb')) or 0}MB, non_window={_coerce_non_neg_int(tb.get('sync_unchanged_non_window_mb')) or 0}MB)" if "sync_unchanged_in_window_mb" in tb or "sync_unchanged_non_window_mb" in tb else "")
            body.append(f"  texture_budget sync: copied={_coerce_non_neg_int(tb.get('sync_copied_mb')) or 0}MB, unchanged={_coerce_non_neg_int(tb.get('sync_unchanged_mb')) or 0}MB{split}")

    def _fmt_reason_map(raw_reasons: Any) -> str:
        clean = _sanitize_reason_counts(raw_reasons)
        if not clean:
            return ""
        return "{" + ", ".join(f"{k}={v}" for k, v in clean.items()) + "}"

    def _fmt_hash_entries(raw_entries: Any) -> str:
        if not isinstance(raw_entries, list) or not raw_entries:
            return ""
        rendered: list[str] = []
        for entry in raw_entries[:MAX_GPU_TABLE_ENTRIES]:
            if not isinstance(entry, Mapping):
                continue
            h = _sanitize_inline(entry.get("hash"), max_len=64) or "unknown"
            total = _coerce_non_neg_int(entry.get("total"))
            if total is None:
                total = (_coerce_non_neg_int(entry.get("draws")) or 0) + (
                    _coerce_non_neg_int(entry.get("dispatches")) or 0
                )
            reasons = _sanitize_reason_counts(entry.get("reasons"), max_keys=4)
            if reasons:
                r_str = ",".join(f"{rk}:{rv}" for rk, rv in reasons.items())
                rendered.append(f"{h}={total}({r_str})")
            else:
                rendered.append(f"{h}={total}")
        return "[" + ", ".join(rendered) + "]" if rendered else ""

    bf = summary.get("binding_fallbacks")
    if isinstance(bf, Mapping) and bf:
        bf_parts = [
            f"tracked={_coerce_non_neg_int(bf.get('tracked')) or 0}",
            f"evicted={_coerce_non_neg_int(bf.get('evicted')) or 0}",
            f"draws={_coerce_non_neg_int(bf.get('total_draws')) or 0}",
            f"dispatches={_coerce_non_neg_int(bf.get('total_dispatches')) or 0}",
        ]
        unres_str = _fmt_reason_map(bf.get("unresolved_reasons"))
        if unres_str:
            bf_parts.append(f"unresolved_reasons={unres_str}")
        reasons_str = _fmt_reason_map(bf.get("reasons"))
        if reasons_str:
            bf_parts.append(f"reasons={reasons_str}")
        top_str = _fmt_hash_entries(bf.get("top_entries"))
        if top_str:
            bf_parts.append(f"top={top_str}")
        body.append(f"  binding_fallbacks: {', '.join(bf_parts)}")

    dt = summary.get("gpu_drop_table")
    if isinstance(dt, Mapping) and dt:
        draws = _coerce_non_neg_int(dt.get("total_draws")) or 0
        dispatches = _coerce_non_neg_int(dt.get("total_dispatches")) or 0
        dt_parts = [
            f"tracked={_coerce_non_neg_int(dt.get('tracked')) or 0}",
            f"evicted={_coerce_non_neg_int(dt.get('evicted')) or 0}",
            f"dropped={draws + dispatches} (draws={draws}, dispatches={dispatches})",
        ]
        reasons_str = _fmt_reason_map(dt.get("reasons"))
        if reasons_str:
            dt_parts.append(f"reasons={reasons_str}")
        top_str = _fmt_hash_entries(dt.get("top_entries"))
        if top_str:
            dt_parts.append(f"top={top_str}")
        body.append(f"  gpu_drop_table: {', '.join(dt_parts)}")

    rp = summary.get("ro_pack")
    if isinstance(rp, Mapping) and rp:
        live_mb = _coerce_non_neg_float(rp.get("live_mb"), digits=2) or 0.0
        rp_parts = [
            f"slices={_coerce_non_neg_int(rp.get('slices_allocated')) or 0}",
            f"live_slabs={_coerce_non_neg_int(rp.get('live_slabs')) or 0}",
            f"live_mb={live_mb:.2f}",
            f"created={_coerce_non_neg_int(rp.get('buffers_created')) or 0}",
            f"retired={_coerce_non_neg_int(rp.get('buffers_retired')) or 0}",
            f"wraps={_coerce_non_neg_int(rp.get('pool_wraps')) or 0}",
        ]
        for extra_key in ("pipelines", "draws", "dispatches", "copy_dispatches", "fallbacks"):
            val = _coerce_non_neg_int(rp.get(extra_key))
            if val:
                rp_parts.append(f"{extra_key}={val}")
        body.append(f"  ro_pack: {', '.join(rp_parts)}")

    sp = summary.get("st_spill")
    if isinstance(sp, Mapping) and sp:
        live_mb = _coerce_non_neg_float(sp.get("live_mb"), digits=2) or 0.0
        sp_parts = [
            f"slices={_coerce_non_neg_int(sp.get('slices_allocated')) or 0}",
            f"live_slabs={_coerce_non_neg_int(sp.get('live_slabs')) or 0}",
            f"live_mb={live_mb:.2f}",
            f"created={_coerce_non_neg_int(sp.get('buffers_created')) or 0}",
            f"retired={_coerce_non_neg_int(sp.get('buffers_retired')) or 0}",
            f"wraps={_coerce_non_neg_int(sp.get('pool_wraps')) or 0}",
        ]
        for extra_key in ("pipelines", "dispatches", "scatter_dispatches", "clear_dispatches", "inline_clears", "render_outs"):
            val = _coerce_non_neg_int(sp.get(extra_key))
            if val:
                sp_parts.append(f"{extra_key}={val}")
        body.append(f"  st_spill: {', '.join(sp_parts)}")

    rl = summary.get("rect_list")
    if isinstance(rl, Mapping) and rl:
        rl_parts = [
            f"expanded={_coerce_non_neg_int(rl.get('expanded')) or 0}",
            f"skipped={_coerce_non_neg_int(rl.get('skipped')) or 0}",
            f"indirect_skipped={_coerce_non_neg_int(rl.get('indirect_skipped')) or 0}",
            f"pipelines={_coerce_non_neg_int(rl.get('pipelines')) or 0}",
        ]
        verts = _coerce_non_neg_int(rl.get("vertices_expanded"))
        if verts:
            rl_parts.append(f"vertices={verts}")
        reasons_str = _fmt_reason_map(rl.get("unsupported_reasons"))
        if reasons_str:
            rl_parts.append(f"reasons={reasons_str}")
        body.append(f"  rect_list: {', '.join(rl_parts)}")

    isk = summary.get("indirect_skips")
    if isinstance(isk, Mapping) and isk:
        isk_parts = [
            f"skipped={_coerce_non_neg_int(isk.get('skipped')) or 0}",
            f"commands={_coerce_non_neg_int(isk.get('commands')) or 0}",
            f"truncated={_coerce_non_neg_int(isk.get('truncated_executions')) or 0}"
            f"/{_coerce_non_neg_int(isk.get('truncated_commands')) or 0}",
        ]
        for label, key in (("executed", "executed"), ("by_kind", "skipped_by_kind"), ("reasons", "reasons")):
            rendered = _fmt_reason_map(isk.get(key))
            if rendered:
                isk_parts.append(f"{label}={rendered}")
        body.append(f"  indirect_skips: {', '.join(isk_parts)}")
        for row in (isk.get("samples") or [])[:8]:
            if isinstance(row, Mapping):
                body.append(
                    "    indirect_skip_sample: "
                    + ", ".join(f"{k}={row.get(k)}" for k in ("reason", "kind", *_INDIRECT_SKIP_SAMPLE_INTS, "pipeline")
                                if row.get(k) is not None)
                )

    lol = summary.get("layout_over_limit")
    if isinstance(lol, Mapping) and lol:
        lol_parts = [
            f"rows={_coerce_non_neg_int(lol.get('total_rows')) or 0}",
            f"pipelines={_coerce_non_neg_int(lol.get('total_pipelines')) or 0}",
        ]
        dropped = _coerce_non_neg_int(lol.get("dropped")) or 0
        if dropped > 0:
            lol_parts.append(f"dropped={dropped}")
        top_rows = lol.get("top_rows")
        if isinstance(top_rows, list) and top_rows:
            row_strs: list[str] = []
            for row in top_rows[:MAX_GPU_TABLE_ENTRIES]:
                if not isinstance(row, Mapping):
                    continue
                stage = _sanitize_inline(row.get("stage"), max_len=32) or "unknown"
                rtype = _sanitize_inline(row.get("type"), max_len=48) or "unknown"
                needed = _coerce_non_neg_int(row.get("needed")) or 0
                limit = _coerce_non_neg_int(row.get("limit")) or 0
                over = _coerce_non_neg_int(row.get("over")) or 0
                source = _sanitize_inline(row.get("source"), max_len=32) or "layout"
                cs = _sanitize_inline(row.get("cs"), max_len=64)
                vs = _sanitize_inline(row.get("vs"), max_len=64)
                fs = _sanitize_inline(row.get("fs"), max_len=64)
                if cs:
                    shader_label = f"cs={cs}"
                elif vs and fs:
                    shader_label = f"vs={vs}/fs={fs}"
                elif vs:
                    shader_label = f"vs={vs}"
                elif fs:
                    shader_label = f"fs={fs}"
                else:
                    shader_label = ""
                meta = f"+{over}, {source}" + (f", {shader_label}" if shader_label else "")
                row_strs.append(f"{stage} {rtype} {needed}/{limit} ({meta})")
            if row_strs:
                lol_parts.append(f"top=[{', '.join(row_strs)}]")
        body.append(f"  layout_over_limit: {', '.join(lol_parts)}")

    lru = summary.get("shader_module_lru")
    if isinstance(lru, Mapping) and lru:
        live = _coerce_non_neg_int(lru.get("live_count")) or 0
        max_live = _coerce_non_neg_int(lru.get("max_live")) or 0
        peak = _coerce_non_neg_int(lru.get("peak_live_count")) or 0
        pinned = _coerce_non_neg_int(lru.get("pinned_count")) or 0
        evictions = _coerce_non_neg_int(lru.get("evictions")) or 0
        remats = _coerce_non_neg_int(lru.get("rematerializations")) or 0
        lru_line = (
            "  shader_module_lru: "
            f"live={live}/{max_live} (peak {peak}, pinned={pinned}), "
            f"evictions={evictions}, rematerializations={remats}"
        )
        wgsl_bytes = _coerce_non_neg_int(lru.get("wgsl_bytes"))
        max_wgsl_bytes = _coerce_non_neg_int(lru.get("max_wgsl_bytes"))
        if wgsl_bytes is not None and max_wgsl_bytes is not None and max_wgsl_bytes > 0:
            lru_line += (
                f", wgsl={wgsl_bytes / (1024.0 * 1024.0):.2f}/"
                f"{max_wgsl_bytes / (1024.0 * 1024.0):.2f}MB"
            )
        elif wgsl_bytes is not None and wgsl_bytes > 0:
            lru_line += f", wgsl={wgsl_bytes / (1024.0 * 1024.0):.2f}MB"
        body.append(lru_line)

    worker_error = summary.get("worker_error")
    if isinstance(worker_error, Mapping) and worker_error:
        we_detail = _sanitize_inline(worker_error.get("detail"), max_len=MAX_DEBUG_STATE_LEN) or "Worker error"
        body.append(f"  worker_error: WORKER_ERROR ({we_detail})")

    if not body:
        return []
    return ["runtime_diagnostics:", *body]


SAMPLE_TYPE_HINTS_FILENAME = "sample_type_hints.json"
SAMPLE_TYPE_HINTS_MAX = 4096
NON_INTEGER_SLOTS_MAX = 16384
_SAMPLE_TYPE_HINTS_STAGES = frozenset(("vertex", "fragment", "compute"))
_SAMPLE_TYPE_HINTS_STAGE_ALIASES = {"vs": "vertex", "fs": "fragment", "ps": "fragment", "cs": "compute"}
_SAMPLE_TYPE_HINTS_TYPES = frozenset(("uint", "sint"))
_WGPK_HASH_PREFIX_RE = re.compile(r"^wgpk:(?:(?:vertex|fragment|compute):)?", re.IGNORECASE)
_NON_INT_SLOT_FORMAT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")


def _parse_sample_type_slot_key(item: Any, *, allow_empty_stage: bool = False) -> tuple[str, str, int, int] | None:
    if not isinstance(item, Mapping):
        return None
    raw_hash = item.get("hash")
    if not isinstance(raw_hash, str):
        return None
    hex_part = _WGPK_HASH_PREFIX_RE.sub("", raw_hash.strip())
    if hex_part.startswith(("0x", "0X")):
        hex_part = hex_part[2:]
    if not (1 <= len(hex_part) <= 16):
        return None
    try:
        hash_int = int(hex_part, 16)
    except ValueError:
        return None
    if hash_int <= 0:
        return None
    stage = item.get("stage", "" if allow_empty_stage else None)
    if isinstance(stage, str):
        stage = _SAMPLE_TYPE_HINTS_STAGE_ALIASES.get(stage.strip().lower(), stage.strip().lower())
    if not (allow_empty_stage and stage == "") and (not isinstance(stage, str) or stage not in _SAMPLE_TYPE_HINTS_STAGES):
        return None
    group, binding = item.get("group"), item.get("binding")
    if (not isinstance(group, int) or isinstance(group, bool) or not (0 <= group < 2**32)
            or not isinstance(binding, int) or isinstance(binding, bool) or not (0 <= binding < 2**32)):
        return None
    return (f"0x{hash_int:016x}", stage, group, binding)


def normalize_sample_type_hints(raw_hints: Any) -> list[dict[str, Any]]:
    """Validate, deduplicate, and bound browser-recorded sample-type hints (#663, #2419)."""
    if not isinstance(raw_hints, list) or not raw_hints:
        return []
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int, int]] = set()
    for item in raw_hints:
        if len(out) >= SAMPLE_TYPE_HINTS_MAX:
            break
        key = _parse_sample_type_slot_key(item, allow_empty_stage=False)
        sample_type = item.get("sample_type") if key is not None else None
        if key is None or key in seen or not isinstance(sample_type, str) or sample_type not in _SAMPLE_TYPE_HINTS_TYPES:
            continue
        raw_fmt = item.get("format", "")
        fmt = raw_fmt.strip().lower() if isinstance(raw_fmt, str) else ""
        seen.add(key)
        out.append({"hash": key[0], "stage": key[1], "group": key[2], "binding": key[3], "sample_type": sample_type, "format": fmt})
    return out


def normalize_non_integer_slots(raw_slots: Any) -> list[dict[str, Any]]:
    """Validate, deduplicate, and bound browser-recorded non-integer texture slots."""
    if not isinstance(raw_slots, list) or not raw_slots:
        return []
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int, int]] = set()
    for item in raw_slots:
        if len(out) >= NON_INTEGER_SLOTS_MAX:
            break
        key = _parse_sample_type_slot_key(item, allow_empty_stage=True)
        if key is None or key in seen:
            continue
        raw_fmt = item.get("format", "")
        fmt = raw_fmt.strip().lower() if isinstance(raw_fmt, str) else ""
        if fmt == "undefined" or (fmt and not _NON_INT_SLOT_FORMAT_RE.match(fmt)):
            fmt = ""
        if fmt and not fmt.startswith("depth") and (fmt == "stencil8" or fmt.endswith(("uint", "sint"))):
            continue
        seen.add(key)
        out.append({"hash": key[0], "stage": key[1], "group": key[2], "binding": key[3], "format": fmt})
    return out


def format_sample_type_hints_json(
    hints: Sequence[Mapping[str, Any]],
    non_integer_slots: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Serialize hints (and optional nonIntegerSlots) in the exact `pack-rdna2 --sample-type-hints` / native layout."""
    if not hints and not non_integer_slots:
        return '{"version": 1, "hints": []}\n'
    hints_part = "[\n" + ",\n".join("  " + json.dumps(dict(h)) for h in hints) + "\n]" if hints else "[]"
    if non_integer_slots:
        ni_part = ",\n".join("  " + json.dumps(dict(s)) for s in non_integer_slots)
        return f'{{"version": 1, "hints": {hints_part}, "nonIntegerSlots": [\n{ni_part}\n]}}\n'
    return f'{{"version": 1, "hints": {hints_part}}}\n'
