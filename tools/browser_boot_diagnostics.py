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

import math
import os
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

MAX_BLOCKED_WAITS = 5
MAX_BLOCKED_SYNC = 5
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
        "requests_completed",
        "requests_failed",
        "bytes_delivered",
        "submits",
        "bcpack_requests",
        "bcpack_decoded",
    )
    valid_seen = False
    out: dict[str, Any] = {}
    for key in counter_keys:
        parsed = _coerce_non_neg_int(raw.get(key))
        if parsed is not None:
            valid_seen = True
            out[key] = parsed
        else:
            out[key] = 0

    raw_debug = raw.get("debug_state")
    if isinstance(raw_debug, str):
        valid_seen = True
        out["debug_state"] = _sanitize_inline(raw_debug, max_len=MAX_DEBUG_STATE_LEN)
    else:
        out["debug_state"] = ""

    if not valid_seen:
        # Check secondary known dstorage counters so a valid partial snapshot isn't dropped.
        for secondary in (
            "requests_cancelled",
            "file_reads",
            "coalesced_requests",
            "decompressed_requests",
            "live_queues",
            "physical_page_requests",
        ):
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

        entries.append(
            {
                "thread_id": tid,
                "blocked_ms": blocked_ms if blocked_ms is not None else 0.0,
                "handle": handle,
                "type": wait_type or "unknown",
            }
        )

    entries.sort(
        key=lambda e: (
            -float(e["blocked_ms"]),
            e["thread_id"] if e["thread_id"] is not None else (1 << 63),
        )
    )
    total = max(len(entries), explicit_total) if explicit_total is not None else len(entries)
    return {"total": total, "longest": entries[:MAX_BLOCKED_WAITS]}, blocked_tids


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

        entries.append(
            {
                "tid": tid,
                "kind": kind or "unknown",
                "key": key_val,
                "blocked_ms": blocked_ms if blocked_ms is not None else 0.0,
            }
        )

    entries.sort(
        key=lambda e: (
            -float(e["blocked_ms"]),
            e["tid"] if e["tid"] is not None else (1 << 63),
        )
    )
    total = max(len(entries), explicit_total) if explicit_total is not None else len(entries)
    return {"total": total, "longest": entries[:MAX_BLOCKED_SYNC]}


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
    for parent_key in ("boot_state", "bootState", "diagnostics", "bootDiagnostics"):
        sub = payload.get(parent_key)
        if isinstance(sub, Mapping):
            gpu = sub.get("gpu")
            if isinstance(gpu, Mapping):
                out.append(gpu)
            out.append(sub)
    for key in ("gpu", "native_executor", "nativeExecutor"):
        sub = payload.get(key)
        if isinstance(sub, Mapping):
            out.append(sub)
    out.append(payload)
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
        (
            "non_evictable_unpinned_count",
            ("non_evictable_unpinned_count", "nonEvictableUnpinnedCount"),
        ),
        ("textures_capped", ("textures_capped", "texturesCapped")),
        ("mips_dropped", ("mips_dropped", "mipsDropped")),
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
        ("max_live", ("max_live", "maxLive")),
        ("live_count", ("live_count", "liveCount", "size")),
        ("peak_live_count", ("peak_live_count", "peakLiveCount", "peak")),
        ("pinned_count", ("pinned_count", "pinnedCount", "pinned")),
        ("evictions", ("evictions",)),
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

    return out if valid_seen else None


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

    shader_module_lru = _summarize_shader_module_lru(
        _pick_section_value(raw, gpu_fallbacks, ("shader_module_lru", "shaderModuleLru"))
    )
    if shader_module_lru is not None:
        summary["shader_module_lru"] = shader_module_lru

    return summary if summary else None


def format_runtime_diagnostics_digest(summary: Mapping[str, Any] | None) -> list[str]:
    """Render concise human-readable digest lines from a summarized `runtime_diagnostics` dict."""
    if not isinstance(summary, Mapping) or not summary:
        return []

    body: list[str] = []

    ds = summary.get("dstorage")
    if isinstance(ds, Mapping) and ds:
        parts = [
            f"completed={ds.get('requests_completed', 0)}",
            f"failed={ds.get('requests_failed', 0)}",
            f"bytes={ds.get('bytes_delivered', 0)}",
            f"submits={ds.get('submits', 0)}",
            f"bcpack={ds.get('bcpack_decoded', 0)}/{ds.get('bcpack_requests', 0)}",
        ]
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
                items_str.append(f"{tid_str} {ms_str} {target}")
            if items_str:
                body.append(f"  blocked_sync: total={total}, longest=[{', '.join(items_str)}]")
            else:
                body.append(f"  blocked_sync: total={total}")
        else:
            body.append(f"  blocked_sync: total={total}")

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
        body.append(
            "  shader_module_lru: "
            f"live={live}/{max_live} (peak {peak}, pinned={pinned}), "
            f"evictions={evictions}, rematerializations={remats}"
        )

    if not body:
        return []
    return ["runtime_diagnostics:", *body]
