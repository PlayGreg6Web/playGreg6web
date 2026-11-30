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
MAX_DEBUG_STATE_LEN = 256
MAX_LABEL_LEN = 128

_SECTION_KEYS: frozenset[str] = frozenset(
    {
        "dstorage",
        "streaming_drain",
        "guest_window",
        "blocked_waits",
        "blocked_sync",
        "live_threads",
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


def summarize_runtime_diagnostics(payload: Any) -> dict[str, Any] | None:
    """Summarize `runtimeDiagnostics` from telemetry/probe into a compact sanitized dict.

    Returns `None` when `runtimeDiagnostics` is absent, empty, or contains no
    recognizable diagnostic sections so callers preserve full backwards compatibility.
    """
    raw = extract_runtime_diagnostics(payload)
    if raw is None:
        return None

    summary: dict[str, Any] = {}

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

    if not body:
        return []
    return ["runtime_diagnostics:", *body]
