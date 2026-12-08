"""GPU worker busy / idle share from the worker's own periodic console lines (parse only, no web/ changes).

Two opt-in lines carry it, both with a `windowMs` the line covers:
- `[rb_trace] {...}` (`--rb-trace`, web/workers/readback_stall_trace.js): `busyMs` is time inside ring
  drains; `gapMs.{backlog,maps,compiles,none}` is the idle time between drains split by what was
  outstanding. busy% + idle% is about 100.
- `[gpu_call] {...}` (`--gpu-call-timing`, web/workers/gpu_call_timing.js): `callMs` is time inside WebGPU
  calls, a lower bound of the busy time.

The report's `worker_busy` holds the shares over the windows that began after world entry (the IN_GAME
milestone) and over the whole run. The worker's own clock is not the harness clock, so each window is
placed by the console line's elapsed-seconds prefix (the time the line was logged = the window's end).
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence

RB_PREFIX = "[rb_trace] "
CALL_PREFIX = "[gpu_call] "
GAP_KINDS = ("backlog", "maps", "compiles", "none")
SKEW_S = 1.0  # a window may start this much before the entry time and still count as after it
_ELAPSED_RE = re.compile(r"^\s*\[\s*(\d+(?:\.\d+)?)\s*s\s*\]")


def _num(value: Any) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0 else 0.0


def _windows(lines: Sequence[str], prefix: str) -> list[tuple[float, dict[str, Any]]]:
    """(logged-at seconds, payload) of every `prefix` line with a positive `windowMs` and an elapsed prefix."""
    out: list[tuple[float, dict[str, Any]]] = []
    for line in lines:
        if not isinstance(line, str):
            continue
        at = line.find(prefix)
        m = _ELAPSED_RE.match(line)
        if at < 0 or m is None:
            continue
        try:
            payload = json.loads(line[at + len(prefix):])
        except ValueError:
            continue
        if isinstance(payload, dict) and _num(payload.get("windowMs")) > 0:
            out.append((float(m.group(1)), payload))
    return out


def _pct(part: float, whole: float) -> float:
    return round(100.0 * part / whole, 1)


def _rb_summary(windows: Sequence[tuple[float, dict[str, Any]]]) -> dict[str, Any] | None:
    if not windows:
        return None
    wall = sum(_num(p["windowMs"]) for _t, p in windows)
    busy = sum(_num(p.get("busyMs")) for _t, p in windows)
    gaps = {k: sum(_num((p.get("gapMs") or {}).get(k)) for _t, p in windows) for k in GAP_KINDS}
    return {
        "windows": len(windows),
        "wall_ms": round(wall),
        "busy_pct": _pct(busy, wall),
        "idle_pct": _pct(sum(gaps.values()), wall),
        "idle_split_pct": {k: _pct(v, wall) for k, v in gaps.items()},
        "presents": int(sum(_num(p.get("presents")) for _t, p in windows)),
        "drains": int(sum(_num(p.get("drains")) for _t, p in windows)),
    }


def _call_summary(windows: Sequence[tuple[float, dict[str, Any]]]) -> dict[str, Any] | None:
    if not windows:
        return None
    wall = sum(_num(p["windowMs"]) for _t, p in windows)
    return {
        "windows": len(windows),
        "wall_ms": round(wall),
        "webgpu_call_pct": _pct(sum(_num(p.get("callMs")) for _t, p in windows), wall),
    }


def extract_worker_busy(lines: Sequence[str] | None, world_entry_ms: float | None = None) -> dict[str, Any] | None:
    """`worker_busy` report object, or None when the page logged no `[rb_trace]` / `[gpu_call]` window."""
    rb = _windows(lines or (), RB_PREFIX)
    calls = _windows(lines or (), CALL_PREFIX)
    if not rb and not calls:
        return None
    entry_s = world_entry_ms / 1000.0 if isinstance(world_entry_ms, (int, float)) and world_entry_ms >= 0 else None

    def after(ws: Sequence[tuple[float, dict[str, Any]]]) -> list[tuple[float, dict[str, Any]]]:
        if entry_s is None:
            return []
        return [(t, p) for t, p in ws if t - _num(p["windowMs"]) / 1000.0 >= entry_s - SKEW_S]

    out: dict[str, Any] = {"world_entry_s": None if entry_s is None else round(entry_s, 2)}
    for scope, pick in (("after_world_entry", after), ("whole_run", list)):
        section = {k: v for k, v in (("rb_trace", _rb_summary(pick(rb))), ("gpu_call", _call_summary(pick(calls)))) if v}
        if section:
            out[scope] = section
    return out


def report_fields(lines: Sequence[str] | None, milestones: Mapping[str, Any] | None) -> dict[str, Any]:
    """`{"worker_busy": ...}` for `report.update(...)`, empty when there is nothing to report."""
    ms = (milestones or {}).get("IN_GAME")
    found = extract_worker_busy(lines, ms if isinstance(ms, (int, float)) else None)
    return {} if found is None else {"worker_busy": found}
