#!/usr/bin/env python3
"""Chrome GPU-process trace for a time window of a browser boot (#2419).

`run_browser_boot.py --chrome-trace START-END` (seconds after navigation) records a Chrome trace with
the GPU / Dawn / IPC categories (`CATEGORIES`, no V8) through the browser's DevTools endpoint and ends it
explicitly at END, so the trace is saved even when the page traps or dies later in the run. It writes
`<run>/chrome-trace.json.gz` (loads in chrome://tracing / ui.perfetto.dev) and a per-thread slice digest
`<run>/chrome-trace.txt`: busy time (top-level slices) per second, top slices by self time, and how many
slices each top name ran per second, for every thread that was busy for at least `min_busy_ms`.

Summarize again (other window, more rows) without a run:

    python tools/browser_gpu_trace.py summarize <run>/chrome-trace.json.gz --window 340-365 --top 40

Recording and collection reuse `browser_cpu_profile.TraceCpuProfiler`.

`PLAYGTA6_CHROME_TRACE_EXTRA_CATEGORIES` (comma-separated) adds categories, e.g. the renderer and worker
threads with V8 GC: `devtools.timeline,v8,v8.execute,blink,disabled-by-default-v8.gc,disabled-by-default-devtools.timeline`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import browser_cpu_profile

CATEGORIES = (
    "gpu",
    "gpu.dawn",
    "gpu.service",
    "gpu.angle",
    "gpu.capture",
    "toplevel",
    "toplevel.flow",
    "ipc",
    "mojom",
    "viz",
    "disabled-by-default-gpu.service",
    "disabled-by-default-gpu.dawn",
    "disabled-by-default-gpu.dawn.validation",
    "disabled-by-default-gpu.dawn.recording",
    "disabled-by-default-gpu_cmd_queue",
    "disabled-by-default-gpu.device",
    "__metadata",
)
TRACE_FILE = "chrome-trace.json.gz"
SUMMARY_FILE = "chrome-trace.txt"
SUMMARY_JSON_FILE = "chrome-trace.json"
BUFFER_KB = 1_000_000
EXTRA_CATEGORIES_ENV = "PLAYGTA6_CHROME_TRACE_EXTRA_CATEGORIES"


def categories(env: Mapping[str, str] | None = None) -> tuple[str, ...]:
    extra = (os.environ if env is None else env).get(EXTRA_CATEGORIES_ENV, "")
    added = tuple(c.strip() for c in extra.split(",") if c.strip() and c.strip() not in CATEGORIES)
    return CATEGORIES + added


def make_tracer(
    window: tuple[float, float],
    run_dir: Path,
    cdp_port: int,
    *,
    cdp_factory: Callable[[str], Any],
    log: Callable[[str], None] | None = None,
    **kwargs: Any,
) -> browser_cpu_profile.TraceCpuProfiler:
    return browser_cpu_profile.TraceCpuProfiler(
        window,
        run_dir,
        cdp_port,
        cdp_factory=cdp_factory,
        log=log,
        categories=categories(),
        trace_file=TRACE_FILE,
        summarizer=_summarizer,
        summary_files=(SUMMARY_FILE, SUMMARY_JSON_FILE),
        tag="chrome-trace",
        buffer_kb=BUFFER_KB,
        **kwargs,
    )


def _summarizer(events: list[dict[str, Any]], origin_s: float) -> tuple[dict[str, Any], str]:
    summary = summarize(events, origin_s=origin_s)
    return summary, format_summary(summary)


def _slices(events: Iterable[Mapping[str, Any]]) -> dict[tuple[int, int], list[tuple[float, float, str]]]:
    """Complete slices (begin_us, end_us, name) per thread; B/E pairs are matched per thread."""
    out: dict[tuple[int, int], list[tuple[float, float, str]]] = defaultdict(list)
    open_events: dict[tuple[int, int], list[tuple[str, float]]] = defaultdict(list)
    for ev in sorted((e for e in events if e.get("ph") in ("X", "B", "E")), key=lambda e: float(e.get("ts") or 0)):
        ts = ev.get("ts")
        if not isinstance(ts, (int, float)):
            continue
        key = (int(ev.get("pid", 0)), int(ev.get("tid", 0)))
        ph = ev.get("ph")
        if ph == "B":
            open_events[key].append((str(ev.get("name")), float(ts)))
        elif ph == "E":
            if open_events[key]:
                name, begin = open_events[key].pop()
                out[key].append((begin, float(ts), name))
        else:
            out[key].append((float(ts), float(ts) + float(ev.get("dur") or 0.0), str(ev.get("name"))))
    return out


def summarize(
    events: Iterable[Mapping[str, Any]],
    *,
    origin_s: float = 0.0,
    window: tuple[float, float] | None = None,
    top: int = 25,
    per_second_names: int = 8,
    min_busy_ms: float = 200.0,
) -> dict[str, Any]:
    """Per-thread slice digest. `origin_s` is the run time at which tracing started (the earliest event)."""
    events = list(events)
    process_names: dict[int, str] = {}
    thread_names: dict[tuple[int, int], str] = {}
    for ev in events:
        if ev.get("ph") != "M":
            continue
        name = str((ev.get("args") or {}).get("name") or "")
        if ev.get("name") == "process_name":
            process_names[int(ev.get("pid", 0))] = name
        elif ev.get("name") == "thread_name":
            thread_names[(int(ev.get("pid", 0)), int(ev.get("tid", 0)))] = name
    all_ts = [float(e["ts"]) for e in events if isinstance(e.get("ts"), (int, float)) and float(e["ts"]) > 0]
    t0_us = min(all_ts) if all_ts else 0.0

    def to_s(ts_us: float) -> float:
        return origin_s + (ts_us - t0_us) / 1e6

    threads: list[dict[str, Any]] = []
    for key, slices in _slices(events).items():
        if window is not None:
            slices = [s for s in slices if window[0] <= to_s(s[0]) < window[1]]
        if not slices:
            continue
        slices.sort(key=lambda s: (s[0], -s[1]))
        self_us: Counter[str] = Counter()
        total_us: Counter[str] = Counter()
        count: Counter[str] = Counter()
        busy_per_s: Counter[int] = Counter()
        top_count_per_s: dict[str, Counter[int]] = defaultdict(Counter)
        stack: list[list[Any]] = []  # [end_us, name, child_us, begin_us]

        def pop_until(ts: float) -> None:
            while stack and stack[-1][0] <= ts:
                end, name, child, begin = stack.pop()
                self_us[name] += max(0.0, (end - begin) - child)

        for begin, end, name in slices:
            pop_until(begin)
            dur = max(0.0, end - begin)
            total_us[name] += dur
            count[name] += 1
            if stack:
                end = min(end, stack[-1][0])
                stack[-1][2] += max(0.0, end - begin)
            else:
                busy_per_s[int(to_s(begin))] += dur
                top_count_per_s[name][int(to_s(begin))] += 1
            stack.append([end, name, 0.0, begin])
        pop_until(float("inf"))
        busy_ms = sum(busy_per_s.values()) / 1000.0
        if busy_ms < min_busy_ms:
            continue
        top_names = [n for n, _ in self_us.most_common(per_second_names)]
        threads.append({
            "pid": key[0],
            "tid": key[1],
            "process": process_names.get(key[0], ""),
            "thread": thread_names.get(key, ""),
            "from_s": round(to_s(slices[0][0]), 2),
            "to_s": round(to_s(max(s[1] for s in slices)), 2),
            "busy_ms": round(busy_ms, 1),
            "slices": sum(count.values()),
            "busy_per_second_ms": {str(k): round(v / 1000.0) for k, v in sorted(busy_per_s.items())},
            "top_self": [
                {"name": n, "self_ms": round(v / 1000.0, 1), "total_ms": round(total_us[n] / 1000.0, 1),
                 "count": count[n], "max_ms": None}
                for n, v in self_us.most_common(top)
            ],
            "top_level_count_per_second": {
                n: {str(k): v for k, v in sorted(top_count_per_s.get(n, Counter()).items())} for n in top_names
            },
        })
        maxes: dict[str, float] = defaultdict(float)
        for begin, end, name in slices:
            maxes[name] = max(maxes[name], end - begin)
        for row in threads[-1]["top_self"]:
            row["max_ms"] = round(maxes[row["name"]] / 1000.0, 1)
    threads.sort(key=lambda t: -t["busy_ms"])
    return {"origin_s": origin_s, "window_s": list(window) if window else None, "threads": threads}


def format_summary(summary: Mapping[str, Any]) -> str:
    win = summary.get("window_s")
    lines = ["Chrome trace: busy time (top-level slices) and self time per thread"
             + (f", window {win[0]:g}-{win[1]:g}s" if win else "")]
    for t in summary.get("threads") or []:
        lines.append("")
        lines.append(f"== pid {t['pid']} ({t.get('process') or '?'}) tid {t['tid']} {t.get('thread') or ''}  "
                     f"{t['from_s']}-{t['to_s']}s  busy {t['busy_ms']:.0f} ms, {t['slices']} slices")
        per_s = t.get("busy_per_second_ms") or {}
        if per_s:
            lines.append("   busy/s: " + " ".join(f"{k}:{v}" for k, v in per_s.items()))
        for row in t.get("top_self") or []:
            lines.append(f"   self {row['self_ms']:9.1f} ms  total {row['total_ms']:9.1f} ms  n={row['count']:<7} "
                         f"max {row['max_ms']:8.1f} ms  {row['name'][:100]}")
        for name, per in (t.get("top_level_count_per_second") or {}).items():
            if per:
                lines.append(f"   top-level n/s {name[:60]}: " + " ".join(f"{k}:{v}" for k, v in per.items()))
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summarize", help="per-thread slice digest of a chrome-trace.json(.gz)")
    s.add_argument("trace", type=Path)
    s.add_argument("--window", help="START-END on the run axis (seconds after navigation)")
    s.add_argument("--origin-s", type=float, help="run time when tracing started (default: from <run>/command.json)")
    s.add_argument("--top", type=int, default=25)
    s.add_argument("--min-busy-ms", type=float, default=200.0)
    s.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    origin = args.origin_s
    if origin is None:
        try:
            meta = json.loads((args.trace.parent / "command.json").read_text(encoding="utf-8"))
            origin = float(meta["chrome_trace"]["started_at_s"])
        except (OSError, ValueError, KeyError, TypeError):
            origin = 0.0
    summary = summarize(
        browser_cpu_profile.load_trace_events(args.trace),
        origin_s=origin,
        window=browser_cpu_profile.parse_window(args.window) if args.window else None,
        top=args.top,
        min_busy_ms=args.min_busy_ms,
    )
    print(json.dumps(summary, indent=1) if args.json else format_summary(summary), end="" if not args.json else "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
