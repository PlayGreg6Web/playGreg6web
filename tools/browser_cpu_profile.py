#!/usr/bin/env python3
"""CPU profile of every Chrome thread for a time window of a browser boot (#2419).

`run_browser_boot.py --cpu-profile START-END` (seconds after navigation) records a Chrome trace with
V8's sampling CPU profiler (`disabled-by-default-v8.cpu_profiler`, ~1 ms interval, every isolate:
page, workers, pthreads) through the browser's DevTools endpoint, writes it to
`<run>/cpu-trace.json.gz` (loads in chrome://tracing / DevTools Performance) and a per-thread
self-time digest to `<run>/cpu-profile.txt`. Build with `--wasm-symbols` so wasm frames are named.

Summarize again (other window, more rows) without a run:

    python tools/browser_cpu_profile.py summarize <run>/cpu-trace.json.gz --window 11-13 --top 40

Frames are classified as `guest` (lifted `sub_<VA>` code), `runtime` (other wasm: the C++ runtime),
`js` (loader / worker JS), `glue` (V8's js-to-wasm / wasm-to-js trampolines), `wait` and `v8`
(`(program)`, `(garbage collector)`, `(idle)`). V8's sampler records a thread that is blocked in
`memory.atomic.wait` / `Atomics.wait` with the waiting frame on top, so those frames (`WAIT_FUNCTIONS`)
are blocked time, not CPU; `busy` leaves out `wait`, `(idle)` and `(program)`.
The trace is collected on a background thread, so the run loop keeps going while it is read. Collection
waits for Chrome's `Tracing.tracingComplete` up to a timeout that scales with the window (override:
`PLAYGTA6_TRACE_COLLECT_TIMEOUT_S`); a stream read cut short keeps the partial trace and still summarizes
it (`browser_trace_collect.py`). A window ending too close to the run's end is pulled in so tracing stops
before shutdown.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import threading
import time
import urllib.request
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import browser_trace_collect as btc

# v8.wasm adds wasm.CompileLazy & co. as duration events, so lazy compile time shows up per thread.
CATEGORIES = ("disabled-by-default-v8.cpu_profiler", "v8.wasm", "__metadata")
HIRES_CATEGORY = "disabled-by-default-v8.cpu_profiler.hires"  # 0.1 ms instead of 1 ms
TRACE_FILE = "cpu-trace.json.gz"
SUMMARY_FILE = "cpu-profile.txt"
SUMMARY_JSON_FILE = "cpu-profile.json"

_WINDOW_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)s?\s*-\s*(\d+(?:\.\d+)?)s?\s*$")
_GUEST_RE = re.compile(r"^(?:sub|loc|guest)_[0-9A-Fa-f]{6,}")
V8_SPECIAL = frozenset({"(program)", "(garbage collector)", "(idle)", "(root)", "Instance", "Module"})
# Frames whose self time is a thread blocked in a futex / Atomics.wait (musl/emscripten waits, and the
# HTTPFS mailbox's synchronous round trip, which spins briefly then Atomics.waits for the IO worker).
WAIT_FUNCTIONS = frozenset({
    "_do_futex_wait", "emscripten_futex_wait", "__timedwait_cp", "__timedwait", "__wait",
    "_emscripten_thread_sleep", "emscripten_thread_sleep", "_runRoundtripSyncCore",
})
GLUE_PREFIXES = ("js-to-wasm", "wasm-to-js", "js-to-js", "wasm-to-capi")
NOT_BUSY_KINDS = frozenset({"wait"})
NOT_BUSY_NAMES = frozenset({"(idle)", "(program)"})


def parse_window(spec: str) -> tuple[float, float]:
    """`9-30` / `9s-30s` / `9.5-12` -> (start_s, end_s); end must be after start."""
    m = _WINDOW_RE.match(str(spec or ""))
    if not m:
        raise ValueError(f"expected START-END in seconds (e.g. 9-30), got {spec!r}")
    start, end = float(m.group(1)), float(m.group(2))
    if end <= start:
        raise ValueError(f"window end {end:g}s must be after start {start:g}s")
    return start, end


def windows_overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """True when two (start_s, end_s) windows share time; touching ends do not overlap."""
    return a[0] < b[1] and b[0] < a[1]


def classify_frame(function_name: str, url: str, code_type: str = "") -> str:
    name = function_name or ""
    if name in V8_SPECIAL:
        return "v8"
    if name in WAIT_FUNCTIONS:
        return "wait"
    if name.startswith(GLUE_PREFIXES):
        return "glue"
    if _GUEST_RE.match(name):
        return "guest"
    if code_type.lower() == "wasm" or url.startswith("wasm://") or url.split("?")[0].endswith(".wasm"):
        return "runtime"
    return "js"


def browser_ws_url(cdp_port: int, timeout_s: float = 5.0) -> str:
    with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/version", timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    url = data.get("webSocketDebuggerUrl") if isinstance(data, dict) else None
    if not isinstance(url, str) or not url:
        raise OSError("no browser webSocketDebuggerUrl on /json/version")
    return url


class TraceCpuProfiler:
    """Starts Chrome tracing with the V8 CPU profiler at `start_s` and stops it at `end_s`.

    Call `tick(elapsed_s)` from the run loop and `finish(elapsed_s)` once after it; failures are
    recorded in `self.error` and never raise into the run.
    """

    def __init__(
        self,
        window: tuple[float, float],
        run_dir: Path,
        cdp_port: int,
        *,
        cdp_factory: Callable[[str], Any],
        ws_url_fn: Callable[[int], str] = browser_ws_url,
        hires: bool = False,
        log: Callable[[str], None] | None = None,
        categories: Sequence[str] = CATEGORIES,
        trace_file: str = TRACE_FILE,
        summarizer: Callable[[list[dict[str, Any]], float], tuple[dict[str, Any], str]] | None = None,
        summary_files: tuple[str, str] = (SUMMARY_FILE, SUMMARY_JSON_FILE),
        tag: str = "cpu-profile",
        buffer_kb: int | None = None,
        run_duration_s: float | None = None,
        collect_timeout_s: float | None = None,
    ) -> None:
        self.start_s, self.end_s = window
        self.requested_end_s = self.end_s
        self.end_s = btc.clamp_window_end(self.start_s, self.end_s, run_duration_s)
        self.collect_timeout_s = collect_timeout_s or btc.collect_timeout_s(self.end_s - self.start_s)
        self.run_dir = Path(run_dir)
        self.cdp_port = cdp_port
        self.cdp_factory = cdp_factory
        self.ws_url_fn = ws_url_fn
        self.hires = hires
        self.log = log or (lambda _msg: None)
        self.categories = tuple(categories)
        self.trace_file = trace_file
        self.summarizer = summarizer or _cpu_summarizer
        self.summary_files = summary_files
        self.tag = tag
        self.buffer_kb = buffer_kb
        self.client: Any = None
        self.started_at_s: float | None = None
        self.stopped_at_s: float | None = None
        self.done = False
        self.error: str | None = None
        self.trace_path: Path | None = None
        self.partial = False
        self.summary: dict[str, Any] | None = None
        self._collector: threading.Thread | None = None

    def tick(self, elapsed_s: float) -> None:
        if self.done:
            return
        if self.client is None and elapsed_s >= self.start_s:
            self._start(elapsed_s)
        elif self.client is not None and elapsed_s >= self.end_s:
            self._stop(elapsed_s)

    def busy(self) -> bool:
        """Tracing, or still collecting a stopped trace: Chrome runs one trace at a time."""
        return self.client is not None or (self._collector is not None and self._collector.is_alive())

    def finish(self, elapsed_s: float, timeout_s: float | None = None) -> None:
        """Stop if still tracing and wait for the collector (Chrome must still be running)."""
        timeout_s = self.collect_timeout_s + 30.0 if timeout_s is None else timeout_s
        if not self.done:
            if self.client is not None:
                self._stop(elapsed_s)
            else:
                self.done = True
                self.error = self.error or f"run ended at {elapsed_s:.1f}s before the profile window started"
        if self._collector is not None:
            self._collector.join(timeout_s)
            if self._collector.is_alive():
                self.error = self.error or f"trace collection still running after {timeout_s:.0f}s"

    def _start(self, elapsed_s: float) -> None:
        try:
            client = self.cdp_factory(self.ws_url_fn(self.cdp_port))
            client.connect()
            categories = list(self.categories) + ([HIRES_CATEGORY] if self.hires else [])
            trace_config: dict[str, Any] = {
                "recordMode": "recordAsMuchAsPossible",
                "includedCategories": categories,
                "excludedCategories": ["*"],
            }
            if self.buffer_kb:
                trace_config["traceBufferSizeInKb"] = int(self.buffer_kb)
            client.send(
                "Tracing.start",
                {
                    "traceConfig": trace_config,
                    "transferMode": "ReturnAsStream",
                    "streamFormat": "json",
                    "streamCompression": "gzip",
                },
                timeout=30.0,
            )
        except Exception as exc:  # noqa: BLE001 - profiling must never break the run
            self.done = True
            self.error = f"Tracing.start failed: {exc}"
            self.log(f"[{self.tag}] {self.error}")
            return
        self.client = client
        self.started_at_s = elapsed_s
        self.log(f"[{self.tag}] tracing started at {elapsed_s:.2f}s (window {self.start_s:g}-{self.end_s:g}s)")
        if self.end_s != self.requested_end_s:
            self.log(f"[{self.tag}] window end {self.requested_end_s:g}s pulled in to {self.end_s:g}s: tracing stops "
                     "before the run's shutdown so the trace can be collected while Chrome is still up")

    def _stop(self, elapsed_s: float) -> None:
        client, self.client = self.client, None
        self.done = True
        self.stopped_at_s = elapsed_s
        try:
            client.send("Tracing.end", timeout=30.0)
        except Exception as exc:  # noqa: BLE001
            self.error = f"Tracing.end failed: {exc}"
            self.log(f"[{self.tag}] {self.error}")
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass
            return
        self.log(f"[{self.tag}] tracing stopped at {elapsed_s:.2f}s; collecting {self.trace_file} in the background "
                 f"(waits up to {self.collect_timeout_s:.0f}s)")
        self._collector = threading.Thread(target=self._collect, args=(client,), name=self.tag, daemon=True)
        self._collector.start()

    def _collect(self, client: Any) -> None:
        path = self.run_dir / self.trace_file
        deadline = time.monotonic() + self.collect_timeout_s
        stream = None
        try:
            stream = btc.wait_for_stream(client, deadline, log=self.log, tag=self.tag)
            with path.open("wb") as fh:
                btc.read_stream(client, stream, fh, deadline)
        except Exception as exc:  # noqa: BLE001
            self.error = f"collecting the trace failed: {exc}"
            self.log(f"[{self.tag}] {self.error}")
        if stream is not None:
            try:
                client.send("IO.close", {"handle": stream}, timeout=10.0)
            except Exception:  # noqa: BLE001
                pass
        try:
            client.close()
        except Exception:  # noqa: BLE001
            pass
        if not path.is_file() or path.stat().st_size == 0:
            path.unlink(missing_ok=True)
            return
        self.trace_path = path
        self.partial = self.error is not None
        try:
            events = load_trace_events(path)
            self.summary, text = self.summarizer(events, self.started_at_s or 0.0)
            (self.run_dir / self.summary_files[0]).write_text(text, encoding="utf-8")
            (self.run_dir / self.summary_files[1]).write_text(json.dumps(self.summary, indent=1), encoding="utf-8")
            note = f" (partial: {len(events)} events salvaged from {path.stat().st_size} bytes)" if self.partial else ""
            self.log(f"[{self.tag}] wrote {self.trace_file} and {self.summary_files[0]}{note}")
        except Exception as exc:  # noqa: BLE001
            self.error = self.error or f"summarizing the trace failed: {exc}"
            self.log(f"[{self.tag}] summarizing the trace failed: {exc}")

    def report(self) -> dict[str, Any]:
        out: dict[str, Any] = {"window_s": [self.start_s, self.end_s], "hires": self.hires}
        if self.end_s != self.requested_end_s:
            out["requested_end_s"] = self.requested_end_s
        if self.started_at_s is not None:
            out["started_at_s"] = round(self.started_at_s, 2)
        if self.stopped_at_s is not None:
            out["stopped_at_s"] = round(self.stopped_at_s, 2)
        if self.trace_path is not None:
            out["trace"] = self.trace_path.name
            out["trace_bytes"] = self.trace_path.stat().st_size
        if self.partial:
            out["partial"] = True
        if self.summary is not None:
            out["summary"] = self.summary_files[0]
        if self.error:
            out["error"] = self.error
        return out


def _cpu_summarizer(events: list[dict[str, Any]], origin_s: float) -> tuple[dict[str, Any], str]:
    summary = summarize(events, origin_s=origin_s)
    return summary, format_summary(summary)


def load_trace_events(path: Path) -> list[dict[str, Any]]:
    """Events of a (gzip) trace file; a truncated one yields the complete events it holds."""
    raw = Path(path).read_bytes()
    try:
        data = json.loads((gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw).decode("utf-8", errors="replace"))
    except (EOFError, OSError, ValueError, zlib.error):
        return btc.load_partial_events(raw)
    events = data.get("traceEvents") if isinstance(data, dict) else data
    return [e for e in events or [] if isinstance(e, dict)]


@dataclass
class _Profile:
    pid: int
    tid: int
    start_us: float | None = None
    nodes: dict[int, tuple[str, str, int]] = field(default_factory=dict)  # id -> (name, kind, parent)
    samples: list[tuple[float, int]] = field(default_factory=list)  # (ts_us, node id)
    last_us: float | None = None


def _collect_profiles(events: Iterable[Mapping[str, Any]]) -> tuple[dict[str, _Profile], dict[tuple[int, int], str]]:
    profiles: dict[str, _Profile] = {}
    thread_names: dict[tuple[int, int], str] = {}
    chunks: list[Mapping[str, Any]] = []
    for ev in events:
        name = ev.get("name")
        if name == "thread_name" and ev.get("ph") == "M":
            thread_names[(int(ev.get("pid", 0)), int(ev.get("tid", 0)))] = str((ev.get("args") or {}).get("name") or "")
        elif name == "Profile":
            key = f"{ev.get('pid')}:{ev.get('id')}"
            prof = profiles.setdefault(key, _Profile(int(ev.get("pid", 0)), int(ev.get("tid", 0))))
            start = ((ev.get("args") or {}).get("data") or {}).get("startTime")
            prof.start_us = float(start) if start is not None else float(ev.get("ts", 0))
        elif name == "ProfileChunk":
            chunks.append(ev)
    chunks.sort(key=lambda e: float(e.get("ts", 0)))
    for ev in chunks:
        key = f"{ev.get('pid')}:{ev.get('id')}"
        prof = profiles.setdefault(key, _Profile(int(ev.get("pid", 0)), int(ev.get("tid", 0))))
        data = (ev.get("args") or {}).get("data") or {}
        cpu = data.get("cpuProfile") or {}
        for node in cpu.get("nodes") or []:
            frame = node.get("callFrame") or {}
            fname = str(frame.get("functionName") or "(anonymous)")
            kind = classify_frame(fname, str(frame.get("url") or ""), str(frame.get("codeType") or ""))
            prof.nodes[int(node["id"])] = (fname, kind, int(node.get("parent") or 0))
        if prof.last_us is None:
            prof.last_us = prof.start_us if prof.start_us is not None else float(ev.get("ts", 0))
        for node_id, delta in zip(cpu.get("samples") or [], data.get("timeDeltas") or []):
            prof.last_us += float(delta)
            prof.samples.append((prof.last_us, int(node_id)))
    return profiles, thread_names


def _nearest(prof: _Profile, node_id: int, kind: str) -> str | None:
    seen = 0
    node = prof.nodes.get(node_id)
    while node is not None and seen < 4096:
        if node[1] == kind:
            return node[0]
        node = prof.nodes.get(node[2])
        seen += 1
    return None


def summarize(
    events: Iterable[Mapping[str, Any]],
    *,
    origin_s: float = 0.0,
    window: tuple[float, float] | None = None,
    top: int = 25,
    min_busy_ms: float = 50.0,
) -> dict[str, Any]:
    """Per-thread self time by function and frame kind.

    `origin_s` is the run time (seconds after navigation) at which tracing started; sample times are
    reported on that axis. `window` restricts to [start, end) on the same axis.
    """
    events = list(events)
    profiles, thread_names = _collect_profiles(events)
    all_ts = [float(e["ts"]) for e in events if isinstance(e.get("ts"), (int, float)) and float(e["ts"]) > 0]
    t0_us = min(all_ts) if all_ts else 0.0

    def to_s(ts_us: float) -> float:
        return origin_s + (ts_us - t0_us) / 1e6

    # Duration events (wasm.CompileLazy, ...) per thread; B/E pairs are folded into durations too.
    event_ms: dict[tuple[int, int], Counter[str]] = defaultdict(Counter)
    open_events: dict[tuple[int, int], list[tuple[str, float]]] = defaultdict(list)
    for ev in events:
        ph, ts = ev.get("ph"), ev.get("ts")
        if ph not in ("X", "B", "E") or not isinstance(ts, (int, float)) or "cpu_profiler" in str(ev.get("cat", "")):
            continue
        key = (int(ev.get("pid", 0)), int(ev.get("tid", 0)))
        if ph == "B":
            open_events[key].append((str(ev.get("name")), float(ts)))
            continue
        if ph == "E":
            if not open_events[key]:
                continue
            name, begin = open_events[key].pop()
            dur = float(ts) - begin
        else:
            name, begin, dur = str(ev.get("name")), float(ts), float(ev.get("dur") or 0.0)
        if window is None or window[0] <= to_s(begin) < window[1]:
            event_ms[key][name] += dur / 1000.0

    def event_rows(key: tuple[int, int]) -> list[list[Any]]:
        return [[n, round(v, 1)] for n, v in event_ms.get(key, Counter()).most_common(5)]

    threads: list[dict[str, Any]] = []
    profiled: set[tuple[int, int]] = set()
    for prof in profiles.values():
        if not prof.samples:
            continue
        self_ms: Counter[str] = Counter()
        kind_ms: Counter[str] = Counter()
        name_kind: dict[str, str] = {}
        callers: dict[str, Counter[str]] = defaultdict(Counter)
        per_second: Counter[int] = Counter()
        span = [None, None]
        for i, (ts, node_id) in enumerate(prof.samples):
            nxt = prof.samples[i + 1][0] if i + 1 < len(prof.samples) else ts
            dur_ms = max(0.0, min(nxt - ts, 50_000.0)) / 1000.0  # time until the next sample, capped at 50 ms
            t_s = to_s(ts)
            if window is not None and not (window[0] <= t_s < window[1]):
                continue
            span[0] = t_s if span[0] is None else span[0]
            span[1] = t_s
            node = prof.nodes.get(node_id, ("(unknown)", "v8", 0))
            fname, kind = node[0], node[1]
            self_ms[fname] += dur_ms
            kind_ms[kind] += dur_ms
            name_kind[fname] = kind
            if fname not in NOT_BUSY_NAMES and kind not in NOT_BUSY_KINDS:
                per_second[int(t_s)] += dur_ms
            if kind in ("runtime", "js", "glue", "wait"):
                guest = _nearest(prof, node[2], "guest")
                if guest:
                    callers[fname][guest] += dur_ms
        profiled.add((prof.pid, prof.tid))
        total = sum(kind_ms.values())
        busy = total - sum(self_ms.get(n, 0.0) for n in NOT_BUSY_NAMES) - sum(kind_ms.get(k, 0.0) for k in NOT_BUSY_KINDS)
        if busy < min_busy_ms:
            continue
        rows = []
        for fname, ms in self_ms.most_common(top):
            row: dict[str, Any] = {"name": fname, "kind": name_kind.get(fname, "v8"), "ms": round(ms, 1),
                                   "pct": round(100.0 * ms / total, 1) if total else 0.0}
            if callers.get(fname):
                row["guest_callers"] = [[g, round(v, 1)] for g, v in callers[fname].most_common(3)]
            rows.append(row)
        threads.append({
            "pid": prof.pid,
            "tid": prof.tid,
            "thread": thread_names.get((prof.pid, prof.tid), ""),
            "from_s": round(span[0], 2) if span[0] is not None else None,
            "to_s": round(span[1], 2) if span[1] is not None else None,
            "sampled_ms": round(total, 1),
            "busy_ms": round(busy, 1),
            "kinds_ms": {k: round(v, 1) for k, v in sorted(kind_ms.items())},
            "busy_per_second_ms": {str(k): round(v) for k, v in sorted(per_second.items())},
            "top_self": rows,
            "trace_events_ms": event_rows((prof.pid, prof.tid)),
        })
    threads.sort(key=lambda t: -t["busy_ms"])
    others = sorted(
        ([pid, tid, thread_names.get((pid, tid), ""), round(sum(c.values()), 1), event_rows((pid, tid))]
         for (pid, tid), c in event_ms.items() if (pid, tid) not in profiled and sum(c.values()) >= min_busy_ms),
        key=lambda r: -r[3],
    )
    return {"origin_s": origin_s, "window_s": list(window) if window else None, "threads": threads,
            "unprofiled_threads_events_ms": others}


def format_summary(summary: Mapping[str, Any]) -> str:
    lines = []
    win = summary.get("window_s")
    lines.append(f"CPU profile: self time per thread (busy = not wait/idle/program)" + (f", window {win[0]:g}-{win[1]:g}s" if win else ""))
    for t in summary.get("threads") or []:
        kinds = " ".join(f"{k}={v:.0f}" for k, v in (t.get("kinds_ms") or {}).items())
        lines.append("")
        lines.append(f"== pid {t['pid']} tid {t['tid']} {t.get('thread') or ''}  {t['from_s']}-{t['to_s']}s  "
                     f"busy {t['busy_ms']:.0f} ms of {t['sampled_ms']:.0f}  [{kinds}]")
        per_s = t.get("busy_per_second_ms") or {}
        if per_s:
            lines.append("   busy/s: " + " ".join(f"{k}:{v}" for k, v in per_s.items()))
        if t.get("trace_events_ms"):
            lines.append("   events: " + ", ".join(f"{n} {v:.0f} ms" for n, v in t["trace_events_ms"]))
        for row in t.get("top_self") or []:
            extra = ""
            if row.get("guest_callers"):
                extra = "  <- " + ", ".join(f"{g} {v:.0f}" for g, v in row["guest_callers"])
            lines.append(f"   {row['ms']:9.1f} ms {row['pct']:5.1f}%  {row['kind']:<7} {row['name'][:110]}{extra}")
    others = summary.get("unprofiled_threads_events_ms") or []
    if others:
        lines.append("")
        lines.append("== threads without JS/wasm samples (e.g. V8 background compile), trace event time:")
        for pid, tid, name, total, rows in others:
            lines.append(f"   pid {pid} tid {tid} {name}: {total:.0f} ms  " + ", ".join(f"{n} {v:.0f}" for n, v in rows))
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summarize", help="per-thread self time of a cpu-trace.json(.gz)")
    s.add_argument("trace", type=Path)
    s.add_argument("--window", help="START-END on the run axis (seconds after navigation)")
    s.add_argument("--origin-s", type=float, help="run time when tracing started (default: from <run>/command.json)")
    s.add_argument("--top", type=int, default=25)
    s.add_argument("--min-busy-ms", type=float, default=50.0)
    s.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    origin = args.origin_s
    if origin is None:
        cmd = args.trace.parent / "command.json"
        try:
            origin = float(json.loads(cmd.read_text(encoding="utf-8"))["cpu_profile"]["started_at_s"])
        except (OSError, ValueError, KeyError, TypeError):
            origin = 0.0
    summary = summarize(
        load_trace_events(args.trace),
        origin_s=origin,
        window=parse_window(args.window) if args.window else None,
        top=args.top,
        min_busy_ms=args.min_busy_ms,
    )
    print(json.dumps(summary, indent=1) if args.json else format_summary(summary), end="" if not args.json else "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
