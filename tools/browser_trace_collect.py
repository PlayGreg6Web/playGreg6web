#!/usr/bin/env python3
"""Robust collection of a finished Chrome trace over DevTools (#2419).

`browser_cpu_profile.TraceCpuProfiler` (`run_browser_boot.py --cpu-profile` / `--chrome-trace`) ends
tracing with `transferMode: ReturnAsStream`; Chrome announces the stream with `Tracing.tracingComplete`
only after every process has flushed its buffer, which under a heavily loaded GPU worker can take minutes
for a long window. This module holds the pieces that make that step survive:

- `collect_timeout_s` scales the wait with the traced window (override: `PLAYGTA6_TRACE_COLLECT_TIMEOUT_S`).
- `wait_for_stream` / `read_stream` wait for `tracingComplete` and read the stream with `IO.read`, logging
  progress and failing early when the DevTools connection died.
- `load_partial_events` salvages the complete events of a truncated (gzip) trace so a read that stopped
  half way still yields a summary.
- `clamp_window_end` ends a window well before the run's shutdown so collection overlaps the run.
"""

from __future__ import annotations

import base64
import json
import os
import time
import zlib
from typing import Any, Callable, Mapping

TIMEOUT_ENV = "PLAYGTA6_TRACE_COLLECT_TIMEOUT_S"
MIN_COLLECT_TIMEOUT_S = 300.0
MAX_COLLECT_TIMEOUT_S = 1800.0
COLLECT_BASE_S = 120.0
COLLECT_S_PER_TRACED_S = 2.0
IO_READ_CHUNK = 4 << 20
IO_READ_CALL_TIMEOUT_S = 60.0
PROGRESS_LOG_S = 30.0
MIN_HEADROOM_S = 15.0
MAX_HEADROOM_S = 60.0
MIN_WINDOW_S = 1.0


def collect_timeout_s(traced_s: float, env: Mapping[str, str] | None = None) -> float:
    """Seconds to wait for a trace of `traced_s` seconds: the env override, else scaled and clamped."""
    raw = str((os.environ if env is None else env).get(TIMEOUT_ENV, "")).strip()
    if raw:
        try:
            if float(raw) > 0:
                return float(raw)
        except ValueError:
            pass
    return min(MAX_COLLECT_TIMEOUT_S, max(MIN_COLLECT_TIMEOUT_S, COLLECT_BASE_S + COLLECT_S_PER_TRACED_S * max(0.0, traced_s)))


def shutdown_headroom_s(run_duration_s: float) -> float:
    """How long before the run's end tracing must have been stopped (10% of the run, 15-60 s)."""
    return min(MAX_HEADROOM_S, max(MIN_HEADROOM_S, 0.1 * run_duration_s))


def clamp_window_end(start_s: float, end_s: float, run_duration_s: float | None) -> float:
    """End of the window, pulled in so tracing stops `shutdown_headroom_s` before the run ends.

    Left alone when the window already ends in time, or when clamping would leave under `MIN_WINDOW_S`.
    """
    if run_duration_s is None:
        return end_s
    limit = run_duration_s - shutdown_headroom_s(run_duration_s)
    return end_s if end_s <= limit or limit < start_s + MIN_WINDOW_S else limit


def wait_for_stream(
    client: Any,
    deadline: float,
    *,
    log: Callable[[str], None],
    tag: str,
    poll_s: float = 1.0,
    clock: Callable[[], float] = time.monotonic,
) -> str:
    """Block until `Tracing.tracingComplete` and return its stream handle.

    Raises TimeoutError at `deadline` (a `clock()` value) and OSError when the connection died.
    """
    began = clock()
    next_log = began + PROGRESS_LOG_S
    while True:
        for ev in client.drain_events(timeout=poll_s):
            if ev.get("method") != "Tracing.tracingComplete":
                continue
            params = ev.get("params") or {}
            if params.get("dataLossOccurred"):
                log(f"[{tag}] Chrome reports trace data loss (buffer full); the trace is incomplete")
            stream = params.get("stream")
            if stream is None:
                raise OSError("tracingComplete without a stream handle")
            return str(stream)
        now = clock()
        if getattr(client, "connection_lost", False):
            raise OSError(f"DevTools connection closed {now - began:.0f}s after Tracing.end, before tracingComplete")
        if now >= deadline:
            raise TimeoutError(
                f"no Tracing.tracingComplete {now - began:.0f}s after Tracing.end "
                f"(raise {TIMEOUT_ENV}; Chrome was still flushing its trace buffers)"
            )
        if now >= next_log:
            log(f"[{tag}] still waiting for tracingComplete ({now - began:.0f}s of {deadline - began:.0f}s)")
            next_log = now + PROGRESS_LOG_S


def read_stream(
    client: Any,
    handle: str,
    fh: Any,
    deadline: float,
    *,
    chunk_size: int = IO_READ_CHUNK,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Copy an `IO.read` stream into `fh`, flushing per chunk so an interrupted read keeps its prefix.

    Returns the byte count; raises (TimeoutError / CDP errors) after the bytes read so far are in `fh`.
    """
    total = 0
    while True:
        remaining = deadline - clock()
        if remaining <= 0:
            raise TimeoutError(f"trace stream read ran past the collect timeout after {total} bytes")
        chunk = client.send("IO.read", {"handle": handle, "size": chunk_size}, timeout=min(IO_READ_CALL_TIMEOUT_S, remaining))
        data = chunk.get("data") or ""
        raw = base64.b64decode(data) if chunk.get("base64Encoded") else data.encode("latin1")
        fh.write(raw)
        fh.flush()
        total += len(raw)
        if chunk.get("eof"):
            return total


def load_partial_events(raw: bytes) -> list[dict[str, Any]]:
    """Complete trace events of a possibly truncated (gzip) Chrome JSON trace."""
    if raw[:2] == b"\x1f\x8b":
        inflater, parts = zlib.decompressobj(16 + zlib.MAX_WBITS), []
        try:
            for off in range(0, len(raw), 1 << 16):
                parts.append(inflater.decompress(raw[off:off + (1 << 16)]))
        except zlib.error:
            pass
        raw = b"".join(parts)
    text = raw.decode("utf-8", errors="replace")
    key = text.find('"traceEvents"')
    pos = text.find("[", max(key, 0))
    if pos < 0:
        return []
    decoder, events, pos = json.JSONDecoder(), [], pos + 1
    while pos < len(text):
        while pos < len(text) and text[pos] in " \r\n\t,":
            pos += 1
        if pos >= len(text) or text[pos] != "{":
            break
        try:
            obj, pos = decoder.raw_decode(text, pos)
        except ValueError:
            break
        events.append(obj)
    return events
