#!/usr/bin/env python3
"""Offline tests for `tools/browser_trace_collect.py` and its use by `TraceCpuProfiler` (mocked CDP)."""

from __future__ import annotations

import base64
import gzip
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import browser_cpu_profile as bcp  # noqa: E402
import browser_trace_collect as btc  # noqa: E402

EVENTS = [{"ph": "X", "name": f"e{i}", "pid": 1, "tid": 2, "ts": 1000 + i, "dur": 1} for i in range(50)]
TRACE = gzip.compress(json.dumps({"traceEvents": EVENTS}).encode("utf-8"))


class Clock:
    """Manual clock; `FakeCdp.drain_events` advances it, so waits take no real time."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class FakeCdp:
    """Mock browser connection: tracingComplete arrives `complete_after_polls` drains after Tracing.end."""

    def __init__(self, clock: Clock, payload: bytes = TRACE, complete_after_polls: int | None = 0,
                 chunk: int = 1 << 20, fail_read_after: int | None = None, lost_after_polls: int | None = None) -> None:
        self.clock, self.payload, self.chunk = clock, payload, chunk
        self.complete_after_polls, self.fail_read_after = complete_after_polls, fail_read_after
        self.lost_after_polls = lost_after_polls
        self.sent: list[str] = []
        self.polls = 0
        self.pos = 0
        self.closed = False
        self.connection_lost = False

    def connect(self) -> None:
        pass

    def send(self, method, params=None, timeout=None):
        self.sent.append(method)
        if method != "IO.read":
            return {}
        if self.fail_read_after is not None and self.sent.count("IO.read") > self.fail_read_after:
            raise TimeoutError("CDP command IO.read timed out")
        part = self.payload[self.pos:self.pos + self.chunk]
        self.pos += len(part)
        return {"data": base64.b64encode(part).decode("ascii"), "base64Encoded": True, "eof": self.pos >= len(self.payload)}

    def drain_events(self, timeout=0.0):
        self.polls += 1
        self.clock.now += timeout
        if self.lost_after_polls is not None and self.polls > self.lost_after_polls:
            self.connection_lost = True
        if self.complete_after_polls is not None and self.polls > self.complete_after_polls:
            return [{"method": "Tracing.bufferUsage", "params": {}},
                    {"method": "Tracing.tracingComplete", "params": {"stream": "s1"}}]
        return []

    def close(self) -> None:
        self.closed = True


def _profiler(fake: FakeCdp, tmp: str, **kwargs) -> bcp.TraceCpuProfiler:
    return bcp.TraceCpuProfiler((5.0, 6.0), Path(tmp), 9222, cdp_factory=lambda _url: fake,
                                ws_url_fn=lambda _port: "ws://127.0.0.1:9222/devtools/browser/x", **kwargs)


def _run(prof: bcp.TraceCpuProfiler) -> None:
    prof.tick(5.1)
    prof.tick(6.2)
    prof.finish(6.3)  # joins the background collector


class CollectTimeoutTests(unittest.TestCase):
    def test_scales_with_window_and_is_clamped(self) -> None:
        self.assertEqual(btc.collect_timeout_s(10.0, env={}), btc.MIN_COLLECT_TIMEOUT_S)
        self.assertEqual(btc.collect_timeout_s(590.0, env={}), 120.0 + 2.0 * 590.0)
        self.assertEqual(btc.collect_timeout_s(100000.0, env={}), btc.MAX_COLLECT_TIMEOUT_S)

    def test_env_override_wins_unless_invalid(self) -> None:
        self.assertEqual(btc.collect_timeout_s(10.0, env={btc.TIMEOUT_ENV: "45"}), 45.0)
        for bad in ("abc", "0", "-5", ""):
            self.assertEqual(btc.collect_timeout_s(10.0, env={btc.TIMEOUT_ENV: bad}), btc.MIN_COLLECT_TIMEOUT_S)


class WindowSchedulingTests(unittest.TestCase):
    def test_window_ending_inside_the_shutdown_headroom_is_pulled_in(self) -> None:
        self.assertEqual(btc.shutdown_headroom_s(650.0), 60.0)
        self.assertEqual(btc.shutdown_headroom_s(60.0), 15.0)
        self.assertEqual(btc.clamp_window_end(100.0, 650.0, 650.0), 590.0)
        self.assertEqual(btc.clamp_window_end(100.0, 500.0, 650.0), 500.0)
        self.assertEqual(btc.clamp_window_end(100.0, 650.0, None), 650.0)

    def test_window_that_would_collapse_is_left_alone(self) -> None:
        self.assertEqual(btc.clamp_window_end(640.0, 650.0, 650.0), 650.0)

    def test_profiler_stops_before_shutdown_and_reports_it(self) -> None:
        logs: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeCdp(Clock())
            prof = bcp.TraceCpuProfiler((100.0, 650.0), Path(tmp), 1, cdp_factory=lambda _u: fake,
                                        ws_url_fn=lambda _p: "ws://x", run_duration_s=650.0, log=logs.append)
            self.assertEqual(prof.end_s, 590.0)
            prof.tick(100.5)
            prof.tick(589.0)
            self.assertTrue(prof.busy())
            prof.tick(590.1)  # stopped 60 s before the run ends, collection starts while the run goes on
            self.assertEqual(fake.sent[:2], ["Tracing.start", "Tracing.end"])
            prof.finish(620.0)
            report = prof.report()
            self.assertEqual(report["window_s"], [100.0, 590.0])
            self.assertEqual(report["requested_end_s"], 650.0)
            self.assertTrue(any("pulled in to 590s" in line for line in logs))


class StreamPathTests(unittest.TestCase):
    def test_delayed_tracing_complete_still_collects(self) -> None:
        clock = Clock()
        fake = FakeCdp(clock, complete_after_polls=90)
        with tempfile.TemporaryDirectory() as tmp:
            stream = btc.wait_for_stream(fake, 300.0, log=lambda _m: None, tag="t", clock=clock)
        self.assertEqual(stream, "s1")
        self.assertGreater(clock.now, 90.0)  # polled well past the old fixed 120 s limit

    def test_progress_is_logged_while_waiting(self) -> None:
        clock, logs = Clock(), []
        btc.wait_for_stream(FakeCdp(clock, complete_after_polls=70), 300.0, log=logs.append, tag="t", clock=clock)
        self.assertEqual(len(logs), 2)
        self.assertIn("still waiting for tracingComplete", logs[0])

    def test_profiler_with_delayed_complete_writes_trace_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeCdp(Clock(), complete_after_polls=5)
            prof = _profiler(fake, tmp)
            _run(prof)
            self.assertEqual(fake.sent, ["Tracing.start", "Tracing.end", "IO.read", "IO.close"])
            self.assertTrue(fake.closed)
            self.assertEqual(len(bcp.load_trace_events(Path(tmp) / bcp.TRACE_FILE)), 50)
            self.assertTrue((Path(tmp) / bcp.SUMMARY_FILE).is_file())
            self.assertNotIn("error", prof.report())
            self.assertNotIn("partial", prof.report())

    def test_stream_is_read_in_chunks_until_eof(self) -> None:
        fake = FakeCdp(Clock(), chunk=40)
        out = io.BytesIO()
        total = btc.read_stream(fake, "s1", out, deadline=1e9, clock=Clock())
        self.assertEqual(out.getvalue(), TRACE)
        self.assertEqual(total, len(TRACE))
        self.assertGreater(fake.sent.count("IO.read"), 2)

    def test_tracing_complete_without_stream_is_an_error(self) -> None:
        class NoStream(FakeCdp):
            def drain_events(self, timeout=0.0):
                return [{"method": "Tracing.tracingComplete", "params": {}}]

        with self.assertRaises(OSError):
            btc.wait_for_stream(NoStream(Clock()), 10.0, log=lambda _m: None, tag="t", clock=Clock())


class TimeoutAndPartialTests(unittest.TestCase):
    def test_no_tracing_complete_times_out_with_a_clear_error_and_no_file(self) -> None:
        logs: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeCdp(Clock(), complete_after_polls=None)
            prof = _profiler(fake, tmp, collect_timeout_s=3.0, log=logs.append)
            prof.tick(5.1)
            prof.tick(6.2)
            prof.finish(6.3)
            self.assertFalse(prof.busy())
            self.assertIn("no Tracing.tracingComplete", prof.report()["error"])
            self.assertIn(btc.TIMEOUT_ENV, prof.report()["error"])
            self.assertNotIn("trace", prof.report())
            self.assertFalse((Path(tmp) / bcp.TRACE_FILE).exists())
            self.assertTrue(fake.closed)
            self.assertTrue(any("collecting the trace failed" in line for line in logs))

    def test_lost_connection_fails_fast_instead_of_waiting_for_the_timeout(self) -> None:
        clock = Clock()
        fake = FakeCdp(clock, complete_after_polls=None, lost_after_polls=2)
        with self.assertRaisesRegex(OSError, "connection closed"):
            btc.wait_for_stream(fake, 1800.0, log=lambda _m: None, tag="t", clock=clock)
        self.assertLess(clock.now, 10.0)

    def test_stream_read_cut_short_keeps_and_summarizes_the_partial_trace(self) -> None:
        big = gzip.compress(json.dumps({"traceEvents": EVENTS * 40}).encode("utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeCdp(Clock(), payload=big, chunk=len(big) // 3 + 1, fail_read_after=1)
            prof = _profiler(fake, tmp)
            _run(prof)
            report = prof.report()
            self.assertTrue(report["partial"])
            self.assertIn("collecting the trace failed", report["error"])
            self.assertEqual(report["trace"], bcp.TRACE_FILE)
            self.assertLess(report["trace_bytes"], len(big))
            self.assertEqual(report["summary"], bcp.SUMMARY_FILE)
            self.assertTrue((Path(tmp) / bcp.SUMMARY_FILE).is_file())
            self.assertIn("IO.close", fake.sent)  # the stream handle is released even after the failure
            salvaged = bcp.load_trace_events(Path(tmp) / bcp.TRACE_FILE)
            self.assertTrue(0 < len(salvaged) < len(EVENTS) * 40)

    def test_load_partial_events_handles_truncated_gzip_and_json(self) -> None:
        self.assertEqual(len(btc.load_partial_events(TRACE)), 50)
        events = btc.load_partial_events(TRACE[: len(TRACE) // 2])
        self.assertTrue(0 < len(events) < 50)
        self.assertEqual(events, EVENTS[: len(events)])
        plain = json.dumps({"traceEvents": EVENTS}).encode("utf-8")
        cut = btc.load_partial_events(plain[:-40])
        self.assertEqual(cut, EVENTS[: len(cut)])
        self.assertGreater(len(cut), 40)
        self.assertEqual(btc.load_partial_events(b""), [])
        self.assertEqual(btc.load_partial_events(b"not json"), [])

    def test_finish_waits_for_the_scaled_collect_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prof = _profiler(FakeCdp(Clock()), tmp)
            self.assertEqual(prof.collect_timeout_s, btc.MIN_COLLECT_TIMEOUT_S)


if __name__ == "__main__":
    unittest.main()
