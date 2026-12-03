#!/usr/bin/env python3
"""Offline unit tests for `tools/browser_cpu_profile.py` (`run_browser_boot.py --cpu-profile`)."""

from __future__ import annotations

import base64
import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import browser_cpu_profile as bcp  # noqa: E402


def _node(node_id: int, name: str, parent: int = 0, url: str = "") -> dict:
    return {"id": node_id, "parent": parent, "callFrame": {"functionName": name, "url": url}}


def _sample_trace() -> list[dict]:
    """One worker: 3 ms in a runtime helper called from guest code, 1 ms guest self, 2 ms idle."""
    wasm = "wasm://wasm/abcd"
    nodes = [
        _node(1, "(root)"),
        _node(2, "(idle)", 1),
        _node(3, "sub_140054DF0", 1, wasm),
        _node(4, "pg6::mem::translate(unsigned long)", 3, wasm),
        _node(5, "_do_futex_wait", 3, wasm),
    ]
    return [
        {"ph": "M", "name": "thread_name", "pid": 7, "tid": 11, "args": {"name": "DedicatedWorker thread"}},
        {"ph": "P", "name": "Profile", "pid": 7, "tid": 11, "id": "0x1", "ts": 1_000_000,
         "args": {"data": {"startTime": 1_000_000}}},
        {"ph": "P", "name": "ProfileChunk", "pid": 7, "tid": 11, "id": "0x1", "ts": 1_000_500,
         "args": {"data": {"cpuProfile": {"nodes": nodes, "samples": [4, 4, 4]}, "timeDeltas": [1000, 1000, 1000]}}},
        {"ph": "P", "name": "ProfileChunk", "pid": 7, "tid": 11, "id": "0x1", "ts": 1_004_000,
         "args": {"data": {"cpuProfile": {"samples": [3, 2, 2, 2, 5, 5]}, "timeDeltas": [1000, 1000, 1000, 1000, 1000, 1000]}}},
        {"ph": "X", "name": "wasm.CompileLazy", "cat": "v8.wasm", "pid": 7, "tid": 11, "ts": 1_001_000, "dur": 2500},
        {"ph": "B", "name": "wasm.CompileLazy", "cat": "v8.wasm", "pid": 7, "tid": 11, "ts": 1_003_000},
        {"ph": "E", "name": "wasm.CompileLazy", "cat": "v8.wasm", "pid": 7, "tid": 11, "ts": 1_003_500},
        {"ph": "X", "name": "wasm.ExecuteCompilationUnits", "cat": "v8.wasm", "pid": 7, "tid": 99, "ts": 1_001_000,
         "dur": 80_000},
    ]


class FakeCdp:
    def __init__(self, payload: bytes) -> None:
        self.sent: list[str] = []
        self.payload = payload
        self.closed = False

    def connect(self) -> None:
        pass

    def send(self, method, params=None, timeout=None):
        self.sent.append(method)
        if method == "IO.read":
            return {"data": base64.b64encode(self.payload).decode("ascii"), "base64Encoded": True, "eof": True}
        return {}

    def drain_events(self, timeout=0.0):
        return [{"method": "Tracing.tracingComplete", "params": {"stream": "s1"}}]

    def close(self) -> None:
        self.closed = True


class ParseWindowTests(unittest.TestCase):
    def test_accepts_seconds(self) -> None:
        self.assertEqual(bcp.parse_window("9-30"), (9.0, 30.0))
        self.assertEqual(bcp.parse_window("9.5s-12s"), (9.5, 12.0))

    def test_rejects_bad_specs(self) -> None:
        for spec in ("", "30-9", "9", "a-b", "5-5"):
            with self.assertRaises(ValueError):
                bcp.parse_window(spec)


class WindowsOverlapTests(unittest.TestCase):
    def test_overlap_and_disjoint(self) -> None:
        self.assertTrue(bcp.windows_overlap((360.0, 420.0), (400.0, 440.0)))
        self.assertTrue(bcp.windows_overlap((400.0, 440.0), (360.0, 420.0)))
        self.assertFalse(bcp.windows_overlap((360.0, 395.0), (405.0, 440.0)))
        self.assertFalse(bcp.windows_overlap((360.0, 400.0), (400.0, 440.0)))


class ClassifyTests(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(bcp.classify_frame("sub_1454F50F0", "wasm://wasm/x"), "guest")
        self.assertEqual(bcp.classify_frame("pg6::mem::translate", "http://h/dist/runtime.wasm", "wasm"), "runtime")
        self.assertEqual(bcp.classify_frame("malloc", "", "wasm"), "runtime")
        self.assertEqual(bcp.classify_frame("_do_futex_wait", "http://h/dist/runtime.wasm", "wasm"), "wait")
        self.assertEqual(bcp.classify_frame("js-to-wasm", "", "JS"), "glue")
        self.assertEqual(bcp.classify_frame("onmessage", "http://127.0.0.1/runtime.js"), "js")
        self.assertEqual(bcp.classify_frame("(garbage collector)", ""), "v8")


class SummarizeTests(unittest.TestCase):
    def test_self_time_kinds_and_guest_callers(self) -> None:
        summary = bcp.summarize(_sample_trace(), origin_s=10.0, min_busy_ms=0.0)
        (thread,) = summary["threads"]
        self.assertEqual(thread["thread"], "DedicatedWorker thread")
        top = {row["name"]: row for row in thread["top_self"]}
        helper = top["pg6::mem::translate(unsigned long)"]
        self.assertEqual(helper["kind"], "runtime")
        self.assertAlmostEqual(helper["ms"], 3.0)
        self.assertEqual(helper["guest_callers"], [["sub_140054DF0", 3.0]])
        self.assertAlmostEqual(top["sub_140054DF0"]["ms"], 1.0)
        self.assertAlmostEqual(thread["busy_ms"], 4.0)
        self.assertEqual(thread["kinds_ms"]["v8"], 3.0)
        self.assertEqual(thread["kinds_ms"]["wait"], 1.0)  # last sample has no successor -> 0 ms
        self.assertGreaterEqual(thread["from_s"], 10.0)
        self.assertEqual(thread["trace_events_ms"], [["wasm.CompileLazy", 3.0]])
        self.assertEqual(summary["unprofiled_threads_events_ms"][0][:2], [7, 99])

    def test_window_filters_samples(self) -> None:
        # Trace starts at ts 1.0 s (= run 10 s); the guest sample is at +4 ms, the helper at +1..3 ms.
        summary = bcp.summarize(_sample_trace(), origin_s=10.0, window=(10.0035, 11.0), min_busy_ms=0.0)
        (thread,) = summary["threads"]
        self.assertEqual([r["name"] for r in thread["top_self"] if r["kind"] not in ("v8", "wait")], ["sub_140054DF0"])

    def test_format_summary_lists_threads(self) -> None:
        text = bcp.format_summary(bcp.summarize(_sample_trace(), min_busy_ms=0.0))
        self.assertIn("tid 11", text)
        self.assertIn("<- sub_140054DF0 3", text)


class ProfilerTests(unittest.TestCase):
    def test_start_stop_writes_trace_and_summary(self) -> None:
        payload = gzip.compress(json.dumps({"traceEvents": _sample_trace()}).encode("utf-8"))
        fake = FakeCdp(payload)
        with tempfile.TemporaryDirectory() as tmp:
            prof = bcp.TraceCpuProfiler((5.0, 6.0), Path(tmp), 9222, cdp_factory=lambda _url: fake,
                                        ws_url_fn=lambda _port: "ws://127.0.0.1:9222/devtools/browser/x")
            prof.tick(4.0)
            self.assertEqual(fake.sent, [])
            self.assertFalse(prof.busy())
            prof.tick(5.1)
            self.assertEqual(fake.sent, ["Tracing.start"])
            self.assertTrue(prof.busy())
            prof.tick(6.2)
            prof.finish(6.3)  # joins the background collector
            self.assertFalse(prof.busy())
            self.assertEqual(fake.sent[1:], ["Tracing.end", "IO.read", "IO.close"])
            self.assertTrue(fake.closed)
            self.assertTrue((Path(tmp) / bcp.TRACE_FILE).is_file())
            self.assertTrue((Path(tmp) / bcp.SUMMARY_FILE).read_text(encoding="utf-8").startswith("CPU profile"))
            self.assertEqual(json.loads((Path(tmp) / bcp.SUMMARY_JSON_FILE).read_text(encoding="utf-8"))["origin_s"], 5.1)
            report = prof.report()
            self.assertEqual(report["started_at_s"], 5.1)
            self.assertNotIn("error", report)
            prof.finish(7.0)  # no-op once done
            self.assertEqual(len(fake.sent), 4)

    def test_run_ending_before_window_reports_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prof = bcp.TraceCpuProfiler((50.0, 60.0), Path(tmp), 1, cdp_factory=lambda _u: None,
                                        ws_url_fn=lambda _p: "ws://x")
            prof.finish(20.0)
            self.assertIn("before the profile window", prof.report()["error"])

    def test_start_failure_never_raises(self) -> None:
        def boom(_port: int) -> str:
            raise OSError("no endpoint")

        with tempfile.TemporaryDirectory() as tmp:
            prof = bcp.TraceCpuProfiler((0.0, 1.0), Path(tmp), 1, cdp_factory=lambda _u: None, ws_url_fn=boom)
            prof.tick(0.5)
            self.assertIn("Tracing.start failed", prof.report()["error"])


if __name__ == "__main__":
    unittest.main()
