#!/usr/bin/env python3
"""Offline unit tests for `tools/browser_gpu_trace.py` (`run_browser_boot.py --chrome-trace`)."""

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

import browser_gpu_trace as bgt  # noqa: E402
import run_browser_boot as rbb  # noqa: E402


def _gpu_trace() -> list[dict]:
    """GPU main thread: a 10 ms RunTask with a 6 ms CreateBindGroup inside, then a 2 ms B/E WriteBuffer."""
    return [
        {"ph": "M", "name": "process_name", "pid": 3, "args": {"name": "GPU Process"}},
        {"ph": "M", "name": "thread_name", "pid": 3, "tid": 4, "args": {"name": "CrGpuMain"}},
        {"ph": "X", "name": "ThreadControllerImpl::RunTask", "cat": "toplevel", "pid": 3, "tid": 4,
         "ts": 1_000_000, "dur": 10_000},
        {"ph": "X", "name": "CreateBindGroup", "cat": "gpu.dawn", "pid": 3, "tid": 4, "ts": 1_001_000, "dur": 6_000},
        {"ph": "B", "name": "WriteBuffer", "cat": "gpu.dawn", "pid": 3, "tid": 4, "ts": 2_000_000},
        {"ph": "E", "name": "WriteBuffer", "cat": "gpu.dawn", "pid": 3, "tid": 4, "ts": 2_002_000},
    ]


class FakeCdp:
    def __init__(self, payload: bytes) -> None:
        self.sent: list[tuple[str, dict | None]] = []
        self.payload = payload

    def connect(self) -> None:
        pass

    def send(self, method, params=None, timeout=None):
        self.sent.append((method, params))
        if method == "IO.read":
            return {"data": base64.b64encode(self.payload).decode("ascii"), "base64Encoded": True, "eof": True}
        return {}

    def drain_events(self, timeout=0.0):
        return [{"method": "Tracing.tracingComplete", "params": {"stream": "s1"}}]

    def close(self) -> None:
        pass


class ChromeTraceTests(unittest.TestCase):
    def test_arg_parses_window_and_rejects_cpu_profile_combo(self) -> None:
        args = rbb.build_arg_parser().parse_args(["--chrome-trace", "330-365"])
        self.assertEqual(args.chrome_trace, "330-365")
        with self.assertRaises(SystemExit):
            rbb.build_arg_parser().parse_args(["--chrome-trace", "365-330"])

    def test_extra_categories_from_env(self) -> None:
        self.assertEqual(bgt.categories({}), bgt.CATEGORIES)
        cats = bgt.categories({bgt.EXTRA_CATEGORIES_ENV: " v8, toplevel,,disabled-by-default-v8.gc "})
        self.assertEqual(cats, bgt.CATEGORIES + ("v8", "disabled-by-default-v8.gc"))

    def test_starts_at_start_ends_at_end_and_saves(self) -> None:
        fake = FakeCdp(gzip.compress(json.dumps({"traceEvents": _gpu_trace()}).encode("utf-8")))
        with tempfile.TemporaryDirectory() as tmp:
            tracer = bgt.make_tracer((330.0, 365.0), Path(tmp), 9222, cdp_factory=lambda _u: fake,
                                     ws_url_fn=lambda _p: "ws://x")
            tracer.tick(329.0)
            self.assertEqual(fake.sent, [])
            tracer.tick(330.2)
            method, params = fake.sent[0]
            self.assertEqual(method, "Tracing.start")
            cats = params["traceConfig"]["includedCategories"]
            self.assertIn("gpu.dawn", cats)
            self.assertIn("disabled-by-default-gpu.service", cats)
            self.assertFalse([c for c in cats if "v8" in c])
            tracer.tick(350.0)
            self.assertEqual(len(fake.sent), 1)
            tracer.tick(365.1)  # explicit end at END, before the run (and Chrome) goes away
            self.assertEqual(fake.sent[1][0], "Tracing.end")
            tracer.finish(380.0)  # joins the collector; no second Tracing.end
            self.assertEqual([m for m, _ in fake.sent], ["Tracing.start", "Tracing.end", "IO.read", "IO.close"])
            self.assertTrue((Path(tmp) / bgt.TRACE_FILE).is_file())
            text = (Path(tmp) / bgt.SUMMARY_FILE).read_text(encoding="utf-8")
            self.assertTrue(text.startswith("Chrome trace"))
            report = tracer.report()
            self.assertEqual((report["started_at_s"], report["stopped_at_s"]), (330.2, 365.1))
            self.assertNotIn("error", report)

    def test_summarize_self_time_and_busy(self) -> None:
        summary = bgt.summarize(_gpu_trace(), origin_s=330.0, min_busy_ms=0.0)
        (thread,) = summary["threads"]
        self.assertEqual(thread["thread"], "CrGpuMain")
        self.assertAlmostEqual(thread["busy_ms"], 12.0)
        rows = {r["name"]: r for r in thread["top_self"]}
        self.assertAlmostEqual(rows["CreateBindGroup"]["self_ms"], 6.0)
        self.assertAlmostEqual(rows["ThreadControllerImpl::RunTask"]["self_ms"], 4.0)
        self.assertAlmostEqual(rows["ThreadControllerImpl::RunTask"]["total_ms"], 10.0)
        self.assertAlmostEqual(rows["WriteBuffer"]["self_ms"], 2.0)
        self.assertEqual(thread["busy_per_second_ms"], {"330": 10, "331": 2})
        windowed = bgt.summarize(_gpu_trace(), origin_s=330.0, window=(330.5, 332.0), min_busy_ms=0.0)
        self.assertEqual([r["name"] for r in windowed["threads"][0]["top_self"]], ["WriteBuffer"])


if __name__ == "__main__":
    unittest.main()
