#!/usr/bin/env python3
"""Offline unit tests for `tools/browser_worker_busy.py` (worker busy / idle share from console lines)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import browser_worker_busy as bwb  # noqa: E402


def _line(at_s: float, tag: str, payload: dict) -> str:
    return f"[{at_s:7.2f}s] [console.warn] [{tag}] {json.dumps(payload)}"


def _rb(at_s: float, busy: int, backlog: int, maps: int, compiles: int, none: int, window: int = 10000) -> str:
    return _line(
        at_s,
        "rb_trace",
        {"t": at_s, "windowMs": window, "presents": 20, "drains": 50, "busyMs": busy,
         "gapMs": {"backlog": backlog, "maps": maps, "compiles": compiles, "none": none}},
    )


LINES = [
    "[   1.00s] [console.log] boot started",
    _rb(10.0, 1000, 0, 0, 0, 9000),  # loading: worker mostly idle
    _rb(20.0, 2000, 0, 0, 0, 8000),
    _rb(30.0, 8000, 500, 1000, 400, 100),  # window 20..30 s
    _rb(40.0, 6000, 1000, 2000, 500, 500),  # window 30..40 s
    _line(40.0, "gpu_call", {"windowMs": 1000, "callMs": 250.5, "frame": 5}),
    _line(41.0, "gpu_call", {"windowMs": 1000, "callMs": 449.5, "frame": 9}),
    _line(41.0, "gpu_call_slow", {"method": "device.createBindGroup", "ms": 300}),
]


class WorkerBusyTests(unittest.TestCase):
    def test_after_world_entry_uses_windows_that_began_after_the_milestone(self) -> None:
        out = bwb.extract_worker_busy(LINES, 20_000.0)  # IN_GAME at 20 s
        self.assertEqual(out["world_entry_s"], 20.0)
        rb = out["after_world_entry"]["rb_trace"]
        self.assertEqual(rb["windows"], 2)
        self.assertEqual(rb["wall_ms"], 20000)
        self.assertEqual(rb["busy_pct"], 70.0)
        self.assertEqual(rb["idle_pct"], 30.0)
        self.assertEqual(rb["idle_split_pct"], {"backlog": 7.5, "maps": 15.0, "compiles": 4.5, "none": 3.0})
        self.assertEqual((rb["presents"], rb["drains"]), (40, 100))

    def test_whole_run_and_gpu_call_share(self) -> None:
        out = bwb.extract_worker_busy(LINES, 20_000.0)
        self.assertEqual(out["whole_run"]["rb_trace"]["windows"], 4)
        self.assertEqual(out["whole_run"]["rb_trace"]["busy_pct"], 42.5)
        calls = out["after_world_entry"]["gpu_call"]
        self.assertEqual((calls["windows"], calls["wall_ms"], calls["webgpu_call_pct"]), (2, 2000, 35.0))

    def test_without_a_world_entry_only_the_whole_run_is_reported(self) -> None:
        out = bwb.extract_worker_busy(LINES, None)
        self.assertIsNone(out["world_entry_s"])
        self.assertNotIn("after_world_entry", out)
        self.assertEqual(out["whole_run"]["rb_trace"]["windows"], 4)

    def test_entry_after_the_last_window_leaves_no_after_section(self) -> None:
        out = bwb.extract_worker_busy(LINES, 600_000.0)
        self.assertNotIn("after_world_entry", out)
        self.assertIn("whole_run", out)

    def test_nothing_logged_means_nothing_reported(self) -> None:
        self.assertIsNone(bwb.extract_worker_busy(None))
        self.assertIsNone(bwb.extract_worker_busy(["[   1.00s] [console.log] hello", _line(2.0, "rb_trace", {"windowMs": 0})]))
        self.assertEqual(bwb.report_fields(["x"], {"IN_GAME": 5.0}), {})

    def test_malformed_lines_are_skipped(self) -> None:
        lines = ["[   3.00s] [rb_trace] {not json", '[rb_trace] {"windowMs": 10}', _rb(10.0, 5000, 0, 0, 0, 5000), 7]
        out = bwb.extract_worker_busy(lines, None)  # type: ignore[arg-type]
        self.assertEqual(out["whole_run"]["rb_trace"]["windows"], 1)
        self.assertEqual(out["whole_run"]["rb_trace"]["busy_pct"], 50.0)

    def test_report_fields_reads_the_in_game_milestone(self) -> None:
        fields = bwb.report_fields(LINES, {"MAIN_MENU": 5000.0, "IN_GAME": 20000.0})
        self.assertEqual(fields["worker_busy"]["world_entry_s"], 20.0)


if __name__ == "__main__":
    unittest.main()
