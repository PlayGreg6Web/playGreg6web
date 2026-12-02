#!/usr/bin/env python3
"""Offline unit tests for `tools/browser_thread_state_poll.py` (stall poller lines, #2419)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import browser_thread_state_poll as tsp  # noqa: E402
import run_browser_boot  # noqa: E402


def _console(elapsed: float, text: str) -> str:
    # What run_browser_boot records for a page console.log (path and user scrubbing included).
    return f"[{elapsed:7.2f}s] [console.log] {run_browser_boot.sanitize_text(text)}"


def _poll(stalled: bool, heartbeat_ms: int) -> str:
    return "[state-poll] " + json.dumps(
        {
            "stalled": stalled,
            "coordinator": {"heartbeatMs": heartbeat_ms, "activity": "runtime_diagnostics", "activityMs": heartbeat_ms},
            "ring": {"cap": 1024, "w": 5000, "r": 4100, "used": 900, "shutdown": False},
            "readback": {"issued": 2042, "done": 2014, "pending": 28},
            "threadCount": 2,
            "running": 0,
            "overflow": 0,
            "rows": [
                [0, 0, "main", "running", "0", "0", None, "0x12340", heartbeat_ms, heartbeat_ms],
                [1, 72, "Main", "wait:event", "0x40", "0x142215a60", 31000, 0, None, None],
            ],
            "t": 1,
        },
        separators=(",", ":"),
    )


class ThreadStatePollTests(unittest.TestCase):
    def test_extracts_snapshots_first_stall_and_stacks(self) -> None:
        stack = (
            "Error | at pg6_thread_state_capture_stack (http://127.0.0.1:8123/dist/runtime.js:1:2) | "
            "at playgta6_runtime_diagnostics_json (wasm://wasm/abc:wasm-function[12]:0x1f) | "
            "at readRuntimeDiagnostics (http://127.0.0.1:8123/loader.js:5570:3)"
        )
        lines = [
            "[  10.00s] [console.log] unrelated",
            _console(330.0, _poll(False, 400)),
            _console(345.5, _poll(True, 4100)),
            _console(347.5, _poll(True, 6100)),
            _console(
                347.6,
                "[state-poll-stack] "
                + json.dumps({"slot": 0, "guestTid": 0, "name": "", "main": True, "futex": "0x12340", "futexMs": 6100, "stack": stack}),
            ),
            _console(347.7, "[state-poll] {broken"),
        ]
        summary = tsp.extract_thread_state_poll(lines)
        assert summary is not None
        self.assertEqual(summary["polls_logged"], 3)
        self.assertEqual(summary["first_stall_s"], 345.5)
        self.assertEqual(summary["snapshots"][-1]["elapsed_s"], 347.5)
        self.assertEqual(summary["snapshots"][-1]["readback"]["pending"], 28)
        self.assertEqual(len(summary["stacks"]), 1)
        self.assertIn("playgta6_runtime_diagnostics_json", summary["stacks"][0]["stack"])
        digest = tsp.format_thread_state_poll_digest(summary)
        self.assertIn("first_stall_s=345.5", digest[0])
        self.assertIn("readback_pending=28", digest[0])
        self.assertIn("tid=72 Main wait:event", digest[1])

    def test_none_without_poller_lines(self) -> None:
        self.assertIsNone(tsp.extract_thread_state_poll(["[   1.00s] [console.log] hello"]))
        self.assertIsNone(tsp.extract_thread_state_poll(None))
        self.assertEqual(tsp.format_thread_state_poll_digest(None), [])


if __name__ == "__main__":
    unittest.main()
