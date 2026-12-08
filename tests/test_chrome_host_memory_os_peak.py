#!/usr/bin/env python3
"""Offline tests for the OS lifetime private-commit peak (`PeakPagefileUsage`) in `tools/chrome_host_memory.py`."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import chrome_host_memory as chm  # noqa: E402

MIB = 1024 * 1024
ROLES = {100: "browser", 101: "gpu_process", 102: "renderer", 103: "renderer"}


class TestOsPeakPrivate(unittest.TestCase):
    def test_aggregate_reports_largest_process_peak_per_role(self) -> None:
        pid_mem = {
            100: (150 * MIB, 200 * MIB, 180 * MIB),
            101: (400 * MIB, 450 * MIB, 900 * MIB),
            102: (600 * MIB, 700 * MIB, 2000 * MIB),
            103: (250 * MIB, 300 * MIB, 260 * MIB),
        }
        agg = chm.aggregate_process_memory(pid_mem, root_pid=100, role_map=ROLES)
        self.assertEqual(agg["by_role"]["renderer"]["private_mb"], 850.0)
        self.assertEqual(agg["by_role"]["renderer"]["os_peak_private_mb"], 2000.0)
        self.assertEqual(agg["by_role"]["gpu_process"]["os_peak_private_mb"], 900.0)

    def test_two_tuple_readers_keep_the_old_shape(self) -> None:
        agg = chm.aggregate_process_memory({102: (600 * MIB, 700 * MIB)}, root_pid=100, role_map=ROLES)
        self.assertNotIn("os_peak_private_mb", agg["by_role"]["renderer"])

    def test_peak_below_current_private_is_raised_to_current(self) -> None:
        agg = chm.aggregate_process_memory({102: (600 * MIB, 700 * MIB, 10 * MIB)}, root_pid=100, role_map=ROLES)
        self.assertEqual(agg["by_role"]["renderer"]["os_peak_private_mb"], 600.0)

    def test_sampler_keeps_peak_after_process_exits_and_digest_shows_it(self) -> None:
        samples = [
            {100: (100 * MIB, 100 * MIB, 100 * MIB), 102: (500 * MIB, 500 * MIB, 3000 * MIB)},
            {100: (100 * MIB, 100 * MIB, 100 * MIB)},  # renderer crashed: no counters any more
        ]
        state = {"i": 0}

        def pid_provider() -> list[int]:
            return sorted(samples[state["i"]])

        def reader(pid: int):
            return samples[state["i"]].get(pid)

        sampler = chm.ChromeHostMemorySampler(
            root_pid=100, role_map=ROLES, pid_provider=pid_provider, memory_reader=reader
        )
        sampler.sample()
        state["i"] = 1
        sampler.sample()
        summary = sampler.summary()
        self.assertEqual(summary["peak"]["by_role"]["renderer"]["os_peak_private_mb"], 3000.0)
        self.assertIn("os_peak_private=[", sampler.format_digest_line())
        self.assertIn("renderer=3000.0MB", sampler.format_digest_line())

    @unittest.skipUnless(sys.platform == "win32", "GetProcessMemoryInfo is Windows-only")
    def test_live_read_on_self_returns_peak_at_least_private(self) -> None:
        mem = chm.read_process_memory_bytes(os.getpid())
        self.assertIsNotNone(mem)
        private, _ws, peak = mem
        self.assertGreater(private, 0)
        self.assertGreaterEqual(peak, private)


if __name__ == "__main__":
    unittest.main()
