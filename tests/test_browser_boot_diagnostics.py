#!/usr/bin/env python3
"""Unit and integration tests for `tools/browser_boot_diagnostics.py` and its wiring in `run_browser_boot.py`."""

from __future__ import annotations

import json
import math
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import browser_boot_diagnostics as bbd  # noqa: E402
import compare_boot_reports  # noqa: E402
import run_browser_boot as rbb  # noqa: E402


def _make_full_runtime_diagnostics() -> dict:
    return {
        "dstorage": {
            "requests_completed": 142,
            "requests_failed": 2,
            "requests_cancelled": 1,
            "bytes_delivered": 8_388_608,
            "submits": 19,
            "bcpack_requests": 11,
            "bcpack_decoded": 10,
            "debug_state": "queues=2 pending=1 last_err=0",
        },
        "streaming_drain": {
            "available": True,
            "owner": "0x14764b240",
            "all_sum": 47,
            "all": [10, 20, 17, 0, 0],
            "threads_in_drain": [101, 105],
            "pending_categories": [
                {"index": 2, "counters": [0, 0, 0, 0, 0]},  # zero sum -> ignored
                {"index": 9, "counters": [3, 0, 0, 0, 0]},
                {"index": 4, "counters": [12, 8, 0, 0, 0]},
                {"index": 15, "counters": [1, 1, 0, 0, 0]},
                {"index": 7, "counters": [5, 5, 0, 0, 0]},
                {"index": 1, "counters": [4, 0, 0, 0, 0]},
                {"index": 11, "counters": [1, 0, 0, 0, 0]},
                {"index": 3, "counters": [4, 0, 0, 0, 0]},  # ties with index 1 (sum=4), sorts after 1
            ],
        },
        "guest_window": {
            "enabled": True,
            "active_write_pins": 2,
            "suspended_write_pins": 1,
            "pin_waiters": 3,
            "pin_wait_count": 14,
            "max_pin_wait_ms": 18.756,
        },
        "blocked_waits": [
            {
                "thread_id": 201,
                "blocked_ms": 1500.25,
                "objects": [{"handle": "0x201", "type": "event"}],
            },
            {
                "thread_id": 202,
                "blocked_ms": 9400.75,
                "objects": [{"handle": "0x202", "type": "semaphore"}],
            },
            {
                "thread_id": 203,
                "blocked_ms": 12850.0,
                "objects": [{"handle": "0x203", "type": "event"}],
            },
            {
                "thread_id": 204,
                "blocked_ms": 4200.5,
                "objects": [{"handle": "0x204", "type": "mutex"}],
            },
            {
                "thread_id": 205,
                "blocked_ms": 8100.0,
                "objects": [{"handle": "0x205", "type": "thread"}],
            },
            {
                "thread_id": 206,
                "blocked_ms": 6300.0,
                "objects": [{"handle": "0x206", "type": "event"}],
            },
            {
                "thread_id": 207,
                "blocked_ms": 1100.0,
                "objects": [{"handle": "0x207", "type": "event"}],
            },
        ],
        "blocked_sync": [
            {"tid": 301, "kind": "WaitOnAddress", "key": "0x40001000", "blocked_ms": 5100.0},
            {"tid": 302, "kind": "SRWLock", "key": 0x40002000, "blocked_ms": 1200.4},
            {"tid": 303, "kind": "CriticalSection", "key": "0x40003000", "blocked_ms": 8900.9},
            {"tid": 304, "kind": "ConditionVariable", "key": "0x40004000", "blocked_ms": 3400.0},
            {"tid": 305, "kind": "WaitOnAddress", "key": "0x40005000", "blocked_ms": 7200.0},
            {"tid": 306, "kind": "SRWLock", "key": "0x40006000", "blocked_ms": 2100.0},
        ],
        "live_threads": [
            # All 7 blocked_waits threads (including #6 tid=201 and #7 tid=207 outside top 5!)
            {"thread_id": 201, "rip": "0x140000201", "last_import": {"name": "WaitForSingleObject", "seq": 10}},
            {"thread_id": 202, "rip": "0x140000202", "last_import": {"name": "WaitForSingleObject", "seq": 11}},
            {"thread_id": 203, "rip": "0x140000203", "last_import": {"name": "WaitForMultipleObjects", "seq": 12}},
            {"thread_id": 204, "rip": "0x140000204", "last_import": {"name": "WaitForSingleObject", "seq": 13}},
            {"thread_id": 205, "rip": "0x140000205", "last_import": {"name": "WaitForSingleObject", "seq": 14}},
            {"thread_id": 206, "rip": "0x140000206", "last_import": {"name": "WaitForSingleObject", "seq": 15}},
            {"thread_id": 207, "rip": "0x140000207", "last_import": {"name": "WaitForSingleObject", "seq": 16}},
            # Two active/potentially-spinning workers NOT in blocked_waits:
            {
                "thread_id": 105,
                "rip": "0x141e100c0",
                "last_import": {"module": "KERNEL32.dll", "symbol": "SwitchToThread", "seq": 9876},
            },
            {
                "thread_id": 301,
                "rip": 0x140055000,
                "last_import": {"name": "API-MS-WIN-CORE-SYNCH!WaitOnAddress", "seq": 4321},
            },
            {
                "thread_id": 101,
                "rip": "0x140001000",
                "last_import": None,
            },
        ],
    }


class TestEmptyMissingAndMalformedTelemetry(unittest.TestCase):
    def test_missing_empty_and_non_mapping_inputs_return_none(self):
        for payload in (
            None,
            "",
            "not-a-dict",
            123,
            [],
            {},
            {"boot_state": None},
            {"boot_state": {}},
            {"boot_state": {"runtimeDiagnostics": None}},
            {"boot_state": {"runtimeDiagnostics": {}}},
            {"boot_state": {"runtimeDiagnostics": "corrupt"}},
            {"bootState": {"runtimeDiagnostics": []}},
            {"runtimeDiagnostics": None},
            {"runtimeDiagnostics": {}},
            {
                "boot_state": {
                    "runtimeDiagnostics": {
                        "dstorage": "bad",
                        "streaming_drain": 42,
                        "guest_window": [],
                        "blocked_waits": "nope",
                        "blocked_sync": 99,
                        "live_threads": False,
                    }
                }
            },
            {
                "boot_state": {
                    "runtimeDiagnostics": {
                        "dstorage": {"requests_completed": True, "bytes_delivered": -5},
                        "streaming_drain": {"available": "not-a-bool", "all_sum": -1},
                        "guest_window": {"enabled": 123, "max_pin_wait_ms": float("nan")},
                    }
                }
            },
        ):
            with self.subTest(payload=payload):
                self.assertIsNone(bbd.summarize_runtime_diagnostics(payload))

    def test_format_digest_on_empty_or_none_returns_empty_list(self):
        self.assertEqual(bbd.format_runtime_diagnostics_digest(None), [])
        self.assertEqual(bbd.format_runtime_diagnostics_digest({}), [])
        self.assertEqual(bbd.format_runtime_diagnostics_digest({"unknown": 1}), [])

    def test_malformed_nested_items_never_crash(self):
        telemetry = {
            "boot_state": {
                "runtimeDiagnostics": {
                    "dstorage": {
                        "requests_completed": 5,
                        "requests_failed": True,  # bool rejected -> 0
                        "bytes_delivered": float("inf"),  # non-finite rejected -> 0
                        "submits": -3,  # negative rejected -> 0
                        "bcpack_requests": 2.0,  # whole float accepted -> 2
                        "bcpack_decoded": 1.5,  # fractional rejected -> 0
                        "debug_state": b"raw bytes ignored",
                    },
                    "blocked_waits": [
                        "garbage",
                        {},
                        {"thread_id": "bad", "blocked_ms": float("nan")},
                        {"wait_ms": 2500, "kind": "event"},  # valid flat wait without tid
                    ],
                    "blocked_sync": [
                        None,
                        {},
                        {"tid": True, "blocked_ms": -10},
                        {"tid": 44, "kind": "SRWLock", "key": "0x5555", "blocked_ms": 123.45},
                    ],
                    "live_threads": [
                        "bad",
                        {},
                        {"thread_id": 77, "rip": "0x1400", "last_import": "KERNEL32.dll!Sleep"},
                    ],
                }
            }
        }
        summary = bbd.summarize_runtime_diagnostics(telemetry)
        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertEqual(
            summary["dstorage"],
            {
                "requests_completed": 5,
                "requests_failed": 0,
                "bytes_delivered": 0,
                "submits": 0,
                "bcpack_requests": 2,
                "bcpack_decoded": 0,
                "debug_state": "",
            },
        )
        self.assertEqual(summary["blocked_waits"]["total"], 1)
        self.assertEqual(
            summary["blocked_waits"]["longest"],
            [{"thread_id": None, "blocked_ms": 2500.0, "handle": None, "type": "event"}],
        )
        self.assertEqual(summary["blocked_sync"]["total"], 1)
        self.assertEqual(
            summary["blocked_sync"]["longest"],
            [{"tid": 44, "kind": "SRWLock", "key": "0x5555", "blocked_ms": 123.5}],
        )
        self.assertEqual(summary["live_threads"]["total"], 1)
        self.assertEqual(
            summary["live_threads"]["not_in_blocked_waits"],
            [{"thread_id": 77, "rip": "0x1400", "last_import": {"name": "KERNEL32.dll!Sleep", "seq": None}}],
        )


class TestFullRuntimeDiagnosticsSummarization(unittest.TestCase):
    def test_full_summary_from_boot_state_and_top_level_and_raw(self):
        raw_diag = _make_full_runtime_diagnostics()

        from_boot_state = bbd.summarize_runtime_diagnostics({"boot_state": {"runtimeDiagnostics": raw_diag}})
        from_camel_probe = bbd.summarize_runtime_diagnostics({"bootState": {"runtimeDiagnostics": raw_diag}})
        from_top_level = bbd.summarize_runtime_diagnostics({"runtimeDiagnostics": raw_diag})
        from_raw = bbd.summarize_runtime_diagnostics(raw_diag)

        self.assertEqual(from_boot_state, from_camel_probe)
        self.assertEqual(from_boot_state, from_top_level)
        self.assertEqual(from_boot_state, from_raw)
        assert from_boot_state is not None

        # 1. dstorage
        self.assertEqual(
            from_boot_state["dstorage"],
            {
                "requests_completed": 142,
                "requests_failed": 2,
                "bytes_delivered": 8_388_608,
                "submits": 19,
                "bcpack_requests": 11,
                "bcpack_decoded": 10,
                "debug_state": "queues=2 pending=1 last_err=0",
            },
        )

        # 2. streaming_drain (top 5 pending categories sorted by sum desc, index asc)
        sd = from_boot_state["streaming_drain"]
        self.assertTrue(sd["available"])
        self.assertEqual(sd["all_sum"], 47)
        self.assertEqual(sd["threads_in_drain_count"], 2)
        self.assertEqual(sd["pending_category_count"], 7)  # index 2 (zero sum) excluded
        self.assertEqual(
            [(c["index"], c["sum"]) for c in sd["pending_categories"]],
            [(4, 20), (7, 10), (1, 4), (3, 4), (9, 3)],
        )

        # 3. guest_window
        self.assertEqual(
            from_boot_state["guest_window"],
            {
                "enabled": True,
                "active_write_pins": 2,
                "suspended_write_pins": 1,
                "pin_waiters": 3,
                "pin_wait_count": 14,
                "max_pin_wait_ms": 18.76,
            },
        )

        # 4. blocked_waits (total 7, top 5 by blocked_ms desc)
        bw = from_boot_state["blocked_waits"]
        self.assertEqual(bw["total"], 7)
        self.assertEqual(len(bw["longest"]), 5)
        self.assertEqual(
            [w["thread_id"] for w in bw["longest"]],
            [203, 202, 205, 206, 204],
        )
        self.assertEqual(
            bw["longest"][0],
            {"thread_id": 203, "blocked_ms": 12850.0, "handle": "0x203", "type": "event"},
        )

        # 5. blocked_sync (total 6, top 5 by blocked_ms desc)
        bs = from_boot_state["blocked_sync"]
        self.assertEqual(bs["total"], 6)
        self.assertEqual(len(bs["longest"]), 5)
        self.assertEqual([w["tid"] for w in bs["longest"]], [303, 305, 301, 304, 306])
        self.assertEqual(
            bs["longest"][0],
            {"tid": 303, "kind": "CriticalSection", "key": "0x40003000", "blocked_ms": 8900.9},
        )

        # 6. live_threads: ALL 7 blocked_waits threads excluded (including #6 tid=201 & #7 tid=207!),
        #    leaving ONLY the 3 active/not-in-blocked-waits threads (101, 105, 301).
        lt = from_boot_state["live_threads"]
        self.assertEqual(lt["total"], 10)
        self.assertEqual(lt["not_in_blocked_waits_count"], 3)
        self.assertEqual(
            lt["not_in_blocked_waits"],
            [
                {"thread_id": 101, "rip": "0x140001000", "last_import": None},
                {
                    "thread_id": 105,
                    "rip": "0x141e100c0",
                    "last_import": {"name": "KERNEL32.dll!SwitchToThread", "seq": 9876},
                },
                {
                    "thread_id": 301,
                    "rip": "0x140055000",
                    "last_import": {"name": "API-MS-WIN-CORE-SYNCH!WaitOnAddress", "seq": 4321},
                },
            ],
        )

    def test_active_worker_missing_from_blocked_waits_detection_and_digest(self):
        diag = {
            "blocked_waits": [
                {"thread_id": 10, "blocked_ms": 5000.0, "objects": [{"handle": "0x10", "type": "event"}]},
            ],
            "live_threads": [
                {"thread_id": 10, "rip": "0x140000100", "last_import": {"name": "WaitForSingleObject", "seq": 100}},
                {"thread_id": 11, "rip": "0x141e10120", "last_import": {"name": "SwitchToThread", "seq": 99999}},
            ],
        }
        summary = bbd.summarize_runtime_diagnostics({"boot_state": {"runtimeDiagnostics": diag}})
        assert summary is not None
        self.assertEqual(summary["live_threads"]["total"], 2)
        self.assertEqual(summary["live_threads"]["not_in_blocked_waits_count"], 1)
        spinning = summary["live_threads"]["not_in_blocked_waits"][0]
        self.assertEqual(spinning["thread_id"], 11)
        self.assertEqual(spinning["rip"], "0x141e10120")
        self.assertEqual(spinning["last_import"], {"name": "SwitchToThread", "seq": 99999})

        lines = bbd.format_runtime_diagnostics_digest(summary)
        text = "\n".join(lines)
        self.assertIn("runtime_diagnostics:", text)
        self.assertIn("blocked_waits: total=1, longest=[tid=10 5000.0ms event@0x10]", text)
        self.assertIn(
            "live_threads: total=2, not_in_blocked_waits=1 [tid=11 rip=0x141e10120 last=SwitchToThread#99999]",
            text,
        )

    def test_guest_window_camel_case_and_microsecond_fallback(self):
        summary = bbd.summarize_runtime_diagnostics(
            {
                "runtimeDiagnostics": {
                    "guest_window": {
                        "enabled": True,
                        "activeWritePins": 1,
                        "suspendedWritePins": 0,
                        "pinWaiters": 2,
                        "pinWaitCount": 9,
                        "maxPinWaitUs": 4500,
                    }
                }
            }
        )
        assert summary is not None
        self.assertEqual(
            summary["guest_window"],
            {
                "enabled": True,
                "active_write_pins": 1,
                "suspended_write_pins": 0,
                "pin_waiters": 2,
                "pin_wait_count": 9,
                "max_pin_wait_ms": 4.5,
            },
        )


class TestBlockedWaitOriginAndWatchedSections(unittest.TestCase):
    """#2419: every blocked wait (not only the top 5) with its guest caller, plus watched sections."""

    def test_all_waits_callers_and_watched_sections(self):
        waits = [
            {
                "thread_id": 400 + i,
                "blocked_ms": 1000.0 * (i + 1),
                "caller": f"0x1400{i:05x}",
                "caller_fn": f"sub_1400{i:05X}+0x10",
                "since_ms": 100 + i,
                "objects": [{"handle": f"0x{i + 1:x}", "type": "event", "name": "evt"}],
            }
            for i in range(7)
        ]
        diag = {
            "blocked_waits": waits,
            "blocked_sync": [{"tid": 9, "kind": "cv_cs", "key": "0x10", "blocked_ms": 5.0, "caller": "0x0"}],
            "watched_sections": {
                "open_va": "0x140b5b6b0",
                "close_va": "0x140b5b6f0",
                "opens": 12,
                "closes": 10,
                "unmatched_closes": 0,
                "open_now": 2,
                "report_min_ms": 30000,
                "oldest_open_ms": 291000,
                "open": [
                    {"thread": 72, "caller": "0x140cc4510", "caller_fn": "sub_140CC44B0+0x60",
                     "opened_ms": 109000, "open_ms": 291000, "depth": 1},
                ],
            },
        }
        summary = bbd.summarize_runtime_diagnostics({"runtimeDiagnostics": diag})
        bw = summary["blocked_waits"]
        self.assertEqual(len(bw["longest"]), 5)
        self.assertEqual(len(bw["all"]), 7)
        self.assertEqual(
            bw["all"][-1],
            {"thread_id": 400, "blocked_ms": 1000.0, "handle": "0x1", "type": "event", "caller": "0x140000000",
             "caller_fn": "sub_140000000+0x10", "since_ms": 100, "name": "evt"},
        )
        self.assertNotIn("all", summary["blocked_sync"])
        self.assertNotIn("caller", summary["blocked_sync"]["longest"][0])  # 0x0: no guest caller
        ws = summary["watched_sections"]
        self.assertEqual((ws["opens"], ws["closes"], ws["open_now"]), (12, 10, 2))
        self.assertEqual(ws["open"][0]["caller_fn"], "sub_140CC44B0+0x60")
        digest = "\n".join(bbd.format_runtime_diagnostics_digest(summary))
        self.assertIn("tid=406 7000.0ms event@0x7 from sub_140000006+0x10", digest)
        self.assertIn("long_open=[tid=72 291000ms from sub_140CC44B0+0x60]", digest)


class TestGpuReadbackSection(unittest.TestCase):
    """#2419: the runtime's read-back gate counters reach the summary and the digest."""

    def test_gpu_readback_summary_and_digest(self):
        diag = {
            "gpu_readback": {
                "issued": 900, "completed": 897, "pending": 3, "pending_high_water": 12,
                "signals_pending": 0, "timeouts": 4, "readback_timeouts_released": 1, "abandoned": 2,
                "abandoned_outstanding": 2, "release_after_ms": 2000, "ring_capacity": 256,
                "ring_issue_slot": 132, "ring_done_slot": 129, "holding": True, "junk": "x",
            },
        }
        summary = bbd.summarize_runtime_diagnostics({"runtimeDiagnostics": diag})
        rb = summary["gpu_readback"]
        self.assertEqual(rb["readback_timeouts_released"], 1)
        self.assertTrue(rb["holding"])
        self.assertNotIn("junk", rb)
        digest = "\n".join(bbd.format_runtime_diagnostics_digest(summary))
        self.assertIn("gpu_readback: issued=900, completed=897, pending=3 (peak 12)", digest)
        self.assertIn("readback_timeouts_released=1, abandoned=2 (outstanding 2), ring=129..132/256", digest)


class TestLinearMemorySection(unittest.TestCase):
    """#2419: the runtime's linear-memory map reaches the summary and the digest, numbers only."""

    def test_linear_memory_summary_and_digest(self):
        mib = 1024 * 1024
        diag = {
            "linear_memory": {
                "heap_size": 15340142592,
                "runtime": {"region": 4096 * mib, "break": 900 * mib, "malloc_used": 700 * mib, "note": "C:\\Users\\x"},
                "pool": {"span": 10533 * mib, "committed": 6000 * mib, "touched": 9000 * mib,
                         "decommitted_resident": 3000 * mib, "never_touched": 1533 * mib,
                         "highest_committed_end": "0x392400000"},
                "owners": {"guest_heap": {"committed": 1024 * mib, "live": 800 * mib},
                           "compact_slabs": {"bytes": 64 * mib, "count": 3, "max_end": "0x300000000"}},
                "bands": [["0x100000000", 256 * mib, 256 * mib]],
                "top_committed": [{"base": "0x140000000", "size": 512 * mib, "committed": 300 * mib}],
                "junk": {"nested": 1.5},
                "heap_growth": [{"bytes": 512 * mib, "calls": 3, "frames": "a::load < b::boot < " + "c" * 100}],
            },
        }
        summary = bbd.summarize_runtime_diagnostics({"runtimeDiagnostics": diag})
        lm = summary["linear_memory"]
        self.assertEqual(lm["heap_size"], 15340142592)
        self.assertEqual(lm["bands"][0][0], "0x100000000")
        self.assertEqual(lm["top_committed"][0]["committed"], 300 * mib)
        self.assertNotIn("Users", str(lm["runtime"].get("note")))
        digest = "\n".join(bbd.format_runtime_diagnostics_digest(summary))
        self.assertIn("linear_memory: heap=14629.5MB; runtime region=4096.0MB break=900.0MB", digest)
        self.assertIn("decommitted_resident=3000.0MB never_touched=1533.0MB top=0x392400000", digest)
        self.assertIn("compact_slabs=64.0MB x3 max_end=0x300000000", digest)
        self.assertEqual(lm["heap_growth"][0]["frames"], "a::load < b::boot < " + "c" * 100)
        self.assertIn("linear_memory heap_growth: 512.0MB in 3 grows: a::load < b::boot", digest)


class TestIoTimelineSection(unittest.TestCase):
    """#2419: the runtime's per-second I/O and wait rows reach the summary, the window totals and the digest."""

    COLUMNS = [
        "t_ms", "dt_ms", "rd_n", "rd_bytes", "rd_lat_ms", "rd_max_inflight", "rd_err", "ds_sub", "ds_done",
        "ds_fail", "ds_bytes", "sl_n", "sl_req_ms", "sl_act_ms", "tw_n", "tw_req_ms", "tw_act_ms", "tw_timeout",
    ]

    def _diag(self, rows, milestones=None, **extra):
        raw = {"interval_ms": 1000, "columns": self.COLUMNS, "rows": rows, "dropped": 0}
        if milestones is not None:
            raw["milestones"] = milestones
        raw.update(extra)
        return {"io_timeline": raw}

    def test_rows_totals_and_digest(self):
        rows = [
            [1000, 1000, 10, 1048576, 40, 3, 0, 5, 4, 1, 2097152, 7, 7, 16, 2, 20, 25, 1],
            [2000, 1000, 20, 2097152, 60, 5, 1, 0, 1, 0, 0, 100, 100, 120, 0, 0, 0, 0],
        ]
        summary = bbd.summarize_runtime_diagnostics({"runtimeDiagnostics": self._diag(rows)})
        it = summary["io_timeline"]
        self.assertEqual(len(it["rows"]), 2)
        self.assertEqual(it["columns"], self.COLUMNS)
        self.assertEqual(it["totals"]["rd_n"], 30)
        self.assertEqual(it["totals"]["rd_max_inflight"], 5)
        self.assertEqual(it["totals"]["sl_act_ms"], 136)
        self.assertEqual(it["totals"]["ds_fail"], 1)
        self.assertNotIn("windows", it)  # no milestones: no window
        digest = "\n".join(bbd.format_runtime_diagnostics_digest(summary))
        self.assertIn("io_timeline: 2 rows, total reads=30 3.0MB lat=100ms max_inflight=5 err=1;", digest)
        self.assertIn("dstorage sub/done/fail=5/5/1 2.0MB; sleep n=107 req=107ms act=136ms;", digest)
        self.assertIn("timed_wait n=2 req=20ms act=25ms timeouts=1", digest)

    def test_window_between_two_milestones_counts_edge_rows_pro_rata(self):
        rows = [
            [1000, 1000, 100, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [2000, 1000, 100, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [3000, 1000, 100, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [4000, 1000, 100, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ]
        marks = [{"name": "FIRST_PRESENT", "t_ms": 1500}, {"name": "BINK_OPEN", "t_ms": 3250}]
        summary = bbd.summarize_runtime_diagnostics({"runtimeDiagnostics": self._diag(rows, marks)})
        (window,) = summary["io_timeline"]["windows"]
        self.assertEqual((window["from"], window["to"]), ("FIRST_PRESENT", "BINK_OPEN"))
        self.assertTrue(window["end_reached"])
        self.assertEqual(window["covered_ms"], 1750)
        self.assertEqual(window["rd_n"], 175)  # half of row 2, all of row 3, a quarter of row 4
        self.assertEqual(window["rd_max_inflight"], 9)  # peak of the rows that overlap the window
        digest = "\n".join(bbd.format_runtime_diagnostics_digest(summary))
        self.assertIn("io_timeline FIRST_PRESENT->BINK_OPEN (1500-3250ms, 1750ms covered): reads=175", digest)

    def test_window_without_end_milestone_runs_to_the_last_row(self):
        rows = [[1000, 1000, 10, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [2000, 1000, 10, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]
        summary = bbd.summarize_runtime_diagnostics(
            {"runtimeDiagnostics": self._diag(rows, [{"name": "FIRST_PRESENT", "t_ms": 1000}])}
        )
        (window,) = summary["io_timeline"]["windows"]
        self.assertFalse(window["end_reached"])
        self.assertNotIn("end_ms", window)
        self.assertEqual(window["rd_n"], 10)
        digest = "\n".join(bbd.format_runtime_diagnostics_digest(summary))
        self.assertIn("1000ms-end, end milestone not reached", digest)

    def test_malformed_input_is_dropped_or_bounded(self):
        self.assertIsNone(bbd.summarize_runtime_diagnostics({"runtimeDiagnostics": {"io_timeline": None}}))
        self.assertIsNone(bbd.summarize_runtime_diagnostics({"runtimeDiagnostics": self._diag([])}))
        bad = self._diag(
            [[1000, 1000, "x", -4, 1.5] + [0] * 13, "junk", [2000, 1000] + [1] * 16] + [[3000]] * 700,
            [{"name": "C:\\Users\\bob\\x", "t_ms": 5}, {"name": 7, "t_ms": 5}, {"name": "OK", "t_ms": -1}],
            columns=["t_ms", "dt_ms", "rd_n", "rd_bytes", "evil"] + self.COLUMNS[5:],
        )
        it = bbd.summarize_runtime_diagnostics({"runtimeDiagnostics": bad})["io_timeline"]
        self.assertLessEqual(len(it["rows"]), bbd.MAX_IO_TIMELINE_ROWS)
        self.assertNotIn("evil", it["columns"])
        self.assertEqual(it["rows"][0][:4], [1000, 1000, 0, 0])  # bad cells read as 0, never raise
        self.assertNotIn("bob", json.dumps(it))
        self.assertEqual([m["name"] for m in it.get("milestones", [])], ["<path>"])


class TestStrictSanitization(unittest.TestCase):
    def test_host_paths_unc_posix_and_username_redacted_in_summary_and_digest(self):
        fake_user = "secretdeveloper42"
        diag = {
            "dstorage": {
                "requests_completed": 3,
                "requests_failed": 1,
                "bytes_delivered": 4096,
                "submits": 1,
                "bcpack_requests": 0,
                "bcpack_decoded": 0,
                "debug_state": (
                    f"open C:\\Users\\{fake_user}\\Games\\title\\archive.rpf "
                    f"unc \\\\fileserver\\share\\{fake_user}\\dump.bin "
                    f"posix /Users/{fake_user}/work/file.bin "
                    f"linux /home/{fake_user}/data/x "
                    f"owner={fake_user}\nline2\tmore"
                ),
            },
            "blocked_waits": [
                {
                    "thread_id": 50,
                    "blocked_ms": 3333.3,
                    "objects": [
                        {
                            "handle": f"C:\\Users\\{fake_user}\\handle",
                            "type": f"event_/home/{fake_user}/x",
                        }
                    ],
                }
            ],
            "blocked_sync": [
                {
                    "tid": 51,
                    "kind": f"SRWLock_{fake_user}",
                    "key": f"/tmp/{fake_user}/lock.dat",
                    "blocked_ms": 1111.1,
                }
            ],
            "live_threads": [
                {
                    "thread_id": 51,
                    "rip": "0x140099999",
                    "last_import": {
                        "name": f"D:\\Secret\\{fake_user}\\mod.dll!Func_{fake_user}",
                        "seq": 7,
                    },
                }
            ],
        }
        with mock.patch.dict(os.environ, {"USERNAME": fake_user, "USER": fake_user}, clear=False):
            summary = bbd.summarize_runtime_diagnostics({"boot_state": {"runtimeDiagnostics": diag}})
            assert summary is not None
            lines = bbd.format_runtime_diagnostics_digest(summary)

        serialized = json.dumps(summary)
        digest_text = "\n".join(lines)
        for blob in (serialized, digest_text):
            self.assertNotIn(fake_user, blob)
            self.assertNotIn("C:\\", blob)
            self.assertNotIn("C:/", blob)
            self.assertNotIn("D:/", blob)
            self.assertNotIn("fileserver", blob)
            self.assertNotIn("/Users/", blob)
            self.assertNotIn("/home/", blob)
            self.assertNotIn("/tmp/", blob)
            self.assertIn("<path>", blob)
        self.assertNotIn("\n", summary["dstorage"]["debug_state"])
        self.assertIn("owner=<user>", summary["dstorage"]["debug_state"])


class TestRunBrowserBootIntegration(unittest.TestCase):
    def _make_session(self, probe: dict) -> rbb.BrowserSessionResult:
        return rbb.BrowserSessionResult(
            ok=True,
            status="ok",
            exit_code=0,
            message="boot running",
            elapsed_ms=1234.5,
            final_probe=probe,
        )

    def test_absent_runtime_diagnostics_preserves_backwards_compat(self):
        probe = {
            "bootState": {"bootMode": "real-wasm64", "milestone": "BOOTING", "gpu": {}},
            "tracerSummary": {"stage": "BOOTING", "milestones": []},
            "hud": {"stage": "BOOTING", "status": "ok", "logLines": []},
        }
        session = self._make_session(probe)
        report = rbb.build_boot_report(session, smoke=False, preset="smoke")
        self.assertNotIn("runtime_diagnostics", report)
        dig = rbb.digest(report, 0)
        self.assertNotIn("runtime_diagnostics:", dig)

    def test_present_runtime_diagnostics_wired_into_report_digest_and_telemetry(self):
        raw_diag = _make_full_runtime_diagnostics()
        raw_diag["dstorage"]["debug_state"] = r"failed C:\Users\alice\game\data.rpf"
        probe = {
            "bootState": {
                "bootMode": "real-wasm64",
                "milestone": "FIRST_PRESENT",
                "gpu": {"presentCount": 3, "realPackDrawCount": 5},
                "runtimeDiagnostics": raw_diag,
            },
            "tracerSummary": {"stage": "FIRST_PRESENT", "milestones": []},
            "hud": {"stage": "FIRST_PRESENT", "status": "running", "logLines": []},
        }
        session = self._make_session(probe)
        report = rbb.build_boot_report(session, smoke=False, preset="start-screen")
        telemetry = rbb.build_telemetry_payload(session, smoke=False, preset="start-screen", headless=True)

        # boot-report.json carries compact sanitized runtime_diagnostics
        self.assertIn("runtime_diagnostics", report)
        rt = report["runtime_diagnostics"]
        self.assertEqual(rt["dstorage"]["requests_completed"], 142)
        self.assertNotIn("C:", rt["dstorage"]["debug_state"])
        self.assertIn("<path>", rt["dstorage"]["debug_state"])
        self.assertEqual(rt["streaming_drain"]["all_sum"], 47)
        self.assertEqual(rt["guest_window"]["active_write_pins"], 2)
        self.assertEqual(rt["blocked_waits"]["total"], 7)
        self.assertEqual(len(rt["blocked_waits"]["longest"]), 5)
        self.assertEqual(rt["blocked_sync"]["total"], 6)
        self.assertEqual(len(rt["blocked_sync"]["longest"]), 5)
        self.assertEqual(rt["live_threads"]["total"], 10)
        self.assertEqual(rt["live_threads"]["not_in_blocked_waits_count"], 3)

        # Summarizing directly from telemetry.json matches boot-report.json's runtime_diagnostics
        self.assertEqual(bbd.summarize_runtime_diagnostics(telemetry), rt)

        # digest.txt includes all concise runtime_diagnostics sections
        dig = rbb.digest(report, 0)
        self.assertIn("runtime_diagnostics:", dig)
        self.assertIn("dstorage: completed=142, failed=2, bytes=8388608, submits=19, bcpack=10/11", dig)
        self.assertIn("streaming_drain: available=true, all_sum=47, threads_in_drain=2", dig)
        self.assertIn("guest_window: enabled=true, active_pins=2, suspended_pins=1, pin_waiters=3", dig)
        self.assertIn("blocked_waits: total=7, longest=[tid=203 12850.0ms event@0x203", dig)
        self.assertIn("blocked_sync: total=6, longest=[tid=303 8900.9ms CriticalSection@0x40003000", dig)
        self.assertIn("live_threads: total=10, not_in_blocked_waits=3", dig)
        self.assertIn("tid=105 rip=0x141e100c0 last=KERNEL32.dll!SwitchToThread#9876", dig)
        self.assertNotIn("C:\\", dig)
        self.assertNotIn("C:/", dig)

        # compare_boot_reports compatibility: identical reports pass with zero failures
        cmp_res = compare_boot_reports.compare(
            report,
            report,
            compare_boot_reports.Tolerances(),
            [],
        )
        self.assertEqual(cmp_res.failures(), [])


class TestNativeParityGpuDiagnostics(unittest.TestCase):
    def _make_gpu_diagnostics(self) -> dict:
        return {
            "texture_budget": {
                "budget_mb": 2048,
                "used_mb": 1152,
                "peak_used_mb": 1480,
                "pending_mb": 64,
                "pending_textures": 5,
                "lru_evictions": 17,
                "lru_bytes_reclaimed_mb": 312,
                "evictable_mb": 720,
                "pinned_mb": 320,
                "non_evictable_unpinned_mb": 112,
                "non_evictable_unpinned_count": 14,
            },
            "binding_fallbacks": {
                "tracked": 6,
                "max_hashes": 256,
                "evicted": 2,
                "other": {"draws": 10, "dispatches": 5, "reasons": {"unresolved": 15}},
                "entries": [
                    {
                        "hash": "0x0000000000001111",
                        "draws": 120,
                        "dispatches": 0,
                        "reasons": {"unresolved": 120},
                    },
                    {
                        "hash": "0x0000000000002222",
                        "draws": 0,
                        "dispatches": 45,
                        "reasons": {"dummy_texture": 45},
                        "undercount_max": 3,
                    },
                    {
                        "hash": "0x0000000000003333",
                        "draws": 300,
                        "dispatches": 20,
                        "reasons": {"unresolved": 320},
                    },
                ],
                "unresolved_reasons": {
                    "no_descriptor_table": 210,
                    "null_handle": 95,
                    "out_of_range": 35,
                    "zero_ignored": 0,
                },
            },
            "gpu_drop_table": {
                "tracked": 7,
                "evicted": 1,
                "other": {"draws": 4, "dispatches": 2, "reasons": {"pipeline_pending": 6}},
                "entries": [
                    {
                        "hash": "0x000000000000aaaa",
                        "draws": 50,
                        "dispatches": 0,
                        "reasons": {"no_shader_module": 50},
                    },
                    {
                        "hash": "0x000000000000bbbb",
                        "draws": 180,
                        "dispatches": 20,
                        "reasons": {"rect_list": 150, "dropped_by_bridge": 50},
                    },
                    {
                        "hash": "0x000000000000cccc",
                        "draws": 10,
                        "dispatches": 0,
                        "reasons": {"quarantined": 10},
                    },
                    {
                        "hash": "0x000000000000dddd",
                        "draws": 20,
                        "dispatches": 0,
                        "reasons": {"pipeline_failed": 20},
                    },
                    {
                        "hash": "0x000000000000eeee",
                        "draws": 30,
                        "dispatches": 0,
                        "reasons": {"mesh_refused": 30},
                    },
                    {
                        "hash": "0x000000000000ffff",
                        "draws": 40,
                        "dispatches": 0,
                        "reasons": {"indirect_skipped": 40},
                    },
                ],
            },
            "ro_pack": {
                "slices_allocated": 88,
                "buffers_created": 3,
                "buffers_retired": 1,
                "pool_wraps": 2,
                "frame_resets": 45,
                "live_slabs": 2,
                "live_bytes": 4 * 1024 * 1024,
                "draws": 60,
                "dispatches": 28,
                "copy_dispatches": 240,
            },
            "st_spill": {
                "slices_allocated": 12,
                "buffers_created": 1,
                "buffers_retired": 0,
                "pool_wraps": 0,
                "frame_resets": 10,
                "live_slabs": 1,
                "live_bytes": 8 * 1024 * 1024,
                "dispatches": 12,
                "scatter_dispatches": 24,
                "inline_clears": 9,
            },
            "rect_list": {
                "expanded": 42,
                "skipped": 3,
                "indirect_skipped": 1,
                "pipelines": 5,
                "vertices_expanded": 252,
                "unsupported_reasons": {"indexed": 2, "per_vertex_layout": 1},
            },
            "layout_over_limit": [
                {
                    "vs": "0x0000000000001001",
                    "fs": "0x0000000000001002",
                    "stage": "fragment",
                    "type": "uniform_buffers",
                    "needed": 17,
                    "limit": 12,
                    "over": 5,
                    "source": "layout",
                    "pipelines": 3,
                },
                {
                    "cs": "0x0000000000002001",
                    "stage": "compute",
                    "type": "storage_textures",
                    "needed": 11,
                    "limit": 8,
                    "over": 3,
                    "source": "wgsl",
                    "pipelines": 2,
                },
            ],
            "shader_module_lru": {
                "maxLive": 512,
                "liveCount": 310,
                "peakLiveCount": 490,
                "pinnedCount": 12,
                "evictions": 44,
                "rematerializations": 6,
                "evictedPendingCount": 4,
            },
        }

    def test_summarizes_and_formats_all_native_parity_gpu_sections(self) -> None:
        raw_gpu = self._make_gpu_diagnostics()
        summary = bbd.summarize_runtime_diagnostics({"boot_state": {"runtimeDiagnostics": raw_gpu}})
        self.assertIsNotNone(summary)
        assert summary is not None

        tb = summary["texture_budget"]
        self.assertEqual(tb["budget_mb"], 2048.0)
        self.assertEqual(tb["used_mb"], 1152.0)
        self.assertEqual(tb["peak_used_mb"], 1480.0)
        self.assertEqual(tb["pending_mb"], 64.0)
        self.assertEqual(tb["lru_evictions"], 17)
        self.assertEqual(tb["lru_bytes_reclaimed_mb"], 312.0)
        self.assertEqual(tb["evictable_mb"], 720.0)
        self.assertEqual(tb["pinned_mb"], 320.0)
        self.assertEqual(tb["non_evictable_unpinned_mb"], 112.0)
        self.assertEqual(tb["non_evictable_unpinned_count"], 14)

        bf = summary["binding_fallbacks"]
        self.assertEqual(bf["tracked"], 6)
        self.assertEqual(bf["evicted"], 2)
        self.assertEqual(bf["total_draws"], 430)
        self.assertEqual(bf["total_dispatches"], 70)
        self.assertEqual(
            bf["unresolved_reasons"],
            {"no_descriptor_table": 210, "null_handle": 95, "out_of_range": 35},
        )
        self.assertEqual(bf["top_entries"][0]["hash"], "0x0000000000003333")
        self.assertEqual(bf["top_entries"][0]["total"], 320)

        dt = summary["gpu_drop_table"]
        self.assertEqual(dt["tracked"], 7)
        self.assertEqual(dt["evicted"], 1)
        self.assertEqual(dt["total_draws"], 334)
        self.assertEqual(dt["total_dispatches"], 22)
        self.assertEqual(len(dt["top_entries"]), bbd.MAX_GPU_TABLE_ENTRIES)
        self.assertEqual(dt["top_entries"][0]["hash"], "0x000000000000bbbb")
        self.assertEqual(dt["reasons"]["rect_list"], 150)

        self.assertEqual(summary["ro_pack"]["live_mb"], 4.0)
        self.assertEqual(summary["ro_pack"]["slices_allocated"], 88)
        self.assertEqual(summary["st_spill"]["live_mb"], 8.0)
        self.assertEqual(summary["st_spill"]["scatter_dispatches"], 24)
        self.assertEqual(summary["rect_list"]["expanded"], 42)
        self.assertEqual(summary["rect_list"]["skipped"], 3)
        self.assertEqual(summary["rect_list"]["unsupported_reasons"], {"indexed": 2, "per_vertex_layout": 1})

        lol = summary["layout_over_limit"]
        self.assertEqual(lol["total_rows"], 2)
        self.assertEqual(lol["total_pipelines"], 5)
        self.assertEqual(lol["top_rows"][0]["stage"], "fragment")
        self.assertEqual(lol["top_rows"][0]["over"], 5)
        self.assertEqual(lol["top_rows"][1]["cs"], "0x0000000000002001")

        lru = summary["shader_module_lru"]
        self.assertEqual(lru["max_live"], 512)
        self.assertEqual(lru["live_count"], 310)
        self.assertEqual(lru["peak_live_count"], 490)
        self.assertEqual(lru["pinned_count"], 12)
        self.assertEqual(lru["evictions"], 44)
        self.assertEqual(lru["rematerializations"], 6)
        self.assertEqual(lru["evicted_pending_count"], 4)

        digest = "\n".join(bbd.format_runtime_diagnostics_digest(summary))
        self.assertIn("texture_budget: used=1152.0/2048.0MB (peak 1480.0MB, pending=64.0MB)", digest)
        self.assertIn("lru_evictions=17 (reclaimed=312.0MB)", digest)
        self.assertIn("non_evictable_unpinned=112.0MB", digest)
        self.assertIn("binding_fallbacks: tracked=6, evicted=2", digest)
        self.assertIn("unresolved_reasons={no_descriptor_table=210, null_handle=95, out_of_range=35}", digest)
        self.assertIn("gpu_drop_table: tracked=7, evicted=1, dropped=356", digest)
        self.assertIn("0x000000000000bbbb=200", digest)
        self.assertIn("ro_pack: slices=88, live_slabs=2, live_mb=4.00", digest)
        self.assertIn("st_spill: slices=12, live_slabs=1, live_mb=8.00", digest)
        self.assertIn("rect_list: expanded=42, skipped=3, indirect_skipped=1, pipelines=5", digest)
        self.assertIn("layout_over_limit: rows=2, pipelines=5", digest)
        self.assertIn("fragment uniform_buffers 17/12 (+5, layout, vs=0x0000000000001001/fs=0x0000000000001002)", digest)
        self.assertIn("shader_module_lru: live=310/512 (peak 490, pinned=12), evictions=44, rematerializations=6", digest)

    def test_indirect_skips_section_summarized_and_digested(self) -> None:
        raw = {
            "indirect_skips": {
                "skipped": 12,
                "executed": {"draw": 3, "draw_indexed": 0, "dispatch": 40, "dispatch_mesh": 0},
                "commands": 43,
                "truncated_executions": 1,
                "truncated_commands": 7,
                "skipped_by_kind": {"none": 2, "dispatch": 10},
                "reasons": {"bridge_null_storage": 10, "null_signature": 2},
                "samples": [
                    {"reason": "bridge_null_storage", "kind": "dispatch", "sig_type": 2, "sig_args": 1,
                     "stride": 12, "constants": 0, "args_buffer": 77, "args_offset": 64, "count_buffer": 78,
                     "count_offset": 0, "max_count": 1, "pipeline": "0x00000000000000aa"},
                ],
            }
        }
        summary = bbd.summarize_runtime_diagnostics({"runtimeDiagnostics": raw})
        isk = summary["indirect_skips"]
        self.assertEqual(isk["skipped"], 12)
        self.assertEqual(isk["reasons"], {"bridge_null_storage": 10, "null_signature": 2})
        self.assertEqual(isk["executed"], {"dispatch": 40, "draw": 3})
        self.assertEqual(isk["samples"][0]["args_buffer"], 77)
        digest = "\n".join(bbd.format_runtime_diagnostics_digest(summary))
        self.assertIn("indirect_skips: skipped=12, commands=43, truncated=1/7", digest)
        self.assertIn("reasons={bridge_null_storage=10, null_signature=2}", digest)
        self.assertIn("indirect_skip_sample: reason=bridge_null_storage, kind=dispatch, sig_type=2", digest)

    def test_extracts_gpu_sections_from_native_report_and_worker_gpu_siblings(self) -> None:
        # Native boot-report.json shape + browser bootState.gpu.shaderModuleLru
        payload = {
            "bootState": {
                "runtimeDiagnostics": {"dstorage": {"requests_completed": 10}},
                "gpu": {
                    "shaderModuleLru": {"maxLive": 256, "liveCount": 80, "peakLiveCount": 100, "evictions": 3}
                },
            },
            "texture_budget": {"budget_bytes": 1024 * 1024 * 1024, "used_bytes": 256 * 1024 * 1024},
            "native_executor": {
                "layout_over_limit": [
                    {"cs": "0x99", "stage": "compute", "type": "storage_buffers", "needed": 10, "limit": 8, "pipelines": 1}
                ]
            },
            "rect_list": 7,
        }
        summary = bbd.summarize_runtime_diagnostics(payload)
        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertEqual(summary["dstorage"]["requests_completed"], 10)
        self.assertEqual(summary["texture_budget"]["budget_mb"], 1024.0)
        self.assertEqual(summary["texture_budget"]["used_mb"], 256.0)
        self.assertEqual(summary["shader_module_lru"]["live_count"], 80)
        self.assertEqual(summary["layout_over_limit"]["top_rows"][0]["over"], 2)
        self.assertEqual(summary["rect_list"]["expanded"], 7)

    def test_sanitizes_host_paths_and_usernames_in_gpu_fields(self) -> None:
        fake_user = "gpuuser99"
        payload = {
            "runtimeDiagnostics": {
                "binding_fallbacks": {
                    "tracked": 1,
                    "unresolved_reasons": {f"C:\\Users\\{fake_user}\\shader.wgsl": 4},
                    "entries": [
                        {
                            "hash": f"/home/{fake_user}/bad_hash",
                            "draws": 4,
                            "dispatches": 0,
                            "reasons": {f"err_{fake_user}": 4},
                        }
                    ],
                },
                "layout_over_limit": [
                    {
                        "cs": f"\\\\server\\share\\{fake_user}\\cs",
                        "stage": "compute",
                        "type": f"storage_{fake_user}",
                        "needed": 12,
                        "limit": 8,
                        "source": "layout",
                        "pipelines": 1,
                    }
                ],
            }
        }
        with mock.patch.dict(os.environ, {"USERNAME": fake_user, "USER": fake_user}, clear=False):
            summary = bbd.summarize_runtime_diagnostics(payload)
            assert summary is not None
            digest = "\n".join(bbd.format_runtime_diagnostics_digest(summary))
        for blob in (json.dumps(summary), digest):
            self.assertNotIn(fake_user, blob)
            self.assertNotIn("C:\\", blob)
            self.assertNotIn("/home/", blob)
            self.assertNotIn("server", blob)


class TestBrowserShaderModuleLruPriority(unittest.TestCase):
    def test_prefers_live_browser_shader_module_lru_when_cpp_reports_zero_capacity(self) -> None:
        # Live Chrome Iter 5D / Iter 6E shape: C++ runtimeDiagnostics reports 0/0 stub,
        # while Browser wgpu_diagnostics_summary exposes live shaderModuleLru metrics.
        payload = {
            "bootState": {
                "runtimeDiagnostics": {
                    "dstorage": {"requests_completed": 12},
                    "shader_module_lru": {
                        "live_count": 0,
                        "max_live": 0,
                        "peak_live_count": 0,
                        "pinned_count": 0,
                        "evictions": 0,
                        "rematerializations": 0,
                    },
                },
                "gpu": {
                    "pipelineDiagnostics": {
                        "shaderModuleLru": {
                            "live": 28,
                            "capacity": 32,
                            "peak": 32,
                            "pinned": 2,
                            "evictions": 41,
                            "rematerializations": 6,
                            "wgslBytes": 4 * 1024 * 1024,
                            "maxWgslBytes": 8 * 1024 * 1024,
                        }
                    }
                },
            }
        }
        summary = bbd.summarize_runtime_diagnostics(payload)
        self.assertIsNotNone(summary)
        assert summary is not None
        lru = summary["shader_module_lru"]
        self.assertEqual(lru["live_count"], 28)
        self.assertEqual(lru["max_live"], 32)
        self.assertEqual(lru["peak_live_count"], 32)
        self.assertEqual(lru["pinned_count"], 2)
        self.assertEqual(lru["evictions"], 41)
        self.assertEqual(lru["rematerializations"], 6)
        self.assertEqual(lru["wgsl_bytes"], 4 * 1024 * 1024)
        self.assertEqual(lru["max_wgsl_bytes"], 8 * 1024 * 1024)

        digest = "\n".join(bbd.format_runtime_diagnostics_digest(summary))
        self.assertIn(
            "shader_module_lru: live=28/32 (peak 32, pinned=2), evictions=41, rematerializations=6, wgsl=4.00/8.00MB",
            digest,
        )

    def test_accepts_legacy_browser_shader_module_lru_keys_and_early_boot_capacity(self) -> None:
        # Legacy wgpu_diagnostics_summary shape (`live`, `maxEntries`, `peakLive`, `evicted`, `liveWgslBytes`)
        # and early-boot Browser LRU (`live=0, capacity=32`) must beat C++ `0/0` stub.
        legacy_payload = {
            "bootState": {
                "runtimeDiagnostics": {
                    "shader_module_lru": {"live_count": 0, "max_live": 0},
                },
                "gpu": {
                    "shaderModuleLru": {
                        "live": 12,
                        "maxEntries": 32,
                        "peakLive": 16,
                        "pinned": 1,
                        "evicted": 5,
                        "rematerializations": 2,
                        "liveWgslBytes": 2 * 1024 * 1024,
                    }
                },
            }
        }
        summary = bbd.summarize_runtime_diagnostics(legacy_payload)
        assert summary is not None
        lru = summary["shader_module_lru"]
        self.assertEqual(lru["live_count"], 12)
        self.assertEqual(lru["max_live"], 32)
        self.assertEqual(lru["peak_live_count"], 16)
        self.assertEqual(lru["pinned_count"], 1)
        self.assertEqual(lru["evictions"], 5)
        self.assertEqual(lru["rematerializations"], 2)
        self.assertEqual(lru["wgsl_bytes"], 2 * 1024 * 1024)

        early_boot_payload = {
            "bootState": {
                "runtimeDiagnostics": {"shader_module_lru": {"live_count": 0, "max_live": 0}},
                "gpu": {"shaderModuleLru": {"live": 0, "capacity": 32, "maxWgslBytes": 8 * 1024 * 1024}},
            }
        }
        early_summary = bbd.summarize_runtime_diagnostics(early_boot_payload)
        assert early_summary is not None
        self.assertEqual(early_summary["shader_module_lru"]["live_count"], 0)
        self.assertEqual(early_summary["shader_module_lru"]["max_live"], 32)

    def test_populated_cpp_shader_module_lru_still_takes_priority(self) -> None:
        payload = {
            "bootState": {
                "runtimeDiagnostics": {
                    "shader_module_lru": {
                        "live_count": 120,
                        "max_live": 256,
                        "peak_live_count": 200,
                        "pinned_count": 4,
                        "evictions": 10,
                        "rematerializations": 1,
                    }
                },
                "gpu": {
                    "shaderModuleLru": {
                        "live": 8,
                        "capacity": 32,
                        "peak": 12,
                        "evictions": 1,
                    }
                },
            }
        }
        summary = bbd.summarize_runtime_diagnostics(payload)
        assert summary is not None
        self.assertEqual(summary["shader_module_lru"]["live_count"], 120)
        self.assertEqual(summary["shader_module_lru"]["max_live"], 256)


class TestWorkerErrorAndOomStopClassification(unittest.TestCase):
    def test_iter5d_oom_boot_log_and_worker_error_message_flags_stop_worker_error(self) -> None:
        report = {
            "status": "ok",
            "phase": "FIRST_PRESENT",
            "mode": "wasm-guest",
            "exit_code": 0,
            "elapsed_ms": 529890.0,
            "message": "Worker error",
            "fault": None,
            "milestones": [],
            "presents": [],
            "counters": {},
            "summary": {},
        }
        boot_log = [
            "[pg6-boot] [boot] FIRST_PRESENT",
            "[pg6-boot] 529.89s Uncaught RangeError: Array buffer allocation failed",
        ]

        err = bbd.detect_worker_error(report, boot_log_lines=boot_log)
        self.assertIsNotNone(err)
        assert err is not None
        self.assertEqual(err["kind"], "WORKER_ERROR")
        self.assertEqual(err["reason"], "oom")
        self.assertIn("RangeError: Array buffer allocation failed", err["detail"])

        stop_line = bbd.format_stop_line(report, boot_log_lines=boot_log)
        self.assertEqual(stop_line, "stop: WORKER_ERROR (RangeError: Array buffer allocation failed)")

        base_digest = rbb.digest(report, 0)
        self.assertIn("status: ok (", base_digest)
        self.assertIn("stop: WORKER_ERROR (Worker error)", base_digest)

        fixed_digest = bbd.format_digest(report, boot_log_lines=boot_log, base_digest=base_digest)
        self.assertIn("status: error (", fixed_digest)
        self.assertNotIn("stop: no fault", fixed_digest)
        self.assertIn("stop: WORKER_ERROR (RangeError: Array buffer allocation failed)", fixed_digest)

        legacy_digest = base_digest.replace("stop: WORKER_ERROR (Worker error)", "stop: no fault")
        legacy_fixed = bbd.format_digest(report, boot_log_lines=boot_log, base_digest=legacy_digest)
        self.assertIn("status: error (", legacy_fixed)
        self.assertNotIn("stop: no fault", legacy_fixed)
        self.assertIn("stop: WORKER_ERROR (RangeError: Array buffer allocation failed)", legacy_fixed)

    def test_message_worker_error_alone_and_hud_worker_error_probe(self) -> None:
        # 1) message == "Worker error" without boot.log
        report = {"status": "ok", "phase": "BOOTING", "mode": "wasm-guest", "exit_code": 0, "message": "Worker error"}
        self.assertEqual(bbd.format_stop_line(report), "stop: WORKER_ERROR (Worker error)")
        standalone_digest = bbd.format_digest(report)
        self.assertIn("status: error (", standalone_digest)
        self.assertIn("stop: WORKER_ERROR (Worker error)", standalone_digest)

        # 2) Live Chrome probe where HUD status is "Worker error" and hud.logLines carries OOM error
        probe = {
            "bootState": {"bootMode": "wasm-guest", "milestone": "FIRST_PRESENT", "gpu": {}},
            "tracerSummary": {"stage": "FIRST_PRESENT", "milestones": []},
            "hud": {
                "stage": "FIRST_PRESENT",
                "status": "Worker error",
                "logLines": [
                    "[boot] running",
                    "loader worker error: RangeError: Array buffer allocation failed",
                ],
            },
        }
        sess = rbb.BrowserSessionResult(
            ok=True, status="ok", exit_code=0, message="", elapsed_ms=529890.0, final_probe=probe
        )
        built_report = rbb.build_boot_report(sess, smoke=False, preset="start-screen")
        self.assertIn("runtime_diagnostics", built_report)
        we = built_report["runtime_diagnostics"]["worker_error"]
        self.assertEqual(we["kind"], "WORKER_ERROR")
        self.assertEqual(we["reason"], "oom")
        self.assertEqual(we["detail"], "RangeError: Array buffer allocation failed")

        raw_digest = rbb.digest(built_report, 0)
        self.assertIn("worker_error: WORKER_ERROR (RangeError: Array buffer allocation failed)", raw_digest)
        self.assertEqual(
            bbd.format_stop_line(built_report),
            "stop: WORKER_ERROR (RangeError: Array buffer allocation failed)",
        )

    def test_boot_log_uncaught_oom_without_worker_error_message_still_detected(self) -> None:
        report = {"status": "ok", "message": "boot running", "fault": None}
        boot_log = "[console.error] pthread worker error: Uncaught RangeError: Array buffer allocation failed"
        self.assertEqual(
            bbd.format_stop_line(report, boot_log_lines=boot_log),
            "stop: WORKER_ERROR (RangeError: Array buffer allocation failed)",
        )

    def test_existing_guest_fault_and_healthy_runs_preserved_and_sanitized(self) -> None:
        # Healthy run stays "stop: no fault"
        healthy = {"status": "ok", "message": "boot running", "fault": None}
        self.assertIsNone(bbd.classify_stop_fault(healthy, boot_log_lines=["[boot] FIRST_PRESENT", "worker_errors=0"]))
        self.assertEqual(bbd.format_stop_line(healthy), "stop: no fault")

        # Existing guest trap is never overwritten
        trapped = {
            "status": "fault",
            "message": "Worker error",
            "fault": {"kind": "GUEST_TRAP", "va": "0x140001234", "detail": "access violation"},
        }
        self.assertEqual(
            bbd.format_stop_line(trapped, boot_log_lines=["RangeError: Array buffer allocation failed"]),
            "stop: GUEST_TRAP at 0x140001234 (access violation)",
        )

        # Host paths and active username are redacted in WORKER_ERROR stop lines
        fake_user = "oomuser77"
        with mock.patch.dict(os.environ, {"USERNAME": fake_user, "USER": fake_user}, clear=False):
            stop_line = bbd.format_stop_line(
                {"status": "ok", "message": "Worker error"},
                boot_log_lines=[
                    f"loader worker error: RangeError: Array buffer allocation failed at C:\\Users\\{fake_user}\\game\\runtime.js:42"
                ],
            )
        self.assertIn("stop: WORKER_ERROR (", stop_line)
        self.assertIn("Array buffer allocation failed", stop_line)
        self.assertNotIn(fake_user, stop_line)
        self.assertNotIn("C:\\", stop_line)
        self.assertIn("<path>", stop_line)


if __name__ == "__main__":
    unittest.main()
