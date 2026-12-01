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


if __name__ == "__main__":
    unittest.main()
