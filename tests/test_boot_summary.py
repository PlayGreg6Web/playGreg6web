import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import boot_summary as bs  # noqa: E402


def base():
    return {
        "status": "limit_reached", "phase": "entry", "elapsed_ms": 90000,
        "message": "run bound reached",
        "counters": {"dispatches": 1234567},
        "milestones": [{"milestone": "PGIM_LOAD", "elapsed_ms": 200}, {"milestone": "FIRST_PRESENT", "elapsed_ms": 3400}],
        "present_samples_total": 5,
        "present_samples": [{"wall_ms": t} for t in (0, 33, 66, 100, 133, 400)],
        "screen_timeline": [{"start_time": 0, "end_time": 4000, "presents": 5, "draws_per_frame": 37}],
        "gpu_work": {"draws_no_shader_module": 0,
                     "drops_by_program": {"0x1": 5, "0x2": 50, "0x3": 7, "0x4": 1, "0x5": 9, "0x6": 3, "0x7": 0}},
        "native_executor": {"device_errors": 2, "shader_pack_hits": 10, "shader_pack_misses": 3, "frames_submitted": 5},
        "audio": {"xapu_decoded_packets": 152, "xapu_failed_packets": 0, "xapu_commands": 168, "non_silent_fraction": 0.5},
        "audio_files": {"audio_opens": 4, "audio_open_ok": 3, "audio_open_failed": 1},
        "audio_out": {"device_open": True, "frames_played": 100, "underruns": 7, "error": ""},
        "bink": {"binding": "shim", "total_calls": 9, "exports": [{"name": "BinkOpen", "calls": 9}]},
        "memory_budget": {"host_private_bytes": 1048576, "gpu_visible_bytes": 0,
                          "guest_arena": {"arena_peak_committed": 3 * 1024 ** 3}},
        "pipeline_prewarm": {"prewarmed": 8, "hit_before_use": 6, "wasted": 2, "failed": 0},
    }


def browser_report():
    """Shaped like a browser boot-report.json (sparse present samples carrying present_count)."""
    samples = []
    for i in range(41):  # 500 ms apart, 20 presents each = 40 fps; 10 draws/present from sample 20 on
        draws = 0 if i < 20 else (i - 20) * 200
        samples.append({"index": i, "wall_ms": 1000 + i * 500.0, "present_count": 1 + i * 20,
                        "counters": {"draws_real_pack": draws}})
    return {
        "schema": "playgta6-boot-report", "runner": "browser", "preset": "long", "status": "fault",
        "phase": "FIRST_VISIBLE_FRAME", "exit_code": 0, "elapsed_ms": 30000.0,
        "message": "[trap] INDIRECT_CALL_MISS at 0x0 (unknown_target, (no lifted function))",
        "fault": {"kind": "WASM_TRAP", "trap_kind": "WASM_TRAP", "va": "0x0", "exception_code": None,
                  "detail": "[trap] INDIRECT_CALL_MISS at 0x0 (unknown_target)"},
        "counters": {"presents": 801, "import_calls": 0},
        "milestones": [{"milestone": "FIRST_PRESENT", "elapsed_ms": 1000.0}],
        "presents": samples,
        "present_fps_avg": 39.11, "fps_steady_avg": 37.45, "fps_p50_window": 30.03, "fps_max_window": 67.96,
        "windows_ge_30fps_pct": 72.3, "first_visible_frame_s": 7.1, "black_loading_s": 5.0,
        "audio": {"ring_attached": True, "frames_drained": 16922400, "context_state": "running",
                  "output_state": "active", "sample_rate": 48000},
    }


class BootSummaryTest(unittest.TestCase):
    def test_device_error_kinds(self):
        b = base()
        b["native_executor"]["device_error_kinds"] = {"total": 2, "other": 0, "kinds": [
            {"count": 2, "opcode": 31, "text": "[Invalid BindGroupLayout (unlabeled)] is invalid"}]}
        out = bs.summarize(b)
        self.assertIn("gpu error kind: 2 x op 31: [Invalid BindGroupLayout (unlabeled)] is invalid", out)

    def test_host_memory_attribution_lines(self):
        gib = 1024 ** 3
        sample = {"process": {"private": 21 * gib},
                  "breakdown": {"guest_arena": 10 * gib, "mimalloc": 3 * gib, "mimalloc_journal": gib,
                                "thread_stacks": 40 * 1024 ** 2, "remaining_unattributed": 8 * gib},
                  "gpu": {"local_usage": 6 * gib, "nonlocal_usage": 2 * gib}}
        b = base()
        b["host_memory"] = {"peak": sample, "end": sample,
                            "compile": {"bursts": 3, "max_peak_delta": 9 * gib, "max_retained_delta": gib,
                                        "max_in_flight": 8}}
        out = bs.summarize(b)
        self.assertIn("host memory peak: private 21.0 GiB = arena 10.0 GiB + mimalloc 3.0 GiB (journal 1.0 GiB)"
                      " + stacks 40.0 MiB + unattributed 8.0 GiB; gpu local 6.0 GiB, non-local 2.0 GiB", out)
        self.assertIn("host memory end:", out)
        self.assertIn("compile bursts: 3, peak +9.0 GiB (retained +1.0 GiB), up to 8 in flight", out)
        self.assertNotIn("compile cap", out)
        b["native_executor"] = {"compile_cap": 4, "compile_cap_source": "ram", "compile_cap_ram_mb": 16384,
                                "compile_in_flight_max": 6, "compile_guard_limit": 8, "compile_gated": 120,
                                "compile_gated_forced": 3, "compile_slot_timeouts": 1}
        self.assertIn("compile cap: 4 (ram, 16 GiB RAM), in flight max 6 vs guard limit 8, held back 120 "
                      "(3 built early for a draw), slot timeouts 1", bs.summarize(b))
        self.assertNotIn("compile budget", bs.summarize(b))
        b["native_executor"].update({"compile_budget_source": "headroom", "compile_budget_min_mb": 512,
                                     "compile_budget_peak_mb": 1450, "compile_budget_waits": 12,
                                     "compile_budget_wait_ms": 830, "compile_budget_timeouts": 0})
        self.assertIn("compile budget: headroom, peak reserved 1,450 MiB, smallest budget 512 MiB, "
                      "12 modules waited (830 ms), timeouts 0", bs.summarize(b))
        b["native_executor"]["compile_cap"] = 0
        self.assertIn("compile cap: not bounded", bs.summarize(b))
        self.assertNotIn("host memory", bs.summarize(base()))
        self.assertNotIn("compile bursts", bs.summarize(base() | {"host_memory": {"peak": None, "compile": {"bursts": 0}}}))

    def test_host_threads_attribution_summary_lines(self):
        b = base()
        b["native_executor"]["device_errors"] = 0
        b["host_memory"] = {
            "peak": {
                "threads": {
                    "count": 90,
                    "wasm_equivalent": 54,
                    "guest": 52,
                    "exe": 57,
                    "native_only": 3,
                    "external_dll": 33,
                    "by_module": {
                        "ucrtbase.dll": 55,
                        "nvwgf2umx.dll": 18,
                        "ntdll.dll": 7,
                        "d3d12core.dll": 6,
                        "mmdevapi.dll": 2,
                    },
                }
            },
            "end": {
                "threads": {
                    "count": 76,
                    "wasm_equivalent": 46,
                    "guest": 44,
                    "exe": 49,
                    "native_only": 3,
                    "external_dll": 27,
                    "by_module": {"ucrtbase.dll": 47, "nvwgf2umx.dll": 15},
                }
            },
        }
        out = bs.summarize(b)
        self.assertIn(
            "host threads peak: wasm_eq 54 (guest 52, exe 57, native_only 3, external_dll 33, total 90); "
            "top modules: ucrtbase.dll=55, nvwgf2umx.dll=18, ntdll.dll=7, d3d12core.dll=6, mmdevapi.dll=2",
            out,
        )
        self.assertIn(
            "host threads end: wasm_eq 46 (guest 44, exe 49, native_only 3, external_dll 27, total 76); "
            "top modules: ucrtbase.dll=47, nvwgf2umx.dll=15",
            out,
        )
        self.assertNotIn("BROWSER PARITY LIMIT EXCEEDED", out)

    def test_wasm_threads_summary_line_alongside_host_threads(self):
        b = base()
        b["native_executor"]["device_errors"] = 0
        b["wasm_threads"] = {
            "peak": 58,
            "guest_peak": 50,
            "runtime_peak": 6,
            "allowance": 2,
            "limit": 64,
        }
        b["host_memory"] = {
            "peak": {
                "threads": {
                    "count": 90,
                    "wasm_equivalent": 78,
                    "guest": 50,
                    "exe": 79,
                    "native_only": 1,
                    "external_dll": 11,
                    "by_module": {"ucrtbase.dll": 76, "nvwgf2umx.dll": 7},
                }
            }
        }
        out = bs.summarize(b)
        self.assertIn("wasm_threads peak: 58/64 (guest 50, runtime 6, +2 allowance) | OS total 90", out)
        self.assertIn("host threads peak: wasm_eq 78", out)
        self.assertNotIn("BROWSER PARITY LIMIT EXCEEDED", out)
        self.assertEqual(bs.numeric_facts(b)["wasm_threads.peak"], 58.0)

        # Without host_memory, omits "| OS total" cleanly.
        b_no_hm = base()
        b_no_hm["native_executor"]["device_errors"] = 0
        b_no_hm["wasm_threads"] = {"peak": 44, "guest_peak": 36, "runtime_peak": 6, "allowance": 2, "limit": 64}
        out_no_hm = bs.summarize(b_no_hm)
        self.assertIn("wasm_threads peak: 44/64 (guest 36, runtime 6, +2 allowance)", out_no_hm)
        self.assertNotIn("| OS total", out_no_hm)

    @staticmethod
    def _thread(tid, entry, creator, created, cpu, longest, kind, state, wait_kind=None, ideal=None):
        return {"thread_id": tid, "created_ms": created, "entry": entry, "creator_thread": 4, "creator_ret": creator,
                "affinity": "0xff", "ideal_processor": ideal, "priority": 0, "cpu_ms": cpu,
                "longest_wait_ms": longest, "longest_wait_kind": kind, "state": state, "wait_ms": 0.0,
                "wait_kind": wait_kind}

    def test_thread_group_table_groups_by_entry_and_creator(self):
        b = base()
        t = self._thread
        b["threads"] = [
            t(4, "0x142215ea0", None, 0.0, 50.0, 0.0, None, "running"),
            t(12, "0x142215ea0", "0x1455e8b10", 1200.0, 500.0, 590000.0, "event", "waiting", "event"),
            t(16, "0x142215ea0", "0x1455e8b30", 1300.0, 700.0, 100.0, "semaphore", "waiting", "semaphore"),
            t(20, "0x142215ea0", "0x1455e8b40", 1400.0, 100.0, 8000.0, "event", "running"),
            t(24, "0x1456a1d54", "0x1456a1e00", 5000.0, 0.0, 0.0, None, "exited"),
        ]
        b["host_threads"] = [
            {"tid": 100, "module": "ucrtbase.dll", "state": "waiting", "wait_reason": "object", "cpu_ms": 10.0},
            {"tid": 101, "module": "ucrtbase.dll", "state": "running", "wait_reason": None, "cpu_ms": 90.0},
            {"tid": 102, "module": "nvwgf2umx.dll", "state": "waiting", "wait_reason": "queue", "cpu_ms": 0.0},
        ]
        lines = bs.thread_group_lines(b)
        self.assertEqual(len(lines), 7)
        self.assertIn("guest thread groups (5 threads, 5 groups, cpu 1.4s)", lines[0])
        # Without a PE the creator is the raw call-site address; the biggest-then-busiest groups come first.
        self.assertIn("0x142215ea0 <- 0x1455e8b30 | 1 | 1.3s-1.3s | 0.7s | 0.1s semaphore | wait:semaphore 1", lines[1])
        self.assertIn("0x142215ea0 <- 0x1455e8b10 | 1 | 1.2s-1.2s | 0.5s | 9m50.0s event | wait:event 1 | 0xff / - / 0", lines[2])
        self.assertIn("0x142215ea0 <- - | 1 | 0.0s-0.0s | 0.1s | - | running 1 | 0xff / - / 0", " ".join(lines))
        self.assertIn("0x1456a1d54 <- 0x1456a1e00 | 1 | 5.0s-5.0s | 0.0s | - | exited 1", " ".join(lines))
        self.assertEqual(
            lines[-1],
            "host thread groups (3 OS threads): ucrtbase.dll 2 (cpu 0.1s; running 1 wait:object 1), "
            "nvwgf2umx.dll 1 (cpu 0.0s; wait:queue 1)",
        )
        out = bs.summarize(b)
        self.assertIn("guest thread groups (5 threads, 5 groups", out)
        self.assertIn("host thread groups (3 OS threads)", out)

    def test_thread_group_table_folds_pool_workers_and_resolves_creator_function(self):
        class FakeSyms:
            def describe(self, addr):
                return f"game.exe fn 0x{addr & ~0xff:X}+0x{addr & 0xff:x}"

        b = base()
        t = self._thread
        b["threads"] = [t(4 + 4 * i, "0x14221c1f0", f"0x1455e8b{i:02x}", 100.0 + i, 90.0, 0.0, None, "running", ideal=i % 2)
                        for i in range(15)]
        lines = bs.thread_group_lines(b, FakeSyms())
        self.assertEqual(len(lines), 2)  # header + one group: all 15 creators lie in one function
        self.assertIn("0x14221c1f0 <- 0x1455e8b00 | 15 | 0.1s-0.1s | 1.4s | - | running 15 | 0xff / 2 values / 0", lines[1])

    def test_thread_group_table_skips_reports_without_inventory_and_caps_rows(self):
        b = base()
        b["threads"] = [{"thread_id": 4, "teb": "0x1", "rsp": "0x2"}]
        self.assertEqual(bs.thread_group_lines(b), [])
        self.assertNotIn("thread groups", bs.summarize(b))
        t = self._thread
        b["threads"] = [t(4 + 4 * i, f"0x1400{i:04x}", None, 1.0, 1.0, 0.0, None, "running") for i in range(20)]
        lines = bs.thread_group_lines(b)
        self.assertEqual(len(lines), 1 + 12 + 1)
        self.assertEqual(lines[-1], "  ... 8 more groups, 8 threads")

    def test_parity_margin_line(self):
        gib = 1024 ** 3
        peaks = {"sample_interval_ms": 1000, "samples": 12,
                 "thread_count": {"peak": 99, "limit": 64, "percent": 154.7, "at_ms": 3600, "phase": "entry"},
                 "host_private_bytes": {"peak": 5 * gib, "limit": 12 * gib, "percent": 41.7, "at_ms": 9000, "phase": "title"},
                 "gpu_local_bytes": {"peak": 0, "limit": 3 * gib, "percent": 0.0, "at_ms": None, "phase": None},
                 "dstorage_busy_ms": {"peak": 1280, "limit": 30000, "percent": 4.3, "at_ms": 7500, "phase": "title"}}
        b = base()
        b["browser_parity"] = {"peaks": peaks}
        out = bs.summarize(b)
        self.assertIn("parity margins (1,000 ms samples): threads 99/64 (155%) at 3.6 s [entry]; "
                      "host private 5.0 GiB/12.0 GiB (42%) at 9.0 s [title]; gpu local n/a; "
                      "dstorage busy 1.3 s/30.0 s (4%) at 7.5 s [title]", out)
        # Fault record fallback (a browser_parity_limit stop carries the peaks too); nothing without samples.
        fault = base() | {"fault_record": {"kind": "browser_parity_limit", "browser_parity_peaks": peaks}}
        self.assertIn("threads 99/64 (155%)", bs.summarize(fault))
        self.assertNotIn("parity margins", bs.summarize(base()))
        self.assertNotIn("parity margins", bs.summarize(base() | {"browser_parity": {"peaks": None}}))

    def test_folded_screen_segment(self):
        b = base()
        b["screen_timeline"].append({"start_time": 27904, "end_time": 888918, "presents": 1169,
                                     "draws_per_frame": 219, "folded": True, "draws_min": 0, "draws_max": 486})
        out = bs.summarize(b)
        self.assertIn("1,169 presents folded past the segment cap, 0-486 draws/frame (last 219)", out)
        self.assertNotIn("1,169 presents, 219 draws/frame", out)

    def test_limit_run(self):
        out = bs.summarize(base())
        self.assertIn("ended: limit", out)
        self.assertIn("device_errors=2", out)
        self.assertNotIn("gpu error kind:", out)
        self.assertIn("10 hits, 3 misses", out)
        self.assertIn("0x2=50, 0x5=9, 0x3=7, 0x1=5, 0x6=3", out)
        self.assertNotIn("0x7", out)
        self.assertIn("3 ok, 1 failed", out)
        self.assertIn("7 underruns", out)
        self.assertIn("BinkOpen=9", out)
        self.assertIn("arena peak 3.0 GiB", out)
        self.assertIn("6 hit before use", out)
        self.assertIn("fps:", out)

    def test_load_timing_line_and_fact(self):
        r = base()
        self.assertNotIn("load timing", bs.summarize(r))
        r["load_timing"] = {"first_press_ms": 8067.0, "accepted_press_ms": 8067.0, "scene_ms": 52000.0,
                            "to_scene_from_first_press_ms": 43933.0, "to_scene_from_accepted_press_ms": 43933.0,
                            "start_screen_wait_ms": 2767.0}
        self.assertIn("load timing: 3D scene at 52.0 s = 43.9 s after the first accepted A", bs.summarize(r))
        self.assertEqual(bs.numeric_facts(r)["load_timing.to_scene_from_accepted_press_ms"], 43933.0)

    def test_frame_times_printed_per_phase(self):
        r = base()
        r["frame_times"] = {"phases": [
            {"name": "all", "frames": 1000, "mean_ms": 17.2, "p50_ms": 16.7, "p99_ms": 33.3, "p999_ms": 100.0,
             "max_ms": 120.0, "low1_fps": 30.0, "low01_fps": 10.0, "missed_vblanks": 42, "late_frames": 30},
            {"name": "draws_100_999", "frames": 900, "mean_ms": 16.9, "p50_ms": 16.7, "p99_ms": 20.0, "p999_ms": 40.0,
             "max_ms": 60.0, "low1_fps": 50.0, "low01_fps": 25.0, "missed_vblanks": 2, "late_frames": 2}]}
        out = bs.summarize(r)
        self.assertIn("frame times (whole run, ms):", out)
        self.assertRegex(out, r"all\s+1,000 frames.*p99 33\.3.*low1% 30 fps.*missed vblanks 42 \(30 late frames\)")
        self.assertIn("draws_100_999", out)
        s = bs.frame_time_summary(r)
        self.assertEqual((s["low1_fps"], s["missed_vblanks"]), (30.0, 42.0))
        self.assertAlmostEqual(s["late_pct"], 3.0)
        self.assertNotIn("frame times", bs.summarize(base() | {"frame_times": {"phases": []}}))

    def test_gpu_phase_tables_printed(self):
        r = base()
        r["gpu_drop_table"] = {"entries": [{"hash": "0x1", "draws": 5, "dispatches": 0}], "other": {},
                               "phases": [{"name": "draws_0", "draws": 5, "dispatches": 0,
                                           "entries": [{"hash": "0x0000000000000001", "draws": 5, "dispatches": 0}]}]}
        r["binding_fallbacks"] = {"entries": [{"hash": "0x2", "draws": 9, "dispatches": 1}], "other": {},
                                  "phases": [{"name": "draws_100_999", "draws": 9, "dispatches": 1,
                                              "entries": [{"hash": "0x0000000000000002", "draws": 9, "dispatches": 1}]}]}
        out = bs.summarize(r)
        self.assertIn("gpu drops (whole run 5", out)
        self.assertIn("binding fallbacks (whole run 10", out)
        self.assertRegex(out, r"draws_100_999\s+9 draws\s+1 dispatches\s+0x0000000000000002 x10")
        self.assertNotIn("binding fallbacks", bs.summarize(base()))

    def test_audio_probes_count_entry_calls(self):
        r = base()
        r["audio_probes"] = {"indirect_calls_only": True, "probes": [
            {"name": "a", "address": "0x1", "calls": 0, "entry_calls": 9},
            {"name": "b", "address": "0x2", "calls": 3, "entry_calls": 3},
            {"name": "c", "address": "0x3", "calls": 0, "entry_calls": 0}]}
        out = bs.summarize(r)
        self.assertIn("audio probes: 2/3 called (2 counted at entry, direct calls included)", out)
        r["audio_probes"]["probes"] = [{"name": "a", "address": "0x1", "calls": 1}, {"name": "b", "address": "0x2", "calls": 0}]
        self.assertIn("audio probes: 1/2 called, indirect calls only", bs.summarize(r))

    def test_file_opens_split_probe_misses_from_failures(self):
        r = base()
        self.assertIn("audio files: 3 ok, 1 failed, 0 probe misses of 4 opens", bs.summarize(r))
        self.assertNotIn("file opens:", bs.summarize(r))  # older reports carry no split
        r["audio_files"] = {"opens_total": 300, "opens_failed": 2, "opens_not_found": 180,
                            "audio_opens": 25, "audio_open_ok": 2, "audio_open_failed": 0, "audio_open_not_found": 23,
                            "not_found_probes": [{"hash": "0000000000000001", "count": 2}, {"hash": "0000000000000002", "count": 1}]}
        out = bs.summarize(r)
        self.assertIn("audio files: 2 ok, 0 failed, 23 probe misses of 25 opens", out)
        self.assertIn("file opens: 300 total, 2 failed, 180 probe misses (2 distinct paths)", out)
        facts = bs.numeric_facts(r)
        self.assertEqual(facts["audio_files.audio_open_not_found"], 23.0)
        self.assertEqual(facts["audio_files.opens_failed"], 2.0)

    def test_intentional_stop_is_not_a_fault(self):
        for kind in ("stop_requested", "wall_time_limit", "dispatch_limit"):
            r = base()
            r["fault_record"] = {"kind": kind, "elapsed_ms": 90000, "rip": "0x140001000", "target": "0x140001000"}
            out = bs.summarize(r)
            self.assertIn(f"ended: stopped at limit ({kind}, status limit_reached)", out)
            self.assertNotIn("FAULT", out)

    def test_missing_sections_skipped(self):
        out = bs.summarize({"status": "limit_reached", "elapsed_ms": 1000})
        self.assertIn("gpu errors: none", out)
        self.assertNotIn("bink", out)
        self.assertNotIn("prewarm", out)

    def test_fault_with_hard_stop(self):
        r = base()
        r["status"] = "fault"
        r["fault_record"] = {"kind": "unimplemented", "elapsed_ms": 5000, "rip": "0x140001000", "target": "0x0",
                             "function": {"entry": "0x140001000", "offset": "0x10"}}
        r["message"] = "com bridge: unimplemented xgameruntime.XStore {00000000-0000-0000-0000-000000000000} slot 66 (XStoreRegisterGameLicenseChanged)"
        md = "## 1. XStore (`xgameruntime.XStore`)\n\n| Slot | Function | Today | Set by |\n|---|---|---|---|\n| 66 / 67 | Reg | Trapping stub | #235 |\n"
        out = bs.summarize(r, None, md)
        self.assertIn("FAULT unimplemented", out)
        self.assertIn("slot 66", out)
        self.assertIn("hard stop: Reg -> Trapping stub", out)

    def test_structured_slot_and_identity(self):
        r = base()
        r["status"] = "fault"
        r["build"] = {"source_commit": "abcdef0123456789", "dirty": True, "profile": "Release", "executor": True,
                      "recomp_hash": "0011"}
        r["run"] = {"preset": "menu-flow", "name": "n1"}
        r["fault_record"] = {"kind": "unimplemented_slot", "elapsed_ms": 5000, "rip": "0x1", "target": "0x0",
                             "unimplemented_slot": {"interface": "XSystem", "guid": "g", "slot": 7,
                                                    "name": "XSystemGetAppSpecificDeviceId"}}
        md = "## 1. XSystem\n\n| Slot | Function | Today | Set by |\n|---|---|---|---|\n| 7 | XSystemGetAppSpecificDeviceId | Trapping stub | #1 |\n"
        out = bs.summarize(r, None, md)
        self.assertIn("build: abcdef0123+dirty, Release, executor, recomp 0011", out)
        self.assertIn("launch: preset menu-flow, name n1", out)
        self.assertIn("com slot: XSystem slot 7 XSystemGetAppSpecificDeviceId", out)
        self.assertIn("hard stop: XSystemGetAppSpecificDeviceId -> Trapping stub", out)

    def test_browser_report(self):
        r = browser_report()
        f = bs.fps_percentiles(r)
        self.assertAlmostEqual(f["p50"], 40.0)
        self.assertAlmostEqual(f["p1"], 40.0)
        out = bs.summarize(r)
        self.assertIn("ended: FAULT WASM_TRAP (recompiler gap)", out)
        self.assertNotIn("no fault record", out)
        self.assertIn("rip 0x0", out)
        self.assertIn("fps: p1 40.0", out)
        self.assertIn("(40 samples)", out)
        self.assertIn("2 timeline segments", out)
        self.assertIn("10.0 draws/frame", out)
        self.assertIn("801 presents", out)
        self.assertIn("browser fps: avg 39.1", out)
        self.assertIn("16,922,400 frames drained", out)
        self.assertNotIn("xapu", out)

    def test_native_fps_is_one_present_per_sample(self):
        f = bs.fps_percentiles(base())
        self.assertAlmostEqual(f["p50"], 1000 / 33, places=1)

    def test_browser_run_dir_merges_telemetry(self):
        r = browser_report()
        r.pop("first_visible_frame_s")
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "boot-report.json").write_text(json.dumps(r), encoding="utf-8")
            (Path(d) / "telemetry.json").write_text(
                json.dumps({"summary": {"first_visible_frame_s": 9.5}, "headless": False}), encoding="utf-8")
            loaded = bs.load(d)
        self.assertEqual(loaded["first_visible_frame_s"], 9.5)
        self.assertIn("first visible frame 9.5s", bs.summarize(loaded))

    def test_compare_and_cli(self):
        a, b = base(), base()
        b["native_executor"]["device_errors"] = 0
        b["elapsed_ms"] = 100000
        text = bs.compare(a, b)
        self.assertIn("native_executor.device_errors", text)
        self.assertIn("-2", text)
        self.assertIn("+10,000", text)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "boot-report.json").write_text(json.dumps(b), encoding="utf-8")
            self.assertEqual(bs.main([d]), 0)
            (Path(d) / "boot-report.json").write_text(json.dumps(a), encoding="utf-8")
            self.assertEqual(bs.main([d]), 2)
            self.assertEqual(bs.main([str(Path(d) / "missing.json")]), 2)

    def test_compare_marks_regressions_and_improvements(self):
        a, b = base(), base()
        a["frame_times"] = {"hitches": [{"at_ms": 1, "ms": 100}]}
        b["frame_times"] = {"hitches": [{"at_ms": 1, "ms": 100}, {"at_ms": 5, "ms": 90}]}
        b["audio_out"]["underruns"] = 3  # 7 -> 3 improves
        a["binding_fallbacks"] = {"phases": [{"name": "menu", "draws": 4, "dispatches": 0}],
                                  "entries": [{"hash": "0xAA", "draws": 4}]}
        b["binding_fallbacks"] = {"phases": [{"name": "menu", "draws": 9, "dispatches": 0}],
                                  "entries": [{"hash": "0xBB", "draws": 9}]}
        b["fault_record"] = {"kind": "ACCESS_VIOLATION", "rip": "0x1000", "elapsed_ms": 5,
                             "function": {"entry": "0x1000", "offset": "0x4"}}
        lines = bs.compare(a, b).splitlines()

        def row(k):
            return next(ln for ln in lines if ln.startswith(k))
        self.assertTrue(row("frame_times.hitches").endswith("REGRESSION"))
        self.assertTrue(row("audio_out.underruns ").endswith("improvement"))
        self.assertTrue(row("binding_fallbacks.phase.menu").endswith("REGRESSION"))
        text = "\n".join(lines)
        self.assertIn("[REGRESSION]", text)
        self.assertIn("sub_1000+0x4", text)
        self.assertIn("0xAA x4", text)
        self.assertIn("0xBB x9", text)

    def test_compare_identical_and_last(self):
        a = base()
        self.assertIn("no differences", bs.compare(a, a))
        with tempfile.TemporaryDirectory() as d:
            for i, name in enumerate(("r1", "r2")):
                rd = Path(d) / "pg6x" / "runs" / name
                rd.mkdir(parents=True)
                rep = base()
                rep["native_executor"]["device_errors"] = 0
                rep["elapsed_ms"] = 1000 * (i + 1)
                (rd / "boot-report.json").write_text(json.dumps(rep), encoding="utf-8")
                os.utime(rd / "boot-report.json", (1000 + i, 1000 + i))
            self.assertEqual(bs.main(["--compare-last", "--root", d]), 0)
            self.assertEqual(bs.main(["--compare-last", "5", "--root", d]), 2)

    def test_underruns_next_to_frame_hitches(self):
        rep = {"audio_out": {"device_open": True, "frames_played": 1, "underruns": 2,
                             "underruns_guest_stalled": 1, "underruns_host_starved": 1,
                             "underrun_events": [
                                 {"at_ms": 5300, "frames_missing": 480, "cause": "guest_stalled", "ms_since_push": 380,
                                  "ring_fill_ms": 40, "present_index": 311},
                                 {"at_ms": 9000, "frames_missing": 96, "cause": "host_starved", "ms_since_push": 3,
                                  "ring_fill_ms": 40, "present_index": 600}]},
               "frame_times": {"hitches": [{"at_ms": 5400, "ms": 410}, {"at_ms": 20000, "ms": 150}]}}
        text = chr(10).join(bs.underrun_lines(rep))
        self.assertIn("1 guest_stalled, 1 host_starved", text)
        self.assertIn("<- frame hitch 410 ms ending at 5400 ms", text)
        self.assertNotIn("9000 ms  96 frames missing  host_starved  3 ms since push, ring 40 ms, present #600  <-", text)
        self.assertIn("frame hitch 150 ms ending at 20000 ms: no underrun", text)

    def test_browser_memory_stats_validation_errors_reflection_and_pipeline_dump(self):
        r = browser_report()
        r["counters"]["gpu_validation_errors"] = 4
        r["reflection_join_failures"] = 2
        r["gpu_memory"] = {
            "vramBytes": 512 * 1024 * 1024,
            "totalLiveGpuBytes": 256 * 1024 * 1024,
            "peakBufferBytes": 128 * 1024 * 1024,
            "peakTextureBytes": 192 * 1024 * 1024,
            "stagingPoolBytes": 16 * 1024 * 1024,
        }
        r["renderer_memory"] = {"wasmLinearMemoryBytes": 1024 * 1024 * 1024}
        r["pipeline_dump"] = {"dumped": 42, "render": 35, "compute": 7, "failed": 1}
        r["scripted_inputs_sent"] = 6

        out = bs.summarize(r)
        self.assertIn("gpu_validation_errors=4", out)
        self.assertIn("reflection_join_failures=2", out)
        self.assertIn("gpu memory:", out)
        self.assertIn("vram 512.0 MiB", out)
        self.assertIn("peak tex 192.0 MiB", out)
        self.assertIn("wasm 1.0 GiB", out)
        self.assertIn("pipeline dump: dumped=42, render=35, compute=7, failed=1", out)
        self.assertIn("scripted inputs: 6 sent", out)

        # memory_stats alias & browser --compare delta tracking
        r2 = browser_report()
        r2.pop("present_fps_avg")
        r2["counters"]["gpu_validation_errors"] = 0
        r2["reflection_join_failures"] = 0
        r2["memory_stats"] = {"vram_peak_mb": 300.5, "peak_texture_bytes": 64 * 1024 * 1024}
        r2["pipeline_dump"] = {"dumped": 50, "failed": 0}
        r2["scripted_inputs_sent"] = 10
        out2 = bs.summarize(r2)
        self.assertIn("first visible frame 7.1s", out2)
        self.assertIn("gpu errors: none", out2)
        self.assertIn("vram peak 300.5 MiB", out2)

        diff = bs.compare(r, r2)
        self.assertIn("counters.gpu_validation_errors", diff)
        self.assertIn("reflection_join_failures", diff)
        self.assertIn("gpu_memory.peak_texture_bytes", diff)
        self.assertIn("pipeline_dump.dumped", diff)
        self.assertIn("scripted_inputs_sent", diff)

        # Verify lower-is-better classification on reflection_join_failures,
        # black_loading_s, and first_visible_frame_s in --compare verdicts.
        r_worse = browser_report()
        r_worse["reflection_join_failures"] = 5
        r_worse["black_loading_s"] = 12.5
        r_worse["first_visible_frame_s"] = 19.0
        r_base = browser_report()
        r_base["reflection_join_failures"] = 1
        r_base["black_loading_s"] = 3.0
        r_base["first_visible_frame_s"] = 7.1
        reg_diff = bs.compare(r_base, r_worse)
        self.assertRegex(reg_diff, r"reflection_join_failures.*REGRESSION")
        self.assertRegex(reg_diff, r"black_loading_s.*REGRESSION")
        self.assertRegex(reg_diff, r"first_visible_frame_s.*REGRESSION")


class LaterFieldsTests(unittest.TestCase):
    @staticmethod
    def rep(root=4, cascade=10, unwritten=0, evict=3, waited=1.5, unpaired=0, scene_start=0):
        r = base()
        r["native_executor"].update({
            "device_error_kinds": {"total": root + cascade, "root_total": root, "cascade_total": cascade, "other": 0,
                                   "kinds": [{"count": cascade, "opcode": 7, "cascade": True, "text": "invalid cmd"},
                                             {"count": root, "opcode": 9, "cascade": False, "text": "bad bind group"}]},
            "command_buffers": 50, "usage_scope_splits": 6, "usage_buffer_snapshots": 2, "usage_texture_snapshots": 1,
            "storage_alias_copies": 4, "storage_alias_unfixable": 1, "bind_group_unfilterable_dummies": 0})
        r["gpu_work"].update({"query_begins": 5, "query_ends": 5, "query_resolves": 2, "query_occlusion_ops": 4,
                              "query_timestamp_ops": 3, "query_other_ops": 0, "query_results_unwritten": unwritten})
        r["small_texture_pool"] = {"address_misses": 9, "address_evictions": evict, "address_recreates": 1}
        r["boot_lock"] = {"enabled": True, "waited_s": waited}
        r["guest_probes"] = {"enabled": True, "lines": 7, "probes": [
            {"name": "f", "addr": "0x1000", "calls": 12, "entry_calls": 6, "exit_calls": 6, "exit_unpaired": unpaired}]}
        r["present_samples"] = [{"wall_ms": scene_start + i * 100, "draws": 60} for i in range(40)]
        return r

    def test_summary_lines(self):
        out = bs.summarize(self.rep())
        for frag in ("device errors: 4 root, 10 cascade, 0 other (14 total)", "root kind: 4 x op 9: bad bind group",
                     "queries: 5 begins, 5 ends, 2 resolves (occlusion 4, timestamp 3, other 0), 0 results unwritten",
                     "usage scopes: 6 splits, 2 buffer + 1 texture copies; storage alias: 4 copies, 1 unfixable",
                     "command buffers: 50", "bind group unfilterable dummies: 0",
                     "address textures: 3 evictions, 1 recreates, 9 misses", "boot lock: on, waited 1.5 s",
                     "guest probes: 1 probes, 12 calls", "probe f 0x1000: 12 calls", "screen flow flow: scene"):
            self.assertIn(frag, out)
        self.assertNotIn("invalid cmd", out.split("root kind")[1])

    def test_absent_fields_skipped(self):
        out = bs.summarize(base())
        for frag in ("queries:", "usage scopes:", "command buffers:", "address textures:", "boot lock:",
                     "guest probes:", "device errors:"):
            self.assertNotIn(frag, out)

    def test_compare_directions(self):
        a = self.rep()
        b = self.rep(root=9, cascade=20, unwritten=3, evict=8, waited=30.0, unpaired=2, scene_start=5000)
        out = bs.compare(a, b)
        rows = {ln.split()[0]: ln for ln in out.splitlines() if "." in ln.split()[0]}
        for k in ("device_error_kinds.root_total", "device_error_kinds.cascade_total", "gpu_work.query_results_unwritten",
                  "small_texture_pool.address_evictions", "boot_lock.waited_s", "guest_probes.exit_unpaired",
                  "screen_flow.scene_ms"):
            self.assertIn("REGRESSION", rows[k], k)
        better = bs.compare(b, a)
        self.assertIn("improvement", [ln for ln in better.splitlines() if ln.startswith("boot_lock.waited_s")][0])


if __name__ == "__main__":

    unittest.main()


class StopRowTests(unittest.TestCase):
    HS = ("## 1. Stores\n\n| Slot | Function | Today |\n|---|---|---|\n"
          "| XStore 3 | QueryLicense | Stub: owner decision |\n")

    @staticmethod
    def slot_fault(iface, slot, name):
        r = base()
        r["status"] = "fault"
        r["fault_record"] = {"kind": "unimplemented_slot", "elapsed_ms": 5000, "rip": "0x1", "target": "0x2",
                             "unimplemented_slot": {"interface": iface, "guid": "g", "slot": slot, "name": name}}
        return r

    def test_no_fault_has_no_stop(self):
        self.assertIsNone(bs.stop_info(base()))
        self.assertIn("stop: none", bs.summarize(base()))

    def test_slot_stop_row(self):
        r = self.slot_fault("xgameruntime.XStore", 3, "QueryLicense")
        info = bs.stop_info(r, self.HS)
        self.assertEqual((info["key"], info["present_index"]), ("XStore[3]", 5))
        line = bs.stop_line(info)
        self.assertIn("QueryLicense", line)
        self.assertIn("hard stop:", line)
        self.assertIn("5.0s into boot, present #5", line)
        self.assertIn("stop: QueryLicense", bs.summarize(r, None, self.HS))

    def test_unlisted_slot_and_plain_fault(self):
        self.assertEqual(bs.stop_info(self.slot_fault("xgameruntime.XNew", 9, None), self.HS)["hard_stop"], "unlisted")
        r = base()
        r["fault_record"] = {"kind": "access_violation", "elapsed_ms": 10, "target": "0xdead"}
        self.assertEqual(bs.stop_info(r)["key"], "access_violation@0xdead")

    def test_feed_records_new_stop_once(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            run = root / "run1"
            run.mkdir()
            info = bs.stop_info(self.slot_fault("xgameruntime.XNew", 9, "Foo"), self.HS)
            cmd = bs.feed_stop(run, info, self.HS)
            self.assertIn("surface_survey.py", cmd)
            seen = json.loads((root / "stops_seen.json").read_text(encoding="utf-8"))
            self.assertEqual([e["key"] for e in seen], ["XNew[9]"])
            self.assertIsNone(bs.feed_stop(run, info, self.HS))
            self.assertEqual(len(json.loads((root / "stops_seen.json").read_text(encoding="utf-8"))), 1)

    def test_feed_skips_listed_hard_stop_and_no_fault(self):
        with tempfile.TemporaryDirectory() as t:
            run = Path(t) / "run1"
            run.mkdir()
            info = bs.stop_info(self.slot_fault("xgameruntime.XStore", 3, "QueryLicense"), self.HS)
            self.assertIsNone(bs.feed_stop(run, info, self.HS))
            self.assertIsNone(bs.feed_stop(run, None))
            self.assertFalse((Path(t) / "stops_seen.json").exists())

    def test_feed_skips_harness_requested_stop(self):
        with tempfile.TemporaryDirectory() as t:
            run = Path(t) / "run1"
            run.mkdir()
            info = {"key": "stop_requested@0x1443a46c0", "name": "x", "hard_stop": "", "kind": "stop_requested",
                    "elapsed_ms": 1.0, "present_index": 1}
            self.assertIsNone(bs.feed_stop(run, info))
            self.assertFalse((Path(t) / "stops_seen.json").exists())

    def test_browser_parity_limit_fault_summary_and_feed_skip(self):
        r = base()
        r["native_executor"]["device_errors"] = 0
        r["status"] = "fault"
        r["message"] = "browser parity limit hit"
        r["fault_record"] = {
            "kind": "browser_parity_limit",
            "elapsed_ms": 18_500,
            "detail": "host private RAM 12.6 GiB > 12.0 GiB",
        }
        out = bs.summarize(r)
        self.assertIn("ended: FAULT browser_parity_limit (live browser-parity hard stop)", out)
        self.assertIn("detail: host private RAM 12.6 GiB > 12.0 GiB", out)
        self.assertIn("LIVE_BROWSER_PARITY_HARD_STOP", out)
        self.assertIn(
            "BROWSER PARITY LIMIT EXCEEDED — fix these Chrome/Wasm64 limits first before continuing native-only work (always-on, no opt-out).",
            out,
        )
        info = bs.stop_info(r)
        self.assertEqual(info["key"], "browser_parity_limit@live")
        with tempfile.TemporaryDirectory() as t:
            run = Path(t) / "run1"
            run.mkdir()
            self.assertIsNone(bs.feed_stop(run, info))
            self.assertFalse((Path(t) / "stops_seen.json").exists())


class TimingFieldsTests(unittest.TestCase):
    @staticmethod
    def rep(p99_bucket="lt16", nulls=2, flush_ns=50_000_000):
        bk = {k: 0 for k in ("lt0.5", "lt1", "lt2", "lt4", "lt8", "lt16", "lt32", "ge32")}
        bk["lt0.5"] = 98
        bk[p99_bucket] += 2
        blk = {"count": 100, "max_overshoot_ms": 40.0 if p99_bucket == "ge32" else 12.0, "overshoot_ms_buckets": bk}
        r = base()
        r["guest_sleep"] = dict(blk)
        r["guest_timed_wait"] = {"timed_out": dict(blk), "signalled": {"count": 5}}
        r["bink"] = {"binding": "shim", "total_calls": 9, "lookup_null": nulls, "lookup_null_names": ["BinkFoo"],
                     "open_log": [{"path": "a"}]}
        r["gpu_work"]["flush_buffer_ns"] = flush_ns
        r["gpu_work"]["flush_uniform_ns"] = 10_000_000
        return r

    def test_summary_lines(self):
        out = bs.summarize(self.rep())
        self.assertIn("guest_sleep: 100 calls, overshoot p50 <=0.5 ms, p99 <=12.0 ms", out)
        self.assertIn("guest_timed_wait: 100 calls", out)
        self.assertIn("bink lookups: 2 null (BinkFoo), 1 opens logged", out)
        self.assertIn("gpu flush: flush_buffer 10.000 ms/frame, flush_uniform 2.000 ms/frame", out)

    def test_absent_fields_skipped(self):
        out = bs.summarize(base())
        self.assertNotIn("guest_sleep", out)
        self.assertNotIn("gpu flush", out)

    def test_compare_directions(self):
        out = bs.compare(self.rep(), self.rep(p99_bucket="ge32", nulls=5, flush_ns=10_000_000))
        rows = {ln.split()[0]: ln for ln in out.splitlines() if ln.startswith(("guest_", "bink.", "gpu_work.flush"))}
        self.assertIn("REGRESSION", rows["bink.lookup_null"])
        self.assertIn("improvement", rows["gpu_work.flush_buffer_ms_per_frame"])
        self.assertIn("REGRESSION", rows["guest_sleep.overshoot_p99_ms"])
        self.assertIn("REGRESSION", rows["guest_timed_wait.overshoot_p99_ms"])
