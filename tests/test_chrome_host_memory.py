#!/usr/bin/env python3
"""Offline unit tests for `tools/chrome_host_memory.py` (cross-platform safe, no Chrome spawned)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import chrome_host_memory as chm  # noqa: E402

MIB = 1024 * 1024


class TestCommitHeadroom(unittest.TestCase):
    GIB = 1024 ** 3

    def test_warns_below_one_boot(self) -> None:
        msg = chm.commit_headroom_warning(10 * self.GIB, 78 * self.GIB)
        self.assertIn("10.0 GiB", msg)
        self.assertIn("78.0 GiB", msg)

    def test_silent_with_room_or_unknown(self) -> None:
        self.assertIsNone(chm.commit_headroom_warning(60 * self.GIB, 110 * self.GIB))
        self.assertIsNone(chm.commit_headroom_warning(None, None))
        self.assertIsNone(chm.commit_headroom_warning(10 * self.GIB, 78 * self.GIB, need_gib=8))

    def test_read_is_none_off_windows(self) -> None:
        with mock.patch.object(chm.sys, "platform", "linux"):
            self.assertIsNone(chm.read_system_commit_bytes())


class TestChromeHostMemoryHelpers(unittest.TestCase):
    def test_bytes_to_mb_handles_valid_and_invalid_inputs(self) -> None:
        self.assertEqual(chm.bytes_to_mb(0), 0.0)
        self.assertEqual(chm.bytes_to_mb(256 * MIB), 256.0)
        self.assertEqual(chm.bytes_to_mb(int(1.5 * MIB)), 1.5)
        self.assertEqual(chm.bytes_to_mb(-100), 0.0)
        self.assertEqual(chm.bytes_to_mb(None), 0.0)
        self.assertEqual(chm.bytes_to_mb(True), 0.0)
        self.assertEqual(chm.bytes_to_mb(float("nan")), 0.0)
        self.assertEqual(chm.bytes_to_mb(float("inf")), 0.0)

    def test_classify_chrome_role_map_cmdline_and_root_fallback(self) -> None:
        role_map = {100: "browser", 200: "gpu-process", 300: "tab", 400: "network"}
        self.assertEqual(chm.classify_chrome_role(100, role_map=role_map), "browser")
        self.assertEqual(chm.classify_chrome_role(200, role_map=role_map), "gpu_process")
        self.assertEqual(chm.classify_chrome_role(300, role_map=role_map), "renderer")
        self.assertEqual(chm.classify_chrome_role(400, role_map=role_map), "utility")

        # Command-line fallback when PID not in role_map
        self.assertEqual(
            chm.classify_chrome_role(201, command_line="chrome.exe --type=gpu-process --use-gl=angle"),
            "gpu_process",
        )
        self.assertEqual(
            chm.classify_chrome_role(301, command_line="chrome.exe --type=renderer --lang=en-US"),
            "renderer",
        )
        self.assertEqual(
            chm.classify_chrome_role(401, command_line="chrome.exe --type=utility --utility-sub-type=audio"),
            "utility",
        )
        self.assertEqual(
            chm.classify_chrome_role(501, command_line="chrome.exe --type=crashpad-handler"),
            "other",
        )
        # Root PID defaults to browser
        self.assertEqual(chm.classify_chrome_role(10, root_pid=10), "browser")
        self.assertEqual(chm.classify_chrome_role(11, root_pid=10), "other")

    def test_collect_descendant_pids_walks_tree_and_avoids_cycles(self) -> None:
        parent_map = {
            1: 0,
            100: 1,     # chrome browser root
            101: 100,   # gpu
            102: 100,   # renderer
            103: 102,   # child of renderer
            104: 100,   # utility
            200: 1,     # unrelated process
            201: 200,
        }
        self.assertEqual(chm.collect_descendant_pids(100, parent_map), [100, 101, 102, 103, 104])
        self.assertEqual(chm.collect_descendant_pids(0, parent_map), [])
        self.assertEqual(chm.collect_descendant_pids(-5, parent_map), [])

        # Cycle safety (reused PIDs in OS snapshots)
        cyclic = {10: 20, 20: 10, 30: 20}
        self.assertEqual(chm.collect_descendant_pids(10, cyclic), [10, 20, 30])

    def test_pdh_gpu_pid_parsing_and_counter_path_builder(self) -> None:
        self.assertEqual(
            chm.parse_pdh_gpu_pid("pid_12345_luid_0x00000000_0x0000ABCD_phys_0"),
            12345,
        )
        self.assertEqual(chm.parse_pdh_gpu_pid("PID_77_luid_0x0_0x1_phys_0"), 77)
        self.assertIsNone(chm.parse_pdh_gpu_pid("luid_0x00000000_0x0000ABCD_phys_0"))
        self.assertIsNone(chm.parse_pdh_gpu_pid("pid_0_luid_0x0"))
        self.assertIsNone(chm.parse_pdh_gpu_pid(""))
        self.assertIsNone(chm.parse_pdh_gpu_pid(None))

        ded, shr = chm.build_gpu_process_counter_paths(4321)
        self.assertEqual(ded, r"\GPU Process Memory(pid_4321_*)\Dedicated Usage")
        self.assertEqual(shr, r"\GPU Process Memory(pid_4321_*)\Shared Usage")
        with self.assertRaises(ValueError):
            chm.build_gpu_process_counter_paths(0)

    def test_aggregate_process_memory_per_role_and_total(self) -> None:
        pid_mem = {
            100: (150 * MIB, 200 * MIB),
            101: (400 * MIB, 450 * MIB),
            102: (600 * MIB, 700 * MIB),
            103: (250 * MIB, 300 * MIB),
            104: (50 * MIB, 80 * MIB),
            105: (20 * MIB, 30 * MIB),
        }
        roles = {
            100: "browser",
            101: "gpu_process",
            102: "renderer",
            103: "renderer",
            104: "utility",
        }
        agg = chm.aggregate_process_memory(pid_mem, root_pid=100, role_map=roles)
        self.assertEqual(agg["process_count"], 6)
        self.assertEqual(agg["private_mb"], 1470.0)
        self.assertEqual(agg["working_set_mb"], 1760.0)
        self.assertEqual(
            agg["by_role"]["renderer"],
            {"private_mb": 850.0, "working_set_mb": 1000.0, "process_count": 2},
        )
        self.assertEqual(
            agg["by_role"]["gpu_process"],
            {"private_mb": 400.0, "working_set_mb": 450.0, "process_count": 1},
        )
        self.assertEqual(
            agg["by_role"]["other"],
            {"private_mb": 20.0, "working_set_mb": 30.0, "process_count": 1},
        )

    def test_aggregate_gpu_memory_counters_filters_to_gpu_pid_and_falls_back_to_tree(self) -> None:
        proc_ded = {
            "pid_101_luid_0x0_0x1_phys_0": 512 * MIB,
            "pid_101_luid_0x0_0x2_phys_0": 64 * MIB,
            "pid_999_luid_0x0_0x1_phys_0": 1024 * MIB,  # unrelated app
        }
        proc_shr = {
            "pid_101_luid_0x0_0x1_phys_0": 96 * MIB,
            "pid_999_luid_0x0_0x1_phys_0": 256 * MIB,
        }
        ad_ded = {"luid_0x0_0x1_phys_0": 2048 * MIB, "luid_0x0_0x2_phys_0": 64 * MIB}
        ad_shr = {"luid_0x0_0x1_phys_0": 512 * MIB}

        # Filter explicitly to Chrome GPU process PID 101
        res = chm.aggregate_gpu_memory_counters(
            proc_ded,
            proc_shr,
            adapter_dedicated_bytes=ad_ded,
            adapter_shared_bytes=ad_shr,
            target_pids=[100, 101, 102],
            gpu_pids=[101],
        )
        self.assertTrue(res["available"])
        self.assertEqual(res["gpu_local_mb"], 576.0)
        self.assertEqual(res["gpu_shared_mb"], 96.0)
        self.assertEqual(res["adapter_local_mb"], 2112.0)
        self.assertEqual(res["adapter_shared_mb"], 512.0)
        self.assertEqual(res["matched_pids"], [101])

        # Fallback to Chrome tree when gpu_pids doesn't match any PDH instance
        res_fallback = chm.aggregate_gpu_memory_counters(
            proc_ded,
            proc_shr,
            target_pids=[100, 101, 102],
            gpu_pids=[555],
        )
        self.assertTrue(res_fallback["available"])
        self.assertEqual(res_fallback["gpu_local_mb"], 576.0)
        self.assertEqual(res_fallback["matched_pids"], [101])

        # Missing counters -> available: False
        unavail = chm.aggregate_gpu_memory_counters(None, None)
        self.assertFalse(unavail["available"])
        self.assertIsNone(unavail["gpu_local_mb"])
        self.assertIsNone(unavail["gpu_shared_mb"])


class TestChromeHostMemorySampler(unittest.TestCase):
    def test_sampler_tracks_current_and_peak_across_multiple_samples(self) -> None:
        step = {"idx": 0}
        # Step 0: peak renderer + peak VRAM; Step 1: renderer & VRAM drop, utility grows
        snapshots = [
            (
                [100, 101, 102],
                {
                    100: (120 * MIB, 160 * MIB),
                    101: (300 * MIB, 360 * MIB),
                    102: (1200 * MIB, 1400 * MIB),
                },
                {"available": True, "gpu_local_mb": 768.5, "gpu_shared_mb": 128.25, "adapter_local_mb": 1500.0, "adapter_shared_mb": 200.0},
            ),
            (
                [100, 101, 102, 104],
                {
                    100: (110 * MIB, 150 * MIB),
                    101: (250 * MIB, 310 * MIB),
                    102: (800 * MIB, 900 * MIB),
                    104: (80 * MIB, 100 * MIB),
                },
                {"available": True, "gpu_local_mb": 512.0, "gpu_shared_mb": 64.0, "adapter_local_mb": 1200.0, "adapter_shared_mb": 150.0},
            ),
        ]

        seen_gpu_args: list[tuple[list[int], list[int]]] = []

        def fake_pids() -> list[int]:
            return snapshots[step["idx"]][0]

        def fake_mem(pid: int) -> tuple[int, int] | None:
            return snapshots[step["idx"]][1].get(pid)

        def fake_gpu(target_pids, gpu_pids) -> dict:
            seen_gpu_args.append((list(target_pids), list(gpu_pids)))
            return snapshots[step["idx"]][2]

        with chm.ChromeHostMemorySampler(
            root_pid=100,
            role_map={100: "browser", 101: "gpu_process", 102: "renderer"},
            pid_provider=fake_pids,
            memory_reader=fake_mem,
            gpu_reader=fake_gpu,
        ) as sampler:
            s0 = sampler.sample()
            self.assertEqual(s0["private_mb"], 1620.0)
            self.assertEqual(seen_gpu_args[-1], ([100, 101, 102], [101]))

            step["idx"] = 1
            sampler.set_pid_role(104, "utility")
            s1 = sampler.sample()
            self.assertEqual(s1["private_mb"], 1240.0)
            self.assertEqual(s1["by_role"]["utility"]["private_mb"], 80.0)

            summary = sampler.summary()
            self.assertTrue(summary["available"])
            self.assertEqual(summary["sample_count"], 2)
            # Current reflects step 1
            self.assertEqual(summary["current"]["private_mb"], 1240.0)
            self.assertEqual(summary["current"]["gpu"]["gpu_local_mb"], 512.0)
            # Peak retains high-water marks from step 0 AND new utility role from step 1
            self.assertEqual(summary["peak"]["private_mb"], 1620.0)
            self.assertEqual(summary["peak"]["working_set_mb"], 1920.0)
            self.assertEqual(summary["peak"]["process_count"], 4)
            self.assertEqual(summary["peak"]["by_role"]["renderer"]["private_mb"], 1200.0)
            self.assertEqual(summary["peak"]["by_role"]["utility"]["private_mb"], 80.0)
            self.assertEqual(summary["peak"]["gpu"]["gpu_local_mb"], 768.5)
            self.assertEqual(summary["peak"]["gpu"]["gpu_shared_mb"], 128.25)

            # JSON-serializable cleanly
            encoded = json.dumps(summary)
            self.assertIn("gpu_local_mb", encoded)

            digest_line = sampler.format_digest_line()
            self.assertIn("chrome_host_memory:", digest_line)
            self.assertIn("private=1240.0MB (peak 1620.0MB)", digest_line)
            self.assertIn("gpu_local=512.0MB (peak 768.5MB)", digest_line)
            self.assertIn("gpu_shared=64.0MB (peak 128.2MB)", digest_line)
            self.assertIn("renderer=800.0MB", digest_line)

    def test_non_windows_fallback_is_clean_and_unavailable(self) -> None:
        with mock.patch.object(sys, "platform", "linux"):
            sampler = chm.ChromeHostMemorySampler(root_pid=1234)
            snap = sampler.sample()
            self.assertEqual(snap["private_mb"], 0.0)
            self.assertFalse(snap["gpu"]["available"])
            summary = sampler.summary()
            self.assertFalse(summary["available"])
            self.assertEqual(summary["sample_count"], 0)
            self.assertEqual(sampler.format_digest_line(), "chrome_host_memory: unavailable")

            # Direct Win32 helpers also degrade cleanly on non-Windows
            self.assertEqual(chm.query_job_object_pids(12345), [])
            self.assertEqual(chm.enumerate_windows_parent_map(), ({}, {}))
            self.assertIsNone(chm.read_process_memory_bytes(1234))
            self.assertIsNone(chm.read_process_command_line(1234))
            self.assertEqual(chm.query_windows_process_command_lines_cim([1234]), {})

    def test_gpu_unavailable_still_reports_ram_and_marks_gpu_unavailable(self) -> None:
        sampler = chm.ChromeHostMemorySampler(
            root_pid=10,
            pid_provider=lambda: [10],
            memory_reader=lambda _pid: (200 * MIB, 250 * MIB),
            gpu_reader=lambda _pids, _gpu: {"available": False},
        )
        sampler.sample()
        summary = sampler.summary()
        self.assertTrue(summary["available"])
        self.assertFalse(summary["current"]["gpu"]["available"])
        line = sampler.format_digest_line()
        self.assertIn("private=200.0MB (peak 200.0MB)", line)
        self.assertIn("gpu_vram=unavailable", line)

    def test_format_host_memory_digest_line_empty_inputs(self) -> None:
        self.assertEqual(chm.format_host_memory_digest_line(None), "")
        self.assertEqual(chm.format_host_memory_digest_line({}), "")

    def test_classify_chrome_role_handles_quoted_type_flags(self) -> None:
        self.assertEqual(
            chm.classify_chrome_role(201, command_line='chrome.exe --type="gpu-process" --use-gl=angle'),
            "gpu_process",
        )
        self.assertEqual(
            chm.classify_chrome_role(301, command_line="chrome.exe --type='renderer' --lang=en-US"),
            "renderer",
        )
        self.assertEqual(
            chm.classify_chrome_role(401, command_line='chrome.exe --type="utility" --utility-sub-type=network'),
            "utility",
        )

    def test_parse_cim_process_command_lines_json_handles_dict_list_and_invalid(self) -> None:
        # PowerShell 5.1 emits a single JSON object when only 1 process matches
        single = json.dumps({"ProcessId": 4200, "CommandLine": "chrome.exe --type=gpu-process"})
        self.assertEqual(
            chm.parse_cim_process_command_lines_json(single),
            {4200: "chrome.exe --type=gpu-process"},
        )

        # Multi-process JSON array
        multi = json.dumps(
            [
                {"ProcessId": 1000, "CommandLine": "chrome.exe --remote-debugging-port=9222"},
                {"ProcessId": 1001, "CommandLine": "chrome.exe --type=gpu-process"},
                {"ProcessId": 1002, "CommandLine": "chrome.exe --type=renderer"},
                {"ProcessId": 1003, "CommandLine": "chrome.exe --type=utility"},
                {"ProcessId": 1004, "CommandLine": None},
                {"ProcessId": -5, "CommandLine": "chrome.exe --type=renderer"},
                {"ProcessId": True, "CommandLine": "chrome.exe --type=renderer"},
                "not-a-dict",
            ]
        )
        self.assertEqual(
            chm.parse_cim_process_command_lines_json(multi),
            {
                1000: "chrome.exe --remote-debugging-port=9222",
                1001: "chrome.exe --type=gpu-process",
                1002: "chrome.exe --type=renderer",
                1003: "chrome.exe --type=utility",
            },
        )
        self.assertEqual(chm.parse_cim_process_command_lines_json(""), {})
        self.assertEqual(chm.parse_cim_process_command_lines_json("not valid json"), {})
        self.assertEqual(chm.parse_cim_process_command_lines_json("123"), {})

    def test_query_windows_process_command_lines_cim_mocked(self) -> None:
        fake_stdout = json.dumps(
            [
                {"ProcessId": 200, "CommandLine": "chrome.exe --type=gpu-process"},
                {"ProcessId": 300, "CommandLine": "chrome.exe --type=renderer"},
                {"ProcessId": 999, "CommandLine": "chrome.exe --type=utility"},
            ]
        )
        fake_completed = mock.Mock(returncode=0, stdout=fake_stdout)
        with mock.patch.object(sys, "platform", "win32"), mock.patch.object(
            subprocess, "run", return_value=fake_completed
        ) as run_mock:
            res = chm.query_windows_process_command_lines_cim([200, 300], timeout_s=2.0)
        self.assertEqual(
            res,
            {
                200: "chrome.exe --type=gpu-process",
                300: "chrome.exe --type=renderer",
            },
        )
        cmd_arg = run_mock.call_args[0][0]
        self.assertEqual(cmd_arg[0], "powershell")
        self.assertIn("ProcessId=200 OR ProcessId=300", cmd_arg[-1])

        # Timeout or non-zero exit returns {} cleanly
        with mock.patch.object(sys, "platform", "win32"), mock.patch.object(
            subprocess, "run", side_effect=subprocess.TimeoutExpired(cmd="powershell", timeout=2.0)
        ):
            self.assertEqual(chm.query_windows_process_command_lines_cim([200]), {})

        with mock.patch.object(sys, "platform", "win32"), mock.patch.object(
            subprocess, "run", return_value=mock.Mock(returncode=1, stdout="")
        ):
            self.assertEqual(chm.query_windows_process_command_lines_cim([200]), {})

    def test_sampler_auto_resolves_windows_roles_with_caching_pruning_and_cim_fallback(self) -> None:
        # Step 0: browser + gpu + renderer + utility + crashpad, with NO role_map and NO initial cmdline_map
        # Step 1: same PIDs (verifies cached cmdlines are not re-queried)
        # Step 2: PID 102 exits; PID 106 spawns (verifies cache pruning and fresh lookup)
        step = {"idx": 0}
        pid_steps = [
            [100, 101, 102, 103, 104],
            [100, 101, 102, 103, 104],
            [100, 101, 103, 106],
        ]
        mem_map = {
            100: (100 * MIB, 140 * MIB),
            101: (400 * MIB, 450 * MIB),
            102: (3000 * MIB, 2000 * MIB),
            103: (80 * MIB, 110 * MIB),
            104: (10 * MIB, 15 * MIB),
            106: (1500 * MIB, 1200 * MIB),
        }
        single_calls: list[int] = []
        batch_calls: list[list[int]] = []
        seen_gpu_pids: list[list[int]] = []

        def fake_single_cmdline(pid: int) -> str | None:
            single_calls.append(pid)
            # Simulate NtQueryInformationProcess succeeding for 101, 102, 104, 106
            # and returning None for 103 so batch CIM fallback resolves 103!
            return {
                101: "chrome.exe --type=gpu-process --use-gl=angle",
                102: "chrome.exe --type=renderer --lang=en-US",
                104: "chrome.exe --type=crashpad-handler",
                106: "chrome.exe --type=renderer --site-per-process",
            }.get(pid)

        def fake_batch_cmdline(missing: list[int]) -> dict[int, str]:
            batch_calls.append(list(missing))
            return {
                103: "chrome.exe --type=utility --utility-sub-type=network.mojom.NetworkService",
            }

        def fake_gpu(_target_pids, gpu_pids) -> dict:
            seen_gpu_pids.append(list(gpu_pids))
            return {"available": True, "gpu_local_mb": 256.0, "gpu_shared_mb": 32.0}

        with chm.ChromeHostMemorySampler(
            root_pid=100,
            pid_provider=lambda: pid_steps[step["idx"]],
            memory_reader=lambda pid: mem_map.get(pid),
            gpu_reader=fake_gpu,
            cmdline_reader=fake_single_cmdline,
            cmdline_batch_reader=fake_batch_cmdline,
        ) as sampler:
            s0 = sampler.sample()
            self.assertEqual(s0["by_role"]["browser"]["private_mb"], 100.0)
            self.assertEqual(s0["by_role"]["gpu_process"]["private_mb"], 400.0)
            self.assertEqual(s0["by_role"]["renderer"]["private_mb"], 3000.0)
            self.assertEqual(s0["by_role"]["utility"]["private_mb"], 80.0)
            self.assertEqual(s0["by_role"]["other"]["private_mb"], 10.0)
            self.assertEqual(seen_gpu_pids[-1], [101])
            self.assertEqual(single_calls, [101, 102, 103, 104])
            self.assertEqual(batch_calls, [[103]])

            # Step 1: all active PIDs are cached -> zero new lookups
            step["idx"] = 1
            sampler.sample()
            self.assertEqual(single_calls, [101, 102, 103, 104])
            self.assertEqual(batch_calls, [[103]])

            # Step 2: 102 & 104 exited, 106 spawned -> only 106 queried, exited PIDs pruned
            step["idx"] = 2
            s2 = sampler.sample()
            self.assertEqual(single_calls, [101, 102, 103, 104, 106])
            self.assertEqual(batch_calls, [[103]])
            self.assertEqual(s2["by_role"]["renderer"]["private_mb"], 1500.0)
            self.assertNotIn(102, sampler._auto_cmdline_map)
            self.assertNotIn(104, sampler._auto_cmdline_map)

            line = sampler.format_digest_line()
            self.assertIn("roles=[browser=100.0MB, renderer=1500.0MB, gpu_process=400.0MB, utility=80.0MB]", line)

    def test_unresolvable_pid_attempts_batch_fallback_only_once(self) -> None:
        batch_calls: list[list[int]] = []

        with chm.ChromeHostMemorySampler(
            root_pid=100,
            pid_provider=lambda: [100, 999],
            memory_reader=lambda pid: (50 * MIB, 60 * MIB),
            gpu_reader=lambda _p, _g: {"available": False},
            cmdline_reader=lambda _pid: None,
            cmdline_batch_reader=lambda missing: (batch_calls.append(list(missing)) or {}),
        ) as sampler:
            sampler.sample()
            sampler.sample()
            sampler.sample()
        self.assertEqual(batch_calls, [[999]])

    @unittest.skipUnless(sys.platform == "win32", "Windows-only live OS command-line check")
    def test_windows_live_read_process_command_line_on_self(self) -> None:
        my_pid = os.getpid()
        cmd = chm.read_process_command_line(my_pid)
        self.assertIsInstance(cmd, str)
        self.assertTrue(len(cmd or "") > 0)
        self.assertIn("python", (cmd or "").lower())
        self.assertIsNone(chm.read_process_command_line(0))
        self.assertIsNone(chm.read_process_command_line(-1))
        self.assertIsNone(chm.read_process_command_line(True))


if __name__ == "__main__":
    unittest.main()
