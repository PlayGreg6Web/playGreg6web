#!/usr/bin/env python3
"""Offline unit tests for `tools/browser_proc_mem.py` (read-only Chrome process memory sampler)."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import browser_proc_mem as bpm  # noqa: E402
import run_browser_boot  # noqa: E402

MIB = 1024 * 1024
PROFILE = r"C:\Users\x\AppData\Local\Temp\playgta6-chrome-profile-abc"
OTHER_PROFILE = r"C:\Users\x\AppData\Local\Temp\playgta6-chrome-profile-abc2"


def _cmd(profile: str, kind: str | None = None) -> str:
    type_arg = f" --type={kind}" if kind else ""
    return f'"C:\\Chrome\\chrome.exe"{type_arg} --user-data-dir={profile} --no-first-run'


# pid -> (command line, (private MiB, working set MiB))
FAKE = {
    100: (_cmd(PROFILE), (300, 200)),
    101: (_cmd(PROFILE, "gpu-process"), (9000, 4000)),
    102: (_cmd(PROFILE, "renderer"), (7000, 6000)),
    103: (_cmd(PROFILE, "renderer"), (500, 400)),
    104: (_cmd(PROFILE, "utility"), (60, 50)),
    105: (_cmd(PROFILE, "crashpad-handler"), (10, 8)),
    # Another run's Chrome (profile name shares our prefix) and the user's own browser: never counted.
    200: (_cmd(OTHER_PROFILE, "gpu-process"), (99999, 99999)),
    201: ('"C:\\Chrome\\chrome.exe" --profile-directory=Default', (5000, 5000)),
}


def _sampler(csv_path: Path, fake=None, commit=(40 * 1024 * MIB, 100 * 1024 * MIB), interval_s: float = 5.0):
    fake = FAKE if fake is None else fake
    return bpm.ProcMemSampler(
        PROFILE,
        interval_s,
        csv_path,
        list_fn=lambda: [(pid, cmd) for pid, (cmd, _mem) in fake.items()],
        mem_fn=lambda pid: tuple(v * MIB for v in fake[pid][1]) if pid in fake else None,
        commit_fn=lambda: commit,
    )


class UsesProfileTests(unittest.TestCase):
    def test_matches_whole_value_only(self) -> None:
        self.assertTrue(bpm.uses_profile(_cmd(PROFILE), PROFILE))
        self.assertFalse(bpm.uses_profile(_cmd(OTHER_PROFILE), PROFILE))
        self.assertFalse(bpm.uses_profile('"chrome.exe" --profile-directory=Default', PROFILE))

    def test_quoted_value_with_spaces_and_case_and_slashes(self) -> None:
        spaced = r"C:\Users\Some One\Temp\profile"
        cmd = '"C:\\Chrome\\chrome.exe" "--user-data-dir=C:\\USERS\\some one\\temp\\profile" --no-first-run'
        self.assertTrue(bpm.uses_profile(cmd, spaced))
        self.assertTrue(bpm.uses_profile(cmd, "C:/Users/Some One/Temp/profile/"))

    def test_role_split(self) -> None:
        self.assertEqual(bpm.role_of(_cmd(PROFILE)), "browser")
        self.assertEqual(bpm.role_of(_cmd(PROFILE, "gpu-process")), "gpu")
        self.assertEqual(bpm.role_of(_cmd(PROFILE, "renderer")), "renderer")
        self.assertEqual(bpm.role_of(_cmd(PROFILE, "utility")), "utility")
        self.assertEqual(bpm.role_of(_cmd(PROFILE, "crashpad-handler")), "utility")


class SamplerTests(unittest.TestCase):
    def test_sums_only_this_runs_processes_per_role(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            row = _sampler(Path(tmp) / "procmem.csv").sample(12.345)
        self.assertEqual(row["procs"], 6)
        self.assertEqual((row["gpu_private_mb"], row["gpu_ws_mb"]), (9000.0, 4000.0))
        self.assertEqual((row["renderer_private_mb"], row["renderer_ws_mb"]), (7500.0, 6400.0))
        self.assertEqual((row["browser_private_mb"], row["browser_ws_mb"]), (300.0, 200.0))
        self.assertEqual((row["utility_private_mb"], row["utility_ws_mb"]), (70.0, 58.0))
        self.assertEqual(row["total_private_mb"], 16870.0)
        self.assertEqual(row["commit_used_mb"], 60 * 1024.0)
        self.assertEqual(row["commit_limit_mb"], 100 * 1024.0)
        self.assertEqual(row["t_s"], 12.35)

    def test_tick_samples_every_interval_and_writes_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "procmem.csv"
            sampler = _sampler(path)
            for t in (0.0, 1.0, 4.9, 5.0, 7.0, 10.2):
                sampler.tick(t)
            self.assertEqual([r["t_s"] for r in sampler.rows], [0.0, 5.0, 10.2])
            with path.open(newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
        self.assertEqual(list(rows[0]), bpm.CSV_COLUMNS)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1]["gpu_private_mb"], "9000.0")

    def test_peaks_follow_the_largest_sample(self) -> None:
        fake = dict(FAKE)
        with tempfile.TemporaryDirectory() as tmp:
            sampler = _sampler(Path(tmp) / "procmem.csv", fake)
            sampler.sample(1.0)
            fake[101] = (fake[101][0], (21000, 15000))  # GPU process grows in game
            sampler.sample(6.0)
            fake[101] = (fake[101][0], (3000, 2000))  # and shrinks again
            sampler.sample(11.0)
            report = sampler.report()
        self.assertEqual(report["samples"], 3)
        self.assertEqual(report["csv"], "procmem.csv")
        self.assertEqual(report["peak"]["gpu_private_mb"], 21000.0)
        self.assertEqual(report["peak"]["gpu_ws_mb"], 15000.0)
        self.assertEqual(report["peak"]["total_private_at_s"], 6.0)
        self.assertEqual(report["peak"]["commit_used_mb"], 60 * 1024.0)
        self.assertEqual(report["peak"]["procs"], 6)

    def test_failing_readers_do_not_break_a_sample(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sampler = bpm.ProcMemSampler(
                PROFILE, 1.0, Path(tmp) / "procmem.csv", list_fn=lambda: 1 / 0, mem_fn=lambda pid: None, commit_fn=lambda: None
            )
            row = sampler.sample(0.0)
            self.assertEqual(row["procs"], 0)
            self.assertIsNone(row["commit_used_mb"])
            self.assertEqual(sampler.report()["samples_with_processes"], 0)
            self.assertNotIn("commit_used_mb", sampler.peak)

    def test_process_that_exits_before_it_is_read_is_skipped(self) -> None:
        fake = dict(FAKE)
        sampler_fake = {pid: v for pid, v in fake.items() if pid != 102}
        with tempfile.TemporaryDirectory() as tmp:
            sampler = bpm.ProcMemSampler(
                PROFILE,
                1.0,
                Path(tmp) / "procmem.csv",
                list_fn=lambda: [(pid, cmd) for pid, (cmd, _m) in fake.items()],
                mem_fn=lambda pid: tuple(v * MIB for v in sampler_fake[pid][1]) if pid in sampler_fake else None,
                commit_fn=lambda: None,
            )
            row = sampler.sample(0.0)
        self.assertEqual(row["procs"], 5)
        self.assertEqual(row["renderer_private_mb"], 500.0)

    def test_unwritable_csv_is_reported_not_raised(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sampler = _sampler(Path(tmp) / "missing-dir" / "procmem.csv")
            sampler.sample(0.0)
            self.assertEqual(sampler.report()["csv_error"], "FileNotFoundError")
            self.assertEqual(sampler.report()["samples"], 1)

    def test_create_is_off_without_an_interval(self) -> None:
        self.assertIsNone(bpm.ProcMemSampler.create(None, PROFILE, Path("x.csv")))
        self.assertIsNotNone(bpm.ProcMemSampler.create(2.0, PROFILE, Path("x.csv")))

    def test_interval_validation(self) -> None:
        self.assertEqual(bpm.positive_seconds("2.5"), 2.5)
        for bad in ("0", "-1", "abc", "nan", "inf"):
            with self.assertRaises(Exception, msg=bad):
                bpm.positive_seconds(bad)


class CliTests(unittest.TestCase):
    def test_flag_parses_and_defaults_off(self) -> None:
        parser = run_browser_boot.build_arg_parser()
        self.assertIsNone(parser.parse_args([]).proc_mem_sample_s)
        self.assertEqual(parser.parse_args(["--proc-mem-sample-s", "5"]).proc_mem_sample_s, 5.0)


if __name__ == "__main__":
    unittest.main()
