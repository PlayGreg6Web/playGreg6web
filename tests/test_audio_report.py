import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import audio_report as ar  # noqa: E402
import boot_summary as bs  # noqa: E402


def win(t, target, mn, avg, underruns, total, ms=10000):
    return (f"[{t:7.2f}s] [console.log] [audio] window ms={ms} target_ms={target} buffered_min_ms={mn} "
            f"buffered_avg_ms={avg} underruns={underruns} total_underruns={total}")


LOG = "\n".join([
    "[   1.00s] [console.log] [boot] FIRST_PRESENT first present",
    win(10, 30, 0, 12, 550, 550),   # menus: 55 per second before the counting fix
    "[  12.00s] [console.log] [audio-worklet] stats underruns=1 underrunQuanta=1 underrunFrames=64",
    win(20, 30, 0, 12, 550, 1100),
    "[  25.00s] [console.log] [boot] IN_GAME entered the world",
    win(30, 150, 20, 90, 3, 1103),
    win(40, 150, 40, 100, 1, 1104),
    "[  41.00s] [console.log] [audio-worklet] stats underruns=4 underrunQuanta=4 underrunFrames=300",
    "[  45.00s] [console.log] [audio-worklet] stats underruns=6 underrunQuanta=6 underrunFrames=520",
])


class AudioReportTests(unittest.TestCase):
    def test_parse_windows_and_worklet(self):
        p = ar.parse_log(LOG)
        self.assertEqual(len(p["windows"]), 4)
        self.assertEqual(p["windows"][0]["underruns"], 550)
        self.assertEqual(p["world_s"], 25.0)
        self.assertEqual(p["worklet"][-1]["underruns"], 6)
        self.assertEqual(p["worklet"][-1]["frames"], 520)

    def test_split_by_world_entry_from_console_marker(self):
        s = ar.summarize(LOG)
        self.assertEqual(s["world_entry_s"], 25.0)
        self.assertEqual(s["before_world"]["underruns"], 1100)
        self.assertEqual(s["before_world"]["per_minute"], 3300.0)
        self.assertEqual(s["after_world"]["underruns"], 4)
        self.assertEqual(s["after_world"]["per_minute"], 12.0)
        self.assertEqual(s["after_world"]["buffered_min_ms"], 20)
        self.assertEqual(s["after_world"]["buffered_avg_ms"], 95.0)
        self.assertEqual(s["target_ms_over_time"], [[10.0, 30.0], [30.0, 150.0]])
        self.assertEqual(s["worklet"]["underruns"], 6)
        self.assertEqual(s["worklet"]["underruns_at_world_entry"], 1)

    def test_report_milestone_and_xma_counters(self):
        report = {"milestones": [{"milestone": "IN_GAME", "elapsed_ms": 15000}],
                  "audio": {"xma_frames": 900, "xma_frames_decoded": 880, "xma_bad_frames": 20, "xapu_failed_packets": 2}}
        s = ar.summarize(LOG, report)
        self.assertEqual(s["world_entry_s"], 15.0)
        self.assertEqual(s["before_world"]["underruns"], 550)  # the 10-20 s window's midpoint is 15 s: after
        self.assertEqual(s["xma"]["xma_bad_frames"], 20)
        text = "\n".join(ar.lines(s))
        self.assertIn("before world entry", text)
        self.assertIn("xma: xma_frames 900", text)

    def test_unstamped_log_uses_window_clock(self):
        text = "\n".join(l.split("] ", 1)[1] for l in LOG.splitlines() if "[audio] window" in l)
        s = ar.summarize(text, {"milestones": [{"milestone": "IN_GAME", "elapsed_ms": 25000}]})
        self.assertEqual(s["before_world"]["underruns"], 1100)
        self.assertEqual(s["after_world"]["underruns"], 4)

    def test_no_audio_lines(self):
        self.assertIsNone(ar.summarize("[   1.00s] nothing here\n"))
        self.assertEqual(ar.lines(None), [])

    def test_whole_run_without_world_entry(self):
        s = ar.summarize(win(10, 30, 5, 20, 0, 0) + "\n" + win(20, 30, 8, 22, 2, 2))
        self.assertIsNone(s["world_entry_s"])
        self.assertEqual(s["total"]["underruns"], 2)
        self.assertIn("whole run", "\n".join(ar.lines(s)))

    def test_boot_summary_prints_run_dir_audio(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "boot-report.json").write_text(json.dumps({"status": "ok", "phase": "entry", "elapsed_ms": 50000,
                                                              "counters": {}}), encoding="utf-8")
            (run / "console.log").write_text(LOG, encoding="utf-8")
            out = bs.summarize(bs.load(run))
            self.assertIn("audio windows:", out)
            self.assertIn("after world entry: 4 underruns", out)


if __name__ == "__main__":
    unittest.main()
