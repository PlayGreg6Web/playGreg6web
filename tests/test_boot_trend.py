import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import boot_trend as bt  # noqa: E402
import run_history as rh  # noqa: E402


def report(step=33, scene_ms=60000, busy=False, peaks=None, findings=None, kind="stop_requested", args=None):
    r = {"status": "limit_reached", "elapsed_ms": 90000, "host_loaded": busy,
         "host_load": {"reasons": ["first present 9000 ms > 6000 ms"] if busy else []},
         "run": {"preset": "menu-to-ingame", "args": args or [
             "--program-dir", "H:\\pg6\\program", "--max-ms", "300000", "--live-executor", "--report", "H:\\x\\r.json"]},
         "present_samples": [{"wall_ms": i * step, "draws": 2} for i in range(20)],
         "screen_timeline": [{"draws_per_frame": 40}],
         "fault_record": {"kind": kind, "elapsed_ms": 5000},
         "native_executor": {"device_errors": 4}}
    if scene_ms is not None:
        r["load_timing"] = {"scene_ms": scene_ms}
    if peaks:
        r["browser_parity"] = {"peaks": {"samples": 5, **peaks}}
    if findings:
        r["browser_parity_findings"] = findings
    return r


def make_run(build: Path, name: str, rep: dict, mtime: float):
    d = build / "runs" / name
    d.mkdir(parents=True)
    p = d / "boot-report.json"
    p.write_text(json.dumps(rep), encoding="utf-8")
    os.utime(p, (mtime, mtime))


class BootTrendTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.b = self.root / "pg6a"
        self.b.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def rows(self):
        return bt.collect(rh.discover([self.root], "pg6*", None), None, None)

    def test_settings_drop_paths_and_keep_plain_flags(self):
        self.assertEqual(bt.settings(report()), "--max-ms 300000 --live-executor")

    def test_row_columns_host_scene_and_limit_ending(self):
        make_run(self.b, "r1", report(busy=True), 1000)
        r = self.rows()[0]
        self.assertTrue(r["host"].startswith("BUSY: first present"))
        self.assertEqual((r["reached"], r["to_3d_s"]), ("scene", 60.0))
        self.assertEqual((r["ended"], r["_fault"]), ("limit (stop_requested)", False))
        self.assertAlmostEqual(r["frame_ms"], 1000 / r["fps_p50"], places=1)
        self.assertEqual(r["gpu_errors"], 4)

    def test_real_fault_stays_a_fault(self):
        make_run(self.b, "r1", report(kind="access_violation"), 1000)
        r = self.rows()[0]
        self.assertTrue(r["ended"].startswith("FAULT"))
        self.assertTrue(r["_fault"])

    def test_chrome_percent_from_peaks_then_findings_else_none(self):
        peaks = {"thread_count": {"peak": 32, "limit": 64, "percent": 50.0},
                 "gpu_local_bytes": {"peak": 3 * 1024**3, "limit": 3 * 1024**3}}
        self.assertEqual(bt.chrome_pcts(report(peaks=peaks)),
                         {"threads_pct": 50, "host_ram_pct": None, "gpu_mem_pct": 100})
        f = [{"code": "thread_budget", "value": 96}, {"code": "peak_vram", "value": 6 * 1024**3}]
        self.assertEqual(bt.chrome_pcts(report(findings=f)),
                         {"threads_pct": 150, "host_ram_pct": None, "gpu_mem_pct": 200})
        self.assertEqual(set(bt.chrome_pcts(report()).values()), {None})

    def test_never_reaching_3d_has_no_time(self):
        make_run(self.b, "r1", report(scene_ms=None), 1000)
        self.assertIsNone(self.rows()[0]["to_3d_s"])

    def test_summary_skips_busy_and_compares_halves(self):
        for i, (step, busy) in enumerate([(50, False), (50, False), (25, False), (25, False), (10, True)]):
            make_run(self.b, f"r{i}", report(step=step, busy=busy), 1000 + i)
        lines = bt.summary_lines(self.rows(), include_busy=False)
        self.assertEqual(len(lines), 5)
        self.assertIn("1 flagged busy", lines[0])
        self.assertIn("(better)", lines[1])  # frame time fell between the halves
        self.assertEqual(len(bt.summary_lines(self.rows()[:1], include_busy=False)), 1)

    def test_main_writes_markdown_with_summary_then_table(self):
        make_run(self.b, "r1", report(), 1000)
        make_run(self.b, "r2", report(step=20), 2000)
        out = self.root / "trend.md"
        self.assertEqual(bt.main(["--root", str(self.root), "--prebuilt-dir", str(self.root / "none"),
                                  "--out", str(out)]), 0)
        text = out.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("# Boot trend\n\n- 2 runs"))
        self.assertIn("| time | run | commit |", text)
        self.assertNotIn("H:\\", text)


if __name__ == "__main__":
    unittest.main()
