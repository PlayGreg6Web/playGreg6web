import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import boot_compare as bc  # noqa: E402


def phase(name, frames, executor=40.0, flush=10.0, gpu=5.0, split=True):
    p = {"name": name, "frames": frames, "executor_ms": executor, "gpu_ms": gpu, "spans_ms": {"d3d_flush": flush}}
    if split:
        p["executor_split_ms"] = {"encode": executor / 2, "bind_groups": executor / 4, "textures": 0.0, "events": 0.0,
                                  "other": executor / 4}
    return p


def report(step_ms=100, light=3, heavy=10, elapsed_ms=60000, lock=True, executor=40.0, split=True, root=3, cascade=2):
    """light 5-draw frames at 10 ms, then `heavy` 200-draw frames at step_ms each."""
    samples, t = [{"index": 0, "wall_ms": 1000, "draws": 0}], 1000
    for i in range(light):
        t += 10
        samples.append({"index": i + 1, "wall_ms": t, "draws": 5})
    for i in range(heavy):
        t += step_ms
        samples.append({"index": light + i + 1, "wall_ms": t, "draws": 200})
    rep = {
        "elapsed_ms": elapsed_ms, "present_samples_total": len(samples), "present_samples": samples,
        "frame_breakdown": {
            "window_ms": 5000,
            "phases": [phase("all", light + heavy, 10.0, 3.0, 1.0, split),
                       phase("draws_1_9", light, 1.0, 1.0, 0.5, split),
                       phase("draws_100_999", heavy, executor, 12.0, 6.0, split)],
            "windows": [dict(phase("t0", 50, 2.0, 1.0, 0.5), name="t0"), dict(phase("t5000", 50, 4.0, 3.0, 1.5), name="t5000"),
                        dict(phase("t10000", 50, 100.0, 9.0, 9.0), name="t10000")],
        },
        "native_executor": {"device_errors": root + cascade, "device_lost": 0,
                            "device_error_kinds": {"total": root + cascade, "root_total": root, "cascade_total": cascade}},
        "gpu_work": {"flush_precollect_ns": 20_000_000},
    }
    if lock is not None:
        rep["boot_lock"] = {"enabled": lock, "waited_s": 0.0}
    return rep


def write_run(root, name, rep, mtime=None):
    d = Path(root) / name
    d.mkdir(parents=True)
    f = d / "boot-report.json"
    f.write_text(json.dumps(rep), encoding="utf-8")
    if mtime is not None:
        os.utime(f, (mtime, mtime))
    return d


class BootCompareTests(unittest.TestCase):
    def test_parse_draws(self):
        self.assertEqual(bc.parse_draws("100-999"), (100, 999))
        self.assertEqual(bc.parse_draws("1000-inf")[0], 1000)
        for bad in ("100", "9-1", "a-b"):
            with self.assertRaises(ValueError):
                bc.parse_draws(bad)

    def test_frame_ms_filters_by_draws_and_cutoff(self):
        rep = report()
        self.assertEqual(bc.frame_ms(rep, 100, 999, None), [100.0] * 10)
        self.assertEqual(bc.frame_ms(rep, 1, 9, None), [10.0] * 3)
        # cutoff at wall_ms 1230: only the first two heavy frames fit
        self.assertEqual(bc.frame_ms(rep, 100, 999, 1230), [100.0, 100.0])

    def test_frame_ms_none_without_dense_samples(self):
        rep = report()
        rep["present_samples_total"] = 1000  # browser style: sparse samples
        self.assertIsNone(bc.frame_ms(rep, 100, 999, None))
        self.assertIsNone(bc.frame_ms({}, 100, 999, None))

    def test_breakdown_phase_whole_run(self):
        bd, basis = bc.breakdown(report(executor=48.0), 100, 999, None)
        self.assertEqual(basis, "draws_100_999, whole run")
        self.assertEqual(bd["executor"], 48.0)
        self.assertEqual(bd["flush"], 12.0)
        self.assertEqual(bd["gpu"], 6.0)
        self.assertEqual(bd["split_encode"], 24.0)

    def test_breakdown_falls_back_to_all_without_bucket(self):
        bd, basis = bc.breakdown(report(), 10, 99, None)
        self.assertEqual(basis, "all draws, whole run")
        self.assertEqual(bd["executor"], 10.0)

    def test_breakdown_windows_inside_cutoff(self):
        bd, basis = bc.breakdown(report(), 100, 999, 10000)  # t0 and t5000 end inside 10 s, t10000 does not
        self.assertAlmostEqual(bd["executor"], 3.0)
        self.assertAlmostEqual(bd["flush"], 2.0)
        self.assertIn("windows to 10s", basis)
        self.assertEqual(bc.breakdown(report(), 100, 999, 3000)[0], {})

    def test_breakdown_old_report_has_no_split(self):
        bd, _ = bc.breakdown(report(split=False), 100, 999, None)
        self.assertNotIn("split_encode", bd)
        self.assertIn("executor", bd)

    def test_error_split(self):
        self.assertEqual(bc.error_split(report(root=7, cascade=4)), (7.0, 4.0, 0.0))
        old = {"native_executor": {"device_errors": 9, "device_lost": 1}}
        self.assertEqual(bc.error_split(old), (9.0, None, 1.0))

    def test_overlap_and_lock_flag_suspect(self):
        with tempfile.TemporaryDirectory() as tmp:
            end = 2_000_000_000
            a = write_run(tmp, "a", report(elapsed_ms=60000), end)
            b = write_run(tmp, "b", report(elapsed_ms=60000), end + 30)       # starts 30 s before a ended
            c = write_run(tmp, "c", report(elapsed_ms=60000), end + 1000)     # well apart
            d = write_run(tmp, "d", report(elapsed_ms=60000, lock=False), end + 5000)
            runs = [(p.name, bc.report_file(p), bc.bs.load(p)) for p in (a, b, c, d)]
            res = {r["label"]: r for r in bc.analyze(runs, 100, 999, None)}
        self.assertEqual(res["a"]["suspect"], ["overlaps b"])
        self.assertEqual(res["b"]["suspect"], ["overlaps a"])
        self.assertEqual(res["c"]["suspect"], [])
        self.assertEqual(res["d"]["suspect"], ["boot lock off"])

    def test_cli_table_and_length_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = write_run(tmp, "short", report(step_ms=100, elapsed_ms=60000), 2_000_000_000)
            b = write_run(tmp, "long", report(step_ms=200, elapsed_ms=600000, root=1, cascade=0), 2_000_001_000)
            runs = [(p.name, bc.report_file(p), bc.bs.load(p)) for p in (a, b)]
            text = bc.render(bc.analyze(runs, 100, 999, None), 100, 999, None)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(bc.main([str(a), str(b), "--first-seconds", "5"]), 0)
            self.assertIn("span: draws 100-999, first 5 s", out.getvalue())
        rows = {line.split("  ")[0].strip(): line for line in text.splitlines()}
        self.assertIn("100.0", rows["mean ms/frame"])
        self.assertIn("200.0", rows["mean ms/frame"])
        self.assertIn("ok", rows["verdict"])
        self.assertIn("--first-seconds 60", text)

    def test_main_rejects_bad_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = write_run(tmp, "a", report())
            b = write_run(tmp, "b", report())
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(bc.main([str(a), str(b), "--draws", "x"]), 2)
                self.assertEqual(bc.main([str(a), str(Path(tmp) / "missing")]), 2)
                with self.assertRaises(SystemExit):
                    bc.main([str(a)])


if __name__ == "__main__":
    unittest.main()
