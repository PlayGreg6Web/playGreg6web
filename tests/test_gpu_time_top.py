"""Tests for tools/gpu_time_top.py (synthetic boot reports only)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import gpu_time_top as g  # noqa: E402


class GpuTimeTop(unittest.TestCase):
    def test_missing_section(self):
        s = g.summarize({})
        self.assertFalse(s["available"])
        self.assertIn("no gpu_time", g.render(s))

    def test_unavailable_reports_reason_not_numbers(self):
        s = g.summarize({"gpu_time": {"available": False, "support": "unavailable", "reason": "no timestamp-query"}})
        self.assertEqual(g.render(s), "GPU time unavailable: no timestamp-query\n")

    def test_top_sorted_and_share(self):
        rep = {"gpu_time": {"available": True, "total_ns": 2_000_000, "frames_measured": 3, "other": {"passes": 0, "total_ns": 0},
                            "top": [{"hash": "0xa", "kind": "render", "passes": 2, "total_ns": 500_000, "max_ns": 400_000},
                                    {"hash": "0xb", "kind": "compute", "passes": 1, "total_ns": 1_500_000, "max_ns": 1_500_000}]}}
        s = g.summarize(rep, top=1)
        self.assertEqual([r["hash"] for r in s["rows"]], ["0xb"])
        self.assertAlmostEqual(s["rows"][0]["share"], 0.75)
        self.assertAlmostEqual(s["rows"][0]["total_ms"], 1.5)
        self.assertIn("0xb", g.render(s))

    def test_by_max_ranks_the_longest_pass(self):
        rep = {"gpu_time": {"available": True, "per_dispatch": True, "total_ns": 2_000_000, "other": {"passes": 0, "total_ns": 0},
                            "top": [{"hash": "0xb", "kind": "compute", "passes": 1000, "total_ns": 1_500_000, "max_ns": 9_000},
                                    {"hash": "0xa", "kind": "compute", "passes": 2, "total_ns": 500_000, "max_ns": 400_000}],
                            "top_by_max": [{"hash": "0xa", "kind": "compute", "passes": 2, "total_ns": 500_000, "max_ns": 400_000},
                                           {"hash": "0xb", "kind": "compute", "passes": 1000, "total_ns": 1_500_000, "max_ns": 9_000}]}}
        s = g.summarize(rep, top=1, by="max")
        self.assertEqual([r["hash"] for r in s["rows"]], ["0xa"])
        self.assertAlmostEqual(s["rows"][0]["max_ms"], 0.4)
        self.assertEqual(g.summarize(rep, top=1)["rows"][0]["hash"], "0xb")
        self.assertIn("per-dispatch run", g.render(s))

    def test_helpers_split(self):
        rep = {"gpu_time": {"available": True, "total_ns": 4_000_000, "other": {"passes": 0, "total_ns": 0},
                            "top": [{"hash": "0xa", "kind": "render", "passes": 2, "total_ns": 3_000_000, "max_ns": 400_000}],
                            "helpers": [{"name": "depth_twin", "passes": 10, "total_ns": 800_000, "max_ns": 100_000},
                                        {"name": "readback_copy", "passes": 4, "total_ns": 200_000, "max_ns": 100_000}]}}
        s = g.summarize(rep)
        self.assertEqual([h["name"] for h in s["helpers"]], ["depth_twin", "readback_copy"])
        self.assertAlmostEqual(s["helpers_ms"], 1.0)
        self.assertAlmostEqual(s["helpers"][0]["share"], 0.2)
        self.assertIn("25.0% of the GPU time is ours", g.render(s))

    def test_phase_helper_deltas(self):
        def snap(t_ms, presents, total, h_ns, h_n):
            return {"t_ms": t_ms, "presents": presents, "gpu_time": {"available": True, "total_ns": total, "top": [],
                    "helpers": [{"name": "depth_twin", "passes": h_n, "total_ns": h_ns}]}}
        rows = g.load_log("\n".join(__import__("json").dumps(d) for d in [
            snap(1000, 10, 1_000_000, 100_000, 10), snap(2000, 30, 5_000_000, 1_100_000, 50)]) + "\n")
        p = g.phase(rows, 1, 2)
        self.assertAlmostEqual(p["helpers"][0]["ms_per_frame"], 0.05)
        self.assertAlmostEqual(p["helpers"][0]["count_per_frame"], 2.0)
        self.assertAlmostEqual(p["helpers_share"], 0.25)

    def test_phase_deltas(self):
        def snap(t_ms, presents, total, a_ns, a_n, b_ns, b_n):
            return {"t_ms": t_ms, "presents": presents, "gpu_time": {"available": True, "total_ns": total, "top": [
                {"hash": "0xa", "kind": "render", "passes": a_n, "total_ns": a_ns},
                {"hash": "0xb", "kind": "compute", "passes": b_n, "total_ns": b_ns}]}}
        rows = g.load_log("\n".join(__import__("json").dumps(d) for d in [
            snap(1000, 10, 1_000_000, 600_000, 6, 400_000, 4),
            snap(2000, 30, 5_000_000, 1_600_000, 16, 3_400_000, 24)]) + "\n{broken")
        p = g.phase(rows, 1, 2, top=5)
        self.assertEqual(p["presents"], 20)
        self.assertAlmostEqual(p["total_ms"], 4.0)
        self.assertAlmostEqual(p["gpu_ms_per_frame"], 0.2)
        self.assertEqual([r["hash"] for r in p["rows"]], ["0xb", "0xa"])
        self.assertAlmostEqual(p["rows"][0]["share"], 0.75)
        self.assertTrue(p["dominant"])
        self.assertIn("one shader", g.render_phase("x", p))
        self.assertFalse(g.phase(rows, 0.5, 0.9)["available"])


if __name__ == "__main__":
    unittest.main()
