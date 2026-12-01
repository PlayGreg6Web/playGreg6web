import contextlib
import io
import random
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import boot_ab as ab  # noqa: E402
import boot_ab_stats as st  # noqa: E402
from test_boot_ab import fake_report  # noqa: E402
from test_boot_compare import write_run  # noqa: E402

N = 800
RES = 300  # bootstrap resamples: enough for a unit test


def series(ms, lead=3, wall0=1000.0, draws=200):
    """present_samples: `lead` light presents, then one heavy present per entry of `ms` (the ms before it)."""
    samples, t = [{"index": 0, "wall_ms": wall0, "draws": 0}], wall0
    for i in range(lead):
        t += 10
        samples.append({"index": i + 1, "wall_ms": t, "draws": 5})
    for i, m in enumerate(ms):
        t += m
        samples.append({"index": lead + i + 1, "wall_ms": t, "draws": draws})
    return samples


def pass_row(h, ms, passes=100, max_ms=1.0, kind="compute"):
    return {"hash": h, "kind": kind, "passes": passes, "total_ns": ms * 1e6, "max_ns": max_ms * 1e6}


def rep(ms, lead=3, passes=None, **kw):
    """A boot report whose heavy frames take `ms`; `passes`: {hash: total ms over the run} for gpu_time.top."""
    samples = series(ms, lead, **kw)
    r = {"present_samples": samples, "present_samples_total": len(samples), "elapsed_ms": 60000}
    if passes is not None:
        r["gpu_time"] = {"frames_measured": len(samples), "top": [pass_row(h, v) for h, v in passes.items()],
                         "other": {"passes": 0, "total_ns": 0}}
    return r


def noisy(base, n=N, seed=1, sigma=8.0):
    rng = random.Random(seed)
    return [max(1.0, rng.gauss(base, sigma)) for _ in range(n)]


def robust(ctl, cand, **kw):
    return st.robust({"control": [(f"c{i}", r) for i, r in enumerate(ctl)], "candidate": [(f"k{i}", r) for i, r in enumerate(cand)]},
                     100, 999, None, resamples=RES, **kw)


class FramesTests(unittest.TestCase):
    def test_frames_are_numbered_from_the_first_heavy_present(self):
        f = st.run_frames("r", rep([50.0, 60.0, 70.0], lead=4), 100, 999, None)
        self.assertEqual(f.frames, [(0, 50.0), (1, 60.0), (2, 70.0)])
        self.assertEqual(f.last, 2)

    def test_no_heavy_present_or_sparse_samples_have_no_series(self):
        self.assertIsNone(st.run_frames("r", rep([5.0], lead=2), 1000, 2000, None))
        sparse = rep(noisy(50, 20))
        sparse["present_samples_total"] = 1000  # browser style
        self.assertIsNone(st.run_frames("r", sparse, 100, 999, None))

    def test_first_seconds_cuts_the_series(self):
        full = st.run_frames("r", rep([100.0] * 50), 100, 999, None)
        cut = st.run_frames("r", rep([100.0] * 50), 100, 999, 1000 + 30 + 100 * 10)
        self.assertEqual(len(full.frames), 50)
        self.assertEqual(len(cut.frames), 10)


class DistributionTests(unittest.TestCase):
    def test_a_clear_difference_is_conclusive_with_a_ci_off_zero(self):
        res = robust([rep(noisy(100, seed=1))], [rep(noisy(80, seed=2))])
        med = res.stats[0]
        self.assertTrue(res.ok)
        self.assertAlmostEqual(med["diff"], -20, delta=3)
        self.assertLess(med["ci"][1], 0)
        self.assertFalse(med["crosses_zero"])
        self.assertEqual(res.reasons, [], res.reasons)
        self.assertTrue(res.conclusive)
        self.assertIn("faster", st.verdict_line(res))

    def test_the_same_distribution_is_inconclusive_because_the_ci_crosses_zero(self):
        res = robust([rep(noisy(100, seed=1))], [rep(noisy(100, seed=2))])
        self.assertTrue(res.stats[0]["crosses_zero"])
        self.assertTrue(any("crosses 0" in r for r in res.reasons), res.reasons)
        self.assertTrue(st.verdict_line(res).startswith("INCONCLUSIVE"))

    def test_median_p90_and_mean_are_reported(self):
        res = robust([rep([100.0] * 100 + [300.0] * 100)], [rep([100.0] * 100 + [300.0] * 100)], warmup=0, block=30)
        self.assertEqual([s["stat"] for s in res.stats], ["median", "p90", "mean"])
        self.assertAlmostEqual(res.stats[2]["ctl"], 200.0)
        self.assertAlmostEqual(res.stats[1]["ctl"], 300.0)

    def test_result_is_deterministic(self):
        a = robust([rep(noisy(100, seed=1))], [rep(noisy(90, seed=2))])
        b = robust([rep(noisy(100, seed=1))], [rep(noisy(90, seed=2))])
        self.assertEqual(a.stats, b.stats)

    def test_warmup_frames_are_skipped(self):
        slow_start = [900.0] * 100 + noisy(100, seed=3)
        res = robust([rep(slow_start)], [rep([100.0] * 100 + noisy(100, seed=3))], warmup=120)
        self.assertAlmostEqual(res.stats[0]["diff"], 0.0, delta=1.0)

    def test_runs_are_aligned_by_game_phase_not_by_present_index(self):
        body = noisy(100, seed=4)
        res = robust([rep(body, lead=3)], [rep(body, lead=900)])  # the candidate sat in a long light phase first
        self.assertAlmostEqual(res.stats[0]["diff"], 0.0, delta=0.01)

    def test_the_window_ends_with_the_shortest_run(self):
        res = robust([rep(noisy(100, 600, seed=1))], [rep(noisy(100, 300, seed=2))])
        self.assertLessEqual(res.window[1], 300)
        self.assertEqual(res.n["control"], res.n["candidate"])

    def test_too_few_frames_gives_no_verdict(self):
        res = robust([rep(noisy(100, 100, seed=1))], [rep(noisy(100, 100, seed=2))])
        self.assertFalse(res.ok)
        self.assertEqual(st.verdict_line(res), "")
        self.assertIn("not available", st.render(res)[0])

    def test_a_run_without_a_series_gives_no_verdict(self):
        sparse = rep(noisy(100, seed=1))
        sparse["present_samples_total"] = 10 ** 6
        res = robust([sparse], [rep(noisy(90, seed=2))])
        self.assertFalse(res.ok)
        self.assertIn("control", res.note)


class DominanceTests(unittest.TestCase):
    def jitter(self, base, seed):
        return [base + x for x in noisy(0, seed=seed, sigma=1.0)]

    def test_one_frame_range_that_carries_the_difference_is_inconclusive_even_with_a_ci_off_zero(self):
        ctl = self.jitter(100, 1)
        cand = self.jitter(97, 2)
        for i in range(330, 380):  # a 50-frame stall on the candidate: well inside one tenth of the window, huge
            cand[i] += 600.0
        res = robust([rep(ctl)], [rep(cand)])
        self.assertFalse(res.stats[0]["crosses_zero"])
        self.assertEqual(res.stats[0]["diff"] < 0, True)
        self.assertGreater(res.ranges["share"], 0.5)
        self.assertTrue(any("one frame range dominates" in r for r in res.reasons), res.reasons)
        self.assertLessEqual(res.ranges["from"], 330)
        self.assertGreater(res.ranges["to"], 380)

    def test_an_even_difference_has_no_dominating_range(self):
        res = robust([rep(self.jitter(100, 1))], [rep(self.jitter(90, 2))])
        self.assertLess(res.ranges["share"], 0.5)
        self.assertFalse(any("range" in r for r in res.reasons), res.reasons)

    def test_one_pass_carrying_the_gpu_difference_is_named_and_inconclusive(self):
        ctl = rep(self.jitter(100, 1), passes={"0xaaa": 5000.0, "0xbbb": 2000.0, "0xccc": 1000.0})
        cand = rep(self.jitter(90, 2), passes={"0xaaa": 5000.0, "0xbbb": 2000.0, "0xccc": 20000.0})
        res = robust([ctl], [cand])
        self.assertEqual(res.passes["pass"], "0xccc (compute)")
        self.assertGreater(res.passes["share"], 0.9)
        self.assertGreater(res.passes["delta_ms"], 0)
        why = [r for r in res.reasons if "one pass dominates" in r]
        self.assertTrue(why and "0xccc" in why[0], res.reasons)
        self.assertIn("0xccc", "\n".join(st.render(res)))

    def test_a_large_effect_from_the_targeted_pass_stays_conclusive(self):
        ctl = rep(self.jitter(100, 1), passes={"0xaaa": 5000.0, "0xbbb": 2000.0, "0xccc": 1000.0})
        cand = rep(self.jitter(390, 2), passes={"0xaaa": 5000.0, "0xbbb": 2000.0, "0xccc": 290000.0})
        res = robust([ctl], [cand])
        self.assertGreater(res.passes["share"], 0.9)
        self.assertEqual(res.reasons, [])

    def test_spread_over_many_passes_is_not_dominated(self):
        names = [f"0x{i:03x}" for i in range(10)]
        ctl = rep(self.jitter(100, 1), passes={n: 1000.0 for n in names})
        cand = rep(self.jitter(90, 2), passes={n: 1500.0 for n in names})
        res = robust([ctl], [cand])
        self.assertAlmostEqual(res.passes["share"], 0.1)
        self.assertFalse(any("one pass" in r for r in res.reasons), res.reasons)

    def test_pass_check_needs_gpu_time_on_both_sides_and_a_real_difference(self):
        self.assertIsNone(st.pass_deltas([rep([1.0] * 5)], [rep([1.0] * 5, passes={"0xaaa": 10.0})]))
        same = rep([1.0] * 5, passes={"0xaaa": 10.0})
        self.assertIsNone(st.pass_deltas([same], [same]))

    def test_tiny_gpu_differences_do_not_flag_a_pass(self):
        ctl = rep(self.jitter(100, 1), passes={"0xaaa": 1000.0, "0xbbb": 1000.0})
        cand = rep(self.jitter(90, 2), passes={"0xaaa": 1000.0, "0xbbb": 1000.0 + 5.0})
        res = robust([ctl], [cand])
        self.assertGreater(res.passes["share"], 0.5)
        self.assertFalse(any("one pass" in r for r in res.reasons), res.reasons)


class RepeatTests(unittest.TestCase):
    def test_run_to_run_spread_as_large_as_the_difference_is_inconclusive(self):
        ctl = [rep(noisy(100, seed=1, sigma=2)), rep(noisy(130, seed=2, sigma=2))]
        cand = [rep(noisy(115, seed=3, sigma=2)), rep(noisy(116, seed=4, sigma=2))]
        res = robust(ctl, cand)
        self.assertEqual(res.runs, {"control": 2, "candidate": 2})
        self.assertGreater(res.spread["control"], 25)
        self.assertTrue(any("control run-to-run median spread" in r for r in res.reasons), res.reasons)

    def test_repeats_that_agree_keep_a_clear_difference_conclusive(self):
        res = robust([rep(noisy(100, seed=1)), rep(noisy(101, seed=2))], [rep(noisy(80, seed=3)), rep(noisy(79, seed=4))])
        self.assertTrue(res.conclusive, res.reasons)
        self.assertNotIn("n=1", "\n".join(st.render(res)))

    def test_single_runs_are_noted(self):
        res = robust([rep(noisy(100, seed=1))], [rep(noisy(80, seed=2))])
        self.assertIn("n=1 run on a side", "\n".join(st.render(res)))


class RenderTests(unittest.TestCase):
    def test_host_busy_sides_are_warned_about(self):
        res = robust([rep(noisy(100, seed=1))], [rep(noisy(80, seed=2))])
        text = "\n".join(st.render(res, {"control": [], "candidate": ["t-candidate-1: host loaded (cl.exe)"]}))
        self.assertIn("WARNING: candidate side HOST BUSY", text)
        self.assertNotIn("WARNING: control", text)

    def test_table_has_the_ci_and_a_result_per_stat(self):
        text = "\n".join(st.render(robust([rep(noisy(100, seed=1))], [rep(noisy(80, seed=2))])))
        for needle in ("median", "p90", "mean", "95% CI", "candidate faster", "top frame range"):
            self.assertIn(needle, text)


class BootAbIntegrationTests(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()

    def compare(self, ctl, cand, extra=()):
        for name, r, when in (("c1", ctl, 1_000_000), ("k1", cand, 1_000_200)):  # 60 s runs that do not overlap
            write_run(self.d, name, r, when)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = ab.main(["--control-run", str(self.d / "c1"), "--candidate-run", str(self.d / "k1"), "--resamples", str(RES), *extra],
                         env={"PG6_BOOT_LOCK_DIR": str(self.d / "lock")})
        return rc, out.getvalue()

    def full(self, ms, seed_passes=None, **kw):
        r = fake_report(**kw)
        r.update(rep(ms, passes=seed_passes))
        return r

    def test_a_clear_win_prints_the_distribution_and_a_conclusive_verdict(self):
        rc, out = self.compare(self.full(noisy(100, seed=1)), self.full(noisy(80, seed=2)))
        self.assertEqual(rc, 0, out)
        self.assertIn("95% CI", out)
        self.assertIn("host busy, control: no (0 of 1 runs)", out)
        self.assertIn("host busy, candidate: no (0 of 1 runs)", out)
        self.assertRegex(out, r"verdict: candidate median -\d")

    def test_noise_prints_inconclusive_and_still_exits_zero(self):
        rc, out = self.compare(self.full(noisy(100, seed=1)), self.full(noisy(100, seed=2)))
        self.assertEqual(rc, 0, out)
        self.assertIn("verdict: INCONCLUSIVE", out)

    def test_a_busy_side_is_named_and_exits_one(self):
        busy = self.full(noisy(80, seed=2), p90=9.0)
        rc, out = self.compare(self.full(noisy(100, seed=1)), busy)
        self.assertEqual(rc, 1, out)
        self.assertIn("host busy, candidate: YES in 1 of 1 runs", out)
        self.assertIn("warning: candidate ran on a busy host", out)
        self.assertIn("WARNING: candidate side HOST BUSY", out)
        self.assertIn("HOST BUSY in 1 of 2 runs (candidate)", out)

    def test_reports_without_a_frame_series_still_compare(self):
        rc, out = self.compare(fake_report(step_ms=100), fake_report(step_ms=80))
        self.assertEqual(rc, 0, out)
        self.assertIn("robust verdict: not available", out)
        self.assertIn("verdict: ok", out)


if __name__ == "__main__":
    unittest.main()
