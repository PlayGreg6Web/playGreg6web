import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import boot_ab as ab  # noqa: E402
import boot_compare as bc  # noqa: E402
import boot_summary as bs  # noqa: E402
import compare_boot_reports as cbr  # noqa: E402
import host_load as hl  # noqa: E402


def report(tls=340, first_present=3000, buckets=None):
    r = {"milestones": [{"milestone": "TLS_INIT", "elapsed_ms": tls}, {"milestone": "FIRST_PRESENT", "elapsed_ms": first_present}]}
    if buckets is not None:
        keys = bs._BUCKET_KEYS
        r["guest_sleep"] = {"count": sum(buckets), "max_overshoot_ms": 40.0,
                            "overshoot_ms_buckets": dict(zip(keys, buckets + [0] * (len(keys) - len(buckets))))}
    return r


class VerdictTests(unittest.TestCase):
    def test_clean_boot(self):
        v = hl.verdict(report(400, 4000, [90, 5, 3, 2]))
        self.assertFalse(v["host_loaded"])
        self.assertEqual(v["reasons"], [])

    def test_slow_tls_init(self):
        v = hl.verdict(report(tls=1250))
        self.assertTrue(v["host_loaded"])
        self.assertIn("TLS_INIT 1250 ms", v["reasons"][0])

    def test_slow_first_present_and_threshold_edge(self):
        self.assertTrue(hl.verdict(report(first_present=12000))["host_loaded"])
        self.assertFalse(hl.verdict(report(first_present=6000))["host_loaded"])  # exactly 2x is not over
        self.assertTrue(hl.verdict(report(first_present=6001))["host_loaded"])

    def test_first_present_block_is_a_fallback_for_the_milestone(self):
        r = {"first_present": {"elapsed_ms": 12000}}
        self.assertTrue(hl.verdict(r)["host_loaded"])

    def test_sleep_overshoot_p90(self):
        self.assertFalse(hl.verdict(report(buckets=[80, 10, 10]))["host_loaded"])  # p90 in the <2 ms bucket
        v = hl.verdict(report(buckets=[50, 10, 10, 10, 10, 10]))                  # p90 in the <8 ms bucket
        self.assertTrue(v["host_loaded"])
        self.assertIn("guest_sleep overshoot p90", v["reasons"][0])

    def test_limits_are_configurable(self):
        r = report(tls=500)
        self.assertFalse(hl.verdict(r)["host_loaded"])
        self.assertTrue(hl.verdict(r, tls_ref_ms=200)["host_loaded"])
        self.assertFalse(hl.verdict(report(first_present=12000), factor=5)["host_loaded"])

    def test_missing_fields_are_not_loaded(self):
        self.assertFalse(hl.verdict({})["host_loaded"])
        self.assertFalse(hl.verdict({"guest_sleep": {"count": 0}})["host_loaded"])

    def test_annotate_and_warning(self):
        r = report(tls=1300)
        start = {"cpu_pct": 87.0, "build_processes": {"cl.exe": 4, "ninja.exe": 1}, "build_process_count": 5}
        hl.annotate(r, start)
        self.assertIs(r["host_loaded"], True)
        self.assertEqual(r["host_load"]["start"], start)
        text = "\n".join(hl.warning_lines(r))
        self.assertIn("WARNING", text)
        self.assertIn("CPU 87% at start", text)
        self.assertIn("cl.exe x4", text)
        clean = report()
        hl.annotate(clean, {})
        self.assertFalse(clean["host_loaded"])
        self.assertEqual(hl.warning_lines(clean), [])

    def test_count_build_processes(self):
        names = ["cl.exe", "CL.exe".lower(), "ninja.exe", "chrome.exe", "rustc", "cargo.exe"]
        self.assertEqual(hl.count_build_processes(names), {"cl.exe": 2, "ninja.exe": 1, "rustc.exe": 1, "cargo.exe": 1})
        self.assertEqual(hl.count_build_processes(None), {})

    def test_sample_never_raises_and_has_the_fields(self):
        s = hl.sample()
        self.assertEqual(set(s), {"cpu_pct", "build_processes", "build_process_count", "cpus"})
        self.assertIsInstance(s["build_processes"], dict)


class ConsumerTests(unittest.TestCase):
    def loaded(self):
        r = report(tls=1300)
        hl.annotate(r, {"cpu_pct": 90.0})
        return r

    def test_summary_line(self):
        self.assertIn("WARNING host loaded: TLS_INIT 1300 ms", "\n".join(bs.summarize(self.loaded()).splitlines()))
        ok = report()
        hl.annotate(ok, {"cpu_pct": 5.0})
        self.assertIn("host load: ok (CPU 5% at start)", bs.summarize(ok))

    def test_boot_compare_marks_suspect(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = []
            for name, rep in (("loaded", self.loaded()), ("clean", report())):
                d = Path(tmp) / name
                d.mkdir()
                (d / "boot-report.json").write_text(json.dumps(rep), encoding="utf-8")
                runs.append((name, d / "boot-report.json", bs.load(d)))
            res = {r["label"]: r for r in bc.analyze(runs, 100, 999, None)}
        self.assertEqual(len(res["loaded"]["suspect"]), 1)
        self.assertTrue(res["loaded"]["suspect"][0].startswith("host loaded (TLS_INIT"))
        self.assertEqual(res["clean"]["suspect"], [])

    def test_compare_boot_reports_warns_per_side(self):
        c = cbr.compare(report(), self.loaded(), cbr.Tolerances())
        self.assertEqual(len(c.warnings), 1)
        self.assertTrue(c.warnings[0].startswith("run B ran on a loaded host"))
        self.assertEqual(cbr.compare(report(), report(), cbr.Tolerances()).warnings, [])


class BootAbTests(unittest.TestCase):
    def test_host_loaded_run_is_busy_once(self):
        import types
        res = types.SimpleNamespace(foreign=[])
        loaded = report(tls=1300, buckets=[50, 10, 10, 10, 10, 10])
        hl.annotate(loaded, {})
        entry = {"suspect": ["host loaded (" + "; ".join(loaded["host_load"]["reasons"]) + ")"]}
        reasons = ab.busy_reasons(res, entry, ab.sleep_stats(loaded), 2.0)
        self.assertEqual(len(reasons), 1)
        self.assertTrue(reasons[0].startswith("host loaded (TLS_INIT"))
        self.assertEqual(len(ab.busy_reasons(res, {"suspect": []}, ab.sleep_stats(loaded), 2.0)), 1)  # old report: its own p90 check


class RunnerIntegrationTests(unittest.TestCase):
    def test_boot_report_carries_the_verdict(self):
        import test_run_native_boot as t
        with tempfile.TemporaryDirectory() as tmp:
            fx = t.Fixture(Path(tmp))
            code, out, _err, _calls = fx.run("--name", "hl", "--host-load-tls-ref-ms", "0.1")
            self.assertEqual(code, 0, out)
            rep = json.loads(next(Path(tmp).rglob("boot-report.json")).read_text(encoding="utf-8"))
        self.assertIn("host_loaded", rep)
        self.assertIn("host_load", rep)


if __name__ == "__main__":
    unittest.main()
