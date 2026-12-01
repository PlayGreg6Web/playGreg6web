import json
import os
import sys
import tempfile
import time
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


def snap(t, procs, parents=None, sys_times=None):
    """A fake host snapshot: procs is {(pid, created): (name, cpu seconds)}; parents {pid: ppid}."""
    return {"t": t, "sys": sys_times, "parents": parents or {},
            "procs": {k: (n, int(c * 1e7)) for k, (n, c) in procs.items()}}


def window(snaps, own=(100,), cpus=8):
    it = iter(snaps)
    w = hl.LoadWindow(set(own), snapshot=lambda: next(it), cpus=cpus)
    w.start(background=False)
    for _ in snaps[1:]:
        w.poll()
    return w.summary()


MSB = (500, 1)
IDLE = {(100, 1): ("python.exe", 0.0), (500, 1): ("msbuild.exe", 2.0), (501, 1): ("msbuild.exe", 2.0)}


class WindowTests(unittest.TestCase):
    def test_idle_build_processes_use_no_cpu_and_do_not_flag(self):
        later = {k: (n, c + (30.0 if k[0] == 100 else 0.01)) for k, (n, c) in IDLE.items()}  # only the boot's own process ran
        w = window([snap(0, IDLE), snap(30, later)])
        self.assertLess(w["other_cores"], 0.01)
        v = hl.verdict(report(buckets=[95, 5]), {"build_processes": {"msbuild.exe": 2}, "build_process_count": 2}, w)
        self.assertFalse(v["host_loaded"])
        self.assertEqual(v["reasons"], [])
        self.assertIn("msbuild.exe x2", hl.start_text(v["start"]))  # still listed, as info

    def test_busy_compiler_flags_with_top_consumers(self):
        first = {(100, 1): ("python.exe", 0.0), (600, 1): ("cl.exe", 10.0), (601, 1): ("cl.exe", 5.0), (700, 1): ("chrome.exe", 1.0)}
        last = {(100, 1): ("python.exe", 1.0), (600, 1): ("cl.exe", 70.0), (601, 1): ("cl.exe", 35.0), (700, 1): ("chrome.exe", 4.0)}
        w = window([snap(0, first), snap(30, {**last, (600, 1): ("cl.exe", 40.0)}), snap(60, last)])
        self.assertEqual(w["duration_s"], 60.0)
        self.assertAlmostEqual(w["other_cores"], 1.55, places=2)  # (60 + 30 + 3) / 60 s
        self.assertEqual([t["name"] for t in w["top"]], ["cl.exe", "chrome.exe"])
        self.assertEqual(w["top"][0]["count"], 2)
        self.assertAlmostEqual(w["top"][0]["cores"], 1.5, places=2)
        v = hl.verdict(report(buckets=[95, 5]), None, w)
        self.assertTrue(v["host_loaded"])
        self.assertIn("other processes used 1.6 cores on average", v["reasons"][0])
        self.assertIn("top: cl.exe 1.50 (x2), chrome.exe 0.05", v["reasons"][0])
        self.assertEqual(v["window"], w)

    def test_own_process_tree_is_not_counted(self):
        first = {(100, 1): ("python.exe", 0.0), (200, 1): ("playgta6_boot.exe", 0.0), (300, 1): ("pg6_native_exec.exe", 0.0)}
        last = {(100, 1): ("python.exe", 1.0), (200, 1): ("playgta6_boot.exe", 120.0), (300, 1): ("pg6_native_exec.exe", 60.0)}
        parents = {200: 100, 300: 200}
        w = window([snap(0, first, parents), snap(60, last, parents)])
        self.assertEqual(w["other_cores"], 0.0)
        self.assertEqual(w["top"], [])
        self.assertFalse(hl.verdict({}, None, w)["host_loaded"])
        # the same load from a process outside the tree counts
        w2 = window([snap(0, first, {200: 100}), snap(60, last, {200: 100})])  # 300 is no descendant here
        self.assertEqual(w2["top"][0]["name"], "pg6_native_exec.exe")

    def test_process_started_and_gone_during_the_window_counts_what_it_used(self):
        a = {(100, 1): ("python.exe", 0.0)}
        b = {(100, 1): ("python.exe", 0.0), (800, 5): ("rustc.exe", 90.0)}
        c = {(100, 1): ("python.exe", 0.0)}  # rustc exited before the last sample: its last seen value stands
        w = window([snap(0, a), snap(30, b), snap(60, c)])
        self.assertAlmostEqual(w["other_cores"], 1.5, places=2)
        self.assertAlmostEqual(w["peak_other_cores"], 0.0, places=2)  # unseen in two consecutive samples: not in the peak

    def test_percent_of_cores_limit_flags_on_a_small_machine(self):
        first = {(100, 1): ("python.exe", 0.0), (900, 1): ("tool.exe", 0.0)}
        last = {(100, 1): ("python.exe", 0.0), (900, 1): ("tool.exe", 40.0)}  # 0.67 cores of 4 = 16.7%
        w = window([snap(0, first), snap(60, last)], cpus=4)
        self.assertFalse(hl.verdict({}, None, w, other_pct=20.0)["host_loaded"])
        self.assertTrue(hl.verdict({}, None, w)["host_loaded"])
        self.assertFalse(hl.verdict({}, None, w, other_pct=50.0)["host_loaded"])
        w8 = window([snap(0, first), snap(60, last)], cpus=16)  # 4.2% and 0.67 cores: below both limits
        self.assertFalse(hl.verdict({}, None, w8)["host_loaded"])

    def test_pid_reuse_does_not_mix_processes(self):
        a = {(100, 1): ("python.exe", 0.0), (900, 1): ("old.exe", 500.0)}
        b = {(100, 1): ("python.exe", 0.0), (900, 2): ("new.exe", 3.0)}  # same pid, new creation time
        w = window([snap(0, a), snap(60, b)])
        self.assertEqual([t["name"] for t in w["top"]], ["new.exe"])

    def test_short_or_empty_window_says_nothing(self):
        w = window([snap(0, IDLE), snap(0.2, IDLE)])
        self.assertIsNone(w["other_cores"])
        self.assertFalse(hl.verdict({}, None, w)["host_loaded"])
        empty = window([snap(0, {}), snap(60, {})])
        self.assertIsNone(empty["other_cores"])

    def test_overall_cpu_pct_from_system_times(self):
        w = window([snap(0, IDLE, sys_times=(100, 1000)), snap(10, IDLE, sys_times=(400, 2000))])
        self.assertEqual(w["overall_cpu_pct"], 30.0)

    def test_real_snapshot_never_raises_and_sees_this_process(self):
        s = hl.process_snapshot()
        self.assertEqual(set(s), {"t", "sys", "procs", "parents"})
        if s["procs"]:
            self.assertIn(os.getpid(), {k[0] for k in s["procs"]})

    def test_descendants(self):
        self.assertEqual(hl.descendants({1}, {2: 1, 3: 2, 4: 9}), {1, 2, 3})

    def test_thread_polls_and_stops(self):
        w = hl.LoadWindow(interval_s=0.05)
        w.start()
        time.sleep(0.3)
        out = w.stop()
        self.assertGreaterEqual(out["samples"], 3)
        self.assertIsNone(hl.window_for(False))

    def test_report_carries_the_window(self):
        r = report(tls=340)
        win = {"duration_s": 60.0, "cpus": 8, "other_cores": 3.0, "other_pct": 37.5,
               "top": [{"name": "cl.exe", "cores": 3.0, "count": 6}]}
        hl.annotate(r, {"cpu_pct": 10.0}, win)
        self.assertTrue(r["host_loaded"])
        self.assertEqual(r["host_load"]["window"], win)
        self.assertIn("other_cores", r["host_load"]["limits"])
        self.assertIn("WARNING host loaded", bs.summarize(r))
        ok = report()
        hl.annotate(ok, {"cpu_pct": 5.0}, {**win, "other_cores": 0.1, "other_pct": 1.2, "top": []})
        self.assertIn("host load: ok (CPU 5% at start); other processes 0.10 cores avg over 60 s", bs.summarize(ok))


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
