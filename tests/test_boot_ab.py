import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import boot_ab as ab  # noqa: E402
import boot_lock  # noqa: E402
import host_load as hl  # noqa: E402
from test_boot_compare import report as base_report  # noqa: E402

HOLDER = ("import sys,time;sys.path.insert(0,sys.argv[1]);import boot_lock;"
          "l=boot_lock.BootLock(sys.argv[2],'holder');l.acquire();print('held',flush=True);"
          "time.sleep(float(sys.argv[3]));l.release()")


def fake_report(step_ms=100, p90=0.5, power=True, traps=0, lock=True):
    rep = base_report(step_ms=step_ms, lock=lock)
    rep["code_misses"] = {"unknown_target": {"count": 0, "targets": []}, "trap": {"count": traps, "targets": []}}
    rep["guest_sleep"] = {"count": 1000, "overshoot_ms_p50": 0.5, "overshoot_ms_p90": p90, "overshoot_ms_p99": 4.0}
    if power:
        rep["guest_sleep"]["power"] = {"execution_speed_optout": "applied", "error": 0, "os_control_mask": 1,
                                       "os_state_mask": 0, "timer_resolution_ms": {"current": 0.5}}
    return rep


class FakeBoots:
    """A runner that writes boot reports instead of booting; `reports` maps run name -> report (or None: no report)."""

    def __init__(self, runs_dir, reports, code=0):
        self.runs_dir, self.reports, self.code, self.calls = Path(runs_dir), reports, code, []
        self.t = time.time() - 10_000

    def __call__(self, cmd, env):
        name = cmd[cmd.index("--name") + 1]
        self.calls.append((cmd, dict(env)))
        rep = self.reports(name) if callable(self.reports) else self.reports.get(name)
        if rep is not None:
            d = self.runs_dir / name
            d.mkdir(parents=True)
            f = d / "boot-report.json"
            f.write_text(json.dumps(rep), encoding="utf-8")
            self.t += 100  # runs are 60 s long: consecutive spans never overlap
            os.utime(f, (self.t, self.t))
        return self.code


class PlanTests(unittest.TestCase):
    def test_orders(self):
        self.assertEqual(ab.plan(2), [("control", 1), ("candidate", 1), ("control", 2), ("candidate", 2)])
        self.assertEqual(ab.plan(2, "candidate"), [("candidate", 1), ("control", 1), ("candidate", 2), ("control", 2)])
        self.assertEqual(ab.plan(3, "control", True), [("control", 1), ("candidate", 1), ("candidate", 2), ("control", 2),
                                                       ("control", 3), ("candidate", 3)])

    def test_heavy_processes(self):
        procs = [(1, "python.exe"), (2, "playgta6_boot.exe"), (3, "Rustc.exe"), (4, "claude.exe"), (5, "cl.exe"), (6, "mytool.exe")]
        self.assertEqual(ab.heavy_processes(procs), ["Rustc.exe", "cl.exe", "playgta6_boot.exe"])
        self.assertEqual(ab.heavy_processes(procs, own=[2]), ["Rustc.exe", "cl.exe"])
        self.assertEqual(ab.heavy_processes(procs, ab.HEAVY_PROCESSES + ("mytool",)),
                         ["Rustc.exe", "cl.exe", "mytool.exe", "playgta6_boot.exe"])

    def test_run_command_puts_side_options_before_the_harness_tail(self):
        opts = ab.build_arg_parser().parse_args(["--candidate-harness", "B.exe", "--candidate-args", "--max-fps 30",
                                                 "--runs-dir", "R", "--no-boot-lock"])
        cmd = ab.run_command(opts, "candidate", "n1", ["--preset", "long", "--", "--foo"])
        self.assertEqual(cmd[2:], ["--preset", "long", "--harness", "B.exe", "--max-fps", "30", "--name", "n1",
                                   "--runs-dir", "R", "--no-boot-lock", "--", "--foo"])
        self.assertNotIn("--harness", ab.run_command(opts, "control", "n0", []))

    def test_run_command_appends_side_boot_options_after_the_shared_tail(self):
        opts = ab.build_arg_parser().parse_args(["--candidate-boot-args", "--submit-max-passes 0", "--runs-dir", "R",
                                                 "--no-boot-lock"])
        cmd = ab.run_command(opts, "candidate", "n1", ["--preset", "long", "--", "--foo"])
        self.assertEqual(cmd[cmd.index("--"):], ["--", "--foo", "--submit-max-passes", "0"])
        self.assertEqual(ab.run_command(opts, "candidate", "n2", [])[-3:], ["--", "--submit-max-passes", "0"])  # no tail yet
        self.assertEqual(ab.run_command(opts, "control", "n0", ["--", "--foo"])[-2:], ["--", "--foo"])  # not the control's


    def test_browser_profile_is_per_side_or_both(self):
        shared = ["--preset", "long", "--", "--foo"]
        opts = ab.build_arg_parser().parse_args(["--candidate-browser-profile", "--runs-dir", "R", "--no-boot-lock"])
        self.assertIn("--browser-profile", ab.run_command(opts, "candidate", "n1", shared))
        self.assertNotIn("--browser-profile", ab.run_command(opts, "control", "n0", shared))
        both = ab.build_arg_parser().parse_args(["--browser-profile", "--runs-dir", "R", "--no-boot-lock"])
        for side in ab.SIDES:
            cmd = ab.run_command(both, side, "n", shared)
            self.assertLess(cmd.index("--browser-profile"), cmd.index("--"))  # a run_native_boot option, not a harness one
        off = ab.build_arg_parser().parse_args(["--runs-dir", "R", "--no-boot-lock"])
        self.assertNotIn("--browser-profile", ab.run_command(off, "candidate", "n1", shared))


class PowerAndSleepTests(unittest.TestCase):
    def test_sleep_stats_prefers_report_values_and_falls_back_to_buckets(self):
        self.assertEqual(ab.sleep_stats(fake_report(p90=1.5)), {"p50": 0.5, "p90": 1.5, "p99": 4.0})
        legacy = {"guest_sleep": {"max_overshoot_ms": 40.0,
                                  "overshoot_ms_buckets": {"lt0.5": 98, "lt16": 1, "ge32": 1}}}
        s = ab.sleep_stats(legacy)
        self.assertEqual(s["p50"], 0.5)
        self.assertIsNone(ab.sleep_stats({}))

    def test_power_text(self):
        self.assertEqual(ab.power_text(fake_report()), "optout applied, OS throttling on, timer 0.5 ms")
        self.assertEqual(ab.power_text(fake_report(power=False)), "-")


class SessionTests(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name)
        self.runs = self.d / "runs"
        self.env = {"PG6_BOOT_LOCK_DIR": str(self.d / "lock")}

    def tearDown(self):
        self._t.cleanup()

    def run_main(self, reports, extra=(), lister=lambda: [], code=0):
        boots = FakeBoots(self.runs, reports, code)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = ab.main(["--runs-dir", str(self.runs), "--prefix", "t", "--repeats", "2", *extra, "--", "--preset", "long"],
                         runner=boots, env=self.env, lister=lister)
        return rc, out.getvalue(), err.getvalue(), boots

    def test_clean_session_compares_and_holds_one_lock(self):
        rc, out, _, boots = self.run_main(lambda n: fake_report(step_ms=100 if "control" in n else 80))
        self.assertEqual(rc, 0, out)
        self.assertEqual([c[0][c[0].index("--name") + 1] for c in boots.calls], ["t-control-1", "t-candidate-1", "t-control-2", "t-candidate-2"])
        lock_pid = {c[1][boot_lock.HELD_BY_ENV] for c in boots.calls}
        self.assertEqual(lock_pid, {str(os.getpid())})
        self.assertFalse((self.d / "lock" / "boot.lock").exists(), "lock released after the session")
        row = [ln for ln in out.splitlines() if ln.startswith("mean ms/frame")][0].split()
        self.assertEqual(row[-4:], ["100.0", "80.0", "-20.0", "-20.0%"])
        for needle in ("traps", "sleep overshoot p50 ms", "sleep overshoot p90 ms", "sleep overshoot p99 ms", "encode ms/frame",
                       "gpu ms/frame", "device errors root", "power state: control optout applied"):
            self.assertIn(needle, out)
        self.assertIn("verdict: ok", out)
        self.assertNotIn("HOST BUSY", out)

    def test_side_env_reaches_only_that_side(self):
        rc, out, _, boots = self.run_main(lambda n: fake_report(), extra=["--control-env", "X_SWITCH=0", "--control-env", "Y=a=b"])
        self.assertEqual(rc, 0, out)
        for cmd, env in boots.calls:
            side = "control" if "control" in cmd[cmd.index("--name") + 1] else "candidate"
            self.assertEqual(env.get("X_SWITCH"), "0" if side == "control" else None)
            self.assertEqual(env.get("Y"), "a=b" if side == "control" else None)

    def test_bad_side_env_is_a_usage_error(self):
        rc, _, err, boots = self.run_main(lambda n: fake_report(), extra=["--candidate-env", "NOEQUALS"])
        self.assertEqual(rc, 2)
        self.assertIn("--candidate-env wants KEY=VALUE", err)
        self.assertEqual(boots.calls, [])

    def test_runs_see_the_lock_as_held_by_the_session(self):
        seen = {}

        def runner(cmd, env):
            lock = boot_lock.BootLock(self.d / "lock", "child", timeout_s=0.2, poll_s=0.05, out=io.StringIO(),
                                      inherit_pid=boot_lock.held_by_env(env))
            lock.acquire()
            seen["inherited"] = lock.inherited
            lock.release()
            seen["still_held"] = (self.d / "lock" / "boot.lock").exists()
            return FakeBoots(self.runs, lambda n: fake_report())(cmd, env)

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            ab.main(["--runs-dir", str(self.runs), "--prefix", "t", "--repeats", "1", "--", "--preset", "long"],
                    runner=runner, env=self.env, lister=lambda: [])
        self.assertEqual(seen, {"inherited": True, "still_held": True})

    def test_high_sleep_overshoot_flags_host_busy_but_present_processes_do_not(self):
        rc, out, _, _ = self.run_main(lambda n: fake_report(p90=4.0 if n == "t-candidate-2" else 0.5))
        self.assertEqual(rc, 1)
        self.assertIn("t-candidate-2:", out)
        self.assertRegex(out, r"t-candidate-2: .*HOST BUSY: guest_sleep overshoot p90 4 ms > 2 ms")
        self.assertIn("HOST BUSY in 1 of 4 runs", out)
        calls = {"n": 0}

        def lister():
            calls["n"] += 1
            return [(999_999, "playgta6_boot.exe")] if calls["n"] == 2 else []  # seen right after the first run

        self.setUp()
        rc, out, _, _ = self.run_main(lambda n: fake_report(), lister=lister)  # present, but no load: info only
        self.assertEqual(rc, 0, out)
        self.assertNotIn("HOST BUSY", out)
        self.assertRegex(out, r"t-control-1: .*ok \[info: present: playgta6_boot.exe\]")

    def test_measured_cpu_load_flags_host_busy_and_names_the_consumers(self):
        def reports(n):
            rep = fake_report()
            win = {"duration_s": 60.0, "cpus": 8, "other_cores": 0.05, "other_pct": 0.6,
                   "top": [{"name": "msbuild.exe", "cores": 0.05, "count": 3}]}
            if n == "t-candidate-1":
                win.update(other_cores=2.4, other_pct=30.0, top=[{"name": "cl.exe", "cores": 2.4, "count": 4}])
            hl.annotate(rep, {}, win)
            return rep

        rc, out, _, _ = self.run_main(reports, lister=lambda: [(7, "MSBuild.exe")])
        self.assertEqual(rc, 1)
        self.assertRegex(out, r"t-candidate-1: .*HOST BUSY: host loaded \(other processes used 2.4 cores")
        self.assertIn("top: cl.exe 2.40 (x4)", out)
        self.assertRegex(out, r"t-control-1: .*ok \[info: other CPU 0.05 cores avg \(top: msbuild.exe 0.05 \(x3\)\); present: MSBuild.exe\]")
        self.assertIn("HOST BUSY in 1 of 4 runs", out)

    def test_lock_off_and_overlap_are_flagged(self):
        rc, out, _, _ = self.run_main(lambda n: fake_report(lock=False), extra=["--no-boot-lock"])
        self.assertEqual(rc, 1)
        self.assertIn("boot lock off", out)

    def test_missing_report_fails_but_the_rest_is_compared(self):
        rc, out, _, boots = self.run_main(lambda n: None if n == "t-candidate-2" else fake_report(), code=3)
        self.assertEqual(rc, 3)
        self.assertEqual(len(boots.calls), 4)
        self.assertIn("FAILED: no report from t-candidate-2", out)

    def test_usage_error_stops_the_session(self):
        rc, _, err, boots = self.run_main(lambda n: None, code=2)
        self.assertEqual(rc, 2)
        self.assertEqual(len(boots.calls), 1)
        self.assertIn("usage or build error", err)

    def test_compare_finished_runs(self):
        boots = FakeBoots(self.runs, {n: fake_report(step_ms=s) for n, s in (("c1", 100), ("c2", 90), ("k1", 50))})
        for name in ("c1", "c2", "k1"):
            boots([sys.executable, "--name", name], {})
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = ab.main(["--control-run", str(self.runs / "c1"), "--control-run", str(self.runs / "c2"),
                          "--candidate-run", str(self.runs / "k1")], env=self.env)
        self.assertEqual(rc, 0, out.getvalue())
        self.assertIn("control (n=2)", out.getvalue())
        self.assertIn("candidate (n=1)", out.getvalue())

    def test_dry_run_prints_commands_without_booting(self):
        rc, out, _, boots = self.run_main(lambda n: None, extra=["--dry-run", "--candidate-harness", "B.exe"])
        self.assertEqual(rc, 0)
        self.assertEqual(boots.calls, [])
        self.assertEqual(len(out.strip().splitlines()), 4)
        self.assertEqual(sum("B.exe" in ln for ln in out.splitlines()), 2)

    def lock_trace(self, session=False, extra=()):
        """Runs a session whose runner records the lock file it sees at every run: [(run name, lock name, lock pid)]."""
        seen = []
        lock_file = self.d / "lock" / "boot.lock"
        boots = FakeBoots(self.runs, lambda n: fake_report())

        def runner(cmd, env):
            o = json.loads(lock_file.read_text())
            seen.append((cmd[cmd.index("--name") + 1], o["name"], o["pid"], o.get("expected_s"), env.get(boot_lock.HELD_BY_ENV)))
            return boots(cmd, env)

        out, err = io.StringIO(), io.StringIO()
        argv = ["--runs-dir", str(self.runs), "--prefix", "t", "--repeats", "2", "--alternate", *extra,
                *(["--hold-lock", "session"] if session else []), "--", "--preset", "long", "--max-ms", "90000"]
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = ab.main(argv, runner=runner, env=self.env, lister=lambda: [])
        return rc, seen, err.getvalue()

    def test_each_pair_holds_its_own_lock(self):
        rc, seen, _ = self.lock_trace()
        self.assertEqual(rc, 0)
        self.assertEqual([s[0] for s in seen], ["t-control-1", "t-candidate-1", "t-candidate-2", "t-control-2"])
        self.assertEqual([s[1] for s in seen], ["boot_ab:t pair 1/2"] * 2 + ["boot_ab:t pair 2/2"] * 2)
        self.assertEqual({s[2] for s in seen}, {os.getpid()})
        self.assertEqual({s[4] for s in seen}, {str(os.getpid())}, "the runs inherit the pair's lock")
        self.assertEqual({s[3] for s in seen}, {180.0}, "a pair asks for two runs of --max-ms")
        self.assertFalse((self.d / "lock" / "boot.lock").exists())
        self.assertFalse(list((self.d / "lock" / "queue").glob("*")))

    def test_session_hold_keeps_one_lock_for_every_run(self):
        rc, seen, _ = self.lock_trace(session=True)
        self.assertEqual(rc, 0)
        self.assertEqual({s[1] for s in seen}, {"boot_ab:t"})
        self.assertEqual({s[3] for s in seen}, {360.0})
        self.assertFalse((self.d / "lock" / "boot.lock").exists())

    def test_the_lock_is_released_between_pairs_and_requeued_behind_earlier_waiters(self):
        waiting = boot_lock.BootLock(self.d / "lock", "other agent", pid=os.getpid(), expected_s=60)
        boots = FakeBoots(self.runs, lambda n: fake_report())
        lock_file = self.d / "lock" / "boot.lock"
        held = []

        def runner(cmd, env):
            held.append(lock_file.exists())
            if len(held) == 2:  # while pair 1 runs, another agent starts queueing
                waiting.ticket = waiting._take_ticket()
            return boots(cmd, env)

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = ab.main(["--runs-dir", str(self.runs), "--prefix", "t", "--repeats", "2", "--boot-lock-timeout-min", "0.003",
                          "--", "--preset", "long"], runner=runner, env=self.env, lister=lambda: [])
        self.assertEqual(held, [True, True], "pair 2 never starts: the other agent's ticket is first in line")
        self.assertFalse(lock_file.exists(), "pair 1 released the lock for the waiting agent")
        self.assertIn("stopping after 1 of 2 pair(s)", err.getvalue())
        self.assertIn("1 waiting ahead", err.getvalue())
        self.assertEqual(rc, 0, out.getvalue())  # the finished pair is still compared
        waiting.acquire()  # the other agent now gets its turn
        waiting.release()

    def test_run_seconds(self):
        self.assertEqual(ab.run_seconds(["--max-ms", "90000"]), 90)
        self.assertEqual(ab.run_seconds(["--preset", "long", "--max-ms=30000"]), 30)
        self.assertIsNone(ab.run_seconds(["--preset", "long"]))
        self.assertIsNone(ab.run_seconds(["--max-ms", "x"]))
        opts = ab.build_arg_parser().parse_args(["--expected-run-min", "4"])
        self.assertEqual(ab.run_seconds(["--max-ms", "90000"], opts), 240)

    def test_waits_for_a_foreign_boot_before_starting(self):
        holder = subprocess.Popen([sys.executable, "-c", HOLDER, str(REPO_ROOT / "tools"), str(self.d / "lock"), "6"],
                                  stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(holder.stdout.readline().strip(), "held")
            rc, _, err, boots = self.run_main(lambda n: fake_report(), extra=["--boot-lock-timeout-min", "0.005"])
            self.assertEqual(rc, 2)
            self.assertEqual(boots.calls, [])
            self.assertIn("still held by pid", err)
        finally:
            holder.wait(10)


class BootLockCliTests(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()

    def cli(self, *args, env=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = boot_lock.main(["--dir", str(self.d), *args], env=env or {})
        return rc, out.getvalue()

    def test_status_free_held_and_stale(self):
        self.assertEqual(self.cli("status"), (0, "free\n"))
        (self.d / "boot.lock").write_text(json.dumps({"pid": os.getpid(), "started": time.time() - 5, "name": "me"}))
        rc, out = self.cli("status")
        self.assertEqual(rc, 1)
        self.assertIn(f"pid {os.getpid()}, run me, running", out)
        self.assertTrue(json.loads(self.cli("status", "--json")[1])["held"])
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()
        (self.d / "boot.lock").write_text(json.dumps({"pid": dead.pid, "started": time.time(), "name": "gone"}))
        rc, out = self.cli("status")
        self.assertEqual(rc, 0)
        self.assertIn("stale", out)

    def test_reused_pid_is_stale(self):
        # Alive PID (ours) whose recorded lock time lies long before this process was created: PID reuse.
        started = (boot_lock.proc_start_time(os.getpid()) or time.time()) - 3600
        owner = {"pid": os.getpid(), "started": started, "name": "old"}
        if boot_lock.proc_start_time(os.getpid()) is None:
            self.skipTest("no process start time on this platform")
        self.assertFalse(boot_lock.owner_alive(owner))
        self.assertTrue(boot_lock.owner_alive({**owner, "started": time.time()}))
        (self.d / "boot.lock").write_text(json.dumps(owner))
        lk = boot_lock.BootLock(self.d, "new", timeout_s=2, poll_s=0.05, out=io.StringIO())
        lk.acquire()
        self.assertTrue(lk.broke_stale)
        lk.release()

    def test_wait_times_out_while_held_and_returns_when_free(self):
        (self.d / "boot.lock").write_text(json.dumps({"pid": os.getpid(), "started": time.time(), "name": "me"}))
        self.assertEqual(self.cli("wait", "--timeout-min", "0.003")[0], 3)
        (self.d / "boot.lock").unlink()
        self.assertEqual(self.cli("wait", "--timeout-min", "0.003")[0], 0)

    def test_run_holds_the_lock_and_passes_the_exit_code(self):
        code = ("import os,sys,json,pathlib;"
                "p=pathlib.Path(sys.argv[1])/'boot.lock';"
                "o=json.loads(p.read_text());"
                "sys.exit(7 if o['pid']==int(os.environ['PG6_BOOT_LOCK_HELD_BY']) else 1)")
        rc, _ = self.cli("run", "--name", "x", "--", sys.executable, "-c", code, str(self.d))
        self.assertEqual(rc, 7)
        self.assertFalse((self.d / "boot.lock").exists())

    def test_run_skips_the_lock_when_disabled(self):
        rc, _ = self.cli("run", "--", sys.executable, "-c", "import sys;sys.exit(4)", env={"PG6_NO_BOOT_LOCK": "1"})
        self.assertEqual(rc, 4)
        self.assertFalse((self.d / "boot.lock").exists())


class StalePackTests(unittest.TestCase):
    """A perf pair on a shader pack built before the required translator fixes is refused unless allowed."""

    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name)
        self.runs = self.d / "runs"
        self.env = {"PG6_BOOT_LOCK_DIR": str(self.d / "lock")}
        self.pack = self.d / "p.wgsl.pack"
        self.pack.write_bytes(b"WGPK")
        self.status = "stale"

    def tearDown(self):
        self._t.cleanup()

    def fake_check(self, pack, repo, allow_stale=False):
        stale = self.status == "stale"
        return {"name": Path(pack).name, "status": self.status, "stale": stale, "allow_stale": allow_stale,
                "translator_commit": "b" * 40, "missing": ["#1 loop cap"] if stale else [], "reason": "no stamp"}

    def run_main(self, args, shared, reports=lambda n: fake_report()):
        boots = FakeBoots(self.runs, reports)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(ab.spf, "check_pack", self.fake_check), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = ab.main(["--runs-dir", str(self.runs), "--prefix", "t", "--repeats", "1", *args, "--", *shared],
                         runner=boots, env=self.env, lister=lambda: [])
        return rc, out.getvalue(), err.getvalue(), boots

    def main_with_pack(self, extra=()):
        return self.run_main(extra, ["--preset", "long", "--shader-pack", str(self.pack)])

    def test_shader_pack_args_stop_at_the_boot_tail(self):
        self.assertEqual(ab.shader_pack_args(["x", "--shader-pack", "a", "--shader-pack=b", "--", "--shader-pack", "c"]), ["a", "b"])

    def test_stale_pack_refuses_the_pair_before_booting(self):
        rc, _, err, boots = self.main_with_pack()
        self.assertEqual(rc, 2)
        self.assertEqual(boots.calls, [])
        self.assertIn("refusing a perf pair", err)
        self.assertIn("--allow-stale-pack", err)
        self.assertIn("WARNING", err)

    def test_stale_pack_in_a_side_only_arg_is_found(self):
        rc, _, _, boots = self.run_main(["--candidate-args", f"--shader-pack {self.pack.as_posix()}"], ["--preset", "long"])
        self.assertEqual(rc, 2)
        self.assertEqual(boots.calls, [])

    def test_allow_stale_pack_runs_and_still_warns(self):
        rc, out, err, boots = self.main_with_pack(["--allow-stale-pack"])
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(boots.calls), 2)
        self.assertIn("accepted", err)

    def test_unknown_pack_only_notes(self):
        self.status = "unknown"
        rc, out, err, boots = self.main_with_pack()
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(boots.calls), 2)
        self.assertIn("cannot tell", err)

    def test_dry_run_warns_but_does_not_fail(self):
        rc, out, err, boots = self.main_with_pack(["--dry-run"])
        self.assertEqual(rc, 0)
        self.assertEqual(boots.calls, [])
        self.assertIn("WARNING", err)
        self.assertIn("--shader-pack", out)

    def test_finished_runs_with_a_stale_pack_are_refused_unless_allowed(self):
        stale = fake_report()
        stale["shader_pack"] = {"name": "p.wgsl.pack", "status": "stale", "stale": True}
        boots = FakeBoots(self.runs, {"c1": stale, "k1": fake_report()})
        for name in ("c1", "k1"):
            boots([sys.executable, "--name", name], {})
        args = ["--control-run", str(self.runs / "c1"), "--candidate-run", str(self.runs / "k1")]
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            self.assertEqual(ab.main(args, env=self.env), 2)
        self.assertIn("c1", err.getvalue())
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ab.main(args + ["--allow-stale-pack"], env=self.env), 0)
        self.assertIn("STALE shader pack (allowed)", out.getvalue())

if __name__ == "__main__":
    unittest.main()
