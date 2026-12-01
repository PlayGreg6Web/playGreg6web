import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import boot_lock  # noqa: E402
import build_yield  # noqa: E402
import host_load  # noqa: E402

OWNER = {"pid": 4242, "started": 1000.0, "name": "boot_ab:test"}


class Clock:
    """A fake clock: `sleep` advances it, and `on_sleep(n)` may change the world after the n-th sleep."""

    def __init__(self, on_sleep=None):
        self.t, self.sleeps, self.on_sleep = 0.0, 0, on_sleep

    def mono(self):
        return self.t

    def sleep(self, s):
        self.t += s
        self.sleeps += 1
        if self.on_sleep:
            self.on_sleep(self.sleeps)


class PriorityTests(unittest.TestCase):
    def test_default_is_below_normal_on_windows_only(self):
        self.assertEqual(build_yield.creation_flags({}, windows=True), 0x4000)
        self.assertEqual(build_yield.creation_flags({}, windows=False), 0)

    def test_idle_and_opt_out(self):
        self.assertEqual(build_yield.creation_flags({"PLAYGTA6_BUILD_PRIORITY": "idle"}, windows=True), 0x40)
        self.assertEqual(build_yield.creation_flags({"PLAYGTA6_BUILD_PRIORITY": "normal"}, windows=True), 0)
        self.assertEqual(build_yield.popen_kwargs({"PLAYGTA6_BUILD_PRIORITY": "normal"}, windows=True), {})
        self.assertEqual(build_yield.popen_kwargs({}, windows=True), {"creationflags": 0x4000})

    def test_unknown_value_falls_back_to_default(self):
        self.assertEqual(build_yield.priority_for({"PLAYGTA6_BUILD_PRIORITY": "turbo"}), "below_normal")
        self.assertEqual(build_yield.priority_for({"PLAYGTA6_BUILD_PRIORITY": "BELOW-NORMAL"}), "below_normal")


class HolderTests(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name)
        self.env = {"PG6_BOOT_LOCK_DIR": str(self.d)}

    def tearDown(self):
        self._t.cleanup()

    def write(self, owner):
        (self.d / "boot.lock").write_text(json.dumps(owner), encoding="utf-8")

    def holder(self, env=None, alive=lambda pid: True):
        return build_yield.perf_holder(env or self.env, alive=alive, start_time=lambda pid: None)

    def test_free_lock(self):
        self.assertIsNone(self.holder())

    def test_live_owner_holds(self):
        self.write(OWNER)
        self.assertEqual(self.holder()["pid"], 4242)

    def test_dead_owner_is_stale(self):
        self.write(OWNER)
        self.assertIsNone(self.holder(alive=lambda pid: False))

    def test_lock_disabled(self):
        self.write(OWNER)
        self.assertIsNone(self.holder({**self.env, "PG6_NO_BOOT_LOCK": "1"}))

    def test_session_that_holds_the_lock_does_not_wait_for_itself(self):
        self.write(OWNER)
        self.assertIsNone(self.holder({**self.env, "PG6_BOOT_LOCK_HELD_BY": "4242"}))

    def test_correctness_lane_boot_does_not_block(self):
        (self.d / "lane-correctness" / "slots").mkdir(parents=True)
        (self.d / "lane-correctness" / "slots" / "1.slot").write_text(json.dumps(OWNER), encoding="utf-8")
        self.assertIsNone(self.holder())


class GateTests(unittest.TestCase):
    def gate(self, held_until=None, env=None, poll_s=5.0):
        """A gate whose lock is held until the fake clock passes `held_until` seconds (None: never free)."""
        clock = Clock()
        holder = (lambda: dict(OWNER)) if held_until is None else (lambda: dict(OWNER) if clock.t < held_until else None)
        import io
        g = build_yield.YieldGate(env or {}, holder=holder, sleep=clock.sleep, mono=clock.mono, out=io.StringIO(), poll_s=poll_s)
        return g, clock

    def test_free_lock_does_not_wait(self):
        g, clock = self.gate(held_until=0)
        self.assertEqual(g.wait(), 0.0)
        self.assertEqual(clock.sleeps, 0)
        self.assertEqual(g.pauses, 0)

    def test_pauses_until_the_boot_ends(self):
        g, clock = self.gate(held_until=60)
        self.assertGreaterEqual(g.wait(), 60)
        self.assertEqual(g.pauses, 1)
        self.assertFalse(g.gave_up)
        self.assertEqual(g.argv(["cmake", "--build", "x", "--parallel", "16"]), ["cmake", "--build", "x", "--parallel", "16"])

    def test_gives_up_after_the_budget_and_caps_jobs(self):
        g, clock = self.gate(env={"PLAYGTA6_BUILD_YIELD_MAX_WAIT_MIN": "1", "PLAYGTA6_BUILD_YIELD_JOBS": "3"})
        self.assertTrue(60 <= g.wait() < 70)
        self.assertTrue(g.gave_up)
        slept = clock.sleeps
        self.assertEqual(g.wait(), 0.0)  # the budget is spent: later steps do not pause again
        self.assertEqual(clock.sleeps, slept)
        self.assertEqual(g.argv(["cmake", "--build", "x", "--parallel", "16"]), ["cmake", "--build", "x", "--parallel", "3"])
        self.assertEqual(g.argv(["cmake", "--build", "x", "--parallel", "2"])[-1], "2")

    def test_opt_out_never_pauses(self):
        g, clock = self.gate(env={"PLAYGTA6_BUILD_YIELD": "off"})
        self.assertEqual(g.wait(), 0.0)
        self.assertEqual(clock.sleeps, 0)

    def test_slot_pauses_first(self):
        g, clock = self.gate(held_until=30)
        with g.slot():
            self.assertGreaterEqual(clock.t, 30)

    def test_capped_argv_leaves_other_commands_alone(self):
        self.assertEqual(build_yield.capped_argv(["cargo", "build", "--release"], 2), ["cargo", "build", "--release"])
        self.assertEqual(build_yield.capped_argv(["ninja", "-j", "12"], 2), ["ninja", "-j", "2"])


class BuildProcessesInReportTests(unittest.TestCase):
    def test_window_counts_build_tools_outside_the_boot(self):
        def snap(t, procs, parents=None):
            return {"t": t, "sys": None, "parents": parents or {}, "procs": {k: (n, int(c * 1e7)) for k, (n, c) in procs.items()}}

        base = {(100, 1): ("playgta6_boot.exe", 1.0)}
        busy = {**base, (200, 1): ("cl.exe", 1.0), (201, 1): ("cl.exe", 1.0), (202, 1): ("ninja.exe", 0.5),
                (101, 1): ("cl.exe", 9.0)}  # 101 is a child of the boot: not counted
        snaps = [snap(0, base), snap(5, busy, {101: 100}), snap(10, base)]
        it = iter(snaps)
        w = host_load.LoadWindow({100}, snapshot=lambda: next(it), cpus=8)
        w.start(background=False)
        w.poll()
        w.poll()
        bp = w.summary()["build_processes"]
        self.assertEqual(bp["peak"], 3)
        self.assertEqual(bp["peak_by_name"], {"cl.exe": 2, "ninja.exe": 1})
        self.assertEqual(bp["mean"], 1.0)
        self.assertIn("up to 3 build process(es)", host_load.build_text({"build_processes": bp}))

    def test_no_builds_says_nothing(self):
        self.assertEqual(host_load.build_text({"build_processes": {"peak": 0, "peak_by_name": {}, "mean": 0.0}}), "")
        self.assertEqual(host_load.build_text(None), "")


if __name__ == "__main__":
    unittest.main()
