import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import boot_lock  # noqa: E402

HOLDER = ("import sys,time;sys.path.insert(0,sys.argv[1]);import boot_lock;"
          "l=boot_lock.BootLock(sys.argv[2],'holder');l.acquire();print('held',flush=True);"
          "time.sleep(float(sys.argv[3]));l.release()")


class BootLockTests(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()

    def test_two_processes_contend(self):
        p = subprocess.Popen([sys.executable, "-c", HOLDER, str(TOOLS), str(self.d), "1.5"],
                             stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(p.stdout.readline().strip(), "held")
            with open(os.devnull, "w") as out:
                with self.assertRaises(TimeoutError):
                    boot_lock.BootLock(self.d, "b", timeout_s=0.3, poll_s=0.05, out=out).acquire()
                lk = boot_lock.BootLock(self.d, "b", timeout_s=20, poll_s=0.05, out=out)
                lk.acquire()
            self.assertGreater(lk.waited_s, 0.3)
            lk.release()
            self.assertFalse((self.d / "boot.lock").exists())
        finally:
            p.wait(10)

    def test_stale_lock_broken(self):
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()
        (self.d / "boot.lock").write_text('{"pid": %d, "started": 0, "name": "x"}' % dead.pid)
        with open(os.devnull, "w") as out:
            lk = boot_lock.BootLock(self.d, "n", timeout_s=5, poll_s=0.05, out=out)
            lk.acquire()
        self.assertTrue(lk.broke_stale)
        lk.release()

    def test_disabled(self):
        self.assertTrue(boot_lock.disabled({"PG6_NO_BOOT_LOCK": "1"}))
        self.assertFalse(boot_lock.disabled({"PG6_NO_BOOT_LOCK": "0"}))
        self.assertTrue(boot_lock.disabled({}, True))


T0 = 100_000.0  # the fake clock's "now" in the queue tests


class QueueTests(unittest.TestCase):
    """The FIFO ticket queue with fake PIDs (LIVE) and a fake clock: nothing here starts a process."""

    LIVE = {1, 2, 3, 4, 5}

    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name)
        self.out = io.StringIO()

    def tearDown(self):
        self._t.cleanup()

    def lock(self, pid, name="", **kw):
        kw.setdefault("timeout_s", 30)
        return boot_lock.BootLock(self.d, name or f"run{pid}", pid=pid, out=self.out, poll_s=1,
                                  alive=lambda p: p in self.LIVE, start_time=lambda p: None, now=lambda: T0,
                                  sleep=lambda s: None, **kw)

    def hold(self, pid, name="holder", started=T0 - 100, expected_s=None):
        (self.d / "boot.lock").write_text(json.dumps({"pid": pid, "started": started, "name": name, "expected_s": expected_s}))

    def queue(self):
        return boot_lock.read_queue(self.d, alive=lambda p: p in self.LIVE, start_time=lambda p: None)

    def test_tickets_are_numbered_in_arrival_order(self):
        a, b, c = self.lock(2), self.lock(3), self.lock(4)
        for lk in (a, b, c):
            lk.ticket = lk._take_ticket()
        self.assertEqual([t["pid"] for t in self.queue()], [2, 3, 4])
        self.assertEqual([t["seq"] for t in self.queue()], [1, 2, 3])
        self.assertEqual(len(a._ahead(self.queue())), 0)
        self.assertEqual([t["pid"] for t in c._ahead(self.queue())], [2, 3])

    def test_waiters_get_the_lock_in_arrival_order_not_poll_order(self):
        self.hold(1)
        a, b = self.lock(2, "first"), self.lock(3, "second")
        got = []

        def a_sleep(_):  # while A waits: B arrives, then the holder finishes
            b.ticket = b._take_ticket()
            (self.d / "boot.lock").unlink()

        a.sleep = a_sleep
        a.acquire()
        got.append(boot_lock.read_owner(self.d / "boot.lock")["pid"])
        self.assertEqual(got, [2])
        self.assertEqual([t["pid"] for t in self.queue()], [3])
        # The lock is free again, but B's earlier ticket is still ahead of a newcomer that polls first.
        n = self.lock(4, "newcomer", timeout_s=0)
        a.release()
        with self.assertRaises(TimeoutError) as cm:
            n.acquire()
        self.assertIn("1 waiting ahead", str(cm.exception))
        self.assertFalse((self.d / "boot.lock").exists())
        self.assertEqual([t["pid"] for t in self.queue()], [3], "a timed-out waiter leaves no ticket")
        b.acquire()  # B takes its place
        self.assertEqual(boot_lock.read_owner(self.d / "boot.lock")["pid"], 3)
        self.assertEqual(self.queue(), [])
        b.release()

    def test_uncontended_acquire_leaves_no_ticket(self):
        a = self.lock(2)
        a.acquire()
        self.assertEqual(self.queue(), [])
        self.assertFalse(queue_dir_exists(self.d) and list(queue_dir_exists(self.d).glob("*")))
        a.release()

    def test_dead_tickets_are_dropped(self):
        self.hold(1)
        q = self.d / "queue"
        q.mkdir()
        (q / "000000001.ticket").write_text(json.dumps({"pid": 99, "started": T0 - 50, "name": "dead"}))
        (q / "000000002.ticket").write_text(json.dumps({"pid": 3, "started": T0 - 40, "name": "live"}))
        self.assertEqual([t["pid"] for t in self.queue()], [3])
        self.assertTrue((q / "000000001.ticket").exists(), "reading alone deletes nothing")
        with self.assertRaises(TimeoutError) as cm:  # still behind the live ticket, but the dead one is gone
            self.lock(4, timeout_s=0).acquire()
        self.assertIn("1 waiting ahead", str(cm.exception))
        self.assertFalse((q / "000000001.ticket").exists())

    def test_interactive_goes_ahead_of_normal_tickets_but_not_of_the_holder(self):
        self.hold(1, expected_s=1000)
        n1, n2 = self.lock(2), self.lock(3)
        for lk in (n1, n2):
            lk.ticket = lk._take_ticket()
        play = self.lock(4, "play", priority="interactive")
        play.sleep = lambda _: (self.d / "boot.lock").unlink()  # the running boot ends while the player waits
        play.acquire()
        self.assertEqual(boot_lock.read_owner(self.d / "boot.lock")["pid"], 4)
        self.assertEqual([t["pid"] for t in self.queue()], [2, 3], "the normal waiters keep their order behind it")
        self.assertIn("goes ahead of 2 queued boot(s)", self.out.getvalue())
        self.assertIn("cannot interrupt", self.out.getvalue())
        play.release()

    def test_interactive_tickets_keep_arrival_order_among_themselves(self):
        a, b, n = self.lock(2, priority="interactive"), self.lock(3, priority="interactive"), self.lock(4)
        for lk in (n, a, b):
            lk.ticket = lk._take_ticket()
        self.assertEqual([t["pid"] for t in self.queue()], [2, 3, 4])

    def test_priority_env(self):
        self.assertEqual(boot_lock.priority_for({}), "normal")
        self.assertEqual(boot_lock.priority_for({}, interactive=True), "interactive")
        self.assertEqual(boot_lock.priority_for({"PG6_BOOT_LOCK_PRIORITY": "normal"}, interactive=True), "normal")
        self.assertEqual(boot_lock.priority_for({"PG6_BOOT_LOCK_PRIORITY": "Interactive"}), "interactive")
        self.assertEqual(boot_lock.priority_for({"PG6_BOOT_LOCK_PRIORITY": "bogus"}, interactive=True), "interactive")

    def test_status_shows_holder_and_etas(self):
        self.hold(1, "boot_ab:x pair 1/2", started=T0 - 200, expected_s=600)
        for pid, name, exp, prio in ((2, "a", 300, "normal"), (3, "b", None, "normal"), (4, "play", None, "interactive")):
            lk = self.lock(pid, name, expected_s=exp, priority=prio)
            lk.ticket = lk._take_ticket()
        info = boot_lock.status(self.d, now=T0, alive=lambda p: p in self.LIVE, start_time=lambda p: None)
        self.assertTrue(info["held"])
        self.assertEqual((info["elapsed_s"], info["expected_s"], info["remaining_s"]), (200, 600, 400))
        self.assertEqual([(t["name"], t["position"]) for t in info["queue"]], [("play", 1), ("a", 2), ("b", 3)])
        # play: when the holder is done (400); a: + play's unknown default (300); b: + a's 300
        self.assertEqual([t["eta_s"] for t in info["queue"]], [400, 400 + boot_lock.DEFAULT_EXPECTED_S,
                                                                400 + boot_lock.DEFAULT_EXPECTED_S + 300])
        self.assertEqual([t["eta_approx"] for t in info["queue"]], [False, True, True])
        text = boot_lock.describe_status(info, now=T0)
        self.assertIn("pid 1, run boot_ab:x pair 1/2, running 200 s; asked for 10 min, ~7 min left", text)
        self.assertIn("queue: 3 waiting", text)
        self.assertIn("1. pid 4, run play [interactive]: no duration given, starts in 7 min", text)
        self.assertIn("2. pid 2, run a: asks 5 min, starts in ~12 min", text)

    def test_status_overrun_and_old_lock_without_expected(self):
        self.hold(1, started=T0 - 700, expected_s=600)
        info = boot_lock.status(self.d, now=T0, alive=lambda p: p in self.LIVE, start_time=lambda p: None)
        self.assertEqual(info["remaining_s"], 0)
        self.assertIn("over its estimate", boot_lock.describe_status(info, now=T0))
        (self.d / "boot.lock").write_text(json.dumps({"pid": 1, "started": T0 - 5, "name": "old"}))  # pre-queue format
        info = boot_lock.status(self.d, now=T0, alive=lambda p: p in self.LIVE, start_time=lambda p: None)
        self.assertTrue(info["held"])
        self.assertIsNone(info["remaining_s"])
        self.assertIn("no duration given", boot_lock.describe_status(info, now=T0))
        lk = self.lock(2)
        lk.ticket = lk._take_ticket()
        info = boot_lock.status(self.d, now=T0, alive=lambda p: p in self.LIVE, start_time=lambda p: None)
        self.assertEqual((info["queue"][0]["eta_s"], info["queue"][0]["eta_approx"]), (boot_lock.DEFAULT_EXPECTED_S, True))

    def test_status_free_with_a_queue_and_stale_holder(self):
        lk = self.lock(2)
        lk.ticket = lk._take_ticket()
        info = boot_lock.status(self.d, now=T0, alive=lambda p: p in self.LIVE, start_time=lambda p: None)
        self.assertFalse(info["held"])
        self.assertEqual(info["queue"][0]["eta_s"], 0)
        self.assertIn("1. pid 2", boot_lock.describe_status(info, now=T0))
        self.hold(99)  # dead holder
        info = boot_lock.status(self.d, now=T0, alive=lambda p: p in self.LIVE, start_time=lambda p: None)
        self.assertTrue(info["stale"] and not info["held"])

    def test_release_and_exceptions_remove_the_ticket(self):
        self.hold(1)
        a = self.lock(2, timeout_s=0)
        with self.assertRaises(TimeoutError):
            a.acquire()
        self.assertEqual(self.queue(), [])
        b = self.lock(3)

        def boom(_):
            raise KeyboardInterrupt

        b.sleep = boom
        with self.assertRaises(KeyboardInterrupt):
            b.acquire()
        self.assertEqual(self.queue(), [])

    def test_inherited_lock_ignores_the_queue(self):
        self.hold(1)
        other = self.lock(2)
        other.ticket = other._take_ticket()
        child = self.lock(5, inherit_pid=1)
        child.acquire()
        self.assertTrue(child.inherited)
        child.release()
        self.assertEqual(boot_lock.read_owner(self.d / "boot.lock")["pid"], 1)

    def test_fmt_dur(self):
        self.assertEqual([boot_lock.fmt_dur(s) for s in (0, 45, 89, 120, 3600, 5400, 7500)],
                         ["0 s", "45 s", "89 s", "2 min", "60 min", "1 h 30 min", "2 h 05 min"])


def queue_dir_exists(d: Path):
    q = Path(d) / "queue"
    return q if q.exists() else None


class QueueCliTests(unittest.TestCase):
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

    def test_run_records_expected_duration_and_priority(self):
        code = ("import sys,json,pathlib;o=json.loads((pathlib.Path(sys.argv[1])/'boot.lock').read_text());"
                "sys.exit(0 if o['expected_s']==120 and o['priority']=='interactive' else 1)")
        rc, _ = self.cli("run", "--expected-min", "2", "--interactive", "--", sys.executable, "-c", code, str(self.d))
        self.assertEqual(rc, 0)

    def test_status_json_has_the_queue(self):
        info = json.loads(self.cli("status", "--json")[1])
        self.assertEqual((info["held"], info["queue"]), (False, []))



GIB = boot_lock.GIB
NEED = boot_lock.Footprint(16 * GIB, 4 * GIB)


class LaneTests(unittest.TestCase):
    """The correctness lane with fake PIDs, a fake clock and fake free memory: nothing here starts a boot."""

    LIVE = {1, 2, 3, 4, 5, 6}

    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name)
        self.out = io.StringIO()
        self.t = T0
        self.free = (64 * GIB, 24 * GIB)

    def tearDown(self):
        self._t.cleanup()

    def tick(self, _=None):
        self.t += 1

    def slot(self, pid, name="", **kw):
        kw.setdefault("timeout_s", 600)
        kw.setdefault("settle_s", 10)
        return boot_lock.CorrectnessSlot(
            self.d, name or f"c{pid}", footprint=NEED, free=lambda: self.free, pid=pid, out=self.out, poll_s=1,
            alive=lambda p: p in self.LIVE, start_time=lambda p: None, now=lambda: self.t, mono=lambda: self.t,
            sleep=self.tick, **kw)

    def perf(self, pid, name=""):
        return boot_lock.BootLock(self.d, name or f"p{pid}", pid=pid, out=self.out, poll_s=1,
                                  alive=lambda p: p in self.LIVE, start_time=lambda p: None, now=lambda: self.t,
                                  mono=lambda: self.t, sleep=self.tick)

    def running(self):
        return [s["pid"] for s in boot_lock._slot_entries(self.d, lambda p: p in self.LIVE, lambda p: None)]

    def queue(self):
        return [t["pid"] for t in boot_lock.read_queue(boot_lock.lane_root(self.d), lambda p: p in self.LIVE, lambda p: None)]

    def admit(self, slots=(), perf=None, free=(64 * GIB, 24 * GIB), now=T0 + 1000, **kw):
        return boot_lock.admit([{"started": s} for s in slots], {"started": perf} if perf is not None else None, NEED,
                               free, now, **kw)

    # admission rule
    def test_an_idle_host_admits_one_even_when_memory_is_short(self):
        self.assertTrue(self.admit(free=(1 * GIB, 0))[0])

    def test_admit_checks_ram_and_gpu_memory_and_keeps_room_for_a_perf_boot(self):
        slots = [T0]
        self.assertTrue(self.admit(slots, free=(32 * GIB, 8 * GIB))[0])
        ok, why = self.admit(slots, free=(31 * GIB, 8 * GIB))
        self.assertFalse(ok)
        self.assertIn("RAM", why)
        self.assertIn("kept for a perf boot", why)
        ok, why = self.admit(slots, free=(64 * GIB, 7 * GIB))
        self.assertFalse(ok)
        self.assertIn("GPU memory", why)
        # a perf boot already runs: nothing is kept for another one
        self.assertTrue(self.admit([], perf=T0, free=(16 * GIB, 4 * GIB))[0])
        self.assertFalse(self.admit([], perf=T0, free=(15 * GIB, 4 * GIB))[0])
        self.assertTrue(self.admit(slots, free=(16 * GIB, 4 * GIB), keep_perf_room=False)[0])

    def test_admit_ignores_a_figure_the_host_cannot_tell(self):
        self.assertTrue(self.admit([T0], free=(32 * GIB, None))[0])
        self.assertTrue(self.admit([T0], free=(None, None))[0])

    def test_admit_waits_for_the_newest_boot_to_show_in_the_free_figures(self):
        ok, why = self.admit([T0 + 995], now=T0 + 1000, settle_s=90)
        self.assertFalse(ok)
        self.assertIn("5 s ago", why)
        self.assertTrue(self.admit([T0 + 995], now=T0 + 1100, settle_s=90)[0])
        self.assertFalse(self.admit([], perf=T0 + 995, now=T0 + 1000, settle_s=90)[0], "a starting perf boot counts too")

    def test_admit_caps_the_boots(self):
        self.assertFalse(self.admit([T0, T0, T0], max_boots=3)[0])
        self.assertTrue(self.admit([T0, T0], max_boots=3)[0])

    # scheduling
    def test_correctness_boots_run_together_when_the_memory_allows(self):
        a, b, c = self.slot(1), self.slot(2), self.slot(3)
        a.acquire()
        self.assertEqual(a.waited_s, 0)
        b.acquire()  # waits only for the settle time
        self.assertGreaterEqual(b.waited_s, 10)
        c.acquire()
        self.assertEqual(self.running(), [1, 2, 3])
        self.assertEqual(self.queue(), [])
        self.assertFalse((self.d / "boot.lock").exists(), "the lane never touches the perf lock")
        for lk in (a, b, c):
            lk.release()
        self.assertEqual(self.running(), [])

    def test_a_correctness_boot_waits_for_memory_and_starts_when_a_boot_ends(self):
        a = self.slot(1)
        a.acquire()
        self.free = (20 * GIB, 24 * GIB)  # below 2 x 16: the next perf boot keeps its room
        b = self.slot(2, timeout_s=30)
        with self.assertRaises(TimeoutError) as cm:
            b.acquire()
        self.assertIn("free RAM", str(cm.exception))
        self.assertEqual(self.queue(), [], "a timed-out waiter leaves no ticket")
        b = self.slot(2)
        ends = {"n": 0}

        def sleep(_):
            self.tick()
            ends["n"] += 1
            if ends["n"] == 5:  # a finishes and its memory comes back
                a.release()
                self.free = (64 * GIB, 24 * GIB)

        b.sleep = sleep
        b.acquire()
        self.assertEqual(self.running(), [2])
        self.assertGreaterEqual(b.waited_s, 5)
        b.release()

    def test_the_lane_is_first_come_first_served(self):
        a = self.slot(1)
        a.acquire()
        self.free = (20 * GIB, 24 * GIB)
        b, c = self.slot(2), self.slot(3)

        def b_sleep(_):  # while B waits: C arrives, then A ends and memory is back
            self.tick()
            if not c.ticket:
                c.ticket = c._take_ticket()
                a.release()
                self.free = (64 * GIB, 24 * GIB)

        b.sleep = b_sleep
        b.acquire()
        self.assertEqual(self.running(), [2], "C arrived after B and starts after it")
        self.assertEqual(self.queue(), [3])
        late = self.slot(4, timeout_s=0)  # a newcomer polling first must not pass C's ticket
        with self.assertRaises(TimeoutError) as cm:
            late.acquire()
        self.assertIn("1 waiting ahead", str(cm.exception))
        self.assertEqual(self.running(), [2])
        b.release()
        c.acquire()
        self.assertEqual(self.running(), [3])
        c.release()

    def test_a_correctness_boot_runs_next_to_a_perf_boot_but_perf_boots_stay_alone(self):
        p1 = self.perf(1)
        p1.acquire()
        a = self.slot(2)
        a.acquire()
        self.assertEqual((self.running(), boot_lock.read_owner(self.d / "boot.lock")["pid"]), ([2], 1))
        p2 = self.perf(3)
        p2.timeout_s = 3
        with self.assertRaises(TimeoutError):
            p2.acquire()  # a second perf boot still waits for the first
        a.release()
        p1.release()

    def test_a_dead_slot_frees_its_place(self):
        a = self.slot(1)
        a.acquire()
        self.LIVE.discard(1)
        try:
            self.assertEqual(self.running(), [])
            b = self.slot(2)
            b.acquire()
            self.assertEqual(b.waited_s, 0)
            b.release()
        finally:
            self.LIVE.add(1)

    # overlap marking
    def overlaps(self, lane, start, end, exclude=()):
        return boot_lock.overlaps(self.d, lane, start, end, exclude, lambda p: p in self.LIVE, lambda p: None)

    def test_a_perf_boot_notes_correctness_boots_that_overlapped_it(self):
        a = self.slot(2, "c-before")
        a.acquire()
        self.t += 30
        a.release()  # ended before the perf boot began: no overlap
        start = self.t + 5
        self.t = start
        b = self.slot(3, "c-during")
        b.acquire()
        self.t += 20
        b.release()  # started and ended inside the perf boot
        c = self.slot(4, "c-running")
        c.acquire()  # still running when the perf boot ends
        self.t += 10
        found = self.overlaps("perf", start, self.t)
        self.assertEqual([o["name"] for o in found], ["c-during", "c-running"])
        self.assertEqual(found[0]["overlap_s"], 20)
        reason = boot_lock.overlap_reason("perf", found)
        self.assertIn("c-during", reason)
        self.assertIn("correctness-lane boot ran at the same time", reason)
        self.assertEqual(self.overlaps("perf", start, self.t, exclude={4, 3}), [])
        self.assertIsNone(boot_lock.overlap_reason("perf", []))
        c.release()

    def test_perf_boots_never_mark_each_other_but_a_correctness_boot_notes_everything(self):
        p = self.perf(1, "perf-run")
        p.acquire()
        self.t += 40
        self.assertEqual(self.overlaps("perf", T0, self.t), [])
        found = self.overlaps("correctness", T0, self.t, exclude={9})
        self.assertEqual([(o["name"], o["lane"]) for o in found], [("perf-run", "perf")])
        p.release()  # its done record keeps counting
        self.assertEqual([o["name"] for o in self.overlaps("correctness", T0 + 10, self.t + 1)], ["perf-run"])
        self.assertEqual(self.overlaps("correctness", self.t + 1, self.t + 50), [])
        self.assertIn("another boot ran", boot_lock.overlap_reason("correctness", found))

    # status
    def test_status_lists_running_boots_and_the_queue_with_etas(self):
        a = self.slot(1, "first", expected_s=600)
        a.acquire()
        self.t += 100
        q = self.slot(2, "second", expected_s=300)
        q.ticket = q._take_ticket()
        info = boot_lock.status(self.d, self.t, lambda p: p in self.LIVE, lambda p: None, NEED, lambda: (3 * GIB, None), 4)
        lane = info["lanes"]["correctness"]
        self.assertEqual([r["name"] for r in lane["running"]], ["first"])
        self.assertAlmostEqual(lane["running"][0]["remaining_s"], 500)
        self.assertEqual([(t["position"], t["eta_s"]) for t in lane["queue"]], [(1, 500)])
        self.assertFalse(info["held"], "the perf lane is untouched")
        text = boot_lock.describe_status(info, self.t)
        self.assertIn("correctness lane: 1 running (limit 4)", text)
        self.assertIn("16.0 GiB RAM / 4.0 GiB GPU memory, free now 3.0 / ?", text)
        self.assertIn("1. pid 2, run second: asks 5 min", text)

    def test_an_idle_lane_adds_nothing_to_the_status_text(self):
        info = boot_lock.status(self.d, self.t, lambda p: p in self.LIVE, lambda p: None)
        self.assertEqual(boot_lock.describe_status(info, self.t), "free")

    # configuration
    def test_lane_selection(self):
        self.assertEqual(boot_lock.lane_for({}), "perf")
        self.assertEqual(boot_lock.lane_for({"PG6_BOOT_LANE": "Correctness"}), "correctness")
        self.assertEqual(boot_lock.lane_for({"PG6_BOOT_LANE": "correctness"}, "perf"), "perf")
        self.assertEqual(boot_lock.lane_for({}, "correctness"), "correctness")
        self.assertEqual(boot_lock.lane_for({}, "correctness", play=True), "perf", "a person playing needs the perf lane")
        self.assertEqual(boot_lock.lane_for({"PG6_BOOT_LANE": "nonsense"}), "perf")

    def test_footprint_comes_from_recent_reports_unless_given(self):
        runs = self.d / "runs"
        for name, priv, vram in (("old", 40 * GIB, 9 * GIB), ("new", 20 * GIB, 3 * GIB)):
            rd = runs / name
            rd.mkdir(parents=True)
            (rd / "boot-report.json").write_text(json.dumps(
                {"host_memory": {"peak": {"process": {"private": priv}, "gpu": {"local_usage": vram}}}}))
            os.utime(rd / "boot-report.json", (T0 if name == "old" else T0 + 1,) * 2)
        (runs / "broken").mkdir()
        (runs / "broken" / "boot-report.json").write_text("{")
        os.utime(runs / "broken" / "boot-report.json", (T0 - 5,) * 2)
        seen = boot_lock.observed_footprint(runs, limit=1)
        self.assertEqual((seen.ram_bytes, seen.vram_bytes), (int(20 * GIB * 1.15), int(3 * GIB * 1.15)))
        biggest = boot_lock.observed_footprint(runs)
        self.assertGreaterEqual(biggest.ram_bytes, 40 * GIB)
        self.assertIsNone(boot_lock.observed_footprint(self.d / "none"))
        self.assertEqual(boot_lock.lane_footprint({}, self.d / "none"), boot_lock.DEFAULT_FOOTPRINT)
        fp = boot_lock.lane_footprint({"PG6_BOOT_LANE_RAM_GIB": "12"}, runs, vram_gib=2)
        self.assertEqual((fp.ram_bytes, fp.vram_bytes), (12 * GIB, 2 * GIB))
        self.assertEqual(boot_lock.lane_max({"PG6_BOOT_LANE_MAX": "3"}), 3)
        self.assertEqual(boot_lock.lane_max({"PG6_BOOT_LANE_MAX": "x"}), boot_lock.DEFAULT_LANE_MAX)

    def test_cli_run_in_the_correctness_lane_leaves_the_perf_lock_alone(self):
        code = ("import sys,pathlib;d=pathlib.Path(sys.argv[1]);"
                "sys.exit(0 if not (d/'boot.lock').exists() and list((d/'lane-correctness'/'slots').glob('*.slot')) else 1)")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = boot_lock.main(["--dir", str(self.d), "run", "--lane", "correctness", "--expected-min", "2", "--",
                                 sys.executable, "-c", code, str(self.d)], env={})
        self.assertEqual(rc, 0)
        self.assertEqual(self.running(), [])
        self.assertEqual(len(list((self.d / "lane-done").glob("*.json"))), 1)


if __name__ == "__main__":
    unittest.main()
