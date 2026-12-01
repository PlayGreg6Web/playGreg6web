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


if __name__ == "__main__":
    unittest.main()
