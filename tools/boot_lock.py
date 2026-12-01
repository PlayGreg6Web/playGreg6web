#!/usr/bin/env python3
"""Machine-wide boot lock: one game boot at a time per PC, so parallel agents do not skew timings or trip watchdogs.

A lock file `<dir>/boot.lock` (default $PLAYGTA6_DATA_ROOT, else %LOCALAPPDATA%\\playgta6, else ~/.cache/playgta6) is created atomically
(O_CREAT|O_EXCL) and holds JSON {pid, started, name}. A lock whose PID is dead, or whose PID now belongs to a process
that started after the lock was taken (PID reuse), is stale and is broken.
Opt out with --no-boot-lock or PG6_NO_BOOT_LOCK=1 (intentional parallel runs).

Waiters line up FIFO: each takes a ticket `<dir>/queue/<seq>.ticket` (JSON {pid, started, name, priority, expected_s}; seq
is a monotonic number made with O_EXCL) and only the ticket at the head of the queue may take the lock, so the order is the
order of arrival instead of whoever polls first. Tickets of dead PIDs are dropped. A person's interactive play
(run_native_boot.py --play, priority "interactive"; PG6_BOOT_LOCK_PRIORITY=normal|interactive overrides) goes ahead of
every normal ticket but never preempts the boot that holds the lock. `expected_s` is the duration the owner asked for; it
only feeds the ETAs of `status` (a ticket without one counts as DEFAULT_EXPECTED_S).
A process without tickets (an older checkout) still just races for the lock file, as before.

A process that holds the lock for a whole session (tools/boot_ab.py, `boot_lock.py run`) exports PG6_BOOT_LOCK_HELD_BY=<its
pid>; a child that finds the lock owned by that pid counts as holding it (no wait, nothing released by the child).

CLI, for anything that starts playgta6_boot outside tools/run_native_boot.py (which takes the lock itself):
  tools/boot_lock.py status [--json]                              holder (elapsed / expected left) and queue with ETAs
                                                                  (exit 0 free, 1 held)
  tools/boot_lock.py wait [--timeout-min N]                       block until it is free (exit 0; 3 on timeout)
  tools/boot_lock.py run [--name L] [--timeout-min N] [--expected-min N] [--interactive] -- CMD...
                                                                  queue, hold the lock while CMD runs; exit code is CMD's
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_root  # noqa: E402

DEFAULT_TIMEOUT_MIN = 60.0
DEFAULT_EXPECTED_S = 300.0  # ETA estimate for a holder or ticket that did not say how long it needs
PRIORITIES = ("normal", "interactive")
PRIORITY_ENV = "PG6_BOOT_LOCK_PRIORITY"
ANNOUNCE_EVERY_S = 600.0  # a long wait repeats its position at least this often
HELD_BY_ENV = "PG6_BOOT_LOCK_HELD_BY"
REUSE_SLACK_S = 5.0  # a live PID created this long after the lock was taken is not the owner


def lock_dir(env: Mapping[str, str]) -> Path:
    if env.get("PG6_BOOT_LOCK_DIR"):
        return Path(env["PG6_BOOT_LOCK_DIR"])
    root = data_root.data_root(env)
    if root is not None:
        return root
    base = env.get("LOCALAPPDATA")
    return Path(base) / "playgta6" if base else Path.home() / ".cache" / "playgta6"


def disabled(env: Mapping[str, str], flag: bool = False) -> bool:
    return flag or env.get("PG6_NO_BOOT_LOCK", "").strip().lower() not in ("", "0", "false", "no")


def held_by_env(env: Mapping[str, str]) -> int | None:
    try:
        return int(env.get(HELD_BY_ENV, "")) or None
    except ValueError:
        return None


def priority_for(env: Mapping[str, str], interactive: bool = False) -> str:
    """The queue priority of this run: PG6_BOOT_LOCK_PRIORITY when it names one, else "interactive" for a person playing."""
    forced = env.get(PRIORITY_ENV, "").strip().lower()
    return forced if forced in PRIORITIES else ("interactive" if interactive else "normal")


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes  # noqa: PLC0415
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return k32.GetLastError() == 5  # access denied: it exists
        try:
            code = ctypes.c_ulong()
            return bool(k32.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == 259  # STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def proc_start_time(pid: int) -> float | None:
    """Epoch seconds at which `pid` was created (Windows GetProcessTimes, Linux /proc); None when unknown."""
    if pid <= 0:
        return None
    if os.name == "nt":
        import ctypes  # noqa: PLC0415
        from ctypes import wintypes  # noqa: PLC0415
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return None
        try:
            created, a, b, c = (wintypes.FILETIME() for _ in range(4))
            if not k32.GetProcessTimes(h, ctypes.byref(created), ctypes.byref(a), ctypes.byref(b), ctypes.byref(c)):
                return None
            ticks = (created.dwHighDateTime << 32) | created.dwLowDateTime  # 100 ns since 1601-01-01
            return ticks / 1e7 - 11644473600.0
        finally:
            k32.CloseHandle(h)
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        start_ticks = int(stat.rsplit(")", 1)[1].split()[19])
        boot = next(float(ln.split()[1]) for ln in Path("/proc/stat").read_text().splitlines() if ln.startswith("btime"))
        return boot + start_ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, StopIteration):
        return None


def owner_alive(owner: dict, alive=pid_alive, start_time=proc_start_time) -> bool:
    """True when the lock's recorded owner is still running as the same process (not a reused PID)."""
    pid = int(owner.get("pid") or 0)
    if not alive(pid):
        return False
    started = owner.get("started")
    created = start_time(pid) if isinstance(started, (int, float)) and started > 0 else None
    return created is None or created <= started + REUSE_SLACK_S


def describe_owner(owner: dict | None, now: float | None = None) -> str:
    if not owner:
        return "unknown owner"
    started = owner.get("started")
    age = ""
    if isinstance(started, (int, float)) and started > 0:
        age = f", running {(now if now is not None else time.time()) - started:.0f} s"
    return f"pid {owner.get('pid', '?')}, run {owner.get('name') or '?'}{age}"


def fmt_dur(seconds: float) -> str:
    seconds = max(0.0, seconds)
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    h, m = divmod(round(seconds / 60), 60)
    return f"{h} h {m:02d} min"


def _num(v) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else None


def remaining_s(owner: dict | None, now: float) -> float | None:
    """Seconds the lock holder still needs by its own estimate (0 once it overruns it); None when it gave none."""
    if not owner:
        return None
    started, expected = _num(owner.get("started")), _num(owner.get("expected_s"))
    return None if not started or expected is None else max(0.0, started + expected - now)


def read_owner(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def queue_dir(directory: Path) -> Path:
    return Path(directory) / "queue"


def read_queue(directory: Path, alive=pid_alive, start_time=proc_start_time, prune: bool = False) -> list[dict]:
    """Live tickets in service order: interactive ones first, then by arrival (seq). Tickets of dead PIDs, and
    unreadable ones older than 10 s, are left out (and deleted when `prune`)."""
    out: list[dict] = []
    try:
        files = sorted(queue_dir(directory).glob("*.ticket"))
    except OSError:
        return out
    for path in files:
        if not path.stem.isdigit():
            continue
        data = read_owner(path)
        if data is None:  # the creator may be mid-write: keep its place unless the file is old
            try:
                stale = time.time() - path.stat().st_mtime > 10
            except OSError:
                continue
            data = {}
        else:
            stale = not owner_alive(data, alive, start_time)
        if stale:
            if prune:
                try:
                    path.unlink()
                except OSError:
                    pass
            continue
        prio = data.get("priority") if data.get("priority") in PRIORITIES else "normal"
        out.append({"seq": int(path.stem), "pid": data.get("pid"), "name": data.get("name") or "", "priority": prio,
                    "expected_s": _num(data.get("expected_s")), "enqueued": data.get("started")})
    out.sort(key=lambda t: (t["priority"] != "interactive", t["seq"]))
    return out


def add_etas(queue: list[dict], holder_left_s: float | None, held: bool) -> list[dict]:
    """Number the tickets and give each an `eta_s`: when its boot can start = what the holder still needs plus the
    requested durations of the tickets ahead; `eta_approx` when part of that is a DEFAULT_EXPECTED_S guess."""
    eta = (DEFAULT_EXPECTED_S if holder_left_s is None else holder_left_s) if held else 0.0
    approx = held and holder_left_s is None
    for i, t in enumerate(queue, 1):
        t["position"], t["eta_s"], t["eta_approx"] = i, eta, approx
        eta += DEFAULT_EXPECTED_S if t["expected_s"] is None else t["expected_s"]
        approx = approx or t["expected_s"] is None
    return queue


class BootLock:
    """Context manager. `waited_s` is the time spent waiting; `acquired` is True while held.
    `inherit_pid`: a parent that holds the lock for the whole session (see PG6_BOOT_LOCK_HELD_BY); when the lock
    file is owned by that live pid this lock counts as held (`inherited`) and releasing it does nothing.
    `expected_s`: how long this holder needs (ETAs in `status`). `priority`: "interactive" goes ahead of the queued
    normal tickets. `alive`, `start_time`, `now`, `mono` and `sleep` replace the process and clock checks (tests)."""

    def __init__(self, directory: Path, name: str = "", timeout_s: float = DEFAULT_TIMEOUT_MIN * 60,
                 poll_s: float = 2.0, out=None, pid: int | None = None, inherit_pid: int | None = None,
                 expected_s: float | None = None, priority: str = "normal", alive=pid_alive,
                 start_time=proc_start_time, now=time.time, mono=time.monotonic, sleep=time.sleep):
        self.directory = Path(directory)
        self.path = self.directory / "boot.lock"
        self.name, self.timeout_s, self.poll_s = name, timeout_s, poll_s
        self.out = out if out is not None else sys.stderr
        self.pid = os.getpid() if pid is None else pid
        self.inherit_pid = inherit_pid
        self.expected_s = expected_s
        self.priority = priority if priority in PRIORITIES else "normal"
        self.alive, self.start_time, self.now, self.mono, self.sleep = alive, start_time, now, mono, sleep
        self.waited_s = 0.0
        self.broke_stale = False
        self.acquired = False
        self.inherited = False
        self.ticket: Path | None = None

    def _record(self) -> dict:
        return {"pid": self.pid, "started": self.now(), "name": self.name, "expected_s": self.expected_s,
                "priority": self.priority}

    def _try_create(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self._record(), f)
        return True

    def _take_ticket(self) -> Path:
        """A new ticket with the next number (O_EXCL on the file name keeps the numbers unique)."""
        qd = queue_dir(self.directory)
        qd.mkdir(parents=True, exist_ok=True)
        seq = max((int(p.stem) for p in qd.glob("*.ticket") if p.stem.isdigit()), default=0) + 1
        while True:
            path = qd / f"{seq:09d}.ticket"
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                seq += 1
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self._record(), f)
            return path

    def _drop_ticket(self) -> None:
        if self.ticket is not None:
            try:
                self.ticket.unlink()
            except OSError:
                pass
            self.ticket = None

    def _ahead(self, queue: list[dict]) -> list[dict]:
        """The live tickets served before this lock: those sorted before its own ticket; without one yet, every
        ticket (an interactive newcomer: only the interactive ones)."""
        mine = int(self.ticket.stem) if self.ticket is not None else None
        out = []
        for t in queue:
            if t["seq"] == mine:
                break
            if mine is None and self.priority == "interactive" and t["priority"] != "interactive":
                continue
            out.append(t)
        return out

    def acquire(self) -> None:
        t0 = self.mono()
        announced_at: float | None = None
        last_pos: int | None = None
        try:
            while True:
                exists = self.path.exists()
                owner = read_owner(self.path) if exists else None
                if exists:
                    if self.inherit_pid and owner and owner.get("pid") == self.inherit_pid \
                            and owner_alive(owner, self.alive, self.start_time):
                        self.inherited = self.acquired = True
                        return
                    if owner is None:  # unreadable: the creator may be mid-write, so only break it when old
                        try:
                            stale = time.time() - self.path.stat().st_mtime > 10
                        except OSError:
                            continue
                    else:
                        stale = not owner_alive(owner, self.alive, self.start_time)
                    if stale:
                        print(f"[boot-lock] breaking stale lock (owner {owner})", file=self.out, flush=True)
                        self.broke_stale = True
                        try:
                            self.path.unlink()
                        except OSError:
                            pass
                        continue
                queue = read_queue(self.directory, self.alive, self.start_time, prune=True)
                ahead = self._ahead(queue)
                if not exists and not ahead and self._try_create():
                    break
                if self.ticket is None:
                    self.ticket = self._take_ticket()
                    if self.priority == "interactive":
                        behind = sum(1 for t in queue if t["priority"] != "interactive")
                        print("[boot-lock] interactive play goes ahead of " +
                              (f"{behind} queued boot(s)" if behind else "the queue") +
                              ", but it cannot interrupt the boot that is running; --no-boot-lock (-NoBootLock) starts "
                              "right now next to it (both get slower)", file=self.out, flush=True)
                    ahead = self._ahead(read_queue(self.directory, self.alive, self.start_time))
                waited = self.mono() - t0
                if waited >= self.timeout_s:
                    raise TimeoutError(
                        f"boot lock {self.path} still held by {describe_owner(owner, self.now())} after {waited:.0f} s "
                        f"({len(ahead)} waiting ahead of this run); use --no-boot-lock / PG6_NO_BOOT_LOCK=1 to run in parallel")
                pos = len(ahead) + 1
                if announced_at is None or pos != last_pos or self.mono() - announced_at >= ANNOUNCE_EVERY_S:
                    holder = describe_owner(owner, self.now()) if exists else "none, the queue is moving"
                    left = remaining_s(owner, self.now())
                    eta = "" if left is None else f", it expects ~{fmt_dur(left)} more"
                    print(f"[boot-lock] waiting: queue position {pos} ({len(ahead)} ahead); holder: {holder}{eta}; "
                          f"timeout {self.timeout_s:.0f} s", file=self.out, flush=True)
                    announced_at, last_pos = self.mono(), pos
                self.sleep(self.poll_s)
        finally:
            self._drop_ticket()
        self.waited_s = self.mono() - t0
        self.acquired = True
        atexit.register(self.release)
        if announced_at is not None:
            print(f"[boot-lock] acquired after {self.waited_s:.0f} s", file=self.out, flush=True)

    def release(self) -> None:
        self._drop_ticket()
        if not self.acquired:
            return
        self.acquired = False
        if self.inherited:
            return
        owner = read_owner(self.path)
        if owner is not None and owner.get("pid") != self.pid:
            return  # someone broke our lock and took it
        try:
            self.path.unlink()
        except OSError:
            pass

    def __enter__(self) -> "BootLock":
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self.release()


def status(directory: Path, now: float | None = None, alive=pid_alive, start_time=proc_start_time) -> dict:
    """{"held", "path", "owner", "stale", "elapsed_s", "expected_s", "remaining_s", "queue"}: `held` is False when
    there is no lock file and when it is stale. `queue`: the live tickets in service order with `position`, `eta_s`
    (seconds until that boot can start: the holder's remaining time plus the durations asked by the tickets ahead)
    and `eta_approx` (part of it is a DEFAULT_EXPECTED_S guess)."""
    now = time.time() if now is None else now
    path = Path(directory) / "boot.lock"
    queue = read_queue(directory, alive, start_time)
    free = {"held": False, "path": str(path), "owner": None, "stale": False, "elapsed_s": None, "expected_s": None,
            "remaining_s": None, "queue": add_etas(queue, None, False)}
    if not path.exists():
        return free
    owner = read_owner(path)
    try:
        stale = (time.time() - path.stat().st_mtime > 10) if owner is None else not owner_alive(owner, alive, start_time)
    except OSError:
        return free
    if stale:
        return {**free, "owner": owner, "stale": True}
    started = _num(owner.get("started")) if owner else None
    left = remaining_s(owner, now)
    return {"held": True, "path": str(path), "owner": owner, "stale": False,
            "elapsed_s": None if not started else max(0.0, now - started),
            "expected_s": _num(owner.get("expected_s")) if owner else None, "remaining_s": left,
            "queue": add_etas(queue, left, True)}


def describe_status(info: dict, now: float | None = None) -> str:
    lines = []
    if info["held"]:
        text = f"held: {describe_owner(info['owner'], now)}"
        if info["expected_s"] is None:
            text += "; no duration given"
        elif info["remaining_s"]:
            text += f"; asked for {fmt_dur(info['expected_s'])}, ~{fmt_dur(info['remaining_s'])} left"
        else:
            text += f"; asked for {fmt_dur(info['expected_s'])}, over its estimate"
        lines.append(text)
    else:
        lines.append("free" + (" (a stale lock file is left; the next boot breaks it)" if info["stale"] else ""))
    queue = info["queue"]
    if queue:
        lines.append(f"queue: {len(queue)} waiting (first come, first served; interactive play goes first)")
    for t in queue:
        want = "no duration given" if t["expected_s"] is None else f"asks {fmt_dur(t['expected_s'])}"
        eta = f"starts in {'~' if t['eta_approx'] else ''}{fmt_dur(t['eta_s'])}" if info["held"] else "next"
        tag = " [interactive]" if t["priority"] == "interactive" else ""
        lines.append(f"  {t['position']}. pid {t['pid']}, run {t['name'] or '?'}{tag}: {want}, {eta}")
    return "\n".join(lines)


def wait_free(directory: Path, timeout_s: float, poll_s: float = 2.0, out=None) -> bool:
    """Blocks until no live process holds the lock; False on timeout. Takes nothing: use BootLock to hold it."""
    out = out if out is not None else sys.stderr
    t0, announced = time.monotonic(), False
    while True:
        st = status(directory)
        if not st["held"]:
            return True
        if time.monotonic() - t0 >= timeout_s:
            return False
        if not announced:
            print(f"[boot-lock] waiting for {describe_owner(st['owner'])}", file=out, flush=True)
            announced = True
        time.sleep(poll_s)


def main(argv: list[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    env = os.environ if env is None else env
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, help="lock directory (default: $PG6_BOOT_LOCK_DIR, then $PLAYGTA6_DATA_ROOT, then LOCALAPPDATA\\playgta6, then ~/.cache/playgta6)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("status", help="print who holds the lock (exit 0 free, 1 held)")
    st.add_argument("--json", action="store_true")
    wt = sub.add_parser("wait", help="wait until the lock is free (exit 3 on timeout)")
    wt.add_argument("--timeout-min", type=float, default=DEFAULT_TIMEOUT_MIN)
    rn = sub.add_parser("run", help="hold the lock while a command runs")
    rn.add_argument("--name", default="", help="label shown to waiting boots (default: the command's file name)")
    rn.add_argument("--timeout-min", type=float, default=DEFAULT_TIMEOUT_MIN)
    rn.add_argument("--expected-min", type=float, help="how long the command needs (shown as ETAs to the queue)")
    rn.add_argument("--interactive", action="store_true", help="a person is playing: go ahead of the queued boots")
    rn.add_argument("command", nargs=argparse.REMAINDER, help="-- CMD ARGS...")
    args = ap.parse_args(argv)
    directory = args.dir or lock_dir(env)
    if args.cmd == "status":
        info = status(directory)
        print(json.dumps(info) if args.json else describe_status(info))
        return 1 if info["held"] else 0
    if args.cmd == "wait":
        return 0 if wait_free(directory, args.timeout_min * 60) else 3
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not cmd:
        ap.error("run: give a command after --")
    if disabled(env):
        return subprocess.call(cmd)
    try:
        expected = None if args.expected_min is None else args.expected_min * 60
        with BootLock(directory, args.name or Path(cmd[0]).name, args.timeout_min * 60, expected_s=expected,
                      priority=priority_for(env, args.interactive)) as lock:
            return subprocess.call(cmd, env={**env, HELD_BY_ENV: str(lock.pid)})
    except TimeoutError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
