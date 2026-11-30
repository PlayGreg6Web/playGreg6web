#!/usr/bin/env python3
"""Machine-wide boot lock: one game boot at a time per PC, so parallel agents do not skew timings or trip watchdogs.

A lock file `<dir>/boot.lock` (default %LOCALAPPDATA%\\playgta6, else ~/.cache/playgta6) is created atomically
(O_CREAT|O_EXCL) and holds JSON {pid, started, name}. A lock whose PID is dead, or whose PID now belongs to a process
that started after the lock was taken (PID reuse), is stale and is broken.
Opt out with --no-boot-lock or PG6_NO_BOOT_LOCK=1 (intentional parallel runs).

A process that holds the lock for a whole session (tools/boot_ab.py, `boot_lock.py run`) exports PG6_BOOT_LOCK_HELD_BY=<its
pid>; a child that finds the lock owned by that pid counts as holding it (no wait, nothing released by the child).

CLI, for anything that starts playgta6_boot outside tools/run_native_boot.py (which takes the lock itself):
  tools/boot_lock.py status [--json]                              who holds the lock (exit 0 free, 1 held)
  tools/boot_lock.py wait [--timeout-min N]                       block until it is free (exit 0; 3 on timeout)
  tools/boot_lock.py run [--name L] [--timeout-min N] -- CMD...   hold the lock while CMD runs; exit code is CMD's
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

DEFAULT_TIMEOUT_MIN = 60.0
HELD_BY_ENV = "PG6_BOOT_LOCK_HELD_BY"
REUSE_SLACK_S = 5.0  # a live PID created this long after the lock was taken is not the owner


def lock_dir(env: Mapping[str, str]) -> Path:
    if env.get("PG6_BOOT_LOCK_DIR"):
        return Path(env["PG6_BOOT_LOCK_DIR"])
    base = env.get("LOCALAPPDATA")
    return Path(base) / "playgta6" if base else Path.home() / ".cache" / "playgta6"


def disabled(env: Mapping[str, str], flag: bool = False) -> bool:
    return flag or env.get("PG6_NO_BOOT_LOCK", "").strip().lower() not in ("", "0", "false", "no")


def held_by_env(env: Mapping[str, str]) -> int | None:
    try:
        return int(env.get(HELD_BY_ENV, "")) or None
    except ValueError:
        return None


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


def read_owner(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


class BootLock:
    """Context manager. `waited_s` is the time spent waiting; `acquired` is True while held.
    `inherit_pid`: a parent that holds the lock for the whole session (see PG6_BOOT_LOCK_HELD_BY); when the lock
    file is owned by that live pid this lock counts as held (`inherited`) and releasing it does nothing."""

    def __init__(self, directory: Path, name: str = "", timeout_s: float = DEFAULT_TIMEOUT_MIN * 60,
                 poll_s: float = 2.0, out=None, pid: int | None = None, inherit_pid: int | None = None):
        self.path = Path(directory) / "boot.lock"
        self.name, self.timeout_s, self.poll_s = name, timeout_s, poll_s
        self.out = out if out is not None else sys.stderr
        self.pid = os.getpid() if pid is None else pid
        self.inherit_pid = inherit_pid
        self.waited_s = 0.0
        self.broke_stale = False
        self.acquired = False
        self.inherited = False

    def _try_create(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"pid": self.pid, "started": time.time(), "name": self.name}, f)
        return True

    def acquire(self) -> None:
        t0 = time.monotonic()
        announced = False
        while True:
            if self._try_create():
                break
            owner = read_owner(self.path)
            if self.inherit_pid and owner and owner.get("pid") == self.inherit_pid and owner_alive(owner):
                self.inherited = self.acquired = True
                return
            if owner is None:  # unreadable: the creator may be mid-write, so only break it when old
                try:
                    stale = time.time() - self.path.stat().st_mtime > 10
                except OSError:
                    continue
            else:
                stale = not owner_alive(owner)
            if stale:
                print(f"[boot-lock] breaking stale lock (owner {owner})", file=self.out, flush=True)
                self.broke_stale = True
                try:
                    self.path.unlink()
                except OSError:
                    pass
                continue
            waited = time.monotonic() - t0
            if waited >= self.timeout_s:
                raise TimeoutError(f"boot lock {self.path} still held by {describe_owner(owner)} after {waited:.0f} s; "
                                   "use --no-boot-lock / PG6_NO_BOOT_LOCK=1 to run in parallel")
            if not announced:
                print(f"[boot-lock] waiting: another boot holds the lock ({describe_owner(owner)}); "
                      f"timeout {self.timeout_s:.0f} s", file=self.out, flush=True)
                announced = True
            time.sleep(self.poll_s)
        self.waited_s = time.monotonic() - t0
        self.acquired = True
        atexit.register(self.release)
        if announced:
            print(f"[boot-lock] acquired after {self.waited_s:.0f} s", file=self.out, flush=True)

    def release(self) -> None:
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


def status(directory: Path) -> dict:
    """{"held", "path", "owner", "stale"}: `held` is False when there is no lock file and when it is stale."""
    path = Path(directory) / "boot.lock"
    if not path.exists():
        return {"held": False, "path": str(path), "owner": None, "stale": False}
    owner = read_owner(path)
    try:
        stale = (time.time() - path.stat().st_mtime > 10) if owner is None else not owner_alive(owner)
    except OSError:
        return {"held": False, "path": str(path), "owner": None, "stale": False}
    return {"held": not stale, "path": str(path), "owner": owner, "stale": stale}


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
    ap.add_argument("--dir", type=Path, help="lock directory (default: $PG6_BOOT_LOCK_DIR, then LOCALAPPDATA\\playgta6, then ~/.cache/playgta6)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("status", help="print who holds the lock (exit 0 free, 1 held)")
    st.add_argument("--json", action="store_true")
    wt = sub.add_parser("wait", help="wait until the lock is free (exit 3 on timeout)")
    wt.add_argument("--timeout-min", type=float, default=DEFAULT_TIMEOUT_MIN)
    rn = sub.add_parser("run", help="hold the lock while a command runs")
    rn.add_argument("--name", default="", help="label shown to waiting boots (default: the command's file name)")
    rn.add_argument("--timeout-min", type=float, default=DEFAULT_TIMEOUT_MIN)
    rn.add_argument("command", nargs=argparse.REMAINDER, help="-- CMD ARGS...")
    args = ap.parse_args(argv)
    directory = args.dir or lock_dir(env)
    if args.cmd == "status":
        info = status(directory)
        if args.json:
            print(json.dumps(info))
        elif info["held"]:
            print(f"held: {describe_owner(info['owner'])}")
        else:
            print("free" + (" (a stale lock file is left; the next boot breaks it)" if info["stale"] else ""))
        return 1 if info["held"] else 0
    if args.cmd == "wait":
        return 0 if wait_free(directory, args.timeout_min * 60) else 3
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not cmd:
        ap.error("run: give a command after --")
    if disabled(env):
        return subprocess.call(cmd)
    try:
        with BootLock(directory, args.name or Path(cmd[0]).name, args.timeout_min * 60) as lock:
            return subprocess.call(cmd, env={**env, HELD_BY_ENV: str(lock.pid)})
    except TimeoutError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
