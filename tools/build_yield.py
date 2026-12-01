#!/usr/bin/env python3
"""Builds yield to perf boots: a compiler tree runs below normal priority and does not start new compile steps while a
perf-lane boot holds the machine-wide boot lock (tools/boot_lock.py).

With many agents on one PC a build next to a perf boot burns the cores the boot's timings depend on (every A/B comes back
HOST BUSY). Two measures, neither kills anything:

* Priority: every compiler process this repo's build entry points start (cmake / ninja / msbuild / cargo / emcc / llc / clang)
  is created with BELOW_NORMAL_PRIORITY_CLASS on Windows (`PLAYGTA6_BUILD_PRIORITY=idle` for IDLE, `normal` to opt out). A child
  inherits its parent's class, so the whole compiler tree is covered.
* Pause: before a build step starts, `YieldGate.wait` blocks while a live perf-lane boot holds `boot.lock`, for at most
  `PLAYGTA6_BUILD_YIELD_MAX_WAIT_MIN` minutes (default 15; a queue of boots must not starve a build for good). When that time
  is up and the lock is still held the gate gives up pausing for the rest of the run and caps the remaining steps at
  `PLAYGTA6_BUILD_YIELD_JOBS` parallel jobs (default 2): `--parallel N` of a cmake build is lowered, and at most that many
  steps from `YieldGate.slot` run at once. `PLAYGTA6_BUILD_YIELD=off` switches the pause and the cap off (priority stays).

The correctness lane does not make a build wait: those boots share the PC and their timings are not evidence.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boot_lock  # noqa: E402

PRIORITY_ENV = "PLAYGTA6_BUILD_PRIORITY"
YIELD_ENV = "PLAYGTA6_BUILD_YIELD"
MAX_WAIT_ENV = "PLAYGTA6_BUILD_YIELD_MAX_WAIT_MIN"
CAP_JOBS_ENV = "PLAYGTA6_BUILD_YIELD_JOBS"
PRIORITIES = ("below_normal", "idle", "normal")
DEFAULT_PRIORITY = "below_normal"
DEFAULT_MAX_WAIT_MIN = 15.0
DEFAULT_CAP_JOBS = 2
POLL_S = 5.0
CACHE_S = 2.0  # the lock is read at most this often however many compile threads ask
WIN_PRIORITY_FLAGS = {"below_normal": 0x00004000, "idle": 0x00000040, "normal": 0}  # *_PRIORITY_CLASS


def priority_for(env: Mapping[str, str]) -> str:
    """The configured build priority; an unknown value falls back to the default."""
    value = (env.get(PRIORITY_ENV) or "").strip().lower().replace("-", "_")
    return value if value in PRIORITIES else DEFAULT_PRIORITY


def creation_flags(env: Mapping[str, str] | None = None, windows: bool | None = None) -> int:
    """`subprocess` creationflags that start a compiler tree at the configured priority (0 off Windows or for `normal`)."""
    on_windows = sys.platform == "win32" if windows is None else windows
    if not on_windows:
        return 0
    return WIN_PRIORITY_FLAGS[priority_for(os.environ if env is None else env)]


def popen_kwargs(env: Mapping[str, str] | None = None, windows: bool | None = None) -> dict:
    flags = creation_flags(env, windows)
    return {"creationflags": flags} if flags else {}


def yield_enabled(env: Mapping[str, str]) -> bool:
    return (env.get(YIELD_ENV) or "").strip().lower() not in ("0", "off", "no", "false")


def max_wait_s(env: Mapping[str, str]) -> float:
    try:
        return max(0.0, float(env.get(MAX_WAIT_ENV, DEFAULT_MAX_WAIT_MIN))) * 60.0
    except ValueError:
        return DEFAULT_MAX_WAIT_MIN * 60.0


def cap_jobs(env: Mapping[str, str]) -> int:
    try:
        return max(1, int(env.get(CAP_JOBS_ENV, DEFAULT_CAP_JOBS)))
    except ValueError:
        return DEFAULT_CAP_JOBS


def perf_holder(env: Mapping[str, str], alive=boot_lock.pid_alive, start_time=boot_lock.proc_start_time) -> dict | None:
    """The live perf-lane boot that holds `boot.lock`, or None (free, stale, boot lock disabled, or held by the session
    this build belongs to: PG6_BOOT_LOCK_HELD_BY)."""
    if boot_lock.disabled(env):
        return None
    try:
        owner = boot_lock.read_owner(boot_lock.lock_dir(env) / "boot.lock")
    except OSError:
        return None
    if not owner or not boot_lock.owner_alive(owner, alive, start_time):
        return None
    if owner.get("pid") in (boot_lock.held_by_env(env), os.getpid()):
        return None
    return owner


def capped_argv(argv: Sequence[str], cap: int) -> list[str]:
    """`argv` with a cmake `--parallel N` / `-j N` lowered to `cap`."""
    out = list(argv)
    for i, arg in enumerate(out[:-1]):
        if arg in ("--parallel", "-j") and out[i + 1].isdigit():
            out[i + 1] = str(min(int(out[i + 1]), cap))
    return out


class YieldGate:
    """Pauses build steps while a perf boot runs; thread safe. `holder` is the lock probe, `sleep` / `mono` the clock (tests)."""

    def __init__(self, env: Mapping[str, str] | None = None, holder: Callable[[], dict | None] | None = None,
                 sleep=time.sleep, mono=time.monotonic, out=None, poll_s: float = POLL_S):
        self.env = os.environ if env is None else env
        self.holder = holder if holder is not None else (lambda: perf_holder(self.env))
        self.sleep, self.mono, self.out, self.poll_s = sleep, mono, out, poll_s
        self.enabled = yield_enabled(self.env)
        self.limit_s = max_wait_s(self.env)
        self.cap = cap_jobs(self.env)
        self.waited_s = 0.0
        self.pauses = 0
        self.gave_up = False  # the pause budget is spent and the lock was still held: steps now run capped
        self._lock = threading.Lock()
        self._checked_at = -1e9
        self._held: dict | None = None
        self._slots = threading.BoundedSemaphore(self.cap)

    def _say(self, text: str) -> None:
        print(f"[build-yield] {text}", file=self.out if self.out is not None else sys.stderr, flush=True)

    def _probe(self) -> dict | None:
        now = self.mono()
        with self._lock:
            if now - self._checked_at >= CACHE_S:
                self._held = self.holder()
                self._checked_at = now
            return self._held

    def wait(self) -> float:
        """Blocks while a perf boot holds the lock, up to the budget; returns the seconds waited (0 when it was free)."""
        if not self.enabled or self.gave_up or self._probe() is None:
            return 0.0
        start = self.mono()
        owner = self._held or {}
        self._say(f"a perf boot holds the boot lock ({owner.get('name') or 'pid ' + str(owner.get('pid'))}); "
                  f"pausing new build steps (up to {self.limit_s / 60:.0f} min), then continuing at {self.cap} job(s)")
        with self._lock:
            self.pauses += 1
        while True:
            self.sleep(self.poll_s)
            elapsed = self.mono() - start
            with self._lock:
                self._checked_at = -1e9  # re-read the lock now, not the cached value
            if self._probe() is None:
                break
            if elapsed >= self.limit_s:
                self.gave_up = True
                self._say(f"still held after {elapsed / 60:.0f} min; continuing at {self.cap} job(s), below normal priority")
                break
        waited = self.mono() - start
        with self._lock:
            self.waited_s += waited
        return waited

    def argv(self, argv: Sequence[str]) -> list[str]:
        """`argv` after the pause, with its parallelism capped once the gate gave up."""
        self.wait()
        return capped_argv(argv, self.cap) if self.gave_up else list(argv)

    @contextmanager
    def slot(self) -> Iterator[None]:
        """Wraps one build step: pauses first, and after a give-up lets at most `cap` steps run at once."""
        self.wait()
        if not self.gave_up:
            yield
            return
        with self._slots:
            yield


_GATE: YieldGate | None = None
_GATE_GUARD = threading.Lock()


def gate() -> YieldGate:
    """The process-wide gate (one pause budget per build run)."""
    global _GATE
    with _GATE_GUARD:
        if _GATE is None:
            _GATE = YieldGate()
        return _GATE


def run(argv: Sequence[str], **kwargs):
    """`subprocess.run` for a build step: waits while a perf boot holds the lock and starts the tree below normal priority."""
    import subprocess  # noqa: PLC0415

    g = gate()
    with g.slot():
        flags = popen_kwargs().get("creationflags", 0)
        if flags:
            kwargs["creationflags"] = kwargs.get("creationflags", 0) | flags
        return subprocess.run(g.argv(argv), **kwargs)


def main(argv: list[str] | None = None) -> int:
    """`build_yield.py run -- CMD...` runs CMD as a build step (for PowerShell and other callers); `status` prints the settings."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["status"]:
        holder = perf_holder(os.environ)
        g = YieldGate()
        print(f"priority: {priority_for(os.environ)}; pause: {'on' if g.enabled else 'off'} (max {g.limit_s / 60:g} min, "
              f"then {g.cap} job(s)); perf boot holds the lock: "
              + (boot_lock.describe_owner(holder) if holder else "no"))
        return 0
    if args[:1] != ["run"] or "--" not in args or args.index("--") == len(args) - 1:
        print(__doc__.split("\n\n")[0] + "\nusage: build_yield.py status | run -- CMD...", file=sys.stderr)
        return 2
    cmd = args[args.index("--") + 1:]
    try:
        return run(cmd).returncode
    except OSError as exc:
        print(f"cannot run {cmd[0]}: {exc}", file=sys.stderr)
        return 127


if __name__ == "__main__":
    sys.exit(main())
