#!/usr/bin/env python3
"""Tell a boot that ran on a busy host from a clean one (#663).

A host running a build (cl.exe / ninja / cargo / rustc) makes a boot 3.5-7x slower from the very start: TLS_INIT
1.2 s instead of ~0.34 s, FIRST_PRESENT 12 s instead of ~3 s, guest sleeps overshoot in 8-16 ms buckets. The boot
lock only serialises boots, not builds, so A/B numbers taken that way mislead.

  sample()     a cheap look at the host at boot start: overall CPU % over ~0.25 s and a count of build processes
               (stdlib only: ctypes GetSystemTimes + tasklist on Windows, /proc/loadavg + ps elsewhere). The build
               processes are information only: an idle MSBuild.exe node-reuse process does not slow a boot.
  LoadWindow   per-process CPU time sampled at the start of the boot, every few seconds and at the end (ctypes
               Toolhelp32 + GetProcessTimes on Windows, /proc/<pid>/stat elsewhere). Its summary is what other
               processes (everything outside the boot's own process tree) actually used during the boot: average
               cores, % of all cores, the top consumers.
  verdict()    host_loaded = TLS_INIT or FIRST_PRESENT beyond `factor` x their reference, or the guest_sleep
               overshoot p90 above a limit, or other processes using more than `other_cores` cores on average (or
               `other_pct` % of all cores) during the window. Fields it does not find in the report are skipped.

The result goes into boot-report.json as `host_loaded` (bool) and `host_load` (start sample, window summary, reasons,
limits).
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boot_summary  # noqa: E402

DEFAULT_TLS_INIT_MS = 340.0
DEFAULT_FIRST_PRESENT_MS = 3000.0
DEFAULT_FACTOR = 2.0
DEFAULT_OVERSHOOT_P90_MS = 2.0
BUILD_PROCESSES = ("cl.exe", "link.exe", "ninja.exe", "cargo.exe", "rustc.exe", "cmake.exe", "clang.exe", "clang++.exe", "ld.lld.exe")
CPU_SAMPLE_S = 0.25
DEFAULT_OTHER_CORES = 1.0
DEFAULT_OTHER_PCT = 15.0
WINDOW_INTERVAL_S = 5.0
WINDOW_MIN_S = 1.0   # a shorter window says nothing about the average load
WINDOW_TOP = 5


def _system_times() -> tuple[int, int] | None:
    """(busy, total) 100 ns ticks since boot on Windows; None elsewhere."""
    if sys.platform != "win32":
        return None
    class FILETIME(ctypes.Structure):
        _fields_ = [("lo", ctypes.c_uint32), ("hi", ctypes.c_uint32)]
    idle, kernel, user = FILETIME(), FILETIME(), FILETIME()
    if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        return None
    val = lambda f: (f.hi << 32) | f.lo
    total = val(kernel) + val(user)  # kernel time includes idle
    return total - val(idle), total


def _cpu_pct() -> float | None:
    if sys.platform == "win32":
        a = _system_times()
        if a is None:
            return None
        time.sleep(CPU_SAMPLE_S)
        b = _system_times()
        if b is None or b[1] <= a[1]:
            return None
        return round(100.0 * (b[0] - a[0]) / (b[1] - a[1]), 1)
    try:
        return round(100.0 * os.getloadavg()[0] / (os.cpu_count() or 1), 1)
    except (OSError, AttributeError):
        return None


def _process_names() -> list[str] | None:
    cmd = ["tasklist", "/FO", "CSV", "/NH"] if sys.platform == "win32" else ["ps", "-A", "-o", "comm="]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    if sys.platform == "win32":
        return [ln.split('","', 1)[0].lstrip('"').lower() for ln in out.splitlines() if ln.strip()]
    return [Path(ln.strip()).name.lower() for ln in out.splitlines() if ln.strip()]


def count_build_processes(names: list[str] | None) -> dict[str, int]:
    """Count of each build tool among the process image names (non-Windows names are matched without .exe)."""
    if not names:
        return {}
    wanted = {n[:-4] if n.endswith(".exe") else n: n for n in BUILD_PROCESSES}
    out: dict[str, int] = {}
    for name in names:
        key = name[:-4] if name.endswith(".exe") else name
        if key in wanted:
            out[wanted[key]] = out.get(wanted[key], 0) + 1
    return out


def sample() -> dict[str, Any]:
    """Host state right now. Never raises; a field it could not read is None / empty."""
    cpu = _cpu_pct()
    procs = count_build_processes(_process_names())
    return {"cpu_pct": cpu, "build_processes": procs, "build_process_count": sum(procs.values()),
            "cpus": os.cpu_count()}


# --- per-process CPU time over the boot -----------------------------------------------------------------------------
# A snapshot is {"t": monotonic s, "sys": (busy, total) system ticks | None, "procs": {(pid, created): (name, cpu)},
# "parents": {pid: ppid}}; cpu is user + kernel time in 100 ns units.

Snapshot = dict


def _win_process_snapshot() -> Snapshot:
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class ENTRY(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("pid", wintypes.DWORD),
                    ("heap", ctypes.c_void_p), ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
                    ("ppid", wintypes.DWORD), ("pri", ctypes.c_long), ("flags", wintypes.DWORD),
                    ("exe", ctypes.c_wchar * 260)]

    class FT(ctypes.Structure):
        _fields_ = [("lo", wintypes.DWORD), ("hi", wintypes.DWORD)]

    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.Process32FirstW.argtypes = k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(ENTRY)]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(FT)] * 4
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    val = lambda f: (f.hi << 32) | f.lo  # noqa: E731
    procs: dict[tuple[int, int], tuple[str, int]] = {}
    parents: dict[int, int] = {}
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
    if snap in (None, wintypes.HANDLE(-1).value):
        return {"t": time.monotonic(), "sys": _system_times(), "procs": procs, "parents": parents}
    try:
        e = ENTRY()
        e.size = ctypes.sizeof(ENTRY)
        ok = k32.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            parents[e.pid] = e.ppid
            h = k32.OpenProcess(0x1000, False, e.pid) if e.pid else None  # PROCESS_QUERY_LIMITED_INFORMATION
            if h:
                created, ex, kern, user = FT(), FT(), FT(), FT()
                if k32.GetProcessTimes(h, *(ctypes.byref(x) for x in (created, ex, kern, user))):
                    procs[(e.pid, val(created))] = (e.exe.lower(), val(kern) + val(user))
                k32.CloseHandle(h)
            ok = k32.Process32NextW(snap, ctypes.byref(e))
    finally:
        k32.CloseHandle(snap)
    return {"t": time.monotonic(), "sys": _system_times(), "procs": procs, "parents": parents}


def _posix_process_snapshot() -> Snapshot:
    tick = 1e7 / (os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100)
    procs: dict[tuple[int, int], tuple[str, int]] = {}
    parents: dict[int, int] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            text = (entry / "stat").read_text(encoding="utf-8", errors="replace")
            name = text[text.index("(") + 1:text.rindex(")")]
            f = text[text.rindex(")") + 2:].split()  # f[0] is field 3 (state)
            pid = int(entry.name)
            parents[pid] = int(f[1])
            procs[(pid, int(f[19]))] = (name.lower(), int((int(f[11]) + int(f[12])) * tick))
        except (OSError, ValueError, IndexError):
            continue
    sys_times = None
    try:
        v = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
        sys_times = (sum(v) - v[3] - v[4], sum(v))  # busy = all but idle and iowait
    except (OSError, ValueError, IndexError):
        pass
    return {"t": time.monotonic(), "sys": sys_times, "procs": procs, "parents": parents}


def process_snapshot() -> Snapshot:
    """CPU time of every process we may query, now. Never raises: a failed listing is an empty snapshot."""
    try:
        return _win_process_snapshot() if sys.platform == "win32" else _posix_process_snapshot()
    except (OSError, ValueError, AttributeError):
        return {"t": time.monotonic(), "sys": None, "procs": {}, "parents": {}}


def descendants(roots: set[int], parents: dict[int, int]) -> set[int]:
    """`roots` and every process below them in the parent map (pid -> ppid)."""
    out = set(roots)
    grew = True
    while grew:
        grew = False
        for pid, ppid in parents.items():
            if ppid in out and pid not in out:
                out.add(pid)
                grew = True
    return out


class LoadWindow:
    """What other processes used while a boot ran: snapshots at start, every `interval_s` and at stop.

    `own` pids and everything below them (the boot's process tree) are not counted. Keeps only the first snapshot and
    the latest value per process, so a long play session stays small."""

    def __init__(self, own: set[int] | None = None, interval_s: float = WINDOW_INTERVAL_S,
                 snapshot: Callable[[], Snapshot] = process_snapshot, cpus: int | None = None):
        self.own = set(own) if own is not None else {os.getpid()}
        self.interval_s, self.snapshot, self.cpus = interval_s, snapshot, cpus or os.cpu_count() or 1
        self.first: Snapshot | None = None
        self.prev: Snapshot | None = None
        self.last: Snapshot | None = None
        self.seen: dict[tuple[int, int], tuple[str, int]] = {}
        self.parents: dict[int, int] = {}
        self.samples = 0
        self.peak_cores = 0.0
        self.build_peak = 0  # most build-tool processes (cl, ninja, cargo, ...) outside this boot at one snapshot
        self.build_peak_names: dict[str, int] = {}
        self.build_sum = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _mine(self) -> set[int]:
        return descendants(self.own, self.parents)

    def poll(self) -> None:
        """Take one snapshot (also what the background thread calls every interval)."""
        snap = self.snapshot()
        self.parents.update(snap.get("parents") or {})
        if self.first is None:
            self.first = snap
        elif self.prev is not None and snap["t"] > self.prev["t"]:
            mine = self._mine()
            used = sum(max(0, cpu - self.prev["procs"][k][1]) for k, (_name, cpu) in snap["procs"].items()
                       if k[0] not in mine and k in self.prev["procs"])
            self.peak_cores = max(self.peak_cores, used / 1e7 / (snap["t"] - self.prev["t"]))
        mine = self._mine()
        builds = count_build_processes([name for (pid, _created), (name, _cpu) in snap["procs"].items() if pid not in mine])
        total = sum(builds.values())
        self.build_sum += total
        if total > self.build_peak:
            self.build_peak, self.build_peak_names = total, builds
        self.seen.update(snap["procs"])
        self.prev = self.last = snap
        self.samples += 1

    def start(self, background: bool = True) -> "LoadWindow":
        self.poll()
        if background:
            self._thread = threading.Thread(target=self._run, name="host-load-window", daemon=True)
            self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.poll()
            except Exception:  # noqa: BLE001 - a sampling hiccup must never take the boot down
                pass

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        try:
            self.poll()
        except Exception:  # noqa: BLE001
            pass
        return self.summary()

    def summary(self) -> dict[str, Any]:
        """{duration_s, cpus, overall_cpu_pct, other_cores, other_pct, peak_other_cores, top, samples, build_processes};
        the load fields are None for a window too short (or too empty) to say anything. `build_processes` is how many build
        tools (BUILD_PROCESSES) ran outside the boot's tree: the most at one snapshot (and which) and the mean over them."""
        out: dict[str, Any] = {"duration_s": None, "cpus": self.cpus, "samples": self.samples, "overall_cpu_pct": None,
                               "other_cores": None, "other_pct": None, "peak_other_cores": None, "top": [],
                               "build_processes": {"peak": self.build_peak, "peak_by_name": self.build_peak_names,
                                                   "mean": round(self.build_sum / self.samples, 1) if self.samples else None}}
        first, last = self.first, self.last
        if first is None or last is None or last["t"] - first["t"] < WINDOW_MIN_S or not first["procs"]:
            return out
        dur = last["t"] - first["t"]
        out["duration_s"] = round(dur, 1)
        if first.get("sys") and last.get("sys") and last["sys"][1] > first["sys"][1]:
            out["overall_cpu_pct"] = round(100.0 * (last["sys"][0] - first["sys"][0]) / (last["sys"][1] - first["sys"][1]), 1)
        mine = self._mine()
        by_name: dict[str, dict[str, Any]] = {}
        for key, (name, cpu) in self.seen.items():
            if key[0] in mine:
                continue
            used = cpu - first["procs"].get(key, ("", 0))[1]  # a process absent at the start began inside the window
            if used > 0:
                row = by_name.setdefault(name, {"name": name, "cores": 0.0, "count": 0})
                row["cores"] += used / 1e7 / dur
                row["count"] += 1
        total = sum(r["cores"] for r in by_name.values())
        out["other_cores"] = round(total, 3)
        out["other_pct"] = round(100.0 * total / self.cpus, 1)
        out["peak_other_cores"] = round(self.peak_cores, 3)
        out["top"] = [{"name": r["name"], "cores": round(r["cores"], 3), "count": r["count"]}
                      for r in sorted(by_name.values(), key=lambda r: -r["cores"])[:WINDOW_TOP]]
        return out


def window_for(real: bool) -> LoadWindow | None:
    """A started window around this process's boot, or None for tests / fake runners that never launch one."""
    return LoadWindow().start() if real else None


def top_text(window: dict[str, Any] | None) -> str:
    """"cl.exe 1.80 (x3), link.exe 0.40" - the top consumers, in cores."""
    return ", ".join(f"{t['name']} {t['cores']:.2f}" + (f" (x{t['count']})" if t.get("count", 1) > 1 else "")
                     for t in (window or {}).get("top") or [])


def _milestone_ms(report: dict[str, Any], name: str) -> float | None:
    for m in report.get("milestones") or []:
        if isinstance(m, dict) and m.get("milestone") == name and isinstance(m.get("elapsed_ms"), (int, float)):
            return float(m["elapsed_ms"])
    fp = report.get("first_present")
    if name == "FIRST_PRESENT" and isinstance(fp, dict) and isinstance(fp.get("elapsed_ms"), (int, float)):
        return float(fp["elapsed_ms"])
    return None


def verdict(report: dict[str, Any], start: dict[str, Any] | None = None, window: dict[str, Any] | None = None, *,
            tls_ref_ms: float = DEFAULT_TLS_INIT_MS, first_present_ref_ms: float = DEFAULT_FIRST_PRESENT_MS,
            factor: float = DEFAULT_FACTOR, overshoot_p90_ms: float = DEFAULT_OVERSHOOT_P90_MS,
            other_cores: float = DEFAULT_OTHER_CORES, other_pct: float = DEFAULT_OTHER_PCT) -> dict[str, Any]:
    """{"host_loaded": bool, "reasons": [...], ...}; reasons name the measured value against its limit."""
    reasons: list[str] = []
    tls = _milestone_ms(report, "TLS_INIT")
    if tls is not None and tls > factor * tls_ref_ms:
        reasons.append(f"TLS_INIT {tls:.0f} ms > {factor * tls_ref_ms:.0f} ms ({factor:g}x {tls_ref_ms:.0f})")
    fp = _milestone_ms(report, "FIRST_PRESENT")
    if fp is not None and fp > factor * first_present_ref_ms:
        reasons.append(f"FIRST_PRESENT {fp / 1000:.1f} s > {factor * first_present_ref_ms / 1000:.1f} s "
                       f"({factor:g}x {first_present_ref_ms / 1000:.1f})")
    blk = report.get("guest_sleep")
    p90 = boot_summary.overshoot_quantile(blk, 0.9) if isinstance(blk, dict) else None
    if p90 is not None and p90 > overshoot_p90_ms:
        reasons.append(f"guest_sleep overshoot p90 <={p90:g} ms > {overshoot_p90_ms:g} ms")
    oc, op = (window or {}).get("other_cores"), (window or {}).get("other_pct")
    if isinstance(oc, (int, float)) and isinstance(op, (int, float)) and (oc > other_cores or op > other_pct):
        top = top_text(window)
        reasons.append(f"other processes used {oc:.1f} cores on average ({op:.0f}% of {window.get('cpus')} cores) over "
                       f"{window.get('duration_s')} s, limit {other_cores:g} cores / {other_pct:g}%"
                       + (f" (top: {top})" if top else ""))
    out: dict[str, Any] = {
        "host_loaded": bool(reasons), "reasons": reasons,
        "limits": {"tls_init_ms": factor * tls_ref_ms, "first_present_ms": factor * first_present_ref_ms,
                   "sleep_overshoot_p90_ms": overshoot_p90_ms, "other_cores": other_cores, "other_pct": other_pct},
    }
    if start:
        out["start"] = start
    if window:
        out["window"] = window
    return out


def annotate(report: dict[str, Any], start: dict[str, Any] | None = None, window: dict[str, Any] | None = None,
             **limits: float) -> dict[str, Any]:
    """Set report["host_loaded"] and report["host_load"]; returns the verdict."""
    v = verdict(report, start, window, **limits)
    report["host_loaded"] = v["host_loaded"]
    report["host_load"] = {k: v[k] for k in v if k != "host_loaded"}
    return v


def start_text(start: dict[str, Any] | None) -> str:
    if not start:
        return "no start sample"
    cpu = start.get("cpu_pct")
    procs = start.get("build_processes") or {}
    return (f"CPU {cpu:.0f}% at start" if isinstance(cpu, (int, float)) else "CPU n/a at start") + ", " + (
        f"{start.get('build_process_count', 0)} build process(es) present, info only (" + ", ".join(f"{k} x{v}" for k, v in sorted(procs.items())) + ")"
        if procs else "no build processes")


def build_text(window: dict[str, Any] | None) -> str:
    """", up to 6 build process(es) during the boot (cl.exe x4, ninja.exe x2)" when builds ran next to it, else ""."""
    bp = (window or {}).get("build_processes") or {}
    if not bp.get("peak"):
        return ""
    names = ", ".join(f"{k} x{v}" for k, v in sorted(bp.get("peak_by_name", {}).items()))
    return f", up to {bp['peak']} build process(es) during the boot ({names}; builds yield to perf boots: docs/FLAGS.md)"


def warning_lines(report: dict[str, Any]) -> list[str]:
    if not report.get("host_loaded"):
        return []
    hl = report.get("host_load") if isinstance(report.get("host_load"), dict) else {}
    return ["WARNING: host was loaded during this boot; its timings are unreliable for A/B ("
            + "; ".join(hl.get("reasons") or ["no reason recorded"]) + "). " + start_text(hl.get("start"))
            + build_text(hl.get("window"))
            + ". Rerun with the machine idle (no builds)."]


def sampler_for(real: bool) -> Callable[[], dict[str, Any]]:
    """sample, or an empty sampler for tests / fake runners that never launch a real boot."""
    return sample if real else dict


if __name__ == "__main__":
    import json
    print(json.dumps(sample(), indent=2))
