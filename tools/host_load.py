#!/usr/bin/env python3
"""Tell a boot that ran on a busy host from a clean one (#663).

A host running a build (cl.exe / ninja / cargo / rustc) makes a boot 3.5-7x slower from the very start: TLS_INIT
1.2 s instead of ~0.34 s, FIRST_PRESENT 12 s instead of ~3 s, guest sleeps overshoot in 8-16 ms buckets. The boot
lock only serialises boots, not builds, so A/B numbers taken that way mislead.

  sample()   a cheap look at the host at boot start: overall CPU % over ~0.25 s and a count of build processes
             (stdlib only: ctypes GetSystemTimes + tasklist on Windows, /proc/loadavg + ps elsewhere).
  verdict()  host_loaded = TLS_INIT or FIRST_PRESENT beyond `factor` x their reference, or the guest_sleep
             overshoot p90 above a limit. Fields it does not find in the report are skipped.

The result goes into boot-report.json as `host_loaded` (bool) and `host_load` (start sample, reasons, limits).
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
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


def _milestone_ms(report: dict[str, Any], name: str) -> float | None:
    for m in report.get("milestones") or []:
        if isinstance(m, dict) and m.get("milestone") == name and isinstance(m.get("elapsed_ms"), (int, float)):
            return float(m["elapsed_ms"])
    fp = report.get("first_present")
    if name == "FIRST_PRESENT" and isinstance(fp, dict) and isinstance(fp.get("elapsed_ms"), (int, float)):
        return float(fp["elapsed_ms"])
    return None


def verdict(report: dict[str, Any], start: dict[str, Any] | None = None, *,
            tls_ref_ms: float = DEFAULT_TLS_INIT_MS, first_present_ref_ms: float = DEFAULT_FIRST_PRESENT_MS,
            factor: float = DEFAULT_FACTOR, overshoot_p90_ms: float = DEFAULT_OVERSHOOT_P90_MS) -> dict[str, Any]:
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
    out: dict[str, Any] = {
        "host_loaded": bool(reasons), "reasons": reasons,
        "limits": {"tls_init_ms": factor * tls_ref_ms, "first_present_ms": factor * first_present_ref_ms,
                   "sleep_overshoot_p90_ms": overshoot_p90_ms},
    }
    if start:
        out["start"] = start
    return out


def annotate(report: dict[str, Any], start: dict[str, Any] | None = None, **limits: float) -> dict[str, Any]:
    """Set report["host_loaded"] and report["host_load"]; returns the verdict."""
    v = verdict(report, start, **limits)
    report["host_loaded"] = v["host_loaded"]
    report["host_load"] = {k: v[k] for k in v if k != "host_loaded"}
    return v


def start_text(start: dict[str, Any] | None) -> str:
    if not start:
        return "no start sample"
    cpu = start.get("cpu_pct")
    procs = start.get("build_processes") or {}
    return (f"CPU {cpu:.0f}% at start" if isinstance(cpu, (int, float)) else "CPU n/a at start") + ", " + (
        f"{start.get('build_process_count', 0)} build process(es) (" + ", ".join(f"{k} x{v}" for k, v in sorted(procs.items())) + ")"
        if procs else "no build processes")


def warning_lines(report: dict[str, Any]) -> list[str]:
    if not report.get("host_loaded"):
        return []
    hl = report.get("host_load") if isinstance(report.get("host_load"), dict) else {}
    return ["WARNING: host was loaded during this boot; its timings are unreliable for A/B ("
            + "; ".join(hl.get("reasons") or ["no reason recorded"]) + "). " + start_text(hl.get("start"))
            + ". Rerun with the machine idle (no builds)."]


def sampler_for(real: bool) -> Callable[[], dict[str, Any]]:
    """sample, or an empty sampler for tests / fake runners that never launch a real boot."""
    return sample if real else dict


if __name__ == "__main__":
    import json
    print(json.dumps(sample(), indent=2))
