#!/usr/bin/env python3
"""Audio health of a boot run, read from its console log: the runtime's `[audio] window` lines (#3285) and
any worklet underrun counters, split before / after world entry.

Usage:
  tools/audio_report.py <run dir | console.log | boot.log> [--report boot-report.json] [--world-entry SECONDS]

A window line is `[audio] window ms=10000 target_ms=30 buffered_min_ms=12 buffered_avg_ms=24 underruns=0
total_underruns=0` (one every ~10 s, emitted at the window end). Reports underruns per minute before and after
world entry (the IN_GAME milestone, else the first IN_GAME console line, else --world-entry), buffered min / avg,
the target over time, worklet counters (`underruns=` / `underrunQuanta=` / `underrunFrames=` on a worklet line)
and the XMA bad frames of the boot report's `audio` section. boot_summary.py prints the same through
`audio_lines`. Output holds counts only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

_STAMP = re.compile(r"^\s*\[\s*(\d+(?:\.\d+)?)s\]")
_WINDOW = re.compile(r"\[audio\] window\b(.*)")
_KV = re.compile(r"([A-Za-z_]+)=(-?\d+(?:\.\d+)?)")
_WORKLET_KEYS = {"underruns": "underruns", "underrunquanta": "quanta", "underrunframes": "frames",
                 "underrun_quanta": "quanta", "underrun_frames": "frames", "underruncount": "underruns"}
_WORLD_LINE = re.compile(r"\bIN_GAME\b")
_LOG_NAMES = ("console.log", "boot.log")


def _kv(text: str) -> dict[str, float]:
    return {k.lower(): float(v) for k, v in _KV.findall(text)}


def parse_log(text: str) -> dict[str, Any]:
    """Window samples, worklet counter samples and the first IN_GAME stamp of a console / boot log."""
    windows: list[dict[str, float]] = []
    worklet: list[dict[str, float]] = []
    world_s: float | None = None
    clock = 0.0  # without line stamps: the sum of the window lengths so far
    for line in text.splitlines():
        m = _STAMP.match(line)
        stamp = float(m.group(1)) if m else None
        w = _WINDOW.search(line)
        if w:
            kv = _kv(w.group(1))
            ms = kv.get("ms", 0.0)
            clock += ms / 1000
            windows.append({"t": stamp if stamp is not None else clock, "ms": ms, "target_ms": kv.get("target_ms", 0.0),
                            "min_ms": kv.get("buffered_min_ms", 0.0), "avg_ms": kv.get("buffered_avg_ms", 0.0),
                            "underruns": kv.get("underruns", 0.0), "total": kv.get("total_underruns", 0.0)})
            continue
        if world_s is None and stamp is not None and _WORLD_LINE.search(line):
            world_s = stamp
        low = line.lower()
        if "worklet" in low and "underrun" in low:
            kv = _kv(line)
            got = {name: kv[key] for key, name in _WORKLET_KEYS.items() if key in kv}
            if got:
                got["t"] = stamp if stamp is not None else -1.0
                worklet.append(got)
    return {"windows": windows, "worklet": worklet, "world_s": world_s}


def _span(ws: list[dict[str, float]]) -> dict[str, Any] | None:
    ms = sum(w["ms"] for w in ws)
    if not ws or ms <= 0:
        return None
    n = sum(w["underruns"] for w in ws)
    return {"windows": len(ws), "seconds": round(ms / 1000, 1), "underruns": int(n),
            "per_minute": round(n * 60000 / ms, 2), "buffered_min_ms": int(min(w["min_ms"] for w in ws)),
            "buffered_avg_ms": round(sum(w["avg_ms"] * w["ms"] for w in ws) / ms, 1),
            "target_max_ms": int(max(w["target_ms"] for w in ws))}


def _target_series(ws: list[dict[str, float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for w in ws:
        if not out or out[-1][1] != w["target_ms"]:
            out.append([round(w["t"], 1), w["target_ms"]])
    return out


def _worklet_summary(samples: list[dict[str, float]], world_s: float | None) -> dict[str, Any] | None:
    if not samples:
        return None
    last = samples[-1]
    out: dict[str, Any] = {k: int(v) for k, v in last.items() if k != "t"}
    if world_s is not None:
        before = [s for s in samples if 0 <= s["t"] <= world_s]
        if before:
            out["underruns_at_world_entry"] = int(before[-1].get("underruns", 0))
    return out


def summarize(text: str, report: dict[str, Any] | None = None, world_entry_s: float | None = None) -> dict[str, Any] | None:
    """The `audio_windows` summary, or None when the run has neither window lines nor worklet counters."""
    p = parse_log(text)
    report = report if isinstance(report, dict) else {}
    ws = p["windows"]
    world = world_entry_s
    if world is None:
        for m in report.get("milestones") or []:
            if isinstance(m, dict) and m.get("milestone") == "IN_GAME" and isinstance(m.get("elapsed_ms"), (int, float)):
                world = float(m["elapsed_ms"]) / 1000
                break
    if world is None:
        world = p["world_s"]
    worklet = _worklet_summary(p["worklet"], world)
    a = report.get("audio") if isinstance(report.get("audio"), dict) else {}
    xma = {k: int(a[k]) for k in ("xma_frames", "xma_frames_decoded", "xma_bad_frames", "xapu_failed_packets")
           if isinstance(a.get(k), (int, float)) and not isinstance(a.get(k), bool)}
    if not ws and not worklet:
        return None
    out: dict[str, Any] = {"world_entry_s": world, "total": _span(ws), "target_ms_over_time": _target_series(ws)}
    if world is not None:
        # a window belongs to the side its midpoint is on (its stamp is the end of the window)
        out["before_world"] = _span([w for w in ws if w["t"] - w["ms"] / 2000 < world])
        out["after_world"] = _span([w for w in ws if w["t"] - w["ms"] / 2000 >= world])
    if worklet:
        out["worklet"] = worklet
    if xma:
        out["xma"] = xma
    return out


def _span_text(label: str, s: dict[str, Any] | None) -> str | None:
    if not s:
        return None
    return (f"{label}: {s['underruns']} underruns in {s['seconds']:.0f} s = {s['per_minute']:.1f}/min, "
            f"buffered min {s['buffered_min_ms']} ms avg {s['buffered_avg_ms']:.0f} ms, target up to {s['target_max_ms']} ms")


def lines(summary: dict[str, Any] | None) -> list[str]:
    """Report lines of a `summarize` result."""
    if not summary:
        return []
    out = ["audio windows:"]
    world = summary.get("world_entry_s")
    for label, key in (("before world entry", "before_world"), ("after world entry", "after_world")):
        t = _span_text(label, summary.get(key))
        if t:
            out.append("  " + t)
    if world is None or not (summary.get("before_world") or summary.get("after_world")):
        t = _span_text("whole run (no world entry seen)", summary.get("total"))
        if t:
            out.append("  " + t)
    tg = summary.get("target_ms_over_time") or []
    if tg:
        out.append("  target ms over time: " + ", ".join(f"{int(v)}@{t:.0f}s" for t, v in tg[:12])
                   + (" ..." if len(tg) > 12 else ""))
    wk = summary.get("worklet")
    if wk:
        out.append("  worklet: " + ", ".join(f"{k} {v}" for k, v in wk.items()))
    x = summary.get("xma")
    if x:
        out.append("  xma: " + ", ".join(f"{k} {v}" for k, v in x.items()))
    return out


def from_run_dir(run: Path, report: dict[str, Any] | None = None, world_entry_s: float | None = None) -> dict[str, Any] | None:
    """Summary of the first log of the run dir (console.log, boot.log) that has audio lines."""
    for name in _LOG_NAMES:
        f = run / name
        if f.is_file():
            s = summarize(f.read_text(encoding="utf-8", errors="replace"), report, world_entry_s)
            if s:
                return s
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("path", help="run dir, console.log or boot.log")
    ap.add_argument("--report", help="boot-report.json (milestones, XMA counters); default: next to the log")
    ap.add_argument("--world-entry", type=float, help="world entry in seconds when the run does not record it")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    p = Path(args.path)
    run = p if p.is_dir() else p.parent
    rep_path = Path(args.report) if args.report else run / "boot-report.json"
    report: dict[str, Any] = {}
    if rep_path.is_file():
        try:
            report = json.loads(rep_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            report = {}
    if p.is_dir():
        s = from_run_dir(p, report, args.world_entry)
    else:
        s = summarize(p.read_text(encoding="utf-8", errors="replace"), report, args.world_entry)
    if not s:
        print("no [audio] window lines or worklet underrun counters in the log")
        return 1
    print(json.dumps(s, indent=2) if args.json else "\n".join(lines(s)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
