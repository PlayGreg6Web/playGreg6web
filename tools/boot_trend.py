#!/usr/bin/env python3
"""One table over many boot reports: settings, busy host, how far it got, time to 3D, frame time, errors, Chrome limits.

Usage:
  tools/boot_trend.py --root H:/ [--pattern 'pg6*'] [--prebuilt-dir DIR] [--since 2026-12-01|3d]
                      [--include-busy-in-summary] [--out FILE]

Finds runs like tools/run_history.py (<root>/<pattern>/runs/*/boot-report.json plus the prebuilt runs) and writes a
Markdown report: a five-line summary (first half of the runs against the second half: frame time, time to 3D and the
three Chrome limits), then one row per run. Per run: commit, settings (the run's flags without paths), host busy or
ok (`host_loaded`), the furthest screen reached, time to the first sustained 3D scene, fps p50 and frame ms, GPU
errors, and the peak of threads / host private RAM / GPU local memory as a percent of the Chrome ceiling
(`browser_parity.peaks`, or for older reports the `browser_parity_findings` value against the critical limit; `-`
when the report holds neither; findings exist only for peaks above the warn level, so the findings-based medians
lean high). A fault of kind stop_requested / dispatch_limit / wall_time_limit is the run's own limit and counts as
ended, not as a fault. The summary medians skip runs flagged busy unless --include-busy-in-summary.
Read-only: nothing is written into a run directory. Output holds counts and names only (no game bytes).
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boot_summary as bs  # noqa: E402
import browser_parity_guard as bpg  # noqa: E402
import data_root  # noqa: E402
import run_history as rh  # noqa: E402
import screen_flow as sf  # noqa: E402

COLUMNS = ["time", "run", "commit", "preset", "settings", "host", "reached", "to_3d_s", "fps_p50", "frame_ms",
           "gpu_errors", "threads_pct", "host_ram_pct", "gpu_mem_pct", "ended"]
PATH_FLAGS = frozenset({"program-dir", "name", "game-dir", "report", "summary", "input-script", "shader-pack",
                        "record-indirect-targets", "watchdog-ms", "out", "trace", "trace-out"})
LIMITS = bpg.BrowserParityThresholds()
# (column, parity peak key, guard finding code -> critical limit)
CHROME = (("threads_pct", "thread_count", {"thread_budget": LIMITS.max_threads_crit}),
          ("host_ram_pct", "host_private_bytes", {"HOST_PRIVATE_MEMORY_EXCEEDED": LIMITS.max_host_private_bytes_crit,
                                                  "host_private_memory": LIMITS.max_host_private_bytes_crit}),
          ("gpu_mem_pct", "gpu_local_bytes", {"peak_vram": LIMITS.max_peak_vram_bytes_crit}))


def settings(report: dict[str, Any]) -> str:
    """The run's flags without paths: `--flag` for a bare switch, `--flag value` for a plain value."""
    args = bs._d(report.get("run")).get("args")
    if not isinstance(args, list):
        opts = bs._d(report.get("boot_options"))
        return rh._sanitize_text(" ".join(f"--{k}" if v is True else f"--{k} {v}" for k, v in opts.items()
                                          if v is not False and v is not None and not isinstance(v, (dict, list))))
    out: list[str] = []
    i = 0
    while i < len(args):
        a = str(args[i])
        i += 1
        if not a.startswith("--"):
            continue
        flag = a[2:]
        val = None
        if i < len(args) and not str(args[i]).startswith("--"):
            val = str(args[i])
            i += 1
        if flag in PATH_FLAGS or (val and ("\\" in val or "/" in val or ":" in val[:2])):
            continue
        out.append(a + (f" {val}" if val else ""))
    return " ".join(out)


def host_state(report: dict[str, Any]) -> str:
    if "host_loaded" not in report:
        return "-"
    if not report["host_loaded"]:
        return "ok"
    reasons = bs._d(report.get("host_load")).get("reasons") or []
    return rh._sanitize_text("BUSY" + (f": {reasons[0]}" if reasons else ""))


def reached(report: dict[str, Any]) -> tuple[str, float | None]:
    """(furthest screen kind, seconds to the first sustained 3D scene or None)."""
    flow = sf.detect_from_report(report)
    scene_ms = bs._d(report.get("load_timing")).get("scene_ms")
    if not isinstance(scene_ms, (int, float)) or isinstance(scene_ms, bool):
        scene_ms = flow.get("scene_ms")
    names = [s["screen"] for s in flow.get("screens") or []]
    last = "scene" if scene_ms is not None else (names[-1] if names else flow.get("last_screen") or "-")
    return str(last), (round(scene_ms / 1000, 1) if scene_ms is not None else None)


def chrome_pcts(report: dict[str, Any]) -> dict[str, float | None]:
    peaks = bs._d(bs._d(report.get("browser_parity")).get("peaks")) or \
        bs._d(bs._d(report.get("fault_record")).get("browser_parity_peaks"))
    findings = [f for f in report.get("browser_parity_findings") or [] if isinstance(f, dict)]
    out: dict[str, float | None] = {}
    for col, key, codes in CHROME:
        m = bs._d(peaks.get(key))
        value, limit = bs._n(m.get("peak")), bs._n(m.get("limit"))
        pct = bs._n(m.get("percent")) or (value * 100 / limit if value > 0 and limit > 0 else 0.0)
        if pct <= 0:
            vals = [bs._n(f.get("value")) * 100 / codes[f["code"]] for f in findings
                    if f.get("code") in codes and bs._n(f.get("value")) > 0]
            pct = max(vals) if vals else 0.0
        out[col] = round(pct) if pct > 0 else None
    return out


def build_row(rd: Path, build: Path | None, hard_stops: str | None, prebuilt_cache: dict) -> dict[str, Any] | None:
    p = rd / "boot-report.json"
    try:
        when = p.stat().st_mtime
        report = bs.load(p)
    except (OSError, ValueError):
        return None
    if not report.get("preset") and not bs._d(report.get("run")).get("preset"):
        report["preset"] = rh._read_json(rd / "command.json").get("preset")
    base = rh.row_from_report(report, rd.name, when, rh.find_commit(report, build, _prebuilt_cache=prebuilt_cache),
                              hard_stops)
    screen, to_3d = reached(report)
    kind = bs._d(bs.fault_info(report)).get("kind")
    if kind in bpg._LIMIT_FAULT_KINDS:  # the run's own time/stop limit, not a crash
        base.update({"ended": f"limit ({kind})", "_fault": False})
    p50 = base["fps_p50"]
    base.update({"settings": settings(report), "host": host_state(report), "reached": screen, "to_3d_s": to_3d,
                 "frame_ms": round(1000 / p50, 1) if p50 else None, **chrome_pcts(report)})
    return base


def collect(pairs: list[tuple[Path, Path]], since: float | None, hard_stops: str | None) -> list[dict[str, Any]]:
    rows, cache = [], {}
    for rd, build in pairs:
        try:
            if since is not None and (rd / "boot-report.json").stat().st_mtime < since:
                continue
        except OSError:
            continue
        row = build_row(rd, build, hard_stops, cache)
        if row is not None:
            rows.append(row)
    rows.sort(key=lambda r: r["_t"])
    return rows


def _med(rows: list[dict[str, Any]], key: str) -> float | None:
    v = [r[key] for r in rows if r.get(key) is not None]
    return statistics.median(v) if v else None


def _move(a: float | None, b: float | None, unit: str, lower_is_better: bool = True) -> str:
    if a is None or b is None:
        return "no data in one half"
    verdict = "same" if a == b else ("better" if (b < a) == lower_is_better else "worse")
    return f"{a:g}{unit} -> {b:g}{unit} ({verdict})"


def summary_lines(rows: list[dict[str, Any]], include_busy: bool) -> list[str]:
    used = [r for r in rows if include_busy or not r["host"].startswith("BUSY")]
    busy = len(rows) - len([r for r in rows if not r["host"].startswith("BUSY")])
    if len(used) < 2:
        return [f"Only {len(used)} usable run(s) of {len(rows)}; no trend yet."]
    half = len(used) // 2
    old, new = used[:half], used[half:]
    ranges = f"{old[0]['time']} .. {old[-1]['time']} against {new[0]['time']} .. {new[-1]['time']}"
    lines = [f"{len(rows)} runs ({busy} flagged busy, {'kept' if include_busy else 'left out'} of the medians); "
             f"first half {len(old)} runs against second half {len(new)} runs ({ranges}).",
             "Frame time (median): " + _move(_med(old, "frame_ms"), _med(new, "frame_ms"), " ms"),
             "Time to 3D (median, runs that got there): " + _move(_med(old, "to_3d_s"), _med(new, "to_3d_s"), " s"),
             "Threads / host RAM / GPU memory against the Chrome limits (median peak): "
             + "; ".join(f"{label} " + _move(_med(old, col), _med(new, col), "%")
                         for label, col in (("threads", "threads_pct"), ("host RAM", "host_ram_pct"),
                                            ("GPU", "gpu_mem_pct"))),
             "Runs that reached 3D: " + f"{sum(1 for r in old if r['to_3d_s'] is not None)}/{len(old)} -> "
             f"{sum(1 for r in new if r['to_3d_s'] is not None)}/{len(new)}; faults: "
             f"{sum(1 for r in old if r['_fault'])} -> {sum(1 for r in new if r['_fault'])}"]
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", action="append", default=None, help="directory holding build dirs (repeatable)")
    ap.add_argument("--pattern", default="pg6*", help="build dir name glob under each --root (default pg6*)")
    data = data_root.data_root()
    la = os.environ.get("LOCALAPPDATA")
    ap.add_argument("--prebuilt-dir", default=str(data) if data else (str(Path(la) / "playgta6") if la else None),
                    help="prebuilt runs root (default $PLAYGTA6_DATA_ROOT, else %%LOCALAPPDATA%%/playgta6)")
    ap.add_argument("--since", help="ISO date/time or Nd / Nh")
    ap.add_argument("--include-busy-in-summary", action="store_true", help="count runs flagged busy in the medians")
    ap.add_argument("--out", help="write the Markdown here instead of stdout (never inside a run dir)")
    args = ap.parse_args(argv)
    pairs = rh.discover([Path(r) for r in (args.root or [])], args.pattern,
                        Path(args.prebuilt_dir) if args.prebuilt_dir else None)
    hs = bs.HARD_STOPS.read_text(encoding="utf-8") if bs.HARD_STOPS.is_file() else None
    rows = collect(pairs, rh.parse_since(args.since), hs)
    text = "\n".join(["# Boot trend", "", *[f"- {x}" for x in summary_lines(rows, args.include_busy_in_summary)], "",
                      rh.render(rows, COLUMNS, "md"), ""])
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
