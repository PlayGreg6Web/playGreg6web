#!/usr/bin/env python3
"""Compare two or more boots over the same frame span, in one fixed table.

Usage:
  tools/boot_compare.py RUN RUN [RUN ...] [--draws LO-HI] [--first-seconds N]

RUN is a run dir or a boot-report.json. Boots differ a lot in length (240 s, 600 s, 1200 s) and the
frames are not all alike, so the frame rows only count presents whose draw count is in --draws (default
100-999, the heavy in-world frames) and, with --first-seconds N, only those in the first N seconds of
the run. Per frame ms are the gaps between consecutive presents.

Rows: frames, mean / median / p90 ms per frame, executor busy ms per frame and its split, render-thread
flush ms (d3d_flush span), GPU ms, device errors (root vs follow-on) and device lost.
The executor / flush / GPU rows come from `frame_breakdown`: the phase of the same draw range when the
report has one and no cutoff is set, else the 5 s windows inside the cutoff (all draws). The "basis" row
says which; do not read rows of different bases against each other. `flush precollect` is a whole-run
counter. A run is SUSPECT when the boot lock was off or when its time span (report mtime minus
elapsed_ms) overlaps another run in the list: a second playgta6 boot at the same time skews wall clock.
Output holds counts and timings only.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boot_summary as bs  # noqa: E402

SPLIT_KEYS = ("encode", "bind_groups", "textures", "events", "other")


def _n(v: Any) -> float:
    return bs._n(v)


def _d(v: Any) -> dict[str, Any]:
    return bs._d(v)


def parse_draws(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)-(\d+|inf)", text.strip())
    if not m:
        raise ValueError(f"--draws wants LO-HI (e.g. 100-999), got {text!r}")
    lo, hi = int(m.group(1)), (10 ** 12 if m.group(2) == "inf" else int(m.group(2)))
    if hi < lo:
        raise ValueError("--draws: HI is below LO")
    return lo, hi


def frame_ms(report: dict[str, Any], lo: int, hi: int, cutoff_ms: float | None) -> list[float] | None:
    """ms between each present and the one before it, for presents with lo..hi draws (None: no usable samples)."""
    s = [x for x in report.get("present_samples") or [] if isinstance(x, dict)]
    total = _n(report.get("present_samples_total"))
    if len(s) < 2 or any("draws" not in x or "wall_ms" not in x for x in s) or (total and len(s) < 0.9 * total):
        return None  # browser reports keep sparse samples: no per-frame series
    out: list[float] = []
    for prev, cur in zip(s, s[1:]):
        w = _n(cur["wall_ms"])
        if cutoff_ms is not None and w > cutoff_ms:
            break
        if lo <= _n(cur["draws"]) <= hi and w > _n(prev["wall_ms"]):
            out.append(w - _n(prev["wall_ms"]))
    return out


def _bucket_name(lo: int, hi: int) -> str:
    if hi >= 10 ** 12:
        return f"draws_{lo}_plus"
    return "draws_0" if lo == hi == 0 else f"draws_{lo}_{hi}"


def _merge(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Frame-weighted mean of the executor / flush / gpu fields of several frame_breakdown rows (a field
    that no row reports, e.g. the executor split in older reports, is left out)."""
    frames = sum(_n(r.get("frames")) for r in rows)
    if not frames:
        return {}
    fields = {"executor": lambda r: r.get("executor_ms"), "flush": lambda r: _d(r.get("spans_ms")).get("d3d_flush"),
              "gpu": lambda r: r.get("gpu_ms")}
    for k in SPLIT_KEYS:
        fields[f"split_{k}"] = lambda r, k=k: _d(r.get("executor_split_ms")).get(k)
    out = {"frames": frames}
    for name, get in fields.items():
        have = [r for r in rows if isinstance(get(r), (int, float)) and not isinstance(get(r), bool)]
        if have:
            out[name] = sum(_n(get(r)) * _n(r.get("frames")) for r in have) / sum(_n(r.get("frames")) for r in have)
    return out


def breakdown(report: dict[str, Any], lo: int, hi: int, cutoff_ms: float | None) -> tuple[dict[str, float], str]:
    """(executor / flush / gpu ms per frame, basis text) from frame_breakdown."""
    fb = _d(report.get("frame_breakdown"))
    if not fb:
        return {}, "no frame_breakdown"
    if cutoff_ms is None:
        phases = {p.get("name"): p for p in fb.get("phases") or [] if isinstance(p, dict)}
        name = _bucket_name(lo, hi)
        if name in phases:
            return _merge([phases[name]]), f"{name}, whole run"
        return _merge([phases["all"]]) if "all" in phases else {}, "all draws, whole run"
    width = _n(fb.get("window_ms")) or 5000.0
    wins = []
    for w in fb.get("windows") or []:
        m = re.fullmatch(r"t(\d+)", str(_d(w).get("name")))
        if m and int(m.group(1)) + width <= cutoff_ms:
            wins.append((int(m.group(1)) + width, w))
    if not wins:
        return {}, "no window inside the cutoff"
    covered = max(end for end, _ in wins)
    note = "" if covered >= cutoff_ms - width else f" (windows end at {covered / 1000:.0f}s)"
    return _merge([w for _, w in wins]), f"all draws, windows to {cutoff_ms / 1000:.0f}s{note}"


def error_split(report: dict[str, Any]) -> tuple[float, float | None, float]:
    """(root, follow-on or None when the report has no split, device lost)."""
    ne = _d(report.get("native_executor"))
    kinds = _d(ne.get("device_error_kinds"))
    lost = _n(ne.get("device_lost")) + _n(ne.get("device_lost_events"))
    if "root_total" in kinds:
        return _n(kinds.get("root_total")), _n(kinds.get("cascade_total")), lost
    return _n(ne.get("device_errors")), None, lost


def span_ms(report_file: Path, report: dict[str, Any]) -> tuple[float, float] | None:
    """Wall-clock span of the run in epoch ms, from the report's mtime and its elapsed_ms."""
    try:
        end = report_file.stat().st_mtime * 1000
    except OSError:
        return None
    return end - _n(report.get("elapsed_ms")), end


def report_file(path: str | Path) -> Path:
    p = Path(path)
    return p / "boot-report.json" if p.is_dir() else p


def label_of(path: str | Path) -> str:
    p = Path(path)
    return p.name if p.is_dir() else p.parent.name


def analyze(runs: list[tuple[str, Path, dict[str, Any]]], lo: int, hi: int, first_s: float | None) -> list[dict[str, Any]]:
    cutoff = first_s * 1000 if first_s is not None else None
    out = []
    for label, path, rep in runs:
        frames = frame_ms(rep, lo, hi, cutoff)
        root, follow, lost = error_split(rep)
        bd, basis = breakdown(rep, lo, hi, cutoff)
        lock = _d(rep.get("boot_lock"))
        pc_ns, presents = _n(_d(rep.get("gpu_work")).get("flush_precollect_ns")), _n(rep.get("present_samples_total"))
        out.append({
            "label": label, "elapsed_s": _n(rep.get("elapsed_ms")) / 1000,
            "frames": frames, "bd": bd, "basis": basis, "root": root, "follow": follow, "lost": lost,
            "precollect": pc_ns / 1e6 / presents if pc_ns and presents else None,
            "lock": lock, "span": span_ms(path, rep), "suspect": [],
        })
    for i, r in enumerate(out):
        if r["lock"].get("enabled") is False:
            r["suspect"].append("boot lock off")
        for j, o in enumerate(out):
            if i != j and r["span"] and o["span"] and r["span"][0] < o["span"][1] and o["span"][0] < r["span"][1]:
                r["suspect"].append(f"overlaps {o['label']}")
    return out


def _f(v: float | None, digits: int = 1) -> str:
    return "-" if v is None else f"{v:,.{digits}f}"


def table(results: list[dict[str, Any]]) -> list[tuple[str, list[str]]]:
    def col(get, digits=1):
        return [_f(get(r), digits) for r in results]

    def fr(r, fn):
        return fn(r["frames"]) if r["frames"] else None

    rows: list[tuple[str, list[str]]] = [
        ("run length s", col(lambda r: r["elapsed_s"], 0)),
        ("frames", col(lambda r: len(r["frames"]) if r["frames"] is not None else None, 0)),
        ("mean ms/frame", col(lambda r: fr(r, lambda f: sum(f) / len(f)))),
        ("median ms/frame", col(lambda r: fr(r, lambda f: bs.percentile(f, 0.5)))),
        ("p90 ms/frame", col(lambda r: fr(r, lambda f: bs.percentile(f, 0.9)))),
        ("exec/gpu basis", [r["basis"] for r in results]),
        ("executor ms/frame", col(lambda r: r["bd"].get("executor"))),
    ]
    rows += [(f"  {k}", col(lambda r, k=k: r["bd"].get(f"split_{k}"))) for k in SPLIT_KEYS]
    rows += [
        ("flush ms/frame", col(lambda r: r["bd"].get("flush"))),
        ("flush precollect ms/fr", col(lambda r: r["precollect"], 2)),
        ("gpu ms/frame", col(lambda r: r["bd"].get("gpu"))),
        ("device errors root (run)", col(lambda r: r["root"], 0)),
        ("device errors follow-on (run)", col(lambda r: r["follow"], 0)),
        ("device lost (run)", col(lambda r: r["lost"], 0)),
        ("boot lock", [("off" if r["lock"].get("enabled") is False else "on" if r["lock"] else "?")
                       + (f", waited {_n(r['lock'].get('waited_s')):.0f}s" if _n(r["lock"].get("waited_s")) else "")
                       for r in results]),
        ("verdict", ["SUSPECT" if r["suspect"] else "ok" for r in results]),
    ]
    return rows


def render(results: list[dict[str, Any]], lo: int, hi: int, first_s: float | None) -> str:
    span = f"draws {lo}-{'inf' if hi >= 10 ** 12 else hi}" + (f", first {first_s:g} s" if first_s is not None else ", whole run")
    rows = table(results)
    w0 = max(len(k) for k, _ in rows)
    widths = [max(len(r["label"]), *(len(v[i]) for _, v in rows)) for i, r in enumerate(results)]
    L = [f"span: {span}", f"{'':<{w0}}  " + "  ".join(f"{r['label']:>{w}}" for r, w in zip(results, widths))]
    for k, vals in rows:
        L.append(f"{k:<{w0}}  " + "  ".join(f"{v:>{w}}" for v, w in zip(vals, widths)))
    for r in results:
        if r["suspect"]:
            L.append(f"SUSPECT {r['label']}: " + ", ".join(r["suspect"]))
        if r["frames"] is None:
            L.append(f"note {r['label']}: no per-frame present samples, frame rows skipped")
    if first_s is None and len({round(r["elapsed_s"] / 10) for r in results}) > 1:
        lengths = ", ".join(f"{r['elapsed_s']:.0f}s" for r in results)
        L.append(f"warning: run lengths differ ({lengths}); "
                 f"compare a matched span, e.g. --first-seconds {int(min(r['elapsed_s'] for r in results))}")
    if len({r["basis"] for r in results}) > 1:
        L.append("warning: executor/flush/gpu rows use different bases; they are not comparable across those runs")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run dirs or boot-report.json files (two or more)")
    ap.add_argument("--draws", default="100-999", metavar="LO-HI", help="count only presents with this many draws (default 100-999)")
    ap.add_argument("--first-seconds", type=float, metavar="N", help="only the first N seconds of each run")
    args = ap.parse_args(argv)
    if len(args.runs) < 2:
        ap.error("give at least two runs")
    try:
        lo, hi = parse_draws(args.draws)
        runs = []
        seen: dict[str, int] = {}
        for p in args.runs:
            label = label_of(p)
            seen[label] = seen.get(label, 0) + 1
            runs.append((label if seen[label] == 1 else f"{label}#{seen[label]}", report_file(p), bs.load(p)))
        print(render(analyze(runs, lo, hi, args.first_seconds), lo, hi, args.first_seconds))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
