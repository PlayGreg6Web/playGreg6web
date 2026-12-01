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
counter. A run is SUSPECT when the boot lock was off, when the host was loaded (`host_loaded` in the report: slow
TLS_INIT / FIRST_PRESENT or guest sleep overshoot, see tools/host_load.py) or when its time span (report mtime minus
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
_DRAWS_RE = re.compile(r"(\d+)-(\d+|inf)")
_WINDOW_NAME_RE = re.compile(r"t(\d+)")
_HOST_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/]|\\\\[^\\\s]+\\|/(?:Users|home)/[^/\s]+)[^\s\"'|,;)]*"
)


def _sanitize_text(text: str) -> str:
    """Strip local host paths and usernames from diagnostic outputs."""
    if "\\" in text or ":/" in text or "/Users/" in text or "/home/" in text:
        return _HOST_PATH_RE.sub("<path>", text)
    return text


def _n(v: Any) -> float:
    return bs._n(v)


def _d(v: Any) -> dict[str, Any]:
    return bs._d(v)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _percentile_sorted(sorted_vals: list[float], q: float) -> float:
    n = len(sorted_vals)
    if not n:
        return 0.0
    k = (n - 1) * q
    lo = int(k)
    hi = lo + 1 if lo + 1 < n else n - 1
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def parse_draws(text: str) -> tuple[int, int]:
    m = _DRAWS_RE.fullmatch(text.strip())
    if not m:
        raise ValueError(f"--draws wants LO-HI (e.g. 100-999), got {text!r}")
    lo, hi = int(m.group(1)), (10 ** 12 if m.group(2) == "inf" else int(m.group(2)))
    if hi < lo:
        raise ValueError("--draws: HI is below LO")
    return lo, hi


def frame_samples(report: dict[str, Any], cutoff_ms: float | None) -> list[tuple[int, int, float]] | None:
    """(present index, draws, ms since the present before it) of every present, up to the cutoff (None: no usable
    samples). The first present has no predecessor and is left out."""
    raw = report.get("present_samples")
    if not raw:
        return None
    total = _n(report.get("present_samples_total"))
    out: list[tuple[int, int, float]] = []
    n_dict = 0
    prev_w: float | None = None
    past_cutoff = False
    for pos, x in enumerate(raw):
        if not isinstance(x, dict):
            continue
        if "draws" not in x or "wall_ms" not in x:
            return None
        n_dict += 1
        if past_cutoff:
            continue
        w = _n(x["wall_ms"])
        if prev_w is not None:
            if cutoff_ms is not None and w > cutoff_ms:
                past_cutoff = True
            elif w > prev_w:
                out.append((int(x["index"]) if _is_num(x.get("index")) else pos, int(_n(x["draws"])), w - prev_w))
        prev_w = w
    if n_dict < 2 or (total and n_dict < 0.9 * total):
        return None  # browser reports keep sparse samples: no per-frame series
    return out


def frame_ms(report: dict[str, Any], lo: int, hi: int, cutoff_ms: float | None) -> list[float] | None:
    """ms between each present and the one before it, for presents with lo..hi draws (None: no usable samples)."""
    samples = frame_samples(report, cutoff_ms)
    return None if samples is None else [ms for _, draws, ms in samples if lo <= draws <= hi]


def _bucket_name(lo: int, hi: int) -> str:
    if hi >= 10 ** 12:
        return f"draws_{lo}_plus"
    return "draws_0" if lo == hi == 0 else f"draws_{lo}_{hi}"


def _merge(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Frame-weighted mean of the executor / flush / gpu fields of several frame_breakdown rows (a field
    that no row reports, e.g. the executor split in older reports, is left out)."""
    frames = 0.0
    w_exec = f_exec = 0.0
    w_flush = f_flush = 0.0
    w_gpu = f_gpu = 0.0
    w_split = [0.0] * len(SPLIT_KEYS)
    f_split = [0.0] * len(SPLIT_KEYS)
    for r in rows:
        fr = _n(r.get("frames"))
        frames += fr
        ev = r.get("executor_ms")
        if _is_num(ev):
            w_exec += float(ev) * fr
            f_exec += fr
        spans = r.get("spans_ms")
        if isinstance(spans, dict):
            fv = spans.get("d3d_flush")
            if _is_num(fv):
                w_flush += float(fv) * fr
                f_flush += fr
        gv = r.get("gpu_ms")
        if _is_num(gv):
            w_gpu += float(gv) * fr
            f_gpu += fr
        es = r.get("executor_split_ms")
        if isinstance(es, dict):
            for idx, k in enumerate(SPLIT_KEYS):
                sv = es.get(k)
                if _is_num(sv):
                    w_split[idx] += float(sv) * fr
                    f_split[idx] += fr
    if not frames:
        return {}
    out: dict[str, float] = {"frames": frames}
    if f_exec:
        out["executor"] = w_exec / f_exec
    if f_flush:
        out["flush"] = w_flush / f_flush
    if f_gpu:
        out["gpu"] = w_gpu / f_gpu
    for idx, k in enumerate(SPLIT_KEYS):
        if f_split[idx]:
            out[f"split_{k}"] = w_split[idx] / f_split[idx]
    return out


def breakdown(report: dict[str, Any], lo: int, hi: int, cutoff_ms: float | None) -> tuple[dict[str, float], str]:
    """(executor / flush / gpu ms per frame, basis text) from frame_breakdown."""
    fb = _d(report.get("frame_breakdown"))
    if not fb:
        return {}, "no frame_breakdown"
    if cutoff_ms is None:
        phases = {p.get("name"): p for p in fb.get("phases") or () if isinstance(p, dict)}
        name = _bucket_name(lo, hi)
        if name in phases:
            return _merge([phases[name]]), f"{name}, whole run"
        return _merge([phases["all"]]) if "all" in phases else {}, "all draws, whole run"
    width = _n(fb.get("window_ms")) or 5000.0
    wins = []
    covered = 0.0
    win_match = _WINDOW_NAME_RE.fullmatch
    for w in fb.get("windows") or ():
        if not isinstance(w, dict):
            continue
        m = win_match(str(w.get("name")))
        if m:
            end = int(m.group(1)) + width
            if end <= cutoff_ms:
                wins.append(w)
                if end > covered:
                    covered = end
    if not wins:
        return {}, "no window inside the cutoff"
    note = "" if covered >= cutoff_ms - width else f" (windows end at {covered / 1000:.0f}s)"
    return _merge(wins), f"all draws, windows to {cutoff_ms / 1000:.0f}s{note}"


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
    return _sanitize_text(p.name if p.is_dir() else p.parent.name)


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
            "label": _sanitize_text(label), "elapsed_s": _n(rep.get("elapsed_ms")) / 1000,
            "frames": frames, "bd": bd, "basis": basis, "root": root, "follow": follow, "lost": lost,
            "precollect": pc_ns / 1e6 / presents if pc_ns and presents else None,
            "lock": lock, "span": span_ms(path, rep), "suspect": [],
            "host_loaded": (_d(rep.get("host_load")).get("reasons") or ["no reason recorded"]) if rep.get("host_loaded") else [],
        })
    for i, r in enumerate(out):
        if r["lock"].get("enabled") is False:
            r["suspect"].append("boot lock off")
        if r["host_loaded"]:
            r["suspect"].append("host loaded (" + "; ".join(r["host_loaded"]) + ")")
        r_span = r["span"]
        if r_span is None:
            continue
        r0, r1 = r_span
        for j, o in enumerate(out):
            if i != j and o["span"] and r0 < o["span"][1] and o["span"][0] < r1:
                r["suspect"].append(f"overlaps {o['label']}")
    return out


def _f(v: float | None, digits: int = 1) -> str:
    return "-" if v is None else f"{v:,.{digits}f}"


def table(results: list[dict[str, Any]]) -> list[tuple[str, list[str]]]:
    def col(get, digits=1):
        return [_f(get(r), digits) for r in results]

    frame_stats: list[tuple[float | None, float | None, float | None]] = []
    for r in results:
        fr = r["frames"]
        if fr:
            sv = sorted(fr)
            frame_stats.append((sum(sv) / len(sv), _percentile_sorted(sv, 0.5), _percentile_sorted(sv, 0.9)))
        else:
            frame_stats.append((None, None, None))

    rows: list[tuple[str, list[str]]] = [
        ("run length s", col(lambda r: r["elapsed_s"], 0)),
        ("frames", col(lambda r: len(r["frames"]) if r["frames"] is not None else None, 0)),
        ("mean ms/frame", [_f(st[0]) for st in frame_stats]),
        ("median ms/frame", [_f(st[1]) for st in frame_stats]),
        ("p90 ms/frame", [_f(st[2]) for st in frame_stats]),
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
        for raw_p in args.runs:
            p = Path(raw_p)
            is_dir = p.is_dir()
            label = _sanitize_text(p.name if is_dir else p.parent.name)
            rf = p / "boot-report.json" if is_dir else p
            seen[label] = seen.get(label, 0) + 1
            runs.append((label if seen[label] == 1 else f"{label}#{seen[label]}", rf, bs.load(rf)))
        print(render(analyze(runs, lo, hi, args.first_seconds), lo, hi, args.first_seconds))
    except (OSError, ValueError) as exc:
        print(f"error: {_sanitize_text(str(exc))}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
