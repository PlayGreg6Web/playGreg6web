#!/usr/bin/env python3
"""Robust verdict of a boot A/B (tools/boot_ab.py): distributions over the shared steady-state window, not means.

Per-frame ms (the present_samples of each report, heavy presents only) are aligned by game phase: a run's frame 0 is
its first heavy present, the first --warmup-frames frames are skipped, and the window ends at the shortest run's last
present, so both sides are compared over the same frames. Per statistic (median, p90, mean) the difference candidate -
control gets a 95% CI from a block bootstrap (blocks of consecutive frames, so one long stall is not resampled as
independent frames). A result is INCONCLUSIVE when
  - the CI of the median difference crosses 0,
  - one frame range (a tenth of the window) carries more than --dominance-share of the difference,
  - one GPU pass (gpu_time.top, ms per frame per shader hash) carries more than that share of the GPU difference
    (these two only while the median moved by less than LARGE_EFFECT of the control median), or
  - the run-to-run spread of a side's per-run medians (repeats >= 2) is as large as the difference.
Only report fields that exist today are read; nothing runs. n=1 per side cannot see run-to-run noise (the CI only covers
the frames of that run): the table says so.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import boot_compare as bc

WARMUP_FRAMES = 120
BLOCK_FRAMES = 60
RESAMPLES = 2000
DOMINANCE_SHARE = 0.5
LARGE_EFFECT = 0.25  # median moved by at least this share of the control median, CI clear of 0: dominance rules off
MIN_FRAMES = 30  # heavy frames per side in the window below which no verdict is given
RANGES = 10
MIN_PASS_DELTA_MS = 0.05  # GPU ms/present difference below which a "dominating" pass means nothing
SEED = 20261201
STATS = ("median", "p90", "mean")

_pct = bc._percentile_sorted


@dataclass
class Frames:
    """One run's heavy frames in the window: (frame number relative to its first heavy present, ms)."""
    name: str
    frames: list[tuple[int, float]]
    last: int  # relative number of the run's last present


@dataclass
class Robust:
    ok: bool
    note: str = ""
    window: tuple[int, int] = (0, 0)
    n: dict[str, int] = field(default_factory=dict)  # side -> heavy frames in the window
    runs: dict[str, int] = field(default_factory=dict)
    stats: list[dict[str, Any]] = field(default_factory=list)
    ranges: dict[str, Any] | None = None
    passes: dict[str, Any] | None = None
    spread: dict[str, float] = field(default_factory=dict)  # side -> max - min of the per-run medians
    reasons: list[str] = field(default_factory=list)  # why the result is inconclusive; empty: conclusive

    @property
    def conclusive(self) -> bool:
        return self.ok and not self.reasons


def run_frames(name: str, report: Mapping[str, Any], lo: int, hi: int, cutoff_ms: float | None) -> Frames | None:
    """Heavy frames of one report keyed by their number since its first heavy present (None: no per-frame series)."""
    samples = bc.frame_samples(dict(report), cutoff_ms)
    if not samples:
        return None
    heavy = [i for i, d, _ in samples if lo <= d <= hi]
    if not heavy:
        return None
    base = heavy[0]
    return Frames(name, [(i - base, ms) for i, d, ms in samples if lo <= d <= hi and i >= base], samples[-1][0] - base)


def _summary(vals: Sequence[float]) -> tuple[float, float, float]:
    s = sorted(vals)
    return _pct(s, 0.5), _pct(s, 0.9), sum(s) / len(s)


def _blocks(runs: Sequence[Frames], start: int, end: int, block: int) -> list[list[float]]:
    out = []
    for r in runs:
        by: dict[int, list[float]] = {}
        for i, ms in r.frames:
            if start <= i < end:
                by.setdefault((i - start) // block, []).append(ms)
        out += list(by.values())
    return out


def _bootstrap(ctl: list[list[float]], cand: list[list[float]], resamples: int, rng: random.Random) -> list[list[float]]:
    """Per statistic, the sorted differences candidate - control of `resamples` block resamples."""
    diffs: list[list[float]] = [[] for _ in STATS]
    for _ in range(resamples):
        a = _summary(list(itertools.chain.from_iterable(rng.choices(ctl, k=len(ctl)))))
        b = _summary(list(itertools.chain.from_iterable(rng.choices(cand, k=len(cand)))))
        for k in range(len(STATS)):
            diffs[k].append(b[k] - a[k])
    return [sorted(d) for d in diffs]


def frame_ranges(ctl: Sequence[Frames], cand: Sequence[Frames], start: int, end: int, parts: int = RANGES) -> dict[str, Any] | None:
    """Mean ms difference per equal range of the window; the range that carries most of the total difference."""
    width = max(1, (end - start) / parts)
    rows = []
    for k in range(parts):
        a, b = start + k * width, start + (k + 1) * width
        sel = [[ms for r in side for i, ms in r.frames if a <= i < b] for side in (ctl, cand)]
        if sel[0] and sel[1]:
            rows.append((int(a), int(b), sum(sel[1]) / len(sel[1]) - sum(sel[0]) / len(sel[0])))
    total = sum(d for _, _, d in rows)
    if len(rows) < 4 or not total:
        return None
    a, b, d = max(rows, key=lambda x: x[2] if total > 0 else -x[2])
    gross = sum(abs(x[2]) for x in rows)  # share of all the movement, so ranges that cancel each other cannot inflate it
    return {"from": a, "to": b, "delta_ms": d, "share": abs(d) / gross if d * total > 0 else 0.0, "total_ms": total / len(rows)}


def pass_deltas(ctl: Sequence[Mapping[str, Any]], cand: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """GPU ms per present by pass (gpu_time.top, per shader hash, whole run) per side, and the pass that carries most of the
    difference (its share of the summed absolute differences of all passes)."""
    def side(reports: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]] | None:
        acc: dict[str, dict[str, float]] = {}
        used = 0
        for rep in reports:
            g = bc._d(rep.get("gpu_time"))
            frames = bc._n(rep.get("present_samples_total")) or bc._n(g.get("frames_measured"))  # per present, whole run
            if not g.get("top") or not frames:
                continue
            used += 1
            rows = [(f"{p.get('hash')} ({p.get('kind')})", p) for p in g["top"] if isinstance(p, dict)]
            rows.append(("other", bc._d(g.get("other"))))
            for key, p in rows:
                e = acc.setdefault(key, {"ms": 0.0, "passes": 0.0, "max_ms": 0.0})
                e["ms"] += bc._n(p.get("total_ns")) / frames / 1e6
                e["passes"] += bc._n(p.get("passes"))
                e["max_ms"] = max(e["max_ms"], bc._n(p.get("max_ns")) / 1e6)
        for e in acc.values():
            e["ms"] /= used
            e["passes"] /= used
        return acc if used else None

    a, b = side(ctl), side(cand)
    if not a or not b:
        return None
    rows = []
    for key in sorted(set(a) | set(b)):
        x, y = a.get(key, {}), b.get(key, {})
        rows.append({"pass": key, "ctl_ms": x.get("ms", 0.0), "cand_ms": y.get("ms", 0.0), "delta_ms": y.get("ms", 0.0) - x.get("ms", 0.0),
                     "ctl_passes": x.get("passes", 0.0), "cand_passes": y.get("passes", 0.0),
                     "ctl_max_ms": x.get("max_ms", 0.0), "cand_max_ms": y.get("max_ms", 0.0)})
    total = sum(r["delta_ms"] for r in rows)
    if not total:
        return None
    top = max(rows, key=lambda r: r["delta_ms"] * (1 if total > 0 else -1))
    gross = sum(abs(r["delta_ms"]) for r in rows)
    return {**top, "total_ms": total, "share": abs(top["delta_ms"]) / gross if top["delta_ms"] * total > 0 else 0.0}


def verdict_stats(ctl_runs: Sequence[Frames], cand_runs: Sequence[Frames], start: int, end: int, block: int, resamples: int) -> list[dict[str, Any]]:
    ca, cb = _blocks(ctl_runs, start, end, block), _blocks(cand_runs, start, end, block)
    a = _summary([ms for r in ctl_runs for i, ms in r.frames if start <= i < end])
    b = _summary([ms for r in cand_runs for i, ms in r.frames if start <= i < end])
    boots = _bootstrap(ca, cb, resamples, random.Random(SEED))
    out = []
    for k, name in enumerate(STATS):
        lo, hi = _pct(boots[k], 0.025), _pct(boots[k], 0.975)
        out.append({"stat": name, "ctl": a[k], "cand": b[k], "diff": b[k] - a[k], "ci": (lo, hi), "crosses_zero": lo <= 0 <= hi})
    return out


def run_median_spread(runs: Sequence[Frames], start: int, end: int) -> float:
    meds = [_pct(sorted(ms for i, ms in r.frames if start <= i < end), 0.5) for r in runs if any(start <= i < end for i, _ in r.frames)]
    return max(meds) - min(meds) if len(meds) > 1 else 0.0


def robust(reports: Mapping[str, Sequence[tuple[str, Mapping[str, Any]]]], lo: int, hi: int, first_s: float | None,
           warmup: int = WARMUP_FRAMES, block: int = BLOCK_FRAMES, resamples: int = RESAMPLES,
           share: float = DOMINANCE_SHARE) -> Robust:
    """`reports`: side -> [(run name, report)] for "control" and "candidate"."""
    cutoff = first_s * 1000 if first_s is not None else None
    runs: dict[str, list[Frames]] = {}
    for side, items in reports.items():
        got = [run_frames(n, r, lo, hi, cutoff) for n, r in items]
        if not got or any(g is None for g in got):
            return Robust(False, f"{side}: a run has no per-frame series with {lo}-{hi} draws (browser report or too few heavy frames)")
        runs[side] = [g for g in got if g is not None]
    start = warmup
    end = min(r.last for rs in runs.values() for r in rs) + 1
    if end - start < 2 * block:
        return Robust(False, f"shared window too short ({max(0, end - start)} frames after {warmup} warmup frames)")
    n = {s: sum(1 for r in rs for i, _ in r.frames if start <= i < end) for s, rs in runs.items()}
    if min(n.values()) < MIN_FRAMES:
        return Robust(False, f"fewer than {MIN_FRAMES} heavy frames per side in the shared window ({n['control']} / {n['candidate']})")
    res = Robust(True, window=(start, end), n=n, runs={s: len(rs) for s, rs in runs.items()})
    res.stats = verdict_stats(runs["control"], runs["candidate"], start, end, block, resamples)
    res.ranges = frame_ranges(runs["control"], runs["candidate"], start, end)
    res.passes = pass_deltas([r for _, r in reports["control"]], [r for _, r in reports["candidate"]])
    res.spread = {s: run_median_spread(rs, start, end) for s, rs in runs.items()}
    med = res.stats[0]
    if med["crosses_zero"]:
        res.reasons.append(f"95% CI of the median difference [{med['ci'][0]:+.1f}, {med['ci'][1]:+.1f}] ms crosses 0")
    # A change that targets one pass moves that pass; when the median moved by a large share and the CI is clear of 0,
    # a dominating range or pass explains the effect rather than casting doubt on it.
    large = not med["crosses_zero"] and med["ctl"] > 0 and abs(med["diff"]) >= LARGE_EFFECT * med["ctl"]
    if res.ranges and res.ranges["share"] > share and not large:
        r = res.ranges
        res.reasons.append(f"one frame range dominates: frames {r['from']}-{r['to']} carry {r['share'] * 100:.0f}% of the per-range differences")
    if res.passes and res.passes["share"] > share and abs(res.passes["total_ms"]) >= MIN_PASS_DELTA_MS and not large:
        p = res.passes
        res.reasons.append(f"one pass dominates the GPU difference: {p['pass']} carries {p['share'] * 100:.0f}% of the pass movement ({p['delta_ms']:+.2f} of {p['total_ms']:+.2f} ms/present)")
    for side, sp in res.spread.items():
        if sp and sp >= abs(med["diff"]):
            res.reasons.append(f"{side} run-to-run median spread {sp:.1f} ms >= the difference {abs(med['diff']):.1f} ms")
    return res


def render(res: Robust, busy: Mapping[str, Sequence[str]] | None = None) -> list[str]:
    """Report lines: the distribution table with CIs, the dominating range / pass, caveats."""
    if not res.ok:
        return [f"robust verdict: not available ({res.note})"]
    s, e = res.window
    L = [f"distributions over the shared steady-state window, frames {s}-{e} after each run's first heavy present "
         f"(heavy frames: control {res.n['control']}, candidate {res.n['candidate']}); block bootstrap 95% CI of candidate - control",
         f"{'stat':<8}{'control':>10}{'candidate':>11}{'diff':>9}  {'95% CI':<20} result"]
    for r in res.stats:
        word = "no difference (CI crosses 0)" if r["crosses_zero"] else ("candidate slower" if r["diff"] > 0 else "candidate faster")
        L.append(f"{r['stat']:<8}{r['ctl']:>10.1f}{r['cand']:>11.1f}{r['diff']:>+9.1f}  [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]".ljust(66) + f" {word}")
    if res.ranges:
        r = res.ranges
        L.append(f"top frame range: frames {r['from']}-{r['to']}, {r['delta_ms']:+.1f} ms mean difference there = {r['share'] * 100:.0f}% of the movement")
    if res.passes:
        p = res.passes
        L.append(f"top GPU pass: {p['pass']} {p['delta_ms']:+.2f} of {p['total_ms']:+.2f} ms/present ({p['share'] * 100:.0f}% of the pass movement); "
                 f"passes {p['ctl_passes']:.0f} -> {p['cand_passes']:.0f}, max {p['ctl_max_ms']:.1f} -> {p['cand_max_ms']:.1f} ms")
    if min(res.runs.values()) < 2:
        L.append("note: n=1 run on a side: the CI covers the frames of that run only, not run-to-run noise; repeat for a firmer verdict")
    for side, sp in res.spread.items():
        if sp:
            L.append(f"{side} run-to-run median spread: {sp:.1f} ms")
    for side in ("control", "candidate"):
        why = list((busy or {}).get(side) or ())
        if why:
            L.append(f"WARNING: {side} side HOST BUSY ({len(why)} flag(s)): its timings are not evidence")
    return L


def verdict_line(res: Robust) -> str:
    if not res.ok:
        return ""
    med = res.stats[0]
    if res.reasons:
        return "INCONCLUSIVE: " + "; ".join(res.reasons)
    return (f"candidate median {med['diff']:+.1f} ms/frame ({'faster' if med['diff'] < 0 else 'slower'}), 95% CI "
            f"[{med['ci'][0]:+.1f}, {med['ci'][1]:+.1f}], no dominating range or pass")
