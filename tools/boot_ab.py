#!/usr/bin/env python3
"""A/B boot comparison: a control and a candidate harness, back to back on one machine, same flags, one table.

Usage:
  tools/boot_ab.py --control-harness A.exe --candidate-harness B.exe [--repeats 2] [--alternate] \\
      [--order control-first|candidate-first] [--draws 100-999] [--first-seconds N] -- <run_native_boot.py args>

Everything after `--` is given to tools/run_native_boot.py for every run (preset, --exe, --game-dir, --trust-build,
--max-ms, ...), so both sides get the same flags; only the per-side options below differ. A/A (the same harness
twice) is allowed and shows the noise floor. Per-side options: --control-harness / --candidate-harness (run_native_boot
--harness), --control-build-dir / --candidate-build-dir (--build-dir), --control-args / --candidate-args (a quoted
string of further run_native_boot options), --control-boot-args / --candidate-boot-args (the same for the playgta6_boot options after `--`), --control-browser-profile / --candidate-browser-profile (--browser-profile on that side only; --browser-profile: both sides), --control-env / --candidate-env (KEY=VALUE set in that side's runs only, for
a same-binary A/B of an environment switch; repeatable).

Every pair (a control and a candidate run back to back, one per repeat) holds the machine-wide boot lock
(tools/boot_lock.py), so no other boot starts between the control and the candidate; the runs inherit it
(boot-report.json `boot_lock.inherited`). The lock is released between pairs and queued for again (FIFO), so boots of
other agents interleave instead of waiting for the whole session: --hold-lock session keeps it for the whole session
instead, --no-boot-lock skips it. --expected-run-min MIN (default: the --max-ms after `--`) is the duration of one run
that the queue ETAs (boot_lock.py status) are based on.
Runs go to --runs-dir (default work/boot-ab) as <prefix>-<side>-<n>. --alternate flips the order every repeat
(control candidate, candidate control, ...) so a drift in host load does not favour one side.

Output: one table (mean over the repeats per side, delta, delta %) of heavy-frame ms (mean / median / p90 over
presents with --draws draws; see tools/boot_compare.py), executor / encode / flush / GPU ms per frame, device errors,
traps (code_misses.trap), guest_sleep overshoot p50 / p90 / p99 and the power state (execution-speed opt-out, OS
throttling mask, timer resolution), then one line per run. A run is flagged HOST BUSY on actual load, not on what is
merely running: when its guest_sleep overshoot p90 exceeds --overshoot-p90-limit-ms (default 2), when the report says
host_loaded (slow TLS_INIT / FIRST_PRESENT, or other processes used more than 1 core / 15% of all cores on average
during the boot: per-process CPU time sampled over the run, tools/host_load.py), when the boot lock was off, or when
its time span overlaps another run's. Idle build processes (MSBuild.exe node reuse, ...) seen around a run are listed
as info only, next to the top CPU consumers of the run. Flagged timings are not evidence: rerun on a quiet machine.

After the table: the robust verdict (tools/boot_ab_stats.py): per-frame median / p90 / mean over the shared steady-state
window (aligned by game phase, --warmup-frames skipped) with a block-bootstrap 95% CI of the candidate - control
difference, the frame range and GPU pass that carry most of it, and INCONCLUSIVE when the CI of the median difference
crosses 0, one range or pass dominates (--dominance-share), or the run-to-run spread is as large as the difference. The
HOST BUSY flag of each side is listed there too, with a warning when a side was busy.

A --shader-pack (after `--` or in a side's --<side>-args) built by a translator older than the required fixes
(tools/shader_pack_freshness.py: a pack from before #2651 can hang the GPU) is refused, so a measurement never silently
uses a hang-prone pack; --allow-stale-pack runs it anyway (the table notes it). Finished runs are judged by the
`shader_pack.stale` of their boot-report.json. A pack with no stamp is only noted.

--control-run / --candidate-run (repeatable) compare finished runs instead of booting.
Exit code: 0 ok (also INCONCLUSIVE: it is printed, not an error), 1 some run flagged HOST BUSY, 2 usage or build error
(also a stale shader pack), 3 a run wrote no report.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
import boot_ab_stats as stats  # noqa: E402
import boot_compare as bc  # noqa: E402
import boot_lock  # noqa: E402
import host_load as hl  # noqa: E402
import boot_summary as bs  # noqa: E402
import shader_pack_freshness as spf  # noqa: E402

SIDES = ("control", "candidate")
OVERSHOOT_P90_LIMIT_MS = 2.0
# Stems (lower case, no .exe) of processes that can load the host; listed as info when present, they flag nothing by
# themselves (idle MSBuild.exe node-reuse processes are everywhere): load is judged by the CPU the run saw used.
HEAVY_PROCESSES = ("playgta6_boot*", "pg6_native_exec*", "rustc", "cargo", "cl", "link", "lld-link", "clang*", "cc1plus",
                   "ninja", "msbuild", "emcc*")

Runner = Callable[[list[str], Mapping[str, str]], int]


@dataclass
class RunResult:
    side: str
    index: int
    name: str
    code: int | None = None
    report_path: Path | None = None
    report: dict[str, Any] | None = None
    foreign: list[str] = field(default_factory=list)


def plan(repeats: int, first: str = "control", alternate: bool = False) -> list[tuple[str, int]]:
    """[(side, repeat number)] in run order: AB AB AB, or with `alternate` AB BA AB ..."""
    out: list[tuple[str, int]] = []
    for i in range(repeats):
        forward = (first == "control") != (alternate and i % 2 == 1)
        out += [(s, i + 1) for s in (SIDES if forward else SIDES[::-1])]
    return out


def list_processes() -> list[tuple[int, str]]:
    """(pid, image name) of every running process; empty when the OS listing fails."""
    try:
        if os.name == "nt":
            out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=30).stdout
            return [(int(r[1]), r[0]) for r in csv.reader(out.splitlines()) if len(r) > 1 and r[1].isdigit()]
        out = subprocess.run(["ps", "-eo", "pid=,comm="], capture_output=True, text=True, timeout=30).stdout
        rows = (ln.split(None, 1) for ln in out.splitlines())
        return [(int(r[0]), r[1].strip()) for r in rows if len(r) == 2 and r[0].isdigit()]
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def heavy_processes(procs: Sequence[tuple[int, str]], patterns: Sequence[str] = HEAVY_PROCESSES,
                    own: Sequence[int] = ()) -> list[str]:
    """Sorted distinct names of the listed processes that match a heavy pattern (fnmatch on the lower-case stem)."""
    found = set()
    for pid, name in procs:
        stem = name.lower().removesuffix(".exe")
        if pid not in own and any(fnmatch.fnmatchcase(stem, p.lower()) for p in patterns):
            found.add(name)
    return sorted(found)


def side_env(opts: argparse.Namespace, side: str) -> dict[str, str]:
    """Environment variables of one side's runs (--<side>-env KEY=VALUE)."""
    return dict(item.split("=", 1) for item in getattr(opts, f"{side}_env"))


def run_command(opts: argparse.Namespace, side: str, name: str, shared: Sequence[str]) -> list[str]:
    """run_native_boot.py command line of one run: shared options, then the side's, then name / runs dir / lock."""
    shared = list(shared)
    head, tail = (shared[:shared.index("--")], shared[shared.index("--"):]) if "--" in shared else (shared, [])
    harness = getattr(opts, f"{side}_harness")
    build_dir = getattr(opts, f"{side}_build_dir")
    cmd = [sys.executable, str(TOOLS / "run_native_boot.py")] + head
    if harness:
        cmd += ["--harness", str(harness)]
    if build_dir:
        cmd += ["--build-dir", str(build_dir)]
    for text in getattr(opts, f"{side}_args"):
        cmd += shlex.split(text)
    if opts.browser_profile or getattr(opts, f"{side}_browser_profile"):
        cmd.append("--browser-profile")
    cmd += ["--name", name, "--runs-dir", str(opts.runs_dir)]
    if opts.no_boot_lock:
        cmd.append("--no-boot-lock")
    boot_args = [a for text in getattr(opts, f"{side}_boot_args") for a in shlex.split(text)]
    if boot_args and not tail:
        tail = ["--"]
    return cmd + tail + boot_args


def shader_pack_args(cmd: Sequence[str]) -> list[str]:
    """The --shader-pack values of a run_native_boot.py command line (before `--`), in order."""
    out: list[str] = []
    for i, a in enumerate(cmd):
        if a == "--":
            break
        if a == "--shader-pack" and i + 1 < len(cmd):
            out.append(cmd[i + 1])
        elif a.startswith("--shader-pack="):
            out.append(a.split("=", 1)[1])
    return out


def stale_packs(opts: argparse.Namespace, shared: Sequence[str]) -> list[dict[str, Any]]:
    """Freshness blocks of the shader packs the planned runs use (one per side and pack), fresh ones included."""
    check, out = spf.check_pack, []
    for side in SIDES:
        for pack in dict.fromkeys(shader_pack_args(run_command(opts, side, "check", shared))):
            out.append({**check(Path(pack), REPO, allow_stale=opts.allow_stale_pack), "side": side})
    return out


def stale_run_packs(results: Sequence[RunResult]) -> list[str]:
    """Names of the finished runs whose boot report says their shader pack is stale (`shader_pack.stale`)."""
    return [r.name for r in results if r.report and bs._d(r.report.get("shader_pack")).get("stale")]


def run_seconds(shared: Sequence[str], opts: argparse.Namespace | None = None) -> float | None:
    """Expected duration of one run: --expected-run-min, else the --max-ms given after `--`; None when unknown."""
    if opts is not None and getattr(opts, "expected_run_min", None):
        return opts.expected_run_min * 60
    args = list(shared)
    for i, a in enumerate(args):
        if a == "--max-ms" and i + 1 < len(args):
            val = args[i + 1]
        elif a.startswith("--max-ms="):
            val = a.split("=", 1)[1]
        else:
            continue
        try:
            return float(val) / 1000
        except ValueError:
            return None
    return None


PairLock = Callable[[int, int], "boot_lock.BootLock"]  # (pair number, pairs) -> the lock to hold for that pair


def execute(opts: argparse.Namespace, shared: Sequence[str], runner: Runner, env: Mapping[str, str],
            lister: Callable[[], list[tuple[int, str]]] = list_processes, out=None,
            pair_lock: PairLock | None = None) -> list[RunResult]:
    """Runs the plan. With `pair_lock` every pair (two consecutive runs) runs holding the lock it returns, released
    after the pair; a TimeoutError while queueing for a later pair stops the session with the pairs done so far."""
    out = out if out is not None else sys.stderr
    own = [os.getpid(), os.getppid()]
    patterns = tuple(HEAVY_PROCESSES) + tuple(opts.heavy_process)
    results: list[RunResult] = []
    steps = plan(opts.repeats, "control" if opts.order == "control-first" else "candidate", opts.alternate)
    pairs = [steps[i:i + 2] for i in range(0, len(steps), 2)]
    for k, pair in enumerate(pairs, 1):
        lock = pair_lock(k, len(pairs)) if pair_lock else None
        pair_env = env
        if lock is not None:
            try:
                lock.acquire()
            except TimeoutError as exc:
                if not results:
                    raise
                print(f"error: {exc}; stopping after {k - 1} of {len(pairs)} pair(s)", file=sys.stderr)
                break
            if not lock.inherited:
                pair_env = {**env, boot_lock.HELD_BY_ENV: str(lock.pid)}
        try:
            for side, n in pair:
                res = RunResult(side, n, f"{opts.prefix}-{side}-{n}")
                res.foreign = heavy_processes(lister(), patterns, own)
                print(f"[ab] {res.name} ({len(results) + 1}/{opts.repeats * 2})", file=out, flush=True)
                res.code = runner(run_command(opts, side, res.name, shared), {**pair_env, **side_env(opts, side)})
                res.foreign = sorted(set(res.foreign) | set(heavy_processes(lister(), patterns, own)))
                res.report_path = Path(opts.runs_dir) / res.name / "boot-report.json"
                try:
                    res.report = bs.load(res.report_path)
                except (OSError, ValueError):
                    res.report = None
                results.append(res)
                if res.code == 2 and res.report is None:  # usage or build error: the next run would fail the same way
                    return results
        finally:
            if lock is not None:
                lock.release()
    return results


def sleep_stats(report: dict[str, Any]) -> dict[str, float | None] | None:
    """guest_sleep overshoot p50 / p90 / p99 in ms (the report's own values, else from the bucket histogram)."""
    blk = bs._d(report.get("guest_sleep"))
    if not blk:
        return None

    def q(key: str, quantile: float) -> float | None:
        v = blk.get(key)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else bs.overshoot_quantile(blk, quantile)

    return {"p50": q("overshoot_ms_p50", 0.5), "p90": q("overshoot_ms_p90", 0.9), "p99": q("overshoot_ms_p99", 0.99)}


def power_text(report: dict[str, Any]) -> str:
    """One cell for the power state: execution-speed opt-out, whether the OS still throttles, the timer resolution."""
    blk = bs._d(report.get("guest_sleep"))
    pw = bs._d(blk.get("power"))
    if not pw:
        return "-"
    parts = [f"optout {pw.get('execution_speed_optout', '?')}"]
    ctl, state = pw.get("os_control_mask"), pw.get("os_state_mask")
    if isinstance(ctl, int) and isinstance(state, int):
        parts.append("OS throttling " + ("on" if ctl & ~state & 1 else "off"))
    cur = bs._d(pw.get("timer_resolution_ms")).get("current")
    if isinstance(cur, (int, float)):
        parts.append(f"timer {cur:g} ms")
    elif blk.get("timer_resolution"):
        parts.append(f"timer {blk['timer_resolution']}")
    return ", ".join(parts)


def traps(report: dict[str, Any]) -> float | None:
    t = bs._d(bs._d(report.get("code_misses")).get("trap")).get("count")
    return float(t) if isinstance(t, (int, float)) and not isinstance(t, bool) else None


def metrics(r: dict[str, Any], report: dict[str, Any]) -> dict[str, float | None]:
    """The numeric table rows of one run; `r` is boot_compare.analyze's entry for it."""
    fr = r["frames"]
    sv = sorted(fr) if fr else []
    sl = sleep_stats(report) or {}
    return {
        "heavy frames": float(len(fr)) if fr is not None else None,
        "mean ms/frame": sum(sv) / len(sv) if sv else None,
        "median ms/frame": bs.percentile(sv, 0.5) if sv else None,
        "p90 ms/frame": bs.percentile(sv, 0.9) if sv else None,
        "executor ms/frame": r["bd"].get("executor"),
        "  encode ms/frame": r["bd"].get("split_encode"),
        "flush ms/frame": r["bd"].get("flush"),
        "gpu ms/frame": r["bd"].get("gpu"),
        "device errors root": r["root"],
        "device errors follow-on": r["follow"],
        "device lost": r["lost"],
        "traps": traps(report),
        "sleep overshoot p50 ms": sl.get("p50"),
        "sleep overshoot p90 ms": sl.get("p90"),
        "sleep overshoot p99 ms": sl.get("p99"),
    }


_DIGITS = {"heavy frames": 0, "device errors root": 0, "device errors follow-on": 0, "device lost": 0, "traps": 0}


def mean(values: Sequence[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def busy_reasons(res: RunResult, entry: dict[str, Any], sleep: dict[str, float | None] | None,
                 limit_ms: float) -> list[str]:
    reasons = []
    p90 = (sleep or {}).get("p90")
    if p90 is not None and p90 > limit_ms and not any("guest_sleep" in x for x in entry["suspect"]):  # host_loaded names it too
        reasons.append(f"guest_sleep overshoot p90 {p90:g} ms > {limit_ms:g} ms")
    reasons += entry["suspect"]  # "boot lock off", "overlaps <run>", "host loaded (...)" (tools/host_load.py)
    return reasons


def info_text(res: RunResult, report: dict[str, Any]) -> str:
    """Non-flagging notes of one run: the CPU other processes used during it and the heavy processes merely present."""
    win = bs._d(bs._d(report.get("host_load")).get("window"))
    parts = []
    oc = win.get("other_cores")
    if isinstance(oc, (int, float)) and not isinstance(oc, bool):
        top = hl.top_text(win)
        parts.append(f"other CPU {oc:.2f} cores avg" + (f" (top: {top})" if top else ""))
    if bs._d(report.get("shader_pack")).get("stale"):
        parts.append("STALE shader pack (allowed)")
    if res.foreign:
        parts.append("present: " + ", ".join(res.foreign))
    return "; ".join(parts)


def analyze(results: Sequence[RunResult], lo: int, hi: int, first_s: float | None,
            limit_ms: float = OVERSHOOT_P90_LIMIT_MS) -> dict[str, Any]:
    """Per-run metrics and HOST BUSY reasons for the runs that have a report, plus the per-side means."""
    ok = [r for r in results if r.report is not None and r.report_path is not None]
    entries = bc.analyze([(r.name, r.report_path, r.report) for r in ok], lo, hi, first_s)
    runs = []
    for res, entry in zip(ok, entries):
        rep = res.report
        m = metrics(entry, rep)
        runs.append({"res": res, "entry": entry, "m": m, "power": power_text(rep), "info": info_text(res, rep),
                     "busy": busy_reasons(res, entry, sleep_stats(rep), limit_ms)})
    sides = {}
    for side in SIDES:
        mine = [x for x in runs if x["res"].side == side]
        sides[side] = {"n": len(mine), "mean": {k: mean([x["m"][k] for x in mine]) for k in (mine[0]["m"] if mine else {})},
                       "power": sorted({x["power"] for x in mine}),
                       "basis": sorted({x["entry"]["basis"] for x in mine})}
    return {"runs": runs, "sides": sides, "entries": entries}


def _f(v: float | None, digits: int) -> str:
    return "-" if v is None else f"{v:,.{digits}f}"


def render(a: dict[str, Any], lo: int, hi: int, first_s: float | None, per_run: bool = False) -> str:
    ctl, cand = a["sides"]["control"], a["sides"]["candidate"]
    span = f"draws {lo}-{'inf' if hi >= 10 ** 12 else hi}" + (f", first {first_s:g} s" if first_s is not None else ", whole run")
    rows: list[tuple[str, list[str]]] = []
    for key in (ctl["mean"] or cand["mean"]):
        d = _DIGITS.get(key, 1)
        x, y = ctl["mean"].get(key), cand["mean"].get(key)
        delta = None if x is None or y is None else y - x
        pct = "-" if delta is None or not x else f"{delta / x * 100:+.1f}%"
        rows.append((key, [_f(x, d), _f(y, d), "-" if delta is None else f"{delta:+,.{d}f}", pct]))
    head = ["metric", f"control (n={ctl['n']})", f"candidate (n={cand['n']})", "delta", "delta %"]
    w0 = max(len(k) for k, _ in rows) if rows else len(head[0])
    widths = [max(len(h), *(len(v[i]) for _, v in rows)) if rows else len(h) for i, h in enumerate(head[1:])]
    L = [f"A/B over {span}; values are means over the repeats of each side",
         f"{head[0]:<{w0}}  " + "  ".join(f"{h:>{w}}" for h, w in zip(head[1:], widths))]
    L += [f"{k:<{w0}}  " + "  ".join(f"{v:>{w}}" for v, w in zip(vals, widths)) for k, vals in rows]
    L.append("power state: control " + " | ".join(ctl["power"] or ["-"]) + "; candidate " + " | ".join(cand["power"] or ["-"]))
    bases = sorted(set(ctl["basis"]) | set(cand["basis"]))
    L.append("executor/flush/gpu basis: " + "; ".join(bases) if bases else "executor/flush/gpu basis: -")
    if len(bases) > 1:
        L.append("warning: executor/flush/gpu rows use different bases; they are not comparable across those runs")
    L.append("runs:")
    for x in a["runs"]:
        res, m = x["res"], x["m"]
        flag = ("HOST BUSY: " + "; ".join(x["busy"]) if x["busy"] else "ok") + (f" [info: {x['info']}]" if x["info"] else "")
        L.append(f"  {res.name}: mean {_f(m['mean ms/frame'], 1)} ms/frame, p90 {_f(m['p90 ms/frame'], 1)}, "
                 f"sleep p90 {_f(m['sleep overshoot p90 ms'], 1)} ms, exit {res.code}; {flag}")
    for side in SIDES:
        mine = [x for x in a["runs"] if x["res"].side == side]
        n_busy = sum(1 for x in mine if x["busy"])
        L.append(f"host busy, {side}: " + (f"YES in {n_busy} of {len(mine)} runs" if n_busy else f"no (0 of {len(mine)} runs)"))
    if any(x["busy"] for x in a["runs"]):
        L.append("warning: " + " and ".join(s for s in SIDES if any(x["busy"] for x in a["runs"] if x["res"].side == s)) +
                 " ran on a busy host; timings of a flagged side are not evidence")
    if per_run:
        L += ["", bc.render(a["entries"], lo, hi, first_s)]
    return "\n".join(L)


def side_busy(a: dict[str, Any]) -> dict[str, list[str]]:
    """side -> the HOST BUSY reasons of its runs, each prefixed with the run name."""
    return {side: [f"{x['res'].name}: {r}" for x in a["runs"] if x["res"].side == side for r in x["busy"]] for side in SIDES}


def robust_of(a: dict[str, Any], lo: int, hi: int, first_s: float | None, opts: argparse.Namespace | None = None) -> stats.Robust:
    """The robust verdict over the runs' per-frame series (boot_ab_stats.robust)."""
    o = opts if opts is not None else build_arg_parser().parse_args([])
    reports = {side: [(x["res"].name, x["res"].report) for x in a["runs"] if x["res"].side == side] for side in SIDES}
    return stats.robust(reports, lo, hi, first_s, o.warmup_frames, o.block_frames, o.resamples, o.dominance_share)


def verdict(a: dict[str, Any], missing: Sequence[RunResult], rob: stats.Robust | None = None) -> tuple[str, int]:
    busy = [x for x in a["runs"] if x["busy"]]
    if missing:
        return "FAILED: no report from " + ", ".join(r.name for r in missing), 3
    if busy:
        sides = [s for s, why in side_busy(a).items() if why]
        return (f"HOST BUSY in {len(busy)} of {len(a['runs'])} runs ({', '.join(sides)}): the timings are not evidence; rerun on a "
                "quiet machine (tools/boot_lock.py status shows who boots)"), 1
    line = stats.verdict_line(rob) if rob is not None else ""
    return "verdict: " + (line if line else "ok (no run flagged busy)"), 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for side in SIDES:
        p.add_argument(f"--{side}-harness", type=Path, help=f"{side} harness (run_native_boot --harness)")
        p.add_argument(f"--{side}-build-dir", type=Path, help=f"{side} build dir (run_native_boot --build-dir)")
        p.add_argument(f"--{side}-args", action="append", default=[], metavar="STR",
                       help=f"more run_native_boot options for the {side} only (one quoted string; repeatable)")
        p.add_argument(f"--{side}-browser-profile", action="store_true",
                       help=f"run only the {side} side with run_native_boot --browser-profile (an A/B of the profile on one binary)")
        p.add_argument(f"--{side}-boot-args", action="append", default=[], metavar="STR",
                       help=f"more playgta6_boot options (the ones after `--`) for the {side} only (one quoted string; repeatable)")
        p.add_argument(f"--{side}-env", action="append", default=[], metavar="KEY=VALUE",
                       help=f"environment variable for the {side} runs only (repeatable)")
        p.add_argument(f"--{side}-run", action="append", default=[], metavar="RUN",
                       help=f"a finished {side} run dir / boot-report.json to compare instead of booting (repeatable)")
    p.add_argument("--browser-profile", action="store_true",
                   help="both sides with --browser-profile (runtime/guest/browser_profile.h; also PG6_BROWSER_PROFILE=1)")
    p.add_argument("--repeats", type=int, default=2, metavar="N", help="runs per side (default 2)")
    p.add_argument("--order", choices=("control-first", "candidate-first"), default="control-first")
    p.add_argument("--alternate", action="store_true", help="flip the order every repeat (AB BA AB ...)")
    p.add_argument("--prefix", default=None, help="run name prefix (default ab-<timestamp>)")
    p.add_argument("--runs-dir", type=Path, default=REPO / "work" / "boot-ab", help="run directories (default work/boot-ab)")
    p.add_argument("--draws", default="100-999", metavar="LO-HI", help="heavy frames: presents with this many draws")
    p.add_argument("--first-seconds", type=float, metavar="N", help="only the first N seconds of each run")
    p.add_argument("--overshoot-p90-limit-ms", type=float, default=OVERSHOOT_P90_LIMIT_MS, metavar="MS",
                   help="flag HOST BUSY above this guest_sleep overshoot p90 (default 2)")
    p.add_argument("--heavy-process", action="append", default=[], metavar="PATTERN",
                   help="more process names (fnmatch on the lower-case stem) that count as heavy; repeatable")
    p.add_argument("--no-boot-lock", action="store_true", help="do not hold the machine-wide boot lock (also PG6_NO_BOOT_LOCK=1)")
    p.add_argument("--boot-lock-timeout-min", type=float, default=boot_lock.DEFAULT_TIMEOUT_MIN, metavar="MIN",
                   help="give up queueing for the lock after MIN minutes (per pair, or for the session; default 60)")
    p.add_argument("--hold-lock", choices=("pair", "session"), default="pair",
                   help="pair (default): hold the lock for each control+candidate pair and queue again for the next, so other "
                        "boots interleave; session: hold it from the first run to the last")
    p.add_argument("--expected-run-min", type=float, metavar="MIN",
                   help="duration of one run for the queue ETAs (default: the --max-ms after `--`, else unknown)")
    p.add_argument("--warmup-frames", type=int, default=stats.WARMUP_FRAMES, metavar="N",
                   help="heavy-phase frames skipped before the compared window (default %(default)s)")
    p.add_argument("--block-frames", type=int, default=stats.BLOCK_FRAMES, metavar="N",
                   help="bootstrap block length in frames, so a stall is resampled as one unit (default %(default)s)")
    p.add_argument("--resamples", type=int, default=stats.RESAMPLES, metavar="N", help="bootstrap resamples (default %(default)s)")
    p.add_argument("--dominance-share", type=float, default=stats.DOMINANCE_SHARE, metavar="X",
                   help="INCONCLUSIVE when one frame range / GPU pass carries more than this share of the difference (default %(default)s)")
    p.add_argument("--allow-stale-pack", action="store_true",
                   help="run (or compare) although a shader pack was built by a translator older than the required "
                        "fixes (tools/shader_pack_freshness.py); by default that is an error")
    p.add_argument("--per-run", action="store_true", help="also print tools/boot_compare.py's table over every run")
    p.add_argument("--dry-run", action="store_true", help="print the run order and commands, then stop")
    return p


def subprocess_runner(cmd: list[str], env: Mapping[str, str]) -> int:
    return subprocess.call(cmd, env=dict(env))


def main(argv: Sequence[str] | None = None, runner: Runner = subprocess_runner, env: Mapping[str, str] | None = None,
         lister: Callable[[], list[tuple[int, str]]] = list_processes) -> int:
    env = dict(os.environ if env is None else env)
    argv = list(sys.argv[1:] if argv is None else argv)
    shared = argv[argv.index("--") + 1:] if "--" in argv else []
    opts = build_arg_parser().parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    opts.no_boot_lock = boot_lock.disabled(env, opts.no_boot_lock)
    opts.prefix = opts.prefix or "ab-" + time.strftime("%Y%m%d-%H%M%S")
    existing = bool(opts.control_run or opts.candidate_run)
    try:
        lo, hi = bc.parse_draws(opts.draws)
        if opts.repeats < 1:
            raise ValueError("--repeats must be at least 1")
        for side in SIDES:
            for item in getattr(opts, f"{side}_env"):
                if "=" not in item or item.startswith("="):
                    raise ValueError(f"--{side}-env wants KEY=VALUE, got {item!r}")
        if existing and not (opts.control_run and opts.candidate_run):
            raise ValueError("--control-run and --candidate-run go together")
        if not existing and not shared and not opts.dry_run:
            raise ValueError("give the run_native_boot.py options after `--` (at least --exe and --game-dir, or their env vars)")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not existing:
        packs = stale_packs(opts, shared)
        for info in packs:
            line = spf.warning_line(info, f"[ab] {info['side']}:")
            if line:
                print(line, file=sys.stderr)
        if any(i["stale"] and not opts.allow_stale_pack for i in packs) and not opts.dry_run:
            print("error: refusing a perf pair on a shader pack built by a translator older than the required fixes "
                  "(it can hang the GPU, and the timings would not be evidence); rebuild the pack or pass "
                  "--allow-stale-pack", file=sys.stderr)
            return 2
    if opts.dry_run and not existing:
        for side, n in plan(opts.repeats, "control" if opts.order == "control-first" else "candidate", opts.alternate):
            print(" ".join(shlex.quote(c) for c in run_command(opts, side, f"{opts.prefix}-{side}-{n}", shared)))
        return 0

    missing: list[RunResult] = []
    if existing:
        results = []
        for side in SIDES:
            for i, raw in enumerate(getattr(opts, f"{side}_run"), 1):
                p = Path(raw)
                rf = p / "boot-report.json" if p.is_dir() else p
                res = RunResult(side, i, p.name if p.is_dir() else p.parent.name, report_path=rf)
                try:
                    res.report = bs.load(rf)
                except (OSError, ValueError) as exc:
                    print(f"error: {bc._sanitize_text(str(exc))}", file=sys.stderr)
                    return 2
                results.append(res)
    else:
        lock = None
        child_env = env
        pair_lock: PairLock | None = None
        run_s = run_seconds(shared, opts)

        def make_lock(label: str, runs: int) -> boot_lock.BootLock:
            return boot_lock.BootLock(boot_lock.lock_dir(env), f"boot_ab:{opts.prefix}{label}",
                                      opts.boot_lock_timeout_min * 60, inherit_pid=boot_lock.held_by_env(env),
                                      expected_s=None if run_s is None else run_s * runs,
                                      priority=boot_lock.priority_for(env))

        try:
            if not opts.no_boot_lock and opts.hold_lock == "session":
                lock = make_lock("", opts.repeats * 2)
                lock.acquire()
                if not lock.inherited:
                    child_env = {**env, boot_lock.HELD_BY_ENV: str(lock.pid)}
            elif not opts.no_boot_lock:
                pair_lock = lambda k, n: make_lock(f" pair {k}/{n}", 2)  # noqa: E731
            results = execute(opts, shared, runner, child_env, lister, pair_lock=pair_lock)
        except TimeoutError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        finally:
            if lock is not None:
                lock.release()
        missing = [r for r in results if r.report is None]
        if any(r.code == 2 and r.report is None for r in results):
            print("error: run_native_boot.py failed with a usage or build error (see above)", file=sys.stderr)
            return 2
    stale = stale_run_packs(results)
    if stale:
        print("warning: stale shader pack (shader_pack.stale) in " + ", ".join(stale), file=sys.stderr)
        if existing and not opts.allow_stale_pack:
            print("error: these runs used a shader pack built by a translator older than the required fixes; "
                  "pass --allow-stale-pack to compare them anyway", file=sys.stderr)
            return 2
    a = analyze(results, lo, hi, opts.first_seconds, opts.overshoot_p90_limit_ms)
    if len(a["runs"]) < 2 or not a["sides"]["control"]["n"] or not a["sides"]["candidate"]["n"]:
        print("error: need at least one usable run per side to compare", file=sys.stderr)
        return 3
    print(render(a, lo, hi, opts.first_seconds, opts.per_run))
    rob = robust_of(a, lo, hi, opts.first_seconds, opts)
    print()
    for line in stats.render(rob, side_busy(a)):
        print(line)
    text, code = verdict(a, missing, rob)
    print(text)
    return code


if __name__ == "__main__":
    sys.exit(main())
