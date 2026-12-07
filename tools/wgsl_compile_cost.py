#!/usr/bin/env python3
"""Aggregate WGSL compile-cost statistics for a WGPK shader pack (#2419).

Every pipeline compile in Chrome runs WGSL -> Tint -> HLSL -> DXC -> D3D12 PSO. This tool
measures the shape of the translated WGSL that drives that cost (size, control flow, the
`loop { switch (pc) }` dispatcher fallback, bounds-check and zero-init boilerplate, arrays
with dynamic indexing) and can optionally time Tint (+ DXC) on a stratified sample.

Output is aggregate only: distributions and correlations, never shader source, hashes or names.

    python tools/wgsl_compile_cost.py stats <pack> [--json] [--limit N]
    python tools/wgsl_compile_cost.py time <pack> --tint <tint.exe> [--dxc <dxcompiler.dll>]
        [--sample 50] [--scratch <dir>] [--json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Iterable, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inspect_wgsl_pack import _parse_wgpk_toc_stream  # noqa: E402

STAGES = {1: "vertex", 2: "fragment", 3: "compute"}

_FN = re.compile(r"^fn (\w+)", re.M)
_FIXED_ARRAY = re.compile(r"^\s*var(?:<(\w+)>)? (\w+)\s*:\s*array<[^,<>]+(?:<[^<>]*>)?,\s*(\d+)u?>", re.M)
_LOCAL_VAR = re.compile(r"^var (?!<)\w+\s*:", re.M)
_LET = re.compile(r"\blet ")
_ZERO_INIT = re.compile(r"^\w+ = (?:0u|0f|0i|0\.0f?|false|vec[234]<\w+>\(\));$")
_SELECT_ZERO_GUARD = re.compile(r"select\(0[uif]?, \w+, \(\w+ < \w+\)\)")
_DISPATCH_PC = re.compile(r"^var (_pg6_pc\d+_)\s*:", re.M)
_BOUNDS_MARKERS = ("[min(", "arrayLength(", "pg6_ro_pack_len(")


def _match_brace(src: str, open_pos: int) -> int:
    depth = 0
    for i in range(open_pos, len(src)):
        c = src[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
    return len(src) - 1


def _max_depth(src: str) -> int:
    depth = best = 0
    for c in src:
        if c == "{":
            depth += 1
            best = max(best, depth)
        elif c == "}":
            depth -= 1
    return best


_EXIT_PC = 4294967295


def _dispatchers(src: str) -> list[tuple[str, int | None, int, int]]:
    """(pc name, entry pc, loop start, loop end) for each `loop { switch (pc) }` dispatcher."""
    found = []
    for m in _DISPATCH_PC.finditer(src):
        pc = m.group(1)
        first = re.compile(rf"\n{pc} = (\d+)u;").search(src, m.end())
        if first is None:
            continue
        loop = src.find("loop {", first.end())
        if loop < 0:
            continue
        found.append((pc, int(first.group(1)), loop, _match_brace(src, loop + len("loop ")) + 1))
    return found


def _dispatch_bytes(spans: list[tuple[str, int | None, int, int]]) -> int:
    """Bytes inside outermost dispatcher loops (nested ones are counted once)."""
    total = end = 0
    for _, _, a, b in sorted(spans, key=lambda d: d[2]):
        if a >= end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total


def _dispatch_graph(src: str, pc: str, lo: int, hi: int) -> dict[int, set[int]]:
    """Case -> successor-case edges of one dispatcher (exit edges dropped)."""
    body = src[lo:hi]
    sw = body.find("switch ")
    if sw < 0:
        return {}
    open_brace = body.find("{", sw)
    close = _match_brace(body, open_brace)
    graph: dict[int, set[int]] = {}
    case_re = re.compile(r"\ncase (\d+)u: \{")
    store_re = re.compile(rf"\b{pc} = (?:select\((\d+)u, (\d+)u,|(\d+)u;)")
    pos = open_brace + 1
    while True:
        m = case_re.search(body, pos, close)
        if m is None:
            break
        c_end = _match_brace(body, m.end() - 1)
        succ = set()
        for st in store_re.finditer(body, m.end(), c_end):
            succ.update(int(v) for v in st.groups() if v is not None)
        succ.discard(_EXIT_PC)
        graph[int(m.group(1))] = succ
        pos = c_end
    return graph


def _has_cycle(graph: dict[int, set[int]]) -> bool:
    indeg = {n: 0 for n in graph}
    for n in graph:
        for t in graph[n]:
            if t in indeg:
                indeg[t] += 1
    ready = [n for n, d in indeg.items() if d == 0]
    done = 0
    while ready:
        n = ready.pop()
        done += 1
        for t in graph[n]:
            if t in indeg:
                indeg[t] -= 1
                if indeg[t] == 0:
                    ready.append(t)
    return done < len(graph)


def _reverse_postorder(graph: dict[int, set[int]], entry: int) -> list[int]:
    post, seen = [], {entry}
    stack = [(entry, iter(sorted(graph[entry])))]
    while stack:
        node, it = stack[-1]
        nxt = next(it, None)
        if nxt is None:
            stack.pop()
            post.append(node)
        elif nxt in graph and nxt not in seen:
            seen.add(nxt)
            stack.append((nxt, iter(sorted(graph[nxt]))))
    return post[::-1]


def is_reducible(graph: dict[int, set[int]], entry: int) -> bool:
    """True when every DFS back edge targets a dominator of its source (no multi-entry cycles)."""
    if entry not in graph:
        return True
    onstack, seen, back = {entry}, {entry}, []
    stack = [(entry, iter(sorted(graph[entry])))]
    while stack:
        node, it = stack[-1]
        nxt = next(it, None)
        if nxt is None:
            stack.pop()
            onstack.discard(node)
            continue
        if nxt not in graph:
            continue
        if nxt in onstack:
            back.append((node, nxt))
        elif nxt not in seen:
            seen.add(nxt)
            onstack.add(nxt)
            stack.append((nxt, iter(sorted(graph[nxt]))))
    # Cooper-Harvey-Kennedy immediate dominators over reverse postorder.
    rpo = _reverse_postorder(graph, entry)
    index = {n: i for i, n in enumerate(rpo)}
    preds: dict[int, list[int]] = {n: [] for n in rpo}
    for n in rpo:
        for t in graph[n]:
            if t in preds:
                preds[t].append(n)
    idom = {entry: entry}

    def meet(x: int, y: int) -> int:
        while x != y:
            while index[x] > index[y]:
                x = idom[x]
            while index[y] > index[x]:
                y = idom[y]
        return x

    changed = True
    while changed:
        changed = False
        for n in rpo[1:]:
            done = [p for p in preds[n] if p in idom]
            new_idom = done[0]
            for p in done[1:]:
                new_idom = meet(p, new_idom)
            if idom.get(n) != new_idom:
                idom[n] = new_idom
                changed = True

    def dominates(d: int, n: int) -> bool:
        while True:
            if n == d:
                return True
            if n == entry:
                return False
            n = idom[n]

    return all(dominates(t, s) for s, t in back)


def _dynamic_index_count(src: str, names: Iterable[str]) -> int:
    count = 0
    for name in names:
        for m in re.finditer(rf"\b{re.escape(name)}\[([^\]]*)\]", src):
            if not re.fullmatch(r"\s*\d+[ui]?\s*", m.group(1)):
                count += 1
    return count


def module_stats(src: str) -> dict:
    """Shape metrics for one WGSL module (numbers only)."""
    fns = _FN.findall(src)
    fixed = _FIXED_ARRAY.findall(src)
    wg_sizes = [int(n) for space, _, n in fixed if space == "workgroup"]
    local_arrays = [(name, int(n)) for space, name, n in fixed if space in ("", "private", "function")]
    disp = _dispatchers(src)
    graphs = [_dispatch_graph(src, pc, lo, hi) for pc, _, lo, hi in disp]
    boiler = {"decl": 0, "zero_init": 0, "bounds": 0, "dispatch": 0}
    total_bytes = len(src.encode("utf-8"))
    for line in src.splitlines():
        s = line.strip()
        n = len(line) + 1
        if s.startswith("var ") and "=" not in s:
            boiler["decl"] += n
        elif _ZERO_INIT.match(s):
            boiler["zero_init"] += n
        elif "_pg6_pc" in s or "_pg6_iter" in s or "_pg6_loop" in s:
            boiler["dispatch"] += n
        elif any(k in s for k in _BOUNDS_MARKERS) or _SELECT_ZERO_GUARD.search(s):
            boiler["bounds"] += n
    return {
        "bytes": total_bytes,
        "lines": src.count("\n") + 1,
        "fns": len(fns),
        "helper_fns": sum(1 for f in fns if f.startswith("pg6_")),
        "max_depth": _max_depth(src),
        "ifs": len(re.findall(r"\bif \(?", src)),
        "loops": src.count("loop {"),
        "switches": len(re.findall(r"\bswitch ", src)),
        "cases": len(re.findall(r"\bcase ", src)),
        "dispatchers": len(_DISPATCH_PC.findall(src)),
        "dispatch_bytes": _dispatch_bytes(disp),
        "dispatch_cases": sum(len(g) for g in graphs),
        "dispatch_cyclic": sum(1 for g, (_, e, _, _) in zip(graphs, disp) if _has_cycle(g)),
        "dispatch_irreducible": sum(
            1 for g, (_, e, _, _) in zip(graphs, disp) if e is not None and not is_reducible(g, e)
        ),
        "local_vars": len(_LOCAL_VAR.findall(src)),
        "lets": len(_LET.findall(src)),
        "bindings": src.count("@binding("),
        "workgroup_array_max": max(wg_sizes, default=0),
        "local_array_max": max((n for _, n in local_arrays), default=0),
        "local_array_dyn_index": _dynamic_index_count(src, [name for name, _ in local_arrays]),
        "index_clamps": src.count("[min("),
        "select_zero_guards": len(_SELECT_ZERO_GUARD.findall(src)),
        "exec_mask_refs": src.count("exec_mask"),
        "boiler_decl": boiler["decl"],
        "boiler_zero_init": boiler["zero_init"],
        "boiler_bounds": boiler["bounds"],
        "boiler_dispatch": boiler["dispatch"],
    }


def iter_modules(pack: Path, limit: int | None = None) -> Iterator[tuple[str, str, int]]:
    """Yield (stage_name, wgsl_source, offset) for each pack entry."""
    with open(pack, "rb") as fh:
        toc = _parse_wgpk_toc_stream(fh, os.path.getsize(pack))
        entries = sorted(toc.entries, key=lambda e: e.offset)
        for i, e in enumerate(entries):
            if limit is not None and i >= limit:
                return
            fh.seek(e.offset)
            src = fh.read(e.length).decode("utf-8", "replace")
            yield STAGES.get(int(e.stage), "unknown"), src, e.offset


def read_module(pack: Path, offset: int) -> str:
    with open(pack, "rb") as fh:
        toc = _parse_wgpk_toc_stream(fh, os.path.getsize(pack))
        entry = next(e for e in toc.entries if e.offset == offset)
        fh.seek(offset)
        return fh.read(entry.length).decode("utf-8", "replace")


def quantiles(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    v = sorted(values)
    q = lambda p: v[min(len(v) - 1, int(round(p * (len(v) - 1))))]  # noqa: E731
    return {
        "n": len(v),
        "min": v[0],
        "p10": q(0.10),
        "p50": q(0.50),
        "p90": q(0.90),
        "p99": q(0.99),
        "max": v[-1],
        "mean": round(sum(v) / len(v), 2),
    }


def aggregate(rows: list[dict]) -> dict:
    """Distributions per stage plus pack-wide boilerplate shares."""
    out: dict = {"modules": len(rows), "by_stage": {}}
    keys = [k for k in (rows[0] if rows else {}) if k != "stage"]
    for stage in sorted({r["stage"] for r in rows}):
        sel = [r for r in rows if r["stage"] == stage]
        out["by_stage"][stage] = {k: quantiles([r[k] for r in sel]) for k in keys}
    total = sum(r["bytes"] for r in rows) or 1
    out["byte_share"] = {
        k: round(sum(r[k] for r in rows) / total, 4)
        for k in ("dispatch_bytes", "boiler_decl", "boiler_zero_init", "boiler_bounds", "boiler_dispatch")
    }
    out["modules_with_dispatcher"] = sum(1 for r in rows if r["dispatchers"])
    out["dispatchers_total"] = sum(r["dispatchers"] for r in rows)
    out["dispatchers_cyclic"] = sum(r["dispatch_cyclic"] for r in rows)
    out["dispatchers_irreducible"] = sum(r["dispatch_irreducible"] for r in rows)
    out["bytes_in_modules_with_dispatcher"] = round(sum(r["bytes"] for r in rows if r["dispatchers"]) / total, 4)
    return out


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return round(sxy / math.sqrt(sxx * syy), 3) if sxx and syy else float("nan")


def stratified_sample(rows: list[dict], n: int) -> list[int]:
    """Indices spread evenly over size rank, so small/median/large modules are all covered."""
    order = sorted(range(len(rows)), key=lambda i: rows[i]["bytes"])
    if n >= len(order):
        return order
    return [order[int(k * (len(order) - 1) / max(1, n - 1))] for k in range(n)]


def time_compile(
    tint: str, dxc: str | None, src_path: Path, out_path: Path, timeout: float
) -> float | None:
    """Wall seconds for Tint -> HLSL (and DXC validation when `dxc` is set); `timeout` if hit."""
    cmd = [tint, "-f", "hlsl", "--hlsl-shader-model", "6.6", "-o", str(out_path)]
    if dxc:
        cmd += ["--dxc", dxc]
    cmd.append(str(src_path))
    t0 = time.perf_counter()
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return timeout
    dt = time.perf_counter() - t0
    return dt if r.returncode == 0 else None


def run_timing(args: argparse.Namespace) -> dict:
    pack = Path(args.pack)
    rows = [
        dict(module_stats(src), stage=stage, offset=off)
        for stage, src, off in iter_modules(pack)
        if not args.stage or stage == args.stage
    ]
    picks = stratified_sample(rows, args.sample)
    scratch = Path(args.scratch or tempfile.mkdtemp(prefix="wgsl_cost_"))
    scratch.mkdir(parents=True, exist_ok=True)
    samples = []
    src_path, out_path = scratch / "m.wgsl", scratch / "m.hlsl"
    try:
        for i in picks:
            src_path.write_text(read_module(pack, rows[i]["offset"]), encoding="utf-8")
            tint_s = time_compile(args.tint, None, src_path, out_path, args.timeout)
            full_s = time_compile(args.tint, args.dxc, src_path, out_path, args.timeout) if args.dxc else None
            if tint_s is None or (args.dxc and full_s is None):
                continue
            samples.append(dict(rows[i], tint_s=tint_s, dxc_s=max(0.0, full_s - tint_s) if full_s else None,
                                timed_out=full_s == args.timeout))
    finally:
        for p in (src_path, out_path):
            p.unlink(missing_ok=True)
    timed = "dxc_s" if args.dxc else "tint_s"
    ys = [s[timed] for s in samples]
    feats = ["bytes", "lets", "local_vars", "ifs", "max_depth", "dispatch_bytes", "index_clamps", "cases"]
    with_d = [s[timed] for s in samples if s["dispatchers"]]
    without_d = [s[timed] for s in samples if not s["dispatchers"]]
    per_kb = lambda sel: quantiles([s[timed] / (s["bytes"] / 1024) * 1000 for s in sel])  # noqa: E731
    return {
        "sampled": len(samples),
        "timed_out": sum(1 for s in samples if s["timed_out"]),
        "timeout_s": args.timeout,
        "tint_s": quantiles([s["tint_s"] for s in samples]),
        "dxc_s": quantiles([s["dxc_s"] for s in samples if s["dxc_s"] is not None]),
        "correlation_with_" + timed: {f: _pearson([s[f] for s in samples], ys) for f in feats},
        "ms_per_kb_with_dispatcher": per_kb([s for s in samples if s["dispatchers"]]),
        "ms_per_kb_without_dispatcher": per_kb([s for s in samples if not s["dispatchers"]]),
        "n_with_dispatcher": len(with_d),
        "n_without_dispatcher": len(without_d),
        "by_size_tercile": [
            {"bytes_p50": quantiles([s["bytes"] for s in part]).get("p50"), timed: quantiles([s[timed] for s in part])}
            for part in (samples[: len(samples) // 3], samples[len(samples) // 3 : 2 * len(samples) // 3], samples[2 * len(samples) // 3 :])
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("stats", help="aggregate shape statistics")
    st.add_argument("pack")
    st.add_argument("--limit", type=int)
    st.add_argument("--json", action="store_true")
    tm = sub.add_parser("time", help="time Tint (+DXC) on a stratified sample")
    tm.add_argument("pack")
    tm.add_argument("--tint", required=True)
    tm.add_argument("--dxc")
    tm.add_argument("--sample", type=int, default=50)
    tm.add_argument("--stage", choices=sorted(STAGES.values()))
    tm.add_argument("--timeout", type=float, default=180.0, help="per-compile cap in seconds")
    tm.add_argument("--scratch")
    tm.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "stats":
        rows = [dict(module_stats(src), stage=stage) for stage, src, _ in iter_modules(Path(args.pack), args.limit)]
        report = aggregate(rows)
    else:
        report = run_timing(args)
    print(json.dumps(report, indent=None if args.json else 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
