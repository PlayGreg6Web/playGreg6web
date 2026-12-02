#!/usr/bin/env python3
"""Census of shader programs that cannot run, so dropped draws can be explained.

Reads (all optional, at least one of --pack-report/--pack/--reflect is needed):
  --pack-report  translator summary JSON written next to the pack (`entries`, skip counters)
  --pack         the .wgsl.pack itself (only the 16-byte header and entry table are read)
  --reflect      the `<pack>.reflect.json` stage sidecar
  --boot-report  a runtime boot-report.json (aggregate draw/dispatch drop counters)
  --boot-log     the matching boot.log (reflection / mesh join failures, no-shader-module lines)
  --drop-counts  JSON {"0x<hash>": draws_lost} when per-program drop counts are available

Writes a sanitized summary (hashes, counts and categories only, never shader bytes) as JSON and/or
markdown. Pure stdlib.

    python tools/program_census.py --pack-report mesh.json --reflect mesh.wgsl.pack.reflect.json \
        --pack mesh.wgsl.pack --boot-report runs/x/boot-report.json --boot-log runs/x/boot.log \
        --json-out census.json --md-out census.md
"""

from __future__ import annotations

import argparse
import contextlib
import heapq
import json
import re
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

SCHEMA = "playgta6-program-census"
VERSION = 1
MESH_RECORD_LIMIT_BYTES = 32 * 1024  # the host's per-mesh-group output limit named in the backlog
MESH_MAX_DIM = 256
STAGES = ("vertex", "fragment", "compute")
STAGE_CODES = {1: "vertex", 2: "fragment", 3: "compute"}
_WRITABLE_KINDS = frozenset(("storage", "storage_texture"))
_PHASE_ORDER = {"draws_0": 0, "draws_1_9": 1, "draws_10_99": 2, "draws_100_999": 3, "draws_1000_plus": 4}

# Pre-compiled patterns for hot parsing and sanitization paths.
_HASH_RE = re.compile(r"0x[0-9a-fA-F]{1,16}")
_HEX_RE = re.compile(r"0x[0-9a-fA-F]+")
_SGPR_RE = re.compile(r"\bs\d+\b")
_INT_RE = re.compile(r"\b\d+\b")
_FAIL_BVH_ADDR_RE = re.compile(r"bvh|address", re.IGNORECASE)
_HOST_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/]|\\\\[^\\\s]+\\|/(?:Users|home)/[^/\s]+)[^\s\"'|,;)]*"
)
_PACK_HEADER_STRUCT = struct.Struct("<4sIII")
_PACK_ENTRY_V1 = struct.Struct("<QB3s8x")
_PACK_ENTRY_V2 = struct.Struct("<QB3s12x")

# A packed stage is attributed to the first of these that applies (every reason is also counted as a tag).
PRIMARY_ORDER = (
    "mesh_oversize",
    "not_naga_validated",
    "unsupported_ops",
    "writable_binding_without_source",
    "binding_without_source",
    "no_reflection_entry",
)
EXPLAIN = {
    "not_in_pack_oversize": "over the pack's WGSL size cap, so not packed (raw-address/BVH builders and large geometry shaders land here)",
    "not_in_pack_other": "failed translation, over budget or otherwise not packed",
    "mesh_oversize": "mesh program whose per-group output record exceeds the output limit",
    "not_naga_validated": "packed but the WGSL failed validation",
    "unsupported_ops": "packed with at least one op the translator emits as unsupported (the program may still run, but computes wrong values)",
    "writable_binding_without_source": "UAV (storage / storage texture) with no resolvable source: writes go nowhere",
    "binding_without_source": "read-only binding with no resolvable source (runtime binds a default or null)",
    "no_reflection_entry": "in the pack but absent from the reflection sidecar (runtime keeps its conventions)",
}


def _norm_kind(kind: str) -> str:
    return kind.replace("-", "_")


def _sanitize_text(text: str) -> str:
    """Strip local host paths and usernames from diagnostic strings."""
    if "\\" in text or ":/" in text or "/Users/" in text or "/home/" in text:
        return _HOST_PATH_RE.sub("<path>", text)
    return text


def _is_hash(h: Any) -> bool:
    return isinstance(h, str) and _HASH_RE.fullmatch(h) is not None


def _canon(h: str) -> str:
    if len(h) == 18 and h[0] == "0" and h[1] == "x":
        return h.lower()
    return "0x%016x" % int(h, 16)


def read_pack_toc(path: Path) -> dict[str, str]:
    """hash -> stage name, from the WGPK header and entry table only (v1 20 B, v2 24 B entries)."""
    with path.open("rb") as f:
        hdr = f.read(16)
        if len(hdr) != 16:
            raise ValueError(f"{path.name}: not a WGPK v1/v2 pack")
        magic, version, count, _flags = _PACK_HEADER_STRUCT.unpack(hdr)
        if magic != b"WGPK" or version not in (1, 2):
            raise ValueError(f"{path.name}: not a WGPK v1/v2 pack")
        entry_struct = _PACK_ENTRY_V2 if version == 2 else _PACK_ENTRY_V1
        need = count * entry_struct.size
        table = f.read(need)
    if len(table) != need:
        raise ValueError(f"{path.name}: truncated entry table")
    stage_get = STAGE_CODES.get
    result: dict[str, str] = {}
    for index, (shader_hash, code, reserved) in enumerate(entry_struct.iter_unpack(table)):
        if reserved != b"\0\0\0":
            raise ValueError(f"{path.name}: non-zero reserved bytes at entry {index}")
        result["0x%016x" % shader_hash] = stage_get(code, "unknown")
    return result


def mesh_record_bytes(m: dict[str, Any]) -> int:
    return 4 * (4 + int(m["max_vertices"]) * int(m["vertex_words"]) + int(m["max_primitives"]) * 3)


def _mesh_bytes_if_valid(m: dict[str, Any]) -> int | None:
    try:
        mv = int(m["max_vertices"])
        mp = int(m["max_primitives"])
        vw = int(m["vertex_words"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (1 <= mv <= MESH_MAX_DIM and 1 <= mp <= MESH_MAX_DIM):
        return None
    return 4 * (4 + mv * vw + mp * 3)


def mesh_problem(m: dict[str, Any], limit: int) -> str | None:
    try:
        mv, mp, vw = int(m["max_vertices"]), int(m["max_primitives"]), int(m["vertex_words"])
    except (KeyError, TypeError, ValueError):
        return "mesh_output malformed"
    if not (1 <= mv <= MESH_MAX_DIM and 1 <= mp <= MESH_MAX_DIM):
        return "mesh dimensions outside 1..256"
    if 4 * (4 + mv * vw + mp * 3) > limit:
        return "mesh record over output limit"
    return None


def collect_stages(
    entries: Iterable[dict[str, Any]],
    reflect_stages: dict[str, Any] | None,
    pack_toc: dict[str, str] | None,
    limit: int,
) -> dict[str, dict[str, Any]]:
    """Per-hash facts: stage, reasons (set), unresolved binding kinds, mesh flag."""
    stages: dict[str, dict[str, Any]] = {}
    hash_match = _HASH_RE.fullmatch
    for e in entries:
        h = e.get("hash_fnv1a64")
        if not isinstance(h, str) or hash_match(h) is None:
            continue
        reasons: set[str] = set()
        unresolved: Counter[str] = Counter()
        if e.get("naga_validated") is False:
            reasons.add("not_naga_validated")
        if int(e.get("unsupported_op_count") or 0) > 0:
            reasons.add("unsupported_ops")
        for b in e.get("bindings", ()):
            if "source" in b:
                continue
            kind = str(b.get("kind", "unknown")).replace("-", "_")
            unresolved[kind] += 1
            reasons.add("writable_binding_without_source" if kind in _WRITABLE_KINDS else "binding_without_source")
        mesh = e.get("mesh_output")
        is_mesh = isinstance(mesh, dict)
        if is_mesh and mesh_problem(mesh, limit):
            reasons.add("mesh_oversize")
        stages[_canon(h)] = {
            "stage": e.get("stage", "unknown"),
            "reasons": reasons,
            "unresolved": unresolved,
            "mesh": is_mesh,
            "mesh_output": mesh if is_mesh else None,
        }
    reflect_keys: set[str] = set()
    if reflect_stages is not None:
        for key, s in reflect_stages.items():
            if not isinstance(key, str) or hash_match(key) is None:
                continue
            h = _canon(key)
            reflect_keys.add(h)
            st = stages.get(h)
            if st is None:
                st = {
                    "stage": s.get("stage", "unknown"),
                    "reasons": set(),
                    "unresolved": Counter(),
                    "mesh": False,
                    "mesh_output": None,
                }
                stages[h] = st
            sc_unresolved: Counter[str] | None = None
            sc_unresolved_reasons: Counter[str] | None = None
            sc_heap: Counter[str] | None = None
            for sb in s.get("bindings") or ():
                src = sb.get("source")
                if not isinstance(src, dict):
                    continue
                kind = str(sb.get("kind", "unknown")).replace("-", "_")
                if "unresolved" in src:
                    if sc_unresolved is None:
                        sc_unresolved = Counter()
                    sc_unresolved[kind] += 1
                    raw_reason = src["unresolved"]
                    reason = (
                        _sanitize_text(raw_reason).strip()
                        if isinstance(raw_reason, str) and raw_reason.strip()
                        else "unspecified"
                    )
                    if sc_unresolved_reasons is None:
                        sc_unresolved_reasons = Counter()
                    sc_unresolved_reasons[reason] += 1
                else:
                    for sk in src:
                        if sk.endswith("_heap"):
                            if sc_heap is None:
                                sc_heap = Counter()
                            sc_heap[f"{kind}:{sk}"] += 1
            if sc_unresolved is not None:
                st["sc_unresolved"] = sc_unresolved
            if sc_unresolved_reasons is not None:
                st["sc_unresolved_reasons"] = sc_unresolved_reasons
            if sc_heap is not None:
                st["sc_heap"] = sc_heap
            mesh = s.get("mesh_output")
            if isinstance(mesh, dict):
                st["mesh"] = True
                st["mesh_output"] = mesh
                if mesh_problem(mesh, limit):
                    st["reasons"].add("mesh_oversize")
    if pack_toc is not None:
        for h, name in pack_toc.items():
            if h not in stages:
                stages[h] = {"stage": name, "reasons": set(), "unresolved": Counter(), "mesh": False, "mesh_output": None}
    if reflect_stages is not None:
        for h, st in stages.items():
            if h not in reflect_keys:
                st["reasons"].add("no_reflection_entry")
    return stages


JOIN_HEAD = re.compile(r"reflection join failed \((vertex|compute) (0x[0-9a-fA-F]+)(?:, pixel (0x[0-9a-fA-F]+))?\)")
MESH_HEAD = re.compile(
    r"mesh pipeline layout join failed \((?:as (0x[0-9a-fA-F]+), )?mesh (0x[0-9a-fA-F]+)(?:, (?:ps|pixel) (0x[0-9a-fA-F]+))?\)"
)
NO_MODULE = re.compile(r"no shader module for DXIL identity (0x[0-9a-fA-F]+) \((vertex|pixel|compute) shader")


def normalize_why(why: str) -> str:
    why = _sanitize_text(why)
    why = _HEX_RE.sub("0xH", why)
    why = _SGPR_RE.sub("sN", why)
    why = _INT_RE.sub("N", why)
    return why.strip()


def parse_boot_log(lines: Iterable[str]) -> dict[str, Any]:
    reasons: Counter[str] = Counter()
    per_reason: dict[str, set[str]] = defaultdict(set)
    heads = {"reflection_join": 0, "mesh_layout_join": 0}
    no_module: dict[str, set[str]] = defaultdict(set)
    current: list[str] | None = None
    no_mod_search = NO_MODULE.search
    join_search = JOIN_HEAD.search
    mesh_search = MESH_HEAD.search
    for raw in lines:
        line = raw.rstrip("\r\n")
        if "no shader module" in line:
            m = no_mod_search(line)
            if m:
                no_module[m.group(2)].add(_canon(m.group(1)))
                current = None
                continue
        if "reflection join failed (" in line:
            j = join_search(line)
            if j:
                heads["reflection_join"] += 1
                g3 = j.group(3)
                current = [_canon(j.group(2)), _canon(g3)] if g3 else [_canon(j.group(2))]
                continue
        if "mesh pipeline layout join failed (" in line:
            mm = mesh_search(line)
            if mm:
                heads["mesh_layout_join"] += 1
                current = [_canon(g) for g in mm.groups() if g]
                continue
        if current is not None:
            if not line.strip() or "d3d12_xs:" in line:
                current = None
                continue
            if ": " in line:
                why = normalize_why(line.split(": ", 1)[1])
                reasons[why] += 1
                per_reason[why].update(current)
    return {
        "join_failure_events": heads,
        "join_failure_reasons": [{"reason": r, "bindings": n, "programs": len(per_reason[r])} for r, n in reasons.most_common()],
        "join_failed_hashes": sorted({h for s in per_reason.values() for h in s}),
        "no_shader_module_programs": {k: len(v) for k, v in sorted(no_module.items())},
    }


DROP_COUNTER_KEYS = (
    "draws_issued", "draws_emitted", "draws_no_shader_module", "draws_mesh_pipeline", "draws_rect_list",
    "draws_dropped_by_bridge", "dispatches_issued", "dispatches_emitted", "dispatches_no_shader_module",
    "dispatches_dropped_by_bridge", "indirect_executions_skipped", "copies_skipped",
    "reflection_unresolved_bindings", "reflection_lane_indexed_unbound", "reflection_table_slots_outside_rs",
    "reflection_vertex_inputs_defaulted",
)


def _read_phases(table: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """{phase: {draws, dispatches, entries: {hash: draws+dispatches}}} from a gpu_drop_table / binding_fallbacks block."""
    out: dict[str, dict[str, Any]] = {}
    for p in table.get("phases") or ():
        if isinstance(p, dict) and p.get("name"):
            out[str(p["name"])] = {
                "draws": int(p.get("draws") or 0), "dispatches": int(p.get("dispatches") or 0),
                "entries": {_canon(e["hash"]): int(e.get("draws") or 0) + int(e.get("dispatches") or 0)
                            for e in p.get("entries") or () if isinstance(e, dict) and _is_hash(e.get("hash"))}}
    return out


def _merge_phases(into: dict[str, dict[str, Any]], add: dict[str, dict[str, Any]]) -> None:
    for name, p in add.items():
        d = into.get(name)
        if d is None:
            d = {"draws": 0, "dispatches": 0, "hashes": Counter()}
            into[name] = d
        d["draws"] += p["draws"]
        d["dispatches"] += p["dispatches"]
        d["hashes"].update(p["entries"])


def _phase_rows(merged: dict[str, dict[str, Any]], top: int) -> list[dict[str, Any]]:
    default_ord = len(_PHASE_ORDER)
    return [{"phase": n, "draws": merged[n]["draws"], "dispatches": merged[n]["dispatches"],
             "top_hashes": [{"hash": h, "count": c} for h, c in merged[n]["hashes"].most_common(top)]}
            for n in sorted(merged, key=lambda k: _PHASE_ORDER.get(k, default_ord))]


def read_boot_report(doc: dict[str, Any]) -> dict[str, Any]:
    gw = doc.get("gpu_work") or {}
    counters = {k: gw[k] for k in DROP_COUNTER_KEYS if isinstance(gw.get(k), int)}
    out: dict[str, Any] = {
        "gpu_work": counters,
        "draws_lost_total": sum(counters.get(k, 0) for k in ("draws_no_shader_module", "draws_mesh_pipeline", "draws_dropped_by_bridge")),
        "dispatches_lost_total": sum(counters.get(k, 0) for k in ("dispatches_no_shader_module", "dispatches_dropped_by_bridge")),
    }
    # Per-program tables, if a report carries them: any {hash: count} dict under gpu_work.
    per: dict[str, int] = {}
    for val in gw.values():
        if isinstance(val, dict) and val and all(_is_hash(k) and isinstance(v, int) for k, v in val.items()):
            for k, v in val.items():
                per[_canon(k)] = per.get(_canon(k), 0) + v
    # gpu_drop_table (#1603): per shader hash draws/dispatches lost by reason.
    dt = doc.get("gpu_drop_table") or {}
    rows: dict[str, dict[str, Any]] = {}
    for e in dt.get("entries") or []:
        if isinstance(e, dict) and _is_hash(e.get("hash")):
            r = rows.setdefault(_canon(e["hash"]), {"draws": 0, "dispatches": 0, "reasons": {}})
            r["draws"] += int(e.get("draws") or 0)
            r["dispatches"] += int(e.get("dispatches") or 0)
            for k, v in (e.get("reasons") or {}).items():
                r["reasons"][k] = r["reasons"].get(k, 0) + int(v)
    if rows:
        out["drop_table"] = rows
        for h, r in rows.items():
            if h not in per and r["draws"]:
                per[h] = r["draws"]
    other = dt.get("other") or {}
    out["drop_table_other"] = {"draws": int(other.get("draws") or 0), "dispatches": int(other.get("dispatches") or 0)}
    out["drop_table_phases"] = _read_phases(dt)
    bf = doc.get("binding_fallbacks") or {}
    brows: dict[str, dict[str, Any]] = {}
    for e in bf.get("entries") or []:
        if isinstance(e, dict) and _is_hash(e.get("hash")):
            r = brows.setdefault(_canon(e["hash"]), {"draws": 0, "dispatches": 0, "reasons": {}})
            r["draws"] += int(e.get("draws") or 0)
            r["dispatches"] += int(e.get("dispatches") or 0)
            for k, v in (e.get("reasons") or {}).items():
                r["reasons"][k] = r["reasons"].get(k, 0) + int(v)
    out["binding_fallbacks"] = brows
    bo = bf.get("other") or {}
    out["binding_fallbacks_other"] = {"draws": int(bo.get("draws") or 0), "dispatches": int(bo.get("dispatches") or 0)}
    out["binding_fallbacks_phases"] = _read_phases(bf)
    out["draws_issued"] = int(gw.get("draws_issued") or 0)
    out["presents"] = sum(int(s.get("presents") or 0) for s in doc.get("screen_timeline") or [] if isinstance(s, dict))
    if per:
        out["per_program_drops"] = per
    return out


def build_impact(census_args: dict[str, Any], reports: Iterable[dict[str, Any]], top: int = 20) -> dict[str, Any]:
    """Join the gpu_drop_table of several boot reports with the pack/sidecar census: per hash draws lost by
    reason, stage, unresolved binding kinds weighted by draws, and how many runs / draws are affected."""
    stages: dict[str, Any] = {}
    build_census(**census_args, top=top, stages_out=stages)
    per: dict[str, dict[str, Any]] = {}
    drop_phases: dict[str, dict[str, Any]] = {}
    fb_phases: dict[str, dict[str, Any]] = {}
    fb_per: dict[str, dict[str, Any]] = {}
    report_count = issued = lost = presents_hit = presents = runs_hit = fb_total = 0
    for doc in reports:
        report_count += 1
        rb = read_boot_report(doc)
        issued += rb["draws_issued"]
        presents += rb["presents"]
        dt = rb.get("drop_table")
        run_lost = 0
        if dt:
            for h, r in dt.items():
                p = per.get(h)
                if p is None:
                    p = {"draws": 0, "dispatches": 0, "reasons": {}, "runs": 0}
                    per[h] = p
                p["draws"] += r["draws"]
                p["dispatches"] += r["dispatches"]
                p["runs"] += 1
                p_reasons = p["reasons"]
                for k, v in r["reasons"].items():
                    p_reasons[k] = p_reasons.get(k, 0) + v
                run_lost += r["draws"]
        run_lost += rb["drop_table_other"]["draws"]
        lost += run_lost
        if run_lost or rb["draws_lost_total"]:
            runs_hit += 1
            presents_hit += rb["presents"]
        _merge_phases(drop_phases, rb["drop_table_phases"])
        _merge_phases(fb_phases, rb["binding_fallbacks_phases"])
        for h, r in rb["binding_fallbacks"].items():
            p = fb_per.get(h)
            if p is None:
                p = {"draws": 0, "dispatches": 0, "reasons": {}, "runs": 0}
                fb_per[h] = p
            p["draws"] += r["draws"]
            p["dispatches"] += r["dispatches"]
            p["runs"] += 1
            p_reasons = p["reasons"]
            for k, v in r["reasons"].items():
                p_reasons[k] = p_reasons.get(k, 0) + v
            fb_total += r["draws"]
        fb_total += rb["binding_fallbacks_other"]["draws"]
    for h, p in fb_per.items():
        st = stages.get(h)
        p["stage"] = st.get("stage") if st else None
        p["pack_reason"] = st.get("primary", "not_in_pack") if st else "not_in_pack"
    by_reason: Counter[str] = Counter()
    by_kind: Counter[str] = Counter()
    by_unresolved_reason: Counter[str] = Counter()
    by_stage: Counter[str] = Counter()
    for h, p in per.items():
        st = stages.get(h)
        for k, v in p["reasons"].items():
            by_reason[k] += v
        by_stage[(st.get("stage") if st else None) or "not_in_pack"] += p["draws"] + p["dispatches"]
        if st:
            for k in st.get("sc_unresolved", ()):
                by_kind[k] += p["draws"]
            for r in st.get("sc_unresolved_reasons", ()):
                by_unresolved_reason[r] += p["draws"]
            p["stage"] = st.get("stage")
            p["pack_reason"] = st.get("primary", "not_in_pack")
        else:
            p["stage"] = None
            p["pack_reason"] = "not_in_pack"
    return {
        "reports": report_count, "reports_with_drops": runs_hit,
        "draws_issued": issued, "draws_lost": lost,
        "lost_pct_of_draws": round(100.0 * lost / issued, 4) if issued else 0.0,
        "presents": presents, "presents_in_runs_with_drops": presents_hit,
        "by_reason": [{"reason": k, "count": v} for k, v in by_reason.most_common()],
        "by_stage": [{"stage": k, "count": v} for k, v in by_stage.most_common()],
        "unresolved_kind_weighted_by_draws": [{"kind": k, "draws": v} for k, v in by_kind.most_common()],
        "unresolved_reason_weighted_by_draws": [{"reason": k, "draws": v} for k, v in by_unresolved_reason.most_common()],
        "top_hashes": [dict(hash=h, **p) for h, p in sorted(per.items(), key=lambda kv: -(kv[1]["draws"] + kv[1]["dispatches"]))[:top]],
        "per_phase": _phase_rows(drop_phases, top),
        "binding_fallbacks": {
            "draws": fb_total,
            "pct_of_draws": round(100.0 * fb_total / issued, 4) if issued else 0.0,
            "per_phase": _phase_rows(fb_phases, top),
            "top_hashes": [dict(hash=h, **p) for h, p in
                           sorted(fb_per.items(), key=lambda kv: -(kv[1]["draws"] + kv[1]["dispatches"]))[:top]],
        },
    }


def build_census(
    *,
    pack_report: dict[str, Any] | None = None,
    reflect: dict[str, Any] | None = None,
    pack_toc: dict[str, str] | None = None,
    boot_report: dict[str, Any] | None = None,
    boot_log: Iterable[str] | None = None,
    drop_counts: dict[str, int] | None = None,
    mesh_limit: int = MESH_RECORD_LIMIT_BYTES,
    top: int = 20,
    stages_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    entries = (pack_report or {}).get("entries", ())
    stages = collect_stages(entries, (reflect or {}).get("stages"), pack_toc, mesh_limit)
    census: dict[str, Any] = {"schema": SCHEMA, "version": VERSION, "mesh_record_limit_bytes": mesh_limit}

    if pack_report:
        keys = ("total_blobs", "translated_ok", "skipped_or_failed", "failed", "skipped_oversize", "skipped_budget",
                "omitted_by_budget", "manifest_duplicates_skipped")
        census["translator_summary"] = {k: pack_report[k] for k in keys if isinstance(pack_report.get(k), int)}
        nip = []
        if pack_report.get("skipped_oversize"):
            nip.append({"reason": "not_in_pack_oversize", "count": pack_report["skipped_oversize"], "explain": EXPLAIN["not_in_pack_oversize"]})
        other = sum(int(pack_report.get(k) or 0) for k in ("failed", "skipped_budget", "omitted_by_budget"))
        if other:
            nip.append({"reason": "not_in_pack_other", "count": other, "explain": EXPLAIN["not_in_pack_other"]})
        census["not_in_pack"] = nip
        fails: Counter[str] = Counter()
        fail_search = _FAIL_BVH_ADDR_RE.search
        for f in pack_report.get("failures") or ():
            text = f if isinstance(f, str) else json.dumps(f)
            fails["raw_address_or_bvh" if fail_search(text) else "other"] += 1
        census["translator_failures_by_class"] = dict(fails)

    by_stage: dict[str, dict[str, int]] = {s: {"programs": 0, "with_reason": 0} for s in STAGES}
    primary: Counter[str] = Counter()
    tagged: Counter[str] = Counter()
    primary_by_stage: dict[str, Counter[str]] = defaultdict(Counter)
    unresolved_kinds: Counter[str] = Counter()
    unresolved_programs: Counter[str] = Counter()
    has_reflect = reflect is not None
    sc_kinds: Counter[str] = Counter()
    sc_progs: Counter[str] = Counter()
    sc_reasons: Counter[str] = Counter()
    sc_reason_progs: Counter[str] = Counter()
    sc_heap: Counter[str] = Counter()
    sc_heap_progs: Counter[str] = Counter()
    missing: Counter[str] = Counter()
    missing_writable = 0
    mesh_programs = 0
    mesh_sizes: list[int] = []

    for st in stages.values():
        stage_name = st["stage"]
        stage_bucket = by_stage.get(stage_name)
        if stage_bucket is not None:
            stage_bucket["programs"] += 1
        for k, n in st["unresolved"].items():
            unresolved_kinds[k] += n
            unresolved_programs[k] += 1
        if has_reflect:
            sc_u = st.get("sc_unresolved")
            if sc_u:
                for k, n in sc_u.items():
                    sc_kinds[k] += n
                    sc_progs[k] += 1
            sc_ur = st.get("sc_unresolved_reasons")
            if sc_ur:
                for r, n in sc_ur.items():
                    sc_reasons[r] += n
                    sc_reason_progs[r] += 1
            sc_h = st.get("sc_heap")
            if sc_h:
                for k, n in sc_h.items():
                    sc_heap[k] += n
                    sc_heap_progs[k] += 1
        if st["mesh"]:
            mesh_programs += 1
            mo = st["mesh_output"]
            if mo:
                mb = _mesh_bytes_if_valid(mo)
                if mb is not None and mb <= (1 << 62):
                    mesh_sizes.append(mb)
        reasons = st["reasons"]
        if not reasons:
            continue
        if stage_bucket is not None:
            stage_bucket["with_reason"] += 1
        tagged.update(reasons)
        for r in PRIMARY_ORDER:
            if r in reasons:
                st["primary"] = r
                primary[r] += 1
                primary_by_stage[r][stage_name] += 1
                break
        if has_reflect and "no_reflection_entry" in reasons:
            missing[stage_name] += 1
            if "writable_binding_without_source" in reasons:
                missing_writable += 1

    if stages_out is not None:
        stages_out.update(stages)
    census["packed_programs"] = {"total": len(stages), "by_stage": by_stage}
    census["packed_reasons"] = [
        {"reason": r, "primary_count": primary[r], "tagged_count": tagged[r], "by_stage": dict(primary_by_stage[r]), "explain": EXPLAIN[r]}
        for r in PRIMARY_ORDER if tagged[r]
    ]
    census["unresolved_bindings_by_kind"] = [
        {"kind": k, "bindings": n, "programs": unresolved_programs[k]} for k, n in unresolved_kinds.most_common()
    ]
    if has_reflect:
        census["sidecar_unresolved_by_kind"] = [
            {"kind": k, "bindings": n, "programs": sc_progs[k]} for k, n in sc_kinds.most_common()]
        census["sidecar_unresolved_by_reason"] = [
            {"reason": r, "bindings": n, "programs": sc_reason_progs[r]} for r, n in sc_reasons.most_common()]
        census["sidecar_heap_sourced_by_kind"] = [
            {"kind": k, "bindings": n, "programs": sc_heap_progs[k]} for k, n in sc_heap.most_common()]
        census["sidecar_missing_stages"] = {
            "total": sum(missing.values()), "by_stage": dict(missing),
            "writable_binding_without_source": missing_writable,
        }
    census["mesh"] = {
        "programs": mesh_programs,
        "over_limit": tagged["mesh_oversize"],
        "largest_record_bytes": heapq.nlargest(5, mesh_sizes),
    }

    runtime: dict[str, Any] = {}
    if boot_report:
        runtime.update(read_boot_report(boot_report))
    if boot_log is not None:
        log = parse_boot_log(boot_log)
        failed = log.pop("join_failed_hashes")
        known_count = 0
        known_mesh = 0
        for h in failed:
            st = stages.get(h)
            if st is not None:
                known_count += 1
                if st["mesh"]:
                    known_mesh += 1
        log["join_failed_programs_in_pack"] = known_count
        log["join_failed_programs_not_in_pack"] = len(failed) - known_count
        log["join_failed_mesh_programs"] = known_mesh
        runtime["boot_log"] = log
    drops = dict(runtime.pop("per_program_drops", {}) or {})
    for k, v in (drop_counts or {}).items():
        if _is_hash(k):
            ck = _canon(k)
            drops[ck] = drops.get(ck, 0) + int(v)
    if drops:
        weighted: Counter[str] = Counter()
        wk: Counter[str] | None = Counter() if has_reflect else None
        wr: Counter[str] | None = Counter() if has_reflect else None
        for h, n in drops.items():
            st = stages.get(h)
            if st is None:
                weighted["not_in_pack"] += n
            else:
                weighted[st.get("primary", "packed_no_static_reason")] += n
                if wk is not None:
                    sc_u = st.get("sc_unresolved")
                    if sc_u:
                        for k in sc_u:
                            wk[k] += n
                if wr is not None:
                    sc_ur = st.get("sc_unresolved_reasons")
                    if sc_ur:
                        for r in sc_ur:
                            wr[r] += n
        if wk is not None:
            runtime["drops_weighted_by_sidecar_unresolved_kind"] = [{"kind": k, "draws_lost": n} for k, n in wk.most_common()]
        if wr is not None:
            runtime["drops_weighted_by_sidecar_unresolved_reason"] = [{"reason": r, "draws_lost": n} for r, n in wr.most_common()]
        runtime["drops_weighted_by_reason"] = [{"reason": r, "draws_lost": n} for r, n in weighted.most_common()]
        top_items = sorted(drops.items(), key=lambda kv: -kv[1])[:top]
        runtime["top_dropped_programs"] = [
            {
                "hash": h,
                "draws_lost": n,
                "stage": st.get("stage") if st is not None else None,
                "reason": "not_in_pack" if st is None else st.get("primary", "packed_no_static_reason"),
            }
            for h, n in top_items
            for st in (stages.get(h),)
        ]
    else:
        runtime["per_program_drop_counts"] = "unavailable: the boot report only has aggregate drop counters; pass --drop-counts to weight programs"
    census["runtime"] = runtime
    return census


def render_markdown(c: dict[str, Any]) -> str:
    L: list[str] = ["# Program census", ""]
    ts = c.get("translator_summary")
    if ts:
        L += ["## Translator output", "", "| counter | value |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in ts.items()] + [""]
    if c.get("not_in_pack"):
        L += ["## Never reached the pack", "", "| reason | programs | meaning |", "|---|---:|---|"]
        L += [f"| {r['reason']} | {r['count']} | {r['explain']} |" for r in c["not_in_pack"]] + [""]
    pp = c["packed_programs"]
    L += ["## Packed programs that cannot fully run", "", f"{pp['total']} programs are packed.", "",
          "| stage | packed | with at least one reason |", "|---|---:|---:|"]
    L += [f"| {s} | {v['programs']} | {v['with_reason']} |" for s, v in pp["by_stage"].items()] + [""]
    L += ["| reason | programs (primary) | programs (any) | by stage | meaning |", "|---|---:|---:|---|---|"]
    for r in c["packed_reasons"]:
        bs = ", ".join(f"{k} {v}" for k, v in sorted(r["by_stage"].items()))
        L.append(f"| {r['reason']} | {r['primary_count']} | {r['tagged_count']} | {bs} | {r['explain']} |")
    L += ["", "## Unresolved bindings by kind", "", "| kind | bindings | programs |", "|---|---:|---:|"]
    L += [f"| {u['kind']} | {u['bindings']} | {u['programs']} |" for u in c["unresolved_bindings_by_kind"]]
    if "sidecar_unresolved_by_kind" in c:
        L += ["", "## Sidecar unresolved bindings by kind", "", "| kind | bindings | programs |", "|---|---:|---:|"]
        L += [f"| {u['kind']} | {u['bindings']} | {u['programs']} |" for u in c["sidecar_unresolved_by_kind"]]
        if c.get("sidecar_unresolved_by_reason"):
            L += ["", "## Sidecar unresolved bindings by reason", "", "| reason | bindings | programs |", "|---|---:|---:|"]
            L += [f"| {u['reason']} | {u['bindings']} | {u['programs']} |" for u in c["sidecar_unresolved_by_reason"]]
        L += ["", "## Sidecar heap-indexed sources (resolved to a heap, not a table slot)", "",
              "| kind:source | bindings | programs |", "|---|---:|---:|"]
        L += [f"| {u['kind']} | {u['bindings']} | {u['programs']} |" for u in c["sidecar_heap_sourced_by_kind"]]
        ms = c["sidecar_missing_stages"]
        L += ["", f"Stages missing from the sidecar: {ms['total']} ({', '.join(f'{k} {v}' for k, v in sorted(ms['by_stage'].items()))}); "
              f"{ms['writable_binding_without_source']} with a writable binding without source (needs --pack-report)."]
    m = c["mesh"]
    L += ["", "## Mesh programs", "", f"{m['programs']} mesh programs, {m['over_limit']} over the {c['mesh_record_limit_bytes']} B output limit."]
    rt = c.get("runtime", {})
    if rt:
        L += ["", "## Runtime drops", ""]
        if "gpu_work" in rt:
            L += [f"Draws lost: {rt['draws_lost_total']}, dispatches lost: {rt['dispatches_lost_total']}.", "",
                  "| counter | value |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in rt["gpu_work"].items()] + [""]
        bl = rt.get("boot_log")
        if bl:
            L += [f"Join failures: {bl['join_failure_events']}; programs with no shader module: {bl['no_shader_module_programs']}.",
                  f"Join-failed programs found in the pack: {bl['join_failed_programs_in_pack']} "
                  f"({bl['join_failed_mesh_programs']} mesh), not in the pack: {bl['join_failed_programs_not_in_pack']}.", "",
                  "| join failure reason | bindings | programs |", "|---|---:|---:|"]
            L += [f"| {r['reason']} | {r['bindings']} | {r['programs']} |" for r in bl["join_failure_reasons"]] + [""]
        if rt.get("drops_weighted_by_sidecar_unresolved_kind"):
            L += ["| sidecar unresolved kind | draws lost (programs with it) |", "|---|---:|"]
            L += [f"| {r['kind']} | {r['draws_lost']} |" for r in rt["drops_weighted_by_sidecar_unresolved_kind"]] + [""]
        if rt.get("drops_weighted_by_sidecar_unresolved_reason"):
            L += ["| sidecar unresolved reason | draws lost (programs with it) |", "|---|---:|"]
            L += [f"| {r['reason']} | {r['draws_lost']} |" for r in rt["drops_weighted_by_sidecar_unresolved_reason"]] + [""]
        if "drops_weighted_by_reason" in rt:
            L += ["| reason | draws lost |", "|---|---:|"] + [f"| {r['reason']} | {r['draws_lost']} |" for r in rt["drops_weighted_by_reason"]] + [""]
            L += ["| program | stage | reason | draws lost |", "|---|---|---|---:|"]
            L += [f"| {p['hash']} | {p['stage']} | {p['reason']} | {p['draws_lost']} |" for p in rt["top_dropped_programs"]] + [""]
        elif "per_program_drop_counts" in rt:
            L += [rt["per_program_drop_counts"], ""]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-report", type=Path)
    ap.add_argument("--pack", type=Path)
    ap.add_argument("--reflect", type=Path)
    ap.add_argument("--boot-report", type=Path)
    ap.add_argument("--boot-log", type=Path)
    ap.add_argument("--drop-counts", type=Path)
    ap.add_argument("--impact", type=Path, nargs="+", metavar="BOOT_REPORT",
                    help="join the gpu_drop_table of these boot reports with --pack/--reflect: draws lost per hash/reason/stage")
    ap.add_argument("--mesh-limit-bytes", type=int, default=MESH_RECORD_LIMIT_BYTES)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--md-out", type=Path)
    a = ap.parse_args(argv)
    if not (a.pack_report or a.pack or a.reflect):
        ap.error("need at least one of --pack-report, --pack, --reflect")

    def load(p: Path) -> Any:
        with p.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    if a.impact:
        imp = build_impact(
            dict(pack_report=load(a.pack_report) if a.pack_report else None,
                 reflect=load(a.reflect) if a.reflect else None,
                 pack_toc=read_pack_toc(a.pack) if a.pack else None,
                 mesh_limit=a.mesh_limit_bytes),
            (load(p) for p in a.impact), a.top)
        text = json.dumps(imp, indent=1) + "\n"
        if a.json_out:
            a.json_out.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
        return 0
    with contextlib.ExitStack() as stack:
        log_lines = (
            stack.enter_context(a.boot_log.open("r", encoding="utf-8", errors="replace"))
            if a.boot_log else None
        )
        census = build_census(
            pack_report=load(a.pack_report) if a.pack_report else None,
            reflect=load(a.reflect) if a.reflect else None,
            pack_toc=read_pack_toc(a.pack) if a.pack else None,
            boot_report=load(a.boot_report) if a.boot_report else None,
            boot_log=log_lines,
            drop_counts=load(a.drop_counts) if a.drop_counts else None,
            mesh_limit=a.mesh_limit_bytes,
            top=a.top,
        )
    if a.json_out:
        a.json_out.write_text(json.dumps(census, indent=1) + "\n", encoding="utf-8")
    md = render_markdown(census)
    if a.md_out:
        a.md_out.write_text(md, encoding="utf-8")
    if not a.json_out and not a.md_out:
        sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
