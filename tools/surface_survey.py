#!/usr/bin/env python3
"""Static survey of the platform surface a title can call, ranked by how likely it stops a boot.

Joins static inputs (names, GUIDs, slot numbers and counts only; no bytes are printed):

  provider tables   runtime/os/xgameruntime_provider.cpp: every COM interface the runtime
                    registers and, per slot, implemented (`method<>`), trapping stub (`stub()` or a
                    gap), or fixed-answer stub (a `StubApi` with `SlotPolicy::ReturnFixed`).
  interface survey  `playgta6-recomp survey-interfaces --source name=qapi,proc=QueryApiImpl,
                    out=2,key=0+1 --json`: which slots of which {provider, iid} the title calls and
                    from which functions (call-site addresses).
  call graph        `playgta6-recomp discover --out`: direct and tail call edges per function, plus
                    optionally the recorded indirect targets of #1654 (`<site> <target>` pairs, the
                    site being a return address) as extra edges and as "observed executed" marks.
  import bridge     `program-manifest.json` of `build-program`: imports whose binding is
                    `unresolved`; their IAT call sites are located by scanning the executable's code
                    for `call/jmp [rip+disp]` through that slot (addresses only).

Each trapping slot is given a reachability tier from boot:
  A  the call site's function is reachable from the entry point over direct, tail and recorded
     indirect edges
  B  not reachable that way, but a function observed executing in a run is at most --anc-depth
     reverse direct-call hops above it (dispatch through code pointers, past where the recorded run
     got to)
  C  neither

Hard stops (docs/HARD_STOPS.md: store, licence, entitlement, attestation, device identity,
sign-in) are listed separately and never ranked. Pure stdlib.

    python tools/surface_survey.py --pe <exe> --recomp target/release/playgta6-recomp \
        --targets <indirect-targets.txt> --program-manifest <program-manifest.json> \
        --json-out survey.json --md-out survey.md
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
import struct
import subprocess
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Iterable

SCHEMA = "playgta6-surface-survey"
VERSION = 1
DEFAULT_PROVIDER_SRC = "runtime/os/xgameruntime_provider.cpp"
QAPI_SOURCE = "name=qapi,proc=QueryApiImpl,out=2,key=0+1"
DEFAULT_ANC_DEPTH = 6
UNKNOWN_FN_GAP = 0x20000  # a site farther than this past the nearest function entry belongs to none

# Interface labels whose unimplemented slots are hard stops, and slot-specific hard stops of other
# interfaces. Source: docs/HARD_STOPS.md.
HARD_INTERFACE_LABELS = ("xgameruntime.XStore", "xgameruntime.XStoreExt", "xgameruntime.XUser",
                         "xgameruntime.XUserExt")
_HARD_INTERFACE_SET = frozenset(HARD_INTERFACE_LABELS)
HARD_SLOTS = {("xgameruntime.XSystem", 4), ("xgameruntime.XSystem", 5)}
HARD_REASON = {
    "xgameruntime.XStore": "store/licence/entitlement",
    "xgameruntime.XStoreExt": "store/licence/entitlement",
    "xgameruntime.XUser": "user account / sign-in",
    "xgameruntime.XUserExt": "user account / sign-in",
    "xgameruntime.XSystem": "device identity / attestation-adjacent",
}


# ---------------------------------------------------------------------------
# Provider tables
# ---------------------------------------------------------------------------

GUID_RE = re.compile(r'constexpr\s+Guid\s+(\w+)\s*=\s*com::make_guid\(\s*"([0-9a-fA-F-]{36})"\s*\)')
ENTRY_RE = re.compile(r'(\w+)::(method|stub)\s*(?:<[^>]*>)?\s*\(\s*"([^"]*)"\s*\)')
SLOT_ENTRY_RE = re.compile(r'\{\s*(\d+)\s*,\s*(\w+)::(method|stub)\s*(?:<[^>]*>)?\s*\(\s*"([^"]*)"\s*\)')
SLOT_TABLE_RE = re.compile(r'constexpr\s+auto\s+(\w+)\s*=\s*slot_table<\s*\d+\s*>\(\{(.*?)\}\);', re.S)
METHOD_ARRAY_RE = re.compile(r'constexpr\s+com::MethodDesc\s+(\w+)\s*\[\]\s*=\s*\{(.*?)\};', re.S)
DECLARE_RE = re.compile(
    r'constexpr\s+auto\s+(\w+)\s*=\s*com::declare_interface<\s*\w+\s*>\(\s*"([^"]+)"\s*,\s*(\w+)\s*,\s*'
    r'([\w.]+|\{\s*\})\s*,\s*\{([^}]*)\}\s*\)', re.S)
SLOT_COUNT_RE = re.compile(r'\.slot_count\s*=\s*(\d+)')
API_RE = re.compile(r'\{\s*(k\w+)\s*,\s*(k\w+)\s*,\s*&(\w+)\.info')
_IAT_CALL_JMP_RE = re.compile(rb"\xff[\x15\x25]")
_IAT_SCAN_CHUNK = 4 * 1024 * 1024
_I32_STRUCT = struct.Struct("<i")
_SEC_HDR_STRUCT = struct.Struct("<8sIIIIIIHHI")
_HOST_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/]|\\\\[^\\\s]+\\|/(?:Users|home)/[^/\s]+)[^\s\"'|,;)]*"
)


def _sanitize_text(text: str) -> str:
    """Strip local host paths and usernames from diagnostic snippets."""
    if "\\" in text or ":/" in text or "/Users/" in text or "/home/" in text:
        return _HOST_PATH_RE.sub("<path>", text)
    return text


def parse_provider(text: str) -> list[dict[str, Any]]:
    """Registered interfaces: label, provider GUID, iid, slot_count, policy and per-slot status."""
    guids = {m.group(1): m.group(2).lower() for m in GUID_RE.finditer(text)}
    tables: dict[str, dict[int, tuple[str, str]]] = {}
    for m in SLOT_TABLE_RE.finditer(text):
        tables[m.group(1)] = {
            int(sm.group(1)): (sm.group(4), sm.group(3))
            for sm in SLOT_ENTRY_RE.finditer(m.group(2))
        }
    for m in METHOD_ARRAY_RE.finditer(text):
        tables[m.group(1)] = {
            3 + i: (em.group(3), em.group(2))
            for i, em in enumerate(ENTRY_RE.finditer(m.group(2)))
        }
    declared: dict[str, dict[str, Any]] = {}
    for m in DECLARE_RE.finditer(text):
        var, label, _guid_name, table_ref, opts = m.groups()
        slots = tables.get(table_ref.split(".", 1)[0], {})
        count = SLOT_COUNT_RE.search(opts)
        policy = "ReturnFixed" if "ReturnFixed" in opts else "Trap"
        declared[var] = {"label": label, "slots": slots, "slot_count": int(count.group(1)) if count else 0,
                         "policy": policy}
    out = []
    for m in API_RE.finditer(text):
        prov, iid, var = m.groups()
        d = declared.get(var)
        if d is None or prov not in guids or iid not in guids:
            continue
        out.append({"label": d["label"], "provider": guids[prov], "iid": guids[iid], "slot_count": d["slot_count"],
                    "policy": d["policy"], "slots": d["slots"]})
    return out


def slot_status(iface: dict[str, Any], slot: int) -> tuple[str, str]:
    """(status, name) of one slot: implemented, trap, or fixed (a non-trapping fixed answer)."""
    entry = iface["slots"].get(slot)
    if entry is not None and entry[1] == "method":
        return "implemented", entry[0]
    name = entry[0] if entry else f"slot {slot}"
    if iface["policy"] == "ReturnFixed" and slot < iface["slot_count"]:
        return "fixed", name
    return "trap", name


def is_hard(label: str, slot: int) -> str | None:
    if label in _HARD_INTERFACE_SET or (label, slot) in HARD_SLOTS:
        return HARD_REASON[label]
    return None


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

def hx(text: str) -> int:
    return int(text, 16)


class Graph:
    def __init__(self, functions: Iterable[dict[str, Any]]):
        entries: list[int] = []
        out: dict[int, set[int]] = defaultdict(set)
        for f in functions:
            e = int(f["entry"], 16)
            entries.append(e)
            callees = f.get("callees")
            tail_calls = f.get("tail_calls")
            if callees or tail_calls:
                edges = out[e]
                if callees:
                    edges.update(int(c, 16) for c in callees)
                if tail_calls:
                    edges.update(int(c, 16) for c in tail_calls)
        entries.sort()
        self.entries = entries
        self.out = out
        self.entry_set = set(entries)
        self.executed: set[int] = set()
        self._rev: dict[int, set[int]] | None = None

    def function_of(self, va: int) -> int | None:
        i = bisect.bisect_right(self.entries, va) - 1
        if i < 0 or va - self.entries[i] > UNKNOWN_FN_GAP:
            return None
        return self.entries[i]

    def add_trace(self, pairs: Iterable[tuple[int, int]]) -> int:
        """Adds dispatched (return-address site, target) pairs as edges; returns new edges."""
        n = 0
        entries = self.entries
        out = self.out
        executed = self.executed
        bisect_right = bisect.bisect_right
        fn_cache: dict[int, int | None] = {}

        def lookup(va: int) -> int | None:
            res = fn_cache.get(va, -1)
            if res != -1:
                return res
            i = bisect_right(entries, va) - 1
            res = None if (i < 0 or va - entries[i] > UNKNOWN_FN_GAP) else entries[i]
            fn_cache[va] = res
            return res

        for site, target in pairs:
            src = lookup(site - 1)
            dst = lookup(target)
            if dst is not None:
                executed.add(dst)
            if src is not None:
                executed.add(src)
                if dst is not None:
                    edges = out[src]
                    before = len(edges)
                    edges.add(dst)
                    if len(edges) > before:
                        n += 1
        self._rev = None
        return n

    def reverse(self) -> dict[int, set[int]]:
        if self._rev is None:
            rev: dict[int, set[int]] = defaultdict(set)
            for s, ts in self.out.items():
                for t in ts:
                    rev[t].add(s)
            self._rev = rev
        return self._rev

    def forward_depths(self, root: int) -> dict[int, int]:
        start = root if root in self.entry_set else self.function_of(root)
        if start is None:
            return {}
        depth = {start: 0}
        q = deque([start])
        out_get = self.out.get
        while q:
            f = q.popleft()
            targets = out_get(f)
            if not targets:
                continue
            next_d = depth[f] + 1
            for t in targets:
                if t not in depth:
                    depth[t] = next_d
                    q.append(t)
        return depth

    def ancestor_depths(self, limit: int) -> dict[int, int]:
        """Fewest reverse hops (<= limit) from every reachable fn up to a function in self.executed,
        computed in a single multi-source forward BFS without constructing reverse()."""
        if not self.executed:
            return {}
        dist: dict[int, int] = {fn: 0 for fn in self.executed}
        if limit <= 0:
            return dist
        frontier = list(self.executed)
        out_get = self.out.get
        for hop in range(1, limit + 1):
            nxt: list[int] = []
            for f in frontier:
                targets = out_get(f)
                if not targets:
                    continue
                for t in targets:
                    if t not in dist:
                        dist[t] = hop
                        nxt.append(t)
            if not nxt:
                break
            frontier = nxt
        return dist

    def ancestor_hops(self, fn: int, limit: int) -> int | None:
        """Fewest reverse hops from fn up to a function observed executing, within limit."""
        if not self.executed:
            return None
        if fn in self.executed:
            return 0
        rev = self.reverse()
        seen = {fn}
        frontier = [fn]
        for hop in range(1, limit + 1):
            nxt = []
            for f in frontier:
                for p in rev.get(f, ()):
                    if p in seen:
                        continue
                    if p in self.executed:
                        return hop
                    seen.add(p)
                    nxt.append(p)
            frontier = nxt
            if not frontier:
                break
        return None


def _iter_targets(lines: Iterable[str]) -> Iterable[tuple[int, int]]:
    for raw in lines:
        head = raw.split("#", 1)[0]
        parts = head.split()
        if len(parts) == 2:
            try:
                yield int(parts[0], 16), int(parts[1], 16)
            except ValueError:
                pass


def parse_targets(text: str) -> list[tuple[int, int]]:
    return list(_iter_targets(text.splitlines()))


# ---------------------------------------------------------------------------
# PE header (integers only) and import call sites
# ---------------------------------------------------------------------------

def read_pe_layout(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        head = f.read(0x1000)
        lfanew = struct.unpack_from("<I", head, 0x3C)[0]
        nsec, = struct.unpack_from("<H", head, lfanew + 6)
        opt_size, = struct.unpack_from("<H", head, lfanew + 20)
        opt = lfanew + 24
        sec = opt + opt_size
        need = sec + 40 * nsec
        if need > len(head):
            head += f.read(need - len(head))
    entry_rva, = struct.unpack_from("<I", head, opt + 16)
    image_base, = struct.unpack_from("<Q", head, opt + 24)
    sections = []
    unpack_sec = _SEC_HDR_STRUCT.unpack_from
    for i in range(nsec):
        name, vsize, va, rsize, raw, _r, _l, _n, _m, chars = unpack_sec(head, sec + 40 * i)
        sections.append({"name": name.rstrip(b"\0").decode("latin1"), "va": va, "vsize": vsize,
                         "raw": raw, "rsize": rsize, "exec": bool(chars & 0x20000000)})
    return {"image_base": image_base, "entry": image_base + entry_rva, "sections": sections}


def find_iat_sites(path: Path, layout: dict[str, Any], slot_rvas: dict[int, str]) -> dict[str, list[int]]:
    """VAs of `call [rip+d]` / `jmp [rip+d]` through one of the given IAT slots (addresses only)."""
    found: dict[str, list[int]] = defaultdict(list)
    if not slot_rvas:
        return found
    finditer = _IAT_CALL_JMP_RE.finditer
    unpack_i32 = _I32_STRUCT.unpack_from
    slot_rvas_get = slot_rvas.get
    image_base = layout["image_base"]
    with path.open("rb") as f:
        for s in layout["sections"]:
            if not s["exec"]:
                continue
            sec_len = min(s["rsize"], s["vsize"])
            if sec_len < 6:
                continue
            f.seek(s["raw"])
            remaining = sec_len
            sec_va = s["va"]
            base_va = image_base + sec_va
            tail = b""
            buf_start = 0
            while remaining > 0:
                chunk = f.read(min(remaining, _IAT_SCAN_CHUNK))
                if not chunk:
                    break
                remaining -= len(chunk)
                buf = tail + chunk if tail else chunk
                buf_len = len(buf)
                limit = buf_len - 6
                if limit >= 0:
                    for m in finditer(buf):
                        i = m.start()
                        if i > limit:
                            break
                        disp = unpack_i32(buf, i + 2)[0]
                        sec_off = buf_start + i
                        name = slot_rvas_get(sec_va + sec_off + 6 + disp)
                        if name is not None:
                            found[name].append(base_va + sec_off)
                if buf_len >= 5:
                    tail = buf[buf_len - 5:]
                    buf_start += buf_len - 5
                else:
                    tail = buf
    return found


# ---------------------------------------------------------------------------
# Survey
# ---------------------------------------------------------------------------

TIER_RANK = {"A": 0, "B": 1, "C": 2}


def normalise_guid(g: str) -> str:
    return g.strip("{}").lower()


def classify_reach(
    graph: Graph,
    fwd: dict[int, int],
    site: int,
    anc_depth: int,
    anc_depths: dict[int, int] | None = None,
) -> dict[str, Any]:
    fn = graph.function_of(site)
    if fn is None:
        return {"tier": "C", "depth": None, "anc": None}
    d = fwd.get(fn)
    if d is not None:
        return {"tier": "A", "depth": d, "anc": None}
    anc = anc_depths.get(fn) if anc_depths is not None else graph.ancestor_hops(fn, anc_depth)
    return {"tier": "B" if anc is not None else "C", "depth": None, "anc": anc}


def best_reach(reaches: list[dict[str, Any]]) -> dict[str, Any]:
    big = 10**6
    return min(reaches, key=lambda r: (TIER_RANK[r["tier"]], r["depth"] if r["depth"] is not None else big,
                                       r["anc"] if r["anc"] is not None else big))


def build_survey(
    provider: list[dict[str, Any]],
    survey: dict[str, Any],
    graph: Graph | None,
    entry: int | None,
    stop: tuple[str, int],
    anc_depth: int,
    imports: dict[str, Any] | None,
    *,
    fwd: dict[int, int] | None = None,
    anc_depths: dict[int, int] | None = None,
) -> dict[str, Any]:
    by_key = {(i["provider"], i["iid"]): i for i in provider}
    if fwd is None:
        fwd = graph.forward_depths(entry) if graph is not None and entry is not None else {}
    if anc_depths is None and graph is not None:
        anc_depths = graph.ancestor_depths(anc_depth)
    rows: list[dict[str, Any]] = []
    unregistered: list[dict[str, Any]] = []
    ranked: list[dict[str, Any]] = []
    hard: list[dict[str, Any]] = []
    counts: dict[str, int] = defaultdict(int)
    current_stop: dict[str, Any] | None = None
    for src in survey.get("sources", ()):
        for k in src.get("keys", ()):
            if len(k["key"]) != 2:
                continue
            prov, iid = normalise_guid(k["key"][0]), normalise_guid(k["key"][1])
            iface = by_key.get((prov, iid))
            for sl in k["slots"]:
                slot = sl["slot"]
                if slot < 3:
                    continue  # IUnknown
                if iface is None:
                    unregistered.append({"provider": prov, "iid": iid, "slot": slot, "sites": sl["sites"]})
                    continue
                sites = [int(a, 16) for a in sl.get("examples", ())]
                status, name = slot_status(iface, slot)
                reach = best_reach([classify_reach(graph, fwd, s, anc_depth, anc_depths) for s in sites]) \
                    if graph is not None and sites else None
                hard_stop = is_hard(iface["label"], slot)
                is_stop = (iface["label"], slot) == stop
                row = {
                    "interface": iface["label"], "provider": prov, "iid": iid, "slot": slot, "name": name,
                    "status": status, "hard_stop": hard_stop,
                    "call_sites": sl["sites"], "wrapper_functions": sl["functions"],
                    "caller_sites": sl["caller_sites"], "min_args": sl["min_args"],
                    "tier": reach["tier"] if reach else "?", "depth": reach["depth"] if reach else None,
                    "anc_hops": reach["anc"] if reach else None,
                    "is_current_stop": is_stop,
                    "_sites": sites,
                }
                rows.append(row)
                counts[status] += 1
                if is_stop and current_stop is None:
                    current_stop = row
                if status == "trap":
                    if hard_stop:
                        hard.append(row)
                    elif not is_stop:
                        ranked.append(row)
    # Only a trapping slot stops a boot; a fixed-answer stub answers. Order: reachability tier,
    # blast radius (direct callers of the wrappers), then closeness to the entry.
    ranked.sort(key=lambda r: (TIER_RANK.get(r["tier"], 3), -r["caller_sites"],
                               r["depth"] if r["depth"] is not None else 10**6, r["interface"], r["slot"]))
    hard.sort(key=lambda r: (TIER_RANK.get(r["tier"], 3), r["interface"], r["slot"]))
    return {
        "schema": SCHEMA, "version": VERSION,
        "stop": {"interface": stop[0], "slot": stop[1]},
        "interfaces_registered": len(provider),
        "called_slots": len(rows), "by_status": dict(counts),
        "graph": None if graph is None else {
            "functions": len(graph.entries), "reachable_from_entry": len(fwd),
            "observed_executed": len(graph.executed)},
        "unregistered_interface_slots": unregistered,
        "current_stop": current_stop,
        "ranked": ranked, "hard_stops": hard, "all_called_slots": rows, "imports": imports,
    }


def summarise_imports(
    manifest: dict[str, Any],
    layout: dict[str, Any] | None,
    pe: Path | None,
    graph: Graph | None,
    fwd: dict[int, int],
    anc_depth: int,
    *,
    anc_depths: dict[int, int] | None = None,
) -> dict[str, Any]:
    imps = manifest.get("imports", ())
    main_name = next((m.get("file") for m in manifest.get("modules", ()) if m.get("role") == "exe"), None)
    counts: dict[str, int] = defaultdict(int)
    unresolved: list[tuple[dict[str, Any], str]] = []
    for i in imps:
        binding = i["binding"]
        counts[binding] += 1
        if binding == "unresolved" and (main_name is None or i["importer"] == main_name):
            lab = f'{i["dll"]}!{i["name"] or "#" + str(i["ordinal"])}'
            unresolved.append((i, lab))

    slot_rvas = {int(i["slot_rva"], 16): lab for i, lab in unresolved}
    sites = find_iat_sites(pe, layout, slot_rvas) if layout and pe and slot_rvas else {}
    if anc_depths is None and graph is not None and sites:
        anc_depths = graph.ancestor_depths(anc_depth)
    rows = []
    for i, lab in unresolved:
        imp_sites = sites.get(lab)
        reach = best_reach([classify_reach(graph, fwd, s, anc_depth, anc_depths) for s in imp_sites]) \
            if graph is not None and imp_sites else None
        rows.append({"import": lab, "reason": i.get("reason"), "call_sites": len(imp_sites) if imp_sites else 0,
                     "tier": reach["tier"] if reach else "?", "depth": reach["depth"] if reach else None})
    rows.sort(key=lambda r: (TIER_RANK.get(r["tier"], 3), -r["call_sites"], r["import"]))
    return {"total": len(imps), "by_binding": dict(counts), "unresolved_in_main_module": rows}


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def public_row(r: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in r.items() if not k.startswith("_")}


def to_json(s: dict[str, Any], with_addresses: bool) -> str:
    out = dict(s)
    cache: dict[int, dict[str, Any]] = {}

    def pub(r: dict[str, Any], add_addrs: bool) -> dict[str, Any]:
        key = id(r)
        if add_addrs:
            cached = cache.get(key)
            if cached is None:
                p = public_row(r)
                if with_addresses:
                    p["call_site_addresses"] = [f"0x{a:x}" for a in r.get("_sites", ())]
                cache[key] = p
                return p
            return cached
        return public_row(r)

    for key in ("ranked", "hard_stops", "all_called_slots"):
        out[key] = [pub(r, True) for r in s[key]]
    if out["current_stop"]:
        out["current_stop"] = pub(out["current_stop"], False)
    return json.dumps(out, indent=2)


def reach_text(r: dict[str, Any]) -> str:
    if r["tier"] == "A":
        return f"A (depth {r['depth']})"
    if r["tier"] == "B":
        return f"B ({r['anc_hops']} hops)"
    return r["tier"]


def to_markdown(s: dict[str, Any], top: int) -> str:
    L = ["# Platform surface survey (static)", ""]
    st = s["by_status"]
    L.append(f"Called slots (title, via QueryApiImpl): {s['called_slots']} = {st.get('implemented', 0)} implemented, "
             f"{st.get('trap', 0)} trapping, {st.get('fixed', 0)} fixed-answer stub. "
             f"Registered interfaces: {s['interfaces_registered']}.")
    g = s["graph"]
    if g:
        L.append(f"Call graph: {g['functions']} functions, {g['reachable_from_entry']} reachable from the entry "
                 f"over direct + recorded indirect edges, {g['observed_executed']} observed executing.")
    cs = s["current_stop"]
    if cs:
        L.append(f"Current stop: {cs['interface']} slot {cs['slot']} {cs['name']} (excluded from the ranking).")
    L += ["", "Reach: A = call site reachable from entry by the graph; B = within a few reverse hops of code "
          "observed running (code-pointer dispatch); C = no evidence. Callers = direct callers of the wrapper "
          "functions (blast radius).", "",
          "## Ranked: trapping slots, not hard stops, excluding the current stop", "",
          "| # | Interface | Slot | Name | Call sites | Callers | Reach |", "|---|---|---|---|---|---|---|"]
    for n, r in enumerate(s["ranked"][:top], 1):
        L.append(f"| {n} | {r['interface']} | {r['slot']} | {r['name']} | {r['call_sites']} | "
                 f"{r['caller_sites']} | {reach_text(r)} |")
    if len(s["ranked"]) > top:
        L.append(f"| | ... {len(s['ranked']) - top} more | | | | | |")
    L += ["", "## Hard stops (owner decision; never implemented by agents)", "",
          "| Interface | Slot | Name | Why | Call sites | Reach |", "|---|---|---|---|---|---|"]
    for r in s["hard_stops"]:
        L.append(f"| {r['interface']} | {r['slot']} | {r['name']} | {r['hard_stop']} | {r['call_sites']} | "
                 f"{reach_text(r)} |")
    if s["unregistered_interface_slots"]:
        L += ["", "## Called slots of interfaces the runtime does not register"]
        for u in s["unregistered_interface_slots"]:
            L.append(f"- {{{u['provider']}}}/{{{u['iid']}}} slot {u['slot']} ({u['sites']} sites)")
    im = s["imports"]
    if im:
        L += ["", "## Imports (program manifest)", "",
              f"{im['total']} imports across modules; bindings: " +
              ", ".join(f"{k} {v}" for k, v in sorted(im["by_binding"].items())) + "."]
        if im["unresolved_in_main_module"]:
            L += ["", "| Unresolved import (main module) | Reason | Call sites | Reach |", "|---|---|---|---|"]
            for r in im["unresolved_in_main_module"][:top]:
                L.append(f"| {r['import']} | {r['reason']} | {r['call_sites']} | {r['tier']} |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_recomp(recomp: Path, args: list[str]) -> None:
    proc = subprocess.run([str(recomp), *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"{recomp.name} {args[0]} failed: {_sanitize_text(proc.stderr.strip()[:300])}")


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Static platform-surface survey ranked by boot-stop likelihood.")
    ap.add_argument("--pe", type=Path, help="the title executable (read only: header and import-slot scan)")
    ap.add_argument("--recomp", type=Path, help="playgta6-recomp binary, to produce missing --survey-json/--discover-json")
    ap.add_argument("--provider-src", type=Path,
                    default=Path(__file__).resolve().parent.parent / DEFAULT_PROVIDER_SRC)
    ap.add_argument("--survey-json", type=Path, help="survey-interfaces --json output (source: QueryApiImpl)")
    ap.add_argument("--discover-json", type=Path, help="discover --out output (callees per function)")
    ap.add_argument("--targets", type=Path, help="recorded indirect targets (#1654 file)")
    ap.add_argument("--program-manifest", type=Path, help="build-program program-manifest.json (imports)")
    ap.add_argument("--stop", default="xgameruntime.XSystem:5", help="current stop, <interface label>:<slot>")
    ap.add_argument("--anc-depth", type=int, default=DEFAULT_ANC_DEPTH)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--md-out", type=Path)
    ap.add_argument("--with-addresses", action="store_true", help="keep call-site addresses in the JSON (local use)")
    a = ap.parse_args(argv)

    survey_path, discover_path = a.survey_json, a.discover_json
    if survey_path is None or discover_path is None:
        if not (a.recomp and a.pe):
            ap.error("--survey-json and --discover-json need --recomp and --pe to be produced")
        work = (a.json_out or a.md_out or Path("surface_survey")).resolve().parent
        if survey_path is None:
            survey_path = work / "surface_survey.qapi.json"
            run_recomp(a.recomp, ["survey-interfaces", str(a.pe), "--source", QAPI_SOURCE, "--examples", "1000",
                                  "--json", "--out", str(survey_path)])
        if discover_path is None:
            discover_path = work / "surface_survey.discover.json"
            run_recomp(a.recomp, ["discover", str(a.pe), "--out", str(discover_path)])

    provider = parse_provider(a.provider_src.read_text(encoding="utf-8", errors="replace"))
    survey = _load_json(survey_path)
    graph = Graph(_load_json(discover_path)["functions"])
    if a.targets and a.targets.is_file():
        with a.targets.open("r", encoding="utf-8", errors="replace") as tf:
            graph.add_trace(_iter_targets(tf))
    layout = read_pe_layout(a.pe) if a.pe else None
    entry = layout["entry"] if layout else None
    label, _, slot = a.stop.rpartition(":")
    fwd = graph.forward_depths(entry) if entry is not None else {}
    anc_depths = graph.ancestor_depths(a.anc_depth)
    imports = None
    if a.program_manifest:
        imports = summarise_imports(_load_json(a.program_manifest), layout, a.pe,
                                    graph, fwd, a.anc_depth, anc_depths=anc_depths)
    result = build_survey(provider, survey, graph, entry, (label, int(slot)), a.anc_depth, imports,
                          fwd=fwd, anc_depths=anc_depths)
    md = to_markdown(result, a.top)
    if a.json_out:
        a.json_out.write_text(to_json(result, a.with_addresses), encoding="utf-8")
    if a.md_out:
        a.md_out.write_text(md, encoding="utf-8")
    if not a.json_out and not a.md_out:
        sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
