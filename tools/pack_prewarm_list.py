#!/usr/bin/env python3
"""Ship a browser pipeline warm list next to a shader pack as `<pack>.prewarm.pg6w` (#2419).

    python tools/pack_prewarm_list.py <saved warm list .pg6w>... --pack <dir>/merged.wgsl.pack [--merge-existing] [--force] [--json]
    python tools/pack_prewarm_list.py <saved warm list .pg6w>... --out <file> [--merge-existing]

The input is a list the browser saved in a previous run (web/workers/pipeline_warm_list.js: PG6W
version 0x102, optionally gzipped; `?pipelineWarmExport=1` with `--dump-pipelines` writes it to the run
directory). The lists are validated and written gzipped. They have no timestamps: the browser already saves
pipelines in first-use order (this run's pipelines, then older unreached ones), so that order is kept.
On a launch whose profile has no list, or a smaller one, the GPU worker fetches the sidecar and compiles
its pipelines while the title idles in its intro and menus (`?pipelineWarmPack=0` turns that off).

Several lists (one per run) are united by pipeline key, because one run seldom reaches every pipeline.
A pipeline's rank is its position among the pipelines of its list (first use = 0). The union is ordered by
the earliest rank over all lists, ties by argument order: an interleave (every list's first pipeline, then
every list's second, and so on), so a pipeline that any run reaches early stays early. A pipeline in several
lists keeps its lowest age. `--merge-existing` also folds in the current output (`<pack>.prewarm.pg6w`), after
the arguments on ties.

The result respects the worker's prewarm caps (web/workers/pipeline_warm_list.js DEFAULTS): at most 4096
pipelines and 96 MiB of shader module source over the modules they reference. Past a cap the earliest-ranked
pipelines are kept (a prefix of the union order). Modules, bind group layouts and pipeline layouts are
written only when a kept pipeline references them.

With `--pack` the list is checked against that pack first. A pipeline matches when one of its shader modules
is in the pack: by its pack shader key (key1, the RDNA2 code_identity the browser recorded; it survives a
translator change, and the browser re-bases such a module onto the pack's current WGSL, ROADMAP B1), or else by
byte-identical WGSL (ignoring the subgroup diagnostic the browser inserts). A list from another game build
matches neither: under 50% matching pipelines the tool refuses, `--force` writes the list anyway. Modules
matched by WGSL get their pack shader key in the entry's key1, so the browser can re-check the list against the
pack it loads.

The list holds WGSL and descriptors derived from the user's game: the output must stay next to the local
shader pack (gitignored work/ or a path outside the repository). Writing to a tracked path is refused.
Prints counts only.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Iterator, NamedTuple

MAGIC = b"PG6W"
VERSION = 0x102
HEADER = struct.Struct("<4sIII")
ENTRY = struct.Struct("<BBxxIQQ")
KIND_NAMES = ("render", "compute", "module", "bind_group_layout", "pipeline_layout")
KIND_MODULE, KIND_BGL, KIND_LAYOUT = 2, 3, 4
PIPELINE_KINDS = (0, 1)
MAX_PIPELINES = 4096  # web/workers/pipeline_warm_list.js DEFAULTS.maxPipelines
MAX_MODULE_BYTES = 96 * 1024 * 1024  # DEFAULTS.maxModuleBytes
MAX_DETAIL_BYTES = 8 * 1024 * 1024
MAX_ENTRIES = 1 << 16
SIDECAR_SUFFIX = ".prewarm.pg6w"
REPO_ROOT = Path(__file__).resolve().parent.parent
REF_RE = re.compile(rb'\{"\$([mbl])":"([0-9a-f]{16})"\}')
REF_KINDS = {b"m": KIND_MODULE, b"b": KIND_BGL, b"l": KIND_LAYOUT}
PACK_MAGIC = b"WGPK"
PACK_HEADER = struct.Struct("<4sIII")
PACK_ENTRY_V1 = struct.Struct("<QB3sII")  # hash, stage, reserved, offset, length (tools/inspect_wgsl_pack.py)
PACK_ENTRY_V2 = struct.Struct("<QB3sIQ")  # hash, stage, reserved, length, offset
SUBGROUP_DIAGNOSTIC = b"\ndiagnostic(off, subgroup_uniformity);"  # inserted by the browser when absent
MIN_PACK_MATCH = 0.5


class PrewarmListError(ValueError):
    pass


class Entry(NamedTuple):
    kind: int
    age: int
    key0: int
    key1: int
    detail: bytes


def parse_warm_list(data: bytes) -> list[Entry]:
    """Validate a (possibly gzipped) PG6W browser list as decodeWarmList does; return its entries."""
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    if len(data) < HEADER.size:
        raise PrewarmListError("truncated header")
    magic, version, count, _ = HEADER.unpack_from(data)
    if magic != MAGIC:
        raise PrewarmListError("bad magic")
    if version != VERSION:
        raise PrewarmListError(f"unsupported version {version} (not a browser warm list)")
    if count > MAX_ENTRIES:
        raise PrewarmListError("too many entries")
    entries = []
    off = HEADER.size
    for _ in range(count):
        if off + ENTRY.size > len(data):
            raise PrewarmListError("truncated entry")
        kind, age, length, key0, key1 = ENTRY.unpack_from(data, off)
        off += ENTRY.size
        if kind >= len(KIND_NAMES) or length > MAX_DETAIL_BYTES or off + length > len(data):
            raise PrewarmListError("bad entry")
        entries.append(Entry(kind, age, key0, key1, data[off : off + length]))
        off += length
    return entries


def count_kinds(entries: list[Entry]) -> dict[str, int]:
    counts = {name: 0 for name in KIND_NAMES}
    for e in entries:
        counts[KIND_NAMES[e.kind]] += 1
    counts["pipelines"] = counts["render"] + counts["compute"]
    return counts


def summarize_warm_list(data: bytes) -> dict[str, int]:
    """Validate a (possibly gzipped) PG6W browser list; return per-kind counts."""
    return count_kinds(parse_warm_list(data))


def encode_warm_list(entries: list[Entry]) -> bytes:
    parts = [HEADER.pack(MAGIC, VERSION, len(entries), 0)]
    for e in entries:
        parts.append(ENTRY.pack(e.kind, e.age, len(e.detail), e.key0, e.key1))
        parts.append(e.detail)
    return b"".join(parts)


def _refs(detail: bytes) -> Iterator[tuple[int, int]]:
    for m in REF_RE.finditer(detail):
        yield REF_KINDS[m.group(1)], int(m.group(2), 16)


def _dependencies(detail: bytes, deps: dict[tuple[int, int], Entry]) -> list[Entry]:
    """Modules, bind group layouts and pipeline layouts a pipeline descriptor needs (first-reference order)."""
    found: dict[tuple[int, int], Entry] = {}
    todo = list(_refs(detail))
    while todo:
        ref = todo.pop(0)
        dep = deps.get(ref)
        if dep is None or ref in found:
            continue
        found[ref] = dep
        if dep.kind == KIND_LAYOUT:
            todo.extend(_refs(dep.detail))
    return list(found.values())


def union_warm_lists(
    lists: list[list[Entry]], max_pipelines: int = MAX_PIPELINES, max_module_bytes: int = MAX_MODULE_BYTES
) -> tuple[list[Entry], dict[str, int]]:
    """Union lists by pipeline key in earliest-rank order, capped like the worker's prewarm.

    Returns (entries, stats): modules, bind group layouts, pipeline layouts, then the pipelines in union
    order; stats counts `duplicates` (pipelines seen in more than one list) and `dropped` (over a cap).
    """
    deps: dict[tuple[int, int], Entry] = {}
    ranked: list[tuple[int, int, Entry]] = []
    for list_index, entries in enumerate(lists):
        rank = 0
        for e in entries:
            if e.kind in PIPELINE_KINDS:
                ranked.append((rank, list_index, e))
                rank += 1
            else:
                deps.setdefault((e.kind, e.key0), e)
    ranked.sort(key=lambda t: (t[0], t[1]))  # stable

    kept: dict[tuple[int, int], Entry] = {}
    needed: dict[tuple[int, int], Entry] = {}
    dropped: set[tuple[int, int]] = set()
    module_bytes = 0
    duplicates = 0
    full = False
    for _rank, _list, e in ranked:
        key = (e.kind, e.key0)
        if key in kept:
            duplicates += 1
            kept[key] = kept[key]._replace(age=min(kept[key].age, e.age))
            continue
        if full:
            dropped.add(key)
            continue
        new_deps = [d for d in _dependencies(e.detail, deps) if (d.kind, d.key0) not in needed]
        added = sum(len(d.detail) for d in new_deps if d.kind == KIND_MODULE)
        if len(kept) >= max_pipelines or module_bytes + added > max_module_bytes:
            full = True
            dropped.add(key)
            continue
        module_bytes += added
        needed.update(((d.kind, d.key0), d) for d in new_deps)
        kept[key] = e
    order = {KIND_MODULE: 0, KIND_BGL: 1, KIND_LAYOUT: 2}
    out = sorted(needed.values(), key=lambda d: order[d.kind])  # stable: first-reference order per kind
    out.extend(kept.values())
    return out, {"duplicates": duplicates, "dropped": len(dropped)}


def read_pack_toc(pack: Path) -> list[tuple[int, int, int]]:
    """(shader key, offset, length) of every entry of a WGPK v1/v2 pack (header and entry table only)."""
    with pack.open("rb") as fh:
        head = fh.read(PACK_HEADER.size)
        if len(head) < PACK_HEADER.size or head[:4] != PACK_MAGIC:
            raise PrewarmListError(f"not a WGPK shader pack: {pack.name}")
        _, version, count, _ = PACK_HEADER.unpack(head)
        if version not in (1, 2):
            raise PrewarmListError(f"unsupported WGPK version {version}: {pack.name}")
        rec = PACK_ENTRY_V2 if version == 2 else PACK_ENTRY_V1
        table = fh.read(rec.size * count)
    if len(table) < rec.size * count:
        raise PrewarmListError(f"truncated WGPK entry table: {pack.name}")
    out = []
    for i in range(count):
        key, _stage, _res, a, b = rec.unpack_from(table, i * rec.size)
        out.append((key, a, b) if version == 1 else (key, b, a))
    return out


def _normalize_wgsl(code: bytes) -> bytes:
    return code.replace(SUBGROUP_DIAGNOSTIC, b"")


def match_pack(entries: list[Entry], pack: Path) -> tuple[list[Entry], dict[str, int]]:
    """Check the list's modules against the pack; stamp modules matched by WGSL with their pack key in key1.

    Returns (entries, stats): `matched` of `checked` pipelines (with module references) have a module whose pack
    key is in the pack or whose WGSL equals a pack shader's, and `match_pct` is their share (100 when nothing was
    checked).
    """
    toc = read_pack_toc(pack)
    pack_keys = {key for key, _offset, _length in toc}
    wanted: dict[int, set[bytes]] = {}
    for e in entries:
        if e.kind == KIND_MODULE:
            norm = _normalize_wgsl(e.detail)
            for length in (len(norm), len(norm) + len(SUBGROUP_DIAGNOSTIC)):
                wanted.setdefault(length, set()).add(norm)
    found: dict[bytes, int] = {}
    with pack.open("rb") as fh:
        for key, offset, length in toc:
            if length not in wanted:
                continue
            fh.seek(offset)
            norm = _normalize_wgsl(fh.read(length))
            if norm in wanted[length]:
                found.setdefault(norm, key)
    module_key = {
        e.key0: e.key1 if e.key1 in pack_keys else found.get(_normalize_wgsl(e.detail))
        for e in entries
        if e.kind == KIND_MODULE
    }
    out = [
        e._replace(key1=module_key[e.key0]) if e.kind == KIND_MODULE and module_key.get(e.key0) is not None else e
        for e in entries
    ]
    checked = matched = 0
    for e in entries:
        if e.kind not in PIPELINE_KINDS:
            continue
        mods = [k for kind, k in _refs(e.detail) if kind == KIND_MODULE]
        if mods:
            checked += 1
            matched += any(module_key.get(k) is not None for k in mods)
    pct = 100 if checked == 0 else int(100 * matched / checked)
    return out, {"checked": checked, "matched": matched, "match_pct": pct}


def _refuse_tracked_path(out: Path) -> None:
    try:
        rel = out.resolve().relative_to(REPO_ROOT)
    except ValueError:
        return
    ignored = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "check-ignore", "-q", "--no-index", str(rel)], check=False
    ).returncode == 0
    if not ignored:
        raise PrewarmListError("refusing to write a game-derived list to a tracked repository path")


def write_sidecar(
    srcs: list[Path], out: Path, merge_existing: bool = False, pack: Path | None = None, force: bool = False
) -> dict[str, int]:
    lists = [parse_warm_list(src.read_bytes()) for src in srcs]
    if merge_existing and out.is_file():
        lists.append(parse_warm_list(out.read_bytes()))
    entries, stats = union_warm_lists(lists)
    counts = count_kinds(entries)
    if counts["pipelines"] == 0:
        raise PrewarmListError("list has no pipelines")
    if pack is not None:
        try:
            entries, match = match_pack(entries, pack)
        except PrewarmListError as err:
            if not force:
                raise
            print(f"[prewarm] warning: {err}; list not checked against the pack (--force)", file=sys.stderr)
            match = {"checked": 0, "matched": 0, "match_pct": -1}
        stats.update(match)
        if 0 <= match["match_pct"] < MIN_PACK_MATCH * 100:
            msg = f"list does not match this pack ({match['match_pct']}% of entries)"
            if not force:
                raise PrewarmListError(f"{msg}; it was saved with another translator (--force writes it anyway)")
            print(f"[prewarm] warning: {msg}; written anyway (--force)", file=sys.stderr)
    _refuse_tracked_path(out)
    data = gzip.compress(encode_warm_list(entries), mtime=0)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, out)
    counts.update(stats)
    counts.update(bytes=len(data), inputs=len(lists))
    return counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("warm_list", type=Path, nargs="+", help="warm list(s) saved by previous browser runs (.pg6w)")
    dst = ap.add_mutually_exclusive_group(required=True)
    dst.add_argument("--pack", type=Path, help=f"shader pack; writes <pack>{SIDECAR_SUFFIX}")
    dst.add_argument("--out", type=Path, help="explicit output path")
    ap.add_argument(
        "--merge-existing", action="store_true", help=f"also fold in the current output (<pack>{SIDECAR_SUFFIX}) if present"
    )
    ap.add_argument(
        "--force", action="store_true", help="write the list even when it does not match --pack (or the pack is unreadable)"
    )
    ap.add_argument("--json", action="store_true", help="print the counts as JSON")
    args = ap.parse_args(argv)
    if args.pack is not None and not args.pack.is_file():
        print(f"[prewarm] shader pack not found: {args.pack.name}", file=sys.stderr)
        return 2
    out = args.out if args.out is not None else Path(str(args.pack) + SIDECAR_SUFFIX)
    try:
        counts = write_sidecar(args.warm_list, out, args.merge_existing, args.pack, args.force)
    except (OSError, PrewarmListError, gzip.BadGzipFile) as err:
        print(f"[prewarm] {err}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(counts, sort_keys=True))
    else:
        print(
            f"[prewarm] {counts['pipelines']} pipelines ({counts['render']} render, {counts['compute']} compute), "
            f"{counts['module']} modules, {counts['bytes']} bytes from {counts['inputs']} lists "
            f"({counts['duplicates']} duplicates, {counts['dropped']} over cap)"
            + (f", {counts['match_pct']}% match the pack" if counts.get("match_pct", -1) >= 0 else "")
            + f" -> {out.name}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
