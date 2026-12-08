#!/usr/bin/env python3
"""Extract the browser's saved pipeline warm list from a Chrome profile (#2419).

    python tools/collect_warm_list.py --profile <chrome user-data-dir> --out <file.pg6w> [--select union|newest|largest] [--json]

The GPU worker persists its warm list as `playgta6-pipeline-warm/<key>.pg6w` in OPFS (web/workers/pipeline_warm_list.js,
createOpfsStore). Chrome keeps an origin's OPFS under `<profile>/<Default|Profile N>/File System/<id>/t/<dd>/<8 digits>`
with obfuscated file names (the name mapping is a LevelDB under `.../t/Paths`). The tool does not decode that database: it
reads every file under the profile's `File System` / `FileSystem` directories and keeps those that validate as a browser
warm list (PG6W 0x102, optionally gzipped; tools/pack_prewarm_list.py parse_warm_list). Half-written files, other OPFS
content (PGIM caches, JSON) and lists of another version are skipped. The profile is only ever opened for reading.

Several lists (one per OPFS directory or store key) are united like pack_prewarm_list.py does (`--select union`, the
default); `newest` / `largest` keep one list instead. A single list is copied byte for byte. Chrome flushes OPFS writes
as the page saves them, so extract after the run (a profile of a running Chrome works, a list saved a moment ago may
be missing).

The list holds WGSL derived from the user's game: --out must be outside the repository or gitignored (refused otherwise).
Feed the result to tools/pack_prewarm_list.py (or tools/build_shader_pack.ps1 -PrewarmList). Prints counts only.
Exit: 0 written, 1 no valid list found / write refused, 2 profile directory missing.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import zlib
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pack_prewarm_list as ppl  # noqa: E402

STORAGE_DIR_NAMES = ("File System", "FileSystem")
# Where `File System` lives below the profile: <root>/<Default>/File System, <root>/<Default>/WebStorage/<id>/FileSystem.
MAX_STORAGE_SEARCH_DEPTH = 4
MAX_LIST_BYTES = 512 * 1024 * 1024
SELECTS = ("union", "newest", "largest")


class Candidate(NamedTuple):
    path: Path
    size: int
    mtime: float
    data: bytes
    counts: dict[str, int]


def storage_roots(profile: Path) -> list[Path]:
    """`File System` directories at most MAX_STORAGE_SEARCH_DEPTH levels below the profile (or the profile itself)."""
    if profile.name in STORAGE_DIR_NAMES:
        return [profile]
    roots: list[Path] = []
    base_depth = len(profile.parts)
    for root, dirs, _files in os.walk(profile):
        here = Path(root)
        if len(here.parts) - base_depth >= MAX_STORAGE_SEARCH_DEPTH:
            dirs[:] = []
            continue
        for d in list(dirs):
            if d in STORAGE_DIR_NAMES:
                roots.append(here / d)
                dirs.remove(d)
    return sorted(roots)


def _looks_like_warm_list(head: bytes) -> bool:
    if head[:4] == ppl.MAGIC:
        return True
    if head[:2] == b"\x1f\x8b":
        try:
            return zlib.decompressobj(31).decompress(head, 8)[:4] == ppl.MAGIC
        except zlib.error:
            return False
    return False


def read_candidate(path: Path) -> Candidate | None:
    """The warm list in `path`, or None when it is not (a complete, valid) one."""
    try:
        st = path.stat()
        if st.st_size < ppl.HEADER.size or st.st_size > MAX_LIST_BYTES:
            return None
        with path.open("rb") as fh:
            head = fh.read(256)  # gzip-compressed lists need more than 64 bytes to recognise
            if not _looks_like_warm_list(head):
                return None
            data = head + fh.read()
        counts = ppl.summarize_warm_list(data)
    except (OSError, ppl.PrewarmListError, EOFError, zlib.error, gzip.BadGzipFile):
        return None
    if counts["pipelines"] == 0:
        return None
    return Candidate(path, st.st_size, st.st_mtime, data, counts)


def find_warm_lists(profile: Path) -> list[Candidate]:
    """Every valid warm list stored in the profile's OPFS directories, newest first."""
    found: list[Candidate] = []
    for root in storage_roots(profile):
        for dirpath, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d != "Paths"]  # the LevelDB name database
            for name in files:
                if name.endswith((".crswap", ".tmp")):
                    continue
                cand = read_candidate(Path(dirpath) / name)
                if cand is not None:
                    found.append(cand)
    found.sort(key=lambda c: (-c.mtime, str(c.path)))
    return found


def choose(cands: list[Candidate], select: str) -> tuple[bytes, dict[str, int]]:
    """(bytes to write, counts) for the selected lists; `cands` is non-empty and ordered newest first."""
    if select == "newest":
        cands = cands[:1]
    elif select == "largest":
        cands = [max(cands, key=lambda c: (c.counts["pipelines"], c.mtime))]
    if len(cands) == 1:
        return cands[0].data, dict(cands[0].counts, inputs=1, duplicates=0, dropped=0)
    entries, stats = ppl.union_warm_lists([ppl.parse_warm_list(c.data) for c in cands])
    counts = ppl.count_kinds(entries)
    counts.update(stats, inputs=len(cands))
    return gzip.compress(ppl.encode_warm_list(entries), mtime=0), counts


def collect(profile: Path, out: Path, select: str = "union") -> dict[str, int]:
    """Write the profile's warm list to `out`; returns counts plus `bytes`. Raises PrewarmListError when there is none."""
    cands = find_warm_lists(profile)
    if not cands:
        raise ppl.PrewarmListError("no pipeline warm list in the profile's OPFS (did the run save one? see ?pipelineWarmExport=1)")
    data, counts = choose(cands, select)
    ppl._refuse_tracked_path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, out)
    counts["bytes"] = len(data)
    return counts


def save_for_run(profile: Path, out: Path, warnings: list[str]) -> bool:
    """tools/run_browser_boot.py --save-warm-list: extract after Chrome exited; a failure is a run warning, not an error."""
    try:
        counts = collect(profile, out)
    except (OSError, ppl.PrewarmListError) as err:
        warnings.append(f"--save-warm-list: {err}")
        print(f"[warn] {warnings[-1]}", file=sys.stderr)
        return False
    print(f"[warm-list] saved {counts['pipelines']} pipelines, {counts['module']} modules ({counts['bytes']} bytes) -> {out.name}")
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", type=Path, required=True, help="Chrome user-data-dir (or its Default profile)")
    ap.add_argument("--out", type=Path, required=True, help="where to write the list (.pg6w)")
    ap.add_argument("--select", choices=SELECTS, default="union", help="which lists to keep when the profile has several")
    ap.add_argument("--json", action="store_true", help="print the counts as JSON")
    args = ap.parse_args(argv)
    if not args.profile.is_dir():
        print(f"[warm-list] profile directory not found: {args.profile.name}", file=sys.stderr)
        return 2
    try:
        counts = collect(args.profile, args.out, args.select)
    except (OSError, ppl.PrewarmListError) as err:
        print(f"[warm-list] {err}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(counts, sort_keys=True))
    else:
        print(
            f"[warm-list] {counts['pipelines']} pipelines ({counts['render']} render, {counts['compute']} compute), "
            f"{counts['module']} modules, {counts['bytes']} bytes from {counts['inputs']} lists -> {args.out.name}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
