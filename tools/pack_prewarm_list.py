#!/usr/bin/env python3
"""Ship a browser pipeline warm list next to a shader pack as `<pack>.prewarm.pg6w` (#2419).

    python tools/pack_prewarm_list.py <saved warm list .pg6w> --pack <dir>/merged.wgsl.pack [--json]
    python tools/pack_prewarm_list.py <saved warm list .pg6w> --out <file>

The input is a list the browser saved in a previous run (web/workers/pipeline_warm_list.js: PG6W
version 0x102, optionally gzipped; `?pipelineWarmExport=1` with `--dump-pipelines` writes it to the run
directory). The list is validated and written gzipped. It has no timestamps: the browser already saves
pipelines in first-use order (this run's pipelines, then older unreached ones), so that order is kept.
On a launch whose profile has no list, or a smaller one, the GPU worker fetches the sidecar and compiles
its pipelines while the title idles in its intro and menus (`?pipelineWarmPack=0` turns that off).

The list holds WGSL and descriptors derived from the user's game: the output must stay next to the local
shader pack (gitignored work/ or a path outside the repository). Writing to a tracked path is refused.
Prints counts only.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

MAGIC = b"PG6W"
VERSION = 0x102
HEADER = struct.Struct("<4sIII")
ENTRY = struct.Struct("<BBxxIQQ")
KIND_NAMES = ("render", "compute", "module", "bind_group_layout", "pipeline_layout")
MAX_DETAIL_BYTES = 8 * 1024 * 1024
MAX_ENTRIES = 1 << 16
SIDECAR_SUFFIX = ".prewarm.pg6w"
REPO_ROOT = Path(__file__).resolve().parent.parent


class PrewarmListError(ValueError):
    pass


def summarize_warm_list(data: bytes) -> dict[str, int]:
    """Validate a (possibly gzipped) PG6W browser list as decodeWarmList does; return per-kind counts."""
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
    counts = {name: 0 for name in KIND_NAMES}
    off = HEADER.size
    for _ in range(count):
        if off + ENTRY.size > len(data):
            raise PrewarmListError("truncated entry")
        kind, _age, length, _k0, _k1 = ENTRY.unpack_from(data, off)
        off += ENTRY.size
        if kind >= len(KIND_NAMES) or length > MAX_DETAIL_BYTES or off + length > len(data):
            raise PrewarmListError("bad entry")
        off += length
        counts[KIND_NAMES[kind]] += 1
    counts["pipelines"] = counts["render"] + counts["compute"]
    return counts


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


def write_sidecar(src: Path, out: Path) -> dict[str, int]:
    data = src.read_bytes()
    counts = summarize_warm_list(data)
    if counts["pipelines"] == 0:
        raise PrewarmListError("list has no pipelines")
    _refuse_tracked_path(out)
    if data[:2] != b"\x1f\x8b":
        data = gzip.compress(data, mtime=0)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, out)
    counts["bytes"] = len(data)
    return counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("warm_list", type=Path, help="warm list saved by a previous browser run (.pg6w)")
    dst = ap.add_mutually_exclusive_group(required=True)
    dst.add_argument("--pack", type=Path, help=f"shader pack; writes <pack>{SIDECAR_SUFFIX}")
    dst.add_argument("--out", type=Path, help="explicit output path")
    ap.add_argument("--json", action="store_true", help="print the counts as JSON")
    args = ap.parse_args(argv)
    if args.pack is not None and not args.pack.is_file():
        print(f"[prewarm] shader pack not found: {args.pack.name}", file=sys.stderr)
        return 2
    out = args.out if args.out is not None else Path(str(args.pack) + SIDECAR_SUFFIX)
    try:
        counts = write_sidecar(args.warm_list, out)
    except (OSError, PrewarmListError, gzip.BadGzipFile) as err:
        print(f"[prewarm] {err}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(counts, sort_keys=True))
    else:
        print(
            f"[prewarm] {counts['pipelines']} pipelines ({counts['render']} render, {counts['compute']} compute), "
            f"{counts['module']} modules, {counts['bytes']} bytes -> {out.name}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
