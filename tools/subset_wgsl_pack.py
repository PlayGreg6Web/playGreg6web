#!/usr/bin/env python3
"""Cut a browser-loadable WGPK v1 pack (+ `.reflect.json` sidecar) out of a larger (v1 or v2) pack.

    python tools/subset_wgsl_pack.py std.wgsl.pack --out browser.wgsl.pack \
        [--max-wgsl-bytes 4194304] [--max-total-bytes 4294967295] \
        [--priority-pack splash.wgsl.pack ...] [--priority-hashes hashes.txt ...] \
        [--minify-wgsl] [--minify-mode {line,compact,aggressive}] [--keep-orphan-vs] [--json]

The output is always WGPK v1 (u32 offsets): the in-memory preloader (web/runtime/pgim_preloader.js)
parses v1 only. It holds a pack in memory only up to its stream threshold (64 MiB); a larger pack is
Range-streamed per shader (web/workers/wgsl_pack_loader.js keeps the table, not the payload), so pack
size costs disk, not browser memory. The defaults therefore keep every stage the browser can use:
--max-wgsl-bytes is the runtime's own per-shader compile cap (4 MiB, DEFAULT_MAX_WGSL_COMPILE_BYTES in
web/workers/wgpu_resource_ops.js rejects bigger modules before createShaderModule) and
--max-total-bytes is the v1 u32 offset limit. Lower both for a pack that must stay under 64 MiB.
Selection order under the total budget: stages named by --priority-pack / --priority-hashes first
(still subject to the per shader cap), then all other stages by ascending size. The sidecar keeps
only the selected stages.
Leftover vertex-stage versions of shaders whose current version is mesh-compute are dropped first
(see merge_wgsl_packs.py "Orphan vertex stages"; needs the source sidecar; --keep-orphan-vs keeps them).
Output is ascending hash order. Streamed, so the source may be many GiB. Pure stdlib.
Never commit the result: it is derived from the title's shaders.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any

HEADER = struct.Struct("<4sIII")
ENTRY_V1 = struct.Struct("<QB3sII")
ENTRY_V2 = struct.Struct("<QB3sIQ")
U32_MAX = 0xFFFFFFFF
CHUNK = 8 * 1024 * 1024
TOC_CHUNK_ENTRIES = 4096
DEFAULT_MAX_WGSL_BYTES = 4 * 1024 * 1024  # runtime per-shader compile cap (wgpu_resource_ops.js)
DEFAULT_MAX_TOTAL_BYTES = U32_MAX  # WGPK v1 offset limit; main() subtracts the header + table
WGSL_MINIFY_MODES: tuple[str, ...] = ("line", "compact", "aggressive")


def _import_sibling_tool(module_name: str) -> Any:
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError:
        tools_dir = str(Path(__file__).resolve().parent)
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        return importlib.import_module(module_name)


def _import_merge_tool() -> Any:
    return _import_sibling_tool("merge_wgsl_packs")


_wgpk_io = _import_sibling_tool("wgpk_io")


def read_toc(path: Path) -> list[tuple[int, int, int, int]]:
    """Return [(hash, stage, length, offset)] in file order after bounds checks."""
    with open(path, "rb") as f:
        total = f.seek(0, os.SEEK_END)
        f.seek(0)
        hdr = _wgpk_io.read_exact(f, HEADER.size)
        if len(hdr) < HEADER.size:
            raise ValueError(f"{path.name}: truncated WGPK header")
        magic, version, count, _flags = HEADER.unpack(hdr)
        if magic != b"WGPK" or version not in (1, 2):
            raise ValueError(f"{path.name}: not a WGPK v1/v2 pack")
        ent = ENTRY_V1 if version == 1 else ENTRY_V2
        data_start = HEADER.size + ent.size * count
        if total < data_start:
            raise ValueError(f"{path.name}: truncated entry table")
        out: list[tuple[int, int, int, int]] = []
        out_append = out.append
        try:
            for idx, h, s, off, ln in _wgpk_io.iter_toc_chunks(
                f, version, count, chunk_entries=TOC_CHUNK_ENTRIES
            ):
                if s not in (1, 2, 3):
                    raise ValueError(f"{path.name}: invalid stage code {s} at entry {idx}")
                if off < data_start or off + ln > total:
                    raise ValueError(f"{path.name}: entry {idx} payload exceeds pack bounds")
                out_append((h, s, ln, off))
        except EOFError as exc:
            raise ValueError(f"{path.name}: truncated entry table") from exc
    return out


def load_hashes(path: Path) -> set[int]:
    return {
        int(m, 16)
        for m in re.findall(r"0x[0-9a-fA-F]{1,16}|\b[0-9a-fA-F]{16}\b", path.read_text(encoding="utf-8"))
    }


def select(
    toc: list[tuple[int, int, int, int]],
    max_wgsl: int,
    max_total: int,
    priority: set[int],
) -> tuple[list[tuple[int, int, int, int]], int, int]:
    cand = [e for e in toc if 0 < e[2] <= max_wgsl]
    pri = sorted((e for e in cand if e[0] in priority), key=lambda e: (e[2], e[0]))
    rest = sorted((e for e in cand if e[0] not in priority), key=lambda e: (e[2], e[0]))
    chosen: list[tuple[int, int, int, int]] = []
    total = 0
    pri_kept = 0
    for is_pri, bucket in ((True, pri), (False, rest)):
        for e in bucket:
            if total + e[2] > max_total:
                continue
            chosen.append(e)
            total += e[2]
            if is_pri:
                pri_kept += 1
    chosen.sort(key=lambda e: e[0])
    return chosen, total, pri_kept


def write_pack(
    src: Path,
    chosen: list[tuple[int, int, int, int]],
    out: Path,
    *,
    minify_mode: str | None = None,
) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(chosen, key=lambda e: e[0])
    ent_size = ENTRY_V1.size
    pack_into = ENTRY_V1.pack_into
    table = HEADER.size + ent_size * len(ordered)
    tmp = out.with_name(f".{out.name}.tmp.{os.getpid()}")

    if minify_mode is not None:
        mp = _import_merge_tool()
        try:
            with open(src, "rb") as fin, open(tmp, "wb", buffering=1024 * 1024) as fo:
                fo.write(b"\0" * table)
                off = table
                toc_out = bytearray(ent_size * len(ordered))
                toc_pos = 0
                src_pos: int | None = 0
                for h, s, ln, src_off in ordered:
                    if src_pos != src_off:
                        fin.seek(src_off)
                    raw = _wgpk_io.read_exact(fin, ln)
                    if len(raw) != ln:
                        raise ValueError("source pack truncated")
                    src_pos = src_off + ln
                    min_bytes = mp.minify_wgsl(raw.decode("utf-8"), mode=minify_mode).encode("utf-8")
                    mlen = len(min_bytes)
                    if off + mlen > U32_MAX:
                        raise ValueError("selection exceeds 4 GiB; lower --max-total-bytes")
                    fo.write(min_bytes)
                    pack_into(toc_out, toc_pos, h, s, b"\0\0\0", off, mlen)
                    toc_pos += ent_size
                    off += mlen
                fo.seek(0)
                fo.write(HEADER.pack(b"WGPK", 1, len(ordered), 0))
                fo.write(toc_out)
            tmp.replace(out)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return off

    toc_out = bytearray(ent_size * len(ordered))
    off = table
    toc_pos = 0
    for h, s, ln, _o in ordered:
        pack_into(toc_out, toc_pos, h, s, b"\0\0\0", off, ln)
        toc_pos += ent_size
        off += ln
    if off > U32_MAX:
        raise ValueError("selection exceeds 4 GiB; lower --max-total-bytes")

    copy_runs = _wgpk_io.coalesce_copy_runs((0, o, ln, h) for h, _s, ln, o in ordered)
    copy_buf = bytearray(CHUNK) if copy_runs else bytearray()
    try:
        with open(src, "rb") as fin, open(tmp, "wb", buffering=1024 * 1024) as fo:
            fo.write(HEADER.pack(b"WGPK", 1, len(ordered), 0))
            fo.write(toc_out)
            src_pos = 0
            for _src_idx, run_off, run_len, _tag in copy_runs:
                try:
                    src_pos = _wgpk_io.copy_range(
                        fin, fo, run_off, run_len, copy_buf, src_pos=src_pos
                    )
                except EOFError as exc:
                    raise ValueError("source pack truncated") from exc
        tmp.replace(out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return off


def _filter_sidecar_stages(stages: dict[str, Any], keep_hashes: set[int]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in stages.items():
        if not isinstance(k, str):
            continue
        try:
            if len(k) == 18 and k[0] == "0" and (k[1] == "x" or k[1] == "X"):
                h = int(k, 16)
            else:
                h = int(k.strip(), 16)
        except ValueError:
            continue
        if h in keep_hashes:
            out[f"0x{h:016x}"] = v
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("pack", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-wgsl-bytes", type=int, default=DEFAULT_MAX_WGSL_BYTES)
    ap.add_argument("--max-total-bytes", type=int, default=DEFAULT_MAX_TOTAL_BYTES)
    ap.add_argument("--priority-pack", type=Path, action="append", default=[])
    ap.add_argument("--priority-hashes", type=Path, action="append", default=[])
    ap.add_argument("--minify-wgsl", action="store_true")
    ap.add_argument("--minify-mode", choices=WGSL_MINIFY_MODES, default=None)
    ap.add_argument("--keep-orphan-vs", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    minify_mode: str | None = a.minify_mode if a.minify_mode is not None else ("compact" if a.minify_wgsl else None)

    side_in = Path(str(a.pack) + ".reflect.json")
    try:
        sidecar: dict[str, Any] | None = _wgpk_io.load_json_bytes(side_in) if side_in.is_file() else None
        toc = read_toc(a.pack)
        source_stages = len(toc)
        orphan_count = orphan_bytes = 0
        if sidecar is not None and not a.keep_orphan_vs:
            mp = _import_merge_tool()
            stage_by_hash = {e[0]: e[1] for e in toc}
            entries = mp._sidecar_stages_by_hash(sidecar, "sidecar")
            orphans = set(mp.find_orphan_vertex_stages(stage_by_hash, mp.mesh_compute_hashes(stage_by_hash, entries)))
            orphan_count = len(orphans)
            orphan_bytes = sum(e[2] for e in toc if e[0] in orphans)
            toc = [e for e in toc if e[0] not in orphans]
            del stage_by_hash, entries, orphans
        priority: set[int] = set()
        for p in a.priority_pack:
            priority.update(e[0] for e in read_toc(p))
        for p in a.priority_hashes:
            priority |= load_hashes(p)
        # v1 offsets are u32 and include the header + table, so never budget past what fits.
        budget = min(a.max_total_bytes, U32_MAX - HEADER.size - ENTRY_V1.size * len(toc))
        chosen, total, npri = select(toc, a.max_wgsl_bytes, budget, priority)
        size = write_pack(a.pack, chosen, a.out, minify_mode=minify_mode)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    keep_hashes = {e[0] for e in chosen}
    kept_reflect = None
    if sidecar is not None:
        d = sidecar
        d["stages"] = _filter_sidecar_stages(d.get("stages", {}), keep_hashes)
        kept_reflect = len(d["stages"])
        side_out = Path(str(a.out) + ".reflect.json")
        side_tmp = side_out.with_name(f".{side_out.name}.tmp.{os.getpid()}")
        try:
            _wgpk_io.write_sidecar_json(side_tmp, d, indent=1)
            side_tmp.replace(side_out)
        except BaseException:
            side_tmp.unlink(missing_ok=True)
            raise

    payload_bytes = size - (HEADER.size + ENTRY_V1.size * len(chosen))
    rep: dict[str, Any] = {
        "source_stages": source_stages,
        "stages": len(chosen),
        "priority_stages_kept": npri,
        "payload_bytes": payload_bytes,
        "pack_bytes": size,
        "max_wgsl_bytes": a.max_wgsl_bytes,
        "reflect_stages": kept_reflect,
        "orphan_vs_dropped": orphan_count,
        "orphan_vs_bytes_dropped": orphan_bytes,
        "dropped_over_cap": sum(1 for e in toc if e[2] > a.max_wgsl_bytes),
        "dropped_over_budget": sum(1 for e in toc if 0 < e[2] <= a.max_wgsl_bytes) - len(chosen),
    }
    if minify_mode is not None:
        rep["minify_mode"] = minify_mode
        rep["raw_payload_bytes"] = total
    print(json.dumps(rep) if a.json else "\n".join(f"{k}: {v}" for k, v in rep.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
