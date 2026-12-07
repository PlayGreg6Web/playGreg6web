#!/usr/bin/env python3
"""Aggregate pipeline-variant fan-out of a saved pipeline warm list (.pg6w, #2419).

Reads a warm list written by the native runtime (runtime/gpu/pipeline_prewarm.h, list version 2 with full
pipeline descriptions from runtime/gpu/prewarm_pipeline_desc.h; module pair = shader pack keys) or by the
browser (web/workers/pipeline_warm_list.js, version 0x102, gzipped or not: the WebGPU descriptors Chrome
compiles; module pair = WGSL module content + entry point) and prints, in aggregate only:
  * pipelines per vertex+fragment module pair and per compute module;
  * which key fields differ between sibling pipelines of one module pair;
  * how many distinct pipelines would remain if a field group were removed from the key (one at a time
    and cumulatively in rank order), i.e. the payoff of making that state dynamic or canonical.

No hashes, keys, names or shader text are printed: the output is safe to paste into an issue.

Usage: python tools/pipeline_variant_fanout.py <warm-list.pg6w> [--json]
"""

from __future__ import annotations

import argparse
import gzip
import json
import struct
import sys
from collections import Counter, defaultdict
from typing import Callable

MAGIC = b"PG6W"
GZIP_MAGIC = bytes((0x1F, 0x8B))
KIND_GRAPHICS = 0
KIND_COMPUTE = 1
GRAPHICS_KEY_BYTES = 376
COMPUTE_KEY_BYTES = 16
MAX_COLOR_TARGETS = 8
MAX_VERTEX_BUFFERS = 8
MAX_VERTEX_ATTRIBUTES = 16
# Browser lists: canonical descriptor JSON, modules and layouts referenced by content ({"$m": ...}).
BROWSER_LIST_VERSION = 0x102
BROWSER_KIND_RENDER = 0
BROWSER_KIND_COMPUTE = 1
BROWSER_KIND_MODULE = 2

# WgpuTextureFormat (runtime/gpu/pso_cache.h) in enum order, spelled as in WebGPU.
TEXTURE_FORMAT_NAMES = (
    "undefined r8unorm r8snorm r8uint r8sint r16unorm r16snorm r16uint r16sint r16float rg8unorm rg8snorm "
    "rg8uint rg8sint r32uint r32sint r32float rg16unorm rg16snorm rg16uint rg16sint rg16float rgba8unorm "
    "rgba8unorm-srgb rgba8snorm rgba8uint rgba8sint bgra8unorm bgra8unorm-srgb rgb9e5ufloat rgb10a2uint "
    "rgb10a2unorm rg11b10ufloat rg32uint rg32sint rg32float rgba16unorm rgba16snorm rgba16uint rgba16sint "
    "rgba16float rgba32uint rgba32sint rgba32float stencil8 depth16unorm depth24plus depth24plus-stencil8 "
    "depth32float depth32float-stencil8"
).split()


def format_name(code: int) -> str:
    return TEXTURE_FORMAT_NAMES[code] if code < len(TEXTURE_FORMAT_NAMES) else f"format{code}"


def parse_graphics_key(b: bytes) -> dict:
    """Split a pso::GraphicsPipelineKey (376 bytes, padding-free) into its fields."""
    color_count = struct.unpack_from("<I", b, 20)[0]
    off = 24
    colors = [b[off + i * 12:off + i * 12 + 12] for i in range(MAX_COLOR_TARGETS)]
    off += 12 * MAX_COLOR_TARGETS
    ds = b[off:off + 32]
    off += 32
    prim = b[off:off + 8]
    off += 8
    ms = b[off:off + 12]
    off += 12
    vb_count, va_count = struct.unpack_from("<II", b, off)
    off += 8
    vbs = [b[off + i * 8:off + i * 8 + 8] for i in range(MAX_VERTEX_BUFFERS)]
    off += 8 * MAX_VERTEX_BUFFERS
    vas = [b[off + i * 8:off + i * 8 + 8] for i in range(MAX_VERTEX_ATTRIBUTES)]
    return {
        "colors": colors[:color_count],
        "ds": ds,
        "prim": prim,
        "ms": ms,
        "vbs": vbs[:vb_count],
        "vas": vas[:va_count],
    }


# Field groups of a graphics pipeline. Each projection is hashable; dropping a group from the identity shows
# how many pipelines collapse if that state stopped being part of the pipeline.
GROUP_NAMES = [
    "color target formats",
    "blend state",
    "color write mask",
    "depth/stencil format",
    "depth test/write",
    "stencil state",
    "depth bias",
    "topology / strip index",
    "cull / front face / unclipped",
    "multisample",
    "vertex strides / step",
    "vertex attribute formats",
    "vertex attribute set / offsets",
    "pipeline layout",
]
COLOR_GROUP = 0
LAYOUT_GROUP = GROUP_NAMES.index("pipeline layout")
VERTEX_GROUPS = {GROUP_NAMES.index(n) for n in
                 ("vertex strides / step", "vertex attribute formats", "vertex attribute set / offsets")}


def native_projection(k: dict, layout_id: int) -> list:
    """GROUP_NAMES projections of a parsed GraphicsPipelineKey (byte slices follow pso_cache.h)."""
    return [
        tuple(format_name(c[0]) for c in k["colors"]),
        tuple(c[1:2] + c[4:12] for c in k["colors"]),  # blend_enabled, color + alpha components
        tuple(c[2] for c in k["colors"]),
        format_name(k["ds"][0]),
        k["ds"][1:3],    # depth_write_enabled, depth_compare
        k["ds"][4:20],   # stencil faces, read / write masks
        k["ds"][20:32],  # depth bias, slope scale, clamp
        k["prim"][0:2],  # topology, strip_index_format
        k["prim"][2:5],  # front_face, cull_mode, unclipped_depth
        k["ms"],
        tuple(vb[0:5] for vb in k["vbs"]),  # array_stride, step_mode
        tuple(va[4] for va in k["vas"]),
        (len(k["vbs"]),) + tuple(va[0:4] + va[5:7] for va in k["vas"]),  # offset, location, buffer
        layout_id,
    ]


def _ref(v) -> str:
    return json.dumps(v, sort_keys=True)


def browser_projection(d: dict) -> list:
    """GROUP_NAMES projections of a canonical GPURenderPipelineDescriptor (browser list)."""
    targets = [t or {} for t in (d.get("fragment") or {}).get("targets") or []]
    ds = d.get("depthStencil") or {}
    prim = d.get("primitive") or {}
    buffers = [b or {} for b in (d.get("vertex") or {}).get("buffers") or []]
    attrs = [[a or {} for a in b.get("attributes") or []] for b in buffers]
    return [
        tuple(t.get("format") for t in targets),
        tuple(_ref(t.get("blend")) for t in targets),
        tuple(t.get("writeMask", 15) for t in targets),
        ds.get("format"),
        (ds.get("depthWriteEnabled"), ds.get("depthCompare")),
        _ref([ds.get(k) for k in ("stencilFront", "stencilBack", "stencilReadMask", "stencilWriteMask")]),
        (ds.get("depthBias", 0), ds.get("depthBiasSlopeScale", 0), ds.get("depthBiasClamp", 0)),
        (prim.get("topology", "triangle-list"), prim.get("stripIndexFormat")),
        (prim.get("frontFace", "ccw"), prim.get("cullMode", "none"), prim.get("unclippedDepth", False)),
        _ref(d.get("multisample")),
        tuple((b.get("arrayStride"), b.get("stepMode", "vertex")) for b in buffers),
        tuple(a.get("format") for aa in attrs for a in aa),
        tuple((i, a.get("offset"), a.get("shaderLocation")) for i, aa in enumerate(attrs) for a in aa),
        _ref(d.get("layout")),
    ]


def read_warm_list(data: bytes) -> tuple[int, list[tuple[int, int, int, bytes]]]:
    """(list version, [(kind, key0, key1, detail)]); raises ValueError on a malformed list."""
    if data[:2] == GZIP_MAGIC:  # lists saved by the browser build are gzipped
        data = gzip.decompress(data)
    if len(data) < 16 or data[:4] != MAGIC:
        raise ValueError("not a PG6W warm list")
    version, count = struct.unpack_from("<II", data, 4)
    if version not in (1, 2, BROWSER_LIST_VERSION):
        raise ValueError(f"unsupported warm list version {version}")
    entries = []
    off = 16
    for _ in range(count):
        if off + 24 > len(data):
            raise ValueError("truncated warm list")
        kind = data[off]
        detail_len = struct.unpack_from("<I", data, off + 4)[0] if version != 1 else 0
        key0, key1 = struct.unpack_from("<QQ", data, off + 8)
        off += 24
        detail = data[off:off + detail_len]
        if len(detail) != detail_len:
            raise ValueError("truncated warm list detail")
        off += detail_len
        entries.append((kind, key0, key1, detail))
    return version, entries


def decode_detail(detail: bytes):
    """(kind, key bytes, layout content id or 0, desc version) of a native pipeline description, or None."""
    if len(detail) < 28:
        return None
    version, kind = struct.unpack_from("<II", detail, 0)
    if version not in (1, 2, 3):
        return None
    key_len = struct.unpack_from("<I", detail, 24)[0]
    key = detail[28:28 + key_len]
    off = 28 + key_len
    if len(key) != key_len or off + 4 > len(detail):
        return None
    has_layout = struct.unpack_from("<I", detail, off)[0]
    layout_id = struct.unpack_from("<Q", detail, off + 4)[0] if has_layout and off + 12 <= len(detail) else 0
    return kind, key, layout_id, version


def collect_native(entries, counts: Counter):
    """Graphics [(module pair, projections)] and compute [(module, layout)] of a native list."""
    graphics = []
    compute = []
    for _kind, key0, key1, detail in entries:
        if not detail:
            counts["module_only"] += 1
            continue
        dec = decode_detail(detail)
        if dec is None:
            counts["undecodable"] += 1
            continue
        dkind, key, layout_id, dver = dec
        if dkind == KIND_COMPUTE and len(key) == COMPUTE_KEY_BYTES:
            compute.append((key0, layout_id))
        elif dkind == KIND_GRAPHICS and len(key) == GRAPHICS_KEY_BYTES:
            if dver >= 2:
                counts["runtime_group_layout"] += 1
            graphics.append(((key0, key1), native_projection(parse_graphics_key(key), layout_id)))
        else:
            counts["undecodable"] += 1
    return graphics, compute


def collect_browser(entries, counts: Counter):
    """The same for a browser list: module pair = (vertex module + entry point, fragment module + entry)."""
    graphics = []
    compute = []
    for kind, _key0, _key1, detail in entries:
        if kind == BROWSER_KIND_MODULE:
            counts["shader_modules"] += 1
        if kind not in (BROWSER_KIND_RENDER, BROWSER_KIND_COMPUTE):
            continue
        try:
            d = json.loads(detail)
        except ValueError:
            counts["undecodable"] += 1
            continue
        if d.get("layout") == "auto":
            counts["layout_auto"] += 1
        stages = [d.get("compute") or {}] if kind == BROWSER_KIND_COMPUTE else \
            [d.get("vertex") or {}, d.get("fragment") or {}]
        if any(s.get("constants") for s in stages):
            counts["override_constants"] += 1
        pair = tuple(_ref([s.get("module"), s.get("entryPoint")]) for s in stages)
        if kind == BROWSER_KIND_COMPUTE:
            compute.append((pair, _ref(d.get("layout"))))
        else:
            graphics.append((pair, browser_projection(d)))
    return graphics, compute


def bucket(n: int) -> str:
    for lo, hi in ((1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64)):
        if lo <= n <= hi:
            return str(lo) if lo == hi else f"{lo}-{hi}"
    return "65+"


def analyse(version: int, entries) -> dict:
    counts = Counter()
    collect = collect_browser if version == BROWSER_LIST_VERSION else collect_native
    graphics, compute = collect(entries, counts)

    # Identity = module pair + every field group. Native stage module ids and the root signature id are left
    # out: the pack keys and the layout content id name the same things run-independently.
    uniq = list({(pair, tuple(proj)): (pair, proj) for pair, proj in graphics}.values())
    total = len(uniq)
    counts["graphics_entries"] = len(graphics)
    counts["graphics_distinct"] = total

    def distinct(drop: set[int], fold_srgb: bool = False) -> int:
        seen = set()
        for pair, proj in uniq:
            p = list(proj)
            if fold_srgb:
                p[COLOR_GROUP] = tuple(f.replace("-srgb", "") if f else f for f in p[COLOR_GROUP])
            seen.add((pair, tuple(None if i in drop else v for i, v in enumerate(p))))
        return len(seen)

    per_pair = defaultdict(list)
    for pair, proj in uniq:
        per_pair[pair].append(proj)
    fan = Counter(bucket(len(v)) for v in per_pair.values())

    # Which groups differ between siblings: for each pair with >1 pipeline, groups with >1 distinct value.
    differ_pairs = Counter()
    differ_pipes = Counter()
    for projs in per_pair.values():
        if len(projs) < 2:
            continue
        for i, name in enumerate(GROUP_NAMES):
            if len({p[i] for p in projs}) > 1:
                differ_pairs[name] += 1
                differ_pipes[name] += len(projs)

    single = {name: total - distinct({i}) for i, name in enumerate(GROUP_NAMES)}
    ranked = sorted((n for n in GROUP_NAMES if single[n]), key=lambda n: -single[n])
    cumulative = []
    drop: set[int] = set()
    for name in ranked:
        drop.add(GROUP_NAMES.index(name))
        cumulative.append((name, distinct(drop)))

    levers = {
        "fold sRGB color formats (sRGB in shader)": distinct(set(), fold_srgb=True),
        "vertex pulling (all vertex layout out of the key)": distinct(VERTEX_GROUPS),
        "one shared layout per module pair": distinct({LAYOUT_GROUP}),
        "every fixed-function state dynamic (floor)": distinct(set(range(len(GROUP_NAMES)))),
    }
    compute_modules = {mod for mod, _layout in compute}
    return {
        "list": "browser" if version == BROWSER_LIST_VERSION else "native",
        "counts": dict(counts),
        "module_pairs": len(per_pair),
        "vertex_modules": len({pair[0] for pair in per_pair}),
        "fragment_modules": len({pair[1] for pair in per_pair}),
        "fanout_histogram": {b: fan[b] for b in ("1", "2", "3-4", "5-8", "9-16", "17-32", "33-64", "65+") if fan[b]},
        "max_per_pair": max((len(v) for v in per_pair.values()), default=0),
        "differ_pairs": dict(differ_pairs),
        "differ_pipelines": dict(differ_pipes),
        "removed_alone": {n: single[n] for n in ranked},
        "cumulative_remaining": cumulative,
        "levers_remaining": levers,
        "color_format_use": dict(Counter(f for _, proj in uniq for f in proj[COLOR_GROUP]
                                         if f and f != "undefined").most_common()),
        "compute_distinct": len(set(compute)),
        "compute_modules": len(compute_modules),
    }


def print_report(r: dict) -> None:
    c = r["counts"]
    total = c.get("graphics_distinct", 0)
    print(f"{r['list']} list")
    print(f"graphics pipelines: {c.get('graphics_entries', 0)} entries, {total} distinct, "
          f"{r['module_pairs']} vertex+fragment module pairs (x{total / max(r['module_pairs'], 1):.2f}, "
          f"max {r['max_per_pair']} per pair; {r['vertex_modules']} vertex / {r['fragment_modules']} "
          f"fragment modules)")
    print(f"compute pipelines: {r['compute_distinct']} distinct over {r['compute_modules']} modules")
    other = {k: v for k, v in c.items() if k not in ("graphics_entries", "graphics_distinct")}
    if other:
        print("other: " + ", ".join(f"{k} {v}" for k, v in sorted(other.items())))
    print("pipelines per module pair: " + ", ".join(f"{b}: {n}" for b, n in r["fanout_histogram"].items()))
    print("\nfield group                       | pairs differing | pipelines in them | removed alone")
    for name in sorted(r["differ_pairs"], key=lambda n: (-r["removed_alone"].get(n, 0), -r["differ_pairs"][n])):
        print(f"{name:33} | {r['differ_pairs'][name]:15} | {r['differ_pipelines'][name]:17} | "
              f"{r['removed_alone'].get(name, 0):13}")
    print("\ncumulative (remove in rank order): distinct graphics pipelines left")
    for name, left in r["cumulative_remaining"]:
        print(f"  - {name:31} -> {left}")
    print("\nlevers: distinct graphics pipelines left")
    for name, left in r["levers_remaining"].items():
        print(f"  {name:51} -> {left} ({total - left} fewer)")
    print("\ncolor target format use: " + ", ".join(f"{k} {v}" for k, v in r["color_format_use"].items()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("warm_list")
    ap.add_argument("--json", action="store_true", help="print the aggregate as JSON")
    args = ap.parse_args(argv)
    with open(args.warm_list, "rb") as f:
        data = f.read()
    try:
        report = analyse(*read_warm_list(data))
    except (ValueError, OSError, EOFError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
