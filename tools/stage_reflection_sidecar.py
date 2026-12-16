#!/usr/bin/env python3
"""Write the stage-reflection sidecar (`<pack>.reflect.json`, G62 / #651) from the translator's
JSON output.

Input: one or more JSON files, each either a `playgta6-shaders translate-rdna2 --json` result (one
stage) or a `playgta6-shaders pack-rdna2 --json` summary (its `entries` list). A stage enters the
sidecar only when its reflection carries the join keys the runtime needs:
  - every binding has a `source` ({user_sgpr, table_byte_offset} | {user_sgpr, root_constants} |
    {user_sgpr, root_descriptor, table_byte_offset? (v2+, 32-byte aligned)} | {static_sampler} |
    {sampler_heap | resource_heap: {base_user_sgpr, stride, index: {user_sgpr, shift}}} (S34: a
    directly indexed heap, index from a root constant) |
    {inline_sampler: {sdwords: [d0, d1, d2, d3]}} (#482: the four GFX10 S# dwords of a sampler the
    stage builds from constants; the runtime decodes them) |
    {cbv_indexed_resource_heap | cbv_indexed_sampler_heap: {cbv: {user_sgpr, root_descriptor: true} |
    {user_sgpr, table_byte_offset} | {user_sgpr, root_constants: true}, byte_offset, shift,
    bit_offset?, mask?, stride?, index_offset?: {user_sgpr, stride (1 | positive multiple of 4)} |
    cbv_index_offset?: {cbv: <as above>, byte_offset, bit_offset?, mask?, stride (1 | positive
    multiple of 4), index_offset?: {user_sgpr, stride}}}}
    (G62 / #482 / #663: SM 6.6 bindless, the heap index is the dword at eff_byte_offset of a
    constant buffer, read by the runtime at draw time; `index_offset` and `cbv_index_offset` are
    mutually exclusive, max depth 1) |
    {lane_indexed_resource_heap | lane_indexed_sampler_heap: {max_count (1..256), shift, stride?,
    window_base?: {cbv: <as above>, byte_offset, bit_offset?, mask?, index_offset? |
    cbv_index_offset?}}} (G62 / #482: per-lane
    (VGPR / waterfall) bindless, a window of max_count heap descriptors read as a binding_array;
    kept and counted, the runtime refuses the join with a counted reason until it binds arrays) |
    {rt_arena: true} (group 3, bindings 16..21; runtime-owned RT arena prelude binding) |
    {ro_pack: true} (group 3, binding 5, kind read_only_storage; runtime-owned read-only buffer
    compaction arena backed by stage-level `ro_pack` table, #2419 / #663) |
    {st_spill: true} (group 3, binding 6, kind storage; runtime-owned storage-texture spill arena
    backed by stage-level `st_spill` table, #2419 / #663) |
    {unresolved: true | "<reason>"} (G62 / #482, sidecar version 3; added with --unresolved-sources:
    the translator reflected the binding but could not trace its descriptor; the runtime binds the
    worker's default for it and joins the rest of the stage; writable kinds stay skipped));
  - optional stage-level `rt_arena: true` (RT arena prelude flag), vertex-only
    `rect_list_expanded: true` (6-vertex procedural RECTLIST expansion, #663), `ro_pack`
    ({group: 3, binding: 5, entries: [{slot, kind, min_binding_size_bytes?, source}]}), `st_spill`
    ({group: 3, binding: 6, entries: [{slot, view_dimension, storage_format, source}]}),
    compute-only `mesh_output` ({max_vertices: 1..256, max_primitives: 1..256,
    vertex_words: 4 + 4*n, 0 <= n <= 15}), vertex-only `vs_outputs` ([{semantic_reg, location}]),
    and fragment-only `ps_inputs` ([{semantic_reg, location, mask?}]) for FSSM OSG1<->ISG1
    @location remapping (#2085);
  - a vertex stage that fetches attributes lists `vertex_inputs` ({location, vb_slot, byte_offset,
    components, component_type, fetch_format?}).
Stages without them are skipped and counted, so the runtime keeps its conventions for them.

`--verify-pack` stream-validates WGPK v1 (20-byte TOC, 32-bit offsets) and WGPK v2 (>4 GiB,
24-byte TOC, 64-bit offsets) headers/TOCs in bounded chunks without loading WGSL payloads into RAM.

    python tools/stage_reflection_sidecar.py <json>... --out <pack>.reflect.json [--unresolved-sources] [--unresolved-reasons <reasons.json>] [--merge-existing <reflect.json>] [--diff-baseline <reflect.json>] [--fail-on-regressions] [--report-missing-sources <report.json>] [--verify-pack <wgsl.pack>] [--json]

The sidecar is derived from the title's shaders: write it under work/, never into the repository.
"""

from __future__ import annotations

import argparse, heapq, json, math, re, struct, sys
from pathlib import Path
from typing import Any, BinaryIO, Iterable
try:
    from stage_reflection_sbuf_strides import normalize_sbuf_strides
except ImportError:
    from tools.stage_reflection_sbuf_strides import normalize_sbuf_strides

SCHEMA = "playgta6-stage-reflection"
VERSION = 1
VERSION_ROOT_TABLE_OFFSET = 2
VERSION_UNRESOLVED = 3
MAX_VERSION = 3
SUPPORTED_VERSIONS = (1, 2, 3)
REPORT_SCHEMA = "playgta6-stage-reflection-missing-sources"
REPORT_VERSION = 1
DEFAULT_MAX_SAMPLE_HASHES = 5
STAGES = ("vertex", "fragment", "compute")

# WGPK v1/v2 binary container constants (matching shaders/src/pack.rs byte-for-byte)
WGPK_MAGIC = b"WGPK"
WGPK_VERSION = 1
WGPK_HEADER_STRUCT = struct.Struct("<4sIII")
WGPK_HEADER_BYTES = WGPK_HEADER_STRUCT.size  # 16 bytes
WGPK_ENTRY_STRUCT = struct.Struct("<QB3sII")
WGPK_ENTRY_BYTES = WGPK_ENTRY_STRUCT.size  # 20 bytes (v1)
WGPK_VERSION_V2 = 2
WGPK_ENTRY_STRUCT_V2 = struct.Struct("<QB3sIQ")  # hash, stage, reserved, length, offset (u64)
WGPK_ENTRY_BYTES_V2 = WGPK_ENTRY_STRUCT_V2.size  # 24 bytes (v2)
WGPK_SUPPORTED_VERSIONS = (WGPK_VERSION, WGPK_VERSION_V2)
WGPK_TOC_CHUNK_ENTRIES = 4096  # <= 96 KiB per streaming TOC read
WGPK_U32_MAX = 0xFFFFFFFF
WGPK_U64_MAX = 0xFFFFFFFFFFFFFFFF
WGPK_STAGE_NAMES: dict[int, str] = {
    1: "vertex",
    2: "fragment",
    3: "compute",
}

# Contract C3 RT arena bindings (matching runtime/gpu/rt_arena.h & stage_reflection.cpp)
RT_ARENA_BIND_GROUP = 3
RT_ARENA_BIND_MIN = 16  # 16..19 = pg6_arena0..3, 20 = pg6_arena_dir, 21 = pg6_rt_stats
RT_ARENA_BIND_MAX = 21

# Over-limit read-only buffer compaction (`ro_pack`) and storage-texture spill (`st_spill`)
# contracts (matching shaders/src/reflect/sidecar.rs & runtime/gpu/{ro_pack,st_spill}_bridge.h).
RO_PACK_BIND_GROUP = 3
RO_PACK_BINDING = 5
RO_PACK_MAX_ENTRIES = 256
RO_PACK_DIRECT_BINDING_BASE = 40  # ro_pack.direct alternates @group(3) @binding(40 + j)
RO_PACK_MAX_DIRECT = 15
ST_SPILL_BIND_GROUP = 3
ST_SPILL_BINDING = 6
ST_SPILL_MAX_ENTRIES = 256
_RO_PACK_ENTRY_KINDS: frozenset[str] = frozenset({"uniform", "read_only_storage"})
_ST_SPILL_VIEW_DIMENSIONS: frozenset[str] = frozenset({"2d", "3d"})

_SAFE_LABEL_RE = re.compile(r"^[A-Za-z0-9_.$<>\[\]-]{1,64}$")
_SAFE_CAUSE_RE = re.compile(r"^[A-Za-z0-9_ .<>'-]{1,96}$")
_SAFE_HASH_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")
_LOWER_HEX_16_RE = re.compile(r"[0-9a-f]{16}\Z")
_PATH_SEP_RE = re.compile(r"[/\\]+")

_STAGE_NAME_MAP: dict[str, str] = {
    "vertex": "vertex",
    "fragment": "fragment",
    "pixel": "fragment",
    "compute": "compute",
}

_OPTIONAL_BINDING_FIELDS: tuple[str, ...] = (
    "view_dimension",
    "sample_type",
    "multisampled",
    "storage_format",
    "min_binding_size_bytes",
)

# Canonical texture sample_type vocabulary matching Rust `intern_sample_type`
# (`shaders/src/reflect/sidecar.rs`).
_VALID_SAMPLE_TYPES: frozenset[str] = frozenset(
    {
        "float",
        "unfilterable-float",
        "depth",
        "sint",
        "uint",
    }
)

_VALIDATED_SOURCE_KEYS: frozenset[str] = frozenset(
    {
        "rt_arena",
        "ro_pack",
        "st_spill",
        "unresolved",
        "index_chain",
        "root_descriptor",
        "sampler_heap",
        "resource_heap",
        "inline_sampler",
        "cbv_indexed_resource_heap",
        "cbv_indexed_sampler_heap",
        "lane_indexed_resource_heap",
        "lane_indexed_sampler_heap",
        "static_sampler",
    }
)

_DISALLOWED_PACK_ENTRY_SOURCE_KEYS: frozenset[str] = frozenset(
    {
        "ro_pack",
        "st_spill",
        "rt_arena",
        "static_sampler",
        "inline_sampler",
        "sampler_heap",
        "cbv_indexed_sampler_heap",
        "lane_indexed_sampler_heap",
    }
)

_PACK_ENTRY_HEAP_KEYS: frozenset[str] = frozenset(
    {
        "resource_heap",
        "cbv_indexed_resource_heap",
        "lane_indexed_resource_heap",
    }
)

KIND_MAP = {
    "uniform": "uniform",
    "storage": "storage",
    "read_only_storage": "read_only_storage",
    "read-only-storage": "read_only_storage",
    "texture": "texture",
    "texture_1d": "texture",
    "texture_2d": "texture",
    "texture_2d_array": "texture",
    "texture_3d": "texture",
    "texture_cube": "texture",
    "texture_cube_array": "texture",
    "texture_multisampled_2d": "texture",
    "texture_depth_2d": "texture",
    "texture_depth_2d_array": "texture",
    "texture_depth_cube": "texture",
    "texture_depth_cube_array": "texture",
    "texture_depth_multisampled_2d": "texture",
    "storage_texture": "storage_texture",
    "storage-texture": "storage_texture",
    "storage_texture_1d": "storage_texture",
    "storage_texture_2d": "storage_texture",
    "storage_texture_2d_array": "storage_texture",
    "storage_texture_3d": "storage_texture",
    "storage-texture-1d": "storage_texture",
    "storage-texture-2d": "storage_texture",
    "storage-texture-2d-array": "storage_texture",
    "storage-texture-3d": "storage_texture",
    "texture_storage_1d": "storage_texture",
    "texture_storage_2d": "storage_texture",
    "texture_storage_2d_array": "storage_texture",
    "texture_storage_3d": "storage_texture",
    "sampler": "sampler",
    "comparison_sampler": "comparison_sampler",
    "sampler_comparison": "comparison_sampler",
}


# Kinds that may join with an unresolved source (bound as the worker's default): read-only ones.
# A writable binding without a source stays skipped, its writes would go nowhere.
UNRESOLVABLE_KINDS = ("uniform", "read_only_storage", "texture", "sampler", "comparison_sampler")
_UNRESOLVABLE_KIND_SET: frozenset[str] = frozenset(UNRESOLVABLE_KINDS)
UNRESOLVED_SOURCE = {"unresolved": True}


def stage_name(stage: str) -> str | None:
    return _STAGE_NAME_MAP.get(stage)


def heap_source_ok(source: dict[str, Any]) -> bool | None:
    """None: not a heap source; else whether it has base_user_sgpr, stride, index {user_sgpr, shift}."""
    heap = source.get("sampler_heap", source.get("resource_heap"))
    if heap is None:
        return None
    if not isinstance(heap, dict):
        return False
    index = heap.get("index")
    if not isinstance(index, dict):
        return False
    shift = index.get("shift")
    return (
        _u32(heap.get("base_user_sgpr"))
        and _u32(heap.get("stride"))
        and _u32(index.get("user_sgpr"))
        and _u32(shift)
        and shift < 32
    )


def _u32(value: Any) -> bool:
    if type(value) is int:
        return 0 <= value <= 0xFFFFFFFF
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 0xFFFFFFFF


MAX_LANE_INDEXED_WINDOW = 256
MAX_MESH_VERTICES = 256
MAX_MESH_PRIMITIVES = 256
MAX_MESH_ATTRIBUTES = 15
MAX_MESH_VERTEX_WORDS = 4 + 4 * MAX_MESH_ATTRIBUTES


def mesh_output_ok(mesh_output: Any) -> bool:
    """Whether `mesh_output` follows the G66 / S62 contract (#482, #1537):
    max_vertices and max_primitives in 1..256, vertex_words = 4 + 4 * n (0 <= n <= 15)."""
    if not isinstance(mesh_output, dict):
        return False
    mv = mesh_output.get("max_vertices")
    mp = mesh_output.get("max_primitives")
    vw = mesh_output.get("vertex_words")
    if not (_u32(mv) and _u32(mp) and _u32(vw)):
        return False
    return (
        1 <= mv <= MAX_MESH_VERTICES
        and 1 <= mp <= MAX_MESH_PRIMITIVES
        and 4 <= vw <= MAX_MESH_VERTEX_WORDS
        and vw % 4 == 0
    )


def _normalize_stage_params(raw_params: Any) -> list[dict[str, int]] | None:
    """Validate and normalize optional FSSM `vs_outputs` / `ps_inputs` arrays (#2085).

    Each entry is `{"semantic_reg": 0..255, "location": u32, "mask"?: 0..15}`.
    Returns None when malformed.
    """
    if not isinstance(raw_params, list):
        return None
    normalized: list[dict[str, int]] = []
    for item in raw_params:
        if not isinstance(item, dict):
            return None
        semantic_reg = item.get("semantic_reg")
        location = item.get("location")
        if not (_u32(semantic_reg) and semantic_reg <= 0xFF and _u32(location)):
            return None
        rec: dict[str, int] = {
            "semantic_reg": semantic_reg,
            "location": location,
        }
        if "mask" in item and item["mask"] is not None:
            mask = item["mask"]
            if not (_u32(mask) and mask <= 0x0F):
                return None
            rec["mask"] = mask
        normalized.append(rec)
    return normalized


_VALID_ADDRESS_SOURCE_KINDS = frozenset(("root_param", "root_constants", "user_data"))
MAX_ADDRESS_SOURCES = 256


def _normalize_address_sources(raw_sources: Any) -> list[dict[str, Any]] | None:
    """Validate and normalize RT arena `address_sources` arrays matching `stage_reflection.cpp`."""
    if not isinstance(raw_sources, list) or len(raw_sources) > MAX_ADDRESS_SOURCES:
        return None
    merged: dict[tuple[str, int, int], tuple[int, bool]] = {}
    for item in raw_sources:
        if not isinstance(item, dict):
            return None
        kind = item.get("kind")
        index = item.get("index")
        if type(kind) is not str or kind not in _VALID_ADDRESS_SOURCE_KINDS or not _u32(index):
            return None
        dword = item.get("dword", 0)
        if not _u32(dword):
            return None
        if kind != "root_constants" and dword != 0:
            return None
        extent = item.get("extent", 1)
        if type(extent) is not int or extent < 1 or extent > 0xFFFFFFFFFFFFFFFF:
            return None
        bvh_root = item.get("bvh_root", False)
        if not isinstance(bvh_root, bool):
            return None
        key = (kind, index, dword if kind == "root_constants" else 0)
        prev = merged.get(key)
        if prev is None:
            merged[key] = (extent, bvh_root)
        else:
            merged[key] = (max(prev[0], extent), prev[1] or bvh_root)
    normalized: list[dict[str, Any]] = []
    for (kind, index, dword), (extent, bvh_root) in sorted(merged.items()):
        rec: dict[str, Any] = {"kind": kind, "index": index}
        if kind == "root_constants" or dword != 0:
            rec["dword"] = dword
        if extent > 1:
            rec["extent"] = extent
        if bvh_root:
            rec["bvh_root"] = True
        normalized.append(rec)
    return normalized


def _cb_index_stride_ok(stride: Any) -> bool:
    """Whether `stride` is 1 (dword-masked byte offset) or a positive multiple of 4 (#663)."""
    return _u32(stride) and (stride == 1 or (stride > 0 and stride % 4 == 0))


def _cb_index_offset_ok(index_offset: Any) -> bool:
    """Whether optional `index_offset` is `{user_sgpr: u32, stride: 1 | positive multiple of 4}` (#663)."""
    if not isinstance(index_offset, dict):
        return False
    return _u32(index_offset.get("user_sgpr")) and _cb_index_stride_ok(index_offset.get("stride"))


def _cb_cbv_index_offset_ok(cbv_index_offset: Any) -> bool:
    """Whether optional `cbv_index_offset` is a valid depth-1 outer CBV offset descriptor (#663, #2419):
    `{cbv, byte_offset, bit_offset?, mask?, stride: 1 | positive multiple of 4, index_offset?}`.
    Strictly non-recursive: nested `cbv_index_offset` is rejected."""
    if not isinstance(cbv_index_offset, dict):
        return False
    if "cbv_index_offset" in cbv_index_offset:
        return False
    if not _cb_index_stride_ok(cbv_index_offset.get("stride")):
        return False
    return _cb_dword_ok(cbv_index_offset, allow_cbv_index_offset=False)


def _cb_dword_ok(heap: dict[str, Any], *, allow_cbv_index_offset: bool = True) -> bool:
    """Whether `heap` names a CB dword: cbv {user_sgpr, one of root_descriptor / root_constants /
    table_byte_offset}, a dword-aligned byte_offset, optional bit_offset < 32, non-zero mask, and
    at most one of optional `index_offset` or `cbv_index_offset` (mutually exclusive, max depth 1)."""
    if not isinstance(heap.get("cbv"), dict):
        return False
    cbv = heap["cbv"]
    where = [cbv.get("root_descriptor") is True, cbv.get("root_constants") is True, "table_byte_offset" in cbv]
    if not _u32(cbv.get("user_sgpr")) or sum(where) != 1:
        return False
    if where[2] and (not _u32(cbv["table_byte_offset"]) or cbv["table_byte_offset"] % 32 != 0):
        return False
    byte_offset = heap.get("byte_offset")
    if not _u32(byte_offset) or byte_offset % 4 != 0:
        return False
    bit_offset, mask = heap.get("bit_offset", 0), heap.get("mask", 0xFFFFFFFF)
    if not (_u32(bit_offset) and bit_offset < 32 and _u32(mask) and mask != 0):
        return False
    has_index_offset = "index_offset" in heap
    has_cbv_index_offset = "cbv_index_offset" in heap
    if has_index_offset and has_cbv_index_offset:
        return False
    if has_index_offset and not _cb_index_offset_ok(heap["index_offset"]):
        return False
    if has_cbv_index_offset:
        if not allow_cbv_index_offset or not _cb_cbv_index_offset_ok(heap["cbv_index_offset"]):
            return False
    return True


def lane_heap_source_ok(source: dict[str, Any]) -> bool | None:
    """None: not a lane-indexed heap source; else whether it follows the G62 contract (#482)."""
    heap = source.get("lane_indexed_resource_heap", source.get("lane_indexed_sampler_heap"))
    if heap is None:
        return None
    if not isinstance(heap, dict):
        return False
    count, shift, stride = heap.get("max_count"), heap.get("shift"), heap.get("stride", 0)
    if not _u32(count) or not 1 <= count <= MAX_LANE_INDEXED_WINDOW:
        return False
    if not _u32(shift) or shift >= 32 or not _u32(stride):
        return False
    base = heap.get("window_base")
    return base is None or (isinstance(base, dict) and _cb_dword_ok(base))


def cbv_heap_source_ok(source: dict[str, Any]) -> bool | None:
    """None: not a CB-indexed heap source; else whether it follows the G62 contract (#482)."""
    heap = source.get("cbv_indexed_resource_heap", source.get("cbv_indexed_sampler_heap"))
    if heap is None:
        return None
    if not isinstance(heap, dict) or not _cb_dword_ok(heap):
        return False
    shift = heap.get("shift")
    stride = heap.get("stride", 0)
    return _u32(shift) and shift < 32 and _u32(stride)


def root_descriptor_source_ok(source: dict[str, Any]) -> bool | None:
    """None: not a root_descriptor source; else whether user_sgpr and optional v2 table_byte_offset
    (multiple of 32, G62 / #1471 / #482) are valid."""
    if source.get("root_descriptor") is not True:
        return None
    if not _u32(source.get("user_sgpr")):
        return False
    if "table_byte_offset" in source:
        tbo = source["table_byte_offset"]
        return _u32(tbo) and tbo % 32 == 0
    return True


def _iter_stage_entry_sources(stage_obj: dict[str, Any]) -> Iterable[dict[str, Any]]:
    """Yield every `source` dict across direct `bindings`, `ro_pack.entries`, and `st_spill.entries`."""
    bindings = stage_obj.get("bindings")
    if isinstance(bindings, list):
        for binding in bindings:
            if isinstance(binding, dict):
                source = binding.get("source")
                if isinstance(source, dict):
                    yield source
    for table_key in ("ro_pack", "st_spill"):
        table = stage_obj.get(table_key)
        if not isinstance(table, dict):
            continue
        entries = table.get("entries")
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if isinstance(entry, dict):
                source = entry.get("source")
                if isinstance(source, dict):
                    yield source


def _stages_require_v2(stages: dict[str, Any]) -> bool:
    """Return True when any stage binding, ro_pack entry, or st_spill entry carries a v2-only
    root_descriptor table_byte_offset."""
    for stage_obj in stages.values():
        if not isinstance(stage_obj, dict):
            continue
        for source in _iter_stage_entry_sources(stage_obj):
            if source.get("root_descriptor") is True and "table_byte_offset" in source:
                return True
    return False


def is_unresolved_source(source: Any) -> bool:
    """{unresolved: ...}, or {index_chain: ...}: unresolved, with the per-draw heap offset chain (v3, #2419)."""
    return isinstance(source, dict) and ("unresolved" in source or "index_chain" in source)


def index_chain_source_ok(source: dict[str, Any], kind: Any) -> bool | None:
    """None: not an index_chain source; else whether it stands alone on a texture / sampler with a v1 chain."""
    if "index_chain" not in source:
        return None
    chain = source["index_chain"]
    mapped_kind = KIND_MAP.get(kind) if type(kind) is str else None
    return (len(source) == 1 and mapped_kind in ("texture", "sampler", "comparison_sampler")
            and isinstance(chain, dict) and chain.get("version") == 1
            and chain.get("heap") in ("resource", "sampler") and isinstance(chain.get("ops"), list))


def unresolved_source_ok(source: dict[str, Any], kind: Any) -> bool | None:
    """None: not an unresolved source; else whether it is {unresolved: true | "<reason>"} on a read-only kind."""
    if "unresolved" not in source:
        return None
    mapped_kind = KIND_MAP.get(kind) if type(kind) is str else KIND_MAP.get(str(kind))
    if len(source) != 1 or mapped_kind not in _UNRESOLVABLE_KIND_SET:
        return False
    mark = source["unresolved"]
    return mark is True or (isinstance(mark, str) and _SAFE_LABEL_RE.match(mark) is not None)


def is_rt_arena_source(source: Any) -> bool:
    return isinstance(source, dict) and "rt_arena" in source


def rt_arena_source_ok(source: dict[str, Any], group: Any, binding: Any) -> bool | None:
    """None: not an rt_arena source; else whether it is {rt_arena: true} at group 3, binding 16..21."""
    if "rt_arena" not in source:
        return None
    if len(source) != 1 or source["rt_arena"] is not True:
        return False
    return (
        _u32(group)
        and _u32(binding)
        and group == RT_ARENA_BIND_GROUP
        and RT_ARENA_BIND_MIN <= binding <= RT_ARENA_BIND_MAX
    )


def is_ro_pack_source(source: Any) -> bool:
    return isinstance(source, dict) and "ro_pack" in source


def ro_pack_source_ok(source: dict[str, Any], kind: Any, group: Any, binding: Any) -> bool | None:
    """None: not an ro_pack source; else whether it is {ro_pack: true} at group 3, binding 5
    with kind read_only_storage."""
    if "ro_pack" not in source:
        return None
    if len(source) != 1 or source["ro_pack"] is not True:
        return False
    mapped_kind = (
        KIND_MAP.get(kind)
        if type(kind) is str
        else (KIND_MAP.get(str(kind)) if kind is not None else None)
    )
    return (
        mapped_kind == "read_only_storage"
        and _u32(group)
        and _u32(binding)
        and group == RO_PACK_BIND_GROUP
        and binding == RO_PACK_BINDING
    )


def is_st_spill_source(source: Any) -> bool:
    return isinstance(source, dict) and "st_spill" in source


def st_spill_source_ok(source: dict[str, Any], kind: Any, group: Any, binding: Any) -> bool | None:
    """None: not an st_spill source; else whether it is {st_spill: true} at group 3, binding 6
    with kind storage."""
    if "st_spill" not in source:
        return None
    if len(source) != 1 or source["st_spill"] is not True:
        return False
    mapped_kind = (
        KIND_MAP.get(kind)
        if type(kind) is str
        else (KIND_MAP.get(str(kind)) if kind is not None else None)
    )
    return (
        mapped_kind == "storage"
        and _u32(group)
        and _u32(binding)
        and group == ST_SPILL_BIND_GROUP
        and binding == ST_SPILL_BINDING
    )


def _stages_require_v3(stages: dict[str, Any]) -> bool:
    """Return True when any stage binding or ro_pack entry carries a v3-only unresolved source."""
    for stage_obj in stages.values():
        if not isinstance(stage_obj, dict):
            continue
        bindings = stage_obj.get("bindings")
        if isinstance(bindings, list):
            for binding in bindings:
                if isinstance(binding, dict) and is_unresolved_source(binding.get("source")):
                    return True
        ro_pack = stage_obj.get("ro_pack")
        if isinstance(ro_pack, dict) and isinstance(ro_pack.get("entries"), list):
            for entry in ro_pack["entries"]:
                if isinstance(entry, dict) and is_unresolved_source(entry.get("source")):
                    return True
    return False


def inline_sampler_ok(source: dict[str, Any]) -> bool | None:
    """None: not an inline sampler; else whether sdwords is four 32-bit unsigned integers."""
    if "inline_sampler" not in source:
        return None
    sampler = source["inline_sampler"]
    words = sampler.get("sdwords") if isinstance(sampler, dict) else None
    return (isinstance(words, list) and len(words) == 4 and
            all(isinstance(w, int) and not isinstance(w, bool) and 0 <= w <= 0xFFFFFFFF for w in words))


def _validate_binding_source(
    source: dict[str, Any],
    *,
    kind: Any,
    group: Any,
    binding: Any,
    sidecar_version: int | None = None,
) -> str:
    """Validate one binding `source` dict consistently for both `convert()` and `_load_sidecar()`.
    Returns an empty string when valid, otherwise a sanitized reason string."""
    if source.keys().isdisjoint(_VALIDATED_SOURCE_KEYS):
        return ""
    if "rt_arena" in source:
        rt_ok = rt_arena_source_ok(source, group, binding)
        if rt_ok is False:
            return "malformed rt_arena source"
        if rt_ok is True:
            return ""
    if "ro_pack" in source:
        rp_ok = ro_pack_source_ok(source, kind, group, binding)
        if rp_ok is False:
            return "malformed ro_pack source"
        if rp_ok is True:
            return ""
    if "st_spill" in source:
        sp_ok = st_spill_source_ok(source, kind, group, binding)
        if sp_ok is False:
            return "malformed st_spill source"
        if sp_ok is True:
            return ""
    if "unresolved" in source:
        unres_ok = unresolved_source_ok(source, kind)
        if unres_ok is False:
            return "malformed unresolved source"
        if unres_ok is True:
            if sidecar_version is not None and sidecar_version < VERSION_UNRESOLVED:
                return "malformed unresolved source"
            return ""
    if "index_chain" in source:
        if not index_chain_source_ok(source, kind) or (sidecar_version or VERSION_UNRESOLVED) < VERSION_UNRESOLVED:
            return "malformed index_chain source"
        return ""
    if "root_descriptor" in source and root_descriptor_source_ok(source) is False:
        if sidecar_version is not None:
            return f"malformed v{sidecar_version} root_descriptor source"
        return "malformed root_descriptor source"
    if ("sampler_heap" in source or "resource_heap" in source) and heap_source_ok(source) is False:
        return "malformed heap source"
    if "inline_sampler" in source and inline_sampler_ok(source) is False:
        return "malformed inline sampler"
    if (
        ("cbv_indexed_resource_heap" in source or "cbv_indexed_sampler_heap" in source)
        and cbv_heap_source_ok(source) is False
    ):
        return "malformed CB-indexed heap source"
    if (
        ("lane_indexed_resource_heap" in source or "lane_indexed_sampler_heap" in source)
        and lane_heap_source_ok(source) is False
    ):
        return "malformed lane-indexed heap source"
    if "static_sampler" in source and not _u32(source["static_sampler"]):
        return "malformed static_sampler source"
    return ""


def _validate_pack_entry_source(
    source: dict[str, Any],
    *,
    kind: str,
    allow_unresolved: bool,
    sidecar_version: int | None = None,
) -> str:
    """Validate one `source` dict inside `ro_pack.entries` or `st_spill.entries`."""
    bad_source_err = "malformed ro_pack source" if allow_unresolved else "malformed st_spill source"
    if "unresolved" in source:
        if not allow_unresolved:
            return "writable binding without source"
        return _validate_binding_source(
            source,
            kind=kind,
            group=0,
            binding=0,
            sidecar_version=sidecar_version,
        )
    if not source.keys().isdisjoint(_DISALLOWED_PACK_ENTRY_SOURCE_KEYS):
        return bad_source_err
    heap_keys = source.keys() & _PACK_ENTRY_HEAP_KEYS
    if heap_keys:
        if (
            len(heap_keys) > 1
            or "root_descriptor" in source
            or "root_constants" in source
            or "table_byte_offset" in source
        ):
            return bad_source_err
        return _validate_binding_source(
            source,
            kind=kind,
            group=0,
            binding=0,
            sidecar_version=sidecar_version,
        )
    if "root_descriptor" in source:
        if source.get("root_descriptor") is not True or "root_constants" in source:
            if sidecar_version is not None:
                return f"malformed v{sidecar_version} root_descriptor source"
            return "malformed root_descriptor source"
        return _validate_binding_source(
            source,
            kind=kind,
            group=0,
            binding=0,
            sidecar_version=sidecar_version,
        )
    if not _u32(source.get("user_sgpr")):
        return bad_source_err
    is_root_const = source.get("root_constants") is True
    has_tbo = "table_byte_offset" in source
    if is_root_const and not has_tbo:
        return ""
    if "root_constants" not in source and has_tbo and _u32(source["table_byte_offset"]):
        return ""
    return bad_source_err


def _normalize_dyn_heap(raw: Any) -> dict[str, Any] | None:
    """Stage-level `dyn_heap` block (#2419: the runtime's group 3 view 24-26), or None when malformed."""
    bases = raw.get("bases") if isinstance(raw, dict) and raw.get("version") == 1 else None
    if (not isinstance(bases, list) or len(bases) > 8 or not isinstance(raw.get("words"), bool)
            or not isinstance(raw.get("buffers"), bool)
            or not all(isinstance(b, dict) and _u32(b.get("user_sgpr")) for b in bases)):
        return None
    return {"version": 1, "bases": [{"user_sgpr": b["user_sgpr"]} for b in bases], "words": raw["words"],
            "buffers": raw["buffers"]}


def _normalize_ro_pack(
    raw_ro_pack: Any,
    *,
    unresolved: bool = False,
    sidecar_version: int | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Validate and normalize stage-level `ro_pack` (`@group(3) @binding(5)`, #2419 / #663)."""
    if not isinstance(raw_ro_pack, dict):
        return None, "malformed ro_pack"
    group = raw_ro_pack.get("group")
    binding = raw_ro_pack.get("binding")
    if not (_u32(group) and _u32(binding) and group == RO_PACK_BIND_GROUP and binding == RO_PACK_BINDING):
        return None, "malformed ro_pack"
    raw_entries = raw_ro_pack.get("entries")
    if not isinstance(raw_entries, list) or len(raw_entries) == 0 or len(raw_entries) > RO_PACK_MAX_ENTRIES:
        return None, "malformed ro_pack"
    entries: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_entries):
        if not isinstance(item, dict):
            return None, "malformed ro_pack"
        slot = item.get("slot")
        if not (_u32(slot) and slot == idx and slot < RO_PACK_MAX_ENTRIES):
            return None, "malformed ro_pack"
        raw_kind = item.get("kind")
        kind_mapped = (
            KIND_MAP.get(raw_kind)
            if type(raw_kind) is str
            else (KIND_MAP.get(str(raw_kind)) if raw_kind is not None else None)
        )
        if kind_mapped not in _RO_PACK_ENTRY_KINDS:
            return None, "malformed ro_pack"
        has_min_size = "min_binding_size_bytes" in item
        min_size = item.get("min_binding_size_bytes")
        if has_min_size and not _u32(min_size):
            return None, "malformed ro_pack"
        source = item.get("source")
        if source is None:
            if sidecar_version is not None:
                return None, "malformed ro_pack"
            if not unresolved:
                return None, "binding without source"
            source = dict(UNRESOLVED_SOURCE)
            reason = item.get("unresolved_reason")
            if isinstance(reason, str) and _SAFE_LABEL_RE.match(reason):
                source = {"unresolved": reason}
        elif not isinstance(source, dict):
            return None, "malformed ro_pack"
        source_err = _validate_pack_entry_source(
            source,
            kind=kind_mapped,
            allow_unresolved=True,
            sidecar_version=sidecar_version,
        )
        if source_err:
            return None, source_err
        rec: dict[str, Any] = {
            "slot": slot,
            "kind": kind_mapped,
        }
        if has_min_size:
            rec["min_binding_size_bytes"] = min_size
        rec["source"] = source
        entries.append(rec)
    out: dict[str, Any] = {"group": RO_PACK_BIND_GROUP, "binding": RO_PACK_BINDING, "entries": entries}
    # Direct alternates @group(3) @binding(40 + j) (shaders/src/binding_pack_ro_direct.rs).
    direct = raw_ro_pack.get("direct", [])
    if not isinstance(direct, list) or len(direct) > min(RO_PACK_MAX_DIRECT, len(entries)):
        return None, "malformed ro_pack"
    if any(not _u32(b) or b != RO_PACK_DIRECT_BINDING_BASE + j for j, b in enumerate(direct)):
        return None, "malformed ro_pack"
    if direct:
        out["direct"] = list(direct)
    return out, ""


def _normalize_st_spill(
    raw_st_spill: Any,
    *,
    sidecar_version: int | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Validate and normalize stage-level `st_spill` (`@group(3) @binding(6)`, #2419 / #663)."""
    if not isinstance(raw_st_spill, dict):
        return None, "malformed st_spill"
    group = raw_st_spill.get("group")
    binding = raw_st_spill.get("binding")
    if not (_u32(group) and _u32(binding) and group == ST_SPILL_BIND_GROUP and binding == ST_SPILL_BINDING):
        return None, "malformed st_spill"
    raw_entries = raw_st_spill.get("entries")
    if not isinstance(raw_entries, list) or len(raw_entries) == 0 or len(raw_entries) > ST_SPILL_MAX_ENTRIES:
        return None, "malformed st_spill"
    entries: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_entries):
        if not isinstance(item, dict):
            return None, "malformed st_spill"
        slot = item.get("slot")
        if not (_u32(slot) and slot == idx and slot < ST_SPILL_MAX_ENTRIES):
            return None, "malformed st_spill"
        view_dim = item.get("view_dimension")
        if type(view_dim) is not str or view_dim not in _ST_SPILL_VIEW_DIMENSIONS:
            return None, "malformed st_spill"
        storage_fmt = item.get("storage_format")
        if not (_u32(storage_fmt) and storage_fmt <= 0xFF):
            return None, "malformed st_spill"
        source = item.get("source")
        if source is None:
            return None, "writable binding without source"
        if not isinstance(source, dict):
            return None, "malformed st_spill"
        source_err = _validate_pack_entry_source(
            source,
            kind="storage_texture",
            allow_unresolved=False,
            sidecar_version=sidecar_version,
        )
        if source_err:
            return None, source_err
        entries.append(
            {
                "slot": slot,
                "view_dimension": view_dim,
                "storage_format": storage_fmt,
                "source": source,
            }
        )
    return {"group": ST_SPILL_BIND_GROUP, "binding": ST_SPILL_BINDING, "entries": entries}, ""


def _apply_optional_binding_fields(item: dict[str, Any], b: dict[str, Any], raw_kind: Any) -> None:
    """Copy optional binding metadata and derive `sample_type` / `multisampled` from `raw_kind`,
    matching Rust `StageReflectionSidecar::build` (`shaders/src/reflect/sidecar.rs`)."""
    raw_kind_str = raw_kind if isinstance(raw_kind, str) else ""
    for field in _OPTIONAL_BINDING_FIELDS:
        if field == "sample_type":
            if raw_kind_str.startswith("texture_depth_"):
                item["sample_type"] = "depth"
            elif field in b:
                sample_type = b[field]
                if isinstance(sample_type, str) and sample_type in _VALID_SAMPLE_TYPES:
                    item["sample_type"] = sample_type
        elif field == "multisampled":
            if "multisampled" in raw_kind_str or b.get("multisampled") is True:
                item["multisampled"] = True
        elif field in b and b[field] is not None:
            item[field] = b[field]


def convert(entry: dict[str, Any], *, unresolved: bool = False) -> tuple[str | None, dict[str, Any] | None, str]:
    """(key, sidecar stage, reason it was skipped). With `unresolved`, a read-only binding without a
    source is kept with {"unresolved": true} instead of skipping the stage."""
    key = entry.get("hash_fnv1a64")
    raw_stage = entry.get("stage", "")
    stage = _STAGE_NAME_MAP.get(raw_stage) if type(raw_stage) is str else _STAGE_NAME_MAP.get(str(raw_stage))
    if not key or stage is None:
        return None, None, "no hash or stage"
    out_bindings: list[dict[str, Any]] = []
    out: dict[str, Any] = {"stage": stage, "bindings": out_bindings}
    if "rt_arena" in entry:
        rt_flag = entry["rt_arena"]
        if not isinstance(rt_flag, bool): return key, None, "malformed rt_arena flag"
        if rt_flag is True: out["rt_arena"] = True
    if "rect_list_expanded" in entry:
        rect_flag = entry["rect_list_expanded"]
        if not isinstance(rect_flag, bool): return key, None, "malformed rect_list_expanded flag"
        if rect_flag is True:
            if stage != "vertex": return key, None, "malformed rect_list_expanded flag"
            out["rect_list_expanded"] = True
    if entry.get("dyn_heap") is not None:
        norm_dh = _normalize_dyn_heap(entry["dyn_heap"])
        if norm_dh is None: return key, None, "malformed dyn_heap"
        out["dyn_heap"] = norm_dh
    if entry.get("sbuf_strides") is not None:
        norm_ss = normalize_sbuf_strides(entry["sbuf_strides"])
        if norm_ss is None: return key, None, "malformed sbuf_strides"
        out["sbuf_strides"] = norm_ss
    raw_bindings = entry.get("bindings", [])
    if not isinstance(raw_bindings, list):
        return key, None, "malformed binding"
    has_ro_pack_binding = False
    has_st_spill_binding = False
    for b in raw_bindings:
        if not isinstance(b, dict):
            return key, None, "malformed binding"
        group = b.get("group", 0)
        binding_num = b.get("binding")
        if not (_u32(group) and _u32(binding_num)):
            return key, None, "malformed binding"
        raw_kind = b.get("kind")
        kind_mapped = (
            KIND_MAP.get(raw_kind)
            if type(raw_kind) is str
            else (KIND_MAP.get(str(raw_kind)) if raw_kind is not None else None)
        )
        source = b.get("source")
        if not isinstance(source, dict):
            if not unresolved:
                return key, None, "binding without source"
            if kind_mapped not in _UNRESOLVABLE_KIND_SET:
                return key, None, "writable binding without source"
            source = dict(UNRESOLVED_SOURCE)
            reason = b.get("unresolved_reason")
            if isinstance(reason, str) and _SAFE_LABEL_RE.match(reason):
                source = {"unresolved": reason}
        source_err = _validate_binding_source(
            source,
            kind=raw_kind,
            group=group,
            binding=binding_num,
        )
        if source_err:
            return key, None, source_err
        if "rt_arena" in source:
            item: dict[str, Any] = {"group": group, "binding": binding_num, "source": {"rt_arena": True}}
            if raw_kind is not None:
                if kind_mapped is None:
                    return key, None, f"unknown binding kind {_sanitize_label(raw_kind, fallback='<invalid>')!r}"
                item["kind"] = kind_mapped
            _apply_optional_binding_fields(item, b, raw_kind)
            out_bindings.append(item)
            continue
        if "ro_pack" in source:
            if has_ro_pack_binding:
                return key, None, "malformed ro_pack source"
            has_ro_pack_binding = True
        if "st_spill" in source:
            if has_st_spill_binding:
                return key, None, "malformed st_spill source"
            has_st_spill_binding = True
        if kind_mapped is None:
            return key, None, f"unknown binding kind {_sanitize_label(raw_kind, fallback='<invalid>')!r}"
        item = {"group": group, "binding": binding_num, "kind": kind_mapped, "source": source}
        _apply_optional_binding_fields(item, b, raw_kind)
        out_bindings.append(item)
    has_ro_pack_table = False
    if "ro_pack" in entry and entry["ro_pack"] is not None:
        norm_rp, rp_err = _normalize_ro_pack(entry["ro_pack"], unresolved=unresolved)
        if rp_err:
            return key, None, rp_err
        if norm_rp is not None:
            out["ro_pack"] = norm_rp
            has_ro_pack_table = True
    if has_ro_pack_binding and not has_ro_pack_table:
        return key, None, "ro_pack binding without ro_pack table"
    if has_ro_pack_table and not has_ro_pack_binding:
        return key, None, "ro_pack table without ro_pack binding"
    has_st_spill_table = False
    if "st_spill" in entry and entry["st_spill"] is not None:
        norm_sp, sp_err = _normalize_st_spill(entry["st_spill"])
        if sp_err:
            return key, None, sp_err
        if norm_sp is not None:
            out["st_spill"] = norm_sp
            has_st_spill_table = True
    if has_st_spill_binding and not has_st_spill_table:
        return key, None, "st_spill binding without st_spill table"
    if has_st_spill_table and not has_st_spill_binding:
        return key, None, "st_spill table without st_spill binding"
    summary = entry.get("binding_summary") or {}
    fetches_attributes = summary.get("vertex_input_mode") == "attributes"
    if stage == "vertex" and fetches_attributes:
        inputs = entry.get("vertex_inputs")
        if not isinstance(inputs, list):
            return key, None, "vertex stage without vertex_inputs"
        out["vertex_inputs"] = inputs
    if "mesh_output" in entry and entry["mesh_output"] is not None:
        mesh_output = entry["mesh_output"]
        if stage != "compute" or not mesh_output_ok(mesh_output):
            return key, None, "malformed mesh_output"
        out["mesh_output"] = {
            "max_vertices": mesh_output["max_vertices"],
            "max_primitives": mesh_output["max_primitives"],
            "vertex_words": mesh_output["vertex_words"],
        }
        if mesh_output.get("root_len_phase") is True:  # raw root SRVs read past the view's word phase (ROADMAP N2)
            out["mesh_output"]["root_len_phase"] = True
    if "vs_outputs" in entry and entry["vs_outputs"] is not None:
        vs_outputs = _normalize_stage_params(entry["vs_outputs"])
        if vs_outputs is None or (vs_outputs and stage != "vertex"):
            return key, None, "malformed vs_outputs"
        if vs_outputs:
            out["vs_outputs"] = vs_outputs
    if "ps_inputs" in entry and entry["ps_inputs"] is not None:
        ps_inputs = _normalize_stage_params(entry["ps_inputs"])
        if ps_inputs is None or (ps_inputs and stage != "fragment"):
            return key, None, "malformed ps_inputs"
        if ps_inputs:
            out["ps_inputs"] = ps_inputs
    if "address_sources" in entry and entry["address_sources"] is not None:
        address_sources = _normalize_address_sources(entry["address_sources"])
        if address_sources is None:
            return key, None, "malformed address_sources"
        if address_sources:
            out["address_sources"] = address_sources
    return key, out, ""


def apply_unresolved_reasons(docs: list[Any], reasons: dict[str, Any]) -> int:
    """Set `unresolved_reason` on source-less bindings from `{"0x<hash>": {"<group>:<binding>": "<reason>"}}`."""
    applied = 0
    for doc in docs:
        for entry in entries_of(doc):
            per_stage = reasons.get(entry.get("hash_fnv1a64"))
            bindings = entry.get("bindings")
            if not isinstance(per_stage, dict) or not isinstance(bindings, list):
                continue
            for b in bindings:
                if isinstance(b, dict) and not isinstance(b.get("source"), dict):
                    reason = per_stage.get(f"{b.get('group', 0)}:{b.get('binding')}")
                    if isinstance(reason, str):
                        b["unresolved_reason"] = reason
                        applied += 1
    return applied


def entries_of(doc: Any) -> list[dict[str, Any]]:
    if isinstance(doc, dict) and isinstance(doc.get("entries"), list):
        return [e for e in doc["entries"] if isinstance(e, dict)]
    if isinstance(doc, dict) and "hash_fnv1a64" in doc:
        return [doc]
    return []


def _sanitize_label(value: Any, *, fallback: str = "") -> str:
    if not isinstance(value, str):
        return fallback
    text = value.strip()
    if not text:
        return fallback
    if _SAFE_LABEL_RE.match(text):
        return text
    return "<redacted>"


def _sanitize_cause(value: Any, *, fallback: str = "<redacted>") -> str:
    if not isinstance(value, str):
        return fallback
    text = value.strip()
    if not text:
        return fallback
    if _SAFE_CAUSE_RE.match(text):
        return text
    return "<redacted>"


def _sanitize_hash(value: Any) -> str:
    if value is None:
        return "<redacted>"
    text = str(value).strip()
    if text and _SAFE_HASH_RE.match(text):
        return text
    return "<redacted>"


def _sanitize_path_label(path: Path | str | None) -> str:
    """Return a strictly sanitized basename-only label (no host paths or usernames)."""
    if path is None:
        return "<unknown>"
    raw = str(path).strip()
    if not raw:
        return "<unknown>"
    stripped = raw.rstrip("/\\")
    if not stripped:
        return "<unknown>"
    parts = _PATH_SEP_RE.split(stripped)
    base = parts[-1]
    if not base or base in (".", "..") or (len(base) == 2 and base[1] == ":"):
        return "<unknown>"
    return _sanitize_label(base, fallback="<redacted>")


def _normalize_hash_key(key: str) -> str:
    """Canonicalize valid 64-bit hex shader hashes to 0x + 16 lowercase hex digits."""
    if len(key) == 18 and key.startswith("0x") and _LOWER_HEX_16_RE.match(key, 2) is not None:
        return key
    trimmed = key.strip()
    raw_hex = trimmed[2:] if trimmed[:2] in ("0x", "0X") else trimmed
    if raw_hex and len(raw_hex) <= 16 and _HEX_RE.fullmatch(raw_hex):
        return f"0x{int(raw_hex, 16):016x}"
    return key


def _wgpk_entry_bytes(version: int) -> int:
    return WGPK_ENTRY_BYTES_V2 if version == WGPK_VERSION_V2 else WGPK_ENTRY_BYTES


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    """Read up to `size` bytes from `stream`, looping across short reads until EOF."""
    if size <= 0:
        return b""
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        part = stream.read(remaining)
        if not part:
            break
        chunks.append(part)
        remaining -= len(part)
    if not chunks:
        return b""
    if len(chunks) == 1:
        return chunks[0]
    return b"".join(chunks)


def _read_exact_into(stream: BinaryIO, target: memoryview) -> int:
    """Fill `target` from `stream` across short reads, returning total bytes read."""
    total = len(target)
    if total <= 0:
        return 0
    readinto = getattr(stream, "readinto", None)
    if readinto is not None:
        filled = 0
        while filled < total:
            n = readinto(target[filled:])
            if n is None:
                break
            if n == 0:
                return filled
            filled += n
        if filled == total:
            return filled
        # Fall through for non-blocking/None readinto on remaining bytes
        rest = _read_exact(stream, total - filled)
        target[filled : filled + len(rest)] = rest
        return filled + len(rest)
    data = _read_exact(stream, total)
    target[: len(data)] = data
    return len(data)


def _validate_wgpk_header(
    header: bytes | bytearray | memoryview, total_len: int
) -> tuple[int, int, int]:
    """Validate a 16-byte WGPK (v1 or v2) header against total_len; returns (version, entry_count, data_start)."""
    if total_len < WGPK_HEADER_BYTES or len(header) < WGPK_HEADER_BYTES:
        raise ValueError(
            f"WGPK pack truncated: {total_len} bytes (minimum header size: {WGPK_HEADER_BYTES})"
        )
    magic, version, entry_count, _flags = WGPK_HEADER_STRUCT.unpack_from(header, 0)
    if magic != WGPK_MAGIC:
        magic_hex = " ".join(f"0x{b:02x}" for b in magic)
        raise ValueError(f"invalid WGPK pack magic [{magic_hex}] (expected 'WGPK')")
    if version not in WGPK_SUPPORTED_VERSIONS:
        raise ValueError(f"unsupported WGPK pack version {version} (expected {WGPK_VERSION} or {WGPK_VERSION_V2})")
    if version == WGPK_VERSION and total_len > WGPK_U32_MAX:
        raise ValueError(f"WGPK pack size {total_len} exceeds u32 max ({WGPK_U32_MAX})")
    if version == WGPK_VERSION_V2 and total_len > WGPK_U64_MAX:
        raise ValueError(f"WGPK v2 pack size {total_len} exceeds u64 max ({WGPK_U64_MAX})")
    table_bytes = entry_count * _wgpk_entry_bytes(version)
    data_start = WGPK_HEADER_BYTES + table_bytes
    if version == WGPK_VERSION and data_start > WGPK_U32_MAX:
        raise ValueError(f"WGPK entry table size overflows u32 for {entry_count} entries")
    if total_len < data_start:
        raise ValueError(
            f"WGPK pack truncated: {total_len} bytes "
            f"(header + {entry_count} entries require {data_start} bytes)"
        )
    return version, entry_count, data_start


class _WgpkTocValidator:
    """Incremental bounds/overlap/uniqueness validator for WGPK v1 and v2 TOC chunks."""

    def __init__(self, *, version: int, entry_count: int, data_start: int, total_len: int) -> None:
        self.version = version
        self.entry_count = entry_count
        self.data_start = data_start
        self.total_len = total_len
        self.entry_bytes = _wgpk_entry_bytes(version)
        self.limit = WGPK_U64_MAX if version == WGPK_VERSION_V2 else WGPK_U32_MAX
        self.entries: list[dict[str, Any]] = []
        self._seen_hashes: dict[int, int] = {}
        self._spans: list[tuple[int, int, int]] = []
        self._idx = 0

    def feed_chunk(self, chunk: bytes | bytearray | memoryview, count: int) -> None:
        if count <= 0:
            return
        entry_bytes = self.entry_bytes
        byte_len = count * entry_bytes
        chunk_view = memoryview(chunk)
        if len(chunk_view) != byte_len:
            chunk_view = chunk_view[:byte_len]
        is_v2 = self.version == WGPK_VERSION_V2
        limit = self.limit
        data_start = self.data_start
        total_len = self.total_len
        seen_hashes = self._seen_hashes
        spans = self._spans
        append_span = spans.append
        entries = self.entries
        append_entry = entries.append
        stage_get = WGPK_STAGE_NAMES.get
        idx = self._idx

        if is_v2:
            for hash_int, stage_code, _reserved, length, offset in WGPK_ENTRY_STRUCT_V2.iter_unpack(chunk_view):
                if _reserved != b"\0\0\0":
                    raise ValueError(f"non-zero reserved bytes at WGPK entry {idx}")
                stage = stage_get(stage_code)
                if stage is None:
                    raise ValueError(f"invalid WGPK shader stage code {stage_code} at entry {idx} (expected 1..3)")
                end = offset + length
                if end > limit:
                    raise ValueError(
                        f"WGPK entry {idx} payload [{offset}..+{length}] overflows u64"
                    )
                if offset < data_start:
                    raise ValueError(
                        f"WGPK entry {idx} payload offset {offset} overlaps header/TOC (data_start={data_start})"
                    )
                if end > total_len:
                    raise ValueError(
                        f"WGPK entry {idx} payload [{offset}..+{length}] exceeds pack bounds ({total_len} bytes)"
                    )
                if hash_int in seen_hashes:
                    raise ValueError(
                        f"WGPK pack contains duplicate shader hash 0x{hash_int:016x} "
                        f"at entries {seen_hashes[hash_int]} and {idx}"
                    )
                seen_hashes[hash_int] = idx
                if length > 0:
                    append_span((offset, end, idx))
                append_entry({
                    "hash": f"0x{hash_int:016x}",
                    "stage": stage,
                    "offset": offset,
                    "length": length,
                })
                idx += 1
        else:
            for hash_int, stage_code, _reserved, offset, length in WGPK_ENTRY_STRUCT.iter_unpack(chunk_view):
                if _reserved != b"\0\0\0":
                    raise ValueError(f"non-zero reserved bytes at WGPK entry {idx}")
                stage = stage_get(stage_code)
                if stage is None:
                    raise ValueError(f"invalid WGPK shader stage code {stage_code} at entry {idx} (expected 1..3)")
                end = offset + length
                if end > limit:
                    raise ValueError(
                        f"WGPK entry {idx} payload [{offset}..+{length}] overflows u32"
                    )
                if offset < data_start:
                    raise ValueError(
                        f"WGPK entry {idx} payload offset {offset} overlaps header/TOC (data_start={data_start})"
                    )
                if end > total_len:
                    raise ValueError(
                        f"WGPK entry {idx} payload [{offset}..+{length}] exceeds pack bounds ({total_len} bytes)"
                    )
                if hash_int in seen_hashes:
                    raise ValueError(
                        f"WGPK pack contains duplicate shader hash 0x{hash_int:016x} "
                        f"at entries {seen_hashes[hash_int]} and {idx}"
                    )
                seen_hashes[hash_int] = idx
                if length > 0:
                    append_span((offset, end, idx))
                append_entry({
                    "hash": f"0x{hash_int:016x}",
                    "stage": stage,
                    "offset": offset,
                    "length": length,
                })
                idx += 1
        self._idx = idx

    def finalize(self) -> list[dict[str, Any]]:
        spans = self._spans
        n_spans = len(spans)
        if n_spans > 1:
            # Entries were appended in increasing idx order, so native tuple sort
            # matches stable sort on (offset, end) while running entirely in C.
            spans.sort()
            prev_start, prev_end, prev_idx = spans[0]
            for i in range(1, n_spans):
                curr_start, curr_end, curr_idx = spans[i]
                if curr_start < prev_end:
                    raise ValueError(
                        f"WGPK entry {prev_idx} payload [{prev_start}..{prev_end}) "
                        f"overlaps entry {curr_idx} payload [{curr_start}..{curr_end})"
                    )
                prev_start, prev_end, prev_idx = curr_start, curr_end, curr_idx
        return self.entries


def _build_pack_meta(*, version: int, total_len: int) -> dict[str, Any]:
    return {
        "pack_version": version,
        "pack_bytes": total_len,
        "toc_entry_bytes": _wgpk_entry_bytes(version),
        "is_wgpk_v2": version == WGPK_VERSION_V2,
    }


def _parse_wgpk_toc_entries(
    toc_bytes: bytes | bytearray | memoryview,
    *,
    version: int = WGPK_VERSION,
    entry_count: int,
    data_start: int,
    total_len: int,
    chunk_entries: int = WGPK_TOC_CHUNK_ENTRIES,
) -> list[dict[str, Any]]:
    """Decode and bounds-check all WGPK TOC records (v1: 20-byte, v2: 24-byte with a u64 offset)."""
    if chunk_entries < 1:
        raise ValueError("chunk_entries must be >= 1")
    validator = _WgpkTocValidator(
        version=version,
        entry_count=entry_count,
        data_start=data_start,
        total_len=total_len,
    )
    view = memoryview(toc_bytes)
    entry_bytes = _wgpk_entry_bytes(version)
    pos = 0
    remaining = entry_count
    while remaining > 0:
        batch = min(chunk_entries, remaining)
        byte_len = batch * entry_bytes
        validator.feed_chunk(view[pos : pos + byte_len], batch)
        pos += byte_len
        remaining -= batch
    return validator.finalize()


def parse_wgpk_toc_bytes_with_meta(
    data: bytes | bytearray | memoryview,
    *,
    chunk_entries: int = WGPK_TOC_CHUNK_ENTRIES,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse and bounds-check a WGPK v1/v2 header and TOC from an in-memory buffer, returning (entries, meta)."""
    view = memoryview(data)
    total_len = len(view)
    version, entry_count, data_start = _validate_wgpk_header(view, total_len)
    entries = _parse_wgpk_toc_entries(
        view[WGPK_HEADER_BYTES:data_start],
        version=version,
        entry_count=entry_count,
        data_start=data_start,
        total_len=total_len,
        chunk_entries=chunk_entries,
    )
    return entries, _build_pack_meta(version=version, total_len=total_len)


def parse_wgpk_toc_bytes(data: bytes | bytearray | memoryview) -> list[dict[str, Any]]:
    """Parse and bounds-check a WGPK v1/v2 header and TOC from an in-memory buffer."""
    entries, _meta = parse_wgpk_toc_bytes_with_meta(data)
    return entries


def load_wgpk_toc_stream(
    stream: BinaryIO,
    *,
    label: str = "<stream>",
    chunk_entries: int = WGPK_TOC_CHUNK_ENTRIES,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stream-validate a WGPK v1/v2 header and TOC in bounded chunks without reading WGSL payloads."""
    if chunk_entries < 1:
        raise ValueError("chunk_entries must be >= 1")
    safe_label = _sanitize_path_label(label)
    try:
        stream.seek(0, 2)
        total_len = stream.tell()
        if total_len < WGPK_HEADER_BYTES:
            raise ValueError(
                f"WGPK pack truncated: {total_len} bytes (minimum header size: {WGPK_HEADER_BYTES})"
            )
        stream.seek(0)
        header = _read_exact(stream, WGPK_HEADER_BYTES)
        version, entry_count, data_start = _validate_wgpk_header(header, total_len)
        entry_bytes = _wgpk_entry_bytes(version)
        table_bytes = data_start - WGPK_HEADER_BYTES
        validator = _WgpkTocValidator(
            version=version,
            entry_count=entry_count,
            data_start=data_start,
            total_len=total_len,
        )
        remaining = entry_count
        bytes_read = 0
        if remaining > 0:
            buf = bytearray(min(chunk_entries, remaining) * entry_bytes)
            buf_view = memoryview(buf)
            while remaining > 0:
                batch = min(chunk_entries, remaining)
                want_bytes = batch * entry_bytes
                target_view = buf_view[:want_bytes]
                got_bytes = _read_exact_into(stream, target_view)
                if got_bytes < want_bytes:
                    raise ValueError(
                        f"WGPK pack truncated while reading TOC: got {bytes_read + got_bytes} of {table_bytes} bytes"
                    )
                validator.feed_chunk(target_view, batch)
                bytes_read += got_bytes
                remaining -= batch
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise ValueError(f"failed to read WGPK pack {safe_label}: {reason}") from None
    return validator.finalize(), _build_pack_meta(version=version, total_len=total_len)


def load_wgpk_toc_with_meta(
    path: Path,
    *,
    chunk_entries: int = WGPK_TOC_CHUNK_ENTRIES,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stream-read and validate a WGPK v1/v2 header and TOC from disk without loading WGSL payloads."""
    label = _sanitize_path_label(path)
    if not path.exists():
        raise ValueError(f"WGPK pack {label} does not exist")
    if path.is_dir():
        raise ValueError(f"WGPK pack {label} is a directory")
    try:
        with path.open("rb") as f:
            return load_wgpk_toc_stream(f, label=label, chunk_entries=chunk_entries)
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise ValueError(f"failed to read WGPK pack {label}: {reason}") from None


def load_wgpk_toc(path: Path) -> list[dict[str, Any]]:
    """Read and validate a WGPK v1/v2 header and TOC from disk without loading WGSL payloads."""
    entries, _meta = load_wgpk_toc_with_meta(path)
    return entries


def verify_sidecar_against_pack(
    pack_entries: list[dict[str, Any]],
    stages: dict[str, Any],
    *,
    pack_label: str | Path = "<pack>",
    max_samples: int = DEFAULT_MAX_SAMPLE_HASHES,
    pack_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Cross-check reflection sidecar stage hashes against a parsed WGPK v1/v2 TOC."""
    safe_pack_label = _sanitize_path_label(pack_label)
    if pack_meta is not None:
        pack_version = int(pack_meta["pack_version"])
        pack_bytes = int(pack_meta["pack_bytes"])
        toc_entry_bytes = int(pack_meta["toc_entry_bytes"])
        is_wgpk_v2 = bool(pack_meta["is_wgpk_v2"])
    else:
        inferred_v2 = any(
            (int(e.get("offset", 0)) > WGPK_U32_MAX)
            or (int(e.get("offset", 0)) + int(e.get("length", 0)) > WGPK_U32_MAX)
            for e in pack_entries
        )
        pack_version = WGPK_VERSION_V2 if inferred_v2 else WGPK_VERSION
        toc_entry_bytes = _wgpk_entry_bytes(pack_version)
        is_wgpk_v2 = pack_version == WGPK_VERSION_V2
        min_pack_bytes = WGPK_HEADER_BYTES + len(pack_entries) * toc_entry_bytes
        max_end = max(
            (int(e.get("offset", 0)) + int(e.get("length", 0)) for e in pack_entries),
            default=0,
        )
        pack_bytes = max(min_pack_bytes, max_end)

    pack_by_hash: dict[str, str] = {}
    pack_by_stage: dict[str, int] = {stage: 0 for stage in STAGES}
    for entry in pack_entries:
        h = entry["hash"]
        stage = entry["stage"]
        pack_by_hash[h] = stage
        if stage in pack_by_stage:
            pack_by_stage[stage] += 1

    reflection_by_hash: dict[str, str | None] = {}
    reflection_obj_by_hash: dict[str, Any] = {}
    for raw_key, stage_obj in stages.items():
        norm_key = _normalize_hash_key(raw_key)
        stage_val = stage_obj.get("stage") if isinstance(stage_obj, dict) else None
        reflection_by_hash[norm_key] = stage_val if isinstance(stage_val, str) else None
        reflection_obj_by_hash[norm_key] = stage_obj

    pack_keys = pack_by_hash.keys()
    reflection_keys = reflection_by_hash.keys()

    matched_keys = pack_keys & reflection_keys
    missing_keys = pack_keys - reflection_keys
    extra_keys = reflection_keys - pack_keys

    missing_by_stage: dict[str, int] = {stage: 0 for stage in STAGES}
    for key in missing_keys:
        stage = pack_by_hash[key]
        if stage in missing_by_stage:
            missing_by_stage[stage] += 1

    mismatch_keys: list[str] = []
    unresolved_matched_stages = 0
    for key in matched_keys:
        refl_stage = reflection_by_hash[key]
        if refl_stage is not None and refl_stage != pack_by_hash[key]:
            mismatch_keys.append(key)
        if _unresolved_count(reflection_obj_by_hash[key]) > 0:
            unresolved_matched_stages += 1
    stage_mismatches = len(mismatch_keys)

    pack_entry_count = len(pack_entries)
    reflection_stage_count = len(stages)
    matched_count = len(matched_keys)
    coverage_pct = round((matched_count * 100.0) / pack_entry_count, 2) if pack_entry_count > 0 else 0.0

    return {
        "pack_label": safe_pack_label,
        "pack_version": pack_version,
        "pack_bytes": pack_bytes,
        "toc_entry_bytes": toc_entry_bytes,
        "is_wgpk_v2": is_wgpk_v2,
        "pack_entry_count": pack_entry_count,
        "reflection_stage_count": reflection_stage_count,
        "matched_hashes": matched_count,
        "missing_reflection_hashes": {
            "count": len(missing_keys),
            "samples": _sample_smallest_hashes(missing_keys, max_samples=max_samples),
        },
        "extra_reflection_hashes": {
            "count": len(extra_keys),
            "samples": _sample_smallest_hashes(extra_keys, max_samples=max_samples),
        },
        "coverage_pct": coverage_pct,
        "pack_by_stage": pack_by_stage,
        "missing_by_stage": missing_by_stage,
        "stage_mismatches": stage_mismatches,
        "stage_mismatch_samples": _sample_smallest_hashes(mismatch_keys, max_samples=max_samples),
        "gap_counts": {
            "missing_reflection": len(missing_keys),
            "stage_mismatches": stage_mismatches,
            "extra_reflection": len(extra_keys),
            "unresolved_matched_stages": unresolved_matched_stages,
        },
    }


def _load_sidecar_doc(path: Path, *, label: str, allow_missing: bool) -> tuple[int | None, dict[str, Any]]:
    """Load and validate a v1/v2/v3 sidecar JSON file, returning (version, stages)."""
    if not path.exists():
        if allow_missing:
            return None, {}
        raise ValueError(f"{label} file does not exist")
    if path.is_dir():
        raise ValueError(f"{label} path is a directory")
    try:
        with path.open(encoding="utf-8-sig") as f:
            doc = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {label}: {exc.msg}") from exc
    if not isinstance(doc, dict):
        raise ValueError(f"{label} must be a JSON object")
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"{label} schema must be {SCHEMA!r}, got {_sanitize_label(doc.get('schema'), fallback='<invalid>')!r}")
    version = doc.get("version")
    if type(version) is not int or version not in SUPPORTED_VERSIONS:
        raise ValueError(f"{label} version must be in {SUPPORTED_VERSIONS}, got {version!r}")
    stages = doc.get("stages")
    if not isinstance(stages, dict):
        raise ValueError(f"{label} 'stages' must be an object")
    valid_stages = frozenset(STAGES)
    validated: dict[str, Any] = {}
    for k, v in stages.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"{label} stage keys must be non-empty strings")
        if not isinstance(v, dict):
            raise ValueError(f"{label} stage {_sanitize_hash(k)!r} must be an object")
        stage_val = v.get("stage")
        if stage_val not in valid_stages:
            raise ValueError(
                f"{label} stage {_sanitize_hash(k)!r} has invalid stage "
                f"{_sanitize_label(stage_val, fallback='<invalid>')!r}"
            )
        if "rt_arena" in v and not isinstance(v["rt_arena"], bool):
            raise ValueError(f"{label} stage {_sanitize_hash(k)!r} has malformed rt_arena flag")
        if "rect_list_expanded" in v:
            rect_flag = v["rect_list_expanded"]
            if not isinstance(rect_flag, bool) or (rect_flag is True and stage_val != "vertex"):
                raise ValueError(f"{label} stage {_sanitize_hash(k)!r} has malformed rect_list_expanded flag")
        bindings = v.get("bindings")
        if not isinstance(bindings, list):
            raise ValueError(f"{label} stage {_sanitize_hash(k)!r} must have a 'bindings' list")
        has_ro_pack_binding = False
        has_st_spill_binding = False
        for b in bindings:
            if not isinstance(b, dict):
                raise ValueError(f"{label} stage {_sanitize_hash(k)!r} binding must be an object")
            source = b.get("source")
            if not isinstance(source, dict):
                raise ValueError(f"{label} stage {_sanitize_hash(k)!r} binding has missing or malformed source")
            source_err = _validate_binding_source(
                source,
                kind=b.get("kind"),
                group=b.get("group", 0),
                binding=b.get("binding"),
                sidecar_version=version,
            )
            if source_err:
                raise ValueError(f"{label} stage {_sanitize_hash(k)!r} has {source_err}")
            if "rt_arena" in source:
                raw_k = b.get("kind")
                if raw_k is not None:
                    mapped_k = KIND_MAP.get(raw_k) if type(raw_k) is str else KIND_MAP.get(str(raw_k))
                    if mapped_k is None:
                        raise ValueError(
                            f"{label} stage {_sanitize_hash(k)!r} has unknown binding kind "
                            f"{_sanitize_label(raw_k, fallback='<invalid>')!r}"
                        )
            if "ro_pack" in source:
                if has_ro_pack_binding:
                    raise ValueError(f"{label} stage {_sanitize_hash(k)!r} has malformed ro_pack source")
                has_ro_pack_binding = True
            if "st_spill" in source:
                if has_st_spill_binding:
                    raise ValueError(f"{label} stage {_sanitize_hash(k)!r} has malformed st_spill source")
                has_st_spill_binding = True
        has_ro_pack_table = False
        if "ro_pack" in v and v["ro_pack"] is not None:
            norm_rp, rp_err = _normalize_ro_pack(v["ro_pack"], sidecar_version=version)
            if rp_err:
                raise ValueError(f"{label} stage {_sanitize_hash(k)!r} has {rp_err}")
            has_ro_pack_table = norm_rp is not None
        if has_ro_pack_binding and not has_ro_pack_table:
            raise ValueError(f"{label} stage {_sanitize_hash(k)!r} has ro_pack binding without ro_pack table")
        if has_ro_pack_table and not has_ro_pack_binding:
            raise ValueError(f"{label} stage {_sanitize_hash(k)!r} has ro_pack table without ro_pack binding")
        has_st_spill_table = False
        if "st_spill" in v and v["st_spill"] is not None:
            norm_sp, sp_err = _normalize_st_spill(v["st_spill"], sidecar_version=version)
            if sp_err:
                raise ValueError(f"{label} stage {_sanitize_hash(k)!r} has {sp_err}")
            has_st_spill_table = norm_sp is not None
        if has_st_spill_binding and not has_st_spill_table:
            raise ValueError(f"{label} stage {_sanitize_hash(k)!r} has st_spill binding without st_spill table")
        if has_st_spill_table and not has_st_spill_binding:
            raise ValueError(f"{label} stage {_sanitize_hash(k)!r} has st_spill table without st_spill binding")
        if "mesh_output" in v:
            if stage_val != "compute" or not mesh_output_ok(v["mesh_output"]):
                raise ValueError(f"{label} stage {_sanitize_hash(k)!r} has malformed mesh_output")
        if "vs_outputs" in v and v["vs_outputs"] is not None:
            vs_outputs = _normalize_stage_params(v["vs_outputs"])
            if vs_outputs is None or (vs_outputs and stage_val != "vertex"):
                raise ValueError(f"{label} stage {_sanitize_hash(k)!r} has malformed vs_outputs")
        if "ps_inputs" in v and v["ps_inputs"] is not None:
            ps_inputs = _normalize_stage_params(v["ps_inputs"])
            if ps_inputs is None or (ps_inputs and stage_val != "fragment"):
                raise ValueError(f"{label} stage {_sanitize_hash(k)!r} has malformed ps_inputs")
        if "address_sources" in v and v["address_sources"] is not None:
            if _normalize_address_sources(v["address_sources"]) is None:
                raise ValueError(f"{label} stage {_sanitize_hash(k)!r} has malformed address_sources")
        if v.get("sbuf_strides") is not None and normalize_sbuf_strides(v["sbuf_strides"]) is None:
            raise ValueError(f"{label} stage {_sanitize_hash(k)!r} has malformed sbuf_strides")
        validated[k] = v
    return version, validated


def _load_sidecar(path: Path, *, label: str, allow_missing: bool) -> dict[str, Any]:
    """Load and validate a v1/v2/v3 sidecar JSON file."""
    _version, stages = _load_sidecar_doc(path, label=label, allow_missing=allow_missing)
    return stages


def load_existing_sidecar(path: Path) -> dict[str, Any]:
    """Load and validate an existing v1/v2/v3 sidecar JSON; returns {} if the file does not exist."""
    return _load_sidecar(path, label="existing sidecar", allow_missing=True)


def load_baseline_sidecar(path: Path) -> dict[str, Any]:
    """Load and validate a baseline v1/v2/v3 sidecar JSON; raises ValueError if missing or invalid."""
    return _load_sidecar(path, label="baseline sidecar", allow_missing=False)


def _is_vertex_index_stage(stage_obj: dict[str, Any]) -> bool:
    """Return True when a vertex stage uses vertex_index (no vertex attribute inputs)."""
    if stage_obj.get("stage") != "vertex":
        return False
    raw_mode = stage_obj.get("vertex_input_mode")
    if isinstance(raw_mode, str) and raw_mode.strip():
        return raw_mode.strip().lower() == "vertex_index"
    inputs = stage_obj.get("vertex_inputs")
    return not isinstance(inputs, list) or len(inputs) == 0


def _unresolved_reason_label(source: dict[str, Any]) -> str:
    mark = source.get("unresolved")
    if mark is True:
        return "unspecified"
    return _sanitize_label(mark, fallback="<redacted>")


def _sort_count_map(counts: dict[str, int]) -> dict[str, int]:
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def summarize_stages(stages: dict[str, Any]) -> dict[str, Any]:
    """Compute sanitized breakdown telemetry for a sidecar's stages map."""
    by_stage: dict[str, int] = {stage: 0 for stage in STAGES}
    inline_sampler_stages = 0
    inline_sampler_bindings = 0
    resource_heap_stages = 0
    resource_heap_bindings = 0
    cbv_indexed_heap_stages = 0
    cbv_indexed_heap_bindings = 0
    lane_indexed_heap_stages = 0
    lane_indexed_heap_bindings = 0
    root_descriptor_table_offset_stages = 0
    root_descriptor_table_offset_bindings = 0
    rt_arena_stages = 0
    rt_arena_bindings = 0
    ro_pack_stages = 0
    ro_pack_entries = 0
    st_spill_stages = 0
    st_spill_entries = 0
    rect_list_expanded_stages = 0
    vertex_index_stages = 0
    mesh_output_stages = 0
    unresolved_stages = 0
    unresolved_bindings = 0
    unresolved_by_kind_raw: dict[str, int] = {}
    unresolved_by_reason_raw: dict[str, int] = {}

    for stage_obj in stages.values():
        if not isinstance(stage_obj, dict):
            continue
        stage = stage_obj.get("stage")
        if stage in by_stage:
            by_stage[stage] += 1

        has_inline_sampler = False
        has_resource_heap = False
        has_cbv_indexed_heap = False
        has_lane_indexed_heap = False
        has_root_descriptor_table_offset = False
        has_rt_arena = stage_obj.get("rt_arena") is True
        has_unresolved = False
        bindings = stage_obj.get("bindings")
        if isinstance(bindings, list):
            for binding in bindings:
                if not isinstance(binding, dict):
                    continue
                source = binding.get("source")
                if not isinstance(source, dict):
                    continue
                if "inline_sampler" in source:
                    inline_sampler_bindings += 1
                    has_inline_sampler = True
                if "resource_heap" in source:
                    resource_heap_bindings += 1
                    has_resource_heap = True
                if "cbv_indexed_resource_heap" in source or "cbv_indexed_sampler_heap" in source:
                    cbv_indexed_heap_bindings += 1
                    has_cbv_indexed_heap = True
                if "lane_indexed_resource_heap" in source or "lane_indexed_sampler_heap" in source:
                    lane_indexed_heap_bindings += 1
                    has_lane_indexed_heap = True
                if source.get("root_descriptor") is True and "table_byte_offset" in source:
                    root_descriptor_table_offset_bindings += 1
                    has_root_descriptor_table_offset = True
                if source.get("rt_arena") is True:
                    rt_arena_bindings += 1
                    has_rt_arena = True
                if "unresolved" in source:
                    unresolved_bindings += 1
                    has_unresolved = True
                    raw_kind = binding.get("kind")
                    mapped_kind = KIND_MAP.get(raw_kind) if isinstance(raw_kind, str) else None
                    kind_label = mapped_kind if mapped_kind is not None else _sanitize_label(raw_kind, fallback="unknown")
                    unresolved_by_kind_raw[kind_label] = unresolved_by_kind_raw.get(kind_label, 0) + 1
                    reason_label = _unresolved_reason_label(source)
                    unresolved_by_reason_raw[reason_label] = unresolved_by_reason_raw.get(reason_label, 0) + 1

        ro_pack = stage_obj.get("ro_pack")
        if isinstance(ro_pack, dict) and isinstance(ro_pack.get("entries"), list) and ro_pack["entries"]:
            ro_pack_stages += 1
            ro_pack_entries += len(ro_pack["entries"])
            for rp_entry in ro_pack["entries"]:
                if not isinstance(rp_entry, dict):
                    continue
                source = rp_entry.get("source")
                if not isinstance(source, dict):
                    continue
                if "resource_heap" in source:
                    resource_heap_bindings += 1
                    has_resource_heap = True
                if "cbv_indexed_resource_heap" in source:
                    cbv_indexed_heap_bindings += 1
                    has_cbv_indexed_heap = True
                if "lane_indexed_resource_heap" in source:
                    lane_indexed_heap_bindings += 1
                    has_lane_indexed_heap = True
                if source.get("root_descriptor") is True and "table_byte_offset" in source:
                    root_descriptor_table_offset_bindings += 1
                    has_root_descriptor_table_offset = True
                if "unresolved" in source:
                    unresolved_bindings += 1
                    has_unresolved = True
                    raw_kind = rp_entry.get("kind")
                    mapped_kind = KIND_MAP.get(raw_kind) if isinstance(raw_kind, str) else None
                    kind_label = mapped_kind if mapped_kind is not None else _sanitize_label(raw_kind, fallback="unknown")
                    unresolved_by_kind_raw[kind_label] = unresolved_by_kind_raw.get(kind_label, 0) + 1
                    reason_label = _unresolved_reason_label(source)
                    unresolved_by_reason_raw[reason_label] = unresolved_by_reason_raw.get(reason_label, 0) + 1

        st_spill = stage_obj.get("st_spill")
        if isinstance(st_spill, dict) and isinstance(st_spill.get("entries"), list) and st_spill["entries"]:
            st_spill_stages += 1
            st_spill_entries += len(st_spill["entries"])
            for sp_entry in st_spill["entries"]:
                if not isinstance(sp_entry, dict):
                    continue
                source = sp_entry.get("source")
                if not isinstance(source, dict):
                    continue
                if "resource_heap" in source:
                    resource_heap_bindings += 1
                    has_resource_heap = True
                if "cbv_indexed_resource_heap" in source:
                    cbv_indexed_heap_bindings += 1
                    has_cbv_indexed_heap = True
                if "lane_indexed_resource_heap" in source:
                    lane_indexed_heap_bindings += 1
                    has_lane_indexed_heap = True
                if source.get("root_descriptor") is True and "table_byte_offset" in source:
                    root_descriptor_table_offset_bindings += 1
                    has_root_descriptor_table_offset = True

        if has_inline_sampler:
            inline_sampler_stages += 1
        if has_resource_heap:
            resource_heap_stages += 1
        if has_cbv_indexed_heap:
            cbv_indexed_heap_stages += 1
        if has_lane_indexed_heap:
            lane_indexed_heap_stages += 1
        if has_root_descriptor_table_offset:
            root_descriptor_table_offset_stages += 1
        if has_rt_arena:
            rt_arena_stages += 1
        if has_unresolved:
            unresolved_stages += 1
        if stage_obj.get("rect_list_expanded") is True:
            rect_list_expanded_stages += 1
        if _is_vertex_index_stage(stage_obj):
            vertex_index_stages += 1
        if stage == "compute" and isinstance(stage_obj.get("mesh_output"), dict):
            mesh_output_stages += 1

    return {
        "by_stage": by_stage,
        "inline_sampler_stages": inline_sampler_stages,
        "inline_sampler_bindings": inline_sampler_bindings,
        "resource_heap_stages": resource_heap_stages,
        "resource_heap_bindings": resource_heap_bindings,
        "cbv_indexed_heap_stages": cbv_indexed_heap_stages,
        "cbv_indexed_heap_bindings": cbv_indexed_heap_bindings,
        "lane_indexed_heap_stages": lane_indexed_heap_stages,
        "lane_indexed_heap_bindings": lane_indexed_heap_bindings,
        "root_descriptor_table_offset_stages": root_descriptor_table_offset_stages,
        "root_descriptor_table_offset_bindings": root_descriptor_table_offset_bindings,
        "rt_arena_stages": rt_arena_stages,
        "rt_arena_bindings": rt_arena_bindings,
        "ro_pack_stages": ro_pack_stages,
        "ro_pack_entries": ro_pack_entries,
        "st_spill_stages": st_spill_stages,
        "st_spill_entries": st_spill_entries,
        "rect_list_expanded_stages": rect_list_expanded_stages,
        "vertex_index_stages": vertex_index_stages,
        "mesh_output_stages": mesh_output_stages,
        "unresolved_stages": unresolved_stages,
        "unresolved_bindings": unresolved_bindings,
        "unresolved_by_kind": _sort_count_map(unresolved_by_kind_raw),
        "unresolved_by_reason": _sort_count_map(unresolved_by_reason_raw),
    }


def _build_skipped_by_cause(skipped: dict[str, int]) -> tuple[int, list[dict[str, Any]]]:
    sanitized_counts: dict[str, int] = {}
    for cause, count in skipped.items():
        if count <= 0:
            continue
        safe_cause = _sanitize_cause(cause)
        sanitized_counts[safe_cause] = sanitized_counts.get(safe_cause, 0) + int(count)
    total = sum(sanitized_counts.values())
    rows = [
        {
            "cause": cause,
            "count": count,
            "pct_of_skipped": round((count * 100.0) / total, 2) if total > 0 else 0.0,
        }
        for cause, count in sorted(sanitized_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return total, rows


def build_gap_breakdown(
    skipped: dict[str, int],
    stage_summary: dict[str, Any],
    *,
    pack_verification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a deterministic, sanitized, actionable per-cause gap breakdown."""
    skipped_total, skipped_by_cause = _build_skipped_by_cause(skipped)
    breakdown: dict[str, Any] = {
        "skipped_total": skipped_total,
        "skipped_by_cause": skipped_by_cause,
        "unresolved_stages": int(stage_summary.get("unresolved_stages", 0)),
        "unresolved_bindings": int(stage_summary.get("unresolved_bindings", 0)),
        "unresolved_by_kind": dict(stage_summary.get("unresolved_by_kind", {})),
        "unresolved_by_reason": dict(stage_summary.get("unresolved_by_reason", {})),
    }
    if pack_verification is not None:
        breakdown["pack_missing_stages"] = int(pack_verification["missing_reflection_hashes"]["count"])
        breakdown["pack_missing_by_stage"] = dict(pack_verification["missing_by_stage"])
        breakdown["pack_stage_mismatches"] = int(pack_verification["stage_mismatches"])
        breakdown["pack_extra_stages"] = int(pack_verification["extra_reflection_hashes"]["count"])
        breakdown["pack_coverage_pct"] = float(pack_verification["coverage_pct"])
    return breakdown


def _stage_canonical_json(stage_obj: dict[str, Any]) -> str:
    return json.dumps(stage_obj, sort_keys=True, separators=(",", ":"))


def _json_equal(a: Any, b: Any) -> bool:
    """Exact structural equality matching canonical sorted JSON without serialization overhead."""
    ta = type(a)
    if ta is not type(b):
        return False
    if a is b:
        if ta is float:
            return not math.isnan(a)
        return True
    if ta is dict:
        if len(a) != len(b):
            return False
        for k, va in a.items():
            if k not in b or not _json_equal(va, b[k]):
                return False
        return True
    if ta is list:
        if len(a) != len(b):
            return False
        for xa, xb in zip(a, b):
            if not _json_equal(xa, xb):
                return False
        return True
    if ta is float:
        return a == b and math.copysign(1.0, a) == math.copysign(1.0, b)
    if ta in (str, int, bool, type(None)):
        return a == b
    return _stage_canonical_json(a) == _stage_canonical_json(b)


def _sample_hashes(keys: Iterable[str], *, max_samples: int = DEFAULT_MAX_SAMPLE_HASHES) -> list[str]:
    if max_samples <= 0:
        return []
    seen: set[str] = set()
    samples: list[str] = []
    for key in keys:
        safe_hash = _sanitize_hash(key)
        if safe_hash not in seen:
            seen.add(safe_hash)
            samples.append(safe_hash)
            if len(samples) >= max_samples:
                break
    return samples


def _sample_smallest_hashes(
    keys: Iterable[str],
    *,
    max_samples: int = DEFAULT_MAX_SAMPLE_HASHES,
) -> list[str]:
    """Return up to `max_samples` deduplicated sanitized hashes in ascending key order in O(N)."""
    if max_samples <= 0:
        return []
    if not isinstance(keys, (set, frozenset, list, tuple)):
        keys = list(keys)
    n = len(keys)
    if n == 0:
        return []
    if n <= 256:
        return _sample_hashes(sorted(keys), max_samples=max_samples)
    candidates = heapq.nsmallest(max_samples, keys)
    samples = _sample_hashes(candidates, max_samples=max_samples)
    if len(samples) >= min(max_samples, n):
        return samples
    # Duplicate sanitized values (e.g. multiple hostile keys mapping to <redacted>): exact fallback.
    return _sample_hashes(sorted(keys), max_samples=max_samples)


def diff_sidecars(
    baseline_stages: dict[str, Any],
    current_stages: dict[str, Any],
    *,
    max_samples: int = DEFAULT_MAX_SAMPLE_HASHES,
) -> dict[str, Any]:
    """Compare baseline and current sidecar stage maps and return a sanitized diff summary."""
    baseline_keys = baseline_stages.keys()
    current_keys = current_stages.keys()
    added_keys = current_keys - baseline_keys
    removed_keys = baseline_keys - current_keys
    common_keys = baseline_keys & current_keys

    changed_keys: list[str] = []
    unchanged_count = 0
    for key in common_keys:
        if _json_equal(baseline_stages[key], current_stages[key]):
            unchanged_count += 1
        else:
            changed_keys.append(key)

    added_by_stage: dict[str, int] = {stage: 0 for stage in STAGES}
    for key in added_keys:
        stage = current_stages[key].get("stage")
        if stage in added_by_stage:
            added_by_stage[stage] += 1

    removed_by_stage: dict[str, int] = {stage: 0 for stage in STAGES}
    for key in removed_keys:
        stage = baseline_stages[key].get("stage")
        if stage in removed_by_stage:
            removed_by_stage[stage] += 1

    baseline_count = len(baseline_stages)
    current_count = len(current_stages)
    return {
        "baseline_stages": baseline_count,
        "current_stages": current_count,
        "net_delta": current_count - baseline_count,
        "added_count": len(added_keys),
        "removed_count": len(removed_keys),
        "changed_count": len(changed_keys),
        "unchanged_count": unchanged_count,
        "added_by_stage": added_by_stage,
        "removed_by_stage": removed_by_stage,
        "added_sample_hashes": _sample_smallest_hashes(added_keys, max_samples=max_samples),
        "removed_sample_hashes": _sample_smallest_hashes(removed_keys, max_samples=max_samples),
        "changed_sample_hashes": _sample_smallest_hashes(changed_keys, max_samples=max_samples),
    }


def _unresolved_count(stage_obj: Any) -> int:
    if not isinstance(stage_obj, dict):
        return 0
    bindings = stage_obj.get("bindings", [])
    count = sum(1 for b in bindings if isinstance(b, dict) and is_unresolved_source(b.get("source")))
    ro_pack = stage_obj.get("ro_pack")
    if isinstance(ro_pack, dict) and isinstance(ro_pack.get("entries"), list):
        count += sum(1 for e in ro_pack["entries"] if isinstance(e, dict) and is_unresolved_source(e.get("source")))
    return count


def default_interstage_path(out_path: Path) -> Path:
    """Derive `<pack>.interstage.json` sibling path from `<pack>.reflect.json` (or `<out>`)."""
    name = out_path.name
    lower = name.lower()
    if lower.endswith(".reflect.json"):
        stem = name[: -len(".reflect.json")]
    elif lower.endswith(".json"):
        stem = name[: -len(".json")]
    else:
        stem = name
    return out_path.with_name(f"{stem}.interstage.json")


def build_interstage_sidecar(sidecar_doc: dict[str, Any]) -> dict[str, Any]:
    """Extract a compact `playgta6-stage-reflection` v3 document with only FSSM interstage stages.

    Keeps only vertex stages with non-empty `vs_outputs` and fragment stages with non-empty
    `ps_inputs`, stripping bindings/sources/vertex_inputs so workers can load ~20-40 KiB
    instead of parsing an 80+ MiB full `.reflect.json` sidecar (#2085).
    """
    if not isinstance(sidecar_doc, dict):
        raise ValueError("sidecar_doc must be a dict")
    if "schema" in sidecar_doc and sidecar_doc["schema"] != SCHEMA:
        raise ValueError(
            f"sidecar_doc schema must be {SCHEMA!r}, "
            f"got {_sanitize_label(sidecar_doc.get('schema'), fallback='<invalid>')!r}"
        )
    stages = sidecar_doc.get("stages")
    if not isinstance(stages, dict):
        raise ValueError("sidecar_doc 'stages' must be an object")

    compact_stages: dict[str, Any] = {}
    for key, stage_obj in stages.items():
        if not isinstance(key, str) or not key or not isinstance(stage_obj, dict):
            continue
        stage = stage_name(str(stage_obj.get("stage", "")))
        if stage == "vertex":
            raw_vs = stage_obj.get("vs_outputs")
            if raw_vs is None:
                continue
            vs_outputs = _normalize_stage_params(raw_vs)
            if vs_outputs:
                compact_stages[key] = {
                    "stage": "vertex",
                    "bindings": [],
                    "vs_outputs": vs_outputs,
                }
        elif stage == "fragment":
            raw_ps = stage_obj.get("ps_inputs")
            if raw_ps is None:
                continue
            ps_inputs = _normalize_stage_params(raw_ps)
            if ps_inputs:
                compact_stages[key] = {
                    "stage": "fragment",
                    "bindings": [],
                    "ps_inputs": ps_inputs,
                }

    return {
        "schema": SCHEMA,
        "version": VERSION_UNRESOLVED,
        "stages": compact_stages,
    }


def _stage_version_flags(stage_obj: dict[str, Any]) -> tuple[bool, bool, int]:
    """Return `(has_v2_root_tbo, has_v3_unresolved, unresolved_count)` across direct bindings,
    `ro_pack.entries`, and `st_spill.entries`."""
    has_v2 = False
    unres = 0
    for src in _iter_stage_entry_sources(stage_obj):
        if is_unresolved_source(src):
            unres += 1
        elif not has_v2 and src.get("root_descriptor") is True and "table_byte_offset" in src:
            has_v2 = True
    return has_v2, unres > 0, unres


def build(
    docs: list[Any],
    existing_stages: dict[str, Any] | None = None,
    *,
    unresolved: bool = False,
) -> tuple[dict[str, Any], dict[str, int]]:
    stages: dict[str, Any] = dict(existing_stages) if existing_stages else {}
    skipped: dict[str, int] = {}
    had_existing = bool(existing_stages)
    has_v2 = False
    has_v3 = False
    overwrote_existing_v2_or_v3 = False

    for doc in docs:
        for entry in entries_of(doc):
            key, stage, why = convert(entry, unresolved=unresolved)
            if stage is None:
                skipped[why] = skipped.get(why, 0) + 1
                continue
            stage_v2, stage_v3, stage_unres = _stage_version_flags(stage)
            old = stages.get(key)
            if old is not None:
                if stage_unres > 0 and _unresolved_count(old) < stage_unres:
                    continue  # never trade a fully traced entry for one with unresolved bindings
                overwrote_existing_v2_or_v3 = True
            if stage_v3:
                has_v3 = True
            elif stage_v2:
                has_v2 = True
            stages[key] = stage

    if not has_v3 and (had_existing or overwrote_existing_v2_or_v3):
        has_v3 = _stages_require_v3(stages)
    if not has_v3 and not has_v2 and (had_existing or overwrote_existing_v2_or_v3):
        has_v2 = _stages_require_v2(stages)

    if has_v3:
        out_version = VERSION_UNRESOLVED
    elif has_v2:
        out_version = VERSION_ROOT_TABLE_OFFSET
    else:
        out_version = VERSION
    return {"schema": SCHEMA, "version": out_version, "stages": stages}, skipped


def build_missing_sources_report(
    docs: list[Any],
    *,
    max_samples: int = DEFAULT_MAX_SAMPLE_HASHES,
    unresolved: bool = False,
) -> dict[str, Any]:
    """Build a sanitized summary of stages skipped for 'binding without source' and per-cause gaps."""
    total_skipped = 0
    by_stage: dict[str, int] = {stage: 0 for stage in STAGES}
    counts_by_pattern: dict[tuple[str, str, str], int] = {}
    samples_by_pattern: dict[tuple[str, str, str], list[str]] = {}
    seen_hashes_by_pattern: dict[tuple[str, str, str], set[str]] = {}
    missing_by_kind_raw: dict[str, int] = {}
    skipped_causes: dict[str, int] = {}
    unresolved_by_kind_raw: dict[str, int] = {}
    unresolved_by_reason_raw: dict[str, int] = {}

    for doc in docs:
        for entry in entries_of(doc):
            # Per-cause skip/unresolved breakdown under active conversion mode
            k_active, active_stage_obj, active_why = convert(entry, unresolved=unresolved)
            entry_had_unresolved = False
            if active_stage_obj is None:
                skipped_causes[active_why] = skipped_causes.get(active_why, 0) + 1
            else:
                for b in active_stage_obj.get("bindings", []):
                    if isinstance(b, dict) and is_unresolved_source(b.get("source")):
                        entry_had_unresolved = True
                        raw_k = b.get("kind")
                        mapped_k = KIND_MAP.get(raw_k) if isinstance(raw_k, str) else None
                        k_label = mapped_k if mapped_k is not None else _sanitize_label(raw_k, fallback="unknown")
                        unresolved_by_kind_raw[k_label] = unresolved_by_kind_raw.get(k_label, 0) + 1
                        r_label = _unresolved_reason_label(b["source"])
                        unresolved_by_reason_raw[r_label] = unresolved_by_reason_raw.get(r_label, 0) + 1
                ro_pack_obj = active_stage_obj.get("ro_pack")
                if isinstance(ro_pack_obj, dict) and isinstance(ro_pack_obj.get("entries"), list):
                    for rp_e in ro_pack_obj["entries"]:
                        if isinstance(rp_e, dict) and is_unresolved_source(rp_e.get("source")):
                            entry_had_unresolved = True
                            raw_k = rp_e.get("kind")
                            mapped_k = KIND_MAP.get(raw_k) if isinstance(raw_k, str) else None
                            k_label = mapped_k if mapped_k is not None else _sanitize_label(raw_k, fallback="unknown")
                            unresolved_by_kind_raw[k_label] = unresolved_by_kind_raw.get(k_label, 0) + 1
                            r_label = _unresolved_reason_label(rp_e["source"])
                            unresolved_by_reason_raw[r_label] = unresolved_by_reason_raw.get(r_label, 0) + 1

            # Missing-source breakdown always reflects what the translator left untraceable.
            # When unresolved=False, the active conversion result IS already convert(entry).
            if not unresolved:
                key, stage_obj, why = k_active, active_stage_obj, active_why
            elif active_stage_obj is not None and not entry_had_unresolved:
                continue
            elif active_stage_obj is None and active_why != "writable binding without source":
                continue
            else:
                key, stage_obj, why = convert(entry)

            if stage_obj is not None or why not in ("binding without source", "writable binding without source"):
                continue
            raw_stage = entry.get("stage", "")
            stage = _STAGE_NAME_MAP.get(raw_stage) if type(raw_stage) is str else _STAGE_NAME_MAP.get(str(raw_stage))
            if stage is None:
                continue
            total_skipped += 1
            by_stage[stage] += 1
            safe_hash = _sanitize_hash(key)
            for b in entry.get("bindings", []):
                if not isinstance(b, dict) or isinstance(b.get("source"), dict):
                    continue
                raw_kind = b.get("kind")
                mapped_kind = KIND_MAP.get(raw_kind) if isinstance(raw_kind, str) else None
                kind = mapped_kind if mapped_kind is not None else _sanitize_label(raw_kind, fallback="unknown")
                name = _sanitize_label(b.get("name"), fallback="")
                missing_by_kind_raw[kind] = missing_by_kind_raw.get(kind, 0) + 1
                pat = (stage, kind, name)
                counts_by_pattern[pat] = counts_by_pattern.get(pat, 0) + 1
                seen = seen_hashes_by_pattern.setdefault(pat, set())
                samples = samples_by_pattern.setdefault(pat, [])
                if safe_hash not in seen and len(samples) < max_samples:
                    seen.add(safe_hash)
                    samples.append(safe_hash)
            raw_rp = entry.get("ro_pack")
            if isinstance(raw_rp, dict) and isinstance(raw_rp.get("entries"), list):
                for rp_e in raw_rp["entries"]:
                    if not isinstance(rp_e, dict) or isinstance(rp_e.get("source"), dict):
                        continue
                    raw_kind = rp_e.get("kind")
                    mapped_kind = KIND_MAP.get(raw_kind) if isinstance(raw_kind, str) else None
                    kind = mapped_kind if mapped_kind is not None else _sanitize_label(raw_kind, fallback="unknown")
                    name = _sanitize_label(rp_e.get("name"), fallback="ro_pack")
                    missing_by_kind_raw[kind] = missing_by_kind_raw.get(kind, 0) + 1
                    pat = (stage, kind, name)
                    counts_by_pattern[pat] = counts_by_pattern.get(pat, 0) + 1
                    seen = seen_hashes_by_pattern.setdefault(pat, set())
                    samples = samples_by_pattern.setdefault(pat, [])
                    if safe_hash not in seen and len(samples) < max_samples:
                        seen.add(safe_hash)
                        samples.append(safe_hash)
            raw_sp = entry.get("st_spill")
            if isinstance(raw_sp, dict) and isinstance(raw_sp.get("entries"), list):
                for sp_e in raw_sp["entries"]:
                    if not isinstance(sp_e, dict):
                        continue
                    sp_src = sp_e.get("source")
                    if isinstance(sp_src, dict) and not is_unresolved_source(sp_src):
                        continue
                    kind = "storage_texture"
                    name = _sanitize_label(sp_e.get("name"), fallback="st_spill")
                    missing_by_kind_raw[kind] = missing_by_kind_raw.get(kind, 0) + 1
                    pat = (stage, kind, name)
                    counts_by_pattern[pat] = counts_by_pattern.get(pat, 0) + 1
                    seen = seen_hashes_by_pattern.setdefault(pat, set())
                    samples = samples_by_pattern.setdefault(pat, [])
                    if safe_hash not in seen and len(samples) < max_samples:
                        seen.add(safe_hash)
                        samples.append(safe_hash)

    top_missing_bindings = [
        {
            "stage": stage,
            "kind": kind,
            "name": name,
            "count": count,
            "sample_hashes": samples_by_pattern[(stage, kind, name)],
        }
        for (stage, kind, name), count in sorted(
            counts_by_pattern.items(),
            key=lambda kv: (-kv[1], kv[0][0], kv[0][1], kv[0][2]),
        )
    ]
    skipped_total, skipped_by_cause = _build_skipped_by_cause(skipped_causes)

    return {
        "schema": REPORT_SCHEMA,
        "version": REPORT_VERSION,
        "total_skipped_missing_source": total_skipped,
        "by_stage": by_stage,
        "missing_by_kind": _sort_count_map(missing_by_kind_raw),
        "top_missing_bindings": top_missing_bindings,
        "skipped_total": skipped_total,
        "skipped_by_cause": skipped_by_cause,
        "unresolved_by_kind": _sort_count_map(unresolved_by_kind_raw),
        "unresolved_by_reason": _sort_count_map(unresolved_by_reason_raw),
    }


def _format_gap_summary_text(gap_breakdown: dict[str, Any]) -> str:
    parts: list[str] = []
    skipped_rows = gap_breakdown.get("skipped_by_cause") or []
    if skipped_rows:
        causes = ", ".join(
            f"{row['cause']}:{row['count']} ({row['pct_of_skipped']:.1f}%)" for row in skipped_rows
        )
        parts.append(f"skipped={gap_breakdown['skipped_total']} [{causes}]")
    unres_bindings = gap_breakdown.get("unresolved_bindings", 0)
    if unres_bindings > 0:
        kinds = ", ".join(f"{k}:{v}" for k, v in (gap_breakdown.get("unresolved_by_kind") or {}).items())
        reasons = ", ".join(f"{k}:{v}" for k, v in (gap_breakdown.get("unresolved_by_reason") or {}).items())
        parts.append(
            f"unresolved={unres_bindings} ({gap_breakdown.get('unresolved_stages', 0)} stages"
            f"; kinds=[{kinds}]; reasons=[{reasons}])"
        )
    if "pack_missing_by_stage" in gap_breakdown:
        missing_total = gap_breakdown.get("pack_missing_stages", 0)
        mismatches = gap_breakdown.get("pack_stage_mismatches", 0)
        if missing_total > 0 or mismatches > 0:
            mbs = gap_breakdown["pack_missing_by_stage"]
            parts.append(
                f"pack_missing_by_stage=v:{mbs.get('vertex', 0)}/f:{mbs.get('fragment', 0)}/c:{mbs.get('compute', 0)}"
                f", stage_mismatches={mismatches}"
            )
    return "; ".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="*", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--merge-existing",
        type=Path,
        default=None,
        help="load an existing v1/v2/v3 sidecar JSON (if present) and merge newly converted stages on top",
    )
    parser.add_argument(
        "--diff-baseline",
        type=Path,
        default=None,
        help="compare the newly generated sidecar against a previous v1/v2/v3 sidecar JSON",
    )
    parser.add_argument(
        "--fail-on-regressions",
        action="store_true",
        help="with --diff-baseline, exit with code 2 if any previously reflected stage is removed",
    )
    parser.add_argument(
        "--report-missing-sources",
        type=Path,
        default=None,
        help="write a sanitized JSON report summarizing skipped 'binding without source' stages and per-cause gaps",
    )
    parser.add_argument(
        "--unresolved-reasons",
        type=Path,
        default=None,
        help="reasons.json from the pack_rdna2_reasons example ({hash: {group:binding: reason}}): source-less bindings "
        "kept by --unresolved-sources get {unresolved: <reason>} instead of true",
    )
    parser.add_argument(
        "--verify-pack",
        type=Path,
        default=None,
        help="stream-verify reflection sidecar hashes against a WGPK v1/v2 .wgsl.pack header/TOC without loading WGSL payloads",
    )
    parser.add_argument(
        "--unresolved-sources",
        action="store_true",
        help="keep stages whose read-only bindings have no source, marking those {\"unresolved\": true} "
        "(sidecar version 3; the runtime binds the worker's default for them)",
    )
    parser.add_argument(
        "--interstage-out",
        type=Path,
        default=None,
        help="write a compact playgta6-stage-reflection v3 sidecar containing only stages with "
        "non-empty vs_outputs or ps_inputs (<pack>.interstage.json)",
    )
    parser.add_argument(
        "--emit-interstage",
        action="store_true",
        help="also emit a sibling <pack>.interstage.json alongside --out containing only stages "
        "with non-empty vs_outputs or ps_inputs",
    )
    parser.add_argument("--json", action="store_true", help="print the counts as JSON")
    args = parser.parse_args(argv)

    interstage_target: Path | None = (
        args.interstage_out
        if args.interstage_out is not None
        else (default_interstage_path(args.out) if args.emit_interstage else None)
    )

    if not args.inputs and args.verify_pack is None and interstage_target is None:
        parser.error("the following arguments are required: inputs")

    if not args.inputs and (args.merge_existing is not None or args.report_missing_sources is not None):
        print("error: --merge-existing and --report-missing-sources require input JSON files", file=sys.stderr)
        return 1

    if args.fail_on_regressions and args.diff_baseline is None:
        print("error: --fail-on-regressions requires --diff-baseline", file=sys.stderr)
        return 1

    existing_stages: dict[str, Any] = {}
    if args.merge_existing is not None:
        try:
            existing_stages = load_existing_sidecar(args.merge_existing)
        except OSError as exc:
            reason = exc.strerror or type(exc).__name__
            print(
                f"error: failed to load --merge-existing {_sanitize_path_label(args.merge_existing)}: {reason}",
                file=sys.stderr,
            )
            return 1
        except ValueError as exc:
            print(f"error: failed to load --merge-existing: {exc}", file=sys.stderr)
            return 1

    baseline_stages: dict[str, Any] | None = None
    if args.diff_baseline is not None:
        try:
            baseline_stages = load_baseline_sidecar(args.diff_baseline)
        except OSError as exc:
            reason = exc.strerror or type(exc).__name__
            print(
                f"error: failed to load --diff-baseline {_sanitize_path_label(args.diff_baseline)}: {reason}",
                file=sys.stderr,
            )
            return 1
        except ValueError as exc:
            print(f"error: failed to load --diff-baseline: {exc}", file=sys.stderr)
            return 1

    pack_entries: list[dict[str, Any]] | None = None
    pack_meta: dict[str, Any] | None = None
    if args.verify_pack is not None:
        try:
            pack_entries, pack_meta = load_wgpk_toc_with_meta(args.verify_pack)
        except ValueError as exc:
            print(f"error: failed to load --verify-pack: {exc}", file=sys.stderr)
            return 1

    if args.inputs:
        docs = []
        for path in args.inputs:
            try:
                with path.open(encoding="utf-8-sig") as f:
                    docs.append(json.load(f))
            except OSError as exc:
                reason = exc.strerror or type(exc).__name__
                print(
                    f"error: failed to read input {_sanitize_path_label(path)}: {reason}",
                    file=sys.stderr,
                )
                return 1
            except json.JSONDecodeError as exc:
                print(
                    f"error: invalid JSON in input {_sanitize_path_label(path)}: {exc.msg}",
                    file=sys.stderr,
                )
                return 1

        if args.unresolved_reasons is not None:
            try:
                with args.unresolved_reasons.open(encoding="utf-8-sig") as f:
                    reasons_doc = json.load(f)
            except (OSError, json.JSONDecodeError) as exc:
                print(
                    f"error: failed to load --unresolved-reasons {_sanitize_path_label(args.unresolved_reasons)}: {type(exc).__name__}",
                    file=sys.stderr,
                )
                return 1
            if not isinstance(reasons_doc, dict):
                print("error: --unresolved-reasons must be a JSON object", file=sys.stderr)
                return 1
            apply_unresolved_reasons(docs, reasons_doc)

        sidecar, skipped = build(
            docs,
            existing_stages=existing_stages if args.merge_existing is not None else None,
            unresolved=args.unresolved_sources,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            json.dump(sidecar, f, indent=1)
            f.write("\n")

        if args.report_missing_sources is not None:
            report = build_missing_sources_report(docs, unresolved=args.unresolved_sources)
            args.report_missing_sources.parent.mkdir(parents=True, exist_ok=True)
            with args.report_missing_sources.open("w", encoding="utf-8") as f:
                json.dump(report, f, indent=1)
                f.write("\n")
        docs.clear()

        stages_written = len(sidecar["stages"])
    else:
        try:
            loaded_version, loaded_stages = _load_sidecar_doc(args.out, label="sidecar", allow_missing=False)
        except OSError as exc:
            reason = exc.strerror or type(exc).__name__
            print(
                f"error: failed to load --out sidecar {_sanitize_path_label(args.out)}: {reason}",
                file=sys.stderr,
            )
            return 1
        except ValueError as exc:
            print(f"error: failed to load --out sidecar: {exc}", file=sys.stderr)
            return 1
        sidecar = {
            "schema": SCHEMA,
            "version": loaded_version if loaded_version is not None else VERSION,
            "stages": loaded_stages,
        }
        skipped = {}
        stages_written = 0

    interstage_stages_written: int | None = None
    if interstage_target is not None:
        interstage_doc = build_interstage_sidecar(sidecar)
        interstage_target.parent.mkdir(parents=True, exist_ok=True)
        with interstage_target.open("w", encoding="utf-8") as f:
            json.dump(interstage_doc, f, separators=(",", ":"))
            f.write("\n")
        interstage_stages_written = len(interstage_doc["stages"])

    stage_summary = summarize_stages(sidecar["stages"])
    counts: dict[str, Any] = {
        "sidecar_version": sidecar["version"],
        "stages_written": stages_written,
        "skipped": skipped,
    }
    if interstage_stages_written is not None:
        counts["interstage_stages_written"] = interstage_stages_written
    if args.merge_existing is not None:
        counts["merged_existing"] = len(existing_stages)
    counts.update(stage_summary)

    diff: dict[str, Any] | None = None
    if baseline_stages is not None:
        diff = diff_sidecars(baseline_stages, sidecar["stages"])
        counts["diff"] = diff

    pack_verification: dict[str, Any] | None = None
    if pack_entries is not None and args.verify_pack is not None:
        pack_verification = verify_sidecar_against_pack(
            pack_entries,
            sidecar["stages"],
            pack_label=args.verify_pack,
            pack_meta=pack_meta,
        )
        counts["pack_verification"] = pack_verification

    gap_breakdown = build_gap_breakdown(
        skipped,
        stage_summary,
        pack_verification=pack_verification,
    )
    counts["gap_breakdown"] = gap_breakdown

    if args.json:
        print(json.dumps(counts))
    else:
        if args.merge_existing is not None:
            line = (
                f"{counts['stages_written']} stage(s) written "
                f"(merged {counts['merged_existing']} existing, sidecar v{sidecar['version']}); "
                f"skipped: {skipped or 'none'}"
            )
        else:
            line = (
                f"{counts['stages_written']} stage(s) written "
                f"(sidecar v{sidecar['version']}); skipped: {skipped or 'none'}"
            )
        if diff is not None:
            line += (
                f"; diff: +{diff['added_count']}/-{diff['removed_count']}"
                f"/~{diff['changed_count']}/={diff['unchanged_count']}"
                f" (net {diff['net_delta']:+d})"
            )
        if pack_verification is not None:
            line += (
                f"; pack verify ({pack_verification['pack_label']}): "
                f"{pack_verification['matched_hashes']}/{pack_verification['pack_entry_count']} matched "
                f"({pack_verification['coverage_pct']:.2f}%), "
                f"{pack_verification['missing_reflection_hashes']['count']} missing, "
                f"{pack_verification['extra_reflection_hashes']['count']} extra, "
                f"{pack_verification['stage_mismatches']} mismatched "
                f"[WGPK v{pack_verification['pack_version']}, {pack_verification['pack_bytes']} B, "
                f"{pack_verification['toc_entry_bytes']} B/entry]"
            )
        if interstage_stages_written is not None:
            line += f"; interstage: {interstage_stages_written} stage(s)"
        gap_text = _format_gap_summary_text(gap_breakdown)
        if gap_text:
            line += f"; gaps: {gap_text}"
        print(line)

    if args.fail_on_regressions and diff is not None and diff["removed_count"] > 0:
        print(
            f"error: regression detected: {diff['removed_count']} stage(s) removed compared to baseline",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
