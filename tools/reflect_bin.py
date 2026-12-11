#!/usr/bin/env python3
"""Ranged binary stage reflection (`<pack>.reflect.bin`, ROADMAP B3) writer and reader.

The browser runtime used to read the whole `<pack>.reflect.json` (~200 MB for the full game)
into Wasm memory and parse every stage up front, although a boot only ever looks up the few
hundred stages it draws with. `.reflect.bin` carries the same stages behind a sorted index so the
runtime reads the index once (24 bytes per stage) and fetches one stage's record by byte range
the first time that stage is looked up (runtime/gpu/stage_reflection_bin.h).

Layout (little-endian), format version 1:

    header (64 B)
      0  8s   magic b"PG6RBIN\\0"
      8  u32  format version (1)
      12 u32  sidecar schema version (the `.reflect.json` "version", 1..3)
      16 u32  stage count
      20 u32  record encoding (1 = one compact UTF-8 JSON stage object per record)
      24 u64  records offset (64 + 24 * stage count)
      32 u64  records size in bytes
      40 u64  source `.reflect.json` size in bytes (a runtime staleness check)
      48 8s   first 8 bytes of the source's SHA-256 (a tool-side staleness check)
      56 u64  reserved (0)
    index: stage count x 24 B, strictly ascending by key
      u64 key, u64 record offset (relative to the records offset), u32 record size, u32 flags
    records: the stage objects, in index order

Flag bit 0 marks a stage with a `"mesh_output"` (the runtime's mesh-pipeline gate scans the
index without loading records). Stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

MAGIC = b"PG6RBIN\0"
FORMAT_VERSION = 1
RECORD_ENCODING_JSON = 1
SCHEMA = "playgta6-stage-reflection"
MAX_SCHEMA_VERSION = 3
HEADER = struct.Struct("<8sIIIIQQQ8sQ")
INDEX_ENTRY = struct.Struct("<QQII")
FLAG_MESH_OUTPUT = 1
SUFFIX = ".reflect.bin"
JSON_SUFFIX = ".reflect.json"
_HASH_CHUNK = 8 * 1024 * 1024

assert HEADER.size == 64 and INDEX_ENTRY.size == 24


class ReflectBinError(ValueError):
    """Malformed `.reflect.json` input or `.reflect.bin` file."""


@dataclass(frozen=True)
class Header:
    schema_version: int
    stage_count: int
    records_offset: int
    records_size: int
    source_json_bytes: int
    source_sha256_prefix: bytes


def source_digest(path: Path) -> tuple[int, bytes]:
    """Size and first 8 bytes of the SHA-256 of `path`."""
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while chunk := fh.read(_HASH_CHUNK):
            h.update(chunk)
            size += len(chunk)
    return size, h.digest()[:8]


def _parse_key(text: str) -> int:
    raw = text[2:] if text[:2] in ("0x", "0X") else ""
    if not raw or len(raw) > 16:
        raise ReflectBinError(f"stage key {text!r} is not a 0x-prefixed 64-bit hex hash")
    try:
        return int(raw, 16)
    except ValueError as exc:
        raise ReflectBinError(f"stage key {text!r} is not a 0x-prefixed 64-bit hex hash") from exc


def encode(doc: Any, *, source_json_bytes: int = 0, source_sha256_prefix: bytes = b"\0" * 8) -> bytes:
    """Encode a parsed `playgta6-stage-reflection` document as `.reflect.bin` bytes."""
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ReflectBinError(f"not a {SCHEMA} document")
    version = doc.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or not 1 <= version <= MAX_SCHEMA_VERSION:
        raise ReflectBinError(f"unsupported sidecar version {version!r}")
    stages = doc.get("stages")
    if not isinstance(stages, dict):
        raise ReflectBinError("'stages' must be an object")
    keyed: dict[int, Any] = {}
    for text, stage in stages.items():
        if not isinstance(stage, dict):
            raise ReflectBinError(f"stage {text} must be an object")
        keyed[_parse_key(text)] = stage  # a repeated key keeps the last value, like the JSON parsers
    index = bytearray()
    records = bytearray()
    for key in sorted(keyed):
        stage = keyed[key]
        record = json.dumps(stage, separators=(",", ":")).encode("utf-8")
        flags = FLAG_MESH_OUTPUT if "mesh_output" in stage else 0
        index += INDEX_ENTRY.pack(key, len(records), len(record), flags)
        records += record
    records_offset = HEADER.size + len(index)
    header = HEADER.pack(
        MAGIC,
        FORMAT_VERSION,
        version,
        len(keyed),
        RECORD_ENCODING_JSON,
        records_offset,
        len(records),
        source_json_bytes,
        source_sha256_prefix,
        0,
    )
    return bytes(header) + bytes(index) + bytes(records)


def convert(json_path: Path, out_path: Path) -> Header:
    """Write `out_path` (`.reflect.bin`) from `json_path` (`.reflect.json`) atomically."""
    size, prefix = source_digest(json_path)
    with json_path.open("rb") as fh:
        try:
            doc = json.load(fh)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ReflectBinError(f"{json_path.name}: {exc}") from exc
    data = encode(doc, source_json_bytes=size, source_sha256_prefix=prefix)
    del doc
    tmp = out_path.with_name(out_path.name + f".tmp{os.getpid()}")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, out_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return parse_header(data[: HEADER.size])


def parse_header(data: bytes) -> Header:
    if len(data) < HEADER.size:
        raise ReflectBinError("truncated header")
    magic, fmt, schema_version, count, encoding, rec_off, rec_size, src_bytes, src_prefix, _ = HEADER.unpack_from(data)
    if magic != MAGIC:
        raise ReflectBinError("bad magic")
    if fmt != FORMAT_VERSION or encoding != RECORD_ENCODING_JSON:
        raise ReflectBinError(f"unsupported format {fmt} / record encoding {encoding}")
    if not 1 <= schema_version <= MAX_SCHEMA_VERSION:
        raise ReflectBinError(f"unsupported sidecar version {schema_version}")
    if rec_off != HEADER.size + count * INDEX_ENTRY.size:
        raise ReflectBinError("records offset does not follow the index")
    return Header(schema_version, count, rec_off, rec_size, src_bytes, src_prefix)


def read_header(fh: BinaryIO) -> Header:
    fh.seek(0)
    return parse_header(fh.read(HEADER.size))


def read_stage(fh: BinaryIO, key: int) -> dict[str, Any] | None:
    """Look one stage up by key with ranged reads only (binary search over the index)."""
    header = read_header(fh)
    lo, hi = 0, header.stage_count
    while lo < hi:
        mid = (lo + hi) // 2
        fh.seek(HEADER.size + mid * INDEX_ENTRY.size)
        k, off, size, _flags = INDEX_ENTRY.unpack(fh.read(INDEX_ENTRY.size))
        if k == key:
            fh.seek(header.records_offset + off)
            return json.loads(fh.read(size).decode("utf-8"))
        if k < key:
            lo = mid + 1
        else:
            hi = mid
    return None


def decode(data: bytes) -> dict[str, Any]:
    """Decode a whole `.reflect.bin` back into a `playgta6-stage-reflection` document (tests/tools)."""
    header = parse_header(data)
    end = header.records_offset + header.records_size
    if len(data) != end:
        raise ReflectBinError("file size does not match the header")
    stages: dict[str, Any] = {}
    prev = -1
    for i in range(header.stage_count):
        key, off, size, _flags = INDEX_ENTRY.unpack_from(data, HEADER.size + i * INDEX_ENTRY.size)
        if key <= prev:
            raise ReflectBinError("index keys are not strictly ascending")
        prev = key
        if off + size > header.records_size:
            raise ReflectBinError("record past the end of the file")
        start = header.records_offset + off
        stages[f"0x{key:016x}"] = json.loads(data[start : start + size].decode("utf-8"))
    return {"schema": SCHEMA, "version": header.schema_version, "stages": stages}


def bin_path_for(json_path: Path) -> Path:
    name = json_path.name
    base = name[: -len(JSON_SUFFIX)] if name.endswith(JSON_SUFFIX) else name
    return json_path.with_name(base + SUFFIX)


def is_current(bin_path: Path, json_path: Path) -> bool:
    """True when `bin_path` exists and was made from the current `json_path` (size + SHA-256 prefix)."""
    try:
        with bin_path.open("rb") as fh:
            header = read_header(fh)
        if header.source_json_bytes != json_path.stat().st_size:
            return False
        return source_digest(json_path) == (header.source_json_bytes, header.source_sha256_prefix)
    except (OSError, ReflectBinError):
        return False


def ensure(json_path: Path, out_path: Path | None = None) -> tuple[Path, bool]:
    """Make `out_path` (default: next to `json_path`) current; returns (path, rewritten)."""
    target = out_path if out_path is not None else bin_path_for(json_path)
    if is_current(target, json_path):
        return target, False
    convert(json_path, target)
    return target, True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("reflect_json", type=Path, help="<pack>.reflect.json")
    ap.add_argument("--out", type=Path, help="output path (default <pack>.reflect.bin next to the input)")
    ap.add_argument("--force", action="store_true", help="rewrite even when the output is current")
    args = ap.parse_args(argv)
    try:
        if args.force:
            out = args.out or bin_path_for(args.reflect_json)
            convert(args.reflect_json, out)
            rewritten = True
        else:
            out, rewritten = ensure(args.reflect_json, args.out)
        with out.open("rb") as fh:
            header = read_header(fh)
    except (OSError, ReflectBinError) as exc:
        print(f"reflect_bin: {exc}", file=sys.stderr)
        return 1
    state = "written" if rewritten else "up to date"
    print(f"reflect_bin: {out.name} {state}: {header.stage_count} stage(s), {out.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
