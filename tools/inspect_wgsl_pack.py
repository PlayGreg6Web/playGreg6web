#!/usr/bin/env python3
"""Offline WGPK (.wgsl.pack) shader pack inspector, diff, and WebGPU budget CLI.

Matches the binary `WGPK` v1 container layout implemented in `shaders/src/pack.rs`,
`shaders/src/convert.rs`, and `web/workers/wgsl_pack_loader.js` byte-for-byte:

  Header (16 bytes):
    magic[4]       = b"WGPK"
    version        = u32 LE (1)
    entry_count    = u32 LE
    flags          = u32 LE

  Entry table (`entry_count * 20` bytes):
    hash           = u64 LE (FNV-1a 64-bit hash)
    stage          = u8 (1 = vertex, 2 = fragment, 3 = compute)
    reserved[3]    = 3 zero bytes (ignored on read for forward compatibility)
    offset         = u32 LE (byte offset from start of file)
    length         = u32 LE (byte length of UTF-8 WGSL payload)

  Payload region:
    Concatenated UTF-8 WGSL sources at `[offset .. offset + length]`.

Pure Python 3.12 stdlib only (zero external dependencies). Usable both as an
importable library and as a CLI:

    python tools/inspect_wgsl_pack.py inspect <pack> [--json] [--strict]
    python tools/inspect_wgsl_pack.py inspect <pack> --diff-dump <dir> [--reflect <reflect.json>] [--max-samples N] [--json] [--strict]
    python tools/inspect_wgsl_pack.py inspect <pack> --verify-wgsl-syntax [--json]
    python tools/inspect_wgsl_pack.py inspect [<pack>] --emit-priority-hashes <out.txt> [--from-boot-log <boot.log>] [--json]
    python tools/inspect_wgsl_pack.py diff <packA> <packB> [--json]
"""

from __future__ import annotations

import argparse
import codecs
import hashlib
import importlib
import io
import json
import os
import re
import struct
import sys
from collections import Counter
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, BinaryIO, Mapping, Sequence


def _import_wgpk_io() -> Any:
    try:
        return importlib.import_module("wgpk_io")
    except ModuleNotFoundError:
        tools_dir = str(Path(__file__).resolve().parent)
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        return importlib.import_module("wgpk_io")


_wgpk_io = _import_wgpk_io()
_HEX_DIGITS_RE = re.compile(r"^[0-9a-fA-F]{1,16}$")

# ---------------------------------------------------------------------------
# WGPK binary format constants (matching shaders/src/pack.rs byte-for-byte)
# ---------------------------------------------------------------------------

PACK_MAGIC = b"WGPK"
PACK_VERSION = 1
PACK_HEADER_STRUCT = struct.Struct("<4sIII")
PACK_HEADER_BYTES = PACK_HEADER_STRUCT.size  # 16 bytes

PACK_ENTRY_STRUCT = struct.Struct("<QB3sII")
PACK_ENTRY_BYTES = PACK_ENTRY_STRUCT.size  # 20 bytes (v1)
# WGPK v2 (packs > 4 GiB): hash(8) stage(1) reserved(3) length(4) offset(8) = 24 bytes.
PACK_VERSION_V2 = 2
PACK_ENTRY_STRUCT_V2 = struct.Struct("<QB3sIQ")
PACK_ENTRY_BYTES_V2 = PACK_ENTRY_STRUCT_V2.size  # 24 bytes
SUPPORTED_PACK_VERSIONS = (PACK_VERSION, PACK_VERSION_V2)


def _entry_bytes(version: int) -> int:
    return PACK_ENTRY_BYTES_V2 if version == PACK_VERSION_V2 else PACK_ENTRY_BYTES


def _unpack_entry(version: int, buf: Any, pos: int) -> tuple[int, int, bytes, int, int]:
    """Unpack one TOC record as (hash, stage, reserved, offset, length) for either version."""
    if version == PACK_VERSION_V2:
        shader_hash, stage_raw, reserved, length, offset = PACK_ENTRY_STRUCT_V2.unpack_from(buf, pos)
        return shader_hash, stage_raw, reserved, offset, length
    return PACK_ENTRY_STRUCT.unpack_from(buf, pos)

U32_MAX = 0xFFFFFFFF
U64_MAX = 0xFFFFFFFFFFFFFFFF

FNV1A_64_OFFSET_BASIS = 0xCBF29CE484222325
FNV1A_64_PRIME = 0x00000100000001B3


class ShaderStage(IntEnum):
    """WebGPU shader stage codes matching `ShaderStage` in `shaders/src/convert.rs`."""

    VERTEX = 1
    FRAGMENT = 2
    COMPUTE = 3

    def as_str(self) -> str:
        return STAGE_NAMES[self]

    @classmethod
    def from_value(cls, value: int | str | ShaderStage) -> ShaderStage:
        if isinstance(value, cls):
            return value
        if isinstance(value, bool):
            raise ValueError(f"invalid shader stage: {value!r}")
        if isinstance(value, int):
            try:
                return cls(value)
            except ValueError as exc:
                raise ValueError(f"invalid shader stage code: {value}") from exc
        if isinstance(value, str):
            key = value.strip().lower()
            if key in STAGE_NAME_TO_ENUM:
                return STAGE_NAME_TO_ENUM[key]
            raise ValueError(f"invalid shader stage name: {value!r}")
        raise TypeError(f"unsupported shader stage type: {type(value).__name__}")


STAGE_NAMES: dict[ShaderStage, str] = {
    ShaderStage.VERTEX: "vertex",
    ShaderStage.FRAGMENT: "fragment",
    ShaderStage.COMPUTE: "compute",
}

STAGE_NAME_TO_ENUM: dict[str, ShaderStage] = {
    name: stage for stage, name in STAGE_NAMES.items()
}

STAGE_ORDER: tuple[str, ...] = ("vertex", "fragment", "compute")

PIPELINE_DUMP_SCHEMA = "playgta6-pipeline-dump"
PIPELINE_DUMP_SCHEMA_VERSION = 1
REFLECT_SIDECAR_SCHEMA = "playgta6-stage-reflection"
REFLECT_SIDECAR_VERSION = 1
SUPPORTED_REFLECT_SIDECAR_VERSIONS: tuple[int, ...] = (1, 2, 3)
DUMP_DIFF_REPORT_SCHEMA = "playgta6-wgpk-dump-diff"
DUMP_DIFF_REPORT_VERSION = 1
SYNTAX_VERIFY_REPORT_SCHEMA = "playgta6-wgpk-syntax-verify"
SYNTAX_VERIFY_REPORT_VERSION = 1
PRIORITY_HASH_EXPORT_SCHEMA = "playgta6-priority-hashes"
PRIORITY_HASH_EXPORT_VERSION = 1
DEFAULT_MAX_MISSING_SAMPLES = 25

DUMP_STAGE_ORDER: tuple[str, ...] = ("vertex", "fragment", "compute", "unknown")
DUMP_ORIGIN_ORDER: tuple[str, ...] = ("native", "dxil")

_DUMP_STAGE_ALIASES: dict[str, str] = {
    "vertex": "vertex",
    "vs": "vertex",
    "fragment": "fragment",
    "pixel": "fragment",
    "ps": "fragment",
    "fs": "fragment",
    "compute": "compute",
    "cs": "compute",
}

_DXIL_KIND_TO_STAGE: dict[int, str] = {
    0: "fragment",
    1: "vertex",
    5: "compute",
}

_FILENAME_HEX16_RE = re.compile(r"^(?:0[xX])?([0-9a-fA-F]{16})$")


class WgpkParseError(ValueError):
    """Raised when a binary WGPK shader pack is truncated, malformed, or invalid."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "parse_error",
        entry_index: int | None = None,
        offset: int | None = None,
    ) -> None:
        self.message = message
        self.code = code
        self.entry_index = entry_index
        self.offset = offset
        super().__init__(message)


class DumpDiffError(ValueError):
    """Raised when a pipeline dump directory or reflection sidecar cannot be loaded."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "dump_diff_error",
        source: str | None = None,
    ) -> None:
        self.message = message
        self.code = code
        self.source = source
        super().__init__(message)


# ---------------------------------------------------------------------------
# Hashing, formatting, and sanitization helpers
# ---------------------------------------------------------------------------


def fnv1a_64(data: bytes | bytearray | memoryview | str) -> int:
    """Compute deterministic 64-bit FNV-1a hash matching `shaders/src/convert.rs`."""
    if isinstance(data, str):
        raw = data.encode("utf-8")
    elif isinstance(data, (bytes, bytearray, memoryview)):
        raw = bytes(data)
    else:
        raise TypeError(f"expected bytes-like or str, got {type(data).__name__}")

    digest = FNV1A_64_OFFSET_BASIS
    for byte in raw:
        digest ^= byte
        digest = (digest * FNV1A_64_PRIME) & U64_MAX
    return digest


def normalize_shader_hash(value: int | str) -> int:
    """Normalize an integer or hex string shader hash to unsigned 64-bit int."""
    if isinstance(value, bool):
        raise ValueError(f"invalid shader hash: {value!r}")
    if isinstance(value, int):
        if value < 0 or value > U64_MAX:
            raise ValueError(f"shader hash out of u64 range: {value}")
        return value
    if isinstance(value, str):
        trimmed = value.strip()
        raw_hex = trimmed[2:] if trimmed.startswith(("0x", "0X")) else trimmed
        if not raw_hex or len(raw_hex) > 16 or _HEX_DIGITS_RE.match(raw_hex) is None:
            raise ValueError(f"invalid hex shader hash: {value!r}")
        return int(raw_hex, 16)
    raise TypeError(f"shader hash must be int or hex str, got {type(value).__name__}")


def format_shader_hash(shader_hash: int) -> str:
    """Format a 64-bit hash as canonical `0x` + 16 lowercase hex digits."""
    return f"0x{normalize_shader_hash(shader_hash):016x}"


def sanitize_source_label(source: str | Path | None) -> str:
    """Return a strictly sanitized source label (basename only; no host paths/usernames)."""
    if source is None:
        return "<memory>"
    raw = str(source).strip()
    if not raw:
        return "<unknown>"
    if raw == "-":
        return "<stdin>"
    if raw.startswith("<") and raw.endswith(">"):
        return raw
    # Split on both POSIX and Windows separators regardless of host OS.
    stripped = raw.rstrip("/\\")
    if not stripped:
        return "<unknown>"
    parts = re.split(r"[/\\]+", stripped)
    base = parts[-1]
    # Guard against bare drive letters like "C:" after stripping slashes.
    if not base or (len(base) == 2 and base[1] == ":"):
        return "<unknown>"
    return base


def _sanitize_os_error(source: str | Path, exc: OSError) -> str:
    """Format an OSError message without ever leaking absolute host paths."""
    label = sanitize_source_label(source)
    reason = exc.strerror or type(exc).__name__
    return f"failed to read {label}: {reason}"


# ---------------------------------------------------------------------------
# Binary WGPK structures, parser, and builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WgpkEntry:
    """Single decoded entry from a `.wgsl.pack` (`WGPK`) archive."""

    hash: int
    stage: ShaderStage
    offset: int
    length: int
    wgsl: str

    @property
    def hash_hex(self) -> str:
        return format_shader_hash(self.hash)

    @property
    def stage_name(self) -> str:
        return self.stage.as_str()


@dataclass(frozen=True)
class WgpkBundle:
    """Decoded binary `.wgsl.pack` (`WGPK`) bundle."""

    version: int
    flags: int
    byte_length: int
    entries: tuple[WgpkEntry, ...]

    @property
    def entry_count(self) -> int:
        return len(self.entries)

    @property
    def data_start(self) -> int:
        return PACK_HEADER_BYTES + len(self.entries) * _entry_bytes(self.version)

    @property
    def total_wgsl_bytes(self) -> int:
        return sum(entry.length for entry in self.entries)

    def stage_counts(self) -> dict[str, int]:
        counts = {stage: 0 for stage in STAGE_ORDER}
        for entry in self.entries:
            counts[entry.stage_name] += 1
        return counts

    def entry_by_hash(self, shader_hash: int | str) -> WgpkEntry | None:
        target = normalize_shader_hash(shader_hash)
        for entry in self.entries:
            if entry.hash == target:
                return entry
        return None


@dataclass(frozen=True)
class WgpkTocEntry:
    """Single TOC entry from a `.wgsl.pack` (`WGPK`) archive (without WGSL source bytes)."""

    hash: int
    stage: ShaderStage
    offset: int
    length: int

    @property
    def hash_hex(self) -> str:
        return format_shader_hash(self.hash)

    @property
    def stage_name(self) -> str:
        return self.stage.as_str()


@dataclass(frozen=True)
class WgpkToc:
    """Decoded header and entry table of a binary `.wgsl.pack` (`WGPK`) bundle."""

    version: int
    flags: int
    byte_length: int
    entries: tuple[WgpkTocEntry, ...]

    @property
    def entry_count(self) -> int:
        return len(self.entries)

    @property
    def hashes(self) -> frozenset[int]:
        return frozenset(entry.hash for entry in self.entries)


def _max_addressable_bytes(version: int) -> int:
    """Return the maximum addressable byte offset/end for a WGPK version (v1: u32, v2: u64)."""
    return U64_MAX if version == PACK_VERSION_V2 else U32_MAX


def _is_binary_stream(obj: Any) -> bool:
    """Return True if `obj` is a seekable binary stream (duck-typed read/seek/tell)."""
    return (
        not isinstance(obj, (str, Path, bytes, bytearray, memoryview, WgpkBundle, WgpkToc))
        and callable(getattr(obj, "read", None))
        and callable(getattr(obj, "seek", None))
        and callable(getattr(obj, "tell", None))
    )


def parse_wgpk_toc(data: bytes | bytearray | memoryview) -> WgpkToc:
    """Parse and validate a `.wgsl.pack` header and entry table without decoding WGSL payloads."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"expected bytes-like buffer, got {type(data).__name__}")

    mv = memoryview(data)
    total_len = len(mv)

    if total_len < PACK_HEADER_BYTES:
        raise WgpkParseError(
            f"WGPK pack truncated: {total_len} bytes (minimum header size: {PACK_HEADER_BYTES})",
            code="truncated_header",
            offset=0,
        )

    magic, version, entry_count, flags = PACK_HEADER_STRUCT.unpack_from(mv, 0)
    if magic != PACK_MAGIC:
        raise WgpkParseError(
            f"invalid WGPK magic {magic!r} (expected {PACK_MAGIC!r})",
            code="invalid_magic",
            offset=0,
        )

    if version not in SUPPORTED_PACK_VERSIONS:
        raise WgpkParseError(
            f"unsupported WGPK version {version} (expected 1 or 2)",
            code="unsupported_version",
            offset=4,
        )

    max_addr = _max_addressable_bytes(version)
    entry_bytes = _entry_bytes(version)
    table_bytes = entry_count * entry_bytes
    data_start = PACK_HEADER_BYTES + table_bytes
    if data_start > max_addr:
        raise WgpkParseError(
            f"WGPK v{version} entry table end {data_start} exceeds addressable limit {max_addr}",
            code="out_of_bounds",
            offset=PACK_HEADER_BYTES,
        )
    if total_len < data_start:
        raise WgpkParseError(
            f"WGPK pack truncated: {total_len} bytes (header + {entry_count} entry records require {data_start} bytes)",
            code="truncated_table",
            offset=PACK_HEADER_BYTES,
        )

    entries: list[WgpkTocEntry] = []
    non_empty_ranges: list[tuple[int, int, int]] = []

    for idx in range(entry_count):
        base = PACK_HEADER_BYTES + idx * entry_bytes
        shader_hash, stage_raw, _reserved, offset, length = _unpack_entry(version, mv, base)

        try:
            stage = ShaderStage(stage_raw)
        except ValueError as exc:
            raise WgpkParseError(
                f"invalid shader stage value {stage_raw} at entry {idx}",
                code="invalid_stage",
                entry_index=idx,
                offset=base + 8,
            ) from exc

        end = offset + length
        if offset < data_start or offset > max_addr or end > max_addr or end > total_len:
            raise WgpkParseError(
                f"entry {idx} payload [{offset}..+{length}] exceeds pack bounds "
                f"(valid payload range: [{data_start}..{min(total_len, max_addr)}])",
                code="out_of_bounds",
                entry_index=idx,
                offset=base + 12,
            )

        if length > 0:
            non_empty_ranges.append((offset, end, idx))

        entries.append(
            WgpkTocEntry(
                hash=shader_hash,
                stage=stage,
                offset=offset,
                length=length,
            )
        )

    if len(non_empty_ranges) > 1:
        non_empty_ranges.sort(key=lambda item: (item[0], item[1]))
        for prev, curr in zip(non_empty_ranges, non_empty_ranges[1:]):
            if curr[0] < prev[1]:
                raise WgpkParseError(
                    f"overlapping payload ranges between entry {prev[2]} [{prev[0]}..{prev[1]}) "
                    f"and entry {curr[2]} [{curr[0]}..{curr[1]})",
                    code="overlapping_payloads",
                    entry_index=curr[2],
                    offset=curr[0],
                )

    return WgpkToc(
        version=version,
        flags=flags,
        byte_length=total_len,
        entries=tuple(entries),
    )


def parse_wgpk(data: bytes | bytearray | memoryview) -> WgpkBundle:
    """Parse and strictly validate a binary `.wgsl.pack` (`WGPK`) buffer."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"expected bytes-like buffer, got {type(data).__name__}")

    raw = bytes(data)
    total_len = len(raw)

    if total_len < PACK_HEADER_BYTES:
        raise WgpkParseError(
            f"WGPK pack truncated: {total_len} bytes (minimum header size: {PACK_HEADER_BYTES})",
            code="truncated_header",
            offset=0,
        )

    magic, version, entry_count, flags = PACK_HEADER_STRUCT.unpack_from(raw, 0)
    if magic != PACK_MAGIC:
        raise WgpkParseError(
            f"invalid WGPK magic {magic!r} (expected {PACK_MAGIC!r})",
            code="invalid_magic",
            offset=0,
        )

    if version not in SUPPORTED_PACK_VERSIONS:
        raise WgpkParseError(
            f"unsupported WGPK version {version} (expected 1 or 2)",
            code="unsupported_version",
            offset=4,
        )

    max_addr = _max_addressable_bytes(version)
    entry_bytes = _entry_bytes(version)
    table_bytes = entry_count * entry_bytes
    data_start = PACK_HEADER_BYTES + table_bytes
    if data_start > max_addr:
        raise WgpkParseError(
            f"WGPK v{version} entry table end {data_start} exceeds addressable limit {max_addr}",
            code="out_of_bounds",
            offset=PACK_HEADER_BYTES,
        )
    if total_len < data_start:
        raise WgpkParseError(
            f"WGPK pack truncated: {total_len} bytes (header + {entry_count} entry records require {data_start} bytes)",
            code="truncated_table",
            offset=PACK_HEADER_BYTES,
        )

    entries: list[WgpkEntry] = []
    non_empty_ranges: list[tuple[int, int, int]] = []

    for idx in range(entry_count):
        base = PACK_HEADER_BYTES + idx * entry_bytes
        shader_hash, stage_raw, _reserved, offset, length = _unpack_entry(version, raw, base)

        try:
            stage = ShaderStage(stage_raw)
        except ValueError as exc:
            raise WgpkParseError(
                f"invalid shader stage value {stage_raw} at entry {idx}",
                code="invalid_stage",
                entry_index=idx,
                offset=base + 8,
            ) from exc

        end = offset + length
        if offset < data_start or offset > max_addr or end > max_addr or end > total_len:
            raise WgpkParseError(
                f"entry {idx} payload [{offset}..+{length}] exceeds pack bounds "
                f"(valid payload range: [{data_start}..{min(total_len, max_addr)}])",
                code="out_of_bounds",
                entry_index=idx,
                offset=base + 12,
            )

        if length > 0:
            non_empty_ranges.append((offset, end, idx))

        payload_bytes = raw[offset:end]
        try:
            wgsl = payload_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise WgpkParseError(
                f"entry {idx} payload is not valid UTF-8: {exc.reason}",
                code="invalid_utf8",
                entry_index=idx,
                offset=offset + exc.start,
            ) from exc

        entries.append(
            WgpkEntry(
                hash=shader_hash,
                stage=stage,
                offset=offset,
                length=length,
                wgsl=wgsl,
            )
        )

    # Match web/workers/wgsl_pack_loader.js: reject overlapping non-empty payload ranges.
    if len(non_empty_ranges) > 1:
        non_empty_ranges.sort(key=lambda item: (item[0], item[1]))
        for prev, curr in zip(non_empty_ranges, non_empty_ranges[1:]):
            if curr[0] < prev[1]:
                raise WgpkParseError(
                    f"overlapping payload ranges between entry {prev[2]} [{prev[0]}..{prev[1]}) "
                    f"and entry {curr[2]} [{curr[0]}..{curr[1]})",
                    code="overlapping_payloads",
                    entry_index=curr[2],
                    offset=curr[0],
                )

    return WgpkBundle(
        version=version,
        flags=flags,
        byte_length=total_len,
        entries=tuple(entries),
    )


def _coerce_build_entry(
    item: Any, index: int
) -> tuple[int, ShaderStage, bytes]:
    """Normalize a user-supplied entry spec for `build_wgpk`."""
    if isinstance(item, WgpkEntry):
        raw_hash: int | str | None = item.hash
        raw_stage: int | str | ShaderStage = item.stage
        raw_wgsl: str | bytes | bytearray | memoryview = item.wgsl
    elif isinstance(item, Mapping):
        raw_hash = item.get("hash")
        if "stage" not in item or "wgsl" not in item:
            raise ValueError(f"entry {index} mapping must include 'stage' and 'wgsl'")
        raw_stage = item["stage"]
        raw_wgsl = item["wgsl"]
    elif isinstance(item, tuple) and len(item) == 3:
        raw_hash, raw_stage, raw_wgsl = item
    else:
        raise TypeError(
            f"entry {index} must be a WgpkEntry, mapping, or (hash, stage, wgsl) tuple"
        )

    stage = ShaderStage.from_value(raw_stage)

    if isinstance(raw_wgsl, str):
        payload = raw_wgsl.encode("utf-8")
    elif isinstance(raw_wgsl, (bytes, bytearray, memoryview)):
        payload = bytes(raw_wgsl)
    else:
        raise TypeError(f"entry {index} wgsl must be str or bytes-like")

    if len(payload) > U32_MAX:
        raise ValueError(f"entry {index} payload exceeds u32::MAX bytes")

    shader_hash = fnv1a_64(payload) if raw_hash is None else normalize_shader_hash(raw_hash)
    return shader_hash, stage, payload


def build_wgpk(
    entries: Sequence[WgpkEntry | Mapping[str, Any] | tuple[int | str | None, int | str | ShaderStage, str | bytes]],
    *,
    flags: int = 0,
    version: int | None = None,
) -> bytes:
    """Serialize WGSL entries into a binary `WGPK` v1 bundle matching `shaders/src/pack.rs`.

    `version=None` picks v1 unless the pack would exceed u32 offsets, then v2 (64-bit offsets).
    """
    if isinstance(flags, bool) or not isinstance(flags, int) or flags < 0 or flags > U32_MAX:
        raise ValueError(f"flags must be an unsigned 32-bit integer, got {flags!r}")
    if len(entries) > U32_MAX:
        raise ValueError("entry count exceeds u32::MAX")

    normalized = [_coerce_build_entry(item, idx) for idx, item in enumerate(entries)]
    total_payload = sum(len(payload) for _, _, payload in normalized)
    if version is None:
        v1_size = PACK_HEADER_BYTES + len(normalized) * PACK_ENTRY_BYTES + total_payload
        version = PACK_VERSION if v1_size <= U32_MAX else PACK_VERSION_V2
    if version not in SUPPORTED_PACK_VERSIONS:
        raise ValueError(f"unsupported WGPK version {version}")
    entry_bytes = _entry_bytes(version)
    data_start = PACK_HEADER_BYTES + len(normalized) * entry_bytes
    total_size = data_start + total_payload
    if version == PACK_VERSION and total_size > U32_MAX:
        raise ValueError("total WGPK pack size exceeds u32::MAX byte offsets")

    out = bytearray(total_size)
    PACK_HEADER_STRUCT.pack_into(out, 0, PACK_MAGIC, version, len(normalized), flags)

    cursor = data_start
    for idx, (shader_hash, stage, payload) in enumerate(normalized):
        base = PACK_HEADER_BYTES + idx * entry_bytes
        length = len(payload)
        if version == PACK_VERSION_V2:
            PACK_ENTRY_STRUCT_V2.pack_into(
                out, base, shader_hash, int(stage), b"\x00\x00\x00", length, cursor
            )
        else:
            PACK_ENTRY_STRUCT.pack_into(
                out, base, shader_hash, int(stage), b"\x00\x00\x00", cursor, length
            )
        out[cursor : cursor + length] = payload
        cursor += length

    return bytes(out)


# ---------------------------------------------------------------------------
# WebGPU limits and static WGSL analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WebGpuLimits:
    """WebGPU baseline default limits (`GPUSupportedLimits` defaults)."""

    max_bind_groups: int = 4
    max_bindings_per_bind_group: int = 1000
    max_storage_buffers_per_shader_stage: int = 8
    max_uniform_buffers_per_shader_stage: int = 12
    max_sampled_textures_per_shader_stage: int = 16
    max_storage_textures_per_shader_stage: int = 4
    max_samplers_per_shader_stage: int = 16
    max_compute_workgroup_size_x: int = 256
    max_compute_workgroup_size_y: int = 256
    max_compute_workgroup_size_z: int = 64
    max_compute_invocations_per_workgroup: int = 256
    disallow_experimental_features: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "maxBindGroups": self.max_bind_groups,
            "maxBindingsPerBindGroup": self.max_bindings_per_bind_group,
            "maxStorageBuffersPerShaderStage": self.max_storage_buffers_per_shader_stage,
            "maxUniformBuffersPerShaderStage": self.max_uniform_buffers_per_shader_stage,
            "maxSampledTexturesPerShaderStage": self.max_sampled_textures_per_shader_stage,
            "maxStorageTexturesPerShaderStage": self.max_storage_textures_per_shader_stage,
            "maxSamplersPerShaderStage": self.max_samplers_per_shader_stage,
            "maxComputeWorkgroupSizeX": self.max_compute_workgroup_size_x,
            "maxComputeWorkgroupSizeY": self.max_compute_workgroup_size_y,
            "maxComputeWorkgroupSizeZ": self.max_compute_workgroup_size_z,
            "maxComputeInvocationsPerWorkgroup": self.max_compute_invocations_per_workgroup,
            "disallowExperimentalFeatures": self.disallow_experimental_features,
        }


DEFAULT_WEBGPU_LIMITS = WebGpuLimits()


@dataclass(frozen=True)
class ResourceBinding:
    """Single module-scope `@group(g) @binding(b) var` declaration."""

    group: int
    binding: int
    name: str
    kind: str  # uniform_buffer | storage_buffer | sampled_texture | storage_texture | sampler | unknown
    address_space: str | None = None
    access_mode: str | None = None
    type_expr: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "group": self.group,
            "binding": self.binding,
            "name": self.name,
            "kind": self.kind,
            "addressSpace": self.address_space,
            "accessMode": self.access_mode,
            "type": self.type_expr,
        }


@dataclass(frozen=True)
class EntryPointInfo:
    """Single WGSL entry point (`@vertex`, `@fragment`, or `@compute`)."""

    name: str
    stage: str
    workgroup_size: tuple[int, int, int] | None = None
    workgroup_invocations: int | None = None
    workgroup_size_raw: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "stage": self.stage,
            "workgroupSize": list(self.workgroup_size) if self.workgroup_size is not None else None,
            "workgroupInvocations": self.workgroup_invocations,
            "workgroupSizeRaw": self.workgroup_size_raw,
        }


@dataclass(frozen=True)
class BudgetViolation:
    """Single WebGPU limit or policy violation detected in a shader or pack."""

    shader_hash: int
    code: str
    message: str
    limit: int | str | None = None
    actual: int | str | None = None
    detail: str | None = None

    @property
    def hash_hex(self) -> str:
        return format_shader_hash(self.shader_hash)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "hash": self.hash_hex,
            "code": self.code,
            "message": self.message,
        }
        if self.limit is not None:
            payload["limit"] = self.limit
        if self.actual is not None:
            payload["actual"] = self.actual
        if self.detail is not None:
            payload["detail"] = self.detail
        return payload


@dataclass(frozen=True)
class ShaderAudit:
    """Static WebGPU resource, feature, and limit audit for a single WGSL shader."""

    shader_hash: int
    wgsl_bytes: int
    pack_stage: str | None
    stages: tuple[str, ...]
    entry_points: tuple[EntryPointInfo, ...]
    bindings: tuple[ResourceBinding, ...]
    max_group_index: int | None
    bindings_per_group: dict[int, int]
    uniform_buffer_count: int
    storage_buffer_count: int
    sampled_texture_count: int
    storage_texture_count: int
    texture_count: int
    sampler_count: int
    workgroup_sizes: tuple[tuple[int, int, int], ...]
    max_workgroup_invocations: int | None
    enabled_features: tuple[str, ...]
    experimental_features: tuple[str, ...]
    has_f16: bool
    has_subgroups: bool
    violations: tuple[BudgetViolation, ...] = field(default_factory=tuple)

    @property
    def hash_hex(self) -> str:
        return format_shader_hash(self.shader_hash)

    @property
    def entry_point_names(self) -> tuple[str, ...]:
        return tuple(ep.name for ep in self.entry_points)

    @property
    def total_bindings(self) -> int:
        return len(self.bindings)

    @property
    def clean(self) -> bool:
        return len(self.violations) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "hash": self.hash_hex,
            "packStage": self.pack_stage,
            "wgslBytes": self.wgsl_bytes,
            "stages": list(self.stages),
            "entryPoints": [ep.to_dict() for ep in self.entry_points],
            "maxGroupIndex": self.max_group_index,
            "bindingsPerGroup": {str(g): count for g, count in sorted(self.bindings_per_group.items())},
            "totalBindings": self.total_bindings,
            "bindingCounts": {
                "uniformBuffers": self.uniform_buffer_count,
                "storageBuffers": self.storage_buffer_count,
                "sampledTextures": self.sampled_texture_count,
                "storageTextures": self.storage_texture_count,
                "textures": self.texture_count,
                "samplers": self.sampler_count,
            },
            "bindings": [b.to_dict() for b in self.bindings],
            "workgroupSizes": [list(wg) for wg in self.workgroup_sizes],
            "maxWorkgroupInvocations": self.max_workgroup_invocations,
            "enabledFeatures": list(self.enabled_features),
            "experimentalFeatures": list(self.experimental_features),
            "hasF16": self.has_f16,
            "hasSubgroups": self.has_subgroups,
            "violations": [v.to_dict() for v in self.violations],
            "clean": self.clean,
        }


# ---------------------------------------------------------------------------
# WGSL comment stripper & static parser helpers
# ---------------------------------------------------------------------------

_ENABLE_RE = re.compile(
    r"\benable\s+([A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)*)\s*,?\s*;"
)

_CONST_INT_RE = re.compile(
    r"\bconst\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?::\s*[A-Za-z0-9_<>]+\s*)?=\s*"
    r"([+-]?(?:0[xX][0-9a-fA-F]+|\d+)[uUiI]?)\s*;"
)

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_WS_RE = re.compile(r"\s+")
_INT_LITERAL_RE = re.compile(r"^([+-]?)(0[xX][0-9a-fA-F]+|\d+)[uUiI]?$")
_WGSL_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_WGSL_COMMENT_EDGE_RE = re.compile(r"//[^\n]*|/\*|\*/")
_WGSL_BLOCK_EDGE_RE = re.compile(r"/\*|\*/")
_NON_NL_RE = re.compile(r"[^\n]+")
_BALANCED_DELIM_RE: dict[str, re.Pattern[str]] = {
    "(": re.compile(r"[()]"),
    "{": re.compile(r"[{}]"),
    "<": re.compile(r"[<>]"),
    "[": re.compile(r"[\[\]]"),
}
_FN_SIG_DELIM_RE = re.compile(r"[(){};]")
_VAR_TYPE_DELIM_RE = re.compile(r"[<>()\[\]=;]")
_VAR_TERM_DELIM_RE = re.compile(r"[()\[\]{};]")
_DECL_TERM_RE = re.compile(r"[{;]")


def _spaces_preserving_newlines(span: str) -> str:
    if "\n" not in span:
        return " " * len(span)
    return _NON_NL_RE.sub(lambda m: " " * (m.end() - m.start()), span)


def strip_wgsl_comments(source: str) -> str:
    """Strip WGSL `//` line comments and nested `/* ... */` block comments."""
    if "/" not in source:
        return source
    if "/*" not in source:
        if "//" not in source:
            return source
        return _WGSL_LINE_COMMENT_RE.sub(lambda m: " " * (m.end() - m.start()), source)

    out: list[str] = []
    pos = 0
    n = len(source)
    block_depth = 0
    block_start = 0
    edge_search = _WGSL_COMMENT_EDGE_RE.search
    block_search = _WGSL_BLOCK_EDGE_RE.search

    while pos < n:
        if block_depth > 0:
            m = block_search(source, pos)
            if m is None:
                out.append(_spaces_preserving_newlines(source[block_start:]))
                pos = n
                break
            if m.group(0) == "/*":
                block_depth += 1
            else:
                block_depth -= 1
                if block_depth == 0:
                    out.append(_spaces_preserving_newlines(source[block_start : m.end()]))
            pos = m.end()
            continue

        m = edge_search(source, pos)
        if m is None:
            out.append(source[pos:])
            break
        tok = m.group(0)
        start = m.start()
        if tok == "/*":
            if start > pos:
                out.append(source[pos:start])
            block_depth = 1
            block_start = start
            pos = m.end()
        elif tok == "*/":
            # Stray `*/` outside a block comment is preserved verbatim.
            out.append(source[pos : m.end()])
            pos = m.end()
        else:
            if start > pos:
                out.append(source[pos:start])
            out.append(" " * (m.end() - start))
            pos = m.end()

    return "".join(out)


def _parse_wgsl_int(expr: str, consts: Mapping[str, int]) -> int | None:
    """Parse a WGSL integer literal or known module-scope integer `const`."""
    cleaned = expr.strip()
    if not cleaned:
        return None
    if cleaned in consts:
        return consts[cleaned]
    match = _INT_LITERAL_RE.fullmatch(cleaned)
    if not match:
        return None
    sign_str, digits = match.groups()
    value = int(digits, 16) if digits.lower().startswith("0x") else int(digits, 10)
    return -value if sign_str == "-" else value


def _skip_ws(text: str, pos: int) -> int:
    match = _WS_RE.match(text, pos)
    return match.end() if match else pos


def _consume_balanced(text: str, pos: int, open_ch: str, close_ch: str) -> tuple[str, int]:
    """Consume a balanced delimiter pair starting at `pos`; return `(inner, next_pos)`."""
    n = len(text)
    if pos >= n or text[pos] != open_ch:
        return "", pos
    depth = 1
    start = pos + 1
    pat = _BALANCED_DELIM_RE.get(open_ch)
    if pat is not None and (
        (open_ch == "{" and close_ch == "}")
        or (open_ch == "(" and close_ch == ")")
        or (open_ch == "<" and close_ch == ">")
        or (open_ch == "[" and close_ch == "]")
    ):
        for m in pat.finditer(text, start):
            if m.group(0) == open_ch:
                depth += 1
            else:
                depth -= 1
                if depth == 0:
                    return text[start : m.start()], m.end()
        return text[start:], n

    i = start
    while i < n and depth > 0:
        ch = text[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
        i += 1
    end = i - 1 if depth == 0 else i
    return text[start:end], i


def _split_top_level_csv(text: str) -> list[str]:
    """Split comma-separated arguments respecting nested `()`, `<>`, `[]`."""
    parts: list[str] = []
    buf: list[str] = []
    paren = 0
    angle = 0
    bracket = 0
    for ch in text:
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "<":
            angle += 1
        elif ch == ">":
            angle = max(0, angle - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)

        if ch == "," and paren == 0 and angle == 0 and bracket == 0:
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _classify_resource_kind(
    address_space: str | None,
    type_expr: str,
) -> str:
    """Classify a WGSL `@group/@binding` var into WebGPU resource categories."""
    if address_space == "uniform":
        return "uniform_buffer"
    if address_space == "storage":
        return "storage_buffer"

    # Unwrap optional binding_array<T> / array<T, N> to inspect the element resource type.
    normalized_type = type_expr.strip()
    for wrapper in ("binding_array<", "array<"):
        if normalized_type.startswith(wrapper) and normalized_type.endswith(">"):
            inner = normalized_type[len(wrapper) : -1]
            inner_parts = _split_top_level_csv(inner)
            if inner_parts:
                normalized_type = inner_parts[0].strip()

    base_match = _IDENT_RE.match(normalized_type)
    base_type = base_match.group(0) if base_match else ""

    if base_type.startswith("texture_storage_"):
        return "storage_texture"
    if base_type.startswith("texture_"):
        return "sampled_texture"
    if base_type in ("sampler", "sampler_comparison"):
        return "sampler"
    return "unknown"


def _parse_workgroup_size_attr(
    raw_args: str,
    consts: Mapping[str, int],
) -> tuple[tuple[int, int, int] | None, int | None]:
    """Parse `@workgroup_size(x, y?, z?)` arguments into `(dims, invocations)`."""
    args = _split_top_level_csv(raw_args)
    if not (1 <= len(args) <= 3):
        return None, None
    parsed: list[int] = []
    for arg in args:
        val = _parse_wgsl_int(arg, consts)
        if val is None:
            return None, None
        parsed.append(val)
    while len(parsed) < 3:
        parsed.append(1)
    dims = (parsed[0], parsed[1], parsed[2])
    invocations = dims[0] * dims[1] * dims[2]
    return dims, invocations


def _scan_module_declarations(
    code: str,
    consts: Mapping[str, int],
) -> tuple[list[EntryPointInfo], list[ResourceBinding]]:
    """Scan module-scope WGSL declarations for entry points and resource bindings."""
    entry_points: list[EntryPointInfo] = []
    bindings: list[ResourceBinding] = []

    pending_attrs: list[tuple[str, str | None]] = []
    pos = 0
    n = len(code)

    while pos < n:
        pos = _skip_ws(code, pos)
        if pos >= n:
            break

        ch = code[pos]

        # Skip any unexpected top-level block cleanly.
        if ch == "{":
            _, pos = _consume_balanced(code, pos, "{", "}")
            pending_attrs.clear()
            continue

        if ch == ";":
            pending_attrs.clear()
            pos += 1
            continue

        # Collect module-scope attribute: @name or @name(...)
        if ch == "@":
            pos += 1
            pos = _skip_ws(code, pos)
            name_match = _IDENT_RE.match(code, pos)
            if not name_match:
                pos += 1
                continue
            attr_name = name_match.group(0)
            pos = _skip_ws(code, name_match.end())
            attr_args: str | None = None
            if pos < n and code[pos] == "(":
                attr_args, pos = _consume_balanced(code, pos, "(", ")")
            pending_attrs.append((attr_name, attr_args))
            continue

        # Identifier / keyword at module scope
        ident_match = _IDENT_RE.match(code, pos)
        if not ident_match:
            pos += 1
            continue

        keyword = ident_match.group(0)
        pos = ident_match.end()

        if keyword == "fn":
            pos = _skip_ws(code, pos)
            fn_match = _IDENT_RE.match(code, pos)
            fn_name = fn_match.group(0) if fn_match else "<anonymous>"
            if fn_match:
                pos = fn_match.end()

            fn_stages: list[str] = []
            wg_size: tuple[int, int, int] | None = None
            wg_invocations: int | None = None
            wg_raw: str | None = None

            for attr_name, attr_args in pending_attrs:
                if attr_name in STAGE_NAME_TO_ENUM:
                    if attr_name not in fn_stages:
                        fn_stages.append(attr_name)
                elif attr_name == "stage" and attr_args is not None:
                    legacy_stage = attr_args.strip().lower()
                    if legacy_stage in STAGE_NAME_TO_ENUM and legacy_stage not in fn_stages:
                        fn_stages.append(legacy_stage)
                elif attr_name == "workgroup_size" and attr_args is not None:
                    wg_raw = attr_args.strip()
                    wg_size, wg_invocations = _parse_workgroup_size_attr(attr_args, consts)

            for stage_name in fn_stages:
                entry_points.append(
                    EntryPointInfo(
                        name=fn_name,
                        stage=stage_name,
                        workgroup_size=wg_size if stage_name == "compute" else None,
                        workgroup_invocations=wg_invocations if stage_name == "compute" else None,
                        workgroup_size_raw=wg_raw if stage_name == "compute" else None,
                    )
                )

            pending_attrs.clear()

            # Skip function signature up to `{` (or `;` on malformed snippets), then skip body.
            paren_depth = 0
            found_body = False
            for m in _FN_SIG_DELIM_RE.finditer(code, pos):
                c = m.group(0)
                if c == "(":
                    paren_depth += 1
                elif c == ")":
                    if paren_depth > 0:
                        paren_depth -= 1
                elif c == "{" and paren_depth == 0:
                    _, pos = _consume_balanced(code, m.start(), "{", "}")
                    found_body = True
                    break
                elif c == ";" and paren_depth == 0:
                    pos = m.end()
                    found_body = True
                    break
            if not found_body:
                pos = n
            continue

        if keyword == "var":
            attrs = list(pending_attrs)
            pending_attrs.clear()

            pos = _skip_ws(code, pos)
            address_space: str | None = None
            access_mode: str | None = None
            if pos < n and code[pos] == "<":
                qual_inner, pos = _consume_balanced(code, pos, "<", ">")
                qual_parts = [p.strip() for p in _split_top_level_csv(qual_inner)]
                if qual_parts:
                    address_space = qual_parts[0]
                if len(qual_parts) > 1:
                    access_mode = qual_parts[1]
                pos = _skip_ws(code, pos)

            var_match = _IDENT_RE.match(code, pos)
            var_name = var_match.group(0) if var_match else "<anonymous>"
            if var_match:
                pos = var_match.end()
            pos = _skip_ws(code, pos)

            type_expr = ""
            if pos < n and code[pos] == ":":
                pos += 1
                type_start = pos
                angle = 0
                paren = 0
                bracket = 0
                found_type_end = False
                for m in _VAR_TYPE_DELIM_RE.finditer(code, pos):
                    c = m.group(0)
                    if c == "<":
                        angle += 1
                    elif c == ">":
                        if angle > 0:
                            angle -= 1
                    elif c == "(":
                        paren += 1
                    elif c == ")":
                        if paren > 0:
                            paren -= 1
                    elif c == "[":
                        bracket += 1
                    elif c == "]":
                        if bracket > 0:
                            bracket -= 1
                    elif angle == 0 and paren == 0 and bracket == 0:
                        pos = m.start()
                        found_type_end = True
                        break
                if not found_type_end:
                    pos = n
                type_expr = _WS_RE.sub(" ", code[type_start:pos]).strip()

            # Advance to statement terminator `;`.
            paren = 0
            bracket = 0
            while pos < n:
                m = _VAR_TERM_DELIM_RE.search(code, pos)
                if m is None:
                    pos = n
                    break
                c = m.group(0)
                if c == "(":
                    paren += 1
                    pos = m.end()
                elif c == ")":
                    if paren > 0:
                        paren -= 1
                    pos = m.end()
                elif c == "[":
                    bracket += 1
                    pos = m.end()
                elif c == "]":
                    if bracket > 0:
                        bracket -= 1
                    pos = m.end()
                elif c == "{":
                    _, pos = _consume_balanced(code, m.start(), "{", "}")
                elif c == ";" and paren == 0 and bracket == 0:
                    pos = m.end()
                    break
                else:
                    pos = m.end()

            group_val: int | None = None
            binding_val: int | None = None
            for attr_name, attr_args in attrs:
                if attr_name == "group" and attr_args is not None:
                    group_val = _parse_wgsl_int(attr_args, consts)
                elif attr_name == "binding" and attr_args is not None:
                    binding_val = _parse_wgsl_int(attr_args, consts)

            if group_val is not None and binding_val is not None:
                kind = _classify_resource_kind(address_space, type_expr)
                bindings.append(
                    ResourceBinding(
                        group=group_val,
                        binding=binding_val,
                        name=var_name,
                        kind=kind,
                        address_space=address_space,
                        access_mode=access_mode,
                        type_expr=type_expr,
                    )
                )
            continue

        # Other module-scope constructs (struct, alias, const, override, enable, diagnostic, etc.)
        # Clear pending_attrs only when we finish a declaration block or statement.
        if keyword in ("struct", "alias", "const", "override", "enable", "requires", "diagnostic", "const_assert"):
            pending_attrs.clear()
            m = _DECL_TERM_RE.search(code, pos)
            if m is None:
                pos = n
            elif m.group(0) == "{":
                _, pos = _consume_balanced(code, m.start(), "{", "}")
            else:
                pos = m.end()
            continue

    return entry_points, bindings


def analyze_wgsl(
    source: str,
    shader_hash: int,
    *,
    limits: WebGpuLimits | None = None,
    pack_stage: str | None = None,
    _wgsl_bytes: int | None = None,
) -> ShaderAudit:
    """Statically analyze a WGSL source string for stages, bindings, features, and WebGPU limits."""
    active_limits = limits if limits is not None else DEFAULT_WEBGPU_LIMITS
    normalized_hash = normalize_shader_hash(shader_hash)
    wgsl_bytes = _wgsl_bytes if _wgsl_bytes is not None else len(source.encode("utf-8"))

    stripped = strip_wgsl_comments(source)

    # Extract `enable ...;` directives.
    enabled_set: set[str] = set()
    for match in _ENABLE_RE.finditer(stripped):
        for token in match.group(1).split(","):
            name = token.strip()
            if name:
                enabled_set.add(name)
    enabled_features = tuple(sorted(enabled_set))
    experimental_features = tuple(
        feat for feat in enabled_features if feat.startswith("chromium_experimental_")
    )
    has_f16 = "f16" in enabled_set or "subgroups_f16" in enabled_set
    has_subgroups = (
        "subgroups" in enabled_set
        or "subgroups_f16" in enabled_set
        or any(feat.startswith("chromium_experimental_subgroup") for feat in enabled_set)
    )

    # Extract module-scope integer constants for resolving `@workgroup_size` / `@group` / `@binding`.
    consts: dict[str, int] = {}
    for const_match in _CONST_INT_RE.finditer(stripped):
        cname, cval = const_match.groups()
        parsed_val = _parse_wgsl_int(cval, consts)
        if parsed_val is not None:
            consts[cname] = parsed_val

    entry_points, bindings = _scan_module_declarations(stripped, consts)

    seen_stages: list[str] = []
    for ep in entry_points:
        if ep.stage not in seen_stages:
            seen_stages.append(ep.stage)

    bindings_per_group: dict[int, int] = {}
    max_group_index: int | None = None
    uniform_buffer_count = 0
    storage_buffer_count = 0
    sampled_texture_count = 0
    storage_texture_count = 0
    sampler_count = 0

    for binding in bindings:
        bindings_per_group[binding.group] = bindings_per_group.get(binding.group, 0) + 1
        if max_group_index is None or binding.group > max_group_index:
            max_group_index = binding.group
        if binding.kind == "uniform_buffer":
            uniform_buffer_count += 1
        elif binding.kind == "storage_buffer":
            storage_buffer_count += 1
        elif binding.kind == "sampled_texture":
            sampled_texture_count += 1
        elif binding.kind == "storage_texture":
            storage_texture_count += 1
        elif binding.kind == "sampler":
            sampler_count += 1

    texture_count = sampled_texture_count + storage_texture_count

    workgroup_sizes = tuple(
        ep.workgroup_size for ep in entry_points if ep.workgroup_size is not None
    )
    invocations_list = [
        ep.workgroup_invocations
        for ep in entry_points
        if ep.workgroup_invocations is not None
    ]
    max_workgroup_invocations = max(invocations_list) if invocations_list else None

    # Evaluate WebGPU default-limit and policy violations.
    violations: list[BudgetViolation] = []

    # 1. Bind group index and per-group binding count limits + duplicate (group, binding) detection.
    seen_pairs: set[tuple[int, int]] = set()
    reported_bad_groups: set[int] = set()
    for binding in bindings:
        if binding.group < 0 or binding.group >= active_limits.max_bind_groups:
            if binding.group not in reported_bad_groups:
                reported_bad_groups.add(binding.group)
                violations.append(
                    BudgetViolation(
                        shader_hash=normalized_hash,
                        code="bind_group_index_exceeded",
                        message=(
                            f"@group({binding.group}) exceeds WebGPU maxBindGroups "
                            f"({active_limits.max_bind_groups}; valid range 0..{active_limits.max_bind_groups - 1})"
                        ),
                        limit=active_limits.max_bind_groups - 1,
                        actual=binding.group,
                        detail=binding.name,
                    )
                )
        if binding.binding < 0:
            violations.append(
                BudgetViolation(
                    shader_hash=normalized_hash,
                    code="invalid_binding_index",
                    message=f"@binding({binding.binding}) must be non-negative",
                    limit=0,
                    actual=binding.binding,
                    detail=binding.name,
                )
            )
        pair = (binding.group, binding.binding)
        if pair in seen_pairs:
            violations.append(
                BudgetViolation(
                    shader_hash=normalized_hash,
                    code="duplicate_binding",
                    message=f"duplicate resource binding @group({binding.group}) @binding({binding.binding})",
                    detail=binding.name,
                )
            )
        else:
            seen_pairs.add(pair)

    for group_idx, count in sorted(bindings_per_group.items()):
        if count > active_limits.max_bindings_per_bind_group:
            violations.append(
                BudgetViolation(
                    shader_hash=normalized_hash,
                    code="bindings_per_group_exceeded",
                    message=(
                        f"group {group_idx} declares {count} bindings "
                        f"(limit: {active_limits.max_bindings_per_bind_group})"
                    ),
                    limit=active_limits.max_bindings_per_bind_group,
                    actual=count,
                    detail=f"group={group_idx}",
                )
            )

    # 2. Per-stage resource binding count limits.
    if storage_buffer_count > active_limits.max_storage_buffers_per_shader_stage:
        violations.append(
            BudgetViolation(
                shader_hash=normalized_hash,
                code="storage_buffers_per_stage_exceeded",
                message=(
                    f"storage buffers ({storage_buffer_count}) exceed WebGPU default limit "
                    f"({active_limits.max_storage_buffers_per_shader_stage})"
                ),
                limit=active_limits.max_storage_buffers_per_shader_stage,
                actual=storage_buffer_count,
            )
        )

    if uniform_buffer_count > active_limits.max_uniform_buffers_per_shader_stage:
        violations.append(
            BudgetViolation(
                shader_hash=normalized_hash,
                code="uniform_buffers_per_stage_exceeded",
                message=(
                    f"uniform buffers ({uniform_buffer_count}) exceed WebGPU default limit "
                    f"({active_limits.max_uniform_buffers_per_shader_stage})"
                ),
                limit=active_limits.max_uniform_buffers_per_shader_stage,
                actual=uniform_buffer_count,
            )
        )

    if sampled_texture_count > active_limits.max_sampled_textures_per_shader_stage:
        violations.append(
            BudgetViolation(
                shader_hash=normalized_hash,
                code="sampled_textures_per_stage_exceeded",
                message=(
                    f"sampled textures ({sampled_texture_count}) exceed WebGPU default limit "
                    f"({active_limits.max_sampled_textures_per_shader_stage})"
                ),
                limit=active_limits.max_sampled_textures_per_shader_stage,
                actual=sampled_texture_count,
            )
        )

    if storage_texture_count > active_limits.max_storage_textures_per_shader_stage:
        violations.append(
            BudgetViolation(
                shader_hash=normalized_hash,
                code="storage_textures_per_stage_exceeded",
                message=(
                    f"storage textures ({storage_texture_count}) exceed WebGPU default limit "
                    f"({active_limits.max_storage_textures_per_shader_stage})"
                ),
                limit=active_limits.max_storage_textures_per_shader_stage,
                actual=storage_texture_count,
            )
        )

    if sampler_count > active_limits.max_samplers_per_shader_stage:
        violations.append(
            BudgetViolation(
                shader_hash=normalized_hash,
                code="samplers_per_stage_exceeded",
                message=(
                    f"samplers ({sampler_count}) exceed WebGPU default limit "
                    f"({active_limits.max_samplers_per_shader_stage})"
                ),
                limit=active_limits.max_samplers_per_shader_stage,
                actual=sampler_count,
            )
        )

    # 3. Compute workgroup dimension & total invocation limits.
    for ep in entry_points:
        if ep.workgroup_size is None:
            continue
        wx, wy, wz = ep.workgroup_size
        if wx <= 0 or wy <= 0 or wz <= 0:
            violations.append(
                BudgetViolation(
                    shader_hash=normalized_hash,
                    code="workgroup_size_invalid",
                    message=f"entry point '{ep.name}' has non-positive @workgroup_size({wx}, {wy}, {wz})",
                    actual=f"{wx}x{wy}x{wz}",
                    detail=ep.name,
                )
            )
            continue

        if wx > active_limits.max_compute_workgroup_size_x:
            violations.append(
                BudgetViolation(
                    shader_hash=normalized_hash,
                    code="workgroup_size_x_exceeded",
                    message=(
                        f"entry point '{ep.name}' @workgroup_size.x ({wx}) exceeds WebGPU limit "
                        f"({active_limits.max_compute_workgroup_size_x})"
                    ),
                    limit=active_limits.max_compute_workgroup_size_x,
                    actual=wx,
                    detail=ep.name,
                )
            )
        if wy > active_limits.max_compute_workgroup_size_y:
            violations.append(
                BudgetViolation(
                    shader_hash=normalized_hash,
                    code="workgroup_size_y_exceeded",
                    message=(
                        f"entry point '{ep.name}' @workgroup_size.y ({wy}) exceeds WebGPU limit "
                        f"({active_limits.max_compute_workgroup_size_y})"
                    ),
                    limit=active_limits.max_compute_workgroup_size_y,
                    actual=wy,
                    detail=ep.name,
                )
            )
        if wz > active_limits.max_compute_workgroup_size_z:
            violations.append(
                BudgetViolation(
                    shader_hash=normalized_hash,
                    code="workgroup_size_z_exceeded",
                    message=(
                        f"entry point '{ep.name}' @workgroup_size.z ({wz}) exceeds WebGPU limit "
                        f"({active_limits.max_compute_workgroup_size_z})"
                    ),
                    limit=active_limits.max_compute_workgroup_size_z,
                    actual=wz,
                    detail=ep.name,
                )
            )

        invocations = wx * wy * wz
        if invocations > active_limits.max_compute_invocations_per_workgroup:
            violations.append(
                BudgetViolation(
                    shader_hash=normalized_hash,
                    code="workgroup_invocations_exceeded",
                    message=(
                        f"entry point '{ep.name}' @workgroup_size({wx}, {wy}, {wz}) = {invocations} "
                        f"invocations exceeds WebGPU limit ({active_limits.max_compute_invocations_per_workgroup})"
                    ),
                    limit=active_limits.max_compute_invocations_per_workgroup,
                    actual=invocations,
                    detail=ep.name,
                )
            )

    # 4. Non-standard experimental Chromium WGSL extensions.
    if active_limits.disallow_experimental_features:
        for feat in experimental_features:
            violations.append(
                BudgetViolation(
                    shader_hash=normalized_hash,
                    code="experimental_feature",
                    message=f"non-standard experimental WGSL extension enabled: {feat}",
                    actual=feat,
                )
            )

    # 5. Stage consistency against WGPK entry table metadata (if supplied and entry points exist).
    if pack_stage is not None and seen_stages and pack_stage not in seen_stages:
        violations.append(
            BudgetViolation(
                shader_hash=normalized_hash,
                code="stage_mismatch",
                message=(
                    f"WGPK entry declares stage '{pack_stage}' but WGSL defines stages "
                    f"{', '.join(seen_stages)}"
                ),
                limit=pack_stage,
                actual=",".join(seen_stages),
            )
        )

    return ShaderAudit(
        shader_hash=normalized_hash,
        wgsl_bytes=wgsl_bytes,
        pack_stage=pack_stage,
        stages=tuple(seen_stages),
        entry_points=tuple(entry_points),
        bindings=tuple(bindings),
        max_group_index=max_group_index,
        bindings_per_group=dict(sorted(bindings_per_group.items())),
        uniform_buffer_count=uniform_buffer_count,
        storage_buffer_count=storage_buffer_count,
        sampled_texture_count=sampled_texture_count,
        storage_texture_count=storage_texture_count,
        texture_count=texture_count,
        sampler_count=sampler_count,
        workgroup_sizes=workgroup_sizes,
        max_workgroup_invocations=max_workgroup_invocations,
        enabled_features=enabled_features,
        experimental_features=experimental_features,
        has_f16=has_f16,
        has_subgroups=has_subgroups,
        violations=tuple(violations),
    )


# ---------------------------------------------------------------------------
# Pack inspection and pack-to-pack diff
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PackInspectReport:
    """Structured summary of inspecting a binary `.wgsl.pack` bundle."""

    source: str
    version: int
    flags: int
    pack_bytes: int
    entry_count: int
    total_wgsl_bytes: int
    stage_counts: dict[str, int]
    feature_histogram: dict[str, int]
    violations: tuple[BudgetViolation, ...]
    shaders: tuple[ShaderAudit, ...]
    limits: WebGpuLimits

    @property
    def clean(self) -> bool:
        return len(self.violations) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "version": self.version,
            "flags": self.flags,
            "packBytes": self.pack_bytes,
            "entryCount": self.entry_count,
            "totalWgslBytes": self.total_wgsl_bytes,
            "stageCounts": dict(self.stage_counts),
            "featureHistogram": dict(self.feature_histogram),
            "violationCount": len(self.violations),
            "violations": [v.to_dict() for v in self.violations],
            "shaders": [s.to_dict() for s in self.shaders],
            "limits": self.limits.to_dict(),
            "clean": self.clean,
        }


@dataclass(frozen=True)
class ChangedShaderDiff:
    """Per-shader diff details for a hash present in both packs with differences."""

    shader_hash: int
    stage_before: str
    stage_after: str
    bytes_before: int
    bytes_after: int
    byte_delta: int
    source_changed: bool
    audit_changed: bool
    violations_before: int
    violations_after: int
    added_features: tuple[str, ...]
    removed_features: tuple[str, ...]

    @property
    def hash_hex(self) -> str:
        return format_shader_hash(self.shader_hash)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hash": self.hash_hex,
            "stageBefore": self.stage_before,
            "stageAfter": self.stage_after,
            "bytesBefore": self.bytes_before,
            "bytesAfter": self.bytes_after,
            "byteDelta": self.byte_delta,
            "sourceChanged": self.source_changed,
            "auditChanged": self.audit_changed,
            "violationsBefore": self.violations_before,
            "violationsAfter": self.violations_after,
            "addedFeatures": list(self.added_features),
            "removedFeatures": list(self.removed_features),
        }


@dataclass(frozen=True)
class PackDiffReport:
    """Structured diff between two binary `.wgsl.pack` bundles."""

    pack_a: str
    pack_b: str
    entry_count_a: int
    entry_count_b: int
    total_wgsl_bytes_a: int
    total_wgsl_bytes_b: int
    pack_bytes_a: int
    pack_bytes_b: int
    added_hashes: tuple[int, ...]
    removed_hashes: tuple[int, ...]
    changed_hashes: tuple[int, ...]
    unchanged_count: int
    byte_delta: int
    pack_byte_delta: int
    changed: tuple[ChangedShaderDiff, ...]
    stage_count_delta: dict[str, int]
    violation_count_a: int
    violation_count_b: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "packA": self.pack_a,
            "packB": self.pack_b,
            "entryCountA": self.entry_count_a,
            "entryCountB": self.entry_count_b,
            "entryCountDelta": self.entry_count_b - self.entry_count_a,
            "totalWgslBytesA": self.total_wgsl_bytes_a,
            "totalWgslBytesB": self.total_wgsl_bytes_b,
            "byteDelta": self.byte_delta,
            "packBytesA": self.pack_bytes_a,
            "packBytesB": self.pack_bytes_b,
            "packByteDelta": self.pack_byte_delta,
            "addedHashes": [format_shader_hash(h) for h in self.added_hashes],
            "removedHashes": [format_shader_hash(h) for h in self.removed_hashes],
            "changedHashes": [format_shader_hash(h) for h in self.changed_hashes],
            "unchangedCount": self.unchanged_count,
            "changed": [item.to_dict() for item in self.changed],
            "stageCountDelta": dict(self.stage_count_delta),
            "violationCountA": self.violation_count_a,
            "violationCountB": self.violation_count_b,
            "violationDelta": self.violation_count_b - self.violation_count_a,
        }


def _parse_wgpk_toc_stream(stream: BinaryIO, total_len: int) -> WgpkToc:
    """Read and validate only the WGPK v1/v2 header + TOC from a seekable binary stream."""
    stream.seek(0)
    if total_len < PACK_HEADER_BYTES:
        raise WgpkParseError(
            f"WGPK pack truncated: {total_len} bytes (minimum header size: {PACK_HEADER_BYTES})",
            code="truncated_header",
            offset=0,
        )
    header = _read_exact(stream, PACK_HEADER_BYTES)
    if len(header) < PACK_HEADER_BYTES:
        raise WgpkParseError(
            f"WGPK header truncated: read {len(header)} of {PACK_HEADER_BYTES} bytes",
            code="truncated_header",
            offset=0,
        )
    magic, version, entry_count, flags = PACK_HEADER_STRUCT.unpack_from(header, 0)
    if magic != PACK_MAGIC:
        raise WgpkParseError(
            f"invalid WGPK magic {magic!r} (expected {PACK_MAGIC!r})",
            code="invalid_magic",
            offset=0,
        )
    if version not in SUPPORTED_PACK_VERSIONS:
        raise WgpkParseError(
            f"unsupported WGPK version {version} (expected 1 or 2)",
            code="unsupported_version",
            offset=4,
        )

    max_addr = _max_addressable_bytes(version)
    entry_bytes = _entry_bytes(version)
    table_bytes = entry_count * entry_bytes
    data_start = PACK_HEADER_BYTES + table_bytes
    if data_start > max_addr:
        raise WgpkParseError(
            f"WGPK v{version} entry table end {data_start} exceeds addressable limit {max_addr}",
            code="out_of_bounds",
            offset=PACK_HEADER_BYTES,
        )
    if total_len < data_start:
        raise WgpkParseError(
            f"WGPK pack truncated: {total_len} bytes "
            f"(header + {entry_count} entry records require {data_start} bytes)",
            code="truncated_table",
            offset=PACK_HEADER_BYTES,
        )

    entries: list[WgpkTocEntry] = []
    non_empty_ranges: list[tuple[int, int, int]] = []
    entries_append = entries.append
    ranges_append = non_empty_ranges.append
    stage_by_code = {1: ShaderStage.VERTEX, 2: ShaderStage.FRAGMENT, 3: ShaderStage.COMPUTE}
    try:
        for idx, shader_hash, stage_raw, offset, length in _wgpk_io.iter_toc_chunks(
            stream, version, entry_count
        ):
            stage = stage_by_code.get(stage_raw)
            if stage is None:
                rec_off = idx * entry_bytes
                raise WgpkParseError(
                    f"invalid shader stage value {stage_raw} at entry {idx}",
                    code="invalid_stage",
                    entry_index=idx,
                    offset=PACK_HEADER_BYTES + rec_off + 8,
                )

            end = offset + length
            if offset < data_start or offset > max_addr or end > max_addr or end > total_len:
                rec_off = idx * entry_bytes
                raise WgpkParseError(
                    f"entry {idx} payload [{offset}..+{length}] exceeds pack bounds "
                    f"(valid payload range: [{data_start}..{min(total_len, max_addr)}])",
                    code="out_of_bounds",
                    entry_index=idx,
                    offset=PACK_HEADER_BYTES + rec_off + 12,
                )
            if length > 0:
                ranges_append((offset, end, idx))
            entries_append(
                WgpkTocEntry(hash=shader_hash, stage=stage, offset=offset, length=length)
            )
    except EOFError as exc:
        raise WgpkParseError(
            f"WGPK entry table truncated: {exc}",
            code="truncated_table",
            offset=PACK_HEADER_BYTES,
        ) from exc

    if len(non_empty_ranges) > 1:
        non_empty_ranges.sort(key=lambda item: (item[0], item[1]))
        for prev, curr in zip(non_empty_ranges, non_empty_ranges[1:]):
            if curr[0] < prev[1]:
                raise WgpkParseError(
                    f"overlapping payload ranges between entry {prev[2]} [{prev[0]}..{prev[1]}) "
                    f"and entry {curr[2]} [{curr[0]}..{curr[1]})",
                    code="overlapping_payloads",
                    entry_index=curr[2],
                    offset=curr[0],
                )

    return WgpkToc(
        version=version,
        flags=flags,
        byte_length=total_len,
        entries=tuple(entries),
    )


def _inspect_wgpk_stream(
    stream: BinaryIO,
    total_len: int,
    *,
    limits: WebGpuLimits,
    source_label: str,
    collect_digests: bool = False,
) -> tuple[PackInspectReport, dict[int, tuple[WgpkTocEntry, ShaderAudit, bytes]] | None]:
    """Stream-inspect a WGPK v1/v2 stream one shader payload at a time (constant WGSL RAM)."""
    toc = _parse_wgpk_toc_stream(stream, total_len)

    stage_counts = {stage: 0 for stage in STAGE_ORDER}
    feature_counter: Counter[str] = Counter()
    audits: list[ShaderAudit] = []
    all_violations: list[BudgetViolation] = []
    seen_hashes: set[int] = set()
    total_wgsl_bytes = 0
    diff_map: dict[int, tuple[WgpkTocEntry, ShaderAudit, bytes]] | None = (
        {} if collect_digests else None
    )

    stream_pos = PACK_HEADER_BYTES + toc.entry_count * _entry_bytes(toc.version)
    max_reusable_len = 8 * 1024 * 1024
    reusable_buf = bytearray(min(max_reusable_len, max((e.length for e in toc.entries if e.length <= max_reusable_len), default=0)))
    reusable_mv = memoryview(reusable_buf)
    empty_sha256 = hashlib.sha256(b"").digest() if collect_digests else b""

    for idx, entry in enumerate(toc.entries):
        length = entry.length
        if length > 0:
            if entry.offset != stream_pos:
                stream.seek(entry.offset)
                stream_pos = entry.offset
            if length <= len(reusable_buf):
                view = reusable_mv[:length]
                got = _wgpk_io.read_into_exact(stream, view)
                stream_pos += got
                if got != length:
                    raise WgpkParseError(
                        f"entry {idx} payload short read: {got} bytes "
                        f"(expected {length})",
                        code="out_of_bounds",
                        entry_index=idx,
                        offset=entry.offset,
                    )
                try:
                    wgsl, _ = codecs.utf_8_decode(view, "strict", True)
                except UnicodeDecodeError as exc:
                    raise WgpkParseError(
                        f"entry {idx} payload is not valid UTF-8: {exc.reason}",
                        code="invalid_utf8",
                        entry_index=idx,
                        offset=entry.offset + exc.start,
                    ) from exc
                payload_digest = hashlib.sha256(view).digest() if collect_digests else b""
            else:
                payload_bytes = _read_exact(stream, length)
                stream_pos += len(payload_bytes)
                if len(payload_bytes) != length:
                    raise WgpkParseError(
                        f"entry {idx} payload short read: {len(payload_bytes)} bytes "
                        f"(expected {length})",
                        code="out_of_bounds",
                        entry_index=idx,
                        offset=entry.offset,
                    )
                try:
                    wgsl = payload_bytes.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise WgpkParseError(
                        f"entry {idx} payload is not valid UTF-8: {exc.reason}",
                        code="invalid_utf8",
                        entry_index=idx,
                        offset=entry.offset + exc.start,
                    ) from exc
                payload_digest = hashlib.sha256(payload_bytes).digest() if collect_digests else b""
                del payload_bytes
        else:
            wgsl = ""
            payload_digest = empty_sha256

        stage_counts[entry.stage_name] += 1
        total_wgsl_bytes += length
        audit = analyze_wgsl(
            wgsl,
            entry.hash,
            limits=limits,
            pack_stage=entry.stage_name,
            _wgsl_bytes=length,
        )
        # Drop WGSL text immediately after summarizing so peak RAM stays bounded.
        del wgsl

        audits.append(audit)
        if diff_map is not None:
            diff_map[entry.hash] = (entry, audit, payload_digest)

        for feat in audit.enabled_features:
            feature_counter[feat] += 1

        if entry.hash in seen_hashes:
            all_violations.append(
                BudgetViolation(
                    shader_hash=entry.hash,
                    code="duplicate_shader_hash",
                    message=f"duplicate shader hash {entry.hash_hex} in WGPK entry table",
                )
            )
        else:
            seen_hashes.add(entry.hash)

        all_violations.extend(audit.violations)

    feature_histogram = dict(sorted(feature_counter.items()))
    report = PackInspectReport(
        source=source_label,
        version=toc.version,
        flags=toc.flags,
        pack_bytes=toc.byte_length,
        entry_count=toc.entry_count,
        total_wgsl_bytes=total_wgsl_bytes,
        stage_counts=stage_counts,
        feature_histogram=feature_histogram,
        violations=tuple(all_violations),
        shaders=tuple(audits),
        limits=limits,
    )
    return report, diff_map


def _inspect_bundle_for_diff(
    bundle: WgpkBundle,
    *,
    limits: WebGpuLimits,
    source_label: str,
    collect_digests: bool = False,
) -> tuple[PackInspectReport, dict[int, tuple[WgpkTocEntry, ShaderAudit, bytes]] | None]:
    """Inspect an in-memory `WgpkBundle` without re-parsing binary bytes."""
    stage_counts = {stage: 0 for stage in STAGE_ORDER}
    feature_counter: Counter[str] = Counter()
    audits: list[ShaderAudit] = []
    all_violations: list[BudgetViolation] = []
    seen_hashes: set[int] = set()
    diff_map: dict[int, tuple[WgpkTocEntry, ShaderAudit, bytes]] | None = (
        {} if collect_digests else None
    )

    for entry in bundle.entries:
        stage_counts[entry.stage_name] += 1
        audit = analyze_wgsl(
            entry.wgsl,
            entry.hash,
            limits=limits,
            pack_stage=entry.stage_name,
        )
        audits.append(audit)
        if diff_map is not None:
            toc_entry = WgpkTocEntry(
                hash=entry.hash,
                stage=entry.stage,
                offset=entry.offset,
                length=entry.length,
            )
            diff_map[entry.hash] = (
                toc_entry,
                audit,
                hashlib.sha256(entry.wgsl.encode("utf-8")).digest(),
            )
        for feat in audit.enabled_features:
            feature_counter[feat] += 1

        if entry.hash in seen_hashes:
            all_violations.append(
                BudgetViolation(
                    shader_hash=entry.hash,
                    code="duplicate_shader_hash",
                    message=f"duplicate shader hash {entry.hash_hex} in WGPK entry table",
                )
            )
        else:
            seen_hashes.add(entry.hash)

        all_violations.extend(audit.violations)

    feature_histogram = dict(sorted(feature_counter.items()))
    report = PackInspectReport(
        source=source_label,
        version=bundle.version,
        flags=bundle.flags,
        pack_bytes=bundle.byte_length,
        entry_count=bundle.entry_count,
        total_wgsl_bytes=bundle.total_wgsl_bytes,
        stage_counts=stage_counts,
        feature_histogram=feature_histogram,
        violations=tuple(all_violations),
        shaders=tuple(audits),
        limits=limits,
    )
    return report, diff_map


def _inspect_source(
    path_or_bytes: str | Path | bytes | bytearray | memoryview | WgpkBundle | BinaryIO,
    *,
    limits: WebGpuLimits,
    source_label: str | None = None,
    collect_digests: bool = False,
) -> tuple[PackInspectReport, dict[int, tuple[WgpkTocEntry, ShaderAudit, bytes]] | None]:
    """Stream-inspect a filesystem path, seekable binary stream, bytes buffer, or `WgpkBundle`."""
    if isinstance(path_or_bytes, WgpkBundle):
        return _inspect_bundle_for_diff(
            path_or_bytes,
            limits=limits,
            source_label=sanitize_source_label(source_label),
            collect_digests=collect_digests,
        )
    if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
        label = sanitize_source_label(source_label)
        buf = io.BytesIO(path_or_bytes)
        return _inspect_wgpk_stream(
            buf,
            len(path_or_bytes),
            limits=limits,
            source_label=label,
            collect_digests=collect_digests,
        )
    if isinstance(path_or_bytes, (str, Path)):
        path = Path(path_or_bytes)
        label = sanitize_source_label(source_label if source_label is not None else path)
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            total_len = fh.tell()
            return _inspect_wgpk_stream(
                fh,
                total_len,
                limits=limits,
                source_label=label,
                collect_digests=collect_digests,
            )
    if _is_binary_stream(path_or_bytes):
        label = sanitize_source_label(source_label)
        path_or_bytes.seek(0, os.SEEK_END)
        total_len = path_or_bytes.tell()
        return _inspect_wgpk_stream(
            path_or_bytes,
            total_len,
            limits=limits,
            source_label=label,
            collect_digests=collect_digests,
        )
    raise TypeError(
        f"expected path, seekable binary stream, bytes-like buffer, or WgpkBundle, "
        f"got {type(path_or_bytes).__name__}"
    )


def _load_bundle(
    path_or_bytes: str | Path | bytes | bytearray | memoryview | WgpkBundle,
    *,
    source_label: str | None = None,
) -> tuple[WgpkBundle, str]:
    """Load a `WgpkBundle` from a path, raw bytes, or existing `WgpkBundle`."""
    if isinstance(path_or_bytes, WgpkBundle):
        return path_or_bytes, sanitize_source_label(source_label)
    if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
        return parse_wgpk(path_or_bytes), sanitize_source_label(source_label)
    if isinstance(path_or_bytes, (str, Path)):
        path = Path(path_or_bytes)
        label = sanitize_source_label(source_label if source_label is not None else path)
        raw = path.read_bytes()
        return parse_wgpk(raw), label
    raise TypeError(
        f"expected path, bytes-like buffer, or WgpkBundle, got {type(path_or_bytes).__name__}"
    )


def inspect_pack(
    path_or_bytes: str | Path | bytes | bytearray | memoryview | WgpkBundle | BinaryIO,
    *,
    limits: WebGpuLimits | None = None,
    source_label: str | None = None,
) -> PackInspectReport:
    """Parse and audit all shaders in a `.wgsl.pack` bundle against WebGPU limits.

    Filesystem paths and seekable binary streams are inspected using streaming I/O
    (reading header + TOC, then seeking and auditing one shader payload at a time)
    so multi-GiB WGPK v2 packs do not load all WGSL payloads into RAM.
    """
    active_limits = limits if limits is not None else DEFAULT_WEBGPU_LIMITS
    report, _ = _inspect_source(
        path_or_bytes,
        limits=active_limits,
        source_label=source_label,
        collect_digests=False,
    )
    return report


def _diff_inspected_packs(
    report_a: PackInspectReport,
    map_a: dict[int, tuple[WgpkTocEntry, ShaderAudit, bytes]],
    report_b: PackInspectReport,
    map_b: dict[int, tuple[WgpkTocEntry, ShaderAudit, bytes]],
) -> PackDiffReport:
    """Compute a `PackDiffReport` from two streamed inspection results + payload digests."""
    hashes_a = set(map_a.keys())
    hashes_b = set(map_b.keys())

    added_hashes = tuple(sorted(hashes_b - hashes_a))
    removed_hashes = tuple(sorted(hashes_a - hashes_b))
    common_hashes = sorted(hashes_a & hashes_b)

    changed_hashes: list[int] = []
    changed_details: list[ChangedShaderDiff] = []
    unchanged_count = 0

    for shader_hash in common_hashes:
        entry_a, audit_a, digest_a = map_a[shader_hash]
        entry_b, audit_b, digest_b = map_b[shader_hash]

        source_changed = (
            entry_a.length != entry_b.length
            or digest_a != digest_b
            or entry_a.stage != entry_b.stage
        )
        audit_changed = audit_a != audit_b

        if source_changed or audit_changed:
            changed_hashes.append(shader_hash)
            feats_a = set(audit_a.enabled_features)
            feats_b = set(audit_b.enabled_features)
            changed_details.append(
                ChangedShaderDiff(
                    shader_hash=shader_hash,
                    stage_before=entry_a.stage_name,
                    stage_after=entry_b.stage_name,
                    bytes_before=entry_a.length,
                    bytes_after=entry_b.length,
                    byte_delta=entry_b.length - entry_a.length,
                    source_changed=source_changed,
                    audit_changed=audit_changed,
                    violations_before=len(audit_a.violations),
                    violations_after=len(audit_b.violations),
                    added_features=tuple(sorted(feats_b - feats_a)),
                    removed_features=tuple(sorted(feats_a - feats_b)),
                )
            )
        else:
            unchanged_count += 1

    stage_count_delta = {
        stage: report_b.stage_counts[stage] - report_a.stage_counts[stage]
        for stage in STAGE_ORDER
    }

    return PackDiffReport(
        pack_a=report_a.source,
        pack_b=report_b.source,
        entry_count_a=report_a.entry_count,
        entry_count_b=report_b.entry_count,
        total_wgsl_bytes_a=report_a.total_wgsl_bytes,
        total_wgsl_bytes_b=report_b.total_wgsl_bytes,
        pack_bytes_a=report_a.pack_bytes,
        pack_bytes_b=report_b.pack_bytes,
        added_hashes=added_hashes,
        removed_hashes=removed_hashes,
        changed_hashes=tuple(changed_hashes),
        unchanged_count=unchanged_count,
        byte_delta=report_b.total_wgsl_bytes - report_a.total_wgsl_bytes,
        pack_byte_delta=report_b.pack_bytes - report_a.pack_bytes,
        changed=tuple(changed_details),
        stage_count_delta=stage_count_delta,
        violation_count_a=len(report_a.violations),
        violation_count_b=len(report_b.violations),
    )


def diff_packs(
    pack_a: str | Path | bytes | bytearray | memoryview | WgpkBundle | BinaryIO,
    pack_b: str | Path | bytes | bytearray | memoryview | WgpkBundle | BinaryIO,
    *,
    limits: WebGpuLimits | None = None,
    label_a: str | None = None,
    label_b: str | None = None,
) -> PackDiffReport:
    """Compare two `.wgsl.pack` bundles and compute added/removed/changed shaders and deltas.

    Streams filesystem paths and seekable binary streams one entry at a time using
    per-entry SHA-256 payload digests and audits so multi-GiB WGPK v2 packs are
    never loaded into RAM at once.
    """
    active_limits = limits if limits is not None else DEFAULT_WEBGPU_LIMITS
    report_a, map_a = _inspect_source(
        pack_a, limits=active_limits, source_label=label_a, collect_digests=True
    )
    report_b, map_b = _inspect_source(
        pack_b, limits=active_limits, source_label=label_b, collect_digests=True
    )
    assert map_a is not None and map_b is not None
    return _diff_inspected_packs(report_a, map_a, report_b, map_b)


# ---------------------------------------------------------------------------
# Pipeline dump & reflection sidecar coverage diff (T45 / #931)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DumpStageIdentity:
    """Single unique shader stage identity extracted from a pipeline dump."""

    hash: int
    stage: str   # vertex | fragment | compute | unknown
    origin: str  # native | dxil

    @property
    def hash_hex(self) -> str:
        return format_shader_hash(self.hash)


@dataclass(frozen=True)
class PipelineDumpSummary:
    """Unique shader stage identities discovered in a pipeline dump directory."""

    source: str
    manifest_loaded: bool
    stages: tuple[DumpStageIdentity, ...]


@dataclass(frozen=True)
class ReflectSidecarSummary:
    """Validated stage-reflection sidecar (`<pack>.reflect.json`) hash index."""

    source: str
    schema: str | None
    version: int | None
    stage_hashes: frozenset[int]
    stage_map: dict[int, str]


@dataclass(frozen=True)
class StageCoverageCounts:
    """Coverage counts for one shader stage or origin bucket."""

    dump_total: int
    in_pack: int
    missing_from_pack: int
    in_reflect: int
    missing_from_reflect: int

    def to_dict(self) -> dict[str, int]:
        return {
            "dump_total": self.dump_total,
            "in_pack": self.in_pack,
            "missing_from_pack": self.missing_from_pack,
            "in_reflect": self.in_reflect,
            "missing_from_reflect": self.missing_from_reflect,
        }


@dataclass(frozen=True)
class DumpDiffReport:
    """Sanitized coverage diff of a pipeline dump against a `.wgsl.pack` and `.reflect.json`."""

    pack_source: str
    dump_source: str
    reflect_source: str | None
    reflect_loaded: bool
    manifest_loaded: bool
    pack_entry_count: int
    reflect_stage_count: int
    dump_total_stages: int
    in_pack: int
    missing_from_pack: int
    in_reflect: int
    missing_from_reflect: int
    in_pack_missing_from_reflect: int
    by_stage: dict[str, StageCoverageCounts]
    by_origin: dict[str, StageCoverageCounts]
    max_samples: int
    sample_missing_pack_hashes: tuple[str, ...]
    sample_missing_reflect_hashes: tuple[str, ...]
    pack_version: int = PACK_VERSION
    reflect_version: int | None = None
    missing_native_from_pack: int = 0
    missing_dxil_from_pack: int = 0
    missing_dxil_only_from_pack: int = 0
    missing_native_from_reflect: int = 0
    missing_dxil_from_reflect: int = 0
    missing_dxil_only_from_reflect: int = 0
    sample_missing_native_pack_hashes: tuple[str, ...] = ()
    sample_missing_dxil_pack_hashes: tuple[str, ...] = ()
    sample_missing_native_reflect_hashes: tuple[str, ...] = ()
    sample_missing_dxil_reflect_hashes: tuple[str, ...] = ()

    @property
    def pack_coverage_pct(self) -> float:
        if self.dump_total_stages == 0:
            return 100.0
        return round((self.in_pack / self.dump_total_stages) * 100.0, 2)

    @property
    def reflect_coverage_pct(self) -> float:
        if self.dump_total_stages == 0:
            return 100.0
        return round((self.in_reflect / self.dump_total_stages) * 100.0, 2)

    @property
    def clean(self) -> bool:
        if self.missing_from_pack > 0:
            return False
        if self.reflect_loaded and self.missing_from_reflect > 0:
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": DUMP_DIFF_REPORT_SCHEMA,
            "version": DUMP_DIFF_REPORT_VERSION,
            "source": self.pack_source,
            "pack_version": self.pack_version,
            "dump_source": self.dump_source,
            "reflect_source": self.reflect_source,
            "reflect_loaded": self.reflect_loaded,
            "reflect_version": self.reflect_version,
            "manifest_loaded": self.manifest_loaded,
            "pack_entry_count": self.pack_entry_count,
            "reflect_stage_count": self.reflect_stage_count,
            "dump_total_stages": self.dump_total_stages,
            "in_pack": self.in_pack,
            "missing_from_pack": self.missing_from_pack,
            "missing_native_from_pack": self.missing_native_from_pack,
            "missing_dxil_from_pack": self.missing_dxil_from_pack,
            "missing_dxil_only_from_pack": self.missing_dxil_only_from_pack,
            "in_reflect": self.in_reflect,
            "missing_from_reflect": self.missing_from_reflect,
            "missing_native_from_reflect": self.missing_native_from_reflect,
            "missing_dxil_from_reflect": self.missing_dxil_from_reflect,
            "missing_dxil_only_from_reflect": self.missing_dxil_only_from_reflect,
            "in_pack_missing_from_reflect": self.in_pack_missing_from_reflect,
            "pack_coverage_pct": self.pack_coverage_pct,
            "reflect_coverage_pct": self.reflect_coverage_pct,
            "by_stage": {
                stage: self.by_stage[stage].to_dict()
                for stage in DUMP_STAGE_ORDER
                if stage in self.by_stage
            },
            "by_origin": {
                origin: self.by_origin[origin].to_dict()
                for origin in DUMP_ORIGIN_ORDER
                if origin in self.by_origin
            },
            "max_samples": self.max_samples,
            "sample_missing_pack_hashes": list(self.sample_missing_pack_hashes),
            "sample_missing_reflect_hashes": list(self.sample_missing_reflect_hashes),
            "sample_missing_native_pack_hashes": list(self.sample_missing_native_pack_hashes),
            "sample_missing_dxil_pack_hashes": list(self.sample_missing_dxil_pack_hashes),
            "sample_missing_native_reflect_hashes": list(self.sample_missing_native_reflect_hashes),
            "sample_missing_dxil_reflect_hashes": list(self.sample_missing_dxil_reflect_hashes),
            "missing_pack_hashes_truncated": self.missing_from_pack > len(self.sample_missing_pack_hashes),
            "missing_reflect_hashes_truncated": (
                self.missing_from_reflect > len(self.sample_missing_reflect_hashes)
            ),
            "missing_native_pack_hashes_truncated": (
                self.missing_native_from_pack > len(self.sample_missing_native_pack_hashes)
            ),
            "missing_dxil_pack_hashes_truncated": (
                self.missing_dxil_from_pack > len(self.sample_missing_dxil_pack_hashes)
            ),
            "clean": self.clean,
        }


def _normalize_dump_stage(raw: Any) -> str:
    """Normalize a pipeline dump or reflection stage name into vertex|fragment|compute|unknown."""
    if not isinstance(raw, str):
        return "unknown"
    return _DUMP_STAGE_ALIASES.get(raw.strip().lower(), "unknown")


def _parse_dump_filename_identity(filename: str) -> tuple[int | None, str]:
    """Parse a 64-bit hex shader hash and optional stage hint from a dump blob filename.

    Supports canonical `0x<16-hex>.bin`, `<16-hex>.bin`, `0x<16-hex>.dxbc`, as well as
    optional `<stage>_0x<16-hex>.bin` / `0x<16-hex>_<stage>.bin` prefixes/suffixes.
    """
    base = sanitize_source_label(filename)
    if not base or base.startswith("<"):
        return None, "unknown"
    stem = base.rsplit(".", 1)[0] if "." in base else base
    if not stem:
        return None, "unknown"

    direct = _FILENAME_HEX16_RE.fullmatch(stem)
    if direct:
        return int(direct.group(1), 16), "unknown"

    parts = [part for part in re.split(r"[_-]+", stem) if part]
    if len(parts) < 2:
        return None, "unknown"

    stage = "unknown"
    remaining = parts
    first_stage = _DUMP_STAGE_ALIASES.get(parts[0].lower())
    if first_stage is not None:
        stage = first_stage
        remaining = parts[1:]
    else:
        last_stage = _DUMP_STAGE_ALIASES.get(parts[-1].lower())
        if last_stage is not None:
            stage = last_stage
            remaining = parts[:-1]

    if len(remaining) == 1:
        match = _FILENAME_HEX16_RE.fullmatch(remaining[0])
        if match:
            return int(match.group(1), 16), stage
    return None, "unknown"


def _record_dump_stage(
    stages: dict[int, DumpStageIdentity],
    shader_hash: int,
    stage: str,
    origin: str,
) -> None:
    """Insert or refine a unique stage identity (preferring known stage and native origin)."""
    existing = stages.get(shader_hash)
    if existing is None:
        stages[shader_hash] = DumpStageIdentity(hash=shader_hash, stage=stage, origin=origin)
        return
    resolved_stage = existing.stage if existing.stage != "unknown" else stage
    resolved_origin = "native" if existing.origin == "native" or origin == "native" else existing.origin
    if resolved_stage != existing.stage or resolved_origin != existing.origin:
        stages[shader_hash] = DumpStageIdentity(
            hash=shader_hash,
            stage=resolved_stage,
            origin=resolved_origin,
        )


def _scan_dump_blob_dir(
    directory: Path,
    *,
    suffix: str,
    origin: str,
    stages: dict[int, DumpStageIdentity],
    source_label: str,
) -> None:
    """Scan a dump subdirectory for shader blob filenames without reading shader bytes."""
    try:
        entries = sorted(directory.iterdir(), key=lambda p: p.name)
    except OSError as exc:
        raise DumpDiffError(
            _sanitize_os_error(source_label, exc),
            code="io_error",
            source=source_label,
        ) from exc

    for child in entries:
        if child.suffix.lower() != suffix:
            continue
        try:
            if not child.is_file():
                continue
        except OSError:
            continue
        shader_hash, stage = _parse_dump_filename_identity(child.name)
        if shader_hash is not None:
            _record_dump_stage(stages, shader_hash, stage, origin)


def load_pipeline_dump(
    dump_dir: str | Path,
    *,
    source_label: str | None = None,
) -> PipelineDumpSummary:
    """Read unique native/DXIL stage identities from a `playgta6-pipeline-dump` v1 directory.

    Reads `<dir>/manifest.json` (if present) and scans `<dir>/native/*.bin` and
    `<dir>/dxil/*.dxbc` filenames (or `<dir>/*.bin`/`*.dxbc` directly when pointed at
    a bare blob directory without `manifest.json` or `native/`/`dxil/` subdirs).
    Never reads or returns raw shader binary bytes.
    """
    root = Path(dump_dir)
    label = sanitize_source_label(source_label if source_label is not None else root)

    if not root.exists():
        raise DumpDiffError(
            f"pipeline dump directory not found: {label}",
            code="dump_not_found",
            source=label,
        )
    if not root.is_dir():
        raise DumpDiffError(
            f"pipeline dump path is not a directory: {label}",
            code="invalid_dump_dir",
            source=label,
        )

    stages: dict[int, DumpStageIdentity] = {}
    manifest_loaded = False
    manifest_path = root / "manifest.json"

    if manifest_path.exists():
        manifest_label = sanitize_source_label(manifest_path)
        if not manifest_path.is_file():
            raise DumpDiffError(
                f"invalid pipeline dump manifest {manifest_label}: path is not a file",
                code="invalid_manifest",
                source=label,
            )
        try:
            raw_text = manifest_path.read_text(encoding="utf-8-sig")
        except OSError as exc:
            raise DumpDiffError(
                _sanitize_os_error(manifest_label, exc),
                code="io_error",
                source=label,
            ) from exc
        except UnicodeDecodeError as exc:
            raise DumpDiffError(
                f"invalid UTF-8 in pipeline dump manifest {manifest_label}: {exc.reason}",
                code="invalid_manifest",
                source=label,
            ) from exc

        try:
            doc = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise DumpDiffError(
                f"invalid JSON in pipeline dump manifest {manifest_label} "
                f"(line {exc.lineno}, col {exc.colno}): {exc.msg}",
                code="invalid_manifest",
                source=label,
            ) from exc

        if not isinstance(doc, Mapping):
            raise DumpDiffError(
                f"invalid pipeline dump manifest {manifest_label}: top-level value must be a JSON object",
                code="invalid_manifest",
                source=label,
            )

        schema = doc.get("schema")
        if schema != PIPELINE_DUMP_SCHEMA:
            raise DumpDiffError(
                f"unsupported pipeline dump manifest schema in {manifest_label} "
                f"(expected {PIPELINE_DUMP_SCHEMA!r})",
                code="invalid_manifest",
                source=label,
            )

        if "schema_version" in doc:
            ver = doc.get("schema_version")
            if isinstance(ver, bool) or not isinstance(ver, int) or ver != PIPELINE_DUMP_SCHEMA_VERSION:
                raise DumpDiffError(
                    f"unsupported pipeline dump schema_version in {manifest_label} "
                    f"(expected {PIPELINE_DUMP_SCHEMA_VERSION})",
                    code="invalid_manifest",
                    source=label,
                )

        native_stages = doc.get("native_stages")
        if native_stages is not None:
            if not isinstance(native_stages, list):
                raise DumpDiffError(
                    f"invalid pipeline dump manifest {manifest_label}: 'native_stages' must be a list",
                    code="invalid_manifest",
                    source=label,
                )
            for idx, item in enumerate(native_stages):
                if not isinstance(item, Mapping):
                    raise DumpDiffError(
                        f"invalid pipeline dump manifest {manifest_label}: native_stages[{idx}] must be an object",
                        code="invalid_manifest",
                        source=label,
                    )
                raw_id = item.get("code_identity")
                if raw_id is None or (isinstance(raw_id, str) and not raw_id.strip()):
                    raw_id = item.get("identity")
                if raw_id is None or (isinstance(raw_id, str) and not raw_id.strip()):
                    continue
                try:
                    shader_hash = normalize_shader_hash(raw_id)
                except (TypeError, ValueError) as exc:
                    raise DumpDiffError(
                        f"invalid shader identity at native_stages[{idx}] in {manifest_label}",
                        code="invalid_manifest",
                        source=label,
                    ) from exc
                stage = _normalize_dump_stage(item.get("stage"))
                _record_dump_stage(stages, shader_hash, stage, "native")

        dxil_entries = doc.get("dxil")
        if dxil_entries is not None:
            if not isinstance(dxil_entries, list):
                raise DumpDiffError(
                    f"invalid pipeline dump manifest {manifest_label}: 'dxil' must be a list",
                    code="invalid_manifest",
                    source=label,
                )
            for idx, item in enumerate(dxil_entries):
                if not isinstance(item, Mapping):
                    raise DumpDiffError(
                        f"invalid pipeline dump manifest {manifest_label}: dxil[{idx}] must be an object",
                        code="invalid_manifest",
                        source=label,
                    )
                raw_id = item.get("identity")
                if raw_id is None or (isinstance(raw_id, str) and not raw_id.strip()):
                    continue
                try:
                    shader_hash = normalize_shader_hash(raw_id)
                except (TypeError, ValueError) as exc:
                    raise DumpDiffError(
                        f"invalid shader identity at dxil[{idx}] in {manifest_label}",
                        code="invalid_manifest",
                        source=label,
                    ) from exc

                stage = _normalize_dump_stage(item.get("stage"))
                if stage == "unknown":
                    raw_kind = item.get("kind")
                    if isinstance(raw_kind, int) and not isinstance(raw_kind, bool):
                        stage = _DXIL_KIND_TO_STAGE.get(raw_kind, "unknown")
                _record_dump_stage(stages, shader_hash, stage, "dxil")

        manifest_loaded = True

    native_dir = root / "native"
    dxil_dir = root / "dxil"
    has_native_subdir = native_dir.is_dir()
    has_dxil_subdir = dxil_dir.is_dir()

    if has_native_subdir:
        _scan_dump_blob_dir(
            native_dir,
            suffix=".bin",
            origin="native",
            stages=stages,
            source_label=label,
        )
    if has_dxil_subdir:
        _scan_dump_blob_dir(
            dxil_dir,
            suffix=".dxbc",
            origin="dxil",
            stages=stages,
            source_label=label,
        )
    if not manifest_loaded and not has_native_subdir and not has_dxil_subdir:
        _scan_dump_blob_dir(
            root,
            suffix=".bin",
            origin="native",
            stages=stages,
            source_label=label,
        )
        _scan_dump_blob_dir(
            root,
            suffix=".dxbc",
            origin="dxil",
            stages=stages,
            source_label=label,
        )

    ordered = tuple(stages[h] for h in sorted(stages))
    return PipelineDumpSummary(
        source=label,
        manifest_loaded=manifest_loaded,
        stages=ordered,
    )


def resolve_reflect_sidecar_path(
    pack_path: str | Path | None,
    reflect_path: str | Path | None = None,
) -> Path | None:
    """Resolve an explicit `--reflect` path or auto-detect adjacent `<pack>.reflect.json`."""
    if reflect_path is not None:
        return Path(reflect_path)
    if pack_path is None:
        return None
    raw = str(pack_path)
    if raw == "-":
        return None
    base = Path(pack_path)
    primary = Path(f"{raw}.reflect.json")
    if primary.is_file():
        return primary
    alt = base.with_suffix(".reflect.json")
    if alt != primary and alt.is_file():
        return alt
    return None


def load_reflect_sidecar(
    reflect_path: str | Path,
    *,
    source_label: str | None = None,
) -> ReflectSidecarSummary:
    """Load and validate a `<pack>.reflect.json` sidecar file and return its stage hash set."""
    path = Path(reflect_path)
    label = sanitize_source_label(source_label if source_label is not None else path)

    if not path.exists():
        raise DumpDiffError(
            f"reflection sidecar not found: {label}",
            code="reflect_not_found",
            source=label,
        )
    if not path.is_file():
        raise DumpDiffError(
            f"reflection sidecar path is not a file: {label}",
            code="invalid_reflect_sidecar",
            source=label,
        )

    try:
        doc = _wgpk_io.load_json_bytes(path)
    except OSError as exc:
        raise DumpDiffError(
            _sanitize_os_error(label, exc),
            code="io_error",
            source=label,
        ) from exc
    except UnicodeDecodeError as exc:
        raise DumpDiffError(
            f"invalid UTF-8 in reflection sidecar {label}: {exc.reason}",
            code="invalid_reflect_sidecar",
            source=label,
        ) from exc
    except json.JSONDecodeError as exc:
        raise DumpDiffError(
            f"invalid JSON in reflection sidecar {label} "
            f"(line {exc.lineno}, col {exc.colno}): {exc.msg}",
            code="invalid_reflect_sidecar",
            source=label,
        ) from exc

    if not isinstance(doc, Mapping):
        raise DumpDiffError(
            f"invalid reflection sidecar {label}: top-level value must be a JSON object",
            code="invalid_reflect_sidecar",
            source=label,
        )

    schema_val = doc.get("schema")
    if schema_val is not None:
        if not isinstance(schema_val, str) or schema_val != REFLECT_SIDECAR_SCHEMA:
            raise DumpDiffError(
                f"unsupported reflection sidecar schema in {label} "
                f"(expected {REFLECT_SIDECAR_SCHEMA!r})",
                code="invalid_reflect_sidecar",
                source=label,
            )

    version_val = doc.get("version")
    if version_val is not None:
        if (
            isinstance(version_val, bool)
            or not isinstance(version_val, int)
            or version_val not in SUPPORTED_REFLECT_SIDECAR_VERSIONS
        ):
            supported_str = ", ".join(str(v) for v in SUPPORTED_REFLECT_SIDECAR_VERSIONS)
            raise DumpDiffError(
                f"unsupported reflection sidecar version in {label} "
                f"(expected one of {supported_str})",
                code="invalid_reflect_sidecar",
                source=label,
            )

    stages_obj = doc.get("stages")
    if not isinstance(stages_obj, Mapping):
        raise DumpDiffError(
            f"invalid reflection sidecar {label}: missing or non-object 'stages' map",
            code="invalid_reflect_sidecar",
            source=label,
        )

    stage_map: dict[int, str] = {}
    for raw_key, raw_entry in stages_obj.items():
        if not isinstance(raw_key, str) or not isinstance(raw_entry, Mapping):
            raise DumpDiffError(
                f"invalid reflection sidecar {label}: every 'stages' entry must map a hash string to an object",
                code="invalid_reflect_sidecar",
                source=label,
            )
        try:
            stage_hash = normalize_shader_hash(raw_key)
        except (TypeError, ValueError) as exc:
            raise DumpDiffError(
                f"invalid shader hash key in reflection sidecar {label}",
                code="invalid_reflect_sidecar",
                source=label,
            ) from exc
        stage_map[stage_hash] = _normalize_dump_stage(raw_entry.get("stage"))

    return ReflectSidecarSummary(
        source=label,
        schema=schema_val,
        version=version_val,
        stage_hashes=frozenset(stage_map.keys()),
        stage_map=stage_map,
    )


def _load_toc(
    path_or_bytes: str | Path | bytes | bytearray | memoryview | WgpkBundle | WgpkToc | BinaryIO,
    *,
    source_label: str | None = None,
) -> tuple[WgpkToc, str]:
    """Load a `WgpkToc` from a path, seekable stream, raw bytes, `WgpkBundle`, or `WgpkToc`.

    Filesystem paths and seekable binary streams are always read via streaming TOC I/O
    (`load_wgpk_toc_streaming`) so multi-GiB WGPK v2 packs never load payloads into RAM.
    """
    return load_wgpk_toc_streaming(path_or_bytes, source_label=source_label)


def diff_pack_against_dump(
    pack_or_bytes: str | Path | bytes | bytearray | memoryview | WgpkBundle | WgpkToc | BinaryIO,
    dump_dir: str | Path | PipelineDumpSummary,
    *,
    reflect_path: str | Path | ReflectSidecarSummary | None = None,
    max_samples: int = DEFAULT_MAX_MISSING_SAMPLES,
    pack_label: str | None = None,
    dump_label: str | None = None,
    reflect_label: str | None = None,
) -> DumpDiffReport:
    """Compare unique native/DXIL stage identities in a pipeline dump against a `.wgsl.pack`
    TOC and optional `.reflect.json` sidecar (auto-detecting `<pack>.reflect.json` when
    `pack_or_bytes` is a filesystem path and `reflect_path` is omitted).
    """
    if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 0:
        raise DumpDiffError(
            f"max_samples must be a non-negative integer, got {max_samples!r}",
            code="invalid_argument",
        )

    toc, sanitized_pack = _load_toc(pack_or_bytes, source_label=pack_label)

    if isinstance(dump_dir, PipelineDumpSummary):
        dump_summary = dump_dir
    else:
        dump_summary = load_pipeline_dump(dump_dir, source_label=dump_label)

    reflect_summary: ReflectSidecarSummary | None = None
    if isinstance(reflect_path, ReflectSidecarSummary):
        reflect_summary = reflect_path
    else:
        pack_path_hint = pack_or_bytes if isinstance(pack_or_bytes, (str, Path)) else None
        resolved_reflect = resolve_reflect_sidecar_path(pack_path_hint, reflect_path)
        if resolved_reflect is not None:
            reflect_summary = load_reflect_sidecar(resolved_reflect, source_label=reflect_label)

    pack_hashes = toc.hashes
    reflect_hashes = reflect_summary.stage_hashes if reflect_summary is not None else frozenset()

    stage_buckets: dict[str, list[int]] = {
        stage: [0, 0, 0, 0, 0] for stage in DUMP_STAGE_ORDER
    }
    origin_buckets: dict[str, list[int]] = {
        origin: [0, 0, 0, 0, 0] for origin in DUMP_ORIGIN_ORDER
    }

    in_pack = 0
    missing_from_pack = 0
    in_reflect = 0
    missing_from_reflect = 0
    in_pack_missing_from_reflect = 0
    sample_missing_pack: list[str] = []
    sample_missing_reflect: list[str] = []
    sample_missing_native_pack: list[str] = []
    sample_missing_dxil_pack: list[str] = []
    sample_missing_native_reflect: list[str] = []
    sample_missing_dxil_reflect: list[str] = []

    for item in dump_summary.stages:
        has_pack = item.hash in pack_hashes
        has_reflect = item.hash in reflect_hashes

        stage_key = item.stage if item.stage in stage_buckets else "unknown"
        origin_key = item.origin if item.origin in origin_buckets else "native"

        sb = stage_buckets[stage_key]
        ob = origin_buckets[origin_key]
        sb[0] += 1
        ob[0] += 1

        if has_pack:
            in_pack += 1
            sb[1] += 1
            ob[1] += 1
        else:
            missing_from_pack += 1
            sb[2] += 1
            ob[2] += 1
            if len(sample_missing_pack) < max_samples:
                sample_missing_pack.append(item.hash_hex)
            if origin_key == "native":
                if len(sample_missing_native_pack) < max_samples:
                    sample_missing_native_pack.append(item.hash_hex)
            else:
                if len(sample_missing_dxil_pack) < max_samples:
                    sample_missing_dxil_pack.append(item.hash_hex)

        if has_reflect:
            in_reflect += 1
            sb[3] += 1
            ob[3] += 1
        else:
            missing_from_reflect += 1
            sb[4] += 1
            ob[4] += 1
            if len(sample_missing_reflect) < max_samples:
                sample_missing_reflect.append(item.hash_hex)
            if origin_key == "native":
                if len(sample_missing_native_reflect) < max_samples:
                    sample_missing_native_reflect.append(item.hash_hex)
            else:
                if len(sample_missing_dxil_reflect) < max_samples:
                    sample_missing_dxil_reflect.append(item.hash_hex)
            if has_pack:
                in_pack_missing_from_reflect += 1

    by_stage = {
        stage: StageCoverageCounts(*vals) for stage, vals in stage_buckets.items()
    }
    by_origin = {
        origin: StageCoverageCounts(*vals) for origin, vals in origin_buckets.items()
    }
    native_counts = by_origin["native"]
    dxil_counts = by_origin["dxil"]

    return DumpDiffReport(
        pack_source=sanitized_pack,
        dump_source=dump_summary.source,
        reflect_source=reflect_summary.source if reflect_summary is not None else None,
        reflect_loaded=reflect_summary is not None,
        manifest_loaded=dump_summary.manifest_loaded,
        pack_entry_count=toc.entry_count,
        reflect_stage_count=len(reflect_hashes),
        dump_total_stages=len(dump_summary.stages),
        in_pack=in_pack,
        missing_from_pack=missing_from_pack,
        in_reflect=in_reflect,
        missing_from_reflect=missing_from_reflect,
        in_pack_missing_from_reflect=in_pack_missing_from_reflect,
        by_stage=by_stage,
        by_origin=by_origin,
        max_samples=max_samples,
        sample_missing_pack_hashes=tuple(sample_missing_pack),
        sample_missing_reflect_hashes=tuple(sample_missing_reflect),
        pack_version=toc.version,
        reflect_version=reflect_summary.version if reflect_summary is not None else None,
        missing_native_from_pack=native_counts.missing_from_pack,
        missing_dxil_from_pack=dxil_counts.missing_from_pack,
        missing_dxil_only_from_pack=dxil_counts.missing_from_pack,
        missing_native_from_reflect=native_counts.missing_from_reflect,
        missing_dxil_from_reflect=dxil_counts.missing_from_reflect,
        missing_dxil_only_from_reflect=dxil_counts.missing_from_reflect,
        sample_missing_native_pack_hashes=tuple(sample_missing_native_pack),
        sample_missing_dxil_pack_hashes=tuple(sample_missing_dxil_pack),
        sample_missing_native_reflect_hashes=tuple(sample_missing_native_reflect),
        sample_missing_dxil_reflect_hashes=tuple(sample_missing_dxil_reflect),
    )


# ---------------------------------------------------------------------------
# Streaming WGPK syntax/bounds pre-flight validation & priority-hash export (T66 / #1210)
# ---------------------------------------------------------------------------

_WGSL_SYNTAX_TOKEN_RE = re.compile(
    r"//|/\*|\*/|\n|[{}]|\blet\b(?=\s+[A-Za-z_][A-Za-z0-9_]*|\s*/\*)"
)

_LOG_HEX0X16_RE = re.compile(r"(?<![0-9a-fA-F])0[xX]([0-9a-fA-F]{16})(?![0-9a-fA-F])")
_LOG_BARE_HEX16_RE = re.compile(r"(?<![0-9a-fA-F])([0-9a-fA-F]{16})(?![0-9a-fA-F])")
_LOG_SHADER_CONTEXT_RE = re.compile(
    r"\b(?:miss|hit|misses|hits|shader|shaders|wgsl|wgpk|pack|hash|hashes|"
    r"pipeline|pso|fallback|stage|identity|code_identity|vertex|fragment|pixel|compute|"
    r"vs|ps|fs|cs)\b",
    re.IGNORECASE,
)
_LOG_KEYED_BARE_HEX16_RE = re.compile(
    r"(?:miss|hit|hash|identity|code_identity|shader|vs|ps|fs|cs)[\s:=_-]+"
    r"(?:0[xX])?([0-9a-fA-F]{16})(?![0-9a-fA-F])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SyntaxViolation:
    """Single strictly sanitized violation from streaming WGPK pre-flight validation."""

    code: str
    message: str
    entry_index: int | None = None
    shader_hash: int | None = None
    line: int | None = None
    offset: int | None = None

    @property
    def hash_hex(self) -> str | None:
        return format_shader_hash(self.shader_hash) if self.shader_hash is not None else None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
        }
        if self.entry_index is not None:
            payload["entryIndex"] = self.entry_index
        if self.shader_hash is not None:
            payload["hash"] = format_shader_hash(self.shader_hash)
        if self.line is not None:
            payload["line"] = self.line
        if self.offset is not None:
            payload["offset"] = self.offset
        return payload


@dataclass(frozen=True)
class SyntaxVerifyReport:
    """Sanitized report from streaming `--verify-wgsl-syntax` pre-flight validation."""

    source: str
    version: int | None
    flags: int | None
    pack_bytes: int
    entry_count: int
    entries_checked: int
    wgsl_bytes_scanned: int
    duplicate_hash_count: int
    module_scope_let_count: int
    violations_by_code: dict[str, int]
    violations: tuple[SyntaxViolation, ...]

    @property
    def clean(self) -> bool:
        return len(self.violations) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SYNTAX_VERIFY_REPORT_SCHEMA,
            "version": SYNTAX_VERIFY_REPORT_VERSION,
            "source": self.source,
            "packVersion": self.version,
            "flags": self.flags,
            "packBytes": self.pack_bytes,
            "entryCount": self.entry_count,
            "entriesChecked": self.entries_checked,
            "wgslBytesScanned": self.wgsl_bytes_scanned,
            "duplicateHashCount": self.duplicate_hash_count,
            "moduleScopeLetCount": self.module_scope_let_count,
            "violationCount": len(self.violations),
            "violationsByCode": dict(self.violations_by_code),
            "violations": [v.to_dict() for v in self.violations],
            "clean": self.clean,
        }


@dataclass(frozen=True)
class PriorityHashExportReport:
    """Sanitized report from `--emit-priority-hashes` extraction and export."""

    output: str
    pack_source: str | None
    boot_log_sources: tuple[str, ...]
    pack_hash_count: int
    boot_log_hash_count: int
    unique_hash_count: int
    hashes: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        sample = [format_shader_hash(h) for h in self.hashes[:DEFAULT_MAX_MISSING_SAMPLES]]
        return {
            "schema": PRIORITY_HASH_EXPORT_SCHEMA,
            "version": PRIORITY_HASH_EXPORT_VERSION,
            "output": self.output,
            "packSource": self.pack_source,
            "bootLogSources": list(self.boot_log_sources),
            "packHashCount": self.pack_hash_count,
            "bootLogHashCount": self.boot_log_hash_count,
            "uniqueHashCount": self.unique_hash_count,
            "sampleHashes": sample,
            "hashesTruncated": len(self.hashes) > len(sample),
        }


def find_module_scope_let_lines(source: str) -> tuple[int, ...]:
    """Return 1-based line numbers of invalid module-scope `let <ident>` declarations.

    Scans WGSL using a single C-speed regex pass that respects `//` line comments,
    nested `/* ... */` block comments, and `{}` brace nesting depth without allocating
    a comment-stripped copy of `source`. Never returns shader source code or identifiers.
    """
    if "let" not in source:
        return ()

    bad_lines: list[int] = []
    line_no = 1
    brace_depth = 0
    block_comment_depth = 0
    in_line_comment = False

    for match in _WGSL_SYNTAX_TOKEN_RE.finditer(source):
        tok = match.group(0)
        if tok == "\n":
            line_no += 1
            in_line_comment = False
            continue
        if in_line_comment:
            continue
        if tok == "/*":
            block_comment_depth += 1
            continue
        if tok == "*/":
            if block_comment_depth > 0:
                block_comment_depth -= 1
            continue
        if block_comment_depth > 0:
            continue
        if tok == "//":
            in_line_comment = True
            continue
        if tok == "{":
            brace_depth += 1
            continue
        if tok == "}":
            if brace_depth > 0:
                brace_depth -= 1
            continue
        if brace_depth == 0:
            bad_lines.append(line_no)

    return tuple(bad_lines)


def _read_exact(stream: BinaryIO, count: int) -> bytes:
    """Read up to `count` bytes from a binary stream, looping over short reads."""
    return _wgpk_io.read_exact(stream, count)


def _verify_wgpk_stream(
    stream: BinaryIO,
    total_len: int,
    source_label: str,
) -> SyntaxVerifyReport:
    """Stream-validate a WGPK header, TOC, payload bounds, hashes, and WGSL syntax."""
    violations: list[SyntaxViolation] = []

    def _finish(
        *,
        version: int | None = None,
        flags: int | None = None,
        entry_count: int = 0,
        entries_checked: int = 0,
        wgsl_bytes_scanned: int = 0,
        duplicate_hash_count: int = 0,
        module_scope_let_count: int = 0,
    ) -> SyntaxVerifyReport:
        ordered = tuple(
            sorted(
                violations,
                key=lambda v: (
                    v.entry_index if v.entry_index is not None else -1,
                    v.line if v.line is not None else 0,
                    v.code,
                    v.offset if v.offset is not None else 0,
                ),
            )
        )
        by_code = dict(sorted(Counter(v.code for v in ordered).items()))
        return SyntaxVerifyReport(
            source=source_label,
            version=version,
            flags=flags,
            pack_bytes=total_len,
            entry_count=entry_count,
            entries_checked=entries_checked,
            wgsl_bytes_scanned=wgsl_bytes_scanned,
            duplicate_hash_count=duplicate_hash_count,
            module_scope_let_count=module_scope_let_count,
            violations_by_code=by_code,
            violations=ordered,
        )

    stream.seek(0)
    if total_len < PACK_HEADER_BYTES:
        violations.append(
            SyntaxViolation(
                code="truncated_header",
                message=(
                    f"WGPK pack truncated: {total_len} bytes "
                    f"(minimum header size: {PACK_HEADER_BYTES})"
                ),
                offset=0,
            )
        )
        return _finish()

    header_bytes = _read_exact(stream, PACK_HEADER_BYTES)
    if len(header_bytes) < PACK_HEADER_BYTES:
        violations.append(
            SyntaxViolation(
                code="truncated_header",
                message=(
                    f"WGPK header short read: {len(header_bytes)} bytes "
                    f"(expected {PACK_HEADER_BYTES})"
                ),
                offset=0,
            )
        )
        return _finish()

    magic, version, entry_count, flags = PACK_HEADER_STRUCT.unpack_from(header_bytes, 0)
    if magic != PACK_MAGIC:
        violations.append(
            SyntaxViolation(
                code="invalid_magic",
                message=f"invalid WGPK magic (expected {PACK_MAGIC!r})",
                offset=0,
            )
        )
        return _finish()

    if version not in SUPPORTED_PACK_VERSIONS:
        violations.append(
            SyntaxViolation(
                code="unsupported_version",
                message=f"unsupported WGPK version {version} (expected 1 or 2)",
                offset=4,
            )
        )
        return _finish(version=version, flags=flags, entry_count=entry_count)

    entry_bytes = _entry_bytes(version)
    table_bytes = entry_count * entry_bytes
    data_start = PACK_HEADER_BYTES + table_bytes
    if total_len < data_start:
        violations.append(
            SyntaxViolation(
                code="truncated_table",
                message=(
                    f"WGPK pack truncated: {total_len} bytes "
                    f"(header + {entry_count} entry records require {data_start} bytes)"
                ),
                offset=PACK_HEADER_BYTES,
            )
        )
        return _finish(version=version, flags=flags, entry_count=entry_count)

    seen_hashes: dict[int, int] = {}
    duplicate_hash_count = 0
    # Tuples of (offset, end, entry_index, shader_hash, length) for valid non-empty payloads.
    valid_payload_entries: list[tuple[int, int, int, int, int]] = []
    max_addr = _max_addressable_bytes(version)
    max_valid_end = min(total_len, max_addr)

    try:
        for idx, shader_hash, stage_raw, offset, length in _wgpk_io.iter_toc_chunks(
            stream, version, entry_count
        ):
            file_rec_off = PACK_HEADER_BYTES + idx * entry_bytes

            if shader_hash in seen_hashes:
                duplicate_hash_count += 1
                violations.append(
                    SyntaxViolation(
                        code="duplicate_shader_hash",
                        message=(
                            f"entry {idx} duplicates shader hash {format_shader_hash(shader_hash)} "
                            f"(first seen at entry {seen_hashes[shader_hash]})"
                        ),
                        entry_index=idx,
                        shader_hash=shader_hash,
                        offset=file_rec_off,
                    )
                )
            else:
                seen_hashes[shader_hash] = idx

            if stage_raw not in (1, 2, 3):
                violations.append(
                    SyntaxViolation(
                        code="invalid_stage",
                        message=f"entry {idx} has invalid shader stage code {stage_raw}",
                        entry_index=idx,
                        shader_hash=shader_hash,
                        offset=file_rec_off + 8,
                    )
                )

            if length == 0:
                violations.append(
                    SyntaxViolation(
                        code="zero_length_payload",
                        message=f"entry {idx} has zero-length WGSL payload",
                        entry_index=idx,
                        shader_hash=shader_hash,
                        offset=offset,
                    )
                )

            end = offset + length
            if offset < data_start or offset > max_addr or end > max_addr or end > total_len:
                violations.append(
                    SyntaxViolation(
                        code="out_of_bounds",
                        message=(
                            f"entry {idx} payload [{offset}..+{length}] exceeds pack bounds "
                            f"(valid payload range: [{data_start}..{max_valid_end}])"
                        ),
                        entry_index=idx,
                        shader_hash=shader_hash,
                        offset=offset,
                    )
                )
            elif length > 0:
                valid_payload_entries.append((offset, end, idx, shader_hash, length))
    except EOFError as exc:
        violations.append(
            SyntaxViolation(
                code="truncated_table",
                message=f"WGPK entry table short read: {exc}",
                offset=PACK_HEADER_BYTES,
            )
        )
        return _finish(version=version, flags=flags, entry_count=entry_count)

    # Sort by ascending file offset: enables both sweep-line overlap detection and sequential I/O.
    valid_payload_entries.sort(key=lambda item: (item[0], item[1], item[2]))
    if len(valid_payload_entries) > 1:
        prev_off, prev_end, prev_idx, _prev_hash, _prev_len = valid_payload_entries[0]
        for curr_off, curr_end, curr_idx, curr_hash, _curr_len in valid_payload_entries[1:]:
            if curr_off < prev_end:
                violations.append(
                    SyntaxViolation(
                        code="overlapping_payloads",
                        message=(
                            f"entry {curr_idx} payload [{curr_off}..{curr_end}) overlaps "
                            f"entry {prev_idx} payload [{prev_off}..{prev_end})"
                        ),
                        entry_index=curr_idx,
                        shader_hash=curr_hash,
                        offset=curr_off,
                    )
                )
            if curr_end > prev_end:
                prev_off, prev_end, prev_idx = curr_off, curr_end, curr_idx

    # Stream each in-bounds non-empty payload sequentially and validate UTF-8 + WGSL syntax.
    entries_checked = 0
    wgsl_bytes_scanned = 0
    module_scope_let_count = 0
    stream_pos = data_start
    max_reusable_len = 8 * 1024 * 1024
    reusable_buf = bytearray(
        min(max_reusable_len, max((item[4] for item in valid_payload_entries if item[4] <= max_reusable_len), default=0))
    )
    reusable_mv = memoryview(reusable_buf)

    for offset, _end, idx, shader_hash, length in valid_payload_entries:
        if offset != stream_pos:
            stream.seek(offset)
            stream_pos = offset
        if length <= len(reusable_buf):
            view = reusable_mv[:length]
            got = _wgpk_io.read_into_exact(stream, view)
            stream_pos += got
            if got != length:
                violations.append(
                    SyntaxViolation(
                        code="out_of_bounds",
                        message=(
                            f"entry {idx} payload short read: {got} bytes "
                            f"(expected {length})"
                        ),
                        entry_index=idx,
                        shader_hash=shader_hash,
                        offset=offset,
                    )
                )
                continue
            entries_checked += 1
            wgsl_bytes_scanned += length
            try:
                wgsl_text, _ = codecs.utf_8_decode(view, "strict", True)
            except UnicodeDecodeError as exc:
                violations.append(
                    SyntaxViolation(
                        code="invalid_utf8",
                        message=f"entry {idx} payload is not valid UTF-8: {exc.reason}",
                        entry_index=idx,
                        shader_hash=shader_hash,
                        offset=offset + exc.start,
                    )
                )
                continue
        else:
            payload_bytes = _read_exact(stream, length)
            stream_pos += len(payload_bytes)
            if len(payload_bytes) != length:
                violations.append(
                    SyntaxViolation(
                        code="out_of_bounds",
                        message=(
                            f"entry {idx} payload short read: {len(payload_bytes)} bytes "
                            f"(expected {length})"
                        ),
                        entry_index=idx,
                        shader_hash=shader_hash,
                        offset=offset,
                    )
                )
                continue
            entries_checked += 1
            wgsl_bytes_scanned += length
            try:
                wgsl_text = payload_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                violations.append(
                    SyntaxViolation(
                        code="invalid_utf8",
                        message=f"entry {idx} payload is not valid UTF-8: {exc.reason}",
                        entry_index=idx,
                        shader_hash=shader_hash,
                        offset=offset + exc.start,
                    )
                )
                continue
            del payload_bytes

        bad_lines = find_module_scope_let_lines(wgsl_text)
        for line_no in bad_lines:
            module_scope_let_count += 1
            violations.append(
                SyntaxViolation(
                    code="module_scope_let",
                    message=(
                        f"entry {idx} contains invalid module-scope 'let' declaration "
                        f"at line {line_no}"
                    ),
                    entry_index=idx,
                    shader_hash=shader_hash,
                    line=line_no,
                )
            )

    return _finish(
        version=version,
        flags=flags,
        entry_count=entry_count,
        entries_checked=entries_checked,
        wgsl_bytes_scanned=wgsl_bytes_scanned,
        duplicate_hash_count=duplicate_hash_count,
        module_scope_let_count=module_scope_let_count,
    )


def verify_wgsl_pack_syntax(
    path_or_bytes: str | Path | bytes | bytearray | memoryview | BinaryIO,
    *,
    source_label: str | None = None,
) -> SyntaxVerifyReport:
    """Run fast streaming WGPK pre-flight validation on a file path, stream, or in-memory buffer.

    Checks header magic/version/entry-count consistency, file-size bounds, non-overlapping
    non-empty payload ranges, duplicate shader hashes, UTF-8 validity, and invalid
    module-scope `let` declarations. Never returns shader source text or host paths.
    """
    if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
        label = sanitize_source_label(source_label)
        buf = io.BytesIO(path_or_bytes)
        return _verify_wgpk_stream(buf, len(path_or_bytes), label)
    if isinstance(path_or_bytes, (str, Path)):
        path = Path(path_or_bytes)
        label = sanitize_source_label(source_label if source_label is not None else path)
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            total_len = fh.tell()
            return _verify_wgpk_stream(fh, total_len, label)
    if _is_binary_stream(path_or_bytes):
        label = sanitize_source_label(source_label)
        path_or_bytes.seek(0, os.SEEK_END)
        total_len = path_or_bytes.tell()
        return _verify_wgpk_stream(path_or_bytes, total_len, label)
    raise TypeError(
        f"expected path, seekable binary stream, or bytes-like buffer, got {type(path_or_bytes).__name__}"
    )


def load_wgpk_toc_streaming(
    path_or_bytes: str | Path | bytes | bytearray | memoryview | WgpkBundle | WgpkToc | BinaryIO,
    *,
    source_label: str | None = None,
) -> tuple[WgpkToc, str]:
    """Read and validate only the WGPK header + TOC without loading WGSL payload bytes."""
    if isinstance(path_or_bytes, WgpkToc):
        return path_or_bytes, sanitize_source_label(source_label)
    if isinstance(path_or_bytes, WgpkBundle):
        toc = WgpkToc(
            version=path_or_bytes.version,
            flags=path_or_bytes.flags,
            byte_length=path_or_bytes.byte_length,
            entries=tuple(
                WgpkTocEntry(
                    hash=e.hash,
                    stage=e.stage,
                    offset=e.offset,
                    length=e.length,
                )
                for e in path_or_bytes.entries
            ),
        )
        return toc, sanitize_source_label(source_label)
    if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
        return parse_wgpk_toc(path_or_bytes), sanitize_source_label(source_label)
    if isinstance(path_or_bytes, (str, Path)):
        path = Path(path_or_bytes)
        label = sanitize_source_label(source_label if source_label is not None else path)
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            total_len = fh.tell()
            return _parse_wgpk_toc_stream(fh, total_len), label
    if _is_binary_stream(path_or_bytes):
        label = sanitize_source_label(source_label)
        path_or_bytes.seek(0, os.SEEK_END)
        total_len = path_or_bytes.tell()
        return _parse_wgpk_toc_stream(path_or_bytes, total_len), label
    raise TypeError(
        f"expected path, seekable binary stream, bytes-like buffer, WgpkBundle, or WgpkToc, "
        f"got {type(path_or_bytes).__name__}"
    )


def _extract_hashes_from_log_line(line: str, hashes: set[int]) -> None:
    """Extract unique 64-bit (16-hex) shader hashes from a single sanitized log line."""
    # 1. Standalone priority-hash-file line: `[0x]<16-hex>` with optional `#` comment.
    stripped = line.split("#", 1)[0].strip()
    if stripped:
        standalone = _FILENAME_HEX16_RE.fullmatch(stripped)
        if standalone:
            hashes.add(int(standalone.group(1), 16))
            return

    # 2. Explicit `0x<16-hex>` shader hash references anywhere on the line.
    for match in _LOG_HEX0X16_RE.finditer(line):
        hashes.add(int(match.group(1), 16))

    # 3. Bare 16-hex shader hashes on shader/miss/hit/pipeline log lines.
    if _LOG_SHADER_CONTEXT_RE.search(line):
        for match in _LOG_KEYED_BARE_HEX16_RE.finditer(line):
            hashes.add(int(match.group(1), 16))
        for match in _LOG_BARE_HEX16_RE.finditer(line):
            token = match.group(1)
            # Require at least one hex letter [a-fA-F] for unkeyed bare tokens so
            # 16-digit decimal timestamps/counters on the same line are not captured.
            if any(ch in "abcdefABCDEF" for ch in token):
                hashes.add(int(token, 16))


def extract_shader_hashes_from_log_text(text: str) -> tuple[int, ...]:
    """Extract deduplicated, sorted 64-bit shader hashes from sanitized boot log text."""
    cleaned = text.lstrip("\ufeff")
    hashes: set[int] = set()
    for line in cleaned.splitlines():
        _extract_hashes_from_log_line(line, hashes)
    return tuple(sorted(hashes))


def extract_shader_hashes_from_boot_log(log_path: str | Path) -> tuple[int, ...]:
    """Stream a sanitized browser/native boot log and extract unique sorted 64-bit shader hashes."""
    path = Path(log_path)
    hashes: set[int] = set()
    with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            _extract_hashes_from_log_line(line, hashes)
    return tuple(sorted(hashes))


def emit_priority_hashes(
    out_path: str | Path,
    *,
    pack_or_bytes: str | Path | bytes | bytearray | memoryview | WgpkBundle | WgpkToc | None = None,
    boot_logs: Sequence[str | Path] = (),
    pack_label: str | None = None,
) -> PriorityHashExportReport:
    """Extract unique 16-hex shader hashes from a WGPK pack and/or boot logs and write
    a deduplicated sorted priority-hash file compatible with
    `playgta6-shaders pack-rdna2 --priority-hashes`.
    """
    if pack_or_bytes is None and not boot_logs:
        raise ValueError("emit_priority_hashes requires a WGPK pack and/or at least one boot log")

    pack_hashes: set[int] = set()
    resolved_pack_label: str | None = None
    if pack_or_bytes is not None:
        toc, resolved_pack_label = load_wgpk_toc_streaming(
            pack_or_bytes,
            source_label=pack_label,
        )
        pack_hashes.update(toc.hashes)

    boot_log_hashes: set[int] = set()
    boot_log_labels: list[str] = []
    for log_item in boot_logs:
        boot_log_labels.append(sanitize_source_label(log_item))
        boot_log_hashes.update(extract_shader_hashes_from_boot_log(log_item))

    merged = tuple(sorted(pack_hashes | boot_log_hashes))

    target = Path(out_path)
    if target.parent and str(target.parent) not in ("", "."):
        target.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(f"{format_shader_hash(h)}\n" for h in merged)
    with target.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(body)

    return PriorityHashExportReport(
        output=sanitize_source_label(target),
        pack_source=resolved_pack_label,
        boot_log_sources=tuple(boot_log_labels),
        pack_hash_count=len(pack_hashes),
        boot_log_hash_count=len(boot_log_hashes),
        unique_hash_count=len(merged),
        hashes=merged,
    )


# ---------------------------------------------------------------------------
# Human-readable text formatters
# ---------------------------------------------------------------------------


def format_inspect_text(report: PackInspectReport) -> str:
    """Format a human-readable summary of a `PackInspectReport`."""
    lines = [
        f"WGPK Shader Pack: {report.source}",
        f"  Version:        {report.version} (flags=0x{report.flags:08x})",
        f"  Pack size:      {report.pack_bytes} bytes ({report.total_wgsl_bytes} WGSL bytes)",
        f"  Entries:        {report.entry_count} "
        f"(vertex={report.stage_counts['vertex']}, "
        f"fragment={report.stage_counts['fragment']}, "
        f"compute={report.stage_counts['compute']})",
    ]
    if report.feature_histogram:
        feat_str = ", ".join(f"{k}={v}" for k, v in report.feature_histogram.items())
        lines.append(f"  Features:       {feat_str}")
    else:
        lines.append("  Features:       (none)")

    lines.append(f"  Violations:     {len(report.violations)}")
    if report.violations:
        lines.append("")
        lines.append("Budget Violations:")
        for v in report.violations:
            lines.append(f"  - [{v.hash_hex}] {v.code}: {v.message}")

    return "\n".join(lines)


def format_diff_text(report: PackDiffReport) -> str:
    """Format a human-readable summary of a `PackDiffReport`."""
    sign = "+" if report.byte_delta >= 0 else ""
    pack_sign = "+" if report.pack_byte_delta >= 0 else ""
    lines = [
        f"WGPK Pack Diff: {report.pack_a} -> {report.pack_b}",
        f"  Entries:        {report.entry_count_a} -> {report.entry_count_b} "
        f"({report.entry_count_b - report.entry_count_a:+d})",
        f"  WGSL bytes:     {report.total_wgsl_bytes_a} -> {report.total_wgsl_bytes_b} "
        f"({sign}{report.byte_delta})",
        f"  Pack bytes:     {report.pack_bytes_a} -> {report.pack_bytes_b} "
        f"({pack_sign}{report.pack_byte_delta})",
        f"  Added:          {len(report.added_hashes)}",
        f"  Removed:        {len(report.removed_hashes)}",
        f"  Changed:        {len(report.changed_hashes)}",
        f"  Unchanged:      {report.unchanged_count}",
        f"  Violations:     {report.violation_count_a} -> {report.violation_count_b}",
    ]
    if report.added_hashes:
        lines.append("  Added hashes:   " + ", ".join(format_shader_hash(h) for h in report.added_hashes))
    if report.removed_hashes:
        lines.append("  Removed hashes: " + ", ".join(format_shader_hash(h) for h in report.removed_hashes))
    if report.changed:
        lines.append("  Changed entries:")
        for item in report.changed:
            lines.append(
                f"    - {item.hash_hex}: {item.bytes_before} -> {item.bytes_after} bytes "
                f"({item.byte_delta:+d}), violations {item.violations_before} -> {item.violations_after}"
            )
    return "\n".join(lines)


def format_dump_diff_text(report: DumpDiffReport) -> str:
    """Format a strictly sanitized human-readable summary of a `DumpDiffReport`."""
    manifest_status = (
        f"loaded ({PIPELINE_DUMP_SCHEMA} v{PIPELINE_DUMP_SCHEMA_VERSION})"
        if report.manifest_loaded
        else "absent (scanned blob filenames)"
    )
    if report.reflect_loaded and report.reflect_source is not None:
        ver_str = f"v{report.reflect_version}, " if report.reflect_version is not None else ""
        reflect_status = f"{report.reflect_source} ({ver_str}{report.reflect_stage_count} stages)"
    else:
        reflect_status = "(none)"
    lines = [
        f"WGPK Pipeline Dump Coverage: {report.pack_source} vs {report.dump_source}",
        f"  Pack format:           WGPK v{report.pack_version}",
        f"  Manifest:              {manifest_status}",
        f"  Reflect sidecar:       {reflect_status}",
        f"  Pack TOC entries:      {report.pack_entry_count}",
        f"  Dump total stages:     {report.dump_total_stages}",
        f"  In pack:               {report.in_pack} / {report.dump_total_stages} ({report.pack_coverage_pct:.2f}%)",
        f"  Missing from pack:     {report.missing_from_pack} "
        f"(native={report.missing_native_from_pack}, dxil_only={report.missing_dxil_only_from_pack})",
        f"  In reflect:            {report.in_reflect} / {report.dump_total_stages} ({report.reflect_coverage_pct:.2f}%)",
        f"  Missing from reflect:  {report.missing_from_reflect} "
        f"(native={report.missing_native_from_reflect}, dxil_only={report.missing_dxil_only_from_reflect}; "
        f"in pack but missing reflect: {report.in_pack_missing_from_reflect})",
        "  By stage:",
    ]
    for stage in DUMP_STAGE_ORDER:
        counts = report.by_stage[stage]
        lines.append(
            f"    {stage:<9} total={counts.dump_total}, in_pack={counts.in_pack}, "
            f"missing_pack={counts.missing_from_pack}, in_reflect={counts.in_reflect}, "
            f"missing_reflect={counts.missing_from_reflect}"
        )

    lines.append("  By origin:")
    for origin in DUMP_ORIGIN_ORDER:
        counts = report.by_origin[origin]
        label = "native" if origin == "native" else "dxil_only"
        lines.append(
            f"    {label:<9} total={counts.dump_total}, in_pack={counts.in_pack}, "
            f"missing_pack={counts.missing_from_pack}, in_reflect={counts.in_reflect}, "
            f"missing_reflect={counts.missing_from_reflect}"
        )

    if report.sample_missing_native_pack_hashes:
        shown = len(report.sample_missing_native_pack_hashes)
        extra = report.missing_native_from_pack - shown
        suffix = f" (+{extra} more)" if extra > 0 else ""
        lines.append(
            f"  Sample missing native (RDNA2) from pack ({shown} of {report.missing_native_from_pack}){suffix}:"
        )
        lines.append("    " + ", ".join(report.sample_missing_native_pack_hashes))
    elif report.missing_native_from_pack > 0:
        lines.append(
            f"  Sample missing native (RDNA2) from pack (0 of {report.missing_native_from_pack}, "
            f"max_samples={report.max_samples})"
        )

    if report.sample_missing_dxil_pack_hashes:
        shown = len(report.sample_missing_dxil_pack_hashes)
        extra = report.missing_dxil_only_from_pack - shown
        suffix = f" (+{extra} more)" if extra > 0 else ""
        lines.append(
            f"  Sample missing DXIL-only from pack ({shown} of {report.missing_dxil_only_from_pack}){suffix}:"
        )
        lines.append("    " + ", ".join(report.sample_missing_dxil_pack_hashes))
    elif report.missing_dxil_only_from_pack > 0:
        lines.append(
            f"  Sample missing DXIL-only from pack (0 of {report.missing_dxil_only_from_pack}, "
            f"max_samples={report.max_samples})"
        )

    if report.sample_missing_pack_hashes:
        shown = len(report.sample_missing_pack_hashes)
        extra = report.missing_from_pack - shown
        suffix = f" (+{extra} more)" if extra > 0 else ""
        lines.append(
            f"  Sample missing from pack ({shown} of {report.missing_from_pack}){suffix}:"
        )
        lines.append("    " + ", ".join(report.sample_missing_pack_hashes))
    elif report.missing_from_pack > 0:
        lines.append(
            f"  Sample missing from pack (0 of {report.missing_from_pack}, max_samples={report.max_samples})"
        )

    if report.sample_missing_reflect_hashes:
        shown = len(report.sample_missing_reflect_hashes)
        extra = report.missing_from_reflect - shown
        suffix = f" (+{extra} more)" if extra > 0 else ""
        lines.append(
            f"  Sample missing from reflect ({shown} of {report.missing_from_reflect}){suffix}:"
        )
        lines.append("    " + ", ".join(report.sample_missing_reflect_hashes))
    elif report.missing_from_reflect > 0:
        lines.append(
            f"  Sample missing from reflect (0 of {report.missing_from_reflect}, max_samples={report.max_samples})"
        )

    return "\n".join(lines)


def format_syntax_verify_text(report: SyntaxVerifyReport) -> str:
    """Format a strictly sanitized human-readable summary of a `SyntaxVerifyReport`."""
    status = "OK" if report.clean else "FAILED"
    version_str = (
        f"{report.version} (flags=0x{report.flags:08x})"
        if report.version is not None and report.flags is not None
        else "(invalid)"
    )
    lines = [
        f"WGPK Syntax Pre-flight [{status}]: {report.source}",
        f"  Version:            {version_str}",
        f"  Pack size:          {report.pack_bytes} bytes",
        f"  Entries:            {report.entry_count} (payloads scanned: {report.entries_checked}, "
        f"wgsl bytes: {report.wgsl_bytes_scanned})",
        f"  Duplicate hashes:   {report.duplicate_hash_count}",
        f"  Module-scope lets:  {report.module_scope_let_count}",
        f"  Violations:         {len(report.violations)}",
    ]
    if report.violations_by_code:
        cats = ", ".join(f"{code}={count}" for code, count in report.violations_by_code.items())
        lines.append(f"  Categories:         {cats}")
    if report.violations:
        lines.append("")
        lines.append("Violations:")
        for v in report.violations:
            tags: list[str] = []
            if v.entry_index is not None:
                tags.append(f"entry={v.entry_index}")
            if v.hash_hex is not None:
                tags.append(v.hash_hex)
            if v.line is not None:
                tags.append(f"line={v.line}")
            tag_prefix = f"[{' '.join(tags)}] " if tags else ""
            lines.append(f"  - {tag_prefix}{v.code}: {v.message}")
    return "\n".join(lines)


def format_priority_hash_export_text(report: PriorityHashExportReport) -> str:
    """Format a strictly sanitized human-readable summary of a `PriorityHashExportReport`."""
    pack_str = report.pack_source if report.pack_source is not None else "(none)"
    logs_str = ", ".join(report.boot_log_sources) if report.boot_log_sources else "(none)"
    lines = [
        f"WGPK Priority Hashes Exported: {report.output}",
        f"  Pack source:        {pack_str} ({report.pack_hash_count} unique hashes)",
        f"  Boot log sources:   {logs_str} ({report.boot_log_hash_count} unique hashes)",
        f"  Emitted unique:     {report.unique_hash_count}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inspect_wgsl_pack.py",
        description=(
            "Inspect, pre-flight verify WGSL syntax/bounds, export priority hashes, "
            "validate WebGPU limits, diff binary WGPK (.wgsl.pack) shader bundles, "
            "and audit coverage against pipeline dumps."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser(
        "inspect",
        help=(
            "Inspect a .wgsl.pack bundle, run --verify-wgsl-syntax, export "
            "--emit-priority-hashes, or diff against a pipeline dump."
        ),
    )
    inspect_parser.add_argument(
        "pack",
        nargs="?",
        default=None,
        help=(
            "Path to the .wgsl.pack file (or '-' to read binary bytes from stdin). "
            "Optional only when --emit-priority-hashes is paired with --from-boot-log."
        ),
    )
    inspect_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit strictly sanitized JSON output (basenames only; no host paths).",
    )
    inspect_parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Exit with code 1 if any WebGPU limit violation is detected, or (with --diff-dump) "
            "if any dump stage is missing from the pack or loaded reflection sidecar."
        ),
    )
    inspect_parser.add_argument(
        "--verify-wgsl-syntax",
        action="store_true",
        dest="verify_wgsl_syntax",
        help=(
            "Run fast streaming WGPK pre-flight validation (header/bounds/overlap/"
            "zero-length/duplicate-hash/UTF-8/module-scope 'let' checks) and exit non-zero "
            "when any violation is found."
        ),
    )
    inspect_parser.add_argument(
        "--emit-priority-hashes",
        dest="emit_priority_hashes",
        default=None,
        metavar="OUT_PATH",
        help=(
            "Extract unique 16-hex shader hashes from the WGPK pack and/or --from-boot-log "
            "and write a deduplicated sorted priority-hash list for "
            "`playgta6-shaders pack-rdna2 --priority-hashes`."
        ),
    )
    inspect_parser.add_argument(
        "--from-boot-log",
        dest="from_boot_log",
        action="append",
        default=[],
        metavar="LOG_PATH",
        help=(
            "Optional sanitized browser/native boot log containing shader hash references "
            "(miss/hit/0x...) to merge into --emit-priority-hashes (repeatable)."
        ),
    )
    inspect_parser.add_argument(
        "--diff-dump",
        dest="diff_dump",
        default=None,
        metavar="DIR",
        help=(
            "Compare a playgta6-pipeline-dump directory (manifest.json and/or native/*.bin) "
            "against this .wgsl.pack TOC and optional .reflect.json sidecar."
        ),
    )
    inspect_parser.add_argument(
        "--reflect",
        dest="reflect",
        default=None,
        metavar="REFLECT_JSON",
        help=(
            "Optional path to a <pack>.reflect.json sidecar for --diff-dump "
            "(auto-detects <pack>.reflect.json when omitted)."
        ),
    )
    inspect_parser.add_argument(
        "--max-samples",
        dest="max_samples",
        type=int,
        default=DEFAULT_MAX_MISSING_SAMPLES,
        metavar="N",
        help=(
            "Maximum number of missing shader hashes per sample list in --diff-dump mode "
            f"(default: {DEFAULT_MAX_MISSING_SAMPLES})."
        ),
    )

    diff_parser = subparsers.add_parser(
        "diff",
        help="Diff two .wgsl.pack bundles by shader hash, payload bytes, and audits.",
    )
    diff_parser.add_argument("pack_a", metavar="packA", help="Baseline .wgsl.pack file.")
    diff_parser.add_argument("pack_b", metavar="packB", help="Updated .wgsl.pack file.")
    diff_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit strictly sanitized JSON output (basenames only; no host paths).",
    )

    return parser


def _emit_error(
    *,
    as_json: bool,
    command: str,
    source_label: str,
    error_code: str,
    message: str,
) -> int:
    if as_json:
        payload = {
            "ok": False,
            "command": command,
            "source": source_label,
            "errorCode": error_code,
            "error": message,
        }
        print(json.dumps(payload, indent=2))
    else:
        print(f"Error: {message}", file=sys.stderr)
    return 1


def _cmd_inspect_diff_dump(args: argparse.Namespace) -> int:
    source_label = sanitize_source_label(args.pack)
    dump_label = sanitize_source_label(args.diff_dump)
    reflect_label = sanitize_source_label(args.reflect) if args.reflect is not None else None

    if args.max_samples < 0:
        return _emit_error(
            as_json=args.as_json,
            command="inspect",
            source_label=source_label,
            error_code="invalid_argument",
            message=f"--max-samples must be non-negative, got {args.max_samples}",
        )

    try:
        if args.pack == "-":
            raw = sys.stdin.buffer.read()
            report = diff_pack_against_dump(
                raw,
                Path(args.diff_dump),
                reflect_path=Path(args.reflect) if args.reflect is not None else None,
                max_samples=args.max_samples,
                pack_label="<stdin>",
                dump_label=dump_label,
                reflect_label=reflect_label,
            )
        else:
            report = diff_pack_against_dump(
                Path(args.pack),
                Path(args.diff_dump),
                reflect_path=Path(args.reflect) if args.reflect is not None else None,
                max_samples=args.max_samples,
                pack_label=source_label,
                dump_label=dump_label,
                reflect_label=reflect_label,
            )
    except OSError as exc:
        return _emit_error(
            as_json=args.as_json,
            command="inspect",
            source_label=source_label,
            error_code="io_error",
            message=_sanitize_os_error(args.pack, exc),
        )
    except WgpkParseError as exc:
        return _emit_error(
            as_json=args.as_json,
            command="inspect",
            source_label=source_label,
            error_code=exc.code,
            message=exc.message,
        )
    except DumpDiffError as exc:
        return _emit_error(
            as_json=args.as_json,
            command="inspect",
            source_label=exc.source or dump_label,
            error_code=exc.code,
            message=exc.message,
        )

    passed = report.clean if args.strict else True
    if args.as_json:
        payload = report.to_dict()
        payload["ok"] = passed
        payload["strict"] = bool(args.strict)
        print(json.dumps(payload, indent=2))
    else:
        print(format_dump_diff_text(report))

    return 0 if passed else 1


def _cmd_inspect_verify_syntax(args: argparse.Namespace) -> int:
    source_label = sanitize_source_label(args.pack)
    if args.pack is None:
        return _emit_error(
            as_json=args.as_json,
            command="inspect",
            source_label="<none>",
            error_code="invalid_argument",
            message="--verify-wgsl-syntax requires a <pack> path",
        )

    raw_stdin: bytes | None = None
    try:
        if args.pack == "-":
            raw_stdin = sys.stdin.buffer.read()
            report = verify_wgsl_pack_syntax(raw_stdin, source_label="<stdin>")
        else:
            report = verify_wgsl_pack_syntax(Path(args.pack), source_label=source_label)
    except OSError as exc:
        return _emit_error(
            as_json=args.as_json,
            command="inspect",
            source_label=source_label,
            error_code="io_error",
            message=_sanitize_os_error(args.pack, exc),
        )

    export_report: PriorityHashExportReport | None = None
    if report.clean and args.emit_priority_hashes is not None:
        pack_input: Path | bytes = raw_stdin if raw_stdin is not None else Path(args.pack)
        try:
            export_report = emit_priority_hashes(
                Path(args.emit_priority_hashes),
                pack_or_bytes=pack_input,
                boot_logs=[Path(p) for p in args.from_boot_log],
                pack_label="<stdin>" if raw_stdin is not None else source_label,
            )
        except OSError as exc:
            err_target = exc.filename if getattr(exc, "filename", None) else args.emit_priority_hashes
            return _emit_error(
                as_json=args.as_json,
                command="inspect",
                source_label=sanitize_source_label(err_target),
                error_code="io_error",
                message=_sanitize_os_error(err_target, exc),
            )
        except WgpkParseError as exc:
            return _emit_error(
                as_json=args.as_json,
                command="inspect",
                source_label=source_label,
                error_code=exc.code,
                message=exc.message,
            )

    if args.as_json:
        payload = report.to_dict()
        payload["ok"] = report.clean
        if export_report is not None:
            payload["priorityHashes"] = export_report.to_dict()
        print(json.dumps(payload, indent=2))
    else:
        print(format_syntax_verify_text(report))
        if export_report is not None:
            print("")
            print(format_priority_hash_export_text(export_report))

    return 0 if report.clean else 1


def _cmd_inspect_emit_priority_hashes(args: argparse.Namespace) -> int:
    source_label = sanitize_source_label(args.pack) if args.pack is not None else sanitize_source_label(args.emit_priority_hashes)
    if args.pack is None and not args.from_boot_log:
        return _emit_error(
            as_json=args.as_json,
            command="inspect",
            source_label=source_label,
            error_code="invalid_argument",
            message="--emit-priority-hashes requires a <pack> path and/or --from-boot-log",
        )

    pack_input: Path | bytes | None = None
    pack_label: str | None = None
    try:
        if args.pack == "-":
            pack_input = sys.stdin.buffer.read()
            pack_label = "<stdin>"
        elif args.pack is not None:
            pack_input = Path(args.pack)
            pack_label = sanitize_source_label(args.pack)

        report = emit_priority_hashes(
            Path(args.emit_priority_hashes),
            pack_or_bytes=pack_input,
            boot_logs=[Path(p) for p in args.from_boot_log],
            pack_label=pack_label,
        )
    except OSError as exc:
        err_target = exc.filename if getattr(exc, "filename", None) else (args.pack or args.emit_priority_hashes)
        return _emit_error(
            as_json=args.as_json,
            command="inspect",
            source_label=sanitize_source_label(err_target),
            error_code="io_error",
            message=_sanitize_os_error(err_target, exc),
        )
    except WgpkParseError as exc:
        return _emit_error(
            as_json=args.as_json,
            command="inspect",
            source_label=pack_label or source_label,
            error_code=exc.code,
            message=exc.message,
        )

    if args.as_json:
        payload = report.to_dict()
        payload["ok"] = True
        print(json.dumps(payload, indent=2))
    else:
        print(format_priority_hash_export_text(report))

    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    source_label = sanitize_source_label(args.pack) if args.pack is not None else "<none>"

    if args.from_boot_log and args.emit_priority_hashes is None:
        return _emit_error(
            as_json=args.as_json,
            command="inspect",
            source_label=source_label,
            error_code="invalid_argument",
            message="--from-boot-log requires --emit-priority-hashes",
        )

    if args.diff_dump is not None:
        if args.verify_wgsl_syntax or args.emit_priority_hashes is not None:
            return _emit_error(
                as_json=args.as_json,
                command="inspect",
                source_label=source_label,
                error_code="invalid_argument",
                message="--diff-dump cannot be combined with --verify-wgsl-syntax or --emit-priority-hashes",
            )
        if args.pack is None:
            return _emit_error(
                as_json=args.as_json,
                command="inspect",
                source_label=source_label,
                error_code="invalid_argument",
                message="--diff-dump requires a <pack> path",
            )
        return _cmd_inspect_diff_dump(args)

    if args.reflect is not None:
        return _emit_error(
            as_json=args.as_json,
            command="inspect",
            source_label=source_label,
            error_code="invalid_argument",
            message="--reflect requires --diff-dump",
        )

    if args.verify_wgsl_syntax:
        return _cmd_inspect_verify_syntax(args)

    if args.emit_priority_hashes is not None:
        return _cmd_inspect_emit_priority_hashes(args)

    if args.pack is None:
        return _emit_error(
            as_json=args.as_json,
            command="inspect",
            source_label=source_label,
            error_code="invalid_argument",
            message="inspect requires a <pack> path",
        )

    try:
        if args.pack == "-":
            raw = sys.stdin.buffer.read()
            report = inspect_pack(raw, source_label="<stdin>")
        else:
            report = inspect_pack(Path(args.pack), source_label=source_label)
    except OSError as exc:
        return _emit_error(
            as_json=args.as_json,
            command="inspect",
            source_label=source_label,
            error_code="io_error",
            message=_sanitize_os_error(args.pack, exc),
        )
    except WgpkParseError as exc:
        return _emit_error(
            as_json=args.as_json,
            command="inspect",
            source_label=source_label,
            error_code=exc.code,
            message=exc.message,
        )

    passed = report.clean if args.strict else True
    if args.as_json:
        payload = report.to_dict()
        payload["ok"] = passed
        payload["strict"] = bool(args.strict)
        print(json.dumps(payload, indent=2))
    else:
        print(format_inspect_text(report))

    return 0 if passed else 1


def _cmd_diff(args: argparse.Namespace) -> int:
    label_a = sanitize_source_label(args.pack_a)
    label_b = sanitize_source_label(args.pack_b)

    try:
        report_a, map_a = _inspect_source(
            Path(args.pack_a),
            limits=DEFAULT_WEBGPU_LIMITS,
            source_label=label_a,
            collect_digests=True,
        )
    except OSError as exc:
        return _emit_error(
            as_json=args.as_json,
            command="diff",
            source_label=label_a,
            error_code="io_error",
            message=_sanitize_os_error(args.pack_a, exc),
        )
    except WgpkParseError as exc:
        return _emit_error(
            as_json=args.as_json,
            command="diff",
            source_label=label_a,
            error_code=exc.code,
            message=f"{label_a}: {exc.message}",
        )

    try:
        report_b, map_b = _inspect_source(
            Path(args.pack_b),
            limits=DEFAULT_WEBGPU_LIMITS,
            source_label=label_b,
            collect_digests=True,
        )
    except OSError as exc:
        return _emit_error(
            as_json=args.as_json,
            command="diff",
            source_label=label_b,
            error_code="io_error",
            message=_sanitize_os_error(args.pack_b, exc),
        )
    except WgpkParseError as exc:
        return _emit_error(
            as_json=args.as_json,
            command="diff",
            source_label=label_b,
            error_code=exc.code,
            message=f"{label_b}: {exc.message}",
        )

    assert map_a is not None and map_b is not None
    report = _diff_inspected_packs(report_a, map_a, report_b, map_b)
    if args.as_json:
        payload = report.to_dict()
        payload["ok"] = True
        print(json.dumps(payload, indent=2))
    else:
        print(format_diff_text(report))

    return 0


def _normalize_cli_argv(argv: Sequence[str]) -> list[str]:
    """Allow shorthand flags (`--diff-dump`, `--verify-wgsl-syntax`, `--emit-priority-hashes`,
    `--from-boot-log`) in addition to explicit `inspect ...`."""
    tokens = list(argv)
    if not tokens:
        return tokens
    if tokens[0] in ("inspect", "diff", "-h", "--help"):
        return tokens
    shorthand_flags = (
        "--diff-dump",
        "--verify-wgsl-syntax",
        "--emit-priority-hashes",
        "--from-boot-log",
    )
    if any(
        tok in shorthand_flags or any(tok.startswith(f"{flag}=") for flag in shorthand_flags)
        for tok in tokens
    ):
        return ["inspect", *tokens]
    return tokens


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    raw_argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(_normalize_cli_argv(raw_argv))
    if args.command == "inspect":
        return _cmd_inspect(args)
    if args.command == "diff":
        return _cmd_diff(args)
    parser.error(f"unknown command: {args.command}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
