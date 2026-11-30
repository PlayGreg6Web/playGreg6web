#!/usr/bin/env python3
"""Streaming O(1)-RAM WebAssembly binary section scanner (pure Python 3.12 stdlib).

Shared by `tools/check_wasm_exports.py`, `tools/stage_browser_boot.py`, and
`tools/verify_browser_boot_bundle.py` to inspect multi-hundred-MiB Wasm64
binaries (e.g. `runtime.wasm` and `guest_part_0.wasm`) without loading `CODE`,
`DATA`, or large custom debug sections into RAM.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator, TypeVar

WASM_MAGIC = b"\x00asm"
WASM_VERSION = 1
WASM_HEADER_BYTES = 8

SECTION_CUSTOM = 0
SECTION_TYPE = 1
SECTION_IMPORT = 2
SECTION_FUNCTION = 3
SECTION_TABLE = 4
SECTION_MEMORY = 5
SECTION_GLOBAL = 6
SECTION_EXPORT = 7
SECTION_START = 8
SECTION_ELEMENT = 9
SECTION_CODE = 10
SECTION_DATA = 11
SECTION_DATA_COUNT = 12
SECTION_TAG = 13

SECTION_NAMES: dict[int, str] = {
    SECTION_CUSTOM: "custom",
    SECTION_TYPE: "type",
    SECTION_IMPORT: "import",
    SECTION_FUNCTION: "function",
    SECTION_TABLE: "table",
    SECTION_MEMORY: "memory",
    SECTION_GLOBAL: "global",
    SECTION_EXPORT: "export",
    SECTION_START: "start",
    SECTION_ELEMENT: "element",
    SECTION_CODE: "code",
    SECTION_DATA: "data",
    SECTION_DATA_COUNT: "data_count",
    SECTION_TAG: "tag",
}

WASM_EXPORT_VALID_KINDS: frozenset[int] = frozenset({0x00, 0x01, 0x02, 0x03, 0x04})

_HEADER_STRUCT = struct.Struct("<4sI")


class WasmScanError(ValueError):
    """Raised when a WebAssembly binary header or section framing is malformed."""

    def __init__(self, message: str, *, offset: int | None = None) -> None:
        self.message = message
        self.offset = offset
        full = f"{message} (at offset 0x{offset:x})" if offset is not None else message
        super().__init__(full)


_ErrT = TypeVar("_ErrT", bound=WasmScanError)


@dataclass(frozen=True, slots=True)
class WasmSectionSlice:
    """Framing metadata for a single WebAssembly section in a stream."""

    id: int
    name: str
    offset: int
    payload_offset: int
    size: int

    @property
    def end_offset(self) -> int:
        return self.payload_offset + self.size


def _read_u8_stream(
    fh: BinaryIO,
    pos: int,
    end: int,
    *,
    context: str,
    error_cls: type[WasmScanError] = WasmScanError,
) -> tuple[int, int]:
    if pos >= end:
        raise error_cls(f"unexpected EOF reading {context}", offset=pos)
    raw = fh.read(1)
    if len(raw) != 1:
        raise error_cls(f"unexpected EOF reading {context}", offset=pos)
    return raw[0], pos + 1


def read_uleb128_u32_stream(
    fh: BinaryIO,
    pos: int,
    end: int,
    *,
    context: str = "u32",
    error_cls: type[WasmScanError] = WasmScanError,
) -> tuple[int, int]:
    """Decode an unsigned 32-bit LEB128 integer from `fh` bounded by `end`."""
    start_offset = pos
    if pos >= end:
        raise error_cls(
            f"unexpected EOF while decoding LEB128 {context}",
            offset=start_offset,
        )
    raw = fh.read(1)
    if len(raw) != 1:
        raise error_cls(
            f"unexpected EOF while decoding LEB128 {context}",
            offset=start_offset,
        )
    byte = raw[0]
    pos += 1
    if byte < 0x80:
        return byte, pos

    result = byte & 0x7F
    shift = 7
    for byte_index in range(1, 5):
        if pos >= end:
            raise error_cls(
                f"unexpected EOF while decoding LEB128 {context}",
                offset=start_offset,
            )
        raw = fh.read(1)
        if len(raw) != 1:
            raise error_cls(
                f"unexpected EOF while decoding LEB128 {context}",
                offset=start_offset,
            )
        byte = raw[0]
        pos += 1
        if byte_index == 4:
            if byte & 0x80:
                raise error_cls(
                    f"overlong LEB128 {context} (exceeds 5 bytes)",
                    offset=start_offset,
                )
            if byte & 0xF0:
                raise error_cls(
                    f"LEB128 {context} overflows 32 bits",
                    offset=start_offset,
                )
        result |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return result, pos
        shift += 7

    raise error_cls(f"overlong LEB128 {context}", offset=start_offset)


def read_exact_stream(
    fh: BinaryIO,
    count: int,
    *,
    offset: int,
    context: str = "data",
    error_cls: type[WasmScanError] = WasmScanError,
) -> bytes:
    """Read exactly `count` bytes from `fh`, raising `error_cls` on short read."""
    if count == 0:
        return b""
    data = fh.read(count)
    if len(data) != count:
        raise error_cls(
            f"unexpected EOF reading {context}: need {count} bytes, only {len(data)} available",
            offset=offset,
        )
    return data


def read_custom_section_name_stream(
    fh: BinaryIO,
    *,
    payload_offset: int,
    section_size: int,
    error_cls: type[WasmScanError] = WasmScanError,
) -> tuple[str, int, int]:
    """Read only the leading UTF-8 name of a custom section from `fh`.

    Returns `(custom_name, body_offset, body_length)`. Any trailing payload
    (e.g. multi-hundred-MiB DWARF or `name` debug info) is left unread so the
    caller can skip it with `seek()`.
    """
    sec_end = payload_offset + section_size
    name_len, pos = read_uleb128_u32_stream(
        fh,
        payload_offset,
        sec_end,
        context="custom section name length",
        error_cls=error_cls,
    )
    available = sec_end - pos
    if name_len > available:
        raise error_cls(
            f"unexpected EOF reading custom section name: need {name_len} bytes, "
            f"only {available} available",
            offset=pos,
        )
    raw = read_exact_stream(
        fh,
        name_len,
        offset=pos,
        context="custom section name",
        error_cls=error_cls,
    )
    try:
        name = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise error_cls(
            f"invalid UTF-8 in custom section name: {exc}",
            offset=payload_offset,
        ) from exc
    body_offset = pos + name_len
    return name, body_offset, sec_end - body_offset


def read_wasm_header_stream(
    fh: BinaryIO,
    byte_size: int,
    *,
    error_cls: type[WasmScanError] = WasmScanError,
) -> int:
    """Validate the 8-byte `\\0asm` header and return the Wasm binary version."""
    if byte_size < WASM_HEADER_BYTES:
        raise error_cls(
            f"Wasm binary too short: expected at least {WASM_HEADER_BYTES} header bytes, "
            f"got {byte_size}",
            offset=0,
        )
    header = fh.read(WASM_HEADER_BYTES)
    if len(header) < WASM_HEADER_BYTES:
        raise error_cls(
            f"Wasm binary too short: expected at least {WASM_HEADER_BYTES} header bytes, "
            f"got {len(header)}",
            offset=0,
        )
    magic, version = _HEADER_STRUCT.unpack_from(header, 0)
    if magic != WASM_MAGIC:
        raise error_cls(
            f"invalid Wasm magic {magic!r} (expected {WASM_MAGIC!r})",
            offset=0,
        )
    if version != WASM_VERSION:
        raise error_cls(
            f"unsupported Wasm version {version} (expected {WASM_VERSION})",
            offset=4,
        )
    return version


def iter_wasm_sections_stream(
    fh: BinaryIO,
    byte_size: int,
    *,
    error_cls: type[WasmScanError] = WasmScanError,
    allow_unknown_section_ids: bool = False,
) -> Iterator[WasmSectionSlice]:
    """Iterate section headers in a seekable Wasm stream starting right after the 8-byte header.

    Callers may read part or all of a section's payload from `fh` (positioned at
    `section.payload_offset`) or read nothing at all; after each yield, this
    iterator seeks directly to `section.end_offset` so large `CODE`, `DATA`,
    and debug custom sections are skipped in O(1) RAM and O(1) syscalls.
    """
    pos = WASM_HEADER_BYTES
    while pos < byte_size:
        sec_offset = pos
        sec_id, pos = _read_u8_stream(
            fh, pos, byte_size, context="section id", error_cls=error_cls
        )
        sec_name = SECTION_NAMES.get(sec_id)
        if sec_name is None:
            if not allow_unknown_section_ids:
                raise error_cls(f"unknown section id {sec_id}", offset=sec_offset)
            sec_name = f"section_{sec_id}"

        sec_size, pos = read_uleb128_u32_stream(
            fh,
            pos,
            byte_size,
            context=f"{sec_name} section size",
            error_cls=error_cls,
        )
        payload_offset = pos
        sec_end = payload_offset + sec_size
        if sec_end > byte_size:
            raise error_cls(
                f"truncated {sec_name} section (id={sec_id}): need {sec_size} bytes, "
                f"only {byte_size - payload_offset} available",
                offset=payload_offset,
            )

        yield WasmSectionSlice(
            id=sec_id,
            name=sec_name,
            offset=sec_offset,
            payload_offset=payload_offset,
            size=sec_size,
        )

        if fh.tell() != sec_end:
            fh.seek(sec_end, os.SEEK_SET)
        pos = sec_end


def _read_uleb128_u32_mem(
    buf: memoryview,
    pos: int,
    end: int,
    *,
    context: str,
) -> tuple[int, int]:
    if pos >= end:
        raise ValueError(f"truncated ULEB128 while reading {context}")
    byte = buf[pos]
    pos += 1
    if byte < 0x80:
        return byte, pos
    result = byte & 0x7F
    shift = 7
    for byte_idx in range(1, 5):
        if pos >= end:
            raise ValueError(f"truncated ULEB128 while reading {context}")
        byte = buf[pos]
        pos += 1
        if byte_idx == 4:
            if byte & 0x80:
                raise ValueError(f"overlong ULEB128 while reading {context}")
            if byte & 0xF0:
                raise ValueError(f"ULEB128 u32 overflow while reading {context}")
        result |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return result, pos
        shift += 7
    raise ValueError(f"overlong ULEB128 while reading {context}")


def decode_export_section_payload(data: bytes | bytearray | memoryview) -> list[tuple[str, int, int]]:
    """Decode a Wasm export section (id=7) payload into `(name, kind_code, index)` tuples."""
    view = memoryview(data)
    sec_end = len(view)
    cur = 0
    export_count, cur = _read_uleb128_u32_mem(view, cur, sec_end, context="export count")
    exports: list[tuple[str, int, int]] = []
    for idx in range(export_count):
        name_len, cur = _read_uleb128_u32_mem(
            view, cur, sec_end, context=f"export[{idx}] name length"
        )
        name_end = cur + name_len
        if name_end > sec_end:
            raise ValueError(f"truncated Wasm export[{idx}] name: need {name_len} bytes")
        try:
            name = bytes(view[cur:name_end]).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"invalid UTF-8 in Wasm export[{idx}] name") from exc
        cur = name_end
        if cur >= sec_end:
            raise ValueError(f"truncated Wasm export[{idx}] kind")
        kind_code = view[cur]
        cur += 1
        if kind_code not in WASM_EXPORT_VALID_KINDS:
            raise ValueError(f"unknown Wasm export[{idx}] kind 0x{kind_code:02x}")
        export_index, cur = _read_uleb128_u32_mem(
            view, cur, sec_end, context=f"export[{idx}] index"
        )
        exports.append((name, int(kind_code), int(export_index)))
    if cur != sec_end:
        raise ValueError(f"trailing {sec_end - cur} byte(s) in Wasm export section")
    return exports


def parse_wasm_export_section_file(path: str | Path) -> list[tuple[str, int, int]]:
    """Stream-scan a `.wasm` file on disk and decode only section id `7` (exports) in O(1) RAM."""
    file_path = Path(path)
    with file_path.open("rb") as fh:
        byte_size = int(os.fstat(fh.fileno()).st_size)
        read_wasm_header_stream(fh, byte_size)
        exports: list[tuple[str, int, int]] = []
        for section in iter_wasm_sections_stream(
            fh,
            byte_size,
            allow_unknown_section_ids=True,
        ):
            if section.id == SECTION_EXPORT:
                payload = read_exact_stream(
                    fh,
                    section.size,
                    offset=section.payload_offset,
                    context="export section",
                )
                exports.extend(decode_export_section_payload(payload))
        return exports
