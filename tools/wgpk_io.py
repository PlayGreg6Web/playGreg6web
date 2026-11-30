#!/usr/bin/env python3
"""Shared streaming WGPK v1/v2 binary I/O and `.reflect.json` sidecar helpers.

Pure Python 3.12 stdlib only. Designed for multi-GiB `.wgsl.pack` archives (15,000+ shaders)
and ~80 MiB `.reflect.json` sidecars with O(1) bounded memory, zero per-chunk heap allocations,
contiguous-run coalescing, and byte-identical deterministic JSON serialization.
"""

from __future__ import annotations

import codecs
import hashlib
import json
import os
import re
import struct
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, BinaryIO

WGPK_MAGIC = b"WGPK"
HEADER_STRUCT = struct.Struct("<4sIII")
ENTRY_V1_STRUCT = struct.Struct("<QB3sII")  # hash, stage, reserved, offset, length (20B)
ENTRY_V2_STRUCT = struct.Struct("<QB3sIQ")  # hash, stage, reserved, length, offset (24B)

DEFAULT_STREAM_CHUNK_BYTES = 8 * 1024 * 1024
DEFAULT_TOC_CHUNK_ENTRIES = 4096
DEFAULT_JSON_FLUSH_BYTES = 262_144

EMPTY_SHA256_HEX = hashlib.sha256(b"").hexdigest()
U64_MAX = 0xFFFFFFFFFFFFFFFF

_HEX_U64_RE = re.compile(r"^[0-9a-fA-F]{1,16}$")


def parse_hex_u64(value: str) -> int:
    """Parse a 1..16 digit hex string (optional `0x`/`0X` prefix, optional whitespace) into u64.

    Raises `ValueError` if invalid or out of unsigned 64-bit range.
    """
    trimmed = value.strip()
    if trimmed.startswith(("0x", "0X")):
        raw_hex = trimmed[2:]
    else:
        raw_hex = trimmed
    if not raw_hex or len(raw_hex) > 16 or _HEX_U64_RE.match(raw_hex) is None:
        raise ValueError(f"invalid hex shader hash: {value!r}")
    return int(raw_hex, 16)


def read_exact(fh: BinaryIO, count: int) -> bytes:
    """Read up to `count` bytes from `fh`, looping over short reads until full or EOF."""
    if count <= 0:
        return b""
    first = fh.read(count)
    if not first:
        return b""
    if len(first) == count:
        return first
    chunks = [first]
    remaining = count - len(first)
    while remaining > 0:
        chunk = fh.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_into_exact(fh: BinaryIO, mv: memoryview) -> int:
    """Fill `mv` from `fh` via `readinto` (falling back to `read`), looping across short reads.

    Returns total bytes read (`< len(mv)` only on EOF).
    """
    target = len(mv)
    if target <= 0:
        return 0
    readinto = getattr(fh, "readinto", None)
    if readinto is not None:
        total = 0
        while total < target:
            n = readinto(mv[total:])
            if not n:
                break
            total += n
        return total
    total = 0
    while total < target:
        chunk = fh.read(target - total)
        if not chunk:
            break
        end = total + len(chunk)
        mv[total:end] = chunk
        total = end
    return total


def iter_toc_chunks(
    fh: BinaryIO,
    version: int,
    entry_count: int,
    *,
    chunk_entries: int = DEFAULT_TOC_CHUNK_ENTRIES,
) -> Iterator[tuple[int, int, int, int, int]]:
    """Yield `(entry_index, shader_hash, stage_raw, offset, length)` in bounded C-speed TOC chunks.

    Assumes `fh` is already positioned at byte 16 (immediately after the WGPK header).
    Raises `EOFError` if the entry table is truncated before `entry_count` entries are read.
    """
    if entry_count <= 0:
        return
    is_v2 = version == 2
    ent = ENTRY_V2_STRUCT if is_v2 else ENTRY_V1_STRUCT
    ent_size = ent.size
    iter_unpack = ent.iter_unpack
    remaining = entry_count
    idx = 0
    batch_cap = min(chunk_entries, entry_count)
    buf = bytearray(batch_cap * ent_size)
    mv = memoryview(buf)

    while remaining > 0:
        batch = chunk_entries if remaining > chunk_entries else remaining
        want = batch * ent_size
        view = mv[:want]
        got = read_into_exact(fh, view)
        if got != want:
            raise EOFError(f"truncated WGPK entry table: read {got} of {want} bytes")
        if is_v2:
            for shader_hash, stage_raw, _reserved, length, offset in iter_unpack(view):
                yield idx, shader_hash, stage_raw, offset, length
                idx += 1
        else:
            for shader_hash, stage_raw, _reserved, offset, length in iter_unpack(view):
                yield idx, shader_hash, stage_raw, offset, length
                idx += 1
        remaining -= batch


def copy_range(
    src: BinaryIO,
    dst: BinaryIO,
    offset: int,
    length: int,
    buf: bytearray,
    *,
    src_pos: int | None = None,
) -> int:
    """Stream `length` bytes from `src` at `offset` into `dst` using reusable `buf`.

    Skips `src.seek(offset)` when `src_pos == offset` to preserve read-ahead buffers.
    Returns the updated stream position (`offset + length`). Raises `EOFError` on short read.
    """
    if length <= 0:
        return offset if src_pos is None else src_pos
    if src_pos != offset:
        src.seek(offset)
    mv = memoryview(buf)
    buf_len = len(buf)
    left = length
    cur = offset
    while left > 0:
        want = buf_len if left > buf_len else left
        view = mv[:want]
        got = read_into_exact(src, view)
        if got != want:
            if got > 0:
                dst.write(view[:got])
                cur += got
            raise EOFError(f"short read: got {cur - offset} of {length} bytes")
        dst.write(view)
        cur += want
        left -= want
    return cur


def coalesce_copy_runs(
    items: Iterable[tuple[int, int, int, Any]],
) -> list[tuple[int, int, int, Any]]:
    """Coalesce consecutive `(src_idx, offset, length, tag)` copy ops that are contiguous on disk.

    Adjacent entries from the same `src_idx` where `next_offset == prev_offset + prev_length`
    collapse into a single sequential transfer, dramatically reducing `seek`/`read`/`write` calls
    when merging or subsetting multi-GiB WGPK packs.
    """
    runs: list[tuple[int, int, int, Any]] = []
    for src_idx, offset, length, tag in items:
        if length <= 0:
            continue
        if runs:
            prev_idx, prev_off, prev_len, prev_tag = runs[-1]
            if prev_idx == src_idx and prev_off + prev_len == offset:
                runs[-1] = (prev_idx, prev_off, prev_len + length, prev_tag)
                continue
        runs.append((src_idx, offset, length, tag))
    return runs


def stream_slice_sha256_and_utf8(
    fh: BinaryIO,
    offset: int,
    length: int,
    buf: bytearray,
    *,
    check_utf8: bool = True,
    cur_pos: int | None = None,
) -> tuple[str, int]:
    """Stream `[offset .. offset + length)` using reusable `buf`, returning `(sha256_hex, new_pos)`.

    Uses zero-copy `memoryview` + `readinto` + `codecs.utf_8_decode` on single-chunk payloads
    (the common case for shaders <= 8 MiB) and an incremental UTF-8 decoder for larger payloads.
    Raises `EOFError` on short read and `UnicodeDecodeError` on invalid UTF-8.
    """
    if length <= 0:
        return EMPTY_SHA256_HEX, (offset if cur_pos is None else cur_pos)
    if cur_pos != offset:
        fh.seek(offset)
    mv = memoryview(buf)
    buf_len = len(buf)

    if length <= buf_len:
        view = mv[:length]
        got = read_into_exact(fh, view)
        if got != length:
            raise EOFError(f"short read ({got} of {length} bytes)")
        if check_utf8:
            codecs.utf_8_decode(view, "strict", True)
        return hashlib.sha256(view).hexdigest(), offset + length

    hasher = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8")() if check_utf8 else None
    left = length
    cur = offset
    while left > 0:
        want = buf_len if left > buf_len else left
        view = mv[:want]
        got = read_into_exact(fh, view)
        if got == 0:
            raise EOFError(f"short read ({cur - offset} of {length} bytes)")
        actual = view[:got]
        hasher.update(actual)
        if decoder is not None:
            decoder.decode(actual, final=False)
        cur += got
        left -= got
    if decoder is not None:
        decoder.decode(b"", final=True)
    return hasher.hexdigest(), cur


def load_json_bytes(path: Path) -> Any:
    """Read a UTF-8 (optional BOM) JSON file from binary bytes directly into `json.loads`."""
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    return json.loads(raw)


def write_sidecar_json(
    path: Path,
    doc: dict[str, Any],
    *,
    indent: int = 1,
    flush_bytes: int = DEFAULT_JSON_FLUSH_BYTES,
) -> None:
    """Stream a `.reflect.json` sidecar dict to `path` in bounded RAM.

    Output is 100% byte-for-byte identical to `json.dumps(doc, indent=indent) + "\\n"` with
    LF line endings, without allocating a full-file string or byte buffer in memory.
    """
    if not isinstance(doc, dict) or not doc or "stages" not in doc or not isinstance(doc["stages"], dict):
        with path.open("wb", buffering=1024 * 1024) as f:
            f.write(json.dumps(doc, indent=indent).encode("utf-8"))
            f.write(b"\n")
        return

    enc = json.JSONEncoder(indent=indent).encode
    ind1 = " " * indent
    ind2 = " " * (indent * 2)
    nl_ind1 = "\n" + ind1
    nl_ind2 = "\n" + ind2
    keys = list(doc.keys())
    n_keys = len(keys)

    with path.open("wb", buffering=1024 * 1024) as f:
        buf: list[str] = ["{\n"]
        buf_len = 2

        for ki, k in enumerate(keys):
            comma = ",\n" if ki + 1 < n_keys else "\n"
            k_json = json.dumps(k)
            if k != "stages":
                val_json = enc(doc[k])
                if "\n" in val_json:
                    val_json = val_json.replace("\n", nl_ind1)
                piece = f"{ind1}{k_json}: {val_json}{comma}"
                buf.append(piece)
                buf_len += len(piece)
            else:
                stages = doc["stages"]
                if not stages:
                    piece = f"{ind1}{k_json}: {{}}{comma}"
                    buf.append(piece)
                    buf_len += len(piece)
                else:
                    header = f"{ind1}{k_json}: {{\n"
                    buf.append(header)
                    buf_len += len(header)
                    n_stages = len(stages)
                    for si, (sk, sv) in enumerate(stages.items()):
                        s_comma = ",\n" if si + 1 < n_stages else "\n"
                        val_json = enc(sv)
                        if "\n" in val_json:
                            val_json = val_json.replace("\n", nl_ind2)
                        if isinstance(sk, str) and sk.isascii() and '"' not in sk and "\\" not in sk:
                            # Fast path for canonical `"0x..."` hex keys (no JSON escaping needed).
                            if all(32 <= ord(c) <= 126 for c in sk):
                                sk_json = f'"{sk}"'
                            else:
                                sk_json = json.dumps(sk)
                        else:
                            sk_json = json.dumps(sk)
                        piece = f"{ind2}{sk_json}: {val_json}{s_comma}"
                        buf.append(piece)
                        buf_len += len(piece)
                        if buf_len >= flush_bytes:
                            f.write("".join(buf).encode("utf-8"))
                            buf.clear()
                            buf_len = 0
                    tail = f"{ind1}}}{comma}"
                    buf.append(tail)
                    buf_len += len(tail)
            if buf_len >= flush_bytes:
                f.write("".join(buf).encode("utf-8"))
                buf.clear()
                buf_len = 0

        buf.append("}\n")
        f.write("".join(buf).encode("utf-8"))
