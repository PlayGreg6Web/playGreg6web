"""Pure-Python Wasm binary section inspector, metrics collection, and V8 headroom checks."""

from __future__ import annotations

import dataclasses
import json
import mmap
import os
import struct
from pathlib import Path
from typing import Any, BinaryIO, Sequence

from .constants import (
    DEFAULT_INDIRECT_DISPATCH,
    LARGE_FUNC_BODY_THRESHOLD_BYTES,
    RUNTIME_WASM,
    SHARD_DISPATCH_FN_PREFIX,
    SHARD_DISPATCH_TABLE_PREFIX,
    V8_FUNC_BODY_WARN_FRACTION,
    V8_FUNC_LOCALS_WARN_FRACTION,
    V8_MAX_WASM_FUNCTION_BYTES,
    V8_MAX_WASM_FUNCTION_LOCALS,
    V8_MAX_WASM_MODULE_BYTES,
    V8_MODULE_WARN_FRACTION,
    WASM_DYLINK_MEM_INFO,
    WASM_KNOWN_SECTION_IDS,
    WASM_LIMITS_FLAG_HAS_MAX,
    WASM_LIMITS_FLAG_MEMORY64,
    WASM_MAGIC,
    WASM_REFTYPE_FUNCREF,
    WASM_SECTION_CODE,
    WASM_SECTION_CUSTOM,
    WASM_SECTION_EXPORT,
    WASM_SECTION_IMPORT,
    WASM_SECTION_TABLE,
    WASM_TABLE_EXTENDED_PREFIX,
    WASM_VERSION,
)
from .models import (
    WasmBuildMetrics,
    WasmInspectError,
    WasmModuleMetrics,
)
from .options import parse_verify_max_table_imports
from .toolchain import (
    _object_bytes,
    sanitize_text,
)


_WASM_STREAM_BUF_BYTES = 64 * 1024

class _WasmStreamCursor:
    """Bounds-checked buffered binary cursor over a stream slice (`BinaryIO` or `BytesIO`).

    Buffers up to 64 KiB in memory so small ULEB128/header reads never call `fh.read(1)` and
    short skips advance inside the buffer without invalidating `BufferedReader` via `seek()`.
    """

    __slots__ = ("_fh", "_pos", "_end", "_buf", "_buf_start", "_buf_pos", "_buf_len")

    def __init__(self, fh: BinaryIO, start: int, end: int) -> None:
        self._fh = fh
        self._pos = start
        self._end = end
        self._buf = b""
        self._buf_start = start
        self._buf_pos = 0
        self._buf_len = 0
        self._fh.seek(start)

    @property
    def pos(self) -> int:
        return self._pos

    @property
    def remaining(self) -> int:
        return self._end - self._pos

    def _refill(self) -> int:
        avail = self._end - self._pos
        if avail <= 0:
            self._buf = b""
            self._buf_start = self._pos
            self._buf_pos = 0
            self._buf_len = 0
            return 0
        want = _WASM_STREAM_BUF_BYTES if avail > _WASM_STREAM_BUF_BYTES else avail
        data = self._fh.read(want)
        self._buf = data
        self._buf_start = self._pos
        self._buf_pos = 0
        self._buf_len = len(data)
        return self._buf_len

    def seek_to(self, target: int) -> None:
        """Reposition cursor to absolute offset `target`, reusing buffer if already loaded."""
        if self._buf_start <= target <= self._buf_start + self._buf_len:
            self._buf_pos = target - self._buf_start
            self._pos = target
            return
        self._pos = target
        self._buf = b""
        self._buf_start = target
        self._buf_pos = 0
        self._buf_len = 0
        self._fh.seek(target)

    def skip(self, length: int, *, context: str = "bytes") -> None:
        if length < 0 or self._pos + length > self._end:
            raise WasmInspectError(
                f"truncated {context}: need {length} bytes, only {self.remaining} available"
            )
        target = self._pos + length
        if self._buf_pos + length <= self._buf_len:
            self._buf_pos += length
            self._pos = target
            return
        self._pos = target
        self._buf = b""
        self._buf_start = target
        self._buf_pos = 0
        self._buf_len = 0
        self._fh.seek(target)

    def read_bytes(self, length: int, *, context: str = "bytes") -> bytes:
        if length < 0 or self._pos + length > self._end:
            raise WasmInspectError(
                f"unexpected EOF reading {context}: need {length} bytes, only {self.remaining} available"
            )
        if length == 0:
            return b""
        buf_avail = self._buf_len - self._buf_pos
        if length <= buf_avail:
            start = self._buf_pos
            end = start + length
            self._buf_pos = end
            self._pos += length
            return self._buf[start:end]
        chunks: list[bytes] = []
        if buf_avail > 0:
            chunks.append(self._buf[self._buf_pos : self._buf_len])
        self._buf = b""
        self._buf_pos = 0
        self._buf_len = 0
        need = length - buf_avail
        while need > 0:
            part = self._fh.read(need)
            if not part:
                got = length - need
                raise WasmInspectError(
                    f"short read for {context}: expected {length} bytes, got {got}"
                )
            chunks.append(part)
            need -= len(part)
        self._pos += length
        self._buf_start = self._pos
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)

    def read_u8(self, *, context: str = "u8") -> int:
        if self._pos >= self._end:
            raise WasmInspectError(
                f"unexpected EOF reading {context}: need 1 bytes, only 0 available"
            )
        if self._buf_pos >= self._buf_len:
            if self._refill() == 0:
                raise WasmInspectError(f"short read for {context}: expected 1 bytes, got 0")
        b = self._buf[self._buf_pos]
        self._buf_pos += 1
        self._pos += 1
        return b

    def read_uleb128(self, *, max_bits: int, context: str = "u32") -> int:
        if self._pos < self._end:
            if self._buf_pos >= self._buf_len:
                if self._refill() == 0:
                    raise WasmInspectError(f"short read for ULEB128 {context}: expected 1 bytes, got 0")
            b0 = self._buf[self._buf_pos]
            if b0 < 0x80:
                self._buf_pos += 1
                self._pos += 1
                return b0
        result = 0
        shift = 0
        max_bytes = (max_bits + 6) // 7
        for idx in range(max_bytes):
            byte = self.read_u8(context=f"ULEB128 {context}")
            if idx == max_bytes - 1:
                if byte & 0x80:
                    raise WasmInspectError(f"overlong ULEB128 {context}")
                remaining_bits = max_bits - shift
                overflow_mask = ~((1 << remaining_bits) - 1) & 0x7F
                if byte & overflow_mask:
                    raise WasmInspectError(f"ULEB128 {context} overflows {max_bits} bits")
            result |= (byte & 0x7F) << shift
            if (byte & 0x80) == 0:
                return result
            shift += 7
        raise WasmInspectError(f"overlong ULEB128 {context}")

    def read_sleb128(self, *, max_bits: int, context: str = "s33") -> int:
        result = 0
        shift = 0
        max_bytes = (max_bits + 6) // 7
        for idx in range(max_bytes):
            byte = self.read_u8(context=f"SLEB128 {context}")
            if idx == max_bytes - 1 and (byte & 0x80):
                raise WasmInspectError(f"overlong SLEB128 {context}")
            result |= (byte & 0x7F) << shift
            shift += 7
            if (byte & 0x80) == 0:
                if shift < max_bits and (byte & 0x40):
                    result |= -(1 << shift)
                elif byte & 0x40:
                    result -= 1 << shift
                return result
        raise WasmInspectError(f"overlong SLEB128 {context}")

    def read_u32(self, *, context: str = "u32") -> int:
        return self.read_uleb128(max_bits=32, context=context)

    def read_u64(self, *, context: str = "u64") -> int:
        return self.read_uleb128(max_bits=64, context=context)

    def read_name(self, *, context: str = "name") -> str:
        length = self.read_u32(context=f"{context} length")
        raw = self.read_bytes(length, context=context)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise WasmInspectError(f"invalid UTF-8 in {context}: {exc}") from exc

    def read_valtype_code(self, *, context: str = "valtype") -> int:
        code = self.read_u8(context=context)
        if code in (0x63, 0x64):
            self.read_sleb128(max_bits=33, context=f"{context} heaptype")
        return code

    def read_limits(self, *, context: str = "limits") -> tuple[int, int, int | None]:
        flags = self.read_u8(context=f"{context} flags")
        has_max = bool(flags & WASM_LIMITS_FLAG_HAS_MAX)
        is_64 = bool(flags & WASM_LIMITS_FLAG_MEMORY64)
        if is_64:
            min_val = self.read_u64(context=f"{context} min64")
            max_val = self.read_u64(context=f"{context} max64") if has_max else None
        else:
            min_val = self.read_u32(context=f"{context} min32")
            max_val = self.read_u32(context=f"{context} max32") if has_max else None
        return flags, min_val, max_val

    def skip_const_expr(self, *, context: str = "const expr") -> None:
        """Advance past a Wasm constant expression ending with `0x0B` (end)."""
        while self.remaining > 0:
            op = self.read_u8(context=f"{context} opcode")
            if op == 0x0B:
                return
            if op == 0x41:  # i32.const
                self.read_sleb128(max_bits=32, context="i32.const")
            elif op == 0x42:  # i64.const
                self.read_sleb128(max_bits=64, context="i64.const")
            elif op == 0x43:  # f32.const
                self.skip(4, context="f32.const")
            elif op == 0x44:  # f64.const
                self.skip(8, context="f64.const")
            elif op == 0x23:  # global.get
                self.read_u32(context="global.get")
            elif op == 0xD0:  # ref.null
                self.read_sleb128(max_bits=33, context="ref.null")
            elif op == 0xD2:  # ref.func
                self.read_u32(context="ref.func")
            elif op == 0xFD:  # SIMD v128.const
                sub = self.read_u32(context="simd opcode")
                if sub == 12:
                    self.skip(16, context="v128.const")
            elif op in (0x6A, 0x6B, 0x6C, 0x7C, 0x7D, 0x7E):
                # Extended const expressions (i32/i64 add/sub/mul): no immediates.
                continue
            else:
                raise WasmInspectError(f"unsupported opcode 0x{op:02x} in {context}")
        raise WasmInspectError(f"unterminated {context}")

def _buf_read_uleb128(
    buf: Any,
    pos: int,
    end: int,
    max_bits: int,
    context: str,
) -> tuple[int, int]:
    if pos >= end:
        raise WasmInspectError(
            f"unexpected EOF reading ULEB128 {context}: need 1 bytes, only 0 available"
        )
    b0 = buf[pos]
    if b0 < 0x80:
        return b0, pos + 1
    result = b0 & 0x7F
    pos += 1
    shift = 7
    max_bytes = (max_bits + 6) // 7
    for idx in range(1, max_bytes):
        if pos >= end:
            raise WasmInspectError(
                f"unexpected EOF reading ULEB128 {context}: need 1 bytes, only 0 available"
            )
        byte = buf[pos]
        pos += 1
        if idx == max_bytes - 1:
            if byte & 0x80:
                raise WasmInspectError(f"overlong ULEB128 {context}")
            remaining_bits = max_bits - shift
            overflow_mask = ~((1 << remaining_bits) - 1) & 0x7F
            if byte & overflow_mask:
                raise WasmInspectError(f"ULEB128 {context} overflows {max_bits} bits")
        result |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return result, pos
        shift += 7
    raise WasmInspectError(f"overlong ULEB128 {context}")

def _buf_read_sleb128(
    buf: Any,
    pos: int,
    end: int,
    max_bits: int,
    context: str,
) -> tuple[int, int]:
    result = 0
    shift = 0
    max_bytes = (max_bits + 6) // 7
    for idx in range(max_bytes):
        if pos >= end:
            raise WasmInspectError(
                f"unexpected EOF reading SLEB128 {context}: need 1 bytes, only 0 available"
            )
        byte = buf[pos]
        pos += 1
        if idx == max_bytes - 1 and (byte & 0x80):
            raise WasmInspectError(f"overlong SLEB128 {context}")
        result |= (byte & 0x7F) << shift
        shift += 7
        if (byte & 0x80) == 0:
            if shift < max_bits and (byte & 0x40):
                result |= -(1 << shift)
            elif byte & 0x40:
                result -= 1 << shift
            return result, pos
    raise WasmInspectError(f"overlong SLEB128 {context}")

def _buf_read_name(buf: Any, pos: int, end: int, context: str) -> tuple[str, int]:
    length, pos = _buf_read_uleb128(buf, pos, end, 32, f"{context} length")
    nxt = pos + length
    if nxt > end:
        raise WasmInspectError(
            f"unexpected EOF reading {context}: need {length} bytes, only {end - pos} available"
        )
    raw = buf[pos:nxt]
    try:
        return (bytes(raw) if isinstance(raw, memoryview) else raw).decode("utf-8"), nxt
    except UnicodeDecodeError as exc:
        raise WasmInspectError(f"invalid UTF-8 in {context}: {exc}") from exc

def _buf_read_limits(buf: Any, pos: int, end: int, context: str) -> tuple[int, int, int | None, int]:
    if pos >= end:
        raise WasmInspectError(
            f"unexpected EOF reading {context} flags: need 1 bytes, only 0 available"
        )
    flags = buf[pos]
    pos += 1
    has_max = bool(flags & WASM_LIMITS_FLAG_HAS_MAX)
    is_64 = bool(flags & WASM_LIMITS_FLAG_MEMORY64)
    bits = 64 if is_64 else 32
    min_val, pos = _buf_read_uleb128(buf, pos, end, bits, f"{context} min{bits}")
    if has_max:
        max_val, pos = _buf_read_uleb128(buf, pos, end, bits, f"{context} max{bits}")
    else:
        max_val = None
    return flags, min_val, max_val, pos

def _buf_skip_const_expr(buf: Any, pos: int, end: int, context: str) -> int:
    while pos < end:
        op = buf[pos]
        pos += 1
        if op == 0x0B:
            return pos
        if op == 0x41:
            _, pos = _buf_read_sleb128(buf, pos, end, 32, "i32.const")
        elif op == 0x42:
            _, pos = _buf_read_sleb128(buf, pos, end, 64, "i64.const")
        elif op == 0x43:
            if pos + 4 > end:
                raise WasmInspectError(f"truncated f32.const: need 4 bytes, only {end - pos} available")
            pos += 4
        elif op == 0x44:
            if pos + 8 > end:
                raise WasmInspectError(f"truncated f64.const: need 8 bytes, only {end - pos} available")
            pos += 8
        elif op == 0x23:
            _, pos = _buf_read_uleb128(buf, pos, end, 32, "global.get")
        elif op == 0xD0:
            _, pos = _buf_read_sleb128(buf, pos, end, 33, "ref.null")
        elif op == 0xD2:
            _, pos = _buf_read_uleb128(buf, pos, end, 32, "ref.func")
        elif op == 0xFD:
            sub, pos = _buf_read_uleb128(buf, pos, end, 32, "simd opcode")
            if sub == 12:
                if pos + 16 > end:
                    raise WasmInspectError(
                        f"truncated v128.const: need 16 bytes, only {end - pos} available"
                    )
                pos += 16
        elif op in (0x6A, 0x6B, 0x6C, 0x7C, 0x7D, 0x7E):
            continue
        else:
            raise WasmInspectError(f"unsupported opcode 0x{op:02x} in {context}")
    raise WasmInspectError(f"unterminated {context}")

def _inspect_wasm_buffer(
    buf: Any,
    total_bytes: int,
    *,
    name: str,
    role: str,
) -> WasmModuleMetrics:
    """Zero-copy Wasm section scanner over `bytes`, `memoryview`, or `mmap.mmap`.

    Skips non-inspected sections (`DATA`, custom sections, function bytecode bodies) in O(1)
    by advancing an integer offset without touching those pages on disk under `mmap`.
    """
    if total_bytes < 8:
        raise WasmInspectError(
            f"{name}: Wasm binary too short ({total_bytes} bytes, need at least 8)"
        )
    magic = bytes(buf[0:4])
    if magic != WASM_MAGIC:
        raise WasmInspectError(f"{name}: invalid Wasm magic {magic!r}")
    (version,) = struct.unpack_from("<I", buf, 4)
    if version != WASM_VERSION:
        raise WasmInspectError(f"{name}: unsupported Wasm version {version}")

    func_imports = 0
    got_func_imports = 0
    got_mem_imports = 0
    func_exports = 0
    defined_table_size = 0
    imported_table_size = 0
    dylink_table_size: int | None = None
    dylink_memory_size: int | None = None
    has_dylink = False
    shard_dispatch_exports = 0
    shard_table_exports = 0
    sub_func_exports = 0
    sub_func_imports = 0
    got_func_sub_imports = 0
    got_func_shard_dispatch_imports = 0
    code_func_count = 0
    max_func_body_bytes = 0
    max_func_locals = 0
    large_func_bodies_over_1mib = 0

    pos = 8
    while pos < total_bytes:
        sec_id = buf[pos]
        pos += 1
        if sec_id not in WASM_KNOWN_SECTION_IDS:
            raise WasmInspectError(f"{name}: unknown Wasm section id {sec_id}")
        sec_size, pos = _buf_read_uleb128(buf, pos, total_bytes, 32, f"section {sec_id} size")
        sec_end = pos + sec_size
        if sec_end > total_bytes:
            raise WasmInspectError(
                f"{name}: truncated section {sec_id} (size {sec_size} exceeds EOF)"
            )

        if sec_id == WASM_SECTION_CUSTOM:
            sec_pos = pos
            custom_name, sec_pos = _buf_read_name(buf, sec_pos, sec_end, "custom section name")
            if custom_name == "dylink.0":
                has_dylink = True
                while sec_pos < sec_end:
                    sub_type = buf[sec_pos]
                    sec_pos += 1
                    sub_size, sec_pos = _buf_read_uleb128(
                        buf, sec_pos, sec_end, 32, "dylink.0 subsection size"
                    )
                    sub_end = sec_pos + sub_size
                    if sub_end > sec_end:
                        raise WasmInspectError("truncated dylink.0 subsection")
                    if sub_type == WASM_DYLINK_MEM_INFO:
                        mem_size, sub_pos = _buf_read_uleb128(
                            buf, sec_pos, sub_end, 32, "dylink.0 memory_size"
                        )
                        _, sub_pos = _buf_read_uleb128(
                            buf, sub_pos, sub_end, 32, "dylink.0 memory_alignment"
                        )
                        tbl_size, sub_pos = _buf_read_uleb128(
                            buf, sub_pos, sub_end, 32, "dylink.0 table_size"
                        )
                        _, sub_pos = _buf_read_uleb128(
                            buf, sub_pos, sub_end, 32, "dylink.0 table_alignment"
                        )
                        dylink_memory_size = mem_size
                        dylink_table_size = tbl_size
                        break
                    sec_pos = sub_end
            elif custom_name == "dylink" and not has_dylink:
                has_dylink = True
                dylink_memory_size, sec_pos = _buf_read_uleb128(
                    buf, sec_pos, sec_end, 32, "dylink memory_size"
                )
                _, sec_pos = _buf_read_uleb128(buf, sec_pos, sec_end, 32, "dylink memory_alignment")
                dylink_table_size, sec_pos = _buf_read_uleb128(
                    buf, sec_pos, sec_end, 32, "dylink table_size"
                )
                _, sec_pos = _buf_read_uleb128(buf, sec_pos, sec_end, 32, "dylink table_alignment")
        elif sec_id == WASM_SECTION_IMPORT:
            sec_pos = pos
            count, sec_pos = _buf_read_uleb128(buf, sec_pos, sec_end, 32, "import count")
            for idx in range(count):
                mod_name, sec_pos = _buf_read_name(buf, sec_pos, sec_end, "import module")
                field_name, sec_pos = _buf_read_name(buf, sec_pos, sec_end, "import field")
                if sec_pos >= sec_end:
                    raise WasmInspectError(
                        f"unexpected EOF reading import[{idx}] kind: need 1 bytes, only 0 available"
                    )
                kind = buf[sec_pos]
                sec_pos += 1
                if kind == 0x00:  # func
                    _, sec_pos = _buf_read_uleb128(buf, sec_pos, sec_end, 32, "import func type_idx")
                    func_imports += 1
                    if field_name.startswith("sub_"):
                        sub_func_imports += 1
                elif kind == 0x01:  # table
                    if sec_pos >= sec_end:
                        raise WasmInspectError(f"unexpected EOF reading import[{idx}] table reftype")
                    reftype = buf[sec_pos]
                    sec_pos += 1
                    if reftype in (0x63, 0x64):
                        _, sec_pos = _buf_read_sleb128(buf, sec_pos, sec_end, 33, "table heaptype")
                    _, min_sz, _, sec_pos = _buf_read_limits(buf, sec_pos, sec_end, "import table limits")
                    if reftype == WASM_REFTYPE_FUNCREF:
                        imported_table_size += min_sz
                elif kind == 0x02:  # memory
                    _, _, _, sec_pos = _buf_read_limits(buf, sec_pos, sec_end, "import memory limits")
                elif kind == 0x03:  # global
                    if sec_pos >= sec_end:
                        raise WasmInspectError(f"unexpected EOF reading import[{idx}] global valtype")
                    vcode = buf[sec_pos]
                    sec_pos += 1
                    if vcode in (0x63, 0x64):
                        _, sec_pos = _buf_read_sleb128(buf, sec_pos, sec_end, 33, "global heaptype")
                    if sec_pos >= sec_end:
                        raise WasmInspectError(f"unexpected EOF reading import[{idx}] global mutability")
                    sec_pos += 1
                    if mod_name == "GOT.func":
                        got_func_imports += 1
                        if field_name.startswith("sub_"):
                            got_func_sub_imports += 1
                        elif field_name.startswith(SHARD_DISPATCH_FN_PREFIX):
                            got_func_shard_dispatch_imports += 1
                    elif mod_name == "GOT.mem":
                        got_mem_imports += 1
                elif kind == 0x04:  # tag
                    if sec_pos >= sec_end:
                        raise WasmInspectError(f"unexpected EOF reading import[{idx}] tag attr")
                    sec_pos += 1
                    _, sec_pos = _buf_read_uleb128(buf, sec_pos, sec_end, 32, "import tag type_idx")
                else:
                    raise WasmInspectError(f"{name}: unknown import kind 0x{kind:02x}")
        elif sec_id == WASM_SECTION_TABLE:
            sec_pos = pos
            count, sec_pos = _buf_read_uleb128(buf, sec_pos, sec_end, 32, "table count")
            for idx in range(count):
                if sec_pos >= sec_end:
                    raise WasmInspectError(f"unexpected EOF reading table[{idx}] prefix/reftype")
                first = buf[sec_pos]
                sec_pos += 1
                has_init = False
                if first == WASM_TABLE_EXTENDED_PREFIX:
                    if sec_pos >= sec_end:
                        raise WasmInspectError(f"unexpected EOF reading table[{idx}] reserved")
                    reserved = buf[sec_pos]
                    sec_pos += 1
                    if reserved != 0x00:
                        raise WasmInspectError(
                            f"{name}: invalid extended table reserved byte 0x{reserved:02x}"
                        )
                    if sec_pos >= sec_end:
                        raise WasmInspectError(f"unexpected EOF reading table[{idx}] reftype")
                    reftype = buf[sec_pos]
                    sec_pos += 1
                    if reftype in (0x63, 0x64):
                        _, sec_pos = _buf_read_sleb128(buf, sec_pos, sec_end, 33, "table heaptype")
                    has_init = True
                else:
                    reftype = first
                    if reftype in (0x63, 0x64):
                        _, sec_pos = _buf_read_sleb128(buf, sec_pos, sec_end, 33, "table heaptype")
                _, min_sz, _, sec_pos = _buf_read_limits(buf, sec_pos, sec_end, "table limits")
                if has_init:
                    sec_pos = _buf_skip_const_expr(buf, sec_pos, sec_end, f"table[{idx}] init expr")
                if reftype == WASM_REFTYPE_FUNCREF:
                    defined_table_size += min_sz
        elif sec_id == WASM_SECTION_EXPORT:
            sec_pos = pos
            count, sec_pos = _buf_read_uleb128(buf, sec_pos, sec_end, 32, "export count")
            for idx in range(count):
                exp_name, sec_pos = _buf_read_name(buf, sec_pos, sec_end, "export name")
                if sec_pos >= sec_end:
                    raise WasmInspectError(f"unexpected EOF reading export[{idx}] kind")
                kind = buf[sec_pos]
                sec_pos += 1
                _, sec_pos = _buf_read_uleb128(buf, sec_pos, sec_end, 32, "export index")
                if kind == 0x00:  # func
                    func_exports += 1
                    if exp_name.startswith(SHARD_DISPATCH_FN_PREFIX):
                        shard_dispatch_exports += 1
                    elif exp_name.startswith("sub_"):
                        sub_func_exports += 1
                elif kind == 0x03:  # global
                    if exp_name.startswith(SHARD_DISPATCH_TABLE_PREFIX):
                        shard_table_exports += 1
        elif sec_id == WASM_SECTION_CODE and pos < sec_end:
            sec_pos = pos
            func_count, sec_pos = _buf_read_uleb128(buf, sec_pos, sec_end, 32, "code function count")
            code_func_count += func_count
            large_thresh = LARGE_FUNC_BODY_THRESHOLD_BYTES
            for idx in range(func_count):
                if sec_pos >= sec_end:
                    raise WasmInspectError(
                        f"unexpected EOF reading ULEB128 code[{idx}] body size: need 1 bytes, only 0 available"
                    )
                b = buf[sec_pos]
                if b < 0x80:
                    body_size = b
                    sec_pos += 1
                else:
                    body_size, sec_pos = _buf_read_uleb128(
                        buf, sec_pos, sec_end, 32, f"code[{idx}] body size"
                    )
                body_end = sec_pos + body_size
                if body_end > sec_end:
                    raise WasmInspectError(
                        f"{name}: truncated code[{idx}] body "
                        f"(size {body_size} exceeds code section)"
                    )
                if sec_pos >= body_end:
                    raise WasmInspectError(
                        f"unexpected EOF reading ULEB128 code[{idx}] local decl count: need 1 bytes, only 0 available"
                    )
                b = buf[sec_pos]
                if b < 0x80:
                    local_decl_count = b
                    sec_pos += 1
                else:
                    local_decl_count, sec_pos = _buf_read_uleb128(
                        buf, sec_pos, body_end, 32, f"code[{idx}] local decl count"
                    )
                total_locals = 0
                for loc_idx in range(local_decl_count):
                    if sec_pos >= body_end:
                        raise WasmInspectError(
                            f"unexpected EOF reading ULEB128 code[{idx}] local[{loc_idx}] count: need 1 bytes, only 0 available"
                        )
                    b = buf[sec_pos]
                    if b < 0x80:
                        local_n = b
                        sec_pos += 1
                    else:
                        local_n, sec_pos = _buf_read_uleb128(
                            buf, sec_pos, body_end, 32, f"code[{idx}] local[{loc_idx}] count"
                        )
                    if sec_pos >= body_end:
                        raise WasmInspectError(
                            f"unexpected EOF reading code[{idx}] local[{loc_idx}] valtype: need 1 bytes, only 0 available"
                        )
                    vcode = buf[sec_pos]
                    sec_pos += 1
                    if vcode in (0x63, 0x64):
                        _, sec_pos = _buf_read_sleb128(
                            buf, sec_pos, body_end, 33, f"code[{idx}] local[{loc_idx}] valtype heaptype"
                        )
                    total_locals += local_n
                if body_size > max_func_body_bytes:
                    max_func_body_bytes = body_size
                if total_locals > max_func_locals:
                    max_func_locals = total_locals
                if body_size > large_thresh:
                    large_func_bodies_over_1mib += 1
                sec_pos = body_end

        # O(1) section advance (under mmap, untouched pages are never paged in from disk).
        pos = sec_end

    effective_table_size = (
        dylink_table_size
        if has_dylink and dylink_table_size is not None
        else (defined_table_size if defined_table_size > 0 else imported_table_size)
    )
    return WasmModuleMetrics(
        name=name,
        role=role,
        wasm_bytes=total_bytes,
        func_imports=func_imports,
        got_func_imports=got_func_imports,
        got_mem_imports=got_mem_imports,
        func_exports=func_exports,
        table_size=effective_table_size,
        defined_table_size=defined_table_size,
        dylink_table_size=dylink_table_size,
        dylink_memory_size=dylink_memory_size,
        has_dylink=has_dylink,
        shard_dispatch_exports=shard_dispatch_exports,
        shard_table_exports=shard_table_exports,
        sub_func_exports=sub_func_exports,
        sub_func_imports=sub_func_imports,
        got_func_sub_imports=got_func_sub_imports,
        got_func_shard_dispatch_imports=got_func_shard_dispatch_imports,
        code_func_count=code_func_count,
        max_func_body_bytes=max_func_body_bytes,
        max_func_locals=max_func_locals,
        large_func_bodies_over_1mib=large_func_bodies_over_1mib,
    )

def _parse_dylink0_mem_info(cursor: _WasmStreamCursor) -> tuple[int, int] | None:
    """Parse `dylink.0` custom section subsections and return `(memory_size, table_size)`."""
    while cursor.remaining > 0:
        sub_type = cursor.read_u8(context="dylink.0 subsection type")
        sub_size = cursor.read_u32(context="dylink.0 subsection size")
        sub_start = cursor.pos
        sub_end = sub_start + sub_size
        if sub_end > cursor._end:
            raise WasmInspectError("truncated dylink.0 subsection")
        if sub_type == WASM_DYLINK_MEM_INFO:
            sub_cursor = _WasmStreamCursor(cursor._fh, sub_start, sub_end)
            mem_size = sub_cursor.read_u32(context="dylink.0 memory_size")
            _mem_align = sub_cursor.read_u32(context="dylink.0 memory_alignment")
            table_size = sub_cursor.read_u32(context="dylink.0 table_size")
            _table_align = sub_cursor.read_u32(context="dylink.0 table_alignment")
            return mem_size, table_size
        cursor.skip(sub_size, context="dylink.0 subsection")
    return None

def _inspect_wasm_stream(
    fh: BinaryIO,
    total_bytes: int,
    *,
    name: str,
    role: str,
) -> WasmModuleMetrics:
    if total_bytes < 8:
        raise WasmInspectError(
            f"{name}: Wasm binary too short ({total_bytes} bytes, need at least 8)"
        )
    cursor = _WasmStreamCursor(fh, 0, total_bytes)
    magic = cursor.read_bytes(4, context="Wasm magic")
    if magic != WASM_MAGIC:
        raise WasmInspectError(f"{name}: invalid Wasm magic {magic!r}")
    (version,) = struct.unpack("<I", cursor.read_bytes(4, context="Wasm version"))
    if version != WASM_VERSION:
        raise WasmInspectError(f"{name}: unsupported Wasm version {version}")

    func_imports = 0
    got_func_imports = 0
    got_mem_imports = 0
    func_exports = 0
    defined_table_size = 0
    imported_table_size = 0
    dylink_table_size: int | None = None
    dylink_memory_size: int | None = None
    has_dylink = False
    shard_dispatch_exports = 0
    shard_table_exports = 0
    sub_func_exports = 0
    sub_func_imports = 0
    got_func_sub_imports = 0
    got_func_shard_dispatch_imports = 0
    code_func_count = 0
    max_func_body_bytes = 0
    max_func_locals = 0
    large_func_bodies_over_1mib = 0

    while cursor.remaining > 0:
        sec_id = cursor.read_u8(context="section id")
        if sec_id not in WASM_KNOWN_SECTION_IDS:
            raise WasmInspectError(f"{name}: unknown Wasm section id {sec_id}")
        sec_size = cursor.read_u32(context=f"section {sec_id} size")
        sec_start = cursor.pos
        sec_end = sec_start + sec_size
        if sec_end > total_bytes:
            raise WasmInspectError(
                f"{name}: truncated section {sec_id} (size {sec_size} exceeds EOF)"
            )

        if sec_id == WASM_SECTION_CUSTOM:
            sec_cur = _WasmStreamCursor(fh, sec_start, sec_end)
            custom_name = sec_cur.read_name(context="custom section name")
            if custom_name == "dylink.0":
                has_dylink = True
                mem_info = _parse_dylink0_mem_info(sec_cur)
                if mem_info is not None:
                    dylink_memory_size, dylink_table_size = mem_info
            elif custom_name == "dylink" and not has_dylink:
                has_dylink = True
                dylink_memory_size = sec_cur.read_u32(context="dylink memory_size")
                _mem_align = sec_cur.read_u32(context="dylink memory_alignment")
                dylink_table_size = sec_cur.read_u32(context="dylink table_size")
                _table_align = sec_cur.read_u32(context="dylink table_alignment")
        elif sec_id == WASM_SECTION_IMPORT:
            sec_cur = _WasmStreamCursor(fh, sec_start, sec_end)
            count = sec_cur.read_u32(context="import count")
            for idx in range(count):
                mod_name = sec_cur.read_name(context="import module")
                field_name = sec_cur.read_name(context="import field")
                kind = sec_cur.read_u8(context="import kind")
                if kind == 0x00:  # func
                    sec_cur.read_u32(context="import func type_idx")
                    func_imports += 1
                    if field_name.startswith("sub_"):
                        sub_func_imports += 1
                elif kind == 0x01:  # table
                    reftype = sec_cur.read_valtype_code(context="import table reftype")
                    _, min_sz, _ = sec_cur.read_limits(context="import table limits")
                    if reftype == WASM_REFTYPE_FUNCREF:
                        imported_table_size += min_sz
                elif kind == 0x02:  # memory
                    sec_cur.read_limits(context="import memory limits")
                elif kind == 0x03:  # global
                    sec_cur.read_valtype_code(context="import global valtype")
                    _mut = sec_cur.read_u8(context="import global mutability")
                    if mod_name == "GOT.func":
                        got_func_imports += 1
                        if field_name.startswith("sub_"):
                            got_func_sub_imports += 1
                        elif field_name.startswith(SHARD_DISPATCH_FN_PREFIX):
                            got_func_shard_dispatch_imports += 1
                    elif mod_name == "GOT.mem":
                        got_mem_imports += 1
                elif kind == 0x04:  # tag
                    _attr = sec_cur.read_u8(context="import tag attr")
                    sec_cur.read_u32(context="import tag type_idx")
                else:
                    raise WasmInspectError(f"{name}: unknown import kind 0x{kind:02x}")
        elif sec_id == WASM_SECTION_TABLE:
            sec_cur = _WasmStreamCursor(fh, sec_start, sec_end)
            count = sec_cur.read_u32(context="table count")
            for idx in range(count):
                first = sec_cur.read_u8(context="table prefix/reftype")
                has_init = False
                if first == WASM_TABLE_EXTENDED_PREFIX:
                    reserved = sec_cur.read_u8(context="table reserved")
                    if reserved != 0x00:
                        raise WasmInspectError(
                            f"{name}: invalid extended table reserved byte 0x{reserved:02x}"
                        )
                    reftype = sec_cur.read_valtype_code(context="table reftype")
                    has_init = True
                else:
                    reftype = first
                    if reftype in (0x63, 0x64):
                        sec_cur.read_sleb128(max_bits=33, context="table heaptype")
                _, min_sz, _ = sec_cur.read_limits(context="table limits")
                if has_init:
                    sec_cur.skip_const_expr(context=f"table[{idx}] init expr")
                if reftype == WASM_REFTYPE_FUNCREF:
                    defined_table_size += min_sz
        elif sec_id == WASM_SECTION_EXPORT:
            sec_cur = _WasmStreamCursor(fh, sec_start, sec_end)
            count = sec_cur.read_u32(context="export count")
            for idx in range(count):
                exp_name = sec_cur.read_name(context="export name")
                kind = sec_cur.read_u8(context="export kind")
                _exp_idx = sec_cur.read_u32(context="export index")
                if kind == 0x00:  # func
                    func_exports += 1
                    if exp_name.startswith(SHARD_DISPATCH_FN_PREFIX):
                        shard_dispatch_exports += 1
                    elif exp_name.startswith("sub_"):
                        sub_func_exports += 1
                elif kind == 0x03:  # global
                    if exp_name.startswith(SHARD_DISPATCH_TABLE_PREFIX):
                        shard_table_exports += 1
        elif sec_id == WASM_SECTION_CODE:
            sec_cur = _WasmStreamCursor(fh, sec_start, sec_end)
            if sec_cur.remaining > 0:
                func_count = sec_cur.read_u32(context="code function count")
                code_func_count += func_count
                for idx in range(func_count):
                    body_size = sec_cur.read_u32(context="code body size")
                    body_start = sec_cur.pos
                    body_end = body_start + body_size
                    if body_end > sec_end:
                        raise WasmInspectError(
                            f"{name}: truncated code[{idx}] body "
                            f"(size {body_size} exceeds code section)"
                        )
                    saved_end = sec_cur._end
                    sec_cur._end = body_end
                    try:
                        local_decl_count = sec_cur.read_u32(context="code local decl count")
                        total_locals = 0
                        for _loc_idx in range(local_decl_count):
                            local_n = sec_cur.read_u32(context="code local count")
                            sec_cur.read_valtype_code(context="code local valtype")
                            total_locals += local_n
                    finally:
                        sec_cur._end = saved_end
                    if body_size > max_func_body_bytes:
                        max_func_body_bytes = body_size
                    if total_locals > max_func_locals:
                        max_func_locals = total_locals
                    if body_size > LARGE_FUNC_BODY_THRESHOLD_BYTES:
                        large_func_bodies_over_1mib += 1
                    remaining_body = body_end - sec_cur._pos
                    if remaining_body > 0:
                        sec_cur.skip(remaining_body, context="code bytecode")

        # Advance cleanly to the end of the section (O(1) seek over data/debug sections).
        cursor.seek_to(sec_end)

    effective_table_size = (
        dylink_table_size
        if has_dylink and dylink_table_size is not None
        else (defined_table_size if defined_table_size > 0 else imported_table_size)
    )
    return WasmModuleMetrics(
        name=name,
        role=role,
        wasm_bytes=total_bytes,
        func_imports=func_imports,
        got_func_imports=got_func_imports,
        got_mem_imports=got_mem_imports,
        func_exports=func_exports,
        table_size=effective_table_size,
        defined_table_size=defined_table_size,
        dylink_table_size=dylink_table_size,
        dylink_memory_size=dylink_memory_size,
        has_dylink=has_dylink,
        shard_dispatch_exports=shard_dispatch_exports,
        shard_table_exports=shard_table_exports,
        sub_func_exports=sub_func_exports,
        sub_func_imports=sub_func_imports,
        got_func_sub_imports=got_func_sub_imports,
        got_func_shard_dispatch_imports=got_func_shard_dispatch_imports,
        code_func_count=code_func_count,
        max_func_body_bytes=max_func_body_bytes,
        max_func_locals=max_func_locals,
        large_func_bodies_over_1mib=large_func_bodies_over_1mib,
    )

def inspect_wasm_bytes(
    data: bytes | bytearray | memoryview,
    *,
    name: str = RUNTIME_WASM,
    role: str = "main",
) -> WasmModuleMetrics:
    """Parse `import`, `export`, `table`, `code` headers, and `dylink.0` sections from Wasm bytes."""
    mv = memoryview(data)
    return _inspect_wasm_buffer(mv, len(mv), name=name, role=role)

def inspect_wasm_file(
    wasm_path: Path,
    *,
    name: str | None = None,
    role: str = "main",
    _total_bytes: int | None = None,
) -> WasmModuleMetrics:
    """Stream-inspect a built `.wasm` file without loading function bytecode or `data` into RAM."""
    label = name or wasm_path.name
    try:
        total_bytes = _total_bytes if _total_bytes is not None else wasm_path.stat().st_size
        if total_bytes < 8:
            raise WasmInspectError(
                f"{label}: Wasm binary too short ({total_bytes} bytes, need at least 8)"
            )
        with wasm_path.open("rb") as fh:
            try:
                with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                    return _inspect_wasm_buffer(mm, total_bytes, name=label, role=role)
            except (OSError, ValueError):
                fh.seek(0)
                return _inspect_wasm_stream(fh, total_bytes, name=label, role=role)
    except OSError as exc:
        raise WasmInspectError(f"{label}: unable to read Wasm binary: {exc}") from exc

def collect_wasm_metrics(
    *,
    main_wasm: Path,
    side_wasms: Sequence[tuple[str, Path]] = (),
    indirect_dispatch: str = DEFAULT_INDIRECT_DISPATCH,
    warnings: list[str] | None = None,
    stamp_cache_path: Path | None = None,
) -> WasmBuildMetrics:
    """Inspect `runtime.wasm` and every `guest_part_*.wasm` side module after linking.

    With `stamp_cache_path`, a module whose (path, size, mtime_ns) is unchanged since the last
    inspection reuses the stored metrics instead of re-parsing hundreds of MiB.
    """
    stamps: dict[str, Any] = {}
    if stamp_cache_path is not None:
        try:
            loaded = json.loads(stamp_cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                stamps = loaded
        except (OSError, ValueError):
            stamps = {}
    stamps_dirty = False
    modules: list[WasmModuleMetrics] = []
    targets: list[tuple[str, str, Path]] = [(RUNTIME_WASM, "main", main_wasm)]
    for side_name, side_path in side_wasms:
        targets.append((side_name, "side", side_path))

    for mod_name, role, path in targets:
        stamp_id = f"{path}|{mod_name}|{role}"
        file_size: int | None = None
        try:
            st = path.stat()
            file_size = st.st_size
            stamp = [st.st_size, st.st_mtime_ns]
        except OSError:
            stamp = None
        cached_entry = stamps.get(stamp_id)
        if stamp is not None and isinstance(cached_entry, dict) and cached_entry.get("stamp") == stamp:
            try:
                modules.append(WasmModuleMetrics(**cached_entry["metrics"]))
                continue
            except (TypeError, KeyError):
                pass
        try:
            inspected = inspect_wasm_file(path, name=mod_name, role=role, _total_bytes=file_size)
            modules.append(inspected)
            if stamp is not None and stamp_cache_path is not None:
                stamps[stamp_id] = {"stamp": stamp, "metrics": dataclasses.asdict(inspected)}
                stamps_dirty = True
        except WasmInspectError as exc:
            if warnings is not None:
                warnings.append(f"wasm telemetry skipped for {mod_name}: {sanitize_text(str(exc))}")
            modules.append(
                WasmModuleMetrics(
                    name=mod_name,
                    role=role,
                    wasm_bytes=file_size if file_size is not None else _object_bytes(path),
                )
            )
    if stamps_dirty and stamp_cache_path is not None:
        try:
            stamp_cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = stamp_cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(stamps), encoding="utf-8")
            os.replace(tmp, stamp_cache_path)
        except OSError:
            pass
    return WasmBuildMetrics(indirect_dispatch=indirect_dispatch, modules=tuple(modules))

def verify_table_import_limits(
    metrics: WasmBuildMetrics,
    max_table_imports: int,
) -> list[str]:
    """Verify total `GOT.func` imports and table footprint against `--verify-max-table-imports`."""
    limit = parse_verify_max_table_imports(max_table_imports)
    assert limit is not None
    errors: list[str] = []
    if metrics.total_got_func_imports > limit:
        errors.append(
            f"total GOT.func imports ({metrics.total_got_func_imports}) exceeds "
            f"--verify-max-table-imports limit ({limit})"
        )
    if metrics.side_module_count > 0:
        if metrics.side_table_size > limit:
            errors.append(
                f"total side-module dylink.0 tableSize ({metrics.side_table_size}) exceeds "
                f"--verify-max-table-imports limit ({limit})"
            )
    elif metrics.total_table_size > limit:
        errors.append(
            f"total wasmTable size ({metrics.total_table_size}) exceeds "
            f"--verify-max-table-imports limit ({limit})"
        )
    return errors

def check_v8_headroom_warnings(
    metrics: WasmBuildMetrics,
    *,
    include_module_exceeded: bool = True,
) -> list[str]:
    """Return sanitized warnings when any module approaches or exceeds V8 Wasm64 limits.

    Checks per-module:
      - Module size against `V8_MAX_WASM_MODULE_BYTES` (1024 MiB; warns >= `V8_MODULE_WARN_FRACTION`).
        Pass `include_module_exceeded=False` when `check_v8_wasm_size()` already reported >1 GiB.
      - Largest function body size against `V8_MAX_WASM_FUNCTION_BYTES` (`7,654,321` B; warns >= 75%).
      - Max function locals against `V8_MAX_WASM_FUNCTION_LOCALS` (`50,000`; warns >= 80%).
    """
    module_warn_bytes = int(V8_MAX_WASM_MODULE_BYTES * V8_MODULE_WARN_FRACTION)
    func_body_warn_bytes = int(V8_MAX_WASM_FUNCTION_BYTES * V8_FUNC_BODY_WARN_FRACTION)
    func_locals_warn_count = int(V8_MAX_WASM_FUNCTION_LOCALS * V8_FUNC_LOCALS_WARN_FRACTION)
    warnings: list[str] = []

    for mod in metrics.modules:
        if mod.exceeds_v8_module_limit:
            if include_module_exceeded:
                over_mib = (mod.wasm_bytes - V8_MAX_WASM_MODULE_BYTES) / (1024 * 1024)
                warnings.append(
                    sanitize_text(
                        f"{mod.name} size is {mod.wasm_bytes} bytes ({mod.size_mib:.2f} MiB, "
                        f"{mod.v8_module_used_pct:.1f}% of V8 1024 MiB limit), exceeding "
                        f"Chrome/V8's {V8_MAX_WASM_MODULE_BYTES} byte module cap by {over_mib:.2f} MiB"
                    )
                )
        elif mod.wasm_bytes >= module_warn_bytes:
            warnings.append(
                sanitize_text(
                    f"{mod.name} size is {mod.wasm_bytes} bytes ({mod.size_mib:.2f} MiB, "
                    f"{mod.v8_module_used_pct:.1f}% of V8 1024 MiB limit), approaching "
                    f"Chrome/V8's 1024 MiB module cap ({mod.v8_module_headroom_mib:.2f} MiB headroom remaining)"
                )
            )

        if mod.exceeds_v8_func_size_limit:
            over_bytes = mod.max_func_body_bytes - V8_MAX_WASM_FUNCTION_BYTES
            warnings.append(
                sanitize_text(
                    f"{mod.name} largest function body is {mod.max_func_body_bytes:,} bytes "
                    f"({mod.max_func_body_bytes / 1_000_000:.2f} MB), exceeding V8's "
                    f"kV8MaxWasmFunctionSize ({V8_MAX_WASM_FUNCTION_BYTES:,} bytes) by "
                    f"{over_bytes:,} bytes"
                )
            )
        elif mod.max_func_body_bytes >= func_body_warn_bytes:
            pct = (mod.max_func_body_bytes / V8_MAX_WASM_FUNCTION_BYTES) * 100.0
            warnings.append(
                sanitize_text(
                    f"{mod.name} largest function body is {mod.max_func_body_bytes:,} bytes "
                    f"({mod.max_func_body_bytes / 1_000_000:.2f} MB, {pct:.1f}% of V8's "
                    f"{V8_MAX_WASM_FUNCTION_BYTES:,} byte kV8MaxWasmFunctionSize; "
                    f"{mod.v8_func_body_headroom_bytes:,} bytes headroom remaining)"
                )
            )

        if mod.exceeds_v8_locals_limit:
            over_locals = mod.max_func_locals - V8_MAX_WASM_FUNCTION_LOCALS
            warnings.append(
                sanitize_text(
                    f"{mod.name} max function locals is {mod.max_func_locals:,}, exceeding V8's "
                    f"kV8MaxWasmFunctionLocals ({V8_MAX_WASM_FUNCTION_LOCALS:,}) by "
                    f"{over_locals:,}"
                )
            )
        elif mod.max_func_locals >= func_locals_warn_count:
            pct = (mod.max_func_locals / V8_MAX_WASM_FUNCTION_LOCALS) * 100.0
            warnings.append(
                sanitize_text(
                    f"{mod.name} max function locals is {mod.max_func_locals:,} "
                    f"({pct:.1f}% of V8's {V8_MAX_WASM_FUNCTION_LOCALS:,} "
                    f"kV8MaxWasmFunctionLocals; {mod.v8_func_locals_headroom:,} headroom remaining)"
                )
            )

    return warnings
