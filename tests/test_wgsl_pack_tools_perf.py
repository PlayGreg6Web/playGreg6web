#!/usr/bin/env python3
"""Regression, parity, and bounded-memory/streaming tests for optimized WGPK and Wasm64 build tools."""

from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import sys
import tempfile
import tracemalloc
import unittest
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import build_guest_wasm as bgw  # noqa: E402
import diff_missing_shaders as dms  # noqa: E402
import inspect_wgsl_pack as iwp  # noqa: E402
import merge_wgsl_packs as mp  # noqa: E402
import subset_wgsl_pack as swp  # noqa: E402
import wgpk_io  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers & tracking streams
# ---------------------------------------------------------------------------


class _TrackingBytesIO(io.BytesIO):
    """BytesIO that counts seek() calls and bytes read."""

    def __init__(self, initial: bytes) -> None:
        super().__init__(initial)
        self.seek_calls = 0
        self.bytes_read = 0

    def seek(self, pos: int, whence: int = os.SEEK_SET) -> int:
        self.seek_calls += 1
        return super().seek(pos, whence)

    def read(self, size: int | None = -1) -> bytes:
        data = super().read(size)
        self.bytes_read += len(data)
        return data

    def readinto(self, b: Any) -> int:
        n = super().readinto(b)
        self.bytes_read += n
        return n


class _NoReadintoStream:
    """Minimal seekable stream without `readinto` to exercise the fallback path."""

    def __init__(self, data: bytes, max_chunk: int = 7) -> None:
        self._data = data
        self._pos = 0
        self._max_chunk = max_chunk

    def seek(self, pos: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            self._pos = pos
        elif whence == os.SEEK_CUR:
            self._pos += pos
        elif whence == os.SEEK_END:
            self._pos = len(self._data) + pos
        return self._pos

    def tell(self) -> int:
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            out = self._data[self._pos :]
        else:
            take = min(size, self._max_chunk)
            out = self._data[self._pos : self._pos + take]
        self._pos += len(out)
        return out


def _ref_strip_wgsl_comments(source: str) -> str:
    """Reference char-by-char WGSL comment stripper for differential parity testing."""
    out: list[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "*" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            block_depth = 1
            out.append("  ")
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _ref_retarget_wasm64_ir(text: str) -> str:
    """Reference line-by-line IR retargeter for differential parity testing."""
    text = bgw._IR_TARGET_FEATURES_RE.sub(bgw._merge_ir_target_features, text)
    out: list[str] = []
    for line in text.splitlines(keepends=True):
        if line.endswith("\r\n"):
            body, eol = line[:-2], "\r\n"
        elif line.endswith("\n"):
            body, eol = line[:-1], "\n"
        else:
            body, eol = line, ""
        if bgw._TARGET_DATALAYOUT_RE.match(body):
            continue
        match = bgw._TARGET_TRIPLE_WASM64_RE.match(body)
        if match is not None:
            out.append(f'{match.group(1)}"{bgw.WASM64_EMSCRIPTEN_TRIPLE}"{match.group(2)}{eol}')
        else:
            out.append(line)
    return "".join(out)


def _uleb128(val: int) -> bytes:
    out = bytearray()
    while True:
        byte = val & 0x7F
        val >>= 7
        if val:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _wasm_name(text: str) -> bytes:
    raw = text.encode("utf-8")
    return _uleb128(len(raw)) + raw


def _wasm_section(sec_id: int, payload: bytes) -> bytes:
    return bytes([sec_id]) + _uleb128(len(payload)) + payload


def _build_synthetic_wasm(
    *,
    num_funcs: int = 300,
    large_func_body_bytes: int = 0,
    data_section_bytes: int = 0,
    include_dylink0: bool = True,
) -> bytes:
    """Build a valid synthetic Wasm64 module with dylink.0, imports, table, exports, code, and data."""
    parts = [b"\x00asm", struct.pack("<I", 1)]

    if include_dylink0:
        mem_info = (
            _uleb128(65536)
            + _uleb128(4)
            + _uleb128(128)
            + _uleb128(0)
        )
        dylink_body = _wasm_name("dylink.0") + bytes([1]) + _uleb128(len(mem_info)) + mem_info
        parts.append(_wasm_section(0, dylink_body))

    # Import section: 2 func imports (1 sub_*), 2 GOT.func globals, 1 GOT.mem global, 1 table
    imp_entries = [
        _wasm_name("env") + _wasm_name("host_fn") + b"\x00" + _uleb128(0),
        _wasm_name("env") + _wasm_name("sub_140001000") + b"\x00" + _uleb128(0),
        _wasm_name("GOT.func") + _wasm_name("sub_140002000") + b"\x03\x7f\x01",
        _wasm_name("GOT.func") + _wasm_name("__playgta6_dispatch_shard_0") + b"\x03\x7f\x01",
        _wasm_name("GOT.mem") + _wasm_name("g_state") + b"\x03\x7e\x01",
        _wasm_name("env") + _wasm_name("__indirect_function_table") + b"\x01\x70\x00" + _uleb128(64),
    ]
    parts.append(_wasm_section(2, _uleb128(len(imp_entries)) + b"".join(imp_entries)))

    # Table section: 1 standard funcref table (min=32) + 1 extended table (0x40 0x00, ref.null func, end)
    tbl_entries = [
        b"\x70\x00" + _uleb128(32),
        b"\x40\x00\x70\x00" + _uleb128(16) + b"\xd0\x70\x0b",
    ]
    parts.append(_wasm_section(4, _uleb128(len(tbl_entries)) + b"".join(tbl_entries)))

    # Export section
    exp_entries = [
        _wasm_name("sub_140003000") + b"\x00" + _uleb128(0),
        _wasm_name("__playgta6_dispatch_shard_1") + b"\x00" + _uleb128(1),
        _wasm_name("__playgta6_shard_dispatch_main") + b"\x03" + _uleb128(0),
        _wasm_name("main") + b"\x00" + _uleb128(2),
    ]
    parts.append(_wasm_section(7, _uleb128(len(exp_entries)) + b"".join(exp_entries)))

    # Code section
    code_bodies: list[bytes] = []
    for i in range(num_funcs):
        # Mix small (single-byte ULEB128) and larger (multi-byte ULEB128) local counts + bodies.
        local_count = (i % 5) + 1
        if i == num_funcs - 1:
            locals_blob = _uleb128(2) + _uleb128(200) + b"\x7f" + _uleb128(50) + b"\x7e"
        else:
            locals_blob = _uleb128(1) + _uleb128(local_count) + b"\x7f"
        nop_len = large_func_body_bytes if (i == 0 and large_func_body_bytes > 0) else (i % 19)
        body = locals_blob + (b"\x01" * nop_len) + b"\x0b"
        code_bodies.append(_uleb128(len(body)) + body)
    parts.append(_wasm_section(10, _uleb128(len(code_bodies)) + b"".join(code_bodies)))

    # Optional large DATA section (section id 11) to test O(1) skipping.
    if data_section_bytes > 0:
        data_payload = _uleb128(1) + b"\x01" + _uleb128(data_section_bytes) + (b"\xaa" * data_section_bytes)
        parts.append(_wasm_section(11, data_payload))

    return b"".join(parts)


# ---------------------------------------------------------------------------
# 1. wgpk_io unit tests
# ---------------------------------------------------------------------------


class TestWgpkIoPrimitives(unittest.TestCase):
    def test_coalesce_copy_runs_merges_adjacent_same_source_only(self) -> None:
        items = [
            (0, 100, 50, "a"),
            (0, 150, 25, "b"),  # contiguous with a -> merge
            (0, 175, 0, "zero"),  # zero-length skipped
            (0, 175, 10, "c"),  # still contiguous -> merge
            (0, 200, 30, "gap"),  # gap -> new run
            (1, 230, 40, "other_src"),  # different source -> new run
            (1, 270, 20, "other_cont"),  # contiguous on src 1 -> merge
        ]
        runs = wgpk_io.coalesce_copy_runs(items)
        self.assertEqual(
            runs,
            [
                (0, 100, 85, "a"),
                (0, 200, 30, "gap"),
                (1, 230, 60, "other_src"),
            ],
        )

    def test_copy_range_and_stream_sha256_multichunk_utf8_and_fallback(self) -> None:
        # Multi-byte UTF-8 ("é", "🚀") intentionally split across a tiny 5-byte buffer boundary.
        payload = ("fn main() { /* café 🚀 " + ("x" * 37) + " */ }\n").encode("utf-8")
        prefix = b"PREFIX_HEADER_0123456789"
        blob = prefix + payload + b"TAIL"

        # 1. Reusable small buffer copy with no-readinto stream
        src_no_ri = _NoReadintoStream(blob, max_chunk=3)
        dst = io.BytesIO()
        buf = bytearray(5)
        new_pos = wgpk_io.copy_range(src_no_ri, dst, len(prefix), len(payload), buf, src_pos=0)
        self.assertEqual(new_pos, len(prefix) + len(payload))
        self.assertEqual(dst.getvalue(), payload)

        # 2. Multi-chunk SHA-256 + UTF-8 check across 5-byte chunks
        expected_sha = hashlib.sha256(payload).hexdigest()
        got_sha, end_pos = wgpk_io.stream_slice_sha256_and_utf8(
            _NoReadintoStream(blob, max_chunk=3),
            len(prefix),
            len(payload),
            bytearray(5),
            check_utf8=True,
            cur_pos=0,
        )
        self.assertEqual(got_sha, expected_sha)
        self.assertEqual(end_pos, len(prefix) + len(payload))

        # 3. Single-chunk zero-copy path with seek tracking (no seek when cur_pos matches!)
        tracker = _TrackingBytesIO(blob)
        tracker.seek(len(prefix))
        seeks_before = tracker.seek_calls
        got_sha2, end_pos2 = wgpk_io.stream_slice_sha256_and_utf8(
            tracker,
            len(prefix),
            len(payload),
            bytearray(4096),
            check_utf8=True,
            cur_pos=len(prefix),
        )
        self.assertEqual(got_sha2, expected_sha)
        self.assertEqual(end_pos2, len(prefix) + len(payload))
        self.assertEqual(tracker.seek_calls, seeks_before)

        # 4. Invalid UTF-8 rejected in both single-chunk and multi-chunk modes
        bad_blob = b"\xff\xfeinvalid"
        for buf_sz in (4, 64):
            with self.assertRaises(UnicodeDecodeError):
                wgpk_io.stream_slice_sha256_and_utf8(
                    io.BytesIO(bad_blob), 0, len(bad_blob), bytearray(buf_sz), check_utf8=True
                )

        # 5. Short read raises EOFError
        with self.assertRaises(EOFError):
            wgpk_io.copy_range(io.BytesIO(b"abc"), io.BytesIO(), 0, 10, bytearray(8))

    def test_write_sidecar_json_byte_identical_and_bounded_memory(self) -> None:
        docs: list[dict[str, Any]] = [
            {"schema": "playgta6-stage-reflection", "version": 1, "stages": {}},
            {
                "schema": "playgta6-stage-reflection",
                "version": 3,
                "meta": {"note": "line1\nline2", "quotes": 'a"b\\c', "unicode": "café"},
                "stages": {
                    f"0x{i:016x}": {
                        "stage": ("vertex", "fragment", "compute")[i % 3],
                        "bindings": [
                            {"group": 0, "binding": j, "source": {"kind": "cbv", "slot": j}}
                            for j in range(3)
                        ],
                        "empty_dict": {},
                        "empty_list": [],
                    }
                    for i in range(600)
                },
                "extra_after_stages": [1, 2, {"nested": True}],
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            for idx, doc in enumerate(docs):
                out_path = Path(td) / f"sidecar_{idx}.reflect.json"
                expected = (json.dumps(doc, indent=1) + "\n").encode("utf-8")

                tracemalloc.start()
                wgpk_io.write_sidecar_json(out_path, doc, indent=1, flush_bytes=16_384)
                _cur, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                actual = out_path.read_bytes()
                self.assertEqual(actual, expected)
                # Peak extra Python allocation stays well bounded compared to full-file size.
                self.assertLess(peak, 4 * 1024 * 1024)

    def test_iter_toc_chunks_v1_and_v2_across_chunk_boundaries(self) -> None:
        entries = [
            (0x1000 + i, (i % 3) + 1, f"@compute @workgroup_size(1) fn c{i}() {{}}\n")
            for i in range(25)
        ]
        for ver in (1, 2):
            raw = iwp.build_wgpk(entries, version=ver)
            fh = io.BytesIO(raw)
            fh.seek(16)
            parsed = list(wgpk_io.iter_toc_chunks(fh, ver, len(entries), chunk_entries=7))
            self.assertEqual(len(parsed), 25)
            for i, (idx, h, st, off, ln) in enumerate(parsed):
                self.assertEqual(idx, i)
                self.assertEqual(h, 0x1000 + i)
                self.assertEqual(st, (i % 3) + 1)
                self.assertEqual(raw[off : off + ln], entries[i][2].encode("utf-8"))


# ---------------------------------------------------------------------------
# 2. WGPK pack tools streaming merge, subset, inspect, diff parity tests
# ---------------------------------------------------------------------------


class TestWgslPackToolsStreamingParity(unittest.TestCase):
    def test_merge_v1_v2_prefer_first_verify_minify_and_diff_verify_merge(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Build base pack (v2) with 40 shaders in ascending hash order + sidecar.
            base_entries = []
            base_stages: dict[str, Any] = {}
            for i in range(40):
                h = 0x0001000000000000 + i * 2
                stage = (i % 3) + 1
                stage_name = mp.STAGE_CODE_TO_NAME[stage]
                wgsl = f"// base shader {i}\n/* nested /* comment */ */\n@{stage_name} fn main_{i}() {{ let x = {i}u; }}\n"
                base_entries.append((h, stage, wgsl))
                base_stages[f"0x{h:016x}"] = {
                    "stage": stage_name,
                    "bindings": [
                        {"group": 0, "binding": 0, "source": {"kind": "cbv", "slot": 0}},
                        {"group": 0, "binding": 1, "source": {"kind": "srv", "slot": 1}},
                    ],
                }
            base_pack = root / "base.wgsl.pack"
            base_pack.write_bytes(iwp.build_wgpk(base_entries, version=2))
            wgpk_io.write_sidecar_json(
                root / "base.wgsl.pack.reflect.json",
                {"schema": mp.REFLECT_SCHEMA, "version": 3, "stages": base_stages},
            )

            # Build delta pack (v1) overriding 3 hashes + adding 5 new odd hashes.
            delta_entries = []
            delta_stages: dict[str, Any] = {}
            for i in (0, 10, 20):
                h = 0x0001000000000000 + i * 2
                stage = (i % 3) + 1
                stage_name = mp.STAGE_CODE_TO_NAME[stage]
                wgsl = f"@{stage_name} fn fresh_{i}() {{ let y = {i + 100}u; }}\n"
                delta_entries.append((h, stage, wgsl))
                delta_stages[f"0x{h:016x}"] = {
                    "stage": stage_name,
                    # Fewer resolved bindings than base -> --prefer-first must still pick delta!
                    "bindings": [{"group": 0, "binding": 0, "source": {"kind": "cbv", "slot": 0}}],
                }
            for i in range(5):
                h = 0x0001000000000001 + i * 2
                wgsl = f"@fragment fn added_{i}() {{}}\n"
                delta_entries.append((h, 2, wgsl))
                delta_stages[f"0x{h:016x}"] = {"stage": "fragment", "bindings": []}
            delta_pack = root / "delta.wgsl.pack"
            delta_pack.write_bytes(iwp.build_wgpk(delta_entries, version=1))
            wgpk_io.write_sidecar_json(
                root / "delta.wgsl.pack.reflect.json",
                {"schema": mp.REFLECT_SCHEMA, "version": 2, "stages": delta_stages},
            )

            # Merge with --prefer-first --force-v2 --verify
            out_v2 = root / "merged.wgsl.pack"
            summary = mp.merge(
                [delta_pack, base_pack],
                out_v2,
                force_v2=True,
                verify=True,
                prefer_first=True,
            )
            self.assertEqual(summary["merged_entries"], 45)
            self.assertEqual(summary["pack_version"], 2)
            self.assertTrue(summary["verified"])

            # Verify --prefer-first actually picked delta's payloads for hashes 0, 10, 20.
            merged_bundle = iwp.parse_wgpk(out_v2.read_bytes())
            for i in (0, 10, 20):
                h = 0x0001000000000000 + i * 2
                entry = merged_bundle.entry_by_hash(h)
                self.assertIsNotNone(entry)
                assert entry is not None
                self.assertIn(f"fresh_{i}", entry.wgsl)

            # Standalone verify_merged_pack (without preloaded inputs) also passes!
            direct_verify = mp.verify_merged_pack(out_v2, [delta_pack, base_pack], prefer_first=True)
            self.assertTrue(direct_verify["verified"])

            # Minified merge + verify passes
            out_min = root / "merged_min.wgsl.pack"
            min_summary = mp.merge(
                [delta_pack, base_pack],
                out_min,
                minify_wgsl_mode="compact",
                verify=True,
                prefer_first=True,
            )
            self.assertTrue(min_summary["verified"])
            self.assertLess(min_summary["minified_payload_bytes"], min_summary["raw_payload_bytes"])

            # Subset merged v2 pack -> v1 pack with priority hashes + sidecar byte parity
            out_sub = root / "subset.wgsl.pack"
            pri_file = root / "pri.txt"
            pri_file.write_text("0x0001000000000001\n0x0001000000000003\n", encoding="utf-8")
            rc = swp.main(
                [
                    str(out_v2),
                    "--out",
                    str(out_sub),
                    "--priority-hashes",
                    str(pri_file),
                    "--max-total-bytes",
                    "2048",
                    "--json",
                ]
            )
            self.assertEqual(rc, 0)
            sub_toc = swp.read_toc(out_sub)
            self.assertGreaterEqual(len(sub_toc), 2)
            sub_hashes = {e[0] for e in sub_toc}
            self.assertIn(0x0001000000000001, sub_hashes)
            self.assertIn(0x0001000000000003, sub_hashes)
            sub_sidecar = Path(str(out_sub) + ".reflect.json")
            self.assertTrue(sub_sidecar.is_file())
            sub_doc = json.loads(sub_sidecar.read_text(encoding="utf-8"))
            self.assertEqual(
                sub_sidecar.read_bytes(),
                (json.dumps(sub_doc, indent=1) + "\n").encode("utf-8"),
            )

            # diff_missing_shaders verify_merge on non-prefer-first merge passes
            out_std = root / "merged_std.wgsl.pack"
            mp.merge([delta_pack, base_pack], out_std, force_v2=True, verify=True)
            vm = dms.verify_merge([delta_pack, base_pack], out_std)
            self.assertTrue(vm["passed"], vm["violations"])
            self.assertEqual(vm["payloads_verified"], 45)

    def test_strip_wgsl_comments_exact_parity_with_reference(self) -> None:
        cases = [
            "",
            "fn main() { let a = 1; }\n",
            "// line comment\nfn f() {} // trailing\n",
            "/* block */ fn /* mid */ f() {}",
            "/* outer /* inner // still block */ outer */ fn f() {}",
            "// line with /* fake open\nfn f() {} /* real */",
            "fn f() {} */ stray close /* real\nmultiline\ncomment */ end",
            "/* unterminated\nline 2\nline 3",
            "let x = 10 / 2; // div\r\n/* crlf\r\nblock */\r\nfn g() {}",
        ]
        for src in cases:
            self.assertEqual(iwp.strip_wgsl_comments(src), _ref_strip_wgsl_comments(src), repr(src))

    def test_inspect_stream_avoids_redundant_seeks_on_sequential_pack(self) -> None:
        entries = [
            (
                0x2000 + i,
                3,
                f"@group(0) @binding(0) var<storage, read_write> b{i}: array<u32>;\n"
                f"@compute @workgroup_size(64, 1, 1) fn cs_{i}() {{ let v = {i}u; }}\n",
            )
            for i in range(50)
        ]
        raw = iwp.build_wgpk(entries, version=2)
        tracker = _TrackingBytesIO(raw)
        report = iwp.inspect_pack(tracker, source_label="seq.wgsl.pack")
        self.assertEqual(report.entry_count, 50)
        self.assertEqual(len(report.violations), 0)
        # Only header end-size seek + TOC start seek (2 seeks total), NOT 50+ per-entry seeks!
        self.assertLessEqual(tracker.seek_calls, 3)

        # Syntax verify also streams sequentially without per-entry seeks.
        tracker2 = _TrackingBytesIO(raw)
        syn = iwp.verify_wgsl_pack_syntax(tracker2, source_label="seq.wgsl.pack")
        self.assertTrue(syn.clean)
        self.assertEqual(syn.entries_checked, 50)
        self.assertLessEqual(tracker2.seek_calls, 3)


# ---------------------------------------------------------------------------
# 3. build_guest_wasm.py Wasm scanner, IR retargeter, and cache tests
# ---------------------------------------------------------------------------


class TestBuildGuestWasmPerfOptimizations(unittest.TestCase):
    def test_wasm_inspector_buffer_mmap_and_stream_produce_identical_metrics_and_skip_data(self) -> None:
        wasm_bytes = _build_synthetic_wasm(
            num_funcs=400,
            large_func_body_bytes=bgw.LARGE_FUNC_BODY_THRESHOLD_BYTES + 128,
            data_section_bytes=2 * 1024 * 1024,
            include_dylink0=True,
        )

        # 1. inspect_wasm_bytes (zero-copy memoryview -> _inspect_wasm_buffer)
        m_bytes = bgw.inspect_wasm_bytes(wasm_bytes, name="guest_part_0.wasm", role="side")

        # 2. inspect_wasm_file (mmap -> _inspect_wasm_buffer)
        with tempfile.TemporaryDirectory() as td:
            wasm_path = Path(td) / "guest_part_0.wasm"
            wasm_path.write_bytes(wasm_bytes)
            m_file = bgw.inspect_wasm_file(wasm_path, name="guest_part_0.wasm", role="side")

        # 3. _inspect_wasm_stream (buffered _WasmStreamCursor) with read/seek tracking
        tracker = _TrackingBytesIO(wasm_bytes)
        m_stream = bgw._inspect_wasm_stream(
            tracker, len(wasm_bytes), name="guest_part_0.wasm", role="side"
        )

        self.assertEqual(m_bytes, m_file)
        self.assertEqual(m_bytes, m_stream)
        self.assertEqual(m_bytes.code_func_count, 400)
        self.assertEqual(m_bytes.large_func_bodies_over_1mib, 1)
        self.assertEqual(m_bytes.max_func_locals, 250)
        self.assertEqual(m_bytes.func_imports, 2)
        self.assertEqual(m_bytes.sub_func_imports, 1)
        self.assertEqual(m_bytes.got_func_imports, 2)
        self.assertEqual(m_bytes.got_func_sub_imports, 1)
        self.assertEqual(m_bytes.got_func_shard_dispatch_imports, 1)
        self.assertEqual(m_bytes.got_mem_imports, 1)
        self.assertEqual(m_bytes.func_exports, 3)
        self.assertEqual(m_bytes.sub_func_exports, 1)
        self.assertEqual(m_bytes.shard_dispatch_exports, 1)
        self.assertEqual(m_bytes.shard_table_exports, 1)
        self.assertEqual(m_bytes.defined_table_size, 48)
        self.assertEqual(m_bytes.dylink_table_size, 128)
        self.assertEqual(m_bytes.dylink_memory_size, 65536)
        self.assertEqual(m_bytes.table_size, 128)

        # Crucially: buffered stream cursor MUST skip the 2 MiB DATA + 1 MiB func body via seek,
        # reading far less than total file size and issuing far fewer seeks than num_funcs (400)!
        self.assertLess(tracker.bytes_read, 512 * 1024)
        self.assertLess(tracker.seek_calls, 25)

    def test_wasm_inspector_error_parity_across_buffer_file_and_stream(self) -> None:
        bad_cases = [
            b"",
            b"\x00as",
            b"BAD!\x01\x00\x00\x00",
            b"\x00asm\x02\x00\x00\x00",
            b"\x00asm\x01\x00\x00\x00\x63\x00",  # unknown section id 99
            b"\x00asm\x01\x00\x00\x00\x0a\x20\x01\x02",  # truncated section
            b"\x00asm\x01\x00\x00\x00\x0a\x03\x01\x50\x00",  # truncated code body
            b"\x00asm\x01\x00\x00\x00\x0a\x06\x80\x80\x80\x80\x80\x00",  # overlong ULEB128
        ]
        with tempfile.TemporaryDirectory() as td:
            for idx, bad in enumerate(bad_cases):
                with self.assertRaises(bgw.WasmInspectError):
                    bgw.inspect_wasm_bytes(bad, name="bad.wasm")
                p = Path(td) / f"bad_{idx}.wasm"
                p.write_bytes(bad)
                with self.assertRaises(bgw.WasmInspectError):
                    bgw.inspect_wasm_file(p, name="bad.wasm")
                with self.assertRaises(bgw.WasmInspectError):
                    bgw._inspect_wasm_stream(io.BytesIO(bad), len(bad), name="bad.wasm", role="main")

    def test_retarget_wasm64_ir_exact_parity_with_reference(self) -> None:
        samples = [
            "",
            'target datalayout = "e-m:e-p:64:64"\ntarget triple = "wasm64-unknown-unknown"\n',
            'target datalayout = "e-m:e"\r\ntarget triple = "wasm64-unknown-unknown" ; cmt\r\n'
            'attributes #0 = { "target-features"="+simd128" }\r\n',
            '  target   triple  =  "wasm64-unknown-unknown"  ',
            'define void @f() {\n  ret void\n}\ntarget datalayout = "trailing-no-nl"',
            'target triple = "wasm64-unknown-emscripten"\nattributes #0 = { "target-features"="+atomics,+bulk-memory,+mutable-globals" }\n',
        ]
        for s in samples:
            self.assertEqual(bgw.retarget_wasm64_ir(s), _ref_retarget_wasm64_ir(s), repr(s))

    def test_key_stamp_cache_and_link_cache_key_object_sizes_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ll_files = []
            for i in range(8):
                p = root / f"shard-{i:04d}.ll"
                p.write_text(f"; shard {i}\ndefine void @f{i}() {{ ret void }}\n", encoding="utf-8")
                ll_files.append(p)

            flags = bgw.compile_flags_for(opt="O2", kind="ll", pic=True)
            stamp_path = root / "stamps.json"
            cache = bgw.KeyStampCache(stamp_path)

            expected_keys = [
                bgw.cache_key_for(p.read_bytes(), flags, kind="ll") for p in ll_files
            ]
            # Cold lookup + hash matches cache_key_for byte-for-byte.
            got_cold = [cache.key_for_file(p, flags, kind="ll") for p in ll_files]
            self.assertEqual(got_cold, expected_keys)
            self.assertEqual(len(cache._prefix_cache), 1)
            cache.save()

            # Reloaded warm cache returns identical keys from stamps.
            cache2 = bgw.KeyStampCache(stamp_path)
            got_warm = [cache2.key_for_file(p, flags, kind="ll") for p in ll_files]
            self.assertEqual(got_warm, expected_keys)

            # link_cache_key with precomputed object_sizes matches uncached stat path.
            objs = []
            obj_sizes: dict[Path, int] = {}
            for i in range(5):
                o = root / f"obj_{i}.o"
                o.write_bytes(b"OBJ" * (i + 1))
                objs.append(o)
                obj_sizes[o] = o.stat().st_size
            lib = root / "libfoo.a"
            lib.write_bytes(b"!<arch>\n" + b"x" * 1024)

            k_stat = bgw.link_cache_key(
                "part_0",
                linker=None,
                flags=("-O2",),
                objects=objs,
                content_hashed_files=[lib],
                extra_text="exp_a\nexp_b",
            )
            k_known = bgw.link_cache_key(
                "part_0",
                linker=None,
                flags=("-O2",),
                objects=objs,
                content_hashed_files=[lib],
                extra_text="exp_a\nexp_b",
                object_sizes=obj_sizes,
            )
            self.assertEqual(k_stat, k_known)

    def test_parse_llvm_nm_output_bsd_and_posix_formats(self) -> None:
        stdout = "\n".join(
            [
                "shard-0000.o:",
                "00000000 T sub_140001000",
                "-------- D g_table",
                "         U sub_140009000",
                "T __playgta6_dispatch_shard_0",
                "w weak_ext",
                "sub_140002000 T 0 10",
                "sub_140008000 U",
                "00000000 t local_helper",  # lowercase 't' ignored
                "",
            ]
        )
        defined, undefined = bgw.parse_llvm_nm_output(stdout)
        self.assertEqual(
            defined,
            {"sub_140001000", "g_table", "__playgta6_dispatch_shard_0", "sub_140002000"},
        )
        self.assertEqual(undefined, {"sub_140009000", "weak_ext", "sub_140008000"})

    def test_split_archive_cache_skips_emar_when_link_cache_warm_and_invalidates_on_change(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            em_dir = repo / "work" / "emsdk" / "upstream" / "emscripten"
            em_dir.mkdir(parents=True)
            for name in ("emcc", "em++", "emar"):
                (em_dir / name).write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            (repo / "runtime" / "main.cpp").parent.mkdir(parents=True, exist_ok=True)
            (repo / "runtime" / "main.cpp").write_text("int main() { return 0; }\n", encoding="utf-8")
            rt_lib = repo / "runtime" / "build-wasm64" / "libplaygta6_core.a"
            rt_lib.parent.mkdir(parents=True, exist_ok=True)
            rt_lib.write_bytes(b"!<arch>\nv1-runtime-lib")

            src = root / "recomp_out"
            src.mkdir()
            for i in range(6):
                (src / f"shard-{i:04d}.ll").write_text(
                    f'target triple = "wasm64-unknown-unknown"\ndefine void @sub_{i}() {{ ret void }}\n',
                    encoding="utf-8",
                )
            (src / "functions.ll").write_text(
                'target triple = "wasm64-unknown-unknown"\ndefine void @reg() { ret void }\n',
                encoding="utf-8",
            )

            valid_wasm = _build_synthetic_wasm(num_funcs=2, include_dylink0=True)
            emar_calls: list[tuple[str, ...]] = []

            def fake_runner(argv: Any, env: Any = None) -> bgw.CommandResult:
                tokens = list(argv)
                tool = Path(tokens[0]).name.lower()
                if tool.startswith("emar"):
                    emar_calls.append(tuple(tokens))
                    return bgw.CommandResult(returncode=0)
                if "-o" in tokens:
                    out_p = Path(tokens[tokens.index("-o") + 1])
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    if out_p.suffix == ".o":
                        out_p.write_bytes(b"\x00asm\x01\x00\x00\x00" + b"o" * 32)
                    elif out_p.suffix == ".wasm":
                        out_p.write_bytes(valid_wasm)
                    elif out_p.suffix == ".js":
                        out_p.write_text("// runtime js\n", encoding="utf-8")
                        out_p.with_suffix(".wasm").write_bytes(valid_wasm)
                return bgw.CommandResult(returncode=0)

            common = dict(
                source_dir=src,
                repo_root=repo,
                cache_dir=root / "cache",
                out_dir=root / "dist",
                jobs=2,
                split_modules=2,
                runtime_lib=rt_lib,
                run_command=fake_runner,
                which_fn=lambda _n: None,
                link_cache=True,
            )

            # First build: compiles 7 shards (parallel cold hashing > 4 .ll shards!), runs emar d once.
            r1 = bgw.run_build(**common)
            self.assertTrue(r1.ok, r1.errors)
            self.assertEqual(len(emar_calls), 1)
            self.assertEqual(r1.cache_misses, 7)

            # Second warm build: 100% cache hit, emar d skipped!
            r2 = bgw.run_build(**common)
            self.assertTrue(r2.ok, r2.errors)
            self.assertEqual(r2.cache_hits, 7)
            self.assertEqual(len(emar_calls), 1)

            # Modify runtime archive -> stamp changes -> emar d re-runs!
            rt_lib.write_bytes(b"!<arch>\nv2-runtime-lib-updated-bytes")
            r3 = bgw.run_build(**common)
            self.assertTrue(r3.ok, r3.errors)
            self.assertEqual(len(emar_calls), 2)


if __name__ == "__main__":
    unittest.main()
