#!/usr/bin/env python3
"""Unit tests for optimized shader-scanning, fallback-shader, recomp-audit, and browser-boot tools.

Strictly uses synthetic in-memory and temporary fixtures (zero real game files).
Covers:
  - Chunk-boundary shader scanning across bytes, bytearray, sliced memoryview, and disk files
  - Zero-copy WGPK / Wasm inspection and malformed container rejection
  - WGSL comment stripping, hygiene CR/CRLF line accuracy, and fallback pack determinism
  - O(V+E) boot-path BFS parity with reference path builder and large-graph scale
  - Browser boot-report metrics extraction and dynamic env sanitization cache correctness
"""

from __future__ import annotations

import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import audit_recomp_build as audit
from tools import check_wasm_exports as wasm_exports
from tools import gen_fallback_shaders as gen_fallback
from tools import pack_rdna2_fallback_shaders as pack_fallback
from tools import scan_shaders
from tools import verify_browser_boot as verify_boot


# ---------------------------------------------------------------------------
# Synthetic binary fixture builders (zero copyrighted assets)
# ---------------------------------------------------------------------------


def _build_synthetic_dxil(shader_kind: int = 1, sm_major: int = 6, sm_minor: int = 6) -> bytes:
    """Construct a valid minimal DXIL_SM6 container with LLVM bitcode magic."""
    bitcode = scan_shaders.LLVM_BITCODE_MAGIC + b"\x00\x01\x02\x03"
    program_ver = (shader_kind << 16) | (sm_major << 4) | sm_minor
    bitcode_offset = 16  # relative to byte 8 -> starts at byte 24
    dxil_payload = struct.pack(
        "<6I",
        program_ver,
        (24 + len(bitcode)) // 4,
        0x4C495844,  # 'DXIL'
        0x00010006,
        bitcode_offset,
        len(bitcode),
    ) + bitcode
    chunk_header = struct.pack("<4sI", b"DXIL", len(dxil_payload))
    table_offset = 32 + 4
    total_size = table_offset + len(chunk_header) + len(dxil_payload)
    header = struct.pack("<4s16sHHII", b"DXBC", b"\x11" * 16, 1, 0, total_size, 1)
    return header + struct.pack("<I", table_offset) + chunk_header + dxil_payload


def _build_synthetic_dxbc_sm5(shader_kind: int = 0, sm_major: int = 5, sm_minor: int = 0) -> bytes:
    """Construct a valid minimal DXBC_SM5 container with SHEX chunk."""
    ver_token = (shader_kind << 16) | (sm_major << 4) | sm_minor
    shex_payload = struct.pack("<2I", ver_token, 2)
    chunk_header = struct.pack("<4sI", b"SHEX", len(shex_payload))
    table_offset = 32 + 4
    total_size = table_offset + len(chunk_header) + len(shex_payload)
    header = struct.pack("<4s16sHHII", b"DXBC", b"\x22" * 16, 1, 0, total_size, 1)
    return header + struct.pack("<I", table_offset) + chunk_header + shex_payload


def _build_synthetic_spirv(*, endian: str = "little", exec_model: int = 4) -> bytes:
    """Construct a valid minimal SPIR-V 1.5 header + OpEntryPoint instruction."""
    prefix = "<" if endian == "little" else ">"
    hdr = struct.pack(f"{prefix}5I", 0x07230203, 0x00010500, 0, 16, 0)
    # OpEntryPoint (opcode=15, word_count=4): word0, exec_model, id=1, name="a\0\0\0"
    op_word = (4 << 16) | 15
    entry = struct.pack(f"{prefix}3I", op_word, exec_model, 1) + b"a\x00\x00\x00"
    return hdr + entry


def _build_synthetic_wgpk_pack() -> bytes:
    pack_bytes, _ = pack_fallback.serialize_wgpk(
        [
            (0x1111111111111111, pack_fallback.ShaderStage.VERTEX, "@vertex fn vs_main() {}\n"),
            (0x2222222222222222, pack_fallback.ShaderStage.FRAGMENT, "@fragment fn fs_main() {}\n"),
        ]
    )
    return pack_bytes


def _encode_uleb128(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _encode_wasm_section(sec_id: int, payload: bytes) -> bytes:
    return bytes([sec_id]) + _encode_uleb128(len(payload)) + payload


def _build_wasm_with_many_exports(
    export_names: list[str],
    *,
    include_memory: bool = True,
    padding_code_bytes: int = 0,
) -> bytes:
    body = bytearray()
    total = len(export_names) + (1 if include_memory else 0)
    body.extend(_encode_uleb128(total))
    for idx, name in enumerate(export_names):
        raw = name.encode("utf-8")
        body.extend(_encode_uleb128(len(raw)))
        body.extend(raw)
        body.append(0x00)  # func
        body.extend(_encode_uleb128(idx))
    if include_memory:
        mem_name = b"memory"
        body.extend(_encode_uleb128(len(mem_name)))
        body.extend(mem_name)
        body.append(0x02)  # memory
        body.extend(_encode_uleb128(0))

    out = bytearray(b"\x00asm\x01\x00\x00\x00")
    out.extend(_encode_wasm_section(7, bytes(body)))
    if padding_code_bytes > 0:
        # Custom section (id=0) skipped by seek without reading payload.
        out.extend(_encode_wasm_section(0, b"\x03pad" + b"\x00" * padding_code_bytes))
    return bytes(out)


def _reference_strip_wgsl_comments(source: str) -> str:
    """Simple char-by-char reference implementation for exact parity testing."""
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


# ---------------------------------------------------------------------------
# 1. scan_shaders.py chunk-boundary, zero-copy & malformed input tests
# ---------------------------------------------------------------------------


class TestScanShadersChunkBoundariesAndZeroCopy(unittest.TestCase):
    def _build_straddling_blob(self) -> tuple[bytes, dict[str, int]]:
        """Place every supported container format so magics/headers straddle 128/256B boundaries."""
        dxil = _build_synthetic_dxil(shader_kind=1, sm_major=6, sm_minor=6)
        dxbc = _build_synthetic_dxbc_sm5(shader_kind=0, sm_major=5, sm_minor=0)
        spv_le = _build_synthetic_spirv(endian="little", exec_model=4)
        spv_be = _build_synthetic_spirv(endian="big", exec_model=5)
        wgpk = _build_synthetic_wgpk_pack()
        rgsh = b"RGSH" + struct.pack("<I", 12)
        fxc = b"fxc\x00" + b"ABCD"

        buf = bytearray(b"\x55" * 1600)
        # Deliberately place containers right across 128, 256, 384, 512, 640, 768, 896 boundaries
        # (including 4-byte magic split 2+2 across boundary!).
        placements = {
            "DXIL_SM6": (126, dxil),
            "DXBC_SM5": (254, dxbc),
            "SPIRV_LE": (382, spv_le),
            "SPIRV_BE": (510, spv_be),
            "WGPK": (638, wgpk),
            "RAGE_RGSH": (894, rgsh),
            "RAGE_FXC": (1022, fxc),
        }
        offsets: dict[str, int] = {}
        for label, (off, payload) in placements.items():
            buf[off : off + len(payload)] = payload
            offsets[label] = off
        return bytes(buf), offsets

    def test_straddling_chunk_boundaries_exact_parity_across_buffer_types_and_file(self) -> None:
        blob, expected_offsets = self._build_straddling_blob()
        ref_hits = scan_shaders.scan_bytes(blob, chunk_size=len(blob), overlap=0)
        self.assertEqual(len(ref_hits), len(expected_offsets))
        ref_dicts = [h.to_dict() for h in ref_hits]

        # Test multiple small chunk sizes with overlap >= max container header span,
        # over bytes, bytearray, sliced memoryview, and on-disk streaming scan_file.
        padded = b"\xAA\xBB\xCC" + blob + b"\xDD\xEE"
        sliced_mv = memoryview(padded)[3 : 3 + len(blob)]

        with tempfile.TemporaryDirectory() as tmp:
            blob_path = Path(tmp) / "straddle.bin"
            blob_path.write_bytes(blob)

            for chunk_size, overlap in ((192, 160), (256, 192), (384, 192), (512, 256)):
                for name, buf_obj in (
                    ("bytes", blob),
                    ("bytearray", bytearray(blob)),
                    ("memoryview", sliced_mv),
                ):
                    hits = scan_shaders.scan_bytes(buf_obj, chunk_size=chunk_size, overlap=overlap)
                    self.assertEqual(
                        [h.to_dict() for h in hits],
                        ref_dicts,
                        f"mismatch for {name} chunk_size={chunk_size} overlap={overlap}",
                    )

                file_res = scan_shaders.scan_file(
                    blob_path,
                    chunk_size=chunk_size,
                    overlap=overlap,
                )
                self.assertIsNone(file_res.error)
                self.assertEqual(file_res.bytes_scanned, len(blob))
                self.assertFalse(file_res.truncated)
                self.assertEqual(
                    [h.to_dict() for h in file_res.hits],
                    ref_dicts,
                    f"file mismatch chunk_size={chunk_size} overlap={overlap}",
                )

    def test_skip_incomplete_with_small_max_bytes_detects_sparse_zero_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sparse_file = root / "sparse.rpf"
            sparse_file.write_bytes(b"\x00" * 1024)

            non_sparse = root / "valid.bin"
            dxil = _build_synthetic_dxil()
            non_sparse.write_bytes(dxil + b"\x00" * 1024)

            # max_bytes < SPARSE_HEADER_PROBE_BYTES (520) must still skip sparse_zero_header.
            res_sparse = scan_shaders.scan_file(
                sparse_file, max_bytes=128, skip_incomplete=True
            )
            self.assertEqual(res_sparse.skipped_reason, "sparse_zero_header")
            self.assertEqual(res_sparse.bytes_scanned, 0)

            res_valid = scan_shaders.scan_file(
                non_sparse, max_bytes=128, skip_incomplete=True
            )
            self.assertIsNone(res_valid.skipped_reason)
            self.assertEqual(res_valid.bytes_scanned, 128)
            self.assertTrue(res_valid.truncated)
            self.assertEqual(len(res_valid.hits), 1)
            self.assertEqual(res_valid.hits[0].format, "DXIL_SM6")

            # Streaming multi-chunk sparse check when chunk_size < 520.
            res_small_chunk = scan_shaders.scan_file(
                sparse_file, chunk_size=128, overlap=32, skip_incomplete=True
            )
            self.assertEqual(res_small_chunk.skipped_reason, "sparse_zero_header")

    def test_malformed_inputs_and_invalid_chunk_params(self) -> None:
        with self.assertRaises(TypeError):
            scan_shaders.scan_bytes("not-bytes")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            scan_shaders.scan_bytes(b"abc", chunk_size=32, overlap=0)
        with self.assertRaises(ValueError):
            scan_shaders.scan_bytes(b"abc", chunk_size=128, overlap=128)
        with self.assertRaises(ValueError):
            scan_shaders.scan_bytes(b"abc", max_bytes=0)

        # Malformed DXBC: duplicate chunk offset and non-printable FourCC.
        bad_dup_off = (
            struct.pack("<4s16sHHII", b"DXBC", b"\x00" * 16, 1, 0, 64, 2)
            + struct.pack("<2I", 40, 40)
            + struct.pack("<4sI", b"DXIL", 16)
            + b"\x00" * 16
        )
        self.assertEqual(scan_shaders.scan_bytes(bad_dup_off), [])

        bad_fourcc = (
            struct.pack("<4s16sHHII", b"DXBC", b"\x00" * 16, 1, 0, 52, 1)
            + struct.pack("<I", 36)
            + struct.pack("<4sI", b"\x01\x02\x03\x04", 8)
            + b"\x00" * 8
        )
        self.assertEqual(scan_shaders.scan_bytes(bad_fourcc), [])

        # Malformed SPIR-V: schema != 0 and bound == 0.
        bad_spv = struct.pack("<5I", 0x07230203, 0x00010500, 0, 0, 0)
        bad_spv2 = struct.pack("<5I", 0x07230203, 0x00010500, 0, 16, 1)
        self.assertEqual(scan_shaders.scan_bytes(bad_spv + bad_spv2), [])

        # Malformed WGPK: overlapping ranges.
        bad_wgpk = bytearray(16 + 40 + 16)
        struct.pack_into("<4sIII", bad_wgpk, 0, b"WGPK", 1, 2, 0)
        struct.pack_into("<QB3sII", bad_wgpk, 16, 1, 1, b"\x00\x00\x00", 56, 10)
        struct.pack_into("<QB3sII", bad_wgpk, 36, 2, 2, b"\x00\x00\x00", 60, 10)
        self.assertEqual(scan_shaders.scan_bytes(bytes(bad_wgpk)), [])

    def test_sanitization_cache_tracks_env_username_changes(self) -> None:
        with mock.patch.dict(os.environ, {"USERNAME": "alphauser", "USER": "", "LOGNAME": ""}):
            out1 = scan_shaders.sanitize_text("owned by alphauser")
            self.assertIn("<user>", out1)
            self.assertNotIn("alphauser", out1)
        with mock.patch.dict(os.environ, {"USERNAME": "betauser", "USER": "", "LOGNAME": ""}):
            out2 = scan_shaders.sanitize_text("owned by betauser")
            self.assertIn("<user>", out2)
            self.assertNotIn("betauser", out2)


# ---------------------------------------------------------------------------
# 2. Fallback shader packer & generator determinism / comment / hygiene tests
# ---------------------------------------------------------------------------


class TestFallbackPackDeterminismAndHygiene(unittest.TestCase):
    def test_strip_wgsl_comments_matches_reference_char_for_char(self) -> None:
        samples = [
            "@vertex fn vs_main() {}\n",
            "// @fragment fn fake()\n@vertex fn vs_main() {}\n",
            "/* outer /* nested // inner */ still outer */\n@fragment fn ps_main() {}\n",
            "/* block // not line comment */ fn ok() {} // trailing without nl",
            "/* unclosed\nline2\nline3",
            "a */ b // /* not block\nc /* ok */ d",
        ]
        for sample in samples:
            expected = _reference_strip_wgsl_comments(sample)
            actual = pack_fallback.strip_wgsl_comments(sample)
            self.assertEqual(actual, expected)
            self.assertEqual(len(actual), len(sample))

        # Verify ps_main -> fs_main offset replacement stays exact after nested comments.
        src = "/* /* @fragment fn fs_main() {} */ // */\n@fragment\nfn ps_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }\n"
        updated, renamed = pack_fallback.normalize_fragment_entry_point(src)
        self.assertTrue(renamed)
        self.assertIn("fn fs_main() ->", updated)
        self.assertNotIn("fn ps_main()", updated)

    def test_fallback_pack_determinism_and_memoryview_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wgsl_dir = Path(tmp) / "overrides"
            wgsl_dir.mkdir()
            # Stage-inferred override file (no stage prefix, inferred from @compute inside).
            (wgsl_dir / "00000000000000aa.wgsl").write_text(
                "// compute override\n@compute @workgroup_size(1)\nfn cs_custom() {}\n",
                encoding="utf-8",
            )
            (wgsl_dir / "fragment_00000000000000bb.wgsl").write_text(
                "@fragment\nfn ps_main() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }\n",
                encoding="utf-8",
            )

            records_a = [
                pack_fallback.ShaderInputRecord(0xBB, pack_fallback.ShaderStage.FRAGMENT, "scan_json"),
                pack_fallback.ShaderInputRecord(0xAA, None, "scan_json"),
                pack_fallback.ShaderInputRecord(0xCC, pack_fallback.ShaderStage.VERTEX, "cli_hashes"),
                pack_fallback.ShaderInputRecord(0xDD, pack_fallback.ShaderStage.FRAGMENT, "cli_hashes"),
                pack_fallback.ShaderInputRecord(0xAA, None, "scan_json"),  # duplicate unknown
            ]
            records_b = list(reversed(records_a))

            res_a = pack_fallback.build_fallback_pack(
                records_a, profile="fullscreen_triangle_cbv", wgsl_dir=wgsl_dir
            )
            res_b = pack_fallback.build_fallback_pack(
                records_b, profile="fullscreen_triangle_cbv", wgsl_dir=wgsl_dir
            )
            self.assertEqual(res_a.pack_bytes, res_b.pack_bytes)
            self.assertEqual(res_a.pack_sha256, res_b.pack_sha256)
            self.assertEqual([e.shader_hash for e in res_a.entries], [0xAA, 0xBB, 0xCC, 0xDD])
            self.assertEqual(res_a.entries[0].entry_point, "cs_custom")
            self.assertEqual(res_a.entries[1].entry_point, "fs_main")

            # Verify zero-copy memoryview & bytearray paths match bytes path exactly.
            padded = b"\x00\x00" + res_a.pack_bytes + b"\xFF"
            v_bytes = pack_fallback.verify_wgpk_pack(res_a.pack_bytes, require_canonical_order=True)
            v_ba = pack_fallback.verify_wgpk_pack(bytearray(res_a.pack_bytes), require_canonical_order=True)
            v_mv = pack_fallback.verify_wgpk_pack(
                memoryview(padded)[2 : 2 + len(res_a.pack_bytes)], require_canonical_order=True
            )
            self.assertEqual(v_bytes.pack_sha256, v_ba.pack_sha256)
            self.assertEqual(v_bytes.pack_sha256, v_mv.pack_sha256)
            self.assertEqual(v_bytes.to_summary_dict(), v_mv.to_summary_dict())

    def test_gen_fallback_cr_hygiene_line_numbers_and_determinism(self) -> None:
        # Mixed LF, CRLF, and bare CR across multiple lines.
        bad_wgsl = "fn a() {\n    let x = 1;\r\n}\rfn b() {}\n"
        issues = gen_fallback.check_wgsl_hygiene(bad_wgsl)
        cr_lines = [i.line for i in issues if i.code == "non_lf_newline"]
        self.assertEqual(cr_lines, [2, 3])

        # Byte-exact deterministic build across repeated calls & permuted shader catalog.
        a1 = gen_fallback.build_fallback_artifacts()
        permuted = tuple(reversed(gen_fallback.builtin_fallback_shaders()))
        a2 = gen_fallback.build_fallback_artifacts(shaders=permuted)
        self.assertEqual(a1.pack_bytes, a2.pack_bytes)
        self.assertEqual(a1.shader_index_text, a2.shader_index_text)
        self.assertEqual(a1.reflection_manifest_text, a2.reflection_manifest_text)

    def test_pack_fallback_malformed_inputs(self) -> None:
        with self.assertRaises(pack_fallback.PackerError) as ctx:
            pack_fallback.verify_wgpk_pack(b"WGPK\x01")
        self.assertEqual(ctx.exception.code, "wgpk_truncated_header")

        with self.assertRaises(pack_fallback.PackerError) as ctx:
            pack_fallback.verify_wgpk_pack(b"NOPE" + b"\x00" * 12)
        self.assertEqual(ctx.exception.code, "wgpk_invalid_magic")

        with self.assertRaises(pack_fallback.PackerError) as ctx:
            pack_fallback.parse_hashes_arg("vertex:not_a_hex")
        self.assertEqual(ctx.exception.code, "invalid_hash")

        # Invalid UTF-8 payload in WGPK.
        bad_utf8 = bytearray(16 + 20 + 4)
        struct.pack_into("<4sIII", bad_utf8, 0, b"WGPK", 1, 1, 0)
        struct.pack_into("<QB3sII", bad_utf8, 16, 0x1234, 1, b"\x00\x00\x00", 36, 4)
        bad_utf8[36:40] = b"\xFF\xFE\xFD\xFC"
        with self.assertRaises(pack_fallback.PackerError) as ctx:
            pack_fallback.verify_wgpk_pack(bytes(bad_utf8), verify_utf8=True)
        self.assertEqual(ctx.exception.code, "wgpk_invalid_utf8")


# ---------------------------------------------------------------------------
# 3. audit_recomp_build.py O(V+E) BFS parity, fast export parser & malformed input tests
# ---------------------------------------------------------------------------


class TestAuditRecompBuildParityAndScale(unittest.TestCase):
    def test_boot_bfs_parents_exact_parity_with_boot_bfs_on_deep_graph(self) -> None:
        depth = 400
        functions: list[dict[str, object]] = []
        base_va = 0x140001000
        for i in range(depth):
            va = base_va + i * 0x10
            callees = [f"0x{base_va + (i + 1) * 0x10:x}"] if i + 1 < depth else []
            # Add duplicate callees to verify O(1) dedup parity.
            if callees:
                callees.append(callees[0])
            imports: list[str] = []
            if i == depth // 2:
                imports.append("d3d12_xs.dll!D3D12XboxCreateDevice")
            if i == depth - 1:
                imports.append("d3d12_xs.dll!PresentX")
            functions.append(
                {
                    "entry": f"0x{va:x}",
                    "blocks": 2,
                    "instructions": 10,
                    "indirect_calls": 1 if i % 25 == 0 else 0,
                    "callees": callees,
                    "imports": imports,
                }
            )
        discover = {
            "function_count": depth,
            "entry_points": [f"0x{base_va:x}", f"0x{base_va:x}"],
            "functions": functions,
        }
        nodes = audit.ingest_discover_functions(discover)
        roots = audit.ingest_tls_and_roots(None, discover)
        self.assertEqual(roots, [f"0x{base_va:x}"])

        for limit in (None, 0, 10, depth // 2):
            r_ref, paths_ref, ind_ref = audit.boot_bfs(nodes, roots, limit)
            t_ref = audit._shortest_boot_targets(nodes, paths_ref)

            r_opt, parents_opt, ind_opt = audit._boot_bfs_parents(nodes, roots, limit)
            t_opt = audit._shortest_boot_targets_from_parents(nodes, parents_opt)

            self.assertEqual(r_opt, r_ref)
            self.assertEqual(ind_opt, ind_ref)
            self.assertEqual(t_opt, t_ref)

    def test_preload_single_file_matches_directory_audit(self) -> None:
        discover_doc = {
            "function_count": 2,
            "block_count": 4,
            "instruction_count": 20,
            "entry_points": ["0x140001000"],
            "functions": [
                {
                    "entry": "0x140001000",
                    "blocks": 2,
                    "instructions": 10,
                    "callees": ["0x140001020"],
                    "imports": ["D3D12XboxCreateDevice"],
                },
                {
                    "entry": "0x140001020",
                    "blocks": 2,
                    "instructions": 10,
                    "imports": ["PresentX"],
                },
            ],
        }
        manifest_doc = {
            "schema": audit.SCHEMA_BUILD,
            "module": "game_test",
            "image": {"entry_point": "0x140001000"},
            "discovery": {"functions": 2, "blocks": 4, "instructions": 20},
            "lift": {"functions": 2, "instructions": 20, "unsupported_instructions": 0, "shards": [{"instructions": 20}]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bm_path = root / "build-manifest.json"
            disc_path = root / "discover.json"
            bm_path.write_text(json.dumps(manifest_doc), encoding="utf-8")
            disc_path.write_text(json.dumps(discover_doc), encoding="utf-8")

            rep_dir = audit.audit_recomp_build(root)
            rep_file = audit.audit_recomp_build(bm_path)
            self.assertEqual(rep_dir["coverage"], rep_file["coverage"])
            self.assertEqual(rep_dir["boot"], rep_file["boot"])
            self.assertEqual(rep_dir["shards"], rep_file["shards"])

    def test_inspect_wasm_exports_large_export_table_and_malformed_wasm(self) -> None:
        names = [f"fn_{i}" for i in range(500)] + [
            "_main",
            "_playgta6_get_input_state_ptr",
            "_playgta6_audio_ring",
        ]
        wasm_bytes = _build_wasm_with_many_exports(names, padding_code_bytes=64 * 1024)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "runtime.wasm"
            p.write_bytes(wasm_bytes)
            res = audit.inspect_wasm_exports(p)
            self.assertTrue(res["valid_wasm"])
            self.assertTrue(res["has_export_section"])
            self.assertTrue(res["all_required_present"])
            self.assertTrue(res["memory_exported"])
            self.assertEqual(res["func_export_count"], len(names))
            self.assertEqual(res["total_export_count"], len(names) + 1)

            # Malformed: invalid UTF-8 export name & overlong ULEB128.
            bad_utf8_sec = _encode_wasm_section(7, b"\x01\x02\xFF\xFE\x00\x00")
            bad_p = Path(tmp) / "bad_utf8.wasm"
            bad_p.write_bytes(b"\x00asm\x01\x00\x00\x00" + bad_utf8_sec)
            self.assertFalse(audit.inspect_wasm_exports(bad_p)["valid_wasm"])

            bad_uleb = Path(tmp) / "bad_uleb.wasm"
            bad_uleb.write_bytes(b"\x00asm\x01\x00\x00\x00" + _encode_wasm_section(7, b"\x80\x80\x80\x80\x80"))
            self.assertFalse(audit.inspect_wasm_exports(bad_uleb)["valid_wasm"])

    def test_audit_malformed_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_json = Path(tmp) / "build-manifest.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(audit.AuditError):
                audit.audit_recomp_build(bad_json)
            with self.assertRaises(audit.AuditError):
                audit.audit_recomp_build(Path(tmp) / "missing.json")
            with self.assertRaises(audit.AuditError):
                audit.audit_wasm64_fast_boot(tmp, balance_warn_ratio=1.0)


# ---------------------------------------------------------------------------
# 4. verify_browser_boot.py metrics, mmap Wasm check & malformed input tests
# ---------------------------------------------------------------------------


class TestVerifyBrowserBootParityAndEdgeCases(unittest.TestCase):
    def test_extract_boot_report_metrics_large_presents_and_edge_cases(self) -> None:
        # Large presents list with interspersed non-dict entries and varying timestamp keys.
        presents: list[object] = ["ignored", {"note": "no_ts"}, {"wall_ms": 100.0}]
        for i in range(1, 3000):
            presents.append({"elapsedMs": 100.0 + i * 16.0})
        presents.append("trailing_ignored")

        doc = {
            "presents": presents,
            "summary": {"nonBlackCanvasFrames": 12},
        }
        metrics = verify_boot.extract_boot_report_metrics(doc)
        self.assertEqual(metrics["presents_count"], 3001)
        self.assertEqual(metrics["first_present_ms"], 100.0)
        self.assertEqual(metrics["last_present_ms"], 100.0 + 2999 * 16.0)
        self.assertEqual(metrics["present_fps_source"], "computed_present_span")
        self.assertTrue(metrics["has_non_black_frame"])

        # Single valid wall_ms entry must NOT populate last_present_ms (len < 2).
        single_doc = {"presents": [{"wall_ms": 250.0}]}
        single_metrics = verify_boot.extract_boot_report_metrics(single_doc)
        self.assertEqual(single_metrics["presents_count"], 1)
        self.assertEqual(single_metrics["first_present_ms"], 250.0)
        self.assertIsNone(single_metrics["last_present_ms"])

    def test_check_wasm64_runtime_gate_mmap_valid_empty_and_corrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            dist = repo / "web" / "dist"
            dist.mkdir(parents=True)
            wasm_path = dist / "runtime.wasm"

            # Valid smoke-shell Wasm64 + shared memory + required host imports.
            valid_wasm = wasm_exports.build_valid_runtime_wasm()
            wasm_path.write_bytes(valid_wasm)
            gate = verify_boot.check_wasm64_runtime_gate(repo)
            self.assertEqual(gate.status, "warn")  # smoke_shell (< 1 MiB, no guest boot exports)
            self.assertTrue(gate.details["isMemory64"])
            self.assertTrue(gate.details["isSharedMemory"])
            self.assertTrue(gate.details["hostImportsOk"])

            # Empty 0-byte Wasm file must fail cleanly (exercises 0-byte mmap bypass).
            wasm_path.write_bytes(b"")
            gate_empty = verify_boot.check_wasm64_runtime_gate(repo)
            self.assertEqual(gate_empty.status, "fail")

            # Corrupt Wasm file must fail cleanly without double-parse crash.
            wasm_path.write_bytes(b"\x00asm\x99\x00\x00\x00")
            gate_corrupt = verify_boot.check_wasm64_runtime_gate(repo)
            self.assertEqual(gate_corrupt.status, "fail")

    def test_verify_browser_boot_malformed_inputs_and_dynamic_env_sanitization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            bad_report = repo / "boot-report.json"
            bad_report.write_text("[1, 2, 3]", encoding="utf-8")

            gate_non_obj = verify_boot.check_boot_report_gate(
                repo, boot_report=bad_report, min_fps=30.0
            )
            self.assertEqual(gate_non_obj.status, "fail")
            self.assertFalse(gate_non_obj.details["min_fps_ok"])

            gate_nan = verify_boot.check_boot_report_gate(
                repo, boot_report=bad_report, min_fps=float("nan")
            )
            self.assertEqual(gate_nan.status, "fail")

        with mock.patch.dict(os.environ, {"USERNAME": "devone", "USER": "", "LOGNAME": ""}):
            s1 = verify_boot.sanitize_text("report for devone")
            self.assertIn("<user>", s1)
            self.assertNotIn("devone", s1)
        with mock.patch.dict(os.environ, {"USERNAME": "devtwo", "USER": "", "LOGNAME": ""}):
            s2 = verify_boot.sanitize_text("report for devtwo")
            self.assertIn("<user>", s2)
            self.assertNotIn("devtwo", s2)


if __name__ == "__main__":
    unittest.main()
