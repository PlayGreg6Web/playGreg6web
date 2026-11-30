#!/usr/bin/env python3
"""Parity, streaming-I/O, and performance regression tests for boot staging & trace tools.

Covers:
- `tools/wasm_section_scan.py` & `tools/check_wasm_exports.py` O(1)-RAM seek-skipping
  over large `CODE`, `DATA`, and custom sections + byte-exact error/offset parity.
- `tools/stage_browser_boot.py` single-pass copy+SHA-256 staging, fast-fail planning,
  chunked WGPK v1/v2 validation (monotonic + unsorted/overlapping), and sidecar sync.
- `tools/verify_browser_boot_bundle.py` single-pass streaming Wasm validation, export
  inspection without re-parsing, and security/sanitization parity.
- `tools/gpu_trace.py` O(1) opcode dispatch, zero-copy previews/views/keys, O(1)
  `DecodedTrace` summary counts, and malformed-stream diagnostic parity.
- `tools/compare_boot_reports.py` streaming import-trace loading & single-pass counts.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_wasm_exports as cwe  # noqa: E402
import compare_boot_reports as cbr  # noqa: E402
import gpu_trace  # noqa: E402
import stage_browser_boot as sbb  # noqa: E402
import verify_browser_boot_bundle as vbb  # noqa: E402
import wasm_section_scan as wss  # noqa: E402


class _CountingReadStream:
    """Seekable binary stream wrapper that counts total payload bytes read."""

    def __init__(self, data: bytes) -> None:
        self._bio = io.BytesIO(data)
        self.bytes_read = 0
        self.seek_calls = 0

    def read(self, size: int = -1) -> bytes:
        chunk = self._bio.read(size)
        self.bytes_read += len(chunk)
        return chunk

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        self.seek_calls += 1
        return self._bio.seek(offset, whence)

    def tell(self) -> int:
        return self._bio.tell()

    def seekable(self) -> bool:
        return True


def _build_large_section_wasm(
    *,
    code_payload_bytes: int = 4 * 1024 * 1024,
    data_payload_bytes: int = 2 * 1024 * 1024,
    debug_custom_bytes: int = 2 * 1024 * 1024,
    include_browser_boot_exports: bool = True,
) -> bytes:
    """Build a valid Wasm64+shared binary with multi-MiB CODE, DATA, and debug custom sections."""
    base = bytearray(
        cwe.build_valid_runtime_wasm(
            is_memory64=True,
            is_shared=True,
            include_target_features=True,
            include_browser_boot_exports=include_browser_boot_exports,
        )
    )
    # Append large CODE (10), DATA (11), and non-target_features CUSTOM (0) sections.
    base.extend(cwe.encode_section(cwe.SECTION_CODE, b"\x00" * code_payload_bytes))
    base.extend(cwe.encode_section(cwe.SECTION_DATA, b"\xAA" * data_payload_bytes))
    debug_payload = cwe.encode_name(".debug_info") + (b"\x55" * debug_custom_bytes)
    base.extend(cwe.encode_section(cwe.SECTION_CUSTOM, debug_payload))
    return bytes(base)


def _make_wgpk_pack(
    version: int,
    entries: list[tuple[int, int, bytes]],
    *,
    reverse_payload_order: bool = False,
) -> bytes:
    """Build a synthetic WGPK v1 or v2 binary pack."""
    stride = 24 if version == 2 else 20
    data_start = 16 + len(entries) * stride
    payloads: list[bytes] = []
    offsets: list[int] = [0] * len(entries)
    order = list(reversed(range(len(entries)))) if reverse_payload_order else list(range(len(entries)))
    cursor = data_start
    for idx in order:
        offsets[idx] = cursor
        raw = entries[idx][2]
        payloads.append(raw)
        cursor += len(raw)

    out = bytearray(struct.pack("<4sIII", b"WGPK", version, len(entries), 0))
    for idx, (shader_hash, stage_code, raw) in enumerate(entries):
        if version == 2:
            out.extend(
                struct.pack("<QB3sIQ", shader_hash, stage_code, b"\x00\x00\x00", len(raw), offsets[idx])
            )
        else:
            out.extend(
                struct.pack("<QB3sII", shader_hash, stage_code, b"\x00\x00\x00", offsets[idx], len(raw))
            )
    for raw in payloads:
        out.extend(raw)
    return bytes(out)


class TestWasmStreamingSectionScanner(unittest.TestCase):
    """Verify O(1)-RAM seek-skipping Wasm64 parsing & byte-exact error parity."""

    def test_streaming_skips_large_code_data_and_debug_custom_sections(self) -> None:
        raw = _build_large_section_wasm(
            code_payload_bytes=3 * 1024 * 1024,
            data_payload_bytes=2 * 1024 * 1024,
            debug_custom_bytes=2 * 1024 * 1024,
            include_browser_boot_exports=True,
        )
        spy = _CountingReadStream(raw)
        mod_stream = cwe.parse_wasm_stream(spy, byte_size=len(raw))
        mod_mem = cwe.parse_wasm_module(raw)

        # Full structural parity with in-memory parser.
        self.assertEqual(mod_stream, mod_mem)
        self.assertEqual(mod_stream.byte_size, len(raw))
        self.assertIn(".debug_info", mod_stream.custom_sections)
        self.assertIn("+memory64", mod_stream.target_features)
        self.assertIn("+atomics", mod_stream.target_features)

        # Streaming read must skip all 7 MiB of CODE/DATA/debug payloads via seek().
        self.assertLess(
            spy.bytes_read,
            8192,
            f"expected streaming parser to read <8 KiB of metadata, read {spy.bytes_read} bytes",
        )
        self.assertGreaterEqual(spy.seek_calls, 3)

        # Validate on disk via validate_wasm_file & parse_wasm_export_section_file.
        with tempfile.TemporaryDirectory() as tmp:
            wasm_path = Path(tmp) / "runtime.wasm"
            wasm_path.write_bytes(raw)
            report = cwe.validate_wasm_file(
                wasm_path,
                require_memory64=True,
                require_shared_memory=True,
                require_host_imports=True,
                require_browser_boot=True,
            )
            self.assertTrue(report.ok, f"unexpected errors: {report.errors}")
            self.assertTrue(report.is_memory64)
            self.assertTrue(report.is_shared_memory)
            self.assertTrue(report.all_host_imports_ok)
            self.assertTrue(report.all_browser_boot_exports_ok)
            self.assertEqual(report.byte_size, len(raw))

            # Streaming export section scan matches in-memory export section parser.
            stream_exports = wss.parse_wasm_export_section_file(wasm_path)
            mem_exports = vbb.parse_wasm_export_section(raw)
            self.assertEqual(stream_exports, mem_exports)

    def test_malformed_wasm_error_message_and_offset_parity(self) -> None:
        valid_prefix = cwe.WASM_MAGIC + struct.pack("<I", cwe.WASM_VERSION)
        malformed_cases = [
            ("empty", b""),
            ("short_header", b"\x00asm\x01\x00"),
            ("bad_magic", b"NOPE\x01\x00\x00\x00"),
            ("bad_version", b"\x00asm\x02\x00\x00\x00"),
            ("unknown_section", valid_prefix + bytes([99, 0])),
            ("truncated_code", valid_prefix + bytes([cwe.SECTION_CODE, 20]) + b"\x00" * 5),
            ("overlong_leb_size", valid_prefix + bytes([cwe.SECTION_CODE, 0x80, 0x80, 0x80, 0x80, 0x80])),
            ("overflow_leb_size", valid_prefix + bytes([cwe.SECTION_CODE, 0x80, 0x80, 0x80, 0x80, 0x10])),
            ("bad_custom_utf8", valid_prefix + cwe.encode_section(cwe.SECTION_CUSTOM, b"\x02\xff\xfe")),
            ("truncated_custom_name", valid_prefix + cwe.encode_section(cwe.SECTION_CUSTOM, b"\x10abc")),
            (
                "trailing_export_bytes",
                valid_prefix + cwe.encode_section(cwe.SECTION_EXPORT, b"\x00\xff"),
            ),
            (
                "invalid_type_form",
                valid_prefix + cwe.encode_section(cwe.SECTION_TYPE, b"\x01\x61"),
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            for label, payload in malformed_cases:
                with self.subTest(case=label):
                    with self.assertRaises(cwe.WasmParseError) as mem_ctx:
                        cwe.parse_wasm_module(payload)

                    wasm_path = Path(tmp) / f"{label}.wasm"
                    wasm_path.write_bytes(payload)
                    with self.assertRaises(cwe.WasmParseError) as file_ctx:
                        cwe.parse_wasm_file(wasm_path)

                    self.assertEqual(file_ctx.exception.offset, mem_ctx.exception.offset)
                    self.assertEqual(str(file_ctx.exception), str(mem_ctx.exception))


class TestGpuTraceOptimizationParity(unittest.TestCase):
    """Verify byte-exact decoding, summary counts, and zero-copy previews across all opcodes."""

    def _build_full_opcode_stream(self) -> bytes:
        large_buf = bytes(range(256)) * 128  # 32 KiB
        key = bytearray(gpu_trace.RENDER_PIPELINE_KEY_SIZE)
        # vs_shader, ps_shader, root_sig=7, color_target_count=1
        struct.pack_into("<QQII", key, 0, 0x1111222233334444, 0x5555666677778888, 7, 1)
        # color target 0: rgba8unorm (22), blend enabled=1, write_mask=0xF
        struct.pack_into("<BBBxBBBxBBBx", key, 24, 22, 1, 0xF, 0, 1, 0, 0, 1, 0)
        # depth_stencil: depth32float (48), depth_write=1, compare=2
        struct.pack_into(
            "<BBBxBBBBBBBBIIiII",
            key,
            120,
            48,
            1,
            2,
            8,
            0,
            0,
            0,
            8,
            0,
            0,
            0,
            0xFF,
            0xFF,
            1,
            struct.unpack("<I", struct.pack("<f", 1.5))[0],
            struct.unpack("<I", struct.pack("<f", 0.25))[0],
        )
        # primitive: triangle-list(0), strip(0), ccw(0), back(2), unclipped(0)
        struct.pack_into("<BBBBB3x", key, 152, 0, 0, 0, 2, 0)
        # multisample: count=1, mask=0xFFFFFFFF, a2c=0
        struct.pack_into("<IIB3x", key, 160, 1, 0xFFFFFFFF, 0)
        # vertex counts: 1 buffer, 1 attribute
        struct.pack_into("<II", key, 172, 1, 1)
        struct.pack_into("<IBB2x", key, 180, 16, 1, 1)
        struct.pack_into("<IBBBx", key, 244, 0, 31, 0, 0)

        return b"".join(
            [
                gpu_trace.encode_nop(),
                gpu_trace.encode_begin_frame(),
                gpu_trace.encode_clear_color(0.1, 0.2, 0.3, 1.0),
                gpu_trace.encode_create_buffer(1, 0x0068, 4096),
                gpu_trace.encode_write_buffer(1, 0, large_buf),
                gpu_trace.encode_create_shader_module(
                    2, gpu_trace.GpuShaderStage.Vertex, "@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }\n"
                ),
                gpu_trace.encode_create_shader_module(
                    3, gpu_trace.GpuShaderStage.Fragment, "hash:0x5555666677778888"
                ),
                gpu_trace.encode_create_render_pipeline(
                    4, 2, 3, 16, gpu_trace.GpuPrimitiveTopology.TriangleList
                ),
                gpu_trace.encode_create_texture(
                    5, 64, 64, 1, 1, gpu_trace.GpuTextureFormat.Rgba8Unorm, 0x16, gpu_trace.GpuTextureDimension.Dim2D
                ),
                gpu_trace.encode_write_texture(5, 64, 64, large_buf[:1024], bytes_per_row=256),
                gpu_trace.encode_create_sampler(6),
                gpu_trace.encode_create_bind_group(
                    7,
                    4,
                    0,
                    [
                        gpu_trace.BindGroupEntry(0, gpu_trace.GpuBindResourceType.Buffer, 1, 0, 256),
                        gpu_trace.BindGroupEntry(1, gpu_trace.GpuBindResourceType.TextureView, 5),
                        gpu_trace.BindGroupEntry(2, gpu_trace.GpuBindResourceType.Sampler, 6),
                    ],
                ),
                gpu_trace.encode_set_pipeline(4),
                gpu_trace.encode_set_bind_group(0, 7),
                gpu_trace.encode_set_vertex_buffer(0, 1, 0),
                gpu_trace.encode_set_index_buffer(1, gpu_trace.GpuIndexFormat.Uint32, 0),
                gpu_trace.encode_draw(3, 1, 0, 0),
                gpu_trace.encode_draw_indexed(6, 2, 0, -4, 0),
                gpu_trace.encode_create_compute_pipeline(8, 2, 0),
                gpu_trace.encode_set_compute_pipeline(8),
                gpu_trace.encode_dispatch_compute(4, 2, 1),
                # ABI v2 packets (opcodes 22..38)
                gpu_trace.encode_create_bind_group_layout(
                    10,
                    [(0, 0x3, 0, 0, 0, 1, 0, 64), (1, 0x2, 2, 0, 2, 0, 0, 0)],
                    content_id=0xCAFE,
                ),
                gpu_trace.encode_create_pipeline_layout(11, [10, 0], content_id=0xBEEF),
                gpu_trace.encode_create_render_pipeline2(12, 2, 3, 11, key),
                gpu_trace.encode_create_compute_pipeline2(13, 2, 11, cs_shader=0x9999, root_signature_id=7),
                gpu_trace.encode_create_texture2(14, 128, 128, 22, usage_flags=0x14, view_formats=[22, 23]),
                gpu_trace.encode_create_sampler2(15, (1, 1, 0), (1, 1, 1), 0, 4, 0.0, 16.0),
                gpu_trace.encode_create_bind_group2(
                    16,
                    10,
                    [(0, 0, 1, 0, 256), (1, 1, 14, 0, 0, gpu_trace.encode_texture_view_desc(22, 2, 0, 0, 1, 0, 1))],
                ),
                gpu_trace.encode_begin_render_pass(
                    [{"texture_id": gpu_trace.SWAPCHAIN_TEXTURE_ID, "load_op": 2, "store_op": 1, "clear_value": (0.0, 0.0, 0.0, 1.0)}],
                    {"texture_id": 14, "depth_load_op": 2, "depth_store_op": 1},
                ),
                gpu_trace.encode_set_viewport(0.0, 0.0, 1280.0, 720.0, 0.0, 1.0),
                gpu_trace.encode_set_scissor_rect(0, 0, 1280, 720),
                gpu_trace.encode_set_blend_constant(1.0, 0.5, 0.25, 1.0),
                gpu_trace.encode_set_stencil_reference(42),
                gpu_trace.encode_set_bind_group2(0, 16, [256]),
                gpu_trace.encode_set_bind_group2(1, 16, []),
                gpu_trace.encode_draw_indirect(1, 16),
                gpu_trace.encode_draw_indexed_indirect(1, 32),
                gpu_trace.encode_end_render_pass(),
                gpu_trace.encode_dispatch_indirect(1, 48),
                gpu_trace.encode_destroy_resource(7),
                gpu_trace.encode_packet(99, b"\x01\x02\x03\x04"),  # unknown opcode
                gpu_trace.encode_present(),
            ]
        )

    def test_summary_counts_match_unoptimized_fallback_across_all_opcodes(self) -> None:
        stream = self._build_full_opcode_stream()
        # Test decoding from memoryview directly.
        trace = gpu_trace.decode_stream(memoryview(stream))
        self.assertEqual(trace.consumed_bytes, len(stream))
        self.assertEqual(len(trace.diagnostics), 0)
        # Preamble Nop before BeginFrame forms frame 0; BeginFrame..Present forms frame 1.
        self.assertEqual(trace.frame_count, 2)
        self.assertFalse(trace.frames[0].has_begin_frame)
        self.assertTrue(trace.frames[1].has_begin_frame)
        self.assertTrue(trace.frames[1].complete)
        self.assertIsNotNone(trace._summary_counts)

        # Build an equivalent DecodedTrace with _summary_counts=None to exercise fallback sums.
        manual = gpu_trace.DecodedTrace(
            abi_version=trace.abi_version,
            total_bytes=trace.total_bytes,
            consumed_bytes=trace.consumed_bytes,
            packets=trace.packets,
            frames=trace.frames,
            opcode_histogram=trace.opcode_histogram,
            diagnostics=trace.diagnostics,
            strict=trace.strict,
            _shader_hash_refs=trace._shader_hash_refs,
            _summary_counts=None,
        )
        self.assertEqual(trace.to_dict(), manual.to_dict())
        self.assertEqual(trace.present_count, manual.present_count)

        # Verify shader hash ref was captured in single pass without double decode.
        self.assertTrue(
            any(h == "0x5555666677778888" for _idx, h in trace._shader_hash_refs),
            f"expected hash-only shader ref in {trace._shader_hash_refs!r}",
        )
        shader_summary = gpu_trace.summarize_shaders(trace)
        self.assertGreaterEqual(shader_summary["total_shaders"], 1)
        self.assertTrue(
            any(s.get("shader_hash") == "0x5555666677778888" for s in shader_summary["shaders"]),
            f"expected 0x5555666677778888 in {shader_summary['shaders']!r}",
        )

        # Verify WriteBuffer preview CRC32 matches bytes CRC32.
        wb_pkt = next(p for p in trace.packets if p.opcode == gpu_trace.GpuOpcode.WriteBuffer)
        expected_buf = bytes(range(256)) * 128
        self.assertEqual(wb_pkt.fields["crc32"], gpu_trace.crc32_hex(expected_buf))
        self.assertEqual(wb_pkt.fields["preview_hex"], expected_buf[:16].hex())
        self.assertTrue(wb_pkt.fields["truncated_preview"])

    def test_malformed_packets_and_timing_log_detection_parity(self) -> None:
        malformed_stream = b"".join(
            [
                gpu_trace.encode_packet(gpu_trace.GpuOpcode.Draw, b"\x00\x01"),  # short fixed
                gpu_trace.encode_packet(gpu_trace.GpuOpcode.Draw, b"\x00" * 20),  # trailing fixed
                gpu_trace.encode_packet(gpu_trace.GpuOpcode.EndRenderPass, b"\xAA\xBB"),  # trailing empty
                gpu_trace.encode_packet(gpu_trace.GpuOpcode.SetViewport, struct.pack("<ffffff", math.nan, 0.0, 1.0, 1.0, 0.0, 1.0)),
                gpu_trace.encode_packet(gpu_trace.GpuOpcode.SetBindGroup2, struct.pack("<IIII", 0, 1, 3, 0) + b"\x00" * 4),  # truncated dynamic offsets
                gpu_trace.encode_packet(gpu_trace.GpuOpcode.DrawIndirect, struct.pack("<IIQ", 1, 0, 6)),  # unaligned offset
                b"\x01\x02\x03",  # truncated header at EOF
            ]
        )
        trace = gpu_trace.decode_stream(malformed_stream, strict=True)
        codes = {d.code for d in trace.diagnostics}
        self.assertIn("payload_too_short", codes)
        self.assertIn("payload_size_mismatch", codes)
        self.assertIn("non_finite_float", codes)
        self.assertIn("variable_payload_truncated", codes)
        self.assertIn("unaligned_indirect_offset", codes)
        self.assertIn("truncated_header", codes)
        self.assertFalse(trace.ok)

        # Verify zero-copy _is_timing_log_input on memoryview/bytes.
        self.assertFalse(gpu_trace._is_timing_log_input(memoryview(self._build_full_opcode_stream())))
        self.assertTrue(gpu_trace._is_timing_log_input(memoryview(b"  \r\n  [{\"frame_ms\": 16.0}]")))
        self.assertTrue(gpu_trace._is_timing_log_input(b"\xef\xbb\xbf{\"frames\": []}"))
        self.assertTrue(gpu_trace._is_timing_log_input(b"   "))


class TestStageAndVerifyFastPathParity(unittest.TestCase):
    """Verify single-pass copy+hash staging, WGPK fast path, and bundle verification parity."""

    def test_single_pass_copy_hashes_inline_without_prehashing_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = base / "repo"
            (repo / "work").mkdir(parents=True)
            (repo / "web" / "dist").mkdir(parents=True)
            (repo / "local-data" / "shaders").mkdir(parents=True)

            program_dir = repo / "work" / "recomp_program"
            (program_dir / "main" / "image").mkdir(parents=True)
            pgim_bytes = b"PGIM" + struct.pack("<III", 1, 64, 64) + (b"\x42" * (128 * 1024))
            (program_dir / "main" / "image" / "guest.pgim").write_bytes(pgim_bytes)
            (program_dir / "program-manifest.json").write_text(
                json.dumps({"schema": "playgta6-recomp-program", "schema_version": 1, "modules": ["main"]}),
                encoding="utf-8",
            )

            wasm_dir = repo / "work" / "wasm_guest_dist"
            wasm_dir.mkdir(parents=True)
            rt_wasm_bytes = _build_large_section_wasm(
                code_payload_bytes=512 * 1024,
                data_payload_bytes=256 * 1024,
                debug_custom_bytes=128 * 1024,
            )
            (wasm_dir / "runtime.wasm").write_bytes(rt_wasm_bytes)
            (wasm_dir / "runtime.js").write_text("console.log('rt');\n", encoding="utf-8")
            side_bytes = b"\x00asm\x01\x00\x00\x00" + (b"\x00" * (256 * 1024))
            (wasm_dir / "guest_part_0.wasm").write_bytes(side_bytes)

            pack_bytes = _make_wgpk_pack(
                2,
                [
                    (0x0000000000000001, 1, b"@vertex fn vs() {}\n"),
                    (0x0000000000000002, 2, b"@fragment fn fs() {}\n"),
                    (0x0000000000000003, 3, b"@compute fn cs() {}\n"),
                ],
            )
            src_pack = repo / "work" / "splash.wgsl.pack"
            src_pack.write_bytes(pack_bytes)

            # On initial stage (all destinations missing), sha256_file should NEVER be called
            # because every file is hashed inline during the single streaming copy!
            with mock.patch.object(sbb, "sha256_file", wraps=sbb.sha256_file) as spy_hash:
                report = sbb.stage_browser_boot(
                    program_dir=program_dir,
                    wasm_dir=wasm_dir,
                    boot_dir=repo / "work" / "recomp_build",
                    web_dist=repo / "web" / "dist",
                    shader_pack=src_pack,
                    shaders_dir=repo / "local-data" / "shaders",
                    verify_staged=True,
                    repo_root=repo,
                )
                self.assertEqual(
                    spy_hash.call_count,
                    0,
                    f"expected 0 pre-hash reads on initial stage, got {spy_hash.call_count}",
                )

            self.assertTrue(report["ok"], f"stage failed: {report['errors']}")
            self.assertEqual(report["verification"]["status"], "pass")

            # Verify every reported SHA-256 matches exact file digest.
            by_rel = {a["rel_path"]: a["sha256"] for a in report["boot"]["artifacts"]}
            self.assertEqual(
                by_rel["main/image/guest.pgim"],
                hashlib.sha256(pgim_bytes).hexdigest(),
            )
            by_wasm = {f["name"]: f["sha256"] for f in report["wasm"]["files"]}
            self.assertEqual(
                by_wasm["runtime.wasm"],
                hashlib.sha256(rt_wasm_bytes).hexdigest(),
            )
            self.assertEqual(
                by_wasm["guest_part_0.wasm"],
                hashlib.sha256(side_bytes).hexdigest(),
            )
            self.assertEqual(
                report["shaders"]["pack"]["sha256"],
                hashlib.sha256(pack_bytes).hexdigest(),
            )

            # Verify verify_browser_boot_bundle passes without calling read_bytes() on runtime.wasm.
            orig_read_bytes = Path.read_bytes

            def guard_wasm_read_bytes(self_path: Path) -> bytes:
                if self_path.suffix == ".wasm":
                    raise AssertionError(f"unexpected full read_bytes() on {self_path.name}")
                return orig_read_bytes(self_path)

            with mock.patch.object(Path, "read_bytes", guard_wasm_read_bytes):
                verify_report = vbb.verify_browser_boot_bundle(
                    web_dist=repo / "web" / "dist",
                    boot_dir=repo / "work" / "recomp_build",
                    shaders_dir=repo / "local-data" / "shaders",
                    strict=True,
                    require_audio_ring=True,
                    require_input_state=True,
                    repo_root=repo,
                )
            self.assertTrue(verify_report["ok"], f"verify failed: {verify_report['errors']}")
            self.assertTrue(verify_report["wasm"]["runtime_wasm"]["has_audio_ring_export"])
            self.assertTrue(verify_report["wasm"]["runtime_wasm"]["has_input_state_export"])

    def test_plan_file_stage_fails_fast_on_non_file_dst_without_hashing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = base / "big.bin"
            src.write_bytes(b"payload")
            dst_dir = base / "not_a_file"
            dst_dir.mkdir()
            with mock.patch.object(sbb, "sha256_file", wraps=sbb.sha256_file) as spy_hash:
                with self.assertRaises(sbb.StageBrowserBootError):
                    sbb.plan_file_stage(src, dst_dir)
                self.assertEqual(spy_hash.call_count, 0)

    def test_wgpk_unsorted_and_overlapping_detection_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # Non-monotonic but non-overlapping v2 pack must pass.
            unsorted_ok = base / "unsorted.wgsl.pack"
            unsorted_ok.write_bytes(
                _make_wgpk_pack(
                    2,
                    [
                        (0x10, 1, b"vs_body_1"),
                        (0x20, 2, b"fs_body_22"),
                        (0x30, 3, b"cs_body_333"),
                    ],
                    reverse_payload_order=True,
                )
            )
            ok, summary, stages, errors, _warnings = sbb.validate_wgpk_pack(unsorted_ok)
            self.assertTrue(ok, f"expected unsorted non-overlapping v2 pack to pass: {errors}")
            self.assertTrue(summary["bounds_ok"])
            self.assertEqual(summary["overlapping_payloads"], 0)
            self.assertEqual(len(stages), 3)

            # Unsorted overlapping v2 pack must fail.
            overlap_pack = base / "overlap.wgsl.pack"
            data_start = 16 + 2 * 24
            raw = (
                struct.pack("<4sIII", b"WGPK", 2, 2, 0)
                + struct.pack("<QB3sIQ", 0x1, 1, b"\x00\x00\x00", 8, data_start + 4)
                + struct.pack("<QB3sIQ", 0x2, 2, b"\x00\x00\x00", 8, data_start)
                + b"0123456789ab"
            )
            overlap_pack.write_bytes(raw)
            ok2, summary2, _stages2, _errors2, _warnings2 = sbb.validate_wgpk_pack(overlap_pack)
            self.assertFalse(ok2)
            self.assertFalse(summary2["bounds_ok"])
            self.assertEqual(summary2["overlapping_payloads"], 1)

    def test_sanitize_cache_respects_dynamic_env_username_changes(self) -> None:
        with mock.patch.dict(os.environ, {"USERNAME": "DynamicTesterOne", "USER": "DynamicTesterOne"}):
            self.assertNotIn("DynamicTesterOne", sbb.sanitize_text("err for DynamicTesterOne"))
            self.assertNotIn("DynamicTesterOne", vbb.sanitize_text("err for DynamicTesterOne"))
            self.assertNotIn("DynamicTesterOne", cwe.sanitize_text("err for DynamicTesterOne"))
        with mock.patch.dict(os.environ, {"USERNAME": "DynamicTesterTwo", "USER": "DynamicTesterTwo"}):
            self.assertNotIn("DynamicTesterTwo", sbb.sanitize_text("err for DynamicTesterTwo"))
            self.assertNotIn("DynamicTesterTwo", vbb.sanitize_text("err for DynamicTesterTwo"))
            self.assertNotIn("DynamicTesterTwo", cwe.sanitize_text("err for DynamicTesterTwo"))


class TestCompareBootReportsStreamingParity(unittest.TestCase):
    """Verify streaming load_import_trace and single-pass trace_counts parity."""

    def test_load_import_trace_and_trace_counts_exact_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = Path(tmp) / "imports.txt"
            trace_path.write_bytes(
                b"# comment line\r\n"
                b"\r\n"
                b"1 100 kernel32!CreateFileW arg1 arg2\r\n"
                b"2 200 kernel32!Sleep 10\n"
                b"3 100 kernel32!CreateFileW arg3\n"
                b"4 100 d3d12!CreateDevice\n"
                b"5 200 kernel32!Sleep 20\n"
            )
            rows = cbr.load_import_trace(trace_path)
            self.assertEqual(len(rows), 5)
            overall, busiest = cbr.trace_counts(rows, limit=4)
            self.assertEqual(
                dict(overall),
                {"kernel32!CreateFileW": 2, "kernel32!Sleep": 1, "d3d12!CreateDevice": 1},
            )
            self.assertEqual(
                dict(busiest),
                {"kernel32!CreateFileW": 2, "d3d12!CreateDevice": 1},
            )

            empty_overall, empty_busiest = cbr.trace_counts(rows, limit=0)
            self.assertEqual(dict(empty_overall), {})
            self.assertEqual(dict(empty_busiest), {})


if __name__ == "__main__":
    unittest.main()
