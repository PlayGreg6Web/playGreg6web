#!/usr/bin/env python3
"""Focused unit tests for optimized paths and edge cases across:
  - tools/extract_dxil_corpus.py
  - tools/convert_dxil_corpus.py
  - tools/inspect_game_assets.py
  - tools/bench_range_server.py
  - tools/build_native_boot.py

All fixtures are strictly synthetic (zero copyrighted game files).
"""

from __future__ import annotations

import hashlib
import http.client
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mmap
import os
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Sequence
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_range_server as brs  # noqa: E402
import build_native_boot as nb  # noqa: E402
import extract_dxil_corpus as edc  # noqa: E402
import inspect_game_assets as iga  # noqa: E402
from tools import convert_dxil_corpus as cdc  # noqa: E402
from tests.test_extract_dxil_corpus import (  # noqa: E402
    build_dxbc_container,
    build_dxil_payload,
    build_full_dxil_container,
)
from tests.test_convert_dxil_corpus import RecordingRunner  # noqa: E402
from tests.test_build_native_boot import (  # noqa: E402
    FakeRunner,
    WASM_SHARD,
    fake_tools,
    make_module,
)


def _reference_retarget_ir(text: str, triple: str, cpu: str) -> str:
    """Reference line-by-line implementation of `build_native_boot.retarget_ir`."""
    swizzle = nb.WASM_SWIZZLE_CALL in text
    out: list[str] = []
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        if body.startswith("target datalayout = "):
            continue
        if swizzle and nb.WASM_SWIZZLE_CALL in body:
            if body.startswith("declare "):
                out.append(nb.NATIVE_SWIZZLE_IR)
            else:
                out.append(line.replace(nb.WASM_SWIZZLE_CALL, nb.NATIVE_SWIZZLE_CALL))
            continue
        comdat = nb._linkonce_global_with_comdat(body)
        if comdat is not None:
            out.append(comdat)
            continue
        if body.startswith("target triple = "):
            out.append(f'target triple = "{triple}"\n')
        elif body.startswith("attributes #0 = "):
            out.append(f'attributes #0 = {{ uwtable "target-cpu"="{cpu}" }}\n')
        else:
            out.append(line)
    return "".join(out)


class TestExtractDxilCorpusPerfAndEdgeCases(unittest.TestCase):
    def test_memoryview_and_bytearray_parse_matches_bytes_bit_exact(self) -> None:
        blob = build_full_dxil_container(shader_kind=5, sm_major=6, sm_minor=6)
        padded = b"\xaa" * 37 + blob + b"\xbb" * 19

        info_bytes = edc.parse_dxbc_container(blob)
        info_ba = edc.parse_dxbc_container(bytearray(blob))
        mv = memoryview(padded)[37 : 37 + len(blob)]
        try:
            info_mv = edc.parse_dxbc_container(mv)
            parsed = edc.try_parse_dxbc_at(memoryview(padded), 37)
        finally:
            mv.release()

        self.assertEqual(info_bytes, info_ba)
        self.assertEqual(info_bytes, info_mv)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed[0], info_bytes)
        self.assertEqual(parsed[1], blob)

    def test_false_positive_dxbc_headers_rejected_without_corrupting_real_hits(self) -> None:
        real_a = build_full_dxil_container(shader_kind=0, sm_major=6, sm_minor=5)
        real_b = build_full_dxil_container(shader_kind=1, sm_major=6, sm_minor=6)
        # Bogus DXBC headers claiming huge sizes or invalid chunk counts
        fake_huge = struct.pack("<4s16sHHII", b"DXBC", b"\x00" * 16, 1, 0, 200 * 1024 * 1024, 4)
        fake_bad_chunks = struct.pack("<4s16sHHII", b"DXBC", b"\x00" * 16, 1, 0, 128, 99)
        fake_unprintable = (
            struct.pack("<4s16sHHII", b"DXBC", b"\x00" * 16, 1, 0, 48, 1)
            + struct.pack("<I", 36)
            + struct.pack("<4sI", b"\x01\x02\x03\x04", 4)
            + b"\x00\x00\x00\x00"
        )
        payload = fake_huge + b"\x00" * 16 + real_a + fake_bad_chunks + fake_unprintable + real_b

        hits = edc.scan_bytes_for_dxbc(payload)
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0][1], real_a)
        self.assertEqual(hits[1][1], real_b)

    def test_mmap_and_chunked_fallback_produce_identical_results_and_respect_max_bytes(self) -> None:
        blob_a = build_full_dxil_container(shader_kind=5, sm_major=6, sm_minor=6)
        blob_b = build_full_dxil_container(shader_kind=13, sm_major=6, sm_minor=5)
        # Put blob_b at an offset past a small chunk boundary to test overlap handling
        data = b"\x11" * 128 + blob_a + b"\x22" * 2048 + blob_b + b"\x33" * 64

        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "bundle.bin"
            bin_path.write_bytes(data)

            res_mmap, hits_mmap = edc.scan_file_for_dxbc(bin_path, chunk_size=1024, overlap=512)
            with mock.patch.object(mmap, "mmap", side_effect=OSError("mmap disabled")):
                res_chunked, hits_chunked = edc.scan_file_for_dxbc(
                    bin_path, chunk_size=1024, overlap=512
                )

            self.assertEqual(res_mmap, res_chunked)
            self.assertEqual(len(hits_mmap), 2)
            self.assertEqual([b for _, b in hits_mmap], [blob_a, blob_b])
            self.assertEqual([b for _, b in hits_chunked], [blob_a, blob_b])

            # max_bytes cutting mid-way through blob_b should return only blob_a
            cutoff = 128 + len(blob_a) + 2048 + 40
            res_trunc_mm, hits_trunc_mm = edc.scan_file_for_dxbc(bin_path, max_bytes=cutoff)
            with mock.patch.object(mmap, "mmap", side_effect=OSError("mmap disabled")):
                res_trunc_ch, hits_trunc_ch = edc.scan_file_for_dxbc(bin_path, max_bytes=cutoff)

            self.assertEqual(res_trunc_mm, res_trunc_ch)
            self.assertTrue(res_trunc_mm.truncated)
            self.assertEqual(res_trunc_mm.bytes_scanned, cutoff)
            self.assertEqual(len(hits_trunc_mm), 1)
            self.assertEqual(hits_trunc_mm[0][1], blob_a)

            # Empty file edge case
            empty_path = Path(tmp) / "empty.bin"
            empty_path.write_bytes(b"")
            res_empty, hits_empty = edc.scan_file_for_dxbc(empty_path)
            self.assertEqual(res_empty.file_size, 0)
            self.assertEqual(res_empty.bytes_scanned, 0)
            self.assertEqual(hits_empty, [])

    def test_extract_corpus_overwrites_corrupted_existing_blob_and_refreshes_username_cache(self) -> None:
        blob = build_full_dxil_container(shader_kind=0, sm_major=6, sm_minor=6)
        info = edc.parse_dxbc_container(blob)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            out = root / "out"
            src.mkdir()
            out.mkdir()
            (src / "a.bin").write_bytes(blob + blob)
            # Pre-plant a corrupted file with the exact corpus filename (wrong length)
            target_file = out / info.corpus_filename()
            target_file.write_bytes(b"corrupt")

            report = edc.extract_corpus(src, out_dir=out, inspect_only=False)
            self.assertEqual(report.containers_found, 2)
            self.assertEqual(report.containers_unique, 1)
            self.assertEqual(report.containers_deduplicated, 1)
            self.assertEqual(report.containers_written, 1)
            self.assertEqual(target_file.read_bytes(), blob)

        # Cached username scrubber must immediately pick up env changes
        with mock.patch.dict(os.environ, {"USERNAME": "TempPerfUserA"}):
            self.assertEqual(edc._scrub_sensitive_text("owner=TempPerfUserA"), "owner=<user>")
        with mock.patch.dict(os.environ, {"USERNAME": "TempPerfUserB"}):
            self.assertEqual(edc._scrub_sensitive_text("owner=TempPerfUserB"), "owner=<user>")


class TestConvertDxilCorpusPerfAndEdgeCases(unittest.TestCase):
    def test_parallel_duplicate_blobs_convert_once_without_cache_race(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            out_dir = root / "out"
            repo = root / "repo"
            (repo / "target" / "release").mkdir(parents=True)
            (repo / "target" / "release" / "playgta6-shaders").write_bytes(b"fake")
            corpus.mkdir()
            # 4 distinct files containing identical bytes (same SHA-256 digest)
            shared_blob = b"DXBC" + b"\x55" * 128
            for i in range(4):
                (corpus / f"dup_{i}.dxil").write_bytes(shared_blob)

            base_runner = RecordingRunner()
            runner_lock = threading.Lock()
            dxil_invocations = 0

            def slow_runner(argv: list[str], **kwargs: Any) -> cdc.CommandResult:
                nonlocal dxil_invocations
                if "-o" in argv:
                    with runner_lock:
                        dxil_invocations += 1
                    time.sleep(0.05)
                return base_runner(argv, **kwargs)

            which_map = {
                "dxil-spirv": "/opt/dxil-spirv",
                "dxil-spirv.exe": "/opt/dxil-spirv",
            }
            report = cdc.convert_corpus(
                corpus,
                out_dir,
                jobs=4,
                repo_root=repo,
                which_fn=lambda name: which_map.get(name),
                command_runner=slow_runner,
            )

            self.assertEqual(report.discovered, 4)
            self.assertEqual(report.failed, 0)
            self.assertEqual(report.converted, 1)
            self.assertEqual(report.cached_count, 3)
            self.assertEqual(dxil_invocations, 1)

    def test_s10_manifest_filename_field_and_artifact_ordering_and_sanitization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            corpus.mkdir()
            blob_name = "0123456789abcdef_cs_sm6_6.dxbc"
            (corpus / blob_name).write_bytes(b"DXBCtest")
            (corpus / cdc.CORPUS_MANIFEST_NAME).write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "blobs": [{"filename": blob_name, "sha256": "aa" * 32}],
                    }
                ),
                encoding="utf-8",
            )
            discovered = cdc.discover_corpus(corpus)
            self.assertEqual(len(discovered), 1)
            self.assertEqual(discovered[0].source, "manifest")
            self.assertEqual(discovered[0].sha256, "aa" * 32)

            # Verify _collect_artifacts preserves canonical ordering via os.scandir
            cache_dir = root / "cache_entry"
            cache_dir.mkdir()
            for fname in (
                "z_shader.wgsl",
                "a_shader.wgsl",
                cdc.LAYOUT_MANIFEST_NAME,
                cdc.SPV_FILE_NAME,
                cdc.PACK_FILE_NAME,
                cdc.REFLECTION_MANIFEST_NAME,
                cdc.SHADER_INDEX_NAME,
                "ignore.txt",
            ):
                (cache_dir / fname).write_text("x", encoding="utf-8")
            self.assertEqual(
                cdc._collect_artifacts(cache_dir),
                [
                    cdc.SPV_FILE_NAME,
                    cdc.PACK_FILE_NAME,
                    cdc.SHADER_INDEX_NAME,
                    cdc.REFLECTION_MANIFEST_NAME,
                    cdc.LAYOUT_MANIFEST_NAME,
                    "a_shader.wgsl",
                    "z_shader.wgsl",
                ],
            )

        # Control bytes + non-ASCII preservation + dynamic username cache invalidation
        self.assertEqual(cdc.sanitize_message("a\x00\x01\r\tb\x7fc"), "a b c")
        self.assertEqual(cdc.sanitize_message("caf\u00e9\x00ok"), "caf\u00e9 ok")
        with mock.patch.dict(os.environ, {"USERNAME": "ConvUserOne"}):
            self.assertEqual(cdc.scrub_sensitive_text("hi ConvUserOne!"), "hi <user>!")
        with mock.patch.dict(os.environ, {"USERNAME": "ConvUserTwo"}):
            self.assertEqual(cdc.scrub_sensitive_text("hi ConvUserTwo!"), "hi <user>!")


class TestInspectGameAssetsPerfAndEdgeCases(unittest.TestCase):
    def test_header_probe_reads_only_header_bytes_unbuffered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1 MiB synthetic RPF archive
            big_rpf = root / "huge_archive.rpf"
            big_rpf.write_bytes(b"RPF9" + b"\x00" * (1024 * 1024 - 4))

            read_sizes: list[int] = []
            bufferings: list[Any] = []
            orig_open = Path.open

            def spy_open(path_self: Path, mode: str = "r", buffering: int = -1, *args: Any, **kwargs: Any):
                fh = orig_open(path_self, mode, buffering, *args, **kwargs)
                if path_self == big_rpf:
                    bufferings.append(buffering)
                    orig_read = fh.read

                    def spy_read(size: int = -1) -> bytes:
                        read_sizes.append(size)
                        return orig_read(size)

                    fh.read = spy_read  # type: ignore[method-assign]
                return fh

            with mock.patch.object(Path, "open", spy_open):
                probe = iga._probe_file_completeness(big_rpf, known_size=1024 * 1024)

            self.assertTrue(probe["complete"])
            self.assertEqual(probe["headerFormat"], "rpf")
            self.assertEqual(probe["sizeBytes"], 1024 * 1024)
            self.assertEqual(bufferings, [0])
            self.assertEqual(read_sizes, [iga.HEADER_PROBE_BYTES])

            # Boundary test: non-zero byte at offset HEADER_PROBE_BYTES - 1 vs HEADER_PROBE_BYTES
            edge_ok = root / "edge_ok.rpf"
            edge_ok.write_bytes(b"\x00" * (iga.HEADER_PROBE_BYTES - 1) + b"\x01" + b"\x00" * 1024)
            self.assertEqual(iga._probe_file_completeness(edge_ok)["status"], "ok")

            edge_zero = root / "edge_zero.rpf"
            edge_zero.write_bytes(b"\x00" * iga.HEADER_PROBE_BYTES + b"\x01" + b"\x00" * 1024)
            self.assertEqual(iga._probe_file_completeness(edge_zero)["status"], "incomplete_zero_header")

    def test_scandir_reversed_order_produces_identical_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            game_dir = Path(tmp) / "pkg"
            (game_dir / "Data" / "B").mkdir(parents=True)
            (game_dir / "Data" / "A").mkdir(parents=True)
            (game_dir / "MicrosoftGame.Config").write_text(
                '<Game configVersion="1"><Identity Name="T" Publisher="P" Version="1.0" /></Game>',
                encoding="utf-8",
            )
            (game_dir / "b.dll").write_bytes(b"MZ" + b"\x01" * 64)
            (game_dir / "a.dll").write_bytes(b"MZ" + b"\x02" * 64)
            (game_dir / "Data" / "B" / "one.rpf").write_bytes(b"RPF9" + b"\x01" * 128)
            (game_dir / "Data" / "A" / "two.rpf").write_bytes(b"RPF9" + b"\x02" * 128)

            normal = iga.inspect_game_directory(game_dir)

            orig_scandir = os.scandir

            class _ReversedScandir:
                def __init__(self, path: Any) -> None:
                    self._cm = orig_scandir(path)

                def __enter__(self):
                    entries = list(self._cm.__enter__())
                    entries.reverse()
                    return iter(entries)

                def __exit__(self, *exc: Any):
                    return self._cm.__exit__(*exc)

            with mock.patch.object(os, "scandir", _ReversedScandir):
                reversed_report = iga.inspect_game_directory(game_dir)

            self.assertEqual(json.dumps(normal, indent=2), json.dumps(reversed_report, indent=2))


class TestBenchRangeServerPerfAndEdgeCases(unittest.TestCase):
    def test_drain_response_multi_chunk_zero_body_and_chunked_encoding(self) -> None:
        payload = bytes(range(256)) * 2048  # 512 KiB (> 64 KiB scratch buffer)

        class _MixedHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return None

            def do_GET(self) -> None:
                if self.path == "/fixed":
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Cross-Origin-Opener-Policy", "same-origin")
                    self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
                    self.send_header("Cross-Origin-Resource-Policy", "same-origin")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes 0-{len(payload)-1}/{len(payload)}")
                    self.send_header("ETag", '"test-etag"')
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif self.path == "/empty":
                    self.send_response(HTTPStatus.PRECONDITION_FAILED)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                elif self.path == "/chunked":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for chunk in (b"hello ", b"world!"):
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                    self.wfile.write(b"0\r\n\r\n")

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MixedHandler)
        httpd.daemon_threads = True
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()

        scratch = bytearray(64 * 1024)
        mv = memoryview(scratch)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        try:
            # 1) Multi-chunk fixed body over persistent keep-alive socket
            conn.request("GET", "/fixed")
            resp1 = conn.getresponse()
            n1 = brs._drain_response(resp1, mv)
            hdrs_ok, etag, content_range = brs._inspect_response_headers(resp1)
            self.assertEqual(n1, len(payload))
            self.assertTrue(hdrs_ok)
            self.assertEqual(etag, '"test-etag"')
            self.assertEqual(content_range, f"bytes 0-{len(payload)-1}/{len(payload)}")

            # 2) Zero-length response on same keep-alive socket
            conn.request("GET", "/empty")
            resp2 = conn.getresponse()
            n2 = brs._drain_response(resp2, mv)
            self.assertEqual(n2, 0)

            # 3) Chunked response on same keep-alive socket
            conn.request("GET", "/chunked")
            resp3 = conn.getresponse()
            n3 = brs._drain_response(resp3, mv)
            self.assertEqual(n3, len(b"hello world!"))
        finally:
            mv.release()
            conn.close()
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=3.0)

    def test_single_concurrency_benchmark_and_module_cache(self) -> None:
        mod1 = brs.load_serve_local_module(REPO_ROOT)
        mod2 = brs.load_serve_local_module(REPO_ROOT)
        self.assertIs(mod1, mod2)

        res = brs.run_self_test(
            file_bytes=64 * 1024,
            chunk_bytes=8 * 1024,
            num_requests=8,
            concurrency=1,
            seed=42,
        )
        self.assertEqual(res.successful_requests, 8)
        self.assertEqual(res.failed_requests, 0)
        self.assertEqual(res.total_bytes_transferred, 64 * 1024)
        self.assertTrue(res.coop_coep_valid)


class TestBuildNativeBootPerfAndEdgeCases(unittest.TestCase):
    def test_retarget_ir_matches_reference_byte_for_byte(self) -> None:
        body_lines = "\n".join(
            f"  %v{i} = add i64 %v{i-1}, {i}" for i in range(1, 500)
        )
        samples = [
            WASM_SHARD,
            WASM_SHARD.replace("\n", "\r\n"),
            WASM_SHARD.rstrip("\n"),  # no trailing newline
            (
                'target datalayout = "e-m:e-p:64:64"\n'
                'target triple = "wasm64-unknown-unknown"\n'
                "@g1 = linkonce_odr hidden global i32 0, align 4\n"
                "@g2 = linkonce_odr global i64 1\n"
                "@g3 = linkonce_odr global i32 0, comdat, align 4\n"
                "@regular = internal global i32 0, align 4\n"
                "declare <16 x i8> @llvm.wasm.swizzle(<16 x i8>, <16 x i8>)\n"
                "define void @f(ptr %s) #0 {\n"
                f"{body_lines}\n"
                "  %x = call <16 x i8> @llvm.wasm.swizzle(<16 x i8> %a, <16 x i8> %b)\n"
                "  ret void\n"
                "}\n"
                'attributes #0 = { "target-features"="+simd128" }\n'
            ),
        ]
        # Also test CRLF variant of the full sample
        samples.append(samples[-1].replace("\n", "\r\n"))

        for idx, sample in enumerate(samples):
            with self.subTest(sample=idx):
                expected = _reference_retarget_ir(sample, "x86_64-pc-windows-msvc", "znver4")
                actual = nb.retarget_ir(sample, "x86_64-pc-windows-msvc", "znver4")
                self.assertEqual(actual, expected)
                # Idempotent on second application
                self.assertEqual(
                    nb.retarget_ir(actual, "x86_64-pc-windows-msvc", "znver4"),
                    actual,
                )

    def test_find_llvm_tools_avoids_rustc_subprocess_when_bin_or_env_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            llvm_dir = fake_tools(Path(tmp))
            runner = FakeRunner()

            with mock.patch.object(nb.subprocess, "run", side_effect=AssertionError("rustc should not run")):
                tools = nb.find_llvm_tools(llvm_dir, runner)
                self.assertEqual(tools.opt.parent, llvm_dir)
                self.assertEqual(tools.version, "LLVM version 99.0.0-test")

                with mock.patch.dict(os.environ, {"PLAYGTA6_LLVM_BIN": str(llvm_dir)}):
                    tools_env = nb.find_llvm_tools(None, runner)
                    self.assertEqual(tools_env.opt.parent, llvm_dir)

    def test_compile_unit_reads_ir_once_when_manifest_hash_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ll_path = root / "shard-00000.ll"
            ll_path.write_text(WASM_SHARD, encoding="utf-8")
            unit = nb.Unit(name="shard-00000", ll=ll_path, manifest_hash=None)
            runner = FakeRunner()
            tools = nb.find_llvm_tools(fake_tools(root), runner)
            cfg = nb.CompileConfig(
                triple="x86_64-pc-windows-msvc",
                cpu="x86-64-v3",
                opt_level="t",
                cache_dir=root / "cache",
                log_dir=root / "logs",
                tools=tools,
            )
            cfg.cache_dir.mkdir()

            orig_read = nb._read
            read_count = 0

            def counting_read(path: Path) -> bytes:
                nonlocal read_count
                if path == ll_path:
                    read_count += 1
                return orig_read(path)

            with mock.patch.object(nb, "_read", counting_read):
                res = nb.compile_unit(unit, cfg, runner)

            self.assertIsNone(res.error)
            self.assertFalse(res.cached)
            self.assertEqual(read_count, 1)
            self.assertEqual(res.obj_bytes, len(b"OBJ" * 10))

    def test_build_info_uses_single_git_call_and_handles_clean_dirty_and_initial(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = nb.module_inputs(nb.load_module(make_module(root, shards=1)))

            calls: list[tuple[str, ...]] = []

            def fake_git_clean(_repo: Path, *args: str) -> str | None:
                calls.append(args)
                return "# branch.oid " + "a" * 40 + "\n# branch.head main\n"

            with mock.patch.object(nb, "_git", fake_git_clean):
                info = nb.build_info(REPO_ROOT, inputs, debug_info=False, native_executor=False)
            self.assertEqual(len(calls), 1)
            self.assertEqual(info["source_commit"], "a" * 40)
            self.assertFalse(info["dirty"])

            calls.clear()

            def fake_git_dirty(_repo: Path, *args: str) -> str | None:
                calls.append(args)
                return "# branch.oid " + "b" * 40 + "\n# branch.head main\n1 .M N... 100644 100644 100644 x x foo.py\n"

            with mock.patch.object(nb, "_git", fake_git_dirty):
                info_dirty = nb.build_info(REPO_ROOT, inputs, debug_info=False, native_executor=True)
            self.assertEqual(len(calls), 1)
            self.assertEqual(info_dirty["source_commit"], "b" * 40)
            self.assertTrue(info_dirty["dirty"])

            def fake_git_initial(_repo: Path, *args: str) -> str | None:
                return "# branch.oid (initial)\n# branch.head main\n"

            with mock.patch.object(nb, "_git", fake_git_initial):
                info_init = nb.build_info(REPO_ROOT, inputs, debug_info=False, native_executor=False)
            self.assertIsNone(info_init["source_commit"])
            self.assertIsNone(info_init["dirty"])

    def test_recomp_hash_single_read_and_cmake_paths_match_resolve(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_module(root, shards=1, target="native:x86_64-pc-windows-msvc", name="mod_a")
            prog = root / "out"
            (prog / "pg6_program.cpp").write_text("// desc\n", encoding="utf-8")
            prog_manifest = prog / nb.PROGRAM_MANIFEST_FILE
            prog_bytes = json.dumps(
                {
                    "schema": "playgta6-recomp-program",
                    "schema_version": 1,
                    "modules": [{"module": "mod_a"}],
                }
            ).encode("utf-8")
            prog_manifest.write_bytes(prog_bytes)

            inputs = nb.load_inputs(prog)
            expected = hashlib.sha256(
                prog_bytes + (prog / "mod_a" / nb.MANIFEST_FILE).read_bytes()
            ).hexdigest()[:16]
            self.assertEqual(nb.recomp_hash(inputs), expected)

            # _cmake_paths must match Path.resolve().as_posix() identically
            cache = root / "cache"
            cache.mkdir()
            objs = [cache / f"{i:064x}.obj" for i in range(5)]
            self.assertEqual(
                nb._cmake_paths(objs),
                [o.resolve().as_posix() for o in objs],
            )


if __name__ == "__main__":
    unittest.main()
