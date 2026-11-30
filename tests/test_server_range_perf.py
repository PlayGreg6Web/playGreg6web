"""Comprehensive tests for high-throughput 8-lane HTTP/1.1 Range streaming & cache fast-paths.

Covers:
- Concurrent 8-thread HTTP/1.1 keep-alive `206 Partial Content` Range reads on the same file
  returning 100% bit-exact bytes (zero cross-thread seek corruption) with socket reuse.
- Per-FD sequential cursor tracking skipping redundant `os.lseek()` syscalls on non-pread OSes.
- `TCP_NODELAY` and `SO_SNDBUF` configuration on live sockets plus `OSError` resilience on
  mock/non-TCP sockets during `PlayGta6Handler.setup()`.
- Bounded handle-pool LRU eviction, global FD budget, `mtime_ns`/`st_size` invalidation,
  `ETag`/`If-Range`/`416`/`304`/`HEAD`/error `Content-Length` parity, COOP/COEP/CORP invariants,
  and clean handle closure on `server.server_close()` (including Windows temp-dir deletion).
- `server/range_stream_cache.py` unit tests (`FastHTTPHeaders`, `parse_http_headers_fast`
  including obs-fold fallback and 431 DoS caps, `StatMetadataCache`, `ResolvedPathCache`,
  and abrupt client disconnect cleanup).
"""

from __future__ import annotations

import concurrent.futures
import errno
import hashlib
import http.client
import io
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "server"))

import range_stream_cache  # noqa: E402
import serve_local  # noqa: E402


def _make_page_tagged_payload(size: int, seed: int = 0) -> bytes:
    """Build deterministic bytes where every 4 KiB page encodes its unique index + seed."""
    buf = bytearray(size)
    page = 4096
    for offset in range(0, size, page):
        end = min(offset + page, size)
        tag = (((offset // page) ^ (seed * 0x9E3779B1)) & 0xFFFFFFFF).to_bytes(4, "little")
        chunk_len = end - offset
        buf[offset:end] = (tag * ((chunk_len // 4) + 1))[:chunk_len]
    return bytes(buf)


class TestRangeStreamCacheUnit(unittest.TestCase):
    """Focused unit tests for `server/range_stream_cache.py`."""

    def test_fast_http_headers_case_insensitive_and_multi_value(self) -> None:
        hdrs = range_stream_cache.FastHTTPHeaders()
        hdrs.add("Host", "127.0.0.1:8000")
        hdrs.add("Range", "bytes=0-65535")
        hdrs.add("If-Match", '"aaa"')
        hdrs.add("if-match", '"bbb"')

        self.assertEqual(hdrs.get("host"), "127.0.0.1:8000")
        self.assertEqual(hdrs["RANGE"], "bytes=0-65535")
        self.assertIsNone(hdrs["Missing-Header"])
        self.assertEqual(hdrs.get("Missing-Header", "fallback"), "fallback")
        self.assertIn("Host", hdrs)
        self.assertNotIn("X-Nope", hdrs)
        self.assertEqual(hdrs.get("If-Match"), '"aaa"')
        self.assertEqual(hdrs.get_all("IF-MATCH"), ['"aaa"', '"bbb"'])
        self.assertEqual(hdrs.get_combined("If-Match"), '"aaa", "bbb"')
        self.assertEqual(hdrs.get_combined("Range"), "bytes=0-65535")
        self.assertIsNone(hdrs.get_combined("Non-Existent"))
        self.assertEqual(len(hdrs), 4)
        self.assertEqual(hdrs.keys(), ["Host", "Range", "If-Match", "if-match"])

    def test_parse_http_headers_fast_standard_obs_fold_and_dos_caps(self) -> None:
        raw = (
            b"Host: 127.0.0.1:8000\r\n"
            b"Range: bytes=65536-131071\r\n"
            b"Connection: keep-alive\r\n"
            b"\r\n"
        )
        parsed = range_stream_cache.parse_http_headers_fast(io.BytesIO(raw))
        self.assertIsInstance(parsed, range_stream_cache.FastHTTPHeaders)
        self.assertEqual(parsed.get("Host"), "127.0.0.1:8000")
        self.assertEqual(parsed.get("Range"), "bytes=65536-131071")
        self.assertEqual(parsed.get("Connection"), "keep-alive")

        # Obs-fold continuation line cleanly falls back to stdlib HTTPMessage parser.
        obs_raw = b"Host: 127.0.0.1\r\nX-Folded: part1\r\n part2\r\nRange: bytes=0-15\r\n\r\n"
        parsed_obs = range_stream_cache.parse_http_headers_fast(io.BytesIO(obs_raw))
        self.assertIsInstance(parsed_obs, http.client.HTTPMessage)
        self.assertEqual(parsed_obs.get("Range"), "bytes=0-15")
        self.assertIn("part1", parsed_obs.get("X-Folded", ""))

        # Overlong header line raises http.client.LineTooLong.
        too_long = b"X-Big: " + (b"a" * (range_stream_cache._MAX_HEADER_LINE + 16)) + b"\r\n\r\n"
        with self.assertRaises(http.client.LineTooLong):
            range_stream_cache.parse_http_headers_fast(io.BytesIO(too_long))

        # Excessive header count raises http.client.HTTPException.
        too_many = b"".join(
            f"X-H-{i}: v\r\n".encode("ascii") for i in range(range_stream_cache._MAX_HEADERS + 5)
        ) + b"\r\n"
        with self.assertRaises(http.client.HTTPException):
            range_stream_cache.parse_http_headers_fast(io.BytesIO(too_many))

    def test_stat_metadata_cache_bounded_lru_and_parity(self) -> None:
        meta_cache = range_stream_cache.StatMetadataCache(max_entries=2)
        with tempfile.TemporaryDirectory() as td:
            files = []
            for idx in range(3):
                p = Path(td) / f"f{idx}.rpf"
                p.write_bytes(b"A" * (100 + idx))
                files.append(p)
            for p in files:
                st = p.stat()
                etag, lm = meta_cache.get_etag_and_last_modified(st)
                self.assertEqual(etag, serve_local.compute_etag(st))
                self.assertTrue(lm.endswith("GMT"))
            self.assertEqual(len(meta_cache), 2)
            meta_cache.clear()
            self.assertEqual(len(meta_cache), 0)

    def test_resolved_path_cache_tracks_cacheability_and_lru_bounds(self) -> None:
        rpc = range_stream_cache.ResolvedPathCache(max_entries=2)
        p1 = Path("/virtual/a.rpf")
        p2 = Path("/virtual/b.html")
        p3 = Path("/virtual/c.wgsl.pack")
        rpc.put(("data", "a.rpf"), p1, str(p1), "application/octet-stream")
        rpc.put(("web", "b.html"), p2, str(p2), "text/html")
        entry1 = rpc.get_entry(("data", "a.rpf"))
        self.assertIsNotNone(entry1)
        assert entry1 is not None
        self.assertTrue(entry1[3])
        entry2 = rpc.get_entry(("web", "b.html"))
        assert entry2 is not None
        self.assertFalse(entry2[3])

        # Inserting a 3rd key evicts LRU ("data", "a.rpf") because ("web", "b.html") was read last.
        rpc.put(("shaders", "c.wgsl.pack"), p3, str(p3), "application/octet-stream")
        self.assertEqual(len(rpc), 2)
        self.assertIsNone(rpc.get_entry(("data", "a.rpf")))
        self.assertIsNotNone(rpc.get_entry(("shaders", "c.wgsl.pack")))

    def test_configure_socket_low_latency_ignores_oserror_on_mock_socket(self) -> None:
        calls: list[tuple[int, int, int]] = []

        class _FailingMockSocket:
            def setsockopt(self, level: int, optname: int, value: int) -> None:
                calls.append((level, optname, value))
                raise OSError(errno.ENOPROTOOPT, "mock socket option unsupported")

            def settimeout(self, timeout: float | None) -> None:
                raise OSError(errno.EINVAL, "mock settimeout unsupported")

            def makefile(self, mode: str, buffering: int = -1):
                return io.BytesIO()

        sock = _FailingMockSocket()
        # Direct helper must swallow OSError cleanly.
        range_stream_cache.configure_socket_low_latency(sock, enable_nodelay=True, sndbuf_bytes=512 * 1024)
        self.assertEqual(
            calls,
            [
                (socket.IPPROTO_TCP, socket.TCP_NODELAY, 1),
                (socket.SOL_SOCKET, socket.SO_SNDBUF, 512 * 1024),
            ],
        )

        # PlayGta6Handler.setup() must also succeed cleanly on a mock socket whose setsockopt raises OSError.
        handler = object.__new__(serve_local.PlayGta6Handler)
        handler.request = sock
        handler.timeout = 5.0
        handler.rbufsize = -1
        handler.wbufsize = 0
        handler.disable_nagle_algorithm = True
        handler.setup()
        self.assertIs(handler.connection, sock)
        self.assertIsNotNone(handler.rfile)
        self.assertIsNotNone(handler.wfile)

    def test_sequential_range_reads_reuse_fd_cursor_and_skip_redundant_lseek(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "seq_cursor.rpf"
            payload = _make_page_tagged_payload(256 * 1024, seed=7)
            target.write_bytes(payload)
            st = target.stat()

            with mock.patch.object(serve_local, "_HAS_PREAD", False):
                cache = serve_local.ReadOnlyFileHandleCache(
                    max_entries=4,
                    max_concurrent_fds_per_file=4,
                )
                lseek_calls = 0
                orig_lseek = os.lseek

                def _counting_lseek(fd: int, pos: int, how: int) -> int:
                    nonlocal lseek_calls
                    lseek_calls += 1
                    return orig_lseek(fd, pos, how)

                try:
                    entry = cache.acquire(target, st)
                    self.assertIsNotNone(entry)
                    assert entry is not None
                    buf = bytearray(65536)
                    mv = memoryview(buf)
                    with mock.patch.object(os, "lseek", side_effect=_counting_lseek):
                        # Four contiguous 64 KiB reads starting at 0: FD starts at offset 0,
                        # so sequential readinto_at calls should require ZERO os.lseek() calls!
                        for idx in range(4):
                            offset = idx * 65536
                            with entry.borrow_fd(hint_offset=offset) as reader:
                                n = reader.readinto_at(offset, mv)
                            self.assertEqual(n, 65536)
                            self.assertEqual(bytes(buf), payload[offset : offset + 65536])
                        self.assertEqual(
                            lseek_calls,
                            0,
                            f"Expected 0 lseek calls for sequential cursor-tracked reads, got {lseek_calls}",
                        )
                        # Non-sequential jump back to offset 4096 triggers exactly 1 lseek.
                        with entry.borrow_fd(hint_offset=4096) as reader:
                            n = reader.readinto_at(4096, mv[:4096])
                        self.assertEqual(n, 4096)
                        self.assertEqual(bytes(buf[:4096]), payload[4096:8192])
                        self.assertEqual(lseek_calls, 1)
                    cache.release(entry)
                finally:
                    cache.close_all()
                self.assertEqual(cache.stats()["open_handles"], 0)


class TestServerRangePerfIntegration(unittest.TestCase):
    """End-to-end HTTP/1.1 8-lane Range streaming, socket tuning, and lifecycle tests."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.web_root = self.base / "web"
        self.data_root = self.base / "data"
        self.web_root.mkdir()
        self.data_root.mkdir()
        (self.web_root / "index.html").write_text("<h1>ok</h1>", encoding="utf-8")

        self.archive_size = 2 * 1024 * 1024  # 2 MiB
        self.archive_bytes = _make_page_tagged_payload(self.archive_size, seed=42)
        self.archive_path = self.data_root / "world_stream.rpf"
        self.archive_path.write_bytes(self.archive_bytes)

        self.video_size = 1 * 1024 * 1024  # 1 MiB
        self.video_bytes = _make_page_tagged_payload(self.video_size, seed=99)
        self.video_path = self.data_root / "intro.bk2"
        self.video_path.write_bytes(self.video_bytes)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _assert_coop_coep(self, headers: dict[str, str]) -> None:
        self.assertEqual(headers.get("Cross-Origin-Opener-Policy"), "same-origin")
        self.assertEqual(headers.get("Cross-Origin-Embedder-Policy"), "require-corp")
        self.assertEqual(headers.get("Cross-Origin-Resource-Policy"), "same-origin")
        self.assertEqual(headers.get("Accept-Ranges"), "bytes")

    def test_concurrent_8_thread_keep_alive_same_file_bit_exact_and_nodelay(self) -> None:
        observed_nodelay: list[int] = []
        observed_sndbuf: list[int] = []
        sock_lock = threading.Lock()
        orig_setup = serve_local.PlayGta6Handler.setup

        def _spy_setup(handler_self) -> None:
            orig_setup(handler_self)
            conn = handler_self.connection
            nd = conn.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY)
            sb = conn.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
            with sock_lock:
                observed_nodelay.append(nd)
                observed_sndbuf.append(sb)

        with mock.patch.object(serve_local.PlayGta6Handler, "setup", _spy_setup):
            httpd = serve_local.create_server(
                "127.0.0.1",
                0,
                self.web_root,
                self.data_root,
                max_concurrent_fds_per_file=8,
                quiet=True,
            )
            self.assertGreaterEqual(httpd.request_queue_size, 128)
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                lanes = 8
                reqs_per_lane = 24
                barrier = threading.Barrier(lanes, timeout=10.0)
                expected_etag = serve_local.compute_etag(self.archive_path.stat())

                def lane_worker(lane: int) -> int:
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
                    first_sock = None
                    try:
                        barrier.wait()
                        for step in range(reqs_per_lane):
                            # Mix 64 KiB probes and 384 KiB multi-chunk reads on the EXACT SAME file.
                            span = 65536 if (step % 2 == 0) else (384 * 1024)
                            start = ((lane * 98304) + (step * 32768)) % (self.archive_size - span)
                            end = start + span - 1
                            conn.request(
                                "GET",
                                "/data/world_stream.rpf",
                                headers={
                                    "Range": f"bytes={start}-{end}",
                                    "If-Range": expected_etag,
                                },
                            )
                            resp = conn.getresponse()
                            body = resp.read()
                            hdrs = dict(resp.getheaders())
                            self.assertEqual(resp.status, 206)
                            self.assertFalse(resp.will_close)
                            self._assert_coop_coep(hdrs)
                            self.assertEqual(hdrs.get("ETag"), expected_etag)
                            self.assertEqual(hdrs.get("Content-Length"), str(span))
                            self.assertEqual(
                                hdrs.get("Content-Range"),
                                f"bytes {start}-{end}/{self.archive_size}",
                            )
                            expected = self.archive_bytes[start : end + 1]
                            self.assertEqual(len(body), span)
                            self.assertEqual(
                                hashlib.sha256(body).hexdigest(),
                                hashlib.sha256(expected).hexdigest(),
                            )
                            if first_sock is None:
                                first_sock = conn.sock
                            else:
                                self.assertIs(conn.sock, first_sock)
                        return reqs_per_lane
                    finally:
                        conn.close()

                with concurrent.futures.ThreadPoolExecutor(max_workers=lanes) as pool:
                    counts = list(pool.map(lane_worker, range(lanes)))
                self.assertEqual(sum(counts), lanes * reqs_per_lane)

                self.assertEqual(len(observed_nodelay), lanes)
                for nd in observed_nodelay:
                    self.assertNotEqual(nd, 0, "TCP_NODELAY must be enabled on every accepted socket")
                for sb in observed_sndbuf:
                    self.assertGreater(sb, 0)

                cache = httpd.file_handle_cache
                self.assertIsNotNone(cache)
                assert cache is not None
                stats = cache.stats()
                self.assertEqual(stats["entries"], 1)
                self.assertGreaterEqual(stats["hits"], lanes * reqs_per_lane - 1)
                self.assertLessEqual(stats["open_handles"], lanes)
            finally:
                httpd.shutdown()
                httpd.server_close()
                thread.join(timeout=3)

        assert httpd.file_handle_cache is not None
        final_stats = httpd.file_handle_cache.stats()
        self.assertEqual(final_stats["entries"], 0)
        self.assertEqual(final_stats["open_handles"], 0)
        self.assertEqual(final_stats["pooled_handles"], 0)

    def test_bounded_eviction_invalidation_protocol_parity_and_windows_tempdir_cleanup(self) -> None:
        # Use an inner TemporaryDirectory to explicitly verify Windows allows deleting the
        # directory immediately after server.server_close() (proving zero leaked file handles).
        inner_tmp = tempfile.TemporaryDirectory()
        inner_base = Path(inner_tmp.name)
        web_dir = inner_base / "web"
        data_dir = inner_base / "data"
        web_dir.mkdir()
        data_dir.mkdir()
        (web_dir / "index.html").write_text("hi", encoding="utf-8")

        created_files: list[tuple[str, Path, bytes]] = []
        for idx in range(5):
            name = f"pack_{idx}.wgsl.pack"
            p = data_dir / name
            data = _make_page_tagged_payload(128 * 1024, seed=10 + idx)
            p.write_bytes(data)
            created_files.append((name, p, data))

        httpd = serve_local.create_server(
            "127.0.0.1",
            0,
            web_dir,
            data_dir,
            file_handle_cache_size=2,
            max_concurrent_fds_per_file=2,
            max_total_open_fds=4,
            quiet=True,
        )
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                # 1. Stream across 5 cacheable files with max_entries=2 -> bounded LRU eviction.
                for name, _p, data in created_files:
                    conn.request("GET", f"/data/{name}", headers={"Range": "bytes=0-4095"})
                    resp = conn.getresponse()
                    body = resp.read()
                    hdrs = dict(resp.getheaders())
                    self.assertEqual(resp.status, 206)
                    self.assertFalse(resp.will_close)
                    self._assert_coop_coep(hdrs)
                    self.assertEqual(body, data[:4096])

                cache = httpd.file_handle_cache
                assert cache is not None
                st_cache = cache.stats()
                self.assertLessEqual(st_cache["entries"], 2)
                self.assertLessEqual(st_cache["open_handles"], 4)
                self.assertGreaterEqual(st_cache["evictions"], 3)

                # 2. Mutate the most-recent cached file on disk -> immediate invalidation & new ETag.
                mut_name, mut_path, mut_old = created_files[-1]
                old_stat = mut_path.stat()
                old_etag = serve_local.compute_etag(old_stat)
                mut_new = b"UPDATED-PACK-BYTES-" + _make_page_tagged_payload(64 * 1024, seed=777)
                mut_path.write_bytes(mut_new)
                os.utime(mut_path, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns + 5_000_000_000))
                new_etag = serve_local.compute_etag(mut_path.stat())
                self.assertNotEqual(new_etag, old_etag)

                # Matching If-Range with new ETag -> 206 of new bytes
                conn.request(
                    "GET",
                    f"/data/{mut_name}",
                    headers={"Range": "bytes=0-31", "If-Range": new_etag},
                )
                r_new = conn.getresponse()
                b_new = r_new.read()
                h_new = dict(r_new.getheaders())
                self.assertEqual(r_new.status, 206)
                self.assertFalse(r_new.will_close)
                self._assert_coop_coep(h_new)
                self.assertEqual(h_new.get("ETag"), new_etag)
                self.assertEqual(b_new, mut_new[:32])

                # Mismatched If-Range with stale old ETag -> 200 full updated payload
                conn.request(
                    "GET",
                    f"/data/{mut_name}",
                    headers={"Range": "bytes=0-31", "If-Range": old_etag},
                )
                r_full = conn.getresponse()
                b_full = r_full.read()
                h_full = dict(r_full.getheaders())
                self.assertEqual(r_full.status, 200)
                self.assertFalse(r_full.will_close)
                self._assert_coop_coep(h_full)
                self.assertEqual(h_full.get("Content-Length"), str(len(mut_new)))
                self.assertEqual(b_full, mut_new)

                # Unsatisfiable Range -> 416 with exact Content-Range and Content-Length: 0
                conn.request(
                    "GET",
                    f"/data/{mut_name}",
                    headers={"Range": f"bytes={len(mut_new) + 100}-"},
                )
                r_416 = conn.getresponse()
                b_416 = r_416.read()
                h_416 = dict(r_416.getheaders())
                self.assertEqual(r_416.status, 416)
                self.assertFalse(r_416.will_close)
                self._assert_coop_coep(h_416)
                self.assertEqual(h_416.get("Content-Range"), f"bytes */{len(mut_new)}")
                self.assertEqual(h_416.get("Content-Length"), "0")
                self.assertEqual(b_416, b"")

                # If-None-Match -> 304 Not Modified on same keep-alive socket
                conn.request(
                    "GET",
                    f"/data/{mut_name}",
                    headers={"If-None-Match": new_etag},
                )
                r_304 = conn.getresponse()
                b_304 = r_304.read()
                h_304 = dict(r_304.getheaders())
                self.assertEqual(r_304.status, 304)
                self.assertFalse(r_304.will_close)
                self._assert_coop_coep(h_304)
                self.assertEqual(b_304, b"")

                # HEAD -> 200 with exact Content-Length and zero body bytes on same socket
                conn.request("HEAD", f"/data/{mut_name}")
                r_head = conn.getresponse()
                b_head = r_head.read()
                h_head = dict(r_head.getheaders())
                self.assertEqual(r_head.status, 200)
                self.assertFalse(r_head.will_close)
                self._assert_coop_coep(h_head)
                self.assertEqual(h_head.get("Content-Length"), str(len(mut_new)))
                self.assertEqual(b_head, b"")

                # Traversal blocked -> 404 with Content-Length: 0 and COOP/COEP
                conn.request("GET", "/data/../../secret.rpf")
                r_404 = conn.getresponse()
                b_404 = r_404.read()
                h_404 = dict(r_404.getheaders())
                self.assertEqual(r_404.status, 404)
                self.assertFalse(r_404.will_close)
                self._assert_coop_coep(h_404)
                self.assertEqual(h_404.get("Content-Length"), "0")
                self.assertEqual(b_404, b"")
            finally:
                conn.close()

            # 3. Excessive headers -> 431 with Content-Length and clean close.
            raw_sock = socket.create_connection(("127.0.0.1", port), timeout=5)
            try:
                req = (
                    b"GET /index.html HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    + b"".join(f"X-H-{i}: 1\r\n".encode("ascii") for i in range(110))
                    + b"\r\n"
                )
                raw_sock.sendall(req)
                raw_resp = b""
                while b"\r\n\r\n" not in raw_resp:
                    chunk = raw_sock.recv(4096)
                    if not chunk:
                        break
                    raw_resp += chunk
                self.assertTrue(raw_resp.startswith(b"HTTP/1.1 431 "), raw_resp[:120])
                self.assertIn(b"Content-Length:", raw_resp)
                self.assertIn(b"Cross-Origin-Opener-Policy: same-origin", raw_resp)
            finally:
                raw_sock.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=3)

        assert httpd.file_handle_cache is not None
        self.assertEqual(httpd.file_handle_cache.stats()["open_handles"], 0)
        self.assertEqual(httpd.file_handle_cache.stats()["pooled_handles"], 0)
        # Immediate directory cleanup on Windows succeeds only if zero file handles leaked!
        inner_tmp.cleanup()
        self.assertFalse(inner_base.exists())

    def test_client_abort_mid_range_stream_recovers_cleanly_without_fd_leak(self) -> None:
        httpd = serve_local.create_server(
            "127.0.0.1",
            0,
            self.web_root,
            self.data_root,
            range_stream_chunk_bytes=64 * 1024,
            quiet=True,
        )
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            # Open raw socket, request full 2 MiB Range, read 128 bytes, then RST/close immediately.
            raw = socket.create_connection(("127.0.0.1", port), timeout=5)
            try:
                raw.sendall(
                    b"GET /data/world_stream.rpf HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n"
                    b"Range: bytes=0-2097151\r\n\r\n"
                )
                _ = raw.recv(128)
            finally:
                raw.close()

            # Follow-up request on a new connection succeeds cleanly with bit-exact bytes.
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                conn.request("GET", "/data/intro.bk2", headers={"Range": "bytes=0-65535"})
                resp = conn.getresponse()
                body = resp.read()
                self.assertEqual(resp.status, 206)
                self.assertEqual(body, self.video_bytes[:65536])
            finally:
                conn.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=3)

        assert httpd.file_handle_cache is not None
        self.assertEqual(httpd.file_handle_cache.stats()["open_handles"], 0)
        self.assertEqual(httpd.file_handle_cache.stats()["pooled_handles"], 0)


if __name__ == "__main__":
    unittest.main()
