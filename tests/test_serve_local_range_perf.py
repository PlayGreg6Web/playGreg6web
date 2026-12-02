"""Focused HTTP/1.1 keep-alive, FD cache, header fast-path, and Range perf tests for `server/serve_local.py`."""

from __future__ import annotations

import concurrent.futures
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

import serve_local  # noqa: E402


def _make_patterned_bytes(size: int, seed: int = 1) -> bytes:
    """Create deterministic bytes where each 4 KiB page encodes its page index + seed."""
    buf = bytearray(size)
    page = 4096
    for offset in range(0, size, page):
        end = min(offset + page, size)
        tag = (((offset // page) ^ (seed * 0x9E3779B1)) & 0xFFFFFFFF).to_bytes(4, "little")
        span = end - offset
        buf[offset:end] = (tag * ((span // 4) + 1))[:span]
    return bytes(buf)


class TestServeLocalRangePerf(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.web_root = self.base / "web"
        self.data_root = self.base / "data"
        self.boot_root = self.base / "boot"
        self.dump_root = self.base / "dumps"
        self.web_root.mkdir()
        self.data_root.mkdir()
        self.boot_root.mkdir()
        self.dump_root.mkdir()
        (self.web_root / "index.html").write_text("<h1>perf</h1>", encoding="utf-8")
        (self.boot_root / "secret.txt").write_text("disallowed", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _assert_coop_coep(self, headers: dict[str, str]) -> None:
        self.assertEqual(headers.get("Cross-Origin-Opener-Policy"), "same-origin")
        self.assertEqual(headers.get("Cross-Origin-Embedder-Policy"), "require-corp")
        self.assertEqual(headers.get("Cross-Origin-Resource-Policy"), "same-origin")
        self.assertEqual(headers.get("Accept-Ranges"), "bytes")

    def test_http11_keepalive_many_sequential_206_head_404_416_304_412_403_and_500_framing(self) -> None:
        xvc_bytes = _make_patterned_bytes(512 * 1024, seed=7)
        pack_bytes = _make_patterned_bytes(384 * 1024, seed=13)
        ucas_bytes = _make_patterned_bytes(256 * 1024, seed=23)
        (self.data_root / "game_pkg.xvc").write_bytes(xvc_bytes)
        (self.data_root / "merged.wgsl.pack").write_bytes(pack_bytes)
        (self.data_root / "stream_chunk.ucas").write_bytes(ucas_bytes)

        httpd = serve_local.create_server(
            "127.0.0.1",
            0,
            self.web_root,
            self.data_root,
            boot_root=self.boot_root,
            quiet=True,
        )
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            chrome_hdrs = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0",
                "Accept": "*/*",
                "Accept-Encoding": "gzip, deflate, br",
                "Accept-Language": "en-US,en;q=0.9",
                "Connection": "keep-alive",
                "Sec-Fetch-Dest": "empty",
                "Sec-Fetch-Mode": "cors",
                "Sec-Fetch-Site": "same-origin",
            }
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                # 1. HEAD probe establishes the persistent HTTP/1.1 TCP socket.
                conn.request("HEAD", "/data/game_pkg.xvc", headers=chrome_hdrs)
                r_head = conn.getresponse()
                self.assertEqual(r_head.read(), b"")
                h_head = dict(r_head.getheaders())
                self.assertEqual(r_head.version, 11)
                self.assertEqual(r_head.status, 200)
                self.assertFalse(r_head.will_close)
                self._assert_coop_coep(h_head)
                self.assertEqual(h_head.get("Content-Length"), str(len(xvc_bytes)))
                etag_xvc = h_head["ETag"]
                first_sock = conn.sock
                self.assertIsNotNone(first_sock)

                # 2. 32 sequential 206 Range requests across .xvc, .pack, and unlisted .ucas on ONE socket.
                assets = [
                    ("/data/game_pkg.xvc", xvc_bytes),
                    ("/data/merged.wgsl.pack", pack_bytes),
                    ("/data/stream_chunk.ucas", ucas_bytes),
                ]
                for step in range(32):
                    url, src = assets[step % len(assets)]
                    span = 16384 if (step % 2 == 0) else 65536
                    lo = (step * 4096) % (len(src) - span)
                    hi = lo + span - 1
                    hdrs = dict(chrome_hdrs)
                    hdrs["Range"] = f"bytes={lo}-{hi}"
                    conn.request("GET", url, headers=hdrs)
                    resp = conn.getresponse()
                    body = resp.read()
                    rh = dict(resp.getheaders())
                    self.assertIs(conn.sock, first_sock, f"socket replaced at step {step}")
                    self.assertEqual(resp.version, 11)
                    self.assertEqual(resp.status, 206)
                    self.assertFalse(resp.will_close)
                    self._assert_coop_coep(rh)
                    self.assertEqual(rh.get("Content-Length"), str(span))
                    self.assertEqual(rh.get("Content-Range"), f"bytes {lo}-{hi}/{len(src)}")
                    self.assertEqual(body, src[lo : hi + 1])

                # 3. HEAD 206, 404, 416, 412, 304, 403 all keep the exact same socket alive with valid framing.
                conn.request(
                    "HEAD",
                    "/data/game_pkg.xvc",
                    headers={**chrome_hdrs, "Range": "bytes=0-4095"},
                )
                r_head206 = conn.getresponse()
                self.assertEqual((r_head206.status, r_head206.read()), (206, b""))
                h_head206 = dict(r_head206.getheaders())
                self.assertIs(conn.sock, first_sock)
                self.assertFalse(r_head206.will_close)
                self._assert_coop_coep(h_head206)
                self.assertEqual(h_head206.get("Content-Length"), "4096")

                conn.request("GET", "/data/missing_asset.xvc", headers=chrome_hdrs)
                r_404 = conn.getresponse()
                self.assertEqual((r_404.status, r_404.read()), (404, b""))
                h_404 = dict(r_404.getheaders())
                self.assertIs(conn.sock, first_sock)
                self.assertFalse(r_404.will_close)
                self._assert_coop_coep(h_404)
                self.assertEqual(h_404.get("Content-Length"), "0")

                conn.request(
                    "GET",
                    "/data/game_pkg.xvc",
                    headers={**chrome_hdrs, "Range": f"bytes={len(xvc_bytes) + 1}-"},
                )
                r_416 = conn.getresponse()
                self.assertEqual((r_416.status, r_416.read()), (416, b""))
                h_416 = dict(r_416.getheaders())
                self.assertIs(conn.sock, first_sock)
                self.assertFalse(r_416.will_close)
                self._assert_coop_coep(h_416)
                self.assertEqual(h_416.get("Content-Length"), "0")
                self.assertEqual(h_416.get("Content-Range"), f"bytes */{len(xvc_bytes)}")

                conn.request(
                    "GET",
                    "/data/game_pkg.xvc",
                    headers={**chrome_hdrs, "If-Match": '"wrong-etag"'},
                )
                r_412 = conn.getresponse()
                self.assertEqual((r_412.status, r_412.read()), (412, b""))
                h_412 = dict(r_412.getheaders())
                self.assertIs(conn.sock, first_sock)
                self.assertFalse(r_412.will_close)
                self._assert_coop_coep(h_412)
                self.assertEqual(h_412.get("Content-Length"), "0")

                conn.request(
                    "GET",
                    "/data/game_pkg.xvc",
                    headers={**chrome_hdrs, "If-None-Match": etag_xvc},
                )
                r_304 = conn.getresponse()
                self.assertEqual((r_304.status, r_304.read()), (304, b""))
                self.assertIs(conn.sock, first_sock)
                self.assertFalse(r_304.will_close)
                self._assert_coop_coep(dict(r_304.getheaders()))

                conn.request("GET", "/boot/secret.txt", headers=chrome_hdrs)
                r_403 = conn.getresponse()
                self.assertEqual((r_403.status, r_403.read()), (403, b""))
                h_403 = dict(r_403.getheaders())
                self.assertIs(conn.sock, first_sock)
                self.assertFalse(r_403.will_close)
                self._assert_coop_coep(h_403)
                self.assertEqual(h_403.get("Content-Length"), "0")

                # Final 206 on same socket confirms framing stayed 100% synchronized.
                conn.request(
                    "GET",
                    "/data/stream_chunk.ucas",
                    headers={**chrome_hdrs, "Range": "bytes=4096-12287"},
                )
                r_end = conn.getresponse()
                body_end = r_end.read()
                self.assertIs(conn.sock, first_sock)
                self.assertEqual(r_end.status, 206)
                self.assertEqual(body_end, ucas_bytes[4096:12288])
            finally:
                conn.close()

            # 4. Internal 500 error carries explicit Content-Length, Connection: close, and COOP/COEP.
            with (
                mock.patch.object(httpd, "handle_error"),
                mock.patch.object(
                    serve_local.PlayGta6Handler,
                    "_serve_status",
                    side_effect=RuntimeError("boom"),
                ),
            ):
                err_conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                try:
                    err_conn.request("GET", "/api/status")
                    r_500 = err_conn.getresponse()
                    b_500 = r_500.read()
                    h_500 = dict(r_500.getheaders())
                    self.assertEqual(r_500.status, 500)
                    self._assert_coop_coep(h_500)
                    self.assertEqual(h_500.get("Content-Length"), str(len(b_500)))
                    self.assertEqual(h_500.get("Connection", "").lower(), "close")
                finally:
                    err_conn.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)

        assert httpd.file_handle_cache is not None
        self.assertEqual(httpd.file_handle_cache.stats()["open_handles"], 0)
        self.assertEqual(httpd.thread_local_fd_registry.stats()["open_handles"], 0)
        self.assertEqual(httpd.thread_local_fd_registry.stats()["active_workers"], 0)

    def test_64_archive_working_set_has_zero_lru_thrashing_and_concurrent_fidelity(self) -> None:
        self.assertGreaterEqual(serve_local.DEFAULT_FILE_HANDLE_CACHE_SIZE, 64)
        self.assertGreaterEqual(serve_local.DEFAULT_MAX_TOTAL_OPEN_FDS, 256)

        num_files = 64
        file_size = 64 * 1024
        payloads: dict[str, bytes] = {}
        for idx in range(num_files):
            ext = ".xvc" if (idx % 8 == 0) else ".rpf"
            name = f"arc_{idx:02d}{ext}"
            blob = _make_patterned_bytes(file_size, seed=100 + idx)
            (self.data_root / name).write_bytes(blob)
            payloads[f"/data/{name}"] = blob
        urls = list(payloads.keys())

        httpd = serve_local.create_server(
            "127.0.0.1",
            0,
            self.web_root,
            self.data_root,
            quiet=True,
        )
        port = httpd.server_address[1]
        cache = httpd.file_handle_cache
        assert cache is not None
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            # Warm all 64 archives once.
            warm_conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                for u in urls:
                    warm_conn.request("GET", u, headers={"Range": "bytes=0-4095"})
                    resp = warm_conn.getresponse()
                    self.assertEqual(resp.status, 206)
                    self.assertEqual(resp.read(), payloads[u][:4096])
            finally:
                warm_conn.close()

            stats_warm = cache.stats()
            self.assertEqual(stats_warm["entries"], num_files)
            self.assertEqual(stats_warm["evictions"], 0)

            lanes = 8
            reqs_per_lane = 48
            barrier = threading.Barrier(lanes, timeout=10.0)

            def lane_worker(lane: int) -> None:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
                try:
                    barrier.wait()
                    for step in range(reqs_per_lane):
                        u = urls[(lane * 11 + step) % num_files]
                        src = payloads[u]
                        lo = ((lane * 4096) + (step * 1024)) % (file_size - 8192)
                        hi = lo + 8191
                        conn.request("GET", u, headers={"Range": f"bytes={lo}-{hi}"})
                        resp = conn.getresponse()
                        body = resp.read()
                        self.assertEqual(resp.status, 206)
                        self.assertFalse(resp.will_close)
                        self.assertEqual(
                            hashlib.sha256(body).hexdigest(),
                            hashlib.sha256(src[lo : hi + 1]).hexdigest(),
                        )
                finally:
                    conn.close()

            with concurrent.futures.ThreadPoolExecutor(max_workers=lanes) as pool:
                list(pool.map(lane_worker, range(lanes)))

            stats_after = cache.stats()
            self.assertEqual(stats_after["entries"], num_files)
            self.assertEqual(stats_after["evictions"], 0, "64-archive working set must not thrash LRU")
            self.assertEqual(stats_after["misses"], stats_warm["misses"])
            self.assertGreaterEqual(stats_after["hits"], lanes * reqs_per_lane)
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)

        self.assertEqual(cache.stats()["open_handles"], 0)
        self.assertEqual(cache.stats()["pooled_handles"], 0)

    def test_thread_local_fd_cache_eviction_invalidation_truncation_and_cleanup(self) -> None:
        with self.assertRaises(ValueError):
            serve_local.ThreadLocalFileHandleCache(max_entries=-1)
        with self.assertRaises(ValueError):
            serve_local.create_server(
                "127.0.0.1",
                0,
                self.web_root,
                self.data_root,
                thread_local_fd_cache_size=-1,
            )

        # 1. Direct unit test of bounded LRU eviction, cursor tracking, identity invalidation, and close_all.
        tl = serve_local.ThreadLocalFileHandleCache(max_entries=2)
        try:
            files = []
            for idx in range(4):
                p = self.data_root / f"blob_{idx}.ucas"
                data = _make_patterned_bytes(32 * 1024, seed=50 + idx)
                p.write_bytes(data)
                files.append((p, data))

            for p, data in files:
                st = p.stat()
                entry = tl.acquire(p, st)
                self.assertIsNotNone(entry)
                assert entry is not None
                try:
                    buf = bytearray(4096)
                    mv = memoryview(buf)
                    # Sequential reads test cursor tracking + zero-alloc readinto_at.
                    n1 = entry.readinto_at(0, mv)
                    self.assertEqual((n1, bytes(buf)), (4096, data[:4096]))
                    n2 = entry.readinto_at(4096, mv)
                    self.assertEqual((n2, bytes(buf)), (4096, data[4096:8192]))
                    # Random seek backwards also stays bit-exact.
                    n3 = entry.readinto_at(1024, mv)
                    self.assertEqual((n3, bytes(buf)), (4096, data[1024:5120]))
                finally:
                    tl.release(entry)
                self.assertLessEqual(len(tl), 2)
                self.assertLessEqual(tl.stats()["open_handles"], 2)

            st_tl = tl.stats()
            self.assertEqual(st_tl["entries"], 2)
            self.assertEqual(st_tl["open_handles"], 2)
            self.assertGreaterEqual(st_tl["evictions"], 2)

            # Mutating a cached file invalidates its stale FD immediately on next acquire.
            hot_path, _ = files[-1]
            updated = b"UPDATED-THREAD-LOCAL-CONTENT-0123456789" * 100
            hot_path.write_bytes(updated)
            new_entry = tl.acquire(hot_path, hot_path.stat())
            self.assertIsNotNone(new_entry)
            assert new_entry is not None
            try:
                self.assertEqual(new_entry.read_at(0, 64), updated[:64])
            finally:
                tl.release(new_entry)
            self.assertGreaterEqual(tl.stats()["invalidations"], 1)
        finally:
            tl.close_all()

        self.assertEqual(tl.stats()["entries"], 0)
        self.assertEqual(tl.stats()["open_handles"], 0)
        # Acquiring after close_all returns None without leaking an FD.
        self.assertIsNone(tl.acquire(files[0][0], files[0][0].stat()))
        self.assertEqual(tl.stats()["open_handles"], 0)

        # 2. Live HTTP server test: unlisted .ucas files use per-worker ThreadLocalFileHandleCache,
        #    reflect immediate disk updates/deletions, and release all FDs when connections close.
        for idx in range(3):
            (self.data_root / f"live_{idx}.ucas").write_bytes(
                _make_patterned_bytes(64 * 1024, seed=200 + idx)
            )
        httpd = serve_local.create_server(
            "127.0.0.1",
            0,
            self.web_root,
            self.data_root,
            thread_local_fd_cache_size=2,
            quiet=True,
        )
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                for idx in range(3):
                    expected = (self.data_root / f"live_{idx}.ucas").read_bytes()
                    for lo in (0, 8192):
                        conn.request(
                            "GET",
                            f"/data/live_{idx}.ucas",
                            headers={"Range": f"bytes={lo}-{lo + 4095}"},
                        )
                        r = conn.getresponse()
                        b = r.read()
                        self.assertEqual(r.status, 206)
                        self.assertFalse(r.will_close)
                        self.assertEqual(b, expected[lo : lo + 4096])

                reg_stats = httpd.thread_local_fd_registry.stats()
                self.assertGreaterEqual(reg_stats["hits"], 3)
                self.assertGreaterEqual(reg_stats["evictions"], 1)
                self.assertLessEqual(reg_stats["open_handles"], 2)

                # Unlinking a cached .ucas file works cleanly on Windows and returns 404.
                target_ucas = self.data_root / "live_2.ucas"
                target_ucas.unlink()
                conn.request("GET", "/data/live_2.ucas", headers={"Range": "bytes=0-15"})
                r404 = conn.getresponse()
                self.assertEqual((r404.status, r404.read()), (404, b""))
            finally:
                conn.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)

        self.assertEqual(httpd.thread_local_fd_registry.stats()["open_handles"], 0)
        self.assertEqual(httpd.thread_local_fd_registry.stats()["active_workers"], 0)

    def test_buffered_lazy_http_headers_parity_pipelining_and_fallbacks(self) -> None:
        # 1. Realistic Chrome headers + pipelined second request preserved untouched in buffer.
        req1_headers = (
            b"Host: 127.0.0.1:8000\r\n"
            b"User-Agent: Mozilla/5.0 Chrome/131.0\r\n"
            b"Accept: */*\r\n"
            b"Connection: keep-alive\r\n"
            b"If-Match: \"tag-a\"\r\n"
            b"If-Match: \"tag-b\"\r\n"
            b"Range: bytes=0-65535\r\n"
            b"Sec-Fetch-Mode: cors\r\n"
            b"\r\n"
        )
        req2_tail = b"GET /data/next.rpf HTTP/1.1\r\nHost: 127.0.0.1:8000\r\n\r\n"
        fp = io.BufferedReader(io.BytesIO(req1_headers + req2_tail), buffer_size=4096)
        hdrs = serve_local._parse_http_headers_buffered(fp)
        self.assertIsInstance(hdrs, serve_local._LazyFastHTTPHeaders)
        # Hot header access stays lazy (never materializes cold Chrome headers).
        self.assertEqual(hdrs.get("Range"), "bytes=0-65535")
        self.assertEqual(hdrs.get("Connection"), "keep-alive")
        self.assertEqual(hdrs.get_combined("If-Match"), '"tag-a", "tag-b"')
        self.assertEqual(hdrs.get_all("If-Match"), ['"tag-a"', '"tag-b"'])
        self.assertIn("Range", hdrs)
        self.assertNotIn("If-Range", hdrs)
        self.assertIsNone(hdrs._materialized)
        # Pipelined second request bytes remain intact in stream.
        self.assertEqual(fp.read(), req2_tail)

        # Accessing a cold header or collection method materializes exact full parity.
        self.assertEqual(hdrs.get("User-Agent"), "Mozilla/5.0 Chrome/131.0")
        self.assertIsNotNone(hdrs._materialized)
        self.assertEqual(len(hdrs), 8)
        self.assertIn("Sec-Fetch-Mode", hdrs)
        self.assertEqual(hdrs["Host"], "127.0.0.1:8000")

        # 2. Empty header block consumes exact CRLF.
        fp_empty = io.BufferedReader(io.BytesIO(b"\r\nNEXT"), buffer_size=64)
        h_empty = serve_local._parse_http_headers_buffered(fp_empty)
        self.assertEqual(len(h_empty), 0)
        self.assertEqual(fp_empty.read(), b"NEXT")

        # 3. Bare-LF headers fall back cleanly without swallowing a pipelined second request.
        lf_req = b"Host: localhost\nRange: bytes=0-3\n\nGET /second HTTP/1.1\r\nHost: localhost\r\n\r\n"
        fp_lf = io.BufferedReader(io.BytesIO(lf_req), buffer_size=4096)
        h_lf = serve_local._parse_http_headers_buffered(fp_lf)
        self.assertEqual(h_lf.get("Range"), "bytes=0-3")
        self.assertTrue(fp_lf.read().startswith(b"GET /second HTTP/1.1"))

        # 4. Obs-fold header falls back cleanly to stdlib parser.
        obs_req = b"Host: localhost\r\nX-Note: hello\r\n world\r\n\r\n"
        fp_obs = io.BufferedReader(io.BytesIO(obs_req), buffer_size=4096)
        h_obs = serve_local._parse_http_headers_buffered(fp_obs)
        self.assertEqual(h_obs.get("Host"), "localhost")
        self.assertIn("hello", h_obs.get("X-Note", ""))

        # 5. Oversized header line (> _MAX_HEADER_LINE) and too many headers (> _MAX_HEADERS) raise properly.
        too_long = b"X-Big: " + (b"a" * (serve_local._MAX_HEADER_LINE + 16)) + b"\r\n\r\n"
        with self.assertRaises(http.client.LineTooLong):
            serve_local._parse_http_headers_buffered(io.BufferedReader(io.BytesIO(too_long)))

        too_many = b"".join(f"X-H{i}: v\r\n".encode("ascii") for i in range(serve_local._MAX_HEADERS + 2)) + b"\r\n"
        with self.assertRaises(http.client.HTTPException):
            serve_local._parse_http_headers_buffered(io.BufferedReader(io.BytesIO(too_many)))

    def test_expanded_suffixes_reusable_memoryview_and_conn_path_cache_invalidation(self) -> None:
        for ext_name in ("pkg.xvc", "disk.xvd", "world.rpf7", "world.rpf8", "pack.wgpk", "data.bin", "tbl.dat", "arc.pak", "s.srl"):
            self.assertTrue(serve_local.is_cacheable_file_path(Path(ext_name)), msg=ext_name)
        for non_cache in ("index.html", "loader.js", "style.css", "data-manifest.json"):
            self.assertFalse(serve_local.is_cacheable_file_path(Path(non_cache)), msg=non_cache)

        # Reusable per-thread (bytearray, memoryview) returns the exact same objects on repeat calls.
        buf1, mv1 = serve_local._get_thread_stream_buffer_and_view(64 * 1024)
        buf2, mv2 = serve_local._get_thread_stream_buffer_and_view(64 * 1024)
        self.assertIs(buf1, buf2)
        self.assertIs(mv1, mv2)

        # Per-connection path cache avoids repeat realpath calls and invalidates on dump/overwrite.
        target = self.data_root / "hot.xvc"
        target.write_bytes(b"V1-DATA-0123456789abcdef")
        httpd = serve_local.create_server(
            "127.0.0.1",
            0,
            self.web_root,
            self.data_root,
            dump_root=self.dump_root,
            quiet=True,
        )
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                conn.request("GET", "/data/hot.xvc", headers={"Range": "bytes=0-6"})
                r1 = conn.getresponse()
                self.assertEqual((r1.status, r1.read()), (206, b"V1-DATA"))

                # Overwrite file on disk -> same persistent connection immediately sees new bytes.
                target.write_bytes(b"V2-NEW!-9876543210fedcba")
                conn.request("GET", "/data/hot.xvc", headers={"Range": "bytes=0-6"})
                r2 = conn.getresponse()
                self.assertEqual((r2.status, r2.read()), (206, b"V2-NEW!"))
            finally:
                conn.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
