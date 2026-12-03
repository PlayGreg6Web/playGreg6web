"""Focused streaming, keep-alive, 64-bit Range, sendfile, and non-blocking log tests for `server/serve_local.py`."""

from __future__ import annotations

import concurrent.futures
import errno
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import posixpath
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "server"))

import serve_local  # noqa: E402


def _make_tagged_bytes(size: int, seed: int = 1) -> bytes:
    """Create deterministic bytes where each 4 KiB page encodes its page index + seed."""
    buf = bytearray(size)
    page = 4096
    for offset in range(0, size, page):
        end = min(offset + page, size)
        tag = (((offset // page) ^ (seed * 0x45D9F3B)) & 0xFFFFFFFF).to_bytes(4, "little")
        span = end - offset
        buf[offset:end] = (tag * ((span // 4) + 1))[:span]
    return bytes(buf)


def _reference_normalize_safe_relpath(rel_url_path: str) -> str | None:
    decoded = unquote(rel_url_path)
    if "\x00" in decoded:
        return None
    unslashed = decoded.replace("\\", "/")
    if ".." in unslashed.split("/"):
        return None
    normalized = posixpath.normpath("/" + unslashed).lstrip("/")
    if not normalized or normalized.startswith(".."):
        return None
    return normalized


def _create_sparse_over_4gib_file(path: Path, offset: int, marker: bytes) -> bool:
    """Create a >4 GiB sparse file taking minimal disk space; return False if unsupported."""
    try:
        path.write_bytes(b"")
        if os.name == "nt":
            res = subprocess.run(
                ["fsutil", "sparse", "setflag", str(path)],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if res.returncode != 0:
                return False
        with path.open("r+b") as fp:
            fp.seek(offset)
            fp.write(marker)
        return path.stat().st_size == offset + len(marker)
    except (OSError, subprocess.SubprocessError):
        return False


class TestServeLocalStreamingOptimizations(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.web_root = self.base / "web"
        self.data_root = self.base / "data"
        self.dump_root = self.base / "dumps"
        self.web_root.mkdir()
        self.data_root.mkdir()
        self.dump_root.mkdir()
        (self.web_root / "index.html").write_text("<h1>stream</h1>", encoding="utf-8")

        self.pack_size = 2 * 1024 * 1024 + 256 * 1024  # 2.25 MiB
        self.pack_bytes = _make_tagged_bytes(self.pack_size, seed=11)
        self.pack_path = self.data_root / "merged.wgsl.pack"
        self.pack_path.write_bytes(self.pack_bytes)

        self.rpf_size = 1 * 1024 * 1024 + 512 * 1024  # 1.5 MiB
        self.rpf_bytes = _make_tagged_bytes(self.rpf_size, seed=29)
        self.rpf_path = self.data_root / "x64a.rpf"
        self.rpf_path.write_bytes(self.rpf_bytes)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _assert_coop_coep(self, headers: dict[str, str]) -> None:
        self.assertEqual(headers.get("Cross-Origin-Opener-Policy"), "same-origin")
        self.assertEqual(headers.get("Cross-Origin-Embedder-Policy"), "require-corp")
        self.assertEqual(headers.get("Cross-Origin-Resource-Policy"), "same-origin")
        self.assertEqual(headers.get("Accept-Ranges"), "bytes")

    def test_http11_keepalive_sequential_206_head_416_304_404_status_on_same_socket(self) -> None:
        httpd = serve_local.create_server(
            "127.0.0.1",
            0,
            self.web_root,
            self.data_root,
            quiet=True,
        )
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                # 1. HEAD probe (fast-path single write)
                conn.request("HEAD", "/data/merged.wgsl.pack")
                r_head = conn.getresponse()
                self.assertEqual(r_head.read(), b"")
                h_head = dict(r_head.getheaders())
                self.assertEqual(r_head.version, 11)
                self.assertEqual(r_head.status, 200)
                self.assertFalse(r_head.will_close)
                self._assert_coop_coep(h_head)
                self.assertEqual(h_head.get("Content-Length"), str(self.pack_size))
                self.assertEqual(h_head.get("Connection"), "keep-alive")
                etag = h_head["ETag"]
                first_sock = conn.sock
                self.assertIsNotNone(first_sock)

                # 2. Sequential 206 Range fetches on the exact same TCP socket
                for lo, hi in ((0, 65535), (262144, 786431), (self.pack_size - 4096, self.pack_size - 1)):
                    conn.request(
                        "GET",
                        "/data/merged.wgsl.pack",
                        headers={"Range": f"bytes={lo}-{hi}", "If-Range": etag},
                    )
                    resp = conn.getresponse()
                    body = resp.read()
                    hdrs = dict(resp.getheaders())
                    self.assertIs(conn.sock, first_sock)
                    self.assertEqual(resp.status, 206)
                    self.assertFalse(resp.will_close)
                    self._assert_coop_coep(hdrs)
                    self.assertEqual(hdrs.get("Content-Length"), str(hi - lo + 1))
                    self.assertEqual(hdrs.get("Content-Range"), f"bytes {lo}-{hi}/{self.pack_size}")
                    self.assertEqual(body, self.pack_bytes[lo : hi + 1])

                # 3. 304 Not Modified, 416 Range Not Satisfiable, 404, and /api/status on same socket
                conn.request("GET", "/data/merged.wgsl.pack", headers={"If-None-Match": etag})
                r304 = conn.getresponse()
                self.assertEqual((r304.status, r304.read()), (304, b""))
                self.assertIs(conn.sock, first_sock)
                self.assertFalse(r304.will_close)
                self._assert_coop_coep(dict(r304.getheaders()))

                conn.request(
                    "GET",
                    "/data/merged.wgsl.pack",
                    headers={"Range": f"bytes={self.pack_size + 1}-"},
                )
                r416 = conn.getresponse()
                self.assertEqual((r416.status, r416.read()), (416, b""))
                h416 = dict(r416.getheaders())
                self.assertIs(conn.sock, first_sock)
                self.assertFalse(r416.will_close)
                self._assert_coop_coep(h416)
                self.assertEqual(h416.get("Content-Length"), "0")
                self.assertEqual(h416.get("Content-Range"), f"bytes */{self.pack_size}")

                conn.request("GET", "/data/does_not_exist.rpf")
                r404 = conn.getresponse()
                self.assertEqual((r404.status, r404.read()), (404, b""))
                h404 = dict(r404.getheaders())
                self.assertIs(conn.sock, first_sock)
                self.assertFalse(r404.will_close)
                self._assert_coop_coep(h404)
                self.assertEqual(h404.get("Content-Length"), "0")

                conn.request("GET", "/api/status")
                r_st = conn.getresponse()
                body_st = r_st.read()
                h_st = dict(r_st.getheaders())
                self.assertIs(conn.sock, first_sock)
                self.assertEqual(r_st.status, 200)
                self.assertFalse(r_st.will_close)
                self._assert_coop_coep(h_st)
                self.assertEqual(h_st.get("Content-Length"), str(len(body_st)))
                self.assertTrue(json.loads(body_st.decode("utf-8"))["ok"])
            finally:
                conn.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)

    def test_concurrent_8_lane_range_streaming_tcp_nodelay_and_nonblocking_206_logging(self) -> None:
        with self.assertRaises(ValueError):
            serve_local.create_server(
                "127.0.0.1",
                0,
                self.web_root,
                self.data_root,
                range_log_interval_seconds=-0.1,
            )

        observed_nodelay: list[int] = []
        sock_lock = threading.Lock()
        orig_setup = serve_local.PlayGta6Handler.setup

        def _spy_setup(handler_self) -> None:
            orig_setup(handler_self)
            conn = handler_self.connection
            nd = conn.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY)
            with sock_lock:
                observed_nodelay.append(nd)

        log_lines: list[str] = []

        class _CapturingStderr:
            def write(self, text: str) -> int:
                log_lines.append(text)
                return len(text)

        # Rate-limited 206 logging: 8 lanes x 32 requests = 256 Range reads must not spam 256 lines.
        with mock.patch.object(serve_local.PlayGta6Handler, "setup", _spy_setup):
            httpd = serve_local.create_server(
                "127.0.0.1",
                0,
                self.web_root,
                self.data_root,
                max_concurrent_fds_per_file=8,
                quiet=False,
                range_log_interval_seconds=60.0,
            )
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                lanes = 8
                reqs_per_lane = 32
                barrier = threading.Barrier(lanes, timeout=10.0)
                with mock.patch.object(sys, "stderr", _CapturingStderr()):
                    def lane_worker(lane: int) -> None:
                        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
                        try:
                            barrier.wait()
                            for step in range(reqs_per_lane):
                                is_pack = ((lane + step) % 2) == 0
                                url = "/data/merged.wgsl.pack" if is_pack else "/data/x64a.rpf"
                                src = self.pack_bytes if is_pack else self.rpf_bytes
                                span = 65536 if (step % 2 == 0) else (384 * 1024)
                                off = ((lane * 98304) + (step * 32768)) % (len(src) - span)
                                end = off + span - 1
                                conn.request("GET", url, headers={"Range": f"bytes={off}-{end}"})
                                resp = conn.getresponse()
                                body = resp.read()
                                hdrs = dict(resp.getheaders())
                                self.assertEqual(resp.status, 206)
                                self.assertFalse(resp.will_close)
                                self._assert_coop_coep(hdrs)
                                self.assertEqual(hdrs.get("Content-Length"), str(span))
                                self.assertEqual(
                                    hashlib.sha256(body).hexdigest(),
                                    hashlib.sha256(src[off : end + 1]).hexdigest(),
                                )
                        finally:
                            conn.close()

                    with concurrent.futures.ThreadPoolExecutor(max_workers=lanes) as pool:
                        list(pool.map(lane_worker, range(lanes)))

                    # Only the first 206 request should have logged; the other 255 are suppressed.
                    self.assertEqual(len(log_lines), 1)
                    self.assertEqual(httpd._range_log_suppressed, lanes * reqs_per_lane - 1)

                    # Force interval expiry and verify the next 206 emits the suppressed count summary.
                    httpd._range_log_last_ts = time.monotonic() - 120.0
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                    try:
                        conn.request("GET", "/data/x64a.rpf", headers={"Range": "bytes=0-4095"})
                        r_sum = conn.getresponse()
                        self.assertEqual(r_sum.status, 206)
                        self.assertEqual(r_sum.read(), self.rpf_bytes[:4096])
                    finally:
                        conn.close()

                    self.assertEqual(len(log_lines), 2)
                    self.assertIn(f"(+{lanes * reqs_per_lane - 1} suppressed 206s)", log_lines[1])

                    # Prove 206 Range requests NEVER block even when _LOG_LOCK is held by another thread.
                    httpd._range_log_last_ts = 0.0
                    with serve_local._LOG_LOCK:
                        conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                        try:
                            conn2.request("GET", "/data/x64a.rpf", headers={"Range": "bytes=4096-8191"})
                            r_nb = conn2.getresponse()
                            body_nb = r_nb.read()
                            self.assertEqual(r_nb.status, 206)
                            self.assertEqual(body_nb, self.rpf_bytes[4096:8192])
                        finally:
                            conn2.close()
                    self.assertGreaterEqual(httpd._range_log_suppressed, 1)

                self.assertEqual(len(observed_nodelay), lanes + 2)
                for nd in observed_nodelay:
                    self.assertNotEqual(nd, 0)
            finally:
                httpd.shutdown()
                httpd.server_close()
                thread.join(timeout=2)

        # Verify quiet_range=True suppresses all 206 logs while keeping 200 and 404 logs.
        qr_httpd = serve_local.create_server(
            "127.0.0.1",
            0,
            self.web_root,
            self.data_root,
            quiet_range=True,
        )
        qr_port = qr_httpd.server_address[1]
        qr_thread = threading.Thread(target=qr_httpd.serve_forever, daemon=True)
        qr_thread.start()
        try:
            qr_buf = io.StringIO()
            with mock.patch.object(sys, "stderr", qr_buf):
                conn = http.client.HTTPConnection("127.0.0.1", qr_port, timeout=10)
                try:
                    conn.request("GET", "/data/x64a.rpf", headers={"Range": "bytes=0-1023"})
                    r1 = conn.getresponse()
                    self.assertEqual(r1.status, 206)
                    self.assertEqual(len(r1.read()), 1024)

                    conn.request("GET", "/index.html")
                    r2 = conn.getresponse()
                    self.assertEqual(r2.status, 200)
                    r2.read()
                finally:
                    conn.close()
            logged = qr_buf.getvalue()
            self.assertNotIn("206", logged)
            self.assertIn("/index.html", logged)
        finally:
            qr_httpd.shutdown()
            qr_httpd.server_close()
            qr_thread.join(timeout=2)

        # Verify CLI --quiet-range flag forwards quiet_range=True (default False).
        for argv_extra, expected in (([], False), (["--quiet-range"], True)):
            captured: dict[str, object] = {}

            class _FakeServer:
                def serve_forever(self) -> None:
                    raise KeyboardInterrupt

                def server_close(self) -> None:
                    return None

            def _fake_create(*args, **kwargs):
                captured.update(kwargs)
                return _FakeServer()

            argv = [
                "serve_local.py",
                "--web",
                str(self.web_root),
                "--data",
                str(self.data_root),
                *argv_extra,
            ]
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(serve_local, "create_server", side_effect=_fake_create),
                mock.patch("builtins.print"),
            ):
                serve_local.main()
            self.assertIs(captured.get("quiet_range"), expected)

    def test_64bit_over_4gib_range_parsing_relpath_parity_and_sparse_streaming(self) -> None:
        ten_gib = 10 * 1024 * 1024 * 1024  # 10,737,418,240 bytes (> 4 GiB)
        four_gib = 4 * 1024 * 1024 * 1024

        self.assertEqual(
            serve_local.parse_byte_range_status(f"bytes={four_gib}-{four_gib + 65535}", ten_gib),
            ("ok", (four_gib, four_gib + 65535)),
        )
        self.assertEqual(
            serve_local.parse_byte_range_status(f"BYTES={ten_gib - 1}-{ten_gib - 1}", ten_gib),
            ("ok", (ten_gib - 1, ten_gib - 1)),
        )
        self.assertEqual(
            serve_local.parse_byte_range_status(f"bytes={ten_gib - 4096}-", ten_gib),
            ("ok", (ten_gib - 4096, ten_gib - 1)),
        )
        self.assertEqual(
            serve_local.parse_byte_range_status("bytes=-1048576", ten_gib),
            ("ok", (ten_gib - 1048576, ten_gib - 1)),
        )
        self.assertEqual(
            serve_local.parse_byte_range_status(f"bytes={four_gib}-{ten_gib + 999999}", ten_gib),
            ("ok", (four_gib, ten_gib - 1)),
        )
        self.assertEqual(
            serve_local.parse_byte_range_status(f"bytes={ten_gib}-", ten_gib),
            ("unsatisfiable", None),
        )
        self.assertEqual(
            serve_local.parse_byte_range_status(f"bytes={four_gib + 100}-{four_gib + 50}", ten_gib),
            ("unsatisfiable", None),
        )
        # Huge digit strings (>4300 digits) & non-ASCII digits must degrade to 416, never 500.
        self.assertEqual(
            serve_local.parse_byte_range_status("bytes=0-" + ("9" * 5000), ten_gib),
            ("unsatisfiable", None),
        )
        self.assertEqual(
            serve_local.parse_byte_range_status("bytes=\u0660-\u0665", ten_gib),
            ("unsatisfiable", None),
        )
        self.assertEqual(
            serve_local.parse_byte_range_status("bytes=0-10, 20-30", ten_gib),
            ("ignore", None),
        )
        self.assertEqual(
            serve_local.parse_byte_range_status("items=0-10", ten_gib),
            ("ignore", None),
        )

        # Verify _normalize_safe_relpath fast-path matches the reference normalizer across edge cases.
        samples = [
            "",
            ".",
            "..",
            "index.html",
            "sub/dir/x64a.rpf",
            "foo..bar.rpf",
            "a/b/c.wgsl.pack",
            "/leading.rpf",
            "trailing/",
            "double//slash.rpf",
            "./dot.rpf",
            "a/./b.rpf",
            "a/.",
            "a/../b.rpf",
            "../escape.rpf",
            "back\\slash.rpf",
            "pct%20space.rpf",
            "pct%2e%2e/escape.rpf",
            "nul\x00byte.rpf",
            "nul%00byte.rpf",
        ]
        for sample in samples:
            with self.subTest(relpath=sample):
                self.assertEqual(
                    serve_local._normalize_safe_relpath(sample),
                    _reference_normalize_safe_relpath(sample),
                )

        # End-to-end real >4 GiB sparse file Range streaming (uses ~64 KiB on disk).
        sparse_path = self.data_root / "over4gib.rpf"
        offset_5gib = 5 * 1024 * 1024 * 1024 + 4096
        marker = b"GTA6-OVER-4GIB-64BIT-STREAM-OK!!" * 2048  # 64 KiB
        if not _create_sparse_over_4gib_file(sparse_path, offset_5gib, marker):
            self.skipTest("filesystem does not support sparse >4 GiB test file creation")

        total_size = offset_5gib + len(marker)
        httpd = serve_local.create_server("127.0.0.1", 0, self.web_root, self.data_root, quiet=True)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                conn.request("HEAD", "/data/over4gib.rpf")
                r_head = conn.getresponse()
                self.assertEqual((r_head.status, r_head.read()), (200, b""))
                h_head = dict(r_head.getheaders())
                self._assert_coop_coep(h_head)
                self.assertEqual(h_head.get("Content-Length"), str(total_size))
                sock = conn.sock

                end = offset_5gib + len(marker) - 1
                conn.request("GET", "/data/over4gib.rpf", headers={"Range": f"bytes={offset_5gib}-{end}"})
                r_64 = conn.getresponse()
                body_64 = r_64.read()
                h_64 = dict(r_64.getheaders())
                self.assertIs(conn.sock, sock)
                self.assertEqual(r_64.status, 206)
                self._assert_coop_coep(h_64)
                self.assertEqual(h_64.get("Content-Length"), str(len(marker)))
                self.assertEqual(h_64.get("Content-Range"), f"bytes {offset_5gib}-{end}/{total_size}")
                self.assertEqual(body_64, marker)

                conn.request("GET", "/data/over4gib.rpf", headers={"Range": "bytes=-64"})
                r_suf = conn.getresponse()
                body_suf = r_suf.read()
                self.assertIs(conn.sock, sock)
                self.assertEqual(r_suf.status, 206)
                self.assertEqual(body_suf, marker[-64:])

                conn.request("GET", "/data/over4gib.rpf", headers={"Range": f"bytes={total_size}-"})
                r_oob = conn.getresponse()
                self.assertEqual((r_oob.status, r_oob.read()), (416, b""))
                h_oob = dict(r_oob.getheaders())
                self.assertIs(conn.sock, sock)
                self.assertEqual(h_oob.get("Content-Range"), f"bytes */{total_size}")
                self.assertEqual(h_oob.get("Content-Length"), "0")
            finally:
                conn.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)

    def test_posix_sendfile_fastpath_64bit_blocking_truncation_and_fallback(self) -> None:
        # Exercise _try_sendfile_range on all platforms using a real loopback socketpair + mocked os.sendfile.
        client_sock, server_sock = socket.socketpair() if hasattr(socket, "socketpair") else (None, None)
        if client_sock is None:
            listener = socket.create_server(("127.0.0.1", 0))
            try:
                client_sock = socket.create_connection(listener.getsockname(), timeout=5)
                server_sock, _ = listener.accept()
            finally:
                listener.close()
        assert client_sock is not None and server_sock is not None
        server_sock.settimeout(5.0)
        client_sock.settimeout(5.0)

        try:
            # 1. Multi-chunk >16 MiB + >4 GiB 64-bit offset + BlockingIOError select retry.
            sendfile_calls: list[tuple[int, int, int, int]] = []
            blocked_once = {"done": False}
            base_offset = 5 * 1024 * 1024 * 1024
            total_len = serve_local.SENDFILE_CHUNK_BYTES + 4096

            def _mock_sendfile(out_fd: int, in_fd: int, offset: int, count: int) -> int:
                if not blocked_once["done"]:
                    blocked_once["done"] = True
                    raise BlockingIOError(errno.EAGAIN, "would block")
                sendfile_calls.append((out_fd, in_fd, offset, count))
                return count

            handler = object.__new__(serve_local.PlayGta6Handler)
            handler.wfile = serve_local._SocketWriter(server_sock)
            handler.close_connection = False
            handler._headers_sent = False

            hdr_bytes = b"HTTP/1.1 206 Partial Content\r\nContent-Length: 16781312\r\n\r\n"
            with (
                mock.patch.object(os, "sendfile", _mock_sendfile, create=True),
                mock.patch.object(serve_local.select, "select", return_value=([], [server_sock.fileno()], [])),
            ):
                done, hdrs_sent = handler._try_sendfile_range(
                    42,
                    base_offset,
                    total_len,
                    pending_headers=hdr_bytes,
                )

            self.assertTrue(done)
            self.assertTrue(hdrs_sent)
            self.assertTrue(handler._headers_sent)
            self.assertFalse(handler.close_connection)
            self.assertEqual(client_sock.recv(len(hdr_bytes)), hdr_bytes)
            self.assertEqual(
                [(off, cnt) for _, _, off, cnt in sendfile_calls],
                [
                    (base_offset, serve_local.SENDFILE_CHUNK_BYTES),
                    (base_offset + serve_local.SENDFILE_CHUNK_BYTES, 4096),
                ],
            )

            # 2. Mid-stream truncation (sent == 0) invalidates cached entry and sets close_connection.
            invalidated: list[object] = []

            class _FakeCache:
                def invalidate_entry(self, ent: object) -> None:
                    invalidated.append(ent)

            fake_entry = object()
            handler.close_connection = False
            with mock.patch.object(os, "sendfile", return_value=0, create=True):
                done_eof, _ = handler._try_sendfile_range(
                    42,
                    0,
                    1024,
                    pending_headers=None,
                    cache=_FakeCache(),  # type: ignore[arg-type]
                    entry=fake_entry,  # type: ignore[arg-type]
                )
            self.assertTrue(done_eof)
            self.assertTrue(handler.close_connection)
            self.assertEqual(invalidated, [fake_entry])

            # 3. Unsupported ENOSYS on first call falls back cleanly without duplicating headers.
            handler.close_connection = False
            enosys = OSError(errno.ENOSYS, "sendfile unsupported")
            with mock.patch.object(os, "sendfile", side_effect=enosys, create=True):
                done_fb, hdrs_fb = handler._try_sendfile_range(
                    42,
                    0,
                    1024,
                    pending_headers=b"HDR\r\n\r\n",
                )
            self.assertFalse(done_fb)
            self.assertTrue(hdrs_fb)
            self.assertEqual(client_sock.recv(7), b"HDR\r\n\r\n")

            # 4. Client disconnect (EPIPE) must NOT spuriously invalidate a healthy cache entry.
            invalidated.clear()
            epipe = BrokenPipeError(errno.EPIPE, "broken pipe")
            with mock.patch.object(os, "sendfile", side_effect=epipe, create=True):
                with self.assertRaises(BrokenPipeError):
                    handler._try_sendfile_range(
                        42,
                        0,
                        1024,
                        pending_headers=None,
                        cache=_FakeCache(),  # type: ignore[arg-type]
                        entry=fake_entry,  # type: ignore[arg-type]
                    )
            self.assertEqual(invalidated, [])
        finally:
            client_sock.close()
            server_sock.close()

    def test_fast_head_and_status_single_write_and_bad_content_length_400(self) -> None:
        write_counts: list[tuple[str, int]] = []
        write_cond = threading.Condition()
        orig_dispatch = serve_local.PlayGta6Handler._dispatch

        def _spy_dispatch(handler_self, send_body: bool) -> None:
            calls = 0
            orig_write = handler_self.wfile.write

            def _counting_write(data):
                nonlocal calls
                calls += 1
                return orig_write(data)

            handler_self.wfile.write = _counting_write
            try:
                orig_dispatch(handler_self, send_body)
            finally:
                handler_self.wfile.write = orig_write
                with write_cond:
                    write_counts.append((f"{handler_self.command} {handler_self.path}", calls))
                    write_cond.notify_all()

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
            with mock.patch.object(serve_local.PlayGta6Handler, "_dispatch", _spy_dispatch):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                try:
                    conn.request("HEAD", "/data/x64a.rpf")
                    rh = conn.getresponse()
                    self.assertEqual((rh.status, rh.read()), (200, b""))
                    self._assert_coop_coep(dict(rh.getheaders()))

                    conn.request("GET", "/api/status")
                    rs = conn.getresponse()
                    body_s = rs.read()
                    self.assertEqual(rs.status, 200)
                    self._assert_coop_coep(dict(rs.getheaders()))
                    self.assertTrue(json.loads(body_s.decode("utf-8"))["ok"])
                finally:
                    conn.close()

                # The client can read the complete TCP response before the server thread
                # reaches _spy_dispatch's finally block; wait deterministically for both records.
                with write_cond:
                    write_cond.wait_for(lambda: len(write_counts) >= 2, timeout=5.0)
                    observed_writes = list(write_counts)

            self.assertEqual(
                observed_writes,
                [("HEAD /data/x64a.rpf", 1), ("GET /api/status", 1)],
            )

            # Malformed huge Content-Length on dump endpoint returns 400 (not 500).
            raw = socket.create_connection(("127.0.0.1", port), timeout=5)
            try:
                huge_len = "9" * 5000
                raw.sendall(
                    f"POST /__pg6_dump/bad.bin HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {huge_len}\r\n\r\n".encode(
                        "ascii"
                    )
                )
                resp_bytes = raw.recv(4096)
                self.assertTrue(resp_bytes.startswith(b"HTTP/1.1 400 "), resp_bytes[:120])
                self.assertIn(b"Cross-Origin-Opener-Policy: same-origin", resp_bytes)
            finally:
                raw.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)

    def test_concurrent_client_aborts_recover_cleanly_with_zero_fd_leaks(self) -> None:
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
        err_buf = io.StringIO()
        try:
            with mock.patch.object(sys, "stderr", err_buf):
                def abort_worker(idx: int) -> None:
                    raw = socket.create_connection(("127.0.0.1", port), timeout=5)
                    try:
                        raw.sendall(
                            f"GET /data/merged.wgsl.pack HTTP/1.1\r\n"
                            f"Host: 127.0.0.1\r\n"
                            f"Range: bytes=0-{self.pack_size - 1}\r\n\r\n".encode("ascii")
                        )
                        _ = raw.recv(64)
                    finally:
                        raw.close()

                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                    list(pool.map(abort_worker, range(8)))

                # Server remains completely healthy and serves bit-exact Range bytes afterwards.
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                try:
                    conn.request("GET", "/data/merged.wgsl.pack", headers={"Range": "bytes=0-131071"})
                    resp = conn.getresponse()
                    body = resp.read()
                    self.assertEqual(resp.status, 206)
                    self._assert_coop_coep(dict(resp.getheaders()))
                    self.assertEqual(body, self.pack_bytes[:131072])
                finally:
                    conn.close()

            self.assertNotIn("Traceback", err_buf.getvalue())
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)

        assert httpd.file_handle_cache is not None
        self.assertEqual(httpd.file_handle_cache.stats()["open_handles"], 0)
        self.assertEqual(httpd.file_handle_cache.stats()["pooled_handles"], 0)


if __name__ == "__main__":
    unittest.main()
