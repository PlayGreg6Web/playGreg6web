#!/usr/bin/env python3
"""Unit and HTTP integration tests for POST /__pg6_range_batch and /game/* Range fast-paths."""

from __future__ import annotations

from collections import OrderedDict
import http.client
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from server import range_batch_handler, range_stream_cache, serve_local


def _make_patterned_bytes(length: int, *, seed: int = 0) -> bytes:
    """Deterministic byte pattern with unique 64-byte page tags for exact offset verification."""
    out = bytearray(length)
    pos = 0
    page = 0
    while pos < length:
        tag = f"S{seed:02d}P{page:06d}@{pos:08x}|".encode("ascii")
        end = min(pos + 64, length)
        span = end - pos
        if span >= len(tag):
            out[pos : pos + len(tag)] = tag
            fill_start = pos + len(tag)
            for i in range(fill_start, end):
                out[i] = (seed * 31 + page * 17 + i) & 0xFF
        else:
            out[pos:end] = tag[:span]
        pos = end
        page += 1
    return bytes(out)


class TestRangeBatchCodecAndFastpathUnit(unittest.TestCase):
    def test_constants_and_binary_framing_roundtrip(self) -> None:
        self.assertEqual(serve_local.RANGE_STREAM_CHUNK_BYTES, 1024 * 1024)
        self.assertEqual(serve_local.DEFAULT_CONCURRENT_FD_POOL_SIZE, 16)
        self.assertEqual(range_stream_cache.DEFAULT_CONCURRENT_FD_POOL_SIZE, 16)
        self.assertEqual(range_batch_handler.RANGE_BATCH_MAGIC, 0x42364750)
        self.assertEqual(struct.pack("<I", range_batch_handler.RANGE_BATCH_MAGIC), b"PG6B")
        self.assertEqual(range_batch_handler.MAX_BATCH_RANGES, 64)
        self.assertEqual(range_stream_cache.IMMUTABLE_STAT_TTL_SECONDS, 5.0)
        self.assertEqual(range_stream_cache.DEFAULT_CONN_BORROWED_HANDLES_MAX, 8)

        entries = [
            (206, 0, b"hello"),
            (404, 0, b""),
            (416, 0, b""),
            (403, 0, b""),
            (206, 0, b"\x00\x01\x02\xff"),
        ]
        wire = bytes(range_batch_handler.encode_range_batch_response(entries))
        self.assertEqual(wire[:4], b"PG6B")
        magic, count = struct.unpack_from("<II", wire, 0)
        self.assertEqual((magic, count), (0x42364750, len(entries)))
        self.assertEqual(range_batch_handler.decode_range_batch_response(wire), entries)

        # Empty batch framing
        empty_wire = bytes(range_batch_handler.encode_range_batch_response([]))
        self.assertEqual(empty_wire, b"PG6B\x00\x00\x00\x00")
        self.assertEqual(range_batch_handler.decode_range_batch_response(empty_wire), [])

        # Corrupt framing rejections
        with self.assertRaises(ValueError):
            range_batch_handler.decode_range_batch_response(b"PG6")
        with self.assertRaises(ValueError):
            range_batch_handler.decode_range_batch_response(b"BAD!\x00\x00\x00\x00")
        with self.assertRaises(ValueError):
            range_batch_handler.decode_range_batch_response(wire[:-1])
        with self.assertRaises(ValueError):
            range_batch_handler.decode_range_batch_response(wire + b"\x00")

    def test_validate_batch_entry_path_rejects_traversal_absolute_and_internal(self) -> None:
        bad_paths = [
            "",
            "game/a.rpf",
            "../secret.bin",
            "/game/../secret.bin",
            "/game/sub/../../secret.bin",
            "/game/%2e%2e/secret.bin",
            "/data/..%5csecret.bin",
            "C:/Windows/win.ini",
            r"C:\Windows\win.ini",
            "/C:/Windows/win.ini",
            "//server/share/a.rpf",
            "/game/a.rpf\x00.txt",
            "/game/a\nb.rpf",
            "/api/status",
            "/__pg6_dump/foo.bin",
            "/__pg6_range_batch",
        ]
        for bad in bad_paths:
            with self.subTest(bad=bad):
                url, err = range_batch_handler.validate_batch_entry_path(bad)
                self.assertIsNone(url)
                self.assertEqual(err, 403)

        ok_url, ok_err = range_batch_handler.validate_batch_entry_path("/game/x64a.rpf?v=1")
        self.assertEqual((ok_url, ok_err), ("/game/x64a.rpf", None))

    def test_ttl_stat_cache_hit_expiry_and_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "world.rpf"
            p.write_bytes(b"abcdefgh" * 64)
            st = p.stat()
            rp = os.path.realpath(p)
            cache = range_stream_cache.ReadOnlyFileHandleCache(max_entries=4, immutable_stat_ttl_seconds=5.0)
            try:
                self.assertIsNone(cache.get_cached_stat(rp, now=100.0))
                cached = cache.put_cached_stat(rp, st, now=100.0)
                self.assertEqual(cached.st_size, st.st_size)
                self.assertEqual(cached.st_mtime_ns, st.st_mtime_ns)
                self.assertEqual(
                    range_stream_cache.file_identity(cached),
                    range_stream_cache.file_identity(st),
                )
                self.assertIs(cache.get_cached_stat(rp, now=104.999), cached)
                # Expired at >= 105.0
                self.assertIsNone(cache.get_cached_stat(rp, now=105.0))

                # Explicit invalidation
                cache.put_cached_stat(rp, st, now=200.0)
                self.assertIsNotNone(cache.get_cached_stat(rp, now=201.0))
                cache.invalidate_cached_stat(rp)
                self.assertIsNone(cache.get_cached_stat(rp, now=201.0))

                # Handle invalidation also clears cached stat
                cache.put_cached_stat(rp, st, now=300.0)
                entry = cache.acquire(p, st, realpath=rp)
                assert entry is not None
                cache.invalidate_entry(entry)
                cache.release(entry)
                self.assertIsNone(cache.get_cached_stat(rp, now=301.0))
            finally:
                cache.close_all()

    def test_mru_tail_skips_redundant_ordereddict_move_to_end(self) -> None:
        class _CountingOrderedDict(OrderedDict):
            def __init__(self) -> None:
                super().__init__()
                self.move_calls = 0

            def move_to_end(self, key, last: bool = True) -> None:
                self.move_calls += 1
                super().move_to_end(key, last=last)

        # ResolvedPathCache MRU skip
        rpc = range_stream_cache.ResolvedPathCache(max_entries=4)
        rpc_od = _CountingOrderedDict()
        rpc._entries = rpc_od
        rpc.put(("g", "a.rpf"), Path("a.rpf"), "/a.rpf", "application/octet-stream", is_cacheable=True)
        for _ in range(10):
            self.assertIsNotNone(rpc.get_entry(("g", "a.rpf")))
        self.assertEqual(rpc_od.move_calls, 0)
        rpc.put(("g", "b.rpf"), Path("b.rpf"), "/b.rpf", "application/octet-stream", is_cacheable=True)
        self.assertIsNotNone(rpc.get_entry(("g", "a.rpf")))
        self.assertEqual(rpc_od.move_calls, 1)
        for _ in range(5):
            self.assertIsNotNone(rpc.get_entry(("g", "a.rpf")))
        self.assertEqual(rpc_od.move_calls, 1)

        # ReadOnlyFileHandleCache MRU skip
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "a.rpf"
            p2 = Path(tmp) / "b.rpf"
            p1.write_bytes(b"1111")
            p2.write_bytes(b"2222")
            st1, st2 = p1.stat(), p2.stat()
            cache = range_stream_cache.ReadOnlyFileHandleCache(max_entries=4)
            fhc_od = _CountingOrderedDict()
            cache._entries = fhc_od
            try:
                e1 = cache.acquire(p1, st1)
                assert e1 is not None
                cache.release(e1)
                for _ in range(10):
                    e = cache.acquire(p1, st1)
                    assert e is not None
                    cache.release(e)
                self.assertEqual(fhc_od.move_calls, 0)

                e2 = cache.acquire(p2, st2)
                assert e2 is not None
                cache.release(e2)
                # Switching back to p1 moves it once, then repeat hits skip move_to_end.
                for _ in range(5):
                    e = cache.acquire(p1, st1)
                    assert e is not None
                    cache.release(e)
                self.assertEqual(fhc_od.move_calls, 1)
            finally:
                cache.close_all()


class TestRangeBatchAndFastpathHTTP(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)
        self.web_root = self.root / "web"
        self.data_root = self.root / "data"
        self.game_root = self.root / "game"
        self.boot_root = self.root / "boot"
        self.outside_root = self.root / "outside"
        for d in (self.web_root, self.data_root, self.game_root, self.boot_root, self.outside_root):
            d.mkdir(parents=True, exist_ok=True)
        (self.game_root / "subdir").mkdir()

        self.web_html = b"<!doctype html><html><body>playgta6web</body></html>"
        (self.web_root / "index.html").write_bytes(self.web_html)

        self.game_a = _make_patterned_bytes(256 * 1024, seed=1)
        self.game_b = _make_patterned_bytes(192 * 1024, seed=2)
        self.data_c = _make_patterned_bytes(64 * 1024, seed=3)
        self.boot_pgim = _make_patterned_bytes(8192, seed=4)
        self.outside_secret = b"TOP-SECRET-OUTSIDE-ROOT-NEVER-READ"

        (self.game_root / "x64a.rpf").write_bytes(self.game_a)
        (self.game_root / "x64b.rpf").write_bytes(self.game_b)
        (self.data_root / "common.bin").write_bytes(self.data_c)
        (self.boot_root / "guest.pgim").write_bytes(self.boot_pgim)
        (self.boot_root / "disallowed.exe").write_bytes(b"MZ-FORBIDDEN")
        (self.outside_root / "secret.rpf").write_bytes(self.outside_secret)

        self.httpd = serve_local.create_server(
            "127.0.0.1",
            0,
            self.web_root,
            self.data_root,
            game_root=self.game_root,
            boot_root=self.boot_root,
            quiet=True,
        )
        self.port = self.httpd.server_address[1]
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=5)
        self._tmpdir.cleanup()

    def _post_batch(
        self,
        conn: http.client.HTTPConnection,
        payload: object,
        *,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        body = json.dumps(payload).encode("utf-8") if not isinstance(payload, (bytes, bytearray)) else bytes(payload)
        req_headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
        if headers:
            req_headers.update(headers)
        conn.request("POST", "/__pg6_range_batch", body=body, headers=req_headers)
        resp = conn.getresponse()
        data = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, data

    def test_multi_file_batch_preserves_order_headers_partial_eof_and_per_entry_errors(self) -> None:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            # OPTIONS check
            conn.request("OPTIONS", "/__pg6_range_batch")
            opt_resp = conn.getresponse()
            opt_resp.read()
            self.assertEqual(opt_resp.status, 204)
            self.assertIn("POST", opt_resp.getheader("Allow", ""))

            # Mixed interleaved ranges across multiple files + partial EOF + 416 + 404 + 403
            ranges = [
                {"path": "/game/x64a.rpf", "start": 100_000, "length": 4096},
                {"path": "/game/x64b.rpf", "start": 512, "length": 2048},
                {"path": "/game/x64a.rpf", "start": 0, "length": 1024},  # out-of-order offset in same file
                {"path": "/data/common.bin", "start": len(self.data_c) - 100, "length": 500},  # partial EOF
                {"path": "/game/x64b.rpf", "start": len(self.game_b), "length": 64},  # 416 at EOF
                {"path": "/game/x64a.rpf", "start": -5, "length": 64},  # 416 negative start
                {"path": "/game/x64a.rpf", "start": 0, "length": 0},  # 416 zero length
                {"path": "/game/missing.rpf", "start": 0, "length": 64},  # 404 missing
                {"path": "/game/subdir", "start": 0, "length": 64},  # 404 directory
                {"path": "/game/../outside/secret.rpf", "start": 0, "length": 32},  # 403 traversal
                {"path": "C:/Windows/win.ini", "start": 0, "length": 32},  # 403 absolute Windows path
                {"path": "/boot/disallowed.exe", "start": 0, "length": 12},  # 403 boot allowlist
                {"path": "/boot/guest.pgim", "start": 128, "length": 256},  # 206 allowed boot file
                {"path": "/index.html", "start": 0, "length": len(self.web_html)},  # 206 web file
                {"path": "/etc/passwd", "start": 0, "length": 64},  # 404 contained in web_root
            ]
            status, hdrs, raw = self._post_batch(conn, {"ranges": ranges})
            self.assertEqual(status, 200)
            self.assertEqual(hdrs.get("content-type"), "application/octet-stream")
            self.assertEqual(int(hdrs["content-length"]), len(raw))
            self.assertEqual(hdrs.get("cross-origin-opener-policy"), "same-origin")
            self.assertEqual(hdrs.get("cross-origin-embedder-policy"), "require-corp")
            self.assertEqual(hdrs.get("cross-origin-resource-policy"), "same-origin")
            self.assertEqual(hdrs.get("connection"), "keep-alive")

            decoded = range_batch_handler.decode_range_batch_response(raw)
            self.assertEqual(len(decoded), len(ranges))
            self.assertEqual(decoded[0], (206, 0, self.game_a[100_000 : 104_096]))
            self.assertEqual(decoded[1], (206, 0, self.game_b[512 : 2560]))
            self.assertEqual(decoded[2], (206, 0, self.game_a[0:1024]))
            self.assertEqual(decoded[3], (206, 0, self.data_c[-100:]))
            self.assertEqual(decoded[4], (416, 0, b""))
            self.assertEqual(decoded[5], (416, 0, b""))
            self.assertEqual(decoded[6], (416, 0, b""))
            self.assertEqual(decoded[7], (404, 0, b""))
            self.assertEqual(decoded[8], (404, 0, b""))
            self.assertEqual(decoded[9], (403, 0, b""))
            self.assertEqual(decoded[10], (403, 0, b""))
            self.assertEqual(decoded[11], (403, 0, b""))
            self.assertEqual(decoded[12], (206, 0, self.boot_pgim[128:384]))
            self.assertEqual(decoded[13], (206, 0, self.web_html))
            self.assertEqual(decoded[14], (404, 0, b""))
            self.assertNotIn(self.outside_secret, raw)
        finally:
            conn.close()

    def test_batch_rejects_over_64_ranges_and_malformed_json_and_escaping_symlink(self) -> None:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            # Exactly 64 ranges -> allowed
            exact64 = [{"path": "/game/x64a.rpf", "start": i * 64, "length": 64} for i in range(64)]
            st64, _, raw64 = self._post_batch(conn, {"ranges": exact64})
            self.assertEqual(st64, 200)
            dec64 = range_batch_handler.decode_range_batch_response(raw64)
            self.assertEqual(len(dec64), 64)
            for i, (code, flags, data) in enumerate(dec64):
                self.assertEqual((code, flags), (206, 0))
                self.assertEqual(data, self.game_a[i * 64 : (i + 1) * 64])

            # 65 ranges -> 400 Bad Request, keep-alive preserved after body consumed
            over65 = [{"path": "/game/x64a.rpf", "start": 0, "length": 16} for _ in range(65)]
            st65, _, raw65 = self._post_batch(conn, {"ranges": over65})
            self.assertEqual(st65, 400)
            self.assertFalse(json.loads(raw65)["ok"])

            # Empty batch -> 200 with count=0
            st0, _, raw0 = self._post_batch(conn, {"ranges": []})
            self.assertEqual(st0, 200)
            self.assertEqual(range_batch_handler.decode_range_batch_response(raw0), [])

            # Malformed JSON -> 400
            st_bad, _, _ = self._post_batch(conn, b"{not-json")
            self.assertEqual(st_bad, 400)

            # Escaping symlink test (skip only if OS denies symlink creation)
            escape_link = self.game_root / "escape.rpf"
            try:
                os.symlink(self.outside_root / "secret.rpf", escape_link)
            except OSError:
                escape_link = None
            if escape_link is not None:
                st_sym, _, raw_sym = self._post_batch(
                    conn, {"ranges": [{"path": "/game/escape.rpf", "start": 0, "length": 32}]}
                )
                self.assertEqual(st_sym, 200)
                dec_sym = range_batch_handler.decode_range_batch_response(raw_sym)
                self.assertEqual(dec_sym[0][0], 403)
                self.assertEqual(dec_sym[0][2], b"")
                self.assertNotIn(self.outside_secret, raw_sym)
        finally:
            conn.close()

    def test_batch_dedupes_unique_path_resolve_and_fd_borrow_once_per_batch(self) -> None:
        resolve_calls = 0
        borrow_calls = 0
        orig_resolve = serve_local.PlayGta6Handler._resolve_and_stat_path
        orig_borrow = range_stream_cache._CachedFileHandle.borrow_fd

        def _spy_resolve(handler_self, url_path: str):
            nonlocal resolve_calls
            resolve_calls += 1
            return orig_resolve(handler_self, url_path)

        def _spy_borrow(handle_self, *, hint_offset=None):
            nonlocal borrow_calls
            borrow_calls += 1
            return orig_borrow(handle_self, hint_offset=hint_offset)

        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            ranges = [{"path": "/game/x64a.rpf", "start": i * 256, "length": 128} for i in range(16)]
            with (
                mock.patch.object(serve_local.PlayGta6Handler, "_resolve_and_stat_path", _spy_resolve),
                mock.patch.object(range_stream_cache._CachedFileHandle, "borrow_fd", _spy_borrow),
            ):
                st, _, raw = self._post_batch(conn, {"ranges": ranges})
            self.assertEqual(st, 200)
            self.assertEqual(resolve_calls, 1)
            self.assertEqual(borrow_calls, 1)
            dec = range_batch_handler.decode_range_batch_response(raw)
            self.assertEqual(len(dec), 16)
            for i, (code, _flags, data) in enumerate(dec):
                self.assertEqual(code, 206)
                self.assertEqual(data, self.game_a[i * 256 : i * 256 + 128])
        finally:
            conn.close()

    def test_keepalive_pins_immutable_game_handles_caps_at_8_and_releases_on_disconnect(self) -> None:
        # Create 10 immutable /game/*.rpf files
        for idx in range(10):
            (self.game_root / f"pack_{idx}.rpf").write_bytes(_make_patterned_bytes(4096, seed=10 + idx))

        cache = self.httpd.file_handle_cache
        assert cache is not None

        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            # First GET pins /game/x64a.rpf on this keep-alive connection.
            conn.request("GET", "/game/x64a.rpf", headers={"Range": "bytes=0-1023"})
            r1 = conn.getresponse()
            self.assertEqual((r1.status, r1.read()), (206, self.game_a[:1024]))
            sock_fd = conn.sock.fileno()

            hits_after_first = cache.stats()["hits"]
            # 12 subsequent GETs + 3 POST batches on the same keep-alive connection must NOT
            # touch global cache.acquire() (zero global lock hits increment) and keep same socket.
            for i in range(12):
                off = (i + 1) * 1024
                conn.request("GET", "/game/x64a.rpf", headers={"Range": f"bytes={off}-{off + 511}"})
                r = conn.getresponse()
                self.assertEqual((r.status, r.read()), (206, self.game_a[off : off + 512]))
                self.assertEqual(conn.sock.fileno(), sock_fd)
            for i in range(3):
                st, _, raw = self._post_batch(
                    conn,
                    {"ranges": [{"path": "/game/x64a.rpf", "start": i * 512, "length": 256}]},
                )
                self.assertEqual(st, 200)
                self.assertEqual(
                    range_batch_handler.decode_range_batch_response(raw),
                    [(206, 0, self.game_a[i * 512 : i * 512 + 256])],
                )
                self.assertEqual(conn.sock.fileno(), sock_fd)
            self.assertEqual(cache.stats()["hits"], hits_after_first)

            # Touch 10 distinct /game/pack_*.rpf files: per-connection pin table must stay <= 8.
            for idx in range(10):
                conn.request("GET", f"/game/pack_{idx}.rpf", headers={"Range": "bytes=0-63"})
                r = conn.getresponse()
                self.assertEqual((r.status, len(r.read())), (206, 64))

            with cache._lock:
                pinned_refcounts = [e.refcount for e in cache._entries.values() if e.refcount > 0]
            # Unborrowed LRU entries have refcount=0; pinned entries hold refcount=1.
            self.assertLessEqual(len(pinned_refcounts), 8)
            self.assertEqual(len(pinned_refcounts), 8)
        finally:
            conn.close()

        # Wait briefly for the server worker thread to observe EOF and run finish().
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            with cache._lock:
                still_pinned = sum(1 for e in cache._entries.values() if e.refcount > 0)
            if still_pinned == 0:
                break
            time.sleep(0.02)
        with cache._lock:
            still_pinned = sum(1 for e in cache._entries.values() if e.refcount > 0)
        self.assertEqual(still_pinned, 0, "all pinned handles must be released on disconnect")

    def test_ttl_stat_cache_skips_lstat_and_invalidates_on_out_of_range_and_short_read(self) -> None:
        # 1. Verify repeat /game/*.rpf 206s skip os.lstat() during the 5s TTL window.
        lstat_calls = 0
        orig_lstat = os.lstat

        def _spy_lstat(path, *args, **kwargs):
            nonlocal lstat_calls
            lstat_calls += 1
            return orig_lstat(path, *args, **kwargs)

        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            # Cold request populates resolved_path_cache + _conn_path_cache + 5s TTL stat cache.
            conn.request("GET", "/game/x64a.rpf", headers={"Range": "bytes=0-255"})
            r0 = conn.getresponse()
            self.assertEqual((r0.status, r0.read()), (206, self.game_a[:256]))

            with mock.patch("os.lstat", side_effect=_spy_lstat):
                for i in range(1, 10):
                    off = i * 512
                    conn.request("GET", "/game/x64a.rpf", headers={"Range": f"bytes={off}-{off + 255}"})
                    r = conn.getresponse()
                    self.assertEqual((r.status, r.read()), (206, self.game_a[off : off + 256]))
                st_b, _, raw_b = self._post_batch(
                    conn,
                    {"ranges": [{"path": "/game/x64a.rpf", "start": 8192, "length": 128}]},
                )
                self.assertEqual(st_b, 200)
                self.assertEqual(
                    range_batch_handler.decode_range_batch_response(raw_b),
                    [(206, 0, self.game_a[8192 : 8320])],
                )
            self.assertEqual(lstat_calls, 0, "immutable /game/* 206s within 5s TTL should skip os.lstat()")

            # 2. Out-of-range check failure immediately invalidates cached stat and sees grown file.
            grow_path = self.game_root / "grow.rpf"
            grow_v1 = _make_patterned_bytes(1024, seed=41)
            grow_path.write_bytes(grow_v1)

            conn.request("GET", "/game/grow.rpf", headers={"Range": "bytes=0-255"})
            rg1 = conn.getresponse()
            self.assertEqual((rg1.status, rg1.read()), (206, grow_v1[:256]))

            # Grow file on disk during the 5s TTL window -> range past old EOF invalidates TTL stat!
            grow_v2 = _make_patterned_bytes(4096, seed=42)
            grow_path.write_bytes(grow_v2)

            conn.request("GET", "/game/grow.rpf", headers={"Range": "bytes=2048-3071"})
            rg2 = conn.getresponse()
            self.assertEqual((rg2.status, rg2.read()), (206, grow_v2[2048:3072]))

            # Same out-of-range invalidation path via POST /__pg6_range_batch
            grow_v3 = _make_patterned_bytes(8192, seed=43)
            grow_path.write_bytes(grow_v3)
            st_g3, _, raw_g3 = self._post_batch(
                conn, {"ranges": [{"path": "/game/grow.rpf", "start": 6144, "length": 512}]}
            )
            self.assertEqual(st_g3, 200)
            self.assertEqual(
                range_batch_handler.decode_range_batch_response(raw_g3),
                [(206, 0, grow_v3[6144:6656])],
            )

            # 3. Short read immediately invalidates cached stat & unpins handle.
            shrink_path = self.game_root / "shrink.rpf"
            shrink_v1 = _make_patterned_bytes(4096, seed=51)
            shrink_path.write_bytes(shrink_v1)

            conn.request("GET", "/game/shrink.rpf", headers={"Range": "bytes=0-255"})
            rs1 = conn.getresponse()
            self.assertEqual((rs1.status, rs1.read()), (206, shrink_v1[:256]))

            # Truncate file to 512 bytes while TTL stat still thinks it's 4096 bytes.
            with shrink_path.open("r+b") as f:
                f.truncate(512)

            st_sh, _, raw_sh = self._post_batch(
                conn, {"ranges": [{"path": "/game/shrink.rpf", "start": 1024, "length": 512}]}
            )
            self.assertEqual(st_sh, 200)
            self.assertEqual(range_batch_handler.decode_range_batch_response(raw_sh), [(416, 0, b"")])
            # Cached stat must be evicted immediately after short read.
            assert self.httpd.file_handle_cache is not None
            self.assertIsNone(
                self.httpd.file_handle_cache.get_cached_stat(os.path.realpath(shrink_path))
            )
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
