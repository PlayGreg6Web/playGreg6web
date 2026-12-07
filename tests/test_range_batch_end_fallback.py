#!/usr/bin/env python3
"""Unit and HTTP tests for `POST /__pg6_range_batch` canonical `length` and inclusive `end` fallback."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from server import range_batch_handler, serve_local


def _make_pattern(size: int, seed: int) -> bytes:
    return bytes(((i * 53) ^ ((i >> 5) * 17) ^ seed) & 0xFF for i in range(size))


class TestParseBatchRangeEntryUnit(unittest.TestCase):
    def test_canonical_length_entries(self) -> None:
        self.assertEqual(
            range_batch_handler.parse_batch_range_entry({"path": "/game/a.rpf", "start": 0, "length": 512}),
            ("/game/a.rpf", 0, 512),
        )
        # Canonical length takes precedence when both length and end are supplied.
        self.assertEqual(
            range_batch_handler.parse_batch_range_entry({"path": "/game/a.rpf", "start": 10, "length": 32, "end": 999}),
            ("/game/a.rpf", 10, 32),
        )
        # Existing canonical out-of-range int start/length stay valid for per-entry 416 handling.
        self.assertEqual(
            range_batch_handler.parse_batch_range_entry({"path": "/game/a.rpf", "start": -5, "length": 64}),
            ("/game/a.rpf", -5, 64),
        )
        self.assertEqual(
            range_batch_handler.parse_batch_range_entry({"path": "/game/a.rpf", "start": 0, "length": 0}),
            ("/game/a.rpf", 0, 0),
        )

    def test_inclusive_end_fallback_entries(self) -> None:
        self.assertEqual(
            range_batch_handler.parse_batch_range_entry({"path": "/game/a.rpf", "start": 0, "end": 511}),
            ("/game/a.rpf", 0, 512),
        )
        self.assertEqual(
            range_batch_handler.parse_batch_range_entry({"path": "/game/a.rpf", "start": 128, "end": 128}),
            ("/game/a.rpf", 128, 1),
        )
        self.assertEqual(
            range_batch_handler.parse_batch_range_entry({"path": "/data/b.bin", "start": 4096, "end": 8191}),
            ("/data/b.bin", 4096, 4096),
        )

    def test_invalid_entries_rejected_cleanly(self) -> None:
        invalid_cases = [
            None,
            "not-a-dict",
            [],
            {},
            {"path": 123, "start": 0, "length": 10},
            {"path": "/game/a.rpf", "start": True, "length": 10},
            {"path": "/game/a.rpf", "start": 0, "length": False},
            {"path": "/game/a.rpf", "start": 0, "length": None},
            {"path": "/game/a.rpf", "start": 0, "length": None, "end": 10},
            {"path": "/game/a.rpf", "start": 0, "length": "10"},
            {"path": "/game/a.rpf", "start": 0, "length": 10.5},
            {"path": "/game/a.rpf", "start": 0},  # neither length nor end
            {"path": "/game/a.rpf", "start": 100, "end": 99},  # end < start
            {"path": "/game/a.rpf", "start": 0, "end": -1},  # negative end
            {"path": "/game/a.rpf", "start": -1, "end": 10},  # negative start with end fallback
            {"path": "/game/a.rpf", "start": -5, "end": -1},  # both negative with end fallback
            {"path": "/game/a.rpf", "start": 0, "end": True},  # bool end
            {"path": "/game/a.rpf", "start": 0, "end": 10.5},  # float end
            {"path": "/game/a.rpf", "start": 0, "end": "10"},  # string end
            {"path": "/game/a.rpf", "start": 0, "end": None},  # null end
        ]
        for case in invalid_cases:
            with self.subTest(case=case):
                self.assertIsNone(range_batch_handler.parse_batch_range_entry(case))


class TestRangeBatchEndFallbackHTTP(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)
        self.web_root = self.root / "web"
        self.data_root = self.root / "data"
        self.game_root = self.root / "game"
        self.boot_root = self.root / "boot"
        for d in (self.web_root, self.data_root, self.game_root, self.boot_root):
            d.mkdir(parents=True, exist_ok=True)

        self.game_a = _make_pattern(32 * 1024, seed=7)
        self.game_b = _make_pattern(12 * 1024, seed=13)
        self.data_c = _make_pattern(4096, seed=19)
        (self.web_root / "index.html").write_bytes(b"<!doctype html>")
        (self.game_root / "x64a.rpf").write_bytes(self.game_a)
        (self.game_root / "x64b.rpf").write_bytes(self.game_b)
        (self.data_root / "common.bin").write_bytes(self.data_c)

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

    def _post(self, conn: http.client.HTTPConnection, payload: object) -> tuple[int, bytes]:
        body = json.dumps(payload).encode("utf-8")
        conn.request(
            "POST",
            "/__pg6_range_batch",
            body=body,
            headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
        )
        resp = conn.getresponse()
        return resp.status, resp.read()

    def test_inclusive_end_fallback_matches_canonical_length_and_supports_mixed_batches(self) -> None:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            end_ranges = [
                {"path": "/game/x64a.rpf", "start": 0, "end": 511},
                {"path": "/game/x64a.rpf", "start": 1000, "end": 1000},  # 1 byte inclusive
                {"path": "/game/x64b.rpf", "start": 4096, "end": 8191},
                {"path": "/data/common.bin", "start": 4000, "end": 4999},  # partial EOF
                {"path": "/game/x64b.rpf", "start": len(self.game_b), "end": len(self.game_b) + 15},  # 416
                {"path": "/game/missing.rpf", "start": 0, "end": 31},  # 404
            ]
            length_ranges = [
                {"path": "/game/x64a.rpf", "start": 0, "length": 512},
                {"path": "/game/x64a.rpf", "start": 1000, "length": 1},
                {"path": "/game/x64b.rpf", "start": 4096, "length": 4096},
                {"path": "/data/common.bin", "start": 4000, "length": 1000},
                {"path": "/game/x64b.rpf", "start": len(self.game_b), "length": 16},
                {"path": "/game/missing.rpf", "start": 0, "length": 32},
            ]

            st_end, raw_end = self._post(conn, {"ranges": end_ranges})
            st_len, raw_len = self._post(conn, {"ranges": length_ranges})
            self.assertEqual(st_end, 200)
            self.assertEqual(st_len, 200)
            self.assertEqual(raw_end, raw_len)

            decoded = range_batch_handler.decode_range_batch_response(raw_end)
            self.assertEqual(decoded[0], (206, 0, self.game_a[0:512]))
            self.assertEqual(decoded[1], (206, 0, self.game_a[1000:1001]))
            self.assertEqual(decoded[2], (206, 0, self.game_b[4096:8192]))
            self.assertEqual(decoded[3], (206, 0, self.data_c[4000:]))
            self.assertEqual(decoded[4], (416, 0, b""))
            self.assertEqual(decoded[5], (404, 0, b""))

            # Mixed canonical length + inclusive end in the same batch
            mixed = [
                {"path": "/game/x64a.rpf", "start": 64, "length": 128},
                {"path": "/game/x64b.rpf", "start": 128, "end": 255},
                {"path": "/data/common.bin", "start": 0, "length": 64, "end": 999},  # length wins
            ]
            st_mix, raw_mix = self._post(conn, {"ranges": mixed})
            self.assertEqual(st_mix, 200)
            self.assertEqual(
                range_batch_handler.decode_range_batch_response(raw_mix),
                [
                    (206, 0, self.game_a[64:192]),
                    (206, 0, self.game_b[128:256]),
                    (206, 0, self.data_c[0:64]),
                ],
            )
        finally:
            conn.close()

    def test_invalid_end_fallback_returns_400_and_preserves_keepalive(self) -> None:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            bad_entries = [
                {"path": "/game/x64a.rpf", "start": 500, "end": 499},
                {"path": "/game/x64a.rpf", "start": -1, "end": 10},
                {"path": "/game/x64a.rpf", "start": 0, "end": -1},
                {"path": "/game/x64a.rpf", "start": 0, "end": True},
                {"path": "/game/x64a.rpf", "start": 0, "end": 12.5},
                {"path": "/game/x64a.rpf", "start": 0, "end": "100"},
                {"path": "/game/x64a.rpf", "start": 0, "length": None, "end": 10},
                {"path": "/game/x64a.rpf", "start": 0},
            ]
            for entry in bad_entries:
                with self.subTest(entry=entry):
                    status, raw = self._post(conn, {"ranges": [entry]})
                    self.assertEqual(status, 400)
                    body = json.loads(raw)
                    self.assertFalse(body["ok"])

            # Keep-alive connection still handles a valid request cleanly afterwards.
            st_ok, raw_ok = self._post(conn, {"ranges": [{"path": "/game/x64a.rpf", "start": 0, "length": 32}]})
            self.assertEqual(st_ok, 200)
            self.assertEqual(
                range_batch_handler.decode_range_batch_response(raw_ok),
                [(206, 0, self.game_a[:32])],
            )
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
