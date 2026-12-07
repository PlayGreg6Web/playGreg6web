#!/usr/bin/env python3
"""Tests for virtual /data/bcpack.pg6bcpak route, /api/status hasBcpackTables, and CLI resolution (#2419)."""

from __future__ import annotations

import http.client
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "server"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

import check_bcpack_tables as cbt  # noqa: E402
import range_batch_handler as rbh  # noqa: E402
import serve_local  # noqa: E402


def _synthetic_pg6bcpak(
    *,
    sections: dict[str, bytes] | None = None,
    version: int = 1,
    magic: bytes = b"PG6BCPAK",
) -> bytes:
    """Build a layout-valid all-zero synthetic .pg6bcpak container (never proprietary tables)."""
    if sections is None:
        sections = {tag: bytes(size) for tag, size in cbt.SECTION_SIZES.items()}
        sections["LANE"] = struct.pack("<I", 6) + bytes(20 * 6)
    offset = 16 + 16 * len(sections)
    directory, body = b"", b""
    for tag, payload in sections.items():
        directory += struct.pack("<4sIII", tag.encode("ascii"), 1, offset + len(body), len(payload))
        body += payload
    return magic + struct.pack("<II", version, len(sections)) + directory + body


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _request(
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, data
    finally:
        conn.close()


def _assert_coop_coep_headers(tc: unittest.TestCase, headers: dict[str, str]) -> None:
    tc.assertEqual(headers.get("cross-origin-opener-policy"), "same-origin")
    tc.assertEqual(headers.get("cross-origin-embedder-policy"), "require-corp")
    tc.assertEqual(headers.get("cross-origin-resource-policy"), "same-origin")


class TestVirtualBcpackRoute(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.web_root = self.root / "web"
        self.data_root = self.root / "local-data"
        self.outside_dir = self.root / "secret_host_outside_dir"
        self.web_root.mkdir()
        self.data_root.mkdir()
        self.outside_dir.mkdir()
        (self.web_root / "index.html").write_text("<!doctype html>", encoding="utf-8")
        self.payload = _synthetic_pg6bcpak()
        self.outside_file = self.outside_dir / "custom_tables.pg6bcpak"
        self.outside_file.write_bytes(self.payload)
        self._servers: list[serve_local.QuietThreadingHTTPServer] = []

    def tearDown(self) -> None:
        for srv in reversed(self._servers):
            srv.shutdown()
            srv.server_close()
        self._tmp.cleanup()

    def _start(self, *, bcpack_tables_file: Path | None = None) -> int:
        srv = serve_local.create_server(
            "127.0.0.1",
            0,
            self.web_root,
            self.data_root,
            bcpack_tables_file=bcpack_tables_file,
            quiet=True,
        )
        self._servers.append(srv)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return int(srv.server_address[1])

    def test_get_head_range_headers_and_zero_copy(self) -> None:
        port = self._start(bcpack_tables_file=self.outside_file)

        # GET full payload
        status, hdrs, body = _request(port, "GET", "/data/bcpack.pg6bcpak")
        self.assertEqual(status, 200)
        self.assertEqual(body, self.payload)
        self.assertEqual(hdrs.get("content-type"), "application/octet-stream")
        self.assertEqual(hdrs.get("accept-ranges"), "bytes")
        self.assertEqual(int(hdrs["content-length"]), len(self.payload))
        self.assertTrue(hdrs.get("etag"))
        _assert_coop_coep_headers(self, hdrs)

        # Query string still matches virtual route
        status_q, _, body_q = _request(port, "GET", "/data/bcpack.pg6bcpak?v=1")
        self.assertEqual(status_q, 200)
        self.assertEqual(body_q, self.payload)

        # HEAD returns metadata + empty body + COOP/COEP
        status_h, hdrs_h, body_h = _request(port, "HEAD", "/data/bcpack.pg6bcpak")
        self.assertEqual(status_h, 200)
        self.assertEqual(body_h, b"")
        self.assertEqual(int(hdrs_h["content-length"]), len(self.payload))
        _assert_coop_coep_headers(self, hdrs_h)

        # HTTP Range requests (explicit, suffix, open-ended)
        status_r, hdrs_r, body_r = _request(port, "GET", "/data/bcpack.pg6bcpak", headers={"Range": "bytes=0-31"})
        self.assertEqual(status_r, 206)
        self.assertEqual(body_r, self.payload[:32])
        self.assertEqual(hdrs_r.get("content-range"), f"bytes 0-31/{len(self.payload)}")
        _assert_coop_coep_headers(self, hdrs_r)

        status_s, hdrs_s, body_s = _request(port, "GET", "/data/bcpack.pg6bcpak", headers={"Range": "bytes=-16"})
        self.assertEqual(status_s, 206)
        self.assertEqual(body_s, self.payload[-16:])
        self.assertEqual(hdrs_s.get("content-range"), f"bytes {len(self.payload) - 16}-{len(self.payload) - 1}/{len(self.payload)}")

        # Out-of-bounds Range -> 416
        status_oob, hdrs_oob, _ = _request(
            port, "GET", "/data/bcpack.pg6bcpak", headers={"Range": f"bytes={len(self.payload) + 10}-"}
        )
        self.assertEqual(status_oob, 416)
        self.assertEqual(hdrs_oob.get("content-range"), f"bytes */{len(self.payload)}")
        _assert_coop_coep_headers(self, hdrs_oob)

        # Conditional headers: 304 and 412
        status_304, _, _ = _request(port, "GET", "/data/bcpack.pg6bcpak", headers={"If-None-Match": hdrs["etag"]})
        self.assertEqual(status_304, 304)
        status_412, _, _ = _request(port, "GET", "/data/bcpack.pg6bcpak", headers={"If-Match": '"wrong-etag"'})
        self.assertEqual(status_412, 412)

        # Batch Range endpoint also resolves virtual route cleanly
        batch_req = json.dumps({"ranges": [{"path": "/data/bcpack.pg6bcpak", "start": 0, "length": 16}]}).encode("utf-8")
        status_b, _, body_b = _request(
            port, "POST", "/__pg6_range_batch", headers={"Content-Type": "application/json"}, body=batch_req
        )
        self.assertEqual(status_b, 200)
        decoded = rbh.decode_range_batch_response(body_b)
        self.assertEqual(len(decoded), 1)
        self.assertEqual(decoded[0][0], 206)
        self.assertEqual(decoded[0][2], self.payload[:16])

        # Read-only: zero files copied into data_root
        self.assertEqual(list(self.data_root.iterdir()), [])

        # Non-matching /data/* and traversal paths stay 404
        for other in ("/data/other.pg6bcpak", "/data/../secret_host_outside_dir/custom_tables.pg6bcpak"):
            st_other, _, _ = _request(port, "GET", other)
            self.assertEqual(st_other, 404, f"expected 404 for {other}")

        # POST /data/bcpack.pg6bcpak -> 405
        st_post, _, _ = _request(port, "POST", "/data/bcpack.pg6bcpak", body=b"x")
        self.assertEqual(st_post, 405)

    def test_virtual_route_takes_precedence_over_data_dir_file(self) -> None:
        (self.data_root / "bcpack.pg6bcpak").write_bytes(b"STALE_LOCAL_DATA_BYTES")
        port = self._start(bcpack_tables_file=self.outside_file)
        status, _, body = _request(port, "GET", "/data/bcpack.pg6bcpak")
        self.assertEqual(status, 200)
        self.assertEqual(body, self.payload)

    def test_status_has_bcpack_tables_and_sanitization(self) -> None:
        # 1) Configured external file -> hasBcpackTables=True, zero host-path leakage
        port_on = self._start(bcpack_tables_file=self.outside_file)
        st, hdrs, raw = _request(port_on, "GET", "/api/status")
        self.assertEqual(st, 200)
        _assert_coop_coep_headers(self, hdrs)
        text = raw.decode("utf-8")
        data = json.loads(text)
        self.assertIs(data["hasBcpackTables"], True)
        for forbidden in (
            "secret_host_outside_dir",
            "custom_tables.pg6bcpak",
            str(self.outside_file),
            str(self.outside_file).replace("\\", "/"),
            str(self.root),
        ):
            self.assertNotIn(forbidden, text)

        # 2) Unconfigured + empty data_root -> hasBcpackTables=False, route=404
        port_off = self._start(bcpack_tables_file=None)
        st_off, _, raw_off = _request(port_off, "GET", "/api/status")
        self.assertEqual(st_off, 200)
        self.assertIs(json.loads(raw_off)["hasBcpackTables"], False)
        st_404, _, _ = _request(port_off, "GET", "/data/bcpack.pg6bcpak")
        self.assertEqual(st_404, 404)

        # 3) Unconfigured + local-data/bcpack.pg6bcpak present -> hasBcpackTables=True & served
        (self.data_root / "bcpack.pg6bcpak").write_bytes(self.payload)
        st_local, _, raw_local = _request(port_off, "GET", "/api/status")
        self.assertEqual(st_local, 200)
        self.assertIs(json.loads(raw_local)["hasBcpackTables"], True)
        st_get, _, body_get = _request(port_off, "GET", "/data/bcpack.pg6bcpak")
        self.assertEqual(st_get, 200)
        self.assertEqual(body_get, self.payload)

    def test_4mib_cap_and_non_regular_file_rejected(self) -> None:
        # Exactly 4 MiB is allowed
        exact_4m = self.outside_dir / "exact4m.pg6bcpak"
        exact_4m.write_bytes(b"A" * (4 * 1024 * 1024))
        port_ok = self._start(bcpack_tables_file=exact_4m)
        st_ok, hdrs_ok, _ = _request(port_ok, "HEAD", "/data/bcpack.pg6bcpak")
        self.assertEqual(st_ok, 200)
        self.assertEqual(int(hdrs_ok["content-length"]), 4 * 1024 * 1024)
        _, _, raw_ok = _request(port_ok, "GET", "/api/status")
        self.assertIs(json.loads(raw_ok)["hasBcpackTables"], True)

        # 4 MiB + 1 byte is rejected
        over_4m = self.outside_dir / "over4m.pg6bcpak"
        over_4m.write_bytes(b"B" * (4 * 1024 * 1024 + 1))
        port_big = self._start(bcpack_tables_file=over_4m)
        st_big, _, _ = _request(port_big, "GET", "/data/bcpack.pg6bcpak")
        self.assertEqual(st_big, 404)
        st_bigh, _, _ = _request(port_big, "HEAD", "/data/bcpack.pg6bcpak")
        self.assertEqual(st_bigh, 404)
        _, _, raw_big = _request(port_big, "GET", "/api/status")
        self.assertIs(json.loads(raw_big)["hasBcpackTables"], False)

        # Directory path is rejected
        port_dir = self._start(bcpack_tables_file=self.outside_dir)
        st_dir, _, _ = _request(port_dir, "GET", "/data/bcpack.pg6bcpak")
        self.assertEqual(st_dir, 404)
        _, _, raw_dir = _request(port_dir, "GET", "/api/status")
        self.assertIs(json.loads(raw_dir)["hasBcpackTables"], False)

        # Missing file is rejected
        port_miss = self._start(bcpack_tables_file=self.outside_dir / "missing.pg6bcpak")
        st_miss, _, _ = _request(port_miss, "GET", "/data/bcpack.pg6bcpak")
        self.assertEqual(st_miss, 404)
        _, _, raw_miss = _request(port_miss, "GET", "/api/status")
        self.assertIs(json.loads(raw_miss)["hasBcpackTables"], False)

        # Runtime replacement with oversized file immediately stops serving
        exact_4m.write_bytes(b"C" * (4 * 1024 * 1024 + 1))
        st_after, _, _ = _request(port_ok, "GET", "/data/bcpack.pg6bcpak")
        self.assertEqual(st_after, 404)
        _, _, raw_after = _request(port_ok, "GET", "/api/status")
        self.assertIs(json.loads(raw_after)["hasBcpackTables"], False)


class TestBcpackCliAndEnvResolution(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.repo = self.root / "fake_repo"
        self.repo.mkdir()
        self.outside = self.root / "private_user_folder"
        self.outside.mkdir()
        self.valid_cli = self.outside / "cli.pg6bcpak"
        self.valid_env = self.outside / "env.pg6bcpak"
        self.valid_dotenv = self.outside / "dotenv.pg6bcpak"
        self.payload = _synthetic_pg6bcpak()
        self.valid_cli.write_bytes(self.payload)
        self.valid_env.write_bytes(self.payload)
        self.valid_dotenv.write_bytes(self.payload)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_resolution_priority_and_sanitized_errors(self) -> None:
        env_file = self.repo / ".env"
        env_file.write_text(f"PLAYGTA6_BCPACK_TABLES={self.valid_dotenv}\n", encoding="utf-8")

        # 1. CLI beats env and .env
        active, err, warn = serve_local.resolve_server_bcpack_tables(
            self.valid_cli, repo_root=self.repo, env={"PLAYGTA6_BCPACK_TABLES": str(self.valid_env)}, env_file=env_file
        )
        self.assertEqual(active, self.valid_cli.resolve())
        self.assertIsNone(err)
        self.assertIsNone(warn)

        # 2. env beats .env
        active, err, warn = serve_local.resolve_server_bcpack_tables(
            None, repo_root=self.repo, env={"PLAYGTA6_BCPACK_TABLES": str(self.valid_env)}, env_file=env_file
        )
        self.assertEqual(active, self.valid_env.resolve())
        self.assertIsNone(err)
        self.assertIsNone(warn)

        # 3. .env used when CLI and env absent
        active, err, warn = serve_local.resolve_server_bcpack_tables(
            None, repo_root=self.repo, env={}, env_file=env_file
        )
        self.assertEqual(active, self.valid_dotenv.resolve())
        self.assertIsNone(err)
        self.assertIsNone(warn)

        # 4. Bad CLI fails with sanitized basename-only error (no host path!)
        bad_file = self.outside / "corrupt.pg6bcpak"
        bad_file.write_bytes(b"NOT_A_VALID_BCPACK_HEADER")
        active, err, warn = serve_local.resolve_server_bcpack_tables(
            bad_file, repo_root=self.repo, env={}, env_file=self.repo / "missing.env"
        )
        self.assertIsNone(active)
        self.assertIsNotNone(err)
        self.assertIsNone(warn)
        self.assertIn("corrupt.pg6bcpak", err or "")
        self.assertNotIn("private_user_folder", err or "")

        # 5. Bad env warns (basename-only) and returns active=None without error
        active, err, warn = serve_local.resolve_server_bcpack_tables(
            None, repo_root=self.repo, env={"PLAYGTA6_BCPACK_TABLES": str(bad_file)}, env_file=self.repo / "missing.env"
        )
        self.assertIsNone(active)
        self.assertIsNone(err)
        self.assertIsNotNone(warn)
        self.assertIn("corrupt.pg6bcpak", warn or "")
        self.assertNotIn("private_user_folder", warn or "")

        # 6. Default local-data/bcpack.pg6bcpak does not bleed via virtual route
        (self.repo / "local-data").mkdir()
        (self.repo / "local-data" / "bcpack.pg6bcpak").write_bytes(self.payload)
        active, err, warn = serve_local.resolve_server_bcpack_tables(
            None, repo_root=self.repo, env={}, env_file=self.repo / "missing.env"
        )
        self.assertIsNone(active)
        self.assertIsNone(err)
        self.assertIsNone(warn)

    def test_cli_subprocess_rejects_bad_flag_and_serves_valid_flag_and_env(self) -> None:
        bad_file = self.outside / "bad_cli.pg6bcpak"
        bad_file.write_bytes(b"BADMAGIC")
        web_dir = self.root / "web"
        data_dir = self.root / "data"
        web_dir.mkdir()
        data_dir.mkdir()
        (web_dir / "index.html").write_text("ok", encoding="utf-8")

        # Bad --bcpack-tables exits non-zero with sanitized stderr
        proc_bad = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "server" / "serve_local.py"),
                "--web",
                str(web_dir),
                "--data",
                str(data_dir),
                "--allow-stale",
                "--bcpack-tables",
                str(bad_file),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertNotEqual(proc_bad.returncode, 0)
        self.assertIn("bad_cli.pg6bcpak", proc_bad.stderr)
        self.assertNotIn("private_user_folder", proc_bad.stderr)

        # Valid PLAYGTA6_BCPACK_TABLES env starts server, serves virtual route, and exposes sanitized /api/status
        port = _pick_free_port()
        child_env = dict(os.environ)
        child_env["PLAYGTA6_BCPACK_TABLES"] = str(self.valid_env)
        proc = subprocess.Popen(
            [
                sys.executable,
                str(REPO_ROOT / "server" / "serve_local.py"),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--web",
                str(web_dir),
                "--data",
                str(data_dir),
                "--allow-stale",
                "--quiet",
            ],
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            deadline = time.monotonic() + 10.0
            status_payload = None
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    out, err = proc.communicate(timeout=2)
                    self.fail(f"serve_local exited early ({proc.returncode}): stdout={out!r} stderr={err!r}")
                try:
                    st, _, raw = _request(port, "GET", "/api/status")
                    if st == 200:
                        status_payload = raw.decode("utf-8")
                        break
                except OSError:
                    time.sleep(0.05)
            self.assertIsNotNone(status_payload, "server did not become ready in time")
            self.assertIs(json.loads(status_payload)["hasBcpackTables"], True)
            self.assertNotIn("private_user_folder", status_payload)
            st_b, hdrs_b, body_b = _request(port, "GET", "/data/bcpack.pg6bcpak")
            self.assertEqual(st_b, 200)
            self.assertEqual(body_b, self.payload)
            _assert_coop_coep_headers(self, hdrs_b)
            self.assertEqual(list(data_dir.iterdir()), [])
        finally:
            proc.terminate()
            try:
                stdout_txt, _ = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                stdout_txt, _ = proc.communicate(timeout=5)
            self.assertNotIn("private_user_folder", stdout_txt)


if __name__ == "__main__":
    unittest.main()
