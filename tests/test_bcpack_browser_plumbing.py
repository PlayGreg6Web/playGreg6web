#!/usr/bin/env python3
"""Unit and integration tests for Wave 4 / R12 browser BCPack configuration & diagnostics (#2419)."""

from __future__ import annotations

import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import bcpack_browser_config as bbc  # noqa: E402
import browser_boot_diagnostics as bbd  # noqa: E402
import check_bcpack_tables as cbt  # noqa: E402
import run_browser_boot as rbb  # noqa: E402
import stage_browser_boot as sbb  # noqa: E402

POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")


def _synthetic_pg6bcpak(
    sections: dict[str, bytes] | None = None,
    *,
    version: int = 1,
    magic: bytes = b"PG6BCPAK",
) -> bytes:
    """Layout-only synthetic container (all-zero payloads, never real tables)."""
    if sections is None:
        sections = {tag: bytes(size) for tag, size in cbt.SECTION_SIZES.items()}
        sections["LANE"] = struct.pack("<I", 6) + bytes(20 * 6)
    offset = 16 + 16 * len(sections)
    directory, body = b"", b""
    for tag, payload in sections.items():
        directory += struct.pack("<4sIII", tag.encode("ascii"), 1, offset + len(body), len(payload))
        body += payload
    return magic + struct.pack("<II", version, len(sections)) + directory + body


def _make_mini_repo(root: Path) -> dict[str, Path]:
    repo = root / "repo"
    (repo / "web" / "dist").mkdir(parents=True)
    (repo / "web" / "dist" / "runtime.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
    (repo / "web" / "dist" / "runtime.js").write_text("// stub\n", encoding="utf-8")
    (repo / "work" / "recomp_build").mkdir(parents=True)
    (repo / "work" / "recomp_build" / "program-manifest.json").write_text("{}", encoding="utf-8")
    (repo / "work" / "browser-boot" / "runs").mkdir(parents=True)
    (repo / "local-data").mkdir(parents=True)
    chrome = root / "fake-chrome.exe"
    chrome.write_bytes(b"MZ")
    return {
        "repo": repo,
        "chrome": chrome,
        "boot": repo / "work" / "recomp_build",
        "runs": repo / "work" / "browser-boot" / "runs",
    }


class FakeProc:
    def __init__(self) -> None:
        self.pid = None
        self.returncode: int | None = None

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.returncode = 0

    def kill(self) -> None:
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


class TestBcpackBrowserConfigHelper(unittest.TestCase):
    def test_validate_boot_options_bcpack_tables_accepts_and_rejects(self) -> None:
        for valid in ("", False, "/data/bcpack.pg6bcpak", "/data/sub/tables_v1-ok.pg6bcpak", "/data/UPPER.PG6BCPAK"):
            ok, normalized, err = bbc.validate_boot_options_bcpack_tables(valid)
            self.assertTrue(ok, f"expected valid: {valid!r} (err={err})")
            self.assertEqual(normalized, valid)
            self.assertIsNone(err)

        rejected: list[Any] = [
            True,
            None,
            0,
            1,
            [],
            {},
            "   ",
            "/data/../bcpack.pg6bcpak",
            "/data/a/../b.pg6bcpak",
            "/data/foo..bar.pg6bcpak",
            "/data/sub\\bcpack.pg6bcpak",
            "C:/data/bcpack.pg6bcpak",
            "C:\\Users\\alice\\bcpack.pg6bcpak",
            "/Users/alice/bcpack.pg6bcpak",
            "/boot/bcpack.pg6bcpak",
            "local-data/bcpack.pg6bcpak",
            "bcpack.pg6bcpak",
            "/data/.pg6bcpak",
            "/data/bcpack.bin",
            "/data//bcpack.pg6bcpak",
            "/data/bcpack.pg6bcpak?x=1",
            "/data/bcpack.pg6bcpak#frag",
            "/data/bcpack.pg6bcpak\n",
            "/data/with space.pg6bcpak",
        ]
        for bad in rejected:
            ok, normalized, err = bbc.validate_boot_options_bcpack_tables(bad)
            self.assertFalse(ok, f"expected rejection for {bad!r}")
            self.assertIsNone(normalized)
            self.assertIsInstance(err, str)

    def test_resolution_priority_cli_env_dotenv_default_none(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            (repo / "local-data").mkdir(parents=True)

            cli_file = root / "cli.pg6bcpak"
            env_file = root / "env.pg6bcpak"
            dotenv_file = root / "dotenv.pg6bcpak"
            default_file = repo / "local-data" / "bcpack.pg6bcpak"

            for p in (cli_file, env_file, dotenv_file, default_file):
                p.write_bytes(_synthetic_pg6bcpak())

            (repo / ".env").write_text(
                f'# comment\nPLAYGTA6_BCPACK_TABLES="{dotenv_file}"\n',
                encoding="utf-8",
            )

            # 1. CLI wins over env, .env, and local-data default
            res_cli = bbc.resolve_bcpack_tables(
                cli_path=cli_file,
                env={"PLAYGTA6_BCPACK_TABLES": str(env_file)},
                repo_root=repo,
            )
            self.assertTrue(res_cli.valid)
            self.assertEqual(res_cli.source, "cli")
            self.assertEqual(res_cli.active_path, cli_file.resolve())
            self.assertEqual(res_cli.label, "cli.pg6bcpak")
            self.assertEqual(res_cli.formats, ("BC1", "BC3", "BC4", "BC5", "BC6H", "BC7"))
            self.assertEqual(len(res_cli.sha256 or ""), 64)

            # 2. Env wins over .env and default
            res_env = bbc.resolve_bcpack_tables(
                env={"PLAYGTA6_BCPACK_TABLES": str(env_file)},
                repo_root=repo,
            )
            self.assertTrue(res_env.valid)
            self.assertEqual(res_env.source, "env")
            self.assertEqual(res_env.active_path, env_file.resolve())
            self.assertEqual(res_env.label, "env.pg6bcpak")

            # 3. .env wins over local-data default
            res_dotenv = bbc.resolve_bcpack_tables(env={}, repo_root=repo)
            self.assertTrue(res_dotenv.valid)
            self.assertEqual(res_dotenv.source, "dotenv")
            self.assertEqual(res_dotenv.active_path, dotenv_file.resolve())
            self.assertEqual(res_dotenv.label, "dotenv.pg6bcpak")

            # 4. Existing local-data/bcpack.pg6bcpak fallback
            (repo / ".env").unlink()
            res_default = bbc.resolve_bcpack_tables(env={}, repo_root=repo)
            self.assertTrue(res_default.valid)
            self.assertEqual(res_default.source, "default")
            self.assertEqual(res_default.active_path, default_file.resolve())
            self.assertEqual(res_default.label, "bcpack.pg6bcpak")

            # 5. None when nothing configured or present
            default_file.unlink()
            res_none = bbc.resolve_bcpack_tables(env={}, repo_root=repo)
            self.assertFalse(res_none.valid)
            self.assertEqual(res_none.source, "none")
            self.assertIsNone(res_none.active_path)
            self.assertIsNone(res_none.error)
            self.assertIsNone(res_none.warning)

    def test_validation_errors_are_sanitized_basename_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            secret_dir = Path(td) / "secret_host_folder_99"
            secret_dir.mkdir()

            missing = secret_dir / "missing_tbl.pg6bcpak"
            bad_magic = secret_dir / "bad_magic.pg6bcpak"
            bad_magic.write_bytes(b"NOT_BCPACK")
            oversized = secret_dir / "huge.pg6bcpak"
            oversized.write_bytes(b"\x00" * (bbc.MAX_BCPACK_TABLES_BYTES + 1))

            for path, expected_sub in (
                (missing, "not found"),
                (bad_magic, "magic"),
                (oversized, "4 MiB"),
            ):
                res = bbc.resolve_bcpack_tables(cli_path=path, env={}, repo_root=Path(td))
                self.assertFalse(res.valid)
                self.assertIsNone(res.active_path)
                self.assertIsNotNone(res.error)
                assert res.error is not None
                self.assertIn(path.name, res.error)
                self.assertIn(expected_sub, res.error)
                self.assertNotIn("secret_host_folder_99", res.error)
                self.assertNotIn(str(secret_dir), res.error)
                d = json.dumps(res.to_sanitized_dict())
                self.assertNotIn("secret_host_folder_99", d)
                self.assertNotIn(str(secret_dir), d)

    def test_resolve_for_browser_boot_raises_on_cli_warns_on_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad = root / "corrupt.pg6bcpak"
            bad.write_bytes(b"bad")

            with self.assertRaises(rbb.RunnerError) as cm:
                bbc.resolve_for_browser_boot(bad, {}, root, rbb.RunnerError, io.StringIO())
            self.assertIn("corrupt.pg6bcpak", str(cm.exception))
            self.assertNotIn(str(root), str(cm.exception))

            warn_buf = io.StringIO()
            res = bbc.resolve_for_browser_boot(
                None, {"PLAYGTA6_BCPACK_TABLES": str(bad)}, root, rbb.RunnerError, warn_buf
            )
            self.assertFalse(res.valid)
            self.assertIsNone(res.active_path)
            self.assertIn("warning (env)", warn_buf.getvalue())
            self.assertIn("corrupt.pg6bcpak", warn_buf.getvalue())
            self.assertNotIn(str(root), warn_buf.getvalue())

    def test_server_popen_kwargs(self) -> None:
        self.assertEqual(bbc.server_popen_kwargs(None), {})
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "t.pg6bcpak"
            p.write_bytes(b"x")
            kw = bbc.server_popen_kwargs(p, base_env={"FOO": "bar"})
            self.assertIn("env", kw)
            self.assertEqual(kw["env"]["FOO"], "bar")
            self.assertEqual(kw["env"][bbc.BCPACK_TABLES_ENV], str(p.resolve()))

    def test_cli_entrypoint_json_print_path_and_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            good = root / "ok.pg6bcpak"
            good.write_bytes(_synthetic_pg6bcpak())
            bad = root / "bad.pg6bcpak"
            bad.write_bytes(b"nope")

            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = bbc.main(["--repo", str(root), "--bcpack-tables", str(good), "--json"])
            self.assertEqual(rc, 0, err.getvalue())
            payload = json.loads(out.getvalue())
            self.assertTrue(payload["valid"])
            self.assertEqual(payload["label"], "ok.pg6bcpak")
            self.assertNotIn(str(root), out.getvalue())

            out2, err2 = io.StringIO(), io.StringIO()
            with redirect_stdout(out2), redirect_stderr(err2):
                rc2 = bbc.main(["--repo", str(root), "--bcpack-tables", str(good), "--print-path"])
            self.assertEqual(rc2, 0, err2.getvalue())
            self.assertEqual(out2.getvalue().strip(), str(good.resolve()))

            out3, err3 = io.StringIO(), io.StringIO()
            with redirect_stdout(out3), redirect_stderr(err3):
                rc3 = bbc.main(["--repo", str(root), "--bcpack-tables", str(bad), "--print-path"])
            self.assertEqual(rc3, 1)
            self.assertIn("bad.pg6bcpak", err3.getvalue())
            self.assertNotIn(str(root), err3.getvalue())


class TestBootOptionsBcpackTablesValidation(unittest.TestCase):
    def test_run_browser_boot_and_stage_browser_boot_allow_and_validate_bcpack_tables(self) -> None:
        self.assertIn("bcpack_tables", rbb.BOOT_OPTIONS_ALLOWED_KEYS)
        self.assertIn("bcpack_tables", sbb.BOOT_OPTIONS_ALLOWED_KEYS)

        for val in ("", False, "/data/bcpack.pg6bcpak", "/data/custom/v1.pg6bcpak"):
            rbb_opts = rbb.parse_and_validate_boot_options(boot_options={"bcpack_tables": val})
            self.assertEqual(rbb_opts, {"bcpack_tables": val})
            sbb_ok, sbb_opts, sbb_errs = sbb.parse_and_validate_boot_options(boot_options={"bcpack_tables": val})
            self.assertTrue(sbb_ok, f"stage_browser_boot rejected {val!r}: {sbb_errs}")
            self.assertEqual(sbb_opts, {"bcpack_tables": val})
            self.assertEqual(sbb_errs, [])

        for bad in (True, None, 42, "/data/../escape.pg6bcpak", "C:\\bcpack.pg6bcpak", "/boot/a.pg6bcpak", "local-data/bcpack.pg6bcpak"):
            with self.assertRaises(rbb.RunnerError, msg=f"run_browser_boot should reject {bad!r}"):
                rbb.parse_and_validate_boot_options(boot_options={"bcpack_tables": bad})
            sbb_ok, sbb_opts, sbb_errs = sbb.parse_and_validate_boot_options(boot_options={"bcpack_tables": bad})
            self.assertFalse(sbb_ok, f"stage_browser_boot should reject {bad!r}")
            self.assertIsNone(sbb_opts)
            self.assertTrue(sbb_errs)


class TestRunBrowserBootBcpackPlumbing(unittest.TestCase):
    def test_dry_run_valid_and_invalid_bcpack_tables(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _make_mini_repo(Path(td))
            secret = Path(td) / "host_secret_dir"
            secret.mkdir()
            good = secret / "my_tables.pg6bcpak"
            good.write_bytes(_synthetic_pg6bcpak())
            bad = secret / "broken.pg6bcpak"
            bad.write_bytes(b"corrupt")

            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = rbb.main(
                    ["--trust-build", "--dry-run", "--name", "bcpack-ok", "--bcpack-tables", str(good)],
                    chrome_discoverer=lambda *a, **k: fx["chrome"],
                    ram_detector=lambda: 32.0,
                    env={},
                    repo_root=fx["repo"],
                )
            self.assertEqual(code, 0, err.getvalue())
            payload = json.loads(out.getvalue())
            self.assertTrue(payload["bcpack_tables"]["valid"])
            self.assertEqual(payload["bcpack_tables"]["source"], "cli")
            self.assertEqual(payload["bcpack_tables"]["label"], "my_tables.pg6bcpak")
            self.assertIn("BC7", payload["bcpack_tables"]["formats"])
            self.assertNotIn("host_secret_dir", out.getvalue())

            # Bad explicit --bcpack-tables fails with exit code 2 and sanitized error
            out2, err2 = io.StringIO(), io.StringIO()
            with redirect_stdout(out2), redirect_stderr(err2):
                code2 = rbb.main(
                    ["--trust-build", "--dry-run", "--name", "bcpack-bad", "--bcpack-tables", str(bad)],
                    chrome_discoverer=lambda *a, **k: fx["chrome"],
                    ram_detector=lambda: 32.0,
                    env={},
                    repo_root=fx["repo"],
                )
            self.assertEqual(code2, 2)
            self.assertIn("broken.pg6bcpak", err2.getvalue())
            self.assertNotIn("host_secret_dir", err2.getvalue())

            # Bad env var warns and continues cleanly
            out3, err3 = io.StringIO(), io.StringIO()
            with redirect_stdout(out3), redirect_stderr(err3):
                code3 = rbb.main(
                    ["--trust-build", "--dry-run", "--name", "bcpack-env-warn"],
                    chrome_discoverer=lambda *a, **k: fx["chrome"],
                    ram_detector=lambda: 32.0,
                    env={"PLAYGTA6_BCPACK_TABLES": str(bad)},
                    repo_root=fx["repo"],
                )
            self.assertEqual(code3, 0, err3.getvalue())
            self.assertIn("broken.pg6bcpak", err3.getvalue())
            self.assertNotIn("host_secret_dir", err3.getvalue())
            payload3 = json.loads(out3.getvalue())
            self.assertFalse(payload3["bcpack_tables"]["valid"])

    def test_server_subprocess_receives_bcpack_env_var(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _make_mini_repo(Path(td))
            tables = fx["repo"] / "local-data" / "bcpack.pg6bcpak"
            tables.write_bytes(_synthetic_pg6bcpak())
            popen_calls: list[tuple[list[str], dict[str, Any]]] = []

            def fake_popen(cmd, **kwargs):
                popen_calls.append((list(cmd), dict(kwargs)))
                return FakeProc()

            class QuickCdp:
                def __init__(self, _ws: str) -> None:
                    pass

                def connect(self) -> None:
                    pass

                def close(self) -> None:
                    pass

                def send(self, method: str, params: dict[str, Any] | None = None, timeout: float | None = None):
                    if method == "Runtime.evaluate":
                        return {
                            "result": {
                                "value": {
                                    "readyState": "complete",
                                    "bootState": {"bootMode": "real-wasm64", "presentCount": 1, "gpu": {"presentCount": 1}},
                                    "tracerSummary": {"stage": "FIRST_PRESENT", "milestones": []},
                                    "hud": {"stage": "FIRST_PRESENT", "status": "ok", "logLines": []},
                                }
                            }
                        }
                    return {}

                def drain_events(self, timeout: float = 0.0) -> list[dict[str, Any]]:
                    return []

            def session_shim(**kw):
                return rbb.run_browser_session(
                    **kw,
                    popen_fn=fake_popen,
                    cdp_factory=QuickCdp,
                    wait_server_fn=lambda *a, **k: {"status_code": 200, "coop": "same-origin", "coep": "require-corp"},
                    wait_cdp_fn=lambda *a, **k: "ws://127.0.0.1:9222/devtools/page/1",
                )

            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = rbb.main(
                    ["--trust-build", "--duration-s", "0.1", "--name", "bcpack-server-env"],
                    session_runner=session_shim,
                    chrome_discoverer=lambda *a, **k: fx["chrome"],
                    ram_detector=lambda: 32.0,
                    env={},
                    repo_root=fx["repo"],
                )
            self.assertEqual(code, 0, err.getvalue())
            server_calls = [(c, kw) for c, kw in popen_calls if any("serve_local.py" in str(a) for a in c)]
            chrome_calls = [(c, kw) for c, kw in popen_calls if str(fx["chrome"]) in str(c[0])]
            self.assertEqual(len(server_calls), 1)
            self.assertEqual(len(chrome_calls), 1)
            self.assertEqual(server_calls[0][1]["env"][bbc.BCPACK_TABLES_ENV], str(tables.resolve()))
            self.assertNotIn("env", chrome_calls[0][1])


class TestBrowserBootDiagnosticsBcpackParity(unittest.TestCase):
    def test_dstorage_preserves_bcpack_fields_and_formats_digest_loaded_and_unloaded(self) -> None:
        unloaded_raw = {
            "dstorage": {
                "requests_submitted": 500,
                "requests_completed": 36,
                "requests_failed": 464,
                "bytes_delivered": 2_097_152,
                "submits": 12,
                "physical_page_requests": 464,
                "decompressed_requests": 36,
                "bcpack_requests": 464,
                "bcpack_decoded": 0,
                "bcpack_tables_loaded": False,
                "bcpack_formats": "",
                "debug_state": "queues=1",
            }
        }
        s_unloaded = bbd.summarize_runtime_diagnostics(unloaded_raw)
        assert s_unloaded is not None
        ds_u = s_unloaded["dstorage"]
        self.assertIs(ds_u["bcpack_tables_loaded"], False)
        self.assertEqual(ds_u["bcpack_formats"], "")
        self.assertEqual(ds_u["requests_submitted"], 500)
        self.assertEqual(ds_u["physical_page_requests"], 464)
        self.assertEqual(ds_u["decompressed_requests"], 36)

        dig_u = "\n".join(bbd.format_runtime_diagnostics_digest(s_unloaded))
        self.assertIn("bcpack=0/464 (tables=none)", dig_u)
        self.assertIn("submitted=500", dig_u)
        self.assertIn("phys_pages=464", dig_u)
        self.assertIn("decompressed=36", dig_u)

        loaded_raw = {
            "dstorage": {
                "requests_submitted": 500,
                "requests_completed": 500,
                "requests_failed": 0,
                "bytes_delivered": 64_000_000,
                "submits": 12,
                "physical_page_requests": 464,
                "decompressed_requests": 500,
                "bcpack_requests": 464,
                "bcpack_decoded": 464,
                "bcpack_tables_loaded": True,
                "bcpack_formats": "BC1, BC3, BC4, BC5, BC6H, BC7",
                "debug_state": "queues=1",
            }
        }
        s_loaded = bbd.summarize_runtime_diagnostics(loaded_raw)
        assert s_loaded is not None
        ds_l = s_loaded["dstorage"]
        self.assertIs(ds_l["bcpack_tables_loaded"], True)
        self.assertEqual(ds_l["bcpack_formats"], "BC1, BC3, BC4, BC5, BC6H, BC7")
        self.assertEqual(ds_l["requests_submitted"], 500)
        self.assertEqual(ds_l["physical_page_requests"], 464)
        self.assertEqual(ds_l["decompressed_requests"], 500)

        dig_l = "\n".join(bbd.format_runtime_diagnostics_digest(s_loaded))
        self.assertIn("bcpack=464/464 (tables=BC1,BC3,BC4,BC5,BC6H,BC7)", dig_l)

        # End-to-end boot-report.json + digest.txt via run_browser_boot
        sess = rbb.BrowserSessionResult(
            ok=True,
            exit_code=0,
            status="ok",
            elapsed_ms=1000.0,
            final_probe={
                "bootState": {
                    "bootMode": "real-wasm64",
                    "presentCount": 3,
                    "gpu": {"presentCount": 3},
                    "runtimeDiagnostics": loaded_raw,
                },
                "tracerSummary": {"stage": "FIRST_PRESENT", "milestones": []},
                "hud": {"stage": "FIRST_PRESENT", "status": "ok", "logLines": []},
            },
        )
        report = rbb.build_boot_report(sess, smoke=False, preset="smoke")
        self.assertIs(report["runtime_diagnostics"]["dstorage"]["bcpack_tables_loaded"], True)
        self.assertEqual(report["runtime_diagnostics"]["dstorage"]["bcpack_formats"], "BC1, BC3, BC4, BC5, BC6H, BC7")
        self.assertEqual(report["runtime_diagnostics"]["dstorage"]["requests_submitted"], 500)
        self.assertEqual(report["runtime_diagnostics"]["dstorage"]["physical_page_requests"], 464)
        self.assertEqual(report["runtime_diagnostics"]["dstorage"]["decompressed_requests"], 500)
        self.assertIn("bcpack=464/464 (tables=BC1,BC3,BC4,BC5,BC6H,BC7)", rbb.digest(report, 0))

    def test_dstorage_sanitizes_hostile_bcpack_formats_and_ignores_malformed_types(self) -> None:
        raw = {
            "dstorage": {
                "requests_completed": 1,
                "bcpack_tables_loaded": "not-a-bool",
                "bcpack_formats": r"BC7 C:\Users\alice\secret.pg6bcpak",
                "requests_submitted": -5,
                "physical_page_requests": True,
                "decompressed_requests": 2.5,
            }
        }
        summary = bbd.summarize_runtime_diagnostics(raw)
        assert summary is not None
        ds = summary["dstorage"]
        self.assertNotIn("bcpack_tables_loaded", ds)
        self.assertNotIn("requests_submitted", ds)
        self.assertNotIn("physical_page_requests", ds)
        self.assertNotIn("decompressed_requests", ds)
        self.assertNotIn("C:", ds["bcpack_formats"])
        self.assertNotIn("alice", ds["bcpack_formats"])


@unittest.skipUnless(POWERSHELL and os.name == "nt", "needs Windows PowerShell")
class TestPlayLocalBcpackTablesDryRun(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        (self.tmp / "prebuilt.json").write_text(json.dumps({"commit": "0" * 40, "built_at": "x"}), encoding="utf-8")
        staged = self.tmp / "build" / "staged-shaders"
        staged.mkdir(parents=True)
        (staged / "s.pack").write_bytes(b"x")

    def _run_play_local(self, *args: str, env_overrides: dict[str, str | None] | None = None) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env.pop("PLAYGTA6_BCPACK_TABLES", None)
        env.update(
            GIT_TERMINAL_PROMPT="0",
            PLAYGTA6_EXE=r"C:\fake\game.exe",
            GTA6_GAME_DIR=r"C:\fake\pkg",
        )
        if env_overrides:
            for k, v in env_overrides.items():
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = v
        return subprocess.run(
            [
                POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                "-File", str(REPO_ROOT / "tools" / "play_local.ps1"),
                "-DryRun", "-Prebuilt", "-PrebuiltDir", str(self.tmp), "-Name", "bc-dry",
                *args,
            ],
            capture_output=True, text=True, env=env, timeout=60, cwd=str(self.tmp),
        )

    def test_play_local_forwards_valid_flag_and_env_and_rejects_bad_flag(self) -> None:
        good = self.tmp / "good.pg6bcpak"
        good.write_bytes(_synthetic_pg6bcpak())
        bad = self.tmp / "bad.pg6bcpak"
        bad.write_bytes(b"bad")

        r1 = self._run_play_local("-BcpackTables", str(good))
        self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
        self.assertIn(f"--bcpack-tables {good.resolve()}", r1.stdout)

        r2 = self._run_play_local(env_overrides={"PLAYGTA6_BCPACK_TABLES": str(good)})
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        self.assertIn(f"--bcpack-tables {good.resolve()}", r2.stdout)

        r3 = self._run_play_local("-BcpackTables", str(bad))
        self.assertNotEqual(r3.returncode, 0)
        self.assertIn("bad.pg6bcpak", r3.stdout + r3.stderr)

        r4 = self._run_play_local("-BcpackTables", str(self.tmp / "missing.pg6bcpak"))
        self.assertNotEqual(r4.returncode, 0)
        self.assertIn("missing.pg6bcpak", r4.stdout + r4.stderr)

        r5 = self._run_play_local(env_overrides={"PLAYGTA6_BCPACK_TABLES": str(bad)})
        self.assertEqual(r5.returncode, 0, r5.stdout + r5.stderr)
        self.assertIn("bad.pg6bcpak", r5.stdout + r5.stderr)
        self.assertNotIn("--bcpack-tables", r5.stdout)


if __name__ == "__main__":
    unittest.main()
