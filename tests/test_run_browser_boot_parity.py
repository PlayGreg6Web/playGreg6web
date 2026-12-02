#!/usr/bin/env python3
"""Unit tests for run_browser_boot.py Native-parity wiring (#2419, #663).

Covers:
  1. `?consoleWasmLog=1` URL wiring & full untruncated sanitized `<run>/boot.log`.
  2. `ChromeHostMemorySampler` process-tree RAM + GPU VRAM sampling, CDP role map,
     `boot-report.json`, `telemetry.json`, and `digest.txt` formatting.
  3. `--screenshot-at` schedule, HUD crop classification, `<run>/screenshots/shot_<tag>.png`,
     `boot-report.json`, and `digest.txt`.
  4. Persistent Chrome profile (`--user-data-dir` / `--persist-profile`) preservation,
     WebGPU flag parity, and tracked-dir refusal.
  5. Extended Native-parity GPU runtime diagnostics (`layoutOverLimit`, `shaderModuleLru`,
     `texture_budget`, `binding_fallbacks`, `gpu_drop_table`, `bridge_stats`) in report/digest.
  6. Windows warm-boot profile `lockfile` release (`Browser.close` + polling) and cold-pass
     report/log flushing before launching the warm pass.
"""

from __future__ import annotations

import base64
import io
import json
import struct
import sys
import tempfile
import unittest
import zlib
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import browser_screenshots as bs  # noqa: E402
import chrome_host_memory as chm  # noqa: E402
import run_browser_boot as rbb  # noqa: E402


def _make_png_bytes(width: int, height: int, pixel_fn) -> bytes:
    """Build a valid 8-bit RGB PNG using pure Python stdlib (zero Pillow dependency)."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0 (None)
        for x in range(width):
            r, g, b = pixel_fn(x, y)
            raw.append(r & 0xFF)
            raw.append(g & 0xFF)
            raw.append(b & 0xFF)

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw), level=1))
        + _chunk(b"IEND", b"")
    )


def _make_mini_repo(root: Path) -> dict[str, Path]:
    repo = root / "repo"
    (repo / "web" / "dist").mkdir(parents=True)
    (repo / "web" / "dist" / "runtime.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
    (repo / "web" / "dist" / "runtime.js").write_text("// stub\n", encoding="utf-8")
    (repo / "work" / "recomp_build").mkdir(parents=True)
    (repo / "work" / "recomp_build" / "program-manifest.json").write_text("{}", encoding="utf-8")
    (repo / "work" / "browser-boot" / "runs").mkdir(parents=True)
    chrome = root / "fake-chrome.exe"
    chrome.write_bytes(b"MZ")
    return {
        "repo": repo,
        "chrome": chrome,
        "build": repo / "work" / "browser-boot",
        "runs": repo / "work" / "browser-boot" / "runs",
        "boot": repo / "work" / "recomp_build",
        "out": repo / "web" / "dist",
    }


class FakeProc:
    def __init__(self, pid: int | None = None) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


class ConsoleWasmLogAndBootLogTests(unittest.TestCase):
    def test_resolve_console_wasm_log_and_url_defaults(self):
        self.assertTrue(rbb.resolve_console_wasm_log(None, smoke=False))
        self.assertFalse(rbb.resolve_console_wasm_log(None, smoke=True))
        self.assertTrue(rbb.resolve_console_wasm_log(True, smoke=True))
        self.assertFalse(rbb.resolve_console_wasm_log(False, smoke=False))

        self.assertEqual(rbb.build_target_url("127.0.0.1", 8080), "http://127.0.0.1:8080/")
        self.assertEqual(
            rbb.build_target_url("127.0.0.1", 8080, console_wasm_log=True),
            "http://127.0.0.1:8080/?consoleWasmLog=1",
        )
        self.assertEqual(
            rbb.build_target_url("127.0.0.1", 8080, smoke=True, console_wasm_log=True),
            "http://127.0.0.1:8080/?smoke=1&consoleWasmLog=1",
        )

    def test_dry_run_console_wasm_log_default_and_opt_out(self):
        with tempfile.TemporaryDirectory() as td:
            fx = _make_mini_repo(Path(td))
            # Real-game mode enables consoleWasmLog=1 by default
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = rbb.main(
                    ["--trust-build", "--dry-run", "--name", "real-log-default"],
                    chrome_discoverer=lambda *a, **k: fx["chrome"],
                    ram_detector=lambda: 32.0,
                    env={},
                    repo_root=fx["repo"],
                )
            self.assertEqual(code, 0, err.getvalue())
            payload = json.loads(out.getvalue())
            self.assertTrue(payload["console_wasm_log"])
            self.assertIn("consoleWasmLog=1", payload["url"])

            # Opt-out via --no-console-wasm-log
            out2, err2 = io.StringIO(), io.StringIO()
            with redirect_stdout(out2), redirect_stderr(err2):
                code2 = rbb.main(
                    ["--trust-build", "--dry-run", "--no-console-wasm-log", "--name", "real-log-off"],
                    chrome_discoverer=lambda *a, **k: fx["chrome"],
                    ram_detector=lambda: 32.0,
                    env={},
                    repo_root=fx["repo"],
                )
            self.assertEqual(code2, 0, err2.getvalue())
            payload2 = json.loads(out2.getvalue())
            self.assertFalse(payload2["console_wasm_log"])
            self.assertNotIn("consoleWasmLog=1", payload2["url"])

            # Explicit --console-wasm-log in --smoke mode
            out3, err3 = io.StringIO(), io.StringIO()
            with redirect_stdout(out3), redirect_stderr(err3):
                code3 = rbb.main(
                    ["--smoke", "--dry-run", "--console-wasm-log", "--name", "smoke-log-on"],
                    chrome_discoverer=lambda *a, **k: fx["chrome"],
                    env={},
                    repo_root=fx["repo"],
                )
            self.assertEqual(code3, 0, err3.getvalue())
            payload3 = json.loads(out3.getvalue())
            self.assertTrue(payload3["console_wasm_log"])
            self.assertIn("consoleWasmLog=1", payload3["url"])

    def test_run_browser_session_captures_untruncated_sanitized_boot_log(self):
        with tempfile.TemporaryDirectory() as td:
            fx = _make_mini_repo(Path(td))
            run_dir = fx["runs"] / "bootlog-session"
            run_dir.mkdir(parents=True)
            navigated_urls: list[str] = []
            fake_clock = {"t": 100.0}

            class FakeCdp:
                def __init__(self, _ws_url: str) -> None:
                    self._emitted = False
                    self.methods: list[str] = []

                def connect(self) -> None:
                    pass

                def close(self) -> None:
                    pass

                def send(self, method: str, params: dict[str, Any] | None = None, timeout: float | None = None):
                    self.methods.append(method)
                    if method == "Page.navigate" and isinstance(params, dict):
                        navigated_urls.append(str(params.get("url") or ""))
                        return {}
                    if method == "Runtime.evaluate":
                        return {
                            "result": {
                                "value": {
                                    "readyState": "complete",
                                    "bootState": {
                                        "bootMode": "real-wasm64",
                                        "presentCount": 5,
                                        "firstVisibleFrameMs": 1200,
                                        "playabilityState": "START_SCREEN",
                                        "gpu": {"presentCount": 5, "realPackDrawCount": 12},
                                    },
                                    "tracerSummary": {
                                        "stage": "START_SCREEN",
                                        "milestones": [
                                            {"milestone": "FIRST_PRESENT", "reached": True, "elapsedMs": 500},
                                            {"milestone": "START_SCREEN", "reached": True, "elapsedMs": 1500},
                                        ],
                                    },
                                    "hud": {"stage": "START_SCREEN", "status": "ok", "logLines": []},
                                }
                            }
                        }
                    return {}

                def drain_events(self, timeout: float = 0.0) -> list[dict[str, Any]]:
                    fake_clock["t"] += 0.6
                    if self._emitted:
                        return []
                    self._emitted = True
                    return [
                        {
                            "method": "Runtime.consoleAPICalled",
                            "params": {
                                "type": "info",
                                "args": [
                                    {
                                        "value": (
                                            r"[pg6-boot] [wasm] loaded C:\SecretGames\GTA6\data.rpf "
                                            + ("X" * 200)
                                        )
                                    }
                                ],
                            },
                        },
                        {
                            "method": "Runtime.consoleAPICalled",
                            "params": {
                                "type": "info",
                                "args": [{"value": "[pg6-boot] d3d12_xs: CreateGraphicsPipelineState ok"}],
                            },
                        },
                        {
                            "method": "Runtime.consoleAPICalled",
                            "params": {
                                "type": "log",
                                "args": [{"value": "unrelated noisy ui log line"}],
                            },
                        },
                        {
                            "method": "Log.entryAdded",
                            "params": {
                                "entry": {
                                    "level": "warning",
                                    "text": "WebGPU validation error: texture view mismatch",
                                }
                            },
                        },
                        {
                            "method": "Runtime.exceptionThrown",
                            "params": {
                                "exceptionDetails": {
                                    "text": "Uncaught Error",
                                    "exception": {"description": "Error: boom at /Users/alice/dev/app.js"},
                                }
                            },
                        },
                    ]

            with mock.patch.object(rbb.time, "monotonic", side_effect=lambda: fake_clock["t"]):
                sess = rbb.run_browser_session(
                    repo=fx["repo"],
                    run_dir=run_dir,
                    chrome_path=fx["chrome"],
                    port=0,
                    boot_dir=fx["boot"],
                    game_dir=None,
                    shaders_dir=None,
                    duration_s=1.0,
                    headless=True,
                    smoke=False,
                    send_input=False,
                    capture_frames=False,
                    frame_interval_s=1.0,
                    encode_mp4=False,
                    popen_fn=lambda *a, **k: FakeProc(pid=None),
                    cdp_factory=FakeCdp,
                    wait_server_fn=lambda *a, **k: {"status_code": 200, "coop": "same-origin", "coep": "require-corp"},
                    wait_cdp_fn=lambda *a, **k: "ws://127.0.0.1:9222/devtools/page/1",
                )

            self.assertEqual(len(navigated_urls), 1)
            self.assertIn("consoleWasmLog=1", navigated_urls[0])
            self.assertTrue(sess.console_wasm_log)
            boot_log_file = run_dir / "boot.log"
            self.assertTrue(boot_log_file.is_file())
            boot_log = boot_log_file.read_text(encoding="utf-8")
            self.assertIn("[pg6-boot] [wasm] loaded <path>", boot_log)
            self.assertIn("X" * 200, boot_log)  # untruncated
            self.assertIn("[pg6-boot] d3d12_xs: CreateGraphicsPipelineState ok", boot_log)
            self.assertIn("WebGPU validation error: texture view mismatch", boot_log)
            self.assertIn("[pageerror] Uncaught Error: Error: boom at <path>", boot_log)
            self.assertIn("[milestone] FIRST_PRESENT", boot_log)
            self.assertIn("[milestone] FIRST_VISIBLE_FRAME", boot_log)
            self.assertIn("[milestone] START_SCREEN", boot_log)
            self.assertNotIn("C:\\SecretGames", boot_log)
            self.assertNotIn("/Users/alice", boot_log)
            self.assertNotIn("unrelated noisy ui log line", boot_log)


class ChromeHostMemoryIntegrationTests(unittest.TestCase):
    def test_host_memory_sampler_wired_into_session_report_telemetry_and_digest(self):
        with tempfile.TemporaryDirectory() as td:
            fx = _make_mini_repo(Path(td))
            run_dir = fx["runs"] / "host-mem-run"
            run_dir.mkdir(parents=True)
            fake_clock = {"t": 200.0}
            sample_idx = {"n": 0}
            closed_flag = {"closed": False}
            init_kwargs: dict[str, Any] = {}

            def make_sampler(**kwargs):
                init_kwargs.update(kwargs)
                mib = 1024 * 1024

                def pid_provider():
                    return [5001, 5002, 5003, 5004]

                def mem_reader(pid: int):
                    bump = sample_idx["n"] * 10
                    mapping = {
                        5001: ((120 + bump) * mib, (160 + bump) * mib),
                        5002: ((900 + bump * 5) * mib, (1024 + bump * 5) * mib),
                        5003: ((340 + bump * 2) * mib, (400 + bump * 2) * mib),
                        5004: (64 * mib, 80 * mib),
                    }
                    return mapping.get(pid)

                def gpu_reader(target_pids, gpu_pids):
                    sample_idx["n"] += 1
                    self.assertIn(5003, gpu_pids)
                    return {
                        "available": True,
                        "gpu_local_mb": 512.0 + sample_idx["n"] * 64.0,
                        "gpu_shared_mb": 128.0 + sample_idx["n"] * 16.0,
                        "adapter_local_mb": 1024.0,
                        "adapter_shared_mb": 256.0,
                    }

                sampler = chm.ChromeHostMemorySampler(
                    root_pid=5001,
                    pid_provider=pid_provider,
                    memory_reader=mem_reader,
                    gpu_reader=gpu_reader,
                )
                orig_close = sampler.close

                def tracked_close():
                    closed_flag["closed"] = True
                    orig_close()

                sampler.close = tracked_close  # type: ignore[method-assign]
                return sampler

            class FakeCdp:
                def __init__(self, _ws_url: str) -> None:
                    self.methods: list[str] = []

                def connect(self) -> None:
                    pass

                def close(self) -> None:
                    pass

                def send(self, method: str, params: dict[str, Any] | None = None, timeout: float | None = None):
                    self.methods.append(method)
                    if method == "SystemInfo.getProcessInfo":
                        return {
                            "processInfo": [
                                {"type": "browser", "id": 5001},
                                {"type": "tab", "id": 5002},
                                {"type": "GPU", "id": 5003},
                                {"type": "utility", "id": 5004},
                            ]
                        }
                    if method == "Runtime.evaluate":
                        return {
                            "result": {
                                "value": {
                                    "readyState": "complete",
                                    "bootState": {"bootMode": "real-wasm64", "presentCount": 3, "gpu": {"presentCount": 3}},
                                    "tracerSummary": {"stage": "FIRST_PRESENT", "milestones": []},
                                    "hud": {"stage": "FIRST_PRESENT", "status": "ok", "logLines": []},
                                }
                            }
                        }
                    return {}

                def drain_events(self, timeout: float = 0.0) -> list[dict[str, Any]]:
                    fake_clock["t"] += 0.6
                    return []

            with mock.patch.object(rbb.time, "monotonic", side_effect=lambda: fake_clock["t"]):
                sess = rbb.run_browser_session(
                    repo=fx["repo"],
                    run_dir=run_dir,
                    chrome_path=fx["chrome"],
                    port=0,
                    boot_dir=fx["boot"],
                    game_dir=None,
                    shaders_dir=None,
                    duration_s=1.2,
                    headless=True,
                    smoke=False,
                    send_input=False,
                    capture_frames=False,
                    frame_interval_s=1.0,
                    encode_mp4=False,
                    popen_fn=lambda *a, **k: FakeProc(pid=5001),
                    cdp_factory=FakeCdp,
                    wait_server_fn=lambda *a, **k: {"status_code": 200, "coop": "same-origin", "coep": "require-corp"},
                    wait_cdp_fn=lambda *a, **k: "ws://127.0.0.1:9222/devtools/page/1",
                    host_memory_sampler_factory=make_sampler,
                )

            self.assertEqual(init_kwargs.get("root_pid"), 5001)
            self.assertTrue(closed_flag["closed"])
            self.assertIsNotNone(sess.host_memory)
            assert sess.host_memory is not None
            self.assertTrue(sess.host_memory["available"])
            self.assertGreaterEqual(sess.host_memory["sample_count"], 2)
            by_role = sess.host_memory["current"]["by_role"]
            self.assertEqual(set(by_role.keys()), {"browser", "renderer", "gpu_process", "utility"})
            self.assertGreater(sess.host_memory["peak"]["gpu"]["gpu_local_mb"], 512.0)

            report = rbb.build_boot_report(sess, smoke=False, preset="smoke")
            telemetry = rbb.build_telemetry_payload(sess, smoke=False, preset="smoke", headless=True)
            dig = rbb.digest(report, 0)

            self.assertIn("host_memory", report)
            self.assertIn("host_memory", report["summary"])
            self.assertIn("host_memory", telemetry)
            self.assertIn("chrome_host_memory:", dig)
            self.assertIn("roles=[browser=", dig)
            self.assertIn("gpu_local=", dig)
            self.assertIn("gpu_shared=", dig)


class ScreenshotScheduleIntegrationTests(unittest.TestCase):
    def test_validate_screenshot_at_specs_aliases_default_and_errors(self):
        trigs = rbb.validate_screenshot_at_specs(["first_visible,30s", "60s,end"])
        self.assertEqual([t.tag for t in trigs], ["FIRST_VISIBLE_FRAME", "30s", "60s", "end"])

        default_trigs = rbb.validate_screenshot_at_specs("default")
        self.assertEqual([t.tag for t in default_trigs], ["FIRST_VISIBLE_FRAME", "30s", "60s", "end"])

        with self.assertRaises(rbb.RunnerError):
            rbb.validate_screenshot_at_specs(["not_a_real_trigger"])

        with tempfile.TemporaryDirectory() as td:
            fx = _make_mini_repo(Path(td))
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = rbb.main(
                    ["--smoke", "--dry-run", "--screenshot-at", "bad_trigger", "--name", "bad-shot"],
                    chrome_discoverer=lambda *a, **k: fx["chrome"],
                    env={},
                    repo_root=fx["repo"],
                )
            self.assertEqual(code, 2)

    def test_resolve_screenshot_crop_left_px_respects_hide_hud_and_width(self):
        wide_png = _make_png_bytes(460, 8, lambda x, y: (10, 10, 10))
        narrow_png = _make_png_bytes(64, 8, lambda x, y: (10, 10, 10))
        self.assertEqual(rbb._resolve_screenshot_crop_left_px(wide_png, hide_hud=False), rbb.CANVAS_MIN_X)
        self.assertEqual(rbb._resolve_screenshot_crop_left_px(wide_png, hide_hud=True), 0)
        self.assertEqual(rbb._resolve_screenshot_crop_left_px(narrow_png, hide_hud=False), 0)

    def test_screenshot_schedule_captures_crops_hud_classifies_and_emits_digest(self):
        # 460x16 PNG: left 410px is bright HUD sidebar, right 50px is pure black -> should classify as `black` when HUD visible!
        hud_only_black_canvas = _make_png_bytes(
            460,
            16,
            lambda x, y: (220, 220, 220) if x < 410 else (0, 0, 0),
        )
        # 460x16 PNG: colorful game scene on right of x=410 -> should classify as `visible_scene`!
        visible_scene_canvas = _make_png_bytes(
            460,
            16,
            lambda x, y: (30, 30, 30) if x < 410 else ((x * 17) % 255, (y * 23) % 255, ((x + y) * 31) % 255),
        )
        b64_black = base64.b64encode(hud_only_black_canvas).decode("ascii")
        b64_scene = base64.b64encode(visible_scene_canvas).decode("ascii")

        with tempfile.TemporaryDirectory() as td:
            fx = _make_mini_repo(Path(td))
            run_dir = fx["runs"] / "shots-run"
            run_dir.mkdir(parents=True)
            fake_clock = {"t": 300.0}
            poll_count = {"n": 0}
            shot_count = {"n": 0}

            class FakeCdp:
                def __init__(self, _ws_url: str) -> None:
                    pass

                def connect(self) -> None:
                    pass

                def close(self) -> None:
                    pass

                def send(self, method: str, params: dict[str, Any] | None = None, timeout: float | None = None):
                    if method == "Page.captureScreenshot":
                        shot_count["n"] += 1
                        return {"data": b64_black if shot_count["n"] == 1 else b64_scene}
                    if method == "Runtime.evaluate":
                        poll_count["n"] += 1
                        boot_state: dict[str, Any] = {
                            "bootMode": "real-wasm64",
                            "presentCount": poll_count["n"] * 2,
                            "gpu": {"presentCount": poll_count["n"] * 2},
                        }
                        if poll_count["n"] >= 2:
                            boot_state["firstVisibleFrameMs"] = 1200
                        return {
                            "result": {
                                "value": {
                                    "readyState": "complete",
                                    "bootState": boot_state,
                                    "tracerSummary": {"stage": "FIRST_PRESENT", "milestones": []},
                                    "hud": {"stage": "FIRST_PRESENT", "status": "ok", "logLines": []},
                                }
                            }
                        }
                    return {}

                def drain_events(self, timeout: float = 0.0) -> list[dict[str, Any]]:
                    fake_clock["t"] += 0.6
                    return []

            with mock.patch.object(rbb.time, "monotonic", side_effect=lambda: fake_clock["t"]):
                sess = rbb.run_browser_session(
                    repo=fx["repo"],
                    run_dir=run_dir,
                    chrome_path=fx["chrome"],
                    port=0,
                    boot_dir=fx["boot"],
                    game_dir=None,
                    shaders_dir=None,
                    duration_s=1.8,
                    headless=True,
                    smoke=False,
                    hide_hud=False,
                    send_input=False,
                    capture_frames=False,
                    frame_interval_s=1.0,
                    encode_mp4=False,
                    screenshot_at=["0.5s,first_visible,end"],
                    popen_fn=lambda *a, **k: FakeProc(pid=None),
                    cdp_factory=FakeCdp,
                    wait_server_fn=lambda *a, **k: {"status_code": 200, "coop": "same-origin", "coep": "require-corp"},
                    wait_cdp_fn=lambda *a, **k: "ws://127.0.0.1:9222/devtools/page/1",
                )

            self.assertIsNotNone(sess.screenshots)
            assert sess.screenshots is not None
            self.assertEqual(sess.screenshots["count"], 3)
            shots_by_tag = {s["tag"]: s for s in sess.screenshots["shots"]}
            self.assertEqual(shots_by_tag["0.5s"]["visual_class"], "black")
            self.assertEqual(shots_by_tag["FIRST_VISIBLE_FRAME"]["visual_class"], "visible_scene")
            self.assertEqual(shots_by_tag["end"]["visual_class"], "visible_scene")
            for tag in ("0.5s", "FIRST_VISIBLE_FRAME", "end"):
                self.assertTrue((run_dir / "screenshots" / f"shot_{tag}.png").is_file())

            report = rbb.build_boot_report(sess, smoke=False, preset="smoke")
            telemetry = rbb.build_telemetry_payload(sess, smoke=False, preset="smoke", headless=True)
            dig = rbb.digest(report, 0)
            self.assertEqual(report["screenshots"]["count"], 3)
            self.assertEqual(telemetry["screenshots"]["count"], 3)
            self.assertIn("screenshots: count=3", dig)
            self.assertIn("shot[FIRST_VISIBLE_FRAME]: visible_scene", dig)
            self.assertIn("shot[0.5s]: black", dig)
            self.assertIn("screenshots/shot_end.png", dig)


class PersistentProfileAndLockfileTests(unittest.TestCase):
    def test_user_data_dir_refuses_tracked_repo_directory(self):
        with tempfile.TemporaryDirectory() as td:
            fx = _make_mini_repo(Path(td))
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = rbb.main(
                    ["--smoke", "--dry-run", "--user-data-dir", "web", "--name", "bad-profile"],
                    chrome_discoverer=lambda *a, **k: fx["chrome"],
                    env={},
                    repo_root=fx["repo"],
                )
            self.assertEqual(code, 2)
            self.assertIn("tracked repository directory", err.getvalue())

    def test_persistent_user_data_dir_preserves_profile_and_forwards_webgpu_flags(self):
        with tempfile.TemporaryDirectory() as td:
            fx = _make_mini_repo(Path(td))
            profile_dir = fx["repo"] / "work" / "persistent-profile"
            chrome_cmds: list[list[str]] = []

            def fake_popen(cmd, **kwargs):
                if str(fx["chrome"]) in str(cmd[0]):
                    chrome_cmds.append(list(cmd))
                    # Simulate Chrome writing OPFS/userdata inside the profile dir
                    (profile_dir / "Default").mkdir(parents=True, exist_ok=True)
                    (profile_dir / "Default" / "opfs_marker.txt").write_text("saved-setup", encoding="utf-8")
                return FakeProc(pid=None)

            class QuickCdp:
                def __init__(self, _ws_url: str) -> None:
                    self.methods: list[str] = []

                def connect(self) -> None:
                    pass

                def close(self) -> None:
                    pass

                def send(self, method: str, params: dict[str, Any] | None = None, timeout: float | None = None):
                    self.methods.append(method)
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

            def run_once(run_name: str):
                fake_clock = {"t": 500.0}

                def tick():
                    fake_clock["t"] += 0.3
                    return fake_clock["t"]

                def session_shim(**kw):
                    return rbb.run_browser_session(
                        **kw,
                        popen_fn=fake_popen,
                        cdp_factory=QuickCdp,
                        wait_server_fn=lambda *a, **k: {"status_code": 200, "coop": "same-origin", "coep": "require-corp"},
                        wait_cdp_fn=lambda *a, **k: "ws://127.0.0.1:9222/devtools/page/1",
                    )

                out, err = io.StringIO(), io.StringIO()
                with mock.patch.object(rbb.time, "monotonic", side_effect=tick):
                    with redirect_stdout(out), redirect_stderr(err):
                        code = rbb.main(
                            [
                                "--trust-build",
                                "--port",
                                "8765",
                                "--duration-s",
                                "0.2",
                                "--user-data-dir",
                                str(profile_dir),
                                "--name",
                                run_name,
                            ],
                            session_runner=session_shim,
                            chrome_discoverer=lambda *a, **k: fx["chrome"],
                            ram_detector=lambda: 32.0,
                            env={},
                            repo_root=fx["repo"],
                        )
                self.assertEqual(code, 0, err.getvalue())

            run_once("first-boot-setup")
            self.assertTrue((profile_dir / "Default" / "opfs_marker.txt").is_file())
            run_once("returning-boot-artwork")
            self.assertTrue((profile_dir / "Default" / "opfs_marker.txt").is_file())
            self.assertEqual(len(chrome_cmds), 2)
            for cmd in chrome_cmds:
                self.assertIn(f"--user-data-dir={profile_dir}", cmd)
                self.assertIn("--enable-unsafe-webgpu", cmd)
                self.assertIn("--autoplay-policy=no-user-gesture-required", cmd)

            # command.json must not leak host path
            cmd_meta = json.loads((fx["runs"] / "first-boot-setup" / "command.json").read_text(encoding="utf-8"))
            self.assertTrue(cmd_meta["persist_profile"])
            self.assertEqual(cmd_meta["user_data_dir"], "work/persistent-profile")

    def test_wait_for_chrome_profile_unlocked_retries_until_lockfile_released(self):
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td) / "prof"
            pdir.mkdir()
            lock = pdir / "lockfile"
            lock.write_text("locked", encoding="utf-8")

            attempts = {"n": 0}
            orig_unlink = Path.unlink

            def flaky_unlink(self_path: Path, *args, **kwargs):
                if self_path.name == "lockfile":
                    attempts["n"] += 1
                    if attempts["n"] < 3:
                        raise PermissionError(13, "WinError 32 sharing violation")
                return orig_unlink(self_path, *args, **kwargs)

            with mock.patch.object(Path, "unlink", flaky_unlink):
                ok = rbb.wait_for_chrome_profile_unlocked(pdir, timeout_s=2.0, poll_interval_s=0.01)

            self.assertTrue(ok)
            self.assertEqual(attempts["n"], 3)
            self.assertFalse(lock.exists())

    def test_close_chrome_sends_browser_close_before_closing_cdp_and_reaping(self):
        events: list[str] = []

        class RecordingCdp:
            def send(self, method: str, params=None, timeout=None):
                events.append(f"cdp.send:{method}")
                return {}

            def close(self) -> None:
                events.append("cdp.close")

        proc = FakeProc(pid=None)
        guard = rbb.ProcessTreeGuard()
        guard.adopt(proc)
        rbb._close_chrome_gracefully_and_reap(RecordingCdp(), proc, guard)
        self.assertEqual(events, ["cdp.send:Browser.close", "cdp.close"])
        self.assertTrue(proc.terminated)

    def test_warm_boot_flushes_cold_report_and_logs_before_warm_pass(self):
        with tempfile.TemporaryDirectory() as td:
            fx = _make_mini_repo(Path(td))
            call_count = {"n": 0}

            def failing_warm_session(**kw):
                call_count["n"] += 1
                if call_count["n"] == 1:
                    return rbb.BrowserSessionResult(
                        ok=True,
                        exit_code=0,
                        status="ok",
                        elapsed_ms=1234.0,
                        console_lines=["[   1.00s] [console.info] [pg6-boot] [boot] cold pass ok"],
                        boot_log_lines=["[   1.00s] [pg6-boot] [boot] cold pass ok"],
                        final_probe={
                            "bootState": {"bootMode": "real-wasm64", "presentCount": 4, "gpu": {"presentCount": 4}},
                            "tracerSummary": {"stage": "FIRST_PRESENT", "milestones": []},
                            "hud": {"stage": "FIRST_PRESENT", "status": "ok", "logLines": []},
                        },
                    )
                # Before warm pass starts, cold report & logs must ALREADY be flushed on disk!
                run_dir = kw["run_dir"]
                self.assertTrue((run_dir / "boot-report.json").is_file())
                self.assertTrue((run_dir / "cold-boot-report.json").is_file())
                self.assertTrue((run_dir / "boot.log").is_file())
                self.assertTrue((run_dir / "console.log").is_file())
                raise rbb.RunnerError("Chrome exited prematurely with code 21")

            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = rbb.main(
                    ["--trust-build", "--warm-boot-check", "--name", "warm-fail-preserves-cold"],
                    session_runner=failing_warm_session,
                    chrome_discoverer=lambda *a, **k: fx["chrome"],
                    ram_detector=lambda: 32.0,
                    env={},
                    repo_root=fx["repo"],
                )
            self.assertEqual(code, 2)
            run_dir = fx["runs"] / "warm-fail-preserves-cold"
            cold_report = json.loads((run_dir / "cold-boot-report.json").read_text(encoding="utf-8"))
            self.assertEqual(cold_report["counters"]["presents"], 4)
            self.assertIn("[pg6-boot] [boot] cold pass ok", (run_dir / "boot.log").read_text(encoding="utf-8"))

    def test_persist_profile_with_warm_boot_preserves_profile_and_writes_warm_boot_log(self):
        with tempfile.TemporaryDirectory() as td:
            fx = _make_mini_repo(Path(td))
            seen_profiles: list[Path] = []

            def two_pass_session(**kw):
                profile = kw.get("user_data_dir")
                self.assertIsInstance(profile, Path)
                self.assertFalse(kw.get("cleanup_user_data_dir"))
                seen_profiles.append(profile)
                profile.mkdir(parents=True, exist_ok=True)
                (profile / "opfs_state.bin").write_bytes(b"ok")
                prefix = kw.get("log_prefix", "")
                return rbb.BrowserSessionResult(
                    ok=True,
                    exit_code=0,
                    status="ok",
                    elapsed_ms=500.0,
                    console_lines=[f"[   0.50s] [console.info] [pg6-boot] [boot] pass={prefix or 'cold'}"],
                    boot_log_lines=[f"[   0.50s] [pg6-boot] [boot] pass={prefix or 'cold'}"],
                    final_probe={
                        "bootState": {"bootMode": "real-wasm64", "presentCount": 2, "gpu": {"presentCount": 2}},
                        "tracerSummary": {"stage": "FIRST_PRESENT", "milestones": []},
                        "hud": {"stage": "FIRST_PRESENT", "status": "ok", "logLines": []},
                    },
                )

            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = rbb.main(
                    ["--trust-build", "--persist-profile", "--warm-boot-check", "--name", "persist-warm"],
                    session_runner=two_pass_session,
                    chrome_discoverer=lambda *a, **k: fx["chrome"],
                    ram_detector=lambda: 32.0,
                    env={},
                    repo_root=fx["repo"],
                )
            self.assertEqual(code, 0, err.getvalue())
            self.assertEqual(len(seen_profiles), 2)
            self.assertEqual(seen_profiles[0], seen_profiles[1])
            expected_dir = (fx["build"] / "chrome-profile").resolve()
            self.assertEqual(seen_profiles[0], expected_dir)
            self.assertTrue((expected_dir / "opfs_state.bin").is_file())
            run_dir = fx["runs"] / "persist-warm"
            self.assertIn("pass=cold", (run_dir / "boot.log").read_text(encoding="utf-8"))
            self.assertIn("pass=warm-", (run_dir / "warm-boot.log").read_text(encoding="utf-8"))

    def test_posix_process_tree_guard_never_walks_pid_zero_or_fake_procs(self):
        # Regression test: on Linux/POSIX, PID 1 has PPID 0, so walking root=0
        # would SIGKILL the entire container (including the test runner).
        with mock.patch.object(rbb.subprocess, "check_output") as mock_ps:
            self.assertEqual(rbb.ProcessTreeGuard._descendant_pids(0), [])
            self.assertEqual(rbb.ProcessTreeGuard._descendant_pids(-5), [])
            self.assertEqual(rbb.ProcessTreeGuard._descendant_pids(None), [])
            self.assertEqual(rbb.ProcessTreeGuard._descendant_pids(False), [])
            mock_ps.assert_not_called()

        # Verify self-PID and PID <= 1 are excluded even when returned by `ps`.
        self_pid = rbb.os.getpid()
        fake_ps_out = f"1 0\n100 1\n200 100\n300 200\n{self_pid} 200\n200 200\n"
        with mock.patch.object(rbb.subprocess, "check_output", return_value=fake_ps_out):
            descendants = rbb.ProcessTreeGuard._descendant_pids(100)
        self.assertEqual(set(descendants), {200, 300})
        self.assertNotIn(self_pid, descendants)
        self.assertNotIn(1, descendants)
        self.assertNotIn(0, descendants)

        # Under POSIX (`os.name == "posix"`), mock FakeProc instances must never invoke `ps` or `os.kill`.
        fake_zero = FakeProc(pid=0)
        fake_high = FakeProc(pid=5001)
        with (
            mock.patch.object(rbb.os, "name", "posix"),
            mock.patch.object(rbb.os, "kill") as mock_kill,
            mock.patch.object(rbb.subprocess, "check_output") as mock_ps,
        ):
            guard = rbb.ProcessTreeGuard()
            guard.adopt(fake_zero)
            guard.adopt(fake_high)
            guard.close()
        mock_ps.assert_not_called()
        mock_kill.assert_not_called()
        self.assertTrue(fake_zero.terminated)
        self.assertTrue(fake_high.terminated)

    def test_posix_singleton_lock_cleanup_and_frozen_clock_bounded_timeout(self):
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td) / "posix-prof"
            pdir.mkdir()
            (pdir / "SingletonLock").write_text("stale", encoding="utf-8")
            (pdir / "SingletonCookie").write_text("stale", encoding="utf-8")
            self.assertTrue(rbb.wait_for_chrome_profile_unlocked(pdir, timeout_s=1.0, poll_interval_s=0.01))
            self.assertFalse((pdir / "SingletonLock").exists())
            self.assertFalse((pdir / "SingletonCookie").exists())

            # Even if time.monotonic is frozen in a test and unlink keeps raising OSError,
            # wait_for_chrome_profile_unlocked must terminate cleanly instead of hanging.
            (pdir / "lockfile").write_text("stuck", encoding="utf-8")
            with (
                mock.patch.object(rbb.time, "monotonic", return_value=100.0),
                mock.patch.object(rbb.time, "sleep", return_value=None),
                mock.patch.object(Path, "unlink", side_effect=PermissionError("locked")),
            ):
                self.assertFalse(rbb.wait_for_chrome_profile_unlocked(pdir, timeout_s=0.05, poll_interval_s=0.01))


class NativeParityRuntimeDiagnosticsTests(unittest.TestCase):
    def test_nested_pipeline_diagnostics_and_bridge_stats_flow_into_report_and_digest(self):
        probe = {
            "bootState": {
                "bootMode": "real-wasm64",
                "milestone": "FIRST_PRESENT",
                "gpu": {
                    "presentCount": 12,
                    "realPackDrawCount": 88,
                    "pipelineDiagnostics": {
                        "layoutOverLimit": {
                            "totalRows": 2,
                            "totalPipelines": 3,
                            "rows": [
                                {
                                    "stage": "compute",
                                    "type": "storage_buffer",
                                    "needed": 12,
                                    "limit": 8,
                                    "over": 4,
                                    "source": "reflect",
                                    "pipelines": 3,
                                    "cs": "0xdeadbeef",
                                }
                            ],
                        },
                        "shaderModuleLru": {
                            "maxLive": 256,
                            "liveCount": 180,
                            "peakLiveCount": 210,
                            "pinnedCount": 12,
                            "evictions": 14,
                            "rematerializations": 2,
                        },
                    },
                    "bridge_stats": {
                        "texture_budget": {
                            "budget_mb": 2048.0,
                            "used_mb": 640.5,
                            "peak_used_mb": 812.0,
                            "lru_evictions": 5,
                            "lru_bytes_reclaimed_mb": 120.0,
                        },
                        "binding_fallbacks": {
                            "tracked": 2,
                            "evicted": 0,
                            "total_draws": 15,
                            "total_dispatches": 4,
                            "unresolved_reasons": {"missing_srv": 9},
                            "entries": [{"hash": "0x1111", "draws": 15, "dispatches": 4, "reasons": {"dummy": 19}}],
                        },
                        "gpu_drop_table": {
                            "tracked": 1,
                            "evicted": 0,
                            "entries": [{"hash": "0x2222", "draws": 3, "dispatches": 1, "reasons": {"layout_over_limit": 4}}],
                        },
                        "ro_pack": {"slices_allocated": 40, "live_slabs": 2, "live_mb": 8.0, "pipelines": 6, "draws": 22},
                        "st_spill": {"slices_allocated": 12, "live_slabs": 1, "live_mb": 4.0, "dispatches": 9},
                        "rect_list": {"expanded": 18, "skipped": 0, "indirect_skipped": 0, "pipelines": 2},
                    },
                },
            },
            "tracerSummary": {"stage": "FIRST_PRESENT", "milestones": []},
            "hud": {"stage": "FIRST_PRESENT", "status": "running", "logLines": []},
        }
        sess = rbb.BrowserSessionResult(ok=True, status="ok", exit_code=0, elapsed_ms=2500.0, final_probe=probe)
        report = rbb.build_boot_report(sess, smoke=False, preset="start-screen")
        telemetry = rbb.build_telemetry_payload(sess, smoke=False, preset="start-screen", headless=True)
        dig = rbb.digest(report, 0)

        rt = report["runtime_diagnostics"]
        self.assertIn("layout_over_limit", rt)
        self.assertIn("shader_module_lru", rt)
        self.assertIn("texture_budget", rt)
        self.assertIn("binding_fallbacks", rt)
        self.assertIn("gpu_drop_table", rt)
        self.assertIn("ro_pack", rt)
        self.assertIn("st_spill", rt)
        self.assertIn("rect_list", rt)
        self.assertEqual(telemetry["runtime_diagnostics"], rt)

        self.assertIn("runtime_diagnostics:", dig)
        self.assertIn("layout_over_limit: rows=2, pipelines=3", dig)
        self.assertIn("shader_module_lru: live=180/256 (peak 210, pinned=12), evictions=14, rematerializations=2", dig)
        self.assertIn("texture_budget: used=640.5/2048.0MB", dig)
        self.assertIn("binding_fallbacks: tracked=2", dig)
        self.assertIn("gpu_drop_table: tracked=1", dig)
        self.assertIn("ro_pack: slices=40", dig)
        self.assertIn("st_spill: slices=12", dig)
        self.assertIn("rect_list: expanded=18", dig)


if __name__ == "__main__":
    unittest.main()
