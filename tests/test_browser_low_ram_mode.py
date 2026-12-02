#!/usr/bin/env python3
"""Unit tests for 16 GB low-RAM browser mode (#2393, Refs #1077)."""

from __future__ import annotations

import ctypes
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
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import run_browser_boot as rbb  # noqa: E402

POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")


def _write_wgpk(path: Path, version: int = 2, *, with_sidecar: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<4sIII", b"WGPK", version, 4, 0) + b"\x00" * 32)
    if with_sidecar:
        Path(str(path) + ".reflect.json").write_text('{"entries": []}\n', encoding="utf-8")
    return path


def _make_minimal_repo(root: Path, *, stale_wasm: bool = False) -> dict[str, Path]:
    repo = root / "repo"
    (repo / "web" / "dist").mkdir(parents=True)
    (repo / "runtime").mkdir(parents=True)
    (repo / "recomp" / "src").mkdir(parents=True)
    (repo / "tools").mkdir(parents=True)
    (repo / "server").mkdir(parents=True)
    (repo / "work" / "recomp_build").mkdir(parents=True)
    (repo / "work" / "browser-boot" / "runtime-pic").mkdir(parents=True)

    (repo / "Cargo.toml").write_text('[workspace]\nmembers = ["recomp"]\n', encoding="utf-8")
    (repo / "Cargo.lock").write_text("# lock\n", encoding="utf-8")
    (repo / "recomp" / "Cargo.toml").write_text('[package]\nname = "playgta6-recomp"\n', encoding="utf-8")
    (repo / "recomp" / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
    (repo / "runtime" / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.20)\n", encoding="utf-8")
    (repo / "tools" / "build_guest_wasm.py").write_text("# stub\n", encoding="utf-8")
    (repo / "server" / "serve_local.py").write_text("# stub\n", encoding="utf-8")

    recomp_bin = repo / "target" / "release" / ("playgta6-recomp" + rbb.EXE_SUFFIX)
    recomp_bin.parent.mkdir(parents=True, exist_ok=True)
    recomp_bin.write_bytes(b"bin")
    exe = root / "external" / "game.exe"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_bytes(b"MZ")
    game_dir = root / "external" / "pkg"
    game_dir.mkdir(parents=True, exist_ok=True)
    chrome = root / "external" / "chrome.exe"
    chrome.write_bytes(b"chrome")

    boot_dir = repo / "work" / "recomp_build"
    manifest = boot_dir / "program-manifest.json"
    manifest.write_text('{"shards": []}\n', encoding="utf-8")
    cmake_cache = repo / "work" / "browser-boot" / "runtime-pic" / "CMakeCache.txt"
    cmake_cache.write_text("# cache\n", encoding="utf-8")
    runtime_lib = repo / "work" / "browser-boot" / "runtime-pic" / "libplaygta6_core.a"
    runtime_lib.write_bytes(b"!<arch>\n")
    runtime_wasm = repo / "web" / "dist" / "runtime.wasm"
    runtime_js = repo / "web" / "dist" / "runtime.js"
    runtime_wasm.write_bytes(b"\x00asm\x01\x00\x00\x00")
    runtime_js.write_text("// stub\n", encoding="utf-8")

    base = 1_700_000_000.0
    for p, offset in (
        (repo / "Cargo.toml", 0),
        (repo / "Cargo.lock", 0),
        (repo / "recomp" / "Cargo.toml", 0),
        (repo / "recomp" / "src" / "main.rs", 0),
        (repo / "runtime" / "CMakeLists.txt", 0),
        (repo / "tools" / "build_guest_wasm.py", 0),
        (exe, 0),
        (recomp_bin, 10),
        (manifest, 20),
        (cmake_cache, 30),
        (runtime_lib, 30),
        (runtime_wasm, 15 if stale_wasm else 40),
        (runtime_js, 15 if stale_wasm else 40),
    ):
        os.utime(p, (base + offset, base + offset))

    return {
        "repo": repo,
        "exe": exe,
        "game_dir": game_dir,
        "chrome": chrome,
        "boot_dir": boot_dir,
        "build_dir": repo / "work" / "browser-boot",
        "out_dir": repo / "web" / "dist",
    }


class HostRamDetectionTests(unittest.TestCase):
    def test_low_ram_constants(self) -> None:
        self.assertEqual(rbb.LOW_RAM_THRESHOLD_GB, 20.0)
        self.assertEqual(rbb.LOW_RAM_PTHREAD_POOL_SIZE, 4)
        self.assertEqual(
            rbb.LOW_RAM_V8_JS_FLAGS,
            ("--wasm-lazy-compilation", "--wasm-lazy-validation", "--wasm-code-gc"),
        )
        self.assertEqual(rbb.V8_WASM_NO_TIER_UP_JS_FLAG, "--no-wasm-tier-up")

    def test_detect_host_ram_gb_windows_mocked(self) -> None:
        def make_kernel32(total_bytes: int, ok: int = 1) -> Any:
            class FakeKernel32:
                def GlobalMemoryStatusEx(self, ptr: Any) -> int:
                    if not ok:
                        return 0
                    obj = ctypes.cast(ptr, ctypes.POINTER(rbb._WinMemoryStatusEx)).contents
                    obj.ullTotalPhys = total_bytes
                    return 1

            return FakeKernel32()

        class FakeWinDll:
            def __init__(self, kernel32: Any) -> None:
                self.kernel32 = kernel32

        with mock.patch.object(ctypes, "windll", FakeWinDll(make_kernel32(16 * 1024**3)), create=True):
            self.assertEqual(rbb.detect_host_ram_gb(platform="win32"), 16.0)
        with mock.patch.object(ctypes, "windll", FakeWinDll(make_kernel32(64 * 1024**3)), create=True):
            self.assertEqual(rbb.detect_host_ram_gb(platform="win32"), 64.0)
        with mock.patch.object(ctypes, "windll", FakeWinDll(make_kernel32(0, ok=1)), create=True):
            self.assertIsNone(rbb.detect_host_ram_gb(platform="win32"))
        with mock.patch.object(ctypes, "windll", FakeWinDll(make_kernel32(16 * 1024**3, ok=0)), create=True):
            self.assertIsNone(rbb.detect_host_ram_gb(platform="win32"))
        with mock.patch.object(ctypes, "windll", None, create=True):
            self.assertIsNone(rbb.detect_host_ram_gb(platform="win32"))

    def test_detect_host_ram_gb_linux_meminfo(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            p16 = tmp / "meminfo_16"
            p16.write_text("MemTotal:       16777216 kB\nMemFree:         4000000 kB\n", encoding="utf-8")
            self.assertEqual(rbb.detect_host_ram_gb(platform="linux", meminfo_path=p16), 16.0)

            p15 = tmp / "meminfo_15"
            p15.write_text("MemTotal:       16384000 kB\n", encoding="utf-8")
            self.assertAlmostEqual(rbb.detect_host_ram_gb(platform="linux", meminfo_path=p15) or 0.0, 15.62, places=2)

            p64_mb = tmp / "meminfo_64mb"
            p64_mb.write_text("MemTotal: 65536 MB\n", encoding="utf-8")
            self.assertEqual(rbb.detect_host_ram_gb(platform="linux", meminfo_path=p64_mb), 64.0)

            p_bad = tmp / "meminfo_bad"
            p_bad.write_text("MemFree: 1234 kB\n", encoding="utf-8")
            self.assertIsNone(rbb.detect_host_ram_gb(platform="linux", meminfo_path=p_bad))
            self.assertIsNone(rbb.detect_host_ram_gb(platform="linux", meminfo_path=tmp / "missing"))

    def test_detect_host_ram_gb_macos_and_fallback(self) -> None:
        self.assertEqual(
            rbb.detect_host_ram_gb(platform="darwin", sysctl_fn=lambda _cmd: b"17179869184\n"),
            16.0,
        )
        self.assertEqual(
            rbb.detect_host_ram_gb(platform="darwin", sysctl_fn=lambda _cmd: "68719476736\n"),
            64.0,
        )
        self.assertIsNone(rbb.detect_host_ram_gb(platform="darwin", sysctl_fn=lambda _cmd: b"not-a-number"))
        self.assertIsNone(
            rbb.detect_host_ram_gb(
                platform="darwin",
                sysctl_fn=lambda _cmd: (_ for _ in ()).throw(OSError("no sysctl")),
            )
        )
        self.assertIsNone(rbb.detect_host_ram_gb(platform="freebsd"))


class LowRamPrecedenceTests(unittest.TestCase):
    def test_resolve_low_ram_mode_threshold_and_precedence(self) -> None:
        # Explicit --low-ram forces ON regardless of RAM or smoke mode
        enabled, reason, _ = rbb.resolve_low_ram_mode(True, smoke=False, host_ram_gb=64.0)
        self.assertTrue(enabled)
        self.assertIn("--low-ram", reason)

        enabled_smoke, _, _ = rbb.resolve_low_ram_mode(True, smoke=True, host_ram_gb=64.0)
        self.assertTrue(enabled_smoke)

        # Explicit --no-low-ram forces OFF even on <= 20 GB host
        enabled_off, reason_off, _ = rbb.resolve_low_ram_mode(False, smoke=False, host_ram_gb=16.0)
        self.assertFalse(enabled_off)
        self.assertIn("--no-low-ram", reason_off)

        # Auto-detection boundary in real-game mode (<= 20.0 GB -> ON, > 20.0 GB -> OFF)
        for ram in (8.0, 15.87, 16.0, 20.0):
            on, why, detected = rbb.resolve_low_ram_mode(None, smoke=False, ram_detector=lambda r=ram: r)
            self.assertTrue(on, f"expected low-RAM ON at {ram} GB")
            self.assertIn("auto-detected", why)
            self.assertEqual(detected, ram)

        for ram in (20.1, 32.0, 64.0, None):
            on, _, _ = rbb.resolve_low_ram_mode(None, smoke=False, ram_detector=lambda r=ram: r)
            self.assertFalse(on, f"expected low-RAM OFF at {ram} GB")

        # Smoke mode skips auto-detection (unless --low-ram is explicit)
        on_smoke_auto, _, _ = rbb.resolve_low_ram_mode(None, smoke=True, ram_detector=lambda: 16.0)
        self.assertFalse(on_smoke_auto)

    def test_cli_flag_validation_and_mutual_exclusivity(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            fx = _make_minimal_repo(Path(d))
            for bad_args in (
                ("--smoke", "--dry-run", "--low-ram", "--no-low-ram"),
                ("--smoke", "--dry-run", "--stream-shaders"),
                ("--smoke", "--dry-run", "--no-stream-shaders"),
                ("--smoke", "--dry-run", "--pthread-pool-size", "0"),
                ("--smoke", "--dry-run", "--pthread-pool-size", "-2"),
                ("--smoke", "--dry-run", "--jobs", "0"),
            ):
                out, err = io.StringIO(), io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    code = rbb.main(
                        list(bad_args),
                        chrome_discoverer=lambda *a, **k: fx["chrome"],
                        ram_detector=lambda: 64.0,
                        env={},
                        repo_root=fx["repo"],
                    )
                self.assertEqual(code, 2, f"expected exit 2 for {bad_args}, got {code}: {err.getvalue()}")


class ChromeJsFlagsMergingTests(unittest.TestCase):
    def test_merge_chrome_js_flags_without_duplication(self) -> None:
        base = ["chrome.exe", "--enable-unsafe-webgpu", "about:blank"]
        merged = rbb.merge_chrome_js_flags(base, rbb.LOW_RAM_V8_JS_FLAGS)
        self.assertEqual(merged[-1], "about:blank")
        js_flags = [a for a in merged if a.startswith("--js-flags=")]
        self.assertEqual(
            js_flags,
            ["--js-flags=--wasm-lazy-compilation --wasm-lazy-validation --wasm-code-gc"],
        )

        # Merging into an existing --js-flags= preserves order and avoids duplicates
        existing = [
            "chrome.exe",
            "--js-flags=--expose-gc --wasm-lazy-compilation",
            "--enable-unsafe-webgpu",
            "about:blank",
        ]
        merged2 = rbb.merge_chrome_js_flags(existing, rbb.LOW_RAM_V8_JS_FLAGS)
        js_flags2 = [a for a in merged2 if a.startswith("--js-flags=")]
        self.assertEqual(
            js_flags2,
            ["--js-flags=--expose-gc --wasm-lazy-compilation --wasm-lazy-validation --wasm-code-gc"],
        )

        # Two-token form + duplicate repeated --js-flags consolidated into one
        multi = [
            "chrome.exe",
            "--js-flags",
            "--expose-gc --no-wasm-tier-up",
            "--js-flags=--expose-gc --wasm-lazy-validation",
            "about:blank",
        ]
        merged3 = rbb.merge_chrome_js_flags(multi, rbb.LOW_RAM_V8_JS_FLAGS)
        js_flags3 = [a for a in merged3 if a.startswith("--js-flags")]
        self.assertEqual(
            js_flags3,
            [
                "--js-flags=--expose-gc --no-wasm-tier-up --wasm-lazy-validation "
                "--wasm-lazy-compilation --wasm-code-gc"
            ],
        )
        self.assertEqual(merged3[-1], "about:blank")

    def test_build_chrome_args_low_ram_and_extra_js_flags(self) -> None:
        profile = Path("prof")
        # Default Chrome launch keeps lazy V8 Wasm memory-saver flags ON even when low_ram=False
        # (without --no-wasm-tier-up so hot functions still tier up to TurboFan);
        # opt in to Liftoff-only via wasm_no_tier_up=True, or opt out explicitly with wasm_memory_saver=False.
        std = rbb.build_chrome_args(Path("chrome.exe"), user_data_dir=profile, cdp_port=9222, headless=True)
        self.assertEqual(
            [a for a in std if a.startswith("--js-flags=")],
            ["--js-flags=--wasm-lazy-compilation --wasm-lazy-validation --wasm-code-gc"],
        )

        eager = rbb.build_chrome_args(
            Path("chrome.exe"),
            user_data_dir=profile,
            cdp_port=9222,
            headless=True,
            wasm_memory_saver=False,
        )
        self.assertFalse(any(a.startswith("--js-flags") for a in eager))

        low = rbb.build_chrome_args(
            Path("chrome.exe"),
            user_data_dir=profile,
            cdp_port=9222,
            headless=True,
            low_ram=True,
            extra_js_flags=("--wasm-lazy-compilation", "--expose-gc"),
        )
        self.assertEqual(low[-1], "about:blank")
        js_flags = [a for a in low if a.startswith("--js-flags=")]
        self.assertEqual(
            js_flags,
            ["--js-flags=--wasm-lazy-compilation --wasm-lazy-validation --wasm-code-gc --expose-gc"],
        )

        no_tier_up = rbb.build_chrome_args(
            Path("chrome.exe"),
            user_data_dir=profile,
            cdp_port=9222,
            headless=True,
            low_ram=True,
            wasm_no_tier_up=True,
            extra_js_flags=("--expose-gc",),
        )
        self.assertEqual(
            [a for a in no_tier_up if a.startswith("--js-flags=")],
            [
                "--js-flags=--wasm-lazy-compilation --wasm-lazy-validation "
                "--wasm-code-gc --no-wasm-tier-up --expose-gc"
            ],
        )


class BuildPlanAndCliLowRamTests(unittest.TestCase):
    def test_make_build_plan_caps_pthread_pool_and_link_jobs_and_allows_override(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            fx = _make_minimal_repo(Path(d), stale_wasm=True)
            plan_std, _ = rbb.make_build_plan(
                repo=fx["repo"],
                build_dir=fx["build_dir"],
                boot_dir=fx["boot_dir"],
                out_dir=fx["out_dir"],
                exe=fx["exe"],
                game_dir=fx["game_dir"],
                runtime_lib_override=None,
                jobs=8,
                force=False,
                smoke=False,
            )
            wasm_std = next(s["cmd"] for s in plan_std.steps if s["stage"] == "guest_wasm")
            self.assertNotIn("--pthread-pool-size", wasm_std)
            self.assertNotIn("--link-jobs", wasm_std)

            plan_low, _ = rbb.make_build_plan(
                repo=fx["repo"],
                build_dir=fx["build_dir"],
                boot_dir=fx["boot_dir"],
                out_dir=fx["out_dir"],
                exe=fx["exe"],
                game_dir=fx["game_dir"],
                runtime_lib_override=None,
                jobs=2,
                force=False,
                smoke=False,
                low_ram=True,
            )
            wasm_low = next(s["cmd"] for s in plan_low.steps if s["stage"] == "guest_wasm")
            self.assertEqual(wasm_low[wasm_low.index("--pthread-pool-size") + 1], "4")
            self.assertEqual(wasm_low[wasm_low.index("--link-jobs") + 1], "1")
            self.assertEqual(wasm_low[wasm_low.index("--jobs") + 1], "2")

            plan_override, _ = rbb.make_build_plan(
                repo=fx["repo"],
                build_dir=fx["build_dir"],
                boot_dir=fx["boot_dir"],
                out_dir=fx["out_dir"],
                exe=fx["exe"],
                game_dir=fx["game_dir"],
                runtime_lib_override=None,
                jobs=6,
                force=False,
                smoke=False,
                low_ram=True,
                pthread_pool_size=8,
            )
            wasm_ov = next(s["cmd"] for s in plan_override.steps if s["stage"] == "guest_wasm")
            self.assertEqual(wasm_ov[wasm_ov.index("--pthread-pool-size") + 1], "8")
            self.assertEqual(wasm_ov[wasm_ov.index("--jobs") + 1], "6")

    def test_cli_dry_run_low_ram_auto_override_banner_and_v2_streaming(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            fx = _make_minimal_repo(tmp, stale_wasm=True)
            v2_pack = _write_wgpk(tmp / "external" / "std.wgsl.pack", version=2, with_sidecar=True)
            v1_pack = _write_wgpk(tmp / "external" / "v1.wgsl.pack", version=1, with_sidecar=True)
            v2_no_sidecar = _write_wgpk(tmp / "external" / "nosidecar.wgsl.pack", version=2, with_sidecar=False)

            self.assertTrue(rbb.is_streamable_wgpk_v2_pack(v2_pack))
            self.assertFalse(rbb.is_streamable_wgpk_v2_pack(v1_pack))
            self.assertFalse(rbb.is_streamable_wgpk_v2_pack(v2_no_sidecar))
            self.assertFalse(rbb.is_streamable_wgpk_v2_pack(tmp / "external" / "missing.wgsl.pack"))

            def run_dry(*argv: str, ram_gb: float = 64.0, env: dict[str, str] | None = None) -> tuple[dict[str, Any], str]:
                out, err = io.StringIO(), io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    code = rbb.main(
                        ["--dry-run", "--name", "lr-test", *argv],
                        chrome_discoverer=lambda *a, **k: fx["chrome"],
                        ram_detector=lambda: ram_gb,
                        env={} if env is None else env,
                        repo_root=fx["repo"],
                    )
                self.assertEqual(code, 0, err.getvalue())
                return json.loads(out.getvalue()), err.getvalue()

            # 1) Auto-enabled on 16 GB host with v2 shader pack -> enables ramProfile=low + caps (auto HTTP Range streaming needs no URL flag)
            payload, stderr = run_dry(
                "--exe", str(fx["exe"]), "--game-dir", str(fx["game_dir"]), "--shader-pack", str(v2_pack),
                ram_gb=16.0,
            )
            self.assertTrue(payload["low_ram"])
            self.assertEqual(payload["pthread_pool_size"], 4)
            self.assertEqual(payload["link_jobs"], 1)
            self.assertLessEqual(payload["jobs"], rbb.LOW_RAM_MAX_BUILD_JOBS)
            self.assertNotIn("stream_shaders", payload)
            self.assertEqual(payload["chrome_js_flags"], list(rbb.LOW_RAM_V8_JS_FLAGS))
            self.assertNotIn("streamShaders=", payload["url"])
            self.assertIn("ramProfile=low", payload["url"])
            self.assertIn("[low-ram] enabled", stderr)
            self.assertIn("--no-low-ram", stderr)
            self.assertNotIn(str(tmp), stderr)
            wasm_step = next(s["cmd"] for s in payload["plan"] if s["stage"] == "guest_wasm")
            self.assertIn("--pthread-pool-size", wasm_step)
            self.assertEqual(wasm_step[wasm_step.index("--pthread-pool-size") + 1], "4")
            self.assertIn("--link-jobs", wasm_step)
            self.assertEqual(wasm_step[wasm_step.index("--link-jobs") + 1], "1")

            # 2) Explicit --no-low-ram disables low-RAM mode on 16 GB host (while keeping default V8 Wasm memory-saver ON)
            payload_off, stderr_off = run_dry(
                "--exe", str(fx["exe"]), "--game-dir", str(fx["game_dir"]), "--shader-pack", str(v2_pack),
                "--no-low-ram",
                ram_gb=16.0,
            )
            self.assertFalse(payload_off["low_ram"])
            self.assertIsNone(payload_off["pthread_pool_size"])
            self.assertNotIn("stream_shaders", payload_off)
            self.assertTrue(payload_off["wasm_memory_saver"])
            self.assertEqual(payload_off["chrome_js_flags"], list(rbb.DEFAULT_V8_WASM_MEMORY_SAVER_JS_FLAGS))
            self.assertNotIn("ramProfile=low", payload_off["url"])
            self.assertNotIn("[low-ram]", stderr_off)

            # 3) Explicit --low-ram on 64 GB host + explicit --pthread-pool-size 8 + -j 6
            payload_ov, stderr_ov = run_dry(
                "--exe", str(fx["exe"]), "--game-dir", str(fx["game_dir"]), "--shader-pack", str(v2_pack),
                "--low-ram", "--pthread-pool-size", "8", "-j", "6",
                ram_gb=64.0,
            )
            self.assertTrue(payload_ov["low_ram"])
            self.assertEqual(payload_ov["pthread_pool_size"], 8)
            self.assertEqual(payload_ov["jobs"], 6)
            self.assertNotIn("streamShaders=", payload_ov["url"])
            self.assertIn("ramProfile=low", payload_ov["url"])
            self.assertIn("[low-ram] enabled (explicit --low-ram)", stderr_ov)

            # 4) WGPK v1 pack works cleanly in low-RAM mode without any streamShaders query flag
            payload_v1, _ = run_dry(
                "--trust-build", "--shader-pack", str(v1_pack), "--low-ram",
                ram_gb=64.0,
            )
            self.assertTrue(payload_v1["low_ram"])
            self.assertIn("ramProfile=low", payload_v1["url"])
            self.assertNotIn("streamShaders=", payload_v1["url"])

            # 5) PLAYGTA6_NATIVE_SHADER_PACK auto-discovered when --shader-pack is omitted in low-RAM mode
            payload_env_v2, _ = run_dry(
                "--trust-build", "--low-ram",
                ram_gb=64.0,
                env={"PLAYGTA6_NATIVE_SHADER_PACK": str(v2_pack)},
            )
            self.assertNotIn("streamShaders=", payload_env_v2["url"])
            self.assertEqual(payload_env_v2["shader_staging"][0]["name"], "std.wgsl.pack")

    def test_run_browser_session_forwards_low_ram_chrome_flags_and_url(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            fx = _make_minimal_repo(tmp)
            run_dir = fx["build_dir"] / "runs" / "sess-low-ram"
            run_dir.mkdir(parents=True)
            spawned_cmds: list[list[str]] = []
            navigated_urls: list[str] = []

            class FakeProc:
                returncode = None

                def poll(self) -> int | None:
                    return self.returncode

                def terminate(self) -> None:
                    self.returncode = 0

                def wait(self, timeout: float | None = None) -> int:
                    self.returncode = 0
                    return 0

                def kill(self) -> None:
                    self.returncode = -9

            class FakeCdp:
                def __init__(self, _ws_url: str) -> None:
                    pass

                def connect(self) -> None:
                    pass

                def close(self) -> None:
                    pass

                def drain_events(self, timeout: float = 0.0) -> list[dict[str, Any]]:
                    return []

                def send(self, method: str, params: dict[str, Any] | None = None, timeout: float = 5.0) -> dict[str, Any]:
                    if method == "Page.navigate" and params:
                        navigated_urls.append(str(params.get("url", "")))
                    if method == "Runtime.evaluate":
                        return {
                            "result": {
                                "value": {
                                    "state": "running_wasm",
                                    "bootMode": "real-wasm64",
                                    "presentCount": 1,
                                    "hud": {"logLines": []},
                                }
                            }
                        }
                    return {}

            def fake_popen(cmd: list[str], **_kw: Any) -> FakeProc:
                spawned_cmds.append(list(cmd))
                return FakeProc()

            result = rbb.run_browser_session(
                repo=fx["repo"],
                run_dir=run_dir,
                chrome_path=fx["chrome"],
                port=0,
                boot_dir=fx["boot_dir"],
                game_dir=fx["game_dir"],
                shaders_dir=None,
                duration_s=0.05,
                headless=True,
                smoke=False,
                send_input=False,
                capture_frames=False,
                frame_interval_s=1.0,
                encode_mp4=False,
                low_ram=True,
                popen_fn=fake_popen,
                cdp_factory=FakeCdp,
                wait_server_fn=lambda *a, **k: {"status_code": 200},
                wait_cdp_fn=lambda *a, **k: "ws://127.0.0.1:9222/devtools/page/1",
            )
            self.assertTrue(result.low_ram)
            self.assertEqual(len(spawned_cmds), 2)
            chrome_cmd = spawned_cmds[1]
            self.assertIn(
                "--js-flags=--wasm-lazy-compilation --wasm-lazy-validation --wasm-code-gc",
                chrome_cmd,
            )
            self.assertEqual(len(navigated_urls), 1)
            self.assertNotIn("streamShaders=", navigated_urls[0])
            self.assertIn("ramProfile=low", navigated_urls[0])


@unittest.skipUnless(POWERSHELL and os.name == "nt", "needs Windows PowerShell")
class PlayLocalPs1LowRamTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        (self.tmp / "prebuilt.json").write_text(json.dumps({"commit": "0" * 40, "built_at": "x"}), encoding="utf-8")
        staged = self.tmp / "build" / "staged-shaders"
        staged.mkdir(parents=True)
        (staged / "s.pack").write_bytes(b"x")

    def _run_play_local(self, *args: str, expect_ok: bool = True, **env: str) -> subprocess.CompletedProcess[str]:
        e = dict(
            os.environ,
            PLAYGTA6_EXE=r"C:\fake\game.exe",
            GTA6_GAME_DIR=r"C:\fake\pkg",
            **env,
        )
        proc = subprocess.run(
            [
                POWERSHELL,
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(REPO_ROOT / "tools" / "play_local.ps1"),
                "-Prebuilt",
                "-PrebuiltDir",
                str(self.tmp),
                "-Name",
                "lr-dry",
                "-DryRun",
                *args,
            ],
            capture_output=True,
            text=True,
            env=e,
            timeout=180,
            cwd=str(self.tmp),
        )
        if expect_ok:
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        return proc

    def test_play_local_ps1_parses_with_zero_errors(self) -> None:
        script_path = str(REPO_ROOT / "tools" / "play_local.ps1")
        ps_cmd = (
            "$tokens = $null; $errors = $null; "
            f"[void][System.Management.Automation.Language.Parser]::ParseFile('{script_path}', [ref]$tokens, [ref]$errors); "
            "Write-Output $errors.Count; "
            "if ($errors.Count -gt 0) { $errors | ForEach-Object { Write-Error $_ }; exit 1 }"
        )
        proc = subprocess.run(
            [POWERSHELL, "-NoProfile", "-NonInteractive", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(proc.stdout.strip().splitlines()[-1], "0")

    def test_play_local_ps1_low_ram_forwarding_and_precedence(self) -> None:
        # 1) Auto-detect on 16 GB host -> forwards --low-ram and emits [low-ram] banner
        out_auto_16 = self._run_play_local(PLAYGTA6_HOST_RAM_GB="16").stdout
        self.assertIn("[low-ram] enabled", out_auto_16)
        self.assertIn("--low-ram", out_auto_16)
        self.assertNotIn("--no-low-ram", out_auto_16)

        # 2) Auto-detect on 64 GB host -> omits --low-ram and --no-low-ram
        out_auto_64 = self._run_play_local(PLAYGTA6_HOST_RAM_GB="64").stdout
        self.assertNotIn("[low-ram] enabled", out_auto_64)
        self.assertNotIn("--low-ram", out_auto_64)
        self.assertNotIn("--no-low-ram", out_auto_64)

        # 3) Explicit -LowRam forces ON even on 64 GB host + forwards -PthreadPoolSize
        out_force_on = self._run_play_local(
            "-LowRam", "-PthreadPoolSize", "6",
            PLAYGTA6_HOST_RAM_GB="64",
        ).stdout
        self.assertIn("[low-ram] enabled (explicit -LowRam)", out_force_on)
        self.assertIn("--low-ram", out_force_on)
        self.assertNotIn("--stream-shaders", out_force_on)
        self.assertNotIn("--no-stream-shaders", out_force_on)
        self.assertIn("--pthread-pool-size 6", out_force_on)

        # 4) Explicit -NoLowRam forces OFF even on 16 GB host
        out_force_off = self._run_play_local("-NoLowRam", PLAYGTA6_HOST_RAM_GB="16").stdout
        self.assertNotIn("[low-ram] enabled", out_force_off)
        self.assertIn("--no-low-ram", out_force_off)

        # 5) Mutually exclusive -LowRam -NoLowRam fails cleanly
        proc_bad = self._run_play_local("-LowRam", "-NoLowRam", expect_ok=False)
        self.assertNotEqual(proc_bad.returncode, 0)
        self.assertIn("exclusive", proc_bad.stdout + proc_bad.stderr)

        # 6) -NoWasmMemorySaver / -EagerWasmTierUp forward --no-wasm-memory-saver (omitted by default)
        self.assertNotIn("--no-wasm-memory-saver", out_auto_64)
        self.assertNotIn("--no-wasm-memory-saver", out_force_off)
        self.assertNotIn("--wasm-no-tier-up", out_auto_64)
        self.assertNotIn("--wasm-no-tier-up", out_auto_16)
        out_no_wms = self._run_play_local("-NoWasmMemorySaver", PLAYGTA6_HOST_RAM_GB="64").stdout
        self.assertIn("--no-wasm-memory-saver", out_no_wms)
        out_eager = self._run_play_local("-EagerWasmTierUp", PLAYGTA6_HOST_RAM_GB="64").stdout
        self.assertIn("--no-wasm-memory-saver", out_eager)

        # 7) -WasmNoTierUp forwards --wasm-no-tier-up and rejects conflicting opt-out switches
        out_no_tier_up = self._run_play_local("-WasmNoTierUp", PLAYGTA6_HOST_RAM_GB="16").stdout
        self.assertIn("--wasm-no-tier-up", out_no_tier_up)
        for bad_combo in (("-WasmNoTierUp", "-NoWasmMemorySaver"), ("-WasmNoTierUp", "-EagerWasmTierUp")):
            proc_conflict = self._run_play_local(*bad_combo, expect_ok=False, PLAYGTA6_HOST_RAM_GB="64")
            self.assertNotEqual(proc_conflict.returncode, 0)
            self.assertIn("-WasmNoTierUp", proc_conflict.stdout + proc_conflict.stderr)


if __name__ == "__main__":
    unittest.main()
