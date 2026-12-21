#!/usr/bin/env python3
"""One-command browser boot & test runner: rebuild what is stale, serve locally, drive Chrome via CDP, keep the run.

    python tools/run_browser_boot.py [--preset smoke|start-screen|long] [--name NAME]
        [--smoke] [--boot-dir DIR] [--game-dir DIR] [--shader-pack FILE] [--out-dir DIR]
        [--runs-dir DIR] [--port PORT] [--duration-s N] [--headless | --headed]
        [--chrome PATH] [--trust-build] [--rebuild] [--no-build] [--dry-run] [--build-only] [--web-dir DIR]
        [--capture-frames [DIR]] [--capture-interval-sec SEC] [--mp4] [--mp4-fps FPS]
        [--mp4-skip-black] [--hide-hud] [--hold-until-visible auto|on|off]
        [--baseline NAME|DIR]
        [--input-script PRESET] [--shader-stage-dir DIR]
        [--stream-threshold-mb MB] [--low-ram | --no-low-ram]
        [--wasm-memory-saver | --no-wasm-memory-saver | --eager-wasm-tier-up]
        [--wasm-no-tier-up] [--wasm-max-committed-code-mb MB]
        [--pthread-pool-size N]
        [--safe-skips] [--skip-shader HASH]
        [--console-wasm-log | --no-console-wasm-log] [--screenshot-at SPEC]
        [--user-data-dir DIR | --persist-profile]
        [--boot-options JSON|FILE] [--report-to-log] [--max-wall-ms MS] [--dump-pipelines]
        [--quiet-server] [--warm-boot-check] [--warm-duration-s N] [--save-warm-list FILE]

What it does, in order:

1. Staleness & build plan (real-game mode; skipped for `--smoke` and `--trust-build`):
   - `recomp`: `cargo build --release -p playgta6-recomp` when missing or older than
     workspace sources (only when `program` needs to be built or `--exe` is provided).
   - `program`: `playgta6-recomp build-program <exe> --out <boot-dir> --target wasm64
     --memory-model window-runs --indirect-dispatch shard --jobs N` (+ `--dll-dir <game-dir>`)
     when `<boot-dir>/program-manifest.json` is missing or stale. A stale program is first
     looked up in the content-keyed lift cache shared with run_native_boot.py
     (tools/lift_cache.py: `<object cache>-lift`, or `PLAYGTA6_LIFT_CACHE`; `off` disables):
     a hit hard-links the cached lift in and skips the recomp build and the lift; a miss lifts
     and stores it. Guest objects are reused per shard from `<build-dir>/wasm_obj_cache`, which
     build_guest_wasm.py keys by source content and flags.
   - `runtime_configure` / `runtime_lib`: Release PIC `libplaygta6_core.a` built via
     `emcmake cmake` (`-sMEMORY64=1 -pthread -fPIC`) when missing or older than `runtime/`.
   - `guest_wasm`: `python tools/build_guest_wasm.py <boot-dir> --out-dir <out-dir> ...`
     with the capped split flags (`--split-modules 2 --split-strategy capped
     --link-guest-boot --browser-boot-exports --proxy-to-pthread --strip --no-link-opt`)
     when `runtime.wasm`/`runtime.js` is missing or stale.
   - Optional `--shader-pack FILE`: stages it as `splash.wgsl.pack` (the name the loader prefers) with
     its sidecars (`.reflect.json`, `.prewarm.pg6w`, `.wgslmeta.json`, ..., `reflection-manifest.json`,
     README) into a gitignored directory served at `/shaders/` (or serves it in place when that is
     unambiguous), fails fast on a missing/non-WGPK pack, and after the run reports `pack_mismatch`
     (another pack, entry count or size was loaded) or `smoke_demo` instead of `ok`
     (see `shader_pack_guard.py`). A streamed WGPK v2 pack (v2 header + `.reflect.json`, low-RAM / v2
     streaming mode) keeps its own name instead, since the loader streams from `/shaders/<name>`.
     Pass `--shader-pack <file>`; it is staged at `<shaders dir>/splash.wgsl.pack`, served as
     `/shaders/splash.wgsl.pack` whatever `--web-dir` is (the server's pack URL is checked before Chrome
     starts), and a run that loaded another pack or drew nothing from it is `pack_mismatch`/`pack_no_draws`.
2. Local server + Chrome CDP session:
   - Picks a free localhost port (or `--port`), starts `server/serve_local.py` with
     `COOP`/`COEP` headers, and waits until `/api/status` responds.
   - Discovers Chrome/Chromium/Edge automatically (`--chrome`, `CHROME_PATH`, PATH,
     standard OS install paths) and launches it with a clean temporary `--user-data-dir`,
     ephemeral CDP debugging port, `--enable-unsafe-webgpu`, and `--headless=new` (unless
     `--headed`).
   - Connects over pure-Python stdlib CDP WebSocket, collects console logs, page errors,
     HUD/WebGPU/boot telemetry, optional screenshots (`--capture-frames`), optional H.264
     MP4 via `ffmpeg` (`--mp4`), and scripted input on `start-screen`.
   - Always tears down Chrome, temp user-data-dir, and `serve_local.py` in `finally:`, on every exit path (exception, timeout,
     Ctrl-C, SIGTERM/SIGBREAK). Both process trees run in a Windows Job Object with kill-on-close (elsewhere their `ps` descendants
     are killed), so Chrome's renderer/GPU/utility children go too, even if the runner itself is killed.
3. Uniform artifacts under `<runs-dir>/<name>/` (default `work/browser-boot/runs/<name>/`,
   gitignored, zero host paths in shared outputs):
   - `boot-report.json` (`playgta6-boot-report` v2, compatible with `compare_boot_reports.py`)
   - `boot.log` (full untruncated `[pg6-boot] ` guest/boot/d3d12_xs stream, page errors, WebGPU validation, milestones)
   - `console.log`
   - `telemetry.json`
   - `command.json`
   - `digest.txt`
   - optional `screenshots/shot_<tag>.png` (`--screenshot-at`), `frames/frame_0001.jpg`... and `capture.mp4`
4. Optional `--baseline NAME|DIR` invokes `tools/compare_boot_reports.py`.

Exit code: 0 ok (and matches baseline if given), 1 fault, smoke failure or baseline differences,
2 usage or build error,
3 the browser session produced no report.
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import http.client
import io
import json
import math
import atexit
import os
import re
import select
import shlex
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.request
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import parse_qsl, urlencode, urlsplit

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import boot_query_flags  # noqa: E402
import compare_boot_reports  # noqa: E402
import browser_boot_diagnostics  # noqa: E402
import browser_screenshots  # noqa: E402
import browser_thread_state_poll  # noqa: E402
import browser_cpu_profile  # noqa: E402
import browser_gpu_trace  # noqa: E402
import chrome_host_memory  # noqa: E402
import guest_symbols  # noqa: E402
import stop_message  # noqa: E402
import clean_build_dirs  # noqa: E402
import collect_warm_list  # noqa: E402
import prebuilt_guard  # noqa: E402
import lift_cache  # noqa: E402
import luma_sampler  # noqa: E402
import shader_pack_guard  # noqa: E402
import artifact_stamps  # noqa: E402
import shader_pack_freshness  # noqa: E402
import bcpack_browser_config  # noqa: E402

EXE_SUFFIX = ".exe" if sys.platform == "win32" else ""
SOURCE_SUFFIXES = {".cpp", ".h", ".hpp", ".c", ".cmake", ".txt", ".rs", ".toml"}
REPORT_SCHEMA = "playgta6-boot-report"
REPORT_SCHEMA_VERSION = 2
WEBSOCKET_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

DEFAULT_BUILD_DIR_REL = Path("work") / "browser-boot"
DEFAULT_RUNS_DIR_REL = DEFAULT_BUILD_DIR_REL / "runs"
DEFAULT_BOOT_DIR_REL = Path("work") / "recomp_build"
DEFAULT_OUT_DIR_REL = Path("web") / "dist"
DEFAULT_RUNTIME_PIC_REL = DEFAULT_BUILD_DIR_REL / "runtime-pic" / "libplaygta6_core.a"
DEFAULT_SHADER_STAGE_REL = DEFAULT_BUILD_DIR_REL / "staged-shaders"

PRESETS: dict[str, dict[str, Any]] = {
    "smoke": {"duration_s": 60.0, "input": False},
    "start-screen": {"duration_s": 120.0, "input": True},
    "long": {"duration_s": 600.0, "input": False},
}
SMOKE_MODE_DEFAULT_DURATION_S = 10.0
INPUT_START_S = 5.0
INPUT_PERIOD_S = 1.0
INPUT_HOLD_S = 0.1
DEFAULT_FRAME_INTERVAL_S = 1.0
DEFAULT_CAPTURE_INTERVAL_SEC = 2.0
DEFAULT_VIEWPORT_WIDTH = 1280
DEFAULT_VIEWPORT_HEIGHT = 720
CANVAS_MIN_X = 410
DEFAULT_POLL_INTERVAL_S = 0.5
SERVER_READY_TIMEOUT_S = 15.0
SERVER_STATUS_REQUEST_TIMEOUT_S = 5.0
SERVER_STATUS_ATTEMPTS = 3
CDP_READY_TIMEOUT_S = 15.0
CDP_PROBE_TIMEOUT_S = 15.0
HOLD_UNTIL_VISIBLE_CHOICES: tuple[str, ...] = ("auto", "on", "off")
DEFAULT_FPS_WINDOW_MS = 5000.0
DEFAULT_FPS_RAMP_FRACTION = 0.2
DEFAULT_FPS_MAX_RAMP_MS = 30000.0
TARGET_FPS_THRESHOLD = 30.0

DEFAULT_V8_WASM_MEMORY_SAVER_JS_FLAGS: tuple[str, ...] = (
    "--wasm-lazy-compilation",
    "--wasm-lazy-validation",
    "--wasm-code-gc",
)
V8_WASM_NO_TIER_UP_JS_FLAG: str = "--no-wasm-tier-up"
V8_WASM_MAX_COMMITTED_CODE_MB_FLAG_PREFIX: str = "--wasm-max-committed-code-mb="
LOW_RAM_THRESHOLD_GB = 20.0
# Backwards-compatible alias for callers/tests; these V8 Wasm memory-saver flags are now
# enabled by default for all Chrome runs regardless of host RAM / --no-low-ram unless
# explicitly disabled via --no-wasm-memory-saver / --eager-wasm-tier-up. Hot functions
# still dynamically tier up to TurboFan (V8's default --wasm-dynamic-tiering) unless
# Liftoff-only execution is explicitly requested via --wasm-no-tier-up.
LOW_RAM_V8_JS_FLAGS: tuple[str, ...] = DEFAULT_V8_WASM_MEMORY_SAVER_JS_FLAGS
LOW_RAM_PTHREAD_POOL_SIZE = 4
LOW_RAM_MAX_BUILD_JOBS = 2
LOW_RAM_MAX_LINK_JOBS = 1

# Known GPU-hang shader quarantine list matching tools/play_native.ps1 (-SafeSkips) and
# web/workers/wgpu_frame_breakdown.js (SAFE_SKIP_SHADERS).
SAFE_SKIP_SHADERS: tuple[str, ...] = ("0x1d5ef96dc60f41ea",)
_SHADER_HASH_HEX_RE = re.compile(r"^(?:0[xX])?([0-9a-fA-F]{1,16})$")

CONSOLE_WASM_LOG_PREFIX = "[pg6-boot] "
DEFAULT_SCREENSHOT_AT_SPECS: tuple[str, ...] = ("FIRST_VISIBLE_FRAME", "30s", "60s", "end")
_SCREENSHOT_AT_ALIASES: dict[str, str] = {
    "first_visible": "FIRST_VISIBLE_FRAME",
    "first_visible_frame": "FIRST_VISIBLE_FRAME",
    "first-visible": "FIRST_VISIBLE_FRAME",
    "first-visible-frame": "FIRST_VISIBLE_FRAME",
    "first_present": "FIRST_PRESENT",
    "first-present": "FIRST_PRESENT",
    "start_screen": "START_SCREEN",
    "start-screen": "START_SCREEN",
    "intro_video": "INTRO_VIDEO",
    "intro-video": "INTRO_VIDEO",
    "main_menu": "MAIN_MENU",
    "main-menu": "MAIN_MENU",
    "in_game": "IN_GAME",
    "in-game": "IN_GAME",
}
_BOOT_LOG_RELEVANT_RE = re.compile(
    r"(?:\[pg6-boot\]|\[wasm\]|\[boot\]|\[wgpu_worker\]|\[frame_graph_trace\]|\bd3d12_xs:|webgpu|validation\s+error|uncapturederror|device\s+lost|\[pageerror\]|\[milestone\])",
    re.IGNORECASE,
)
_DEFAULT_PERSIST_PROFILE_NAME = "chrome-profile"
_RUNTIME_DIAG_GPU_KEYS: tuple[str, ...] = (
    "texture_budget",
    "textureBudget",
    "binding_fallbacks",
    "bindingFallbacks",
    "gpu_drop_table",
    "gpuDropTable",
    "ro_pack",
    "roPack",
    "st_spill",
    "stSpill",
    "rect_list",
    "rectList",
    "layout_over_limit",
    "layoutOverLimit",
    "shader_module_lru",
    "shaderModuleLru",
)

COPY_CHUNK_BYTES = 256 * 1024

ALLOWED_INPUT_SCRIPT_PRESETS: dict[str, str] = {
    "calibration-skip": "calibration-skip",
    "chrome-full-boot": "chrome-full-boot",
    "chrome-menu-flow": "chrome-menu-flow",
    "chrome-menu-flow-2": "chrome-menu-flow-2",
    "chrome-menu-flow-4": "chrome-menu-flow-4",
    "chrome-menu-flow-5": "chrome-menu-flow-5",
    "chrome-menu-flow-6": "chrome-menu-flow-6",
    "chrome-to-ingame": "chrome-to-ingame",
    "intro-watch": "intro-watch",
    "legal-notices": "legal-notices",
    "menu-flow": "menu-flow",
    "menu-to-ingame": "menu-to-ingame",
    "start-screen": "start-screen",
}
INPUT_SCRIPT_ALIASES: dict[str, str] = ALLOWED_INPUT_SCRIPT_PRESETS
_SAFE_INPUT_SCRIPT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
PLAYABILITY_STATES: tuple[str, ...] = (
    "BOOTING",
    "FIRST_PRESENT",
    "START_SCREEN",
    "INTRO_VIDEO",
    "MAIN_MENU",
    "IN_GAME",
)
_PLAYABILITY_STATE_RANK: dict[str, int] = {name: idx for idx, name in enumerate(PLAYABILITY_STATES)}
M4_MILESTONES: tuple[str, ...] = (
    "FIRST_VISIBLE_FRAME",
    "START_SCREEN",
    "INTRO_VIDEO",
    "MAIN_MENU",
    "IN_GAME",
)
_M4_MILESTONE_FAILURE_RE = re.compile(
    r"\b(?:fail(?:ed|s|ure)?|error|unresolved|missing|unimplemented|abort(?:ed)?|timeout|timed[\s_-]*out|crash(?:ed)?|exception|not[\s_-]+reached|never[\s_-]+reached)\b",
    re.IGNORECASE,
)
_M4_MILESTONE_TOKEN_RE = re.compile(
    r"\b(FIRST_VISIBLE_FRAME|START_SCREEN|INTRO_VIDEO|MAIN_MENU|IN_GAME)\b",
    re.IGNORECASE,
)
_M4_MILESTONE_AT_RE = re.compile(
    r"\b(FIRST_VISIBLE_FRAME|START_SCREEN|INTRO_VIDEO|MAIN_MENU|IN_GAME)\b[^\r\n]{0,64}?\bat\s+(\d+(?:\.\d+)?)\s*(ms|s)\b",
    re.IGNORECASE,
)
_M4_MILESTONE_KV_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("START_SCREEN", re.compile(r"\b(?:bootToStartScreenMs|boot_to_start_screen_ms)\s*[=:]\s*(\d+(?:\.\d+)?)\b")),
    ("INTRO_VIDEO", re.compile(r"\b(?:bootToIntroVideoMs|boot_to_intro_video_ms)\s*[=:]\s*(\d+(?:\.\d+)?)\b")),
    ("MAIN_MENU", re.compile(r"\b(?:bootToMainMenuMs|boot_to_main_menu_ms)\s*[=:]\s*(\d+(?:\.\d+)?)\b")),
    ("IN_GAME", re.compile(r"\b(?:bootToInGameMs|boot_to_in_game_ms)\s*[=:]\s*(\d+(?:\.\d+)?)\b")),
)
_PLAYABILITY_STATE_KV_RE = re.compile(
    r"\b(?:playabilityState|playability_state|m4Phase|m4_phase)\s*[=:]\s*([A-Za-z_]+)\b"
)
AUDIO_CONTEXT_STATES: frozenset[str] = frozenset(
    {"running", "active", "suspended", "interrupted", "closed", "headless-drain"}
)
AUDIO_OUTPUT_STATES: frozenset[str] = frozenset({"active", "suspended", "headless-drain"})
_AUDIO_CONTEXT_STATE_KV_RE = re.compile(
    r"\b(?:audio_context_state|audioContextState|context_state|contextState)\s*[=:]\s*([A-Za-z_-]+)\b",
    re.IGNORECASE,
)
_AUDIO_OUTPUT_STATE_KV_RE = re.compile(
    r"\b(?:audio_output_state|audioOutputState|output_state|outputState)\s*[=:]\s*([A-Za-z_-]+)\b",
    re.IGNORECASE,
)
_AUDIO_WORKLET_SAB_KV_RE = re.compile(
    r"\b(?:audio_worklet_sab_attached|audioWorkletSabAttached|worklet_sab_attached|workletSabAttached|audio_ring_sab_attached|audioRingSabAttached|ring_sab_attached|ringSabAttached)\s*[=:]\s*(true|false|yes|no|1|0)\b",
    re.IGNORECASE,
)
_AUDIO_EXPLICIT_SAMPLE_RATE_KV_RE = re.compile(
    r"\b(?:audio_sample_rate|audioSampleRate)\s*[=:]\s*(\d+)\b",
    re.IGNORECASE,
)
_AUDIO_GENERIC_SAMPLE_RATE_KV_RE = re.compile(
    r"\b(?:sample_rate|sampleRate)\s*[=:]\s*(\d+)\b",
    re.IGNORECASE,
)
_AUDIO_EXPLICIT_GUEST_FRAMES_DRAINED_KV_RE = re.compile(
    r"\b(?:audio_guest_frames_drained|audioGuestFramesDrained|guest_frames_drained|guestFramesDrained|guest_drained_frames|guestDrainedFrames)\s*[=:]\s*(\d+)\b"
)
_AUDIO_LOG_CONTEXT_RE = re.compile(
    r"\[audio\]|audio_worker|audio_engine|audio_ring|audioContext|guest[\s_-]*pcm[\s_-]*ring|guestRing|guestFramesDrained|playgta6_audio_ring",
    re.IGNORECASE,
)
_OPFS_INT_KV_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("opfsHits", re.compile(r"\b(?:opfsHits|opfs_hits|opfsCacheHits|opfs_cache_hits)\s*[=:]\s*(\d+)\b")),
    ("opfsMisses", re.compile(r"\b(?:opfsMisses|opfs_misses|opfsCacheMisses|opfs_cache_misses)\s*[=:]\s*(\d+)\b")),
    ("opfsWrites", re.compile(r"\b(?:opfsWrites|opfs_writes)\s*[=:]\s*(\d+)\b")),
    ("bytesFromOpfs", re.compile(r"\b(?:bytesFromOpfs|bytes_from_opfs)\s*[=:]\s*(\d+)\b")),
)
_OPFS_HIT_RATE_PCT_KV_RE = re.compile(
    r"\b(?:opfsHitRatePct|opfs_hit_rate_pct|warmBootHitRatePct|warm_boot_hit_rate_pct)\s*[=:]\s*(\d+(?:\.\d+)?)\b"
)
_GPU_MEMORY_KEYS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("liveBufferBytes", ("liveBufferBytes", "live_buffer_bytes")),
    ("liveTextureBytes", ("liveTextureBytes", "live_texture_bytes")),
    ("peakBufferBytes", ("peakBufferBytes", "peak_buffer_bytes")),
    ("peakTextureBytes", ("peakTextureBytes", "peak_texture_bytes")),
    ("stagingPoolBytes", ("stagingPoolBytes", "staging_pool_bytes")),
    ("pendingDeferredDestroys", ("pendingDeferredDestroys", "pending_deferred_destroys")),
    ("pendingDeferredDestroyBytes", ("pendingDeferredDestroyBytes", "pending_deferred_destroy_bytes")),
    ("deferredHighWaterFlushes", ("deferredHighWaterFlushes", "deferred_high_water_flushes")),
    ("vramBytes", ("vramBytes", "vram_bytes")),
    ("totalLiveGpuBytes", ("totalLiveGpuBytes", "total_live_gpu_bytes")),
)
_GPU_MEMORY_KV_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (
        canonical,
        re.compile(r"\b(?:" + "|".join(re.escape(alias) for alias in aliases) + r")\s*[=:]\s*(\d+)\b"),
    )
    for canonical, aliases in _GPU_MEMORY_KEYS
)
_RENDERER_MEMORY_INT_KV_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "sharedModulesDeliveredToPthreads",
        re.compile(r"\b(?:sharedModulesDeliveredToPthreads|shared_modules_delivered_to_pthreads)\s*[=:]\s*(\d+)\b"),
    ),
    (
        "wasmLinearMemoryBytes",
        re.compile(r"\b(?:wasmLinearMemoryBytes|wasm_linear_memory_bytes)\s*[=:]\s*(\d+)\b"),
    ),
    (
        "jsHeapUsedBytes",
        re.compile(r"\b(?:jsHeapUsedBytes|js_heap_used_bytes|usedJSHeapSize|used_js_heap_size)\s*[=:]\s*(\d+)\b"),
    ),
    (
        "jsHeapTotalBytes",
        re.compile(r"\b(?:jsHeapTotalBytes|js_heap_total_bytes|totalJSHeapSize|total_js_heap_size)\s*[=:]\s*(\d+)\b"),
    ),
)
GPU_HANG_RECOVERY_INT_KEYS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("coalescedPresents", ("coalescedPresents", "coalesced_presents")),
    ("oversizedWgslFallbacks", ("oversizedWgslFallbacks", "oversized_wgsl_fallbacks")),
    ("deviceLostCount", ("deviceLostCount", "device_lost_count")),
    ("deviceRecoveredCount", ("deviceRecoveredCount", "device_recovered_count")),
)
_COALESCED_PRESENT_SUBMISSIONS_ALIASES: tuple[str, ...] = (
    "coalescedPresentSubmissions",
    "coalesced_present_submissions",
)
GPU_HANG_RECOVERY_BOOL_KEYS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("swapchainProbeInFlight", ("swapchainProbeInFlight", "swapchain_probe_in_flight")),
    ("rangedPackActive", ("rangedPackActive", "ranged_pack_active")),
)
GPU_HANG_RECOVERY_KEYS: tuple[str, ...] = (
    "coalescedPresents",
    "oversizedWgslFallbacks",
    "deviceLostCount",
    "deviceRecoveredCount",
    "swapchainProbeInFlight",
    "rangedPackActive",
)
_GPU_HANG_RECOVERY_INT_KV_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (
        canonical,
        re.compile(r"\b(?:" + "|".join(re.escape(alias) for alias in aliases) + r")\s*[=:]\s*(\d+)\b"),
    )
    for canonical, aliases in GPU_HANG_RECOVERY_INT_KEYS
)
_COALESCED_SUBMISSIONS_KV_RE = re.compile(
    r"\b(?:coalescedPresentSubmissions|coalesced_present_submissions)\s*[=:]\s*(\d+)\b"
)
_GPU_HANG_RECOVERY_BOOL_KV_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (
        canonical,
        re.compile(
            r"\b(?:" + "|".join(re.escape(alias) for alias in aliases) + r")\s*[=:]\s*(true|false)\b",
            re.IGNORECASE,
        ),
    )
    for canonical, aliases in GPU_HANG_RECOVERY_BOOL_KEYS
)
MAX_GPU_ADAPTER_LEN = 96
_WGPU_ADAPTER_LOG_RE = re.compile(r"\[wgpu_worker\]\s+WebGPU adapter:\s*([^\r\n]+)", re.IGNORECASE)
_LOG_ELAPSED_PREFIX_RE = re.compile(r"^\s*\[\s*(\d+(?:\.\d+)?)\s*s\s*\]")
_FIRST_VISIBLE_FRAME_LOG_RE = re.compile(
    r"\bFIRST_VISIBLE_FRAME\b|\bfirst[\s_-]*(?:visible|non[\s_-]*black)[\s_-]*frame\b",
    re.IGNORECASE,
)
_FIRST_VISIBLE_FRAME_MS_RE = re.compile(
    r"\b(?:first_visible_frame_ms|firstVisibleFrameMs)\s*[=:]\s*(\d+(?:\.\d+)?)\b"
)
_FIRST_VISIBLE_FRAME_S_RE = re.compile(
    r"\b(?:first_visible_frame_s|firstVisibleFrameS)\s*[=:]\s*(\d+(?:\.\d+)?)\b"
)
_MILESTONE_FIRST_VISIBLE_AT_RE = re.compile(
    r"\bFIRST_VISIBLE_FRAME\b[^\r\n]{0,64}?\bat\s+(\d+(?:\.\d+)?)\s*(ms|s)\b",
    re.IGNORECASE,
)
_BLACK_LOADING_MS_RE = re.compile(r"\b(?:black_loading_ms|blackLoadingMs)\s*[=:]\s*(\d+(?:\.\d+)?)\b")
_BLACK_LOADING_S_RE = re.compile(r"\b(?:black_loading_s|blackLoadingS)\s*[=:]\s*(\d+(?:\.\d+)?)\b")
_AUDIO_RING_CONTEXT_RE = re.compile(
    r"audio_worker|audio_ring|guest[\s_-]*pcm[\s_-]*ring|guestRing|guestFramesDrained|playgta6_audio_ring",
    re.IGNORECASE,
)
_AUDIO_RING_ATTACHED_KV_RE = re.compile(
    r"\b(?:audio_ring_attached|audioRingAttached|guest_ring_attached|guestRingAttached|pcm_ring_attached|pcmRingAttached)\s*[=:]\s*(true|false|yes|no|1|0)\b",
    re.IGNORECASE,
)
_AUDIO_RING_ATTACHED_EVENT_RE = re.compile(
    r"\b(?:attach-guest-pcm-ring|guest[\s_-]*pcm[\s_-]*ring[\s_-]*attached|playgta6_audio_ring[^\r\n]{0,40}\battached)\b",
    re.IGNORECASE,
)
_AUDIO_RING_ATTACH_FAIL_RE = re.compile(
    r"\b(?:failed|error|detached|not\s+attached|false)\b",
    re.IGNORECASE,
)
_AUDIO_RING_DETACHED_EVENT_RE = re.compile(
    r"\b(?:detach-guest-pcm-ring|guest[\s_-]*pcm[\s_-]*ring[\s_-]*detached)\b",
    re.IGNORECASE,
)
_AUDIO_GUEST_FRAMES_DRAINED_KV_RE = re.compile(
    r"\b(?:audio_frames_drained|audioFramesDrained|guest_frames_drained|guestFramesDrained)\s*[=:]\s*(\d+)\b"
)
_AUDIO_GENERIC_FRAMES_DRAINED_KV_RE = re.compile(r"\b(?:frames_drained|framesDrained)\s*[=:]\s*(\d+)\b")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_IEND_CHUNK = b"\x00\x00\x00\x00IEND\xaeB`\x82"

BOOT_OPTIONS_NAME = "boot-options.json"
DEFAULT_DUMP_PIPELINES_DIR = "/pg6_dump"
DEFAULT_DUMP_SUBDIR_NAME = "pg6_dump"
DEFAULT_DUMP_FLUSH_WAIT_S = 3.5
PREFERRED_SHADER_PACK_NAMES: tuple[str, ...] = ("splash.wgsl.pack", "fallback.wgsl.pack")
BOOT_OPTIONS_UINT_KEYS: frozenset[str] = frozenset(
    {
        "max_wall_ms",
        "max_dispatches",
        "arena_log_limit",
        "import_trace_limit",
        "fence_publish_lag_frames",
        "fence_publish_cap_ms",
        "gpu_memory_budget_mb",
        "texture_size_cap",
        "bind_group_slot_budget",
        "storage_reloc_cap_mb",
        "storage_reloc_max_entries",
        "present_max_interval",
        "readback_guard_ms",
        "compute_readback_min_presents",
        "compute_readback_kb_per_present",
        "readback_nonblocking_kinds",
        "readback_hold_trace_ms",
        "guest_clock_max_per_present_ms",
        "indirect_writer_trace",
        "indirect_writer_trace_from_ms",
        "dynamic_descriptors_mb",
        "ro_pack_reuse_mb",
        "section_open_va",
        "section_close_va",
        "section_report_ms",
        "wait_profile_ms",
        "bink_rate_log_ms",
        "xmem_ring_start_ms",
    }
)
BOOT_OPTIONS_BOOL_KEYS: frozenset[str] = frozenset(
    {
        "report_to_log",
        "verify_window_marks",
        "present_pacing",
        "fence_publish_lag",
        "defer_gpu_objects",
        "xmem_shared_pages",
        "present_frame_waits",
        "audio_endpoint",
        "indirect_call_cache",
        "bind_group_trace",
        "dynamic_descriptors",
        "ro_pack_uncapped",
        "ro_pack_reuse",
        "bink_skip",
    }
)
BOOT_OPTIONS_STR_KEYS: frozenset[str] = frozenset(
    {
        "dump_pipelines_dir",
        "indirect_writer_trace_cs",
    }
)
# Guest `--probe` specs separated by ';' (docs/WHEN_IT_CRASHES.md); the hits are logged as `[probe-hit]` lines.
BOOT_OPTIONS_PROBES_KEY = "probes"
_PROBES_RE = re.compile(r"[0-9A-Za-z_.:,+=; -]{1,4096}")
BOOT_OPTIONS_ALLOWED_KEYS: frozenset[str] = (
    BOOT_OPTIONS_UINT_KEYS | BOOT_OPTIONS_BOOL_KEYS | BOOT_OPTIONS_STR_KEYS | {BOOT_OPTIONS_PROBES_KEY, bcpack_browser_config.BOOT_OPTIONS_BCPACK_TABLES_KEY}
)
_UINT64_MAX = (1 << 64) - 1

_UNC_BS_PATH_RE = re.compile(r"\\\\[^\s\"'<>|,;()\[\]]+")
_UNC_FS_PATH_RE = re.compile(r"(?<!:)//[^\s\"'<>|,;()\[\]]+")
_WINDOWS_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s\"'<>|,;()\[\]]*")
_POSIX_PATH_RE = re.compile(
    r"/(?:Users|home|tmp|var|opt|root|mnt|private|etc|usr|Library|Volumes)/[^\s\"'<>|,;()\[\]]*"
)

CommandRunner = Callable[[list[str], Path, Path | None, float | None], int]
WhichFn = Callable[[str], str | None]


class RunnerError(Exception):
    """Usage, environment, or build failure (exit code 2)."""


class CdpError(Exception):
    """Chrome DevTools Protocol transport or command failure."""


# ---------------------------------------------------------------------------
# Sanitization (zero host paths / usernames in artifacts and dry-run output)
# ---------------------------------------------------------------------------


def _current_usernames() -> list[str]:
    names: list[str] = []
    for candidate in (
        os.environ.get("USERNAME", ""),
        os.environ.get("USER", ""),
        os.environ.get("LOGNAME", ""),
    ):
        cleaned = candidate.strip()
        if len(cleaned) >= 3 and cleaned not in names:
            names.append(cleaned)
    try:
        home_name = Path.home().name.strip()
        if len(home_name) >= 3 and home_name not in names:
            names.append(home_name)
    except (OSError, RuntimeError):
        pass
    return names


def sanitize_text(raw: str | None) -> str:
    """Strip Windows/POSIX/UNC host paths and active usernames."""
    if raw is None:
        return ""
    text = str(raw)
    text = _UNC_BS_PATH_RE.sub("<path>", text)
    text = text.replace("\\", "/")
    text = _WINDOWS_PATH_RE.sub("<path>", text)
    text = _UNC_FS_PATH_RE.sub("<path>", text)
    text = _POSIX_PATH_RE.sub("<path>", text)
    for username in _current_usernames():
        pattern = re.compile(
            rf"(?<![A-Za-z0-9_]){re.escape(username)}(?![A-Za-z0-9_])",
            re.IGNORECASE,
        )
        text = pattern.sub("<user>", text)
    return text


def basename_label(source: str | Path | None) -> str:
    """Basename-only label; splits on both `/` and `\\` regardless of host OS."""
    if source is None:
        return "<unknown>"
    raw = str(source).strip()
    if not raw:
        return "<unknown>"
    stripped = raw.rstrip("/\\")
    if not stripped:
        return "<unknown>"
    parts = re.split(r"[/\\]+", stripped)
    base = parts[-1]
    if not base or (len(base) == 2 and base[1] == ":"):
        return "<unknown>"
    return sanitize_text(base)


def repo_relative_label(path: Path | None, repo_root: Path) -> str | None:
    """Return a repo-relative POSIX label or a sanitized basename, never a host path."""
    if path is None:
        return None
    try:
        rel = path.resolve().relative_to(repo_root.resolve())
        posix = rel.as_posix()
        return sanitize_text("." if not posix else posix)
    except (OSError, ValueError):
        return basename_label(path)


def sanitize_value(value: Any) -> Any:
    """Recursively sanitize strings/paths and replace raw bytes with size placeholders."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<bytes:{len(value)}>"
    if isinstance(value, str):
        return sanitize_text(value)
    if isinstance(value, Path):
        return basename_label(value)
    if isinstance(value, Mapping):
        return {sanitize_text(str(k)): sanitize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_value(v) for v in value]
    return value


def sanitize_cmd(cmd: Sequence[str], repo_root: Path) -> list[str]:
    """Sanitize a command argv list so host paths become repo-relative labels or basenames."""
    out: list[str] = []
    resolved_repo = repo_root.resolve()
    for idx, token in enumerate(cmd):
        text = str(token)
        if idx == 0 and (os.sep in text or "/" in text or "\\" in text):
            out.append(basename_label(text))
            continue
        if text.startswith("-"):
            if "=" in text:
                flag, val = text.split("=", 1)
                if _looks_like_host_path(val):
                    out.append(f"{flag}={repo_relative_label(Path(val), resolved_repo) or basename_label(val)}")
                else:
                    out.append(sanitize_text(text))
            else:
                out.append(sanitize_text(text))
            continue
        if _looks_like_host_path(text):
            out.append(repo_relative_label(Path(text), resolved_repo) or basename_label(text))
        else:
            out.append(sanitize_text(text))
    return out


def _looks_like_host_path(text: str) -> bool:
    if not text:
        return False
    if text.startswith(("http://", "https://", "ws://", "wss://")):
        return False
    if re.match(r"^[A-Za-z]:[\\/]", text) or text.startswith("\\\\"):
        return True
    if _POSIX_PATH_RE.match(text):
        return True
    return False


# ---------------------------------------------------------------------------
# Subprocess & filesystem helpers
# ---------------------------------------------------------------------------


def run_command(cmd: list[str], cwd: Path, log: Path | None = None, timeout: float | None = None) -> int:
    """Run `cmd`; with `log`, stdout and stderr go there, otherwise to this console."""
    try:
        if log is None:
            return subprocess.run(cmd, cwd=cwd, timeout=timeout).returncode
        with log.open("wb") as fh:
            return subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        return 124
    except OSError as exc:
        raise RunnerError(f"cannot run {cmd[0]}: {exc}") from exc


def load_dotenv_value(repo_root: Path, key: str) -> str | None:
    """Read one key from `<repo_root>/.env` if present."""
    env_file = repo_root / ".env"
    if not env_file.is_file():
        return None
    try:
        content = env_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for raw in content.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == key:
            val = v.strip().strip('"').strip("'")
            return val or None
    return None


def resolve_against_repo(raw_path: Path | str, repo_root: Path) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        return (repo_root / path).resolve()
    return path.resolve()


def newest_mtime(root: Path, files: Sequence[Path] = ()) -> float:
    """Newest mtime among build-relevant sources below `root` (and `files`); 0 if none."""
    newest = 0.0
    for path in files:
        if path.is_file():
            try:
                newest = max(newest, path.stat().st_mtime)
            except OSError:
                pass
    if root.is_dir():
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d for d in dirnames
                if not d.startswith(("build", "target", ".")) and d != "node_modules"
            ]
            for name in filenames:
                if Path(name).suffix in SOURCE_SUFFIXES:
                    try:
                        newest = max(newest, os.stat(os.path.join(dirpath, name)).st_mtime)
                    except OSError:
                        pass
    return newest


def mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def workspace_dirs(repo: Path) -> list[Path]:
    """Crate directories of the cargo workspace (root Cargo.toml `members`), else `recomp`."""
    manifest = repo / "Cargo.toml"
    members: list[str] = []
    if manifest.is_file():
        text = manifest.read_text(encoding="utf-8", errors="replace")
        block = re.search(r"members\s*=\s*\[(.*?)\]", text, re.S)
        if block:
            members = re.findall(r'"([^"]+)"', block.group(1))
    return [repo / m for m in members if "*" not in m] or [repo / "recomp"]


def atomic_copy_file(src: Path, dst: Path) -> None:
    """Atomically copy `src` to `dst` via a same-directory temp file and `os.replace`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_stat = src.stat()
    fd, tmp_str = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=dst.parent)
    tmp_path = Path(tmp_str)
    try:
        with os.fdopen(fd, "wb") as dst_fh, src.open("rb") as src_fh:
            while True:
                chunk = src_fh.read(COPY_CHUNK_BYTES)
                if not chunk:
                    break
                dst_fh.write(chunk)
            dst_fh.flush()
        try:
            os.utime(tmp_path, ns=(src_stat.st_atime_ns, src_stat.st_mtime_ns))
        except OSError:
            pass
        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def find_free_port(host: str = "127.0.0.1") -> int:
    """Allocate an ephemeral free TCP port on `host`."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def wait_for_port_released(host: str, port: int, timeout_s: float = 3.0) -> bool:
    """Wait briefly until TCP `host:port` can be bound again (avoids EADDRINUSE on warm reuse)."""
    if port <= 0:
        return True
    deadline = time.monotonic() + max(0.0, timeout_s)
    while True:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                if sys.platform != "win32" and hasattr(socket, "SO_REUSEADDR"):
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((host, port))
                return True
        except OSError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)


CHROME_PROFILE_LOCK_FILES: tuple[str, ...] = (
    "lockfile",
    "SingletonLock",
    "SingletonCookie",
    "SingletonSocket",
)


def wait_for_chrome_profile_unlocked(
    profile_dir: Path | None,
    *,
    timeout_s: float = 10.0,
    poll_interval_s: float = 0.1,
) -> bool:
    """Poll until Chrome's profile singleton lock files are removable/released (prevents Windows exit 21)."""
    if profile_dir is None:
        return True
    pdir = Path(profile_dir)
    if not pdir.is_dir():
        return True
    eff_timeout = max(0.0, float(timeout_s))
    deadline = time.monotonic() + eff_timeout
    interval = max(0.01, float(poll_interval_s))
    max_polls = max(2, int(math.ceil(eff_timeout / interval)) + 2)
    polls = 0
    while True:
        polls += 1
        locked = False
        for lock_name in CHROME_PROFILE_LOCK_FILES:
            lock_path = pdir / lock_name
            if not (lock_path.exists() or lock_path.is_symlink()):
                continue
            try:
                lock_path.unlink()
            except FileNotFoundError:
                continue
            except OSError:
                locked = True
        if not locked:
            return True
        if polls >= max_polls or time.monotonic() >= deadline:
            return False
        time.sleep(min(interval, max(0.0, deadline - time.monotonic())))


def _close_chrome_gracefully_and_reap(
    cdp: Any,
    chrome_proc: Any,
    chrome_guard: ProcessTreeGuard,
    *,
    grace_wait_s: float = 3.0,
) -> None:
    """Ask Chrome to exit cleanly via CDP `Browser.close`, then reap any remaining tree processes."""
    is_real_popen = isinstance(chrome_proc, subprocess.Popen)
    if cdp is not None and chrome_proc is not None:
        try:
            still_alive = chrome_proc.poll() is None
        except Exception:
            still_alive = False
        if still_alive:
            try:
                cdp.send("Browser.close", timeout=2.0)
            except Exception:
                pass
            if is_real_popen:
                try:
                    chrome_proc.wait(timeout=max(0.1, float(grace_wait_s)))
                except Exception:
                    pass
    if cdp is not None:
        try:
            cdp.close()
        except Exception:
            pass
    chrome_guard.close()
    terminate_process(chrome_proc)
    if sys.platform == "win32" and is_real_popen:
        pid = getattr(chrome_proc, "pid", None)
        if isinstance(pid, int) and pid > 0:
            try:
                still_alive = chrome_proc.poll() is None
            except Exception:
                still_alive = False
            if still_alive:
                try:
                    subprocess.run(
                        ["taskkill", "/PID", str(pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5.0,
                        check=False,
                    )
                except (OSError, subprocess.SubprocessError):
                    pass
                try:
                    chrome_proc.wait(timeout=2.0)
                except Exception:
                    pass


def terminate_process(proc: Any, wait_s: float = 5.0) -> int | None:
    """Gracefully terminate a subprocess, escalating to kill() if needed."""
    if proc is None:
        return None
    try:
        if proc.poll() is not None:
            return proc.returncode
        proc.terminate()
        try:
            return proc.wait(timeout=wait_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                return proc.wait(timeout=wait_s)
            except subprocess.TimeoutExpired:
                return proc.poll()
    except OSError:
        return None


class ProcessTreeGuard:
    """Owns the launched Chrome/server process trees so none outlives the runner.

    Windows: every adopted process joins one Job Object with KILL_ON_JOB_CLOSE, so Chrome's renderer/GPU/utility children die with the
    job even if this runner is hard-killed. Elsewhere: descendants are collected from `ps` and killed on `kill_all`.
    """

    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
    _live: "weakref.WeakSet[ProcessTreeGuard]" = weakref.WeakSet()

    def __init__(self) -> None:
        self._procs: list[Any] = []
        self._job: Any = None
        self._kernel32: Any = None
        if os.name == "nt":
            self._init_job()
        ProcessTreeGuard._live.add(self)

    @classmethod
    def kill_live(cls) -> None:
        """atexit hook: kill every guard that is still open."""
        for guard in list(cls._live):
            guard.close()

    def _init_job(self) -> None:
        try:
            import ctypes  # noqa: PLC0415
            from ctypes import wintypes  # noqa: PLC0415

            class _Basic(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD),
                ]

            class _IoCounters(ctypes.Structure):
                _fields_ = [(n, ctypes.c_uint64) for n in (
                    "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                    "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

            class _Extended(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _Basic), ("IoInfo", _IoCounters), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
            k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            job = k32.CreateJobObjectW(None, None)
            if not job:
                return
            info = _Extended()
            info.BasicLimitInformation.LimitFlags = self._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not k32.SetInformationJobObject(
                job, self._JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, ctypes.byref(info), ctypes.sizeof(info)
            ):
                k32.CloseHandle(job)
                return
            self._job, self._kernel32 = job, k32
        except (OSError, AttributeError, ImportError):
            self._job = None

    def adopt(self, proc: Any) -> None:
        """Track `proc`; on Windows also put it (and the children it spawns from now on) in the kill-on-close job."""
        if proc is None:
            return
        self._procs.append(proc)
        handle = getattr(proc, "_handle", None)
        if self._job is not None and handle is not None:
            try:
                self._kernel32.AssignProcessToJobObject(self._job, int(handle))
            except (OSError, ValueError, TypeError):
                pass

    def kill_all(self) -> None:
        """Kill every tracked process and all its descendants; safe to call repeatedly."""
        if self._job is not None:
            try:
                self._kernel32.TerminateJobObject(self._job, 1)
            except OSError:
                pass
        elif os.name != "nt":
            self_pid = os.getpid()
            for proc in self._procs:
                if not isinstance(proc, subprocess.Popen):
                    continue
                for pid in self._descendant_pids(getattr(proc, "pid", None)):
                    if pid <= 1 or pid == self_pid:
                        continue
                    try:
                        os.kill(pid, 9)
                    except OSError:
                        pass
        for proc in self._procs:
            terminate_process(proc, wait_s=2.0)

    @staticmethod
    def _descendant_pids(root: Any) -> list[int]:
        if isinstance(root, bool) or not isinstance(root, int) or root <= 0:
            return []
        try:
            out = subprocess.check_output(["ps", "-eo", "pid=,ppid="], text=True, timeout=5.0)
        except (OSError, subprocess.SubprocessError):
            return []
        self_pid = os.getpid()
        children: dict[int, list[int]] = {}
        for line in out.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                pid_val = int(parts[0])
                ppid_val = int(parts[1])
                if pid_val > 1 and pid_val != ppid_val:
                    children.setdefault(ppid_val, []).append(pid_val)
        found: list[int] = []
        visited: set[int] = {root}
        stack = [root]
        while stack:
            for child in children.get(stack.pop(), ()):
                if child in visited or child <= 1 or child == self_pid:
                    continue
                visited.add(child)
                found.append(child)
                stack.append(child)
        return found

    def close(self) -> None:
        """Kill everything and release the job handle."""
        self.kill_all()
        if self._job is not None:
            try:
                self._kernel32.CloseHandle(self._job)
            except OSError:
                pass
            self._job = None
        ProcessTreeGuard._live.discard(self)

atexit.register(ProcessTreeGuard.kill_live)


def install_termination_handlers() -> None:
    """Turn SIGTERM/SIGBREAK into KeyboardInterrupt so `finally` blocks (and the tree kill) run like on Ctrl-C."""
    def _raise(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    for name in ("SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, _raise)
        except (ValueError, OSError):  # not the main thread / unsupported
            pass


# ---------------------------------------------------------------------------
# 16 GB low-RAM browser mode helpers (#2393, Refs #1077)
# ---------------------------------------------------------------------------


_MEMINFO_TOTAL_RE = re.compile(
    r"^\s*MemTotal:\s*(\d+)\s*(kB|KB|KiB|MB|MiB|GB|GiB|B)?\b",
    re.MULTILINE | re.IGNORECASE,
)


class _WinMemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _parse_proc_meminfo_gb(text: str) -> float | None:
    """Parse `MemTotal` from Linux `/proc/meminfo` text into GiB."""
    match = _MEMINFO_TOTAL_RE.search(text)
    if not match:
        return None
    try:
        raw_val = int(match.group(1))
    except ValueError:
        return None
    if raw_val <= 0:
        return None
    unit = (match.group(2) or "kB").lower()
    if unit == "b":
        gb = raw_val / float(1024 ** 3)
    elif unit in ("kb", "kib"):
        gb = raw_val / float(1024 * 1024)
    elif unit in ("mb", "mib"):
        gb = raw_val / 1024.0
    elif unit in ("gb", "gib"):
        gb = float(raw_val)
    else:
        return None
    return round(gb, 2)


def detect_host_ram_gb(
    *,
    platform: str | None = None,
    meminfo_path: Path | str | None = None,
    sysctl_fn: Callable[[Sequence[str]], bytes | str | None] | None = None,
) -> float | None:
    """Detect total physical host RAM in GiB using stdlib only; return None if unavailable."""
    plat = (platform if platform is not None else sys.platform).lower()
    try:
        if plat == "win32":
            windll = getattr(ctypes, "windll", None)
            if windll is None:
                return None
            kernel32 = getattr(windll, "kernel32", None)
            if kernel32 is None:
                return None
            status = _WinMemoryStatusEx()
            status.dwLength = ctypes.sizeof(_WinMemoryStatusEx)
            if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            if status.ullTotalPhys <= 0:
                return None
            return round(status.ullTotalPhys / float(1024 ** 3), 2)
        if plat.startswith("linux"):
            path = Path(meminfo_path) if meminfo_path is not None else Path("/proc/meminfo")
            if not path.is_file():
                return None
            return _parse_proc_meminfo_gb(path.read_text(encoding="utf-8", errors="replace"))
        if plat == "darwin":
            if sysctl_fn is not None:
                raw = sysctl_fn(["sysctl", "-n", "hw.memsize"])
            else:
                raw = subprocess.check_output(["sysctl", "-n", "hw.memsize"], timeout=2.0)
            if raw is None:
                return None
            text = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
            total_bytes = int(text.strip())
            if total_bytes <= 0:
                return None
            return round(total_bytes / float(1024 ** 3), 2)
    except (OSError, ValueError, TypeError, AttributeError, subprocess.SubprocessError):
        return None
    return None


def resolve_low_ram_mode(
    explicit_low_ram: bool | None,
    *,
    smoke: bool = False,
    host_ram_gb: float | None = None,
    ram_detector: Callable[[], float | None] | None = None,
    threshold_gb: float = LOW_RAM_THRESHOLD_GB,
) -> tuple[bool, str, float | None]:
    """Resolve effective 16 GB low-RAM browser mode, reason, and detected host RAM (GiB)."""
    detected = host_ram_gb
    if detected is None and explicit_low_ram is None and not smoke:
        detector = ram_detector if ram_detector is not None else detect_host_ram_gb
        try:
            detected = detector()
        except Exception:
            detected = None
    if explicit_low_ram is True:
        return True, "explicit --low-ram", detected
    if explicit_low_ram is False:
        return False, "disabled via --no-low-ram", detected
    if smoke:
        return False, "smoke mode (auto low-RAM skipped)", detected
    if detected is not None and math.isfinite(detected) and detected > 0.0 and detected <= threshold_gb:
        return True, f"auto-detected {detected:.1f} GB host RAM <= {threshold_gb:.0f} GB", detected
    if detected is not None and math.isfinite(detected) and detected > 0.0:
        return False, f"host RAM {detected:.1f} GB > {threshold_gb:.0f} GB", detected
    return False, "host RAM unknown", None


def is_streamable_wgpk_v2_pack(pack: Path | None) -> bool:
    """Return True when `pack` is a valid WGPK v2 pack with a sibling `.reflect.json` sidecar."""
    if pack is None or not pack.is_file():
        return False
    try:
        with pack.open("rb") as fh:
            header = fh.read(16)
        if len(header) < 16:
            return False
        magic, version, _count, _flags = struct.unpack("<4sIII", header)
    except (OSError, struct.error):
        return False
    if magic != b"WGPK" or version != 2:
        return False
    sidecar_primary = Path(str(pack) + ".reflect.json")
    if sidecar_primary.is_file():
        return True
    sidecar_alt = pack.with_suffix(".reflect.json")
    return sidecar_alt != sidecar_primary and sidecar_alt.is_file()


def merge_chrome_js_flags(chrome_args: Sequence[str], extra_js_flags: Sequence[str]) -> list[str]:
    """Merge V8 `--js-flags=...` entries into `chrome_args` without duplicating flags.

    Preserves existing `--js-flags=...` (or two-token `--js-flags ...`) flags in order,
    consolidates multiple `--js-flags` flags into a single argument so Chrome honors all
    of them, and inserts before trailing positional URL arguments when adding anew.
    """
    extras: list[str] = []
    for raw in extra_js_flags:
        for tok in str(raw).split():
            if tok and tok not in extras:
                extras.append(tok)
    if not extras:
        return list(chrome_args)

    out: list[str] = []
    merged_tokens: list[str] = []
    first_js_flags_idx: int | None = None
    idx = 0
    args_list = [str(a) for a in chrome_args]
    while idx < len(args_list):
        arg = args_list[idx]
        if arg.startswith("--js-flags="):
            if first_js_flags_idx is None:
                first_js_flags_idx = len(out)
                out.append("")  # placeholder replaced after merging
            for tok in arg[len("--js-flags="):].split():
                if tok and tok not in merged_tokens:
                    merged_tokens.append(tok)
            idx += 1
            continue
        if arg == "--js-flags" and idx + 1 < len(args_list):
            if first_js_flags_idx is None:
                first_js_flags_idx = len(out)
                out.append("")  # placeholder replaced after merging
            for tok in args_list[idx + 1].split():
                if tok and tok not in merged_tokens:
                    merged_tokens.append(tok)
            idx += 2
            continue
        out.append(arg)
        idx += 1

    for tok in extras:
        if tok not in merged_tokens:
            merged_tokens.append(tok)
    combined = f"--js-flags={' '.join(merged_tokens)}"

    if first_js_flags_idx is not None:
        out[first_js_flags_idx] = combined
        return out

    # Insert before trailing positional URL argument(s) (e.g. "about:blank", "http://...")
    insert_at = len(out)
    while insert_at > 1 and not out[insert_at - 1].startswith("-"):
        insert_at -= 1
    out.insert(insert_at, combined)
    return out


def resolve_chrome_js_flags(
    *,
    wasm_memory_saver: bool = True,
    wasm_no_tier_up: bool = False,
    wasm_max_committed_code_mb: int | None = None,
    extra_js_flags: Sequence[str] = (),
) -> tuple[str, ...]:
    """Return the deduplicated V8 `--js-flags` tokens active for Chrome launch."""
    tokens: list[str] = []
    if wasm_memory_saver:
        tokens.extend(DEFAULT_V8_WASM_MEMORY_SAVER_JS_FLAGS)
    if wasm_no_tier_up and V8_WASM_NO_TIER_UP_JS_FLAG not in tokens:
        tokens.append(V8_WASM_NO_TIER_UP_JS_FLAG)
    if wasm_max_committed_code_mb is not None:
        if (
            isinstance(wasm_max_committed_code_mb, bool)
            or not isinstance(wasm_max_committed_code_mb, int)
            or wasm_max_committed_code_mb < 1
        ):
            raise RunnerError("--wasm-max-committed-code-mb must be a positive integer")
        cap_flag = f"{V8_WASM_MAX_COMMITTED_CODE_MB_FLAG_PREFIX}{wasm_max_committed_code_mb}"
        if cap_flag not in tokens:
            tokens.append(cap_flag)
    for raw in extra_js_flags:
        for tok in str(raw).split():
            if tok and tok not in tokens:
                tokens.append(tok)
    return tuple(tokens)


def extract_chrome_js_flags(chrome_args: Sequence[str]) -> list[str]:
    """Extract deduplicated V8 `--js-flags` tokens from a Chrome argv list."""
    tokens: list[str] = []
    args_list = [str(a) for a in chrome_args]
    idx = 0
    while idx < len(args_list):
        arg = args_list[idx]
        if arg.startswith("--js-flags="):
            for tok in arg[len("--js-flags="):].split():
                if tok and tok not in tokens:
                    tokens.append(tok)
            idx += 1
            continue
        if arg == "--js-flags" and idx + 1 < len(args_list):
            for tok in args_list[idx + 1].split():
                if tok and tok not in tokens:
                    tokens.append(tok)
            idx += 2
            continue
        idx += 1
    return tokens


def format_low_ram_banner(
    *,
    reason: str,
    js_flags: Sequence[str],
    pthread_pool_size: int | None,
    jobs: int,
    link_jobs: int | None,
) -> str:
    """Format a sanitized one-line `[low-ram]` summary banner."""
    v8_label = " ".join(js_flags) if js_flags else "default"
    parts = [
        f"v8={v8_label}",
        f"pthread_pool={pthread_pool_size}" if pthread_pool_size is not None else "pthread_pool=default",
        f"jobs={jobs}" + (f"/link={link_jobs}" if link_jobs is not None else ""),
        "ramProfile=low",
    ]
    return sanitize_text(
        f"[low-ram] enabled ({reason}): {', '.join(parts)} "
        "(100% lossless; opt out with --no-low-ram / -NoLowRam)"
    )


# ---------------------------------------------------------------------------
# Staleness & build planning
# ---------------------------------------------------------------------------


class Plan:
    def __init__(self) -> None:
        self.steps: list[dict[str, Any]] = []
        # stage -> {"run": fn() (instead of the command), "before": fn(), "after": fn()}; not in the JSON.
        self.hooks: dict[str, dict[str, Callable[[], None]]] = {}

    def add(self, stage: str, reason: str, cmd: list[str], **hooks: Callable[[], None]) -> None:
        self.steps.append({"stage": stage, "reason": reason, "cmd": cmd})
        if hooks:
            self.hooks[stage] = hooks

    def drop(self, stage: str) -> None:
        self.steps = [s for s in self.steps if s["stage"] != stage]
        self.hooks.pop(stage, None)

    def has(self, stage: str) -> bool:
        return any(s["stage"] == stage for s in self.steps)

    def sanitized(self, repo_root: Path) -> list[dict[str, Any]]:
        return [
            {
                "stage": s["stage"],
                "reason": sanitize_text(s["reason"]),
                "cmd": sanitize_cmd(s["cmd"], repo_root),
            }
            for s in self.steps
        ]


# The browser lift: the key includes these, so it never collides with the native lift's entries.
DEV_GUEST_WASM_OPT = "O1"
# B4: the lifted Bink2 decoder is one small module whose hot loops run every video frame; -O3 costs a few
# seconds of compile and is what makes browser video playable (#3417). The rest stays at the dev level.
DEV_GUEST_WASM_OPT_MODULES: tuple[str, ...] = ("bink2scarlett=O3",)


def _guest_wasm_opt() -> str:
    """Guest shard optimization level of the local dev pipeline: -O1 compiles a changed shard ~35%
    faster than -O2 for ~9% more wasm (still under the 1000 MiB part cap). PLAYGTA6_WASM_OPT
    (O0/O1/O2/O3/Os/Oz) overrides; release builds call tools/build_guest_wasm.py directly (default O2)."""
    value = os.environ.get("PLAYGTA6_WASM_OPT", "").strip().lstrip("-")
    return value if value in {"O0", "O1", "O2", "O3", "Os", "Oz"} else DEV_GUEST_WASM_OPT


def _wasm_obj_cache(build_dir: Path) -> Path:
    """The shared guest-object cache (<cache root>/wasm_obj_cache, PLAYGTA6_WASM_CACHE); `off` keeps
    it per build dir. Entries are keyed by content, so sharing across builds is safe."""
    import cache_root  # noqa: PLC0415
    if os.environ.get(cache_root.WASM_ENV, "").lower() in ("0", "off", "no"):
        return build_dir / "wasm_obj_cache"
    return cache_root.wasm_cache()


BROWSER_LIFT_OPTIONS = ("--target", "wasm64", "--memory-model", "window-runs", "--indirect-dispatch", "shard")
# Files in the boot dir that are not lift output (kept across a cache restore, never stored).
BOOT_DIR_KEEP = frozenset({lift_cache.LIFT_STAMP, BOOT_OPTIONS_NAME})


def looks_like_program_dir(boot_dir: Path) -> bool:
    """The lift cache clears the boot dir before a lift or a restore: only do that to a directory
    that is missing, empty or already holds a lifted program (never an arbitrary --boot-dir)."""
    if not boot_dir.exists():
        return True
    if not boot_dir.is_dir():
        return False
    return (boot_dir / "program-manifest.json").is_file() or not any(
        e.name not in BOOT_DIR_KEEP for e in boot_dir.iterdir()
    )


def make_build_plan(
    *,
    repo: Path,
    build_dir: Path,
    boot_dir: Path,
    out_dir: Path,
    exe: Path | None,
    game_dir: Path | None,
    runtime_lib_override: Path | None,
    jobs: int,
    force: bool,
    smoke: bool,
    lift_cache_dir: Path | None = None,
    lift_cache_keep: int = lift_cache.LIFT_CACHE_KEEP,
    shard_cache: Path | None = None,
    shard_cache_bytes: int = 0,
    low_ram: bool = False,
    pthread_pool_size: int | None = None,
    link_jobs: int | None = None,
    probe_functions: Path | None = None,
    wasm_symbols: bool = False,
) -> tuple[Plan, Path]:
    """Compute the staleness build plan for browser Wasm64 artifacts.

    With `lift_cache_dir`, a stale program is first looked up there by the content hash of its
    inputs (tools/lift_cache.py; the wasm64 lift options are part of the key, so native entries
    never match): a hit hard-links the cached lift in instead of building the recompiler and
    running the lift; a miss lifts and stores the result. With `shard_cache`, a lift reuses every
    unchanged shard from it (`build-program --lift-cache`) and trims it to `shard_cache_bytes`.
    With `probe_functions`, every listed function gets the lifter's entry / exit hook
    (`build-program --probe-functions`; the list's content is part of the lift cache key).
    With `wasm_symbols`, runtime.wasm keeps its function names and gets a symbol map
    (`runtime.js.symbols`) instead of being stripped, so a trap's `wasm-function[N]` frames are
    named; optimization is unchanged. It relinks an up-to-date stripped build (no symbol map yet); a
    named build stays in use until the next relink.

    Returns `(plan, runtime_lib_path)`.
    """
    runtime_pic_dir = build_dir / "runtime-pic"
    runtime_lib = runtime_lib_override if runtime_lib_override is not None else (runtime_pic_dir / "libplaygta6_core.a")
    plan = Plan()
    if smoke:
        return plan, runtime_lib

    def stale(target: Path, reasons: list[tuple[str, float]]) -> str | None:
        if force:
            return "forced (--rebuild)"
        t = mtime(target)
        if t is None:
            return f"{target.name} is missing"
        for what, newest in reasons:
            if newest > t:
                return f"{what} is newer than {target.name}"
        return None

    recomp = repo / "target" / "release" / ("playgta6-recomp" + EXE_SUFFIX)
    manifest = boot_dir / "program-manifest.json"
    manifest_time = mtime(manifest)

    # Check recomp + program only when exe is given, manifest is missing, or --rebuild is forced.
    check_program = force or manifest_time is None or exe is not None
    if check_program:
        sources = [(d / "Cargo.toml") for d in workspace_dirs(repo)] + [repo / "Cargo.toml", repo / "Cargo.lock"]
        newest_rs = max(
            [newest_mtime(d / "src") for d in workspace_dirs(repo)]
            + [0.0]
            + [mtime(p) or 0.0 for p in sources]
        )
        recomp_reason = stale(recomp, [("the recompiler sources", newest_rs)])
        if recomp_reason:
            plan.add("recomp", recomp_reason, ["cargo", "build", "--release", "-p", "playgta6-recomp"])

        exe_time = mtime(exe) if exe else 0.0
        shim_time = max([mtime(p) or 0.0 for p in lift_cache.shim_inputs(repo)] + [0.0])
        probe_time = (mtime(probe_functions) or 0.0) if probe_functions is not None else 0.0
        prog_reason = stale(
            manifest,
            [("the recompiler", mtime(recomp) or 0.0), ("the exe", exe_time or 0.0),
             ("the runtime shim headers or export tables", shim_time),
             ("the probe function list", probe_time)],
        )
        lift_options = list(BROWSER_LIFT_OPTIONS)
        key_options = list(lift_options)
        if probe_functions is not None:
            key_options += ["probe-functions", lift_cache.file_digest(probe_functions)]
            lift_options += ["--probe-functions", str(probe_functions)]
        if prog_reason is None and plan.has("recomp"):
            prog_reason = "the recompiler is rebuilt"
        if prog_reason and exe is None:
            raise RunnerError(
                "program-manifest.json is missing or forced to rebuild, so --exe or PLAYGTA6_EXE "
                "is required (or pass --smoke / --trust-build)"
            )
        key = None
        if (prog_reason and lift_cache_dir is not None and exe is not None and exe.is_file()
                and looks_like_program_dir(boot_dir)):
            key = lift_cache.lift_inputs_key(repo, exe, game_dir, key_options)
            if not force:
                if lift_cache.read_stamp(boot_dir) == key and manifest.is_file():
                    prog_reason = None  # the program there is this exact lift (only mtimes moved)
                    plan.drop("recomp")
                elif (lift_cache_dir / key / "program-manifest.json").is_file():
                    prog_reason = None
                    plan.drop("recomp")
                    plan.add(
                        "program",
                        f"lift cache hit {key[:12]} (no recomp build or lift)",
                        ["lift-cache", "restore", str(lift_cache_dir / key), str(boot_dir)],
                        run=lambda: lift_cache.lift_cache_restore(lift_cache_dir, key, boot_dir, BOOT_DIR_KEEP),
                    )
        if prog_reason:
            prog_cmd = [
                str(recomp),
                "build-program",
                str(exe),
                "--out",
                str(boot_dir),
                *lift_options,
                *lift_cache.shard_cache_args(shard_cache),
                "--jobs",
                str(jobs),
            ]
            if game_dir is not None:
                prog_cmd += ["--dll-dir", str(game_dir)]
            hooks: dict[str, Callable[[], None]] = {}
            if key is not None:
                hooks["before"] = lambda: lift_cache.clear_program(boot_dir, BOOT_DIR_KEEP)

            def after() -> None:
                if key is not None:
                    lift_cache.lift_cache_store(lift_cache_dir, key, boot_dir, lift_cache_keep, BOOT_DIR_KEEP)
                if shard_cache is not None and shard_cache_bytes > 0:
                    lift_cache.trim_shard_cache(shard_cache, shard_cache_bytes)

            if key is not None or shard_cache is not None:
                hooks["after"] = after
            plan.add("program", prog_reason, prog_cmd, **hooks)

    # Stage 2: Release PIC libplaygta6_core.a
    runtime_newest = newest_mtime(repo / "runtime")
    if runtime_lib_override is None:
        cmake_cache = runtime_pic_dir / "CMakeCache.txt"
        cfg_reason = "forced (--rebuild)" if force else (
            "CMakeCache.txt is missing" if mtime(cmake_cache) is None else None
        )
        if cfg_reason:
            plan.add(
                "runtime_configure",
                cfg_reason,
                [
                    "emcmake",
                    "cmake",
                    "-S",
                    str(repo / "runtime"),
                    "-B",
                    str(runtime_pic_dir),
                    "-DCMAKE_BUILD_TYPE=Release",
                    "-DCMAKE_CXX_FLAGS=-sMEMORY64=1 -pthread -fPIC",
                    "-DCMAKE_C_FLAGS=-sMEMORY64=1 -pthread -fPIC",
                ],
            )
        lib_reason = stale(runtime_lib, [("the runtime sources", runtime_newest)])
        if lib_reason is None and plan.has("runtime_configure"):
            lib_reason = "CMake was reconfigured"
        if lib_reason:
            plan.add(
                "runtime_lib",
                lib_reason,
                [
                    "cmake",
                    "--build",
                    str(runtime_pic_dir),
                    "--target",
                    "playgta6_core",
                    "--parallel",
                    str(jobs),
                ],
            )

    # Stage 3: Guest Wasm64 + capped split side modules via build_guest_wasm.py
    runtime_wasm = out_dir / "runtime.wasm"
    runtime_js = out_dir / "runtime.js"
    build_guest_script = repo / "tools" / "build_guest_wasm.py"
    wasm_inputs = [
        ("program-manifest.json", mtime(manifest) or 0.0),
        ("libplaygta6_core.a", mtime(runtime_lib) or 0.0),
        ("runtime sources or build_guest_wasm.py", newest_mtime(repo / "runtime", [build_guest_script])),
    ]
    wasm_reason = stale(runtime_wasm, wasm_inputs) or stale(runtime_js, wasm_inputs)
    if wasm_reason is None and (plan.has("program") or plan.has("runtime_lib")):
        wasm_reason = "an upstream stage is rebuilt"
    symbol_map = out_dir / "runtime.js.symbols"
    if wasm_reason is None and wasm_symbols and not symbol_map.is_file():
        wasm_reason = "function names requested (no runtime.js.symbols)"
    if wasm_reason:
        wasm_cmd = [
            sys.executable,
            str(build_guest_script),
            str(boot_dir),
            "--out-dir",
            str(out_dir),
            "--cache-dir",
            str(_wasm_obj_cache(build_dir)),
            "--runtime-lib",
            str(runtime_lib),
            "--jobs",
            str(jobs),
            "--opt",
            _guest_wasm_opt(),
            *(arg for m in DEV_GUEST_WASM_OPT_MODULES for arg in ("--opt-module", m)),
            "--link-guest-boot",
            "--browser-boot-exports",
            "--split-modules",
            "2",
            "--split-strategy",
            "capped",
            "--proxy-to-pthread",
            "--no-link-opt",
        ]
        if wasm_symbols:
            wasm_cmd += ["--extra-link-flag=--profiling-funcs", "--extra-link-flag=--emit-symbol-map"]
        else:
            wasm_cmd.append("--strip")
        effective_link_jobs = (
            link_jobs if link_jobs is not None else (LOW_RAM_MAX_LINK_JOBS if low_ram else None)
        )
        if effective_link_jobs is not None:
            if isinstance(effective_link_jobs, bool) or effective_link_jobs < 1:
                raise RunnerError("--link-jobs must be >= 1")
            wasm_cmd += ["--link-jobs", str(effective_link_jobs)]
        effective_pthread_pool = (
            pthread_pool_size if pthread_pool_size is not None else (LOW_RAM_PTHREAD_POOL_SIZE if low_ram else None)
        )
        if effective_pthread_pool is not None:
            if isinstance(effective_pthread_pool, bool) or effective_pthread_pool < 1:
                raise RunnerError("--pthread-pool-size must be >= 1")
            wasm_cmd += ["--pthread-pool-size", str(effective_pthread_pool)]
        plan.add("guest_wasm", wasm_reason, wasm_cmd)

    return plan, runtime_lib


# ---------------------------------------------------------------------------
# Shader pack + reflection sidecar staging
# ---------------------------------------------------------------------------


def _discover_shader_pack_name_in_dir(shaders_dir: Path) -> str | None:
    """Return the `.wgsl.pack` filename `serve_local.py` prefers in `shaders_dir`."""
    if not shaders_dir.is_dir():
        return None
    try:
        root_resolved = shaders_dir.resolve()
    except OSError:
        return None
    names: list[str] = []
    try:
        for entry in shaders_dir.iterdir():
            try:
                if not entry.name.lower().endswith(".wgsl.pack") or not entry.is_file():
                    continue
                resolved = entry.resolve(strict=True)
                if not resolved.is_relative_to(root_resolved) or not resolved.is_file():
                    continue
                names.append(entry.name)
            except OSError:
                continue
    except OSError:
        return None
    if not names:
        return None
    names.sort(key=lambda name: (name.lower(), name))
    for preferred in PREFERRED_SHADER_PACK_NAMES:
        match = next((name for name in names if name.lower() == preferred), None)
        if match is not None:
            return match
    return names[0]


def shader_pack_served_name(shader_pack: Path) -> str:
    """File name the loader fetches the pack under: its own for a streamed WGPK v2 pack, else `splash.wgsl.pack`.

    In v2 streaming mode the loader streams (HTTP Range) from the server's `/shaders/<name>`, so the pack
    keeps its name; otherwise it only asks for `splash.wgsl.pack` (then the bundled fallback).
    """
    return shader_pack.name if is_streamable_wgpk_v2_pack(shader_pack) else shader_pack_guard.CANONICAL_PACK_NAME


def can_serve_shader_pack_in_place(shader_pack: Path) -> bool:
    """True when `shader_pack` already has its served name and `serve_local.py --shaders <parent>` selects it.

    A pack under any other name must be staged under the served name, however large it is.
    """
    if shader_pack.name != shader_pack_served_name(shader_pack) or not shader_pack.is_file():
        return False
    discovered = _discover_shader_pack_name_in_dir(shader_pack.parent)
    return discovered == shader_pack.name


def _atomic_hardlink_file(
    src: Path,
    dst: Path,
    *,
    link_fn: Callable[[Path, Path], Any] = os.link,
) -> None:
    """Atomically hardlink `src` to `dst` via a same-directory temp name and `os.replace`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.parent / f".{dst.name}.{os.getpid()}.{time.monotonic_ns()}.link.tmp"
    tmp_path.unlink(missing_ok=True)
    try:
        link_fn(src, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES = 64 * 1024 * 1024


def _should_prefer_in_place_shader_serving(
    shader_pack: Path | None,
    stream_threshold_mb: float | None = None,
) -> bool:
    """Return True when serving `shader_pack.parent` directly in place should be preferred (zero copy)."""
    if shader_pack is None:
        return False
    if stream_threshold_mb is not None or is_streamable_wgpk_v2_pack(shader_pack):
        return True
    try:
        return shader_pack.is_file() and shader_pack.stat().st_size > DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES
    except OSError:
        return False


def plan_shader_staging(
    shader_pack: Path | None,
    stage_dir: Path,
    *,
    prefer_in_place: bool = False,
) -> list[dict[str, str]]:
    """Plan serving `--shader-pack`: staged under its served name (+ renamed sidecars), or in place when unambiguous."""
    if shader_pack is None:
        return []
    in_place = bool(prefer_in_place and can_serve_shader_pack_in_place(shader_pack))
    return shader_pack_guard.plan_staging(
        shader_pack, stage_dir, in_place=in_place, served_name=shader_pack_served_name(shader_pack)
    )


def _prune_stale_staged_shader_packs(stage_dir: Path, keep_names: set[str]) -> None:
    """Remove leftover shader packs in `stage_dir` so they cannot shadow the requested pack."""
    if not stage_dir.is_dir():
        return
    try:
        for entry in stage_dir.iterdir():
            if entry.name in keep_names:
                continue
            lower = entry.name.lower()
            if (
                lower.endswith(
                    (".wgsl.pack", ".wgpk", ".reflect.json", ".interstage.json", ".stamp.json", ".prewarm.pg6w", ".wgslmeta.json")
                )
                and entry.is_file()
            ):
                try:
                    entry.unlink()
                except OSError:
                    pass
    except OSError:
        pass


def stage_shader_pack(
    shader_pack: Path,
    stage_dir: Path,
    *,
    link_fn: Callable[[Path, Path], Any] = os.link,
    copy_fn: Callable[[Path, Path], None] = atomic_copy_file,
) -> list[dict[str, Any]]:
    """Stage shader pack and sibling reflection sidecars into `stage_dir` (hardlink first, copy fallback)."""
    if not shader_pack.is_file():
        raise RunnerError(f"shader pack not found: {basename_label(shader_pack)}")
    stage_dir.mkdir(parents=True, exist_ok=True)
    planned = plan_shader_staging(shader_pack, stage_dir, prefer_in_place=False)
    _prune_stale_staged_shader_packs(stage_dir, {item["name"] for item in planned})
    staged: list[dict[str, Any]] = []
    for item in planned:
        src = Path(item["src"])
        dst = Path(item["dst"])
        needs_stage = True
        method = "unchanged"
        copied = False
        linked = False
        if dst.is_file():
            try:
                if os.path.samefile(src, dst):
                    needs_stage = False
                    method = "samefile"
                else:
                    s_st, d_st = src.stat(), dst.stat()
                    if s_st.st_size == d_st.st_size and int(s_st.st_mtime) == int(d_st.st_mtime):
                        needs_stage = False
                        method = "unchanged"
            except OSError:
                needs_stage = True
        if needs_stage:
            try:
                _atomic_hardlink_file(src, dst, link_fn=link_fn)
                linked = True
                method = "hardlink"
            except OSError:
                copy_fn(src, dst)
                copied = True
                method = "copy"
        staged.append(
            {
                "kind": item["kind"],
                "name": item["name"],
                "copied": copied,
                "linked": linked,
                "method": method,
            }
        )
    return staged


def prepare_shader_serving_dir(
    shader_pack: Path,
    stage_dir: Path,
    *,
    prefer_in_place: bool = False,
    link_fn: Callable[[Path, Path], Any] = os.link,
    copy_fn: Callable[[Path, Path], None] = atomic_copy_file,
) -> tuple[Path, list[dict[str, Any]]]:
    """Resolve the `/shaders/` serving directory without copying multi-GB packs unnecessarily.

    - When `prefer_in_place=True` (e.g. WGPK v2 / large packs > 64 MiB), serves `shader_pack.parent`
      directly in place when the pack already has its served name (`shader_pack_served_name`:
      `splash.wgsl.pack`, or its own name for a streamed v2 pack) and `serve_local.py` selects it
      (zero copy, works across drives).
    - Otherwise stages it under the served name into `stage_dir` using zero-copy hardlinks first
      (`os.link`); a failed cross-volume hardlink serves in place when that is allowed (above), else
      copies. A pack under another name is never served in place: the loader would not ask for it.
    - Either way, verifies by file size that the served pack is the given pack.
    """
    if not shader_pack.is_file():
        raise RunnerError(f"shader pack not found: {basename_label(shader_pack)}")

    def verified(served_dir: Path, staged: list[dict[str, Any]]) -> tuple[Path, list[dict[str, Any]]]:
        try:
            shader_pack_guard.verify_staged(served_dir, shader_pack, staged[0]["name"])
        except shader_pack_guard.PackGuardError as exc:
            raise RunnerError(str(exc)) from exc
        return served_dir, staged

    in_place_ok = can_serve_shader_pack_in_place(shader_pack)
    if prefer_in_place and in_place_ok:
        planned = plan_shader_staging(shader_pack, stage_dir, prefer_in_place=True)
        return verified(
            shader_pack.parent,
            [
                {
                    "kind": item["kind"],
                    "name": item["name"],
                    "copied": False,
                    "linked": False,
                    "method": "in_place",
                }
                for item in planned
            ],
        )

    stage_dir.mkdir(parents=True, exist_ok=True)
    planned = plan_shader_staging(shader_pack, stage_dir, prefer_in_place=False)
    _prune_stale_staged_shader_packs(stage_dir, {item["name"] for item in planned})
    staged: list[dict[str, Any]] = []
    for idx, item in enumerate(planned):
        src = Path(item["src"])
        dst = Path(item["dst"])
        needs_stage = True
        method = "unchanged"
        copied = False
        linked = False
        if dst.is_file():
            try:
                if os.path.samefile(src, dst):
                    needs_stage = False
                    method = "samefile"
                else:
                    s_st, d_st = src.stat(), dst.stat()
                    if s_st.st_size == d_st.st_size and int(s_st.st_mtime) == int(d_st.st_mtime):
                        needs_stage = False
                        method = "unchanged"
            except OSError:
                needs_stage = True
        if needs_stage:
            try:
                _atomic_hardlink_file(src, dst, link_fn=link_fn)
                linked = True
                method = "hardlink"
            except OSError:
                # Avoid copying a multi-GB pack across drives when in-place serving is unambiguous.
                if idx == 0 and in_place_ok:
                    return verified(
                        shader_pack.parent,
                        [
                            {
                                "kind": p["kind"],
                                "name": p["name"],
                                "copied": False,
                                "linked": False,
                                "method": "in_place",
                            }
                            for p in plan_shader_staging(shader_pack, stage_dir, prefer_in_place=True)
                        ],
                    )
                copy_fn(src, dst)
                copied = True
                method = "copy"
        staged.append(
            {
                "kind": item["kind"],
                "name": item["name"],
                "copied": copied,
                "linked": linked,
                "method": method,
            }
        )
    return verified(stage_dir, staged)


def atomic_write_bytes(payload: bytes, dst: Path) -> None:
    """Atomically write `payload` to `dst` via a same-directory temp file and `os.replace`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=dst.parent)
    tmp_path = Path(tmp_str)
    try:
        with os.fdopen(fd, "wb") as dst_fh:
            dst_fh.write(payload)
            dst_fh.flush()
        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# URL query options (--input-script, --stream-threshold-mb)
# & validated boot-options.json staging
# ---------------------------------------------------------------------------


def sanitize_input_script_preset(raw: Any) -> str | None:
    """Sanitize and canonicalize an input-script preset against the allowlist.

    Matches `sanitizeInputScriptPreset` in `web/app_bootstrap.js`.
    """
    if not isinstance(raw, str):
        return None
    trimmed = raw.strip()
    if not trimmed or len(trimmed) > 64 or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in trimmed):
        return None
    lower = trimmed.lower()
    if not _SAFE_INPUT_SCRIPT_RE.match(lower):
        return None
    return ALLOWED_INPUT_SCRIPT_PRESETS.get(lower)


def validate_input_script_preset(raw: str | None) -> str | None:
    """Validate `--input-script`; returns None if unset or raises RunnerError if disallowed."""
    if raw is None:
        return None
    cleaned = sanitize_input_script_preset(raw)
    if cleaned is None:
        allowed = ", ".join(sorted(ALLOWED_INPUT_SCRIPT_PRESETS.values()))
        raise RunnerError(f"invalid --input-script {sanitize_text(str(raw))!r} (allowed: {allowed})")
    return cleaned


def validate_stream_threshold_mb(raw: float | int | None) -> float | None:
    """Validate `--stream-threshold-mb` as a positive finite number."""
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise RunnerError("--stream-threshold-mb must be a positive finite number")
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0:
        raise RunnerError("--stream-threshold-mb must be a positive finite number")
    return value


def format_stream_threshold_mb(value: float) -> str:
    """Format a positive finite MiB threshold as a plain decimal string (no exponent)."""
    if value == int(value):
        return str(int(value))
    text = f"{value:.10f}".rstrip("0").rstrip(".")
    if not text or text == "0":
        text = f"{value:.16f}".rstrip("0").rstrip(".")
    return text


def validate_hold_until_visible(raw: str | None) -> str | None:
    """Validate `--hold-until-visible` (`auto`, `on`, `off`, or `None`)."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise RunnerError("--hold-until-visible must be one of: auto, on, off")
    cleaned = raw.strip().lower()
    if cleaned not in HOLD_UNTIL_VISIBLE_CHOICES:
        raise RunnerError(f"invalid --hold-until-visible {sanitize_text(raw)!r} (allowed: auto, on, off)")
    return cleaned


def normalize_shader_hash(raw: str) -> str:
    """Validate and normalize a 64-bit hex shader hash to canonical `0x` + 16 lower-hex digits."""
    if not isinstance(raw, str):
        raise RunnerError(
            f"invalid --skip-shader {sanitize_text(str(raw))!r} (expected 0x plus 1..16 hex digits)"
        )
    cleaned = raw.strip()
    match = _SHADER_HASH_HEX_RE.fullmatch(cleaned)
    if not match:
        raise RunnerError(f"invalid --skip-shader {sanitize_text(raw)!r} (expected 0x plus 1..16 hex digits)")
    val = int(match.group(1), 16)
    return f"0x{val:016x}"


def validate_skip_shaders(raw_values: Sequence[str] | str | None) -> list[str]:
    """Validate repeatable / comma-separated `--skip-shader` values into deduplicated 64-bit hex hashes."""
    if raw_values is None:
        return []
    items: Sequence[str] = [raw_values] if isinstance(raw_values, str) else raw_values
    out: list[str] = []
    seen: set[str] = set()
    for entry in items:
        if not isinstance(entry, str):
            raise RunnerError(
                f"invalid --skip-shader {sanitize_text(str(entry))!r} (expected 0x plus 1..16 hex digits)"
            )
        for token in entry.split(","):
            tok = token.strip()
            if not tok:
                continue
            norm = normalize_shader_hash(tok)
            if norm == "0x0000000000000000":
                continue
            if norm not in seen:
                seen.add(norm)
                out.append(norm)
    return out


def resolve_console_wasm_log(explicit: bool | None, *, smoke: bool) -> bool:
    """Resolve `?consoleWasmLog=1`: enabled by default for real-game boots, off for `--smoke`."""
    if explicit is not None:
        return bool(explicit)
    return not bool(smoke)


def validate_screenshot_at_specs(
    raw_specs: Sequence[str] | str | None,
) -> list[browser_screenshots.ScreenshotTrigger]:
    """Normalize aliases (e.g. `first_visible`, `default`/`auto`) and validate `--screenshot-at` specs."""
    if raw_specs is None:
        return []
    raw_items: Sequence[str] = [raw_specs] if isinstance(raw_specs, str) else raw_specs
    expanded: list[str] = []
    for entry in raw_items:
        if not isinstance(entry, str):
            raise RunnerError(f"invalid --screenshot-at spec {sanitize_text(str(entry))!r}")
        for piece in re.split(r"[,;\s]+", entry.strip()):
            if not piece:
                continue
            low = piece.lower()
            if low in ("default", "auto"):
                expanded.extend(DEFAULT_SCREENSHOT_AT_SPECS)
            else:
                expanded.append(_SCREENSHOT_AT_ALIASES.get(low, piece))
    if not expanded:
        return []
    try:
        return browser_screenshots.parse_screenshot_specs(expanded)
    except ValueError as exc:
        raise RunnerError(sanitize_text(str(exc))) from exc


def validate_user_data_dir_arg(
    raw: Path | str | None,
    *,
    persist_profile: bool,
    build_dir: Path,
    repo_root: Path,
) -> Path | None:
    """Validate `--user-data-dir` / `--persist-profile` and refuse tracked repo directories."""
    target: Path | None = None
    if raw is not None:
        text = str(raw).strip()
        if not text:
            raise RunnerError("--user-data-dir path must not be empty")
        target = resolve_against_repo(text, repo_root)
    elif persist_profile:
        target = (build_dir / _DEFAULT_PERSIST_PROFILE_NAME).resolve()
    if target is None:
        return None
    _validate_untracked_output_dir(target, repo_root, "Chrome user-data-dir")
    if target.exists() and not target.is_dir():
        raise RunnerError(f"--user-data-dir path is not a directory: {basename_label(target)}")
    return target


_PIPELINE_WARM_URL_RE = re.compile(r"^/[A-Za-z0-9._/-]{1,200}$")


def build_pipeline_warm_query(
    *, url: str | None = None, export: bool = False, disabled: bool = False, dump_pipelines: bool = False
) -> list[tuple[str, str]]:
    """Query parameters for the browser pipeline warm list (web/workers/pipeline_warm_list.js, #2419)."""
    if disabled:
        if url or export:
            raise RunnerError("--no-pipeline-warm cannot be combined with --pipeline-warm-url / --pipeline-warm-export")
        return [("pipelineWarm", "0")]
    params: list[tuple[str, str]] = []
    if url:
        if not _PIPELINE_WARM_URL_RE.match(url) or url.startswith("//") or "/../" in url:
            raise RunnerError("--pipeline-warm-url must be a same-origin path such as /shaders/pipeline-warm.pg6w")
        params.append(("pipelineWarmUrl", url))
    if export:
        if not dump_pipelines:
            raise RunnerError("--pipeline-warm-export needs --dump-pipelines (the list is POSTed to the dump endpoint)")
        params.append(("pipelineWarmExport", "1"))
    return params


def build_target_url(
    host: str,
    port: int | str,
    *,
    smoke: bool = False,
    input_script: str | None = None,
    stream_threshold_mb: float | None = None,
    hide_hud: bool = False,
    hold_until_visible: str | None = None,
    dump_pipelines: bool = False,
    allow_dump_writes: bool = False,
    low_ram: bool = False,
    safe_skips: bool = False,
    skip_shaders: Sequence[str] | None = None,
    console_wasm_log: bool = False,
    visual_probe: bool = False,
    compute_no_skip: bool = False,
    pipeline_warm_query: Sequence[tuple[str, str]] = (),
) -> str:
    """Construct the local browser boot URL with sanitized query parameters."""
    params: list[tuple[str, str]] = []
    if smoke:
        params.append(("smoke", "1"))
    clean_script = validate_input_script_preset(input_script)
    if clean_script is not None:
        params.append(("inputScript", clean_script))
    clean_threshold = validate_stream_threshold_mb(stream_threshold_mb)
    if clean_threshold is not None:
        params.append(("streamThresholdMb", format_stream_threshold_mb(clean_threshold)))
    if hide_hud:
        params.append(("hud", "0"))
    clean_hold = validate_hold_until_visible(hold_until_visible)
    if clean_hold == "on":
        params.append(("holdUntilVisible", "1"))
    elif clean_hold == "off":
        params.append(("holdUntilVisible", "0"))
    if dump_pipelines:
        params.append(("dumpPipelines", "1"))
        params.append(("allowDumpWrites", "1"))
    elif allow_dump_writes:
        params.append(("allowDumpWrites", "1"))
    if low_ram:
        params.append(("ramProfile", "low"))
    if safe_skips:
        params.append(("safeSkips", "1"))
    clean_skip_shaders = validate_skip_shaders(skip_shaders)
    if clean_skip_shaders:
        params.append(("skipShaders", ",".join(clean_skip_shaders)))
    if console_wasm_log:
        params.append(("consoleWasmLog", "1"))
    if visual_probe:
        params.append(("visualProbe", "1"))
    if compute_no_skip:
        params.append(("computeNoSkip", "1"))
    params.extend(pipeline_warm_query)
    base = f"http://{host}:{port}/"
    if not params:
        return base
    return f"{base}?{urlencode(params)}"


def validate_mp4_fps(raw: float | int | None) -> float | None:
    """Validate `--mp4-fps` as an optional positive finite number."""
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise RunnerError("--mp4-fps must be a positive finite number")
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0:
        raise RunnerError("--mp4-fps must be a positive finite number")
    return value


def validate_capture_interval_sec(raw: float | int) -> float:
    """Validate `--capture-interval-sec` as a positive finite number."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise RunnerError("--capture-interval-sec must be a positive finite number")
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0:
        raise RunnerError("--capture-interval-sec must be a positive finite number")
    return value


def validate_warm_duration_s(raw: float | int | None) -> float | None:
    """Validate optional `--warm-duration-s` as a positive finite number."""
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise RunnerError("--warm-duration-s must be a positive finite number")
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0:
        raise RunnerError("--warm-duration-s must be a positive finite number")
    return value


def _validate_untracked_output_dir(target_dir: Path, repo_root: Path, artifact_name: str) -> None:
    """Refuse writing artifacts into tracked repository directories."""
    resolved_repo = repo_root.resolve()
    resolved_target = target_dir.resolve()
    if not resolved_target.is_relative_to(resolved_repo):
        return
    allowed_roots = (
        resolved_repo / "work",
        resolved_repo / "local-data",
    )
    if any(resolved_target.is_relative_to(allowed) for allowed in allowed_roots):
        return
    label = repo_relative_label(resolved_target, resolved_repo) or "<repo>"
    raise RunnerError(
        f"refusing to write {artifact_name} into tracked repository directory '{label}' "
        "(must be under work/, local-data/, or outside the repository)"
    )


def validate_boot_dir_safety(boot_dir: Path, repo_root: Path) -> None:
    """Refuse writing `boot-options.json` into tracked repository directories."""
    _validate_untracked_output_dir(boot_dir, repo_root, BOOT_OPTIONS_NAME)


def validate_capture_frames_dir_safety(capture_dir: Path, repo_root: Path) -> None:
    """Refuse writing captured frames into tracked repository directories."""
    _validate_untracked_output_dir(capture_dir, repo_root, "captured frames")


def validate_capture_frames_arg(raw: Any, repo_root: Path) -> tuple[bool, Path | None]:
    """Validate `--capture-frames [DIR]` and return `(enabled, capture_dir_or_none)`."""
    if raw is None or raw is False:
        return False, None
    if raw is True:
        return True, None
    if isinstance(raw, (str, Path)):
        text = str(raw).strip()
        if not text:
            raise RunnerError("--capture-frames directory path must not be empty")
        capture_dir = resolve_against_repo(text, repo_root)
        validate_capture_frames_dir_safety(capture_dir, repo_root)
        if capture_dir.exists() and not capture_dir.is_dir():
            raise RunnerError(f"--capture-frames path is not a directory: {basename_label(capture_dir)}")
        return True, capture_dir
    raise RunnerError("invalid --capture-frames value")


def _validate_dump_pipelines_dir(value: Any) -> str:
    if not isinstance(value, str):
        raise RunnerError("invalid boot-options: 'dump_pipelines_dir' must be a non-empty string")
    cleaned = value.strip()
    if (
        not cleaned
        or len(cleaned) > 256
        or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned)
        or "\\" in cleaned
        or re.match(r"^[A-Za-z]:", cleaned)
        or ".." in cleaned.split("/")
    ):
        raise RunnerError(
            "invalid boot-options: 'dump_pipelines_dir' must be a safe non-empty virtual path (e.g. '/pg6_dump')"
        )
    return cleaned


def parse_and_validate_boot_options(
    *,
    boot_options: Mapping[str, Any] | str | Path | None = None,
    report_to_log: bool = False,
    max_wall_ms: int | None = None,
    dump_pipelines: bool = False,
    bink_skip: bool = False,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any] | None:
    """Parse and schema-validate `--boot-options`, `--report-to-log`, `--max-wall-ms`, `--dump-pipelines`
    and `--bink-skip`."""
    if boot_options is None and not report_to_log and max_wall_ms is None and not dump_pipelines and not bink_skip:
        return None

    resolved_repo = repo_root.resolve()
    raw_obj: Any = {}

    if boot_options is not None:
        if isinstance(boot_options, Mapping):
            raw_obj = dict(boot_options)
        elif isinstance(boot_options, Path):
            try:
                raw_text = boot_options.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeDecodeError) as exc:
                raise RunnerError(
                    f"failed to read boot-options file {basename_label(boot_options)}: {sanitize_text(str(exc))}"
                ) from exc
            try:
                raw_obj = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                raise RunnerError(
                    f"invalid JSON in boot-options file {basename_label(boot_options)} "
                    f"(line {exc.lineno}, col {exc.colno}): {exc.msg}"
                ) from exc
        elif isinstance(boot_options, str):
            stripped = boot_options.strip()
            if not stripped:
                raise RunnerError("invalid --boot-options: value must be a JSON object or file path")
            candidate_path = (
                None
                if stripped.startswith(("{", "[", '"'))
                else resolve_against_repo(boot_options, resolved_repo)
            )
            looks_like_json = (
                stripped.startswith(("{", "[", '"'))
                or stripped in ("true", "false", "null")
                or (
                    stripped[0] in "-0123456789"
                    and (candidate_path is None or not candidate_path.is_file())
                )
            )
            if looks_like_json:
                try:
                    raw_obj = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise RunnerError(
                        f"invalid inline --boot-options JSON (line {exc.lineno}, col {exc.colno}): {exc.msg}"
                    ) from exc
            else:
                options_path = candidate_path if candidate_path is not None else resolve_against_repo(boot_options, resolved_repo)
                if not options_path.is_file():
                    raise RunnerError(
                        f"boot-options JSON file not found: {repo_relative_label(options_path, resolved_repo)}"
                    )
                try:
                    raw_text = options_path.read_text(encoding="utf-8-sig")
                except (OSError, UnicodeDecodeError) as exc:
                    raise RunnerError(
                        f"failed to read boot-options file {basename_label(options_path)}: {sanitize_text(str(exc))}"
                    ) from exc
                try:
                    raw_obj = json.loads(raw_text)
                except json.JSONDecodeError as exc:
                    raise RunnerError(
                        f"invalid JSON in boot-options file {basename_label(options_path)} "
                        f"(line {exc.lineno}, col {exc.colno}): {exc.msg}"
                    ) from exc
        else:
            raise RunnerError("invalid --boot-options: expected JSON object, JSON string, or file path")

    if not isinstance(raw_obj, dict):
        raise RunnerError("invalid boot-options: top-level JSON value must be an object")

    validated: dict[str, Any] = {}
    for raw_key, value in raw_obj.items():
        key = str(raw_key)
        if key not in BOOT_OPTIONS_ALLOWED_KEYS:
            allowed = ", ".join(sorted(BOOT_OPTIONS_ALLOWED_KEYS))
            raise RunnerError(
                f"invalid boot-options: unsupported key '{sanitize_text(key)}' (allowed: {allowed})"
            )
        if key in BOOT_OPTIONS_UINT_KEYS:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > _UINT64_MAX:
                raise RunnerError(f"invalid boot-options: '{key}' must be a non-negative uint64 integer")
            validated[key] = int(value)
        elif key in BOOT_OPTIONS_BOOL_KEYS:
            if not isinstance(value, bool):
                raise RunnerError(f"invalid boot-options: '{key}' must be a boolean")
            validated[key] = value
        elif key in BOOT_OPTIONS_STR_KEYS:
            validated[key] = _validate_dump_pipelines_dir(value)
        elif key == BOOT_OPTIONS_PROBES_KEY:
            if not isinstance(value, str) or not _PROBES_RE.fullmatch(value):
                raise RunnerError(
                    "invalid boot-options: 'probes' must be ';'-separated probe specs "
                    "(letters, digits, '_.:,+=-', spaces; at most 4096 characters)"
                )
            validated[key] = value
        elif key == bcpack_browser_config.BOOT_OPTIONS_BCPACK_TABLES_KEY:
            validated[key] = bcpack_browser_config.require_boot_options_bcpack_tables(value, RunnerError)

    if report_to_log:
        validated["report_to_log"] = True

    if max_wall_ms is not None:
        if isinstance(max_wall_ms, bool) or not isinstance(max_wall_ms, int) or max_wall_ms < 0 or max_wall_ms > _UINT64_MAX:
            raise RunnerError("--max-wall-ms must be a non-negative uint64 integer")
        validated["max_wall_ms"] = int(max_wall_ms)

    if dump_pipelines:
        validated["dump_pipelines_dir"] = DEFAULT_DUMP_PIPELINES_DIR

    if bink_skip:
        validated["bink_skip"] = True

    return {key: validated[key] for key in sorted(validated)}


def apply_split_guest_ic_default(
    options: Mapping[str, Any] | None, out_dir: Path
) -> dict[str, Any] | None:
    """Boot options with `indirect_call_cache: false` when the built guest has several code parts.

    The lifted indirect-call inline cache is only proven with the guest linked as one module (with
    the old two-part link Chrome's renderer died, #2419). `guest_manifest.json`'s `codeParts` (from
    tools/build_guest_wasm.py) says how the guest linked; an explicit `indirect_call_cache` wins.
    """
    if options is not None and "indirect_call_cache" in options:
        return dict(options)
    try:
        manifest = json.loads((out_dir / "guest_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None if options is None else dict(options)
    parts = manifest.get("codeParts") if isinstance(manifest, dict) else None
    if not isinstance(parts, int) or isinstance(parts, bool) or parts <= 1:
        return None if options is None else dict(options)
    print(
        f"[boot-options] guest has {parts} code parts: indirect_call_cache=false "
        "(the inline cache is only proven with one part, #2419; pass it explicitly to override)",
        file=sys.stderr,
        flush=True,
    )
    merged = dict(options or {})
    merged["indirect_call_cache"] = False
    return merged


def serialize_boot_options(options: Mapping[str, Any]) -> bytes:
    """Serialize validated boot options to deterministic UTF-8 JSON bytes."""
    return (json.dumps(dict(options), indent=2, sort_keys=True) + "\n").encode("utf-8")


def stage_boot_options_file(
    options: Mapping[str, Any],
    boot_dir: Path,
    *,
    repo_root: Path = REPO_ROOT,
    dry_run: bool = False,
    check_safety: bool = True,
) -> dict[str, Any]:
    """Validate target directory safety and atomically stage `boot-options.json`."""
    if check_safety:
        validate_boot_dir_safety(boot_dir, repo_root)

    ordered = {key: options[key] for key in sorted(options)}
    payload = serialize_boot_options(ordered)
    digest_hex = hashlib.sha256(payload).hexdigest()
    dst_file = boot_dir / BOOT_OPTIONS_NAME

    needs_write = True
    if dst_file.exists() and not dst_file.is_symlink() and dst_file.is_file():
        try:
            if dst_file.read_bytes() == payload:
                needs_write = False
        except OSError:
            needs_write = True

    if needs_write and not dry_run:
        try:
            atomic_write_bytes(payload, dst_file)
        except OSError as exc:
            raise RunnerError(f"failed to stage {BOOT_OPTIONS_NAME}: {sanitize_text(str(exc))}") from exc

    if not needs_write:
        action = "unchanged"
        staged = True
    elif dry_run:
        action = "plan_write"
        staged = False
    else:
        action = "written"
        staged = True

    return sanitize_value(
        {
            "filename": BOOT_OPTIONS_NAME,
            "staged": staged,
            "action": action,
            "size_bytes": len(payload),
            "sha256": digest_hex,
            "options": ordered,
        }
    )


@dataclass
class BootOptionsBackup:
    """Pre-run snapshot of `<boot_dir>/boot-options.json` for guaranteed `finally` restoration."""

    path: Path
    existed: bool
    original_bytes: bytes | None = None


def snapshot_boot_options_file(boot_dir: Path) -> BootOptionsBackup:
    """Capture the current state of `<boot_dir>/boot-options.json` before temporary staging."""
    dst_file = boot_dir / BOOT_OPTIONS_NAME
    if dst_file.exists() and not dst_file.is_symlink() and dst_file.is_file():
        try:
            return BootOptionsBackup(path=dst_file, existed=True, original_bytes=dst_file.read_bytes())
        except OSError:
            return BootOptionsBackup(path=dst_file, existed=False, original_bytes=None)
    return BootOptionsBackup(path=dst_file, existed=False, original_bytes=None)


def restore_boot_options_file(backup: BootOptionsBackup, *, repo_root: Path = REPO_ROOT) -> None:
    """Restore pre-existing `boot-options.json` or remove the temporary file if none existed."""
    try:
        if backup.existed and backup.original_bytes is not None:
            needs_restore = True
            if backup.path.exists() and not backup.path.is_symlink() and backup.path.is_file():
                try:
                    if backup.path.read_bytes() == backup.original_bytes:
                        needs_restore = False
                except OSError:
                    needs_restore = True
            if needs_restore:
                atomic_write_bytes(backup.original_bytes, backup.path)
        else:
            backup.path.unlink(missing_ok=True)
    except OSError as exc:
        label = repo_relative_label(backup.path, repo_root) or BOOT_OPTIONS_NAME
        print(
            f"[warn] failed to restore {label}: {sanitize_text(str(exc))}",
            file=sys.stderr,
            flush=True,
        )


def detect_stale_dump_pipelines_boot_options(boot_dir: Path | None) -> str | None:
    """Return `dump_pipelines_dir` if a pre-existing `boot-options.json` enables MEMFS dumps."""
    if boot_dir is None:
        return None
    dst_file = boot_dir / BOOT_OPTIONS_NAME
    if not dst_file.is_file():
        return None
    try:
        parsed = json.loads(dst_file.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(parsed, Mapping):
        return None
    val = parsed.get("dump_pipelines_dir")
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def format_stale_dump_pipelines_warning(
    boot_dir: Path,
    dump_pipelines_dir: str,
    *,
    repo_root: Path = REPO_ROOT,
) -> str:
    """Format a sanitized warning when a stale `boot-options.json` has `dump_pipelines_dir`."""
    label = repo_relative_label(boot_dir / BOOT_OPTIONS_NAME, repo_root) or BOOT_OPTIONS_NAME
    return sanitize_text(
        f"stale {label} sets dump_pipelines_dir={dump_pipelines_dir!r} without --dump-pipelines; "
        f"this forces MEMFS pipeline dumps on every session — remove or clean up {BOOT_OPTIONS_NAME} if unintended"
    )


# ---------------------------------------------------------------------------
# Chrome / Chromium / Edge discovery
# ---------------------------------------------------------------------------


def discover_chrome(
    explicit_path: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    which_fn: WhichFn = shutil.which,
    platform: str | None = None,
    exists_fn: Callable[[Path], bool] | None = None,
) -> Path | None:
    """Locate Chrome, Chromium, or Edge across Windows, Linux, and macOS."""
    env_map = os.environ if env is None else env
    plat = sys.platform if platform is None else platform
    is_file = (lambda p: p.is_file()) if exists_fn is None else exists_fn

    if explicit_path is not None:
        p = Path(explicit_path).expanduser()
        return p if is_file(p) else None

    for env_key in ("CHROME_PATH", "PLAYGTA6_CHROME"):
        raw = (env_map.get(env_key) or "").strip()
        if raw:
            p = Path(raw).expanduser()
            if is_file(p):
                return p

    if plat == "win32":
        which_names = ("chrome", "chrome.exe", "msedge", "msedge.exe", "chromium", "chromium.exe")
    elif plat == "darwin":
        which_names = ("google-chrome", "chromium", "microsoft-edge")
    else:
        which_names = (
            "google-chrome",
            "google-chrome-stable",
            "chromium",
            "chromium-browser",
            "microsoft-edge",
            "microsoft-edge-stable",
        )

    for name in which_names:
        found = which_fn(name)
        if found:
            p = Path(found)
            if is_file(p):
                return p

    candidates: list[Path] = []
    if plat == "win32":
        roots = [
            env_map.get("PROGRAMFILES", r"C:\Program Files"),
            env_map.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
            env_map.get("LOCALAPPDATA", ""),
        ]
        rel_paths = (
            Path("Google") / "Chrome" / "Application" / "chrome.exe",
            Path("Microsoft") / "Edge" / "Application" / "msedge.exe",
            Path("Chromium") / "Application" / "chrome.exe",
        )
        for root in roots:
            if not root:
                continue
            for rel in rel_paths:
                candidates.append(Path(root) / rel)
    elif plat == "darwin":
        candidates.extend(
            [
                Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
                Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
                Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
            ]
        )
    else:
        candidates.extend(
            [
                Path("/usr/bin/google-chrome"),
                Path("/usr/bin/google-chrome-stable"),
                Path("/usr/bin/chromium"),
                Path("/usr/bin/chromium-browser"),
                Path("/usr/bin/microsoft-edge"),
                Path("/snap/bin/chromium"),
            ]
        )

    for candidate in candidates:
        if is_file(candidate):
            return candidate
    return None


def build_chrome_args(
    chrome_path: Path,
    *,
    user_data_dir: Path,
    cdp_port: int,
    headless: bool,
    initial_url: str = "about:blank",
    low_ram: bool = False,
    wasm_memory_saver: bool = True,
    wasm_no_tier_up: bool = False,
    wasm_max_committed_code_mb: int | None = None,
    extra_js_flags: Sequence[str] = (),
) -> list[str]:
    """Construct deterministic Chrome launch flags for WebGPU + CDP testing."""
    _ = low_ram  # V8 Wasm memory-saver flags are now enabled by default for all runs.
    cmd = [
        str(chrome_path),
        f"--user-data-dir={user_data_dir}",
        f"--remote-debugging-port={cdp_port}",
        "--enable-unsafe-webgpu",
        "--no-first-run", "--no-default-browser-check",
        "--gpu-disk-cache-size-kb=524288",  # Dawn blob cache (DXIL + PSOs): LRU, 6 MiB by default
        "--disable-background-timer-throttling",
        "--disable-backgrounding-occluded-windows",
        "--disable-renderer-backgrounding",
        "--autoplay-policy=no-user-gesture-required",
        f"--window-size={DEFAULT_VIEWPORT_WIDTH},{DEFAULT_VIEWPORT_HEIGHT}",
    ]
    if headless:
        cmd.append("--headless=new")
        cmd.append("--force-device-scale-factor=1")
    js_flags = list(
        resolve_chrome_js_flags(
            wasm_memory_saver=bool(wasm_memory_saver),
            wasm_no_tier_up=bool(wasm_no_tier_up),
            wasm_max_committed_code_mb=wasm_max_committed_code_mb,
            extra_js_flags=extra_js_flags,
        )
    )
    if js_flags:
        cmd = merge_chrome_js_flags(cmd, js_flags)
    env_chrome_args = shlex.split(os.environ.get("PLAYGTA6_CHROME_ARGS", ""))  # experiments: extra Chrome switches
    if env_chrome_args:
        cmd.extend(env_chrome_args)
    cmd.append(initial_url)
    if js_flags and any(a == "--js-flags" or a.startswith("--js-flags=") for a in env_chrome_args):
        cmd = merge_chrome_js_flags(cmd, js_flags)
    return cmd


# ---------------------------------------------------------------------------
# Local server readiness helper
# ---------------------------------------------------------------------------


def build_server_cmd(
    *,
    repo: Path,
    host: str,
    port: int,
    web_dir: Path,
    data_dir: Path,
    boot_dir: Path | None,
    game_dir: Path | None,
    shaders_dir: Path | None,
    allow_dump_dir: Path | None = None,
    quiet: bool = False,
    allow_stale: bool = False,
) -> list[str]:
    """Build the `server/serve_local.py` launch command."""
    cmd = [
        sys.executable,
        str(repo / "server" / "serve_local.py"),
        "--host",
        host,
        "--port",
        str(port),
        "--web",
        str(web_dir),
        "--data",
        str(data_dir),
    ]
    if boot_dir is not None:
        cmd += ["--boot", str(boot_dir)]
    if game_dir is not None:
        cmd += ["--game", str(game_dir)]
    if shaders_dir is not None:
        cmd += ["--shaders", str(shaders_dir)]
    if allow_dump_dir is not None:
        cmd += ["--allow-dump-dir", str(allow_dump_dir)]
    if quiet:
        cmd.append("--quiet")
    if allow_stale:
        cmd.append("--allow-stale")
    return cmd


def wait_for_server_ready(
    host: str,
    port: int,
    *,
    timeout_s: float = SERVER_READY_TIMEOUT_S,
    proc: Any = None,
    request_timeout_s: float = SERVER_STATUS_REQUEST_TIMEOUT_S,
    status_attempts: int = SERVER_STATUS_ATTEMPTS,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Poll `/api/status` until HTTP 200 with COOP/COEP headers is observed.

    A slow `/api/status` (timeout / connection error) is retried with backoff rather than
    replaced by `/`, because `/` carries no status JSON. `/` is only used after every
    `/api/status` attempt failed, and the result then records `api_status_error`.
    """
    deadline = time.monotonic() + timeout_s
    last_error = "no response"
    status_failures = 0
    status_error: str | None = None
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RunnerError(f"serve_local.py exited prematurely with code {proc.returncode}")
        paths = ("/api/status", "/") if status_failures >= status_attempts else ("/api/status",)
        for path in paths:
            conn: http.client.HTTPConnection | None = None
            try:
                conn = http.client.HTTPConnection(host, port, timeout=request_timeout_s)
                conn.request("GET", path)
                resp = conn.getresponse()
                body = resp.read()
                coop = (resp.getheader("Cross-Origin-Opener-Policy") or "").strip().lower()
                coep = (resp.getheader("Cross-Origin-Embedder-Policy") or "").strip().lower()
                if resp.status == 200:
                    if coop != "same-origin" or coep != "require-corp":
                        last_error = f"missing COOP/COEP headers (coop={coop!r}, coep={coep!r})"
                        if path == "/api/status":
                            status_failures += 1
                            status_error = last_error
                        continue
                    api_status: dict[str, Any] = {}
                    if path == "/api/status":
                        try:
                            parsed = json.loads(body.decode("utf-8", errors="replace"))
                            if isinstance(parsed, dict):
                                api_status = parsed
                        except json.JSONDecodeError:
                            pass
                    ready: dict[str, Any] = {
                        "status_code": resp.status,
                        "path": path,
                        "coop": coop,
                        "coep": coep,
                        "api_status": api_status,
                    }
                    if path != "/api/status":
                        ready["api_status_error"] = sanitize_text(status_error or "no response")
                        print(
                            f"[warn] /api/status never answered after {status_failures} attempts "
                            f"({ready['api_status_error']}); server status details are unavailable",
                            file=sys.stderr,
                            flush=True,
                        )
                    return ready
                last_error = f"GET {path} returned HTTP {resp.status}"
                if path == "/api/status":
                    status_failures += 1
                    status_error = last_error
            except ConnectionRefusedError as exc:
                # Server still starting up: not a slow-status failure, keep polling /api/status.
                last_error = str(exc)
            except OSError as exc:
                last_error = f"GET {path} failed: {exc or type(exc).__name__}"
                if isinstance(exc, TimeoutError):
                    last_error = f"GET {path} timed out after {request_timeout_s:.1f}s"
                if path == "/api/status":
                    status_failures += 1
                    status_error = last_error
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass
        sleep_fn(min(1.0, 0.1 * (2 ** min(status_failures, 4))))
    raise RunnerError(
        f"local server did not become ready within {timeout_s:.1f}s ({sanitize_text(last_error)}; "
        f"{status_failures} failed /api/status attempt(s) with {request_timeout_s:.1f}s per request). "
        "If the machine is busy, check the server log in the run directory and retry."
    )


# ---------------------------------------------------------------------------
# Pure-Python stdlib RFC 6455 WebSocket + CDP client
# ---------------------------------------------------------------------------


def _ws_encode_frame(opcode: int, payload: bytes, mask: bool = True) -> bytes:
    header = bytearray()
    header.append(0x80 | (opcode & 0x0F))
    length = len(payload)
    mask_bit = 0x80 if mask else 0x00
    if length < 126:
        header.append(mask_bit | length)
    elif length <= 0xFFFF:
        header.append(mask_bit | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(mask_bit | 127)
        header.extend(struct.pack("!Q", length))
    if mask:
        mask_key = os.urandom(4)
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
        return bytes(header) + masked
    return bytes(header) + payload


class CdpClient:
    """Minimal pure-Python stdlib WebSocket client for Chrome DevTools Protocol."""

    def __init__(self, ws_url: str, timeout: float = 15.0) -> None:
        self.ws_url = ws_url
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._buf = bytearray()
        self._next_id = 1
        self._events: list[dict[str, Any]] = []
        self._closed = False
        self._closed_locally = False

    @property
    def connection_lost(self) -> bool:
        """True once the peer closed the socket (a crashed/closed page target) without close() being called."""
        return self._closed and not self._closed_locally

    def connect(self) -> None:
        parsed = urlsplit(self.ws_url)
        if parsed.scheme != "ws":
            raise CdpError(f"unsupported CDP WebSocket scheme: {parsed.scheme!r}")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        sock = socket.create_connection((host, port), timeout=self.timeout)
        sock.settimeout(self.timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n"
            f"\r\n"
        ).encode("ascii")
        try:
            sock.sendall(req)
            raw = bytearray()
            while b"\r\n\r\n" not in raw:
                chunk = sock.recv(4096)
                if not chunk:
                    raise CdpError("CDP WebSocket closed during handshake")
                raw.extend(chunk)
                if len(raw) > 65536:
                    raise CdpError("CDP WebSocket handshake header too large")
            header_end = raw.index(b"\r\n\r\n") + 4
            header_text = raw[:header_end].decode("latin1")
            leftover = raw[header_end:]
            lines = header_text.split("\r\n")
            if not lines or " 101 " not in lines[0]:
                raise CdpError(f"CDP WebSocket handshake failed: {lines[0] if lines else 'empty'}")
            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            expected_accept = base64.b64encode(
                hashlib.sha1((key + WEBSOCKET_GUID).encode("ascii")).digest()
            ).decode("ascii")
            if headers.get("sec-websocket-accept") != expected_accept:
                raise CdpError("CDP WebSocket handshake returned invalid Sec-WebSocket-Accept")
            self._sock = sock
            self._buf = bytearray(leftover)
            self._closed = False
        except Exception:
            try:
                sock.close()
            except OSError:
                pass
            raise

    def close(self) -> None:
        sock = self._sock
        self._sock = None
        self._closed_locally = True
        if sock is None:
            return
        if not self._closed:
            try:
                sock.sendall(_ws_encode_frame(0x8, b"", mask=True))
            except OSError:
                pass
        self._closed = True
        try:
            sock.close()
        except OSError:
            pass

    def _read_exact(self, n: int, deadline: float | None) -> bytes:
        assert self._sock is not None
        while len(self._buf) < n:
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("CDP WebSocket read timed out")
                self._sock.settimeout(rem)
            else:
                self._sock.settimeout(self.timeout)
            chunk = self._sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                self._closed = True
                raise CdpError("CDP WebSocket closed unexpectedly")
            self._buf.extend(chunk)
        data = bytes(self._buf[:n])
        del self._buf[:n]
        return data

    def _recv_message(self, timeout: float | None = None) -> str | None:
        if self._sock is None or self._closed:
            return None
        deadline = None if timeout is None else (time.monotonic() + timeout)
        fragments: list[bytes] = []
        message_opcode: int | None = None
        while True:
            if not self._buf and timeout is not None:
                rem = (deadline - time.monotonic()) if deadline is not None else timeout
                if rem <= 0:
                    return None
                ready, _, _ = select.select([self._sock], [], [], rem)
                if not ready:
                    return None
            head = self._read_exact(2, deadline)  # a begun frame is read to its end, never cut at the poll deadline
            b0, b1 = head[0], head[1]
            fin = bool(b0 & 0x80)
            opcode = b0 & 0x0F
            masked = bool(b1 & 0x80)
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._read_exact(2, None))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8, None))[0]
            mask_key = self._read_exact(4, None) if masked else b""
            payload = self._read_exact(length, None) if length else b""
            if masked and payload:
                payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))

            if opcode == 0x8:  # close
                self._closed = True
                return None
            if opcode == 0x9:  # ping -> pong
                try:
                    self._sock.sendall(_ws_encode_frame(0xA, payload, mask=True))
                except OSError:
                    pass
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode in (0x1, 0x2):
                message_opcode = opcode
                fragments = [payload]
            elif opcode == 0x0:
                fragments.append(payload)
            if fin and message_opcode is not None:
                full = b"".join(fragments)
                return full.decode("utf-8", errors="replace")

    def send(self, method: str, params: dict[str, Any] | None = None, timeout: float | None = None) -> dict[str, Any]:
        if self._sock is None or self._closed:
            raise CdpError("CDP WebSocket is not connected")
        msg_id = self._next_id
        self._next_id += 1
        payload = json.dumps({"id": msg_id, "method": method, "params": params or {}}).encode("utf-8")
        self._sock.sendall(_ws_encode_frame(0x1, payload, mask=True))
        eff_timeout = self.timeout if timeout is None else timeout
        deadline = time.monotonic() + eff_timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise CdpError(f"CDP command {method} timed out")
            text = self._recv_message(timeout=rem)
            if text is None:
                raise CdpError(f"CDP WebSocket closed while awaiting {method}")
            try:
                msg = json.loads(text)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):
                continue
            if msg.get("id") == msg_id:
                if "error" in msg:
                    raise CdpError(f"CDP {method} error: {msg['error']}")
                result = msg.get("result")
                return result if isinstance(result, dict) else {}
            if "method" in msg:
                self._events.append(msg)

    def drain_events(self, timeout: float = 0.0) -> list[dict[str, Any]]:
        """Return queued CDP events and optionally read new events for up to `timeout` seconds."""
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0 and not self._buf:
                break
            try:
                text = self._recv_message(timeout=max(0.0, rem))
            except (TimeoutError, OSError, CdpError):
                break
            if text is None:
                break
            try:
                msg = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(msg, dict) and "method" in msg:
                self._events.append(msg)
            if timeout <= 0 and not self._buf:
                break
        drained = self._events
        self._events = []
        return drained


def wait_for_cdp_page_ws(
    cdp_port: int,
    *,
    timeout_s: float = CDP_READY_TIMEOUT_S,
    proc: Any = None,
) -> str:
    """Wait until Chrome exposes a page target on `http://127.0.0.1:<cdp_port>/json/list`."""
    deadline = time.monotonic() + timeout_s
    last_error = "no CDP response"
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RunnerError(f"Chrome exited prematurely with code {proc.returncode}")
        for endpoint in (f"http://127.0.0.1:{cdp_port}/json/list", f"http://127.0.0.1:{cdp_port}/json"):
            try:
                with urllib.request.urlopen(endpoint, timeout=1.5) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                if isinstance(data, list):
                    for target in data:
                        if (
                            isinstance(target, dict)
                            and target.get("type") == "page"
                            and isinstance(target.get("webSocketDebuggerUrl"), str)
                        ):
                            return target["webSocketDebuggerUrl"]
                last_error = "no page target yet"
            except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
                last_error = str(exc)
        time.sleep(0.15)
    raise RunnerError(f"Chrome CDP endpoint did not become ready within {timeout_s:.1f}s ({sanitize_text(last_error)})")


# CDP events that mean the page's renderer is gone. Inspector.targetCrashed is the usual one (needs
# Inspector.enable); Inspector.detached ("Render process gone.") and the Target.* pair cover the cases
# where it never arrives.
_CDP_CRASH_EVENTS = frozenset(
    {"Inspector.targetCrashed", "Inspector.detached", "Target.targetCrashed", "Target.detachedFromTarget"}
)
_CDP_DETACH_BENIGN_REASONS = ("canceled_by_user", "replaced_with_devtools")


def _cdp_crash_reason(method: str, params: Mapping[str, Any]) -> str | None:
    """Human message when the event means the target crashed/vanished, None when it is benign."""
    if method == "Inspector.targetCrashed":
        return "browser target crashed"
    if method == "Target.targetCrashed":
        status = sanitize_text(str(params.get("status") or "crashed"))
        return f"browser target crashed ({status})"
    reason = str(params.get("reason") or "")
    if method == "Inspector.detached":
        if reason.lower().replace(" ", "_") in _CDP_DETACH_BENIGN_REASONS:
            return None
        return f"DevTools detached from the page ({sanitize_text(reason) or 'no reason'}): renderer gone"
    if method == "Target.detachedFromTarget":
        return "DevTools detached from the page target: renderer gone"
    return None

# Crash-dump fallback: a renderer/GPU process crash is not always visible over the page's DevTools
# session (the socket can just close, or Inspector.targetCrashed never arrives), but Crashpad always
# leaves a *.dmp behind. Scan the run's own crash dirs for dumps that did not exist before launch.
CRASH_DUMP_SUFFIXES = (".dmp",)


def crash_dump_dirs(chrome_args: Sequence[str], profile_dir: Path) -> list[Path]:
    """Directories where Chrome's Crashpad writes this run's reports.

    The profile's own `Crashpad/reports` (private to the run) plus an explicit `--crash-dumps-dir`
    (also its `reports` subdirectory, where Crashpad keeps them when it owns the database).
    """
    bases: list[Path] = [Path(profile_dir) / "Crashpad"]
    args_list = [str(a) for a in chrome_args]
    for i, arg in enumerate(args_list):
        value: str | None = None
        if arg.startswith("--crash-dumps-dir="):
            value = arg.split("=", 1)[1]
        elif arg == "--crash-dumps-dir" and i + 1 < len(args_list):
            value = args_list[i + 1]
        if value:
            bases.append(Path(value))
    dirs: list[Path] = []
    for base in bases:
        for cand in (base, base / "reports"):
            if cand not in dirs:
                dirs.append(cand)
    return dirs


def snapshot_crash_dumps(dirs: Sequence[Path]) -> dict[str, tuple[int, int]]:
    """Maps each existing dump file to (mtime_ns, size)."""
    out: dict[str, tuple[int, int]] = {}
    for d in dirs:
        try:
            entries = list(Path(d).iterdir())
        except OSError:
            continue
        for p in entries:
            if p.suffix.lower() not in CRASH_DUMP_SUFFIXES:
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            if p.is_file():
                out[str(p)] = (st.st_mtime_ns, st.st_size)
    return out


def find_new_crash_dumps(dirs: Sequence[Path], baseline: Mapping[str, tuple[int, int]]) -> list[str]:
    """File names of dumps written (or rewritten) since `baseline`, sorted."""
    now = snapshot_crash_dumps(dirs)
    return sorted(Path(p).name for p, sig in now.items() if baseline.get(p) != sig)


# ---------------------------------------------------------------------------
# Browser telemetry probe & CDP session execution
# ---------------------------------------------------------------------------

TELEMETRY_PROBE_JS = r"""(() => {
  const safeText = (id) => {
    const el = document.getElementById(id);
    return el ? String(el.textContent || '').trim() : null;
  };
  let bootState = null;
  try {
    if (window.__playgta6BootState && typeof window.__playgta6BootState === 'object') {
      bootState = JSON.parse(JSON.stringify(window.__playgta6BootState));
    } else if (window.playgta6App && typeof window.playgta6App.getBootTelemetry === 'function') {
      bootState = JSON.parse(JSON.stringify(window.playgta6App.getBootTelemetry()));
    }
  } catch {}
  let diagnostics = null;
  try {
    if (window.playgta6App && typeof window.playgta6App.getDiagnosticsSnapshot === 'function') {
      diagnostics = JSON.parse(JSON.stringify(window.playgta6App.getDiagnosticsSnapshot()));
    }
  } catch {}
  let tracerSummary = null;
  try {
    if (window.playgta6App && window.playgta6App.bootTracer && typeof window.playgta6App.bootTracer.getSummary === 'function') {
      tracerSummary = JSON.parse(JSON.stringify(window.playgta6App.bootTracer.getSummary()));
    }
  } catch {}
  let bootUrlOptions = null;
  try {
    if (window.playgta6App && window.playgta6App.bootUrlOptions && typeof window.playgta6App.bootUrlOptions === 'object') {
      bootUrlOptions = JSON.parse(JSON.stringify(window.playgta6App.bootUrlOptions));
    }
  } catch {}
  let inputScriptState = null;
  try {
    if (window.playgta6App && window.playgta6App.inputBridge && typeof window.playgta6App.inputBridge.getScriptState === 'function') {
      inputScriptState = JSON.parse(JSON.stringify(window.playgta6App.inputBridge.getScriptState()));
    }
  } catch {}
  let memory = null;
  try {
    const pm = typeof performance !== 'undefined' && performance && performance.memory;
    if (pm && typeof pm === 'object') {
      const used = Number(pm.usedJSHeapSize);
      const total = Number(pm.totalJSHeapSize);
      const limit = Number(pm.jsHeapSizeLimit);
      memory = {
        usedJSHeapSize: Number.isFinite(used) && used >= 0 ? used : null,
        totalJSHeapSize: Number.isFinite(total) && total >= 0 ? total : null,
        jsHeapSizeLimit: Number.isFinite(limit) && limit >= 0 ? limit : null,
      };
    }
  } catch {}
  let audioStats = null;
  try {
    const ae = window.playgta6App && window.playgta6App.audioEngine;
    if (ae && typeof ae.getStats === 'function') {
      audioStats = JSON.parse(JSON.stringify(ae.getStats()));
    } else if (ae && typeof ae.getTelemetry === 'function') {
      audioStats = JSON.parse(JSON.stringify(ae.getTelemetry()));
    } else if (ae && typeof ae.getAudioStats === 'function') {
      audioStats = JSON.parse(JSON.stringify(ae.getAudioStats()));
    }
    if (ae && audioStats && typeof audioStats === 'object') {
      if (audioStats.audioContextState === undefined) {
        const ctxState = audioStats.contextState || (ae._context && ae._context.state) || ae.contextState;
        if (typeof ctxState === 'string' && ctxState) {
          audioStats.audioContextState = ctxState;
        }
      }
      if (audioStats.sampleRate === undefined && typeof ae.sampleRate === 'number' && Number.isFinite(ae.sampleRate) && ae.sampleRate > 0) {
        audioStats.sampleRate = ae.sampleRate;
      }
    }
  } catch {}
  let preloaderStats = null;
  try {
    const app = window.playgta6App;
    if (app && app.pgimPreloader && typeof app.pgimPreloader.getStats === 'function') {
      preloaderStats = JSON.parse(JSON.stringify(app.pgimPreloader.getStats()));
    } else if (app && app.bootOrchestrator && typeof app.bootOrchestrator.getStats === 'function') {
      preloaderStats = JSON.parse(JSON.stringify(app.bootOrchestrator.getStats()));
    }
  } catch {}
  let gpuMemory = null;
  try {
    const app = window.playgta6App;
    const rawGpuMem =
      (bootState && bootState.gpu && bootState.gpu.gpuMemory) ||
      (bootState && bootState.gpuMemory) ||
      (diagnostics && diagnostics.gpuMemory) ||
      (diagnostics && diagnostics.gpu && diagnostics.gpu.gpuMemory) ||
      (app && app.perfMonitor && typeof app.perfMonitor.getGpuMemoryStats === 'function' ? app.perfMonitor.getGpuMemoryStats() : null) ||
      (app && app.session && typeof app.session.getStats === 'function' ? (app.session.getStats() || {}).gpuMemory : null) ||
      (app && app.gpuMemory && typeof app.gpuMemory === 'object' ? app.gpuMemory : null) ||
      (window.__playgta6GpuMemory && typeof window.__playgta6GpuMemory === 'object' ? window.__playgta6GpuMemory : null) ||
      (bootState && bootState.gpu && bootState.gpu.frameStats && typeof bootState.gpu.frameStats === 'object' ? bootState.gpu.frameStats : null) ||
      (diagnostics && diagnostics.gpu && diagnostics.gpu.frameStats && typeof diagnostics.gpu.frameStats === 'object' ? diagnostics.gpu.frameStats : null);
    if (rawGpuMem && typeof rawGpuMem === 'object') {
      gpuMemory = JSON.parse(JSON.stringify(rawGpuMem));
    }
  } catch {}
  let rendererMemory = null;
  try {
    const app = window.playgta6App;
    const sessStats = app && app.session && typeof app.session.getStats === 'function' ? app.session.getStats() : null;
    const loaderStats = (bootState && bootState.loader) || (sessStats && sessStats.loader) || null;
    const rm = {};
    if (memory && typeof memory === 'object') {
      if (memory.usedJSHeapSize !== null && memory.usedJSHeapSize !== undefined) {
        rm.usedJSHeapSize = memory.usedJSHeapSize;
        rm.jsHeapUsedBytes = Math.floor(memory.usedJSHeapSize);
      }
      if (memory.totalJSHeapSize !== null && memory.totalJSHeapSize !== undefined) {
        rm.totalJSHeapSize = memory.totalJSHeapSize;
        rm.jsHeapTotalBytes = Math.floor(memory.totalJSHeapSize);
      }
    }
    const sharedPthreads =
      (loaderStats && loaderStats.sharedModulesDeliveredToPthreads) ??
      (bootState && bootState.sharedModulesDeliveredToPthreads) ??
      (diagnostics && diagnostics.sharedModulesDeliveredToPthreads) ??
      (sessStats && sessStats.sharedModulesDeliveredToPthreads);
    if (typeof sharedPthreads === 'number' && Number.isFinite(sharedPthreads) && sharedPthreads >= 0) {
      rm.sharedModulesDeliveredToPthreads = Math.floor(sharedPthreads);
    }
    const wasmBytesCandidates = [
      loaderStats && loaderStats.wasmLinearMemoryBytes,
      bootState && bootState.wasmLinearMemoryBytes,
      bootState && bootState.memory && bootState.memory.wasmLinearMemoryBytes,
      bootState && bootState.gpuMemory && bootState.gpuMemory.wasmLinearMemoryBytes,
      bootState && bootState.gpu && bootState.gpu.gpuMemory && bootState.gpu.gpuMemory.wasmLinearMemoryBytes,
      bootState && bootState.gpu && bootState.gpu.frameStats && bootState.gpu.frameStats.wasmLinearMemoryBytes,
      diagnostics && diagnostics.wasmLinearMemoryBytes,
      diagnostics && diagnostics.memory && diagnostics.memory.wasmLinearMemoryBytes,
      diagnostics && diagnostics.gpuMemory && diagnostics.gpuMemory.wasmLinearMemoryBytes,
      diagnostics && diagnostics.gpu && diagnostics.gpu.gpuMemory && diagnostics.gpu.gpuMemory.wasmLinearMemoryBytes,
      diagnostics && diagnostics.gpu && diagnostics.gpu.frameStats && diagnostics.gpu.frameStats.wasmLinearMemoryBytes,
      gpuMemory && gpuMemory.wasmLinearMemoryBytes,
      sessStats && sessStats.wasmLinearMemoryBytes,
      app && app.wasmMemory && app.wasmMemory.buffer && app.wasmMemory.buffer.byteLength,
      window.Module && window.Module.HEAPU8 && window.Module.HEAPU8.buffer && window.Module.HEAPU8.buffer.byteLength,
    ].filter((v) => typeof v === 'number' && Number.isFinite(v) && v >= 0);
    if (wasmBytesCandidates.length > 0) {
      rm.wasmLinearMemoryBytes = Math.floor(Math.max(...wasmBytesCandidates));
    }
    if (Object.keys(rm).length > 0) {
      rendererMemory = rm;
    }
  } catch {}
  let gpuHangRecovery = null;
  try {
    const app = window.playgta6App;
    const sessStats = app && app.session && typeof app.session.getStats === 'function' ? app.session.getStats() : null;
    const gpuPanelSnap =
      app && app.gpuBootPanel
        ? (typeof app.gpuBootPanel.getSnapshot === 'function'
            ? app.gpuBootPanel.getSnapshot()
            : (typeof app.gpuBootPanel.getStats === 'function' ? app.gpuBootPanel.getStats() : null))
        : null;
    const hudSnap =
      app && app.hud
        ? (typeof app.hud.getDiagnosticsSnapshot === 'function'
            ? app.hud.getDiagnosticsSnapshot()
            : (typeof app.hud.getSnapshot === 'function' ? app.hud.getSnapshot() : null))
        : null;
    const sources = [
      bootState && bootState.gpu,
      bootState && bootState.gpu && bootState.gpu.frameStats,
      bootState && bootState.gpu && bootState.gpu.shaderStreaming,
      bootState && bootState.gpu && bootState.gpu.deviceLifecycle,
      bootState && bootState.shaderStreaming,
      bootState && bootState.deviceLifecycle,
      bootState && bootState.loader,
      bootState,
      diagnostics && diagnostics.gpu,
      diagnostics && diagnostics.gpu && diagnostics.gpu.frameStats,
      diagnostics && diagnostics.shaderStreaming,
      diagnostics && diagnostics.deviceLifecycle,
      diagnostics,
      sessStats && sessStats.gpu,
      sessStats && sessStats.renderStateStats,
      sessStats && sessStats.shaderStreaming,
      sessStats && sessStats.deviceLifecycle,
      sessStats && sessStats.loader,
      sessStats,
      gpuPanelSnap && gpuPanelSnap.shaderStreamingStats,
      gpuPanelSnap && gpuPanelSnap.shaderStreaming,
      gpuPanelSnap && gpuPanelSnap.deviceLifecycle,
      gpuPanelSnap,
      hudSnap && hudSnap.gpu,
      hudSnap && hudSnap.telemetry && hudSnap.telemetry.gpu,
      hudSnap,
      window.__playgta6GpuStats,
    ].filter((s) => s && typeof s === 'object');
    const pickInt = (keys) => {
      let best = null;
      for (const src of sources) {
        for (const key of keys) {
          const v = src[key];
          if (typeof v === 'number' && Number.isFinite(v) && v >= 0) {
            const iv = Math.floor(v);
            best = best === null ? iv : Math.max(best, iv);
          }
        }
      }
      return best;
    };
    const pickBool = (keys) => {
      for (const src of sources) {
        for (const key of keys) {
          const v = src[key];
          if (typeof v === 'boolean') return v;
        }
      }
      return null;
    };
    const ghr = {};
    let coalesced = pickInt(['coalescedPresents', 'coalesced_presents']);
    if (coalesced === null) {
      coalesced = pickInt(['coalescedPresentSubmissions', 'coalesced_present_submissions']);
    }
    if (coalesced !== null) ghr.coalescedPresents = coalesced;
    const oversized = pickInt(['oversizedWgslFallbacks', 'oversized_wgsl_fallbacks']);
    if (oversized !== null) ghr.oversizedWgslFallbacks = oversized;
    const lost = pickInt(['deviceLostCount', 'device_lost_count']);
    if (lost !== null) ghr.deviceLostCount = lost;
    const recovered = pickInt(['deviceRecoveredCount', 'device_recovered_count']);
    if (recovered !== null) ghr.deviceRecoveredCount = recovered;
    const probeInFlight = pickBool(['swapchainProbeInFlight', 'swapchain_probe_in_flight']);
    if (probeInFlight !== null) ghr.swapchainProbeInFlight = probeInFlight;
    const rangedActive = pickBool(['rangedPackActive', 'ranged_pack_active']);
    if (rangedActive !== null) ghr.rangedPackActive = rangedActive;
    if (Object.keys(ghr).length > 0) {
      gpuHangRecovery = ghr;
    }
  } catch {}
  let loaderMarks = null;
  try {
    if (window.__playgta6LoaderMarks && typeof window.__playgta6LoaderMarks === 'object') {
      loaderMarks = JSON.parse(JSON.stringify(window.__playgta6LoaderMarks));
    }
  } catch {}
  let bridgeStats = null;
  try {
    const app = window.playgta6App;
    const sessStats = app && app.session && typeof app.session.getStats === 'function' ? app.session.getStats() : null;
    const rawBridge =
      (bootState && bootState.gpu && (bootState.gpu.bridgeStats || bootState.gpu.bridge_stats)) ||
      (diagnostics && (diagnostics.bridgeStats || diagnostics.bridge_stats)) ||
      (sessStats && (sessStats.bridgeStats || sessStats.bridge_stats)) ||
      null;
    if (rawBridge && typeof rawBridge === 'object') {
      bridgeStats = JSON.parse(JSON.stringify(rawBridge));
    }
  } catch {}
  const hudLog = [];
  try {
    const logRoot = document.getElementById('hud-log');
    if (logRoot) {
      for (const child of Array.from(logRoot.children).slice(-60)) {
        hudLog.push(String(child.textContent || '').trim());
      }
    }
  } catch {}
  return {
    href: String(location.href || ''),
    readyState: String(document.readyState || ''),
    capabilities: {
      crossOriginIsolated: self.crossOriginIsolated === true,
      sharedArrayBuffer: typeof SharedArrayBuffer === 'function',
      webgpu: Boolean(typeof navigator !== 'undefined' && 'gpu' in navigator && navigator.gpu),
    },
    bootState,
    diagnostics,
    tracerSummary,
    bootUrlOptions,
    inputScriptState,
    memory,
    audioStats,
    preloaderStats,
    gpuMemory,
    rendererMemory,
    gpuHangRecovery,
    bridgeStats,
    loaderMarks,
    hud: {
      stage: safeText('hud-boot-stage'),
      status: safeText('hud-status'),
      frames: safeText('metric-frames'),
      fps: safeText('metric-fps'),
      gpuErrors: safeText('gpu-validation-errors'),
      modeBadge: safeText('boot-mode-badge'),
      sideModules: safeText('side-module-status'),
      logLines: hudLog,
    },
  };
})()"""

FORCE_SMOKE_JS = r"""(async () => {
  try {
    const app = window.playgta6App;
    if (!app || !app.session) return 'no-app';
    const state = typeof app.session.getState === 'function' ? app.session.getState() : '';
    if (state === 'running_smoke') return 'already-smoke';
    if (typeof app.session.start === 'function') {
      await app.session.start({ preferSmoke: true });
      return 'started-smoke';
    }
    const btn = document.getElementById('btn-smoke-demo');
    if (btn && btn.dataset.active !== 'true') {
      btn.click();
      return 'clicked-smoke';
    }
    return state || 'unknown';
  } catch (err) {
    return 'error:' + String(err && err.message ? err.message : err);
  }
})()"""

FLUSH_PIPELINE_DUMPS_JS = r"""(async () => {
  try {
    const app = window.playgta6App;
    if (app && typeof app.flushPipelineDumps === 'function') {
      await app.flushPipelineDumps();
      return 'flushed-app';
    }
    if (typeof window.__pg6FlushDumps === 'function') {
      await window.__pg6FlushDumps();
      return 'flushed-global';
    }
    return 'periodic-only';
  } catch (err) {
    return 'error:' + String(err && err.message ? err.message : err);
  }
})()"""


@dataclass
class BrowserSessionResult:
    """Raw output of a live (or mocked) browser boot run."""

    ok: bool = True
    exit_code: int = 0
    elapsed_ms: float = 0.0
    status: str = "ok"  # ok | fault | error | timeout
    message: str = ""
    crashed: bool = False
    server_ready: dict[str, Any] = field(default_factory=dict)
    final_probe: dict[str, Any] = field(default_factory=dict)
    console_lines: list[str] = field(default_factory=list)
    page_errors: list[str] = field(default_factory=list)
    presents: list[dict[str, Any]] = field(default_factory=list)
    first_present_ms: float | None = None
    captured_frames: list[str] = field(default_factory=list)
    capture_frames_enabled: bool = False
    capture_frames_dir: str | None = None
    non_black_canvas_frames: int | None = None
    scripted_inputs_sent: int = 0
    cdp_inputs_sent: int = 0
    input_script_presses_sent: int = 0
    input_script_state: dict[str, Any] | None = None
    send_input: bool = False
    input_mode: str = "none"
    dump_pipelines: bool = False
    pipeline_dump: dict[str, Any] | None = None
    mp4_path: str | None = None
    mp4_fps: float | None = None
    mp4_skip_black: bool = False
    hide_hud: bool = False
    hold_until_visible: str | None = None
    warnings: list[str] = field(default_factory=list)
    target_url: str = ""
    input_script: str | None = None
    stream_threshold_mb: float | None = None
    low_ram: bool = False
    wasm_memory_saver: bool = True
    wasm_no_tier_up: bool = False
    wasm_max_committed_code_mb: int | None = None
    chrome_js_flags: list[str] = field(default_factory=list)
    safe_skips: bool = False
    skip_shaders: list[str] = field(default_factory=list)
    boot_options: dict[str, Any] | None = None
    gpu_adapter: str | None = None
    first_visible_frame_s: float | None = None
    black_loading_s: float | None = None
    js_heap_used_mb: float | None = None
    js_heap_total_mb: float | None = None
    audio_ring_attached: bool | None = None
    audio_frames_drained: int | None = None
    audio_guest_frames_drained: int | None = None
    audio_context_state: str | None = None
    audio_output_state: str | None = None
    audio_worklet_sab_attached: bool | None = None
    audio_sample_rate: int | None = None
    playability_state: str | None = None
    m4_milestones: dict[str, float] = field(default_factory=dict)
    opfs_telemetry: dict[str, Any] | None = None
    gpu_memory: dict[str, Any] | None = None
    renderer_memory: dict[str, Any] | None = None
    gpu_hang_recovery: dict[str, Any] | None = None
    present_fps_avg: float | None = None
    fps_steady_avg: float | None = None
    fps_p50_window: float | None = None
    fps_max_window: float | None = None
    windows_ge_30fps_pct: float | None = None
    console_wasm_log: bool = False
    boot_log_lines: list[str] = field(default_factory=list)
    host_memory: dict[str, Any] | None = None
    screenshots: dict[str, Any] | None = None
    screenshot_at: list[str] = field(default_factory=list)
    cpu_profile: dict[str, Any] | None = None
    chrome_trace: dict[str, Any] | None = None
    user_data_dir_persisted: bool = False


def _format_console_event(params: Mapping[str, Any], elapsed_s: float) -> tuple[str, bool]:
    kind = str(params.get("type") or "log")
    parts: list[str] = []
    for arg in params.get("args") or []:
        if not isinstance(arg, Mapping):
            continue
        if "value" in arg and arg["value"] is not None:
            parts.append(str(arg["value"]))
        elif "description" in arg and arg["description"]:
            parts.append(str(arg["description"]))
        elif "type" in arg:
            parts.append(f"<{arg['type']}>")
    text = sanitize_text(" ".join(parts).strip())
    return f"[{elapsed_s:7.2f}s] [console.{kind}] {text}", (kind == "error")


def _format_exception_event(params: Mapping[str, Any], elapsed_s: float) -> str:
    details = params.get("exceptionDetails") or {}
    text = details.get("text") or "Uncaught exception"
    exc_obj = details.get("exception") or {}
    desc = exc_obj.get("description") or exc_obj.get("value") or ""
    msg = f"{text}: {desc}" if desc and str(desc) not in str(text) else str(text)
    return f"[{elapsed_s:7.2f}s] [pageerror] {sanitize_text(msg)}"


def _extract_console_raw_text(params: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for arg in params.get("args") or []:
        if not isinstance(arg, Mapping):
            continue
        if "value" in arg and arg["value"] is not None:
            parts.append(str(arg["value"]))
        elif "description" in arg and arg["description"]:
            parts.append(str(arg["description"]))
        elif "type" in arg:
            parts.append(f"<{arg['type']}>")
    return sanitize_text(" ".join(parts).strip())


def _extract_boot_log_line(
    formatted_line: str,
    raw_text: str,
    elapsed_s: float,
    *,
    is_error: bool = False,
) -> str | None:
    """Select and sanitize lines belonging in `<run>/boot.log` (full `[pg6-boot] ` + errors/GPU/milestones)."""
    if CONSOLE_WASM_LOG_PREFIX in raw_text:
        idx = raw_text.find(CONSOLE_WASM_LOG_PREFIX)
        return f"[{elapsed_s:7.2f}s] {sanitize_text(raw_text[idx:])}"
    if is_error or _BOOT_LOG_RELEVANT_RE.search(raw_text):
        return sanitize_text(formatted_line)
    return None


def build_boot_log_lines(session: BrowserSessionResult) -> list[str]:
    """Assemble sanitized `<run>/boot.log` lines from a live or mocked `BrowserSessionResult`."""
    if session.boot_log_lines:
        return [sanitize_text(line) for line in session.boot_log_lines]
    out: list[str] = []
    seen: set[str] = set()
    for line in session.console_lines:
        clean = sanitize_text(str(line))
        if (
            CONSOLE_WASM_LOG_PREFIX in clean
            or "[console.error]" in clean
            or "[log.error]" in clean
            or "[pageerror]" in clean
            or _BOOT_LOG_RELEVANT_RE.search(clean)
        ):
            out.append(clean)
            seen.add(clean)
    for err in session.page_errors:
        clean_err = sanitize_text(str(err))
        if clean_err and clean_err not in seen:
            out.append(clean_err)
            seen.add(clean_err)
    return out


def _update_chrome_roles_from_cdp(cdp: Any, sampler: Any) -> None:
    """Query CDP `SystemInfo.getProcessInfo` (best-effort) to map Chrome PIDs to roles."""
    if cdp is None or sampler is None or not hasattr(sampler, "update_role_map"):
        return
    try:
        resp = cdp.send("SystemInfo.getProcessInfo", timeout=2.0)
    except (CdpError, TimeoutError, OSError, AttributeError):
        return
    if not isinstance(resp, Mapping):
        return
    proc_info = resp.get("processInfo")
    if not isinstance(proc_info, list):
        return
    role_map: dict[int, str] = {}
    for entry in proc_info:
        if not isinstance(entry, Mapping):
            continue
        pid = entry.get("id")
        ptype = entry.get("type")
        if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 and isinstance(ptype, str) and ptype.strip():
            role_map[pid] = ptype.strip()
    if role_map:
        sampler.update_role_map(role_map)


def _resolve_screenshot_crop_left_px(png_bytes: bytes, *, hide_hud: bool) -> int:
    """Crop the left HUD sidebar (`CANVAS_MIN_X`) when HUD is visible and the image is wider."""
    if hide_hud:
        return 0
    dims = browser_screenshots._read_png_ihdr_dimensions(png_bytes)
    if dims is not None and dims[0] > CANVAS_MIN_X:
        return CANVAS_MIN_X
    return 0


def _collect_live_milestones(
    probe: Mapping[str, Any] | None,
    *,
    present_count: int = 0,
    console_lines: Sequence[str] = (),
) -> set[str]:
    """Collect milestone names currently reached for live `ScreenshotSchedule` and `boot.log` markers."""
    reached: set[str] = set()
    if present_count > 0:
        reached.add("FIRST_PRESENT")
    if isinstance(probe, Mapping):
        tracer = probe.get("tracerSummary")
        if isinstance(tracer, Mapping):
            raw_ms = tracer.get("milestones")
            if isinstance(raw_ms, list):
                for item in raw_ms:
                    if isinstance(item, Mapping) and item.get("reached") is True:
                        name = item.get("milestone")
                        if isinstance(name, str) and name.strip():
                            reached.add(name.strip().upper())
        boot_state = probe.get("bootState") if isinstance(probe.get("bootState"), Mapping) else {}
        boot_gpu = boot_state.get("gpu") if isinstance(boot_state.get("gpu"), Mapping) else {}
        diag = probe.get("diagnostics") if isinstance(probe.get("diagnostics"), Mapping) else {}
        for container in (boot_state, boot_gpu, diag):
            for fvf_key in ("firstVisibleFrameMs", "first_visible_frame_ms", "firstVisibleFrameS", "first_visible_frame_s"):
                val = container.get(fvf_key)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) >= 0.0:
                    reached.add("FIRST_VISIBLE_FRAME")
            for m4_key in ("m4Milestones", "m4_milestones"):
                m4 = container.get(m4_key)
                if isinstance(m4, Mapping):
                    for mk, mv in m4.items():
                        if mv is not None and mv is not False and isinstance(mk, str) and mk.strip():
                            reached.add(mk.strip().upper())
            ps = sanitize_playability_state(container.get("playabilityState") or container.get("playability_state"))
            if ps and ps != "BOOTING":
                reached.add(ps)
    if console_lines:
        m4_from_console, console_playability = extract_m4_milestones_from_console_lines(console_lines)
        for mk in m4_from_console:
            reached.add(mk)
        if console_playability and console_playability != "BOOTING":
            reached.add(console_playability)
    return reached


def _enrich_runtime_diagnostics_probe(
    probe: Mapping[str, Any] | None,
    *,
    session: BrowserSessionResult | None = None,
) -> Mapping[str, Any] | None:
    """Surface nested `pipelineDiagnostics` / `bridgeStats` / `renderStateStats` GPU fields for `browser_boot_diagnostics`."""
    if not isinstance(probe, Mapping):
        return probe
    boot_state = probe.get("bootState") if isinstance(probe.get("bootState"), Mapping) else {}
    boot_gpu = boot_state.get("gpu") if isinstance(boot_state.get("gpu"), Mapping) else {}
    diag = probe.get("diagnostics") if isinstance(probe.get("diagnostics"), Mapping) else {}
    diag_gpu = diag.get("gpu") if isinstance(diag.get("gpu"), Mapping) else {}

    nested_sources: list[Mapping[str, Any]] = []
    for container in (boot_gpu, boot_state, diag_gpu, diag, probe):
        for key in ("pipelineDiagnostics", "bridgeStats", "bridge_stats", "renderStateStats"):
            sub = container.get(key)
            if isinstance(sub, Mapping):
                nested_sources.append(sub)

    surfaced: dict[str, Any] = {}
    for src in nested_sources:
        for gpu_key in _RUNTIME_DIAG_GPU_KEYS:
            if gpu_key not in surfaced and gpu_key in src and src[gpu_key] is not None:
                surfaced[gpu_key] = src[gpu_key]

    extra_logs: dict[str, Any] = {}
    if session is not None:
        if session.boot_log_lines and "boot_log" not in probe and "bootLog" not in probe:
            extra_logs["boot_log"] = list(session.boot_log_lines)
        if session.page_errors and "page_errors" not in probe and "pageErrors" not in probe:
            extra_logs["page_errors"] = list(session.page_errors)
        if session.console_lines and "console_lines" not in probe and "consoleLines" not in probe:
            extra_logs["console_lines"] = list(session.console_lines)

    if not surfaced and not extra_logs:
        return probe

    enriched = dict(probe)
    if surfaced:
        existing_gpu = enriched.get("gpu")
        merged_gpu = dict(existing_gpu) if isinstance(existing_gpu, Mapping) else {}
        for k, v in surfaced.items():
            merged_gpu.setdefault(k, v)
        enriched["gpu"] = merged_gpu
    for k, v in extra_logs.items():
        enriched[k] = v
    return enriched


def _extract_present_count(probe: Mapping[str, Any]) -> int:
    candidates: list[int] = []
    boot_state = probe.get("bootState")
    if isinstance(boot_state, Mapping):
        for key in ("presentCount",):
            val = boot_state.get(key)
            if isinstance(val, (int, float)) and val >= 0:
                candidates.append(int(val))
        gpu = boot_state.get("gpu")
        if isinstance(gpu, Mapping) and isinstance(gpu.get("presentCount"), (int, float)):
            candidates.append(int(gpu["presentCount"]))
    diag = probe.get("diagnostics")
    if isinstance(diag, Mapping) and isinstance(diag.get("framesPresented"), (int, float)):
        candidates.append(int(diag["framesPresented"]))
    hud = probe.get("hud")
    if isinstance(hud, Mapping) and isinstance(hud.get("frames"), str) and hud["frames"].isdigit():
        candidates.append(int(hud["frames"]))
    return max(candidates) if candidates else 0


def _classify_session_fault(session: BrowserSessionResult) -> None:
    """Mark fatal traps seen in the final probe as failed sessions."""
    probe = session.final_probe or {}
    tracer = probe.get("tracerSummary")
    trap = tracer.get("lastTrap") if isinstance(tracer, Mapping) else None
    if isinstance(trap, Mapping) and trap.get("fatal") is True:
        session.status = "fault"
        session.ok = False
        session.exit_code = 1
        session.message = sanitize_text(str(trap.get("message") or trap.get("kind") or "fatal trap"))
        return
    if session.status == "fault":
        session.ok = False
        session.exit_code = 1
        return


def _classify_smoke_session(session: BrowserSessionResult) -> None:
    """Fail an otherwise successful synthetic smoke run that never started cleanly."""
    _classify_session_fault(session)
    if not session.ok or session.status != "ok":
        return
    if session.page_errors:
        session.message = f"Synthetic smoke encountered {len(session.page_errors)} page error(s)"
    elif not session.presents and _extract_present_count(session.final_probe or {}) == 0:
        session.message = "Synthetic smoke produced no presents"
    else:
        return
    session.ok = False
    session.status = "error"
    session.exit_code = 1


def _extract_non_negative_int(*candidates: Any) -> int:
    for val in candidates:
        if isinstance(val, bool) or val is None:
            continue
        if isinstance(val, (int, float)) and math.isfinite(val) and val >= 0:
            return int(val)
    return 0


def _extract_gpu_counts(probe: Mapping[str, Any]) -> dict[str, int]:
    boot_state = probe.get("bootState") if isinstance(probe.get("bootState"), Mapping) else {}
    gpu = boot_state.get("gpu") if isinstance(boot_state.get("gpu"), Mapping) else {}
    diag = probe.get("diagnostics") if isinstance(probe.get("diagnostics"), Mapping) else {}
    return {
        "realPackDrawCount": _extract_non_negative_int(
            gpu.get("realPackDrawCount"),
            boot_state.get("realPackDrawCount"),
        ),
        "fallbackDrawCount": _extract_non_negative_int(
            gpu.get("fallbackDrawCount"),
            boot_state.get("fallbackDrawCount"),
        ),
        "unboundBindGroupCount": _extract_non_negative_int(
            gpu.get("unboundBindGroupCount"),
            boot_state.get("unboundBindGroupCount"),
        ),
        "skippedDrawCount": _extract_non_negative_int(
            gpu.get("skippedDrawCount"),
            boot_state.get("skippedDrawCount"),
        ),
        "validationErrorCount": _extract_non_negative_int(
            gpu.get("validationErrorCount"),
            boot_state.get("validationErrorCount"),
            diag.get("validationErrorCount"),
        ),
    }


def _extract_input_script(
    probe: Mapping[str, Any],
    fallback_input_script: str | None = None,
) -> str | None:
    """Extract and sanitize active input-script preset from probe or CLI fallback."""
    candidates: list[Any] = []
    script_state = probe.get("inputScriptState")
    if isinstance(script_state, Mapping) and script_state.get("active") is not False:
        candidates.append(script_state.get("preset"))
        candidates.append(script_state.get("activePreset"))
        candidates.append(script_state.get("name"))
    boot_url_opts = probe.get("bootUrlOptions")
    if isinstance(boot_url_opts, Mapping):
        candidates.append(boot_url_opts.get("inputScript"))
    boot_state = probe.get("bootState")
    if isinstance(boot_state, Mapping):
        candidates.append(boot_state.get("inputScript"))
    diag = probe.get("diagnostics")
    if isinstance(diag, Mapping):
        candidates.append(diag.get("inputScript"))
    href = probe.get("href")
    if isinstance(href, str) and "?" in href:
        parsed = urlsplit(href)
        for key, value in parse_qsl(parsed.query, keep_blank_values=False):
            if key.lower() == "inputscript":
                candidates.append(value)
    candidates.append(fallback_input_script)
    for raw in candidates:
        cleaned = sanitize_input_script_preset(raw)
        if cleaned is not None:
            return cleaned
    return None


def _extract_input_script_state(probe: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Extract sanitized browser-side `InputBridge.getScriptState()` telemetry from a probe."""
    if not isinstance(probe, Mapping):
        return None
    raw = probe.get("inputScriptState")
    if not isinstance(raw, Mapping):
        return None
    out: dict[str, Any] = {}
    active = _sanitize_optional_bool(raw.get("active"))
    if active is not None:
        out["active"] = active
    preset = sanitize_input_script_preset(raw.get("preset") or raw.get("activePreset") or raw.get("name"))
    if preset is not None:
        out["preset"] = preset
    presses = _sanitize_optional_non_negative_int(raw.get("scriptedPressesSent"))
    press_count = _sanitize_optional_non_negative_int(raw.get("pressCount"))
    if presses is None and press_count is not None:
        presses = press_count
    if presses is not None:
        out["scriptedPressesSent"] = presses
    if press_count is not None:
        out["pressCount"] = press_count
    elapsed_ms = _sanitize_non_negative_float(
        raw.get("elapsedScriptMs") if raw.get("elapsedScriptMs") is not None else raw.get("elapsedMs"),
        digits=2,
    )
    if elapsed_ms is not None:
        out["elapsedScriptMs"] = elapsed_ms
    last_btn = raw.get("lastScriptedButton")
    if isinstance(last_btn, str):
        clean_btn = sanitize_text(last_btn).strip()[:48]
        if clean_btn:
            out["lastScriptedButton"] = clean_btn
    return out or None


def _extract_scripted_input_diagnostics(
    session: BrowserSessionResult,
    probe: Mapping[str, Any] | None = None,
    *,
    input_script: str | None = None,
) -> dict[str, Any]:
    """Reconcile CDP Enter inputs and browser-side `InputBridge` scripted presses."""
    probe_map = probe if isinstance(probe, Mapping) else (
        session.final_probe if isinstance(session.final_probe, Mapping) else {}
    )
    probe_state = _extract_input_script_state(probe_map)
    state: dict[str, Any] | None = dict(session.input_script_state) if isinstance(session.input_script_state, Mapping) else None
    if probe_state is not None:
        if state is None:
            state = dict(probe_state)
        else:
            prev_presses = _sanitize_optional_non_negative_int(state.get("scriptedPressesSent")) or 0
            new_presses = _sanitize_optional_non_negative_int(probe_state.get("scriptedPressesSent")) or 0
            merged = dict(state)
            merged.update(probe_state)
            if max(prev_presses, new_presses) > 0:
                merged["scriptedPressesSent"] = max(prev_presses, new_presses)
            state = merged

    cdp_sent = max(0, int(session.cdp_inputs_sent or 0))
    probe_presses = 0
    if isinstance(state, Mapping):
        probe_presses = max(
            _sanitize_optional_non_negative_int(state.get("scriptedPressesSent")) or 0,
            _sanitize_optional_non_negative_int(state.get("pressCount")) or 0,
        )
    bridge_presses = max(0, int(session.input_script_presses_sent or 0), probe_presses)
    # Preserve direct session.scripted_inputs_sent overrides from unit tests / mocks.
    total_sent = max(int(session.scripted_inputs_sent or 0), cdp_sent + bridge_presses)

    effective_script = input_script or (state.get("preset") if isinstance(state, Mapping) else None) or session.input_script
    if effective_script is not None:
        input_mode = "input-script"
    elif session.input_mode in ("cdp-enter", "input-script"):
        input_mode = session.input_mode
    elif cdp_sent > 0 or session.send_input:
        input_mode = "cdp-enter"
    else:
        input_mode = "none"

    send_input = bool(session.send_input or effective_script is not None or cdp_sent > 0 or total_sent > 0)
    return {
        "send_input": send_input,
        "input_mode": input_mode,
        "scripted_inputs_sent": total_sent,
        "cdp_inputs_sent": cdp_sent,
        "input_script_presses_sent": bridge_presses,
        "input_script_state": state,
    }


def summarize_pipeline_dump_dir(dump_dir: Path | None, repo_root: Path) -> dict[str, Any] | None:
    """Summarize captured pipeline dump files in `dump_dir` (counts & bytes only, zero shader payloads)."""
    if dump_dir is None:
        return None
    total_files = 0
    total_bytes = 0
    native_bin_files = 0
    native_meta_files = 0
    dxil_files = 0
    has_manifest = False
    manifest_stats: dict[str, int] = {}

    if dump_dir.is_dir():
        for root, _dirs, filenames in os.walk(dump_dir):
            root_path = Path(root)
            for fname in filenames:
                if fname.endswith(".tmp"):
                    continue
                fpath = root_path / fname
                try:
                    st = fpath.stat()
                except OSError:
                    continue
                if not fpath.is_file():
                    continue
                total_files += 1
                total_bytes += int(st.st_size)
                rel_parts = fpath.relative_to(dump_dir).parts
                lower_name = fname.lower()
                if len(rel_parts) >= 2 and rel_parts[0].lower() == "native":
                    if lower_name.endswith(".bin"):
                        native_bin_files += 1
                    elif lower_name.endswith(".meta"):
                        native_meta_files += 1
                elif len(rel_parts) >= 2 and rel_parts[0].lower() == "dxil" and lower_name.endswith(".dxbc"):
                    dxil_files += 1
                elif rel_parts == ("manifest.json",):
                    has_manifest = True
                    try:
                        parsed = json.loads(fpath.read_text(encoding="utf-8", errors="replace"))
                        if isinstance(parsed, Mapping):
                            for src_key, dst_key in (
                                ("pipelines", "manifest_pipelines"),
                                ("compute_pipelines", "manifest_compute_pipelines"),
                                ("native_stages", "manifest_native_stages"),
                                ("dxil", "manifest_dxil"),
                            ):
                                val = parsed.get(src_key)
                                if isinstance(val, list):
                                    manifest_stats[dst_key] = len(val)
                    except (OSError, json.JSONDecodeError):
                        pass

    out: dict[str, Any] = {
        "enabled": True,
        "dir": repo_relative_label(dump_dir, repo_root),
        "files": total_files,
        "bytes": total_bytes,
        "native_bin_files": native_bin_files,
        "native_meta_files": native_meta_files,
        "dxil_files": dxil_files,
        "has_manifest": has_manifest,
    }
    out.update(manifest_stats)
    return sanitize_value(out)


def sanitize_gpu_adapter(raw: Any) -> str | None:
    """Sanitize a WebGPU adapter string to lowercase safe vendor/arch tokens (max 96 chars, no host paths)."""
    if not isinstance(raw, str):
        return None
    lines = raw.splitlines()
    first_line = lines[0] if lines else ""
    if not first_line.strip():
        return None
    cleaned = sanitize_text(first_line)
    cleaned = re.sub(r"<(?:path|user)>", " ", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.lower()
    segments: list[str] = []
    for raw_seg in cleaned.split("/"):
        seg = re.sub(r"\.\.+", " ", raw_seg)
        seg = re.sub(r"[^a-z0-9._+\- ]+", " ", seg)
        seg = re.sub(r"\s+", " ", seg).strip(" ._-+")
        if seg and re.search(r"[a-z0-9]", seg):
            segments.append(seg)
    if not segments:
        return None
    joined = " / ".join(segments)
    if len(joined) > MAX_GPU_ADAPTER_LEN:
        joined = joined[:MAX_GPU_ADAPTER_LEN].rstrip(" /._-+")
    return joined or None


def extract_gpu_adapter_from_line(line: Any) -> str | None:
    """Extract and sanitize a WebGPU adapter string from one console/log line."""
    if not isinstance(line, str):
        return None
    match = _WGPU_ADAPTER_LOG_RE.search(line)
    if match is None:
        return None
    return sanitize_gpu_adapter(match.group(1))


def extract_gpu_adapter_from_console_lines(lines: Sequence[str] | None) -> str | None:
    """Scan console log lines for `[wgpu_worker] WebGPU adapter: ...` and return the latest sanitized value."""
    if not lines:
        return None
    detected: str | None = None
    for line in lines:
        parsed = extract_gpu_adapter_from_line(line)
        if parsed is not None:
            detected = parsed
    return detected


def _extract_gpu_adapter(
    session: BrowserSessionResult,
    probe: Mapping[str, Any] | None = None,
) -> str | None:
    """Resolve sanitized `gpu_adapter` from session, console logs, or probe telemetry."""
    direct = sanitize_gpu_adapter(session.gpu_adapter)
    if direct is not None:
        return direct
    from_console = extract_gpu_adapter_from_console_lines(session.console_lines)
    if from_console is not None:
        return from_console
    probe_map = probe if isinstance(probe, Mapping) else (
        session.final_probe if isinstance(session.final_probe, Mapping) else {}
    )
    hud = probe_map.get("hud")
    if isinstance(hud, Mapping):
        hud_lines = hud.get("logLines")
        if isinstance(hud_lines, list):
            from_hud = extract_gpu_adapter_from_console_lines([str(x) for x in hud_lines])
            if from_hud is not None:
                return from_hud
    boot_state = probe_map.get("bootState")
    if isinstance(boot_state, Mapping):
        gpu = boot_state.get("gpu")
        if isinstance(gpu, Mapping):
            for key in ("adapter", "gpuAdapter", "gpu_adapter"):
                val = sanitize_gpu_adapter(gpu.get(key))
                if val is not None:
                    return val
    diag = probe_map.get("diagnostics")
    if isinstance(diag, Mapping):
        for key in ("gpuAdapter", "gpu_adapter"):
            val = sanitize_gpu_adapter(diag.get(key))
            if val is not None:
                return val
    return None


def _sanitize_non_negative_float(value: Any, *, digits: int | None = None) -> float | None:
    """Return a finite non-negative float (optionally rounded), rejecting bools/strings/NaN/Inf."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        return None
    if digits is not None:
        fval = round(fval, digits)
    return 0.0 if fval == 0.0 else fval


def _sanitize_optional_non_negative_int(value: Any) -> int | None:
    """Return a finite non-negative integer, rejecting bools/strings/NaN/Inf/negatives."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        if math.isfinite(value) and value >= 0.0 and value.is_integer():
            return int(value)
        return None
    return None


def _sanitize_optional_bool(value: Any) -> bool | None:
    """Return a boolean only when the input is an actual bool."""
    return value if isinstance(value, bool) else None


def sanitize_js_heap_mb_from_bytes(raw_bytes: Any) -> float | None:
    """Convert non-negative finite JS heap byte counts into MiB rounded to 1 decimal place."""
    val = _sanitize_non_negative_float(raw_bytes)
    if val is None:
        return None
    mb = round(val / (1024.0 * 1024.0), 1)
    return 0.0 if mb == 0.0 else mb


def extract_js_heap_mb_from_probe(probe: Mapping[str, Any] | None) -> tuple[float | None, float | None]:
    """Extract sanitized `(js_heap_used_mb, js_heap_total_mb)` from a browser telemetry probe."""
    if not isinstance(probe, Mapping):
        return None, None
    used_mb: float | None = None
    total_mb: float | None = None

    boot_state = probe.get("bootState") if isinstance(probe.get("bootState"), Mapping) else {}
    diag = probe.get("diagnostics") if isinstance(probe.get("diagnostics"), Mapping) else {}
    memory_sources: list[Mapping[str, Any]] = []
    for candidate in (
        probe.get("memory"),
        boot_state.get("memory"),
        diag.get("memory"),
        probe,
        boot_state,
        diag,
    ):
        if isinstance(candidate, Mapping):
            memory_sources.append(candidate)

    for src in memory_sources:
        if used_mb is None:
            for key in ("js_heap_used_mb", "jsHeapUsedMb"):
                val = _sanitize_non_negative_float(src.get(key), digits=1)
                if val is not None:
                    used_mb = val
                    break
        if used_mb is None:
            for key in ("usedJSHeapSize", "used_js_heap_size"):
                val = sanitize_js_heap_mb_from_bytes(src.get(key))
                if val is not None:
                    used_mb = val
                    break
        if total_mb is None:
            for key in ("js_heap_total_mb", "jsHeapTotalMb"):
                val = _sanitize_non_negative_float(src.get(key), digits=1)
                if val is not None:
                    total_mb = val
                    break
        if total_mb is None:
            for key in ("totalJSHeapSize", "total_js_heap_size"):
                val = sanitize_js_heap_mb_from_bytes(src.get(key))
                if val is not None:
                    total_mb = val
                    break
        if used_mb is not None and total_mb is not None:
            break
    return used_mb, total_mb


def _extract_js_heap_mb(
    session: BrowserSessionResult,
    probe: Mapping[str, Any] | None = None,
) -> tuple[float | None, float | None]:
    """Resolve sanitized `(js_heap_used_mb, js_heap_total_mb)` from session or telemetry probe."""
    used_mb = _sanitize_non_negative_float(session.js_heap_used_mb, digits=1)
    total_mb = _sanitize_non_negative_float(session.js_heap_total_mb, digits=1)
    if used_mb is not None and total_mb is not None:
        return used_mb, total_mb
    probe_map = probe if isinstance(probe, Mapping) else (
        session.final_probe if isinstance(session.final_probe, Mapping) else {}
    )
    p_used, p_total = extract_js_heap_mb_from_probe(probe_map)
    return (
        used_mb if used_mb is not None else p_used,
        total_mb if total_mb is not None else p_total,
    )


def extract_visible_frame_timing_from_console_lines(
    lines: Sequence[str] | None,
) -> tuple[float | None, float | None]:
    """Scan console/HUD log lines for `FIRST_VISIBLE_FRAME` and `black_loading` timing in seconds."""
    if not lines:
        return None, None
    first_visible_s: float | None = None
    black_loading_s: float | None = None
    for raw_line in lines:
        if not isinstance(raw_line, str):
            continue
        if first_visible_s is None:
            m_ms = _FIRST_VISIBLE_FRAME_MS_RE.search(raw_line)
            if m_ms is not None:
                val = _sanitize_non_negative_float(float(m_ms.group(1)) / 1000.0, digits=3)
                if val is not None:
                    first_visible_s = val
        if first_visible_s is None:
            m_s = _FIRST_VISIBLE_FRAME_S_RE.search(raw_line)
            if m_s is not None:
                val = _sanitize_non_negative_float(float(m_s.group(1)), digits=3)
                if val is not None:
                    first_visible_s = val
        if first_visible_s is None:
            m_at = _MILESTONE_FIRST_VISIBLE_AT_RE.search(raw_line)
            if m_at is not None:
                raw_num = float(m_at.group(1))
                unit = m_at.group(2).lower()
                secs = raw_num / 1000.0 if unit == "ms" else raw_num
                val = _sanitize_non_negative_float(secs, digits=3)
                if val is not None:
                    first_visible_s = val
        if first_visible_s is None and _FIRST_VISIBLE_FRAME_LOG_RE.search(raw_line):
            m_prefix = _LOG_ELAPSED_PREFIX_RE.search(raw_line)
            if m_prefix is not None:
                val = _sanitize_non_negative_float(float(m_prefix.group(1)), digits=3)
                if val is not None:
                    first_visible_s = val
        if black_loading_s is None:
            m_bl_ms = _BLACK_LOADING_MS_RE.search(raw_line)
            if m_bl_ms is not None:
                val = _sanitize_non_negative_float(float(m_bl_ms.group(1)) / 1000.0, digits=3)
                if val is not None:
                    black_loading_s = val
        if black_loading_s is None:
            m_bl_s = _BLACK_LOADING_S_RE.search(raw_line)
            if m_bl_s is not None:
                val = _sanitize_non_negative_float(float(m_bl_s.group(1)), digits=3)
                if val is not None:
                    black_loading_s = val
        if first_visible_s is not None and black_loading_s is not None:
            break
    return first_visible_s, black_loading_s


def _extract_visible_frame_timing(
    session: BrowserSessionResult,
    probe: Mapping[str, Any] | None = None,
) -> tuple[float | None, float | None]:
    """Resolve `(first_visible_frame_s, black_loading_s)` from session, probe telemetry, or logs."""
    first_visible_ms: float | None = None
    black_loading_ms: float | None = None

    direct_fvf_s = _sanitize_non_negative_float(session.first_visible_frame_s, digits=3)
    if direct_fvf_s is not None:
        first_visible_ms = direct_fvf_s * 1000.0
    direct_bl_s = _sanitize_non_negative_float(session.black_loading_s, digits=3)
    if direct_bl_s is not None:
        black_loading_ms = direct_bl_s * 1000.0

    probe_map = probe if isinstance(probe, Mapping) else (
        session.final_probe if isinstance(session.final_probe, Mapping) else {}
    )
    boot_state = probe_map.get("bootState") if isinstance(probe_map.get("bootState"), Mapping) else {}
    gpu = boot_state.get("gpu") if isinstance(boot_state.get("gpu"), Mapping) else {}
    diag = probe_map.get("diagnostics") if isinstance(probe_map.get("diagnostics"), Mapping) else {}
    tracer = probe_map.get("tracerSummary") if isinstance(probe_map.get("tracerSummary"), Mapping) else {}

    timing_sources = (gpu, boot_state, diag, tracer, probe_map)
    for src in timing_sources:
        if first_visible_ms is None:
            for key in ("firstVisibleFrameMs", "first_visible_frame_ms"):
                val = _sanitize_non_negative_float(src.get(key))
                if val is not None:
                    first_visible_ms = val
                    break
        if first_visible_ms is None:
            for key in ("firstVisibleFrameS", "first_visible_frame_s"):
                val = _sanitize_non_negative_float(src.get(key))
                if val is not None:
                    first_visible_ms = val * 1000.0
                    break
        if black_loading_ms is None:
            for key in ("blackLoadingMs", "black_loading_ms"):
                val = _sanitize_non_negative_float(src.get(key))
                if val is not None:
                    black_loading_ms = val
                    break
        if black_loading_ms is None:
            for key in ("blackLoadingS", "black_loading_s"):
                val = _sanitize_non_negative_float(src.get(key))
                if val is not None:
                    black_loading_ms = val * 1000.0
                    break

    first_present_ms: float | None = None
    for src in timing_sources:
        for key in ("firstPresentMs", "first_present_ms"):
            val = _sanitize_non_negative_float(src.get(key))
            if val is not None:
                first_present_ms = val
                break
        if first_present_ms is not None:
            break

    raw_milestones = tracer.get("milestones")
    if isinstance(raw_milestones, list):
        for m in raw_milestones:
            if not isinstance(m, Mapping):
                continue
            if "reached" in m and m.get("reached") is not True:
                continue
            name = m.get("milestone")
            elapsed = _sanitize_non_negative_float(
                m.get("elapsedMs") if "elapsedMs" in m else m.get("elapsed_ms")
            )
            if elapsed is None:
                continue
            if name == "FIRST_VISIBLE_FRAME" and first_visible_ms is None:
                first_visible_ms = elapsed
            elif name == "FIRST_PRESENT" and first_present_ms is None:
                first_present_ms = elapsed

    if first_visible_ms is None or black_loading_ms is None:
        log_fvf_s, log_bl_s = extract_visible_frame_timing_from_console_lines(session.console_lines)
        if first_visible_ms is None and log_fvf_s is not None:
            first_visible_ms = log_fvf_s * 1000.0
        if black_loading_ms is None and log_bl_s is not None:
            black_loading_ms = log_bl_s * 1000.0

    if first_visible_ms is None or black_loading_ms is None:
        hud = probe_map.get("hud")
        if isinstance(hud, Mapping) and isinstance(hud.get("logLines"), list):
            hud_fvf_s, hud_bl_s = extract_visible_frame_timing_from_console_lines(
                [str(x) for x in hud["logLines"]]
            )
            if first_visible_ms is None and hud_fvf_s is not None:
                first_visible_ms = hud_fvf_s * 1000.0
            if black_loading_ms is None and hud_bl_s is not None:
                black_loading_ms = hud_bl_s * 1000.0

    if first_present_ms is None:
        first_present_ms = _sanitize_non_negative_float(session.first_present_ms)

    if black_loading_ms is None and first_visible_ms is not None and first_present_ms is not None:
        if first_visible_ms >= first_present_ms:
            black_loading_ms = first_visible_ms - first_present_ms

    first_visible_s = (
        direct_fvf_s
        if direct_fvf_s is not None
        else (
            _sanitize_non_negative_float(first_visible_ms / 1000.0, digits=3)
            if first_visible_ms is not None
            else None
        )
    )
    black_loading_s = (
        direct_bl_s
        if direct_bl_s is not None
        else (
            _sanitize_non_negative_float(black_loading_ms / 1000.0, digits=3)
            if black_loading_ms is not None
            else None
        )
    )
    return first_visible_s, black_loading_s


def extract_audio_ring_summary_from_console_lines(
    lines: Sequence[str] | None,
) -> tuple[bool | None, int | None]:
    """Scan console/HUD log lines for `#1028` guest audio PCM ring attachment and drained frame counts."""
    if not lines:
        return None, None
    attached: bool | None = None
    frames_drained: int | None = None
    for raw_line in lines:
        if not isinstance(raw_line, str):
            continue
        kv_att = _AUDIO_RING_ATTACHED_KV_RE.search(raw_line)
        if kv_att is not None:
            token = kv_att.group(1).lower()
            attached = token in ("true", "yes", "1")
        elif _AUDIO_RING_DETACHED_EVENT_RE.search(raw_line):
            attached = False
        elif _AUDIO_RING_ATTACHED_EVENT_RE.search(raw_line) and not _AUDIO_RING_ATTACH_FAIL_RE.search(raw_line):
            attached = True

        line_drained: list[int] = []
        kv_guest = _AUDIO_GUEST_FRAMES_DRAINED_KV_RE.search(raw_line)
        if kv_guest is not None:
            line_drained.append(int(kv_guest.group(1)))
        if _AUDIO_RING_CONTEXT_RE.search(raw_line) or _AUDIO_LOG_CONTEXT_RE.search(raw_line):
            kv_gen = _AUDIO_GENERIC_FRAMES_DRAINED_KV_RE.search(raw_line)
            if kv_gen is not None:
                line_drained.append(int(kv_gen.group(1)))
        if line_drained:
            frames_drained = max(line_drained)
    return attached, frames_drained


def _extract_audio_ring_summary(
    session: BrowserSessionResult,
    probe: Mapping[str, Any] | None = None,
) -> tuple[bool | None, int | None]:
    """Resolve `#1028` `(audio_ring_attached, audio_frames_drained)` from session, probe, or logs."""
    attached = _sanitize_optional_bool(session.audio_ring_attached)
    frames_drained = _sanitize_optional_non_negative_int(session.audio_frames_drained)
    if attached is not None and frames_drained is not None:
        return attached, frames_drained

    probe_map = probe if isinstance(probe, Mapping) else (
        session.final_probe if isinstance(session.final_probe, Mapping) else {}
    )
    raw_boot = probe_map.get("bootState")
    if not isinstance(raw_boot, Mapping):
        raw_boot = probe_map.get("boot_state")
    boot_state = raw_boot if isinstance(raw_boot, Mapping) else {}
    diag = probe_map.get("diagnostics") if isinstance(probe_map.get("diagnostics"), Mapping) else {}

    audio_sources: list[Mapping[str, Any]] = []
    for candidate in (
        boot_state,
        diag,
        boot_state.get("audio"),
        diag.get("audio"),
        probe_map.get("audioStats"),
        probe_map.get("audio"),
    ):
        if isinstance(candidate, Mapping):
            audio_sources.append(candidate)

    if attached is None:
        attached_vals: list[bool] = []
        for src in audio_sources:
            for key in (
                "audio_ring_attached",
                "audioRingAttached",
                "guestRingAttached",
                "guest_ring_attached",
                "pcmRingAttached",
                "ringAttached",
            ):
                val = _sanitize_optional_bool(src.get(key))
                if val is not None:
                    attached_vals.append(val)
                    break
        if attached_vals:
            attached = any(attached_vals)

    if frames_drained is None:
        drained_vals: list[int] = []
        for src in audio_sources:
            for key in (
                "audio_frames_drained",
                "audioFramesDrained",
                "guestFramesDrained",
                "guest_frames_drained",
                "guestDrainedFrames",
                "framesDrained",
                "frames_drained",
            ):
                val = _sanitize_optional_non_negative_int(src.get(key))
                if val is not None:
                    drained_vals.append(val)
                    break
        if drained_vals:
            frames_drained = max(drained_vals)

    if attached is None or frames_drained is None:
        log_att, log_drained = extract_audio_ring_summary_from_console_lines(session.console_lines)
        if attached is None:
            attached = log_att
        if frames_drained is None:
            frames_drained = log_drained

    if attached is None or frames_drained is None:
        hud = probe_map.get("hud")
        if isinstance(hud, Mapping) and isinstance(hud.get("logLines"), list):
            hud_att, hud_drained = extract_audio_ring_summary_from_console_lines(
                [str(x) for x in hud["logLines"]]
            )
            if attached is None:
                attached = hud_att
            if frames_drained is None:
                frames_drained = hud_drained

    return attached, frames_drained


def compute_present_fps_avg(
    presents: Sequence[Mapping[str, Any]] | None,
    *,
    present_count: int | None = None,
    first_present_ms: float | None = None,
) -> float | None:
    """Compute average presents/sec from FIRST_PRESENT to last present wall time.

    Returns ``None`` when fewer than 2 presents were observed, when no valid last
    present wall timestamp exists, or when the elapsed duration is <= 0 ms.
    """
    walls: list[float] = []
    if presents:
        for sample in presents:
            if isinstance(sample, Mapping):
                wall_ms = _sanitize_non_negative_float(sample.get("wall_ms"))
                if wall_ms is not None:
                    walls.append(wall_ms)

    clean_count = _sanitize_optional_non_negative_int(present_count)
    total_presents = max(clean_count, len(walls)) if clean_count is not None else len(walls)
    if total_presents < 2 or not walls:
        return None

    start_ms = _sanitize_non_negative_float(first_present_ms)
    if start_ms is None:
        start_ms = walls[0]
    end_ms = walls[-1]
    delta_ms = end_ms - start_ms
    if not math.isfinite(delta_ms) or delta_ms <= 0.0:
        return None

    fps = (float(total_presents) - 1.0) * 1000.0 / delta_ms
    return _sanitize_non_negative_float(fps, digits=2)


def _extract_present_fps_avg(
    session: BrowserSessionResult,
    probe: Mapping[str, Any] | None = None,
) -> float | None:
    """Resolve `present_fps_avg` from session override or recorded present timestamps."""
    direct = _sanitize_non_negative_float(session.present_fps_avg, digits=2)
    if direct is not None:
        return direct
    probe_map = probe if isinstance(probe, Mapping) else (
        session.final_probe if isinstance(session.final_probe, Mapping) else {}
    )
    present_count = max(len(session.presents), _extract_present_count(probe_map))
    return compute_present_fps_avg(
        session.presents,
        present_count=present_count,
        first_present_ms=session.first_present_ms,
    )


def compute_rolling_fps_stats(
    presents: Sequence[Mapping[str, Any]] | None,
    *,
    present_count: int | None = None,
    window_ms: float = DEFAULT_FPS_WINDOW_MS,
    ramp_fraction: float = DEFAULT_FPS_RAMP_FRACTION,
    max_ramp_ms: float = DEFAULT_FPS_MAX_RAMP_MS,
) -> dict[str, float | None]:
    """Compute rolling-window and steady-state FPS stats from `presents` samples.

    Returns a dict with:
      - `fps_steady_avg`: average presents/sec excluding the initial ramp
        (`min(max_ramp_ms, total_span_ms * ramp_fraction)` from the first sample).
      - `fps_p50_window`: median rolling-window FPS.
      - `fps_max_window`: maximum rolling-window FPS.
      - `windows_ge_30fps_pct`: percentage (0.0..100.0) of rolling windows at >= 30.0 FPS.
    """
    empty: dict[str, float | None] = {
        "fps_steady_avg": None,
        "fps_p50_window": None,
        "fps_max_window": None,
        "windows_ge_30fps_pct": None,
    }
    if not presents or not math.isfinite(window_ms) or window_ms <= 0.0:
        return empty

    raw_samples: list[tuple[float, int | None]] = []
    for sample in presents:
        if not isinstance(sample, Mapping):
            continue
        wall_ms = _sanitize_non_negative_float(sample.get("wall_ms"))
        if wall_ms is None:
            continue
        explicit_count = _sanitize_optional_non_negative_int(
            sample.get("present_count") if "present_count" in sample else sample.get("presents")
        )
        raw_samples.append((wall_ms, explicit_count))

    if len(raw_samples) < 2:
        return empty

    has_explicit_counts = all(c is not None for _, c in raw_samples)
    if has_explicit_counts:
        points: list[tuple[float, int]] = [(w, int(c)) for w, c in raw_samples if c is not None]
    else:
        clean_total = _sanitize_optional_non_negative_int(present_count)
        if clean_total is not None and clean_total > len(raw_samples):
            return empty
        points = [(w, idx + 1) for idx, (w, _) in enumerate(raw_samples)]

    deduped: list[tuple[float, int]] = []
    for w, c in points:
        if deduped and w < deduped[-1][0]:
            continue
        if deduped and w == deduped[-1][0]:
            deduped[-1] = (w, max(deduped[-1][1], c))
        else:
            if deduped and c < deduped[-1][1]:
                c = deduped[-1][1]
            deduped.append((w, c))

    if len(deduped) < 2:
        return empty

    t_first, c_first = deduped[0]
    t_last, c_last = deduped[-1]
    total_span_ms = t_last - t_first
    if not math.isfinite(total_span_ms) or total_span_ms <= 0.0 or c_last <= c_first:
        return empty

    clamped_frac = max(0.0, min(0.5, float(ramp_fraction)))
    ramp_ms = min(max(0.0, float(max_ramp_ms)), total_span_ms * clamped_frac)
    ramp_cutoff_ms = t_first + ramp_ms
    steady_points = [pt for pt in deduped if pt[0] >= ramp_cutoff_ms]
    if len(steady_points) < 2:
        steady_points = deduped[1:] if len(deduped) >= 3 else deduped
    steady_dt = steady_points[-1][0] - steady_points[0][0]
    steady_dc = steady_points[-1][1] - steady_points[0][1]
    fps_steady_avg = (
        _sanitize_non_negative_float(float(steady_dc) * 1000.0 / steady_dt, digits=2)
        if steady_dt > 0.0 and steady_dc >= 0
        else None
    )

    window_fps: list[float] = []
    i = 0
    n = len(deduped)
    while i < n - 1:
        t_start, c_start = deduped[i]
        j = i + 1
        while j < n - 1 and (deduped[j][0] - t_start) < window_ms:
            j += 1
        dt = deduped[j][0] - t_start
        dc = deduped[j][1] - c_start
        if dt > 0.0 and dc >= 0:
            if dt >= window_ms or not window_fps or dt >= (window_ms * 0.5):
                window_fps.append(float(dc) * 1000.0 / dt)
        i = j

    if not window_fps:
        return empty

    fps_p50_window = _sanitize_non_negative_float(statistics.median(window_fps), digits=2)
    fps_max_window = _sanitize_non_negative_float(max(window_fps), digits=2)
    ge_30_count = sum(1 for val in window_fps if val >= (TARGET_FPS_THRESHOLD - 1e-9))
    windows_ge_30fps_pct = _sanitize_non_negative_float(
        (float(ge_30_count) * 100.0) / float(len(window_fps)),
        digits=1,
    )
    return {
        "fps_steady_avg": fps_steady_avg,
        "fps_p50_window": fps_p50_window,
        "fps_max_window": fps_max_window,
        "windows_ge_30fps_pct": windows_ge_30fps_pct,
    }


def _extract_rolling_fps_stats(
    session: BrowserSessionResult,
    probe: Mapping[str, Any] | None = None,
) -> dict[str, float | None]:
    """Resolve rolling FPS breakdown from session overrides or recorded present samples."""
    probe_map = probe if isinstance(probe, Mapping) else (
        session.final_probe if isinstance(session.final_probe, Mapping) else {}
    )
    present_count = max(len(session.presents), _extract_present_count(probe_map))
    computed = compute_rolling_fps_stats(session.presents, present_count=present_count)
    return {
        "fps_steady_avg": (
            _sanitize_non_negative_float(session.fps_steady_avg, digits=2)
            if session.fps_steady_avg is not None
            else computed["fps_steady_avg"]
        ),
        "fps_p50_window": (
            _sanitize_non_negative_float(session.fps_p50_window, digits=2)
            if session.fps_p50_window is not None
            else computed["fps_p50_window"]
        ),
        "fps_max_window": (
            _sanitize_non_negative_float(session.fps_max_window, digits=2)
            if session.fps_max_window is not None
            else computed["fps_max_window"]
        ),
        "windows_ge_30fps_pct": (
            _sanitize_non_negative_float(session.windows_ge_30fps_pct, digits=1)
            if session.windows_ge_30fps_pct is not None
            else computed["windows_ge_30fps_pct"]
        ),
    }


def _extract_swapchain_probe_stats(probe: Mapping[str, Any] | None) -> dict[str, int | float | None]:
    """Extract swapchain non-black probe telemetry across `boot_state.gpu`, `boot_state`, and `diagnostics`."""
    out: dict[str, int | float | None] = {
        "swapchainProbeCount": None,
        "lastSampledMaxLuma": None,
        "suppressedBlackFrames": None,
    }
    if not isinstance(probe, Mapping):
        return out
    raw_boot = probe.get("bootState")
    if not isinstance(raw_boot, Mapping):
        raw_boot = probe.get("boot_state")
    boot_state = raw_boot if isinstance(raw_boot, Mapping) else {}
    gpu = boot_state.get("gpu") if isinstance(boot_state.get("gpu"), Mapping) else {}
    diag = probe.get("diagnostics") if isinstance(probe.get("diagnostics"), Mapping) else {}
    diag_gpu = diag.get("gpu") if isinstance(diag.get("gpu"), Mapping) else {}
    probe_gpu = probe.get("gpu") if isinstance(probe.get("gpu"), Mapping) else {}

    probe_counts: list[int] = []
    max_lumas: list[int | float] = []
    suppressed_counts: list[int] = []

    for src in (gpu, boot_state, diag, diag_gpu, probe_gpu, probe):
        for key in ("swapchainProbeCount", "swapchain_probe_count"):
            val = _sanitize_optional_non_negative_int(src.get(key))
            if val is not None:
                probe_counts.append(val)
        for key in ("lastSampledMaxLuma", "last_sampled_max_luma", "maxLuma", "max_luma"):
            raw_val = src.get(key)
            int_val = _sanitize_optional_non_negative_int(raw_val)
            if int_val is not None:
                max_lumas.append(int_val)
                continue
            float_val = _sanitize_non_negative_float(raw_val, digits=2)
            if float_val is not None:
                max_lumas.append(float_val)
        for key in ("suppressedBlackFrames", "suppressed_black_frames"):
            val = _sanitize_optional_non_negative_int(src.get(key))
            if val is not None:
                suppressed_counts.append(val)

    if probe_counts:
        out["swapchainProbeCount"] = max(probe_counts)
    if max_lumas:
        out["lastSampledMaxLuma"] = max(max_lumas)
    if suppressed_counts:
        out["suppressedBlackFrames"] = max(suppressed_counts)
    return out


def sanitize_playability_state(raw: Any) -> str | None:
    """Return a canonical W376 playability state (`BOOTING`..`IN_GAME`), or `None`."""
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().upper().replace("-", "_").replace(" ", "_")
    return cleaned if cleaned in _PLAYABILITY_STATE_RANK else None


def extract_m4_milestones_from_console_lines(
    lines: Sequence[str] | None,
) -> tuple[dict[str, float], str | None]:
    """Scan console/HUD log lines for W376 M4 milestones and playabilityState."""
    milestones: dict[str, float] = {}
    playability: str | None = None
    if not lines:
        return milestones, playability

    for raw_line in lines:
        if not isinstance(raw_line, str):
            continue
        m_state = _PLAYABILITY_STATE_KV_RE.search(raw_line)
        if m_state is not None:
            parsed_state = sanitize_playability_state(m_state.group(1))
            if parsed_state is not None and (
                playability is None or _PLAYABILITY_STATE_RANK[parsed_state] > _PLAYABILITY_STATE_RANK[playability]
            ):
                playability = parsed_state

        if _M4_MILESTONE_FAILURE_RE.search(raw_line):
            continue

        for name, kv_re in _M4_MILESTONE_KV_PATTERNS:
            if name in milestones:
                continue
            m_kv = kv_re.search(raw_line)
            if m_kv is not None:
                val = _sanitize_non_negative_float(float(m_kv.group(1)), digits=2)
                if val is not None:
                    milestones[name] = val

        for m_at in _M4_MILESTONE_AT_RE.finditer(raw_line):
            name = m_at.group(1).upper()
            if name in milestones:
                continue
            raw_num = float(m_at.group(2))
            unit = m_at.group(3).lower()
            ms = raw_num if unit == "ms" else (raw_num * 1000.0)
            val = _sanitize_non_negative_float(ms, digits=2)
            if val is not None:
                milestones[name] = val

        m_prefix = _LOG_ELAPSED_PREFIX_RE.search(raw_line)
        if m_prefix is not None:
            prefix_ms = _sanitize_non_negative_float(float(m_prefix.group(1)) * 1000.0, digits=2)
            if prefix_ms is not None:
                for m_tok in _M4_MILESTONE_TOKEN_RE.finditer(raw_line):
                    name = m_tok.group(1).upper()
                    if name not in milestones:
                        milestones[name] = prefix_ms

    ordered = {name: milestones[name] for name in M4_MILESTONES if name in milestones}
    return ordered, playability


def _extract_m4_telemetry(
    session: BrowserSessionResult,
    probe: Mapping[str, Any] | None = None,
    *,
    reached_milestones: Sequence[Mapping[str, Any]] | None = None,
    present_count: int = 0,
) -> tuple[str, dict[str, float], bool]:
    """Resolve canonical W376 `(playabilityState, m4_milestones, observed_m4_signal)` from session, probe, and logs."""
    probe_map = probe if isinstance(probe, Mapping) else (
        session.final_probe if isinstance(session.final_probe, Mapping) else {}
    )
    raw_boot = probe_map.get("bootState")
    if not isinstance(raw_boot, Mapping):
        raw_boot = probe_map.get("boot_state")
    boot_state = raw_boot if isinstance(raw_boot, Mapping) else {}
    diag = probe_map.get("diagnostics") if isinstance(probe_map.get("diagnostics"), Mapping) else {}
    tracer = probe_map.get("tracerSummary") if isinstance(probe_map.get("tracerSummary"), Mapping) else {}
    fast_boot_map = boot_state.get("fastBootMilestones") if isinstance(boot_state.get("fastBootMilestones"), Mapping) else {}

    m4_ms: dict[str, float] = {}
    has_first_present = session.first_present_ms is not None or present_count > 0

    def record_m4(name: str, raw_ms: Any) -> None:
        if name not in M4_MILESTONES or name in m4_ms:
            return
        val = _sanitize_non_negative_float(raw_ms, digits=2)
        if val is not None:
            m4_ms[name] = val

    # 1. Explicit session overrides
    if isinstance(session.m4_milestones, Mapping):
        for name in M4_MILESTONES:
            if name in session.m4_milestones:
                record_m4(name, session.m4_milestones.get(name))

    # 2. Already-collected report milestones (if supplied)
    if reached_milestones:
        for m in reached_milestones:
            if not isinstance(m, Mapping):
                continue
            m_name = str(m.get("milestone") or "").upper()
            if m_name == "FIRST_PRESENT":
                has_first_present = True
            elif m_name in M4_MILESTONES:
                record_m4(m_name, m.get("elapsed_ms") if "elapsed_ms" in m else m.get("elapsedMs"))

    # 3. Tracer milestones array
    raw_milestones = tracer.get("milestones")
    if isinstance(raw_milestones, list):
        for m in raw_milestones:
            if not isinstance(m, Mapping):
                continue
            if "reached" in m and m.get("reached") is not True:
                continue
            m_name = str(m.get("milestone") or "").upper()
            if m_name == "FIRST_PRESENT":
                has_first_present = True
            elif m_name in M4_MILESTONES:
                record_m4(m_name, m.get("elapsedMs") if "elapsedMs" in m else m.get("elapsed_ms"))

    # 4. Direct fields on tracerSummary, bootState, fastBootMilestones, diagnostics
    direct_m4_fields: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("FIRST_VISIBLE_FRAME", ("firstVisibleFrameMs", "first_visible_frame_ms")),
        ("START_SCREEN", ("bootToStartScreenMs", "boot_to_start_screen_ms", "START_SCREEN")),
        ("INTRO_VIDEO", ("bootToIntroVideoMs", "boot_to_intro_video_ms", "INTRO_VIDEO")),
        ("MAIN_MENU", ("bootToMainMenuMs", "boot_to_main_menu_ms", "MAIN_MENU")),
        ("IN_GAME", ("bootToInGameMs", "boot_to_in_game_ms", "IN_GAME")),
    )
    gpu = boot_state.get("gpu") if isinstance(boot_state.get("gpu"), Mapping) else {}
    for src in (tracer, fast_boot_map, boot_state, gpu, diag, probe_map):
        if not isinstance(src, Mapping):
            continue
        for m_name, keys in direct_m4_fields:
            if m_name in m4_ms:
                continue
            for key in keys:
                if key in src:
                    record_m4(m_name, src.get(key))
                    if m_name in m4_ms:
                        break
        if src.get("firstPresentMs") is not None or src.get("first_present_ms") is not None:
            if _sanitize_non_negative_float(src.get("firstPresentMs") if "firstPresentMs" in src else src.get("first_present_ms")) is not None:
                has_first_present = True

    # 5. Console & HUD log fallback
    log_m4, log_state = extract_m4_milestones_from_console_lines(session.console_lines)
    for name, val in log_m4.items():
        record_m4(name, val)

    hud_state: str | None = None
    hud = probe_map.get("hud")
    if isinstance(hud, Mapping) and isinstance(hud.get("logLines"), list):
        hud_m4, hud_state = extract_m4_milestones_from_console_lines([str(x) for x in hud["logLines"]])
        for name, val in hud_m4.items():
            record_m4(name, val)

    ordered_m4 = {name: m4_ms[name] for name in M4_MILESTONES if name in m4_ms}

    # Derive playabilityState from reached milestones (mirrors BootTracer._playabilityState)
    if "IN_GAME" in ordered_m4:
        derived_state = "IN_GAME"
    elif "MAIN_MENU" in ordered_m4:
        derived_state = "MAIN_MENU"
    elif "INTRO_VIDEO" in ordered_m4:
        derived_state = "INTRO_VIDEO"
    elif "START_SCREEN" in ordered_m4:
        derived_state = "START_SCREEN"
    elif "FIRST_VISIBLE_FRAME" in ordered_m4 or has_first_present:
        derived_state = "FIRST_PRESENT"
    else:
        derived_state = "BOOTING"

    best_state = derived_state
    explicit_candidates: list[Any] = [
        session.playability_state,
        tracer.get("playabilityState"),
        tracer.get("m4Phase"),
        boot_state.get("playabilityState"),
        boot_state.get("m4Phase"),
        diag.get("playabilityState"),
        diag.get("m4Phase"),
        probe_map.get("playabilityState"),
        probe_map.get("m4Phase"),
        log_state,
        hud_state,
    ]
    has_explicit_playability = False
    for raw_state in explicit_candidates:
        clean_state = sanitize_playability_state(raw_state)
        if clean_state is not None:
            has_explicit_playability = True
            if _PLAYABILITY_STATE_RANK[clean_state] > _PLAYABILITY_STATE_RANK[best_state]:
                best_state = clean_state

    return best_state, ordered_m4, (has_explicit_playability or bool(ordered_m4))


def _sanitize_optional_pct(value: Any, *, is_unit_ratio: bool = False) -> float | None:
    """Sanitize a percentage into `[0.0, 100.0]` rounded to 1 decimal place."""
    raw = _sanitize_non_negative_float(value)
    if raw is None:
        return None
    scaled = raw * 100.0 if (is_unit_ratio and raw <= 1.0) else raw
    clamped = min(100.0, max(0.0, scaled))
    rounded = round(clamped, 1)
    return 0.0 if rounded == 0.0 else rounded


def extract_opfs_telemetry_from_console_lines(lines: Sequence[str] | None) -> dict[str, Any] | None:
    """Scan console/HUD log lines for `#1015` OPFS cache counters and hit rate."""
    if not lines:
        return None
    found_ints: dict[str, int] = {}
    hit_rate_pct: float | None = None
    for raw_line in lines:
        if not isinstance(raw_line, str):
            continue
        for key, pattern in _OPFS_INT_KV_PATTERNS:
            m = pattern.search(raw_line)
            if m is not None:
                val = int(m.group(1))
                found_ints[key] = max(found_ints.get(key, 0), val)
        m_pct = _OPFS_HIT_RATE_PCT_KV_RE.search(raw_line)
        if m_pct is not None:
            pct = _sanitize_optional_pct(float(m_pct.group(1)))
            if pct is not None:
                hit_rate_pct = pct
    if not found_ints and hit_rate_pct is None:
        return None
    hits = found_ints.get("opfsHits", 0)
    misses = found_ints.get("opfsMisses", 0)
    writes = found_ints.get("opfsWrites", 0)
    bytes_from_opfs = found_ints.get("bytesFromOpfs", 0)
    if hit_rate_pct is None and (hits + misses) > 0:
        hit_rate_pct = round((hits / float(hits + misses)) * 100.0, 1)
    return {
        "opfsHits": hits,
        "opfsMisses": misses,
        "opfsWrites": writes,
        "opfsHitRatePct": hit_rate_pct,
        "bytesFromOpfs": bytes_from_opfs,
    }


def _extract_opfs_telemetry(
    session: BrowserSessionResult,
    probe: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve `#1015` OPFS telemetry (`opfsHits`, `opfsMisses`, `opfsWrites`, `opfsHitRatePct`, `bytesFromOpfs`)."""
    probe_map = probe if isinstance(probe, Mapping) else (
        session.final_probe if isinstance(session.final_probe, Mapping) else {}
    )
    raw_boot = probe_map.get("bootState")
    if not isinstance(raw_boot, Mapping):
        raw_boot = probe_map.get("boot_state")
    boot_state = raw_boot if isinstance(raw_boot, Mapping) else {}
    diag = probe_map.get("diagnostics") if isinstance(probe_map.get("diagnostics"), Mapping) else {}
    tracer = probe_map.get("tracerSummary") if isinstance(probe_map.get("tracerSummary"), Mapping) else {}
    live_tel = tracer.get("liveTelemetry") if isinstance(tracer.get("liveTelemetry"), Mapping) else {}

    sources: list[Mapping[str, Any]] = []
    for candidate in (
        session.opfs_telemetry,
        live_tel.get("opfs"),
        probe_map.get("preloaderStats"),
        boot_state.get("preloadTelemetry"),
        boot_state.get("opfs"),
        diag.get("preloadTelemetry"),
        diag.get("opfs"),
        probe_map.get("opfs"),
        probe_map.get("opfsTelemetry"),
        probe_map.get("opfsStats"),
    ):
        if isinstance(candidate, Mapping):
            sources.append(candidate)

    int_aliases: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("opfsHits", ("opfsHits", "opfs_hits", "opfsCacheHits", "opfs_cache_hits")),
        ("opfsMisses", ("opfsMisses", "opfs_misses", "opfsCacheMisses", "opfs_cache_misses")),
        ("opfsWrites", ("opfsWrites", "opfs_writes")),
        ("bytesFromOpfs", ("bytesFromOpfs", "bytes_from_opfs")),
    )
    collected: dict[str, list[int]] = {k: [] for k, _ in int_aliases}
    explicit_pcts: list[float] = []

    for src in sources:
        for canonical, aliases in int_aliases:
            for key in aliases:
                val = _sanitize_optional_non_negative_int(src.get(key))
                if val is not None:
                    collected[canonical].append(val)
                    break
        for pct_key in ("opfsHitRatePct", "opfs_hit_rate_pct", "warmBootHitRatePct", "warm_boot_hit_rate_pct"):
            pct = _sanitize_optional_pct(src.get(pct_key), is_unit_ratio=False)
            if pct is not None:
                explicit_pcts.append(pct)
                break
        else:
            for ratio_key in ("opfsHitRate", "opfs_hit_rate"):
                pct = _sanitize_optional_pct(src.get(ratio_key), is_unit_ratio=True)
                if pct is not None:
                    explicit_pcts.append(pct)
                    break

    # Console and HUD fallback
    log_sources: list[Sequence[str]] = [session.console_lines]
    hud = probe_map.get("hud")
    if isinstance(hud, Mapping) and isinstance(hud.get("logLines"), list):
        log_sources.append([str(x) for x in hud["logLines"]])
    for lines in log_sources:
        parsed = extract_opfs_telemetry_from_console_lines(lines)
        if parsed is not None:
            for key in ("opfsHits", "opfsMisses", "opfsWrites", "bytesFromOpfs"):
                collected[key].append(int(parsed[key]))
            if parsed.get("opfsHitRatePct") is not None:
                explicit_pcts.append(float(parsed["opfsHitRatePct"]))

    has_any = any(bool(vals) for vals in collected.values()) or bool(explicit_pcts)
    if not has_any:
        return None

    hits = max(collected["opfsHits"]) if collected["opfsHits"] else 0
    misses = max(collected["opfsMisses"]) if collected["opfsMisses"] else 0
    writes = max(collected["opfsWrites"]) if collected["opfsWrites"] else 0
    bytes_from_opfs = max(collected["bytesFromOpfs"]) if collected["bytesFromOpfs"] else 0

    lookups = hits + misses
    if lookups > 0:
        hit_rate_pct: float | None = round((hits / float(lookups)) * 100.0, 1)
    elif explicit_pcts:
        hit_rate_pct = explicit_pcts[0]
    else:
        hit_rate_pct = None

    return {
        "opfsHits": hits,
        "opfsMisses": misses,
        "opfsWrites": writes,
        "opfsHitRatePct": hit_rate_pct,
        "bytesFromOpfs": bytes_from_opfs,
    }


LOADER_MARKS_MAX_EVENTS = 256
LOADER_MARKS_MAX_WORKER_READY = 64


def _loader_mark_ms(event: Mapping[str, Any]) -> float | None:
    raw = event.get("t_ms")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
        return None
    return round(max(0.0, float(raw)), 1)


def summarize_loader_marks(raw: Any) -> dict[str, Any] | None:
    """Fold `window.__playgta6LoaderMarks` (web/workers/loader_marks.js, page-timeline ms) into a browser-phase breakdown.

    Returns `{events, wasm_modules, runtime_wasm, runtime_js_load_ms, create_module_ms, pthreads}`. `*_at_ms` fields
    are page `performance.now()` timestamps, `*_ms` fields are durations. A streaming compile overlaps the download,
    so its fetch time is part of `compile_ms`.
    """
    if not isinstance(raw, Mapping):
        return None
    raw_events = raw.get("events")
    if not isinstance(raw_events, list):
        return None
    events: list[dict[str, Any]] = []
    for item in raw_events[:LOADER_MARKS_MAX_EVENTS]:
        if not isinstance(item, Mapping) or not isinstance(item.get("n"), str):
            continue
        at = _loader_mark_ms(item)
        if at is None:
            continue
        event: dict[str, Any] = {"n": sanitize_text(item["n"])[:48], "t_ms": at}
        for key, value in item.items():
            if key in ("n", "t_ms") or not isinstance(key, str) or len(key) > 24:
                continue
            if isinstance(value, bool):
                event[key] = value
            elif isinstance(value, (int, float)) and math.isfinite(value):
                event[key] = round(float(value), 1) if isinstance(value, float) else value
            elif isinstance(value, str):
                event[key] = sanitize_text(value)[:64]
        events.append(event)
    if not events:
        return None
    events.sort(key=lambda e: e["t_ms"])

    def first(name: str, module: str | None = None) -> Mapping[str, Any] | None:
        for e in events:
            if e["n"] == name and (module is None or e.get("m") == module):
                return e
        return None

    def dur(a: Mapping[str, Any] | None, b: Mapping[str, Any] | None) -> float | None:
        if a is None or b is None:
            return None
        return round(max(0.0, b["t_ms"] - a["t_ms"]), 1)

    out: dict[str, Any] = {"events": events}

    modules: dict[str, dict[str, Any]] = {}
    for e in events:
        module = e.get("m")
        if e["n"].startswith("wasm.") and isinstance(module, str) and module:
            modules.setdefault(module, {})
    for module, entry in modules.items():
        fetch_start = first("wasm.fetch_start", module)
        fetch_response = first("wasm.fetch_response", module)
        fetch_end = first("wasm.fetch_end", module)
        compile_start = first("wasm.compile_start", module)
        compile_end = first("wasm.compile_end", module)
        for key, ev in (
            ("fetch_start_at_ms", fetch_start),
            ("fetch_response_at_ms", fetch_response),
            ("fetch_end_at_ms", fetch_end),
            ("compile_start_at_ms", compile_start),
            ("compile_end_at_ms", compile_end),
        ):
            if ev is not None:
                entry[key] = ev["t_ms"]
        ref = compile_end or compile_start
        if ref is not None and isinstance(ref.get("streaming"), bool):
            entry["streaming"] = ref["streaming"]
        size = next(
            (
                int(ev["bytes"])
                for ev in (compile_end, fetch_end, fetch_response, compile_start)
                if ev is not None and isinstance(ev.get("bytes"), (int, float)) and ev["bytes"] > 0
            ),
            None,
        )
        if size is not None:
            entry["bytes"] = size
        for key, value in (
            ("fetch_ms", dur(fetch_start, fetch_end)),
            ("fetch_response_ms", dur(fetch_start, fetch_response)),
            ("compile_ms", dur(compile_start, compile_end)),
            ("total_ms", dur(fetch_start or compile_start, compile_end)),
        ):
            if value is not None:
                entry[key] = value
    if modules:
        out["wasm_modules"] = modules

    runtime_wasm: dict[str, Any] = {}
    for key, name in (
        ("fetch_start_at_ms", "runtime_wasm.fetch_start"),
        ("fetch_response_at_ms", "runtime_wasm.fetch_response"),
        ("compile_start_at_ms", "runtime_wasm.compile_start"),
        ("compile_end_at_ms", "runtime_wasm.compile_end"),
        ("instantiate_start_at_ms", "runtime_wasm.instantiate_start"),
        ("instantiate_end_at_ms", "runtime_wasm.instantiate_end"),
    ):
        ev = first(name)
        if ev is not None:
            runtime_wasm[key] = ev["t_ms"]
    inst_end = first("runtime_wasm.instantiate_end")
    if inst_end is not None and isinstance(inst_end.get("path"), str):
        runtime_wasm["path"] = inst_end["path"]
    inst_ms = dur(first("runtime_wasm.instantiate_start"), inst_end)
    if inst_ms is not None:
        runtime_wasm["instantiate_ms"] = inst_ms
    if runtime_wasm:
        out["runtime_wasm"] = runtime_wasm

    js_ms = dur(first("runtime_js.load_start"), first("runtime_js.load_end"))
    if js_ms is not None:
        out["runtime_js_load_ms"] = js_ms
    create_start = first("runtime_module.create_start")
    create_end = first("runtime_module.create_end")
    create_ms = dur(create_start, create_end)
    if create_ms is not None:
        out["create_module_ms"] = create_ms
    if create_start is not None:
        out["create_module_start_at_ms"] = create_start["t_ms"]
    if create_end is not None:
        out["create_module_end_at_ms"] = create_end["t_ms"]

    pthreads: dict[str, Any] = {}
    spawn_start = first("pthread.spawn_start")
    ready = [e for e in events if e["n"] == "pthread.worker_ready"][:LOADER_MARKS_MAX_WORKER_READY]
    all_ready = first("pthread.all_ready")
    run_requested = first("pthread.first_run_requested")
    run_delivered = first("pthread.first_run_delivered")
    if spawn_start is not None:
        pthreads["spawn_start_at_ms"] = spawn_start["t_ms"]
        spawned = [e for e in events if e["n"] == "pthread.spawn"]
        if spawned:
            pthreads["spawned_count"] = int(max(e.get("c", 0) for e in spawned))
            pthreads["last_spawn_at_ms"] = spawned[-1]["t_ms"]
    if ready:
        pthreads["ready_count"] = len(ready)
        pthreads["first_ready_at_ms"] = ready[0]["t_ms"]
        pthreads["last_ready_at_ms"] = ready[-1]["t_ms"]
        base = spawn_start["t_ms"] if spawn_start is not None else ready[0]["t_ms"]
        pthreads["worker_ready_ms_after_spawn_start"] = [round(max(0.0, e["t_ms"] - base), 1) for e in ready]
    if all_ready is not None:
        pthreads["all_ready_at_ms"] = all_ready["t_ms"]
        spawn_to_ready = dur(spawn_start, all_ready)
        if spawn_to_ready is not None:
            pthreads["spawn_to_all_ready_ms"] = spawn_to_ready
    if run_requested is not None:
        pthreads["first_run_requested_at_ms"] = run_requested["t_ms"]
    if run_delivered is not None:
        pthreads["first_run_delivered_at_ms"] = run_delivered["t_ms"]
    if pthreads:
        out["pthreads"] = pthreads
    return out


def _extract_loader_marks(
    session: BrowserSessionResult,
    probe: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Loader phase marks (wasm fetch/compile/instantiate, pthread pool) from the latest probe, if the page reported any."""
    probe_map = probe if isinstance(probe, Mapping) else (
        session.final_probe if isinstance(session.final_probe, Mapping) else {}
    )
    return summarize_loader_marks(probe_map.get("loaderMarks"))


def format_loader_marks_digest_line(marks: Mapping[str, Any] | None) -> str | None:
    """One-line digest of `summarize_loader_marks` output (timestamps on the page timeline, in ms)."""
    if not isinstance(marks, Mapping):
        return None
    parts: list[str] = []
    js_ms = marks.get("runtime_js_load_ms")
    if js_ms is not None:
        parts.append(f"runtime.js={js_ms}ms")
    modules = marks.get("wasm_modules")
    if isinstance(modules, Mapping):
        for name, entry in modules.items():
            if not isinstance(entry, Mapping):
                continue
            bits: list[str] = []
            if entry.get("bytes"):
                bits.append(f"{round(entry['bytes'] / (1024.0 * 1024.0), 1)}MB")
            if "streaming" in entry:
                bits.append("streaming" if entry["streaming"] else "non-streaming")
            for label, key in (("fetch", "fetch_ms"), ("compile", "compile_ms"), ("total", "total_ms")):
                if entry.get(key) is not None:
                    bits.append(f"{label}={entry[key]}ms")
            if entry.get("compile_end_at_ms") is not None:
                bits.append(f"done@{entry['compile_end_at_ms']}ms")
            parts.append(f"{name}[{', '.join(bits)}]")
    rt = marks.get("runtime_wasm")
    if isinstance(rt, Mapping) and rt.get("instantiate_ms") is not None:
        parts.append(
            f"runtime.wasm instantiate={rt['instantiate_ms']}ms ({rt.get('path', '?')}) "
            f"done@{rt.get('instantiate_end_at_ms')}ms"
        )
    if marks.get("create_module_ms") is not None:
        parts.append(f"create_module={marks['create_module_ms']}ms")
    pt = marks.get("pthreads")
    if isinstance(pt, Mapping):
        if pt.get("spawn_start_at_ms") is not None:
            all_ready = f"all_ready@{pt['all_ready_at_ms']}ms" if pt.get("all_ready_at_ms") is not None else "all_ready=never"
            parts.append(
                f"pthreads spawn@{pt['spawn_start_at_ms']}ms "
                f"ready={pt.get('ready_count', 0)}/{pt.get('spawned_count', '?')} {all_ready}"
            )
        if pt.get("first_run_delivered_at_ms") is not None:
            parts.append(f"first_guest_thread_run@{pt['first_run_delivered_at_ms']}ms")
    return f"loader: {'; '.join(parts)}" if parts else None



def sanitize_audio_context_state(raw: Any) -> str | None:
    """Sanitize a W377/W370 AudioContext state label."""
    if not isinstance(raw, str):
        return None
    normalized = raw.strip().lower().replace("_", "-")
    if normalized == "playing":
        return "running"
    if normalized in ("headless", "drain", "draining"):
        return "headless-drain"
    return normalized if normalized in AUDIO_CONTEXT_STATES else None


def sanitize_audio_output_state(raw: Any) -> str | None:
    """Sanitize a canonical audio output state (`active` | `suspended` | `headless-drain`)."""
    if not isinstance(raw, str):
        return None
    normalized = raw.strip().lower().replace("_", "-")
    if normalized in ("running", "playing"):
        return "active"
    if normalized in ("headless", "drain", "draining"):
        return "headless-drain"
    if normalized in ("paused", "closed", "idle", "muted", "interrupted"):
        return "suspended"
    return normalized if normalized in AUDIO_OUTPUT_STATES else None


def _sanitize_audio_sample_rate(value: Any) -> int | None:
    """Sanitize an audio sample rate in Hz (e.g. 48000)."""
    rate = _sanitize_optional_non_negative_int(value)
    if rate is None or rate < 8000 or rate > 384000:
        return None
    return rate


def extract_audio_metrics_from_console_lines(lines: Sequence[str] | None) -> dict[str, Any]:
    """Scan console/HUD log lines for W377/W370 audio context, output state, SAB attachment, and drained frames."""
    out: dict[str, Any] = {
        "audio_context_state": None,
        "audio_output_state": None,
        "audio_guest_frames_drained": None,
        "audio_worklet_sab_attached": None,
        "audio_sample_rate": None,
    }
    if not lines:
        return out
    for raw_line in lines:
        if not isinstance(raw_line, str):
            continue
        m_ctx = _AUDIO_CONTEXT_STATE_KV_RE.search(raw_line)
        if m_ctx is not None:
            ctx = sanitize_audio_context_state(m_ctx.group(1))
            if ctx is not None:
                out["audio_context_state"] = ctx
        m_out = _AUDIO_OUTPUT_STATE_KV_RE.search(raw_line)
        if m_out is not None:
            state = sanitize_audio_output_state(m_out.group(1))
            if state is not None:
                out["audio_output_state"] = state
        m_sab = _AUDIO_WORKLET_SAB_KV_RE.search(raw_line)
        if m_sab is not None:
            out["audio_worklet_sab_attached"] = m_sab.group(1).lower() in ("true", "yes", "1")
        m_sr = _AUDIO_EXPLICIT_SAMPLE_RATE_KV_RE.search(raw_line)
        if m_sr is not None:
            sr = _sanitize_audio_sample_rate(int(m_sr.group(1)))
            if sr is not None:
                out["audio_sample_rate"] = sr
        elif _AUDIO_LOG_CONTEXT_RE.search(raw_line):
            m_gsr = _AUDIO_GENERIC_SAMPLE_RATE_KV_RE.search(raw_line)
            if m_gsr is not None:
                sr = _sanitize_audio_sample_rate(int(m_gsr.group(1)))
                if sr is not None:
                    out["audio_sample_rate"] = sr
        m_gd = _AUDIO_EXPLICIT_GUEST_FRAMES_DRAINED_KV_RE.search(raw_line)
        if m_gd is not None:
            out["audio_guest_frames_drained"] = max(
                out["audio_guest_frames_drained"] or 0,
                int(m_gd.group(1)),
            )
    return out


def _extract_audio_metrics(
    session: BrowserSessionResult,
    probe: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve full W377/W370 `#1028` audio metrics while preserving `_extract_audio_ring_summary`."""
    probe_map = probe if isinstance(probe, Mapping) else (
        session.final_probe if isinstance(session.final_probe, Mapping) else {}
    )
    ring_attached, frames_drained = _extract_audio_ring_summary(session, probe_map)

    raw_boot = probe_map.get("bootState")
    if not isinstance(raw_boot, Mapping):
        raw_boot = probe_map.get("boot_state")
    boot_state = raw_boot if isinstance(raw_boot, Mapping) else {}
    diag = probe_map.get("diagnostics") if isinstance(probe_map.get("diagnostics"), Mapping) else {}
    tracer = probe_map.get("tracerSummary") if isinstance(probe_map.get("tracerSummary"), Mapping) else {}
    live_tel = tracer.get("liveTelemetry") if isinstance(tracer.get("liveTelemetry"), Mapping) else {}

    audio_sources: list[Mapping[str, Any]] = []
    for candidate in (
        probe_map.get("audioStats"),
        boot_state.get("audio"),
        live_tel.get("audio"),
        diag.get("audio"),
        probe_map.get("audio"),
        boot_state,
        diag,
    ):
        if isinstance(candidate, Mapping):
            audio_sources.append(candidate)

    context_state = sanitize_audio_context_state(session.audio_context_state)
    output_state = sanitize_audio_output_state(session.audio_output_state)
    guest_frames_drained = _sanitize_optional_non_negative_int(session.audio_guest_frames_drained)
    worklet_sab_attached = _sanitize_optional_bool(session.audio_worklet_sab_attached)
    sample_rate = _sanitize_audio_sample_rate(session.audio_sample_rate)

    if context_state is None:
        for src in audio_sources:
            for key in ("audioContextState", "audio_context_state", "contextState", "context_state"):
                val = sanitize_audio_context_state(src.get(key))
                if val is not None:
                    context_state = val
                    break
            if context_state is not None:
                break

    if output_state is None:
        for src in audio_sources:
            for key in ("audioOutputState", "audio_output_state", "outputState", "output_state"):
                val = sanitize_audio_output_state(src.get(key))
                if val is not None:
                    output_state = val
                    break
            if output_state is not None:
                break

    if guest_frames_drained is None:
        guest_vals: list[int] = []
        for src in audio_sources:
            for key in (
                "audio_guest_frames_drained",
                "audioGuestFramesDrained",
                "guestFramesDrained",
                "guest_frames_drained",
                "guestDrainedFrames",
                "guest_drained_frames",
            ):
                val = _sanitize_optional_non_negative_int(src.get(key))
                if val is not None:
                    guest_vals.append(val)
                    break
        if guest_vals:
            guest_frames_drained = max(guest_vals)

    if worklet_sab_attached is None:
        sab_vals: list[bool] = []
        for src in audio_sources:
            for key in (
                "audio_worklet_sab_attached",
                "audioWorkletSabAttached",
                "workletSabAttached",
                "worklet_sab_attached",
                "audioRingSabAttached",
                "audio_ring_sab_attached",
                "ringSabAttached",
                "ring_sab_attached",
            ):
                val = _sanitize_optional_bool(src.get(key))
                if val is not None:
                    sab_vals.append(val)
                    break
        if sab_vals:
            worklet_sab_attached = any(sab_vals)

    if sample_rate is None:
        for src in audio_sources:
            for key in ("audioSampleRate", "audio_sample_rate", "sampleRate", "sample_rate"):
                val = _sanitize_audio_sample_rate(src.get(key))
                if val is not None:
                    sample_rate = val
                    break
            if sample_rate is not None:
                break

    # Console and HUD log fallbacks for any missing extended audio field
    log_sources: list[Sequence[str]] = [session.console_lines]
    hud = probe_map.get("hud")
    if isinstance(hud, Mapping) and isinstance(hud.get("logLines"), list):
        log_sources.append([str(x) for x in hud["logLines"]])
    for lines in log_sources:
        parsed = extract_audio_metrics_from_console_lines(lines)
        if context_state is None and parsed["audio_context_state"] is not None:
            context_state = parsed["audio_context_state"]
        if output_state is None and parsed["audio_output_state"] is not None:
            output_state = parsed["audio_output_state"]
        if guest_frames_drained is None and parsed["audio_guest_frames_drained"] is not None:
            guest_frames_drained = parsed["audio_guest_frames_drained"]
        if worklet_sab_attached is None and parsed["audio_worklet_sab_attached"] is not None:
            worklet_sab_attached = parsed["audio_worklet_sab_attached"]
        if sample_rate is None and parsed["audio_sample_rate"] is not None:
            sample_rate = parsed["audio_sample_rate"]

    if output_state is None and context_state is not None:
        output_state = sanitize_audio_output_state(context_state)

    if guest_frames_drained is not None:
        frames_drained = max(frames_drained, guest_frames_drained) if frames_drained is not None else guest_frames_drained

    return {
        "audio_ring_attached": ring_attached,
        "audio_frames_drained": frames_drained,
        "audio_guest_frames_drained": guest_frames_drained,
        "audio_context_state": context_state,
        "audio_output_state": output_state,
        "audio_worklet_sab_attached": worklet_sab_attached,
        "audio_sample_rate": sample_rate,
    }


def _build_audio_summary_object(audio_metrics: Mapping[str, Any]) -> dict[str, Any] | None:
    """Build a compact structured `audio` summary object with only observed non-None fields."""
    mapping: tuple[tuple[str, str], ...] = (
        ("ring_attached", "audio_ring_attached"),
        ("frames_drained", "audio_frames_drained"),
        ("guest_frames_drained", "audio_guest_frames_drained"),
        ("context_state", "audio_context_state"),
        ("output_state", "audio_output_state"),
        ("worklet_sab_attached", "audio_worklet_sab_attached"),
        ("sample_rate", "audio_sample_rate"),
    )
    obj = {dst: audio_metrics[src] for dst, src in mapping if audio_metrics.get(src) is not None}
    return obj or None


def extract_gpu_memory_from_console_lines(lines: Sequence[str] | None) -> dict[str, int]:
    """Scan console/HUD log lines for W371 `#1077` GPU memory telemetry counters."""
    found: dict[str, int] = {}
    if not lines:
        return found
    for raw_line in lines:
        if not isinstance(raw_line, str):
            continue
        for canonical, pattern in _GPU_MEMORY_KV_PATTERNS:
            m = pattern.search(raw_line)
            if m is not None:
                found[canonical] = max(found.get(canonical, 0), int(m.group(1)))
    return found


def _extract_gpu_memory_stats(
    session: BrowserSessionResult,
    probe: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve W371 `#1077` GPU memory telemetry from session, probe objects, or logs."""
    probe_map = probe if isinstance(probe, Mapping) else (
        session.final_probe if isinstance(session.final_probe, Mapping) else {}
    )
    raw_boot = probe_map.get("bootState")
    if not isinstance(raw_boot, Mapping):
        raw_boot = probe_map.get("boot_state")
    boot_state = raw_boot if isinstance(raw_boot, Mapping) else {}
    gpu = boot_state.get("gpu") if isinstance(boot_state.get("gpu"), Mapping) else {}
    diag = probe_map.get("diagnostics") if isinstance(probe_map.get("diagnostics"), Mapping) else {}
    diag_gpu = diag.get("gpu") if isinstance(diag.get("gpu"), Mapping) else {}

    sources: list[Mapping[str, Any]] = []
    for candidate in (
        session.gpu_memory,
        gpu.get("gpuMemory"),
        gpu.get("frameStats"),
        gpu,
        boot_state.get("gpuMemory"),
        probe_map.get("gpuMemory"),
        diag.get("gpuMemory"),
        diag_gpu.get("gpuMemory"),
        diag_gpu.get("frameStats"),
        diag_gpu,
        diag,
    ):
        if isinstance(candidate, Mapping):
            sources.append(candidate)

    collected: dict[str, list[int]] = {canonical: [] for canonical, _ in _GPU_MEMORY_KEYS}
    for src in sources:
        for canonical, aliases in _GPU_MEMORY_KEYS:
            for key in aliases:
                val = _sanitize_optional_non_negative_int(src.get(key))
                if val is not None:
                    collected[canonical].append(val)
                    break

    log_sources: list[Sequence[str]] = [session.console_lines]
    hud = probe_map.get("hud")
    if isinstance(hud, Mapping) and isinstance(hud.get("logLines"), list):
        log_sources.append([str(x) for x in hud["logLines"]])
    for lines in log_sources:
        parsed = extract_gpu_memory_from_console_lines(lines)
        for canonical, val in parsed.items():
            collected[canonical].append(val)

    out: dict[str, Any] = {}
    for canonical, _ in _GPU_MEMORY_KEYS:
        if collected[canonical]:
            out[canonical] = max(collected[canonical])

    if not out:
        return None

    if "totalLiveGpuBytes" not in out and any(
        k in out for k in ("liveBufferBytes", "liveTextureBytes", "stagingPoolBytes")
    ):
        out["totalLiveGpuBytes"] = (
            int(out.get("liveBufferBytes", 0))
            + int(out.get("liveTextureBytes", 0))
            + int(out.get("stagingPoolBytes", 0))
        )

    return out


def extract_renderer_memory_from_console_lines(lines: Sequence[str] | None) -> dict[str, int]:
    """Scan console/HUD log lines for W371 `#1077` renderer/Wasm memory counters."""
    found: dict[str, int] = {}
    if not lines:
        return found
    for raw_line in lines:
        if not isinstance(raw_line, str):
            continue
        for canonical, pattern in _RENDERER_MEMORY_INT_KV_PATTERNS:
            m = pattern.search(raw_line)
            if m is not None:
                found[canonical] = max(found.get(canonical, 0), int(m.group(1)))
    return found


def _summarize_memory_timeline_wasm_linear(memory_timeline: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Summarize Wasm linear memory progression (`start`/`peak`/`latest`) from `memory_timeline`."""
    if not isinstance(memory_timeline, Mapping):
        return None
    sample_vals: list[int] = []
    samples = memory_timeline.get("samples")
    if isinstance(samples, list):
        for entry in samples:
            if not isinstance(entry, Mapping):
                continue
            for key in ("wasmLinearMemoryBytes", "wasm_linear_memory_bytes"):
                val = _sanitize_optional_non_negative_int(entry.get(key))
                if val is not None:
                    sample_vals.append(val)
                    break

    peak_bytes: int | None = None
    peak_entry = memory_timeline.get("peak")
    if isinstance(peak_entry, Mapping):
        for key in ("wasmLinearMemoryBytes", "wasm_linear_memory_bytes"):
            val = _sanitize_optional_non_negative_int(peak_entry.get(key))
            if val is not None:
                peak_bytes = val
                break

    latest_bytes: int | None = None
    latest_entry = memory_timeline.get("latest")
    if isinstance(latest_entry, Mapping):
        for key in ("wasmLinearMemoryBytes", "wasm_linear_memory_bytes"):
            val = _sanitize_optional_non_negative_int(latest_entry.get(key))
            if val is not None:
                latest_bytes = val
                break

    all_vals = list(sample_vals)
    if peak_bytes is not None:
        all_vals.append(peak_bytes)
    if latest_bytes is not None:
        all_vals.append(latest_bytes)
    if not all_vals:
        return None

    start_bytes = sample_vals[0] if sample_vals else (latest_bytes if latest_bytes is not None else peak_bytes)
    eff_latest = latest_bytes if latest_bytes is not None else (sample_vals[-1] if sample_vals else peak_bytes)
    eff_peak = max(all_vals)
    assert start_bytes is not None and eff_latest is not None
    mib = 1024.0 * 1024.0
    return {
        "start_bytes": start_bytes,
        "peak_bytes": eff_peak,
        "latest_bytes": eff_latest,
        "start_mb": round(start_bytes / mib, 1),
        "peak_mb": round(eff_peak / mib, 1),
        "latest_mb": round(eff_latest / mib, 1),
    }


def _extract_renderer_memory_stats(
    session: BrowserSessionResult,
    probe: Mapping[str, Any] | None = None,
    *,
    js_heap_used_mb: float | None = None,
    js_heap_total_mb: float | None = None,
) -> dict[str, Any] | None:
    """Resolve W371 `#1077` renderer memory stats (`jsHeapUsedMb`, `jsHeapTotalMb`, pthreads shared modules, Wasm memory)."""
    probe_map = probe if isinstance(probe, Mapping) else (
        session.final_probe if isinstance(session.final_probe, Mapping) else {}
    )
    raw_boot = probe_map.get("bootState")
    if not isinstance(raw_boot, Mapping):
        raw_boot = probe_map.get("boot_state")
    boot_state = raw_boot if isinstance(raw_boot, Mapping) else {}
    boot_gpu = boot_state.get("gpu") if isinstance(boot_state.get("gpu"), Mapping) else {}
    loader = boot_state.get("loader") if isinstance(boot_state.get("loader"), Mapping) else {}
    diag = probe_map.get("diagnostics") if isinstance(probe_map.get("diagnostics"), Mapping) else {}
    diag_gpu = diag.get("gpu") if isinstance(diag.get("gpu"), Mapping) else {}

    sources: list[Mapping[str, Any]] = []
    for candidate in (
        session.renderer_memory,
        probe_map.get("rendererMemory"),
        boot_state.get("rendererMemory"),
        diag.get("rendererMemory"),
        loader,
        boot_state,
        diag,
        probe_map.get("memory"),
        probe_map,
    ):
        if isinstance(candidate, Mapping):
            sources.append(candidate)

    wasm_mem_extra_sources: list[Mapping[str, Any]] = []
    for candidate in (
        diag.get("gpuMemory"),
        diag_gpu.get("gpuMemory"),
        diag_gpu.get("frameStats"),
        diag.get("memory"),
        boot_gpu.get("gpuMemory"),
        boot_gpu.get("frameStats"),
        boot_state.get("gpuMemory"),
        boot_state.get("memory"),
        probe_map.get("gpuMemory"),
        session.gpu_memory,
    ):
        if isinstance(candidate, Mapping):
            wasm_mem_extra_sources.append(candidate)

    used_mb = _sanitize_non_negative_float(js_heap_used_mb, digits=1)
    total_mb = _sanitize_non_negative_float(js_heap_total_mb, digits=1)
    probe_main_used_mb, probe_main_total_mb = extract_js_heap_mb_from_probe(probe_map)
    if used_mb is None:
        used_mb = probe_main_used_mb
    if total_mb is None:
        total_mb = probe_main_total_mb

    shared_vals: list[int] = []
    wasm_mem_vals: list[int] = []
    heap_used_bytes_vals: list[int] = []
    heap_total_bytes_vals: list[int] = []
    cdp_used_bytes_vals: list[int] = []
    cdp_total_bytes_vals: list[int] = []
    cdp_used_mb_vals: list[float] = []
    cdp_total_mb_vals: list[float] = []
    main_used_mb_vals: list[float] = []
    main_total_mb_vals: list[float] = []
    for src in sources:
        for key in ("sharedModulesDeliveredToPthreads", "shared_modules_delivered_to_pthreads"):
            val = _sanitize_optional_non_negative_int(src.get(key))
            if val is not None:
                shared_vals.append(val)
                break
        for key in ("wasmLinearMemoryBytes", "wasm_linear_memory_bytes"):
            val = _sanitize_optional_non_negative_int(src.get(key))
            if val is not None:
                wasm_mem_vals.append(val)
                break
        for key in ("jsHeapUsedBytes", "js_heap_used_bytes", "usedJSHeapSize", "used_js_heap_size"):
            val = _sanitize_optional_non_negative_int(src.get(key))
            if val is not None:
                heap_used_bytes_vals.append(val)
                break
        for key in ("jsHeapTotalBytes", "js_heap_total_bytes", "totalJSHeapSize", "total_js_heap_size"):
            val = _sanitize_optional_non_negative_int(src.get(key))
            if val is not None:
                heap_total_bytes_vals.append(val)
                break
        for key in ("cdpTotalJsHeapUsedBytes", "cdp_total_js_heap_used_bytes"):
            val = _sanitize_optional_non_negative_int(src.get(key))
            if val is not None:
                cdp_used_bytes_vals.append(val)
                break
        for key in ("cdpTotalJsHeapTotalBytes", "cdp_total_js_heap_total_bytes"):
            val = _sanitize_optional_non_negative_int(src.get(key))
            if val is not None:
                cdp_total_bytes_vals.append(val)
                break
        for key in ("cdpTotalJsHeapUsedMb", "cdp_total_js_heap_used_mb"):
            val = _sanitize_non_negative_float(src.get(key), digits=1)
            if val is not None:
                cdp_used_mb_vals.append(val)
                break
        for key in ("cdpTotalJsHeapTotalMb", "cdp_total_js_heap_total_mb"):
            val = _sanitize_non_negative_float(src.get(key), digits=1)
            if val is not None:
                cdp_total_mb_vals.append(val)
                break
        for key in ("mainThreadJsHeapUsedMb", "main_thread_js_heap_used_mb"):
            val = _sanitize_non_negative_float(src.get(key), digits=1)
            if val is not None:
                main_used_mb_vals.append(val)
                break
        for key in ("mainThreadJsHeapTotalMb", "main_thread_js_heap_total_mb"):
            val = _sanitize_non_negative_float(src.get(key), digits=1)
            if val is not None:
                main_total_mb_vals.append(val)
                break

    for src in wasm_mem_extra_sources:
        for key in ("wasmLinearMemoryBytes", "wasm_linear_memory_bytes"):
            val = _sanitize_optional_non_negative_int(src.get(key))
            if val is not None:
                wasm_mem_vals.append(val)
                break

    for mt_candidate in (
        diag.get("memory_timeline"),
        diag_gpu.get("memory_timeline"),
        boot_gpu.get("memory_timeline"),
        boot_state.get("memory_timeline"),
        probe_map.get("memory_timeline"),
    ):
        mt_wasm = _summarize_memory_timeline_wasm_linear(mt_candidate)
        if mt_wasm is not None:
            wasm_mem_vals.append(int(mt_wasm["peak_bytes"]))

    log_sources: list[Sequence[str]] = [session.console_lines]
    hud = probe_map.get("hud")
    if isinstance(hud, Mapping) and isinstance(hud.get("logLines"), list):
        log_sources.append([str(x) for x in hud["logLines"]])
    for lines in log_sources:
        parsed = extract_renderer_memory_from_console_lines(lines)
        if "sharedModulesDeliveredToPthreads" in parsed:
            shared_vals.append(parsed["sharedModulesDeliveredToPthreads"])
        if "wasmLinearMemoryBytes" in parsed:
            wasm_mem_vals.append(parsed["wasmLinearMemoryBytes"])
        if "jsHeapUsedBytes" in parsed:
            heap_used_bytes_vals.append(parsed["jsHeapUsedBytes"])
        if "jsHeapTotalBytes" in parsed:
            heap_total_bytes_vals.append(parsed["jsHeapTotalBytes"])

    out: dict[str, Any] = {}
    main_used_mb = (
        probe_main_used_mb
        if probe_main_used_mb is not None
        else (main_used_mb_vals[0] if main_used_mb_vals else None)
    )
    main_total_mb = (
        probe_main_total_mb
        if probe_main_total_mb is not None
        else (main_total_mb_vals[0] if main_total_mb_vals else None)
    )
    if main_used_mb is not None:
        out["jsHeapUsedMb"] = main_used_mb
        out["mainThreadJsHeapUsedMb"] = main_used_mb
    elif used_mb is not None:
        out["jsHeapUsedMb"] = used_mb
    if main_total_mb is not None:
        out["jsHeapTotalMb"] = main_total_mb
        out["mainThreadJsHeapTotalMb"] = main_total_mb
    elif total_mb is not None:
        out["jsHeapTotalMb"] = total_mb
    if heap_used_bytes_vals:
        out["jsHeapUsedBytes"] = max(heap_used_bytes_vals)
        if "jsHeapUsedMb" not in out:
            derived_mb = sanitize_js_heap_mb_from_bytes(out["jsHeapUsedBytes"])
            if derived_mb is not None:
                out["jsHeapUsedMb"] = derived_mb
                if not cdp_used_bytes_vals:
                    out["mainThreadJsHeapUsedMb"] = derived_mb
    if heap_total_bytes_vals:
        out["jsHeapTotalBytes"] = max(heap_total_bytes_vals)
        if "jsHeapTotalMb" not in out:
            derived_mb = sanitize_js_heap_mb_from_bytes(out["jsHeapTotalBytes"])
            if derived_mb is not None:
                out["jsHeapTotalMb"] = derived_mb
                if not cdp_total_bytes_vals:
                    out["mainThreadJsHeapTotalMb"] = derived_mb
    if cdp_used_bytes_vals:
        cdp_used_bytes = max(cdp_used_bytes_vals)
        out["cdpTotalJsHeapUsedBytes"] = cdp_used_bytes
        cdp_derived_mb = sanitize_js_heap_mb_from_bytes(cdp_used_bytes)
        if cdp_derived_mb is not None:
            out["cdpTotalJsHeapUsedMb"] = cdp_derived_mb
        # Backward-compat fallback only when main-thread performance.memory is unavailable.
        if "jsHeapUsedBytes" not in out and "jsHeapUsedMb" not in out:
            out["jsHeapUsedBytes"] = cdp_used_bytes
            if cdp_derived_mb is not None:
                out["jsHeapUsedMb"] = cdp_derived_mb
    elif cdp_used_mb_vals:
        out["cdpTotalJsHeapUsedMb"] = max(cdp_used_mb_vals)
        if "jsHeapUsedMb" not in out:
            out["jsHeapUsedMb"] = out["cdpTotalJsHeapUsedMb"]
    if cdp_total_bytes_vals:
        cdp_total_bytes = max(cdp_total_bytes_vals)
        out["cdpTotalJsHeapTotalBytes"] = cdp_total_bytes
        cdp_total_derived_mb = sanitize_js_heap_mb_from_bytes(cdp_total_bytes)
        if cdp_total_derived_mb is not None:
            out["cdpTotalJsHeapTotalMb"] = cdp_total_derived_mb
        if "jsHeapTotalBytes" not in out and "jsHeapTotalMb" not in out:
            out["jsHeapTotalBytes"] = cdp_total_bytes
            if cdp_total_derived_mb is not None:
                out["jsHeapTotalMb"] = cdp_total_derived_mb
    elif cdp_total_mb_vals:
        out["cdpTotalJsHeapTotalMb"] = max(cdp_total_mb_vals)
        if "jsHeapTotalMb" not in out:
            out["jsHeapTotalMb"] = out["cdpTotalJsHeapTotalMb"]
    if shared_vals:
        out["sharedModulesDeliveredToPthreads"] = max(shared_vals)
    if wasm_mem_vals:
        out["wasmLinearMemoryBytes"] = max(wasm_mem_vals)
    return out or None


def _build_memory_stats_summary(
    gpu_memory: Mapping[str, Any] | None,
    renderer_memory: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Build a consolidated WebGPU + Wasm64 + JS heap memory summary for `boot-report.json`."""
    out: dict[str, Any] = {}
    if isinstance(gpu_memory, Mapping):
        for key in (
            "liveBufferBytes",
            "liveTextureBytes",
            "peakBufferBytes",
            "peakTextureBytes",
            "stagingPoolBytes",
            "totalLiveGpuBytes",
            "vramBytes",
        ):
            val = _sanitize_optional_non_negative_int(gpu_memory.get(key))
            if val is not None:
                out[key] = val
    if isinstance(renderer_memory, Mapping):
        for key in (
            "wasmLinearMemoryBytes",
            "jsHeapUsedBytes",
            "jsHeapTotalBytes",
            "cdpTotalJsHeapUsedBytes",
            "cdpTotalJsHeapTotalBytes",
        ):
            val = _sanitize_optional_non_negative_int(renderer_memory.get(key))
            if val is not None:
                out[key] = val
        for key in (
            "mainThreadJsHeapUsedMb",
            "mainThreadJsHeapTotalMb",
            "cdpTotalJsHeapUsedMb",
            "cdpTotalJsHeapTotalMb",
        ):
            val = _sanitize_non_negative_float(renderer_memory.get(key), digits=1)
            if val is not None:
                out[key] = val
    return out or None


def _extract_wasm_linear_memory_mb(
    renderer_memory: Mapping[str, Any] | None,
    memory_stats: Mapping[str, Any] | None = None,
) -> float | None:
    """Derive Wasm64 linear memory in MiB (rounded to 1 decimal) when byte/MiB telemetry is present."""
    for src in (renderer_memory, memory_stats):
        if not isinstance(src, Mapping):
            continue
        for key in ("wasmLinearMemoryBytes", "wasm_linear_memory_bytes"):
            raw_bytes = _sanitize_optional_non_negative_int(src.get(key))
            if raw_bytes is not None:
                return sanitize_js_heap_mb_from_bytes(raw_bytes)
        for key in ("wasm_linear_memory_mb", "wasmLinearMemoryMb"):
            raw_mb = _sanitize_non_negative_float(src.get(key), digits=1)
            if raw_mb is not None:
                return raw_mb
    return None


def _resolve_wasm_linear_memory_mb_from_report(
    report: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> float | None:
    """Resolve Wasm64 linear memory in MiB from a boot report or telemetry dict."""
    for src in (summary, report):
        for key in ("wasm_linear_memory_mb", "wasmLinearMemoryMb"):
            val = _sanitize_non_negative_float(src.get(key), digits=1)
            if val is not None:
                return val

    renderer_memory = (
        report.get("renderer_memory")
        if isinstance(report.get("renderer_memory"), Mapping)
        else (summary.get("renderer_memory") if isinstance(summary.get("renderer_memory"), Mapping) else None)
    )
    memory_stats = (
        report.get("memory_stats")
        if isinstance(report.get("memory_stats"), Mapping)
        else (summary.get("memory_stats") if isinstance(summary.get("memory_stats"), Mapping) else None)
    )
    derived = _extract_wasm_linear_memory_mb(renderer_memory, memory_stats)
    if derived is not None:
        return derived

    diag = report.get("diagnostics") if isinstance(report.get("diagnostics"), Mapping) else {}
    diag_gpu = diag.get("gpu") if isinstance(diag.get("gpu"), Mapping) else {}
    for src in (
        diag.get("gpuMemory"),
        diag_gpu.get("gpuMemory"),
        diag_gpu.get("frameStats"),
        diag,
        report.get("gpu_memory"),
        summary.get("gpu_memory"),
    ):
        if not isinstance(src, Mapping):
            continue
        for key in ("wasmLinearMemoryBytes", "wasm_linear_memory_bytes"):
            raw_bytes = _sanitize_optional_non_negative_int(src.get(key))
            if raw_bytes is not None:
                return sanitize_js_heap_mb_from_bytes(raw_bytes)
    return None


def _merge_gpu_memory_snapshots(
    acc: dict[str, int] | None,
    sample: Mapping[str, Any] | None,
) -> dict[str, int] | None:
    """Track latest live GPU counters and monotonic peak counters across session polls."""
    if not isinstance(sample, Mapping) or not sample:
        return acc
    merged: dict[str, int] = dict(acc) if acc else {}
    for key in (
        "liveBufferBytes",
        "liveTextureBytes",
        "stagingPoolBytes",
        "pendingDeferredDestroys",
        "pendingDeferredDestroyBytes",
        "vramBytes",
        "totalLiveGpuBytes",
    ):
        val = _sanitize_optional_non_negative_int(sample.get(key))
        if val is not None:
            merged[key] = val
    for peak_key, live_key in (
        ("peakBufferBytes", "liveBufferBytes"),
        ("peakTextureBytes", "liveTextureBytes"),
    ):
        candidates = [
            v
            for v in (
                merged.get(peak_key),
                _sanitize_optional_non_negative_int(sample.get(peak_key)),
                _sanitize_optional_non_negative_int(sample.get(live_key)),
            )
            if v is not None
        ]
        if candidates:
            merged[peak_key] = max(candidates)
    flushes = _sanitize_optional_non_negative_int(sample.get("deferredHighWaterFlushes"))
    if flushes is not None:
        merged["deferredHighWaterFlushes"] = max(merged.get("deferredHighWaterFlushes", 0), flushes)
    return merged or None


def _merge_renderer_memory_snapshots(
    acc: dict[str, Any] | None,
    sample: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Track latest/peak renderer & Wasm linear memory counters across session polls."""
    if not isinstance(sample, Mapping) or not sample:
        return acc
    merged: dict[str, Any] = dict(acc) if acc else {}
    for key in (
        "jsHeapUsedMb",
        "jsHeapTotalMb",
        "mainThreadJsHeapUsedMb",
        "mainThreadJsHeapTotalMb",
        "cdpTotalJsHeapUsedMb",
        "cdpTotalJsHeapTotalMb",
    ):
        val = _sanitize_non_negative_float(sample.get(key), digits=1)
        if val is not None:
            merged[key] = val
    for key in (
        "jsHeapUsedBytes",
        "jsHeapTotalBytes",
        "cdpTotalJsHeapUsedBytes",
        "cdpTotalJsHeapTotalBytes",
        "sharedModulesDeliveredToPthreads",
        "wasmLinearMemoryBytes",
    ):
        val = _sanitize_optional_non_negative_int(sample.get(key))
        if val is not None:
            prev = _sanitize_optional_non_negative_int(merged.get(key))
            merged[key] = max(prev, val) if prev is not None else val
    return merged or None


def extract_gpu_hang_recovery_from_console_lines(lines: Sequence[str] | None) -> dict[str, Any]:
    """Scan console/HUD log lines for Wave-4/Wave-5 GPU hang & recovery telemetry."""
    found: dict[str, Any] = {}
    if not lines:
        return found
    coalesced_submissions: int | None = None
    for raw_line in lines:
        if not isinstance(raw_line, str):
            continue
        for canonical, pattern in _GPU_HANG_RECOVERY_INT_KV_PATTERNS:
            m = pattern.search(raw_line)
            if m is not None:
                found[canonical] = max(int(found.get(canonical, 0)), int(m.group(1)))
        m_sub = _COALESCED_SUBMISSIONS_KV_RE.search(raw_line)
        if m_sub is not None:
            sub_val = int(m_sub.group(1))
            coalesced_submissions = sub_val if coalesced_submissions is None else max(coalesced_submissions, sub_val)
        for canonical, pattern in _GPU_HANG_RECOVERY_BOOL_KV_PATTERNS:
            m_bool = pattern.search(raw_line)
            if m_bool is not None:
                found[canonical] = m_bool.group(1).lower() == "true"
    if "coalescedPresents" not in found and coalesced_submissions is not None:
        found["coalescedPresents"] = coalesced_submissions
    return found


def _merge_gpu_hang_recovery_snapshots(
    acc: Mapping[str, Any] | None,
    sample: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Merge Wave-4/Wave-5 GPU hang & recovery snapshots across polls (max counters, latest bools)."""
    if not isinstance(sample, Mapping) or not sample:
        return dict(acc) if isinstance(acc, Mapping) and acc else None
    merged: dict[str, Any] = dict(acc) if isinstance(acc, Mapping) else {}
    for canonical, _ in GPU_HANG_RECOVERY_INT_KEYS:
        val = _sanitize_optional_non_negative_int(sample.get(canonical))
        if val is not None:
            prev = _sanitize_optional_non_negative_int(merged.get(canonical))
            merged[canonical] = max(prev, val) if prev is not None else val
    for canonical, _ in GPU_HANG_RECOVERY_BOOL_KEYS:
        raw = sample.get(canonical)
        if isinstance(raw, bool):
            merged[canonical] = raw
    return merged or None


def _extract_gpu_hang_recovery_stats(
    session: BrowserSessionResult,
    probe: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract Wave-4/Wave-5 GPU hang & recovery telemetry from probe, session, or logs."""
    probe_map = probe if isinstance(probe, Mapping) else (
        session.final_probe if isinstance(session.final_probe, Mapping) else {}
    )
    raw_boot = probe_map.get("bootState")
    if not isinstance(raw_boot, Mapping):
        raw_boot = probe_map.get("boot_state")
    boot_state = raw_boot if isinstance(raw_boot, Mapping) else {}
    gpu = boot_state.get("gpu") if isinstance(boot_state.get("gpu"), Mapping) else {}
    diag = probe_map.get("diagnostics") if isinstance(probe_map.get("diagnostics"), Mapping) else {}
    diag_gpu = diag.get("gpu") if isinstance(diag.get("gpu"), Mapping) else {}
    probe_gpu = probe_map.get("gpu") if isinstance(probe_map.get("gpu"), Mapping) else {}

    probe_sources: list[Mapping[str, Any]] = []
    for candidate in (
        probe_map.get("gpuHangRecovery"),
        gpu,
        gpu.get("frameStats"),
        gpu.get("shaderStreaming"),
        gpu.get("deviceLifecycle"),
        boot_state.get("shaderStreaming"),
        boot_state.get("deviceLifecycle"),
        boot_state.get("loader"),
        boot_state,
        diag_gpu,
        diag_gpu.get("frameStats"),
        diag.get("shaderStreaming"),
        diag.get("deviceLifecycle"),
        diag,
        probe_gpu,
        probe_map,
    ):
        if isinstance(candidate, Mapping):
            probe_sources.append(candidate)

    all_int_sources: list[Mapping[str, Any]] = list(probe_sources)
    if isinstance(session.gpu_hang_recovery, Mapping):
        all_int_sources.append(session.gpu_hang_recovery)

    collected_ints: dict[str, list[int]] = {canonical: [] for canonical, _ in GPU_HANG_RECOVERY_INT_KEYS}
    coalesced_submissions: list[int] = []
    for src in all_int_sources:
        for canonical, aliases in GPU_HANG_RECOVERY_INT_KEYS:
            for key in aliases:
                val = _sanitize_optional_non_negative_int(src.get(key))
                if val is not None:
                    collected_ints[canonical].append(val)
                    break
        for key in _COALESCED_PRESENT_SUBMISSIONS_ALIASES:
            val = _sanitize_optional_non_negative_int(src.get(key))
            if val is not None:
                coalesced_submissions.append(val)
                break

    collected_bools: dict[str, bool] = {}
    for canonical, aliases in GPU_HANG_RECOVERY_BOOL_KEYS:
        for src in probe_sources:
            matched = False
            for key in aliases:
                raw_val = src.get(key)
                if isinstance(raw_val, bool):
                    collected_bools[canonical] = raw_val
                    matched = True
                    break
            if matched:
                break
        if canonical not in collected_bools and isinstance(session.gpu_hang_recovery, Mapping):
            raw_val = session.gpu_hang_recovery.get(canonical)
            if isinstance(raw_val, bool):
                collected_bools[canonical] = raw_val

    log_sources: list[Sequence[str]] = [session.console_lines]
    hud = probe_map.get("hud")
    if isinstance(hud, Mapping) and isinstance(hud.get("logLines"), list):
        log_sources.append([str(x) for x in hud["logLines"]])
    log_bools: dict[str, bool] = {}
    for lines in log_sources:
        parsed = extract_gpu_hang_recovery_from_console_lines(lines)
        for canonical, _ in GPU_HANG_RECOVERY_INT_KEYS:
            if canonical in parsed and isinstance(parsed[canonical], int):
                collected_ints[canonical].append(parsed[canonical])
        for canonical, _ in GPU_HANG_RECOVERY_BOOL_KEYS:
            if canonical in parsed and isinstance(parsed[canonical], bool):
                log_bools[canonical] = parsed[canonical]

    out: dict[str, Any] = {}
    for canonical, _ in GPU_HANG_RECOVERY_INT_KEYS:
        if collected_ints[canonical]:
            out[canonical] = max(collected_ints[canonical])
    if "coalescedPresents" not in out and coalesced_submissions:
        out["coalescedPresents"] = max(coalesced_submissions)
    for canonical, _ in GPU_HANG_RECOVERY_BOOL_KEYS:
        if canonical in collected_bools:
            out[canonical] = collected_bools[canonical]
        elif canonical in log_bools:
            out[canonical] = log_bools[canonical]
    return out


def _sample_present_record(probe: Mapping[str, Any], index: int, wall_ms: float) -> dict[str, Any]:
    counts = _extract_gpu_counts(probe)
    present_count = _extract_present_count(probe)
    return {
        "index": index,
        "wall_ms": round(wall_ms, 2),
        "present_count": present_count,
        "dispatches": 0,
        "import_calls": 0,
        "counters": {
            "draws_real_pack": counts["realPackDrawCount"],
            "draws_fallback": counts["fallbackDrawCount"],
            "draws_skipped": counts["skippedDrawCount"],
            "gpu_validation_errors": counts["validationErrorCount"],
        },
    }


def _import_pil_image() -> Any:
    """Return `PIL.Image` module if Pillow is installed, else `None`."""
    try:
        from PIL import Image  # type: ignore[import-not-found]

        return Image
    except ImportError:
        return None


def check_canvas_non_black(
    image_bytes: bytes,
    *,
    canvas_min_x: int = CANVAS_MIN_X,
    pil_image_mod: Any | None = None,
    _auto_import_pil: bool = True,
) -> bool | None:
    """Check whether RGB pixels at `x >= canvas_min_x` have any non-zero channel.

    Returns `True` when at least one pixel in `x >= canvas_min_x` has a non-zero
    RGB value, `False` when all pixels in that region are pure black (or the image
    width is `<= canvas_min_x`), and `None` when Pillow is unavailable or the
    image bytes cannot be decoded.
    """
    img_mod = pil_image_mod
    if img_mod is None and _auto_import_pil:
        img_mod = _import_pil_image()
    if img_mod is None:
        return None
    try:
        with img_mod.open(io.BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB")
            width, height = rgb.size
            if width <= canvas_min_x or height <= 0:
                return False
            cropped = rgb.crop((canvas_min_x, 0, width, height))
            extrema = cropped.getextrema()
    except Exception:
        return None
    if not extrema:
        return False
    for channel in extrema:
        if isinstance(channel, (tuple, list)) and len(channel) >= 2:
            if channel[1] > 0:
                return True
        elif isinstance(channel, (int, float)) and channel > 0:
            return True
    return False


_FRAME_FILE_RE = re.compile(r"^frame_(\d+)\.(?:jpg|png)$")


def _list_numbered_frames(frames_dir: Path, ext: str) -> list[tuple[int, Path]]:
    numbered: list[tuple[int, Path]] = []
    suffix = f".{ext}"
    for candidate in frames_dir.glob(f"frame_*{suffix}"):
        if not candidate.is_file():
            continue
        match = _FRAME_FILE_RE.match(candidate.name)
        if match is not None:
            numbered.append((int(match.group(1)), candidate))
    numbered.sort(key=lambda item: item[0])
    return numbered


def find_first_non_black_frame_number(
    frames: Sequence[tuple[int, Path]],
    *,
    canvas_min_x: int = CANVAS_MIN_X,
    pil_image_mod: Any | None = None,
    _auto_import_pil: bool = True,
) -> tuple[int | None, int]:
    """Return `(first_non_black_frame_number, skipped_leading_black_count)`.

    Returns `(None, 0)` when Pillow is unavailable, no frames exist, or every
    captured frame is black so callers fall back to encoding all frames cleanly.
    """
    if not frames:
        return None, 0
    img_mod = pil_image_mod
    if img_mod is None and _auto_import_pil:
        img_mod = _import_pil_image()
    if img_mod is None:
        return None, 0

    skipped = 0
    for frame_num, frame_path in frames:
        try:
            raw_bytes = frame_path.read_bytes()
        except OSError:
            return (frame_num, skipped) if skipped > 0 else (None, 0)
        non_black = check_canvas_non_black(
            raw_bytes,
            canvas_min_x=canvas_min_x,
            pil_image_mod=img_mod,
            _auto_import_pil=False,
        )
        if non_black is True:
            return frame_num, skipped
        if non_black is None:
            return (frame_num, skipped) if skipped > 0 else (None, 0)
        skipped += 1
    return None, 0


def _format_ffmpeg_fps(fps: float) -> str:
    """Format a validated positive finite FPS value for ffmpeg `-framerate`."""
    rounded = round(fps, 3)
    if rounded > 0.0:
        return str(rounded)
    text = f"{fps:.10f}".rstrip("0").rstrip(".")
    return text if text and text != "0" else f"{fps:.16f}".rstrip("0").rstrip(".")


def _is_valid_frame_file(path: Path, ext: str) -> bool:
    """Return True when `path` is a readable, non-empty, structurally complete PNG/JPEG frame."""
    try:
        st = path.stat()
    except OSError:
        return False
    if st.st_size <= 0:
        return False
    try:
        with path.open("rb") as fh:
            if ext == "png":
                if st.st_size < len(_PNG_SIGNATURE) + len(_PNG_IEND_CHUNK):
                    return False
                if fh.read(len(_PNG_SIGNATURE)) != _PNG_SIGNATURE:
                    return False
                tail_len = min(st.st_size, 32)
                fh.seek(st.st_size - tail_len)
                return _PNG_IEND_CHUNK in fh.read(tail_len)
            if ext == "jpg":
                if st.st_size < 4:
                    return False
                if fh.read(2) != b"\xff\xd8":
                    return False
                tail_len = min(st.st_size, 16)
                fh.seek(st.st_size - tail_len)
                return fh.read(tail_len).rstrip(b"\x00").endswith(b"\xff\xd9")
    except OSError:
        return False
    return True


def encode_frames_to_mp4(
    frames_dir: Path,
    out_mp4: Path,
    *,
    fps: float = 1.0,
    skip_black: bool = False,
    canvas_min_x: int = CANVAS_MIN_X,
    pil_image_mod: Any | None = None,
    _auto_import_pil: bool = True,
    runner: CommandRunner = run_command,
    which_fn: WhichFn = shutil.which,
) -> tuple[bool, str | None]:
    """Encode captured `frame_0001.jpg` / `frame_0001.png` screenshots into an H.264 MP4 using `ffmpeg`."""
    if fps is None:
        raise RunnerError("--mp4-fps must be a positive finite number")
    clean_fps = validate_mp4_fps(fps)
    assert clean_fps is not None
    ffmpeg = which_fn("ffmpeg")
    if not ffmpeg:
        return False, "ffmpeg not found on PATH; skipping MP4 encoding"
    if not frames_dir.is_dir():
        return False, "no captured JPEG frames found for MP4 encoding"
    jpg_frames = _list_numbered_frames(frames_dir, "jpg")
    png_frames = _list_numbered_frames(frames_dir, "png") if not jpg_frames else []
    if jpg_frames:
        ext = "jpg"
        pattern = "frame_%04d.jpg"
        numbered_frames = jpg_frames
    elif png_frames:
        ext = "png"
        pattern = "frame_%04d.png"
        numbered_frames = png_frames
    else:
        return False, "no captured JPEG frames found for MP4 encoding"

    valid_frames = [(num, path) for num, path in numbered_frames if _is_valid_frame_file(path, ext)]
    if not valid_frames:
        return False, "no valid captured frames found for MP4 encoding"

    needs_staging = len(valid_frames) < len(numbered_frames)
    stage_ctx: tempfile.TemporaryDirectory[str] | None = None
    try:
        if needs_staging:
            stage_ctx = tempfile.TemporaryDirectory(prefix="playgta6-mp4-frames-")
            stage_dir = Path(stage_ctx.name)
            staged_frames: list[tuple[int, Path]] = []
            for idx, (_orig_num, src_path) in enumerate(valid_frames, start=1):
                dst_path = stage_dir / f"frame_{idx:04d}.{ext}"
                try:
                    os.link(src_path, dst_path)
                except OSError:
                    shutil.copy2(src_path, dst_path)
                staged_frames.append((idx, dst_path))
            effective_frames_dir = stage_dir
            effective_frames = staged_frames
        else:
            effective_frames_dir = frames_dir
            effective_frames = valid_frames

        start_number: int | None = None
        if skip_black:
            first_non_black, skipped_count = find_first_non_black_frame_number(
                effective_frames,
                canvas_min_x=canvas_min_x,
                pil_image_mod=pil_image_mod,
                _auto_import_pil=_auto_import_pil,
            )
            if first_non_black is not None and skipped_count > 0:
                start_number = first_non_black

        rate_str = _format_ffmpeg_fps(clean_fps)
        cmd = [
            ffmpeg,
            "-y",
            "-framerate",
            rate_str,
        ]
        if start_number is not None:
            cmd += ["-start_number", str(start_number)]
        cmd += [
            "-i",
            str(effective_frames_dir / pattern),
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
        rc = runner(cmd, frames_dir.parent, frames_dir.parent / "ffmpeg.log", 120.0)
        if rc != 0 or not out_mp4.is_file():
            return False, f"ffmpeg exited with code {rc}"
        return True, None
    finally:
        if stage_ctx is not None:
            stage_ctx.cleanup()


def _cpu_profile_window_arg(spec: str) -> str:
    try:
        browser_cpu_profile.parse_window(spec)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return spec


def run_browser_session(
    *,
    repo: Path,
    run_dir: Path,
    chrome_path: Path,
    port: int,
    boot_dir: Path | None,
    game_dir: Path | None,
    shaders_dir: Path | None,
    duration_s: float,
    headless: bool,
    smoke: bool,
    send_input: bool,
    capture_frames: bool | Path | str | None,
    frame_interval_s: float,
    encode_mp4: bool,
    mp4_fps: float | None = None,
    mp4_skip_black: bool = False,
    hide_hud: bool = False,
    hold_until_visible: str | None = None,
    capture_frames_dir: Path | None = None,
    capture_interval_sec: float | None = None,
    input_script: str | None = None,
    stream_threshold_mb: float | None = None,
    low_ram: bool = False,
    wasm_memory_saver: bool = True,
    wasm_no_tier_up: bool = False,
    wasm_max_committed_code_mb: int | None = None,
    safe_skips: bool = False,
    skip_shaders: Sequence[str] | None = None,
    console_wasm_log: bool | None = None,
    visual_probe: bool = False,
    compute_no_skip: bool = False,
    pipeline_warm_query: Sequence[tuple[str, str]] = (),
    screenshot_at: Sequence[str] | str | None = None,
    cpu_profile: str | None = None,
    chrome_trace: str | None = None,
    boot_options: Mapping[str, Any] | None = None,
    dump_pipelines: bool = False,
    allow_dump_dir: Path | None = None,
    dump_flush_wait_s: float = DEFAULT_DUMP_FLUSH_WAIT_S,
    quiet_server: bool = False,
    allow_stale: bool = False,
    user_data_dir: Path | None = None,
    cleanup_user_data_dir: bool = True,
    save_warm_list: Path | None = None,
    log_prefix: str = "",
    web_dir: Path | None = None,
    bcpack_tables_path: Path | None = None,
    luma: luma_sampler.LumaSampler | None = None,
    runner: CommandRunner = run_command,
    popen_fn: Callable[..., Any] = subprocess.Popen,
    cdp_factory: Callable[[str], CdpClient] = CdpClient,
    wait_server_fn: Callable[..., dict[str, Any]] = wait_for_server_ready,
    wait_cdp_fn: Callable[..., str] = wait_for_cdp_page_ws,
    which_fn: WhichFn = shutil.which,
    host_memory_sampler_factory: Callable[..., Any] | None = None,
) -> BrowserSessionResult:
    """Start `serve_local.py` + Chrome, drive CDP for `duration_s`, and always clean up."""
    host = "127.0.0.1"
    server_port = port if port > 0 else find_free_port(host)
    cdp_port = find_free_port(host)
    clean_input_script = validate_input_script_preset(input_script)
    clean_threshold_mb = validate_stream_threshold_mb(stream_threshold_mb)
    clean_mp4_fps = validate_mp4_fps(mp4_fps)
    clean_hold_until_visible = validate_hold_until_visible(hold_until_visible)
    clean_skip_shaders = validate_skip_shaders(skip_shaders)
    effective_console_wasm_log = resolve_console_wasm_log(console_wasm_log, smoke=smoke)
    screenshot_triggers = validate_screenshot_at_specs(screenshot_at)
    cpu_profile_window = browser_cpu_profile.parse_window(cpu_profile) if cpu_profile else None
    cpu_profiler: browser_cpu_profile.TraceCpuProfiler | None = None
    chrome_trace_window = browser_cpu_profile.parse_window(chrome_trace) if chrome_trace else None
    chrome_tracer: browser_cpu_profile.TraceCpuProfiler | None = None
    if (
        cpu_profile_window is not None
        and chrome_trace_window is not None
        and browser_cpu_profile.windows_overlap(cpu_profile_window, chrome_trace_window)
    ):
        raise RunnerError("--cpu-profile and --chrome-trace windows overlap (one Chrome trace at a time)")
    screenshot_schedule = (
        browser_screenshots.ScreenshotSchedule(
            [t.raw for t in screenshot_triggers],
            run_dir=run_dir,
        )
        if screenshot_triggers
        else None
    )
    effective_safe_skips = bool(safe_skips)
    effective_hide_hud = bool(hide_hud)
    effective_mp4_skip_black = bool(mp4_skip_black)
    effective_canvas_min_x = 0 if effective_hide_hud else CANVAS_MIN_X
    effective_dump_pipelines = bool(
        dump_pipelines
        or allow_dump_dir is not None
        or (isinstance(boot_options, Mapping) and bool(boot_options.get("dump_pipelines_dir")))
    )
    effective_dump_dir: Path | None = (
        allow_dump_dir
        if allow_dump_dir is not None
        else (run_dir / DEFAULT_DUMP_SUBDIR_NAME if effective_dump_pipelines else None)
    )
    # Never dispatch conflicting CDP Enter presses when a browser-side --input-script drives input
    # (interactive-yield presets like chrome-menu-flow-6 cancel on synthetic Enter events).
    cdp_send_input = bool(send_input) and (clean_input_script is None)
    input_mode = "input-script" if clean_input_script is not None else ("cdp-enter" if cdp_send_input else "none")
    target_url = build_target_url(
        host,
        server_port,
        smoke=smoke,
        input_script=clean_input_script,
        stream_threshold_mb=clean_threshold_mb,
        hide_hud=effective_hide_hud,
        hold_until_visible=clean_hold_until_visible,
        dump_pipelines=effective_dump_pipelines,
        low_ram=bool(low_ram),
        safe_skips=effective_safe_skips,
        skip_shaders=clean_skip_shaders,
        console_wasm_log=effective_console_wasm_log,
        visual_probe=bool(visual_probe),
        compute_no_skip=bool(compute_no_skip),
        pipeline_warm_query=pipeline_warm_query,
    )

    if capture_frames_dir is not None:
        resolved_capture_dir: Path | None = resolve_against_repo(capture_frames_dir, repo)
        validate_capture_frames_dir_safety(resolved_capture_dir, repo)
        capture_enabled = True
    else:
        capture_enabled, resolved_capture_dir = validate_capture_frames_arg(capture_frames, repo)

    use_png_capture = resolved_capture_dir is not None
    if use_png_capture:
        assert resolved_capture_dir is not None
        frames_dir = resolved_capture_dir
        effective_frame_interval = validate_capture_interval_sec(
            DEFAULT_CAPTURE_INTERVAL_SEC if capture_interval_sec is None else capture_interval_sec
        )
    else:
        frames_dir = run_dir / "frames"
        effective_frame_interval = float(frame_interval_s)

    want_frames = capture_enabled or encode_mp4

    if user_data_dir is not None:
        profile_dir = Path(user_data_dir)
        profile_dir.mkdir(parents=True, exist_ok=True)
    else:
        profile_dir = Path(tempfile.mkdtemp(prefix="playgta6-chrome-profile-"))
    server_log_path = run_dir / f"{log_prefix}server.log"
    chrome_log_path = run_dir / f"{log_prefix}chrome.log"
    boot_log_path = run_dir / f"{log_prefix}boot.log"
    smoke_boot_dir: Path | None = None
    boot_options_backup: BootOptionsBackup | None = None
    stale_dump_warning: str | None = None
    server_proc: Any = None
    chrome_proc: Any = None
    crash_dirs: list[Path] = []
    crash_dump_baseline: dict[str, tuple[int, int]] = {}
    proc_guard = ProcessTreeGuard()
    chrome_guard = ProcessTreeGuard()
    host_memory_sampler: Any = None
    cdp: CdpClient | None = None
    server_log_fh = None
    chrome_log_fh = None
    boot_log_fh = None

    result = BrowserSessionResult(
        target_url=target_url,
        input_script=clean_input_script,
        send_input=bool(cdp_send_input or clean_input_script is not None),
        input_mode=input_mode,
        dump_pipelines=effective_dump_pipelines,
        stream_threshold_mb=clean_threshold_mb,
        low_ram=bool(low_ram),
        wasm_memory_saver=bool(wasm_memory_saver),
        wasm_no_tier_up=bool(wasm_no_tier_up),
        wasm_max_committed_code_mb=wasm_max_committed_code_mb,
        chrome_js_flags=list(
            resolve_chrome_js_flags(
                wasm_memory_saver=bool(wasm_memory_saver),
                wasm_no_tier_up=bool(wasm_no_tier_up),
                wasm_max_committed_code_mb=wasm_max_committed_code_mb,
            )
        ),
        safe_skips=effective_safe_skips,
        skip_shaders=list(clean_skip_shaders),
        boot_options=dict(boot_options) if boot_options is not None else None,
        capture_frames_enabled=want_frames,
        capture_frames_dir=repo_relative_label(frames_dir, repo) if want_frames else None,
        hide_hud=effective_hide_hud,
        hold_until_visible=clean_hold_until_visible,
        mp4_fps=clean_mp4_fps,
        mp4_skip_black=effective_mp4_skip_black,
        console_wasm_log=effective_console_wasm_log,
        screenshot_at=[t.tag for t in screenshot_triggers],
        user_data_dir_persisted=bool(user_data_dir is not None and not cleanup_user_data_dir),
    )

    pil_image_mod: Any = None
    start_mono = time.monotonic()
    try:
        if smoke:
            smoke_boot_dir = Path(tempfile.mkdtemp(prefix="playgta6-smoke-boot-"))
            if boot_options is not None:
                stage_boot_options_file(
                    boot_options,
                    smoke_boot_dir,
                    repo_root=repo,
                    dry_run=False,
                    check_safety=False,
                )
            effective_boot_dir: Path | None = smoke_boot_dir
            effective_game_dir: Path | None = None
        else:
            if not effective_dump_pipelines and boot_options is None and boot_dir is not None:
                stale_dump_dir = detect_stale_dump_pipelines_boot_options(boot_dir)
                if stale_dump_dir is not None:
                    stale_dump_warning = format_stale_dump_pipelines_warning(
                        boot_dir,
                        stale_dump_dir,
                        repo_root=repo,
                    )
                    result.warnings.append(stale_dump_warning)
                    print(f"[warn] {stale_dump_warning}", file=sys.stderr, flush=True)
            if boot_options is not None and boot_dir is not None:
                if effective_dump_pipelines:
                    boot_options_backup = snapshot_boot_options_file(boot_dir)
                stage_boot_options_file(
                    boot_options,
                    boot_dir,
                    repo_root=repo,
                    dry_run=False,
                    check_safety=True,
                )
            effective_boot_dir = boot_dir
            effective_game_dir = game_dir

        data_dir = repo / "local-data"
        web_dir = web_dir if web_dir is not None else repo / "web"
        server_cmd = build_server_cmd(
            repo=repo,
            host=host,
            port=server_port,
            web_dir=web_dir,
            data_dir=data_dir,
            boot_dir=effective_boot_dir,
            game_dir=effective_game_dir,
            shaders_dir=shaders_dir,
            allow_dump_dir=effective_dump_dir,
            quiet=bool(quiet_server),
            allow_stale=bool(allow_stale),
        )
        chrome_cmd = build_chrome_args(
            chrome_path,
            user_data_dir=profile_dir,
            cdp_port=cdp_port,
            headless=headless,
            initial_url="about:blank",
            low_ram=bool(low_ram),
            wasm_memory_saver=bool(wasm_memory_saver),
            wasm_no_tier_up=bool(wasm_no_tier_up),
            wasm_max_committed_code_mb=wasm_max_committed_code_mb,
        )
        result.chrome_js_flags = extract_chrome_js_flags(chrome_cmd)

        if want_frames:
            frames_dir.mkdir(parents=True, exist_ok=True)
            pil_image_mod = _import_pil_image()
            if pil_image_mod is not None:
                result.non_black_canvas_frames = 0
            else:
                result.non_black_canvas_frames = None
                result.warnings.append("Pillow (PIL) not installed; skipping non-black canvas extrema check")

        server_log_fh = server_log_path.open("wb")
        server_proc = popen_fn(
            server_cmd, cwd=repo, stdout=server_log_fh, stderr=subprocess.STDOUT,
            **bcpack_browser_config.server_popen_kwargs(bcpack_tables_path),
        )
        proc_guard.adopt(server_proc)
        result.server_ready = wait_server_fn(host, server_port, timeout_s=SERVER_READY_TIMEOUT_S, proc=server_proc)

        if user_data_dir is not None:
            wait_for_chrome_profile_unlocked(profile_dir, timeout_s=10.0)
        chrome_log_fh = chrome_log_path.open("wb")
        boot_log_fh = boot_log_path.open("w", encoding="utf-8")
        crash_dirs = crash_dump_dirs(chrome_cmd, profile_dir)
        crash_dump_baseline = snapshot_crash_dumps(crash_dirs)
        chrome_proc = popen_fn(
            chrome_cmd,
            cwd=repo,
            stdout=chrome_log_fh,
            stderr=subprocess.STDOUT,
        )
        chrome_guard.adopt(chrome_proc)
        chrome_pid = getattr(chrome_proc, "pid", None)
        valid_chrome_pid = (
            chrome_pid if isinstance(chrome_pid, int) and not isinstance(chrome_pid, bool) and chrome_pid > 0 else None
        )
        chrome_job = getattr(chrome_guard, "_job", None)
        if host_memory_sampler_factory is not None:
            host_memory_sampler = host_memory_sampler_factory(
                job_handle=chrome_job,
                root_pid=valid_chrome_pid,
            )
        elif chrome_job is not None or valid_chrome_pid is not None:
            host_memory_sampler = chrome_host_memory.ChromeHostMemorySampler(
                job_handle=chrome_job,
                root_pid=valid_chrome_pid,
            )
        ws_url = wait_cdp_fn(cdp_port, timeout_s=CDP_READY_TIMEOUT_S, proc=chrome_proc)

        cdp = cdp_factory(ws_url)
        try:
            cdp.connect()
            cdp.send("Runtime.enable")
            cdp.send("Log.enable")
            cdp.send("Page.enable")
            # Inspector.targetCrashed is only delivered once the Inspector domain is enabled; without it a
            # renderer OOM/crash looked like a silent stall (probes time out, status "ok").
            try:
                cdp.send("Inspector.enable")
            except (CdpError, TimeoutError, OSError):
                pass
            if headless:
                try:
                    cdp.send(
                        "Emulation.setDeviceMetricsOverride",
                        {
                            "width": DEFAULT_VIEWPORT_WIDTH,
                            "height": DEFAULT_VIEWPORT_HEIGHT,
                            "deviceScaleFactor": 1,
                            "mobile": False,
                            "screenWidth": DEFAULT_VIEWPORT_WIDTH,
                            "screenHeight": DEFAULT_VIEWPORT_HEIGHT,
                        },
                    )
                except (CdpError, TimeoutError, OSError):
                    pass
            try:
                cdp.send("Performance.enable")
            except (CdpError, TimeoutError, OSError):
                pass
            if host_memory_sampler is not None:
                _update_chrome_roles_from_cdp(cdp, host_memory_sampler)
            cdp.send("Page.navigate", {"url": target_url})
        except (CdpError, TimeoutError, OSError) as exc:
            result.ok = False
            result.crashed = True
            result.status = "error"
            result.exit_code = 1
            result.message = sanitize_text(str(exc))
            result.elapsed_ms = round((time.monotonic() - start_mono) * 1000.0, 2)
            return result

        nav_start = time.monotonic()
        end_time = nav_start + duration_s
        if cpu_profile_window is not None:
            cpu_profiler = browser_cpu_profile.TraceCpuProfiler(
                cpu_profile_window,
                run_dir,
                cdp_port,
                cdp_factory=cdp_factory, run_duration_s=duration_s,
                log=lambda msg: print(msg, file=sys.stderr, flush=True),
            )
        if chrome_trace_window is not None:
            chrome_tracer = browser_gpu_trace.make_tracer(
                chrome_trace_window,
                run_dir,
                cdp_port,
                cdp_factory=cdp_factory, run_duration_s=duration_s,
                log=lambda msg: print(msg, file=sys.stderr, flush=True),
            )
        next_poll = nav_start + min(DEFAULT_POLL_INTERVAL_S, duration_s)
        next_frame = nav_start + min(effective_frame_interval, duration_s) if want_frames else float("inf")
        next_input = nav_start + INPUT_START_S if cdp_send_input else float("inf")
        last_present_count = 0
        smoke_triggered = False
        observed_gpu_memory: dict[str, int] | None = None
        observed_renderer_memory: dict[str, Any] | None = None
        observed_gpu_hang_recovery: dict[str, Any] | None = None
        observed_input_script_state: dict[str, Any] | None = None
        observed_input_script_presses = 0
        seen_milestones: set[str] = set()
        host_mem_role_refresh_counter = 0

        def write_boot_log_line(line: str) -> None:
            clean = sanitize_text(line)
            result.boot_log_lines.append(clean)
            if boot_log_fh is not None:
                try:
                    boot_log_fh.write(clean + "\n")
                    boot_log_fh.flush()
                except OSError:
                    pass

        def sync_live_milestones(probe: Mapping[str, Any] | None, elapsed_s: float) -> None:
            reached = _collect_live_milestones(
                probe,
                present_count=last_present_count,
                console_lines=result.console_lines,
            )
            newly_reached = sorted(reached - seen_milestones)
            for milestone_name in newly_reached:
                seen_milestones.add(milestone_name)
                write_boot_log_line(f"[{elapsed_s:7.2f}s] [milestone] {milestone_name}")

        def sample_host_memory(*, refresh_roles: bool = False) -> None:
            if host_memory_sampler is None:
                return
            if refresh_roles and cdp is not None:
                _update_chrome_roles_from_cdp(cdp, host_memory_sampler)
            try:
                host_memory_sampler.sample()
            except Exception:
                pass

        def capture_due_screenshots(elapsed_s: float, *, is_end: bool = False) -> None:
            if screenshot_schedule is None or cdp is None:
                return
            due_tags = screenshot_schedule.due(
                elapsed_s=elapsed_s,
                frame_count=last_present_count,
                present_count=last_present_count,
                reached_milestones=seen_milestones,
                is_end=is_end,
            )
            for tag in due_tags:
                try:
                    shot = cdp.send("Page.captureScreenshot", {"format": "png"}, timeout=8.0)
                    b64_data = shot.get("data")
                    if not isinstance(b64_data, str) or not b64_data:
                        continue
                    raw_bytes = base64.b64decode(b64_data)
                    if not raw_bytes:
                        continue
                    crop_left_px = _resolve_screenshot_crop_left_px(raw_bytes, hide_hud=effective_hide_hud)
                    milestone_label = tag if tag in browser_screenshots.NAMED_SCREENSHOT_EVENTS else None
                    screenshot_schedule.save_screenshot(
                        tag,
                        raw_bytes,
                        elapsed_s=elapsed_s,
                        frame_count=last_present_count,
                        milestone=milestone_label,
                        crop_left_px=crop_left_px,
                    )
                except (CdpError, TimeoutError, ValueError, OSError):
                    pass

        def observe_probe(probe: Mapping[str, Any]) -> None:
            nonlocal observed_gpu_memory, observed_renderer_memory, observed_gpu_hang_recovery
            nonlocal observed_input_script_state, observed_input_script_presses
            sample_gpu_mem = _extract_gpu_memory_stats(result, probe)
            if sample_gpu_mem is not None:
                observed_gpu_memory = _merge_gpu_memory_snapshots(observed_gpu_memory, sample_gpu_mem)
            sample_ren_mem = _extract_renderer_memory_stats(result, probe)
            if sample_ren_mem is not None:
                observed_renderer_memory = _merge_renderer_memory_snapshots(observed_renderer_memory, sample_ren_mem)
            sample_gpu_hr = _extract_gpu_hang_recovery_stats(result, probe)
            if sample_gpu_hr:
                observed_gpu_hang_recovery = _merge_gpu_hang_recovery_snapshots(
                    observed_gpu_hang_recovery,
                    sample_gpu_hr,
                )
            script_state = _extract_input_script_state(probe)
            if script_state is not None:
                presses = max(
                    _sanitize_optional_non_negative_int(script_state.get("scriptedPressesSent")) or 0,
                    _sanitize_optional_non_negative_int(script_state.get("pressCount")) or 0,
                )
                observed_input_script_presses = max(observed_input_script_presses, presses)
                merged_state = dict(script_state)
                if observed_input_script_presses > 0:
                    merged_state["scriptedPressesSent"] = observed_input_script_presses
                observed_input_script_state = merged_state

        def capture_one_frame() -> None:
            assert cdp is not None
            try:
                cdp_params: dict[str, Any] = (
                    {"format": "png"} if use_png_capture else {"format": "jpeg", "quality": 85}
                )
                shot = cdp.send("Page.captureScreenshot", cdp_params, timeout=8.0)
                b64_data = shot.get("data")
                if isinstance(b64_data, str) and b64_data:
                    raw_bytes = base64.b64decode(b64_data)
                    if not raw_bytes:
                        return
                    idx = len(result.captured_frames) + 1
                    ext = "png" if use_png_capture else "jpg"
                    fname = f"frame_{idx:04d}.{ext}"
                    atomic_write_bytes(raw_bytes, frames_dir / fname)
                    result.captured_frames.append(fname)
                    if pil_image_mod is not None:
                        non_black = check_canvas_non_black(
                            raw_bytes,
                            canvas_min_x=effective_canvas_min_x,
                            pil_image_mod=pil_image_mod,
                            _auto_import_pil=False,
                        )
                        if non_black is True:
                            result.non_black_canvas_frames = (result.non_black_canvas_frames or 0) + 1
            except (CdpError, TimeoutError, ValueError, OSError):
                pass

        def process_events(events: Sequence[dict[str, Any]]) -> None:
            now_s = max(0.0, time.monotonic() - nav_start)
            for ev in events:
                method = ev.get("method")
                params = ev.get("params") or {}
                if method == "Runtime.consoleAPICalled":
                    line, is_err = _format_console_event(params, now_s)
                    result.console_lines.append(line)
                    raw_text = _extract_console_raw_text(params)
                    boot_line = _extract_boot_log_line(line, raw_text, now_s, is_error=is_err)
                    if boot_line is not None:
                        write_boot_log_line(boot_line)
                    adapter = extract_gpu_adapter_from_line(line)
                    if adapter is not None:
                        result.gpu_adapter = adapter
                elif method == "Runtime.exceptionThrown":
                    line = _format_exception_event(params, now_s)
                    result.console_lines.append(line)
                    result.page_errors.append(line)
                    write_boot_log_line(line)
                elif method == "Log.entryAdded":
                    entry = params.get("entry") or {}
                    lvl = str(entry.get("level") or "info")
                    txt = sanitize_text(str(entry.get("text") or ""))
                    entry_line = f"[{now_s:7.2f}s] [log.{lvl}] {txt}"
                    result.console_lines.append(entry_line)
                    boot_line = _extract_boot_log_line(
                        entry_line,
                        txt,
                        now_s,
                        is_error=(lvl.lower() in ("error", "warning")),
                    )
                    if boot_line is not None:
                        write_boot_log_line(boot_line)
                    adapter = extract_gpu_adapter_from_line(entry_line)
                    if adapter is not None:
                        result.gpu_adapter = adapter
                elif method in _CDP_CRASH_EVENTS:
                    reason = _cdp_crash_reason(method, params)
                    if reason is None:
                        continue
                    result.crashed = True
                    result.status = "error"
                    result.message = reason
                    write_boot_log_line(f"[{now_s:7.2f}s] [pageerror] {reason}")

        def evaluate_probe() -> dict[str, Any]:
            assert cdp is not None
            try:
                resp = cdp.send(
                    "Runtime.evaluate",
                    {"expression": TELEMETRY_PROBE_JS, "returnByValue": True},
                    timeout=CDP_PROBE_TIMEOUT_S,
                )
                val = (resp.get("result") or {}).get("value")
                return val if isinstance(val, dict) else {}
            except (CdpError, TimeoutError, OSError):
                return {}

        while time.monotonic() < end_time and not result.crashed:
            if chrome_proc.poll() is not None:
                result.crashed = True
                result.status = "error"
                result.message = f"Chrome exited early with code {chrome_proc.returncode}"
                break

            now = time.monotonic()
            sleep_for = min(0.15, max(0.0, end_time - now))
            process_events(cdp.drain_events(timeout=sleep_for))
            if not result.crashed and getattr(cdp, "connection_lost", False):
                # The page target went away under us (renderer crash/OOM, no Inspector event): from here
                # drain_events() would return nothing forever and the run would end as "ok".
                result.crashed = True
                result.status = "error"
                result.message = "page DevTools connection closed while Chrome was still running (renderer gone)"
                write_boot_log_line(
                    f"[{max(0.0, time.monotonic() - nav_start):7.2f}s] [pageerror] {result.message}"
                )
                break
            now = time.monotonic()
            elapsed_now_s = max(0.0, now - nav_start)
            if luma is not None:
                luma.tick(elapsed_now_s, cdp, result.final_probe)
            # Non-overlapping windows: the later trace starts once the earlier one is collected.
            if cpu_profiler is not None and not (chrome_tracer is not None and chrome_tracer.busy()):
                cpu_profiler.tick(elapsed_now_s)
            if chrome_tracer is not None and not (cpu_profiler is not None and cpu_profiler.busy()):
                chrome_tracer.tick(elapsed_now_s)

            if now >= next_poll:
                probe = evaluate_probe()
                if probe:
                    result.final_probe = probe
                    observe_probe(probe)
                    if smoke and not smoke_triggered and probe.get("readyState") in ("interactive", "complete"):
                        state = (probe.get("bootState") or {}).get("sessionState")
                        if state and state != "running_smoke":
                            try:
                                cdp.send(
                                    "Runtime.evaluate",
                                    {"expression": FORCE_SMOKE_JS, "awaitPromise": True, "returnByValue": True},
                                    timeout=5.0,
                                )
                            except (CdpError, TimeoutError, OSError):
                                pass
                        smoke_triggered = True
                    present_count = _extract_present_count(probe)
                    wall_ms = (now - nav_start) * 1000.0
                    if present_count > last_present_count:
                        if result.first_present_ms is None:
                            result.first_present_ms = round(wall_ms, 2)
                        result.presents.append(_sample_present_record(probe, len(result.presents), wall_ms))
                        last_present_count = present_count
                    sync_live_milestones(probe, elapsed_now_s)
                    host_mem_role_refresh_counter += 1
                    sample_host_memory(refresh_roles=(host_mem_role_refresh_counter % 4 == 1))
                    capture_due_screenshots(elapsed_now_s, is_end=False)
                    tracer = probe.get("tracerSummary") or {}
                    last_trap = tracer.get("lastTrap") if isinstance(tracer, Mapping) else None
                    if isinstance(last_trap, Mapping) and last_trap.get("fatal") is True:
                        result.status = "fault"
                        result.message = sanitize_text(str(last_trap.get("message") or last_trap.get("kind") or "fatal trap"))
                        break
                else:
                    sync_live_milestones(None, elapsed_now_s)
                    sample_host_memory(refresh_roles=False)
                    capture_due_screenshots(elapsed_now_s, is_end=False)
                next_poll = now + DEFAULT_POLL_INTERVAL_S
            elif screenshot_schedule is not None:
                sync_live_milestones(None, elapsed_now_s)
                capture_due_screenshots(elapsed_now_s, is_end=False)

            if cdp_send_input and now >= next_input:
                try:
                    cdp.send(
                        "Input.dispatchKeyEvent",
                        {"type": "rawKeyDown", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13},
                        timeout=3.0,
                    )
                    time.sleep(min(INPUT_HOLD_S, max(0.0, end_time - time.monotonic())))
                    cdp.send(
                        "Input.dispatchKeyEvent",
                        {"type": "keyUp", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13},
                        timeout=3.0,
                    )
                    result.cdp_inputs_sent += 1
                    result.scripted_inputs_sent = result.cdp_inputs_sent + observed_input_script_presses
                except (CdpError, TimeoutError, OSError):
                    pass
                next_input = now + INPUT_PERIOD_S

            if want_frames and now >= next_frame:
                capture_one_frame()
                next_frame = now + effective_frame_interval

        if cpu_profiler is not None:
            cpu_profiler.finish(max(0.0, time.monotonic() - nav_start))
            result.cpu_profile = cpu_profiler.report()
        if chrome_tracer is not None:
            # Ends early (and still saves) when the run stopped before the window closed, e.g. on a trap.
            chrome_tracer.finish(max(0.0, time.monotonic() - nav_start))
            result.chrome_trace = chrome_tracer.report()
        # Final telemetry sample + drain (plus one short flush cycle when --dump-pipelines is active
        # so loader.js's periodic MEMFS /pg6_dump syncer completes its HTTP POSTs to serve_local.py).
        if not result.crashed:
            if effective_dump_pipelines and dump_flush_wait_s > 0.0:
                try:
                    cdp.send(
                        "Runtime.evaluate",
                        {"expression": FLUSH_PIPELINE_DUMPS_JS, "awaitPromise": True, "returnByValue": True},
                        timeout=5.0,
                    )
                except (CdpError, TimeoutError, OSError):
                    pass
                flush_deadline = time.monotonic() + float(dump_flush_wait_s)
                while time.monotonic() < flush_deadline and not result.crashed:
                    if chrome_proc.poll() is not None:
                        break
                    remaining = max(0.0, flush_deadline - time.monotonic())
                    process_events(cdp.drain_events(timeout=min(0.15, remaining)))
            process_events(cdp.drain_events(timeout=0.05))
            if want_frames and not result.captured_frames:
                capture_one_frame()
            final_probe = evaluate_probe()
            final_elapsed_s = max(0.0, time.monotonic() - nav_start)
            if final_probe:
                result.final_probe = final_probe
                observe_probe(final_probe)
                present_count = _extract_present_count(final_probe)
                wall_ms = final_elapsed_s * 1000.0
                if present_count > last_present_count:
                    if result.first_present_ms is None:
                        result.first_present_ms = round(wall_ms, 2)
                    result.presents.append(_sample_present_record(final_probe, len(result.presents), wall_ms))
                    last_present_count = present_count
            sync_live_milestones(final_probe or result.final_probe, final_elapsed_s)
            sample_host_memory(refresh_roles=True)
            capture_due_screenshots(final_elapsed_s, is_end=True)
            # CDP Performance.getMetrics captures multi-isolate JSHeapUsedSize / JSHeapTotalSize;
            # keep these under cdpTotalJsHeap* so they never clobber main-thread performance.memory.
            try:
                perf_resp = cdp.send("Performance.getMetrics", timeout=3.0)
                metrics_list = perf_resp.get("metrics") if isinstance(perf_resp, Mapping) else None
                if isinstance(metrics_list, list):
                    perf_map = {
                        str(item.get("name")): item.get("value")
                        for item in metrics_list
                        if isinstance(item, Mapping) and item.get("name")
                    }
                    cdp_used = _sanitize_optional_non_negative_int(perf_map.get("JSHeapUsedSize"))
                    cdp_total = _sanitize_optional_non_negative_int(perf_map.get("JSHeapTotalSize"))
                    if cdp_used is not None or cdp_total is not None:
                        cdp_used_mb = sanitize_js_heap_mb_from_bytes(cdp_used) if cdp_used is not None else None
                        cdp_total_mb = sanitize_js_heap_mb_from_bytes(cdp_total) if cdp_total is not None else None
                        observed_renderer_memory = _merge_renderer_memory_snapshots(
                            observed_renderer_memory,
                            {
                                **({"cdpTotalJsHeapUsedBytes": cdp_used} if cdp_used is not None else {}),
                                **({"cdpTotalJsHeapUsedMb": cdp_used_mb} if cdp_used_mb is not None else {}),
                                **({"cdpTotalJsHeapTotalBytes": cdp_total} if cdp_total is not None else {}),
                                **({"cdpTotalJsHeapTotalMb": cdp_total_mb} if cdp_total_mb is not None else {}),
                            },
                        )
            except (CdpError, TimeoutError, OSError):
                pass

        if host_memory_sampler is not None:
            try:
                hm_summary = host_memory_sampler.summary()
            except Exception:
                hm_summary = None
            if isinstance(hm_summary, Mapping) and hm_summary.get("available"):
                peak_snap = hm_summary.get("peak") if isinstance(hm_summary.get("peak"), Mapping) else {}
                peak_gpu = peak_snap.get("gpu") if isinstance(peak_snap.get("gpu"), Mapping) else {}
                has_real_data = (
                    host_memory_sampler_factory is not None
                    or int(peak_snap.get("process_count") or 0) > 0
                    or bool(peak_gpu.get("available"))
                )
                if has_real_data:
                    result.host_memory = dict(hm_summary)
        if screenshot_schedule is not None:
            result.screenshots = screenshot_schedule.summary()

        result.elapsed_ms = round((time.monotonic() - start_mono) * 1000.0, 2)
        result.input_script_presses_sent = observed_input_script_presses
        result.input_script_state = observed_input_script_state
        result.scripted_inputs_sent = result.cdp_inputs_sent + observed_input_script_presses
        if result.gpu_adapter is None:
            result.gpu_adapter = _extract_gpu_adapter(result)
        if result.gpu_adapter is None and chrome_log_fh is not None:
            try:
                chrome_log_fh.flush()
                if chrome_log_path.is_file():
                    chrome_log_lines = chrome_log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    result.gpu_adapter = extract_gpu_adapter_from_console_lines(chrome_log_lines)
            except OSError:
                pass
        result.first_visible_frame_s, result.black_loading_s = _extract_visible_frame_timing(result)
        result.js_heap_used_mb, result.js_heap_total_mb = _extract_js_heap_mb(result)
        audio_metrics = _extract_audio_metrics(result)
        result.audio_ring_attached = audio_metrics["audio_ring_attached"]
        result.audio_frames_drained = audio_metrics["audio_frames_drained"]
        result.audio_guest_frames_drained = audio_metrics["audio_guest_frames_drained"]
        result.audio_context_state = audio_metrics["audio_context_state"]
        result.audio_output_state = audio_metrics["audio_output_state"]
        result.audio_worklet_sab_attached = audio_metrics["audio_worklet_sab_attached"]
        result.audio_sample_rate = audio_metrics["audio_sample_rate"]
        result.playability_state, result.m4_milestones, _m4_observed = _extract_m4_telemetry(
            result,
            present_count=max(len(result.presents), _extract_present_count(result.final_probe)),
        )
        result.opfs_telemetry = _extract_opfs_telemetry(result)
        if observed_gpu_memory is not None:
            result.gpu_memory = observed_gpu_memory
        result.gpu_memory = _extract_gpu_memory_stats(result)
        if observed_renderer_memory is not None:
            result.renderer_memory = observed_renderer_memory
        result.renderer_memory = _extract_renderer_memory_stats(
            result,
            js_heap_used_mb=result.js_heap_used_mb,
            js_heap_total_mb=result.js_heap_total_mb,
        )
        if observed_gpu_hang_recovery is not None:
            result.gpu_hang_recovery = observed_gpu_hang_recovery
        result.gpu_hang_recovery = _extract_gpu_hang_recovery_stats(result) or None
        if result.js_heap_used_mb is None and isinstance(result.renderer_memory, Mapping):
            result.js_heap_used_mb = _sanitize_non_negative_float(result.renderer_memory.get("jsHeapUsedMb"), digits=1)
        if result.js_heap_total_mb is None and isinstance(result.renderer_memory, Mapping):
            result.js_heap_total_mb = _sanitize_non_negative_float(result.renderer_memory.get("jsHeapTotalMb"), digits=1)
        result.present_fps_avg = _extract_present_fps_avg(result)
        rolling_fps = _extract_rolling_fps_stats(result)
        result.fps_steady_avg = rolling_fps["fps_steady_avg"]
        result.fps_p50_window = rolling_fps["fps_p50_window"]
        result.fps_max_window = rolling_fps["fps_max_window"]
        result.windows_ge_30fps_pct = rolling_fps["windows_ge_30fps_pct"]
        if result.crashed:
            result.ok = False
            result.exit_code = 1
        elif result.status == "fault":
            result.exit_code = 0

        if encode_mp4:
            effective_mp4_fps = (
                clean_mp4_fps
                if clean_mp4_fps is not None
                else max(1.0, round(1.0 / max(effective_frame_interval, 0.1), 3))
            )
            ok_mp4, mp4_warn = encode_frames_to_mp4(
                frames_dir,
                run_dir / "capture.mp4",
                fps=effective_mp4_fps,
                skip_black=effective_mp4_skip_black,
                canvas_min_x=effective_canvas_min_x,
                pil_image_mod=pil_image_mod,
                _auto_import_pil=False,
                runner=runner,
                which_fn=which_fn,
            )
            if ok_mp4:
                result.mp4_path = "capture.mp4"
            elif mp4_warn:
                result.warnings.append(mp4_warn)
                print(f"[warn] {mp4_warn}", file=sys.stderr)

        return result
    finally:
        if host_memory_sampler is not None:
            try:
                host_memory_sampler.close()
            except Exception:
                pass
        _close_chrome_gracefully_and_reap(cdp, chrome_proc, chrome_guard)
        # Crashpad writes its dump a moment after the crash and finishes with the browser: only now is
        # the dump dir complete. A crash that never showed up over CDP still must not read as "ok".
        if crash_dirs:
            new_dumps = find_new_crash_dumps(crash_dirs, crash_dump_baseline)
            if new_dumps:
                note = f"Chrome wrote {len(new_dumps)} new crash dump(s) during the run: {', '.join(new_dumps[:5])}"
                result.warnings.append(note)
                if not result.crashed:
                    result.crashed = True
                    result.ok = False
                    result.exit_code = 1
                    result.status = "error"
                    result.message = note
        terminate_process(server_proc)
        proc_guard.close()
        if effective_dump_pipelines and effective_dump_dir is not None:
            result.pipeline_dump = summarize_pipeline_dump_dir(effective_dump_dir, repo)
        if server_proc is not None:
            wait_for_port_released(host, server_port)
        for fh in (boot_log_fh, chrome_log_fh, server_log_fh):
            if fh is not None:
                try:
                    fh.close()
                except OSError:
                    pass
        if save_warm_list is not None:  # Chrome has exited: the profile's OPFS is complete
            collect_warm_list.save_for_run(profile_dir, save_warm_list, result.warnings)
        if cleanup_user_data_dir:
            wait_for_chrome_profile_unlocked(profile_dir, timeout_s=2.0)
            shutil.rmtree(profile_dir, ignore_errors=True)
        else:
            wait_for_chrome_profile_unlocked(profile_dir, timeout_s=10.0)
        if smoke_boot_dir is not None:
            shutil.rmtree(smoke_boot_dir, ignore_errors=True)
        if boot_options_backup is not None:
            restore_boot_options_file(boot_options_backup, repo_root=repo)


# ---------------------------------------------------------------------------
# Report synthesis (playgta6-boot-report v2) & digest
# ---------------------------------------------------------------------------

SAMPLE_TYPE_HINTS_FILENAME = browser_boot_diagnostics.SAMPLE_TYPE_HINTS_FILENAME
SAMPLE_TYPE_HINTS_MAX = browser_boot_diagnostics.SAMPLE_TYPE_HINTS_MAX
NON_INTEGER_SLOTS_MAX = browser_boot_diagnostics.NON_INTEGER_SLOTS_MAX
_normalize_sample_type_hints = browser_boot_diagnostics.normalize_sample_type_hints
_normalize_non_integer_slots = browser_boot_diagnostics.normalize_non_integer_slots
format_sample_type_hints_json = browser_boot_diagnostics.format_sample_type_hints_json


def write_sample_type_hints_from_report(
    run_dir: Path,
    report: dict[str, Any] | None,
    *,
    write_file: bool = True,
) -> Path | None:
    """Extract `render_state.sampleTypeHints` (and `nonIntegerSlots`) to `<run_dir>/sample_type_hints.json`."""
    if not isinstance(report, dict):
        return None
    render_state = report.get("render_state")
    if not isinstance(render_state, dict):
        return None
    raw_hints = render_state.pop("sampleTypeHints", None)
    raw_non_int = render_state.get("nonIntegerSlots")
    if raw_non_int is None:
        raw_non_int = render_state.get("non_integer_slots")
    if raw_hints is None and raw_non_int is None:
        return None
    hints = _normalize_sample_type_hints(raw_hints)
    non_int_slots = _normalize_non_integer_slots(raw_non_int)
    if hints:
        render_state["sampleTypeHintsCount"] = len(hints)
    elif "sampleTypeHintsCount" not in render_state:
        render_state["sampleTypeHintsCount"] = 0
    if non_int_slots:
        render_state["nonIntegerSlots"] = non_int_slots
    elif "nonIntegerSlots" in render_state:
        render_state.pop("nonIntegerSlots", None)
    if not hints and not non_int_slots:
        return None
    if not write_file:
        return None
    out_path = Path(run_dir) / SAMPLE_TYPE_HINTS_FILENAME
    out_path.write_text(format_sample_type_hints_json(hints, non_int_slots), encoding="utf-8")
    return out_path


def _extract_warm_boot_pass_metrics(report: Mapping[str, Any]) -> dict[str, Any]:
    """Extract sanitized per-pass cold/warm metrics from a boot report."""
    summary = report.get("summary") if isinstance(report.get("summary"), Mapping) else {}
    opfs = report.get("opfs") if isinstance(report.get("opfs"), Mapping) else (
        summary.get("opfs") if isinstance(summary.get("opfs"), Mapping) else {}
    )
    fvf_s = _sanitize_non_negative_float(report.get("first_visible_frame_s"), digits=3)
    if fvf_s is None:
        fvf_s = _sanitize_non_negative_float(summary.get("first_visible_frame_s"), digits=3)
    fvf_ms = _sanitize_non_negative_float(summary.get("first_visible_frame_ms"), digits=2)
    if fvf_ms is None and fvf_s is not None:
        fvf_ms = round(fvf_s * 1000.0, 2)
    if fvf_s is None and fvf_ms is not None:
        fvf_s = round(fvf_ms / 1000.0, 3)

    fp = report.get("first_present")
    fp_ms = _sanitize_non_negative_float(fp.get("elapsed_ms"), digits=2) if isinstance(fp, Mapping) else None
    if fp_ms is None:
        for m in report.get("milestones") or []:
            if isinstance(m, Mapping) and m.get("milestone") == "FIRST_PRESENT":
                fp_ms = _sanitize_non_negative_float(m.get("elapsed_ms"), digits=2)
                if fp_ms is not None:
                    break

    opfs_hits = _sanitize_optional_non_negative_int(opfs.get("opfsHits")) if isinstance(opfs, Mapping) else None
    opfs_writes = _sanitize_optional_non_negative_int(opfs.get("opfsWrites")) if isinstance(opfs, Mapping) else None
    opfs_hit_rate = _sanitize_optional_pct(opfs.get("opfsHitRatePct")) if isinstance(opfs, Mapping) else None
    playability = sanitize_playability_state(report.get("playabilityState") or summary.get("playabilityState"))
    status = sanitize_text(str(report.get("status"))) if report.get("status") is not None else None
    return {
        "first_visible_frame_s": fvf_s,
        "first_visible_frame_ms": fvf_ms,
        "first_present_ms": fp_ms,
        "opfsHits": opfs_hits,
        "opfsWrites": opfs_writes,
        "opfsHitRatePct": opfs_hit_rate,
        "playabilityState": playability,
        "status": status,
    }


def build_warm_boot_summary(
    cold_report: Mapping[str, Any],
    warm_report: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute a sanitized cold-vs-warm `#1015` OPFS warm-boot comparison block."""
    cold = _extract_warm_boot_pass_metrics(cold_report)
    warm = _extract_warm_boot_pass_metrics(warm_report)

    cold_s, warm_s = cold["first_visible_frame_s"], warm["first_visible_frame_s"]
    cold_ms, warm_ms = cold["first_visible_frame_ms"], warm["first_visible_frame_ms"]
    delta_s: float | None = round(warm_s - cold_s, 3) if (cold_s is not None and warm_s is not None) else None
    delta_ms: float | None = round(warm_ms - cold_ms, 2) if (cold_ms is not None and warm_ms is not None) else None
    if delta_s == 0.0:
        delta_s = 0.0
    if delta_ms == 0.0:
        delta_ms = 0.0

    speedup_pct: float | None = None
    if cold_ms is not None and warm_ms is not None:
        if cold_ms > 0.0:
            speedup_pct = round(((cold_ms - warm_ms) / cold_ms) * 100.0, 2)
            if speedup_pct == 0.0:
                speedup_pct = 0.0
        elif warm_ms == 0.0:
            speedup_pct = 0.0

    opfs_hits_delta: int | None = (
        int(warm["opfsHits"]) - int(cold["opfsHits"])
        if (cold["opfsHits"] is not None and warm["opfsHits"] is not None)
        else None
    )
    opfs_writes_delta: int | None = (
        int(warm["opfsWrites"]) - int(cold["opfsWrites"])
        if (cold["opfsWrites"] is not None and warm["opfsWrites"] is not None)
        else None
    )
    opfs_hit_rate_delta: float | None = (
        round(float(warm["opfsHitRatePct"]) - float(cold["opfsHitRatePct"]), 1)
        if (cold["opfsHitRatePct"] is not None and warm["opfsHitRatePct"] is not None)
        else None
    )
    if opfs_hit_rate_delta == 0.0:
        opfs_hit_rate_delta = 0.0

    return sanitize_value(
        {
            "cold": cold,
            "warm": warm,
            "delta": {
                "first_visible_frame_delta_s": delta_s,
                "first_visible_frame_delta_ms": delta_ms,
                "first_visible_frame_speedup_pct": speedup_pct,
                "opfs_hits_delta": opfs_hits_delta,
                "opfs_writes_delta": opfs_writes_delta,
                "opfs_hit_rate_pct_delta": opfs_hit_rate_delta,
            },
        }
    )


FAULT_RECORD_PREFIX = "[fault-record] "
HARD_STOPS_MD = Path(__file__).resolve().parent.parent / "docs" / "HARD_STOPS.md"


def HARD_STOPS_TEXT() -> str | None:
    try:
        return HARD_STOPS_MD.read_text(encoding="utf-8")
    except OSError:
        return None


def extract_fault_record(lines: Sequence[str] | None, hard_stops: str | None = None) -> dict[str, Any] | None:
    """The newest `[fault-record] {json}` line the wasm runtime logs after the chunked boot report (the HUD
    keeps only the log tail, so the report's own fault block is usually gone). Adds the docs/HARD_STOPS.md
    status to an unimplemented COM slot, exactly like tools/run_native_boot.py."""
    found: dict[str, Any] | None = None
    for line in lines or ():
        idx = str(line).find(FAULT_RECORD_PREFIX)
        if idx < 0:
            continue
        try:
            rec = json.loads(str(line)[idx + len(FAULT_RECORD_PREFIX):])
        except ValueError:
            continue
        if isinstance(rec, dict) and rec.get("kind"):
            found = rec
    if found is None:
        return None
    # The brief line carries `va`; tools/fault_report.py / boot_summary.py read the native record's keys.
    if found.get("target") is None and found.get("va") is not None:
        found["target"] = found["va"]
    if "code_miss" not in found:
        found["code_miss"] = found.get("kind") in ("unknown_target", "unknown_resume_target", "trap")
    slot = found.get("unimplemented_slot")
    if isinstance(slot, dict) and hard_stops and isinstance(slot.get("slot"), int) and slot.get("interface"):
        status = guest_symbols.hard_stop_status(hard_stops, slot["interface"], slot["slot"], slot.get("name"))
        if status:
            slot["hard_stop"] = status
    return found


def _extract_wgpu_breakdown_diagnostics(
    probe: Mapping[str, Any],
    *,
    safe_skips: bool = False,
    skip_shaders: Sequence[str] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]:
    """Extract `frame_breakdown`, `pass_cmd_ms`, `memory_timeline`, and `shader_quarantine` from probe."""
    boot_state = probe.get("bootState") if isinstance(probe.get("bootState"), Mapping) else {}
    boot_gpu = boot_state.get("gpu") if isinstance(boot_state.get("gpu"), Mapping) else {}
    diag_snap = probe.get("diagnostics") if isinstance(probe.get("diagnostics"), Mapping) else {}
    pipeline_diag = boot_gpu.get("pipelineDiagnostics") or diag_snap.get("pipelineDiagnostics")
    if not isinstance(pipeline_diag, Mapping):
        pipeline_diag = {}

    sources = (boot_gpu, diag_snap, pipeline_diag)

    def pick_obj(key: str) -> dict[str, Any] | None:
        for src in sources:
            val = src.get(key)
            if isinstance(val, Mapping) and val:
                return dict(val)
        return None

    frame_breakdown = pick_obj("frame_breakdown")
    pass_cmd_ms = pick_obj("pass_cmd_ms")
    memory_timeline = pick_obj("memory_timeline")
    shader_quarantine = pick_obj("shader_quarantine")

    clean_skips = validate_skip_shaders(skip_shaders) if skip_shaders else []
    if shader_quarantine is None and (safe_skips or clean_skips):
        merged_hashes: list[str] = []
        if safe_skips:
            for h in SAFE_SKIP_SHADERS:
                if h not in merged_hashes:
                    merged_hashes.append(h)
        for h in clean_skips:
            if h not in merged_hashes:
                merged_hashes.append(h)
        shader_quarantine = {
            "enabled": len(merged_hashes) > 0,
            "safeSkipsEnabled": bool(safe_skips),
            "quarantinedCount": len(merged_hashes),
            "quarantinedHashes": merged_hashes,
            "quarantinedDrawsSkipped": 0,
            "quarantinedDispatchesSkipped": 0,
            "totalSkipped": 0,
            "perHashCounts": {
                h: {"draws": 0, "dispatches": 0, "total": 0} for h in merged_hashes
            },
        }
    return frame_breakdown, pass_cmd_ms, memory_timeline, shader_quarantine


def build_boot_report(
    session: BrowserSessionResult,
    *,
    smoke: bool,
    preset: str,
    input_script: str | None = None,
    stream_threshold_mb: float | None = None,
    low_ram: bool = False,
    wasm_memory_saver: bool = True,
    wasm_no_tier_up: bool = False,
    wasm_max_committed_code_mb: int | None = None,
    safe_skips: bool = False,
    skip_shaders: Sequence[str] | None = None,
    boot_options: Mapping[str, Any] | None = None,
    warm_boot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a sanitized `playgta6-boot-report` v2 dict compatible with `compare_boot_reports.py`."""
    probe = session.final_probe if isinstance(session.final_probe, Mapping) else {}
    boot_state = probe.get("bootState") if isinstance(probe.get("bootState"), Mapping) else {}
    gpu_counts = _extract_gpu_counts(probe)
    tracer = probe.get("tracerSummary") if isinstance(probe.get("tracerSummary"), Mapping) else {}
    hud = probe.get("hud") if isinstance(probe.get("hud"), Mapping) else {}
    effective_input_script = _extract_input_script(
        probe,
        input_script if input_script is not None else session.input_script,
    )
    effective_stream_threshold_mb = (
        stream_threshold_mb if stream_threshold_mb is not None else session.stream_threshold_mb
    )
    effective_boot_options = boot_options if boot_options is not None else session.boot_options
    effective_gpu_adapter = _extract_gpu_adapter(session, probe)
    effective_first_visible_frame_s, effective_black_loading_s = _extract_visible_frame_timing(session, probe)
    effective_js_heap_used_mb, effective_js_heap_total_mb = _extract_js_heap_mb(session, probe)
    effective_audio_metrics = _extract_audio_metrics(session, probe)
    effective_audio_ring_attached = effective_audio_metrics["audio_ring_attached"]
    effective_audio_frames_drained = effective_audio_metrics["audio_frames_drained"]
    effective_audio_obj = _build_audio_summary_object(effective_audio_metrics)
    effective_opfs = _extract_opfs_telemetry(session, probe)
    effective_loader_marks = _extract_loader_marks(session, probe)
    effective_gpu_memory = _extract_gpu_memory_stats(session, probe)
    effective_renderer_memory = _extract_renderer_memory_stats(
        session,
        probe,
        js_heap_used_mb=effective_js_heap_used_mb,
        js_heap_total_mb=effective_js_heap_total_mb,
    )
    effective_memory_stats = _build_memory_stats_summary(effective_gpu_memory, effective_renderer_memory)
    effective_wasm_linear_memory_mb = _extract_wasm_linear_memory_mb(
        effective_renderer_memory,
        effective_memory_stats,
    )
    effective_input_diag = _extract_scripted_input_diagnostics(
        session,
        probe,
        input_script=effective_input_script,
    )
    effective_pipeline_dump = (
        dict(session.pipeline_dump) if isinstance(session.pipeline_dump, Mapping) else None
    )
    effective_present_fps_avg = _extract_present_fps_avg(session, probe)
    effective_rolling_fps = _extract_rolling_fps_stats(session, probe)
    effective_swapchain_probe = _extract_swapchain_probe_stats(probe)
    effective_gpu_hang_recovery = _extract_gpu_hang_recovery_stats(session, probe)
    effective_runtime_diagnostics = browser_boot_diagnostics.summarize_runtime_diagnostics(
        _enrich_runtime_diagnostics_probe(probe, session=session)
    )

    milestones: list[dict[str, Any]] = []
    raw_milestones = tracer.get("milestones")
    if isinstance(raw_milestones, list):
        reached = [
            m for m in raw_milestones
            if isinstance(m, Mapping) and m.get("reached") is True and m.get("milestone")
        ]
        reached.sort(key=lambda m: (float(m.get("elapsedMs") or 0.0), int(m.get("index") or 0)))
        for m in reached:
            milestones.append(
                {
                    "milestone": str(m["milestone"]),
                    "elapsed_ms": round(float(m.get("elapsedMs") or 0.0), 2),
                }
            )
    if session.first_present_ms is not None and not any(m["milestone"] == "FIRST_PRESENT" for m in milestones):
        milestones.append({"milestone": "FIRST_PRESENT", "elapsed_ms": round(session.first_present_ms, 2)})

    present_count = max(len(session.presents), _extract_present_count(probe))
    effective_playability_state, effective_m4_milestones, m4_signal_observed = _extract_m4_telemetry(
        session,
        probe,
        reached_milestones=milestones,
        present_count=present_count,
    )
    existing_milestone_names = {m["milestone"] for m in milestones}
    added_m4 = False
    for m_name in M4_MILESTONES:
        if m_name in effective_m4_milestones and m_name not in existing_milestone_names:
            milestones.append(
                {
                    "milestone": m_name,
                    "elapsed_ms": round(float(effective_m4_milestones[m_name]), 2),
                }
            )
            existing_milestone_names.add(m_name)
            added_m4 = True
    if added_m4:
        milestones.sort(key=lambda m: float(m.get("elapsed_ms") or 0.0))

    last_trap = tracer.get("lastTrap") if isinstance(tracer.get("lastTrap"), Mapping) else None
    fault: dict[str, Any] | None = None
    if isinstance(last_trap, Mapping) and last_trap.get("fatal") is True:
        fault = {
            "kind": str(last_trap.get("kind") or "GUEST_TRAP"),
            "trap_kind": str(last_trap.get("kind") or "GUEST_TRAP"),
            "va": last_trap.get("guestVa"),
            "detail": sanitize_text(str(last_trap.get("message") or "")),
            "exception_code": None,
            "function": None,
            "import": last_trap.get("import"),
        }
    fault_record: dict[str, Any] | None = None
    if fault is not None:
        try:
            hard_stops = HARD_STOPS_MD.read_text(encoding="utf-8")
        except OSError:
            hard_stops = None
        hud_lines = hud.get("logLines") if isinstance(hud.get("logLines"), list) else []
        fault_record = extract_fault_record([*session.console_lines, *hud_lines], hard_stops)
    if fault is not None and fault_record is not None:
        fault["kind"] = str(fault_record["kind"])
        fault["function"] = fault_record.get("function")
        fault["import"] = fault_record.get("import") or fault["import"]
        if fault_record.get("va") is not None:
            fault["va"] = fault_record["va"]
        if isinstance(fault_record.get("source"), dict):
            fault["source"] = fault_record["source"]
        slot = fault_record.get("unimplemented_slot")
        if isinstance(slot, dict):
            fault["detail"] = sanitize_text(
                f"unimplemented COM slot: {slot.get('interface')} slot {slot.get('slot')} {slot.get('name')}"
            )

    boot_mode = str(boot_state.get("bootMode") or ("smoke-demo" if smoke else "idle"))
    phase = str(
        tracer.get("stage")
        or boot_state.get("milestone")
        or hud.get("stage")
        or ("SMOKE_DEMO" if smoke else "NOT_STARTED")
    )
    status = session.status
    if fault is not None:
        status = "fault"
    elif session.crashed:
        status = "error"

    first_present: dict[str, Any] | None = None
    if session.first_present_ms is not None or present_count > 0:
        first_present = {
            "import_seq": 0,
            "elapsed_ms": round(session.first_present_ms if session.first_present_ms is not None else session.elapsed_ms, 2),
            "imports": [],
        }

    console_errors = sum(1 for line in session.console_lines if "[console.error]" in line)
    summary: dict[str, Any] = {
        "realPackDrawCount": gpu_counts["realPackDrawCount"],
        "fallbackDrawCount": gpu_counts["fallbackDrawCount"],
        "validationErrorCount": gpu_counts["validationErrorCount"],
        "inputScript": effective_input_script,
    }
    if m4_signal_observed:
        summary["playabilityState"] = effective_playability_state
    if effective_m4_milestones:
        summary["m4_milestones"] = dict(effective_m4_milestones)
    if effective_stream_threshold_mb is not None:
        summary["streamThresholdMb"] = effective_stream_threshold_mb
    if session.capture_frames_enabled or session.captured_frames or session.non_black_canvas_frames is not None:
        summary["capturedFrames"] = len(session.captured_frames)
        summary["nonBlackCanvasFrames"] = session.non_black_canvas_frames
    if effective_gpu_adapter is not None:
        summary["gpu_adapter"] = effective_gpu_adapter
    if effective_first_visible_frame_s is not None:
        summary["first_visible_frame_s"] = effective_first_visible_frame_s
        summary["first_visible_frame_ms"] = round(effective_first_visible_frame_s * 1000.0, 2)
    if effective_black_loading_s is not None:
        summary["black_loading_s"] = effective_black_loading_s
        summary["black_loading_ms"] = round(effective_black_loading_s * 1000.0, 2)
    if effective_js_heap_used_mb is not None:
        summary["js_heap_used_mb"] = effective_js_heap_used_mb
    if effective_js_heap_total_mb is not None:
        summary["js_heap_total_mb"] = effective_js_heap_total_mb
    if effective_audio_ring_attached is not None:
        summary["audio_ring_attached"] = effective_audio_ring_attached
    if effective_audio_frames_drained is not None:
        summary["audio_frames_drained"] = effective_audio_frames_drained
    for ext_audio_key in (
        "audio_guest_frames_drained",
        "audio_context_state",
        "audio_output_state",
        "audio_worklet_sab_attached",
        "audio_sample_rate",
    ):
        if effective_audio_metrics[ext_audio_key] is not None:
            summary[ext_audio_key] = effective_audio_metrics[ext_audio_key]
    if effective_audio_obj is not None:
        summary["audio"] = dict(effective_audio_obj)
    if effective_opfs is not None:
        summary["opfs"] = dict(effective_opfs)
    if effective_loader_marks is not None:
        summary["loader_marks"] = effective_loader_marks
    if effective_gpu_memory is not None:
        summary["gpu_memory"] = dict(effective_gpu_memory)
    if effective_renderer_memory is not None:
        summary["renderer_memory"] = dict(effective_renderer_memory)
    if effective_memory_stats is not None:
        summary["memory_stats"] = dict(effective_memory_stats)
    if effective_wasm_linear_memory_mb is not None:
        summary["wasm_linear_memory_mb"] = effective_wasm_linear_memory_mb
    if effective_input_diag["scripted_inputs_sent"] > 0:
        summary["send_input"] = effective_input_diag["send_input"]
        summary["input_mode"] = effective_input_diag["input_mode"]
        summary["scripted_inputs_sent"] = effective_input_diag["scripted_inputs_sent"]
        summary["cdp_inputs_sent"] = effective_input_diag["cdp_inputs_sent"]
        summary["input_script_presses_sent"] = effective_input_diag["input_script_presses_sent"]
        if effective_input_diag["input_script_state"] is not None:
            summary["input_script_state"] = dict(effective_input_diag["input_script_state"])
    if effective_pipeline_dump is not None:
        summary["pipeline_dump"] = dict(effective_pipeline_dump)
    if effective_present_fps_avg is not None:
        summary["present_fps_avg"] = effective_present_fps_avg
    for fps_key in ("fps_steady_avg", "fps_p50_window", "fps_max_window", "windows_ge_30fps_pct"):
        if effective_rolling_fps[fps_key] is not None:
            summary[fps_key] = effective_rolling_fps[fps_key]
    for probe_key in ("swapchainProbeCount", "lastSampledMaxLuma", "suppressedBlackFrames"):
        if effective_swapchain_probe[probe_key] is not None:
            summary[probe_key] = effective_swapchain_probe[probe_key]
    for ghr_key in GPU_HANG_RECOVERY_KEYS:
        if ghr_key in effective_gpu_hang_recovery:
            summary[ghr_key] = effective_gpu_hang_recovery[ghr_key]
    if warm_boot is not None:
        summary["warm_boot"] = dict(warm_boot)

    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "schema_version": REPORT_SCHEMA_VERSION,
        "runner": "browser",
        "preset": preset,
        "mode": boot_mode,
        "smoke": bool(smoke),
        "inputScript": effective_input_script,
        "send_input": effective_input_diag["send_input"],
        "input_mode": effective_input_diag["input_mode"],
        "scripted_inputs_sent": effective_input_diag["scripted_inputs_sent"],
        "cdp_inputs_sent": effective_input_diag["cdp_inputs_sent"],
        "input_script_presses_sent": effective_input_diag["input_script_presses_sent"],
        "playabilityState": effective_playability_state,
        "m4_milestones": dict(effective_m4_milestones),
        "gpu_adapter": effective_gpu_adapter,
        "first_visible_frame_s": effective_first_visible_frame_s,
        "black_loading_s": effective_black_loading_s,
        "js_heap_used_mb": effective_js_heap_used_mb,
        "js_heap_total_mb": effective_js_heap_total_mb,
        "audio_ring_attached": effective_audio_ring_attached,
        "audio_frames_drained": effective_audio_frames_drained,
        "present_fps_avg": effective_present_fps_avg,
        "fps_steady_avg": effective_rolling_fps["fps_steady_avg"],
        "fps_p50_window": effective_rolling_fps["fps_p50_window"],
        "fps_max_window": effective_rolling_fps["fps_max_window"],
        "windows_ge_30fps_pct": effective_rolling_fps["windows_ge_30fps_pct"],
        "status": status,
        "phase": phase,
        "exit_code": session.exit_code,
        "message": sanitize_text(session.message or str(hud.get("status") or "")),
        "elapsed_ms": round(float(session.elapsed_ms), 2),
        "milestones": milestones,
        "first_calls": [],
        "fault": fault,
        "fault_record": fault_record,
        "backtrace": {"method": "browser", "frames": []},
        "counters": {
            "import_calls": 0,
            "imports": [],
            "presents": present_count,
            "real_pack_draws": gpu_counts["realPackDrawCount"],
            "fallback_draws": gpu_counts["fallbackDrawCount"],
            "unbound_bind_groups": gpu_counts["unboundBindGroupCount"],
            "skipped_draws": gpu_counts["skippedDrawCount"],
            "gpu_validation_errors": gpu_counts["validationErrorCount"],
            "page_errors": len(session.page_errors),
            "console_errors": console_errors,
            "scripted_inputs_sent": effective_input_diag["scripted_inputs_sent"],
        },
        "summary": summary,
        "address_space": {
            "failures": 0,
            "reserved_peak": 0,
            "events": 0,
            "log": [],
        },
        "presents": list(session.presents),
        "first_present": first_present,
    }
    for ext_audio_key in (
        "audio_guest_frames_drained",
        "audio_context_state",
        "audio_output_state",
        "audio_worklet_sab_attached",
        "audio_sample_rate",
    ):
        if effective_audio_metrics[ext_audio_key] is not None:
            report[ext_audio_key] = effective_audio_metrics[ext_audio_key]
    if effective_audio_obj is not None:
        report["audio"] = dict(effective_audio_obj)
    if effective_opfs is not None:
        report["opfs"] = dict(effective_opfs)
    if effective_loader_marks is not None:
        report["loader_marks"] = effective_loader_marks
    if effective_gpu_memory is not None:
        report["gpu_memory"] = dict(effective_gpu_memory)
    if effective_renderer_memory is not None:
        report["renderer_memory"] = dict(effective_renderer_memory)
    if effective_memory_stats is not None:
        report["memory_stats"] = dict(effective_memory_stats)
    if effective_input_diag["input_script_state"] is not None:
        report["input_script_state"] = dict(effective_input_diag["input_script_state"])
    if effective_pipeline_dump is not None:
        report["pipeline_dump"] = dict(effective_pipeline_dump)
    if warm_boot is not None:
        report["warm_boot"] = dict(warm_boot)
    if effective_boot_options is not None:
        report["boot_options"] = dict(effective_boot_options)
    if effective_runtime_diagnostics is not None:
        report["runtime_diagnostics"] = effective_runtime_diagnostics
    thread_state_poll = browser_thread_state_poll.extract_thread_state_poll(session.console_lines)
    if thread_state_poll is not None:
        report["thread_state_poll"] = thread_state_poll
    if isinstance(session.host_memory, Mapping) and session.host_memory:
        report["host_memory"] = dict(session.host_memory)
        summary["host_memory"] = dict(session.host_memory)
    if isinstance(session.screenshots, Mapping) and session.screenshots:
        report["screenshots"] = dict(session.screenshots)
        summary["screenshots"] = dict(session.screenshots)
    if session.console_wasm_log:
        summary["console_wasm_log"] = True
    boot_state = probe.get("bootState") if isinstance(probe.get("bootState"), Mapping) else {}
    boot_gpu = boot_state.get("gpu") if isinstance(boot_state.get("gpu"), Mapping) else {}
    diag_snap = probe.get("diagnostics") if isinstance(probe.get("diagnostics"), Mapping) else {}
    render_state_stats = boot_gpu.get("renderStateStats") or diag_snap.get("renderStateStats")
    if isinstance(render_state_stats, Mapping):
        report["render_state"] = dict(render_state_stats)
    pipeline_diag = boot_gpu.get("pipelineDiagnostics") or diag_snap.get("pipelineDiagnostics")
    if isinstance(pipeline_diag, Mapping):
        report["pipeline_diagnostics"] = dict(pipeline_diag)
    effective_safe_skips = bool(safe_skips or session.safe_skips)
    effective_skip_shaders = validate_skip_shaders(
        skip_shaders if skip_shaders is not None else session.skip_shaders
    )
    frame_breakdown, pass_cmd_ms, memory_timeline, shader_quarantine = (
        _extract_wgpu_breakdown_diagnostics(
            probe,
            safe_skips=effective_safe_skips,
            skip_shaders=effective_skip_shaders,
        )
    )
    if effective_safe_skips:
        summary["safeSkips"] = True
    if effective_skip_shaders:
        summary["skipShaders"] = list(effective_skip_shaders)
    if frame_breakdown is not None:
        report["frame_breakdown"] = frame_breakdown
        summary["frame_breakdown"] = frame_breakdown
    if pass_cmd_ms is not None:
        report["pass_cmd_ms"] = pass_cmd_ms
    if memory_timeline is not None:
        report["memory_timeline"] = memory_timeline
        mt_summary: dict[str, Any] = {
            "capacity": memory_timeline.get("capacity"),
            "sampleCount": memory_timeline.get("sampleCount"),
            "totalSamplesRecorded": memory_timeline.get("totalSamplesRecorded"),
            "thinnedCount": memory_timeline.get("thinnedCount"),
            "peak": memory_timeline.get("peak"),
            "latest": memory_timeline.get("latest"),
        }
        mt_wasm_linear = _summarize_memory_timeline_wasm_linear(memory_timeline)
        if mt_wasm_linear is not None:
            mt_summary["wasmLinearMemoryStartMb"] = mt_wasm_linear["start_mb"]
            mt_summary["wasmLinearMemoryPeakMb"] = mt_wasm_linear["peak_mb"]
            mt_summary["wasmLinearMemoryLatestMb"] = mt_wasm_linear["latest_mb"]
        summary["memory_timeline"] = mt_summary
    if shader_quarantine is not None:
        report["shader_quarantine"] = shader_quarantine
        summary["shader_quarantine"] = shader_quarantine
    effective_chrome_js_flags = list(session.chrome_js_flags)
    if not effective_chrome_js_flags:
        effective_wms = bool(wasm_memory_saver and session.wasm_memory_saver)
        effective_no_tier_up = bool(wasm_no_tier_up or session.wasm_no_tier_up)
        effective_max_code_mb = (
            wasm_max_committed_code_mb
            if wasm_max_committed_code_mb is not None
            else session.wasm_max_committed_code_mb
        )
        if effective_wms or effective_no_tier_up or effective_max_code_mb is not None:
            effective_chrome_js_flags = list(
                resolve_chrome_js_flags(
                    wasm_memory_saver=effective_wms,
                    wasm_no_tier_up=effective_no_tier_up,
                    wasm_max_committed_code_mb=effective_max_code_mb,
                )
            )
    if effective_chrome_js_flags:
        report["chrome_js_flags"] = effective_chrome_js_flags
    fgt = _extract_frame_graph_trace(session)
    if fgt is not None:
        report["frame_graph_trace"] = fgt
    return sanitize_value(report)


def _extract_frame_graph_trace(session: BrowserSessionResult) -> Any:
    fgt_records: list[Any] = []
    for raw_line in (*session.boot_log_lines, *session.console_lines):
        idx = str(raw_line).find("[frame_graph_trace] ")
        if idx >= 0:
            try:
                parsed_fgt = json.loads(str(raw_line)[idx + 20 :].strip())
                if isinstance(parsed_fgt, Mapping) and parsed_fgt not in fgt_records:
                    fgt_records.append(dict(parsed_fgt))
            except (ValueError, TypeError):
                pass
    if not fgt_records:
        return None
    return fgt_records[0] if len(fgt_records) == 1 else fgt_records


def build_telemetry_payload(
    session: BrowserSessionResult,
    *,
    smoke: bool,
    preset: str,
    headless: bool,
    input_script: str | None = None,
    stream_threshold_mb: float | None = None,
    low_ram: bool = False,
    wasm_memory_saver: bool = True,
    wasm_no_tier_up: bool = False,
    wasm_max_committed_code_mb: int | None = None,
    safe_skips: bool = False,
    skip_shaders: Sequence[str] | None = None,
    boot_options: Mapping[str, Any] | None = None,
    hide_hud: bool = False,
    hold_until_visible: str | None = None,
    mp4_fps: float | None = None,
    mp4_skip_black: bool = False,
    warm_boot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build sanitized `telemetry.json` artifact."""
    probe = session.final_probe if isinstance(session.final_probe, Mapping) else {}
    gpu_counts = _extract_gpu_counts(probe)
    effective_input_script = _extract_input_script(
        probe,
        input_script if input_script is not None else session.input_script,
    )
    effective_stream_threshold_mb = (
        stream_threshold_mb if stream_threshold_mb is not None else session.stream_threshold_mb
    )
    effective_boot_options = boot_options if boot_options is not None else session.boot_options
    effective_gpu_adapter = _extract_gpu_adapter(session, probe)
    effective_first_visible_frame_s, effective_black_loading_s = _extract_visible_frame_timing(session, probe)
    effective_js_heap_used_mb, effective_js_heap_total_mb = _extract_js_heap_mb(session, probe)
    effective_audio_metrics = _extract_audio_metrics(session, probe)
    effective_audio_ring_attached = effective_audio_metrics["audio_ring_attached"]
    effective_audio_frames_drained = effective_audio_metrics["audio_frames_drained"]
    effective_audio_obj = _build_audio_summary_object(effective_audio_metrics)
    present_count = max(len(session.presents), _extract_present_count(probe))
    effective_playability_state, effective_m4_milestones, m4_signal_observed = _extract_m4_telemetry(
        session,
        probe,
        present_count=present_count,
    )
    effective_opfs = _extract_opfs_telemetry(session, probe)
    effective_loader_marks = _extract_loader_marks(session, probe)
    effective_gpu_memory = _extract_gpu_memory_stats(session, probe)
    effective_renderer_memory = _extract_renderer_memory_stats(
        session,
        probe,
        js_heap_used_mb=effective_js_heap_used_mb,
        js_heap_total_mb=effective_js_heap_total_mb,
    )
    effective_memory_stats = _build_memory_stats_summary(effective_gpu_memory, effective_renderer_memory)
    effective_wasm_linear_memory_mb = _extract_wasm_linear_memory_mb(
        effective_renderer_memory,
        effective_memory_stats,
    )
    effective_input_diag = _extract_scripted_input_diagnostics(
        session,
        probe,
        input_script=effective_input_script,
    )
    effective_pipeline_dump = (
        dict(session.pipeline_dump) if isinstance(session.pipeline_dump, Mapping) else None
    )
    effective_present_fps_avg = _extract_present_fps_avg(session, probe)
    effective_rolling_fps = _extract_rolling_fps_stats(session, probe)
    effective_swapchain_probe = _extract_swapchain_probe_stats(probe)
    effective_gpu_hang_recovery = _extract_gpu_hang_recovery_stats(session, probe)
    effective_hide_hud = bool(hide_hud or session.hide_hud)
    effective_hold_until_visible = (
        validate_hold_until_visible(hold_until_visible)
        if hold_until_visible is not None
        else session.hold_until_visible
    )
    effective_mp4_fps = mp4_fps if mp4_fps is not None else session.mp4_fps
    effective_mp4_skip_black = bool(mp4_skip_black or session.mp4_skip_black)
    summary: dict[str, Any] = {
        "realPackDrawCount": gpu_counts["realPackDrawCount"],
        "fallbackDrawCount": gpu_counts["fallbackDrawCount"],
        "validationErrorCount": gpu_counts["validationErrorCount"],
        "inputScript": effective_input_script,
    }
    if m4_signal_observed:
        summary["playabilityState"] = effective_playability_state
    if effective_m4_milestones:
        summary["m4_milestones"] = dict(effective_m4_milestones)
    if effective_stream_threshold_mb is not None:
        summary["streamThresholdMb"] = effective_stream_threshold_mb
    if session.capture_frames_enabled or session.captured_frames or session.non_black_canvas_frames is not None:
        summary["capturedFrames"] = len(session.captured_frames)
        summary["nonBlackCanvasFrames"] = session.non_black_canvas_frames
    if effective_gpu_adapter is not None:
        summary["gpu_adapter"] = effective_gpu_adapter
    if effective_first_visible_frame_s is not None:
        summary["first_visible_frame_s"] = effective_first_visible_frame_s
        summary["first_visible_frame_ms"] = round(effective_first_visible_frame_s * 1000.0, 2)
    if effective_black_loading_s is not None:
        summary["black_loading_s"] = effective_black_loading_s
        summary["black_loading_ms"] = round(effective_black_loading_s * 1000.0, 2)
    if effective_js_heap_used_mb is not None:
        summary["js_heap_used_mb"] = effective_js_heap_used_mb
    if effective_js_heap_total_mb is not None:
        summary["js_heap_total_mb"] = effective_js_heap_total_mb
    if effective_audio_ring_attached is not None:
        summary["audio_ring_attached"] = effective_audio_ring_attached
    if effective_audio_frames_drained is not None:
        summary["audio_frames_drained"] = effective_audio_frames_drained
    for ext_audio_key in (
        "audio_guest_frames_drained",
        "audio_context_state",
        "audio_output_state",
        "audio_worklet_sab_attached",
        "audio_sample_rate",
    ):
        if effective_audio_metrics[ext_audio_key] is not None:
            summary[ext_audio_key] = effective_audio_metrics[ext_audio_key]
    if effective_audio_obj is not None:
        summary["audio"] = dict(effective_audio_obj)
    if effective_opfs is not None:
        summary["opfs"] = dict(effective_opfs)
    if effective_loader_marks is not None:
        summary["loader_marks"] = effective_loader_marks
    if effective_gpu_memory is not None:
        summary["gpu_memory"] = dict(effective_gpu_memory)
    if effective_renderer_memory is not None:
        summary["renderer_memory"] = dict(effective_renderer_memory)
    if effective_memory_stats is not None:
        summary["memory_stats"] = dict(effective_memory_stats)
    if effective_wasm_linear_memory_mb is not None:
        summary["wasm_linear_memory_mb"] = effective_wasm_linear_memory_mb
    if effective_input_diag["scripted_inputs_sent"] > 0:
        summary["send_input"] = effective_input_diag["send_input"]
        summary["input_mode"] = effective_input_diag["input_mode"]
        summary["scripted_inputs_sent"] = effective_input_diag["scripted_inputs_sent"]
        summary["cdp_inputs_sent"] = effective_input_diag["cdp_inputs_sent"]
        summary["input_script_presses_sent"] = effective_input_diag["input_script_presses_sent"]
        if effective_input_diag["input_script_state"] is not None:
            summary["input_script_state"] = dict(effective_input_diag["input_script_state"])
    if effective_pipeline_dump is not None:
        summary["pipeline_dump"] = dict(effective_pipeline_dump)
    if effective_present_fps_avg is not None:
        summary["present_fps_avg"] = effective_present_fps_avg
    for fps_key in ("fps_steady_avg", "fps_p50_window", "fps_max_window", "windows_ge_30fps_pct"):
        if effective_rolling_fps[fps_key] is not None:
            summary[fps_key] = effective_rolling_fps[fps_key]
    for probe_key in ("swapchainProbeCount", "lastSampledMaxLuma", "suppressedBlackFrames"):
        if effective_swapchain_probe[probe_key] is not None:
            summary[probe_key] = effective_swapchain_probe[probe_key]
    for ghr_key in GPU_HANG_RECOVERY_KEYS:
        if ghr_key in effective_gpu_hang_recovery:
            summary[ghr_key] = effective_gpu_hang_recovery[ghr_key]
    if warm_boot is not None:
        summary["warm_boot"] = dict(warm_boot)
    telemetry_payload: dict[str, Any] = {
        "schema": "playgta6-browser-telemetry",
        "schema_version": 1,
        "preset": preset,
        "smoke": smoke,
        "headless": headless,
        "hide_hud": effective_hide_hud,
        "hold_until_visible": effective_hold_until_visible,
        "inputScript": effective_input_script,
        "send_input": effective_input_diag["send_input"],
        "input_mode": effective_input_diag["input_mode"],
        "playabilityState": effective_playability_state,
        "m4_milestones": dict(effective_m4_milestones),
        "gpu_adapter": effective_gpu_adapter,
        "first_visible_frame_s": effective_first_visible_frame_s,
        "black_loading_s": effective_black_loading_s,
        "js_heap_used_mb": effective_js_heap_used_mb,
        "js_heap_total_mb": effective_js_heap_total_mb,
        "audio_ring_attached": effective_audio_ring_attached,
        "audio_frames_drained": effective_audio_frames_drained,
        "present_fps_avg": effective_present_fps_avg,
        "fps_steady_avg": effective_rolling_fps["fps_steady_avg"],
        "fps_p50_window": effective_rolling_fps["fps_p50_window"],
        "fps_max_window": effective_rolling_fps["fps_max_window"],
        "windows_ge_30fps_pct": effective_rolling_fps["windows_ge_30fps_pct"],
        "stream_threshold_mb": effective_stream_threshold_mb,
        "boot_options": dict(effective_boot_options) if effective_boot_options is not None else None,
        "elapsed_ms": round(float(session.elapsed_ms), 2),
        "status": session.status,
        "crashed": session.crashed,
        "server": session.server_ready,
        "capabilities": probe.get("capabilities") or {},
        "boot_state": probe.get("bootState"),
        "diagnostics": probe.get("diagnostics"),
        "boot_tracer": probe.get("tracerSummary"),
        "hud": probe.get("hud"),
        "summary": summary,
        "presents_sampled": len(session.presents),
        "first_present_ms": session.first_present_ms,
        "scripted_inputs_sent": effective_input_diag["scripted_inputs_sent"],
        "cdp_inputs_sent": effective_input_diag["cdp_inputs_sent"],
        "input_script_presses_sent": effective_input_diag["input_script_presses_sent"],
        "captured_frames": list(session.captured_frames),
        "capturedFrames": len(session.captured_frames),
        "nonBlackCanvasFrames": session.non_black_canvas_frames,
        "capture_frames_dir": session.capture_frames_dir,
        "mp4": session.mp4_path,
        "mp4_fps": effective_mp4_fps,
        "mp4_skip_black": effective_mp4_skip_black,
        "page_error_count": len(session.page_errors),
        "warnings": list(session.warnings),
    }
    for ext_audio_key in (
        "audio_guest_frames_drained",
        "audio_context_state",
        "audio_output_state",
        "audio_worklet_sab_attached",
        "audio_sample_rate",
    ):
        if effective_audio_metrics[ext_audio_key] is not None:
            telemetry_payload[ext_audio_key] = effective_audio_metrics[ext_audio_key]
    if effective_audio_obj is not None:
        telemetry_payload["audio"] = dict(effective_audio_obj)
    if effective_opfs is not None:
        telemetry_payload["opfs"] = dict(effective_opfs)
    if effective_loader_marks is not None:
        telemetry_payload["loader_marks"] = effective_loader_marks
    if effective_gpu_memory is not None:
        telemetry_payload["gpu_memory"] = dict(effective_gpu_memory)
    if effective_renderer_memory is not None:
        telemetry_payload["renderer_memory"] = dict(effective_renderer_memory)
    if effective_memory_stats is not None:
        telemetry_payload["memory_stats"] = dict(effective_memory_stats)
    if effective_input_diag["input_script_state"] is not None:
        telemetry_payload["input_script_state"] = dict(effective_input_diag["input_script_state"])
    if effective_pipeline_dump is not None:
        telemetry_payload["pipeline_dump"] = dict(effective_pipeline_dump)
    if warm_boot is not None:
        telemetry_payload["warm_boot"] = dict(warm_boot)
    for probe_key in ("swapchainProbeCount", "lastSampledMaxLuma", "suppressedBlackFrames"):
        if effective_swapchain_probe[probe_key] is not None:
            telemetry_payload[probe_key] = effective_swapchain_probe[probe_key]
    for ghr_key in GPU_HANG_RECOVERY_KEYS:
        if ghr_key in effective_gpu_hang_recovery:
            telemetry_payload[ghr_key] = effective_gpu_hang_recovery[ghr_key]
    effective_safe_skips = bool(safe_skips or session.safe_skips)
    effective_skip_shaders = validate_skip_shaders(
        skip_shaders if skip_shaders is not None else session.skip_shaders
    )
    frame_breakdown, pass_cmd_ms, memory_timeline, shader_quarantine = (
        _extract_wgpu_breakdown_diagnostics(
            probe,
            safe_skips=effective_safe_skips,
            skip_shaders=effective_skip_shaders,
        )
    )
    if effective_safe_skips:
        telemetry_payload["safe_skips"] = True
    if effective_skip_shaders:
        telemetry_payload["skip_shaders"] = list(effective_skip_shaders)
    if frame_breakdown is not None:
        telemetry_payload["frame_breakdown"] = frame_breakdown
    if pass_cmd_ms is not None:
        telemetry_payload["pass_cmd_ms"] = pass_cmd_ms
    if memory_timeline is not None:
        telemetry_payload["memory_timeline"] = memory_timeline
    if shader_quarantine is not None:
        telemetry_payload["shader_quarantine"] = shader_quarantine
    effective_runtime_diagnostics = browser_boot_diagnostics.summarize_runtime_diagnostics(
        _enrich_runtime_diagnostics_probe(probe, session=session)
    )
    if effective_runtime_diagnostics is not None:
        telemetry_payload["runtime_diagnostics"] = effective_runtime_diagnostics
    if isinstance(session.host_memory, Mapping) and session.host_memory:
        telemetry_payload["host_memory"] = dict(session.host_memory)
        summary["host_memory"] = dict(session.host_memory)
    if isinstance(session.screenshots, Mapping) and session.screenshots:
        telemetry_payload["screenshots"] = dict(session.screenshots)
        summary["screenshots"] = dict(session.screenshots)
    if session.console_wasm_log:
        telemetry_payload["console_wasm_log"] = True
        summary["console_wasm_log"] = True
    fgt = _extract_frame_graph_trace(session)
    if fgt is not None:
        telemetry_payload["frame_graph_trace"] = fgt
    return sanitize_value(telemetry_payload)


def load_report(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def apply_stop_fault_status(
    report: dict[str, Any],
    *,
    boot_log_lines: Sequence[str] | str | None = None,
) -> bool:
    """Mark an `ok` report `error` when its digest `stop:` line is not a clean end.

    A pthread dying mid-run (e.g. `stop: WORKER_ERROR (RangeError ...)`) leaves the page's own
    status `ok`; the run is still broken, so the report, digest and runner exit must say so.
    Returns True when the run stopped on a fault.
    """
    fault = browser_boot_diagnostics.classify_stop_fault(report, boot_log_lines=boot_log_lines)
    if fault is None:
        return False
    if report.get("status") == "ok":
        report["status"] = "error"
    return True


def digest(
    report: dict[str, Any],
    exit_code: int,
    max_counters: int = 12,
    *,
    boot_log_lines: Sequence[str] | str | None = None,
) -> str:
    """Format a compact human-readable run digest (mirroring `run_native_boot.digest`)."""
    lines = [
        f"status: {report.get('status')} (phase {report.get('phase')}, mode {report.get('mode')}, "
        f"exit_code {report.get('exit_code')}, runner exit {exit_code}), {report.get('elapsed_ms')} ms"
    ]
    if report.get("message"):
        lines.append(f"message: {report['message']}")
    lines.append("milestones:")
    milestones = report.get("milestones") or []
    if not milestones:
        lines.append("  (none)")
    for m in milestones:
        seq = f", import call {m['import_seq']}" if "import_seq" in m else ""
        lines.append(f"  {m.get('milestone')}: {m.get('elapsed_ms')} ms{seq}")
    presents = report.get("presents") or []
    fp = report.get("first_present")
    first = f", first at {fp.get('elapsed_ms')} ms" if isinstance(fp, dict) else ""
    counters = report.get("counters") or {}
    total_presents = counters.get("presents", len(presents))
    lines.append(f"presents: {total_presents} ({len(presents)} samples{first})")
    if presents:
        last = presents[-1]
        lines.append(f"  last: wall {last.get('wall_ms')} ms")
        draw_counters = {
            k: v for k, v in (last.get("counters") or {}).items()
            if re.search(r"draw|dispatch|upload|copy|clear|error", k) and v
        }
        for k, v in list(draw_counters.items())[:max_counters]:
            lines.append(f"  {k}: {v}")
    lines.append(
        "counters: "
        f"real_pack_draws={counters.get('real_pack_draws', 0)}, "
        f"fallback_draws={counters.get('fallback_draws', 0)}, "
        f"gpu_validation_errors={counters.get('gpu_validation_errors', 0)}, "
        f"page_errors={counters.get('page_errors', 0)}"
    )
    summary = report.get("summary") if isinstance(report.get("summary"), Mapping) else {}
    present_fps_avg = _sanitize_non_negative_float(report.get("present_fps_avg"), digits=2)
    if present_fps_avg is None:
        present_fps_avg = _sanitize_non_negative_float(summary.get("present_fps_avg"), digits=2)
    if present_fps_avg is not None:
        lines.append(f"present_fps_avg: {present_fps_avg:.2f}")
    fps_steady_avg = _sanitize_non_negative_float(report.get("fps_steady_avg"), digits=2)
    if fps_steady_avg is None:
        fps_steady_avg = _sanitize_non_negative_float(summary.get("fps_steady_avg"), digits=2)
    fps_p50_window = _sanitize_non_negative_float(report.get("fps_p50_window"), digits=2)
    if fps_p50_window is None:
        fps_p50_window = _sanitize_non_negative_float(summary.get("fps_p50_window"), digits=2)
    fps_max_window = _sanitize_non_negative_float(report.get("fps_max_window"), digits=2)
    if fps_max_window is None:
        fps_max_window = _sanitize_non_negative_float(summary.get("fps_max_window"), digits=2)
    windows_ge_30fps_pct = _sanitize_non_negative_float(report.get("windows_ge_30fps_pct"), digits=1)
    if windows_ge_30fps_pct is None:
        windows_ge_30fps_pct = _sanitize_non_negative_float(summary.get("windows_ge_30fps_pct"), digits=1)
    fps_window_parts: list[str] = []
    if fps_steady_avg is not None:
        fps_window_parts.append(f"fps_steady_avg={fps_steady_avg:.2f}")
    if fps_p50_window is not None:
        fps_window_parts.append(f"fps_p50_window={fps_p50_window:.2f}")
    if fps_max_window is not None:
        fps_window_parts.append(f"fps_max_window={fps_max_window:.2f}")
    if windows_ge_30fps_pct is not None:
        fps_window_parts.append(f"windows_ge_30fps_pct={windows_ge_30fps_pct:.1f}%")
    if fps_window_parts:
        lines.append(f"fps_windows: {', '.join(fps_window_parts)}")
    gpu_adapter = sanitize_gpu_adapter(report.get("gpu_adapter") or summary.get("gpu_adapter"))
    if gpu_adapter:
        lines.append(f"gpu_adapter: {gpu_adapter}")
    swapchain_probe_count = _sanitize_optional_non_negative_int(report.get("swapchainProbeCount"))
    if swapchain_probe_count is None:
        swapchain_probe_count = _sanitize_optional_non_negative_int(summary.get("swapchainProbeCount"))
    raw_max_luma = report.get("lastSampledMaxLuma")
    if raw_max_luma is None:
        raw_max_luma = summary.get("lastSampledMaxLuma")
    last_sampled_max_luma: int | float | None = _sanitize_optional_non_negative_int(raw_max_luma)
    if last_sampled_max_luma is None:
        last_sampled_max_luma = _sanitize_non_negative_float(raw_max_luma, digits=2)
    suppressed_black_frames = _sanitize_optional_non_negative_int(report.get("suppressedBlackFrames"))
    if suppressed_black_frames is None:
        suppressed_black_frames = _sanitize_optional_non_negative_int(summary.get("suppressedBlackFrames"))
    swapchain_probe_in_flight = _sanitize_optional_bool(report.get("swapchainProbeInFlight"))
    if swapchain_probe_in_flight is None:
        swapchain_probe_in_flight = _sanitize_optional_bool(summary.get("swapchainProbeInFlight"))
    probe_parts: list[str] = []
    if swapchain_probe_count is not None:
        probe_parts.append(f"swapchainProbeCount={swapchain_probe_count}")
    if last_sampled_max_luma is not None:
        probe_parts.append(f"lastSampledMaxLuma={last_sampled_max_luma}")
    if suppressed_black_frames is not None:
        probe_parts.append(f"suppressedBlackFrames={suppressed_black_frames}")
    if swapchain_probe_in_flight is not None:
        probe_parts.append(f"swapchainProbeInFlight={'true' if swapchain_probe_in_flight else 'false'}")
    if probe_parts:
        lines.append(f"swapchain_probe: {', '.join(probe_parts)}")
    render_state = report.get("render_state")
    if isinstance(render_state, Mapping):
        rs_parts: list[str] = []
        for rs_key in (
            "autoLayoutFallbacks",
            "bindGroupValidationFallbacks",
            "bindGroupKindMismatches",
            "missingResourceFallbacks",
            "undersizedBufferZeroPads",
            "paddedBufferWriteSyncs",
            "interstagePatchedPipelines",
            "interstageLocationRemapFixes",
            "fallbackSamplersBound",
            "dynamicOffsetClamps",
            "sampleTypeHintsCount",
        ):
            rs_val = _sanitize_optional_non_negative_int(render_state.get(rs_key))
            if rs_val is not None:
                rs_parts.append(f"{rs_key}={rs_val}")
        if rs_parts:
            lines.append(f"render_state: {', '.join(rs_parts)}")
    pipe_diag = report.get("pipeline_diagnostics")
    if isinstance(pipe_diag, Mapping):
        pd_parts: list[str] = []
        for pd_key in (
            "drawnRenderPipelines",
            "dispatchedComputePipelines",
            "autoLayoutRenderPipelines",
            "interstagePatchedPipelines",
            "fallbackRenderPipelines",
            "pipelinesWithDummyDraws",
            "pipelinesWithZeroPadDraws",
            "pipelinesWithSkippedDraws",
        ):
            pd_val = _sanitize_optional_non_negative_int(pipe_diag.get(pd_key))
            if pd_val is not None:
                pd_parts.append(f"{pd_key}={pd_val}")
        if pd_parts:
            lines.append(f"pipeline_diagnostics: {', '.join(pd_parts)}")
    ghr_parts: list[str] = []
    for ghr_int_key in ("coalescedPresents", "oversizedWgslFallbacks", "deviceLostCount", "deviceRecoveredCount"):
        ghr_val = _sanitize_optional_non_negative_int(report.get(ghr_int_key))
        if ghr_val is None:
            ghr_val = _sanitize_optional_non_negative_int(summary.get(ghr_int_key))
        if ghr_val is not None:
            ghr_parts.append(f"{ghr_int_key}={ghr_val}")
    ranged_pack_active = _sanitize_optional_bool(report.get("rangedPackActive"))
    if ranged_pack_active is None:
        ranged_pack_active = _sanitize_optional_bool(summary.get("rangedPackActive"))
    if ranged_pack_active is not None:
        ghr_parts.append(f"rangedPackActive={'true' if ranged_pack_active else 'false'}")
    if ghr_parts:
        lines.append(f"gpu_hang_recovery: {', '.join(ghr_parts)}")
    first_visible_frame_s = _sanitize_non_negative_float(report.get("first_visible_frame_s"), digits=3)
    if first_visible_frame_s is None:
        first_visible_frame_s = _sanitize_non_negative_float(summary.get("first_visible_frame_s"), digits=3)
    if first_visible_frame_s is None:
        for ms_val in (
            report.get("first_visible_frame_ms"),
            summary.get("first_visible_frame_ms"),
            summary.get("firstVisibleFrameMs"),
        ):
            clean_ms = _sanitize_non_negative_float(ms_val)
            if clean_ms is not None:
                first_visible_frame_s = _sanitize_non_negative_float(clean_ms / 1000.0, digits=3)
                break
    black_loading_s = _sanitize_non_negative_float(report.get("black_loading_s"), digits=3)
    if black_loading_s is None:
        black_loading_s = _sanitize_non_negative_float(summary.get("black_loading_s"), digits=3)
    if black_loading_s is None:
        for ms_val in (
            report.get("black_loading_ms"),
            summary.get("black_loading_ms"),
            summary.get("blackLoadingMs"),
        ):
            clean_ms = _sanitize_non_negative_float(ms_val)
            if clean_ms is not None:
                black_loading_s = _sanitize_non_negative_float(clean_ms / 1000.0, digits=3)
                break
    if first_visible_frame_s is not None:
        if black_loading_s is not None:
            lines.append(
                f"first_visible_frame_s: {first_visible_frame_s} (black_loading_s={black_loading_s})"
            )
        else:
            lines.append(f"first_visible_frame_s: {first_visible_frame_s}")
    elif black_loading_s is not None:
        lines.append(f"black_loading_s: {black_loading_s}")
    js_heap_used_mb = _sanitize_non_negative_float(report.get("js_heap_used_mb"), digits=1)
    if js_heap_used_mb is None:
        js_heap_used_mb = _sanitize_non_negative_float(summary.get("js_heap_used_mb"), digits=1)
    js_heap_total_mb = _sanitize_non_negative_float(report.get("js_heap_total_mb"), digits=1)
    if js_heap_total_mb is None:
        js_heap_total_mb = _sanitize_non_negative_float(summary.get("js_heap_total_mb"), digits=1)
    heap_parts: list[str] = []
    if js_heap_used_mb is not None:
        heap_parts.append(f"used={js_heap_used_mb:.1f}")
    if js_heap_total_mb is not None:
        heap_parts.append(f"total={js_heap_total_mb:.1f}")
    if heap_parts:
        lines.append(f"js_heap_mb: {', '.join(heap_parts)}")
    audio_ring_attached = _sanitize_optional_bool(report.get("audio_ring_attached"))
    if audio_ring_attached is None:
        audio_ring_attached = _sanitize_optional_bool(summary.get("audio_ring_attached"))
    audio_frames_drained = _sanitize_optional_non_negative_int(report.get("audio_frames_drained"))
    if audio_frames_drained is None:
        audio_frames_drained = _sanitize_optional_non_negative_int(summary.get("audio_frames_drained"))
    audio_obj = report.get("audio") if isinstance(report.get("audio"), Mapping) else (
        summary.get("audio") if isinstance(summary.get("audio"), Mapping) else {}
    )
    audio_guest_frames_drained = _sanitize_optional_non_negative_int(
        report.get("audio_guest_frames_drained")
        if "audio_guest_frames_drained" in report
        else (
            summary.get("audio_guest_frames_drained")
            if "audio_guest_frames_drained" in summary
            else audio_obj.get("guest_frames_drained")
        )
    )
    audio_context_state = sanitize_audio_context_state(
        report.get("audio_context_state") or summary.get("audio_context_state") or audio_obj.get("context_state")
    )
    audio_output_state = sanitize_audio_output_state(
        report.get("audio_output_state") or summary.get("audio_output_state") or audio_obj.get("output_state")
    )
    audio_worklet_sab_attached = _sanitize_optional_bool(
        report.get("audio_worklet_sab_attached")
        if "audio_worklet_sab_attached" in report
        else (
            summary.get("audio_worklet_sab_attached")
            if "audio_worklet_sab_attached" in summary
            else audio_obj.get("worklet_sab_attached")
        )
    )
    audio_sample_rate = _sanitize_audio_sample_rate(
        report.get("audio_sample_rate")
        if "audio_sample_rate" in report
        else (
            summary.get("audio_sample_rate")
            if "audio_sample_rate" in summary
            else audio_obj.get("sample_rate")
        )
    )
    audio_parts: list[str] = []
    if audio_ring_attached is not None:
        audio_parts.append(f"attached={'true' if audio_ring_attached else 'false'}")
    if audio_frames_drained is not None:
        audio_parts.append(f"frames_drained={audio_frames_drained}")
    if audio_guest_frames_drained is not None:
        audio_parts.append(f"guest_frames_drained={audio_guest_frames_drained}")
    if audio_context_state is not None:
        audio_parts.append(f"context_state={audio_context_state}")
    if audio_output_state is not None:
        audio_parts.append(f"output_state={audio_output_state}")
    if audio_worklet_sab_attached is not None:
        audio_parts.append(f"worklet_sab_attached={'true' if audio_worklet_sab_attached else 'false'}")
    if audio_sample_rate is not None:
        audio_parts.append(f"sample_rate={audio_sample_rate}")
    if audio_parts:
        lines.append(f"audio_ring: {', '.join(audio_parts)}")

    playability_state = sanitize_playability_state(report.get("playabilityState") or summary.get("playabilityState"))
    if playability_state:
        lines.append(f"playability_state: {playability_state}")
    m4_milestones = report.get("m4_milestones") if isinstance(report.get("m4_milestones"), Mapping) else (
        summary.get("m4_milestones") if isinstance(summary.get("m4_milestones"), Mapping) else {}
    )
    if m4_milestones:
        m4_parts = [f"{k}={m4_milestones[k]}ms" for k in M4_MILESTONES if k in m4_milestones]
        if m4_parts:
            lines.append(f"m4_milestones: {', '.join(m4_parts)}")

    opfs = report.get("opfs") if isinstance(report.get("opfs"), Mapping) else (
        summary.get("opfs") if isinstance(summary.get("opfs"), Mapping) else None
    )
    if isinstance(opfs, Mapping) and opfs:
        rate = opfs.get("opfsHitRatePct")
        rate_str = f"{rate}%" if rate is not None else "n/a"
        lines.append(
            "opfs: "
            f"hits={opfs.get('opfsHits', 0)}, "
            f"misses={opfs.get('opfsMisses', 0)}, "
            f"writes={opfs.get('opfsWrites', 0)}, "
            f"hit_rate={rate_str}, "
            f"bytes_from_opfs={opfs.get('bytesFromOpfs', 0)}"
        )

    loader_marks_line = format_loader_marks_digest_line(
        report.get("loader_marks") if isinstance(report.get("loader_marks"), Mapping) else summary.get("loader_marks")
    )
    if loader_marks_line:
        lines.append(loader_marks_line)

    gpu_memory = report.get("gpu_memory") if isinstance(report.get("gpu_memory"), Mapping) else (
        summary.get("gpu_memory") if isinstance(summary.get("gpu_memory"), Mapping) else None
    )
    if isinstance(gpu_memory, Mapping) and gpu_memory:
        gm_parts: list[str] = []
        for label, key in (
            ("total_live", "totalLiveGpuBytes"),
            ("live_buf", "liveBufferBytes"),
            ("live_tex", "liveTextureBytes"),
            ("peak_buf", "peakBufferBytes"),
            ("peak_tex", "peakTextureBytes"),
            ("staging", "stagingPoolBytes"),
            ("vram", "vramBytes"),
        ):
            raw_b = _sanitize_optional_non_negative_int(gpu_memory.get(key))
            if raw_b is not None:
                gm_parts.append(f"{label}={round(raw_b / (1024.0 * 1024.0), 1):.1f}MB")
        for label, key in (
            ("deferred_destroys", "pendingDeferredDestroys"),
            ("deferred_destroy_bytes", "pendingDeferredDestroyBytes"),
            ("high_water_flushes", "deferredHighWaterFlushes"),
        ):
            raw_c = _sanitize_optional_non_negative_int(gpu_memory.get(key))
            if raw_c is not None:
                gm_parts.append(f"{label}={raw_c}")
        if gm_parts:
            lines.append(f"gpu_memory: {', '.join(gm_parts)}")

    renderer_memory = report.get("renderer_memory") if isinstance(report.get("renderer_memory"), Mapping) else (
        summary.get("renderer_memory") if isinstance(summary.get("renderer_memory"), Mapping) else None
    )
    if isinstance(renderer_memory, Mapping) and renderer_memory:
        rm_parts: list[str] = []
        shared_pthreads = _sanitize_optional_non_negative_int(renderer_memory.get("sharedModulesDeliveredToPthreads"))
        wasm_bytes = _sanitize_optional_non_negative_int(renderer_memory.get("wasmLinearMemoryBytes"))
        if shared_pthreads is not None:
            rm_parts.append(f"shared_modules_pthreads={shared_pthreads}")
        if wasm_bytes is not None:
            rm_parts.append(f"wasm_linear_mb={round(wasm_bytes / (1024.0 * 1024.0), 1):.1f}")
        if rm_parts:
            lines.append(f"renderer_memory: {', '.join(rm_parts)}")

    warm_boot = report.get("warm_boot") if isinstance(report.get("warm_boot"), Mapping) else (
        summary.get("warm_boot") if isinstance(summary.get("warm_boot"), Mapping) else None
    )
    if isinstance(warm_boot, Mapping) and warm_boot:
        cold_wb = warm_boot.get("cold") if isinstance(warm_boot.get("cold"), Mapping) else {}
        warm_wb = warm_boot.get("warm") if isinstance(warm_boot.get("warm"), Mapping) else {}
        delta_wb = warm_boot.get("delta") if isinstance(warm_boot.get("delta"), Mapping) else {}
        wb_parts: list[str] = []
        if cold_wb.get("first_visible_frame_s") is not None or warm_wb.get("first_visible_frame_s") is not None:
            sp = delta_wb.get("first_visible_frame_speedup_pct")
            sp_str = f" ({sp:+.1f}% speedup)" if isinstance(sp, (int, float)) else ""
            wb_parts.append(
                f"fvf={cold_wb.get('first_visible_frame_s')}s->{warm_wb.get('first_visible_frame_s')}s{sp_str}"
            )
        if cold_wb.get("opfsHits") is not None or warm_wb.get("opfsHits") is not None:
            wb_parts.append(f"opfsHits={cold_wb.get('opfsHits')}->{warm_wb.get('opfsHits')}")
        if cold_wb.get("opfsWrites") is not None or warm_wb.get("opfsWrites") is not None:
            wb_parts.append(f"opfsWrites={cold_wb.get('opfsWrites')}->{warm_wb.get('opfsWrites')}")
        if cold_wb.get("opfsHitRatePct") is not None or warm_wb.get("opfsHitRatePct") is not None:
            wb_parts.append(f"opfsHitRatePct={cold_wb.get('opfsHitRatePct')}%->{warm_wb.get('opfsHitRatePct')}%")
        if wb_parts:
            lines.append(f"warm_boot: {', '.join(wb_parts)}")

    input_script = report.get("inputScript") or summary.get("inputScript")
    scripted_inputs_sent = _sanitize_optional_non_negative_int(
        report.get("scripted_inputs_sent")
        if "scripted_inputs_sent" in report
        else summary.get("scripted_inputs_sent")
    )
    if input_script:
        if scripted_inputs_sent is not None:
            lines.append(f"input_script: {input_script} (scripted_inputs_sent={scripted_inputs_sent})")
        else:
            lines.append(f"input_script: {input_script}")
    elif scripted_inputs_sent:
        lines.append(f"scripted_inputs_sent: {scripted_inputs_sent}")
    pipeline_dump = report.get("pipeline_dump") if isinstance(report.get("pipeline_dump"), Mapping) else (
        summary.get("pipeline_dump") if isinstance(summary.get("pipeline_dump"), Mapping) else None
    )
    if isinstance(pipeline_dump, Mapping) and pipeline_dump:
        pd_parts = [
            f"files={pipeline_dump.get('files', 0)}",
            f"native_bin={pipeline_dump.get('native_bin_files', 0)}",
            f"dxil={pipeline_dump.get('dxil_files', 0)}",
            f"manifest={'true' if pipeline_dump.get('has_manifest') else 'false'}",
            f"bytes={pipeline_dump.get('bytes', 0)}",
        ]
        if "manifest_pipelines" in pipeline_dump:
            pd_parts.append(f"pipelines={pipeline_dump['manifest_pipelines']}")
        lines.append(f"pipeline_dump: {', '.join(pd_parts)}")
    if "capturedFrames" in summary:
        non_black = summary.get("nonBlackCanvasFrames")
        nb_label = "skipped" if non_black is None else str(non_black)
        lines.append(f"captured_frames: {summary['capturedFrames']} (non_black_canvas={nb_label})")
    host_memory = report.get("host_memory") if isinstance(report.get("host_memory"), Mapping) else (
        summary.get("host_memory") if isinstance(summary.get("host_memory"), Mapping) else None
    )
    wasm_linear_mb = _resolve_wasm_linear_memory_mb_from_report(report, summary)
    if isinstance(host_memory, Mapping) and host_memory:
        hm_line = chrome_host_memory.format_host_memory_digest_line(host_memory)
        if hm_line:
            if wasm_linear_mb is not None and wasm_linear_mb > 0.0:
                if hm_line == "chrome_host_memory: unavailable":
                    lines.append(hm_line)
                    lines.append(f"wasm_linear_memory: wasm_mem={wasm_linear_mb:.1f}MB")
                else:
                    lines.append(f"{hm_line}, wasm_mem={wasm_linear_mb:.1f}MB")
            else:
                lines.append(hm_line)
    elif wasm_linear_mb is not None and wasm_linear_mb > 0.0:
        lines.append(f"wasm_linear_memory: wasm_mem={wasm_linear_mb:.1f}MB")
    screenshots_summary = report.get("screenshots") if isinstance(report.get("screenshots"), Mapping) else (
        summary.get("screenshots") if isinstance(summary.get("screenshots"), Mapping) else None
    )
    if isinstance(screenshots_summary, Mapping) and screenshots_summary:
        lines.extend(browser_screenshots.format_screenshot_digest(screenshots_summary))
    runtime_diagnostics = report.get("runtime_diagnostics")
    if isinstance(runtime_diagnostics, Mapping) and runtime_diagnostics:
        lines.extend(browser_boot_diagnostics.format_runtime_diagnostics_digest(runtime_diagnostics))
    lines.extend(browser_thread_state_poll.format_thread_state_poll_digest(report.get("thread_state_poll")))

    frame_breakdown = report.get("frame_breakdown") if isinstance(report.get("frame_breakdown"), Mapping) else (
        summary.get("frame_breakdown") if isinstance(summary.get("frame_breakdown"), Mapping) else None
    )
    if isinstance(frame_breakdown, Mapping) and frame_breakdown:
        fb_frames = _sanitize_optional_non_negative_int(frame_breakdown.get("frames")) or 0
        fb_avg = frame_breakdown.get("avgPerFrameMs") if isinstance(frame_breakdown.get("avgPerFrameMs"), Mapping) else {}
        fb_worst = frame_breakdown.get("worstFrame") if isinstance(frame_breakdown.get("worstFrame"), Mapping) else {}
        fb_parts = [f"frames={fb_frames}"]
        if isinstance(fb_avg.get("totalMs"), (int, float)):
            fb_parts.append(f"avg_ms={float(fb_avg['totalMs']):.3f}")
        if isinstance(fb_worst.get("totalMs"), (int, float)):
            fb_parts.append(f"worst_ms={float(fb_worst['totalMs']):.3f}")
        fb_wall = frame_breakdown.get("worstWallFrame") if isinstance(frame_breakdown.get("worstWallFrame"), Mapping) else {}
        if isinstance(fb_wall.get("wallMs"), (int, float)):
            fb_parts.append(
                f"worst_wall_ms={float(fb_wall['wallMs']):.3f}@f{_sanitize_optional_non_negative_int(fb_wall.get('frame')) or 0}"
            )
        fb_over = _sanitize_optional_non_negative_int(frame_breakdown.get("phaseOverWallFrames"))
        if fb_over:
            fb_parts.append(f"phase_over_wall_frames={fb_over}")
        phase_bits: list[str] = []
        for label, key in (
            ("decode", "packetDecodeMs"),
            ("bg", "bindGroupsMs"),
            ("upload", "uploadsAndClearsMs"),
            ("encode", "passEncodeMs"),
            ("present", "presentAcquireMs"),
            ("submit", "queueSubmitMs"),
        ):
            val = fb_avg.get(key)
            if isinstance(val, (int, float)) and val > 0:
                phase_bits.append(f"{label}={float(val):.3f}ms")
        phase_suffix = f" ({', '.join(phase_bits)})" if phase_bits else ""
        lines.append(f"frame_breakdown: {', '.join(fb_parts)}{phase_suffix}")

    memory_timeline = report.get("memory_timeline") if isinstance(report.get("memory_timeline"), Mapping) else (
        summary.get("memory_timeline") if isinstance(summary.get("memory_timeline"), Mapping) else None
    )
    if isinstance(memory_timeline, Mapping) and memory_timeline:
        mt_count = _sanitize_optional_non_negative_int(memory_timeline.get("sampleCount"))
        if mt_count is None and isinstance(memory_timeline.get("samples"), list):
            mt_count = len(memory_timeline["samples"])
        mt_cap = _sanitize_optional_non_negative_int(memory_timeline.get("capacity"))
        mt_peak = memory_timeline.get("peak") if isinstance(memory_timeline.get("peak"), Mapping) else {}
        mt_parts: list[str] = []
        if mt_count is not None:
            mt_parts.append(f"samples={mt_count}/{mt_cap}" if mt_cap else f"samples={mt_count}")
        peak_vram = _sanitize_optional_non_negative_int(mt_peak.get("vramBytes"))
        if peak_vram is not None:
            mt_parts.append(f"peak_vram={round(peak_vram / (1024.0 * 1024.0), 1):.1f}MB")
        peak_heap = _sanitize_optional_non_negative_int(mt_peak.get("jsHeapUsedBytes"))
        if peak_heap is not None and peak_heap > 0:
            mt_parts.append(f"peak_heap={round(peak_heap / (1024.0 * 1024.0), 1):.1f}MB")
        mt_wasm_linear = _summarize_memory_timeline_wasm_linear(memory_timeline)
        if mt_wasm_linear is not None and mt_wasm_linear["peak_mb"] > 0.0:
            start_mb = float(mt_wasm_linear["start_mb"])
            latest_mb = float(mt_wasm_linear["latest_mb"])
            peak_mb = float(mt_wasm_linear["peak_mb"])
            if start_mb != latest_mb or peak_mb > latest_mb:
                if peak_mb > latest_mb:
                    mt_parts.append(f"wasm_mem={start_mb:.1f}->{latest_mb:.1f}MB (peak {peak_mb:.1f}MB)")
                else:
                    mt_parts.append(f"wasm_mem={start_mb:.1f}->{latest_mb:.1f}MB")
            else:
                mt_parts.append(f"peak_wasm_mem={peak_mb:.1f}MB")
        mt_latest = memory_timeline.get("latest") if isinstance(memory_timeline.get("latest"), Mapping) else mt_peak
        if isinstance(mt_latest, Mapping) and mt_latest:
            live_bits: list[str] = []
            for label, key in (
                ("bg", "liveBindGroups"),
                ("tex", "liveTextures"),
                ("buf", "liveBuffers"),
                ("views", "liveViews"),
                ("dummies", "liveDummies"),
            ):
                val = _sanitize_optional_non_negative_int(mt_latest.get(key))
                if val is not None:
                    live_bits.append(f"{label}={val}")
            if live_bits:
                mt_parts.append(f"live({', '.join(live_bits)})")
        if mt_parts:
            lines.append(f"memory_timeline: {', '.join(mt_parts)}")

    shader_quarantine = report.get("shader_quarantine") if isinstance(report.get("shader_quarantine"), Mapping) else (
        summary.get("shader_quarantine") if isinstance(summary.get("shader_quarantine"), Mapping) else None
    )
    if isinstance(shader_quarantine, Mapping) and (
        shader_quarantine.get("enabled")
        or (_sanitize_optional_non_negative_int(shader_quarantine.get("totalSkipped")) or 0) > 0
    ):
        sq_count = _sanitize_optional_non_negative_int(shader_quarantine.get("quarantinedCount")) or 0
        sq_draws = _sanitize_optional_non_negative_int(shader_quarantine.get("quarantinedDrawsSkipped")) or 0
        sq_disp = _sanitize_optional_non_negative_int(shader_quarantine.get("quarantinedDispatchesSkipped")) or 0
        sq_hashes = shader_quarantine.get("quarantinedHashes")
        sq_parts = [
            f"active={sq_count}",
            f"draws_skipped={sq_draws}",
            f"dispatches_skipped={sq_disp}",
        ]
        if shader_quarantine.get("safeSkipsEnabled"):
            sq_parts.append("safe_skips=true")
        if isinstance(sq_hashes, list) and sq_hashes:
            shown = [str(h) for h in sq_hashes[:8]]
            suffix = f" (+{len(sq_hashes) - 8} more)" if len(sq_hashes) > 8 else ""
            sq_parts.append(f"hashes={','.join(shown)}{suffix}")
        lines.append(f"shader_quarantine: {', '.join(sq_parts)}")

    lines.append(
        browser_boot_diagnostics.format_stop_line(
            report,
            boot_log_lines=boot_log_lines,
        )
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Baseline comparison
# ---------------------------------------------------------------------------


def compare_with_baseline(args: argparse.Namespace, run_dir: Path, runs_dir: Path) -> int:
    """Compare `<run_dir>/boot-report.json` against `--baseline` via `compare_boot_reports`."""
    base = Path(args.baseline)
    if not base.is_dir():
        base = runs_dir / args.baseline
    if not (base / "boot-report.json").is_file():
        raise RunnerError(f"baseline run not found: {sanitize_text(str(args.baseline))}")
    argv = [str(base / "boot-report.json"), str(run_dir / "boot-report.json")]
    for pattern in args.ignore:
        argv += ["--ignore", pattern]
    if args.time_tolerance is not None:
        argv += ["--time-tolerance", str(args.time_tolerance)]
    if args.count_tolerance is not None:
        argv += ["--count-tolerance", str(args.count_tolerance)]
    print(f"[compare] against {basename_label(base)}")
    code = compare_boot_reports.main(argv)
    return 1 if code == 1 else (2 if code == 2 else 0)


# ---------------------------------------------------------------------------
# CLI & main entrypoint
# ---------------------------------------------------------------------------


class _NoHyphenBreakHelpFormatter(argparse.HelpFormatter):
    """Wrap help text on whitespace only so hyphenated preset/flag names stay intact."""

    def _split_lines(self, text: str, width: int) -> list[str]:
        text = self._whitespace_matcher.sub(" ", text).strip()
        return textwrap.wrap(text, width, break_on_hyphens=False)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Rebuild stale browser Wasm64 artifacts, start local COOP/COEP server + Chrome CDP, "
            "collect logs/telemetry/boot-report.json, and optionally compare against a baseline."
        ),
        epilog="Exit code: 0 ok, 1 fault, smoke failure or baseline differences, 2 usage or build error, 3 no report.",
        formatter_class=_NoHyphenBreakHelpFormatter,
    )
    p.add_argument("--preset", choices=sorted(PRESETS), default="smoke")
    p.add_argument("--name", help="run name (default <preset>-<timestamp>)")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="run synthetic browser smoke boot with zero game files (skips recomp/Wasm64 build stages)",
    )
    p.add_argument("--exe", type=Path, help="game executable for recompilation (default $PLAYGTA6_EXE)")
    p.add_argument("--boot-dir", type=Path, help="recompiled boot directory served at /boot/ (default work/recomp_build)")
    p.add_argument("--game-dir", type=Path, help="local game directory served at /game/ (default $GTA6_GAME_DIR)")
    p.add_argument("--shader-pack", type=Path, help="WGPK shader pack (+ sidecars); staged as <shaders dir>/splash.wgsl.pack, served at /shaders/splash.wgsl.pack (a streamed v2 pack keeps its name)")
    p.add_argument(
        "--allow-stale-pack",
        action="store_true",
        help="accept a --shader-pack built by a translator older than the required fixes "
        "(tools/shader_pack_freshness.py); the run only warns either way",
    )
    p.add_argument("--out-dir", type=Path, help="Wasm64 output directory (default web/dist)")
    p.add_argument("--build-dir", type=Path, help="browser build cache directory (default work/browser-boot)")
    p.add_argument("--runs-dir", type=Path, help="run directories (default work/browser-boot/runs)")
    p.add_argument("--runtime-lib", type=Path, help="override PIC libplaygta6_core.a (skips runtime CMake build)")
    p.add_argument("--port", type=int, default=0, help="local server port (default 0 = ephemeral free port)")
    p.add_argument("--duration-s", type=float, default=None, help="run duration in seconds (default from preset)")
    p.add_argument(
        "--frame-interval-s",
        type=float,
        default=DEFAULT_FRAME_INTERVAL_S,
        help="seconds between screenshots when --capture-frames or --mp4 is set (default 1.0)",
    )
    head_group = p.add_mutually_exclusive_group()
    head_group.add_argument("--headless", dest="headless", action="store_true", default=True, help="launch Chrome headless (default)")
    head_group.add_argument("--headed", dest="headless", action="store_false", help="launch Chrome with a visible window")
    p.add_argument("--chrome", type=Path, help="Chrome/Chromium/Edge binary (default $CHROME_PATH or auto-discover)")
    p.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=None,
        help=f"parallel build jobs (default CPU count; capped to {LOW_RAM_MAX_BUILD_JOBS} in low-RAM mode when unset)",
    )
    p.add_argument(
        "--pthread-pool-size",
        type=int,
        default=None,
        metavar="N",
        help=(
            "override Emscripten -sPTHREAD_POOL_SIZE=N passed to build_guest_wasm.py "
            f"(must be >= 1; low-RAM mode caps to {LOW_RAM_PTHREAD_POOL_SIZE} when unset)"
        ),
    )
    low_ram_group = p.add_mutually_exclusive_group()
    low_ram_group.add_argument(
        "--low-ram",
        dest="low_ram",
        action="store_true",
        default=None,
        help=(
            f"force 16 GB low-RAM browser mode ON (bounded pthread pool={LOW_RAM_PTHREAD_POOL_SIZE} "
            f"& build/link jobs, Range-streamed v2 shaders when available, ramProfile=low; "
            f"auto-enabled in real-game mode when host RAM <= {LOW_RAM_THRESHOLD_GB:.0f} GB; "
            "V8 Wasm memory-saver flags are ON by default unless --no-wasm-memory-saver is passed)"
        ),
    )
    low_ram_group.add_argument(
        "--no-low-ram",
        dest="low_ram",
        action="store_false",
        help=(
            f"force 16 GB low-RAM browser mode OFF (disables <= {LOW_RAM_THRESHOLD_GB:.0f} GB host RAM "
            "auto-detection; keeps default V8 Wasm memory-saver flags ON unless --no-wasm-memory-saver "
            "or --eager-wasm-tier-up is passed)"
        ),
    )
    wasm_mem_group = p.add_mutually_exclusive_group()
    wasm_mem_group.add_argument(
        "--wasm-memory-saver",
        dest="wasm_memory_saver",
        action="store_true",
        default=True,
        help=(
            "pass V8 Wasm lazy memory-saver flags ("
            + " ".join(DEFAULT_V8_WASM_MEMORY_SAVER_JS_FLAGS)
            + ") to Chrome to avoid eager Liftoff compilation of uncalled functions while keeping "
            "dynamic TurboFan tier-up enabled for hot functions "
            "(default: ON regardless of host RAM or --no-low-ram; 100%% lossless)"
        ),
    )
    wasm_mem_group.add_argument(
        "--no-wasm-memory-saver",
        "--eager-wasm-tier-up",
        dest="wasm_memory_saver",
        action="store_false",
        help=(
            "disable default V8 Wasm memory-saver flags and allow eager Liftoff + TurboFan compilation "
            "(benchmarking only; adds ~2-3+ GiB Chrome private commit on large split guest modules)"
        ),
    )
    p.add_argument(
        "--wasm-no-tier-up",
        dest="wasm_no_tier_up",
        action="store_true",
        default=False,
        help=(
            f"opt in to Liftoff-only Wasm execution by appending {V8_WASM_NO_TIER_UP_JS_FLAG} to Chrome "
            "--js-flags (useful on <= 20 GB RAM hosts to avoid TurboFan JIT memory overhead at the cost "
            "of ~1.7-2x slower hot guest CPU loops; cannot be combined with --no-wasm-memory-saver / --eager-wasm-tier-up)"
        ),
    )
    p.add_argument(
        "--wasm-max-committed-code-mb",
        dest="wasm_max_committed_code_mb",
        type=int,
        default=None,
        help=(
            "optional positive MiB cap passed as --wasm-max-committed-code-mb=<MB> to Chrome --js-flags "
            "to tighten V8 Wasm code GC pressure (opt-in; V8 default is 4095 MB and a too-low hard cap "
            "can trigger V8 fatal OOM on large split Wasm64 modules)"
        ),
    )
    p.add_argument("--trust-build", action="store_true", help="skip build staleness checks and use existing artifacts")
    p.add_argument("--probe-functions", type=Path, metavar="FILE",
                   help="lift with an entry / exit hook in each function whose hex VA is listed in FILE (one per "
                        "line; keep the file outside git); e.g. the watched-section open / close functions of the "
                        "section_open_va / section_close_va boot options")
    p.add_argument("--wasm-symbols", action="store_true",
                   help="link runtime.wasm and the guest parts with their function names and a symbol map (runtime.js.symbols) instead of "
                        "stripping it, so a trap's wasm-function[N] frames are named; same optimization, relinks a "
                        "stripped build")
    p.add_argument("--cpu-profile", metavar="START-END", type=_cpu_profile_window_arg,
                   help="record a Chrome trace with V8's sampling CPU profiler (~1 ms, every thread: page, workers, "
                        "pthreads) from START to END seconds after navigation, e.g. 9-30; writes cpu-trace.json.gz "
                        "and a per-thread self-time digest cpu-profile.txt (tools/browser_cpu_profile.py). Pair with "
                        "--wasm-symbols so wasm frames are named. Env PLAYGTA6_TRACE_COLLECT_TIMEOUT_S sets how long to wait for the trace flush")
    p.add_argument("--chrome-trace", metavar="START-END", type=_cpu_profile_window_arg,
                   help="record a Chrome trace of the GPU process (gpu, gpu.dawn, gpu.service, ipc, mojom, toplevel; "
                        "no V8) from START to END seconds after navigation and end it explicitly at END, so it is saved "
                        "even if the page traps later; writes chrome-trace.json.gz and a per-thread slice digest "
                        "chrome-trace.txt (tools/browser_gpu_trace.py). With --cpu-profile only in a window that does not overlap it")
    p.add_argument("--rebuild", action="store_true", help="force rebuilding all real-game stages")
    p.add_argument("--no-build", action="store_true", help="fail instead of building any stale stage")
    p.add_argument("--dry-run", action="store_true", help="print sanitized build/launch plan as JSON and exit")
    p.add_argument(
        "--build-only",
        action="store_true",
        help="run the build stages and stage the shader pack, then exit: no server, no Chrome, no run directory",
    )
    p.add_argument("--web-dir", type=Path, help="web root served at / (default <repo>/web; --out-dir should live in it)")
    p.add_argument(
        "--capture-frames",
        nargs="?",
        const=True,
        default=None,
        metavar="DIR",
        help=(
            "capture periodic CDP screenshots: pass DIR to write PNGs into DIR "
            "(at --capture-interval-sec), or omit DIR to write JPEGs into <run-dir>/frames/"
        ),
    )
    p.add_argument(
        "--capture-interval-sec",
        type=float,
        default=DEFAULT_CAPTURE_INTERVAL_SEC,
        metavar="SEC",
        help="positive finite seconds between PNG screenshots when --capture-frames <dir> is set (default 2.0)",
    )
    p.add_argument("--mp4", action="store_true", help="encode captured frames to capture.mp4 via ffmpeg")
    p.add_argument(
        "--mp4-fps",
        type=float,
        default=None,
        metavar="FPS",
        help="positive finite framerate for capture.mp4 via ffmpeg (default derived from frame capture interval)",
    )
    p.add_argument(
        "--mp4-skip-black",
        action="store_true",
        help="omit leading black-only boot frames when building capture.mp4 via ffmpeg",
    )
    p.add_argument(
        "--hide-hud",
        action="store_true",
        help="append hud=0 to the target URL for clean fullscreen captures without the HUD card",
    )
    p.add_argument(
        "--hold-until-visible",
        choices=HOLD_UNTIL_VISIBLE_CHOICES,
        default=None,
        help=(
            "override splash hold-until-visible gating via URL query parameter "
            "(on: holdUntilVisible=1, off: holdUntilVisible=0, auto/omitted: page default)"
        ),
    )
    p.add_argument("--baseline", help="earlier run (name in runs-dir or directory path) to compare against")
    p.add_argument("--ignore", action="append", default=[], metavar="PATTERN", help="compare_boot_reports --ignore")
    p.add_argument("--time-tolerance", type=float, metavar="REL", help="compare_boot_reports --time-tolerance")
    p.add_argument("--count-tolerance", type=float, metavar="REL", help="compare_boot_reports --count-tolerance")
    p.add_argument(
        "--input-script",
        default=None,
        metavar="PRESET",
        help=(
            "sanitized scripted-input preset appended as ?inputScript=<preset> "
            f"(allowed: {', '.join(sorted(ALLOWED_INPUT_SCRIPT_PRESETS.values()))})"
        ),
    )
    p.add_argument(
        "--shader-stage-dir",
        type=Path,
        default=None,
        help="stage --shader-pack here instead of <build-dir>/staged-shaders (the server serves it at /shaders/; "
        "use a separate dir for a full WGPK v2 pack so it is not mixed with another pack)",
    )
    p.add_argument(
        "--stream-threshold-mb",
        type=float,
        default=None,
        metavar="MB",
        help="positive finite MiB threshold appended as streamThresholdMb=<N> to the target URL (default 64 MiB auto HTTP Range streaming)",
    )
    p.add_argument(
        "--safe-skips",
        action="store_true",
        help=(
            "append safeSkips=1 to the target URL to quarantine known GPU-hang shaders "
            f"(built-in: {', '.join(SAFE_SKIP_SHADERS)})"
        ),
    )
    p.add_argument(
        "--skip-shader",
        action="append",
        default=[],
        metavar="HASH",
        help=(
            "repeatable 64-bit hex shader hash (or comma-separated list) appended as "
            "skipShaders=... to quarantine draws/dispatches in wgpu_worker"
        ),
    )
    wasm_log_group = p.add_mutually_exclusive_group()
    wasm_log_group.add_argument(
        "--console-wasm-log",
        dest="console_wasm_log",
        action="store_true",
        default=None,
        help=(
            "append consoleWasmLog=1 to stream untruncated [pg6-boot] Wasm/boot/d3d12_xs logs "
            "into <run>/boot.log (default: enabled for real-game boots, disabled for --smoke)"
        ),
    )
    wasm_log_group.add_argument(
        "--no-console-wasm-log",
        dest="console_wasm_log",
        action="store_false",
        help="disable ?consoleWasmLog=1 console streaming into <run>/boot.log",
    )
    p.add_argument(
        "--screenshot-at",
        action="append",
        default=[],
        metavar="SPEC",
        help=(
            "repeatable/comma-separated Native-parity screenshot schedule saved to "
            "<run>/screenshots/shot_<tag>.png with visual classification "
            "(time: 30s/500ms, frames: f1/p500, milestones: FIRST_VISIBLE_FRAME/first_visible/START_SCREEN/"
            "INTRO_VIDEO/MAIN_MENU/IN_GAME/end, or 'default'/'auto')"
        ),
    )
    p.add_argument(
        "--user-data-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "persistent Chrome user-data directory preserved across runs (retains OPFS/IndexedDB "
            "userdata for returning-boot testing; refuses tracked repository directories)"
        ),
    )
    p.add_argument(
        "--persist-profile",
        action="store_true",
        help=(
            f"keep a persistent Chrome profile under <build-dir>/{_DEFAULT_PERSIST_PROFILE_NAME} "
            "across runs (when --user-data-dir is not specified)"
        ),
    )
    p.add_argument(
        "--boot-options",
        default=None,
        metavar="JSON_OR_PATH",
        help="inline JSON object or path to JSON file validated and staged as boot-options.json",
    )
    p.add_argument(
        "--report-to-log",
        action="store_true",
        help="set report_to_log=true in validated boot-options.json",
    )
    p.add_argument(
        "--bink-skip",
        action="store_true",
        help=(
            "dev boots: set bink_skip=true in boot-options.json (B4): the guest Bink2Scarlett.dll is left "
            "out and the shim ends every movie at once, so the title skips its videos without decoding"
        ),
    )
    p.add_argument(
        "--max-wall-ms",
        type=int,
        default=None,
        metavar="MS",
        help="set max_wall_ms=<uint64> in validated boot-options.json",
    )
    p.add_argument(
        "--dump-pipelines",
        action="store_true",
        help=f'set dump_pipelines_dir="{DEFAULT_DUMP_PIPELINES_DIR}" in validated boot-options.json',
    )
    p.add_argument(
        "--pipeline-warm-url",
        metavar="PATH",
        help="same-origin path of a browser pipeline warm list to prewarm from when OPFS has none "
        "(e.g. /shaders/pipeline-warm.pg6w next to the pack; #2419)",
    )
    p.add_argument(
        "--pipeline-warm-export",
        action="store_true",
        help="POST the browser pipeline warm list to <run>/pg6_dump/pipeline-warm.pg6w on each save (needs --dump-pipelines)",
    )
    p.add_argument(
        "--save-warm-list",
        type=Path,
        metavar="FILE",
        help="after the run, extract the browser pipeline warm list from the run's Chrome profile (OPFS) into FILE "
        "(tools/collect_warm_list.py; feed it to tools/pack_prewarm_list.py or build_shader_pack.ps1 -PrewarmList)",
    )
    p.add_argument(
        "--no-pipeline-warm",
        action="store_true",
        help="disable the browser pipeline warm list (no recording, no prewarm)",
    )
    boot_query_flags.add_gpu_diag_args(p)
    p.add_argument(
        "--visual-probe",
        action="store_true",
        default=False,
        help="opt-in 3D-world frame visual probe (?visualProbe=1, web/workers/frame_visual_probe.js)",
    )
    p.add_argument(
        "--compute-no-skip",
        action="store_true",
        default=False,
        help="opt-in: build still-compiling compute pipelines synchronously at SetComputePipeline "
        "instead of skipping their dispatches (?computeNoSkip=1, #2419)",
    )
    p.add_argument("--luma-sample-s", type=float, default=None, metavar="N", help="sample canvas luma every N s (tiny in-page downscale, no images): luma.csv + `luma` report summary")
    p.add_argument("--luma-black-threshold", type=float, default=luma_sampler.DEFAULT_BLACK_THRESHOLD, metavar="L", help="mean luma (0-255) below which a luma sample counts as black (default %(default)s)")
    p.add_argument(
        "--quiet-server",
        action="store_true",
        help="pass --quiet to server/serve_local.py to suppress per-request access logs during long captures",
    )
    p.add_argument(
        "--allow-stale",
        action="store_true",
        help="pass --allow-stale to server/serve_local.py so stale Wasm/shader packs warn instead of blocking",
    )
    p.add_argument(
        "--warm-boot-check",
        action="store_true",
        help=(
            "run a second warm-reload boot pass reusing the exact same temporary Chrome profile "
            "(preserving OPFS cache) and report cold vs warm deltas"
        ),
    )
    p.add_argument(
        "--warm-duration-s",
        type=float,
        default=None,
        metavar="N",
        help="warm-reload pass duration in seconds when --warm-boot-check is set (default: same as --duration-s)",
    )
    p.add_argument("--bcpack-tables", type=Path, default=None, metavar="FILE", help="user-supplied BCPack .pg6bcpak tables (docs/BCPACK.md)")
    return p


def _resolve_game_dir(args: argparse.Namespace, env: Mapping[str, str], repo: Path) -> Path | None:
    if args.game_dir is not None:
        return resolve_against_repo(args.game_dir, repo)
    for key in ("GTA6_GAME_DIR", "PLAYGTA6_GAME_DIR"):
        raw = (env.get(key) or "").strip()
        if raw:
            return resolve_against_repo(raw, repo)
    dotenv_val = load_dotenv_value(repo, "GTA6_GAME_DIR")
    if dotenv_val:
        return resolve_against_repo(dotenv_val, repo)
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: CommandRunner = run_command,
    session_runner: Callable[..., BrowserSessionResult] | None = None,
    chrome_discoverer: Callable[..., Path | None] = discover_chrome,
    ram_detector: Callable[[], float | None] | None = None,
    env: Mapping[str, str] | None = None,
    repo_root: Path = REPO_ROOT,
) -> int:
    env_map = os.environ if env is None else env
    try:
        args = build_arg_parser().parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code in (0, None) else 2
    if env_map is os.environ and runner is run_command:
        install_termination_handlers()
    if env_map is os.environ and runner is run_command:  # real runs only: free disk under PLAYGTA6_MIN_FREE_GB trims the caches first
        import trim_caches  # noqa: PLC0415
        import cache_root  # noqa: PLC0415
        cache_root.legacy_hint(env_map, lambda m: print(m, file=sys.stderr, flush=True))
        trim_caches.auto_trim_if_low(env_map, repo_root)
    try:
        return _run(
            args,
            runner=runner,
            session_runner=session_runner or run_browser_session,
            chrome_discoverer=chrome_discoverer,
            ram_detector=ram_detector,
            env=env_map,
            repo=repo_root.resolve(),
        )
    except RunnerError as exc:
        print(f"error: {sanitize_text(str(exc))}", file=sys.stderr)
        return 2
    finally:
        if env_map is os.environ and runner is run_command:  # PLAYGTA6_CACHE_MAX_GB: cap all the caches together
            import trim_caches  # noqa: PLC0415
            trim_caches.enforce_total_cap(env_map, repo=repo_root)


def _run(
    args: argparse.Namespace,
    *,
    runner: CommandRunner,
    session_runner: Callable[..., BrowserSessionResult],
    chrome_discoverer: Callable[..., Path | None],
    ram_detector: Callable[[], float | None] | None,
    env: Mapping[str, str],
    repo: Path,
) -> int:
    if args.rebuild and args.trust_build:
        raise RunnerError("cannot combine --rebuild and --trust-build")
    if args.rebuild and args.no_build:
        raise RunnerError("cannot combine --rebuild and --no-build")
    if args.port < 0 or args.port > 65535:
        raise RunnerError(f"invalid --port {args.port} (expected 0..65535)")
    if args.duration_s is not None and args.duration_s <= 0:
        raise RunnerError("--duration-s must be > 0")
    if getattr(args, "cpu_profile", None) and getattr(args, "chrome_trace", None) and browser_cpu_profile.windows_overlap(
        browser_cpu_profile.parse_window(args.cpu_profile), browser_cpu_profile.parse_window(args.chrome_trace)
    ):
        raise RunnerError("--cpu-profile and --chrome-trace windows overlap (one Chrome trace at a time)")
    if not math.isfinite(args.frame_interval_s) or args.frame_interval_s <= 0:
        raise RunnerError("--frame-interval-s must be > 0")
    capture_interval_sec = validate_capture_interval_sec(args.capture_interval_sec)
    capture_frames_enabled, capture_frames_dir = validate_capture_frames_arg(args.capture_frames, repo)
    mp4_fps = validate_mp4_fps(args.mp4_fps)
    mp4_skip_black = bool(args.mp4_skip_black)
    hide_hud = bool(args.hide_hud)
    hold_until_visible = validate_hold_until_visible(args.hold_until_visible)
    quiet_server = bool(args.quiet_server)
    warm_boot_check = bool(args.warm_boot_check)
    warm_duration_override = validate_warm_duration_s(args.warm_duration_s)
    if args.jobs is not None and args.jobs < 1:
        raise RunnerError("--jobs must be >= 1")
    luma = luma_sampler.from_args(args, RunnerError)
    if args.pthread_pool_size is not None and args.pthread_pool_size < 1:
        raise RunnerError("--pthread-pool-size must be >= 1")

    low_ram_enabled, low_ram_reason, host_ram_gb = resolve_low_ram_mode(
        args.low_ram,
        smoke=bool(args.smoke),
        ram_detector=ram_detector,
    )
    host_commit = None if args.smoke else chrome_host_memory.read_system_commit_bytes()
    commit_warning = chrome_host_memory.commit_headroom_warning(*(host_commit or (None, None)))
    if commit_warning:
        print(f"[run] WARNING: {commit_warning}", file=sys.stderr)
    wasm_memory_saver_enabled = bool(args.wasm_memory_saver)
    wasm_no_tier_up_enabled = bool(args.wasm_no_tier_up)
    wasm_max_committed_code_mb = args.wasm_max_committed_code_mb
    if wasm_max_committed_code_mb is not None and wasm_max_committed_code_mb < 1:
        raise RunnerError("--wasm-max-committed-code-mb must be >= 1")
    if not wasm_memory_saver_enabled and wasm_no_tier_up_enabled:
        raise RunnerError(
            "cannot combine --wasm-no-tier-up with --no-wasm-memory-saver / --eager-wasm-tier-up"
        )
    effective_chrome_js_flags = list(
        resolve_chrome_js_flags(
            wasm_memory_saver=wasm_memory_saver_enabled,
            wasm_no_tier_up=wasm_no_tier_up_enabled,
            wasm_max_committed_code_mb=wasm_max_committed_code_mb,
        )
    )
    default_jobs = os.cpu_count() or 1
    if args.jobs is not None:
        effective_jobs = int(args.jobs)
    elif low_ram_enabled:
        effective_jobs = max(1, min(default_jobs, LOW_RAM_MAX_BUILD_JOBS))
    else:
        effective_jobs = default_jobs
    if args.pthread_pool_size is not None:
        effective_pthread_pool_size: int | None = int(args.pthread_pool_size)
    elif low_ram_enabled:
        effective_pthread_pool_size = LOW_RAM_PTHREAD_POOL_SIZE
    else:
        effective_pthread_pool_size = None
    effective_link_jobs: int | None = LOW_RAM_MAX_LINK_JOBS if low_ram_enabled else None

    input_script = validate_input_script_preset(args.input_script)
    stream_threshold_mb = validate_stream_threshold_mb(args.stream_threshold_mb)
    safe_skips = bool(args.safe_skips)
    skip_shaders = validate_skip_shaders(args.skip_shader)
    console_wasm_log = resolve_console_wasm_log(args.console_wasm_log, smoke=bool(args.smoke))
    screenshot_triggers = validate_screenshot_at_specs(args.screenshot_at)
    screenshot_at_specs = [t.raw for t in screenshot_triggers]
    screenshot_at_tags = [t.tag for t in screenshot_triggers]
    dump_pipelines = bool(args.dump_pipelines)
    pipeline_warm_query = build_pipeline_warm_query(
        url=args.pipeline_warm_url,
        export=bool(args.pipeline_warm_export),
        disabled=bool(args.no_pipeline_warm),
        dump_pipelines=dump_pipelines,
    )
    if args.lazy_pso:
        pipeline_warm_query = [*pipeline_warm_query, ("lazyPso", "1")]
    if args.gpu_breadcrumbs is not None:
        pipeline_warm_query = [*pipeline_warm_query, ("gpuBreadcrumbs", str(max(1, args.gpu_breadcrumbs)))]
    pipeline_warm_query = [*pipeline_warm_query, *boot_query_flags.trace_query(args)]
    if args.rb_trace:
        pipeline_warm_query = [*pipeline_warm_query, ("rbTrace", "1")]
    if args.no_bg_fast_path:
        pipeline_warm_query = [*pipeline_warm_query, ("bgFastPath", "0")]
    if args.submit_cap is not None:
        if not 0 <= args.submit_cap <= 64:
            raise RunnerError("--submit-cap must be 0..64")
        pipeline_warm_query = [*pipeline_warm_query, ("submitCap", str(args.submit_cap))]
    pipeline_warm_query = [*pipeline_warm_query, *boot_query_flags.pipeline_wait_query(args, RunnerError)]
    if args.submit_batch is not None:
        pipeline_warm_query = [*pipeline_warm_query, ("submitBatch", str(0 if args.submit_batch < 2 else min(64, args.submit_batch)))]
    if args.gpu_pass_time is not None:
        if args.gpu_pass_time <= 0:
            raise RunnerError("--gpu-pass-time must be > 0")
        pipeline_warm_query = [*pipeline_warm_query, ("gpuPassTime", str(args.gpu_pass_time))]
    if args.frame_graph_trace is not None:
        if args.frame_graph_trace <= 0:
            raise RunnerError("--frame-graph-trace must be > 0")
        pipeline_warm_query = [*pipeline_warm_query, ("frameGraphTrace", str(args.frame_graph_trace))]
    if args.shader_churn:
        pipeline_warm_query = [*pipeline_warm_query, ("shaderChurn", "1")]
    if args.shader_module_mb is not None:
        pipeline_warm_query = [*pipeline_warm_query, ("shaderModuleMb", str(args.shader_module_mb))]
    resolved_boot_options = parse_and_validate_boot_options(
        boot_options=args.boot_options,
        report_to_log=bool(args.report_to_log),
        max_wall_ms=args.max_wall_ms,
        dump_pipelines=dump_pipelines,
        bink_skip=bool(args.bink_skip),
        repo_root=repo,
    )
    effective_dump_pipelines = bool(
        dump_pipelines
        or (isinstance(resolved_boot_options, Mapping) and bool(resolved_boot_options.get("dump_pipelines_dir")))
    )

    preset_cfg = PRESETS[args.preset]
    if args.duration_s is not None:
        duration_s = float(args.duration_s)
    elif args.smoke and args.preset == "smoke":
        duration_s = SMOKE_MODE_DEFAULT_DURATION_S
    else:
        duration_s = float(preset_cfg["duration_s"])
    warm_duration_s = warm_duration_override if warm_duration_override is not None else duration_s
    cdp_send_input = bool(preset_cfg["input"]) and (input_script is None)
    effective_send_input = bool(cdp_send_input or input_script is not None)
    input_mode = "input-script" if input_script is not None else ("cdp-enter" if cdp_send_input else "none")

    build_dir = resolve_against_repo(args.build_dir or DEFAULT_BUILD_DIR_REL, repo)
    persistent_profile_dir = validate_user_data_dir_arg(
        args.user_data_dir,
        persist_profile=bool(args.persist_profile),
        build_dir=build_dir,
        repo_root=repo,
    )
    runs_dir = resolve_against_repo(args.runs_dir or prebuilt_guard.default_runs_dir(build_dir) or (build_dir / "runs"), repo)
    if prebuilt_guard.containing_prebuilt(build_dir) is not None:
        if prebuilt_guard.containing_prebuilt(runs_dir) is not None:
            raise RunnerError(f"--runs-dir {runs_dir} is inside the prebuilt build "
                              f"{prebuilt_guard.containing_prebuilt(build_dir)}; a prebuilt stays read-only")
        print(f"[prebuilt] runs go to {runs_dir} (the prebuilt build is never written)", file=sys.stderr, flush=True)
    boot_dir = resolve_against_repo(args.boot_dir or DEFAULT_BOOT_DIR_REL, repo)
    out_dir = resolve_against_repo(args.out_dir or DEFAULT_OUT_DIR_REL, repo)
    web_dir = resolve_against_repo(args.web_dir, repo) if args.web_dir else repo / "web"
    runtime_lib_override = resolve_against_repo(args.runtime_lib, repo) if args.runtime_lib else None

    exe: Path | None = None
    if args.exe is not None:
        exe = resolve_against_repo(args.exe, repo)
    elif env.get("PLAYGTA6_EXE"):
        exe = resolve_against_repo(env["PLAYGTA6_EXE"], repo)
    game_dir = None if args.smoke else _resolve_game_dir(args, env, repo)
    bcpack_cfg = bcpack_browser_config.resolve_for_browser_boot(args.bcpack_tables, env, repo, RunnerError, sys.stderr)
    shader_pack = resolve_against_repo(args.shader_pack, repo) if args.shader_pack else None
    if low_ram_enabled and shader_pack is None and not args.smoke:
        env_v2_raw = (env.get("PLAYGTA6_NATIVE_SHADER_PACK") or "").strip()
        if env_v2_raw:
            env_v2_path = resolve_against_repo(env_v2_raw, repo)
            if is_streamable_wgpk_v2_pack(env_v2_path):
                shader_pack = env_v2_path
    shader_stage_dir = (
        resolve_against_repo(args.shader_stage_dir, repo) if args.shader_stage_dir else build_dir / "staged-shaders"
    )

    if low_ram_enabled:
        print(
            format_low_ram_banner(
                reason=low_ram_reason,
                js_flags=effective_chrome_js_flags,
                pthread_pool_size=effective_pthread_pool_size,
                jobs=effective_jobs,
                link_jobs=effective_link_jobs,
            ),
            file=sys.stderr,
            flush=True,
        )

    name = args.name or f"{'smoke' if args.smoke and args.preset == 'smoke' else args.preset}-{time.strftime('%Y%m%d-%H%M%S')}"
    if not re.fullmatch(r"[A-Za-z0-9._-]+", name):
        raise RunnerError(f"invalid run name {name!r}")
    run_dir = runs_dir / name
    if not args.dry_run and run_dir.exists() and any(run_dir.iterdir()):
        raise RunnerError(f"run directory {basename_label(run_dir)} already exists (pick another --name)")

    if not args.smoke and not args.dry_run:
        if exe is not None and not exe.is_file():
            raise RunnerError(f"exe not found: {basename_label(exe)}")
        if args.game_dir is not None and (game_dir is None or not game_dir.is_dir()):
            raise RunnerError(f"game directory not found: {basename_label(args.game_dir)}")
    if shader_pack is not None and not args.dry_run and not shader_pack.is_file():
        raise RunnerError(f"shader pack not found: {basename_label(shader_pack)}")
    shader_pack_info = None
    if shader_pack is not None and shader_pack.is_file():
        shader_pack_info = shader_pack_freshness.check_pack(shader_pack, repo, allow_stale=args.allow_stale_pack)
        pack_line = shader_pack_freshness.warning_line(shader_pack_info, "[run]")
        if pack_line:
            print(pack_line, file=sys.stderr, flush=True)

    if not args.smoke and not out_dir.resolve().is_relative_to(web_dir.resolve()):
        unserved = (
            f"--out-dir {repo_relative_label(out_dir, repo)} is not inside the served web root "
            f"{repo_relative_label(web_dir, repo)}, so the page cannot load runtime.wasm and the web app "
            "would silently fall back to the smoke demo (pass --web-dir <dir containing --out-dir>, "
            "or use an --out-dir under the web root)"
        )
        if not args.dry_run:
            raise RunnerError(unserved)
        print(f"[warn] {unserved}", file=sys.stderr, flush=True)

    if args.trust_build or args.smoke:
        plan = Plan()
    else:
        plan, _runtime_lib = make_build_plan(
            repo=repo,
            build_dir=build_dir,
            boot_dir=boot_dir,
            out_dir=out_dir,
            exe=exe,
            game_dir=game_dir,
            runtime_lib_override=runtime_lib_override,
            jobs=effective_jobs,
            force=args.rebuild,
            smoke=args.smoke,
            lift_cache_dir=None if args.dry_run else lift_cache.lift_cache_dir(None, env),
            lift_cache_keep=lift_cache.lift_cache_keep(env),
            shard_cache=None if args.dry_run else lift_cache.shard_cache_dir(
                lift_cache.lift_cache_dir(None, env), env),
            shard_cache_bytes=lift_cache.shard_cache_max_bytes(env),
            low_ram=low_ram_enabled,
            pthread_pool_size=effective_pthread_pool_size,
            link_jobs=effective_link_jobs,
            probe_functions=getattr(args, "probe_functions", None),
            wasm_symbols=getattr(args, "wasm_symbols", False),
        )

    prefer_in_place_shaders = _should_prefer_in_place_shader_serving(shader_pack, stream_threshold_mb)
    shader_plan = (
        plan_shader_staging(shader_pack, shader_stage_dir, prefer_in_place=prefer_in_place_shaders)
        if shader_pack is not None
        else []
    )
    chrome_path = None if args.build_only else chrome_discoverer(args.chrome, env=env)
    sanitized_plan = plan.sanitized(repo)

    for step in sanitized_plan:
        print(f"[plan] {step['stage']}: {step['reason']}", file=sys.stderr)

    effective_shaders_dir: Path | None = None
    if shader_pack is not None:
        if prefer_in_place_shaders and can_serve_shader_pack_in_place(shader_pack):
            effective_shaders_dir = shader_pack.parent
        else:
            effective_shaders_dir = shader_stage_dir
    dump_dir: Path | None = (run_dir / DEFAULT_DUMP_SUBDIR_NAME) if effective_dump_pipelines else None
    if resolved_boot_options is not None and not args.smoke:
        validate_boot_dir_safety(boot_dir, repo)
    stale_dump_warning: str | None = None
    if not args.smoke and not effective_dump_pipelines and resolved_boot_options is None:
        stale_dump_dir = detect_stale_dump_pipelines_boot_options(boot_dir)
        if stale_dump_dir is not None:
            stale_dump_warning = format_stale_dump_pipelines_warning(
                boot_dir,
                stale_dump_dir,
                repo_root=repo,
            )
            if args.dry_run or args.build_only or session_runner is not run_browser_session:
                print(f"[warn] {stale_dump_warning}", file=sys.stderr, flush=True)

    if args.dry_run:
        preview_port = args.port if args.port > 0 else 0
        server_preview = build_server_cmd(
            repo=repo,
            host="127.0.0.1",
            port=preview_port,
            web_dir=web_dir,
            data_dir=repo / "local-data",
            boot_dir=None if args.smoke else boot_dir,
            game_dir=game_dir,
            shaders_dir=effective_shaders_dir,
            allow_dump_dir=dump_dir,
            quiet=quiet_server,
            allow_stale=bool(args.trust_build or args.allow_stale),
        )
        boot_options_staging_preview: dict[str, Any] | None = None
        if resolved_boot_options is not None:
            if args.smoke:
                payload = serialize_boot_options(resolved_boot_options)
                boot_options_staging_preview = sanitize_value(
                    {
                        "filename": BOOT_OPTIONS_NAME,
                        "staged": False,
                        "action": "plan_ephemeral",
                        "size_bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                        "options": resolved_boot_options,
                    }
                )
            else:
                boot_options_staging_preview = stage_boot_options_file(
                    resolved_boot_options,
                    boot_dir,
                    repo_root=repo,
                    dry_run=True,
                    check_safety=True,
                )
        preview_url = build_target_url(
            "127.0.0.1",
            preview_port or "<ephemeral>",
            smoke=args.smoke,
            input_script=input_script,
            stream_threshold_mb=stream_threshold_mb,
            hide_hud=hide_hud,
            hold_until_visible=hold_until_visible,
            dump_pipelines=effective_dump_pipelines,
            low_ram=low_ram_enabled,
            safe_skips=safe_skips,
            skip_shaders=skip_shaders,
            console_wasm_log=console_wasm_log,
            visual_probe=bool(args.visual_probe),
            compute_no_skip=bool(args.compute_no_skip),
            pipeline_warm_query=pipeline_warm_query,
        )
        dry_payload = sanitize_value(
            {
                "mode": "smoke" if args.smoke else "real-game",
                "preset": args.preset,
                "run_name": name,
                "run_dir": repo_relative_label(run_dir, repo),
                "duration_s": duration_s,
                "headless": args.headless,
                "hide_hud": hide_hud,
                "hold_until_visible": hold_until_visible,
                "send_input": effective_send_input,
                "cdp_send_input": cdp_send_input,
                "input_mode": input_mode,
                "input_script": input_script,
                "inputScript": input_script,
                "stream_threshold_mb": stream_threshold_mb,
                "safe_skips": safe_skips,
                "skip_shaders": list(skip_shaders),
                "console_wasm_log": console_wasm_log,
                "screenshot_at": list(screenshot_at_tags),
                "persist_profile": persistent_profile_dir is not None,
                "user_data_dir": (
                    repo_relative_label(persistent_profile_dir, repo)
                    if persistent_profile_dir is not None
                    else None
                ),
                "low_ram": low_ram_enabled,
                "low_ram_reason": low_ram_reason,
                "host_ram_gb": host_ram_gb,
                "jobs": effective_jobs,
                "link_jobs": effective_link_jobs,
                "pthread_pool_size": effective_pthread_pool_size,
                "wasm_memory_saver": wasm_memory_saver_enabled,
                "wasm_no_tier_up": wasm_no_tier_up_enabled,
                "wasm_max_committed_code_mb": wasm_max_committed_code_mb,
                "chrome_js_flags": list(effective_chrome_js_flags),
                "boot_options": resolved_boot_options,
                "boot_options_staging": boot_options_staging_preview,
                "dump_pipelines": effective_dump_pipelines,
                "dumpPipelines": effective_dump_pipelines,
                "dump_dir": repo_relative_label(dump_dir, repo) if dump_dir is not None else None,
                "capture_frames": bool(capture_frames_enabled or args.mp4),
                "capture_frames_dir": repo_relative_label(capture_frames_dir, repo) if capture_frames_dir is not None else None,
                "capture_interval_sec": capture_interval_sec,
                "mp4": bool(args.mp4),
                "mp4_fps": mp4_fps,
                "mp4_skip_black": mp4_skip_black,
                "quiet_server": quiet_server,
                "warm_boot_check": warm_boot_check,
                "warm_duration_s": warm_duration_s if warm_boot_check else warm_duration_override,
                "trust_build": bool(args.trust_build),
                "port": preview_port,
                "chrome_found": chrome_path is not None,
                "chrome_label": basename_label(chrome_path) if chrome_path else None,
                "plan": sanitized_plan,
                "shader_staging": [
                    {"kind": s["kind"], "name": s["name"], "method": s["method"]} for s in shader_plan
                ],
                "server_command": sanitize_cmd(server_preview, repo),
                "bcpack_tables": bcpack_cfg.to_sanitized_dict(),
                "url": preview_url,
            }
        )
        print(json.dumps(dry_payload, indent=2))
        return 0

    if plan.steps and args.no_build:
        raise RunnerError("stale stages with --no-build: " + ", ".join(s["stage"] for s in plan.steps))

    if chrome_path is None and not args.build_only:
        raise RunnerError("Chrome/Chromium/Edge executable not found (pass --chrome PATH or set CHROME_PATH)")

    for step in plan.steps:
        sanitized_step_cmd = " ".join(sanitize_cmd(step["cmd"], repo))
        print(f"[build] {step['stage']}: {sanitized_step_cmd}", file=sys.stderr, flush=True)
        hooks = plan.hooks.get(step["stage"], {})
        try:
            if "run" in hooks:
                hooks["run"]()
            else:
                if "before" in hooks:
                    hooks["before"]()
                if runner(step["cmd"], repo, None, None) != 0:
                    raise RunnerError(f"{step['stage']} failed")
                if "after" in hooks:
                    hooks["after"]()
        except OSError as exc:
            raise RunnerError(f"{step['stage']} failed: {exc}") from exc

    staged_shaders: list[dict[str, Any]] = []
    expected_pack: shader_pack_guard.PackIdentity | None = None
    if shader_pack is not None:
        try:
            expected_pack = shader_pack_guard.read_pack_identity(shader_pack, shader_pack_served_name(shader_pack))
        except shader_pack_guard.PackGuardError as exc:
            raise RunnerError(str(exc)) from exc
        effective_shaders_dir, staged_shaders = prepare_shader_serving_dir(
            shader_pack,
            shader_stage_dir,
            prefer_in_place=prefer_in_place_shaders,
        )

    if not args.smoke:
        resolved_boot_options = apply_split_guest_ic_default(resolved_boot_options, out_dir)
    staged_boot_options: dict[str, Any] | None = None
    boot_options_backup: BootOptionsBackup | None = None
    shared_profile_dir: Path | None = None
    warm_session: BrowserSessionResult | None = None
    warm_report: dict[str, Any] | None = None
    warm_boot_summary: dict[str, Any] | None = None

    try:
        if resolved_boot_options is not None and not args.smoke:
            if effective_dump_pipelines:
                boot_options_backup = snapshot_boot_options_file(boot_dir)
            staged_boot_options = stage_boot_options_file(
                resolved_boot_options,
                boot_dir,
                repo_root=repo,
                dry_run=False,
                check_safety=True,
            )

        if not args.smoke and not (out_dir / "runtime.wasm").is_file():
            raise RunnerError(
                f"runtime.wasm not found in {repo_relative_label(out_dir, repo)} after build "
                "(build Wasm64 runtime or pass --smoke)"
            )

        if (
            not args.smoke
            and not args.trust_build
            and plan.has("guest_wasm")
            and (out_dir / "runtime.wasm").is_file()
            and prebuilt_guard.containing_prebuilt(out_dir) is None
        ):
            artifact_stamps.write_wasm_stamp(out_dir, repo_root=repo)

        if args.build_only:
            if prebuilt_guard.containing_prebuilt(build_dir) is None:
                clean_build_dirs.write_marker(build_dir, "run_browser_boot.py", repo)
            print("[build-only] build stages and shader staging complete", file=sys.stderr, flush=True)
            return 0

        run_dir.mkdir(parents=True, exist_ok=True)
        if prebuilt_guard.containing_prebuilt(build_dir) is None:
            clean_build_dirs.write_marker(build_dir, "run_browser_boot.py", repo)
        print(f"[run] {repo_relative_label(run_dir, repo)}", file=sys.stderr, flush=True)

        session_port = args.port
        effective_profile_dir: Path | None = persistent_profile_dir
        if persistent_profile_dir is not None:
            if session_port == 0 and not warm_boot_check:
                print(
                    "[profile] persistent user-data-dir active (pass a fixed --port e.g. --port 8080 "
                    "so OPFS/IndexedDB origin matches across runs)",
                    file=sys.stderr,
                    flush=True,
                )
        elif warm_boot_check:
            shared_profile_dir = Path(tempfile.mkdtemp(prefix="playgta6-chrome-warm-profile-"))
            effective_profile_dir = shared_profile_dir
        if warm_boot_check and session_port == 0:
            # Pick one free localhost port upfront so cold and warm passes share the exact
            # same http://127.0.0.1:<port> origin (required for Chrome OPFS cache reuse).
            session_port = find_free_port("127.0.0.1")

        cold_kwargs: dict[str, Any] = {
            "repo": repo,
            "run_dir": run_dir,
            "chrome_path": chrome_path,
            "port": session_port,
            "boot_dir": None if args.smoke else boot_dir,
            "game_dir": game_dir,
            "shaders_dir": effective_shaders_dir,
            "duration_s": duration_s,
            "headless": args.headless,
            "smoke": args.smoke,
            "send_input": cdp_send_input,
            "capture_frames": capture_frames_enabled,
            "capture_frames_dir": capture_frames_dir,
            "capture_interval_sec": capture_interval_sec,
            "frame_interval_s": float(args.frame_interval_s),
            "encode_mp4": bool(args.mp4),
            "mp4_fps": mp4_fps,
            "mp4_skip_black": mp4_skip_black,
            "hide_hud": hide_hud,
            "hold_until_visible": hold_until_visible,
            "input_script": input_script,
            "stream_threshold_mb": stream_threshold_mb,
            "low_ram": low_ram_enabled,
            "wasm_memory_saver": wasm_memory_saver_enabled,
            "wasm_no_tier_up": wasm_no_tier_up_enabled,
            "wasm_max_committed_code_mb": wasm_max_committed_code_mb,
            "safe_skips": safe_skips,
            "skip_shaders": list(skip_shaders),
            "console_wasm_log": console_wasm_log,
            "screenshot_at": list(screenshot_at_specs),
            "boot_options": resolved_boot_options,
            "dump_pipelines": effective_dump_pipelines,
            "allow_dump_dir": dump_dir,
            "quiet_server": quiet_server,
            "runner": runner,
        }
        if effective_profile_dir is not None:
            cold_kwargs["user_data_dir"] = effective_profile_dir
            cold_kwargs["cleanup_user_data_dir"] = False

        if args.web_dir:
            cold_kwargs["web_dir"] = web_dir
        if args.trust_build or args.allow_stale:
            cold_kwargs["allow_stale"] = True
        if args.cpu_profile:
            cold_kwargs["cpu_profile"] = args.cpu_profile
        if args.chrome_trace:
            cold_kwargs["chrome_trace"] = args.chrome_trace
        if pipeline_warm_query:
            cold_kwargs["pipeline_warm_query"] = pipeline_warm_query
        if args.save_warm_list:
            cold_kwargs["save_warm_list"] = args.save_warm_list
        if args.visual_probe:
            cold_kwargs["visual_probe"] = True
        if args.compute_no_skip:
            cold_kwargs["compute_no_skip"] = True
        if luma is not None:
            cold_kwargs["luma"] = luma
        if bcpack_cfg.active_path is not None:
            cold_kwargs["bcpack_tables_path"] = bcpack_cfg.active_path
        if expected_pack is not None:
            cold_kwargs["wait_server_fn"] = shader_pack_guard.checked_server_wait(
                wait_for_server_ready, expected_pack, RunnerError
            )
        session = session_runner(**cold_kwargs)
        if args.smoke:
            _classify_smoke_session(session)
        else:
            _classify_session_fault(session)
        pack_guard = shader_pack_guard.guard_session(session, expected_pack, args.smoke)
        if stale_dump_warning is not None and stale_dump_warning not in session.warnings:
            session.warnings.append(stale_dump_warning)

        cold_has_report = bool(
            session.ok
            or session.final_probe
            or session.presents
            or session.status in ("ok", "fault")
            or pack_guard.status is not None
        )
        cold_report: dict[str, Any] | None = None
        if cold_has_report:
            cold_report = build_boot_report(
                session,
                smoke=args.smoke,
                preset=args.preset,
                input_script=input_script,
                stream_threshold_mb=stream_threshold_mb,
                wasm_memory_saver=wasm_memory_saver_enabled,
                wasm_no_tier_up=wasm_no_tier_up_enabled,
                wasm_max_committed_code_mb=wasm_max_committed_code_mb,
                safe_skips=safe_skips,
                skip_shaders=skip_shaders,
                boot_options=resolved_boot_options,
            )

        if warm_boot_check and pack_guard.status is None and cold_report is not None and effective_profile_dir is not None:
            # Flush cold-pass logs and report BEFORE launching the warm pass so a warm-pass failure
            # never loses the cold pass's artifacts.
            cold_boot_log_path = run_dir / "boot.log"
            cold_boot_log_lines = build_boot_log_lines(session)
            if not cold_boot_log_path.is_file() or (
                cold_boot_log_path.stat().st_size == 0 and cold_boot_log_lines
            ):
                cold_boot_log_path.write_text(
                    ("\n".join(cold_boot_log_lines) + "\n") if cold_boot_log_lines else "",
                    encoding="utf-8",
                )
            cold_console_lines = list(session.console_lines)
            cold_hud_lines = ((session.final_probe or {}).get("hud") or {}).get("logLines")
            if isinstance(cold_hud_lines, list) and cold_hud_lines:
                cold_console_lines.append("--- HUD LOG ---")
                cold_console_lines.extend(sanitize_text(str(line)) for line in cold_hud_lines)
            (run_dir / "console.log").write_text(
                ("\n".join(sanitize_text(line) for line in cold_console_lines) + "\n")
                if cold_console_lines
                else "",
                encoding="utf-8",
            )
            cold_snapshot = dict(cold_report)
            if isinstance(cold_snapshot.get("render_state"), dict):
                cold_snapshot["render_state"] = dict(cold_snapshot["render_state"])
            if shader_pack_info is not None:
                cold_snapshot["shader_pack"] = dict(shader_pack_info)
            write_sample_type_hints_from_report(run_dir, cold_snapshot)
            cold_report_json = json.dumps(cold_snapshot, indent=2) + "\n"
            (run_dir / "cold-boot-report.json").write_text(cold_report_json, encoding="utf-8")
            (run_dir / "boot-report.json").write_text(cold_report_json, encoding="utf-8")
            wait_for_chrome_profile_unlocked(effective_profile_dir, timeout_s=10.0)
            print(
                f"[warm] running warm reload pass ({warm_duration_s:g}s) in shared Chrome profile "
                f"on 127.0.0.1:{session_port}",
                file=sys.stderr,
                flush=True,
            )
            warm_kwargs: dict[str, Any] = {
                "repo": repo,
                "run_dir": run_dir,
                "chrome_path": chrome_path,
                "port": session_port,
                "boot_dir": None if args.smoke else boot_dir,
                "game_dir": game_dir,
                "shaders_dir": effective_shaders_dir,
                "duration_s": warm_duration_s,
                "headless": args.headless,
                "smoke": args.smoke,
                "send_input": cdp_send_input,
                "capture_frames": False,
                "capture_frames_dir": None,
                "capture_interval_sec": capture_interval_sec,
                "frame_interval_s": float(args.frame_interval_s),
                "encode_mp4": False,
                "mp4_fps": mp4_fps,
                "mp4_skip_black": mp4_skip_black,
                "hide_hud": hide_hud,
                "hold_until_visible": hold_until_visible,
                "input_script": input_script,
                "stream_threshold_mb": stream_threshold_mb,
                "low_ram": low_ram_enabled,
                "wasm_memory_saver": wasm_memory_saver_enabled,
                "wasm_no_tier_up": wasm_no_tier_up_enabled,
                "wasm_max_committed_code_mb": wasm_max_committed_code_mb,
                "safe_skips": safe_skips,
                "skip_shaders": list(skip_shaders),
                "console_wasm_log": console_wasm_log,
                "screenshot_at": [],
                "boot_options": resolved_boot_options,
                "dump_pipelines": effective_dump_pipelines,
                "allow_dump_dir": (run_dir / f"warm-{DEFAULT_DUMP_SUBDIR_NAME}") if effective_dump_pipelines else None,
                "quiet_server": quiet_server,
                "user_data_dir": effective_profile_dir,
                "cleanup_user_data_dir": False,
                "log_prefix": "warm-",
                "runner": runner,
            }
            if args.web_dir:
                warm_kwargs["web_dir"] = web_dir
            if args.trust_build or args.allow_stale:
                warm_kwargs["allow_stale"] = True
            if pipeline_warm_query:
                warm_kwargs["pipeline_warm_query"] = pipeline_warm_query
            if args.visual_probe:
                warm_kwargs["visual_probe"] = True
            if args.compute_no_skip:
                warm_kwargs["compute_no_skip"] = True
            if bcpack_cfg.active_path is not None:
                warm_kwargs["bcpack_tables_path"] = bcpack_cfg.active_path
            warm_session = session_runner(**warm_kwargs)
            if args.smoke:
                _classify_smoke_session(warm_session)
            else:
                _classify_session_fault(warm_session)
            warm_console_lines = list(warm_session.console_lines)
            warm_hud_lines = ((warm_session.final_probe or {}).get("hud") or {}).get("logLines")
            if isinstance(warm_hud_lines, list) and warm_hud_lines:
                warm_console_lines.append("--- HUD LOG ---")
                warm_console_lines.extend(sanitize_text(str(line)) for line in warm_hud_lines)
            (run_dir / "warm-console.log").write_text(
                ("\n".join(sanitize_text(line) for line in warm_console_lines) + "\n")
                if warm_console_lines
                else "",
                encoding="utf-8",
            )
            warm_boot_log_path = run_dir / "warm-boot.log"
            warm_boot_lines = build_boot_log_lines(warm_session)
            if not warm_boot_log_path.is_file() or (
                warm_boot_log_path.stat().st_size == 0 and warm_boot_lines
            ):
                warm_boot_log_path.write_text(
                    ("\n".join(warm_boot_lines) + "\n") if warm_boot_lines else "",
                    encoding="utf-8",
                )
            warm_report = build_boot_report(
                warm_session,
                smoke=args.smoke,
                preset=args.preset,
                input_script=input_script,
                stream_threshold_mb=stream_threshold_mb,
                wasm_memory_saver=wasm_memory_saver_enabled,
                wasm_no_tier_up=wasm_no_tier_up_enabled,
                wasm_max_committed_code_mb=wasm_max_committed_code_mb,
                safe_skips=safe_skips,
                skip_shaders=skip_shaders,
                boot_options=resolved_boot_options,
            )
            write_sample_type_hints_from_report(
                run_dir,
                warm_report,
                write_file=not (run_dir / SAMPLE_TYPE_HINTS_FILENAME).is_file(),
            )
            (run_dir / "warm-boot-report.json").write_text(
                json.dumps(warm_report, indent=2) + "\n",
                encoding="utf-8",
            )
            warm_boot_summary = build_warm_boot_summary(cold_report, warm_report)
    finally:
        if shared_profile_dir is not None:
            shutil.rmtree(shared_profile_dir, ignore_errors=True)
        if boot_options_backup is not None:
            restore_boot_options_file(boot_options_backup, repo_root=repo)

    # Always write boot.log, console.log, telemetry.json, and command.json
    boot_log_path = run_dir / "boot.log"
    boot_log_lines = build_boot_log_lines(session)
    if not boot_log_path.is_file() or (boot_log_path.stat().st_size == 0 and boot_log_lines):
        boot_log_path.write_text(
            ("\n".join(boot_log_lines) + "\n") if boot_log_lines else "",
            encoding="utf-8",
        )

    console_lines = list(session.console_lines)
    hud_lines = ((session.final_probe or {}).get("hud") or {}).get("logLines")
    if isinstance(hud_lines, list) and hud_lines:
        console_lines.append("--- HUD LOG ---")
        console_lines.extend(sanitize_text(str(line)) for line in hud_lines)
    (run_dir / "console.log").write_text(
        ("\n".join(sanitize_text(line) for line in console_lines) + "\n") if console_lines else "",
        encoding="utf-8",
    )

    telemetry_payload = build_telemetry_payload(
        session,
        smoke=args.smoke,
        preset=args.preset,
        headless=args.headless,
        input_script=input_script,
        stream_threshold_mb=stream_threshold_mb,
        safe_skips=safe_skips,
        skip_shaders=skip_shaders,
        boot_options=resolved_boot_options,
        hide_hud=hide_hud,
        hold_until_visible=hold_until_visible,
        mp4_fps=mp4_fps,
        mp4_skip_black=mp4_skip_black,
        warm_boot=warm_boot_summary,
    )
    (run_dir / "telemetry.json").write_text(json.dumps(telemetry_payload, indent=2) + "\n", encoding="utf-8")

    command_meta = sanitize_value(
        {
            "preset": args.preset,
            "smoke": bool(args.smoke),
            "name": name,
            "duration_s": duration_s,
            "headless": bool(args.headless),
            "hide_hud": hide_hud,
            "hold_until_visible": hold_until_visible,
            "send_input": effective_send_input,
            "cdp_send_input": cdp_send_input,
            "input_mode": input_mode,
            "scripted_inputs_sent": telemetry_payload.get("scripted_inputs_sent", session.scripted_inputs_sent),
            "input_script": input_script,
            "inputScript": input_script,
            "stream_threshold_mb": stream_threshold_mb,
            "safe_skips": safe_skips,
            "skip_shaders": list(skip_shaders),
            "console_wasm_log": console_wasm_log,
            "screenshot_at": list(screenshot_at_tags),
            "persist_profile": persistent_profile_dir is not None,
            "user_data_dir": (
                repo_relative_label(persistent_profile_dir, repo)
                if persistent_profile_dir is not None
                else None
            ),
            "low_ram": low_ram_enabled,
            "low_ram_reason": low_ram_reason,
            "host_ram_gb": host_ram_gb,
            "host_commit_free_limit_gb": [round(v / 1024 ** 3, 1) for v in host_commit] if host_commit else None,
            "jobs": effective_jobs,
            "link_jobs": effective_link_jobs,
            "pthread_pool_size": effective_pthread_pool_size,
            "wasm_memory_saver": wasm_memory_saver_enabled,
            "wasm_no_tier_up": wasm_no_tier_up_enabled,
            "wasm_max_committed_code_mb": wasm_max_committed_code_mb,
            "chrome_js_flags": (
                list(session.chrome_js_flags)
                if session.chrome_js_flags
                or (
                    not wasm_memory_saver_enabled
                    and not wasm_no_tier_up_enabled
                    and wasm_max_committed_code_mb is None
                )
                else list(effective_chrome_js_flags)
            ),
            "boot_options": resolved_boot_options,
            "staged_boot_options": staged_boot_options,
            "dump_pipelines": effective_dump_pipelines,
            "dumpPipelines": effective_dump_pipelines,
            "dump_dir": repo_relative_label(dump_dir, repo) if dump_dir is not None else None,
            "pipeline_dump": session.pipeline_dump,
            "capture_frames": bool(capture_frames_enabled or args.mp4),
            "capture_frames_dir": repo_relative_label(capture_frames_dir, repo) if capture_frames_dir is not None else None,
            "capture_interval_sec": capture_interval_sec,
            "capturedFrames": len(session.captured_frames),
            "nonBlackCanvasFrames": session.non_black_canvas_frames,
            "mp4": bool(args.mp4),
            "mp4_fps": mp4_fps,
            "mp4_skip_black": mp4_skip_black,
            "quiet_server": quiet_server,
            "warm_boot_check": warm_boot_check,
            "warm_duration_s": warm_duration_s if warm_boot_check else warm_duration_override,
            "trust_build": bool(args.trust_build),
            "chrome": basename_label(chrome_path),
            "plan": sanitized_plan,
            "staged_shaders": staged_shaders,
            "cpu_profile": getattr(session, "cpu_profile", None),
            "chrome_trace": getattr(session, "chrome_trace", None),
            "exit_code": session.exit_code,
        }
    )
    (run_dir / "command.json").write_text(json.dumps(command_meta, indent=2) + "\n", encoding="utf-8")

    report_path = run_dir / "boot-report.json"
    if cold_report is not None:
        if shader_pack_info is not None:
            cold_report["shader_pack"] = dict(shader_pack_info)
        if warm_boot_summary is not None:
            cold_report["warm_boot"] = sanitize_value(dict(warm_boot_summary))
            if isinstance(cold_report.get("summary"), dict):
                cold_report["summary"]["warm_boot"] = sanitize_value(dict(warm_boot_summary))
        if luma is not None:
            cold_report["luma"] = luma.finalize(run_dir)
        write_sample_type_hints_from_report(run_dir, cold_report)
        report_path.write_text(json.dumps(cold_report, indent=2) + "\n", encoding="utf-8")

    loaded_report = load_report(report_path)
    if loaded_report is None:
        print(
            f"error: browser session (exit {session.exit_code}) wrote no report; "
            f"see {repo_relative_label(run_dir / 'console.log', repo)}",
            file=sys.stderr,
        )
        return 3

    stopped_on_fault = apply_stop_fault_status(loaded_report, boot_log_lines=boot_log_lines)
    if stopped_on_fault:
        report_path.write_text(json.dumps(loaded_report, indent=2) + "\n", encoding="utf-8")
    digest_text = digest(loaded_report, session.exit_code, boot_log_lines=boot_log_lines)
    if pack_guard.status is not None:
        digest_text = f"{pack_guard.banner()}\n{digest_text}"
    (run_dir / "digest.txt").write_text(digest_text + "\n", encoding="utf-8")
    print(digest_text)
    if pack_guard.status is not None:
        print(pack_guard.banner(), file=sys.stderr)
        return 4
    stop_line = stop_message.select(loaded_report, HARD_STOPS_TEXT(), run_dir)
    if stop_line:
        stop_message.emit(stop_line)

    if args.baseline:
        comparison = compare_with_baseline(args, run_dir, runs_dir)
        if comparison != 0:
            return comparison
    # The report incorporates traps first seen in the final probe, after the
    # polling loop's last chance to set session.status. Preserve that fault
    # classification even if the raw session still says "ok".
    if args.smoke and (not session.ok or loaded_report.get("status") != "ok" or
                       (warm_session and (not warm_session.ok or not warm_report or
                                          warm_report.get("status") != "ok"))):
        return 1
    if stopped_on_fault:
        return 1
    if not args.smoke and (session.status == "fault" or loaded_report.get("status") == "fault" or
                           (warm_session and (warm_session.status == "fault" or
                                              (warm_report and warm_report.get("status") == "fault")))):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
