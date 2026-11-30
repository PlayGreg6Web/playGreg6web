#!/usr/bin/env python3
"""Unit tests for tools/browser_boot_diff.py."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import browser_boot_diff as bbd  # noqa: E402


def _make_report(
    *,
    status: str = "timeout",
    phase: str = "RUNNING",
    mode: str = "real-wasm",
    gpu_adapter: str = "NVIDIA GeForce RTX 4090 (D3D12)",
    milestones: list[dict[str, Any]] | None = None,
    first_visible_frame_s: float | None = 195.0,
    black_loading_s: float | None = 42.5,
    present_fps_avg: float | None = 54.0,
    fps_p50_window: float | None = 56.0,
    fps_steady_avg: float | None = 55.2,
    windows_ge_30fps_pct: float | None = 96.5,
    real_pack_draws: int = 12000,
    fallback_draws: int = 10,
    gpu_validation_errors: int = 0,
    page_errors: int = 0,
    device_lost: int = 0,
    coalesced_presents: int = 12,
    oversized_wgsl_fallbacks: int = 0,
    gpu_live_bytes: int | None = 512 * 1024 * 1024,
    js_heap_used_mb: float | None = 210.5,
    opfs: dict[str, Any] | None = None,
    render_state: dict[str, Any] | None = None,
    pipeline_diagnostics: dict[str, Any] | None = None,
    fault: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if milestones is None:
        milestones = [
            {"milestone": "PGIM_LOAD", "elapsed_ms": 4200.0},
            {"milestone": "D3D12_CREATE_DEVICE", "elapsed_ms": 11500.0},
            {"milestone": "FIRST_PRESENT", "elapsed_ms": 36300.0},
            {"milestone": "BINK_OPEN", "elapsed_ms": 175400.0},
        ]
    report: dict[str, Any] = {
        "schema": "playgta6-boot-report",
        "schema_version": 2,
        "runner": "browser",
        "preset": "full",
        "mode": mode,
        "status": status,
        "phase": phase,
        "exit_code": 0,
        "elapsed_ms": 240000.0,
        "gpu_adapter": gpu_adapter,
        "first_visible_frame_s": first_visible_frame_s,
        "black_loading_s": black_loading_s,
        "present_fps_avg": present_fps_avg,
        "fps_p50_window": fps_p50_window,
        "fps_steady_avg": fps_steady_avg,
        "windows_ge_30fps_pct": windows_ge_30fps_pct,
        "js_heap_used_mb": js_heap_used_mb,
        "deviceLostCount": device_lost,
        "coalescedPresents": coalesced_presents,
        "oversizedWgslFallbacks": oversized_wgsl_fallbacks,
        "milestones": milestones,
        "fault": fault,
        "counters": {
            "presents": 1500,
            "real_pack_draws": real_pack_draws,
            "fallback_draws": fallback_draws,
            "gpu_validation_errors": gpu_validation_errors,
            "page_errors": page_errors,
        },
        "summary": {
            "realPackDrawCount": real_pack_draws,
            "fallbackDrawCount": fallback_draws,
            "validationErrorCount": gpu_validation_errors,
            "deviceLostCount": device_lost,
            "coalescedPresents": coalesced_presents,
            "oversizedWgslFallbacks": oversized_wgsl_fallbacks,
        },
    }
    if gpu_live_bytes is not None:
        report["gpu_memory"] = {"totalLiveGpuBytes": gpu_live_bytes}
    if opfs is not None:
        report["opfs"] = opfs
    if render_state is not None:
        report["render_state"] = render_state
    if pipeline_diagnostics is not None:
        report["pipeline_diagnostics"] = pipeline_diagnostics
    return report


def _make_telemetry(
    *,
    bytes_fetched: int = 16_500_000_000,
    bytes_transferred: int = 1_960_000_000,
    opfs_hits: int = 138,
    opfs_misses: int = 862,
    slab_hits: int = 4200,
    slab_misses: int = 900,
    sync_fast: int = 3100,
    avg_read_ms: float = 14.25,
) -> dict[str, Any]:
    return {
        "schema": "playgta6-browser-telemetry",
        "schema_version": 1,
        "boot_state": {
            "ioWorkerStats": {
                "bytesFetched": bytes_fetched,
                "bytesTransferred": bytes_transferred,
                "opfsHits": opfs_hits,
                "opfsMisses": opfs_misses,
                "slabCacheHits": slab_hits,
                "slabCacheMisses": slab_misses,
                "syncFastPathHits": sync_fast,
                "avgReadMs": avg_read_ms,
            }
        },
    }


def _full_render_state(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    base: dict[str, Any] = {
        "autoLayoutFallbacks": 4,
        "bindGroupValidationFallbacks": 7,
        "bindGroupKindMismatches": 2,
        "missingResourceFallbacks": 3,
        "undersizedBufferZeroPads": 5,
        "paddedBufferWriteSyncs": 19,
        "interstagePatchedPipelines": 4,
        "interstageLocationRemapFixes": 9,
        "asyncPipelineFailures": 1,
        "pendingAsyncPipelineSkips": 6,
        "attachmentProxiesUsed": 2,
        "viewDimDummySubstitutions": 8,
        "remapLayoutsOverLimits": 1,
        "warnings": [
            "bind group 12: binding 0 copied 64B into zero-padded 256B buffer",
            "failed loading C:\\Users\\secretuser\\game\\foo.rpf",
        ],
    }
    if overrides:
        base.update(overrides)
    return base


def _write_run(
    root: Path,
    name: str,
    report: dict[str, Any],
    telemetry: dict[str, Any] | None = None,
) -> Path:
    run_dir = root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "boot-report.json").write_text(json.dumps(report), encoding="utf-8")
    if telemetry is not None:
        (run_dir / "telemetry.json").write_text(json.dumps(telemetry), encoding="utf-8")
    return run_dir


class BrowserBootDiffTests(unittest.TestCase):
    def test_load_from_directories_and_files_and_mixed_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dir_a = _write_run(root, "run_baseline", _make_report(), _make_telemetry())
            dir_b = _write_run(
                root,
                "run_candidate",
                _make_report(first_visible_frame_s=95.5, black_loading_s=18.2),
                None,
            )

            run_a = bbd.load_browser_run(dir_a)
            self.assertEqual(run_a.label, "run_baseline")
            self.assertTrue(run_a.has_telemetry)

            # Direct boot-report.json path picks up sibling telemetry.json automatically.
            run_a_file = bbd.load_browser_run(dir_a / "boot-report.json")
            self.assertEqual(run_a_file.label, "run_baseline")
            self.assertTrue(run_a_file.has_telemetry)

            # Missing sibling telemetry.json is handled cleanly.
            run_b = bbd.load_browser_run(dir_b / "boot-report.json")
            self.assertEqual(run_b.label, "run_candidate")
            self.assertFalse(run_b.has_telemetry)

            # Mixed directory + file works directly in diff_browser_runs.
            diff = bbd.diff_browser_runs(dir_a, dir_b / "boot-report.json")
            self.assertEqual(diff["schema"], bbd.DIFF_SCHEMA)
            self.assertEqual(diff["baseline"]["label"], "run_baseline")
            self.assertEqual(diff["candidate"]["label"], "run_candidate")
            self.assertTrue(diff["baseline"]["has_telemetry"])
            self.assertFalse(diff["candidate"]["has_telemetry"])

    def test_milestones_speedup_and_io_opfs_diffs(self) -> None:
        base_rep = _make_report(
            milestones=[
                {"milestone": "PGIM_LOAD", "elapsed_ms": 5000.0},
                {"milestone": "D3D12_CREATE_DEVICE", "elapsed_ms": 12000.0},
                {"milestone": "FIRST_PRESENT", "elapsed_ms": 36300.0},
                {"milestone": "BINK_OPEN", "elapsed_ms": 175400.0},
            ],
            first_visible_frame_s=195.0,
            black_loading_s=40.0,
        )
        cand_rep = _make_report(
            milestones=[
                {"milestone": "PGIM_LOAD", "elapsed_ms": 4000.0},
                {"milestone": "D3D12_CREATE_DEVICE", "elapsed_ms": 14400.0},
                {"milestone": "FIRST_PRESENT", "elapsed_ms": 25100.0},
                {"milestone": "BINK_OPEN", "elapsed_ms": 80900.0},
            ],
            first_visible_frame_s=95.5,
            black_loading_s=20.0,
        )
        base_tel = _make_telemetry(
            bytes_fetched=16 * (1024**3),
            bytes_transferred=2 * (1024**3),
            opfs_hits=138,
            opfs_misses=862,
            slab_hits=4000,
            slab_misses=1000,
            sync_fast=2000,
            avg_read_ms=16.0,
        )
        cand_tel = _make_telemetry(
            bytes_fetched=4 * (1024**3),
            bytes_transferred=2 * (1024**3),
            opfs_hits=432,
            opfs_misses=568,
            slab_hits=4700,
            slab_misses=300,
            sync_fast=5500,
            avg_read_ms=6.5,
        )

        diff = bbd.diff_browser_runs(
            bbd.BrowserRunData("old", base_rep, base_tel),
            bbd.BrowserRunData("new", cand_rep, cand_tel),
        )

        ms = diff["milestones"]
        self.assertEqual(ms["BINK_OPEN"]["speedup_label"], "2.17x faster")
        self.assertEqual(ms["FIRST_VISIBLE_FRAME"]["speedup_label"], "2.04x faster")
        self.assertEqual(ms["D3D12_CREATE_DEVICE"]["speedup_label"], "1.20x slower")
        self.assertEqual(ms["black_loading_s"]["baseline_s"], 40.0)
        self.assertEqual(ms["black_loading_s"]["candidate_s"], 20.0)
        self.assertEqual(ms["black_loading_s"]["delta_s"], -20.0)
        self.assertEqual(ms["black_loading_s"]["speedup_label"], "2.00x faster")

        io_m = diff["io"]["metrics"]
        self.assertAlmostEqual(io_m["read_amplification"]["baseline"], 8.0)
        self.assertAlmostEqual(io_m["read_amplification"]["candidate"], 2.0)
        self.assertAlmostEqual(io_m["read_amplification"]["delta"], -6.0)
        self.assertAlmostEqual(io_m["bytes_fetched_gb"]["delta"], -12.0)
        self.assertAlmostEqual(io_m["opfs_hit_rate_pct"]["baseline"], 13.8)
        self.assertAlmostEqual(io_m["opfs_hit_rate_pct"]["candidate"], 43.2)
        self.assertAlmostEqual(io_m["opfs_hit_rate_pct"]["delta"], 29.4)
        self.assertEqual(io_m["slabCacheMisses"]["delta"], -700)
        self.assertEqual(io_m["syncFastPathHits"]["delta"], 3500)
        self.assertAlmostEqual(io_m["avgReadMs"]["delta"], -9.5)
        self.assertFalse(diff["regression"]["failed"])

    def test_health_metrics_and_memory_extraction(self) -> None:
        base_rep = _make_report(
            present_fps_avg=48.0,
            fps_p50_window=50.0,
            fps_steady_avg=49.5,
            windows_ge_30fps_pct=88.0,
            real_pack_draws=10000,
            fallback_draws=25,
            gpu_validation_errors=3,
            page_errors=1,
            device_lost=1,
            coalesced_presents=50,
            oversized_wgsl_fallbacks=4,
            gpu_live_bytes=600 * 1024 * 1024,
            js_heap_used_mb=320.0,
        )
        cand_rep = _make_report(
            present_fps_avg=58.5,
            fps_p50_window=60.0,
            fps_steady_avg=59.2,
            windows_ge_30fps_pct=99.0,
            real_pack_draws=15000,
            fallback_draws=0,
            gpu_validation_errors=0,
            page_errors=0,
            device_lost=0,
            coalesced_presents=15,
            oversized_wgsl_fallbacks=0,
            gpu_live_bytes=None,
            js_heap_used_mb=None,
        )
        # Test fallback paths for gpu_memory sum & nested js_heap_mb.used
        cand_rep["gpu_memory"] = {
            "liveBufferBytes": 100 * 1024 * 1024,
            "liveTextureBytes": 250 * 1024 * 1024,
            "stagingPoolBytes": 50 * 1024 * 1024,
        }
        cand_rep["js_heap_mb"] = {"used": 180.5}

        diff = bbd.diff_browser_runs(base_rep, cand_rep)
        h = diff["health"]
        self.assertAlmostEqual(h["present_fps_avg"]["delta"], 10.5)
        self.assertEqual(h["present_fps_avg"]["status"], "improved")
        self.assertAlmostEqual(h["fps_p50_window"]["delta"], 10.0)
        self.assertAlmostEqual(h["fps_steady_avg"]["delta"], 9.7)
        self.assertAlmostEqual(h["windows_ge_30fps_pct"]["delta"], 11.0)
        self.assertEqual(h["draws_real_pack"]["delta"], 5000)
        self.assertEqual(h["fallback_draws"]["delta"], -25)
        self.assertEqual(h["gpu_validation_errors"]["delta"], -3)
        self.assertEqual(h["page_errors"]["delta"], -1)
        self.assertEqual(h["deviceLostCount"]["delta"], -1)
        self.assertEqual(h["coalescedPresents"]["delta"], -35)
        self.assertEqual(h["oversizedWgslFallbacks"]["delta"], -4)
        self.assertAlmostEqual(h["gpu_memory.total_live"]["baseline"], 600.0)
        self.assertAlmostEqual(h["gpu_memory.total_live"]["candidate"], 400.0)
        self.assertAlmostEqual(h["gpu_memory.total_live"]["delta"], -200.0)
        self.assertAlmostEqual(h["js_heap_mb.used"]["baseline"], 320.0)
        self.assertAlmostEqual(h["js_heap_mb.used"]["candidate"], 180.5)
        self.assertAlmostEqual(h["js_heap_mb.used"]["delta"], -139.5)

    def test_legacy_pre_2415_baseline_vs_full_2415_candidate_no_false_regression(self) -> None:
        legacy_base = _make_report(render_state=None, pipeline_diagnostics=None)
        modern_cand = _make_report(
            first_visible_frame_s=180.0,
            render_state=_full_render_state(),
            pipeline_diagnostics={
                "drawnRenderPipelines": 2,
                "pipelinesWithDummyDraws": 1,
                "topRenderPipelines": [
                    {
                        "id": 10,
                        "vsHash": "0x1111111111111111",
                        "fsHash": "0x2222222222222222",
                        "format": "bgra8unorm",
                        "hasDepth": False,
                        "topology": "triangle-list",
                        "draws": 400,
                        "drawsWithDummyBindings": 12,
                    }
                ],
                "topIssuePipelines": [
                    {
                        "id": 10,
                        "vsHash": "0x1111111111111111",
                        "fsHash": "0x2222222222222222",
                        "format": "bgra8unorm",
                        "hasDepth": False,
                        "topology": "triangle-list",
                        "draws": 400,
                        "drawsWithDummyBindings": 12,
                    }
                ],
            },
        )

        diff = bbd.diff_browser_runs(legacy_base, modern_cand)
        self.assertFalse(diff["render_state"]["baseline_available"])
        self.assertTrue(diff["render_state"]["candidate_available"])
        self.assertFalse(diff["pipeline_diagnostics"]["comparable"])
        self.assertEqual(diff["pipeline_diagnostics"]["render"]["candidate_count"], 1)
        # Same pipeline id in both topRenderPipelines & topIssuePipelines must not double-count draws!
        self.assertEqual(
            diff["pipeline_diagnostics"]["render"]["candidate_only_issues"][0]["draws"],
            400,
        )
        # Because baseline lacks pipeline_diagnostics, candidate issues must not falsely fail gate.
        self.assertFalse(diff["regression"]["failed"])
        self.assertTrue(any("legacy pre-#2415" in n for n in diff["notes"]))

    def test_render_state_and_per_pipeline_join_diff(self) -> None:
        base_rs = _full_render_state(
            {
                "bindGroupValidationFallbacks": 10,
                "undersizedBufferZeroPads": 6,
                "viewDimDummySubstitutions": 4,
                "warnings": [
                    "old resolved warning on /home/alice/game/a.bin",
                    "shared warning",
                ],
            }
        )
        cand_rs = _full_render_state(
            {
                "bindGroupValidationFallbacks": 2,
                "undersizedBufferZeroPads": 0,
                "viewDimDummySubstitutions": 1,
                "attachmentProxiesUsed": 5,
                "remapLayoutsOverLimits": 0,
                "warnings": [
                    "shared warning",
                    "new warning referencing C:\\Users\\bob\\secret\\dump.bin",
                ],
            }
        )

        pipe_improved_base = {
            "id": 1,
            "vsHash": "0xaaaa000000000001",
            "fsHash": "0xbbbb000000000001",
            "format": "bgra8unorm",
            "hasDepth": False,
            "topology": "triangle-list",
            "draws": 200,
            "drawsWithDummyBindings": 50,
            "drawsWithZeroPadCbv": 10,
            "isFallback": True,
            "autoLayoutRemap": True,
        }
        pipe_improved_cand = {
            "id": 91,  # Different runtime ID, same (vsHash, fsHash, format, hasDepth, topology) key!
            "vsHash": "0xAAAA000000000001",
            "fsHash": "0xBBBB000000000001",
            "format": "bgra8unorm",
            "hasDepth": False,
            "topology": "triangle-list",
            "draws": 250,
            "drawsWithDummyBindings": 0,
            "drawsWithZeroPadCbv": 0,
            "isFallback": False,
            "autoLayoutRemap": False,
        }
        pipe_regressed_base = {
            "id": 2,
            "vsHash": "0xaaaa000000000002",
            "fsHash": "0xbbbb000000000002",
            "format": "rgba8unorm",
            "hasDepth": True,
            "topology": "triangle-strip",
            "draws": 100,
            "skippedDraws": 0,
            "drawsWithDummyBindings": 0,
        }
        pipe_regressed_cand = {
            "id": 2,
            "vsHash": "0xaaaa000000000002",
            "fsHash": "0xbbbb000000000002",
            "format": "rgba8unorm",
            "hasDepth": True,
            "topology": "triangle-strip",
            "draws": 95,
            "drawsWithSkippedDraws": 5,
            "drawsWithDummyBindings": 15,
        }
        pipe_vanished = {
            "id": 3,
            "vsHash": "0xaaaa000000000003",
            "fsHash": "0xbbbb000000000003",
            "format": "bgra8unorm",
            "hasDepth": False,
            "topology": "triangle-list",
            "draws": 40,
        }
        pipe_new_clean = {
            "id": 4,
            "vsHash": "0xaaaa000000000004",
            "fsHash": "0xbbbb000000000004",
            "format": "bgra8unorm",
            "hasDepth": False,
            "topology": "triangle-list",
            "draws": 75,
        }

        base_pd = {
            "topRenderPipelines": [pipe_improved_base, pipe_regressed_base, pipe_vanished],
            "topIssuePipelines": [pipe_improved_base],  # Duplicate id=1 must not double-count
            "topComputePipelines": [
                {"id": 100, "csHash": "0xcccc000000000001", "dispatches": 50, "skippedDispatches": 4},
                {"id": 101, "csHash": "0xcccc000000000002", "dispatches": 10, "skippedDispatches": 0},
            ],
        }
        cand_pd = {
            "topRenderPipelines": [pipe_improved_cand, pipe_regressed_cand, pipe_new_clean],
            "topIssuePipelines": [pipe_regressed_cand],
            "topComputePipelines": [
                {"id": 200, "csHash": "0xcccc000000000001", "dispatches": 60, "skippedDispatches": 0},
                {"id": 202, "csHash": "0xcccc000000000003", "dispatches": 12, "skippedDispatches": 2},
            ],
        }

        diff = bbd.diff_browser_runs(
            _make_report(render_state=base_rs, pipeline_diagnostics=base_pd),
            _make_report(render_state=cand_rs, pipeline_diagnostics=cand_pd),
        )

        # All 13 core render_state counters present and diffed
        rs_counters = diff["render_state"]["counters"]
        for key in bbd.CORE_RENDER_STATE_COUNTERS:
            self.assertIn(key, rs_counters)
        self.assertEqual(rs_counters["bindGroupValidationFallbacks"]["delta"], -8)
        self.assertEqual(rs_counters["undersizedBufferZeroPads"]["delta"], -6)
        self.assertEqual(rs_counters["attachmentProxiesUsed"]["delta"], 3)
        self.assertEqual(rs_counters["viewDimDummySubstitutions"]["delta"], -3)
        self.assertEqual(rs_counters["remapLayoutsOverLimits"]["delta"], -1)

        # Warnings diffed & strictly sanitized
        warns = diff["render_state"]["warnings"]
        self.assertEqual(len(warns["new"]), 1)
        self.assertEqual(len(warns["resolved"]), 1)
        self.assertNotIn("bob", warns["new"][0])
        self.assertNotIn("C:", warns["new"][0])
        self.assertNotIn("alice", warns["resolved"][0])
        self.assertIn("<path>", warns["new"][0])

        # Render pipelines diff
        r_diff = diff["pipeline_diagnostics"]["render"]
        self.assertEqual(len(r_diff["new"]), 1)
        self.assertEqual(r_diff["new"][0]["key"]["vsHash"], "0xaaaa000000000004")
        self.assertEqual(len(r_diff["missing"]), 1)
        self.assertEqual(r_diff["missing"][0]["key"]["vsHash"], "0xaaaa000000000003")
        self.assertEqual(len(r_diff["improved"]), 1)
        self.assertEqual(r_diff["improved"][0]["baseline"]["draws"], 200)  # Not 400!
        self.assertEqual(len(r_diff["regressed"]), 1)
        self.assertEqual(r_diff["regressed"][0]["key"]["vsHash"], "0xaaaa000000000002")
        self.assertTrue(any("drawsWithDummyBindings" in r for r in r_diff["regressed"][0]["reasons"]))
        self.assertTrue(any("drawsWithSkippedDraws" in r for r in r_diff["regressed"][0]["reasons"]))

        # Compute pipelines diff
        c_diff = diff["pipeline_diagnostics"]["compute"]
        self.assertEqual(len(c_diff["improved"]), 1)
        self.assertEqual(c_diff["improved"][0]["csHash"], "0xcccc000000000001")
        self.assertEqual(len(c_diff["missing"]), 1)
        self.assertEqual(c_diff["missing"][0]["csHash"], "0xcccc000000000002")
        self.assertEqual(len(c_diff["new"]), 1)
        self.assertEqual(c_diff["new"][0]["csHash"], "0xcccc000000000003")
        self.assertEqual(len(c_diff["regressed"]), 1)
        self.assertEqual(c_diff["regressed"][0]["change"], "new_with_issues")

        # Regression gate flags both render and compute pipeline regressions
        self.assertTrue(diff["regression"]["failed"])
        codes = [f["code"] for f in diff["regression"]["failures"]]
        self.assertEqual(codes.count("pipeline_regression"), 2)

    def test_regression_gate_cli_exit_codes_and_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = _write_run(
                root,
                "base",
                _make_report(
                    first_visible_frame_s=100.0,
                    present_fps_avg=60.0,
                    fps_steady_avg=60.0,
                    fps_p50_window=60.0,
                    gpu_validation_errors=0,
                    page_errors=0,
                ),
            )
            good_dir = _write_run(
                root,
                "good",
                _make_report(
                    first_visible_frame_s=108.0,  # +8% <= 15% tolerance
                    present_fps_avg=56.0,  # -6.7% <= 10% tolerance
                    fps_steady_avg=57.0,
                    fps_p50_window=57.0,
                    gpu_validation_errors=0,
                    page_errors=0,
                ),
            )
            bad_dir = _write_run(
                root,
                "bad",
                _make_report(
                    first_visible_frame_s=130.0,  # +30% > 15%
                    present_fps_avg=45.0,  # -25% > 10%
                    fps_steady_avg=44.0,
                    fps_p50_window=46.0,
                    gpu_validation_errors=2,
                    page_errors=1,
                    device_lost=1,
                ),
            )

            # Good candidate passes with --fail-on-regression
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = bbd.main([str(base_dir), str(good_dir), "--fail-on-regression"])
            self.assertEqual(rc, 0)
            self.assertIn("[gate: PASS]", buf.getvalue())

            # Bad candidate fails with exit code 1 when --fail-on-regression is set
            out_json = root / "out" / "diff.json"
            rc_bad = bbd.main(
                [
                    str(base_dir),
                    str(bad_dir),
                    "--format",
                    "json",
                    "--out",
                    str(out_json),
                    "--fail-on-regression",
                    "--time-tolerance",
                    "0.15",
                    "--fps-tolerance",
                    "0.10",
                ]
            )
            self.assertEqual(rc_bad, 1)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(payload["regression"]["failed"])
            fail_codes = {f["code"] for f in payload["regression"]["failures"]}
            self.assertIn("gpu_validation_errors", fail_codes)
            self.assertIn("page_errors", fail_codes)
            self.assertIn("device_lost", fail_codes)
            self.assertIn("first_visible_frame", fail_codes)
            self.assertIn("fps_drop", fail_codes)

            # Without --fail-on-regression, exit code is 0 even when regressions exist
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc_no_gate = bbd.main([str(base_dir), str(bad_dir), "--format", "markdown"])
            self.assertEqual(rc_no_gate, 0)
            self.assertIn("Regression Gate Failures", buf2.getvalue())

    def test_strict_sanitization_across_text_markdown_json_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret_dir = root / "run_alpha"
            base_dir = _write_run(
                root,
                "run_alpha",
                _make_report(
                    gpu_adapter="RTX 4090 C:\\Users\\TestSecretUser\\drivers\\nv.dll",
                    render_state=_full_render_state(
                        {
                            "warnings": [
                                "path leak: C:\\Users\\TestSecretUser\\Documents\\game\\file.rpf",
                                "posix leak: /Users/TestSecretUser/work/dump.bin",
                                "unc leak: \\\\corpserver\\private\\secret.xvd",
                                "url leak: file:///home/TestSecretUser/test.json",
                            ]
                        }
                    ),
                ),
            )
            cand_dir = _write_run(
                root,
                "run_beta",
                _make_report(
                    render_state=_full_render_state(
                        {
                            "warnings": [
                                "new leak: /home/anotheruser/local-data/asset.awc",
                            ]
                        }
                    )
                ),
            )

            with mock.patch.dict(os.environ, {"USERNAME": "TestSecretUser", "USER": "TestSecretUser"}):
                diff = bbd.diff_browser_runs(
                    base_dir,
                    cand_dir,
                    baseline_label="C:\\Users\\TestSecretUser\\my_base",
                    candidate_label="run_beta_TestSecretUser",
                )
                text_out = bbd.format_text(diff)
                md_out = bbd.format_markdown(diff)
                json_out = bbd.format_json(diff)

                for rendered in (text_out, md_out, json_out):
                    self.assertNotIn("TestSecretUser", rendered)
                    self.assertNotIn("anotheruser", rendered)
                    self.assertNotIn("corpserver", rendered)
                    self.assertNotIn("C:\\", rendered)
                    self.assertNotIn("C:/", rendered)
                    self.assertNotIn("/Users/", rendered)
                    self.assertNotIn("/home/", rendered)
                    self.assertNotIn("file://", rendered)
                    self.assertNotIn(str(secret_dir), rendered)

                # Usage error must also never leak full host path
                err_buf = io.StringIO()
                with redirect_stderr(err_buf):
                    rc = bbd.main(["C:\\Users\\TestSecretUser\\missing_dir", str(cand_dir)])
                self.assertEqual(rc, 2)
                self.assertNotIn("TestSecretUser", err_buf.getvalue())
                self.assertNotIn("C:\\", err_buf.getvalue())

    def test_invalid_inputs_return_exit_code_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty_dir = root / "empty"
            empty_dir.mkdir()
            bad_json = root / "bad.json"
            bad_json.write_text("{not-json", encoding="utf-8")
            wrong_schema = root / "wrong.json"
            wrong_schema.write_text(json.dumps({"schema": "other-schema"}), encoding="utf-8")
            valid_dir = _write_run(root, "valid", _make_report())

            for bad_arg in (empty_dir, bad_json, wrong_schema):
                err = io.StringIO()
                with redirect_stderr(err):
                    rc = bbd.main([str(bad_arg), str(valid_dir)])
                self.assertEqual(rc, 2)
                self.assertIn("error:", err.getvalue())

            # Negative tolerance rejected cleanly
            err = io.StringIO()
            with redirect_stderr(err):
                rc = bbd.main([str(valid_dir), str(valid_dir), "--time-tolerance", "-0.1"])
            self.assertEqual(rc, 2)

    def test_markdown_and_text_format_contents(self) -> None:
        diff = bbd.diff_browser_runs(
            _make_report(
                render_state=_full_render_state(),
                pipeline_diagnostics={
                    "topRenderPipelines": [
                        {
                            "id": 1,
                            "vsHash": "0x1111222233334444",
                            "fsHash": "0x5555666677778888",
                            "format": "bgra8unorm",
                            "hasDepth": False,
                            "topology": "triangle-list",
                            "draws": 500,
                            "drawsWithDummyBindings": 10,
                        }
                    ]
                },
            ),
            _make_report(
                first_visible_frame_s=100.0,
                render_state=_full_render_state({"bindGroupValidationFallbacks": 0, "warnings": []}),
                pipeline_diagnostics={
                    "topRenderPipelines": [
                        {
                            "id": 1,
                            "vsHash": "0x1111222233334444",
                            "fsHash": "0x5555666677778888",
                            "format": "bgra8unorm",
                            "hasDepth": False,
                            "topology": "triangle-list",
                            "draws": 500,
                            "drawsWithDummyBindings": 0,
                        }
                    ]
                },
            ),
            baseline_label="main",
            candidate_label="pr-branch",
        )

        text = bbd.format_text(diff)
        self.assertIn("Browser Boot Diff: main -> pr-branch  [gate: PASS]", text)
        self.assertIn("Milestones:", text)
        self.assertIn("Frame Pacing & Health:", text)
        self.assertIn("Render-State Diagnostics:", text)
        self.assertIn("Pipeline Diagnostics:", text)
        self.assertIn("[IMPROVED render]", text)

        md = bbd.format_markdown(diff)
        self.assertIn("### Browser Boot Diff: `main` -> `pr-branch` (PASS)", md)
        self.assertIn("#### Milestones", md)
        self.assertIn("| Milestone | main | pr-branch | Delta | Speedup |", md)
        self.assertIn("#### Frame Pacing & Health", md)
        self.assertIn("#### Render-State Diagnostics", md)
        self.assertIn("#### Pipeline Diagnostics", md)
        self.assertIn("**Improved render:**", md)

    def test_status_regression_and_vanished_fvf_trigger_gate(self) -> None:
        base_rep = _make_report(status="timeout", first_visible_frame_s=95.0)
        cand_rep = _make_report(
            status="fault",
            first_visible_frame_s=None,
            milestones=[{"milestone": "PGIM_LOAD", "elapsed_ms": 4000.0}],
            fault={"kind": "GUEST_TRAP", "va": "0x140001000"},
        )
        diff = bbd.diff_browser_runs(base_rep, cand_rep)
        self.assertTrue(diff["regression"]["failed"])
        codes = {f["code"] for f in diff["regression"]["failures"]}
        self.assertIn("status_regression", codes)
        self.assertIn("first_visible_frame_missing", codes)

    def test_allow_pipeline_regressions_flag_and_zero_bytes_transferred(self) -> None:
        base_tel = _make_telemetry(bytes_fetched=1024, bytes_transferred=0)
        cand_tel = _make_telemetry(bytes_fetched=2048, bytes_transferred=0)
        base_pd = {
            "topRenderPipelines": [
                {
                    "id": 1,
                    "vsHash": "0x1234",
                    "fsHash": "0x5678",
                    "format": "bgra8unorm",
                    "hasDepth": False,
                    "topology": "triangle-list",
                    "draws": 10,
                    "drawsWithDummyBindings": 0,
                }
            ]
        }
        cand_pd = {
            "topRenderPipelines": [
                {
                    "id": 1,
                    "vsHash": "0x1234",
                    "fsHash": "0x5678",
                    "format": "bgra8unorm",
                    "hasDepth": False,
                    "topology": "triangle-list",
                    "draws": 10,
                    "drawsWithDummyBindings": 10,
                }
            ]
        }
        diff = bbd.diff_browser_runs(
            bbd.BrowserRunData("a", _make_report(pipeline_diagnostics=base_pd), base_tel),
            bbd.BrowserRunData("b", _make_report(pipeline_diagnostics=cand_pd), cand_tel),
            regression_config=bbd.RegressionConfig(allow_pipeline_regressions=True),
        )
        self.assertIsNone(diff["io"]["metrics"]["read_amplification"]["baseline"])
        self.assertIsNone(diff["io"]["metrics"]["read_amplification"]["candidate"])
        self.assertEqual(len(diff["pipeline_diagnostics"]["render"]["regressed"]), 1)
        self.assertFalse(diff["regression"]["failed"])


if __name__ == "__main__":
    unittest.main()
