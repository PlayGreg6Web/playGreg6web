#!/usr/bin/env python3
"""Unit tests for tools/extract_active_shader_hashes.py and build_shader_pack.ps1 delta flags."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import extract_active_shader_hashes as extractor  # noqa: E402


class ExtractActiveShaderHashesTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="pg6_extract_hashes_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_extracts_browser_chrome_diagnostic_report_hashes(self) -> None:
        report = {
            "schema": "playgta6-diagnostic-report",
            "version": 1,
            "fault": {
                "trap_kind": "WASM_TRAP",
                "va": "0x0000000140dead01",
            },
            "gpuTelemetry": {
                "missingShaders": [
                    {"hash": "0x1111222233334444", "stage": "fragment", "hits": 12},
                    {"hashHex": "0x0000000000000000", "stage": "vertex", "hits": 1},
                ],
                "pipelineDiagnostics": {
                    "topRenderPipelines": [
                        {
                            "id": 1,
                            "vsHash": "0xaaaa000000000001",
                            "fsHash": "0xbbbb000000000002",
                            "draws": 42,
                        }
                    ],
                    "topIssuePipelines": [
                        {
                            "id": 2,
                            "vsHash": "0xaaaa000000000001",
                            "psHash": "0xcccc000000000003",
                            "msHash": "0xdddd000000000004",
                            "skippedDraws": 3,
                        }
                    ],
                    "topComputePipelines": [
                        {
                            "id": 3,
                            "csHash": "0xeeee000000000005",
                            "dispatches": 10,
                        }
                    ],
                },
                "renderStateStats": {
                    "warnings": [
                        "shader reject PS 0xffff000000000006 due to bind mismatch",
                        "unrelated warning rip=0x0000000140bad001",
                    ]
                },
            },
        }
        report_path = self.tmp / "playgta6-diagnostic-report-20261201.json"
        report_path.write_text(json.dumps(report), encoding="utf-8")

        hashes, labels = extractor.extract_active_shader_hashes([report_path])
        self.assertEqual(labels, [report_path.name])
        expected = sorted(
            [
                0x1111222233334444,
                0xAAAA000000000001,
                0xBBBB000000000002,
                0xCCCC000000000003,
                0xDDDD000000000004,
                0xEEEE000000000005,
                0xFFFF000000000006,
            ]
        )
        self.assertEqual(hashes, expected)
        # Guest fault VA and null hash must never be extracted.
        self.assertNotIn(0x0000000140DEAD01, hashes)
        self.assertNotIn(0x0000000140BAD001, hashes)
        self.assertNotIn(0, hashes)

    def test_extracts_native_boot_report_hashes_and_ignores_fault_addresses(self) -> None:
        boot_report = {
            "schema": "playgta6-boot-report",
            "status": "limit",
            "fault_record": {
                "kind": "access_violation",
                "rip": "0x0000000141234567",
                "target": "0x0000000147654321",
            },
            "gpu_work": {
                "draws_emitted": 500,
                "drops_by_program": {
                    "0x0101010101010101": 14,
                },
            },
            "gpu_drop_table": {
                "tracked": 1,
                "entries": [
                    {"hash": "0x0202020202020202", "draws": 7, "dispatches": 0},
                ],
                "phases": [
                    {
                        "name": "3d",
                        "entries": [
                            {"hash": "0x0303030303030303", "draws": 2, "dispatches": 1},
                        ],
                    }
                ],
            },
            "binding_fallbacks": {
                "entries": [
                    {"hash": "0x0404040404040404", "draws": 9, "dispatches": 0},
                ],
            },
            "pipeline_draws": {
                "watched": [
                    {
                        "hash": "0x0505050505050505",
                        "draws": 100,
                        "dxil_ids": ["0xdead000000000001"],
                    }
                ],
                "entries": [
                    {
                        "hash": "0x0606060606060606",
                        "draws": 0,
                        "dispatches": 25,
                        "dxil_ids": ["0xdead000000000002"],
                    }
                ],
            },
            "pipeline_pending": {
                "top": [
                    {"hash": "0x0707070707070707", "draws": 3, "dispatches": 0},
                ]
            },
            "pipeline_prewarm": {
                "no_key_identities": ["0x0808080808080808"],
            },
            "gpu_time": {
                "available": True,
                "top": [{"hash": "0x0909090909090909", "kind": "render", "passes": 5}],
                "top_by_max": [{"hash": "0x0a0a0a0a0a0a0a0a", "kind": "compute", "passes": 1}],
            },
        }
        report_path = self.tmp / "boot-report.json"
        report_path.write_text(json.dumps(boot_report), encoding="utf-8")

        hashes, _ = extractor.extract_active_shader_hashes([report_path])
        expected = [
            0x0101010101010101,
            0x0202020202020202,
            0x0303030303030303,
            0x0404040404040404,
            0x0505050505050505,
            0x0606060606060606,
            0x0707070707070707,
            0x0808080808080808,
            0x0909090909090909,
            0x0A0A0A0A0A0A0A0A,
        ]
        self.assertEqual(hashes, expected)
        self.assertNotIn(0x0000000141234567, hashes)
        self.assertNotIn(0x0000000147654321, hashes)
        self.assertNotIn(0xDEAD000000000001, hashes)

    def test_extracts_mesh_join_failure_with_paired_ps_hash(self) -> None:
        line = "d3d12_xs: mesh pipeline layout join failed (mesh 0x1122334455667788, ps 0x99aabbccddeeff00):"
        found = extractor.extract_hashes_from_text_line(line)
        self.assertEqual(found, {0x1122334455667788, 0x99AABBCCDDEEFF00})

    def test_extracts_dxil_identity_boot_log_and_frame_graph_trace_first_zero_output_passes(
        self,
    ) -> None:
        run_dir = self.tmp / "run_dxil_fgt"
        run_dir.mkdir()

        # 1. boot.log with `no shader module for DXIL identity 0x...` (VS/PS/CS) AND
        #    `[frame_graph_trace] {...}` containing `firstZeroOutputPasses` (vsHash/fsHash/csHash)
        #    without bare "shader" / "skipped" keywords.
        fgt_payload = {
            "version": 1,
            "frameIndex": 14,
            "presentCount": 14,
            "passCount": 3,
            "firstZeroOutputPasses": [
                {
                    "passIndex": 1,
                    "depth": 2,
                    "kind": "render",
                    "pipelineId": 77,
                    "vsHash": "0xface000000000001",
                    "fsHash": "0xface000000000002",
                    "csHash": None,
                    "reasons": ["all_zero_output"],
                },
                {
                    "passIndex": 2,
                    "depth": 3,
                    "kind": "compute",
                    "pipelineId": 88,
                    "vsHash": None,
                    "fsHash": None,
                    "csHash": "0xface000000000003",
                    "reasons": ["all_zero_output"],
                },
            ],
            "passes": [],
        }
        (run_dir / "boot.log").write_text(
            "\n".join(
                [
                    "d3d12_xs: no shader module for DXIL identity 0x1111000000000001 (vertex shader, DXIL kind 1; draws with it are skipped)",
                    "d3d12_xs: no shader module for DXIL identity 0x1111000000000002 (pixel shader, DXIL kind 0; draws with it are skipped)",
                    "d3d12_xs: no shader module for DXIL identity 0x1111000000000003 (compute shader, DXIL kind 5; dispatches with it are skipped)",
                    "[wgpu_worker] [frame_graph_trace] " + json.dumps(fgt_payload, separators=(",", ":")),
                    "[cpu] fault at rip=0x0000000140bad123 addr=0x0000000200bad456",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        # 2. boot-report.json with gpu_drop_table + embedded frame_graph_trace.firstZeroOutputPasses.
        boot_report = {
            "schema": "playgta6-boot-report",
            "gpu_drop_table": {
                "tracked": 2,
                "entries": [
                    {"hash": "0x2222000000000001", "draws": 19, "dispatches": 0},
                ],
                "phases": [
                    {
                        "name": "3d",
                        "entries": [
                            {"hash": "0x2222000000000002", "draws": 0, "dispatches": 5},
                        ],
                    }
                ],
            },
            "frame_graph_trace": {
                "version": 1,
                "firstZeroOutputPasses": [
                    {
                        "passIndex": 5,
                        "kind": "render",
                        "vsHash": "0x3333000000000001",
                        "fsHash": "0x3333000000000002",
                        "csHash": None,
                        "reasons": ["all_zero_output"],
                    },
                    {
                        "passIndex": 6,
                        "kind": "compute",
                        "vsHash": None,
                        "fsHash": None,
                        "csHash": "0x3333000000000003",
                        "reasons": ["all_zero_output"],
                    },
                ],
            },
        }
        (run_dir / "boot-report.json").write_text(json.dumps(boot_report), encoding="utf-8")

        hashes, labels = extractor.extract_active_shader_hashes([run_dir])
        self.assertIn("boot.log", labels)
        self.assertIn("boot-report.json", labels)
        expected = sorted(
            [
                0x1111000000000001,
                0x1111000000000002,
                0x1111000000000003,
                0x2222000000000001,
                0x2222000000000002,
                0x3333000000000001,
                0x3333000000000002,
                0x3333000000000003,
                0xFACE000000000001,
                0xFACE000000000002,
                0xFACE000000000003,
            ]
        )
        self.assertEqual(hashes, expected)
        self.assertNotIn(0x0000000140BAD123, hashes)
        self.assertNotIn(0x0000000200BAD456, hashes)

    def test_extracts_boot_log_and_run_dir_and_cli_emits_sanitized_output(self) -> None:
        run_dir = self.tmp / "run_01"
        run_dir.mkdir()
        (run_dir / "boot.log").write_text(
            "\n".join(
                [
                    "[gpu] missing VS 0x1000000000000001 and PS 0x2000000000000002",
                    "[gpu] pending compute shader 0x3000000000000003",
                    "[gpu] mesh stage ms: 0x4000000000000004 skipped",
                    "[cpu] fault at rip=0x0000000140ff0001 addr=0x0000000200000002",
                    "0x5000000000000005 # standalone hash line",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (run_dir / "playgta6-diagnostic-report-01.json").write_text(
            json.dumps({"gpuTelemetry": {"missingShaders": [{"hash": "0x2000000000000002"}]}}),
            encoding="utf-8",
        )

        out_file = self.tmp / "out" / "active-hashes.txt"
        proc = subprocess.run(
            [
                sys.executable,
                str(TOOLS_DIR / "extract_active_shader_hashes.py"),
                str(run_dir),
                "--out",
                str(out_file),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        summary = json.loads(proc.stdout)
        self.assertEqual(summary["schema"], "playgta6-active-shader-hashes")
        self.assertEqual(summary["unique_hashes"], 5)
        self.assertEqual(summary["out"], "active-hashes.txt")
        # Ensure zero host path leakage in JSON output.
        self.assertNotIn(str(self.tmp).replace("\\", "/"), proc.stdout.replace("\\", "/"))

        lines = out_file.read_text(encoding="utf-8").splitlines()
        self.assertEqual(
            lines,
            [
                "0x1000000000000001",
                "0x2000000000000002",
                "0x3000000000000003",
                "0x4000000000000004",
                "0x5000000000000005",
            ],
        )

    def test_build_shader_pack_dry_run_delta_and_full_cpu_jobs(self) -> None:
        pwsh = shutil.which("pwsh") or shutil.which("powershell")
        if pwsh is None:
            self.skipTest("PowerShell not available")

        dump = self.tmp / "dump"
        dump.mkdir()
        (dump / "manifest.json").write_text("{}", encoding="utf-8")
        report = self.tmp / "boot-report.json"
        report.write_text(json.dumps({"pipeline_draws": {"entries": [{"hash": "0x1111222233334444"}]}}), encoding="utf-8")
        hashes_file = self.tmp / "hashes.txt"
        hashes_file.write_text("0x1111222233334444\n", encoding="utf-8")
        out_dir = self.tmp / "out_delta"

        # 1. -FromReport + default -Jobs 0 (full CPU count)
        proc = subprocess.run(
            [
                pwsh,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(TOOLS_DIR / "build_shader_pack.ps1"),
                "-Dump",
                str(dump),
                "-OutDir",
                str(out_dir),
                "-FromReport",
                str(report),
                "-DryRun",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        expected_jobs = max(1, os.cpu_count() or 1)
        self.assertIn("python tools/extract_active_shader_hashes.py", proc.stdout)
        self.assertIn("--only-hashes-file", proc.stdout)
        self.assertIn(f"--jobs {expected_jobs}", proc.stdout)
        info = json.loads(proc.stdout[proc.stdout.index("{") : proc.stdout.rindex("}") + 1])
        self.assertEqual(info["flags"]["jobs"], expected_jobs)
        self.assertTrue(info["flags"]["delta_pack"])
        self.assertEqual(info["from_report"], [str(report)])
        self.assertFalse(out_dir.exists(), "dry run must not create output directory")

        # 2. Direct -OnlyHashesFile + explicit -Jobs 4
        proc2 = subprocess.run(
            [
                pwsh,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(TOOLS_DIR / "build_shader_pack.ps1"),
                "-Dump",
                str(dump),
                "-OutDir",
                str(out_dir),
                "-OnlyHashesFile",
                str(hashes_file),
                "-Jobs",
                "4",
                "-DryRun",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc2.returncode, 0, proc2.stderr)
        self.assertNotIn("extract_active_shader_hashes.py", proc2.stdout)
        self.assertIn(f'--only-hashes-file "{hashes_file}"', proc2.stdout)
        self.assertIn("--jobs 4", proc2.stdout)
        info2 = json.loads(proc2.stdout[proc2.stdout.index("{") : proc2.stdout.rindex("}") + 1])
        self.assertEqual(info2["flags"]["jobs"], 4)
        self.assertTrue(info2["flags"]["delta_pack"])
        self.assertEqual(info2["only_hashes_file"], str(hashes_file))


if __name__ == "__main__":
    unittest.main()
