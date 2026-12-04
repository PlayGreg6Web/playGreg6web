import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

import merge_sample_type_hints  # noqa: E402
import run_browser_boot  # noqa: E402


class TestSampleTypeHintsIO(unittest.TestCase):
    def test_writes_pack_rdna2_schema_and_strips_raw_array_from_boot_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            report = {
                "schema": "playgta6-boot-report",
                "render_state": {
                    "autoLayoutFallbacks": 4,
                    "bindGroupValidationFallbacks": 12,
                    "sampleTypeHintsCount": 3,
                    "sampleTypeHints": [
                        {
                            "hash": "0x1234abcd",
                            "stage": "compute",
                            "group": 0,
                            "binding": 12,
                            "sample_type": "uint",
                            "format": "RG32UINT",
                        },
                        # Duplicate (hash, stage, group, binding) -> ignored, first wins.
                        {
                            "hash": "0x000000001234abcd",
                            "stage": "compute",
                            "group": 0,
                            "binding": 12,
                            "sample_type": "sint",
                            "format": "rg32sint",
                        },
                        {
                            "hash": "0xdeadbeef01020304",
                            "stage": "fragment",
                            "group": 1,
                            "binding": 3,
                            "sample_type": "sint",
                            "format": "r32sint",
                        },
                        # Invalid entries must be filtered cleanly.
                        {
                            "hash": "0x0000000000000000",
                            "stage": "vertex",
                            "group": 0,
                            "binding": 1,
                            "sample_type": "uint",
                            "format": "r32uint",
                        },
                        {
                            "hash": "0xdeadbeef01020304",
                            "stage": "vertex",
                            "group": 0,
                            "binding": 2,
                            "sample_type": "float",
                            "format": "rgba8unorm",
                        },
                    ],
                },
            }

            out_path = run_browser_boot.write_sample_type_hints_from_report(run_dir, report)
            self.assertIsNotNone(out_path)
            self.assertEqual(out_path, run_dir / "sample_type_hints.json")
            self.assertTrue(out_path.is_file())

            # Raw array must be stripped from boot-report.json render_state, count set accurately.
            self.assertNotIn("sampleTypeHints", report["render_state"])
            self.assertEqual(report["render_state"]["sampleTypeHintsCount"], 2)

            # Verify exact pack-rdna2 --sample-type-hints JSON schema.
            doc = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(doc["version"], 1)
            self.assertEqual(
                doc["hints"],
                [
                    {
                        "hash": "0x000000001234abcd",
                        "stage": "compute",
                        "group": 0,
                        "binding": 12,
                        "sample_type": "uint",
                        "format": "rg32uint",
                    },
                    {
                        "hash": "0xdeadbeef01020304",
                        "stage": "fragment",
                        "group": 1,
                        "binding": 3,
                        "sample_type": "sint",
                        "format": "r32sint",
                    },
                ],
            )

            # Verify full compatibility with tools/merge_sample_type_hints.py.
            resolved = merge_sample_type_hints.resolve(str(run_dir))
            self.assertEqual(resolved, out_path)
            loaded = merge_sample_type_hints.load_hints(resolved)
            merged, warnings = merge_sample_type_hints.merge([(str(resolved), loaded)])
            self.assertEqual(warnings, [])
            self.assertEqual(merged, doc["hints"])

    def test_empty_or_absent_hints_does_not_write_file_and_strips_array(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            report = {
                "schema": "playgta6-boot-report",
                "render_state": {
                    "autoLayoutFallbacks": 0,
                    "sampleTypeHints": [],
                },
            }
            out_path = run_browser_boot.write_sample_type_hints_from_report(run_dir, report)
            self.assertIsNone(out_path)
            self.assertFalse((run_dir / "sample_type_hints.json").exists())
            self.assertNotIn("sampleTypeHints", report["render_state"])
            self.assertEqual(report["render_state"]["sampleTypeHintsCount"], 0)

    def test_cap_at_4096_hints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            raw_hints = [
                {
                    "hash": "0x0102030405060708",
                    "stage": "compute",
                    "group": 0,
                    "binding": i,
                    "sample_type": "uint",
                    "format": "r32uint",
                }
                for i in range(4120)
            ]
            report = {"render_state": {"sampleTypeHints": raw_hints}}
            out_path = run_browser_boot.write_sample_type_hints_from_report(run_dir, report)
            self.assertIsNotNone(out_path)
            self.assertEqual(report["render_state"]["sampleTypeHintsCount"], 4096)
            doc = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(doc["hints"]), 4096)

    def test_digest_includes_sample_type_hints_count(self) -> None:
        report = {
            "status": "ok",
            "preset": "3d",
            "duration_s": 10.0,
            "summary": {"frames_presented": 5, "draw_calls": 20},
            "render_state": {
                "autoLayoutFallbacks": 1,
                "sampleTypeHintsCount": 7,
            },
        }
        text = run_browser_boot.digest(report, exit_code=0)
        self.assertIn("sampleTypeHintsCount=7", text)

    def test_writes_non_integer_slots_alongside_hints_and_demotes_via_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run1"
            run_dir.mkdir()
            h_poisoned = "0x1111222233334444"
            h_valid = "0x1111222233335555"
            h_frag = "0xaaaa000000001234"
            report = {
                "schema": "playgta6-boot-report",
                "render_state": {
                    "sampleTypeHintsCount": 1,
                    "sampleTypeHintsConflictSummary": {
                        "nonIntegerCount": 2,
                        "demotedCount": 1,
                        "blockedCount": 0,
                        "maxNonIntegerSlots": 16384,
                        "truncated": False,
                    },
                    "sampleTypeHints": [
                        {
                            "hash": h_valid,
                            "stage": "compute",
                            "group": 0,
                            "binding": 5,
                            "sample_type": "uint",
                            "format": "rg32uint",
                        },
                    ],
                    "nonIntegerSlots": [
                        {
                            "hash": h_poisoned,
                            "stage": "compute",
                            "group": 0,
                            "binding": 2,
                            "format": "RGBA16FLOAT",
                        },
                        # Duplicate slot -> first wins.
                        {
                            "hash": h_poisoned,
                            "stage": "compute",
                            "group": 0,
                            "binding": 2,
                            "format": "rgba8unorm",
                        },
                        {
                            "hash": f"wgpk:fragment:{h_frag}",
                            "stage": "fs",
                            "group": 0,
                            "binding": 129,
                            "format": "bc7-rgba-unorm",
                        },
                        # Integer format must be ignored, zero hash ignored, host path format sanitized.
                        {
                            "hash": h_valid,
                            "stage": "compute",
                            "group": 0,
                            "binding": 5,
                            "format": "r32uint",
                        },
                        {
                            "hash": "0x0000000000000000",
                            "stage": "compute",
                            "group": 0,
                            "binding": 9,
                            "format": "rgba8unorm",
                        },
                        {
                            "hash": "0x00000000deadbeef",
                            "stage": "vertex",
                            "group": 0,
                            "binding": 1,
                            "format": r"C:\Users\secret\tex.bin",
                        },
                    ],
                },
            }

            out_path = run_browser_boot.write_sample_type_hints_from_report(run_dir, report)
            self.assertEqual(out_path, run_dir / "sample_type_hints.json")
            self.assertTrue(out_path.is_file())
            # Raw hints stripped, count preserved, conflict summary & normalized nonIntegerSlots retained for boot-report.json.
            self.assertNotIn("sampleTypeHints", report["render_state"])
            self.assertEqual(report["render_state"]["sampleTypeHintsCount"], 1)
            self.assertEqual(report["render_state"]["sampleTypeHintsConflictSummary"]["nonIntegerCount"], 2)
            expected_non_int = [
                {"hash": h_poisoned, "stage": "compute", "group": 0, "binding": 2, "format": "rgba16float"},
                {"hash": h_frag, "stage": "fragment", "group": 0, "binding": 129, "format": "bc7-rgba-unorm"},
                {"hash": "0x00000000deadbeef", "stage": "vertex", "group": 0, "binding": 1, "format": ""},
            ]
            self.assertEqual(report["render_state"]["nonIntegerSlots"], expected_non_int)

            doc = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(doc["version"], 1)
            self.assertEqual(len(doc["hints"]), 1)
            self.assertEqual(doc["nonIntegerSlots"], expected_non_int)

            # Verify merge_sample_type_hints.py --demote-from-mismatches consumes sample_type_hints.json cleanly.
            old_hints = root / "old_hints.json"
            old_hints.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "hints": [
                            {"hash": h_poisoned, "stage": "compute", "group": 0, "binding": 2, "sample_type": "uint", "format": "r32uint"},
                            {"hash": h_frag, "stage": "fragment", "group": 0, "binding": 129, "sample_type": "sint", "format": "rgba8sint"},
                            {"hash": h_valid, "stage": "compute", "group": 0, "binding": 5, "sample_type": "uint", "format": "rg32uint"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            merged_out = root / "merged.json"
            rc = merge_sample_type_hints.main(
                [str(old_hints), "--demote-from-mismatches", str(out_path), "-o", str(merged_out)]
            )
            self.assertEqual(rc, 0)
            merged_doc = json.loads(merged_out.read_text(encoding="utf-8"))
            self.assertEqual(
                merged_doc["hints"],
                [{"hash": h_valid, "stage": "compute", "group": 0, "binding": 5, "sample_type": "uint", "format": "rg32uint"}],
            )

    def test_writes_sample_type_hints_when_hints_empty_or_absent_if_non_integer_slots_present(self) -> None:
        h_poisoned = "0x2222333344445555"
        h_keep = "0x6666777788889999"
        for label, extra_rs in (("absent_hints", {}), ("empty_hints", {"sampleTypeHints": []})):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run_dir = root / "run"
                run_dir.mkdir()
                report = {
                    "schema": "playgta6-boot-report",
                    "render_state": {
                        **extra_rs,
                        "nonIntegerSlots": [
                            {"hash": h_poisoned, "stage": "compute", "group": 0, "binding": 10, "format": "rgba16float"},
                        ],
                    },
                }
                out_path = run_browser_boot.write_sample_type_hints_from_report(run_dir, report)
                self.assertEqual(out_path, run_dir / "sample_type_hints.json")
                self.assertTrue(out_path.is_file())
                self.assertNotIn("sampleTypeHints", report["render_state"])
                self.assertEqual(report["render_state"]["sampleTypeHintsCount"], 0)

                doc = json.loads(out_path.read_text(encoding="utf-8"))
                self.assertEqual(doc["version"], 1)
                self.assertEqual(doc["hints"], [])
                self.assertEqual(
                    doc["nonIntegerSlots"],
                    [{"hash": h_poisoned, "stage": "compute", "group": 0, "binding": 10, "format": "rgba16float"}],
                )

                # Also write boot-report.json and verify both sample_type_hints.json and boot-report.json work with --demote-from-mismatches.
                boot_report_path = run_dir / "boot-report.json"
                boot_report_path.write_text(json.dumps(report), encoding="utf-8")
                old_hints = root / "old_hints.json"
                old_hints.write_text(
                    json.dumps(
                        {
                            "version": 1,
                            "hints": [
                                {"hash": h_poisoned, "stage": "compute", "group": 0, "binding": 10, "sample_type": "uint", "format": "r32uint"},
                                {"hash": h_keep, "stage": "compute", "group": 0, "binding": 11, "sample_type": "uint", "format": "r32uint"},
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                for target_label, target_path in (
                    ("hints_file", out_path),
                    ("boot_report", boot_report_path),
                    ("run_dir", run_dir),
                ):
                    merged_out = root / f"merged_{target_label}.json"
                    rc = merge_sample_type_hints.main(
                        [str(old_hints), "--demote-from-mismatches", str(target_path), "-o", str(merged_out)]
                    )
                    self.assertEqual(rc, 0)
                    merged_doc = json.loads(merged_out.read_text(encoding="utf-8"))
                    self.assertEqual(
                        merged_doc["hints"],
                        [{"hash": h_keep, "stage": "compute", "group": 0, "binding": 11, "sample_type": "uint", "format": "r32uint"}],
                    )

    def test_cap_at_16384_non_integer_slots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            raw_slots = [
                {
                    "hash": "0x0102030405060708",
                    "stage": "compute",
                    "group": 0,
                    "binding": i,
                    "format": "rgba16float",
                }
                for i in range(16400)
            ]
            report = {"render_state": {"nonIntegerSlots": raw_slots}}
            out_path = run_browser_boot.write_sample_type_hints_from_report(run_dir, report)
            self.assertIsNotNone(out_path)
            self.assertEqual(len(report["render_state"]["nonIntegerSlots"]), 16384)
            doc = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(doc["hints"], [])
            self.assertEqual(len(doc["nonIntegerSlots"]), 16384)


if __name__ == "__main__":
    unittest.main()
