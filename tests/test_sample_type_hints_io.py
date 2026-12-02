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


if __name__ == "__main__":
    unittest.main()
