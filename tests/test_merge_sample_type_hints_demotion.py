import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import merge_sample_type_hints as m  # noqa: E402


def hint(h, binding, st="uint", stage="compute", group=0, fmt="r32uint"):
    return {"hash": h, "stage": stage, "group": group, "binding": binding, "sample_type": st, "format": fmt}


def non_int(h, binding, stage="compute", group=0, fmt="rgba16float"):
    return {"hash": h, "stage": stage, "group": group, "binding": binding, "format": fmt}


A = "0x00000000000000a1"
B = "0x00000000000000b2"
C = "0x00000000000000c3"


class NonIntegerDemotionMergeTest(unittest.TestCase):
    def test_merge_demotes_matching_non_integer_slots_and_warns_only_on_conflicts(self):
        out, warns = m.merge(
            [
                ("run1", [hint(A, 3), hint(A, 4), hint(B, 1, "sint")]),
                ("run2", [hint(A, 3), hint(C, 2)]),
            ],
            non_integer_slots=[
                (
                    "run2",
                    [
                        non_int(A, 3, fmt="rgba16float"),
                        # Unhinted slot must NOT produce spurious warnings.
                        non_int(B, 99, fmt="rgba8unorm"),
                    ],
                )
            ],
        )
        self.assertEqual([(h["hash"], h["binding"]) for h in out], [(A, 4), (B, 1), (C, 2)])
        self.assertEqual(len(warns), 1)
        self.assertIn(A, warns[0])
        self.assertIn("non-integer(rgba16float)", warns[0])
        self.assertIn("run1=uint", warns[0])

    def test_merge_ignores_integer_formats_in_non_integer_list(self):
        out, warns = m.merge(
            [("run1", [hint(A, 3), hint(A, 4)])],
            non_integer_slots=[
                ("run2", [non_int(A, 3, fmt="rg32uint"), non_int(A, 4, fmt="depth32float")])
            ],
        )
        self.assertEqual([(h["hash"], h["binding"]) for h in out], [(A, 3)])
        self.assertEqual(len(warns), 1)
        self.assertIn("depth32float", warns[0])

    def test_stage_agnostic_non_integer_slot_demotes_any_stage(self):
        out, warns = m.merge(
            [("run1", [hint(A, 5, stage="vertex"), hint(A, 5, stage="fragment"), hint(A, 6, stage="fragment")])],
            non_integer_slots=[("boot", [non_int(A, 5, stage="", fmt="rg11b10ufloat")])],
        )
        self.assertEqual([(h["hash"], h["stage"], h["binding"]) for h in out], [(A, "fragment", 6)])
        self.assertEqual(len(warns), 2)


class NonIntegerDemotionCliTest(unittest.TestCase):
    def run_main(self, *argv):
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = m.main(list(argv))
        return rc, err.getvalue()

    def test_reads_nonIntegerSlots_and_non_integer_slots_from_input_hint_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run1 = root / "run1.json"
            run1.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "hints": [hint(A, 1), hint(A, 2), hint(B, 3)],
                        "nonIntegerSlots": [non_int(A, 1, fmt="rgba8unorm")],
                    }
                ),
                encoding="utf-8",
            )
            run2 = root / "run2.json"
            run2.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "hints": [hint(C, 4)],
                        "non_integer_slots": [non_int(B, 3, fmt="r32float")],
                    }
                ),
                encoding="utf-8",
            )
            out = root / "merged.json"
            rc, err = self.run_main(str(run1), str(run2), "-o", str(out))
            self.assertEqual(rc, 0)
            doc = json.loads(out.read_text(encoding="utf-8"))
            # Output schema remains 100% backwards-compatible.
            self.assertEqual(sorted(doc.keys()), ["hints", "version"])
            self.assertEqual(doc["version"], 1)
            self.assertEqual([(h["hash"], h["binding"]) for h in doc["hints"]], [(A, 2), (C, 4)])
            self.assertIn("rgba8unorm", err)
            self.assertIn("r32float", err)

    def test_cli_non_integer_slots_flag_accepts_array_and_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hints_file = root / "hints.json"
            hints_file.write_text(
                json.dumps({"version": 1, "hints": [hint(A, 1), hint(A, 2), hint(A, 3)]}),
                encoding="utf-8",
            )
            ni_array = root / "ni_array.json"
            ni_array.write_text(json.dumps([non_int(A, 1, fmt="rgba16float")]), encoding="utf-8")
            ni_obj = root / "ni_obj.json"
            ni_obj.write_text(
                json.dumps({"non_integer_slots": [non_int(A, 2, fmt="rg11b10ufloat")]}),
                encoding="utf-8",
            )
            out = root / "merged.json"
            rc, _ = self.run_main(
                str(hints_file),
                "--non-integer-slots",
                str(ni_array),
                "--non-integer-slots",
                str(ni_obj),
                "-o",
                str(out),
            )
            self.assertEqual(rc, 0)
            doc = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual([(h["hash"], h["binding"]) for h in doc["hints"]], [(A, 3)])

    def test_cli_demote_from_mismatches_boot_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hints_file = root / "hints.json"
            hints_file.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "hints": [
                            hint(A, 10, stage="compute"),
                            hint(A, 11, stage="compute"),
                            hint(B, 129, stage="fragment"),
                            hint(C, 2, stage="compute"),
                        ],
                    }
                ),
                encoding="utf-8",
            )
            boot_report = root / "boot-report.json"
            boot_report.write_text(
                json.dumps(
                    {
                        "schema": "playgta6-boot-report",
                        "render_state": {
                            "nonIntegerSlots": [
                                {"hash": A, "stage": "compute", "group": 0, "binding": 10, "format": "rgba16float"}
                            ],
                            "sampleTypeMismatches": [
                                # Non-integer texture bound to poisoned uint slot -> MUST demote.
                                {
                                    "shader_hash": B,
                                    "stage": "fragment",
                                    "group": 0,
                                    "binding": 129,
                                    "actual_format": "depth32float",
                                    "expected_sample_type": "uint",
                                },
                                # Integer texture bound to float slot -> MUST NOT demote!
                                {
                                    "shader_hash": C,
                                    "stage": "compute",
                                    "group": 0,
                                    "binding": 2,
                                    "actual_format": "rg32uint",
                                    "expected_sample_type": "float",
                                },
                                # Unrelated mismatch without hash -> cleanly skipped in lenient mode.
                                {"layoutId": 7, "binding": 0, "format": "rgba8unorm"},
                            ],
                        },
                    }
                ),
                encoding="utf-8",
            )
            out = root / "merged.json"
            rc, err = self.run_main(
                str(hints_file),
                "--demote-from-mismatches",
                str(boot_report),
                "-o",
                str(out),
            )
            self.assertEqual(rc, 0)
            doc = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual([(h["hash"], h["binding"]) for h in doc["hints"]], [(A, 11), (C, 2)])
            self.assertIn("rgba16float", err)
            self.assertIn("depth32float", err)

    def test_reflect_rebind_demotes_across_fragment_group0_shift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hints_file = root / "hints.json"
            hints_file.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "hints": [
                            hint(A, 129, stage="fragment"),
                            hint(A, 130, stage="fragment"),
                        ],
                        # Unshifted fragment slot (binding 1 -> pack binding 129).
                        "nonIntegerSlots": [non_int(A, 1, stage="fragment", fmt="rgba8unorm")],
                    }
                ),
                encoding="utf-8",
            )
            sidecar = root / "p.reflect.json"
            sidecar.write_text(
                json.dumps(
                    {
                        "schema": "playgta6-stage-reflection",
                        "version": 3,
                        "stages": {
                            A: {
                                "stage": "fragment",
                                "bindings": [
                                    {"group": 0, "binding": 129, "kind": "texture"},
                                    {"group": 0, "binding": 130, "kind": "texture"},
                                ],
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            out = root / "merged.json"
            rc, err = self.run_main(str(hints_file), "--reflect", str(sidecar), "-o", str(out))
            self.assertEqual(rc, 0)
            doc = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual([h["binding"] for h in doc["hints"]], [130])
            self.assertIn("rgba8unorm", err)

    def test_invalid_non_integer_slots_file_returns_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hints_file = root / "hints.json"
            hints_file.write_text(json.dumps({"version": 1, "hints": [hint(A, 1)]}), encoding="utf-8")
            bad = root / "bad.json"
            bad.write_text(json.dumps({"unexpected": 123}), encoding="utf-8")
            out = root / "merged.json"
            rc, _ = self.run_main(str(hints_file), "--non-integer-slots", str(bad), "-o", str(out))
            self.assertEqual(rc, 2)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
