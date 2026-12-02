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


A = "0x00000000000000a1"
B = "0x00000000000000b2"


class MergeTest(unittest.TestCase):
    def test_dedups_in_first_seen_order(self):
        out, warns = m.merge([("r1", [hint(A, 3), hint(B, 1)]), ("r2", [hint(B, 1), hint(A, 4)])])
        self.assertEqual([(h["hash"], h["binding"]) for h in out], [(A, 3), (B, 1), (A, 4)])
        self.assertEqual(warns, [])

    def test_stage_and_group_are_part_of_the_slot(self):
        out, _ = m.merge([("r1", [hint(A, 3, stage="vertex"), hint(A, 3, stage="fragment"), hint(A, 3, group=1)])])
        self.assertEqual(len(out), 3)

    def test_conflict_warns_and_skips_the_slot(self):
        out, warns = m.merge([("r1", [hint(A, 3), hint(B, 1)]), ("r2", [hint(A, 3, "sint")]), ("r3", [hint(A, 3)])])
        self.assertEqual([h["hash"] for h in out], [B])
        self.assertEqual(len(warns), 1)
        self.assertIn("r1=uint", warns[0])
        self.assertIn("r2=sint", warns[0])

    def test_hash_case_and_prefix_normalised(self):
        out, _ = m.merge([("r1", [hint("00000000000000A1", 3), hint(A, 3)])])
        self.assertEqual([h["hash"] for h in out], [A])

    def test_unknown_sample_type_dropped(self):
        out, _ = m.merge([("r1", [hint(A, 3, "float")])])
        self.assertEqual(out, [])

    def test_malformed_hint_is_an_error(self):
        with self.assertRaises(m.HintsError):
            m.merge([("r1", [hint("0x12", 3)])])
        with self.assertRaises(m.HintsError):
            m.merge([("r1", [hint(A, -1)])])


class RebindTest(unittest.TestCase):
    SLOTS = {A: {(0, 129), (0, 140)}, B: {(0, 1)}}

    def test_keeps_shifts_and_drops(self):
        hints = [
            hint(A, 129, stage="fragment"),  # already the pack's binding
            hint(A, 12, stage="fragment"),  # recorded without the fragment shift: 140
            hint(A, 7, stage="fragment"),  # no texture at 7 or 135
            hint(B, 140, stage="vertex"),  # a fragment slot named under the vertex hash
            hint(B, 1, stage="vertex"),
            hint("0x00000000000000c3", 5),  # stage not in the sidecar
        ]
        out, counts = m.rebind(hints, self.SLOTS)
        self.assertEqual([(h["hash"], h["binding"]) for h in out],
                         [(A, 129), (A, 140), (B, 1), ("0x00000000000000c3", 5)])
        self.assertEqual(counts, {"kept": 2, "shifted": 1, "dropped": 2, "unknown_stage": 1})

    def test_vertex_and_compute_are_not_shifted(self):
        out, counts = m.rebind([hint(A, 1, stage="vertex"), hint(A, 1)], self.SLOTS)
        self.assertEqual(out, [])
        self.assertEqual(counts["dropped"], 2)


class CliTest(unittest.TestCase):
    def run_main(self, *argv):
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = m.main(list(argv))
        return rc, err.getvalue()

    def test_run_dirs_and_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "run1").mkdir()
            (root / "run1" / m.HINTS_NAME).write_text(json.dumps({"version": 1, "hints": [hint(A, 3)]}))
            (root / "run2").mkdir()  # no hints recorded
            loose = root / "extra.json"
            loose.write_text(json.dumps({"version": 1, "hints": [hint(B, 1, "sint"), hint(A, 3)]}))
            out = root / "merged.json"
            rc, err = self.run_main(str(root / "run1"), str(root / "run2"), str(loose), "-o", str(out))
            self.assertEqual(rc, 0)
            self.assertIn("no sample_type_hints.json", err)
            doc = json.loads(out.read_text())
            self.assertEqual(doc["version"], 1)
            self.assertEqual([(h["hash"], h["sample_type"]) for h in doc["hints"]], [(A, "uint"), (B, "sint")])

    def test_bad_document_and_no_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = root / "bad.json"
            bad.write_text(json.dumps({"version": 2, "hints": []}))
            rc, err = self.run_main(str(bad), "-o", str(root / "o.json"))
            self.assertEqual(rc, 2)
            (root / "empty").mkdir()
            rc, err = self.run_main(str(root / "empty"), "-o", str(root / "o.json"))
            self.assertEqual(rc, 2)
            self.assertFalse((root / "o.json").exists())

    def test_reflect_dedups_after_shift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hints = root / "h.json"
            hints.write_text(json.dumps({"version": 1, "hints": [hint(A, 1, stage="fragment"),
                                                                 hint(A, 129, stage="fragment")]}))
            sidecar = root / "p.reflect.json"
            sidecar.write_text(json.dumps({"schema": "playgta6-stage-reflection", "version": 3, "stages": {
                A: {"stage": "fragment", "bindings": [{"group": 0, "binding": 129, "kind": "texture"},
                                                      {"group": 0, "binding": 130, "kind": "sampler"}]}}}))
            out = root / "merged.json"
            rc, _ = self.run_main(str(hints), "--reflect", str(sidecar), "-o", str(out))
            self.assertEqual(rc, 0)
            self.assertEqual([h["binding"] for h in json.loads(out.read_text())["hints"]], [129])

    def test_empty_merge_is_valid(self):
        self.assertEqual(json.loads(m.dumps([])), {"version": 1, "hints": []})


if __name__ == "__main__":
    unittest.main()
