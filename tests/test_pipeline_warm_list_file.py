import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import pipeline_warm_list_file as pwlf  # noqa: E402


class PipelineWarmListFileTests(unittest.TestCase):
    def test_record_then_replay_cycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            boot, dump, lists = root / "boot", root / "dump", root / "lists"
            boot.mkdir()
            dump.mkdir()
            lists.mkdir()
            path = pwlf.resolve_list_path(lists, Path("x/synthetic.wgsl.pack"))
            self.assertEqual(path.name, "synthetic.wgsl.pack.warm.pg6w")

            # No list yet: record only, and a stale staged list is removed.
            (boot / pwlf.STAGED_NAME).write_bytes(b"stale")
            self.assertEqual(pwlf.stage(path, boot), [("pipelineWarmExport", "1")])
            self.assertFalse((boot / pwlf.STAGED_NAME).exists())
            self.assertEqual(pwlf.collect(dump, path), 0)
            self.assertFalse(path.exists())

            (dump / pwlf.EXPORT_NAME).write_bytes(b"PG6W-synthetic")
            self.assertEqual(pwlf.collect(dump, path), 14)
            self.assertEqual(path.read_bytes(), b"PG6W-synthetic")

            # List present: staged into the boot dir and replayed from /boot/.
            query = pwlf.stage(path, boot)
            self.assertEqual(query, [("pipelineWarmUrl", pwlf.STAGED_URL), ("pipelineWarmExport", "1")])
            self.assertEqual((boot / pwlf.STAGED_NAME).read_bytes(), b"PG6W-synthetic")

    def test_explicit_file_path_is_kept(self):
        p = Path("some/list.pg6w")
        self.assertEqual(pwlf.resolve_list_path(p, None), p)


if __name__ == "__main__":
    unittest.main()
