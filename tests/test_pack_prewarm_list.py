import gzip
import struct
import tempfile
import unittest
from pathlib import Path

from tools import pack_prewarm_list as ppl


def synthetic_list(kinds, version=ppl.VERSION):
    """PG6W browser list with synthetic keys / details (layout of web/workers/pipeline_warm_list.js)."""
    body = b""
    for i, kind in enumerate(kinds):
        detail = f'{{"synthetic":{i}}}'.encode()
        body += struct.pack("<BBxxIQQ", kind, 0, len(detail), 0x1000 + i, 0) + detail
    return struct.pack("<4sIII", b"PG6W", version, len(kinds), 0) + body


class PackPrewarmListTests(unittest.TestCase):
    def test_writes_gzipped_sidecar_next_to_pack_in_list_order(self):
        raw = synthetic_list([2, 2, 3, 4, 0, 1, 0])
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "saved.pg6w"
            src.write_bytes(raw)
            pack = Path(tmp) / "merged.wgsl.pack"
            pack.write_bytes(b"WGPK")
            self.assertEqual(ppl.main([str(src), "--pack", str(pack)]), 0)
            out = Path(str(pack) + ".prewarm.pg6w")
            data = out.read_bytes()
            self.assertEqual(data[:2], b"\x1f\x8b")
            self.assertEqual(gzip.decompress(data), raw)
            counts = ppl.summarize_warm_list(data)
            self.assertEqual((counts["pipelines"], counts["render"], counts["module"]), (3, 2, 2))

    def test_rejects_native_lists_truncation_and_empty_lists(self):
        with self.assertRaisesRegex(ppl.PrewarmListError, "unsupported version"):
            ppl.summarize_warm_list(synthetic_list([0], version=2))
        with self.assertRaisesRegex(ppl.PrewarmListError, "truncated|bad entry"):
            ppl.summarize_warm_list(synthetic_list([0, 1])[:-5])
        with self.assertRaisesRegex(ppl.PrewarmListError, "bad entry"):
            ppl.summarize_warm_list(synthetic_list([9]))
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "modules_only.pg6w"
            src.write_bytes(synthetic_list([2, 3]))
            self.assertEqual(ppl.main([str(src), "--out", str(Path(tmp) / "x.pg6w")]), 1)

    def test_refuses_tracked_repository_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "saved.pg6w"
            src.write_bytes(synthetic_list([0]))
            out = ppl.REPO_ROOT / "tools" / "never_written.prewarm.pg6w"
            self.assertEqual(ppl.main([str(src), "--out", str(out)]), 1)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
