import gzip
import json
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import collect_warm_list as cwl  # noqa: E402

RENDER, COMPUTE, MODULE = 0, 1, 2


def warm_list(entries):
    """Synthetic PG6W browser list; entries are (kind, key, detail text, age)."""
    body = b""
    for kind, key, detail, age in entries:
        raw = detail.encode()
        body += struct.pack("<BBxxIQQ", kind, age, len(raw), key, 0) + raw
    return struct.pack("<4sIII", b"PG6W", cwl.ppl.VERSION, len(entries), 0) + body


def pipelines(*keys):
    mod = (MODULE, 0xA, "synthetic wgsl", 0)
    return warm_list([mod] + [(RENDER, k, f'{{"m":{{"$m":"{0xA:016x}"}}}}', 0) for k in keys])


def opfs_file(profile, name, data, origin="000", profile_name="Default", mtime=None):
    """Store `data` the way Chrome lays out OPFS: obfuscated file name under File System/<id>/t/00."""
    path = Path(profile) / profile_name / "File System" / origin / "t" / "00" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    if mtime is not None:
        import os

        os.utime(path, (mtime, mtime))
    return path


def pipeline_keys(data):
    return [e.key0 for e in cwl.ppl.parse_warm_list(data) if e.kind in cwl.ppl.PIPELINE_KINDS]


class CollectWarmListTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.profile = self.root / "profile"
        self.out = self.root / "out" / "warm.pg6w"

    def test_single_list_is_copied_verbatim_among_unrelated_opfs_files(self):
        saved = gzip.compress(pipelines(1, 2, 3), mtime=0)
        opfs_file(self.profile, "00000001", b'{"version":1}')
        opfs_file(self.profile, "00000002", b"PGIM" + b"\0" * 64)
        opfs_file(self.profile, "00000003", saved)
        counts = cwl.collect(self.profile, self.out)
        self.assertEqual(self.out.read_bytes(), saved)
        self.assertEqual((counts["pipelines"], counts["module"], counts["inputs"]), (3, 1, 1))

    def test_plain_uncompressed_list_is_found(self):
        raw = pipelines(7)
        opfs_file(self.profile, "00000005", raw)
        cwl.collect(self.profile, self.out)
        self.assertEqual(self.out.read_bytes(), raw)

    def test_skips_truncated_other_version_and_swap_files(self):
        good = gzip.compress(pipelines(1, 2), mtime=0)
        opfs_file(self.profile, "00000001", good[: len(good) // 2])
        opfs_file(self.profile, "00000003", pipelines(1)[:-3])
        opfs_file(self.profile, "00000004", struct.pack("<4sIII", b"PG6W", 0x101, 0, 0))
        opfs_file(self.profile, "00000005.crswap", pipelines(9))
        self.assertEqual(cwl.find_warm_lists(self.profile), [])
        with self.assertRaises(cwl.ppl.PrewarmListError):
            cwl.collect(self.profile, self.out)
        self.assertFalse(self.out.exists())

    def test_empty_list_without_pipelines_is_not_a_warm_list(self):
        opfs_file(self.profile, "00000001", warm_list([(MODULE, 1, "x", 0)]))
        self.assertEqual(cwl.find_warm_lists(self.profile), [])

    def test_union_of_several_lists_and_select_newest_largest(self):
        opfs_file(self.profile, "00000001", pipelines(1, 2), mtime=1_000)
        opfs_file(self.profile, "00000002", pipelines(2, 3, 4), origin="001", mtime=2_000)
        opfs_file(self.profile, "00000003", gzip.compress(pipelines(5), mtime=0), profile_name="Profile 1", mtime=3_000)
        counts = cwl.collect(self.profile, self.out)
        self.assertEqual(sorted(pipeline_keys(self.out.read_bytes())), [1, 2, 3, 4, 5])
        self.assertEqual((counts["inputs"], counts["duplicates"]), (3, 1))
        self.assertEqual(pipeline_keys(self.out.read_bytes())[0], 5)  # newest list first in the interleave

        cwl.collect(self.profile, self.out, "newest")
        self.assertEqual(pipeline_keys(self.out.read_bytes()), [5])
        cwl.collect(self.profile, self.out, "largest")
        self.assertEqual(pipeline_keys(self.out.read_bytes()), [2, 3, 4])

    def test_webstorage_bucket_layout_and_direct_file_system_dir(self):
        saved = pipelines(1)
        bucket = self.profile / "Default" / "WebStorage" / "7" / "FileSystem" / "000" / "t" / "00"
        bucket.mkdir(parents=True)
        (bucket / "00000001").write_bytes(saved)
        self.assertEqual(len(cwl.find_warm_lists(self.profile)), 1)
        self.assertEqual(len(cwl.find_warm_lists(self.profile / "Default" / "WebStorage" / "7" / "FileSystem")), 1)

    def test_ignores_pg6w_files_outside_file_system_dirs(self):
        stray = self.profile / "Default" / "Cache"
        stray.mkdir(parents=True)
        (stray / "f_000001").write_bytes(pipelines(1))
        self.assertEqual(cwl.find_warm_lists(self.profile), [])

    def test_profile_is_not_modified(self):
        opfs_file(self.profile, "00000001", pipelines(1, 2))
        before = sorted((p.relative_to(self.profile).as_posix(), p.stat().st_mtime_ns, p.stat().st_size) for p in self.profile.rglob("*"))
        cwl.collect(self.profile, self.out)
        after = sorted((p.relative_to(self.profile).as_posix(), p.stat().st_mtime_ns, p.stat().st_size) for p in self.profile.rglob("*"))
        self.assertEqual(before, after)

    def test_refuses_tracked_repository_path(self):
        opfs_file(self.profile, "00000001", pipelines(1))
        with self.assertRaises(cwl.ppl.PrewarmListError):
            cwl.collect(self.profile, REPO_ROOT / "tools" / "warm_list_must_not_exist.pg6w")

    def test_cli_exit_codes_and_json(self):
        opfs_file(self.profile, "00000001", pipelines(1, 2))
        out = StringIO()
        with redirect_stdout(out):
            rc = cwl.main(["--profile", str(self.profile), "--out", str(self.out), "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue())["pipelines"], 2)
        with redirect_stderr(StringIO()):
            self.assertEqual(cwl.main(["--profile", str(self.root / "missing"), "--out", str(self.out)]), 2)
            (self.root / "empty").mkdir()
            self.assertEqual(cwl.main(["--profile", str(self.root / "empty"), "--out", str(self.root / "o2.pg6w")]), 1)

    def test_save_for_run_warns_instead_of_raising(self):
        warnings = []
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertFalse(cwl.save_for_run(self.profile, self.out, warnings))
        self.assertEqual(len(warnings), 1)
        self.assertIn("--save-warm-list", warnings[0])
        opfs_file(self.profile, "00000001", pipelines(1))
        with redirect_stdout(StringIO()):
            self.assertTrue(cwl.save_for_run(self.profile, self.out, warnings))
        self.assertEqual(len(warnings), 1)


if __name__ == "__main__":
    unittest.main()
