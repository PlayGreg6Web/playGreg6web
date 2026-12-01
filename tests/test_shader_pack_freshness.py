import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import shader_pack_freshness as spf  # noqa: E402

FIX = "a" * 40
OLD = "b" * 40
NEW = "c" * 40
REQS = ((FIX, "#1 loop cap"),)


def ancestry(table):
    """An is_ancestor stand-in: table maps the pack commit to True / False / None."""
    return lambda repo, fix, commit: table.get(commit)


class FreshnessTests(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name)
        self.pack = self.d / "merged.wgsl.pack"
        self.pack.write_bytes(b"WGPK")

    def tearDown(self):
        self._t.cleanup()

    def stamp(self, head):
        Path(f"{self.pack}.stamp.json").write_text(json.dumps({"schema_version": 1, "git_head": head}), encoding="utf-8")

    def build_info(self, **doc):
        (self.d / "build-info.json").write_text(json.dumps({"schema": "playgta6-shader-pack-build-info", **doc}),
                                                encoding="utf-8")

    def check(self, table, **kw):
        return spf.check_pack(self.pack, self.d, requirements=REQS, is_ancestor=ancestry(table), **kw)

    def test_pack_from_before_the_fix_is_stale(self):
        self.stamp(OLD)
        info = self.check({OLD: False})
        self.assertEqual((info["status"], info["stale"]), ("stale", True))
        self.assertEqual(info["missing"], ["#1 loop cap"])
        self.assertEqual((info["name"], info["translator_commit"], info["commit_source"]), ("merged.wgsl.pack", OLD, "stamp"))
        self.assertNotIn(str(self.d), json.dumps(info), "no host paths in the report block")
        line = spf.warning_line(info)
        self.assertIn("WARNING", line)
        self.assertIn("--allow-stale-pack to accept", line)
        self.assertIn(OLD[:12], line)

    def test_pack_built_after_the_fix_is_fresh(self):
        self.stamp(NEW)
        info = self.check({NEW: True})
        self.assertEqual((info["status"], info["stale"]), ("fresh", False))
        self.assertIsNone(spf.warning_line(info))

    def test_every_requirement_must_hold(self):
        self.stamp(OLD)
        calls = []

        def partial(repo, fix, commit):
            calls.append(fix)
            return fix == FIX

        reqs = ((FIX, "first"), ("d" * 40, "second"))
        info = spf.check_pack(self.pack, self.d, requirements=reqs, is_ancestor=partial)
        self.assertEqual(calls, [FIX, "d" * 40])
        self.assertEqual((info["stale"], info["missing"]), (True, ["second"]))

    def test_allow_stale_is_recorded_and_changes_the_warning(self):
        self.stamp(OLD)
        info = self.check({OLD: False}, allow_stale=True)
        self.assertTrue(info["stale"])
        self.assertTrue(info["allow_stale"])
        self.assertIn("accepted", spf.warning_line(info))

    def test_no_stamp_is_unknown_not_stale(self):
        info = self.check({})
        self.assertEqual((info["status"], info["stale"]), ("unknown", False))
        self.assertIn("cannot tell", spf.warning_line(info))

    def test_commit_missing_from_the_checkout_is_unknown_not_stale(self):
        self.stamp(OLD)
        info = self.check({OLD: None})
        self.assertEqual((info["status"], info["stale"]), ("unknown", False))

    def test_garbage_stamp_is_unknown(self):
        self.stamp("not-a-sha")
        self.assertEqual(self.check({})["status"], "unknown")
        Path(f"{self.pack}.stamp.json").write_text("{broken", encoding="utf-8")
        self.assertEqual(self.check({})["status"], "unknown")

    def test_build_info_commit_is_the_fallback(self):
        self.build_info(commit=OLD, final="H:\\somewhere\\merged.wgsl.pack")
        info = self.check({OLD: False})
        self.assertEqual((info["status"], info["commit_source"]), ("stale", "build-info"))

    def test_build_info_of_another_pack_is_ignored(self):
        self.build_info(commit=OLD, final="/x/other.wgsl.pack")
        self.assertEqual(self.check({OLD: False})["status"], "unknown")

    def test_stamp_wins_over_build_info(self):
        self.stamp(NEW)
        self.build_info(commit=OLD)
        self.assertEqual(self.check({NEW: True, OLD: False})["status"], "fresh")

    def test_required_fixes_are_full_shas(self):
        for sha, label in spf.REQUIRED_FIXES:
            self.assertRegex(sha, r"^[0-9a-f]{40}$")
            self.assertTrue(label)


class GitAncestryTests(unittest.TestCase):
    def test_real_repo_ancestry(self):
        with tempfile.TemporaryDirectory() as t:
            repo = Path(t)

            def git(*a):
                return subprocess.run(["git", "-C", t, "-c", "user.name=t", "-c", "user.email=t@t", *a],
                                      capture_output=True, text=True, check=True).stdout.strip()

            git("init", "-q")
            (repo / "f").write_text("1")
            git("add", "f")
            git("commit", "-q", "-m", "one")
            first = git("rev-parse", "HEAD")
            (repo / "f").write_text("2")
            git("commit", "-q", "-am", "two")
            second = git("rev-parse", "HEAD")
            self.assertTrue(spf.git_is_ancestor(repo, first, second))
            self.assertFalse(spf.git_is_ancestor(repo, second, first))
            self.assertIsNone(spf.git_is_ancestor(repo, first, "e" * 40))
            pack = repo / "p.wgsl.pack"
            pack.write_bytes(b"x")
            stamp = Path(f"{pack}.stamp.json")
            stamp.write_text(json.dumps({"git_head": first}), encoding="utf-8")
            self.assertTrue(spf.check_pack(pack, repo, requirements=((second, "needs two"),))["stale"])
            stamp.write_text(json.dumps({"git_head": second}), encoding="utf-8")
            self.assertEqual(spf.check_pack(pack, repo, requirements=((second, "needs two"),))["status"], "fresh")


if __name__ == "__main__":
    unittest.main()
