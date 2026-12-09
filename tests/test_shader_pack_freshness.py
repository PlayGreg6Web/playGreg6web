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

    def test_delta_merged_pack_and_parts_fallback_without_false_warnings(self):
        parts_dir = self.d / "parts"
        parts_dir.mkdir()
        part_pack = parts_dir / "std.wgsl.pack"
        part_pack.write_bytes(b"WGPK")
        other_part = parts_dir / "other.wgsl.pack"
        other_part.write_bytes(b"WGPK")

        self.build_info(
            status="done",
            commit=NEW,
            flags={"delta_pack": True, "prefer_first": True},
            merge_with=[{"path": "H:\\old\\base.wgsl.pack", "bytes": 1_500_000_000}],
            pack=str(part_pack),
            merged=str(self.pack),
            final=str(self.pack),
        )

        # Merged delta pack via build-info fallback -> fresh, no warning.
        info = self.check({NEW: True})
        self.assertEqual((info["status"], info["stale"], info["commit_source"]), ("fresh", False, "build-info"))
        self.assertIsNone(spf.warning_line(info))

        # Delta part under parts/std.wgsl.pack resolves via parent build-info.json -> fresh.
        part_info = spf.check_pack(part_pack, self.d, requirements=REQS, is_ancestor=ancestry({NEW: True}))
        self.assertEqual((part_info["status"], part_info["stale"], part_info["commit_source"]), ("fresh", False, "build-info"))
        self.assertIsNone(spf.warning_line(part_info))

        # Unrelated file under parts/ does not inherit parent build-info.json.
        other_info = spf.check_pack(other_part, self.d, requirements=REQS, is_ancestor=ancestry({NEW: True}))
        self.assertEqual((other_info["status"], other_info["stale"]), ("unknown", False))

    def test_merged_pack_is_stale_when_an_inherited_source_lacks_a_fix(self):
        Path(f"{self.pack}.stamp.json").write_text(
            json.dumps({"schema_version": 1, "git_head": NEW, "source_git_heads": [NEW, OLD]}), encoding="utf-8")
        info = self.check({NEW: True, OLD: False})
        self.assertEqual((info["status"], info["stale"], info["missing"]), ("stale", True, ["#1 loop cap"]))
        self.assertEqual((info["translator_commit"], info["source_commits"], info["stale_commit"]), (NEW, [OLD], OLD))
        line = spf.warning_line(info)
        self.assertIn("holds entries built by translator " + OLD[:12], line)

    def test_merged_pack_with_current_sources_is_fresh(self):
        Path(f"{self.pack}.stamp.json").write_text(
            json.dumps({"schema_version": 1, "git_head": NEW, "source_git_heads": [OLD]}), encoding="utf-8")
        self.assertEqual(self.check({NEW: True, OLD: True})["status"], "fresh")
        # A source commit this checkout lacks makes the verdict unknown, not stale.
        self.assertEqual(self.check({NEW: True, OLD: None})["status"], "unknown")

    def test_stamp_without_git_head_falls_back_to_build_info(self):
        Path(f"{self.pack}.stamp.json").write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
        self.build_info(commit=NEW, final=str(self.pack))
        info = self.check({NEW: True})
        self.assertEqual((info["status"], info["commit_source"]), ("fresh", "build-info"))


class GitAncestryTests(unittest.TestCase):
    def test_current_repo_head_satisfies_required_fixes(self):
        head = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        is_shallow = (
            subprocess.run(
                ["git", "-C", str(REPO_ROOT), "rev-parse", "--is-shallow-repository"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            == "true"
        )
        all_fixes_present = all(
            subprocess.run(
                ["git", "-C", str(REPO_ROOT), "cat-file", "-e", f"{sha}^{{commit}}"],
                capture_output=True,
            ).returncode
            == 0
            for sha, _ in spf.REQUIRED_FIXES
        )
        with tempfile.TemporaryDirectory() as t:
            pack = Path(t) / "merged.wgsl.pack"
            pack.write_bytes(b"WGPK")
            Path(f"{pack}.stamp.json").write_text(json.dumps({"schema_version": 1, "git_head": head}), encoding="utf-8")
            info = spf.check_pack(pack, REPO_ROOT)
            self.assertFalse(info["stale"])
            self.assertEqual(info["missing"], [])
            if is_shallow and not all_fixes_present:
                self.assertEqual(info["status"], "unknown")
                line = spf.warning_line(info)
                self.assertIsNotNone(line)
                self.assertNotIn("WARNING", line)
            else:
                self.assertEqual(info["status"], "fresh")
                self.assertIsNone(spf.warning_line(info))

    def test_shallow_clone_reports_unknown_not_stale(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            origin = root / "origin"
            shallow = root / "shallow"
            origin.mkdir()

            def git(repo: Path, *a: str) -> str:
                return subprocess.run(
                    ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.strip()

            git(origin, "init", "-q")
            (origin / "f").write_text("1", encoding="utf-8")
            git(origin, "add", "f")
            git(origin, "commit", "-q", "-m", "one")
            first = git(origin, "rev-parse", "HEAD")
            (origin / "f").write_text("2", encoding="utf-8")
            git(origin, "commit", "-q", "-am", "two")
            second = git(origin, "rev-parse", "HEAD")

            subprocess.run(
                ["git", "clone", "-q", "--depth", "1", "--no-local", str(origin), str(shallow)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(git(shallow, "rev-parse", "--is-shallow-repository"), "true")
            self.assertIsNone(spf.git_is_ancestor(shallow, first, second))

            pack = root / "merged.wgsl.pack"
            pack.write_bytes(b"WGPK")
            Path(f"{pack}.stamp.json").write_text(json.dumps({"git_head": second}), encoding="utf-8")
            info = spf.check_pack(pack, shallow, requirements=((first, "#1 historical fix"),))
            self.assertEqual((info["status"], info["stale"], info["missing"]), ("unknown", False, []))
            line = spf.warning_line(info)
            self.assertIsNotNone(line)
            self.assertNotIn("WARNING", line)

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
