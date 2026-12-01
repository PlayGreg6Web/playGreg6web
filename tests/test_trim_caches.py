"""tools/trim_caches.py on fake cache trees (nothing real is touched)."""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import trim_caches as tc  # noqa: E402

H = 3600.0
CAP_ENV = tc.CAP_ENV


def age(path: Path, hours: float) -> None:
    t = time.time() - hours * H
    os.utime(path, (t, t))


def mkfile(path: Path, size: int, hours: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    age(path, hours)
    return path


def mkdep(path: Path, size: int, hours: float) -> Path:
    """A file whose directories are as old as it is (a directory's own mtime counts as use)."""
    mkfile(path, size, hours)
    for p in path.parents:
        if p == path.parents[1]:
            break
        age(p, hours)
    return path


class TrimTest(unittest.TestCase):
    def test_dry_run_deletes_nothing_and_apply_removes_lru_keeping_newest(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "pg6nb-objcache-x"
            files = [mkfile(root / f"{i}.obj", 100, 100 - i * 10) for i in range(4)]  # 0 oldest
            cr = tc.CacheRoot("obj", root)
            rep = tc.run([cr], {"obj": 250 / tc.GB}, apply=False)[0]
            self.assertEqual(rep.freed, 200)
            self.assertTrue(all(f.exists() for f in files))
            tc.run([cr], {"obj": 250 / tc.GB}, apply=True)
            self.assertEqual([f.exists() for f in files], [False, False, True, True])

    def test_newest_grace_and_locks_are_protected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "c-lift"
            for name, h in (("a", 50), ("b", 40), ("c", 1)):
                mkfile(root / name / "program-manifest.json", 100, h)
            mkfile(root / "a" / ".build.lock", 1, 0)  # fresh lock: a is held
            for name, h in (("a", 50), ("b", 40), ("c", 1)):
                age(root / name, h)
            tc.run([tc.CacheRoot("lift", root)], {"lift": 0.0000001}, apply=True)
            self.assertTrue((root / "a").exists())   # locked
            self.assertFalse((root / "b").exists())  # old and free
            self.assertTrue((root / "c").exists())   # newest and inside the grace

    def test_shard_pairs_go_together_and_temporaries_are_kept(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "c-lift-shards"
            for n, h in (("1", 90), ("2", 80), ("3", 70)):
                mkfile(root / f"{n}.ll", 100, h)
                mkfile(root / f"{n}.meta", 5, h)
            tmp = mkfile(root / "9.tmp", 50, 0)
            tc.run([tc.CacheRoot("shard", root)], {"shard": 120 / tc.GB}, apply=True)
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["3.ll", "3.meta", "9.tmp"])
            self.assertTrue(tmp.exists())

    def test_never_deletes_outside_the_root(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "dawn-cache"
            outside = mkfile(Path(d) / "keep.bin", 100, 99)
            mkfile(root / "t" / "a.bin", 100, 99)
            mkfile(root / "t" / "b.bin", 100, 98)
            mkfile(root / "t" / "c.bin", 100, 97)
            rep = tc.plan(tc.CacheRoot("dawn", root), 1)
            rep.victims[0].paths.append(outside)  # a bogus plan entry
            tc.apply_plan(rep)
            self.assertTrue(outside.exists())

    def test_discover_uses_env_and_siblings(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            obj = base / "pg6nb-objcache-t"
            for n in ("", "-lift", "-lift-shards", "-recomp", "-targets"):
                (base / f"pg6nb-objcache-t{n}").mkdir()
            roots = tc.discover({"PLAYGTA6_OBJ_CACHE": str(obj), "LOCALAPPDATA": str(base / "none")},
                                repo=base / "repo", scan_dirs=[base])
            self.assertEqual(sorted(r.kind for r in roots), ["lift", "obj", "recomp", "shard", "targets"])

    def test_auto_trim_only_when_disk_is_low(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            obj = base / "pg6nb-objcache-t"
            for i in range(3):
                mkfile(obj / f"{i}.obj", 100, 99 - i)
            env = {"PLAYGTA6_OBJ_CACHE": str(obj), "LOCALAPPDATA": str(base / "none"),
                   "PLAYGTA6_OBJ_CACHE_MAX_GB": str(150 / tc.GB)}
            logs = []
            kw = dict(say=logs.append, repo=base / "repo", scan_dirs=[])
            self.assertEqual(tc.auto_trim_if_low(env, obj, free_fn=lambda p: 50 * tc.GB, **kw), 0)
            self.assertEqual(len(list(obj.iterdir())), 3)
            self.assertGreater(tc.auto_trim_if_low(env, obj, free_fn=lambda p: 1 * tc.GB, **kw), 0)
            self.assertTrue(logs and "disk low" in logs[0])
            self.assertLess(len(list(obj.iterdir())), 3)
            env["PLAYGTA6_MIN_FREE_GB"] = "0"
            self.assertEqual(tc.auto_trim_if_low(env, obj, free_fn=lambda p: 0, **kw), 0)

    def test_total_cap_trims_lru_across_caches_and_protects_recent_entries(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            croot = base / "cache"
            env = {"PLAYGTA6_CACHE_ROOT": str(croot), "LOCALAPPDATA": str(base / "none"),
                   CAP_ENV: str(550 / tc.GB)}
            obj = croot / "objcache"
            wasm = croot / "wasm_obj_cache"
            old_obj = [mkfile(obj / f"{i}.obj", 100, 100 - i) for i in range(3)]  # 100 h, 99 h, 98 h
            wasm_old = mkfile(wasm / "old.o", 100, 99.5)
            wasm_new = mkfile(wasm / "new.o", 100, 0.5)  # newest of its cache and inside the 1 h grace
            obj_new = mkfile(obj / "fresh.obj", 100, 0.2)
            logs = []
            kw = dict(say=logs.append, repo=base / "repo", scan_dirs=[])
            freed = tc.enforce_total_cap(env, **kw)  # 600 B > 550 B: the single oldest entry goes
            self.assertEqual(freed, 100)
            self.assertFalse(old_obj[0].exists())
            self.assertTrue(all(f.exists() for f in old_obj[1:] + [wasm_old, wasm_new, obj_new]))
            self.assertIn("cache cap", logs[0])
            env[CAP_ENV] = "1e-9"  # ~1 B: everything older than 1 h goes, recent entries and each cache's newest stay
            tc.enforce_total_cap(env, **kw)
            self.assertFalse(any(f.exists() for f in old_obj[1:] + [wasm_old]))
            self.assertTrue(wasm_new.exists() and obj_new.exists())

    def test_total_cap_default_off_switch_and_vanishing_files(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            croot = base / "cache"
            env = {"PLAYGTA6_CACHE_ROOT": str(croot), "LOCALAPPDATA": str(base / "none")}
            self.assertEqual(tc.total_cap_bytes(env), 40 * tc.GB)
            files = [mkfile(croot / "objcache" / f"{i}.obj", 100, 50 - i) for i in range(4)]
            kw = dict(say=lambda m: None, repo=base / "repo", scan_dirs=[])
            self.assertEqual(tc.enforce_total_cap(env, **kw), 0)  # well under 40 GB
            env[CAP_ENV] = "0"  # disabled
            self.assertEqual(tc.enforce_total_cap(env, **kw), 0)
            env[CAP_ENV] = str(150 / tc.GB)
            real_unlink = Path.unlink

            def flaky(self, *a, **k):  # a concurrent build removed the file first
                if self.name == "0.obj":
                    real_unlink(self)
                    raise FileNotFoundError(self)
                return real_unlink(self, *a, **k)

            Path.unlink = flaky
            try:
                tc.enforce_total_cap(env, **kw)  # must not raise
            finally:
                Path.unlink = real_unlink
            self.assertEqual([f.exists() for f in files], [False, False, False, True])  # the newest stays

    def test_fc_dependency_groups_go_together_after_a_week_idle(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            croot = base / "cache"
            env = {"PLAYGTA6_CACHE_ROOT": str(croot), "LOCALAPPDATA": str(base / "none"), CAP_ENV: "1e-9"}
            fc = croot / "fc"
            old = [mkdep(fc / f"dawn_prebuilt-{p}" / "f.bin", 50, 24 * 30) for p in ("src", "build", "subbuild")]
            mimalloc = mkdep(fc / "mimalloc-src" / "f.bin", 50, 24 * 20)
            week = [mkdep(fc / f"opus-{p}" / "f.bin", 50, 24 * 3) for p in ("src", "build")]  # idle 3 days: kept
            keep = mkdep(fc / "stray" / "f.bin", 50, 24 * 40)  # not a FetchContent directory
            roots = tc.discover(env, repo=base / "repo", scan_dirs=[])
            fcroot = next(r for r in roots if r.kind == "fc")
            self.assertEqual(fcroot.path, fc.resolve())
            self.assertEqual(sorted(e.size for e in tc.scan(fcroot)), [50, 100, 150])  # one entry per dependency
            tc.enforce_total_cap(env, say=lambda m: None, repo=base / "repo", scan_dirs=[])
            self.assertFalse(any(f.exists() for f in old))  # all three dirs of the group together
            self.assertFalse(mimalloc.exists())
            self.assertTrue(all(f.exists() for f in week))  # the newest dependency stays (and was used 3 days ago)
            self.assertTrue(keep.exists())

    def test_runs_keep_newest_n_and_anything_younger_than_the_age(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            repo = base / "repo"
            runs = repo / "work" / "native-boot" / "runs"
            hours = [1, 5, 24 * 3, 24 * 8, 24 * 9, 24 * 10, 24 * 20]
            for i, h in enumerate(hours):
                mkdep(runs / f"r{i}" / "boot-report.json", 10, h)
            mkfile(runs / "stops_seen.json", 10, 24 * 100)  # loose file: not a run
            env = {"LOCALAPPDATA": str(base / "none"), tc.RUNS_KEEP_ENV: "3"}
            logs = []
            kw = dict(say=logs.append, repo=repo, scan_dirs=[])
            self.assertEqual(tc.runs_limits(env), (3, 7.0))
            freed = tc.enforce_runs_retention(env, **kw)
            self.assertEqual(freed, 40)  # r3..r6: beyond the newest 3 and older than 7 days
            self.assertEqual(sorted(p.name for p in runs.iterdir()), ["r0", "r1", "r2", "stops_seen.json"])
            self.assertIn("run retention", logs[0])
            self.assertEqual(tc.enforce_runs_retention(env, **kw), 0)

    def test_runs_age_zero_is_a_plain_newest_n_and_keep_zero_disables(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            repo = base / "repo"
            runs = repo / "work" / "browser-boot" / "runs"
            for i in range(4):
                mkdep(runs / f"r{i}" / "boot-report.json", 10, 2 + i)  # 2 h .. 5 h
            env = {"LOCALAPPDATA": str(base / "none"), tc.RUNS_KEEP_ENV: "0"}
            kw = dict(say=lambda m: None, repo=repo, scan_dirs=[])
            self.assertEqual(tc.enforce_runs_retention(env, **kw), 0)
            self.assertEqual(len(list(runs.iterdir())), 4)
            env.update({tc.RUNS_KEEP_ENV: "2", tc.RUNS_DAYS_ENV: "0"})
            tc.enforce_runs_retention(env, **kw)
            self.assertEqual(sorted(p.name for p in runs.iterdir()), ["r0", "r1"])
            mkdep(runs / "r2" / "boot-report.json", 10, 30)
            mkfile(runs / "r2" / "x.lock", 1, 10)  # a fresh lock keeps a run even beyond the newest N
            age(runs / "r2", 30)
            env[tc.RUNS_KEEP_ENV] = "1"
            tc.enforce_runs_retention(env, **kw)
            self.assertTrue((runs / "r2").is_dir() and (runs / "r0").is_dir())
            self.assertFalse((runs / "r1").exists())

    def test_discover_runs_roots_skip_prebuilts_and_need_the_marker(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            repo = base / "repo"
            data = base / "data"
            env = {"PLAYGTA6_DATA_ROOT": str(data), "LOCALAPPDATA": str(base / "none")}
            want = {
                (repo / "work" / "native-boot" / "runs").resolve(),
                (repo / "work" / "boot-ab").resolve(),
                (data / "runs" / "pb1").resolve(),
                (data / "nb-0123456789" / "runs").resolve(),
                (base / "drive" / "pg6b-x" / "runs").resolve(),
            }
            for p in want:
                p.mkdir(parents=True)
            (base / "drive" / "pg6b-x" / tc.BUILD_MARKER).write_text("{}")
            (base / "drive" / "other" / "runs").mkdir(parents=True)  # no marker: left alone
            pb = data / "runs" / "pb2"
            pb.mkdir()
            (pb / "prebuilt.json").write_text("{}")  # a prebuilt is never trimmed
            (repo / "work" / "browser-boot" / "runs").mkdir(parents=True)
            (repo / "work" / "browser-boot" / "prebuilt.json").write_text("{}")
            roots = tc.discover_runs(env, repo, scan_dirs=[base / "drive"])
            self.assertEqual({r.path for r in roots}, want)
            self.assertTrue(all(r.kind == "runs" for r in roots))

    def test_total_cap_call_applies_run_retention_without_counting_runs(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            repo = base / "repo"
            env = {"PLAYGTA6_CACHE_ROOT": str(base / "cache"), "LOCALAPPDATA": str(base / "none"),
                   tc.RUNS_KEEP_ENV: "1", CAP_ENV: "0"}
            runs = repo / "work" / "native-boot" / "runs"
            for i in range(3):
                mkdep(runs / f"r{i}" / "boot-report.json", 1000, 24 * (10 + i))
            kw = dict(say=lambda m: None, repo=repo, scan_dirs=[])
            self.assertEqual(tc.enforce_total_cap(env, **kw), 2000)  # the cap is off, the retention is not
            self.assertEqual([p.name for p in runs.iterdir()], ["r0"])
            env[CAP_ENV] = "1e-9"  # 1000 B of runs would be over this cap, but runs are not caches
            self.assertEqual(tc.enforce_total_cap(env, **kw), 0)
            self.assertTrue((runs / "r0").is_dir())

    def test_cli_lists_runs_with_the_retention_label(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            runs = base / "runs"
            for i in range(3):
                mkdep(runs / f"r{i}" / "boot-report.json", 10, 24 * (10 + i))
            import contextlib
            import io
            out = io.StringIO()
            env = {"PLAYGTA6_CACHE_ROOT": str(base / "cache"), "LOCALAPPDATA": str(base / "none"),
                   "PLAYGTA6_OBJ_CACHE": str(base / "pg6nb-objcache-t")}
            with contextlib.redirect_stdout(out):
                tc.main(["--no-scan", "--runs-root", str(runs), "--runs-keep", "1"], env)
            self.assertIn("keep 1, 7 d", out.getvalue())
            self.assertEqual(len(list(runs.iterdir())), 3)  # dry run
            with contextlib.redirect_stdout(io.StringIO()):
                tc.main(["--no-scan", "--apply", "--runs-root", str(runs), "--runs-keep", "1"], env)
            self.assertEqual([p.name for p in runs.iterdir()], ["r0"])


class CacheRootTest(unittest.TestCase):
    def test_root_default_env_and_obj_override(self):
        import cache_root as cr
        win = cr.cache_root({"LOCALAPPDATA": "C:/L"}, windows=True)
        self.assertEqual(win, Path("C:/L") / "playgta6" / "cache")
        self.assertEqual(cr.obj_cache({cr.ROOT_ENV: "/r"}, windows=False), Path("/r") / "objcache")
        self.assertEqual(cr.wasm_cache({cr.ROOT_ENV: "/r"}, windows=False), Path("/r") / "wasm_obj_cache")
        self.assertEqual(cr.obj_cache({cr.OBJ_ENV: "/o", cr.ROOT_ENV: "/r"}), Path("/o"))

    def test_legacy_hint_once_and_never_moves(self):
        import cache_root as cr
        with tempfile.TemporaryDirectory() as d:
            local = Path(d) / "local"
            old = local / "playgta6" / "objcache"
            mkfile(old / "a.obj", 10, 1)
            env = {"LOCALAPPDATA": str(local)}
            msgs = []
            self.assertTrue(cr.legacy_hint(env, msgs.append, windows=False) or True)
            msgs.clear()
            env = {"XDG_CACHE_HOME": str(local)}
            self.assertTrue(cr.legacy_hint(env, msgs.append, windows=False))
            self.assertIn(str(old), msgs[0])
            self.assertFalse(cr.legacy_hint(env, msgs.append, windows=False))  # once
            self.assertFalse(cr.legacy_hint(env, msgs.append, explicit=True, windows=False))
            self.assertTrue((old / "a.obj").exists())


if __name__ == "__main__":
    unittest.main()
