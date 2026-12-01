"""PLAYGTA6_DATA_ROOT / --data-root: every per-user default location moves under one root, unset changes nothing."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import boot_lock  # noqa: E402
import build_guard  # noqa: E402
import build_native_boot as nb  # noqa: E402
import cache_root  # noqa: E402
import data_root  # noqa: E402
import lift_cache  # noqa: E402
import native_replay_compare as nrc  # noqa: E402
import prebuilt_dawn  # noqa: E402
import prebuilt_guard  # noqa: E402
import run_native_boot as rnb  # noqa: E402
import saves  # noqa: E402

ROOT = "/data/pg6"
ENV = {data_root.ENV: ROOT, "LOCALAPPDATA": "C:/L"}


class DataRootModule(unittest.TestCase):
    def test_unset_or_blank_is_none(self):
        self.assertIsNone(data_root.data_root({}))
        self.assertIsNone(data_root.data_root({data_root.ENV: "  "}))
        self.assertIsNone(data_root.data_subdir("saves", {}))

    def test_subdir_under_root(self):
        self.assertEqual(data_root.data_subdir("saves", {data_root.ENV: f" {ROOT} "}), Path(ROOT) / "saves")

    def test_apply_arg_exports_absolute_path(self):
        env = {}
        data_root.apply_data_root_arg(None, env)
        data_root.apply_data_root_arg("", env)
        self.assertEqual(env, {})
        data_root.apply_data_root_arg(ROOT, env)
        self.assertEqual(Path(env[data_root.ENV]), Path(ROOT).absolute())

    def test_parsers_accept_data_root(self):
        self.assertEqual(rnb.build_arg_parser().parse_args(["--data-root", ROOT]).data_root, Path(ROOT))


class PythonDefaults(unittest.TestCase):
    def test_object_cache_lives_under_the_cache_folder(self):
        self.assertEqual(nb.default_cache_dir(ENV, windows=True), Path(ROOT) / "cache" / "objcache")
        self.assertEqual(nb.default_cache_dir({data_root.ENV: ROOT}, windows=False), Path(ROOT) / "cache" / "objcache")
        self.assertEqual(cache_root.wasm_cache(ENV, windows=True), Path(ROOT) / "cache" / "wasm_obj_cache")

    def test_cache_root_override_wins_over_data_root(self):
        env = dict(ENV, **{cache_root.ROOT_ENV: "/fast/cache"})
        self.assertEqual(cache_root.cache_root(env, windows=True), Path("/fast/cache"))
        self.assertEqual(nb.default_cache_dir(env, windows=True), Path("/fast/cache") / "objcache")

    def test_unset_keeps_defaults(self):
        self.assertEqual(nb.default_cache_dir({"LOCALAPPDATA": "C:/L"}, windows=True),
                         Path("C:/L") / "playgta6" / "cache" / "objcache")
        self.assertEqual(boot_lock.lock_dir({"LOCALAPPDATA": "C:/L"}), Path("C:/L") / "playgta6")
        self.assertEqual(prebuilt_dawn.default_fetch_dir({"LOCALAPPDATA": "C:/L"}),
                         Path("C:/L") / "playgta6" / "winsdk-26100")
        self.assertEqual(rnb.default_save_root({"LOCALAPPDATA": "C:/L"}), Path("C:/L") / "playgta6" / "saves")
        self.assertEqual(rnb.default_recordings_dir({"LOCALAPPDATA": "C:/L"}), Path("C:/L") / "playgta6" / "recordings")

    def test_individual_overrides_win(self):
        env = dict(ENV, **{nb.CACHE_ENV: "/elsewhere", rnb.SAVE_DIR_ENV: "/my-saves"})
        self.assertEqual(nb.default_cache_dir(env, windows=True), Path("/elsewhere"))
        self.assertEqual(rnb.default_save_root(env), Path("/my-saves"))

    def test_derived_caches_stay_beside_the_object_cache(self):
        obj = Path(ROOT).resolve() / "cache" / "objcache"
        self.assertEqual(lift_cache.lift_cache_dir(None, ENV), obj.with_name("objcache-lift"))
        self.assertEqual(build_guard.recomp_cache_dir(None, ENV), obj.with_name("objcache-recomp"))
        self.assertEqual(nrc.cache_root(ENV), Path(ROOT) / "cache" / "native-exec")

    def test_locks_runs_and_winsdk_follow_the_root(self):
        self.assertEqual(boot_lock.lock_dir(ENV), Path(ROOT))
        self.assertEqual(boot_lock.lock_dir(dict(ENV, PG6_BOOT_LOCK_DIR="/lock")), Path("/lock"))
        self.assertEqual(prebuilt_dawn.default_fetch_dir(ENV), Path(ROOT) / "winsdk-26100")
        self.assertEqual(prebuilt_guard.runs_root(Path("/x/prebuilt"), ENV), Path(ROOT) / "runs" / "prebuilt")

    def test_saves_recordings_and_fresh_setup(self):
        self.assertEqual(rnb.default_save_root(ENV), Path(ROOT) / "saves")
        self.assertEqual(rnb.default_recordings_dir(ENV), Path(ROOT) / "recordings")
        self.assertEqual(rnb.play_save_dir(False, None, ENV, "t"), Path(ROOT) / "saves")
        self.assertEqual(rnb.play_save_dir(True, None, ENV, "t"), Path(ROOT) / "fresh-t")

    def test_short_build_dir_goes_under_root(self):
        repo = Path("H:/" + "/".join(["deep"] * 30))
        d, note = rnb.choose_build_dir(repo, None, ENV, windows=True)
        self.assertEqual(d.parent, Path(ROOT))
        self.assertTrue(d.name.startswith("nb-"))
        self.assertIn(str(d), note)
        plain, _ = rnb.choose_build_dir(repo, None, {"LOCALAPPDATA": "C:/L"}, windows=True)
        self.assertEqual(plain.name, d.name)

    def test_saves_tool_default_root(self):
        old = os.environ.get(data_root.ENV)
        os.environ[data_root.ENV] = ROOT
        try:
            self.assertEqual(Path(saves.default_root()), Path(ROOT) / "saves")
        finally:
            if old is None:
                os.environ.pop(data_root.ENV, None)
            else:
                os.environ[data_root.ENV] = old


POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")


@unittest.skipUnless(os.name == "nt" and POWERSHELL, "PowerShell helper scripts need Windows PowerShell")
class PowerShellHelpers(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def ps(self, command, env=None):
        e = {k: v for k, v in os.environ.items() if k != data_root.ENV}
        e.update(env or {})
        return subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-Command", command],
                              capture_output=True, text=True, env=e, timeout=120)

    def test_get_dir_helper(self):
        lib = REPO_ROOT / "tools" / "data_root.ps1"
        rooted = self.ps(f". '{lib}'; Get-Pg6DataDir 'prebuilt'", {data_root.ENV: str(self.base)})
        self.assertEqual(rooted.stdout.strip(), str(self.base / "prebuilt"))
        plain = self.ps(f". '{lib}'; Get-Pg6DataDir 'prebuilt'", {"LOCALAPPDATA": str(self.base)})
        self.assertEqual(plain.stdout.strip(), str(self.base / "playgta6" / "prebuilt"))
        flag = self.ps(f". '{lib}'; Set-Pg6DataRoot '{self.base}'; $env:PLAYGTA6_DATA_ROOT")
        self.assertEqual(flag.stdout.strip(), str(self.base))

    def move(self, *args, env=None):
        script = REPO_ROOT / "tools" / "move_data_root.ps1"
        # Never depend on a game the machine may be running right now: the process list is overridable.
        busy = [a for a in args if a.startswith("-BusyProcessNames")] or ["-BusyProcessNames pg6_no_such_process"]
        args = [a for a in args if not a.startswith("-BusyProcessNames")] + busy
        return self.ps(f"& '{script}' " + " ".join(args) + "; exit $LASTEXITCODE", env)

    def make_source(self):
        src = self.base / "src"
        (src / "saves").mkdir(parents=True)
        (src / "saves" / "slot").write_bytes(b"x" * 10)
        (src / "objcache").mkdir()
        (src / "objcache" / "a.obj").write_bytes(b"y" * 10)
        (src / "nb-0123456789").mkdir()
        (src / "nb-0123456789" / "CMakeCache.txt").write_text("c")
        return src

    def test_dry_run_changes_nothing(self):
        src = self.make_source()
        dst = self.base / "dst"
        r = self.move(f"-From '{src}'", f"-To '{dst}'", "-DryRun")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("dry run", r.stdout)
        self.assertTrue((src / "saves" / "slot").is_file())
        self.assertFalse((dst / "saves").exists())

    def test_move_keeps_build_dirs_and_prints_variable(self):
        src = self.make_source()
        dst = self.base / "dst"
        r = self.move(f"-From '{src}'", f"-To '{dst}'")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual((dst / "saves" / "slot").read_bytes(), b"x" * 10)
        self.assertEqual((dst / "objcache" / "a.obj").read_bytes(), b"y" * 10)
        self.assertFalse((src / "saves").exists())
        self.assertTrue((src / "nb-0123456789" / "CMakeCache.txt").is_file())
        self.assertFalse((dst / "nb-0123456789").exists())
        self.assertIn(f'PLAYGTA6_DATA_ROOT "{dst}"', r.stdout)
        self.assertNotIn(data_root.ENV, os.environ)

    def test_refuses_non_empty_and_nested_targets(self):
        src = self.make_source()
        dst = self.base / "dst"
        dst.mkdir()
        (dst / "keep").write_text("k")
        r = self.move(f"-From '{src}'", f"-To '{dst}'")
        self.assertNotEqual(r.returncode, 0)
        self.assertTrue((src / "saves" / "slot").is_file())
        nested = self.move(f"-From '{src}'", f"-To '{src / 'inner'}'")
        self.assertNotEqual(nested.returncode, 0)
        self.assertTrue((src / "saves" / "slot").is_file())

    def test_refuses_while_a_game_process_runs(self):
        ping = shutil.which("ping")
        if not ping:
            self.skipTest("ping.exe not found")
        fake = self.base / "pg6_fake_busy.exe"
        shutil.copy(ping, fake)
        proc = subprocess.Popen([str(fake), "-n", "30", "127.0.0.1"], stdout=subprocess.DEVNULL)
        self.addCleanup(proc.kill)
        src = self.make_source()
        dst = self.base / "dst"
        r = self.move(f"-From '{src}'", f"-To '{dst}'", "-BusyProcessNames pg6_fake_busy")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("pg6_fake_busy", r.stdout + r.stderr)
        self.assertTrue((src / "saves" / "slot").is_file())
        self.assertFalse(dst.exists())


if __name__ == "__main__":
    unittest.main()
