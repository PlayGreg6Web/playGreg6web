import io
import json
import os
import sys
import tempfile
import textwrap
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import run_native_boot as rnb  # noqa: E402

STUB_HARNESS = textwrap.dedent(
    """
    import json, sys
    a = sys.argv[1:]
    opt = lambda n: a[a.index(n) + 1] if n in a else None
    json.dump({
        "schema": "playgta6-boot-report", "schema_version": 2, "status": "fault", "phase": "entry",
        "exit_code": None, "message": "stub", "elapsed_ms": 5,
        "milestones": [{"milestone": "ENTRY_CALL", "elapsed_ms": 1, "import_seq": 0}],
        "fault": {"kind": "unimplemented", "va": "0x10", "function": {"entry": "0x08"}},
        "backtrace": {"frames": [{"function": "0x08", "offset": "0x8"}]},
        "counters": {"import_calls": 3},
        "presents": [{"index": 0, "wall_ms": 2.0, "dispatches": 4, "import_calls": 3,
                      "counters": {"draws_ok": 7, "heap_live_blocks": 9}}],
        "first_present": {"import_seq": 3, "elapsed_ms": 2, "imports": []},
        "args": a,
    }, open(opt("--report"), "w"))
    open(opt("--summary"), "w").write("stub summary\\n")
    print("stub harness ran")
    sys.exit(9)
    """
)


def touch(path: Path, when: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("x")
    os.utime(path, (when, when))


class Fixture:
    def __init__(self, root: Path) -> None:
        self.repo = root / "repo"
        self.build = root / "build"
        self.exe = root / "game.exe"
        self.pkg = root / "pkg"
        self.pkg.mkdir()
        self.harness = root / "stub_harness.py"
        self.harness.write_text(STUB_HARNESS)
        self.recomp = self.repo / "target" / "release" / ("playgta6-recomp" + rnb.EXE_SUFFIX)
        self.manifest = self.build / "program" / "program-manifest.json"
        base = 1_000_000.0
        touch(self.repo / "Cargo.toml", base)
        self.repo.joinpath("Cargo.toml").write_text('[workspace]\nmembers = ["recomp"]\n')
        os.utime(self.repo / "Cargo.toml", (base, base))
        touch(self.repo / "recomp" / "src" / "main.rs", base)
        touch(self.repo / "runtime" / "a.cpp", base)
        touch(self.repo / "tools" / "build_native_boot.py", base)
        touch(self.exe, base)
        touch(self.recomp, base + 10)
        touch(self.manifest, base + 20)
        self.base = base
        self.lift_cache = root / "liftcache"
        self.targets = root / "targets" / "indirect-targets.txt"

    def run(self, *argv, runner=None, env=None):
        calls = []

        def default_runner(cmd, cwd, log, timeout):
            calls.append(cmd)
            if log is None:
                return 0
            return rnb.run_command(cmd, cwd, log, timeout)

        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = rnb.main(
                ["--exe", str(self.exe), "--game-dir", str(self.pkg), "--build-dir", str(self.build),
                 "--harness", str(self.harness), *argv],
                runner=runner or default_runner,
                env={rnb.TARGETS_ENV: str(self.targets),
                     **(env or {rnb.LIFT_CACHE_ENV: str(self.lift_cache), "PLAYGTA6_RECOMP_CACHE": "off"})},
                repo_root=self.repo)
        return code, out.getvalue(), err.getvalue(), calls


class LiftCacheTests(unittest.TestCase):
    BASE = ({"recomp/src/main.rs": "a", "Cargo.lock": "b"}, "exe", {"bink.dll": "c"},
            {"runtime/os/x.h": "d"}, ["--target", "native"])

    def test_any_input_change_changes_the_key(self):
        base = rnb.lift_key(*self.BASE)
        self.assertEqual(base, rnb.lift_key(*self.BASE))
        variants = [
            ({"recomp/src/main.rs": "A", "Cargo.lock": "b"}, "exe", {"bink.dll": "c"}, {"runtime/os/x.h": "d"}, ["--target", "native"]),
            ({"recomp/src/main.rs": "a", "Cargo.lock": "b", "recomp/src/new.rs": "z"}, "exe", {"bink.dll": "c"}, {"runtime/os/x.h": "d"}, ["--target", "native"]),
            ({"recomp/src/main.rs": "a", "Cargo.lock": "B"}, "exe", {"bink.dll": "c"}, {"runtime/os/x.h": "d"}, ["--target", "native"]),
            ({"recomp/src/main.rs": "a", "Cargo.lock": "b"}, "exe2", {"bink.dll": "c"}, {"runtime/os/x.h": "d"}, ["--target", "native"]),
            ({"recomp/src/main.rs": "a", "Cargo.lock": "b"}, "exe", {"bink.dll": "C"}, {"runtime/os/x.h": "d"}, ["--target", "native"]),
            ({"recomp/src/main.rs": "a", "Cargo.lock": "b"}, "exe", {}, {"runtime/os/x.h": "d"}, ["--target", "native"]),
            ({"recomp/src/main.rs": "a", "Cargo.lock": "b"}, "exe", {"bink.dll": "c"}, {"runtime/os/x.h": "D"}, ["--target", "native"]),
            ({"recomp/src/main.rs": "a", "Cargo.lock": "b"}, "exe", {"bink.dll": "c"}, {"runtime/os/x.h": "d"}, ["--target", "wasm64"]),
            ({"recomp/src/main.rs": "a", "Cargo.lock": "b"}, "exe", {"bink.dll": "c"}, {"runtime/os/x.h": "d"}, ["--target", "native", "--x"]),
            # the same hash under another name (a file moved to another table) is another input
            ({"recomp/src/main.rs": "a"}, "exe", {"bink.dll": "c", "cargo.lock": "b"}, {"runtime/os/x.h": "d"}, ["--target", "native"]),
        ]
        keys = {rnb.lift_key(*v) for v in variants}
        self.assertEqual(len(keys), len(variants))
        self.assertNotIn(base, keys)

    def test_inputs_key_follows_file_contents(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            key = lambda: rnb.lift_inputs_key(fx.repo, fx.exe, fx.pkg, ["--target", "native"])  # noqa: E731
            seen = {key()}
            for path, text in ((fx.repo / "recomp" / "src" / "main.rs", "fn main() {}"), (fx.exe, "MZ2"),
                               (fx.pkg / "a.dll", "dll"), (fx.repo / "runtime" / "os" / "x.h", "#pragma once")):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
                seen.add(key())
            self.assertEqual(len(seen), 5)
            self.assertEqual(rnb.lift_inputs_key(fx.repo, fx.exe, fx.pkg, ["--target", "native"]), key())

    def test_a_lift_uses_and_trims_the_shard_cache(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            touch(fx.repo / "recomp" / "src" / "main.rs", fx.base + 100)
            shards = Path(d) / "shards"
            seen = []

            def lifting_runner(cmd, cwd, log, timeout):
                if len(cmd) > 1 and cmd[1] == "build-program":
                    seen.append(cmd)
                    out = Path(cmd[cmd.index("--out") + 1])
                    (out / "main" / "lift").mkdir(parents=True)
                    (out / "program-manifest.json").write_text("{}")
                    cache = Path(cmd[cmd.index("--lift-cache") + 1])
                    cache.mkdir(parents=True, exist_ok=True)
                    (cache / ("0" * 32 + ".tmp")).write_text("x")
                    os.utime(cache / ("0" * 32 + ".tmp"), (1, 1))  # a stale temporary: trimmed
                return 0 if log is None else rnb.run_command(cmd, cwd, log, timeout)

            env = {rnb.LIFT_CACHE_ENV: str(fx.lift_cache), "PLAYGTA6_RECOMP_CACHE": "off",
                   rnb.SHARD_CACHE_ENV: str(shards)}
            code, _, err, _ = fx.run("--name", "s1", runner=lifting_runner, env=env)
            self.assertEqual(code, 0, err)
            self.assertEqual(len(seen), 1)
            self.assertEqual(seen[0][seen[0].index("--lift-cache") + 1], str(shards.resolve()))
            self.assertEqual(list(shards.iterdir()), [])
            # Default: beside the lift cache; "off" drops the option.
            self.assertEqual(rnb.shard_cache_dir(Path("/c/objcache-lift"), {}), Path("/c/objcache-lift-shards"))
            self.assertIsNone(rnb.shard_cache_dir(Path("/c/objcache-lift"), {rnb.SHARD_CACHE_ENV: "off"}))
            self.assertIsNone(rnb.shard_cache_dir(None, {}))
            self.assertEqual(rnb.shard_cache_args(None), [])

    def test_miss_stores_and_a_hit_skips_recomp_and_lift(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            touch(fx.repo / "recomp" / "src" / "main.rs", fx.base + 100)

            def lifting_runner(cmd, cwd, log, timeout):
                if len(cmd) > 1 and cmd[1] == "build-program":
                    out = Path(cmd[cmd.index("--out") + 1])
                    (out / "main" / "lift").mkdir(parents=True)
                    (out / "main" / "lift" / "shard-00000.ll").write_text("ir")
                    (out / "program-manifest.json").write_text("{}")
                return 0 if log is None else rnb.run_command(cmd, cwd, log, timeout)

            code, _, err, _ = fx.run("--name", "r1", runner=lifting_runner)
            self.assertEqual(code, 0, err)
            entries = [e for e in fx.lift_cache.iterdir()]
            self.assertEqual(len(entries), 1)
            self.assertTrue((entries[0] / "main" / "lift" / "shard-00000.ll").is_file())
            # The harness deletes IR it no longer needs: the cache keeps its own link.
            (fx.build / "program" / "main" / "lift" / "shard-00000.ll").unlink()
            # Same inputs, recompiler sources newer again (another checkout): nothing to redo.
            touch(fx.repo / "recomp" / "src" / "main.rs", fx.base + 200)
            code, _, err, calls = fx.run("--name", "r2")
            self.assertEqual(code, 0, err)
            self.assertEqual(len(calls), 1, calls)  # stamp matches: only the harness
            # A fresh build dir takes the program from the cache.
            fx.build = Path(d) / "build2"
            code, _, err, calls = fx.run("--name", "r3")
            self.assertEqual(code, 0, err)
            self.assertEqual(len(calls), 1, calls)
            self.assertIn("lift cache hit", err)
            self.assertEqual((fx.build / "program" / "main" / "lift" / "shard-00000.ll").read_text(), "ir")
            # --rebuild-program lifts again.
            code, _, err, calls = fx.run("--name", "r4", "--rebuild-program", runner=lifting_runner)
            self.assertIn("[plan] program: forced", err)


class BuildGuardTests(unittest.TestCase):
    def test_recomp_key_follows_sources_and_toolchain(self):
        import build_guard as bg
        base = bg.recomp_key({"recomp/src/main.rs": "a", "Cargo.lock": "b"}, "rustc 1")
        self.assertEqual(base, bg.recomp_key({"Cargo.lock": "b", "recomp/src/main.rs": "a"}, "rustc 1"))
        for variant in (({"recomp/src/main.rs": "A", "Cargo.lock": "b"}, "rustc 1"),
                        ({"recomp/src/main.rs": "a", "Cargo.lock": "b", "x.rs": "c"}, "rustc 1"),
                        ({"recomp/src/main.rs": "a", "Cargo.lock": "b"}, "rustc 2")):
            self.assertNotEqual(base, bg.recomp_key(*variant))

    def test_recomp_cache_hit_skips_cargo_and_miss_stores(self):
        import build_guard as bg
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            env = {rnb.LIFT_CACHE_ENV: str(fx.lift_cache), "PLAYGTA6_RECOMP_CACHE": str(Path(d) / "rc")}
            touch(fx.repo / "recomp" / "src" / "main.rs", fx.base + 100)
            code, _, err, calls = fx.run("--name", "r1", env=env)
            self.assertEqual(code, 0, err)
            self.assertEqual(calls[0][0], "cargo")  # miss: built, then stored
            stored = list((Path(d) / "rc").iterdir())
            self.assertEqual(len(stored), 1)
            key = stored[0].name
            self.assertEqual(bg.read_recomp_stamp(fx.recomp), key)
            # same sources, binary gone: restored from the cache, no cargo
            fx.recomp.unlink()
            code, _, err, calls = fx.run("--name", "r2", env=env)
            self.assertEqual(code, 0, err)
            self.assertIn("prebuilt recompiler cache hit", err)
            self.assertFalse(any(c and c[0] == "cargo" for c in calls))
            self.assertTrue(fx.recomp.is_file())

    def test_build_dir_lock_is_exclusive_and_released(self):
        import build_guard as bg
        with tempfile.TemporaryDirectory() as d:
            build = Path(d) / "b"
            with bg.build_dir_lock(build):
                with self.assertRaises(bg.BuildDirBusy) as cm:
                    with bg.build_dir_lock(build):
                        pass
                self.assertIn("--build-dir", str(cm.exception))
            with bg.build_dir_lock(build):  # released
                pass

    def test_stale_lock_is_taken_over(self):
        import build_guard as bg
        with tempfile.TemporaryDirectory() as d:
            build = Path(d)
            lock = build / bg.BUILD_LOCK_NAME
            touch(lock, 1.0)
            with bg.build_dir_lock(build):
                pass

    def test_second_run_on_a_locked_build_dir_errors_clearly(self):
        import build_guard as bg
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            with bg.build_dir_lock(fx.build):
                code, _, err, calls = fx.run("--name", "r1")
            self.assertEqual(code, 2)
            self.assertIn("in use by another run", err)
            self.assertEqual(calls, [])


class StalenessTests(unittest.TestCase):
    def test_nothing_stale_runs_only_the_harness(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            code, out, err, calls = fx.run("--name", "r1")
            self.assertEqual(code, 0, err)
            self.assertEqual(len(calls), 1)  # just the harness
            self.assertNotIn("[plan]", err)

    def test_newer_recompiler_source_rebuilds_recomp_then_program(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            touch(fx.repo / "recomp" / "src" / "main.rs", fx.base + 100)
            code, _, err, calls = fx.run("--name", "r1")
            self.assertEqual(code, 0, err)
            self.assertEqual(calls[0][:5], ["cargo", "build", "--release", "-p", "playgta6-recomp"])
            self.assertEqual(calls[1][1], "build-program")
            self.assertIn("--target", calls[1])
            self.assertIn(str(fx.pkg), calls[1])
            self.assertIn("[plan] program: the recompiler is rebuilt", err)

    def test_newer_exe_rebuilds_only_the_program(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            touch(fx.exe, fx.base + 500)
            _, _, err, calls = fx.run("--name", "r1")
            self.assertEqual([c[1] if len(c) > 1 else c[0] for c in calls[:-1]], ["build-program"])
            self.assertNotIn("[plan] recomp", err)

    def test_newer_shim_header_or_export_table_regenerates_the_program(self):
        # The recompiler binds imports from the runtime's shim headers and export tables; a new
        # pg6_gthunk_* registration must regenerate the program, not only rebuild the harness.
        for rel in ("runtime/os/xbox_scarlett_guest.h", "runtime/os/xbox_scarlett_guest.cpp",
                    "runtime/guest/guest_callbacks.h"):
            with self.subTest(rel), tempfile.TemporaryDirectory() as d:
                fx = Fixture(Path(d))
                touch(fx.repo / rel, fx.base + 700)
                _, _, err, calls = fx.run("--name", "r1")
                self.assertEqual([c[1] if len(c) > 1 else c[0] for c in calls[:-1]], ["build-program"])
                self.assertIn("[plan] program: the runtime shim headers or export tables", err)
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            touch(fx.repo / "runtime" / "guest" / "boot.cpp", fx.base + 700)  # not scanned
            _, _, err, calls = fx.run("--name", "r1")
            self.assertEqual(len(calls), 1)

    def test_plan_for_harness_and_flags(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            # Without the --harness override a missing harness is planned with the documented command.
            plan, program, harness = rnb.make_plan(fx.repo, fx.build, fx.exe, fx.pkg, 3, False, None)
            self.assertEqual([s["stage"] for s in plan.steps], ["harness"])
            cmd = plan.steps[0]["cmd"]
            self.assertTrue(cmd[1].endswith("build_native_boot.py"))
            for flag in ("--keep-going", "--delete-ir", "--debug-info"):
                self.assertIn(flag, cmd)
            # Objects come from the machine-wide cache shared by all checkouts unless one is given.
            self.assertNotIn("--cache-dir", cmd)
            plan, *_ = rnb.make_plan(fx.repo, fx.build, fx.exe, fx.pkg, 3, False, None, cache_dir=fx.build / "c")
            cmd = plan.steps[0]["cmd"]
            self.assertEqual(cmd[cmd.index("--cache-dir") + 1], str((fx.build / "c").resolve()))
            touch(harness, fx.base + 1000)
            plan, *_ = rnb.make_plan(fx.repo, fx.build, fx.exe, fx.pkg, 3, False, None)
            self.assertEqual(plan.steps, [])
            touch(fx.repo / "runtime" / "a.cpp", fx.base + 2000)
            plan, *_ = rnb.make_plan(fx.repo, fx.build, fx.exe, fx.pkg, 3, False, None)
            self.assertEqual([s["stage"] for s in plan.steps], ["harness"])
            plan, *_ = rnb.make_plan(fx.repo, fx.build, fx.exe, fx.pkg, 3, True, None)
            self.assertEqual([s["stage"] for s in plan.steps], ["recomp", "program", "harness"])

    def test_trust_build_skips_staleness(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            touch(fx.exe, fx.base + 500)
            touch(fx.repo / "runtime" / "a.cpp", fx.base + 600)
            code, _, err, calls = fx.run("--name", "r1", "--no-build", "--trust-build")
            self.assertEqual(code, 0, err)
            self.assertEqual(len(calls), 1)
            self.assertNotIn("[plan]", err)

    def test_no_build_and_dry_run(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            touch(fx.exe, fx.base + 500)
            code, _, err, calls = fx.run("--name", "r1", "--no-build")
            self.assertEqual((code, calls), (2, []))
            self.assertIn("stale", err)
            code, out, _, calls = fx.run("--name", "r2", "--dry-run")
            self.assertEqual((code, calls), (0, []))
            self.assertEqual(json.loads(out)["plan"][0]["stage"], "program")

    def test_failing_build_stops(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            touch(fx.exe, fx.base + 500)
            code, _, err, _ = fx.run("--name", "r1", runner=lambda *a: 1)
            self.assertEqual(code, 2)
            self.assertIn("program failed", err)


class RelaunchTests(unittest.TestCase):
    def fake_runner(self, run_dir: Path, exit_codes: list[int]):
        calls = []

        def runner(cmd, cwd, log, timeout):
            calls.append(list(cmd))
            code = exit_codes[min(len(calls) - 1, len(exit_codes) - 1)]
            (run_dir / "boot-report.json").write_text(json.dumps({"status": "exited", "exit_code": code}))
            log.write_text(f"launch {len(calls)}")
            return 0

        return runner, calls

    def test_self_relaunch_reruns_with_the_same_command(self):
        with tempfile.TemporaryDirectory() as d:
            run_dir = Path(d)
            runner, calls = self.fake_runner(run_dir, [rnb.RELAUNCH_SELF_EXIT_CODE, 0])
            with redirect_stderr(io.StringIO()) as err:
                code, report, relaunches = rnb.run_with_relaunch(["h", "--x"], run_dir, run_dir, runner, 5)
            self.assertEqual((code, report["exit_code"], relaunches), (0, 0, 1))
            self.assertEqual(calls, [["h", "--x"], ["h", "--x"]])
            self.assertEqual(json.loads((run_dir / "boot-report.launch1.json").read_text())["exit_code"],
                             rnb.RELAUNCH_SELF_EXIT_CODE)
            self.assertEqual((run_dir / "boot.launch1.log").read_text(), "launch 1")
            self.assertEqual((run_dir / "boot.log").read_text(), "launch 2")
            self.assertIn("relaunched itself", err.getvalue())

    def test_relaunches_are_capped_and_other_exits_do_not_relaunch(self):
        with tempfile.TemporaryDirectory() as d:
            run_dir = Path(d)
            runner, calls = self.fake_runner(run_dir, [rnb.RELAUNCH_SELF_EXIT_CODE])
            with redirect_stderr(io.StringIO()):
                _, report, relaunches = rnb.run_with_relaunch(["h"], run_dir, run_dir, runner, 5)
            self.assertEqual(relaunches, rnb.MAX_RELAUNCHES)
            self.assertEqual(len(calls), rnb.MAX_RELAUNCHES + 1)
            self.assertTrue(rnb.is_relaunch_request(report))
        with tempfile.TemporaryDirectory() as d:
            run_dir = Path(d)
            runner, calls = self.fake_runner(run_dir, [3])
            _, _, relaunches = rnb.run_with_relaunch(["h"], run_dir, run_dir, runner, 5)
            self.assertEqual((relaunches, len(calls)), (0, 1))
        self.assertFalse(rnb.is_relaunch_request(None))


class RunTests(unittest.TestCase):
    def test_paths_required_and_from_env(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(rnb.main([], env={}), 2)
        self.assertIn("PLAYGTA6_EXE", err.getvalue())
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            env = {"PLAYGTA6_EXE": str(fx.exe), "PLAYGTA6_GAME_DIR": str(fx.pkg)}
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = rnb.main(["--build-dir", str(fx.build), "--harness", str(fx.harness), "--name", "e"],
                                env=env, repo_root=fx.repo)
            self.assertEqual(code, 0)

    def test_missing_paths_name_the_flags(self):
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            self.assertEqual(rnb.main(["--exe", "x"], env={}), 2)
        self.assertIn("--game-dir", err.getvalue())
        self.assertNotIn("--exe (", err.getvalue())
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            self.assertEqual(rnb.main([], env={}), 2)
        self.assertIn("--exe", err.getvalue())
        self.assertIn("--game-dir", err.getvalue())

    def test_rebuild_program_forces_only_program_and_harness(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            code, _, err, calls = fx.run("--rebuild-program", "--name", "rp", "--dry-run")
            self.assertEqual(code, 0, err)
            self.assertIn("[plan] program: forced (--rebuild-program)", err)
            self.assertNotIn("[plan] recomp", err)

    def test_records_indirect_targets_by_default_and_can_opt_out(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            code, _, err, calls = fx.run("--name", "t1")
            self.assertEqual(code, 0, err)
            cmd = calls[-1]
            self.assertEqual(cmd[cmd.index("--record-indirect-targets") + 1], str(fx.targets.resolve()))
            self.assertTrue(fx.targets.parent.is_dir())
            code, _, err, calls = fx.run("--name", "t2", "--no-record-targets")
            self.assertEqual(code, 0, err)
            self.assertNotIn("--record-indirect-targets", calls[-1])

    def test_default_targets_path_is_per_title_and_outside_the_repo(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            cache = Path(d) / "objcache"
            path = rnb.indirect_targets_path(cache, {}, fx.exe)
            self.assertEqual(path.name, rnb.TARGETS_FILE)
            self.assertEqual(path.parent.parent.name, "objcache-targets")
            self.assertTrue(path.parent.name.startswith("game-"))
            self.assertFalse(str(path).startswith(str(fx.repo)))
            self.assertIsNone(rnb.indirect_targets_path(cache, {rnb.TARGETS_ENV: "off"}, fx.exe))
            self.assertIsNone(rnb.indirect_targets_path(cache, {}, Path(d) / "missing.exe"))

    def test_seed_targets_reach_the_lift_and_its_cache_key(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            code, _, err, _ = fx.run("--name", "s0", "--seed-targets", "--dry-run")
            self.assertEqual(code, 2)
            self.assertIn("run the title once first", err)
            seeds = Path(d) / "seeds.txt"
            seeds.write_text("0x1 0x2\n")
            fx.manifest.unlink()
            code, out, err, _ = fx.run("--name", "s1", "--seed-targets", str(seeds), "--dry-run")
            self.assertEqual(code, 0, err)
            plan = json.loads(out)["plan"]
            prog = [s for s in plan if s["stage"] == "program"][0]["cmd"]
            self.assertEqual(prog[prog.index("--seed-targets") + 1], str(seeds))
            self.assertIn("--seed-report", prog)
            k = lambda: rnb.lift_inputs_key(fx.repo, fx.exe, fx.pkg,  # noqa: E731
                                            ["--target", "native", "seed-targets", rnb.file_digest(seeds)])
            before = k()
            seeds.write_text("0x1 0x3\n")
            self.assertNotEqual(before, k())

    def test_probe_functions_reach_the_lift_and_its_cache_key(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            probes = Path(d) / "probes.txt"
            probes.write_text("0x1000 a\n")
            fx.manifest.unlink()
            code, out, err, _ = fx.run("--name", "p1", "--probe-functions", str(probes), "--dry-run")
            self.assertEqual(code, 0, err)
            prog = [s for s in json.loads(out)["plan"] if s["stage"] == "program"][0]["cmd"]
            self.assertEqual(prog[prog.index("--probe-functions") + 1], str(probes))
            k = lambda: rnb.lift_inputs_key(fx.repo, fx.exe, fx.pkg,  # noqa: E731
                                            ["--target", "native", "probe-functions", rnb.file_digest(probes)])
            before = k()
            probes.write_text("0x1000 a\n0x2000 b\n")
            self.assertNotEqual(before, k())
            code, out, _, _ = fx.run("--name", "p2", "--dry-run")
            prog = [s for s in json.loads(out)["plan"] if s["stage"] == "program"][0]["cmd"]
            self.assertNotIn("--probe-functions", prog)

    def test_shader_pack_hint(self):
        work = {"draws_issued": 100, "draws_emitted": 10, "draws_no_shader_module": 90}
        hint = rnb.shader_pack_hint({"gpu_work": work}, None)
        self.assertIn("no shader pack: 90 of 100 draws dropped", hint)
        self.assertIn("pack-rdna2", hint)
        self.assertIsNone(rnb.shader_pack_hint({"gpu_work": work}, Path("p.pack")))
        self.assertIsNone(rnb.shader_pack_hint({"gpu_work": {"draws_issued": 100, "draws_no_shader_module": 10}}, None))
        self.assertIsNone(rnb.shader_pack_hint({}, None))
        self.assertIn("5 of 6", rnb.shader_pack_hint({"gpu_work": {"draws_emitted": 1, "draws_no_shader_module": 5}}, None))

    def test_run_directory_and_digest(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            code, out, _, _ = fx.run("--preset", "start-screen", "--name", "s1", "--gpu-capture-frames", "3",
                                     "--gpu-capture-payloads", "--gpu-capture-thin-uploads", "4", "--shader-pack", "p.wgsl.pack",
                                     "--dump-pipelines", "work/dump", "--", "--survey")
            self.assertEqual(code, 0)
            run = fx.build / "runs" / "s1"
            for name in ("boot-report.json", "summary.txt", "boot.log", "input-script.txt", "command.json", "digest.txt"):
                self.assertTrue((run / name).is_file(), name)
            args = json.loads((run / "boot-report.json").read_text())["args"]
            for expect in ("--gpu-capture", "--gpu-capture-payloads", "--shader-pack", "--dump-pipelines", "--survey",
                           "--input-script"):
                self.assertIn(expect, args)
            self.assertEqual(args[args.index("--gpu-capture-frames") + 1], "3")
            self.assertEqual(args[args.index("--gpu-capture-thin-uploads") + 1], "4")
            self.assertEqual(args[args.index("--max-ms") + 1], "120000")
            script = (run / "input-script.txt").read_text().splitlines()
            self.assertEqual(script[1], "5000 A 100")
            self.assertEqual(script[2], "6000 A 100")
            self.assertIn("ENTRY_CALL", out)
            self.assertIn("presents: 1", out)
            self.assertIn("stop: unimplemented at 0x10", out)
            self.assertIn("draws_ok: 7", out)
            self.assertNotIn("heap_live_blocks", out)
            self.assertEqual(json.loads((run / "command.json").read_text())["harness_exit"], 9)

    def test_digest_presents_without_capture(self):
        # No --gpu-capture: no per-Present samples, but the pacer's count and first_present.
        report = {"status": "limit_reached", "milestones": [], "counters": {"import_calls": 9},
                  "present_pacing": {"enabled": True, "presents": 5712},
                  "first_present": {"import_seq": 91460, "elapsed_ms": 2900, "imports": []}}
        text = rnb.digest(report, 7)
        self.assertIn("presents: 5712 (paced, no capture samples), first at import call 91460 (2900 ms)", text)
        report.pop("present_pacing")
        report["first_present"] = None
        self.assertIn("presents: 0\n", rnb.digest(report, 7))

    def test_timeline_presents_fallback(self):
        samples = [{"index": 0, "wall_ms": 1, "draws": 3, "resources": 1}]
        self.assertEqual(rnb.timeline_presents({"present_samples": samples})[0]["counters"]["draws_issued"], 3)
        cap = [{"wall_ms": 5, "counters": {}}]
        self.assertEqual(rnb.timeline_presents({"presents": cap, "present_samples": samples}), cap)
        self.assertEqual(rnb.timeline_presents({}), [])

    @staticmethod
    def _sections(script: str):
        """(timed presses before the repeat, repeat header, repeat body, steps after `end`)."""
        lines = [line.strip() for line in script.splitlines() if line.strip() and not line.startswith("#")]
        r = next(i for i, line in enumerate(lines) if line.startswith("repeat "))
        e = lines.index("end")
        return ([line.split() for line in lines[:r]], lines[r], [line.split() for line in lines[r + 1:e]],
                lines[e + 1:])

    def _check_to_list_screen(self, script: str):
        before, header, body, after = self._sections(script)
        self.assertEqual(before[0], ["20000", "A", "100"])
        self.assertEqual(before[-1], ["57500", "A", "100"])
        self.assertEqual(header, "repeat every 14s until draws_per_frame==33|50 for 1500ms")
        self.assertEqual([e[1] for e in body], ["DUp"] * 6 + ["DDown", "DDown", "A"])
        self.assertEqual(body[-1], ["6500", "A", "100"])
        self.assertEqual(after[0], "capture")
        return [line.split() for line in after[1:]]

    def test_menu_flow_preset(self):
        self.assertEqual(rnb.PRESETS["menu-flow"]["max_ms"], 240_000)
        tail = self._check_to_list_screen(rnb.input_script_text(240_000, "menu-flow"))
        self.assertEqual(tail[0], ["3000", "A", "100"])
        self.assertEqual({e[1] for e in tail}, {"A"})
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            code, _, _, _ = fx.run("--preset", "menu-flow", "--name", "mf")
            self.assertEqual(code, 0)
            written = (fx.build / "runs" / "mf" / "input-script.txt").read_text()
            self.assertIn("repeat every 14s until draws_per_frame==33|50 for 1500ms", written)
            args = json.loads((fx.build / "runs" / "mf" / "boot-report.json").read_text())["args"]
            self.assertEqual(args[args.index("--max-ms") + 1], "240000")

    def test_menu_flow_2_preset(self):
        self.assertEqual(rnb.PRESETS["menu-flow-2"]["max_ms"], 360_000)
        tail = self._check_to_list_screen(rnb.input_script_text(360_000, "menu-flow-2"))
        # After the list screen: every 14 s Up x6 reset, then Down, Down, A.
        self.assertEqual([e[1] for e in tail[:9]], ["DUp"] * 6 + ["DDown", "DDown", "A"])
        self.assertEqual(tail[0], ["2000", "DUp", "100"])
        self.assertEqual(tail[8], ["8500", "A", "100"])
        self.assertIn(["16000", "DUp", "100"], tail)
        times = [int(e[0]) for e in tail]
        self.assertEqual(times, sorted(times))
        self.assertLess(times[-1], 360_000)

    def test_menu_flow_3_preset(self):
        self.assertEqual(rnb.PRESETS["menu-flow-3"]["max_ms"], 420_000)
        tail = self._check_to_list_screen(rnb.input_script_text(420_000, "menu-flow-3"))
        self.assertEqual(tail[:2], [["0", "RDown", "1200"], ["1500", "DDown", "150"]])
        self.assertIn(["102000", "A", "100"], tail)
        self.assertEqual({e[1] for e in tail}, {"A", "DDown", "RDown"})
        self.assertFalse([e for e in tail if e[1] == "A" and int(e[0]) < 102_000])
        times = [int(e[0]) for e in tail]
        self.assertEqual(times, sorted(times))
        self.assertLess(times[-1], 420_000)

    def test_menu_flow_4_preset(self):
        self.assertEqual(rnb.PRESETS["menu-flow-4"]["max_ms"], 420_000)
        script = rnb.input_script_text(420_000, "menu-flow-4")
        before, header, body, after = self._sections(script)
        self.assertEqual(header, "repeat every 14s until draws_per_frame==33|50 for 1500ms")
        self.assertEqual(after[:4], ["capture", "1000 DUp 150", "3000 A 100",
                                     "wait draws_per_frame==34 for 2s timeout 30s"])
        tail = [line.split() for line in after[4:]]
        self.assertEqual([e[1] for e in tail[:9]], ["DUp"] * 6 + ["DDown", "DDown", "A"])
        self.assertLess(int(tail[-1][0]), 420_000)

    def test_menu_to_ingame_setup_preset(self):
        self.assertEqual(rnb.PRESETS["menu-to-ingame"]["max_ms"], 900_000)
        script = rnb.input_script_text(900_000, "menu-to-ingame-setup")
        lines = [x.strip() for x in script.splitlines() if x.strip() and not x.startswith("#")]
        # No gate reads a single present's draw count: the setup screens flicker (LEGAL NOTICES 9-71 around 37).
        self.assertFalse([x for x in lines if x.startswith(("wait", "repeat")) and "draws_per_frame" in x], lines)
        i = lines.index("repeat every 14s until draws_avg==36|37|38 for 1s timeout 240s")
        # A (every 14 s) until LEGAL NOTICES holds; then no A and no B at all until the menu cycle: B on LEGAL NOTICES
        # goes BACK to the previous setup screen.
        self.assertEqual(lines[i + 1:i + 3], ["0 A 100", "end"])
        self.assertFalse(any(" B " in x for x in lines), "B walks the run back out of LEGAL NOTICES")
        self.assertEqual(lines[i + 3], f"repeat every 14s until {rnb.TERMS_AVG} for 3s timeout 300s")
        # Up x6 (cursor on Copyright), Down, Down ("Next >"), A; repeated until the terms screen holds.
        cycle = [e.split() for e in lines[i + 4:i + 13]]
        self.assertEqual([e[1] for e in cycle], ["DUp"] * 6 + ["DDown", "DDown", "A"])
        self.assertEqual(lines[i + 13:i + 15], ["end", "capture"])
        terms = lines[i + 15:i + 30]
        # Gated on the loading screen after Confirm (steady mean), not on leaving the terms screen.
        self.assertEqual(terms[0], "repeat every 16s until draws_avg<=4 for 2s timeout 200s")
        self.assertEqual([e.split()[1] for e in terms[1:14]],
                         ["DUp"] * 6 + ["RDown", "A", "DDown", "RDown", "A", "DDown", "A"])
        self.assertEqual(terms[14], "end")
        after = lines[i + 30:]
        self.assertEqual(after[:5], ["repeat every 15s until draws_avg>=38 for 2s timeout 240s",
                                     "0 A 600", "2500 Menu 150", "4500 A 100", "end"])
        self.assertTrue(after[5].startswith("repeat every 12s until presents>="))
        self.assertIn("7000 Up+RT 1000", after)
        self.assertEqual(after[-1], "end")

    @staticmethod
    def _holds(cond, frames, hold_ms, avg_window_ms=1000):
        """The input script's `wait <cond> for <hold>` over (wall_ms, draws) presents: the first time the condition has
        held continuously for hold_ms, else None. Mirrors runtime/guest/input_script.cpp (ConditionTracker, a status of
        the newest present's draws and the rounded mean over the last avg_window_ms, PresentSampleRing::mean_draws)."""
        import re
        metric, op, rest = re.match(r"(draws_per_frame|draws_avg)(==|!=|>=|<=|>|<)(.+)", cond).groups()
        values = [int(v) for v in rest.split("|")]
        since = None
        for i, (t, draws) in enumerate(frames):
            window = [d for (u, d) in frames[:i + 1] if u + avg_window_ms > t or u == t]
            value = draws if metric == "draws_per_frame" else (2 * sum(window) + len(window)) // (2 * len(window))
            ok = {"==": value in values, "!=": value not in values, ">=": value >= values[0], "<=": value <= values[0],
                  ">": value > values[0], "<": value < values[0]}[op]
            if not ok:
                since = None
            elif since is None:
                since = t
            if ok and t - since >= hold_ms:
                return t
        return None

    def test_setup_screen_gates_follow_the_steady_mean_not_the_flickering_count(self):
        def screen(mean, spread, secs=8, start_ms=0):
            # ~60 presents per second; the draws flicker around the screen's mean (LEGAL NOTICES measured 9-71 around 37,
            # a mean over a second within +-1): a fixed zero-sum jitter pattern of +-spread, shuffled.
            pattern = [0, 1, -1, 2, -2, 3, -3, 4, -4, 1, -1, 0]  # sums to 0
            order = [(i * 5) % len(pattern) for i in range(len(pattern))]
            return [(start_ms + i * 17, max(0, mean + pattern[order[i % len(order)]] * spread // 4))
                    for i in range(int(secs * 1000 / 17))]
        legal = screen(37, 28)
        self.assertGreaterEqual(max(d for _, d in legal) - min(d for _, d in legal), 20)  # it really flickers
        # The old per-present gates never held on it; the mean gate holds within a second.
        self.assertIsNone(self._holds("draws_per_frame==37", legal, 500))
        self.assertIsNotNone(self._holds(rnb.LEGAL_AVG, legal, 1000))
        # The other screens of the flow are told apart by their mean: UI TEXT SIZE 20, FINISH SETUP? 30, 23, LEGAL NOTICES
        # with the cursor moved 44, the terms screen 34 (cursor down) / 50, the black loading screen 3, the scene.
        for mean, legal_gate, terms_gate, passed, scene in [
                (20, False, False, False, False), (30, False, False, False, False), (23, False, False, False, False),
                (37, True, False, False, False), (44, False, False, False, True), (34, False, True, False, False),
                (50, False, True, False, True), (3, False, False, True, False), (120, False, False, False, True)]:
            frames = screen(mean, max(4, mean // 2))
            got = (self._holds(rnb.LEGAL_AVG, frames, 1000) is not None, self._holds(rnb.TERMS_AVG, frames, 3000) is not None,
                   self._holds(rnb.TERMS_PASSED, frames, 2000) is not None, self._holds(rnb.SCENE_AVG, frames, 2000) is not None)
            self.assertEqual(got, (legal_gate, terms_gate, passed, scene), f"screen with mean {mean}")

    def test_logged_input_times_and_wait_line(self):
        log = ("[harness] input script x: 12 event(s)\n"
               "[input] 20000 ms: press 0x1 100\n"
               "[input] 141600 ms: repeat (7 round(s)) draws_per_frame==33|50 met (presents 1900, draws_per_frame 50)\n"
               "[input] 141600 ms: capture\n"
               "[input] 141600 ms: press 0x100 1200\n"
               "[input] 170000 ms: wait draws_per_frame!=33|50 timed out (presents 2300, draws_per_frame 33)\n")
        self.assertEqual(rnb.logged_input_times(log), [20000.0, 141600.0])
        self.assertEqual(rnb.input_wait_line(log),
                         "input waits: repeat (7 round(s)) draws_per_frame==33|50 met @ 141.6 s; "
                         "wait draws_per_frame!=33|50 timed out @ 170.0 s")
        self.assertIsNone(rnb.input_wait_line("[input] 5 ms: press 0x1 100\n"))

    def test_capture_start_flags_pass_through(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            fx.run("--name", "late", "--gpu-capture-frames", "500", "--gpu-capture-payloads",
                   "--gpu-capture-start-ms", "120000")
            args = json.loads((fx.build / "runs" / "late" / "boot-report.json").read_text())["args"]
            self.assertEqual(args[args.index("--gpu-capture-start-ms") + 1], "120000")
            self.assertNotIn("--gpu-capture-start-at-script", args)
            fx.run("--preset", "menu-flow-3", "--name", "late2", "--gpu-capture-frames", "500",
                   "--gpu-capture-start-at-script")
            args = json.loads((fx.build / "runs" / "late2" / "boot-report.json").read_text())["args"]
            self.assertIn("--gpu-capture-start-at-script", args)
            self.assertNotIn("--gpu-capture-start-ms", args)

    def test_presets(self):
        self.assertEqual(rnb.PRESETS["long"]["max_ms"], 600_000)
        self.assertFalse(rnb.PRESETS["smoke"]["input"])
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            fx.run("--name", "m", "--max-ms", "1234", "--watchdog-ms", "99")
            args = json.loads((fx.build / "runs" / "m" / "boot-report.json").read_text())["args"]
            self.assertEqual(args[args.index("--max-ms") + 1], "1234")
            self.assertEqual(args[args.index("--watchdog-ms") + 1], "99")
            self.assertNotIn("--input-script", args)

    def test_watchdog_follows_max_ms_override(self):
        pre = rnb.PRESETS["menu-flow"]
        self.assertEqual(rnb.resolve_watchdog_ms(pre, None, None), 270_000)
        self.assertEqual(rnb.resolve_watchdog_ms(pre, 300_000, None), 330_000)
        self.assertEqual(rnb.resolve_watchdog_ms(pre, 100_000, None), 270_000)
        self.assertEqual(rnb.resolve_watchdog_ms(pre, 300_000, 99), 99)

    def test_missing_report_and_existing_run_dir(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            fx.harness.write_text("import sys; sys.exit(64)\n")
            code, _, err, _ = fx.run("--name", "bad")
            self.assertEqual(code, 3)
            self.assertIn("no report", err)
            code, _, err, _ = fx.run("--name", "bad")
            self.assertEqual(code, 2)
            self.assertIn("already exists", err)

    def test_baseline_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            self.assertEqual(fx.run("--name", "base")[0], 0)
            code, out, _, _ = fx.run("--name", "same", "--baseline", "base")
            self.assertEqual(code, 0)
            self.assertIn("PASS", out)
            # Change the baseline's stop: the next run now differs.
            rep = fx.build / "runs" / "base" / "boot-report.json"
            data = json.loads(rep.read_text())
            data["fault"]["va"] = "0x99"
            rep.write_text(json.dumps(data))
            code, out, _, _ = fx.run("--name", "diff", "--baseline", "base")
            self.assertEqual(code, 1)
            self.assertIn("stop.fault.va", out)
            code, _, err, _ = fx.run("--name", "x", "--baseline", "nonexistent")
            self.assertEqual(code, 2)



class ChooseBuildDirTest(unittest.TestCase):
    def test_explicit_dir_wins(self):
        d, note = rnb.choose_build_dir(Path("C:/" + "a" * 300), Path("H:/nb1"), {}, windows=True)
        self.assertEqual(d, Path("H:/nb1").resolve())
        self.assertIsNone(note)

    def test_short_repo_keeps_default(self):
        d, note = rnb.choose_build_dir(Path("H:/r"), None, {"LOCALAPPDATA": "C:/L"}, windows=True)
        self.assertEqual(d, (Path("H:/r") / "work" / "native-boot").resolve())
        self.assertIsNone(note)

    def test_non_windows_keeps_default(self):
        repo = Path("/" + "a" * 300)
        d, note = rnb.choose_build_dir(repo, None, {}, windows=False)
        self.assertEqual(d, (repo / "work" / "native-boot").resolve())
        self.assertIsNone(note)

    def test_deep_repo_falls_back_to_localappdata(self):
        repo = Path("H:/" + "/".join(["deep"] * 30))
        d, note = rnb.choose_build_dir(repo, None, {"LOCALAPPDATA": "C:/L"}, windows=True)
        self.assertEqual(d.parent, Path("C:/L") / "playgta6")
        self.assertTrue(d.name.startswith("nb-"))
        self.assertIn(str(d), note)
        self.assertLess(len(str(d)) + rnb.BUILD_SUBPATH_BUDGET, rnb.WINDOWS_PATH_LIMIT)

    def test_fallback_without_localappdata_uses_drive_and_is_stable(self):
        repo = Path("H:/" + "/".join(["deep"] * 30))
        d1, _ = rnb.choose_build_dir(repo, None, {}, windows=True)
        d2, _ = rnb.choose_build_dir(repo, None, {}, windows=True)
        other, _ = rnb.choose_build_dir(Path("H:/" + "/".join(["deeper"] * 30)), None, {}, windows=True)
        self.assertEqual(d1, d2)
        self.assertNotEqual(d1, other)
        self.assertEqual(d1.parent.name, "pg6b")

class ThumbnailTests(unittest.TestCase):
    SEGS = [
        {"start_time": 0.0, "end_time": 500.0, "first_present": 0, "presents": 5, "draws_per_frame": 3},
        {"start_time": 2000.0, "end_time": 5000.0, "first_present": 5, "presents": 10, "draws_per_frame": 120},
        {"start_time": 6000.0, "end_time": 6200.0, "first_present": 15, "presents": 2, "draws_per_frame": 9},
    ]

    def test_selection_middle_of_long_segments(self):
        self.assertEqual(rnb.thumbnail_frames(self.SEGS), [(1, 9, 120, 2.0)])

    def test_selection_skips_uncaptured_frames(self):
        self.assertEqual(rnb.thumbnail_frames(self.SEGS, total_presents=9), [])

    def test_selection_with_late_capture(self):
        # Frame i of a capture started at present 7 is present 7 + i: the middle of the captured
        # part of segment 1 (presents 7..14) is present 10, trace frame 3.
        self.assertEqual(rnb.thumbnail_frames(self.SEGS, first_present=7), [(1, 3, 120, 2.0)])
        self.assertEqual(rnb.thumbnail_frames(self.SEGS, first_present=15), [])
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            self.assertEqual(rnb.capture_first_present(run), 0)
            (run / "capture.pg6trace.json").write_text('{"first_present": 7}')
            self.assertEqual(rnb.capture_first_present(run), 7)

    def test_name(self):
        self.assertEqual(rnb.thumbnail_name(1, 2.0, 120), "seg01_2s_120d.png")

    def test_replay_command(self):
        cmd = rnb.replay_command("chrome.exe", Path("run"), "p.pack", [9, 20], Path("run/thumbs/replay"))
        self.assertEqual(cmd[1].replace("\\", "/").split("/")[-1], "replay_capture.py")
        for flag, val in (("--chrome", "chrome.exe"), ("--pack", "p.pack"), ("--thumbat", "9,20"),
                          ("--trace", "capture.pg6trace")):
            self.assertEqual(cmd[cmd.index(flag) + 1], val)

    def test_make_thumbnails_renames_and_lists(self):
        import argparse
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "capture.pg6trace").write_bytes(b"x")
            pack = run / "s.pack"
            pack.write_bytes(b"x")
            args = argparse.Namespace(gpu_capture_payloads=True, chrome="c", replay_pack=str(pack))
            calls = []

            def fake(cmd):
                calls.append(cmd)
                (run / "thumbs" / "replay-swap9.png").write_bytes(b"png")
                return 0
            lines = rnb.make_thumbnails(args, run, {"screen_timeline": self.SEGS}, {}, call=fake)
            self.assertEqual(len(calls), 1)
            self.assertTrue((run / "thumbs" / "seg01_2s_120d.png").is_file())
            self.assertIn("seg01_2s_120d.png", lines[1])

    def test_hint_without_capture(self):
        import argparse
        with tempfile.TemporaryDirectory() as d:
            args = argparse.Namespace(gpu_capture_payloads=False, chrome=None, replay_pack=None)
            lines = rnb.make_thumbnails(args, Path(d), {}, {})
            self.assertIn("--gpu-capture-payloads", lines[0])


class AudioLineTests(unittest.TestCase):
    def test_audio_line_summarizes_section(self):
        report = {"audio": {"render_frames": 4800, "non_silent_fraction": 0.5, "spatial_passes": 3,
             "xapu_decoded_packets": 9, "xapu_failed_packets": 1, "xapu_results_posted": 10,
             "non_silent_frames_per_window": [2400, 0, 0]}}
        line = rnb.audio_line(report)
        self.assertEqual(
            line,
            "audio: 4800 frames, 50.0% non-silent (1/3 windows), spatial passes 3, "
            "xapu decoded 9 / failed 1 / results 10")
        self.assertIn(line, rnb.digest(report, 0))

    def test_audio_line_flags_unhandled_xapu_commands(self):
        report = {"audio": {"xapu_results_posted": 2, "xapu_unhandled_commands": 3}}
        self.assertTrue(rnb.audio_line(report).endswith("/ results 2 / unhandled commands 3"))

    def test_no_audio_section_no_line(self):
        self.assertIsNone(rnb.audio_line({}))
        self.assertNotIn("audio:", rnb.digest({}, 0))


class PlayConvenienceTests(unittest.TestCase):
    def test_pack_env_wins_and_missing_env_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pack = root / "a.wgsl.pack"
            pack.write_bytes(b"x")
            got, why = rnb.find_shader_pack(root, {rnb.SHADER_PACK_ENV: str(pack)})
            self.assertEqual(got, pack)
            got, why = rnb.find_shader_pack(root, {rnb.SHADER_PACK_ENV: str(root / "nope.pack")})
            self.assertIsNone(got)
            self.assertIn("missing", why)

    def test_pack_discovery_picks_newest_under_work_and_extra_dir(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            old = root / "work" / "x" / "old.wgsl.pack"
            new = root / "work" / "y" / "new.wgsl.pack"
            extra = root / "extra" / "newest.wgsl.pack"
            for path, when in ((old, 1000.0), (new, 2000.0)):
                touch(path, when)
            (root / "work" / "z.txt").write_text("not a pack")
            got, _ = rnb.find_shader_pack(root, {})
            self.assertEqual(got, new)
            touch(extra, 3000.0)
            got, _ = rnb.find_shader_pack(root, {rnb.SHADER_PACK_DIR_ENV: str(root / "extra")})
            self.assertEqual(got, extra)

    def test_no_pack_found(self):
        with tempfile.TemporaryDirectory() as d:
            got, why = rnb.find_shader_pack(Path(d), {})
            self.assertIsNone(got)
            self.assertIn("no *.wgsl.pack", why)

    def test_save_dir_choice(self):
        env = {"LOCALAPPDATA": "L"}
        persistent = Path("L") / "playgta6" / "saves"
        self.assertEqual(rnb.play_save_dir(False, None, env, "t"), persistent)
        self.assertEqual(rnb.play_save_dir(True, None, env, "t"), Path("L") / "playgta6" / "fresh-t")
        self.assertEqual(rnb.play_save_dir(True, Path("mine"), env, "t"), Path("mine"))
        self.assertEqual(rnb.play_save_dir(False, None, {rnb.SAVE_DIR_ENV: "S"}, "t"), Path("S"))

    def test_play_dry_run_picks_pack_and_save_dir(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fx = Fixture(root)
            pack = fx.repo / "work" / "p.wgsl.pack"
            touch(pack, 5000.0)
            env = {"LOCALAPPDATA": str(root / "local")}
            out, err = io.StringIO(), io.StringIO()
            argv = ["--play", "--dry-run", "--exe", str(fx.exe), "--game-dir", str(fx.pkg),
                    "--build-dir", str(fx.build), "--fresh-setup", "--harness", str(fx.harness)]
            with redirect_stdout(out), redirect_stderr(err):
                code = rnb.main(argv, env=env, repo_root=fx.repo)
            self.assertEqual(code, 0, err.getvalue())
            cmd = json.loads(out.getvalue())["command"]
            self.assertEqual(cmd[cmd.index("--shader-pack") + 1], str(pack))
            save = cmd[cmd.index("--save-dir") + 1].replace("\\", "/")
            self.assertIn("/playgta6/fresh-", save)
            self.assertIn("shader pack:", err.getvalue())

    def test_setup_preset_uses_a_fresh_save_dir_outside_play(self):
        # Without --play the harness would take the persistent save: the Legal / Terms screens never appear and the
        # setup script waits for them until its timeouts run out.
        plan = self._dry_command(["--preset", "menu-to-ingame-setup"])
        cmd = plan["command"]
        save = cmd[cmd.index("--save-dir") + 1].replace("\\", "/")
        self.assertTrue(save.endswith("/saves"), save)
        mine = self._dry_command(["--preset", "menu-to-ingame-setup", "--save-dir", "X"])["command"]
        self.assertEqual(mine[mine.index("--save-dir") + 1], "X")
        self.assertNotIn("--save-dir", self._dry_command(["--preset", "menu-to-ingame"])["command"])
        passed = self._dry_command(["--preset", "smoke", "--", "--save-dir", "Y"])["command"]
        self.assertEqual(passed.count("--save-dir"), 1)

    def _dry_command(self, extra_argv):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fx = Fixture(root)
            out, err = io.StringIO(), io.StringIO()
            argv = ["--dry-run", "--exe", str(fx.exe), "--game-dir", str(fx.pkg), "--build-dir", str(fx.build),
                    "--harness", str(fx.harness)] + extra_argv
            with redirect_stdout(out), redirect_stderr(err):
                code = rnb.main(argv, env={"LOCALAPPDATA": str(root / "local")}, repo_root=fx.repo)
            self.assertEqual(code, 0, err.getvalue())
            return json.loads(out.getvalue())

    def test_live_executor_flag_is_headless_and_builds_native(self):
        plan = self._dry_command(["--live-executor"])
        cmd = plan["command"]
        self.assertIn("--live-executor", cmd)
        self.assertNotIn("--window", cmd)

    def test_skip_shader_extras_pass_through_in_order(self):
        # play_native.ps1 -SkipShader / -SafeSkips appends one `--skip-shader <hash>` per hash after `--`.
        hashes = ["0x694fe11e60e62233", "0x15610435fedb6f03", "0x1d5ef96dc60f41ea", "0xc44a01d3b461347b"]
        extra = ["--"]
        for h in hashes:
            extra += ["--skip-shader", h]
        cmd = self._dry_command(extra + ["--overlay"])["command"]
        got = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--skip-shader"]
        self.assertEqual(got, hashes)
        self.assertIn("--overlay", cmd)

    def test_extra_window_becomes_live_executor_unless_shown(self):
        cmd = self._dry_command(["--", "--window", "--live-digest", "d.txt"])["command"]
        self.assertIn("--live-executor", cmd)
        self.assertNotIn("--window", cmd)
        self.assertEqual(cmd[cmd.index("--live-digest") + 1], "d.txt")
        cmd = self._dry_command(["--show-window", "--", "--window"])["command"]
        self.assertIn("--window", cmd)
        self.assertNotIn("--live-executor", cmd)

    def test_screenshot_at_defaults_dir_to_run_dir(self):
        cmd = self._dry_command(["--name", "shots", "--", "--live-executor", "--screenshot-at", "10,20"])["command"]
        shots = cmd[cmd.index("--screenshot-dir") + 1].replace("\\", "/")
        self.assertTrue(shots.endswith("/shots/screenshots"), shots)
        self.assertEqual(cmd[cmd.index("--screenshot-at") + 1], "10,20")
        cmd = self._dry_command(["--", "--live-executor", "--screenshot-at", "10", "--screenshot-dir", "x"])["command"]
        self.assertEqual(cmd.count("--screenshot-dir"), 1)
        self.assertEqual(cmd[cmd.index("--screenshot-dir") + 1], "x")
        self.assertNotIn("--screenshot-dir", self._dry_command(["--live-executor"])["command"])

    def test_resolve_live_mode(self):
        class A:
            play = False
            live_executor = False
            show_window = False
        a = A()
        self.assertEqual(rnb.resolve_live_mode(a, ["--max-ms", "1"]), (["--max-ms", "1"], False))
        a.live_executor = True
        self.assertEqual(rnb.resolve_live_mode(a, []), (["--live-executor"], True))
        a.live_executor = False
        a.play = True
        self.assertEqual(rnb.resolve_live_mode(a, ["--window"]), (["--window"], True))

    def test_bcpack_tables_flag_reaches_the_harness_and_the_launcher_says_so(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fx = Fixture(root)
            touch(fx.repo / "work" / "p.wgsl.pack", 5000.0)
            tables = root / "mine.pg6bcpak"
            base = ["--play", "--dry-run", "--exe", str(fx.exe), "--game-dir", str(fx.pkg),
                    "--build-dir", str(fx.build), "--harness", str(fx.harness)]
            for extra, env_extra, line in (
                    (["--bcpack-tables", str(tables)], {}, f"BCPack tables: {tables} (--bcpack-tables)"),
                    ([], {rnb.BCPACK_TABLES_ENV: "E.bin"}, "BCPack tables: E.bin ($PLAYGTA6_BCPACK_TABLES)"),
                    ([], {}, "BCPack tables: none; BCPack textures fail E_NOTIMPL")):
                out, err = io.StringIO(), io.StringIO()
                env = {"LOCALAPPDATA": str(root / "local"), **env_extra}
                with redirect_stdout(out), redirect_stderr(err):
                    code = rnb.main(base + extra, env=env, repo_root=fx.repo)
                self.assertEqual(code, 0, err.getvalue())
                cmd = json.loads(out.getvalue())["command"]
                self.assertIn(line, err.getvalue())
                if extra:
                    self.assertEqual(cmd[cmd.index("--bcpack-tables") + 1], str(tables))
                else:  # the env var is read by the harness itself; no flag is invented
                    self.assertNotIn("--bcpack-tables", cmd)

    def test_bcpack_tables_missing_file_is_an_error_outside_dry_run(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fx = Fixture(root)
            err = io.StringIO()
            argv = ["--exe", str(fx.exe), "--game-dir", str(fx.pkg), "--build-dir", str(fx.build),
                    "--harness", str(fx.harness), "--trust-build", "--bcpack-tables", str(root / "nope.pg6bcpak")]
            with redirect_stderr(err):
                code = rnb.main(argv, env={"LOCALAPPDATA": str(root / "local")}, repo_root=fx.repo)
            self.assertEqual(code, 2)
            self.assertIn("--bcpack-tables: file not found", err.getvalue())

    def test_play_record_input_default_and_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fx = Fixture(root)
            touch(fx.repo / "work" / "p.wgsl.pack", 5000.0)
            env = {"LOCALAPPDATA": str(root / "local")}
            for extra, check in (([], lambda v: v.replace(chr(92), "/").endswith("/playgta6/recordings/r1.txt")),
                                 (["x/y.txt"], lambda v: v.replace(chr(92), "/") == "x/y.txt")):
                out, err = io.StringIO(), io.StringIO()
                argv = ["--play", "--dry-run", "--name", "r1", "--exe", str(fx.exe), "--game-dir", str(fx.pkg),
                        "--build-dir", str(fx.build), "--harness", str(fx.harness), "--record-input"] + extra
                with redirect_stdout(out), redirect_stderr(err):
                    code = rnb.main(argv, env=env, repo_root=fx.repo)
                self.assertEqual(code, 0, err.getvalue())
                cmd = json.loads(out.getvalue())["command"]
                self.assertTrue(check(cmd[cmd.index("--record-input") + 1]), cmd)

    def test_browser_profile_reaches_the_harness_only_when_asked(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fx = Fixture(root)
            touch(fx.repo / "work" / "p.wgsl.pack", 5000.0)
            for extra, expect in (([], False), (["--browser-profile"], True)):
                out, err = io.StringIO(), io.StringIO()
                argv = ["--play", "--dry-run", "--exe", str(fx.exe), "--game-dir", str(fx.pkg),
                        "--build-dir", str(fx.build), "--harness", str(fx.harness)] + extra
                with redirect_stdout(out), redirect_stderr(err):
                    code = rnb.main(argv, env={"LOCALAPPDATA": str(root / "local")}, repo_root=fx.repo)
                self.assertEqual(code, 0, err.getvalue())
                self.assertEqual("--browser-profile" in json.loads(out.getvalue())["command"], expect)

    def test_play_with_input_script_also_passes_host_input(self):
        # The harness plays the script first, then hands over to the real keyboard/pad (runtime/guest/input_script.h).
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fx = Fixture(root)
            touch(fx.repo / "work" / "p.wgsl.pack", 5000.0)
            out, err = io.StringIO(), io.StringIO()
            argv = ["--play", "--dry-run", "--preset", "menu-to-ingame", "--exe", str(fx.exe), "--game-dir", str(fx.pkg),
                    "--build-dir", str(fx.build), "--harness", str(fx.harness)]
            with redirect_stdout(out), redirect_stderr(err):
                code = rnb.main(argv, env={"LOCALAPPDATA": str(root / "local")}, repo_root=fx.repo)
            self.assertEqual(code, 0, err.getvalue())
            cmd = json.loads(out.getvalue())["command"]
            self.assertIn("--input-script", cmd)
            self.assertIn("--host-input", cmd)

    def test_watch_for_fault_prints_fault_report(self):
        import threading
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "boot-report.json").write_text(json.dumps({"fault_record": {"kind": "trap", "va": "0x10"}}))
            out = io.StringIO()
            done = threading.Event()
            threading.Timer(5.0, done.set).start()
            rnb.watch_for_fault(run, done, out=out, poll_s=0.01)
            done.set()
            self.assertIn("guest faulted", out.getvalue())

    def test_watch_for_fault_ignores_intentional_stop(self):
        import threading
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "boot-report.json").write_text(json.dumps({"fault_record": {"kind": "stop_requested"}}))
            out = io.StringIO()
            done = threading.Event()
            threading.Timer(0.3, done.set).start()
            rnb.watch_for_fault(run, done, out=out, poll_s=0.01)
            done.set()
            self.assertEqual(out.getvalue(), "")


class AnnotateReportTests(unittest.TestCase):
    def test_run_block_build_fallback_and_hard_stop(self):
        md = ("## 1. XSystem\n\n| Slot | Function | Today | Set by |\n|---|---|---|---|\n"
             "| 7 | XSystemGetAppSpecificDeviceId | Trapping stub | #1 |\n")
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "bin" / "h.exe"
            exe.parent.mkdir()
            (exe.parent / "build-info.json").write_text(json.dumps({"source_commit": "abc", "dirty": False}))
            rep = {"fault_record": {"kind": "unimplemented_slot", "unimplemented_slot": {
                "interface": "XSystem", "guid": "g", "slot": 7, "name": "XSystemGetAppSpecificDeviceId"}}}
            self.assertTrue(rnb.annotate_report(rep, "smoke", "smoke-1", ["--max-ms", "5"], exe, md))
            self.assertEqual(rep["run"], {"preset": "smoke", "name": "smoke-1", "args": ["--max-ms", "5"]})
            self.assertEqual(rep["build"]["source_commit"], "abc")
            self.assertIn("Trapping stub", rep["fault_record"]["unimplemented_slot"]["hard_stop"])
            rep2 = {"build": {"source_commit": "zzz"}}
            rnb.annotate_report(rep2, "smoke", "n", [], exe, md)
            self.assertEqual(rep2["build"]["source_commit"], "zzz")


def make_template_dir(root: Path) -> Path:
    tpl = root / "tpl"
    blob = tpl / "cfg" / "local" / "c-main" / "b-data"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"\x01save bytes\x00")
    return tpl


class WorldDirectTests(unittest.TestCase):
    def test_preset_script_is_the_minimal_current_flow(self):
        self.assertTrue(rnb.PRESETS["world-direct"]["needs_save_template"])
        script = rnb.input_script_text(900_000, "world-direct")
        self.assertTrue(script.startswith("# world-direct"))
        self.assertEqual(script.split("\n", 1)[1], rnb.menu_to_ingame_script_text(900_000).split("\n", 1)[1])
        self.assertNotIn("draws_per_frame==37", script)  # no LEGAL NOTICES / terms rounds
        self.assertNotIn("capture", script)

    def test_requires_a_template(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            code, _out, err, _calls = fx.run("--preset", "world-direct", "--name", "w")
            self.assertEqual(code, 2)
            self.assertIn("--save-template", err)
            self.assertIn(rnb.SAVE_TEMPLATE_ENV, err)

    def test_missing_or_empty_template_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            code, _out, err, _calls = fx.run("--preset", "world-direct", "--save-template", str(Path(d) / "none"))
            self.assertEqual(code, 2)
            self.assertIn("not found", err)
            (Path(d) / "empty").mkdir()
            code, _out, err, _calls = fx.run("--preset", "world-direct", "--save-template", str(Path(d) / "empty"))
            self.assertEqual(code, 2)
            self.assertIn("no container blob", err)

    def test_template_conflicts_with_an_explicit_save_dir_or_fresh_setup(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            tpl = make_template_dir(Path(d))
            for extra in (["--save-dir", str(Path(d) / "s")], ["--fresh-setup"]):
                code, _out, err, _calls = fx.run("--preset", "world-direct", "--save-template", str(tpl), *extra)
                self.assertEqual(code, 2)
                self.assertIn("cannot be combined", err)

    def test_dry_run_points_the_boot_at_a_per_run_save_dir(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            tpl = make_template_dir(Path(d))
            code, out, _err, _calls = fx.run("--preset", "world-direct", "--save-template", str(tpl),
                                             "--name", "w", "--dry-run")
            self.assertEqual(code, 0)
            cmd = json.loads(out)["command"]
            self.assertEqual(Path(cmd[cmd.index("--save-dir") + 1]), fx.build / "runs" / "w" / "saves")
            self.assertFalse((fx.build / "runs" / "w").exists())  # a dry run copies nothing

    def test_run_copies_the_template_verbatim_and_records_it(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            tpl = make_template_dir(Path(d))
            env = {rnb.TARGETS_ENV: str(fx.targets), rnb.LIFT_CACHE_ENV: str(fx.lift_cache),
                   "PLAYGTA6_RECOMP_CACHE": "off", rnb.SAVE_TEMPLATE_ENV: str(tpl)}
            code, _out, _err, _calls = fx.run("--preset", "world-direct", "--name", "w", env=env)
            self.assertEqual(code, 0)
            run = fx.build / "runs" / "w"
            self.assertEqual((run / "saves" / "cfg" / "local" / "c-main" / "b-data").read_bytes(),
                             b"\x01save bytes\x00")
            args = json.loads((run / "boot-report.json").read_text())["args"]
            self.assertEqual(Path(args[args.index("--save-dir") + 1]), run / "saves")
            self.assertIn("--input-script", args)
            info = json.loads((run / "command.json").read_text())["save_template"]
            self.assertEqual(info["path"], str(tpl))
            self.assertEqual((info["files"], info["containers"]), (1, 1))

    def test_other_presets_accept_a_template_too(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d))
            tpl = make_template_dir(Path(d))
            code, out, _err, _calls = fx.run("--save-template", str(tpl), "--name", "m", "--dry-run")
            self.assertEqual(code, 0)
            self.assertIn("--save-dir", json.loads(out)["command"])


class BootLaneReportTests(unittest.TestCase):
    """--lane correctness takes a lane slot instead of boot.lock; a report whose run overlapped a correctness boot is host busy."""

    def boot(self, fx, lock_dir, *argv, env=None):
        return fx.run("--preset", "start-screen", *argv, env={
            rnb.LIFT_CACHE_ENV: str(fx.lift_cache), "PLAYGTA6_RECOMP_CACHE": "off", "PG6_BOOT_LOCK_DIR": str(lock_dir),
            **(env or {})})

    def report(self, fx, name):
        return json.loads((fx.build / "runs" / name / "boot-report.json").read_text())

    def remember(self, lock_dir, lane, name):
        now = time.time()
        rd = Path(lock_dir) / "lane-done"
        rd.mkdir(parents=True)
        (rd / f"{lane}.json").write_text(json.dumps(
            {"lane": lane, "pid": 1, "name": name, "started": now - 3600, "ended": now + 3600}))

    def test_a_correctness_boot_alone_is_not_marked(self):
        with tempfile.TemporaryDirectory() as d:
            fx, locks = Fixture(Path(d)), Path(d) / "locks"
            code, _, _, _ = self.boot(fx, locks, "--name", "c1", "--lane", "correctness")
            self.assertEqual(code, 0)
            lock = self.report(fx, "c1")["boot_lock"]
            self.assertEqual((lock["enabled"], lock["lane"], "overlaps" in lock), (True, "correctness", False))
            self.assertFalse((locks / "boot.lock").exists())
            self.assertEqual(len(list((locks / "lane-done").glob("*.json"))), 1)

    def test_the_lane_comes_from_the_environment(self):
        with tempfile.TemporaryDirectory() as d:
            fx, locks = Fixture(Path(d)), Path(d) / "locks"
            self.boot(fx, locks, "--name", "e1", env={"PG6_BOOT_LANE": "correctness"})
            self.assertEqual(self.report(fx, "e1")["boot_lock"]["lane"], "correctness")
            self.boot(fx, locks, "--name", "p1")
            self.assertEqual(self.report(fx, "p1")["boot_lock"]["lane"], "perf")

    def test_a_perf_boot_that_overlapped_a_correctness_boot_is_host_busy(self):
        with tempfile.TemporaryDirectory() as d:
            fx, locks = Fixture(Path(d)), Path(d) / "locks"
            self.remember(locks, "correctness", "agent-7-world")
            self.boot(fx, locks, "--name", "p2")
            rep = self.report(fx, "p2")
            self.assertEqual(rep["boot_lock"]["lane"], "perf")
            self.assertEqual([o["name"] for o in rep["boot_lock"]["overlaps"]], ["agent-7-world"])
            self.assertTrue(rep["host_loaded"])
            self.assertIn("agent-7-world", " ".join(rep["host_load"]["reasons"]))

    def test_a_perf_boot_next_to_another_perf_boot_record_is_not_marked_by_the_lane(self):
        with tempfile.TemporaryDirectory() as d:
            fx, locks = Fixture(Path(d)), Path(d) / "locks"
            self.remember(locks, "perf", "earlier-perf")
            self.boot(fx, locks, "--name", "p3")
            self.assertNotIn("overlaps", self.report(fx, "p3")["boot_lock"])

    def test_a_correctness_boot_that_overlapped_any_boot_is_host_busy(self):
        with tempfile.TemporaryDirectory() as d:
            fx, locks = Fixture(Path(d)), Path(d) / "locks"
            self.remember(locks, "perf", "a-perf-boot")
            self.boot(fx, locks, "--name", "c2", "--lane", "correctness")
            rep = self.report(fx, "c2")
            self.assertTrue(rep["host_loaded"])
            self.assertIn("another boot ran at the same time", " ".join(rep["host_load"]["reasons"]))


if __name__ == "__main__":
    unittest.main()
