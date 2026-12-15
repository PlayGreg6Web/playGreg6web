import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")


@unittest.skipUnless(POWERSHELL and os.name == "nt", "needs Windows PowerShell")
class PlayScriptsDryRunTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        (self.tmp / "prebuilt.json").write_text(json.dumps({"commit": "0" * 40, "built_at": "x"}), encoding="utf-8")
        self.pack = self.tmp / "x.wgsl.pack"
        self.pack.write_bytes(b"x")
        staged = self.tmp / "build" / "staged-shaders"
        staged.mkdir(parents=True)
        (staged / "s.pack").write_bytes(b"x")

    def run_script(self, name: str, *args: str, **env: str) -> str:
        e = {**dict(os.environ, GIT_TERMINAL_PROMPT="0", PLAYGTA6_EXE="C:\fake\game.exe", GTA6_GAME_DIR="C:\fake\pkg"), **env}
        r = subprocess.run(
            [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
             str(REPO_ROOT / "tools" / name), "-DryRun", *args],
            capture_output=True, text=True, env=e, timeout=60, cwd=str(self.tmp),
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return r.stdout + r.stderr

    def test_play_native_prebuilt(self) -> None:
        out = self.run_script("play_native.ps1", "-Prebuilt", "-Name", "dry1", "-ShaderPack", str(self.pack),
                              "-InputScript", "menu-flow", PLAYGTA6_PREBUILT_DIR=str(self.tmp))
        self.assertIn("prebuilt_stale.py --prebuilt", out)
        self.assertIn("python tools/run_native_boot.py --preset menu-flow --name dry1 --play", out)
        self.assertIn("--trust-build", out)
        self.assertIn(f"--build-dir {self.tmp}", out)
        self.assertIn(f"--shader-pack {self.pack}", out)

    def test_play_native_input_script_then_host_input(self) -> None:
        base = ("-Prebuilt", "-Name", "dry4", "-ShaderPack", str(self.pack))
        out = self.run_script("play_native.ps1", *base, "-InputScript", "menu-to-ingame",
                              PLAYGTA6_PREBUILT_DIR=str(self.tmp))
        self.assertIn("--preset menu-to-ingame", out)
        self.assertIn("script menu-to-ingame first, then host input (keyboard/pad) takes over", out)
        out = self.run_script("play_native.ps1", *base, PLAYGTA6_PREBUILT_DIR=str(self.tmp))
        self.assertIn("--preset long", out)
        self.assertIn("host input (keyboard/pad) only", out)

    def test_play_native_browser_profile(self) -> None:
        base = ("-Prebuilt", "-Name", "dry5", "-ShaderPack", str(self.pack))
        out = self.run_script("play_native.ps1", *base, "-BrowserProfile", PLAYGTA6_PREBUILT_DIR=str(self.tmp))
        self.assertIn("--browser-profile", out)
        out = self.run_script("play_native.ps1", *base, PLAYGTA6_PREBUILT_DIR=str(self.tmp))
        self.assertNotIn("--browser-profile", out)

    def test_play_native_extra_args_single_string(self) -> None:
        # `powershell -File ... -ExtraArgs 'a','b'` delivers one string "a,b"; it must still become two args.
        base = ("-Prebuilt", "-Name", "dry3", "-ShaderPack", str(self.pack))
        for raw in ("--screenshot-at,600,1200", "--screenshot-at 600,1200", "--screenshot-at '600,1200'"):
            out = self.run_script("play_native.ps1", *base, "-ExtraArgs", raw, PLAYGTA6_PREBUILT_DIR=str(self.tmp))
            self.assertIn("-- --screenshot-at 600,1200", out, raw)
        out = self.run_script("play_native.ps1", *base, "-ExtraArgs", "--overlay,--show-target",
                              PLAYGTA6_PREBUILT_DIR=str(self.tmp))
        self.assertIn("-- --overlay --show-target", out)
        out = self.run_script("play_native.ps1", *base, "-ExtraArgs", "--overlay", PLAYGTA6_PREBUILT_DIR=str(self.tmp))
        self.assertTrue(out.rstrip().endswith("-- --overlay"), out)

    def test_play_native_bcpack_tables(self) -> None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from test_check_bcpack_tables import full, synthetic  # layout-only test data, no real tables

        base = ("-Prebuilt", "-Name", "dry5", "-ShaderPack", str(self.pack))
        tables = self.tmp / "mine.pg6bcpak"
        tables.write_bytes(synthetic(full()))
        out = self.run_script("play_native.ps1", *base, "-BcpackTables", str(tables), PLAYGTA6_PREBUILT_DIR=str(self.tmp))
        self.assertIn("layout ok", out)
        self.assertIn(f"--bcpack-tables {tables}", out)
        # The environment variable is the default for -BcpackTables.
        out = self.run_script("play_native.ps1", *base, PLAYGTA6_PREBUILT_DIR=str(self.tmp),
                              PLAYGTA6_BCPACK_TABLES=str(tables))
        self.assertIn(f"--bcpack-tables {tables}", out)
        # Without tables nothing is passed (the harness then logs "none loaded").
        env = {k: v for k, v in os.environ.items() if k != "PLAYGTA6_BCPACK_TABLES"}
        r = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
                            str(REPO_ROOT / "tools" / "play_native.ps1"), "-DryRun", *base],
                           capture_output=True, text=True, timeout=60, cwd=str(self.tmp),
                           env=dict(env, PLAYGTA6_EXE="C:\fake\game.exe", GTA6_GAME_DIR="C:\fake\pkg",
                                    PLAYGTA6_PREBUILT_DIR=str(self.tmp)))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("--bcpack-tables", r.stdout)

    def test_play_native_bcpack_tables_rejects_bad_files(self) -> None:
        base = ("play_native.ps1", "-Prebuilt", "-Name", "dry6", "-ShaderPack", str(self.pack))
        bad = self.tmp / "bad.pg6bcpak"
        bad.write_bytes(b"not a table file")
        for path, why in ((self.tmp / "missing.pg6bcpak", "not found"), (bad, "layout check")):
            e = dict(os.environ, GIT_TERMINAL_PROMPT="0", PLAYGTA6_EXE="C:\fake\game.exe", GTA6_GAME_DIR="C:\fake\pkg",
                     PLAYGTA6_PREBUILT_DIR=str(self.tmp))
            r = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
                                str(REPO_ROOT / "tools" / base[0]), "-DryRun", *base[1:], "-BcpackTables", str(path)],
                               capture_output=True, text=True, timeout=60, cwd=str(self.tmp), env=e)
            self.assertNotEqual(r.returncode, 0, r.stdout)
            self.assertIn(why, r.stdout + r.stderr)

    def test_play_native_prebuilt_run_dir_and_input_script(self) -> None:
        la = self.tmp / "la"
        out = self.run_script("play_native.ps1", "-Prebuilt", "-Name", "dry3", "-ShaderPack", str(self.pack),
                              "-InputScript", "menu-to-ingame", "-SafeSkips", "-ExtraArgs", "--overlay",
                              PLAYGTA6_PREBUILT_DIR=str(self.tmp), LOCALAPPDATA=str(la))
        self.assertIn(f"[dry-run] run dir: {la / 'playgta6' / 'runs' / self.tmp.name / 'dry3'}", out)
        self.assertIn("--preset menu-to-ingame --name dry3 --play", out)
        # The built-in -SafeSkips list is empty, so only --overlay follows `--`.
        self.assertEqual(out.count("--skip-shader"), 0)
        self.assertIn("-- --overlay", out)

    def _prewarm_fixture(self) -> Path:
        (self.tmp / "pg6_native_exec.exe").write_bytes(b"x")  # dry run only locates it
        la = self.tmp / "la"
        la.mkdir(exist_ok=True)
        return la

    def test_play_native_prewarm_uses_the_play_runs_title_and_cache(self) -> None:
        la = self._prewarm_fixture()
        title_dir = la / "playgta6" / "dawn-cache" / "game_scarlett_master_exe"
        title_dir.mkdir(parents=True)
        (title_dir / "pipeline-replay-0123456789abcdef.pg6r").write_bytes(b"x")
        out = self.run_script("play_native.ps1", "-Prebuilt", "-Name", "dry7", "-ShaderPack", str(self.pack), "-Prewarm",
                              PLAYGTA6_EXE="C:\\fake\\game_scarlett_master.exe",
                              PLAYGTA6_PREBUILT_DIR=str(self.tmp), LOCALAPPDATA=str(la))
        self.assertIn(f"[dry-run] pg6_native_exec --prewarm-only --pack {self.pack} --title game_scarlett_master.exe "
                      f"--dawn-cache {la / 'playgta6' / 'dawn-cache'}", out)

    def test_play_native_prewarm_follows_extra_args_cache_dir(self) -> None:
        la = self._prewarm_fixture()
        cache = self.tmp / "mycache"
        (cache / "game_scarlett_master_exe").mkdir(parents=True)
        (cache / "game_scarlett_master_exe" / "pipeline-replay-0123456789abcdef.pg6r").write_bytes(b"x")
        out = self.run_script("play_native.ps1", "-Prebuilt", "-Name", "dry8", "-ShaderPack", str(self.pack), "-Prewarm",
                              "-ExtraArgs", f"--dawn-cache,{cache}",
                              PLAYGTA6_EXE="C:\\fake\\game_scarlett_master.exe",
                              PLAYGTA6_PREBUILT_DIR=str(self.tmp), LOCALAPPDATA=str(la))
        self.assertIn(f"--title game_scarlett_master.exe --dawn-cache {cache}", out)

    def test_play_native_prewarm_fails_without_a_recording(self) -> None:
        la = self._prewarm_fixture()
        e = dict(os.environ, GIT_TERMINAL_PROMPT="0", PLAYGTA6_EXE="C:\\fake\\game_scarlett_master.exe", GTA6_GAME_DIR="C:\\fake\\pkg",
                 PLAYGTA6_PREBUILT_DIR=str(self.tmp), LOCALAPPDATA=str(la))
        r = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
                            str(REPO_ROOT / "tools" / "play_native.ps1"), "-DryRun", "-Prebuilt", "-Name", "dry9",
                            "-ShaderPack", str(self.pack), "-Prewarm"],
                           capture_output=True, text=True, timeout=60, cwd=str(self.tmp), env=e)
        self.assertNotEqual(r.returncode, 0, r.stdout)
        self.assertIn("no recorded pipelines for title 'game_scarlett_master.exe'", r.stdout + r.stderr)
        self.assertIn("Play once normally first", r.stdout + r.stderr)

    def test_play_local_prebuilt(self) -> None:
        out = self.run_script("play_local.ps1", "-Prebuilt", "-Name", "dry2", "-PrebuiltDir", str(self.tmp))
        self.assertIn("prebuilt_stale.py --prebuilt", out)
        self.assertIn("--web", out)
        self.assertIn("python tools/run_browser_boot.py --preset long --name dry2 --headed", out)
        self.assertIn("--trust-build", out)
        self.assertIn("--input-script calibration-skip", out)
        self.assertIn("s.pack", out)


    def test_update_prebuilt_smoke_plan(self) -> None:
        out = self.run_script("update_prebuilt.ps1", "-Dir", str(self.tmp / "pb"))
        self.assertIn("prebuilt_smoke.py", out)
        self.assertIn("--live-executor", out)
        self.assertIn("--name prebuilt-smoke-<yyyyMMdd-HHmmss>-<commit>", out)
        self.assertIn("--expect-name", out)
        out = self.run_script("update_prebuilt.ps1", "-Dir", str(self.tmp / "pb"), "-SkipSmoke")
        self.assertIn("skipped (-SkipSmoke)", out)

    def test_build_shader_pack_passes_dump_manifest(self) -> None:
        # Without --manifest the translator cannot type uint/sint fragment MRT outputs from rtv_formats (Float default).
        dump = self.tmp / "dump"
        dump.mkdir()
        (dump / "manifest.json").write_text("{}", encoding="utf-8")
        out = self.run_script("build_shader_pack.ps1", "-Dump", str(dump), "-OutDir", str(self.tmp / "out"))
        self.assertIn(f'pack-rdna2 "{dump}" --manifest "{dump / "manifest.json"}" --best-effort --out', out)
        self.assertNotIn("pack_rdna2_reasons", out)
        self.assertNotIn("--unresolved-reasons", out)
        self.assertIn("--unresolved-sources --verify-pack", out)
        self.assertFalse((self.tmp / "out").exists(), "dry run must not create the output directory")
        other = self.tmp / "other.json"
        other.write_text("{}", encoding="utf-8")
        out = self.run_script("build_shader_pack.ps1", "-Dump", str(dump), "-OutDir", str(self.tmp / "out"),
                              "-Manifest", str(other))
        self.assertIn(f'--manifest "{other}"', out)
        (dump / "manifest.json").unlink()
        out = self.run_script("build_shader_pack.ps1", "-Dump", str(dump), "-OutDir", str(self.tmp / "out"))
        self.assertNotIn("--manifest", out)
        self.assertIn("no manifest.json", out)

    def test_build_shader_pack_records_build_info(self) -> None:
        # The lineage record (commit, dump, merge inputs, flags) a future pack is traced back by; a dry run only prints it.
        dump = self.tmp / "dump"
        dump.mkdir()
        (dump / "manifest.json").write_text("{}", encoding="utf-8")
        old = self.tmp / "old.wgsl.pack"
        old.write_bytes(b"12345")
        out_dir = self.tmp / "out"
        out = self.run_script("build_shader_pack.ps1", "-Dump", str(dump), "-OutDir", str(out_dir), "-MergeWith", str(old))
        self.assertIn(f"build-info.json -> {out_dir / 'build-info.json'}", out)
        info = json.loads(out[out.index("{"):out.rindex("}") + 1])
        self.assertEqual(info["schema"], "playgta6-shader-pack-build-info")
        self.assertEqual(info["status"], "dry-run")
        self.assertRegex(info["commit"], r"^[0-9a-f]{40}$")
        self.assertEqual(info["dump"], str(dump))
        self.assertEqual(info["manifest"], str(dump / "manifest.json"))
        self.assertEqual([m["path"] for m in info["merge_with"]], [str(old)])
        self.assertEqual(info["merge_with"][0]["bytes"], 5)
        self.assertTrue(info["flags"]["best_effort"])
        self.assertTrue(info["flags"]["prefer_first"])
        self.assertEqual(info["merged"], str(out_dir / "merged.wgsl.pack"))
        self.assertFalse(out_dir.exists(), "dry run must not write build-info.json")

    def test_build_shader_pack_verify_plans_the_wgsl_check(self) -> None:
        dump = self.tmp / "dump"
        dump.mkdir()
        out_dir = self.tmp / "out"
        out = self.run_script("build_shader_pack.ps1", "-Dump", str(dump), "-OutDir", str(out_dir))
        self.assertNotIn("check_shader_pack.py", out)
        out = self.run_script("build_shader_pack.ps1", "-Dump", str(dump), "-OutDir", str(out_dir), "-Verify")
        self.assertIn(f"python tools/check_shader_pack.py <final pack> --json-out {out_dir / 'wgsl-check.json'}", out)
        info = json.loads(out[out.index("{"):out.rindex("}") + 1])
        self.assertTrue(info["flags"]["verify"])
        self.assertEqual(info["wgsl_check"], str(out_dir / "wgsl-check.json"))

    def test_build_shader_pack_forwards_ir_opt_bisect_flags(self) -> None:
        # ROADMAP S4: bisect a shader regression by rebuilding the pack with IR passes off.
        dump = self.tmp / "dump"
        dump.mkdir()
        out_dir = self.tmp / "out"
        out = self.run_script("build_shader_pack.ps1", "-Dump", str(dump), "-OutDir", str(out_dir))
        self.assertNotIn("--no-ir-opt", out)
        self.assertNotIn("--strict-wgsl", out)
        out = self.run_script("build_shader_pack.ps1", "-Dump", str(dump), "-OutDir", str(out_dir), "-NoIrOpt",
                              "-IrOptDisable", "oneshot_loop_opt,ro_hoist", "-NoWgslMinify", "-StrictWgsl")
        self.assertIn("--target browser --no-ir-opt --ir-opt-disable oneshot_loop_opt,ro_hoist --no-wgsl-minify --strict-wgsl >", out)
        flags = json.loads(out[out.index("{"):out.rindex("}") + 1])["flags"]
        self.assertTrue(flags["no_ir_opt"] and flags["no_wgsl_minify"] and flags["strict_wgsl"])
        self.assertEqual(flags["ir_opt_disable"], "oneshot_loop_opt,ro_hoist")

    def test_build_shader_pack_auto_discovers_work_sample_type_hints(self) -> None:
        # Copy build_shader_pack.ps1 into an isolated fake repo so we can test work/sample_type_hints.json
        # auto-discovery and -NoSampleTypeHints without touching the real repo workspace.
        fake_repo = self.tmp / "fake_repo"
        (fake_repo / "tools").mkdir(parents=True)
        (fake_repo / "work").mkdir(parents=True)
        script = fake_repo / "tools" / "build_shader_pack.ps1"
        shutil.copy2(REPO_ROOT / "tools" / "build_shader_pack.ps1", script)
        subprocess.run(["git", "init", "-q", str(fake_repo)], check=True)
        subprocess.run(["git", "-C", str(fake_repo), "config", "user.email", "test@example.com"], check=True)
        subprocess.run(["git", "-C", str(fake_repo), "config", "user.name", "Test"], check=True)
        (fake_repo / "README.md").write_text("hi\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(fake_repo), "add", "README.md"], check=True)
        subprocess.run(["git", "-C", str(fake_repo), "commit", "-q", "-m", "init"], check=True)

        dump = self.tmp / "dump"
        dump.mkdir()
        hints = fake_repo / "work" / "sample_type_hints.json"
        hints.write_text('{"version": 1, "hints": []}\n', encoding="utf-8")

        def run_fake(*args: str) -> str:
            r = subprocess.run(
                [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
                 str(script), "-DryRun", "-Dump", str(dump), "-OutDir", str(self.tmp / "out"), *args],
                capture_output=True, text=True, timeout=60, cwd=str(fake_repo),
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            return r.stdout + r.stderr

        out_auto = run_fake()
        self.assertIn("[pack] auto-using work/sample_type_hints.json", out_auto)
        self.assertIn(f'--sample-type-hints "{hints.resolve()}"', out_auto)

        out_no = run_fake("-NoSampleTypeHints")
        self.assertNotIn("[pack] auto-using work/sample_type_hints.json", out_no)
        self.assertNotIn("--sample-type-hints", out_no)

        explicit = self.tmp / "custom_hints.json"
        explicit.write_text('{"version": 1, "hints": []}\n', encoding="utf-8")
        out_explicit = run_fake("-SampleTypeHints", str(explicit))
        self.assertNotIn("[pack] auto-using work/sample_type_hints.json", out_explicit)
        self.assertIn(f'--sample-type-hints "{explicit.resolve()}"', out_explicit)

if __name__ == "__main__":
    unittest.main()
