"""Unit and integration tests for tools/artifact_stamps.py and build/launch freshness wiring."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import artifact_stamps  # noqa: E402
import run_browser_boot  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return proc.stdout.strip()


def _init_temp_git_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "user.name", "Test Runner")
    for rel, content in (
        ("runtime/core.cpp", "int core() { return 1; }\n"),
        ("recomp/src/lib.rs", "pub fn lift() -> u32 { 1 }\n"),
        ("shaders/src/lib.rs", "pub fn translate() -> u32 { 1 }\n"),
        ("web/index.html", "<!doctype html><title>test</title>\n"),
        ("server/serve_local.py", "# stub\n"),
        ("docs/README.md", "# docs\n"),
        ("tests/smoke.py", "pass\n"),
    ):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "initial")
    return root


class TestArtifactStamps(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _assert_no_host_paths(self, obj: object, repo: Path) -> None:
        raw = json.dumps(obj) if not isinstance(obj, str) else obj
        self.assertNotIn(str(repo), raw)
        self.assertNotIn(str(repo).replace("\\", "/"), raw)
        self.assertNotIn(str(self.base), raw)
        self.assertNotRegex(raw, r"[A-Za-z]:\\")
        self.assertNotRegex(raw, r"/(?:Users|home|tmp|var|opt|root)/")

    def test_wasm_stamp_fresh_and_web_only_edits_stay_fresh(self) -> None:
        repo = _init_temp_git_repo(self.base / "repo")
        dist = repo / "web" / "dist"
        dist.mkdir(parents=True)
        (dist / "runtime.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
        (dist / "guest_part_0.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")

        stamp_path = artifact_stamps.write_wasm_stamp(dist, repo_root=repo)
        self.assertEqual(stamp_path, dist / "build-stamp.json")
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
        self.assertEqual(stamp["schema_version"], 1)
        self.assertEqual(stamp["git_head"], _git(repo, "rev-parse", "HEAD"))
        self.assertEqual(stamp["runtime_tree"], _git(repo, "rev-parse", "HEAD:runtime"))
        self.assertEqual(stamp["recomp_tree"], _git(repo, "rev-parse", "HEAD:recomp"))
        self.assertTrue(stamp["has_guest_modules"])
        self.assertTrue(stamp["built_at"].endswith("Z"))

        report = artifact_stamps.check_repo_artifacts_staleness(repo, repo / "web")
        self.assertTrue(report["checked"])
        self.assertTrue(report["ok"])
        self.assertFalse(report["hasStale"])
        self.assertEqual(report["staleStages"], [])
        self.assertEqual(report["stages"]["runtime"]["status"], "fresh")
        self.assertEqual(report["stages"]["recomp"]["status"], "fresh")
        self.assertIsNone(report["wasmStaleWarning"])

        # Editing and committing web/, server/, docs/, and tests/ must NOT invalidate stamps!
        (repo / "web" / "index.html").write_text("<h1>updated UI</h1>\n", encoding="utf-8")
        (repo / "server" / "serve_local.py").write_text("# updated\n", encoding="utf-8")
        (repo / "docs" / "README.md").write_text("# updated docs\n", encoding="utf-8")
        (repo / "tests" / "smoke.py").write_text("assert True\n", encoding="utf-8")
        _git(repo, "add", ".")
        _git(repo, "commit", "-q", "-m", "web/server/docs/tests only")

        report_after = artifact_stamps.check_repo_artifacts_staleness(repo, repo / "web")
        self.assertTrue(report_after["ok"])
        self.assertFalse(report_after["hasStale"])
        self.assertEqual(report_after["stages"]["runtime"]["status"], "fresh")
        self.assertEqual(report_after["stages"]["recomp"]["status"], "fresh")
        self._assert_no_host_paths(report_after, repo)

    def test_runtime_and_recomp_staleness_and_commits_behind(self) -> None:
        repo = _init_temp_git_repo(self.base / "repo")
        dist = repo / "web" / "dist"
        dist.mkdir(parents=True)
        (dist / "runtime.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
        artifact_stamps.write_wasm_stamp(dist, repo_root=repo, has_guest_modules=True)

        # Two commits to runtime/ -> only runtime becomes stale (2 commits behind).
        for n in (2, 3):
            (repo / "runtime" / "core.cpp").write_text(f"int core() {{ return {n}; }}\n", encoding="utf-8")
            _git(repo, "add", "runtime")
            _git(repo, "commit", "-q", "-m", f"runtime change {n}")

        report = artifact_stamps.check_repo_artifacts_staleness(repo, repo / "web")
        self.assertFalse(report["ok"])
        self.assertTrue(report["hasStale"])
        self.assertEqual(report["staleStages"], ["runtime"])
        self.assertEqual(report["stages"]["runtime"]["status"], "stale")
        self.assertEqual(report["stages"]["runtime"]["commitsBehind"], 2)
        self.assertIn("fast", report["stages"]["runtime"]["estimatedRebuildCost"])
        self.assertEqual(report["stages"]["runtime"]["rebuildCommand"], r".\tools\play_local.ps1")
        self.assertEqual(report["stages"]["recomp"]["status"], "fresh")
        self.assertIsNotNone(report["wasmStaleWarning"])
        assert report["wasmStaleWarning"] is not None
        self.assertIn("runtime", report["wasmStaleWarning"])
        self.assertIn("2 commits behind", report["wasmStaleWarning"])
        self._assert_no_host_paths(report, repo)

        err_text = artifact_stamps.format_staleness_error(report)
        self.assertIn("runtime", err_text)
        self.assertIn(r".\tools\play_local.ps1", err_text)
        self.assertIn("--allow-stale", err_text)
        self._assert_no_host_paths(err_text, repo)

        # Now commit a recomp/ change too -> both runtime and recomp stale.
        (repo / "recomp" / "src" / "lib.rs").write_text("pub fn lift() -> u32 { 2 }\n", encoding="utf-8")
        _git(repo, "add", "recomp")
        _git(repo, "commit", "-q", "-m", "recomp change")

        report2 = artifact_stamps.check_repo_artifacts_staleness(repo, repo / "web")
        self.assertEqual(report2["staleStages"], ["runtime", "recomp"])
        self.assertEqual(report2["stages"]["recomp"]["commitsBehind"], 1)
        self.assertIn("slow", report2["stages"]["recomp"]["estimatedRebuildCost"])

    def test_dirty_worktree_detected_and_restamp_clears_it(self) -> None:
        repo = _init_temp_git_repo(self.base / "repo")
        dist = repo / "web" / "dist"
        dist.mkdir(parents=True)
        (dist / "runtime.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
        artifact_stamps.write_wasm_stamp(dist, repo_root=repo)

        # Uncommitted edit to runtime/ makes runtime stale (dirty=True).
        (repo / "runtime" / "core.cpp").write_text("int core() { return 99; }\n", encoding="utf-8")
        dirty_report = artifact_stamps.check_repo_artifacts_staleness(repo, repo / "web")
        self.assertEqual(dirty_report["staleStages"], ["runtime"])
        self.assertEqual(dirty_report["stages"]["runtime"]["status"], "stale")
        self.assertTrue(dirty_report["stages"]["runtime"]["dirty"])

        # Re-stamping after rebuilding with the uncommitted edit marks it fresh again.
        artifact_stamps.write_wasm_stamp(dist, repo_root=repo)
        fresh_again = artifact_stamps.check_repo_artifacts_staleness(repo, repo / "web")
        self.assertTrue(fresh_again["ok"])
        self.assertEqual(fresh_again["staleStages"], [])

    def test_unstamped_wasm_and_real_shader_pack_vs_synthetic_skips(self) -> None:
        repo = _init_temp_git_repo(self.base / "repo")
        dist = repo / "web" / "dist"
        dist.mkdir(parents=True)
        (dist / "runtime.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")

        # Unstamped runtime.wasm -> unstamped runtime & recomp.
        rep = artifact_stamps.check_repo_artifacts_staleness(repo, repo / "web")
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["staleStages"], ["runtime", "recomp"])
        self.assertEqual(rep["stages"]["runtime"]["status"], "unstamped")
        self.assertEqual(rep["stages"]["recomp"]["status"], "unstamped")

        # Stamp wasm so only shader pack is tested next.
        artifact_stamps.write_wasm_stamp(dist, repo_root=repo)

        shaders_dir = repo / "local-data" / "shaders"
        shaders_dir.mkdir(parents=True)

        # Tiny fallback.wgsl.pack (and even >1 MiB fallback.wgsl.pack) must NEVER block.
        fallback = shaders_dir / "fallback.wgsl.pack"
        fallback.write_bytes(b"WGPK" + b"\x00" * (1024 * 1024 + 64))
        rep_fb = artifact_stamps.check_repo_artifacts_staleness(repo, repo / "web", fallback)
        self.assertTrue(rep_fb["ok"])
        self.assertEqual(rep_fb["stages"]["shaders"]["status"], "skipped")

        # Small synthetic splash.wgsl.pack <= 1 MiB must NEVER block.
        tiny_splash = shaders_dir / "splash.wgsl.pack"
        tiny_splash.write_bytes(b"WGPK" + b"\x00" * 1024)
        rep_tiny = artifact_stamps.check_repo_artifacts_staleness(repo, repo / "web", tiny_splash)
        self.assertTrue(rep_tiny["ok"])
        self.assertEqual(rep_tiny["stages"]["shaders"]["status"], "skipped")

        # Real >1 MiB splash.wgsl.pack inside repo without stamp -> unstamped!
        real_splash = shaders_dir / "splash.wgsl.pack"
        real_splash.write_bytes(b"WGPK" + b"\x00" * (1024 * 1024 + 16))
        rep_unstamped = artifact_stamps.check_repo_artifacts_staleness(repo, repo / "web", real_splash)
        self.assertFalse(rep_unstamped["ok"])
        self.assertEqual(rep_unstamped["staleStages"], ["shaders"])
        self.assertEqual(rep_unstamped["stages"]["shaders"]["status"], "unstamped")
        self.assertEqual(rep_unstamped["stages"]["shaders"]["packName"], "splash.wgsl.pack")
        self._assert_no_host_paths(rep_unstamped, repo)

        # Stamp real_splash -> fresh!
        stamp_file = artifact_stamps.write_shader_pack_stamp(
            real_splash, repo_root=repo, manifest_used=True
        )
        self.assertEqual(stamp_file, Path(f"{real_splash}.stamp.json"))
        stamp_data = json.loads(stamp_file.read_text(encoding="utf-8"))
        self.assertEqual(stamp_data["schema_version"], 1)
        self.assertTrue(stamp_data["manifest_used"])
        self.assertEqual(stamp_data["shaders_tree"], _git(repo, "rev-parse", "HEAD:shaders"))

        rep_fresh = artifact_stamps.check_repo_artifacts_staleness(repo, repo / "web", real_splash)
        self.assertTrue(rep_fresh["ok"])
        self.assertEqual(rep_fresh["stages"]["shaders"]["status"], "fresh")
        self.assertTrue(rep_fresh["stages"]["shaders"]["manifestUsed"])

        # Commit a shaders/ change -> stale!
        (repo / "shaders" / "src" / "lib.rs").write_text("pub fn translate() -> u32 { 2 }\n", encoding="utf-8")
        _git(repo, "add", "shaders")
        _git(repo, "commit", "-q", "-m", "shaders fix")

        rep_stale = artifact_stamps.check_repo_artifacts_staleness(repo, repo / "web", real_splash)
        self.assertFalse(rep_stale["ok"])
        self.assertEqual(rep_stale["staleStages"], ["shaders"])
        self.assertEqual(rep_stale["stages"]["shaders"]["status"], "stale")
        self.assertEqual(rep_stale["stages"]["shaders"]["commitsBehind"], 1)
        self.assertIsNotNone(rep_stale["shaderPackStaleWarning"])
        assert rep_stale["shaderPackStaleWarning"] is not None
        self.assertIn(r".\tools\build_shader_pack.ps1", rep_stale["shaderPackStaleWarning"])
        self._assert_no_host_paths(rep_stale, repo)

    def test_temp_dir_outside_repo_and_non_git_degrade_gracefully(self) -> None:
        # 1. Temp web_dir + >1 MiB shader pack outside repo_root -> skipped without running git.
        repo = _init_temp_git_repo(self.base / "repo")
        ext_web = self.base / "ext_web"
        (ext_web / "dist").mkdir(parents=True)
        (ext_web / "dist" / "runtime.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
        ext_pack = self.base / "ext_splash.wgsl.pack"
        ext_pack.write_bytes(b"WGPK" + b"\x00" * (1024 * 1024 + 64))

        git_called = False

        def fail_if_called(_r: Path, _a: object) -> tuple[int, str]:
            nonlocal git_called
            git_called = True
            return 1, ""

        rep_ext = artifact_stamps.check_repo_artifacts_staleness(
            repo, ext_web, ext_pack, git_runner=fail_if_called
        )
        self.assertFalse(git_called)
        self.assertFalse(rep_ext["checked"])
        self.assertTrue(rep_ext["ok"])

        # 2. Non-git directory degrades gracefully.
        non_git = self.base / "not_a_git_repo"
        (non_git / "web" / "dist").mkdir(parents=True)
        (non_git / "web" / "dist" / "runtime.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
        rep_nongit = artifact_stamps.check_repo_artifacts_staleness(non_git, non_git / "web")
        self.assertFalse(rep_nongit["checked"])
        self.assertFalse(rep_nongit["gitAvailable"])
        self.assertTrue(rep_nongit["ok"])

    def test_interstage_sidecar_and_pipeline_dump_auto_detection(self) -> None:
        repo = _init_temp_git_repo(self.base / "repo")
        pack = repo / "work" / "shader-packs" / "abc" / "merged.wgsl.pack"
        pack.parent.mkdir(parents=True)
        pack.write_bytes(b"WGPK" + b"\x00" * 32)
        reflect = Path(f"{pack}.reflect.json")
        reflect.write_text(
            json.dumps(
                {
                    "schema": "playgta6-stage-reflection",
                    "version": 3,
                    "stages": {
                        "0x1111": {
                            "stage": "fragment",
                            "bindings": [],
                            "ps_inputs": [{"semantic_reg": 0, "location": 0, "mask": 15}],
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        out = artifact_stamps.write_interstage_sidecar_if_present(pack)
        self.assertEqual(out, Path(f"{pack}.interstage.json"))
        assert out is not None
        doc = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(len(doc["stages"]), 1)

        # Auto-detect prefers work/pipeline_dump_* with manifest.json over one without.
        d1 = repo / "work" / "pipeline_dump_old"
        d1.mkdir(parents=True)
        (d1 / "manifest.json").write_text("{}", encoding="utf-8")
        d2 = repo / "work" / "pipeline_dump_no_manifest"
        d2.mkdir(parents=True)
        os.utime(d1, (1_700_000_000, 1_700_000_000))
        os.utime(d2, (1_700_001_000, 1_700_001_000))
        found = artifact_stamps.find_latest_pipeline_dump(repo)
        self.assertEqual(found, d1)

    def test_run_browser_boot_server_cmd_and_shader_staging_includes_stamp_and_interstage(self) -> None:
        cmd_default = run_browser_boot.build_server_cmd(
            repo=REPO_ROOT,
            host="127.0.0.1",
            port=8000,
            web_dir=REPO_ROOT / "web",
            data_dir=REPO_ROOT / "local-data",
            boot_dir=None,
            game_dir=None,
            shaders_dir=None,
        )
        self.assertNotIn("--allow-stale", cmd_default)

        cmd_allow = run_browser_boot.build_server_cmd(
            repo=REPO_ROOT,
            host="127.0.0.1",
            port=8000,
            web_dir=REPO_ROOT / "web",
            data_dir=REPO_ROOT / "local-data",
            boot_dir=None,
            game_dir=None,
            shaders_dir=None,
            allow_stale=True,
        )
        self.assertIn("--allow-stale", cmd_allow)

        pack_dir = self.base / "packs"
        stage_dir = self.base / "staged"
        pack_dir.mkdir()
        pack = pack_dir / "merged.wgsl.pack"
        pack.write_bytes(b"WGPK" + b"\x00" * 16)
        Path(f"{pack}.reflect.json").write_text("{}", encoding="utf-8")
        Path(f"{pack}.interstage.json").write_text("{}", encoding="utf-8")
        Path(f"{pack}.stamp.json").write_text("{}", encoding="utf-8")

        entries = run_browser_boot.plan_shader_staging(pack, stage_dir, prefer_in_place=False)
        kinds = {e["kind"] for e in entries}
        self.assertIn("shader_pack", kinds)
        self.assertIn("stage_reflection", kinds)
        self.assertIn("stage_interstage", kinds)
        self.assertIn("shader_stamp", kinds)


@unittest.skipUnless(
    sys.platform == "win32" and shutil.which("powershell") is not None,
    "PowerShell script tests run on Windows with powershell.exe",
)
class TestPlayLocalAutoRepackPowerShell(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.repo = _init_temp_git_repo(self.base / "repo")
        tools_dst = self.repo / "tools"
        tools_dst.mkdir(parents=True, exist_ok=True)
        for name in (
            "play_local.ps1",
            "build_shader_pack.ps1",
            "artifact_stamps.py",
            "repo_update.py",
            "emsdk_locator.py",
        ):
            src = REPO_ROOT / "tools" / name
            if src.is_file():
                shutil.copy2(src, tools_dst / name)

        self.fake_exe = self.base / "game.exe"
        self.fake_exe.write_bytes(b"MZ")
        self.fake_game_dir = self.base / "game_pkg"
        self.fake_game_dir.mkdir()
        self.pack = self.repo / "work" / "splash.wgsl.pack"
        self.pack.parent.mkdir(parents=True, exist_ok=True)
        self.pack.write_bytes(b"WGPK" + b"\x00" * 128)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _run_ps1(self, script: Path, *extra_args: str, env_overrides: dict[str, str] | None = None):
        env = os.environ.copy()
        for key in (
            "PLAYGTA6_EXE",
            "GTA6_GAME_DIR",
            "PLAYGTA6_SHADER_PACK",
            "PLAYGTA6_NATIVE_SHADER_PACK",
            "PLAYGTA6_PIPELINE_DUMP",
            "PLAYGTA6_PREBUILT_WEB_DIR",
        ):
            env.pop(key, None)
        if env_overrides:
            env.update(env_overrides)
        return subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(script),
                *extra_args,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=30,
        )

    def test_build_shader_pack_dry_run_prints_stamp_command_and_writes_nothing(self) -> None:
        dump_dir = self.base / "dump"
        dump_dir.mkdir()
        (dump_dir / "manifest.json").write_text("{}", encoding="utf-8")
        out_dir = self.repo / "work" / "shader-packs" / "drytest"
        proc = self._run_ps1(
            self.repo / "tools" / "build_shader_pack.ps1",
            "-Dump",
            str(dump_dir),
            "-OutDir",
            str(out_dir),
            "-MergeWith",
            str(self.pack),
            "-DryRun",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("artifact_stamps.py write-shader-stamp", proc.stdout)
        self.assertIn("--emit-interstage", proc.stdout)
        self.assertIn("--manifest-used", proc.stdout)
        self.assertFalse(out_dir.exists())

    def test_play_local_dry_run_auto_repacks_stale_pack_when_dump_available(self) -> None:
        dump_dir = self.repo / "work" / "pipeline_dump_20261130"
        dump_dir.mkdir(parents=True)
        (dump_dir / "manifest.json").write_text("{}", encoding="utf-8")

        # Pack has no stamp -> stale/unstamped -> should auto-detect work/pipeline_dump_* and dry-run repack.
        proc = self._run_ps1(
            self.repo / "tools" / "play_local.ps1",
            "-Exe",
            str(self.fake_exe),
            "-GameDir",
            str(self.fake_game_dir),
            "-ShaderPack",
            str(self.pack),
            "-DryRun",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("stale shader pack detected", proc.stdout)
        self.assertIn("auto-repacking with pipeline dump", proc.stdout)
        self.assertIn("pack-rdna2", proc.stdout)
        self.assertNotIn("pack_rdna2_reasons", proc.stdout)
        self.assertIn("merged.wgsl.pack", proc.stdout)
        self.assertNotIn("--allow-stale", proc.stdout)

    def test_play_local_fails_clearly_when_stale_and_no_dump_available(self) -> None:
        proc = self._run_ps1(
            self.repo / "tools" / "play_local.ps1",
            "-Exe",
            str(self.fake_exe),
            "-GameDir",
            str(self.fake_game_dir),
            "-ShaderPack",
            str(self.pack),
            "-DryRun",
        )
        self.assertNotEqual(proc.returncode, 0)
        combined = proc.stdout + "\n" + proc.stderr
        self.assertIn("no pipeline dump directory was found", combined)
        self.assertIn("-SkipShaderRepack", combined)
        self.assertIn("-AllowStale", combined)

    def test_play_local_skip_shader_repack_and_allow_stale_forward_flag(self) -> None:
        for flag in ("-SkipShaderRepack", "-AllowStale"):
            with self.subTest(flag=flag):
                proc = self._run_ps1(
                    self.repo / "tools" / "play_local.ps1",
                    "-Exe",
                    str(self.fake_exe),
                    "-GameDir",
                    str(self.fake_game_dir),
                    "-ShaderPack",
                    str(self.pack),
                    flag,
                    "-DryRun",
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("--allow-stale", proc.stdout)
                self.assertNotIn("pack-rdna2", proc.stdout)

    def test_play_local_fresh_stamped_pack_skips_repack_and_no_allow_stale(self) -> None:
        artifact_stamps.write_shader_pack_stamp(self.pack, repo_root=self.repo, manifest_used=True)
        proc = self._run_ps1(
            self.repo / "tools" / "play_local.ps1",
            "-Exe",
            str(self.fake_exe),
            "-GameDir",
            str(self.fake_game_dir),
            "-ShaderPack",
            str(self.pack),
            "-DryRun",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("auto-repacking", proc.stdout)
        self.assertNotIn("pack-rdna2", proc.stdout)
        self.assertNotIn("--allow-stale", proc.stdout)


if __name__ == "__main__":
    unittest.main()
