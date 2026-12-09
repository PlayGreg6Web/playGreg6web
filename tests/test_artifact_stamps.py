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

    def test_check_wasm_stamp_and_reuse_side_modules_readiness(self) -> None:
        repo = _init_temp_git_repo(self.base / "repo")
        dist = repo / "web" / "dist"
        dist.mkdir(parents=True)

        # 1. Missing runtime.wasm & runtime.js -> missing/stale.
        rep_missing = artifact_stamps.check_wasm_stamp_staleness(repo, dist)
        self.assertFalse(rep_missing["ok"])
        self.assertTrue(rep_missing["stale"])
        self.assertEqual(rep_missing["status"], "missing")
        self.assertEqual(rep_missing["missingFiles"], ["runtime.wasm", "runtime.js"])
        self.assertFalse(rep_missing["guestManifestPresent"])
        self.assertFalse(rep_missing["canReuseSideModules"])
        self._assert_no_host_paths(rep_missing, repo)

        # 2. Present + stamped + guest_manifest.json + side module -> fresh & reusable.
        (dist / "runtime.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
        (dist / "runtime.js").write_text("// stub\n", encoding="utf-8")
        (dist / "guest_part_0.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
        (dist / "guest_manifest.json").write_text(
            json.dumps(
                {
                    "sideModules": ["guest_part_0.wasm"],
                    "sideModulesFingerprint": "abcdef0123456789",
                }
            ),
            encoding="utf-8",
        )
        artifact_stamps.write_wasm_stamp(dist, repo_root=repo, has_guest_modules=True)

        rep_fresh = artifact_stamps.check_wasm_stamp_staleness(repo, dist)
        self.assertTrue(rep_fresh["ok"])
        self.assertFalse(rep_fresh["stale"])
        self.assertEqual(rep_fresh["status"], "fresh")
        self.assertTrue(rep_fresh["guestManifestPresent"])
        self.assertTrue(rep_fresh["sideModulesReady"])
        self.assertEqual(rep_fresh["sideModulesFingerprint"], "abcdef0123456789")
        self.assertTrue(rep_fresh["canReuseSideModules"])
        self._assert_no_host_paths(rep_fresh, repo)

        rc_fresh = artifact_stamps.main(["check-wasm-stamp", "--out-dir", str(dist), "--repo", str(repo)])
        self.assertEqual(rc_fresh, 0)

        # 3. Runtime-only edit -> stale runtime, fresh recomp -> canReuseSideModules stays True!
        (repo / "runtime" / "core.cpp").write_text("int core() { return 42; }\n", encoding="utf-8")
        rep_rt = artifact_stamps.check_wasm_stamp_staleness(repo, dist)
        self.assertFalse(rep_rt["ok"])
        self.assertTrue(rep_rt["stale"])
        self.assertEqual(rep_rt["status"], "stale")
        self.assertEqual(rep_rt["staleStages"], ["runtime"])
        self.assertTrue(rep_rt["canReuseSideModules"])
        self._assert_no_host_paths(rep_rt, repo)

        rc_rt = artifact_stamps.main(["check-wasm-stamp", "--out-dir", str(dist), "--repo", str(repo)])
        self.assertEqual(rc_rt, 1)

        # 4. Recomp edit -> recomp stale -> canReuseSideModules becomes False.
        (repo / "recomp" / "src" / "lib.rs").write_text("pub fn lift() -> u32 { 99 }\n", encoding="utf-8")
        rep_recomp = artifact_stamps.check_wasm_stamp_staleness(repo, dist)
        self.assertEqual(rep_recomp["staleStages"], ["runtime", "recomp"])
        self.assertFalse(rep_recomp["canReuseSideModules"])

        # 5. Corrupt build-stamp.json -> unstamped with crisp stampError diagnostic.
        (dist / "build-stamp.json").write_text("{corrupt", encoding="utf-8")
        rep_corrupt = artifact_stamps.check_wasm_stamp_staleness(repo, dist)
        self.assertEqual(rep_corrupt["status"], "unstamped")
        self.assertEqual(rep_corrupt["stages"]["runtime"].get("stampError"), "corrupt stamp JSON")
        self.assertIn("corrupt stamp JSON", rep_corrupt["warning"] or "")
        self._assert_no_host_paths(rep_corrupt, repo)

    def test_delta_merged_shader_pack_stamp_and_scoped_git_queries(self) -> None:
        repo = _init_temp_git_repo(self.base / "repo")
        pack_dir = repo / "work" / "shader-packs" / "abc12345"
        pack_dir.mkdir(parents=True)
        pack = pack_dir / "merged.wgsl.pack"
        pack.write_bytes(b"WGPK" + b"\x00" * (1024 * 1024 + 64))
        (pack_dir / "build-info.json").write_text(
            json.dumps(
                {
                    "schema": "playgta6-shader-pack-build-info",
                    "version": 1,
                    "status": "done",
                    "dump": str(repo / "work" / "pipeline_dump_1"),
                    "flags": {"delta_pack": True, "prefer_first": True, "manifest": True},
                }
            ),
            encoding="utf-8",
        )
        dump = repo / "work" / "pipeline_dump_1"
        dump.mkdir(parents=True)
        (dump / "manifest.json").write_text("{}", encoding="utf-8")

        # Write stamp and verify delta_pack/merged booleans are captured with zero host paths.
        stamp_file = artifact_stamps.write_shader_pack_stamp(pack, repo_root=repo, manifest_used=True)
        stamp_doc = json.loads(stamp_file.read_text(encoding="utf-8"))
        self.assertTrue(stamp_doc.get("delta_pack"))
        self.assertTrue(stamp_doc.get("merged"))
        self.assertTrue(stamp_doc.get("manifest_used"))
        self._assert_no_host_paths(stamp_doc, repo)

        # Dirty runtime/ must NOT cause shader-only stamp checks to diff runtime/ or recomp/.
        (repo / "runtime" / "core.cpp").write_text("int core() { return 777; }\n", encoding="utf-8")
        git_calls: list[list[str]] = []

        def recording_git(root: Path, args: object) -> tuple[int, str]:
            arg_list = list(args)  # type: ignore[arg-type]
            git_calls.append(arg_list)
            return artifact_stamps._default_git_runner(root, arg_list)

        rep_fresh = artifact_stamps.check_shader_pack_staleness(repo, pack, git_runner=recording_git)
        self.assertTrue(rep_fresh["ok"])
        self.assertFalse(rep_fresh["stale"])
        self.assertEqual(rep_fresh["status"], "fresh")
        self.assertTrue(rep_fresh["stage"].get("deltaPack"))
        self.assertTrue(rep_fresh["stage"].get("merged"))
        self.assertEqual(rep_fresh["autoPipelineDump"], str(dump))
        for call in git_calls:
            self.assertNotIn("runtime", call)
            self.assertNotIn("recomp", call)
            self.assertNotIn("HEAD:runtime", call)
            self.assertNotIn("HEAD:recomp", call)

        # check-shader-stamp CLI returns 0 for fresh pack and 1 for missing pack.
        self.assertEqual(
            artifact_stamps.main(["check-shader-stamp", "--pack", str(pack), "--repo", str(repo)]),
            0,
        )
        missing_pack = pack_dir / "does-not-exist.wgsl.pack"
        rep_missing = artifact_stamps.check_shader_pack_staleness(repo, missing_pack)
        self.assertEqual(rep_missing["status"], "missing")
        self.assertTrue(rep_missing["stale"])
        self.assertFalse(rep_missing["ok"])
        self.assertEqual(
            artifact_stamps.main(["check-shader-stamp", "--pack", str(missing_pack), "--repo", str(repo)]),
            1,
        )

        # Untracked file inside a brand-new subdirectory under shaders/ must mark pack stale!
        new_sub = repo / "shaders" / "src" / "new_pass"
        new_sub.mkdir(parents=True)
        new_file = new_sub / "fix.rs"
        new_file.write_text("pub fn fix() -> u32 { 1 }\n", encoding="utf-8")
        rep_untracked = artifact_stamps.check_shader_pack_staleness(repo, pack)
        self.assertTrue(rep_untracked["stale"])
        self.assertTrue(rep_untracked["stage"]["dirty"])

        # Re-stamping with the untracked file marks it fresh; editing that file makes it stale again!
        artifact_stamps.write_shader_pack_stamp(pack, repo_root=repo, manifest_used=True)
        self.assertFalse(artifact_stamps.check_shader_pack_staleness(repo, pack)["stale"])
        new_file.write_text("pub fn fix() -> u32 { 2 }\n", encoding="utf-8")
        self.assertTrue(artifact_stamps.check_shader_pack_staleness(repo, pack)["stale"])

        # Corrupt <pack>.stamp.json reports clear stampError.
        stamp_file.write_text("not-valid-json", encoding="utf-8")
        rep_corrupt = artifact_stamps.check_shader_pack_staleness(repo, pack)
        self.assertTrue(rep_corrupt["stale"])
        self.assertEqual(rep_corrupt["status"], "unstamped")
        self.assertEqual(rep_corrupt["stage"].get("stampError"), "corrupt stamp JSON")
        self.assertIn("corrupt stamp JSON", rep_corrupt["warning"] or "")

    def test_merged_pack_stamp_records_the_source_packs_translator_commits(self) -> None:
        repo = _init_temp_git_repo(self.base / "repo")
        packs = repo / "work" / "packs"
        packs.mkdir(parents=True)
        old, older, unstamped = "1" * 40, "2" * 40, packs / "plain.wgsl.pack"
        base = packs / "base.wgsl.pack"
        base.write_bytes(b"WGPK")
        Path(f"{base}.stamp.json").write_text(
            json.dumps({"schema_version": 1, "git_head": old, "source_git_heads": [older, old, "garbage"]}),
            encoding="utf-8",
        )
        unstamped.write_bytes(b"WGPK")
        part = packs / "std.wgsl.pack"
        part.write_bytes(b"WGPK")
        artifact_stamps.write_shader_pack_stamp(part, repo_root=repo, manifest_used=True)
        head = json.loads(Path(f"{part}.stamp.json").read_text(encoding="utf-8"))["git_head"]

        merged = packs / "merged.wgsl.pack"
        merged.write_bytes(b"WGPK")
        rc = artifact_stamps.main(["write-shader-stamp", "--pack", str(merged), "--repo", str(repo),
                                   "--merged-from", str(part), str(base), str(unstamped), "--manifest-used"])
        self.assertEqual(rc, 0)
        doc = json.loads(Path(f"{merged}.stamp.json").read_text(encoding="utf-8"))
        # Every input commit once, inherited ones included; unstamped inputs and garbage are skipped.
        self.assertEqual(doc["source_git_heads"], [head, old, older])
        self.assertTrue(doc["manifest_used"])
        self._assert_no_host_paths(doc, repo)

        # A plain (unmerged) pack records none.
        self.assertNotIn("source_git_heads", json.loads(Path(f"{part}.stamp.json").read_text(encoding="utf-8")))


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
            "data_root.ps1",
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
        self.pack = self.repo / "work" / "merged.wgsl.pack"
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

    def test_play_local_ps1_parses_cleanly_with_powershell_ast(self) -> None:
        script_path = str(REPO_ROOT / "tools" / "play_local.ps1")
        ps_cmd = (
            "$tokens = $null; $errors = $null; "
            f"[void][System.Management.Automation.Language.Parser]::ParseFile('{script_path}', [ref]$tokens, [ref]$errors); "
            "Write-Output $errors.Count; "
            "if ($errors.Count -gt 0) { $errors | ForEach-Object { Write-Error $_ }; exit 1 }"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip().splitlines()[-1], "0")

    def test_play_local_auto_discovers_newest_merged_pack_without_splash_assumption(self) -> None:
        self.pack.unlink()
        old_dir = self.repo / "work" / "shader-packs" / "aaaa1111"
        new_dir = self.repo / "work" / "shader-packs" / "bbbb2222"
        old_dir.mkdir(parents=True)
        new_dir.mkdir(parents=True)
        old_pack = old_dir / "merged.wgsl.pack"
        new_pack = new_dir / "merged.wgsl.pack"
        old_pack.write_bytes(b"WGPK" + b"\x00" * 128)
        new_pack.write_bytes(b"WGPK" + b"\x00" * 128)
        artifact_stamps.write_shader_pack_stamp(old_pack, repo_root=self.repo, manifest_used=True)
        artifact_stamps.write_shader_pack_stamp(new_pack, repo_root=self.repo, manifest_used=True)
        os.utime(old_pack, (1_700_000_000, 1_700_000_000))
        os.utime(new_pack, (1_700_005_000, 1_700_005_000))

        proc = self._run_ps1(
            self.repo / "tools" / "play_local.ps1",
            "-Exe",
            str(self.fake_exe),
            "-GameDir",
            str(self.fake_game_dir),
            "-DryRun",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn(str(new_pack), proc.stdout)
        self.assertNotIn("splash.wgsl.pack", proc.stdout)

    def test_play_local_from_report_forwards_to_build_shader_pack_for_stale_and_fresh_packs(self) -> None:
        dump_dir = self.repo / "work" / "pipeline_dump_20261201"
        dump_dir.mkdir(parents=True)
        (dump_dir / "manifest.json").write_text("{}", encoding="utf-8")
        report1 = self.base / "diag-1.json"
        report2 = self.base / "boot-report.json"
        report1.write_text(json.dumps({"pipeline_draws": {"entries": [{"hash": "0x1111"}]}}), encoding="utf-8")
        report2.write_text(json.dumps({"pipeline_draws": {"entries": [{"hash": "0x2222"}]}}), encoding="utf-8")

        # 1. Stale pack + single -FromReport -> forwards -FromReport to build_shader_pack.ps1.
        proc_stale = self._run_ps1(
            self.repo / "tools" / "play_local.ps1",
            "-Exe",
            str(self.fake_exe),
            "-GameDir",
            str(self.fake_game_dir),
            "-ShaderPack",
            str(self.pack),
            "-FromReport",
            str(report1),
            "-DryRun",
        )
        self.assertEqual(proc_stale.returncode, 0, proc_stale.stderr)
        self.assertIn("extract_active_shader_hashes.py", proc_stale.stdout)
        self.assertIn("--only-hashes-file", proc_stale.stdout)
        self.assertIn(str(report1), proc_stale.stdout)
        self.assertIn("merged.wgsl.pack", proc_stale.stdout)

        # 2. Fresh stamped pack + comma-separated multi -FromReport -> still runs explicit delta repack.
        artifact_stamps.write_shader_pack_stamp(self.pack, repo_root=self.repo, manifest_used=True)
        proc_fresh = self._run_ps1(
            self.repo / "tools" / "play_local.ps1",
            "-Exe",
            str(self.fake_exe),
            "-GameDir",
            str(self.fake_game_dir),
            "-ShaderPack",
            str(self.pack),
            "-FromReport",
            f"{report1},{report2}",
            "-DryRun",
        )
        self.assertEqual(proc_fresh.returncode, 0, proc_fresh.stderr)
        self.assertIn("delta shader repack requested via -FromReport (2 input(s))", proc_fresh.stdout)
        self.assertIn("extract_active_shader_hashes.py", proc_fresh.stdout)
        self.assertIn(str(report1), proc_fresh.stdout)
        self.assertIn(str(report2), proc_fresh.stdout)

        # 3. Missing -FromReport path fails clearly.
        proc_bad = self._run_ps1(
            self.repo / "tools" / "play_local.ps1",
            "-Exe",
            str(self.fake_exe),
            "-GameDir",
            str(self.fake_game_dir),
            "-ShaderPack",
            str(self.pack),
            "-FromReport",
            str(self.base / "missing-report.json"),
            "-DryRun",
        )
        self.assertNotEqual(proc_bad.returncode, 0)
        self.assertIn("-FromReport input not found", proc_bad.stdout + "\n" + proc_bad.stderr)

    def test_play_local_auto_reuse_side_modules_and_force_rebuild_guard(self) -> None:
        artifact_stamps.write_shader_pack_stamp(self.pack, repo_root=self.repo, manifest_used=True)
        dist = self.repo / "web" / "dist"
        dist.mkdir(parents=True)
        (dist / "runtime.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
        (dist / "runtime.js").write_text("// stub\n", encoding="utf-8")
        (dist / "guest_part_0.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
        (dist / "guest_manifest.json").write_text(
            json.dumps({"sideModules": ["guest_part_0.wasm"], "sideModulesFingerprint": "fp123"}),
            encoding="utf-8",
        )
        boot_dir = self.repo / "work" / "recomp_build"
        boot_dir.mkdir(parents=True)
        (boot_dir / "program-manifest.json").write_text("{}", encoding="utf-8")
        artifact_stamps.write_wasm_stamp(dist, repo_root=self.repo, has_guest_modules=True)

        # 1. Everything fresh -> skips incremental relink (instant launch).
        proc_fresh = self._run_ps1(
            self.repo / "tools" / "play_local.ps1",
            "-Exe",
            str(self.fake_exe),
            "-GameDir",
            str(self.fake_game_dir),
            "-ShaderPack",
            str(self.pack),
            "-DryRun",
            env_overrides={"PLAYGTA6_HOST_RAM_GB": "64"},
        )
        self.assertEqual(proc_fresh.returncode, 0, proc_fresh.stderr)
        self.assertNotIn("build_guest_wasm.py", proc_fresh.stdout)
        self.assertNotIn("--reuse-side-modules", proc_fresh.stdout)

        # 2. Only runtime/ changed -> auto-plans fast incremental relink with --reuse-side-modules!
        (self.repo / "runtime" / "core.cpp").write_text("int core() { return 123; }\n", encoding="utf-8")
        proc_inc = self._run_ps1(
            self.repo / "tools" / "play_local.ps1",
            "-Exe",
            str(self.fake_exe),
            "-GameDir",
            str(self.fake_game_dir),
            "-ShaderPack",
            str(self.pack),
            "-DryRun",
            env_overrides={"PLAYGTA6_HOST_RAM_GB": "64"},
        )
        self.assertEqual(proc_inc.returncode, 0, proc_inc.stderr)
        self.assertIn("incremental runtime relink (--reuse-side-modules", proc_inc.stdout)
        self.assertIn("cmake --build", proc_inc.stdout)
        self.assertIn("--target playgta6_core", proc_inc.stdout)
        self.assertIn("tools/build_guest_wasm.py", proc_inc.stdout)
        self.assertIn("--reuse-side-modules", proc_inc.stdout)
        self.assertNotIn("--rebuild", proc_inc.stdout)

        # 3. -LowRam forwards bounded jobs/link-jobs/pthread-pool-size alongside --reuse-side-modules.
        proc_lr = self._run_ps1(
            self.repo / "tools" / "play_local.ps1",
            "-Exe",
            str(self.fake_exe),
            "-GameDir",
            str(self.fake_game_dir),
            "-ShaderPack",
            str(self.pack),
            "-LowRam",
            "-DryRun",
            env_overrides={"PLAYGTA6_HOST_RAM_GB": "64"},
        )
        self.assertEqual(proc_lr.returncode, 0, proc_lr.stderr)
        self.assertIn("--reuse-side-modules", proc_lr.stdout)
        self.assertIn("--jobs 2", proc_lr.stdout)
        self.assertIn("--link-jobs 1", proc_lr.stdout)
        self.assertIn("--pthread-pool-size 4", proc_lr.stdout)

        # 4. -ForceRebuild bypasses --reuse-side-modules and forwards --rebuild to run_browser_boot.py.
        proc_force = self._run_ps1(
            self.repo / "tools" / "play_local.ps1",
            "-Exe",
            str(self.fake_exe),
            "-GameDir",
            str(self.fake_game_dir),
            "-ShaderPack",
            str(self.pack),
            "-ForceRebuild",
            "-DryRun",
            env_overrides={"PLAYGTA6_HOST_RAM_GB": "64"},
        )
        self.assertEqual(proc_force.returncode, 0, proc_force.stderr)
        self.assertNotIn("--reuse-side-modules", proc_force.stdout)
        self.assertIn("--rebuild", proc_force.stdout)

        # 5. recomp/ changed -> skips pre-link so run_browser_boot.py performs full lift + link.
        (self.repo / "recomp" / "src" / "lib.rs").write_text("pub fn lift() -> u32 { 2 }\n", encoding="utf-8")
        proc_recomp = self._run_ps1(
            self.repo / "tools" / "play_local.ps1",
            "-Exe",
            str(self.fake_exe),
            "-GameDir",
            str(self.fake_game_dir),
            "-ShaderPack",
            str(self.pack),
            "-DryRun",
            env_overrides={"PLAYGTA6_HOST_RAM_GB": "64"},
        )
        self.assertEqual(proc_recomp.returncode, 0, proc_recomp.stderr)
        self.assertIn("recomp/ changed", proc_recomp.stdout)
        self.assertNotIn("tools/build_guest_wasm.py", proc_recomp.stdout)


if __name__ == "__main__":
    unittest.main()
