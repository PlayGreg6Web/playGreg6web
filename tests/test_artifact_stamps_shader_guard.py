"""Unit tests for Wave 5 / R16 shader-pack freshness guards in tools/artifact_stamps.py."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import artifact_stamps  # noqa: E402

NO_MANIFEST_REASON = (
    "built without --manifest "
    "(missing MRT typing, FSSM inter-stage reflection, and mesh-compute pairing)"
)
LEGACY_V2_REASON = (
    "legacy v2 reflect.json "
    "(missing mesh_output / FSSM inter-stage reflection; rebuild with current pack-rdna2)"
)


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
    ):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "initial")
    return root


class TestShaderStampGuards(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.repo = _init_temp_git_repo(self.base / "repo")
        self.pack_dir = self.repo / "local-data" / "shaders"
        self.pack_dir.mkdir(parents=True, exist_ok=True)
        dist = self.repo / "web" / "dist"
        dist.mkdir(parents=True, exist_ok=True)
        (dist / "runtime.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
        artifact_stamps.write_wasm_stamp(dist, repo_root=self.repo)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _assert_no_host_paths(self, obj: object) -> None:
        raw = json.dumps(obj) if not isinstance(obj, str) else obj
        self.assertNotIn(str(self.repo), raw)
        self.assertNotIn(str(self.repo).replace("\\", "/"), raw)
        self.assertNotIn(str(self.base), raw)
        self.assertNotRegex(raw, r"[A-Za-z]:\\")

    def _write_pack(self, name: str, size_bytes: int) -> Path:
        pack = self.pack_dir / name
        payload_len = max(0, size_bytes - 4)
        pack.write_bytes(b"WGPK" + b"\x00" * payload_len)
        return pack

    def test_small_pack_without_manifest_remains_fresh(self) -> None:
        # Synthetic tiny test packs (<1 MiB) and exact 1 MiB packs must remain compatible.
        for name, size in (
            ("tiny.wgsl.pack", 256),
            ("exact_1mib.wgsl.pack", artifact_stamps.SHADER_PACK_REAL_MIN_BYTES),
        ):
            with self.subTest(name=name, size=size):
                pack = self._write_pack(name, size)
                artifact_stamps.write_shader_pack_stamp(
                    pack, repo_root=self.repo, manifest_used=False
                )
                rep = artifact_stamps.check_shader_pack_staleness(self.repo, pack)
                self.assertTrue(rep["ok"])
                self.assertFalse(rep["stale"])
                self.assertEqual(rep["status"], "fresh")
                self.assertIsNone(rep["warning"])
                self.assertFalse(rep["stage"]["manifestUsed"])
                self.assertNotIn("staleReasons", rep["stage"])
                self._assert_no_host_paths(rep)

    def test_large_pack_without_manifest_is_flagged_stale_unless_opted_out(self) -> None:
        pack = self._write_pack("merged.wgsl.pack", artifact_stamps.SHADER_PACK_REAL_MIN_BYTES + 64)
        artifact_stamps.write_shader_pack_stamp(pack, repo_root=self.repo, manifest_used=False)

        # 1. Explicit shader-pack check flags stale with clear reason.
        rep = artifact_stamps.check_shader_pack_staleness(self.repo, pack)
        self.assertFalse(rep["ok"])
        self.assertTrue(rep["stale"])
        self.assertEqual(rep["status"], "stale")
        self.assertFalse(rep["stage"]["manifestUsed"])
        self.assertIn(NO_MANIFEST_REASON, rep["stage"].get("staleReasons", []))
        self.assertIsNotNone(rep["warning"])
        assert rep["warning"] is not None
        self.assertIn(NO_MANIFEST_REASON, rep["warning"])
        self.assertIn(r".\tools\build_shader_pack.ps1", rep["warning"])
        self._assert_no_host_paths(rep)

        # 2. Repo-level check (used by serve_local.py) also flags it stale.
        repo_rep = artifact_stamps.check_repo_artifacts_staleness(
            self.repo, self.repo / "web", pack
        )
        self.assertFalse(repo_rep["ok"])
        self.assertTrue(repo_rep["hasStale"])
        self.assertEqual(repo_rep["staleStages"], ["shaders"])
        self.assertIn(NO_MANIFEST_REASON, repo_rep["shaderPackStaleWarning"] or "")
        self.assertIn(NO_MANIFEST_REASON, artifact_stamps.format_staleness_error(repo_rep))
        self._assert_no_host_paths(repo_rep)

        # 3. CLI check-shader-stamp fails by default and passes with --allow-no-manifest.
        self.assertEqual(
            artifact_stamps.main(["check-shader-stamp", "--pack", str(pack), "--repo", str(self.repo)]),
            1,
        )
        self.assertEqual(
            artifact_stamps.main(
                [
                    "check-shader-stamp",
                    "--pack",
                    str(pack),
                    "--repo",
                    str(self.repo),
                    "--allow-no-manifest",
                ]
            ),
            0,
        )

        # 4. Programmatic opt-out and stamp-level opt-out both pass cleanly.
        rep_opt = artifact_stamps.check_shader_pack_staleness(
            self.repo, pack, allow_no_manifest=True
        )
        self.assertTrue(rep_opt["ok"])
        self.assertFalse(rep_opt["stale"])
        self.assertEqual(rep_opt["status"], "fresh")

        artifact_stamps.write_shader_pack_stamp(
            pack, repo_root=self.repo, manifest_used=False, allow_no_manifest=True
        )
        rep_stamp_opt = artifact_stamps.check_shader_pack_staleness(self.repo, pack)
        self.assertTrue(rep_stamp_opt["ok"])
        self.assertFalse(rep_stamp_opt["stale"])
        self.assertEqual(rep_stamp_opt["status"], "fresh")

    def test_legacy_v2_reflect_sidecar_is_flagged_stale_with_o1_header_peek(self) -> None:
        pack = self._write_pack("merged.wgsl.pack", artifact_stamps.SHADER_PACK_REAL_MIN_BYTES + 64)
        artifact_stamps.write_shader_pack_stamp(pack, repo_root=self.repo, manifest_used=True)

        # Write a multi-MiB v2 sidecar whose tail is intentionally truncated/unparseable JSON
        # to prove we only read the first 512 bytes (O(1)) and never load the full file.
        reflect_path = Path(f"{pack}.reflect.json")
        header = (
            '{\n'
            '  "schema": "playgta6-stage-reflection",\n'
            '  "version": 2,\n'
            '  "stages": {"0x0001": {"stage": "fragment", "bindings": []'
        ).encode("utf-8")
        with reflect_path.open("wb") as fh:
            fh.write(header)
            fh.write(b" " * (4 * 1024 * 1024))

        read_sizes: list[int] = []
        orig_open = Path.open

        def spy_open(path_self: Path, *args: object, **kwargs: object):
            fh = orig_open(path_self, *args, **kwargs)
            if path_self == reflect_path:
                orig_read = fh.read

                def wrapped_read(size: int = -1) -> bytes:
                    read_sizes.append(size)
                    return orig_read(size)

                fh.read = wrapped_read  # type: ignore[method-assign]
            return fh

        with mock.patch.object(Path, "open", spy_open):
            rep = artifact_stamps.check_shader_pack_staleness(self.repo, pack)

        self.assertEqual(read_sizes, [512])
        self.assertFalse(rep["ok"])
        self.assertTrue(rep["stale"])
        self.assertEqual(rep["status"], "stale")
        self.assertEqual(rep["stage"].get("reflectVersion"), 2)
        self.assertEqual(rep["stage"].get("staleReasons"), [LEGACY_V2_REASON])
        self.assertIn(LEGACY_V2_REASON, rep["warning"] or "")
        self._assert_no_host_paths(rep)

        # Repo-level check also surfaces the legacy v2 reflect guard.
        repo_rep = artifact_stamps.check_repo_artifacts_staleness(
            self.repo, self.repo / "web", pack
        )
        self.assertFalse(repo_rep["ok"])
        self.assertEqual(repo_rep["staleStages"], ["shaders"])
        self.assertIn(LEGACY_V2_REASON, repo_rep["shaderPackStaleWarning"] or "")

        # v1 sidecars are also caught by version < 3.
        reflect_path.write_text(
            '{"schema":"playgta6-stage-reflection","version":1,"stages":{}}',
            encoding="utf-8",
        )
        rep_v1 = artifact_stamps.check_shader_pack_staleness(self.repo, pack)
        self.assertTrue(rep_v1["stale"])
        self.assertEqual(rep_v1["stage"].get("reflectVersion"), 1)
        self.assertIn("legacy v1 reflect.json", rep_v1["warning"] or "")

    def test_combined_no_manifest_and_v2_reflect_reports_both_reasons(self) -> None:
        pack = self._write_pack("merged.wgsl.pack", artifact_stamps.SHADER_PACK_REAL_MIN_BYTES + 128)
        artifact_stamps.write_shader_pack_stamp(pack, repo_root=self.repo, manifest_used=False)
        Path(f"{pack}.reflect.json").write_text(
            json.dumps(
                {"schema": "playgta6-stage-reflection", "version": 2, "stages": {}},
                indent=2,
            ),
            encoding="utf-8",
        )

        rep = artifact_stamps.check_shader_pack_staleness(self.repo, pack)
        self.assertTrue(rep["stale"])
        self.assertEqual(rep["stage"].get("staleReasons"), [NO_MANIFEST_REASON, LEGACY_V2_REASON])
        self.assertIn(NO_MANIFEST_REASON, rep["warning"] or "")
        self.assertIn(LEGACY_V2_REASON, rep["warning"] or "")

        # Opting out of no-manifest does NOT bypass the legacy v2 reflect guard.
        rep_opt = artifact_stamps.check_shader_pack_staleness(
            self.repo, pack, allow_no_manifest=True
        )
        self.assertTrue(rep_opt["stale"])
        self.assertEqual(rep_opt["stage"].get("staleReasons"), [LEGACY_V2_REASON])

    def test_v3_reflect_with_manifest_true_passes_as_fresh(self) -> None:
        pack = self._write_pack("merged.wgsl.pack", artifact_stamps.SHADER_PACK_REAL_MIN_BYTES + 64)
        artifact_stamps.write_shader_pack_stamp(pack, repo_root=self.repo, manifest_used=True)
        reflect_path = Path(f"{pack}.reflect.json")

        for label, header_bytes in (
            (
                "pretty_v3",
                json.dumps(
                    {
                        "schema": "playgta6-stage-reflection",
                        "version": 3,
                        "stages": {"0x1": {"stage": "mesh", "bindings": []}},
                    },
                    indent=2,
                ).encode("utf-8"),
            ),
            (
                "bom_compact_version_first",
                b'\xef\xbb\xbf{"version":3,"schema":"playgta6-stage-reflection","stages":{}}',
            ),
            (
                "nested_version_2_ignored_before_top_level_v3",
                b'{"meta":{"version":2},"version":3,"stages":{}}',
            ),
        ):
            with self.subTest(label=label):
                reflect_path.write_bytes(header_bytes)
                rep = artifact_stamps.check_shader_pack_staleness(self.repo, pack)
                self.assertTrue(rep["ok"])
                self.assertFalse(rep["stale"])
                self.assertEqual(rep["status"], "fresh")
                self.assertEqual(rep["stage"].get("reflectVersion"), 3)
                self.assertTrue(rep["stage"]["manifestUsed"])
                self.assertIsNone(rep["warning"])

                repo_rep = artifact_stamps.check_repo_artifacts_staleness(
                    self.repo, self.repo / "web", pack
                )
                self.assertTrue(repo_rep["ok"])
                self.assertFalse(repo_rep["hasStale"])
                self.assertIsNone(repo_rep["shaderPackStaleWarning"])

    def test_reflect_header_parser_edge_cases(self) -> None:
        pack = self._write_pack("edge.wgsl.pack", 128)
        reflect_path = Path(f"{pack}.reflect.json")
        for text, expected in (
            ('{"version": 2, "stages": {}}', 2),
            ('{"schema": "foo:bar", "other": "version", "version": 3}', 3),
            ('{"stages": {"0x1": {"version": 2}}}', None),
            ('{"version": "2"}', None),
            ('{"version": 2.5}', None),
            ('{"version": true}', None),
            ('{}', None),
            ('not-json', None),
        ):
            with self.subTest(text=text):
                reflect_path.write_text(text, encoding="utf-8")
                self.assertEqual(artifact_stamps.peek_reflect_sidecar_version(pack), expected)


if __name__ == "__main__":
    unittest.main()
