#!/usr/bin/env python3
"""Offline unit tests for `--reuse-side-modules` fast runtime relink in `tools/build_guest_wasm.py`."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import build_guest_wasm as bgw  # noqa: E402


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _fake_emsdk(repo: Path) -> None:
    em_dir = repo / "work" / "emsdk" / "upstream" / "emscripten"
    em_dir.mkdir(parents=True, exist_ok=True)
    _write(em_dir / "emcc", "#!/bin/sh\nexit 0\n")
    _write(em_dir / "em++", "#!/bin/sh\nexit 0\n")
    _write(em_dir / "emar", "#!/bin/sh\nexit 0\n")
    _write(em_dir / "emcc.bat", "@echo off\r\n")
    _write(em_dir / "em++.bat", "@echo off\r\n")
    _write(em_dir / "emar.bat", "@echo off\r\n")
    _write(em_dir / "emscripten-version.txt", '"7.0.1"\n')
    bin_dir = repo / "work" / "emsdk" / "upstream" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    _write(bin_dir / "llvm-nm", "#!/bin/sh\nexit 0\n")
    _write(bin_dir / "llvm-nm.exe", "MZ")


def _layout_program_sources(root: Path) -> Path:
    src = root / "program-out"
    _write(src / "main" / "lift" / "shard-000.ll", '; ModuleID = "s0"\ndefine void @sub_1() { ret void }\n')
    _write(src / "main" / "lift" / "shard-001.ll", '; ModuleID = "s1"\ndefine void @sub_2() { ret void }\n')
    _write(
        src / "main" / "lift" / "functions.ll",
        '; ModuleID = "funcs"\ndefine void @__playgta6_register_lifted_functions_main() { ret void }\n',
    )
    _write(src / "pg6_program.cpp", "void pg6_program_init() {}\n")
    _write(src / "program_modules.cpp", "void pg6_program_modules() {}\n")
    _write(
        src / "program-manifest.json",
        json.dumps(
            {
                "indirect_dispatch": "shard",
                "modules": [
                    {
                        "name": "main",
                        "kind": "exe",
                        "entry_va": "0x140001000",
                        "sources": [
                            "main/lift/shard-000.ll",
                            "main/lift/shard-001.ll",
                            "main/lift/functions.ll",
                        ],
                    }
                ],
                "program_sources": ["pg6_program.cpp", "program_modules.cpp"],
            },
            indent=2,
        ),
    )
    return src


def _dash_o(tokens: Sequence[str]) -> str | None:
    for idx, tok in enumerate(tokens):
        if tok == "-o" and idx + 1 < len(tokens):
            return tokens[idx + 1]
    return None


class _FakeSplitRunner:
    """Fake toolchain runner recording compile, llvm-nm, emar, side-link, and main-link calls."""

    def __init__(self, nm_outputs: Mapping[str, str] | None = None) -> None:
        self.compile_calls: list[tuple[str, ...]] = []
        self.nm_calls: list[tuple[str, ...]] = []
        self.ar_calls: list[tuple[str, ...]] = []
        self.side_link_calls: list[tuple[str, ...]] = []
        self.main_link_calls: list[tuple[str, ...]] = []
        self.nm_outputs = nm_outputs or {
            "shard-000": "00000000 T sub_1\n00000000 T __playgta6_dispatch_shard_0\n         U sub_2",
            "shard-001": "00000000 T sub_2\n00000000 T __playgta6_dispatch_shard_1",
            "functions": "00000000 T __playgta6_register_lifted_functions_main\n         U __playgta6_dispatch_shard_0\n         U __playgta6_dispatch_shard_1",
            "pg6_program": "         U __playgta6_register_lifted_functions_main",
        }

    def reset_counts(self) -> None:
        self.compile_calls.clear()
        self.nm_calls.clear()
        self.ar_calls.clear()
        self.side_link_calls.clear()
        self.main_link_calls.clear()

    def __call__(self, argv: Sequence[str]) -> bgw.CommandResult:
        tokens = tuple(str(a) for a in argv)
        exe = Path(tokens[0]).name.lower() if tokens else ""
        if exe.startswith("llvm-nm"):
            self.nm_calls.append(tokens)
            lines: list[str] = []
            for tok in tokens[1:]:
                if tok.startswith("-"):
                    continue
                for key, val in self.nm_outputs.items():
                    if key in tok:
                        lines.append(val)
            return bgw.CommandResult(returncode=0, stdout="\n".join(lines) + "\n")
        if exe.startswith("emar"):
            self.ar_calls.append(tokens)
            return bgw.CommandResult(returncode=0)

        out_path = _dash_o(tokens)
        is_side = any(t.startswith("-sSIDE_MODULE=") for t in tokens)
        is_main_link = "-lexports.js" in tokens or (out_path is not None and Path(out_path).name == bgw.RUNTIME_JS)

        if is_side and out_path is not None:
            self.side_link_calls.append(tokens)
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"\x00asm\x01\x00\x00\x00")
            return bgw.CommandResult(returncode=0)

        if is_main_link and out_path is not None:
            self.main_link_calls.append(tokens)
            js = Path(out_path)
            js.parent.mkdir(parents=True, exist_ok=True)
            js.write_text("export default function createRuntimeModule() {}\n", encoding="utf-8")
            js.with_suffix(".wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
            return bgw.CommandResult(returncode=0)

        if out_path is not None:
            self.compile_calls.append(tokens)
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"fake-obj")
            return bgw.CommandResult(returncode=0)

        return bgw.CommandResult(returncode=1, stderr="unexpected command")


class TestBuildGuestWasmReuseSideModules(unittest.TestCase):
    def _setup_workspace(self, tmp: str) -> tuple[Path, Path, Path, Path, Path]:
        root = Path(tmp)
        repo = root / "repo"
        _fake_emsdk(repo)
        _write(repo / "runtime" / "main.cpp", "int main() { return 0; }\n")
        _write(repo / "runtime" / "wasm_boot.cpp", "void wasm_boot_v1() {}\n")
        rt_lib = repo / "runtime" / "build-wasm64" / "libplaygta6_core.a"
        rt_lib.parent.mkdir(parents=True, exist_ok=True)
        rt_lib.write_bytes(b"!<arch>\nruntime-v1\n")
        src = _layout_program_sources(root)
        cache = root / "cache"
        out_dir = root / "dist"
        return repo, src, cache, out_dir, rt_lib

    def test_reuses_side_modules_when_only_runtime_lib_or_boot_cpp_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, src, cache, out_dir, rt_lib = self._setup_workspace(tmp)
            runner = _FakeSplitRunner()

            # 1) Initial full split build populates guest_part_*.wasm + guest_manifest.json with fingerprint.
            rep1 = bgw.run_build(
                source_dir=src,
                repo_root=repo,
                cache_dir=cache,
                out_dir=out_dir,
                jobs=2,
                split_modules=2,
                split_strategy="asymmetric",
                link_guest_boot=True,
                runtime_lib=rt_lib,
                run_command=runner,
                link_jobs=1,
            )
            self.assertTrue(rep1.ok, rep1.errors)
            self.assertFalse(rep1.side_modules_reused)
            self.assertGreater(len(runner.nm_calls), 0)
            self.assertEqual(len(runner.side_link_calls), 3)  # 2 shard parts + 1 registration part
            self.assertEqual(len(runner.main_link_calls), 1)

            gm1 = json.loads((out_dir / bgw.GUEST_MANIFEST_FILE).read_text(encoding="utf-8"))
            fp1 = gm1.get("sideModulesFingerprint")
            self.assertIsInstance(fp1, str)
            self.assertEqual(len(fp1), 64)
            expected_exp_counts = [entry.get("exportedSymbolCount") for entry in gm1["sideModuleSizes"]]

            # 2) Update BOTH libplaygta6_core.a AND runtime/wasm_boot.cpp, and even remove llvm-nm!
            rt_lib.write_bytes(b"!<arch>\nruntime-v2-updated-longer-payload\n")
            _write(repo / "runtime" / "wasm_boot.cpp", "void wasm_boot_v2_updated() {}\n")
            for f in (repo / "work" / "emsdk" / "upstream" / "bin").iterdir():
                f.unlink()

            runner.reset_counts()
            rep2 = bgw.run_build(
                source_dir=src,
                repo_root=repo,
                cache_dir=cache,
                out_dir=out_dir,
                jobs=2,
                split_modules=2,
                split_strategy="asymmetric",
                link_guest_boot=True,
                runtime_lib=rt_lib,
                reuse_side_modules=True,
                run_command=runner,
                link_jobs=1,
            )
            self.assertTrue(rep2.ok, rep2.errors)
            self.assertTrue(rep2.reuse_side_modules)
            self.assertTrue(rep2.side_modules_reused)
            self.assertEqual(rep2.side_modules_reuse_reason, "reused")
            self.assertEqual(runner.nm_calls, [])
            self.assertEqual(runner.side_link_calls, [])
            self.assertEqual(len(runner.main_link_calls), 1)
            self.assertEqual(rep2.stage_seconds["cross_exports_nm"], 0.0)
            self.assertEqual(rep2.stage_seconds["side_module_links"], 0.0)
            self.assertTrue(all(s.reused for s in rep2.side_modules))

            # Manifest preserves sideModulesFingerprint and exportedSymbolCount
            gm2 = json.loads((out_dir / bgw.GUEST_MANIFEST_FILE).read_text(encoding="utf-8"))
            self.assertEqual(gm2["sideModulesFingerprint"], fp1)
            self.assertEqual(
                [entry.get("exportedSymbolCount") for entry in gm2["sideModuleSizes"]],
                expected_exp_counts,
            )

            # Text and JSON reports record reuse cleanly
            text = bgw.format_report_text(rep2, sanitize=True)
            self.assertIn("Reuse side modules: yes (reused existing guest_part_*.wasm)", text)
            parsed = json.loads(bgw.report_to_json(rep2))
            self.assertTrue(parsed["side_modules_reused"])
            self.assertEqual(parsed["side_modules_reuse_reason"], "reused")

    def test_falls_back_when_side_module_missing_or_corrupted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, src, cache, out_dir, rt_lib = self._setup_workspace(tmp)
            runner = _FakeSplitRunner()

            rep1 = bgw.run_build(
                source_dir=src,
                repo_root=repo,
                cache_dir=cache,
                out_dir=out_dir,
                jobs=2,
                split_modules=2,
                split_strategy="asymmetric",
                runtime_lib=rt_lib,
                run_command=runner,
                link_jobs=1,
                link_cache=False,
            )
            self.assertTrue(rep1.ok, rep1.errors)

            # Case A: missing guest_part_1.wasm -> falls back to full split link
            (out_dir / "guest_part_1.wasm").unlink()
            runner.reset_counts()
            rep_missing = bgw.run_build(
                source_dir=src,
                repo_root=repo,
                cache_dir=cache,
                out_dir=out_dir,
                jobs=2,
                split_modules=2,
                split_strategy="asymmetric",
                runtime_lib=rt_lib,
                reuse_side_modules=True,
                run_command=runner,
                link_jobs=1,
                link_cache=False,
            )
            self.assertTrue(rep_missing.ok, rep_missing.errors)
            self.assertFalse(rep_missing.side_modules_reused)
            self.assertEqual(rep_missing.side_modules_reuse_reason, "missing_side_module:guest_part_1.wasm")
            self.assertGreater(len(runner.nm_calls), 0)
            self.assertEqual(len(runner.side_link_calls), 3)
            self.assertTrue((out_dir / "guest_part_1.wasm").is_file())

            # Case B: corrupt magic bytes (same byte length = 8 bytes) -> falls back!
            (out_dir / "guest_part_0.wasm").write_bytes(b"NOTAWASM")
            runner.reset_counts()
            rep_corrupt = bgw.run_build(
                source_dir=src,
                repo_root=repo,
                cache_dir=cache,
                out_dir=out_dir,
                jobs=2,
                split_modules=2,
                split_strategy="asymmetric",
                runtime_lib=rt_lib,
                reuse_side_modules=True,
                run_command=runner,
                link_jobs=1,
                link_cache=False,
            )
            self.assertTrue(rep_corrupt.ok, rep_corrupt.errors)
            self.assertFalse(rep_corrupt.side_modules_reused)
            self.assertEqual(rep_corrupt.side_modules_reuse_reason, "invalid_side_wasm_magic:guest_part_0.wasm")
            self.assertEqual(len(runner.side_link_calls), 3)

    def test_falls_back_when_guest_manifest_absent_or_missing_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, src, cache, out_dir, rt_lib = self._setup_workspace(tmp)
            runner = _FakeSplitRunner()

            bgw.run_build(
                source_dir=src,
                repo_root=repo,
                cache_dir=cache,
                out_dir=out_dir,
                jobs=2,
                split_modules=2,
                split_strategy="asymmetric",
                runtime_lib=rt_lib,
                run_command=runner,
                link_jobs=1,
                link_cache=False,
            )

            # Remove sideModulesFingerprint (simulating older manifest)
            gm_path = out_dir / bgw.GUEST_MANIFEST_FILE
            gm = json.loads(gm_path.read_text(encoding="utf-8"))
            gm.pop("sideModulesFingerprint", None)
            gm_path.write_text(json.dumps(gm), encoding="utf-8")

            runner.reset_counts()
            rep_old = bgw.run_build(
                source_dir=src,
                repo_root=repo,
                cache_dir=cache,
                out_dir=out_dir,
                jobs=2,
                split_modules=2,
                split_strategy="asymmetric",
                runtime_lib=rt_lib,
                reuse_side_modules=True,
                run_command=runner,
                link_jobs=1,
                link_cache=False,
            )
            self.assertTrue(rep_old.ok, rep_old.errors)
            self.assertFalse(rep_old.side_modules_reused)
            self.assertEqual(rep_old.side_modules_reuse_reason, "missing_side_modules_fingerprint")
            self.assertEqual(len(runner.side_link_calls), 3)

            # Delete guest_manifest.json completely
            gm_path.unlink()
            runner.reset_counts()
            rep_no_gm = bgw.run_build(
                source_dir=src,
                repo_root=repo,
                cache_dir=cache,
                out_dir=out_dir,
                jobs=2,
                split_modules=2,
                split_strategy="asymmetric",
                runtime_lib=rt_lib,
                reuse_side_modules=True,
                run_command=runner,
                link_jobs=1,
                link_cache=False,
            )
            self.assertTrue(rep_no_gm.ok, rep_no_gm.errors)
            self.assertFalse(rep_no_gm.side_modules_reused)
            self.assertEqual(rep_no_gm.side_modules_reuse_reason, "missing_guest_manifest")
            self.assertEqual(len(runner.side_link_calls), 3)

    def test_falls_back_when_guest_shard_or_program_manifest_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, src, cache, out_dir, rt_lib = self._setup_workspace(tmp)
            runner = _FakeSplitRunner()

            bgw.run_build(
                source_dir=src,
                repo_root=repo,
                cache_dir=cache,
                out_dir=out_dir,
                jobs=2,
                split_modules=2,
                split_strategy="asymmetric",
                runtime_lib=rt_lib,
                run_command=runner,
                link_jobs=1,
                link_cache=False,
            )

            # Modify a guest .ll shard -> MUST NOT reuse stale side modules!
            _write(
                src / "main" / "lift" / "shard-000.ll",
                '; ModuleID = "s0-changed"\ndefine void @sub_1() { ret void }\n',
            )
            runner.reset_counts()
            rep_shard = bgw.run_build(
                source_dir=src,
                repo_root=repo,
                cache_dir=cache,
                out_dir=out_dir,
                jobs=2,
                split_modules=2,
                split_strategy="asymmetric",
                runtime_lib=rt_lib,
                reuse_side_modules=True,
                run_command=runner,
                link_jobs=1,
                link_cache=False,
            )
            self.assertTrue(rep_shard.ok, rep_shard.errors)
            self.assertFalse(rep_shard.side_modules_reused)
            self.assertEqual(rep_shard.side_modules_reuse_reason, "fingerprint_mismatch")
            self.assertEqual(len(runner.side_link_calls), 3)

            # Modify program-manifest.json (e.g. entry_va changed) -> MUST NOT reuse stale side modules!
            pm_path = src / "program-manifest.json"
            pm = json.loads(pm_path.read_text(encoding="utf-8"))
            pm["modules"][0]["entry_va"] = "0x140002000"
            pm_path.write_text(json.dumps(pm, indent=2), encoding="utf-8")

            runner.reset_counts()
            rep_pm = bgw.run_build(
                source_dir=src,
                repo_root=repo,
                cache_dir=cache,
                out_dir=out_dir,
                jobs=2,
                split_modules=2,
                split_strategy="asymmetric",
                runtime_lib=rt_lib,
                reuse_side_modules=True,
                run_command=runner,
                link_jobs=1,
                link_cache=False,
            )
            self.assertTrue(rep_pm.ok, rep_pm.errors)
            self.assertFalse(rep_pm.side_modules_reused)
            self.assertEqual(rep_pm.side_modules_reuse_reason, "fingerprint_mismatch")
            self.assertEqual(len(runner.side_link_calls), 3)

    def test_monolithic_and_cli_parser_handle_reuse_side_modules_flag(self) -> None:
        parser = bgw.build_arg_parser()
        args = parser.parse_args(["some_dir", "--split-modules", "2", "--reuse-side-modules"])
        self.assertTrue(args.reuse_side_modules)

        with tempfile.TemporaryDirectory() as tmp:
            repo, src, cache, out_dir, rt_lib = self._setup_workspace(tmp)
            runner = _FakeSplitRunner()
            rep = bgw.run_build(
                source_dir=src,
                repo_root=repo,
                cache_dir=cache,
                out_dir=out_dir,
                jobs=2,
                split_modules=1,
                runtime_lib=rt_lib,
                reuse_side_modules=True,
                run_command=runner,
                link_cache=False,
            )
            self.assertTrue(rep.ok, rep.errors)
            self.assertFalse(rep.side_modules_reused)
            self.assertEqual(rep.side_modules_reuse_reason, "not_split")


if __name__ == "__main__":
    unittest.main()
