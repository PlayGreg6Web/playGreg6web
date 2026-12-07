#!/usr/bin/env python3
"""Unit tests for fast pre-compile `--reuse-side-modules` runtime-only relinks."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Mapping, Sequence
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import build_guest_wasm as bgw  # noqa: E402


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _fake_emsdk(repo: Path, *, version_text: str | None = '"7.0.1"\n') -> Path:
    em_dir = repo / "work" / "emsdk" / "upstream" / "emscripten"
    em_dir.mkdir(parents=True, exist_ok=True)
    _write(em_dir / "emcc", "#!/bin/sh\nexit 0\n")
    _write(em_dir / "em++", "#!/bin/sh\nexit 0\n")
    _write(em_dir / "emar", "#!/bin/sh\nexit 0\n")
    _write(em_dir / "emcc.bat", "@echo off\r\n")
    _write(em_dir / "em++.bat", "@echo off\r\n")
    _write(em_dir / "emar.bat", "@echo off\r\n")
    if version_text is not None:
        _write(em_dir / "emscripten-version.txt", version_text)
    bin_dir = repo / "work" / "emsdk" / "upstream" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    _write(bin_dir / "llvm-nm", "#!/bin/sh\nexit 0\n")
    _write(bin_dir / "llvm-nm.exe", "MZ")
    return em_dir


def _layout_program_sources(root: Path, *, shard_count: int = 3) -> Path:
    src = root / "program-out"
    shard_rels: list[str] = []
    for idx in range(shard_count):
        rel = f"main/lift/shard-{idx:03d}.ll"
        shard_rels.append(rel)
        _write(
            src / rel,
            f'; ModuleID = "s{idx}"\ndefine void @sub_{idx + 1}() {{ ret void }}\n',
        )
    _write(
        src / "main" / "lift" / "functions.ll",
        '; ModuleID = "funcs"\n'
        "define void @__playgta6_register_lifted_functions_main() { ret void }\n",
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
                        "sources": [*shard_rels, "main/lift/functions.ll"],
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


def _compile_input_source(tokens: Sequence[str]) -> str:
    for idx, tok in enumerate(tokens[1:], start=1):
        prev = tokens[idx - 1]
        if prev in {"-o", "-I", "-x"}:
            continue
        if tok.startswith("-"):
            continue
        return tok
    return ""


class _TrackingSplitRunner:
    """Fake toolchain runner tracking compiled source basenames, nm, ar, side-link, and main-link."""

    def __init__(self, nm_outputs: Mapping[str, str] | None = None) -> None:
        self.compile_calls: list[tuple[str, ...]] = []
        self.compiled_sources: list[str] = []
        self.nm_calls: list[tuple[str, ...]] = []
        self.ar_calls: list[tuple[str, ...]] = []
        self.side_link_calls: list[tuple[str, ...]] = []
        self.main_link_calls: list[tuple[str, ...]] = []
        self.nm_outputs = nm_outputs or {
            "shard-000": "00000000 T sub_1\n00000000 T __playgta6_dispatch_shard_0\n         U sub_2",
            "shard-001": "00000000 T sub_2\n00000000 T __playgta6_dispatch_shard_1\n         U sub_3",
            "shard-002": "00000000 T sub_3\n00000000 T __playgta6_dispatch_shard_2",
            "functions": (
                "00000000 T __playgta6_register_lifted_functions_main\n"
                "         U __playgta6_dispatch_shard_0\n"
                "         U __playgta6_dispatch_shard_1\n"
                "         U __playgta6_dispatch_shard_2"
            ),
            "pg6_program": "         U __playgta6_register_lifted_functions_main",
        }

    def reset_counts(self) -> None:
        self.compile_calls.clear()
        self.compiled_sources.clear()
        self.nm_calls.clear()
        self.ar_calls.clear()
        self.side_link_calls.clear()
        self.main_link_calls.clear()

    def compiled_ll_sources(self) -> list[str]:
        return [s for s in self.compiled_sources if s.lower().endswith(".ll")]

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
        is_main_link = "-lexports.js" in tokens or (
            out_path is not None and Path(out_path).name == bgw.RUNTIME_JS
        )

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
            src_tok = _compile_input_source(tokens)
            if src_tok:
                self.compiled_sources.append(Path(src_tok).name)
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"fake-obj-payload")
            return bgw.CommandResult(returncode=0)

        return bgw.CommandResult(returncode=1, stderr="unexpected command")


class TestFastReuseSideModules(unittest.TestCase):
    def _setup_workspace(
        self,
        tmp: str,
        *,
        version_text: str | None = '"7.0.1"\n',
        shard_count: int = 3,
    ) -> tuple[Path, Path, Path, Path, Path, Path]:
        root = Path(tmp)
        repo = root / "repo"
        em_dir = _fake_emsdk(repo, version_text=version_text)
        _write(repo / "runtime" / "main.cpp", "int main() { return 0; }\n")
        _write(repo / "runtime" / "wasm_boot.cpp", "void wasm_boot_v1() {}\n")
        rt_lib = repo / "runtime" / "build-wasm64" / "libplaygta6_core.a"
        rt_lib.parent.mkdir(parents=True, exist_ok=True)
        rt_lib.write_bytes(b"!<arch>\nruntime-v1\n")
        src = _layout_program_sources(root, shard_count=shard_count)
        cache = root / "cache"
        out_dir = root / "dist"
        return repo, em_dir, src, cache, out_dir, rt_lib

    def test_cold_obj_cache_skips_all_ll_shard_compiles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, _em_dir, src, cache, out_dir, rt_lib = self._setup_workspace(tmp)
            runner = _TrackingSplitRunner()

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
                which_fn=lambda _n: None,
                link_jobs=1,
            )
            self.assertTrue(rep1.ok, rep1.errors)
            self.assertEqual(len(runner.compiled_ll_sources()), 4)  # 3 shards + functions.ll
            self.assertGreater(len(runner.side_link_calls), 0)

            gm1 = json.loads((out_dir / bgw.GUEST_MANIFEST_FILE).read_text(encoding="utf-8"))
            fp1 = gm1["sideModulesFingerprint"]
            sizes1 = gm1["sideModuleSizes"]
            names1 = gm1["sideModules"]

            # Completely wipe the .o cache (including key-stamps-v1.json and linked/) AND remove llvm-nm!
            shutil.rmtree(cache)
            self.assertFalse(cache.exists())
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
                which_fn=lambda _n: None,
                link_jobs=1,
            )
            self.assertTrue(rep2.ok, rep2.errors)
            self.assertTrue(rep2.reuse_side_modules)
            self.assertTrue(rep2.side_modules_reused)
            self.assertEqual(rep2.side_modules_reuse_reason, "reused")

            # Critical invariant: ZERO .ll shards or functions.ll compiled on cold .o cache!
            self.assertEqual(runner.compiled_ll_sources(), [])
            self.assertEqual(
                sorted(runner.compiled_sources),
                ["main.cpp", "pg6_program.cpp", "program_modules.cpp", "wasm_boot.cpp"],
            )
            self.assertEqual(runner.nm_calls, [])
            self.assertEqual(runner.side_link_calls, [])
            self.assertEqual(len(runner.main_link_calls), 1)
            self.assertEqual(rep2.stage_seconds["cross_exports_nm"], 0.0)
            self.assertEqual(rep2.stage_seconds["side_module_links"], 0.0)
            self.assertIn("wasm_shard_compile", rep2.stage_seconds)
            self.assertTrue(all(s.reused for s in rep2.side_modules))

            for item in rep2.sources:
                if item.unit.kind == "ll":
                    self.assertEqual(item.status, "reused", item.unit.unit_id)
                    self.assertTrue(item.cache_hit)
                else:
                    self.assertEqual(item.status, "compiled", item.unit.unit_id)

            gm2 = json.loads((out_dir / bgw.GUEST_MANIFEST_FILE).read_text(encoding="utf-8"))
            self.assertEqual(gm2["sideModulesFingerprint"], fp1)
            self.assertEqual(gm2["sideModules"], names1)
            self.assertEqual(gm2["sideModuleSizes"], sizes1)

    def test_shard_or_registration_ll_change_invalidates_reuse_and_falls_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, _em_dir, src, cache, out_dir, rt_lib = self._setup_workspace(tmp)
            runner = _TrackingSplitRunner()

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
                which_fn=lambda _n: None,
                link_jobs=1,
            )
            self.assertTrue(rep1.ok, rep1.errors)
            fp1 = json.loads((out_dir / bgw.GUEST_MANIFEST_FILE).read_text(encoding="utf-8"))[
                "sideModulesFingerprint"
            ]

            # Cold .o cache + edit one shard .ll -> MUST invalidate reuse and compile all .ll shards.
            shutil.rmtree(cache)
            _write(
                src / "main" / "lift" / "shard-001.ll",
                '; ModuleID = "s1-modified"\ndefine void @sub_2() { ret void }\n',
            )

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
                which_fn=lambda _n: None,
                link_jobs=1,
            )
            self.assertTrue(rep2.ok, rep2.errors)
            self.assertFalse(rep2.side_modules_reused)
            self.assertEqual(rep2.side_modules_reuse_reason, "fingerprint_mismatch")
            self.assertEqual(len(runner.compiled_ll_sources()), 4)
            self.assertGreater(len(runner.nm_calls), 0)
            self.assertGreater(len(runner.side_link_calls), 0)
            self.assertEqual(len(runner.main_link_calls), 1)
            fp2 = json.loads((out_dir / bgw.GUEST_MANIFEST_FILE).read_text(encoding="utf-8"))[
                "sideModulesFingerprint"
            ]
            self.assertNotEqual(fp2, fp1)

            # Edit functions.ll registration unit -> MUST also invalidate reuse!
            _write(
                src / "main" / "lift" / "functions.ll",
                '; ModuleID = "funcs-v2"\n'
                "define void @__playgta6_register_lifted_functions_main() { ret void }\n",
            )
            runner.reset_counts()
            rep3 = bgw.run_build(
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
                which_fn=lambda _n: None,
                link_jobs=1,
            )
            self.assertTrue(rep3.ok, rep3.errors)
            self.assertFalse(rep3.side_modules_reused)
            self.assertEqual(rep3.side_modules_reuse_reason, "fingerprint_mismatch")
            self.assertEqual(runner.compiled_ll_sources(), ["functions.ll"])
            self.assertGreater(len(runner.nm_calls), 0)
            self.assertGreater(len(runner.side_link_calls), 0)

    def test_runtime_lib_and_main_cpp_changes_reuse_side_modules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, _em_dir, src, cache, out_dir, rt_lib = self._setup_workspace(tmp)
            runner = _TrackingSplitRunner()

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
                which_fn=lambda _n: None,
                link_jobs=1,
            )
            self.assertTrue(rep1.ok, rep1.errors)

            # 1) Cold cache + edit BOTH runtime/main.cpp and libplaygta6_core.a
            shutil.rmtree(cache)
            _write(repo / "runtime" / "main.cpp", "int main() { return 42; }\n")
            rt_lib.write_bytes(b"!<arch>\nruntime-v2-changed-payload\n")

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
                which_fn=lambda _n: None,
                link_jobs=1,
            )
            self.assertTrue(rep2.ok, rep2.errors)
            self.assertTrue(rep2.side_modules_reused)
            self.assertEqual(rep2.side_modules_reuse_reason, "reused")
            self.assertEqual(runner.compiled_ll_sources(), [])
            self.assertEqual(runner.nm_calls, [])
            self.assertEqual(runner.side_link_calls, [])
            self.assertEqual(len(runner.ar_calls), 1)
            self.assertEqual(len(runner.main_link_calls), 1)

            # 2) Warm cache + edit ONLY runtime/main.cpp -> compiles ONLY main.cpp, skips all .ll and emar!
            _write(repo / "runtime" / "main.cpp", "int main() { return 99; }\n")
            runner.reset_counts()
            rep3 = bgw.run_build(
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
                which_fn=lambda _n: None,
                link_jobs=1,
            )
            self.assertTrue(rep3.ok, rep3.errors)
            self.assertTrue(rep3.side_modules_reused)
            self.assertEqual(runner.compiled_sources, ["main.cpp"])
            self.assertEqual(runner.ar_calls, [])
            self.assertEqual(runner.side_link_calls, [])
            self.assertEqual(len(runner.main_link_calls), 1)

            # 3) Warm cache + edit ONLY libplaygta6_core.a -> 0 compiles, 1 emar, 1 main link!
            rt_lib.write_bytes(b"!<arch>\nruntime-v3-another-update-payload\n")
            runner.reset_counts()
            rep4 = bgw.run_build(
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
                which_fn=lambda _n: None,
                link_jobs=1,
            )
            self.assertTrue(rep4.ok, rep4.errors)
            self.assertTrue(rep4.side_modules_reused)
            self.assertEqual(runner.compile_calls, [])
            self.assertEqual(len(runner.ar_calls), 1)
            self.assertEqual(runner.side_link_calls, [])
            self.assertEqual(len(runner.main_link_calls), 1)

    def test_touching_emxx_mtime_reuses_side_modules_while_version_bump_invalidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, em_dir, src, cache, out_dir, rt_lib = self._setup_workspace(tmp)
            runner = _TrackingSplitRunner()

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
                which_fn=lambda _n: None,
                link_jobs=1,
            )
            self.assertTrue(rep1.ok, rep1.errors)

            # Wipe .o cache and touch em++ / emcc mtimes forward without changing emscripten-version.txt.
            shutil.rmtree(cache)
            future_ts = time.time() + 7200.0
            for tool_name in ("em++", "em++.bat", "emcc", "emcc.bat"):
                tool_path = em_dir / tool_name
                if tool_path.is_file():
                    os.utime(tool_path, (future_ts, future_ts))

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
                which_fn=lambda _n: None,
                link_jobs=1,
            )
            self.assertTrue(rep2.ok, rep2.errors)
            self.assertTrue(rep2.side_modules_reused)
            self.assertEqual(rep2.side_modules_reuse_reason, "reused")
            self.assertEqual(runner.compiled_ll_sources(), [])
            self.assertEqual(runner.side_link_calls, [])

            # Changing emscripten-version.txt MUST invalidate reuse and fall back to full compile + link!
            _write(em_dir / "emscripten-version.txt", '"7.0.2"\n')
            runner.reset_counts()
            rep3 = bgw.run_build(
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
                which_fn=lambda _n: None,
                link_jobs=1,
            )
            self.assertTrue(rep3.ok, rep3.errors)
            self.assertFalse(rep3.side_modules_reused)
            self.assertEqual(rep3.side_modules_reuse_reason, "fingerprint_mismatch")
            self.assertEqual(len(runner.compiled_ll_sources()), 4)
            self.assertGreater(len(runner.side_link_calls), 0)

    def test_touching_emxx_mtime_without_version_file_still_reuses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, em_dir, src, cache, out_dir, rt_lib = self._setup_workspace(
                tmp, version_text=None
            )
            runner = _TrackingSplitRunner()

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
                which_fn=lambda _n: None,
                link_jobs=1,
            )
            self.assertTrue(rep1.ok, rep1.errors)

            shutil.rmtree(cache)
            future_ts = time.time() + 3600.0
            for tool_name in ("em++", "em++.bat"):
                os.utime(em_dir / tool_name, (future_ts, future_ts))

            runner.reset_counts()
            rep2 = bgw.run_build(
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
                which_fn=lambda _n: None,
                link_jobs=1,
            )
            self.assertTrue(rep2.ok, rep2.errors)
            self.assertTrue(rep2.side_modules_reused)
            self.assertEqual(runner.compiled_ll_sources(), [])
            self.assertEqual(runner.side_link_calls, [])

    def test_no_link_cache_and_split_flag_changes_fall_back_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, _em_dir, src, cache, out_dir, rt_lib = self._setup_workspace(tmp)
            runner = _TrackingSplitRunner()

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
                which_fn=lambda _n: None,
                link_jobs=1,
            )
            self.assertTrue(rep1.ok, rep1.errors)

            # --no-link-cache (link_cache=False) disables reuse and runs full compile + side link.
            shutil.rmtree(cache)
            runner.reset_counts()
            rep_no_cache = bgw.run_build(
                source_dir=src,
                repo_root=repo,
                cache_dir=cache,
                out_dir=out_dir,
                jobs=2,
                split_modules=2,
                split_strategy="asymmetric",
                runtime_lib=rt_lib,
                reuse_side_modules=True,
                link_cache=False,
                run_command=runner,
                which_fn=lambda _n: None,
                link_jobs=1,
            )
            self.assertTrue(rep_no_cache.ok, rep_no_cache.errors)
            self.assertFalse(rep_no_cache.side_modules_reused)
            self.assertEqual(rep_no_cache.side_modules_reuse_reason, "link_cache_disabled")
            self.assertEqual(len(runner.compiled_ll_sources()), 4)
            self.assertGreater(len(runner.side_link_calls), 0)

            # Changing split_strategy falls back with split_strategy_mismatch.
            runner.reset_counts()
            rep_strat = bgw.run_build(
                source_dir=src,
                repo_root=repo,
                cache_dir=cache,
                out_dir=out_dir,
                jobs=2,
                split_modules=2,
                split_strategy="contiguous",
                runtime_lib=rt_lib,
                reuse_side_modules=True,
                run_command=runner,
                which_fn=lambda _n: None,
                link_jobs=1,
            )
            self.assertTrue(rep_strat.ok, rep_strat.errors)
            self.assertFalse(rep_strat.side_modules_reused)
            self.assertEqual(rep_strat.side_modules_reuse_reason, "split_strategy_mismatch")
            self.assertGreater(len(runner.side_link_calls), 0)

            # Changing --opt falls back with fingerprint_mismatch.
            runner.reset_counts()
            rep_opt = bgw.run_build(
                source_dir=src,
                repo_root=repo,
                cache_dir=cache,
                out_dir=out_dir,
                jobs=2,
                opt="O1",
                split_modules=2,
                split_strategy="contiguous",
                runtime_lib=rt_lib,
                reuse_side_modules=True,
                run_command=runner,
                which_fn=lambda _n: None,
                link_jobs=1,
            )
            self.assertTrue(rep_opt.ok, rep_opt.errors)
            self.assertFalse(rep_opt.side_modules_reused)
            self.assertEqual(rep_opt.side_modules_reuse_reason, "fingerprint_mismatch")
            self.assertEqual(len(runner.compiled_ll_sources()), 4)
            self.assertGreater(len(runner.side_link_calls), 0)

    def test_dry_run_reuses_side_modules_on_cold_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, _em_dir, src, cache, out_dir, rt_lib = self._setup_workspace(tmp)
            runner = _TrackingSplitRunner()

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
                which_fn=lambda _n: None,
                link_jobs=1,
            )
            self.assertTrue(rep1.ok, rep1.errors)

            shutil.rmtree(cache)
            runner.reset_counts()
            rep_dry = bgw.run_build(
                source_dir=src,
                repo_root=repo,
                cache_dir=cache,
                out_dir=out_dir,
                jobs=2,
                split_modules=2,
                split_strategy="asymmetric",
                runtime_lib=rt_lib,
                reuse_side_modules=True,
                dry_run=True,
                run_command=runner,
                which_fn=lambda _n: None,
                link_jobs=1,
            )
            self.assertTrue(rep_dry.ok, rep_dry.errors)
            self.assertTrue(rep_dry.side_modules_reused)
            self.assertEqual(rep_dry.side_modules_reuse_reason, "reused")
            self.assertEqual(runner.compile_calls, [])
            self.assertEqual(runner.side_link_calls, [])
            self.assertEqual(runner.main_link_calls, [])
            self.assertIn("guest_part_0.wasm", rep_dry.outputs)
            self.assertIn(bgw.RUNTIME_WASM, rep_dry.outputs)

    def test_warm_key_stamp_cache_avoids_rehashing_ll_shards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, _em_dir, src, cache, out_dir, rt_lib = self._setup_workspace(
                tmp, shard_count=8
            )
            runner = _TrackingSplitRunner()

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
                which_fn=lambda _n: None,
                link_jobs=1,
            )
            self.assertTrue(rep1.ok, rep1.errors)

            # Remove all .o files while keeping key-stamps-v1.json, and edit runtime/main.cpp.
            for o_file in cache.rglob("*.o"):
                o_file.unlink()
            _write(repo / "runtime" / "main.cpp", "int main() { return 7; }\n")

            runner.reset_counts()
            with mock.patch.object(
                bgw.KeyStampCache,
                "hash_file_with_prefix",
                side_effect=AssertionError("should not re-read unchanged .ll shards"),
            ):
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
                    which_fn=lambda _n: None,
                    link_jobs=1,
                )
            self.assertTrue(rep2.ok, rep2.errors)
            self.assertTrue(rep2.side_modules_reused)
            self.assertEqual(runner.compiled_ll_sources(), [])
            self.assertEqual(runner.side_link_calls, [])
            self.assertEqual(len(runner.main_link_calls), 1)


if __name__ == "__main__":
    unittest.main()
