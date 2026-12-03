#!/usr/bin/env python3
"""Modularization guard tests for ``tools/build_guest_wasm.py`` and ``tools/guest_wasm/``.

Verifies:
- Every file under ``tools/guest_wasm/`` and the ``tools/build_guest_wasm.py`` facade
  stays ``<= 1,500`` lines.
- Every submodule imports cleanly and has an acyclic stdlib-only dependency graph.
- ``tools/build_guest_wasm.py`` re-exports every public and internal symbol from
  ``tools/guest_wasm/`` identically and propagates monkeypatches cleanly.
- Both ``from tools import build_guest_wasm`` and ``python tools/build_guest_wasm.py --help``
  work cleanly in a fresh Python interpreter.
"""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
FACADE_PATH = TOOLS_DIR / "build_guest_wasm.py"
PACKAGE_DIR = TOOLS_DIR / "guest_wasm"
MAX_MODULE_LINES = 1500

EXPECTED_SUBMODULES: tuple[str, ...] = (
    "constants",
    "models",
    "options",
    "toolchain",
    "discovery",
    "ir_compile",
    "link_plan",
    "cache_store",
    "js_optimizer",
    "wasm_inspect",
    "manifest",
    "orchestrator",
    "cli",
)

ALLOWED_SIBLING_IMPORTS: frozenset[str] = frozenset(
    {"artifact_stamps", "build_yield", "check_wasm_exports", "emsdk_locator"}
)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestBuildGuestWasmModularization(unittest.TestCase):
    def test_all_modules_and_facade_within_1500_line_budget(self) -> None:
        self.assertTrue(FACADE_PATH.is_file(), f"Missing facade: {FACADE_PATH}")
        self.assertTrue(PACKAGE_DIR.is_dir(), f"Missing package dir: {PACKAGE_DIR}")

        facade_lines = len(FACADE_PATH.read_text(encoding="utf-8").splitlines())
        self.assertGreater(facade_lines, 0)
        self.assertLessEqual(
            facade_lines,
            MAX_MODULE_LINES,
            f"tools/build_guest_wasm.py has {facade_lines} lines (> {MAX_MODULE_LINES})",
        )

        py_files = sorted(PACKAGE_DIR.glob("*.py"))
        self.assertGreaterEqual(len(py_files), len(EXPECTED_SUBMODULES) + 1)

        found_names = {p.stem for p in py_files}
        self.assertIn("__init__", found_names)
        for mod_name in EXPECTED_SUBMODULES:
            self.assertIn(mod_name, found_names, f"Missing submodule tools/guest_wasm/{mod_name}.py")

        for py_file in py_files:
            line_count = len(py_file.read_text(encoding="utf-8").splitlines())
            self.assertGreater(line_count, 0, f"Empty module: {py_file.name}")
            self.assertLessEqual(
                line_count,
                MAX_MODULE_LINES,
                f"{py_file.relative_to(REPO_ROOT)} has {line_count} lines (> {MAX_MODULE_LINES})",
            )

    def test_submodules_import_cleanly_and_match_facade_reexports(self) -> None:
        from tools import build_guest_wasm as bgw
        from tools import guest_wasm as gw

        self.assertEqual(bgw.DEFAULT_REPO_ROOT, REPO_ROOT)
        self.assertEqual(gw.DEFAULT_REPO_ROOT, REPO_ROOT)
        self.assertEqual(set(bgw.__all__), set(gw.__all__))
        self.assertGreater(len(bgw.__all__), 80)

        for mod_name in EXPECTED_SUBMODULES:
            mod = importlib.import_module(f"tools.guest_wasm.{mod_name}")
            self.assertIsNotNone(mod)

        for sym_name, owner_mod in gw._SYMBOL_OWNERS.items():
            self.assertTrue(hasattr(gw, sym_name), f"guest_wasm missing {sym_name}")
            self.assertTrue(hasattr(bgw, sym_name), f"build_guest_wasm missing {sym_name}")
            self.assertIs(
                getattr(bgw, sym_name),
                getattr(owner_mod, sym_name),
                f"Facade mismatch for {sym_name} (owner={owner_mod.__name__})",
            )

    def test_facade_propagates_monkeypatches_and_restores_cleanly(self) -> None:
        from tools import build_guest_wasm as bgw
        from tools import guest_wasm as gw

        # 1. Constant mutation propagates to constants + ir_compile cache_key_for
        orig_ver = bgw.WASM64_IR_RETARGET_VERSION
        sample_ll = b'target triple = "wasm64-unknown-unknown"\n'
        flags = bgw.compile_flags_for(kind="ll", opt="O2")
        key_before = bgw.cache_key_for(sample_ll, flags, kind="ll")
        try:
            bgw.WASM64_IR_RETARGET_VERSION = orig_ver + 777
            self.assertEqual(gw.constants.WASM64_IR_RETARGET_VERSION, orig_ver + 777)
            key_patched = bgw.cache_key_for(sample_ll, flags, kind="ll")
            self.assertNotEqual(key_before, key_patched)
        finally:
            bgw.WASM64_IR_RETARGET_VERSION = orig_ver
        self.assertEqual(gw.constants.WASM64_IR_RETARGET_VERSION, orig_ver)
        self.assertEqual(bgw.cache_key_for(sample_ll, flags, kind="ll"), key_before)

        # 2. Function patch.object propagates to owning submodule and dependent modules
        orig_obj_bytes = bgw._object_bytes
        with mock.patch.object(bgw, "_object_bytes", return_value=424242):
            self.assertEqual(gw.toolchain._object_bytes(Path("nonexistent.o")), 424242)
            self.assertEqual(gw.orchestrator._object_bytes(Path("nonexistent.o")), 424242)
        self.assertIs(gw.toolchain._object_bytes, orig_obj_bytes)
        self.assertIs(gw.orchestrator._object_bytes, orig_obj_bytes)

        orig_fp = bgw.compute_runtime_headers_fingerprint
        with mock.patch.object(bgw, "compute_runtime_headers_fingerprint", return_value="patched-fp"):
            self.assertEqual(gw.ir_compile.compute_runtime_headers_fingerprint(REPO_ROOT), "patched-fp")
            self.assertEqual(gw.orchestrator.compute_runtime_headers_fingerprint(REPO_ROOT), "patched-fp")
        self.assertIs(gw.ir_compile.compute_runtime_headers_fingerprint, orig_fp)
        self.assertIs(gw.orchestrator.compute_runtime_headers_fingerprint, orig_fp)

    def test_submodules_are_stdlib_only_and_acyclic(self) -> None:
        stdlib = sys.stdlib_module_names
        graph: dict[str, set[str]] = {name: set() for name in EXPECTED_SUBMODULES}

        for mod_name in EXPECTED_SUBMODULES:
            path = PACKAGE_DIR / f"{mod_name}.py"
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertTrue(
                            top in stdlib or top in ALLOWED_SIBLING_IMPORTS,
                            f"{path.name} imports non-stdlib module: {alias.name}",
                        )
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        if node.module:
                            dep = node.module.split(".")[0]
                            if dep in graph:
                                graph[mod_name].add(dep)
                    elif node.module:
                        top = node.module.split(".")[0]
                        self.assertTrue(
                            top in stdlib or top in ALLOWED_SIBLING_IMPORTS,
                            f"{path.name} imports non-stdlib module: {node.module}",
                        )

        # Verify acyclic DAG via DFS
        visiting: set[str] = set()
        visited: set[str] = set()

        def dfs(node: str) -> None:
            self.assertNotIn(node, visiting, f"Circular dependency involving tools/guest_wasm/{node}.py")
            if node in visited:
                return
            visiting.add(node)
            for dep in graph[node]:
                dfs(dep)
            visiting.remove(node)
            visited.add(node)

        for mod_name in EXPECTED_SUBMODULES:
            dfs(mod_name)

    def test_fresh_interpreter_package_import_and_cli_help(self) -> None:
        proc_import = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from tools import build_guest_wasm as bgw; "
                    "assert bgw.SCHEMA_VERSION == 1; "
                    "assert bgw.DEFAULT_REPO_ROOT.name != ''; "
                    "assert callable(bgw.run_build) and callable(bgw.main)"
                ),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc_import.returncode,
            0,
            f"Package import failed: stdout={proc_import.stdout!r} stderr={proc_import.stderr!r}",
        )

        proc_cli = subprocess.run(
            [sys.executable, str(FACADE_PATH), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc_cli.returncode,
            0,
            f"CLI --help failed: stdout={proc_cli.stdout!r} stderr={proc_cli.stderr!r}",
        )
        self.assertIn("--split-modules", proc_cli.stdout)
        self.assertIn("--reuse-side-modules", proc_cli.stdout)


if __name__ == "__main__":
    unittest.main()
