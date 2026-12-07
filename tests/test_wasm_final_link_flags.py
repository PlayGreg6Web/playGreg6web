#!/usr/bin/env python3
"""Link a tiny program with the final-link flag sets `tools/guest_wasm/link_plan.py` builds for the browser boot.

The unit tests in `test_build_guest_wasm*.py` only compare flag lists; this one hands the same flags to a real
emcc so combinations emcc rejects (e.g. `-Wl,--strip-all` with `--emit-symbol-map`) fail in CI. Skipped without
emcc on PATH (the Wasm64 CI job has emsdk).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

from guest_wasm.constants import BROWSER_BOOT_EXPORTED_FUNCTIONS  # noqa: E402
from guest_wasm.link_plan import build_link_argv  # noqa: E402

COMPILE_FLAGS = (
    "-sMEMORY64=1",
    "-pthread",
    "-matomics",
    "-mbulk-memory",
    "-mmutable-globals",
    "-fPIC",
    "-fwasm-exceptions",
)

# Defines every symbol named in BROWSER_BOOT_EXPORTED_FUNCTIONS (minus `_main`, which is `main`).
PROGRAM = "".join(
    f'extern "C" int {name[1:]}() {{ return 0; }}\n'
    for name in BROWSER_BOOT_EXPORTED_FUNCTIONS.split(",")
    if name != "_main"
) + "int main() { return 0; }\n"

# name -> (build_link_argv kwargs, expect `.symbols` sidecar)
VARIANTS = {
    "stripped_symbol_map": ({"strip": True}, True),
    "stripped_no_symbol_map": ({"strip": True, "emit_symbol_map": False}, False),
    "non_stripped": ({"strip": False}, False),
    "split_main_module_stripped_symbol_map": ({"strip": True, "main_module": True}, True),
}


@unittest.skipUnless(shutil.which("em++"), "em++ (emsdk) not on PATH")
class WasmFinalLinkFlagsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="pg6-final-link-")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.work = Path(cls._tmp.name)
        src = cls.work / "tiny.cpp"
        src.write_text(PROGRAM, encoding="utf-8")
        cls.obj = cls.work / "tiny.o"
        result = subprocess.run(
            ["em++", "-std=c++20", "-O2", *COMPILE_FLAGS, "-c", str(src), "-o", str(cls.obj)],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise AssertionError(f"compile failed:\n{result.stderr}")

    def _link(self, name: str, kwargs: dict, expect_symbols: bool) -> None:
        out_dir = self.work / name
        out_dir.mkdir()
        out_js = out_dir / "runtime.js"
        argv = build_link_argv(
            "em++",
            [self.obj],
            output_js=out_js,
            wasm_exceptions=True,
            browser_boot_exports=True,
            **kwargs,
        )
        result = subprocess.run(argv, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, f"{name}: link failed\n{' '.join(argv)}\n{result.stderr}")
        self.assertGreater(out_js.stat().st_size, 0, f"{name}: runtime.js missing")
        self.assertGreater((out_dir / "runtime.wasm").stat().st_size, 0, f"{name}: runtime.wasm missing")
        symbols = out_dir / "runtime.js.symbols"
        if expect_symbols:
            self.assertGreater(symbols.stat().st_size, 0, f"{name}: symbol map missing")
        else:
            self.assertFalse(symbols.exists(), f"{name}: unexpected symbol map")

    def test_final_link_variants(self) -> None:
        for name, (kwargs, expect_symbols) in VARIANTS.items():
            with self.subTest(variant=name):
                self._link(name, kwargs, expect_symbols)


if __name__ == "__main__":
    unittest.main()
