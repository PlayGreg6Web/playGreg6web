#!/usr/bin/env python3
"""Unit tests for tools/run_python_tests_parallel.py."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
import run_python_tests_parallel as runner  # noqa: E402


class TestRunPythonTestsParallel(unittest.TestCase):
    def _write(self, path: Path, content: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def test_discover_test_files_respects_pattern_and_packages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = self._write(root / "test_alpha.py", "")
            b = self._write(root / "test_beta.py", "")
            self._write(root / "helper.py", "")
            # Subdir without __init__.py is skipped; subdir with __init__.py is discovered.
            self._write(root / "not_a_pkg" / "test_ignored.py", "")
            self._write(root / "fixtures" / "__init__.py", "")
            self._write(root / "fixtures" / "test_fixture_ignored.py", "")
            self._write(root / "subpkg" / "__init__.py", "")
            c = self._write(root / "subpkg" / "test_gamma.py", "")

            discovered = runner.discover_test_files(root, "test_*.py")
            self.assertEqual(discovered, sorted([a.resolve(), b.resolve(), c.resolve()]))

            only_beta = runner.discover_test_files(root, "test_beta.py")
            self.assertEqual(only_beta, [b.resolve()])

    def test_main_passes_in_parallel_and_prints_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(
                root / "test_one.py",
                "import unittest\n"
                "class T1(unittest.TestCase):\n"
                "    def test_a(self): self.assertEqual(1 + 1, 2)\n"
                "    def test_b(self): self.assertTrue(True)\n",
            )
            self._write(
                root / "test_two.py",
                "import unittest\n"
                "class T2(unittest.TestCase):\n"
                "    def test_c(self): self.assertEqual('ok'.upper(), 'OK')\n",
            )

            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = runner.main(
                    ["--start-dir", str(root), "--workers", "2", "--verbose"]
                )

            self.assertEqual(rc, 0, stderr.getvalue())
            out = stdout.getvalue()
            self.assertIn("PASS ", out)
            self.assertIn("SUMMARY: 2/2 files passed, 0 failed (3 tests)", out)
            self.assertIn("(2 workers)", out)
            self.assertEqual(stderr.getvalue(), "")

    def test_main_reports_failures_and_returns_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(
                root / "test_good.py",
                "import unittest\n"
                "class Good(unittest.TestCase):\n"
                "    def test_ok(self): self.assertEqual(2, 2)\n",
            )
            self._write(
                root / "test_bad.py",
                "import unittest\n"
                "class Bad(unittest.TestCase):\n"
                "    def test_boom(self): self.assertEqual(1, 999, 'sentinel_failure_msg')\n",
            )

            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = runner.main(["--start-dir", str(root), "--workers", "2"])

            self.assertEqual(rc, 1)
            self.assertIn("SUMMARY: 1/2 files passed, 1 failed (2 tests)", stdout.getvalue())
            err = stderr.getvalue()
            self.assertIn("=== FAIL:", err)
            self.assertIn("test_bad.py", err)
            self.assertIn("sentinel_failure_msg", err)
            self.assertIn("FAILED FILES:", err)

    def test_main_returns_exit_2_when_no_files_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = runner.main(
                    ["--start-dir", tmp, "--pattern", "test_nonexistent_*.py"]
                )
            self.assertEqual(rc, 2)
            self.assertIn("no test files matched", stderr.getvalue())

    def test_timeout_marks_file_failed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(
                root / "test_slow.py",
                "import time, unittest\n"
                "class Slow(unittest.TestCase):\n"
                "    def test_sleep(self): time.sleep(5)\n",
            )

            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = runner.main(
                    ["--start-dir", str(root), "--workers", "1", "--timeout", "0.3"]
                )
            self.assertEqual(rc, 1)
            self.assertIn("TIMEOUT", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
