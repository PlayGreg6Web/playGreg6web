#!/usr/bin/env python3
"""Run Python unittest files in parallel across isolated worker subprocesses.

Stdlib-only drop-in speedup for ``python -m unittest discover -s tests``.
Each discovered test file executes in its own Python subprocess so module-level
``sys.path``, ``os.environ``, and mock mutations never leak between files.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import fnmatch
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Sequence

_RAN_TESTS_RE = re.compile(r"^Ran (\d+) tests? in ", re.MULTILINE)
_SKIP_DIRS = frozenset({"__pycache__", ".git", "fixtures", "data"})


@dataclass(frozen=True)
class FileResult:
    """Outcome of executing a single unittest file in a subprocess."""

    path: Path
    returncode: int
    duration_s: float
    tests_run: int
    output: str
    timed_out: bool = False

    @property
    def passed(self) -> bool:
        return self.returncode == 0 and not self.timed_out


def discover_test_files(start_dir: Path, pattern: str = "test_*.py") -> list[Path]:
    """Return sorted test files under ``start_dir`` matching ``pattern``."""
    root = start_dir.resolve()
    if not root.is_dir():
        return []
    found: list[Path] = []
    stack: list[Path] = [root]
    while stack:
        current = stack.pop()
        for entry in sorted(current.iterdir(), key=lambda p: p.name):
            if entry.is_dir():
                if entry.name in _SKIP_DIRS or entry.name.startswith("."):
                    continue
                if (entry / "__init__.py").is_file():
                    stack.append(entry)
            elif entry.is_file() and fnmatch.fnmatch(entry.name, pattern):
                found.append(entry)
    found.sort()
    return found


def parse_tests_run(output: str) -> int:
    """Extract total test count reported by unittest's ``Ran N test(s)`` line."""
    return sum(int(m) for m in _RAN_TESTS_RE.findall(output))


def run_test_file(
    test_file: Path,
    start_dir: Path,
    *,
    verbose: bool = False,
    timeout: float | None = None,
    cwd: Path | None = None,
) -> FileResult:
    """Execute one unittest file in an isolated Python worker subprocess."""
    cmd = [
        sys.executable, "-m", "unittest", "discover",
        "-s", str(test_file.parent),
        "-t", str(start_dir),
        "-p", test_file.name,
    ]
    if verbose:
        cmd.append("-v")

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        output = proc.stdout or ""
        return FileResult(
            path=test_file,
            returncode=proc.returncode,
            duration_s=time.monotonic() - t0,
            tests_run=parse_tests_run(output),
            output=output,
        )
    except subprocess.TimeoutExpired as exc:
        raw = exc.output
        partial = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else (raw or "")
        msg = f"{partial}\nTIMEOUT after {timeout}s while running {test_file.name}\n"
        return FileResult(
            path=test_file,
            returncode=-1,
            duration_s=time.monotonic() - t0,
            tests_run=parse_tests_run(partial),
            output=msg,
            timed_out=True,
        )


def _schedule_order(test_files: Sequence[Path]) -> list[Path]:
    """Order largest test files first (LPT heuristic) to reduce parallel tail latency."""
    def sort_key(path: Path) -> tuple[int, str]:
        try:
            return (-path.stat().st_size, str(path))
        except OSError:
            return (0, str(path))

    return sorted(test_files, key=sort_key)


def run_suite(
    test_files: Sequence[Path],
    start_dir: Path,
    *,
    workers: int,
    verbose: bool = False,
    timeout: float | None = None,
    cwd: Path | None = None,
) -> list[FileResult]:
    """Run ``test_files`` across up to ``workers`` concurrent worker processes."""
    if not test_files:
        return []
    worker_count = max(1, min(workers, len(test_files)))
    results: list[FileResult] = []
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = [
            pool.submit(
                run_test_file, path, start_dir,
                verbose=verbose, timeout=timeout, cwd=cwd,
            )
            for path in _schedule_order(test_files)
        ]
        for fut in as_completed(futures):
            results.append(fut.result())
    results.sort(key=lambda r: str(r.path))
    return results


def _display_path(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def build_arg_parser() -> argparse.ArgumentParser:
    default_workers = os.cpu_count() or 1
    parser = argparse.ArgumentParser(description="Run Python unittest files in parallel worker processes.")
    parser.add_argument("-s", "--start-dir", default="tests", help="Directory to discover test files in (default: tests).")
    parser.add_argument("-p", "--pattern", default="test_*.py", help="Filename glob pattern to match (default: test_*.py).")
    parser.add_argument("-w", "--workers", type=int, default=default_workers, help=f"Number of parallel worker processes (default: {default_workers}).")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print per-file pass lines and pass -v to unittest.")
    parser.add_argument("--timeout", type=float, default=None, help="Optional per-file timeout in seconds.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be >= 1")

    cwd = Path.cwd()
    start_dir = Path(args.start_dir).resolve()
    test_files = discover_test_files(start_dir, args.pattern)
    if not test_files:
        print(f"ERROR: no test files matched pattern '{args.pattern}' in '{args.start_dir}'", file=sys.stderr)
        return 2

    effective_workers = max(1, min(args.workers, len(test_files)))
    wall_t0 = time.monotonic()
    results = run_suite(
        test_files, start_dir,
        workers=effective_workers, verbose=args.verbose, timeout=args.timeout, cwd=cwd,
    )
    wall_s = time.monotonic() - wall_t0

    failed = [r for r in results if not r.passed]
    passed_count = len(results) - len(failed)
    total_tests = sum(r.tests_run for r in results)

    if args.verbose:
        for res in results:
            tag = "PASS" if res.passed else "FAIL"
            print(f"{tag} {_display_path(res.path, cwd)} ({res.tests_run} tests, {res.duration_s:.2f}s)")

    for res in failed:
        status = "TIMEOUT" if res.timed_out else f"exit {res.returncode}"
        print(f"\n=== FAIL: {_display_path(res.path, cwd)} ({status}, {res.duration_s:.2f}s) ===", file=sys.stderr)
        if res.output:
            print(res.output.rstrip(), file=sys.stderr)

    slowest = sorted(results, key=lambda r: r.duration_s, reverse=True)[:5]
    if len(results) > 1:
        top_str = ", ".join(f"{_display_path(r.path, cwd)} ({r.duration_s:.2f}s)" for r in slowest)
        print(f"Slowest files: {top_str}")

    print(
        f"SUMMARY: {passed_count}/{len(results)} files passed, {len(failed)} failed "
        f"({total_tests} tests) in {wall_s:.2f}s ({effective_workers} workers)"
    )
    if failed:
        print(f"FAILED FILES: {', '.join(_display_path(r.path, cwd) for r in failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
