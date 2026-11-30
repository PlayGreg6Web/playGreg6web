#!/usr/bin/env python3
"""Guardrail tests for the Emscripten Wasm64 runtime CI job in .github/workflows/ci.yml."""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
sys.path.insert(0, str(REPO_ROOT / "tools"))
import emsdk_locator  # noqa: E402


def _extract_job_block(workflow_text: str, job_id: str) -> str:
    """Return the raw YAML block for ``jobs.<job_id>`` using stdlib-only parsing."""
    lines = workflow_text.splitlines()
    jobs_idx = None
    for idx, line in enumerate(lines):
        if line.rstrip() == "jobs:":
            jobs_idx = idx
            break
    if jobs_idx is None:
        raise AssertionError("Missing top-level 'jobs:' mapping in .github/workflows/ci.yml")

    start_idx = None
    header = f"  {job_id}:"
    for idx in range(jobs_idx + 1, len(lines)):
        line = lines[idx]
        if line and not line.startswith(" ") and not line.startswith("#"):
            break
        if line.rstrip() == header:
            start_idx = idx
            break

    if start_idx is None:
        raise AssertionError(f"Job '{job_id}' not found under 'jobs:' in .github/workflows/ci.yml")

    end_idx = len(lines)
    for idx in range(start_idx + 1, len(lines)):
        line = lines[idx]
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent <= 2 and re.match(r"^[ ]{0,2}[A-Za-z0-9_-]+:", line):
            end_idx = idx
            break

    return "\n".join(lines[start_idx:end_idx])


class TestCiWasm64Guard(unittest.TestCase):
    def test_ci_workflow_yaml_structure_is_clean(self) -> None:
        self.assertTrue(CI_WORKFLOW.is_file(), ".github/workflows/ci.yml must exist")
        text = CI_WORKFLOW.read_text(encoding="utf-8")

        # YAML forbids tab indentation.
        for lineno, line in enumerate(text.splitlines(), start=1):
            leading = line[: len(line) - len(line.lstrip(" \t"))]
            self.assertNotIn(
                "\t",
                leading,
                f".github/workflows/ci.yml:{lineno} contains tab indentation",
            )

        # If PyYAML is installed in the test environment, perform full YAML parsing.
        try:
            import yaml  # type: ignore[import-not-found]
        except ImportError:
            yaml = None
        if yaml is not None:
            parsed = yaml.safe_load(text)
            self.assertIsInstance(parsed, dict)
            self.assertIn("jobs", parsed)
            self.assertIn("runtime-wasm64", parsed["jobs"])

        # Verify job IDs under `jobs:` are unique.
        job_ids: list[str] = []
        in_jobs = False
        for line in text.splitlines():
            if line.rstrip() == "jobs:":
                in_jobs = True
                continue
            if not in_jobs:
                continue
            if line and not line.startswith(" ") and not line.startswith("#"):
                break
            m = re.match(r"^  ([A-Za-z0-9_-]+):\s*$", line)
            if m:
                job_ids.append(m.group(1))
        self.assertEqual(len(job_ids), len(set(job_ids)), f"Duplicate CI job IDs: {job_ids}")
        self.assertIn("runtime-wasm64", job_ids)

    def test_runtime_wasm64_job_pins_emsdk_and_builds_core_and_boot_units(self) -> None:
        text = CI_WORKFLOW.read_text(encoding="utf-8")
        job_block = _extract_job_block(text, "runtime-wasm64")
        pinned_version = emsdk_locator.REQUIRED_EMSCRIPTEN_VERSION

        self.assertIn("name: Wasm64 Runtime Build (Emscripten)", job_block)
        self.assertIn("runs-on: ubuntu-latest", job_block)
        self.assertIn("mymindstorm/setup-emsdk@v14", job_block)
        self.assertRegex(
            job_block,
            rf"version:\s*['\"]?{re.escape(pinned_version)}['\"]?",
            f"runtime-wasm64 must pin Emscripten version {pinned_version}",
        )
        self.assertIn("actions-cache-folder: emsdk-cache", job_block)
        self.assertIn("hendrikmuhs/ccache-action@v1.2", job_block)
        self.assertIn("key: runtime-wasm64", job_block)

        for required_token in (
            "emcmake cmake -S runtime -B runtime/build-wasm64 -G Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-sMEMORY64=1",
            "-pthread",
            "-fPIC",
            "playgta6_core",
            "runtime/wasm_boot.cpp",
            "runtime/main.cpp",
            "-matomics",
            "-mbulk-memory",
            "-mmutable-globals",
            "-fwasm-exceptions",
            "-DPG6_BOOT_LINKED_GUEST=1",
            "-sERROR_ON_UNDEFINED_SYMBOLS=1",
            "tools/wasm_test_support/host_imports.js",
            "tools/check_wasm_exports.py",
            "--require-memory64",
            "--require-shared-memory",
            "--require-host-imports",
        ):
            self.assertIn(
                required_token,
                job_block,
                f"runtime-wasm64 job missing required guardrail token: {required_token}",
            )


if __name__ == "__main__":
    unittest.main()
