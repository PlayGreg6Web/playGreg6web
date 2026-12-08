"""Unit tests for `--golden-audit` / `--golden-dir` in tools/run_browser_boot.py."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import run_browser_boot  # noqa: E402
import visual_frame_audit  # noqa: E402


class TestRunBrowserBootGoldenAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = run_browser_boot.build_arg_parser()

    def test_off_by_default(self) -> None:
        args = self.parser.parse_args([])
        self.assertEqual(run_browser_boot.validate_golden_audit_args(args, REPO_ROOT), (False, None))

    def test_golden_dir_implies_audit(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            args = self.parser.parse_args(["--golden-dir", d])
            self.assertEqual(run_browser_boot.validate_golden_audit_args(args, REPO_ROOT), (True, Path(d)))

    def test_default_dir_from_data_root(self) -> None:
        args = self.parser.parse_args(["--golden-audit"])
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"PLAYGTA6_DATA_ROOT": d}, clear=False):
            os.environ.pop("PLAYGTA6_GOLDEN_DIR", None)
            self.assertEqual(run_browser_boot.validate_golden_audit_args(args, REPO_ROOT), (True, Path(d) / "goldens"))

    def test_refuses_golden_dir_inside_repo(self) -> None:
        args = self.parser.parse_args(["--golden-dir", str(REPO_ROOT / "work" / "goldens")])
        with self.assertRaises(run_browser_boot.RunnerError):
            run_browser_boot.validate_golden_audit_args(args, REPO_ROOT)

    def test_checkpoint_specs_are_valid_screenshot_events(self) -> None:
        triggers = run_browser_boot.validate_screenshot_at_specs(list(visual_frame_audit.GOLDEN_SCREENSHOT_SPECS))
        self.assertEqual([t.kind for t in triggers], ["event"] * 5)
        self.assertEqual(tuple(t.tag for t in triggers), visual_frame_audit.GOLDEN_SCREENSHOT_SPECS)


if __name__ == "__main__":
    unittest.main()
