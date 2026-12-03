"""Focused unit tests for `--visual-probe` CLI forwarding in tools/run_browser_boot.py."""

from __future__ import annotations

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import run_browser_boot  # noqa: E402


class TestRunBrowserBootVisualProbe(unittest.TestCase):
    def test_arg_parser_defaults_false_and_accepts_flag(self) -> None:
        parser = run_browser_boot.build_arg_parser()
        default_args = parser.parse_args([])
        self.assertIs(default_args.visual_probe, False)

        enabled_args = parser.parse_args(["--visual-probe"])
        self.assertIs(enabled_args.visual_probe, True)

    def test_build_target_url_appends_visual_probe_only_when_enabled(self) -> None:
        base_url = run_browser_boot.build_target_url("127.0.0.1", 8141)
        self.assertNotIn("visualProbe", base_url)

        probe_url = run_browser_boot.build_target_url("127.0.0.1", 8141, visual_probe=True)
        qs = parse_qs(urlparse(probe_url).query)
        self.assertEqual(qs.get("visualProbe"), ["1"])

    def test_dry_run_preview_url_includes_visual_probe(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_browser_boot.main(["--smoke", "--dry-run", "--visual-probe"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        qs = parse_qs(urlparse(payload["url"]).query)
        self.assertEqual(qs.get("visualProbe"), ["1"])


if __name__ == "__main__":
    unittest.main()
