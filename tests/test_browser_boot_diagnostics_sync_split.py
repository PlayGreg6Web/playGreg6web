import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import browser_boot_diagnostics as diag  # noqa: E402


class TestSyncUnchangedSplitTelemetry(unittest.TestCase):
    def test_whitelist_and_digest_snake_case(self) -> None:
        raw_tb = {
            "budget_mb": 2048,
            "used_mb": 512,
            "peak_used_mb": 768,
            "sync_copied_mb": 14,
            "sync_unchanged_mb": 56,
            "sync_unchanged_in_window_mb": 37,
            "sync_unchanged_non_window_mb": 19,
        }
        tb = diag._summarize_texture_budget(raw_tb)
        self.assertIsNotNone(tb)
        self.assertEqual(tb["sync_copied_mb"], 14)
        self.assertEqual(tb["sync_unchanged_mb"], 56)
        self.assertEqual(tb["sync_unchanged_in_window_mb"], 37)
        self.assertEqual(tb["sync_unchanged_non_window_mb"], 19)

        digest = "\n".join(diag.format_runtime_diagnostics_digest({"texture_budget": tb}))
        self.assertIn(
            "texture_budget sync: copied=14MB, unchanged=56MB (in_window=37MB, non_window=19MB)",
            digest,
        )

    def test_whitelist_camel_case_aliases(self) -> None:
        raw_tb = {
            "budgetMb": 1024,
            "usedMb": 256,
            "syncCopiedMb": 3,
            "syncUnchangedMb": 25,
            "syncUnchangedInWindowMb": 20,
            "syncUnchangedNonWindowMb": 5,
        }
        tb = diag._summarize_texture_budget(raw_tb)
        self.assertIsNotNone(tb)
        self.assertEqual(tb["sync_unchanged_in_window_mb"], 20)
        self.assertEqual(tb["sync_unchanged_non_window_mb"], 5)

    def test_digest_omits_split_when_absent(self) -> None:
        tb = diag._summarize_texture_budget(
            {"budget_mb": 1024, "used_mb": 128, "sync_copied_mb": 4, "sync_unchanged_mb": 12}
        )
        self.assertIsNotNone(tb)
        self.assertNotIn("sync_unchanged_in_window_mb", tb)
        self.assertNotIn("sync_unchanged_non_window_mb", tb)
        digest = "\n".join(diag.format_runtime_diagnostics_digest({"texture_budget": tb}))
        self.assertIn("texture_budget sync: copied=4MB, unchanged=12MB", digest)
        self.assertNotIn("in_window=", digest)


if __name__ == "__main__":
    unittest.main()
