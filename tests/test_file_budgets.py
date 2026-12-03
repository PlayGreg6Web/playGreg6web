import json
import tempfile
import unittest
from pathlib import Path

from tools import check_file_budgets


class TestFileLineBudgets(unittest.TestCase):
    def test_repo_satisfies_file_line_budgets(self) -> None:
        violations, _ = check_file_budgets.check_budgets(
            check_file_budgets.REPO_ROOT,
            check_file_budgets.DEFAULT_MANIFEST,
        )
        self.assertEqual(
            violations,
            [],
            "Source file line-budget violations found:\n" + "\n".join(violations),
        )

    def test_new_oversized_production_file_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "budgets.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema": "playgta6-file-line-budgets-v1",
                        "default_prod_max_lines": 10,
                        "default_test_max_lines": 20,
                        "budgets": {},
                    }
                ),
                encoding="utf-8",
            )
            mod = root / "web" / "workers" / "new_monolith.js"
            mod.parent.mkdir(parents=True, exist_ok=True)
            mod.write_text("\n".join(f"// line {i}" for i in range(11)) + "\n", encoding="utf-8")

            violations, _ = check_file_budgets.check_budgets(
                root, manifest, rel_paths=["web/workers/new_monolith.js"]
            )
            self.assertEqual(len(violations), 1)
            self.assertIn("new_monolith.js", violations[0])
            self.assertIn("11 lines exceeds production file ceiling of 10", violations[0])

    def test_legacy_budget_enforces_no_growth_and_reports_shrink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "budgets.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema": "playgta6-file-line-budgets-v1",
                        "default_prod_max_lines": 10,
                        "default_test_max_lines": 20,
                        "budgets": {"web/workers/legacy.js": 15},
                    }
                ),
                encoding="utf-8",
            )
            mod = root / "web" / "workers" / "legacy.js"
            mod.parent.mkdir(parents=True, exist_ok=True)

            # Growing past budget fails.
            mod.write_text("\n".join(f"// line {i}" for i in range(16)) + "\n", encoding="utf-8")
            violations, _ = check_file_budgets.check_budgets(
                root, manifest, rel_paths=["web/workers/legacy.js"]
            )
            self.assertEqual(len(violations), 1)
            self.assertIn("exceeds legacy budget of 15", violations[0])

            # Shrinking under default ceiling passes and emits ratchet tip.
            mod.write_text("\n".join(f"// line {i}" for i in range(8)) + "\n", encoding="utf-8")
            violations, shrinkable = check_file_budgets.check_budgets(
                root, manifest, rel_paths=["web/workers/legacy.js"]
            )
            self.assertEqual(violations, [])
            self.assertEqual(len(shrinkable), 1)
            self.assertIn("--update-ratchet", shrinkable[0])

    def test_wgpu_worker_budget_locked_well_below_5000(self) -> None:
        manifest = check_file_budgets.load_manifest(check_file_budgets.DEFAULT_MANIFEST)
        budgets = manifest.get("budgets", {})
        self.assertIn("web/workers/wgpu_worker.js", budgets)
        self.assertLessEqual(budgets["web/workers/wgpu_worker.js"], 4500)


if __name__ == "__main__":
    unittest.main()
