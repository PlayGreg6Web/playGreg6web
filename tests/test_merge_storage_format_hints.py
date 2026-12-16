"""Unit tests for tools/merge_storage_format_hints.py."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import merge_storage_format_hints as msh  # noqa: E402


def _write_json(path: Path, obj: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


class TestMergeStorageFormatHints(unittest.TestCase):
    def test_format_normalization_covers_all_runtime_formats(self) -> None:
        cases = {
            "r8uint": "r32uint",
            "r16uint": "r32uint",
            "r32uint": "r32uint",
            "stencil8": "r32uint",
            "rg8uint": "rg32uint",
            "rg16uint": "rg32uint",
            "rg32uint": "rg32uint",
            "rgb10a2uint": "rgba32uint",
            "rgba32uint": "rgba32uint",
            "rgba16uint": "rgba16uint",
            "rgba8uint": "rgba8uint",
            "r8sint": "r32sint",
            "r16sint": "r32sint",
            "r32sint": "r32sint",
            "rg8sint": "rg32sint",
            "rg16sint": "rg32sint",
            "rg32sint": "rg32sint",
            "rgba8sint": "rgba8sint",
            "rgba16sint": "rgba16sint",
            "rgba32sint": "rgba32sint",
            "r16float": "rgba16float",
            "rg16float": "rgba16float",
            "rg11b10ufloat": "rgba16float",
            "rgb10a2unorm": "rgba16float",
            "r16unorm": "rgba16float",
            "rg16unorm": "rgba16float",
            "rgba16unorm": "rgba16float",
            "r16snorm": "rgba16float",
            "rg16snorm": "rgba16float",
            "rgba16snorm": "rgba16float",
            "rgba16float": "rgba16float",
            "r32float": "r32float",
            "rg32float": "rg32float",
            "rgba32float": "rgba32float",
            "depth16unorm": "r32float",
            "depth24plus-stencil8": "r32float",
            "depth32float": "r32float",
            "r8snorm": "rgba8snorm",
            "rg8snorm": "rgba8snorm",
            "rgba8snorm": "rgba8snorm",
            "r8unorm": "rgba8unorm",
            "rg8unorm": "rgba8unorm",
            "rgba8unorm": "rgba8unorm",
            "rgba8unorm-srgb": "rgba8unorm",
            "bgra8unorm": "bgra8unorm",
            "bgra8unorm-srgb": "bgra8unorm",
        }
        for raw, expected in cases.items():
            self.assertEqual(msh.normalize_storage_format(raw), expected, raw)
            self.assertEqual(msh.normalize_storage_format(raw.upper()), expected, raw.upper())
        self.assertIsNone(msh.normalize_storage_format("bc7-rgba-unorm"))
        self.assertIsNone(msh.normalize_storage_format("undefined"))
        self.assertIsNone(msh.normalize_storage_format(""))

    def test_merge_latest_policy_overrides_stale_hints_and_sorts_deterministically(self) -> None:
        old = [
            {"hash": "0x520556bd79032444", "stage": "compute", "group": 0, "binding": 33, "format": "rgba8unorm"},
            {"hash": "0x520556bd79032444", "stage": "compute", "group": 0, "binding": 35, "format": "rgba16float"},
            {"hash": "0x00000000000000aa", "stage": "compute", "group": 0, "binding": 1, "format": "r16float"},
        ]
        new = [
            {"hash": "0x520556bd79032444", "stage": "compute", "group": 0, "binding": 33, "format": "r32uint"},
            {"hash": "0x520556bd79032444", "stage": "compute", "group": 0, "binding": 35, "format": "r16uint"},
            {"hash": "0x4a54969d0af40f3f", "stage": "compute", "group": 0, "binding": 30, "format": "rg11b10ufloat"},
            {"hash": "0x4a54969d0af40f3f", "stage": "compute", "group": 0, "binding": 31, "format": "bc7-rgba-unorm"},
        ]
        merged, stats = msh.merge_storage_hints([("old", old), ("new", new)], policy="latest")
        self.assertEqual(stats["merged_hints"], 4)
        self.assertEqual(stats["unique_shaders"], 3)
        self.assertEqual(stats["conflicts"], 2)
        self.assertEqual(stats["overrides"], 2)
        self.assertEqual(stats["skipped_unknown_format"], 1)
        by_key = {(h["hash"], h["group"], h["binding"]): h["format"] for h in merged}
        self.assertEqual(by_key[("0x00000000000000aa", 0, 1)], "rgba16float")
        self.assertEqual(by_key[("0x4a54969d0af40f3f", 0, 30)], "rgba16float")
        self.assertEqual(by_key[("0x520556bd79032444", 0, 33)], "r32uint")
        self.assertEqual(by_key[("0x520556bd79032444", 0, 35)], "r32uint")
        # Strictly ascending by (hash, group, binding)
        keys = [(h["hash"], h["group"], h["binding"]) for h in merged]
        self.assertEqual(keys, sorted(keys))

    def test_merge_highest_priority_and_first_policies(self) -> None:
        a = [{"hash": "0x1111111111111111", "stage": "compute", "group": 0, "binding": 4, "format": "r32uint"}]
        b = [{"hash": "0x1111111111111111", "stage": "compute", "group": 0, "binding": 4, "format": "rgba8unorm"}]
        merged_prio, stats_prio = msh.merge_storage_hints([("a", a), ("b", b)], policy="highest-priority")
        self.assertEqual(merged_prio[0]["format"], "r32uint")
        self.assertEqual(stats_prio["overrides"], 0)
        self.assertEqual(stats_prio["conflicts"], 1)

        merged_first, stats_first = msh.merge_storage_hints([("a", a), ("b", b)], policy="first")
        self.assertEqual(merged_first[0]["format"], "r32uint")
        self.assertEqual(stats_first["overrides"], 0)

        merged_latest, stats_latest = msh.merge_storage_hints([("a", a), ("b", b)], policy="latest")
        self.assertEqual(merged_latest[0]["format"], "rgba8unorm")
        self.assertEqual(stats_latest["overrides"], 1)

    def test_cli_merges_nested_run_dirs_boot_report_and_reflect_st_spill(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_a = _write_json(
                root / "run-a" / "menu-20261216" / "storage_format_hints.json",
                {
                    "version": 1,
                    "hints": [
                        {"hash": "0xa52ecaeafba319b7", "stage": "compute", "group": 0, "binding": 34, "format": "r32uint"},
                        {"hash": "0xa52ecaeafba319b7", "stage": "compute", "group": 3, "binding": 1, "format": "r32uint"},
                        {"hash": "0xa52ecaeafba319b7", "stage": "compute", "group": 0, "binding": 99, "format": "r32uint"},
                        {"hash": "0x2222222222222222", "stage": "fragment", "group": 0, "binding": 5, "format": "rgba16float"},
                    ],
                },
            )
            _ = run_a
            boot_report = _write_json(
                root / "run-b" / "boot-report.json",
                {
                    "storage_texture_census": {
                        "storage_format_hints": {
                            "entries": [
                                {
                                    "shader_hash": "0x15f60c5d90b7fed2",
                                    "stage": "cs",
                                    "group": 0,
                                    "binding": 40,
                                    "wgpu_format": "r16uint",
                                    "recommended_storage_format": "r32uint",
                                    "hits": 14,
                                }
                            ]
                        }
                    }
                },
            )
            reflect = _write_json(
                root / "pack.reflect.json",
                {
                    "stages": {
                        "0xa52ecaeafba319b7": {
                            "bindings": [
                                {"group": 0, "binding": 34, "kind": "storage_texture"},
                            ],
                            "st_spill": {
                                "group": 3,
                                "binding": 6,
                                "entries": [{"slot": 1, "storage_format": 40}],
                            },
                        },
                        "0x2222222222222222": {
                            "bindings": [
                                {"group": 0, "binding": 133, "kind": "storage_texture"},
                            ]
                        },
                    }
                },
            )
            out_file = root / "merged.json"
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                rc = msh.main([
                    str(root / "run-a"),
                    "--from-boot-report",
                    str(boot_report),
                    "--reflect",
                    str(reflect),
                    "--json-report",
                    "-o",
                    str(out_file),
                ])
            self.assertEqual(rc, 0, stderr.getvalue())
            report = json.loads(stdout.getvalue())
            self.assertEqual(report["merged_hints"], 4)
            self.assertEqual(report["reflect"], {"kept": 2, "shifted": 1, "dropped": 1, "unknown_stage": 1})
            written = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(written["version"], 1)
            by_key = {(h["hash"], h["group"], h["binding"]): h["format"] for h in written["hints"]}
            self.assertEqual(by_key[("0xa52ecaeafba319b7", 0, 34)], "r32uint")
            self.assertEqual(by_key[("0xa52ecaeafba319b7", 3, 1)], "r32uint")
            self.assertNotIn(("0xa52ecaeafba319b7", 0, 99), by_key)
            self.assertEqual(by_key[("0x2222222222222222", 0, 133)], "rgba16float")
            self.assertEqual(by_key[("0x15f60c5d90b7fed2", 0, 40)], "r32uint")

    def test_cli_discovers_nested_run_directories_in_mtime_order(self) -> None:
        import os

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs = root / "runs"
            older = _write_json(
                runs / "series-z" / "run-older" / "storage_format_hints.json",
                {
                    "version": 1,
                    "hints": [
                        {
                            "hash": "0x520556bd79032444",
                            "stage": "compute",
                            "group": 0,
                            "binding": 33,
                            "format": "rgba8unorm",
                        }
                    ],
                },
            )
            newer = _write_json(
                runs / "series-a" / "run-newer" / "storage_format_hints.json",
                {
                    "version": 1,
                    "hints": [
                        {
                            "hash": "0x520556bd79032444",
                            "stage": "compute",
                            "group": 0,
                            "binding": 33,
                            "format": "r32uint",
                        }
                    ],
                },
            )
            # Even though "series-a" sorts before "series-z" lexicographically, newer mtime wins under latest.
            os.utime(older, (1_700_000_000, 1_700_000_000))
            os.utime(newer, (1_700_000_100, 1_700_000_100))
            out_file = root / "merged.json"
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                rc = msh.main([str(runs), "--json-report", "-o", str(out_file)])
            self.assertEqual(rc, 0, stderr.getvalue())
            report = json.loads(stdout.getvalue())
            self.assertEqual(report["inputs"], 2)
            self.assertEqual(report["merged_hints"], 1)
            self.assertEqual(report["overrides"], 1)
            written = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(written["hints"][0]["format"], "r32uint")

    def test_cli_returns_2_on_missing_or_malformed_input(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad = _write_json(root / "bad.json", {"version": 2, "hints": []})
            out_file = root / "out.json"
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                rc = msh.main([str(bad), "-o", str(out_file)])
            self.assertEqual(rc, 2)
            self.assertFalse(out_file.exists())


if __name__ == "__main__":
    unittest.main()
