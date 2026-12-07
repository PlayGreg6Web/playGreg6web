#!/usr/bin/env python3
"""Unit tests for tools/extract_storage_format_hints.py (#2419)."""

from __future__ import annotations

import contextlib
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import extract_storage_format_hints as ext  # noqa: E402

HASH_A = "0x311b9e5fc666d0b5"
HASH_B = "0x00123456789abcde"
HASH_C = "0xfedcba9876543210"


def _census_entry(
    shader_hash: str = HASH_A,
    *,
    stage: str = "cs",
    group: int = 0,
    binding: int = 3,
    kind: str = "format_mismatch",
    guest_dxgi: int = 10,
    wgpu_format: str = "rgba16float",
    declared_storage_format: str = "rgba8unorm",
    recommended_storage_format: str = "rgba16float",
    hits: int = 25149,
) -> dict[str, object]:
    return {
        "shader_hash": shader_hash,
        "stage": stage,
        "group": group,
        "binding": binding,
        "kind": kind,
        "guest_dxgi": guest_dxgi,
        "wgpu_format": wgpu_format,
        "declared_storage_format": declared_storage_format,
        "recommended_storage_format": recommended_storage_format,
        "hits": hits,
    }


def _standalone_hint(
    h: str = HASH_A,
    *,
    group: int = 0,
    binding: int = 3,
    fmt: str = "rgba16float",
    stage: str | None = "compute",
    hits: int | None = None,
) -> dict[str, object]:
    obj: dict[str, object] = {
        "hash": h,
        "group": group,
        "binding": binding,
        "format": fmt,
    }
    if stage is not None:
        obj["stage"] = stage
    if hits is not None:
        obj["hits"] = hits
    return obj


class ExtractionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="pg6_storage_hints_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_extracts_browser_boot_report_runtime_diagnostics(self) -> None:
        # Includes Run #2 rgba16float case, non-zero-padded C++ 0x%llx hash, depth_untwinned,
        # unknown stage, zero-hash entry (skipped cleanly), and unsupported format (skipped cleanly).
        report = {
            "schema": "playgta6-boot-report",
            "version": 2,
            "runtime_diagnostics": {
                "storage_format_hints": {
                    "total": 25200,
                    "tracked": 5,
                    "dropped": 0,
                    "entries": [
                        _census_entry(
                            HASH_A,
                            stage="cs",
                            group=0,
                            binding=3,
                            wgpu_format="rgba16float",
                            declared_storage_format="rgba8unorm",
                            recommended_storage_format="rgba16float",
                            hits=25149,
                        ),
                        _census_entry(
                            "0x123456789abcde",  # unpadded 14-hex from C++ hex_u64
                            stage="ps",
                            group=1,
                            binding=7,
                            kind="depth_untwinned",
                            wgpu_format="depth32float",
                            declared_storage_format="rgba8unorm",
                            recommended_storage_format="r32float",
                            hits=40,
                        ),
                        _census_entry(
                            HASH_C,
                            stage="unknown",
                            group=0,
                            binding=1,
                            kind="depth_untwinned",
                            wgpu_format="depth24plus-stencil8",
                            declared_storage_format="rgba8unorm",
                            recommended_storage_format="r32uint",
                            hits=11,
                        ),
                        _census_entry(
                            "0x0",  # unresolved shader hash recorded by bridge
                            group=0,
                            binding=2,
                            recommended_storage_format="rgba16float",
                            hits=5,
                        ),
                        _census_entry(
                            HASH_C,
                            group=0,
                            binding=9,
                            wgpu_format="bc7-rgba-unorm",
                            recommended_storage_format="undefined",
                            hits=3,
                        ),
                    ],
                }
            },
        }
        report_path = self.tmp / "boot-report.json"
        report_path.write_text(json.dumps(report), encoding="utf-8")

        doc, stats, labels, notes = ext.extract_and_merge_paths([report_path])
        self.assertEqual(labels, ["boot-report.json"])
        self.assertEqual(notes, [])
        self.assertEqual(doc["version"], 1)
        self.assertEqual(stats.entries_read, 3)
        self.assertEqual(stats.skipped_zero_hash, 1)
        self.assertEqual(stats.skipped_unsupported, 1)
        self.assertEqual(stats.unique_shaders, 3)
        self.assertEqual(stats.total_hits, 25149 + 40 + 11)
        self.assertEqual(stats.conflicts, [])
        self.assertEqual(
            stats.format_histogram,
            {"r32float": 1, "r32uint": 1, "rgba16float": 1},
        )

        # Deterministically sorted ascending by (hash, group, binding).
        self.assertEqual(
            doc["hints"],
            [
                {
                    "hash": HASH_B,
                    "group": 1,
                    "binding": 7,
                    "format": "r32float",
                    "stage": "fragment",
                    "hits": 40,
                },
                {
                    "hash": HASH_A,
                    "group": 0,
                    "binding": 3,
                    "format": "rgba16float",
                    "stage": "compute",
                    "hits": 25149,
                },
                {
                    "hash": HASH_C,
                    "group": 0,
                    "binding": 1,
                    "format": "r32uint",
                    "hits": 11,
                },
            ],
        )

    def test_extracts_native_storage_texture_census_and_raw_payloads(self) -> None:
        native_report = {
            "schema": "playgta6-native-boot-report",
            "storage_texture_census": {
                "samples": 4,
                "storage_format_hints": {
                    "total": 12,
                    "tracked": 1,
                    "dropped": 0,
                    "entries": [_census_entry(HASH_A, group=0, binding=2, hits=12)],
                },
            },
        }
        raw_hints_payload = {
            "total": 7,
            "tracked": 1,
            "dropped": 0,
            "entries": [
                _census_entry(
                    HASH_B,
                    stage="vs",
                    group=2,
                    binding=4,
                    wgpu_format="rgba8unorm-srgb",
                    recommended_storage_format="undefined",
                    hits=7,
                )
            ],
        }
        camel_diag = {
            "bootState": {
                "runtimeDiagnostics": {
                    "storageFormatHints": {
                        "entries": [
                            {
                                "shaderHash": HASH_C,
                                "stage": "compute",
                                "group": 0,
                                "binding": 5,
                                "recommendedStorageFormat": "rg32float",
                                "hits": 3,
                            }
                        ]
                    }
                }
            }
        }
        p1 = self.tmp / "native-boot-report.json"
        p2 = self.tmp / "raw-hints.json"
        p3 = self.tmp / "camel-diag.json"
        p1.write_text(json.dumps(native_report), encoding="utf-8")
        p2.write_text(json.dumps(raw_hints_payload), encoding="utf-8")
        p3.write_text(json.dumps(camel_diag), encoding="utf-8")

        doc, stats, _, _ = ext.extract_and_merge_paths([p1, p2, p3])
        self.assertEqual(len(doc["hints"]), 3)
        self.assertEqual(stats.total_hits, 22)
        by_hash = {h["hash"]: h for h in doc["hints"]}
        self.assertEqual(by_hash[HASH_A]["format"], "rgba16float")
        self.assertEqual(by_hash[HASH_B]["format"], "rgba8unorm")  # sRGB canonicalized
        self.assertEqual(by_hash[HASH_B]["stage"], "vertex")
        self.assertEqual(by_hash[HASH_C]["format"], "rg32float")

    def test_multi_run_merging_dedup_sorting_and_hit_summing(self) -> None:
        run1 = self.tmp / "run1"
        run1.mkdir()
        (run1 / "boot-report.json").write_text(
            json.dumps(
                {
                    "runtime_diagnostics": {
                        "storage_format_hints": {
                            "entries": [
                                _census_entry(HASH_C, group=0, binding=4, recommended_storage_format="r16uint", hits=10),
                                _census_entry(HASH_A, group=0, binding=3, recommended_storage_format="rgba16float", hits=100),
                            ]
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        run2 = self.tmp / "run2"
        run2.mkdir()
        (run2 / "storage_format_hints.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "hints": [
                        _standalone_hint(HASH_C, group=0, binding=4, fmt="r32uint", stage="compute", hits=25),
                        _standalone_hint(HASH_A, group=0, binding=3, fmt="rgba16float", stage="compute", hits=50),
                        _standalone_hint(HASH_A, group=0, binding=1, fmt="rgba32float", stage=None, hits=None),
                    ],
                }
            ),
            encoding="utf-8",
        )
        # Empty directory should be skipped with a note when other valid inputs exist.
        empty_dir = self.tmp / "run3_empty"
        empty_dir.mkdir()

        doc, stats, labels, notes = ext.extract_and_merge_paths([run1, run2, empty_dir])
        self.assertEqual(len(notes), 1)
        self.assertIn("run3_empty", notes[0])
        self.assertEqual(labels, ["run1/boot-report.json", "run2/storage_format_hints.json"])
        # r16uint and r32uint both canonicalize to r32uint -> zero conflicts!
        self.assertEqual(stats.conflicts, [])
        self.assertEqual(
            [(h["hash"], h["group"], h["binding"], h["format"], h.get("hits")) for h in doc["hints"]],
            [
                (HASH_A, 0, 1, "rgba32float", None),
                (HASH_A, 0, 3, "rgba16float", 150),
                (HASH_C, 0, 4, "r32uint", 35),
            ],
        )

    def test_run_dir_with_both_boot_report_and_hints_is_idempotent(self) -> None:
        run_dir = self.tmp / "run_both"
        run_dir.mkdir()
        (run_dir / "boot-report.json").write_text(
            json.dumps(
                {
                    "runtime_diagnostics": {
                        "storage_format_hints": {
                            "entries": [_census_entry(HASH_A, group=0, binding=3, hits=42)]
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        # Previously extracted output inside the same run dir should not double-count hits.
        out_path = run_dir / "storage_format_hints.json"
        doc1, _, _, _ = ext.extract_and_merge_paths([run_dir])
        ext.write_storage_format_hints_atomic(out_path, doc1)

        doc2, stats2, labels2, _ = ext.extract_and_merge_paths([run_dir])
        self.assertEqual(labels2, ["run_both/boot-report.json"])
        self.assertEqual(doc2, doc1)
        self.assertEqual(stats2.total_hits, 42)

    def test_run_dir_falls_back_to_hints_file_when_boot_report_has_no_hints(self) -> None:
        run_dir = self.tmp / "run_fallback"
        run_dir.mkdir()
        (run_dir / "boot-report.json").write_text(json.dumps({"status": "ok"}), encoding="utf-8")
        (run_dir / "storage_format_hints.json").write_text(
            json.dumps({"version": 1, "hints": [_standalone_hint(HASH_A, fmt="r32uint")]}),
            encoding="utf-8",
        )
        doc, _, labels, _ = ext.extract_and_merge_paths([run_dir])
        self.assertEqual(
            labels,
            ["run_fallback/boot-report.json", "run_fallback/storage_format_hints.json"],
        )
        self.assertEqual(len(doc["hints"]), 1)
        self.assertEqual(doc["hints"][0]["format"], "r32uint")


class ConflictPolicyTests(unittest.TestCase):
    def _conflicting_entries(self) -> list[ext.RawHintEntry]:
        return [
            ext.RawHintEntry(HASH_A, 0, 3, "rgba8unorm", "compute", 100, "run1"),
            ext.RawHintEntry(HASH_A, 0, 3, "rgba16float", "compute", 25149, "run2"),
            ext.RawHintEntry(HASH_A, 0, 3, "rgba32float", "compute", 5, "run3"),
            ext.RawHintEntry(HASH_A, 0, 3, "bgra8unorm", "compute", 2, "run4"),
        ]

    def test_prefer_highest_precision_default(self) -> None:
        doc, stats = ext.merge_storage_format_hints(self._conflicting_entries())
        self.assertEqual(len(doc["hints"]), 1)
        self.assertEqual(doc["hints"][0]["format"], "rgba32float")
        self.assertEqual(doc["hints"][0]["hits"], 25256)
        self.assertEqual(len(stats.conflicts), 1)
        conflict = stats.conflicts[0]
        self.assertEqual(conflict.chosen_format, "rgba32float")
        self.assertEqual(
            conflict.observed_formats,
            ("rgba8unorm", "rgba16float", "rgba32float", "bgra8unorm"),
        )
        self.assertEqual(conflict.policy, "prefer-highest-precision")

    def test_prefer_highest_precision_rgba16float_over_rgba8unorm(self) -> None:
        entries = [
            ext.RawHintEntry(HASH_A, 0, 3, "rgba8unorm", "compute", 10, "run1"),
            ext.RawHintEntry(HASH_A, 0, 3, "rgba16float", "compute", 25149, "run2"),
        ]
        doc, stats = ext.merge_storage_format_hints(entries, on_conflict="prefer-highest-precision")
        self.assertEqual(doc["hints"][0]["format"], "rgba16float")
        self.assertEqual(len(stats.conflicts), 1)

    def test_precision_ordering_is_strict_total_order_and_lossless(self) -> None:
        ranks = [ext.storage_format_precision_rank(f) for f in ext.CANONICAL_STORAGE_FORMATS]
        self.assertEqual(len(ranks), len(set(ranks)), "every canonical format must have a unique rank")

        r = ext.storage_format_precision_rank
        self.assertGreater(r("rgba32float"), r("rgba16float"))
        self.assertGreater(r("rgba16float"), r("rgba8snorm"))
        self.assertGreater(r("rgba8snorm"), r("rgba8unorm"))
        self.assertGreater(r("rgba8unorm"), r("bgra8unorm"))
        self.assertGreater(r("rgba32float"), r("rg32float"))
        self.assertGreater(r("rg32float"), r("r32float"))
        self.assertGreater(r("r32float"), r("rgba8unorm"))
        self.assertGreater(r("r32uint"), r("rgba8unorm"))
        self.assertGreater(r("rgba32uint"), r("rgba16uint"))
        self.assertGreater(r("rgba16uint"), r("rgba8uint"))
        self.assertGreater(r("rgba32uint"), r("rg32uint"))
        self.assertGreater(r("rg32uint"), r("r32uint"))
        self.assertGreater(r("rgba32sint"), r("rgba16sint"))
        self.assertGreater(r("rgba16sint"), r("rgba8sint"))

    def test_keep_first_policy(self) -> None:
        doc, stats = ext.merge_storage_format_hints(
            self._conflicting_entries(), on_conflict="keep-first"
        )
        self.assertEqual(doc["hints"][0]["format"], "rgba8unorm")
        self.assertEqual(stats.conflicts[0].chosen_format, "rgba8unorm")

    def test_keep_last_policy(self) -> None:
        doc, stats = ext.merge_storage_format_hints(
            self._conflicting_entries(), on_conflict="keep-last"
        )
        self.assertEqual(doc["hints"][0]["format"], "bgra8unorm")
        self.assertEqual(stats.conflicts[0].chosen_format, "bgra8unorm")

    def test_error_policy_raises(self) -> None:
        with self.assertRaises(ext.StorageFormatHintsError) as ctx:
            ext.merge_storage_format_hints(self._conflicting_entries(), on_conflict="error")
        self.assertIn("format conflict", str(ctx.exception))
        self.assertIn(HASH_A, str(ctx.exception))


class MalformedAndEmptyInputTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="pg6_storage_hints_bad_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_empty_and_missing_fields_produce_valid_empty_document(self) -> None:
        cases = [
            {},
            {"schema": "playgta6-boot-report", "status": "ok"},
            {"runtime_diagnostics": {}},
            {"runtime_diagnostics": {"storage_format_hints": None}},
            {"runtime_diagnostics": {"storage_format_hints": {}}},
            {"runtime_diagnostics": {"storage_format_hints": {"total": 0, "tracked": 0, "entries": []}}},
            {"storage_texture_census": {}},
            {"version": 1, "hints": []},
        ]
        for idx, payload in enumerate(cases):
            p = self.tmp / f"empty_{idx}.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            doc, stats, _, _ = ext.extract_and_merge_paths([p])
            self.assertEqual(doc, {"version": 1, "hints": []}, f"case {idx}")
            self.assertEqual(stats.entries_read, 0)
            self.assertEqual(stats.unique_shaders, 0)
            self.assertEqual(ext.format_storage_format_hints_json(doc), '{"version": 1, "hints": []}\n')

    def test_rejects_malformed_inputs(self) -> None:
        bad_payloads = [
            ("not_json.json", "{broken"),
            ("list_root.json", "[]"),
            ("bad_version.json", json.dumps({"version": 2, "hints": []})),
            ("bool_version.json", json.dumps({"version": True, "hints": []})),
            ("bad_hints_type.json", json.dumps({"version": 1, "hints": {}})),
            ("bad_hash.json", json.dumps({"version": 1, "hints": [_standalone_hint("0xZZZ")]})),
            ("zero_hash_standalone.json", json.dumps({"version": 1, "hints": [_standalone_hint("0x0000000000000000")]})),
            ("bad_group.json", json.dumps({"version": 1, "hints": [_standalone_hint(group=-1)]})),
            ("bool_group.json", json.dumps({"version": 1, "hints": [_standalone_hint(group=True)]})),
            ("bad_binding.json", json.dumps({"version": 1, "hints": [_standalone_hint(binding=2**32)]})),
            ("bad_hits.json", json.dumps({"version": 1, "hints": [_standalone_hint(hits=-3)]})),
            ("bad_block.json", json.dumps({"runtime_diagnostics": {"storage_format_hints": 123}})),
            ("bad_entries.json", json.dumps({"runtime_diagnostics": {"storage_format_hints": {"entries": "nope"}}})),
        ]
        for filename, content in bad_payloads:
            p = self.tmp / filename
            p.write_text(content, encoding="utf-8")
            with self.assertRaises(ext.StorageFormatHintsError, msg=f"expected error for {filename}"):
                ext.extract_and_merge_paths([p])

    def test_nonexistent_path_and_empty_dir_only_error(self) -> None:
        with self.assertRaises(ext.StorageFormatHintsError):
            ext.extract_and_merge_paths([self.tmp / "does-not-exist.json"])

        empty = self.tmp / "empty_only"
        empty.mkdir()
        with self.assertRaises(ext.StorageFormatHintsError):
            ext.extract_and_merge_paths([empty])

    def test_validate_doc_catches_schema_violations(self) -> None:
        invalid_docs = [
            {"version": 2, "hints": []},
            {"version": 1, "hints": "not-list"},
            {"version": 1, "hints": [{"hash": "0x1234", "group": 0, "binding": 0, "format": "r32uint"}]},
            {"version": 1, "hints": [{"hash": "0x311B9E5FC666D0B5", "group": 0, "binding": 0, "format": "r32uint"}]},
            {"version": 1, "hints": [{"hash": HASH_A, "group": 0, "binding": 0, "format": "r8uint"}]},
            {"version": 1, "hints": [{"hash": HASH_A, "group": 0, "binding": 0, "format": "depth32float"}]},
            {"version": 1, "hints": [{"hash": HASH_A, "group": 0, "binding": 0, "format": "r32uint", "stage": "cs"}]},
            {
                "version": 1,
                "hints": [
                    {"hash": HASH_A, "group": 0, "binding": 3, "format": "r32uint"},
                    {"hash": HASH_A, "group": 0, "binding": 3, "format": "r32uint"},
                ],
            },
            {
                "version": 1,
                "hints": [
                    {"hash": HASH_C, "group": 0, "binding": 0, "format": "r32uint"},
                    {"hash": HASH_A, "group": 0, "binding": 0, "format": "r32uint"},
                ],
            },
        ]
        for idx, doc in enumerate(invalid_docs):
            with self.assertRaises(ext.StorageFormatHintsError, msg=f"invalid doc #{idx}"):
                ext.validate_storage_format_hints_doc(doc)


class RustSchemaParityAndRoundTripTests(unittest.TestCase):
    def test_format_names_stay_in_sync_with_rust_storage_format_hints_rs(self) -> None:
        rust_path = REPO_ROOT / "shaders" / "src" / "rdna2_pack" / "storage_format_hints.rs"
        text = rust_path.read_text(encoding="utf-8")
        m = re.search(
            r"pub fn parse_storage_format_name\(name: &str\) -> Option<StorageFormat>\s*\{(?P<body>.*?)\n\}",
            text,
            re.DOTALL,
        )
        self.assertIsNotNone(m, "could not locate parse_storage_format_name in storage_format_hints.rs")
        body = m.group("body")
        rust_accepted = set(re.findall(r'"([a-z0-9_-]+)"', body))
        self.assertGreaterEqual(len(rust_accepted), 17)

        # Every format accepted by Rust must be accepted by Python.
        for fmt in sorted(rust_accepted):
            canon = ext.canonicalize_storage_format(fmt)
            self.assertIsNotNone(canon, f"Rust format {fmt!r} missing from Python extractor")
            self.assertIn(canon, rust_accepted, f"Canonical {canon!r} must be accepted by Rust")

        # Every canonical format emitted by Python must be accepted by Rust.
        self.assertTrue(
            ext.CANONICAL_STORAGE_FORMATS.issubset(rust_accepted),
            f"Python emits formats unknown to Rust: {ext.CANONICAL_STORAGE_FORMATS - rust_accepted}",
        )

    def test_round_trip_atomic_write_and_cli_summary(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pg6_storage_hints_cli_") as tmp_str:
            tmp = Path(tmp_str)
            report_path = tmp / "boot-report.json"
            report_path.write_text(
                json.dumps(
                    {
                        "runtime_diagnostics": {
                            "storage_format_hints": {
                                "entries": [
                                    _census_entry(
                                        HASH_A,
                                        group=0,
                                        binding=3,
                                        recommended_storage_format="rgba8unorm",
                                        hits=50,
                                    ),
                                    _census_entry(
                                        HASH_A,
                                        group=0,
                                        binding=3,
                                        recommended_storage_format="rgba16float",
                                        hits=25149,
                                    ),
                                    _census_entry(
                                        HASH_B,
                                        group=0,
                                        binding=1,
                                        recommended_storage_format="r32uint",
                                        hits=12,
                                    ),
                                ]
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            out_path = tmp / "nested" / "storage_format_hints.json"

            # 1. Human-readable CLI run with atomic write.
            proc = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "extract_storage_format_hints.py"),
                    str(report_path),
                    "--out",
                    str(out_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out_path.is_file())
            self.assertEqual(list(out_path.parent.glob("*.tmp")), [])
            self.assertIn("2 hint(s) across 2 unique shader(s)", proc.stdout)
            self.assertIn("conflicts=1", proc.stdout)
            self.assertIn("rgba16float=1", proc.stdout)
            self.assertIn("r32uint=1", proc.stdout)
            self.assertIn("warning: conflict", proc.stderr)
            self.assertNotIn(str(tmp).replace("\\", "/"), proc.stdout.replace("\\", "/"))

            # 2. Byte-identical round-trip when feeding the generated file back in.
            first_bytes = out_path.read_text(encoding="utf-8")
            out_rt = tmp / "nested" / "roundtrip.json"
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                rc = ext.main([str(out_path), "--out", str(out_rt), "--json"])
            self.assertEqual(rc, 0, err_buf.getvalue())
            self.assertEqual(out_rt.read_text(encoding="utf-8"), first_bytes)

            summary = json.loads(out_buf.getvalue())
            self.assertEqual(summary["schema"], ext.SUMMARY_SCHEMA)
            self.assertEqual(summary["total_hints"], 2)
            self.assertEqual(summary["unique_shaders"], 2)
            self.assertEqual(summary["conflicts_count"], 0)
            self.assertEqual(summary["format_histogram"], {"r32uint": 1, "rgba16float": 1})
            self.assertEqual(summary["out"], "roundtrip.json")
            self.assertNotIn(str(tmp).replace("\\", "/"), out_buf.getvalue().replace("\\", "/"))

            # 3. `--on-conflict=error` exits 2 and does not create output file.
            err_out = tmp / "should_not_exist.json"
            out_err = io.StringIO()
            err_err = io.StringIO()
            with contextlib.redirect_stdout(out_err), contextlib.redirect_stderr(err_err):
                rc_err = ext.main(
                    [str(report_path), "--on-conflict=error", "--out", str(err_out)]
                )
            self.assertEqual(rc_err, 2)
            self.assertFalse(err_out.exists())
            self.assertIn("format conflict", err_err.getvalue())

            # 4. Dry-run (no --out) succeeds and prints sanitized summary.
            dry_out = io.StringIO()
            dry_err = io.StringIO()
            with contextlib.redirect_stdout(dry_out), contextlib.redirect_stderr(dry_err):
                rc_dry = ext.main([str(out_path)])
            self.assertEqual(rc_dry, 0, dry_err.getvalue())
            self.assertIn("(dry-run)", dry_out.getvalue())


if __name__ == "__main__":
    unittest.main()
