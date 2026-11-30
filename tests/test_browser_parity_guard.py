#!/usr/bin/env python3
"""Unit and integration tests for tools/browser_parity_guard.py, boot_summary.py, and run_native_boot.py."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import textwrap
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import boot_summary as bs  # noqa: E402
import browser_parity_guard as bpg  # noqa: E402
import run_native_boot as rnb  # noqa: E402

MIB = 1024**2
GIB = 1024**3


def _clean_native_report() -> dict[str, Any]:
    return {
        "schema": "playgta6-boot-report",
        "schema_version": 2,
        "status": "limit_reached",
        "phase": "entry",
        "elapsed_ms": 45_000,
        "message": "run bound reached",
        "counters": {"dispatches": 500_000},
        "threads": [{"thread_id": i + 1, "rip": "0x140001000"} for i in range(24)],
        "native_executor": {
            "device_errors": 0,
            "layout_over_limit_pipelines": 0,
            "shader_pack_hits": 120,
            "shader_pack_misses": 0,
            "frames_submitted": 300,
        },
        "memory_budget": {
            "host_private_bytes": 512 * MIB,
            "gpu_visible_bytes": 900 * MIB,
            "guest_arena": {"arena_peak_committed": 6 * GIB},  # CPU arena must not trigger VRAM limit
        },
        "dstorage": {
            "requests_completed": 200,
            "worker_busy_ms": 1200,
            "debug_state": "'main' pending 0 submitted 0 in flight 0 worker busy 1200 ms",
        },
        "blocked_waits": [
            {
                "thread_id": 12,
                "blocked_ms": 8_000.0,
                "wait_all": False,
                "objects": [{"handle": "0x10", "type": "event", "signaled_for_waiter": False}],
            }
        ],
    }


def _report_24_browser_diagnostic(*, read_amp: float = 1.31) -> dict[str, Any]:
    """Browser playgta6-diagnostic-report.json modeled after Report #24."""
    transferred = 512 * MIB
    fetched = int(round(transferred * read_amp))
    return {
        "schemaVersion": 3,
        "generatedAt": "2026-11-30T20:00:00Z",
        "errors": [
            {
                "kind": "WASM_TRAP",
                "va": "0x142215c40",
                "message": "hang watchdog trap at 0x142215c40 (sub_142215A60)",
            }
        ],
        "bootDiagnostics": {
            "bootPhase": "LOADING",
            "bootSnapshot": {
                "pthread": {
                    "pthreadActiveCount": 61,
                    "pthreadPeakCount": 67,
                    "pthreadSpawnedCount": 67,
                },
                "fault": {
                    "kind": "WASM_TRAP",
                    "va": "0x142215c40",
                    "function": {"entry": "0x142215a60", "offset": "0x1e0"},
                },
            },
            "ioWorkerStats": {
                "bytesFetched": fetched,
                "bytesTransferred": transferred,
            },
            "runtimeDiagnostics": {
                "dstorage": {
                    "requests_completed": 84,
                    "debug_state": "'streaming' pending 12 submitted 4 in flight 2 worker busy 204234 ms",
                },
                "blocked_waits": [
                    {
                        "thread_id": 41,
                        "blocked_ms": 34_500.0,
                        "objects": [{"handle": "0x501", "type": "event", "signaled_for_waiter": False}],
                    }
                ],
            },
            "gpuTelemetry": {
                "validationErrorCount": 0,
                "renderStateStats": {"autoLayoutFallbacks": 0},
            },
        },
        "extra": {
            "memory_stats": {
                "peakTextureBytes": int(2.79 * GIB),
                "liveTextureBytes": int(1.20 * GIB),
                "totalLiveGpuBytes": int(1.50 * GIB),
            },
            "gpuValidationErrors": {"totalCount": 0, "uniqueCount": 0, "deduplicated": []},
        },
    }


def _codes(findings: list[bpg.BrowserParityFinding]) -> dict[str, bpg.BrowserParityFinding]:
    return {f.code: f for f in findings}


class CleanAndMalformedReportTests(unittest.TestCase):
    def test_clean_native_report_has_zero_findings_and_zero_output(self) -> None:
        rep = _clean_native_report()
        findings = bpg.evaluate_browser_parity(rep)
        self.assertEqual(findings, [])
        self.assertEqual(bpg.format_browser_parity_lines(findings), [])
        enf = bpg.enforce_browser_parity(rep)
        self.assertEqual(enf.exit_code, 0)
        self.assertFalse(enf.failed)
        self.assertEqual(enf.banner, "")
        self.assertEqual(enf.breached, [])

    def test_missing_none_malformed_inputs_never_crash(self) -> None:
        for payload in (
            None,
            {},
            "not-a-dict",
            123,
            [],
            {
                "threads": "corrupt",
                "gpu_memory": None,
                "memory_stats": {
                    "peakTextureBytes": float("nan"),
                    "liveTextureBytes": float("inf"),
                    "vramBytes": True,
                },
                "dstorage": {"worker_busy_ms": -50, "debug_state": 999},
                "ioWorkerStats": {"bytesFetched": "bad", "bytesTransferred": 0},
                "native_executor": {"device_errors": False, "layout_over_limit_pipelines": "nope"},
                "blocked_waits": ["garbage", None, {"blocked_ms": float("nan"), "objects": "bad"}],
                "fault_record": {"kind": "stop_requested", "rip": "0x142215c40"},
            },
        ):
            with self.subTest(payload=payload):
                findings = bpg.evaluate_browser_parity(payload)  # type: ignore[arg-type]
                self.assertEqual(findings, [])


class GuardrailThresholdTests(unittest.TestCase):
    def test_thread_budget_warn_and_critical(self) -> None:
        r_ok = {"threads": {"peak": 48}}
        self.assertEqual(bpg.evaluate_browser_parity(r_ok), [])

        r_warn = {"threads": {"peak": 49}}
        by_code = _codes(bpg.evaluate_browser_parity(r_warn))
        self.assertEqual(by_code["thread_budget"].severity, "warn")
        self.assertEqual(by_code["thread_budget"].value, 49)

        r_crit_list = {"threads": [{"thread_id": i} for i in range(65)]}
        by_code = _codes(bpg.evaluate_browser_parity(r_crit_list))
        self.assertEqual(by_code["thread_budget"].severity, "critical")
        self.assertEqual(by_code["thread_budget"].value, 65)

        # Fallback from blocked_waits + active threads when explicit thread counts are absent
        r_fallback = {
            "runtime_diagnostics": {
                "blocked_waits": {"total": 50, "longest": []},
                "live_threads": {"not_in_blocked_waits_count": 2},
            }
        }
        by_code = _codes(bpg.evaluate_browser_parity(r_fallback))
        self.assertEqual(by_code["thread_budget"].severity, "warn")
        self.assertEqual(by_code["thread_budget"].value, 52)

    def test_peak_vram_and_texture_churn(self) -> None:
        # 2.0 GiB exact passes
        self.assertEqual(bpg.evaluate_browser_parity({"gpu_memory": {"vramBytes": 2 * GIB}}), [])

        # 2.5 GiB warns; churn 2.5x with >= 256 MiB live warns
        r_warn = {
            "gpu_memory": {
                "peakTextureBytes": int(2.5 * GIB),
                "liveTextureBytes": int(1.0 * GIB),
            }
        }
        by_code = _codes(bpg.evaluate_browser_parity(r_warn))
        self.assertEqual(by_code["peak_vram"].severity, "warn")
        self.assertEqual(by_code["texture_churn"].severity, "warn")
        self.assertAlmostEqual(by_code["texture_churn"].value, 2.5, places=2)

        # > 3.0 GiB is critical
        r_crit = {"memory_budget": {"gpu_visible_bytes": int(3.2 * GIB)}}
        by_code = _codes(bpg.evaluate_browser_parity(r_crit))
        self.assertEqual(by_code["peak_vram"].severity, "critical")

        # High ratio below 256 MiB live texture floor does not warn
        r_small = {
            "gpu_memory": {
                "peakTextureBytes": 400 * MIB,
                "liveTextureBytes": 100 * MIB,
            }
        }
        self.assertNotIn("texture_churn", _codes(bpg.evaluate_browser_parity(r_small)))

    def test_dstorage_stall_structured_and_debug_state(self) -> None:
        self.assertEqual(bpg.evaluate_browser_parity({"dstorage": {"worker_busy_ms": 30_000}}), [])

        by_code = _codes(bpg.evaluate_browser_parity({"dstorage": {"worker_busy_ms": 31_500}}))
        self.assertEqual(by_code["dstorage_stall"].severity, "critical")
        self.assertEqual(by_code["dstorage_stall"].value, 31_500.0)

        by_code = _codes(
            bpg.evaluate_browser_parity(
                {"runtime_diagnostics": {"dstorage": {"debug_state": "queue0 worker busy 45123 ms"}}}
            )
        )
        self.assertEqual(by_code["dstorage_stall"].severity, "critical")
        self.assertEqual(by_code["dstorage_stall"].value, 45_123.0)

    def test_binding_limits_validation_errors_and_auto_layout_fallbacks(self) -> None:
        rep = {
            "native_executor": {
                "layout_over_limit_pipelines": 3,
                "device_errors": 4,
            },
            "render_state": {"autoLayoutFallbacks": 2},
        }
        by_code = _codes(bpg.evaluate_browser_parity(rep))
        self.assertEqual(by_code["binding_limit_overflow"].severity, "critical")
        self.assertEqual(by_code["binding_limit_overflow"].value, 3)
        self.assertEqual(by_code["gpu_validation_errors"].severity, "critical")
        self.assertEqual(by_code["gpu_validation_errors"].value, 4)
        self.assertEqual(by_code["auto_layout_fallback"].severity, "warn")
        self.assertEqual(by_code["auto_layout_fallback"].value, 2)

        # Alternative field names (pipelines_over_binding_limit, gpuValidationErrors.totalCount)
        alt = {
            "pipelines_over_binding_limit": 1,
            "gpuValidationErrors": {"totalCount": 5},
        }
        by_code = _codes(bpg.evaluate_browser_parity(alt))
        self.assertEqual(by_code["binding_limit_overflow"].severity, "critical")
        self.assertEqual(by_code["gpu_validation_errors"].severity, "critical")
        self.assertEqual(by_code["gpu_validation_errors"].value, 5)

    def test_blocked_waits_lost_wakeup_and_wait_all_semantics(self) -> None:
        # Single signaled object in wait_all=False -> lost wakeup (critical)
        rep = {
            "blocked_waits": [
                {
                    "thread_id": 77,
                    "blocked_ms": 12_000.0,
                    "wait_all": False,
                    "objects": [
                        {"handle": "0x1", "type": "event", "signaled_for_waiter": False},
                        {"handle": "0x2", "type": "event", "signaled_for_waiter": True},
                    ],
                }
            ]
        }
        by_code = _codes(bpg.evaluate_browser_parity(rep))
        self.assertEqual(by_code["blocked_wait_lost_wakeup"].severity, "critical")
        self.assertIn("tid=77", by_code["blocked_wait_lost_wakeup"].summary)
        self.assertNotIn("blocked_wait_long", by_code)

        # Partial signal in wait_all=True is NOT a lost wakeup
        rep_wait_all = {
            "blocked_waits": [
                {
                    "thread_id": 78,
                    "blocked_ms": 12_000.0,
                    "wait_all": True,
                    "objects": [
                        {"handle": "0x1", "type": "event", "signaled_for_waiter": False},
                        {"handle": "0x2", "type": "event", "signaled_for_waiter": True},
                    ],
                }
            ]
        }
        self.assertEqual(bpg.evaluate_browser_parity(rep_wait_all), [])

        # All objects signaled in wait_all=True IS a lost wakeup
        rep_wait_all["blocked_waits"][0]["objects"][0]["signaled_for_waiter"] = True
        by_code = _codes(bpg.evaluate_browser_parity(rep_wait_all))
        self.assertEqual(by_code["blocked_wait_lost_wakeup"].severity, "critical")

    def test_report_24_browser_diagnostic_shape_and_read_amp(self) -> None:
        # 1.31x read-amp passes; 67 pthreads, 204234 ms dstorage stall, 0x142215c40 watchdog are critical;
        # 2.79 GiB peak vs 1.20 GiB live texture churn (2.33x) and 34.5 s blocked wait warn.
        rep_ok_amp = _report_24_browser_diagnostic(read_amp=1.31)
        findings = bpg.evaluate_browser_parity(rep_ok_amp)
        by_code = _codes(findings)

        self.assertEqual(by_code["thread_budget"].severity, "critical")
        self.assertEqual(by_code["thread_budget"].value, 67)
        self.assertEqual(by_code["dstorage_stall"].severity, "critical")
        self.assertEqual(by_code["dstorage_stall"].value, 204_234.0)
        self.assertEqual(by_code["watchdog_hang"].severity, "critical")
        self.assertIn("blocked_waits", by_code["watchdog_hang"].hint)
        self.assertIn("dstorage", by_code["watchdog_hang"].hint)
        self.assertIn("pthread", by_code["watchdog_hang"].hint)
        self.assertEqual(by_code["peak_vram"].severity, "warn")
        self.assertEqual(by_code["texture_churn"].severity, "warn")
        self.assertAlmostEqual(by_code["texture_churn"].value, 2.33, places=2)
        self.assertEqual(by_code["blocked_wait_long"].severity, "warn")
        self.assertNotIn("httpfs_read_amp", by_code)

        # Criticals are ordered before warnings
        severities = [f.severity for f in findings]
        self.assertEqual(severities, sorted(severities, key=lambda s: 0 if s == "critical" else 1))

        # 3.46x read-amp warns
        rep_bad_amp = _report_24_browser_diagnostic(read_amp=3.46)
        by_code_bad = _codes(bpg.evaluate_browser_parity(rep_bad_amp))
        self.assertEqual(by_code_bad["httpfs_read_amp"].severity, "warn")
        self.assertAlmostEqual(by_code_bad["httpfs_read_amp"].value, 3.46, places=2)

        # Enforce produces exit code 2 and loud failure banner
        enf = bpg.enforce_browser_parity(rep_ok_amp)
        self.assertEqual(enf.exit_code, 2)
        self.assertTrue(enf.failed)
        self.assertIn("BROWSER PARITY LIMIT EXCEEDED", enf.banner)
        self.assertIn("thread_budget", enf.banner)
        self.assertIn("dstorage_stall", enf.banner)
        self.assertIn("watchdog_hang", enf.banner)

    def test_enforce_warnings_only_passes_by_default_and_fails_with_include_warnings(self) -> None:
        rep = {"threads": {"peak": 52}}
        enf = bpg.enforce_browser_parity(rep)
        self.assertEqual(enf.exit_code, 0)
        self.assertFalse(enf.failed)
        self.assertEqual(enf.banner, "")
        self.assertEqual(len(enf.findings), 1)

        enf_strict = bpg.enforce_browser_parity(rep, strict=True)
        self.assertEqual(enf_strict.exit_code, 2)
        self.assertIn("BROWSER PARITY LIMIT EXCEEDED", enf_strict.banner)
        self.assertIn("thread_budget", enf_strict.banner)

        enf_inc = bpg.enforce_browser_parity(rep, include_warnings=True)
        self.assertEqual(enf_inc.exit_code, 2)


class BootSummaryIntegrationTests(unittest.TestCase):
    def test_clean_report_has_zero_browser_parity_lines_and_exit_0(self) -> None:
        rep = _clean_native_report()
        summary = bs.summarize(rep)
        self.assertNotIn("browser-parity:", summary)
        self.assertNotIn("BROWSER PARITY LIMIT EXCEEDED", summary)

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "boot-report.json"
            p.write_text(json.dumps(rep), encoding="utf-8")
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = bs.main([str(p)])
            self.assertEqual(code, 0)
            self.assertNotIn("browser-parity:", out.getvalue())

    def test_warn_only_report_prints_warning_and_exits_0(self) -> None:
        rep = _clean_native_report()
        rep["threads"] = [{"thread_id": i} for i in range(52)]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "boot-report.json"
            p.write_text(json.dumps(rep), encoding="utf-8")
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = bs.main([str(p)])
            self.assertEqual(code, 0)
            self.assertIn("browser-parity: 1 warn", out.getvalue())
            self.assertIn("[WARN] thread_budget:", out.getvalue())
            self.assertNotIn("BROWSER PARITY LIMIT EXCEEDED", out.getvalue())

    def test_critical_report_always_fails_with_banner_and_json_mode(self) -> None:
        rep = _report_24_browser_diagnostic(read_amp=3.46)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "playgta6-diagnostic-report.json"
            p.write_text(json.dumps(rep), encoding="utf-8")

            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = bs.main([str(p)])
            self.assertEqual(code, 2)
            self.assertIn("browser-parity:", out.getvalue())
            self.assertIn("BROWSER PARITY LIMIT EXCEEDED", out.getvalue())

            # --json mode still returns 2, emits valid JSON on stdout, and banner on stderr
            out_j, err_j = io.StringIO(), io.StringIO()
            with redirect_stdout(out_j), redirect_stderr(err_j):
                code_j = bs.main([str(p), "--json"])
            self.assertEqual(code_j, 2)
            parsed = json.loads(out_j.getvalue())
            self.assertTrue(parsed["browser_parity_failed"])
            self.assertGreaterEqual(len(parsed["browser_parity_findings"]), 5)
            self.assertIn("BROWSER PARITY LIMIT EXCEEDED", err_j.getvalue())

    def test_compare_surfaces_new_browser_parity_regressions_and_fails_on_critical(self) -> None:
        rep_a = _clean_native_report()
        rep_b = _clean_native_report()
        rep_b["threads"] = [{"thread_id": i} for i in range(68)]
        rep_b["native_executor"]["layout_over_limit_pipelines"] = 2

        diff = bs.compare(rep_a, rep_b)
        self.assertIn("browser-parity diff:", diff)
        self.assertIn("thread_budget", diff)
        self.assertIn("binding_limit_overflow", diff)
        self.assertIn("[REGRESSION]", diff)

        # Identical clean runs emit zero browser-parity diff lines
        self.assertNotIn("browser-parity diff:", bs.compare(rep_a, rep_a))

        with tempfile.TemporaryDirectory() as d:
            pa = Path(d) / "a.json"
            pb = Path(d) / "b.json"
            pa.write_text(json.dumps(rep_a), encoding="utf-8")
            pb.write_text(json.dumps(rep_b), encoding="utf-8")
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = bs.main(["--compare", str(pa), str(pb)])
            self.assertEqual(code, 2)
            self.assertIn("browser-parity diff:", out.getvalue())
            self.assertIn("BROWSER PARITY LIMIT EXCEEDED", err.getvalue())


def _touch(path: Path, when: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("x", encoding="utf-8")
    import os

    os.utime(path, (when, when))


class RunNativeBootParityIntegrationTests(unittest.TestCase):
    def _run_with_report(self, report_payload: dict[str, Any]) -> tuple[int, str, str, Path]:
        harness_src = textwrap.dedent(
            f"""
            import json, sys
            a = sys.argv[1:]
            opt = lambda n: a[a.index(n) + 1] if n in a else None
            payload = json.loads({json.dumps(json.dumps(report_payload))})
            json.dump(payload, open(opt("--report"), "w", encoding="utf-8"))
            open(opt("--summary"), "w", encoding="utf-8").write("stub summary\\n")
            sys.exit(0)
            """
        )
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        repo = root / "repo"
        build = root / "build"
        exe = root / "game.exe"
        pkg = root / "pkg"
        pkg.mkdir()
        harness = root / "stub_harness.py"
        harness.write_text(harness_src, encoding="utf-8")
        recomp = repo / "target" / "release" / ("playgta6-recomp" + rnb.EXE_SUFFIX)
        manifest = build / "program" / "program-manifest.json"
        base_t = 1_000_000.0
        _touch(repo / "Cargo.toml", base_t)
        (repo / "Cargo.toml").write_text('[workspace]\nmembers = ["recomp"]\n', encoding="utf-8")
        _touch(repo / "recomp" / "src" / "main.rs", base_t)
        _touch(repo / "runtime" / "a.cpp", base_t)
        _touch(repo / "tools" / "build_native_boot.py", base_t)
        _touch(exe, base_t)
        _touch(recomp, base_t + 10)
        _touch(manifest, base_t + 20)

        def runner(cmd: list[str], cwd: Path, log: Path | None, timeout: float | None) -> int:
            if log is None:
                return 0
            return rnb.run_command(cmd, cwd, log, timeout)

        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = rnb.main(
                [
                    "--exe",
                    str(exe),
                    "--game-dir",
                    str(pkg),
                    "--build-dir",
                    str(build),
                    "--harness",
                    str(harness),
                    "--name",
                    "parity-run",
                ],
                runner=runner,
                env={
                    rnb.TARGETS_ENV: str(root / "targets.txt"),
                    rnb.LIFT_CACHE_ENV: str(root / "liftcache"),
                    "PLAYGTA6_RECOMP_CACHE": "off",
                },
                repo_root=repo,
            )
        return code, out.getvalue(), err.getvalue(), build / "runs" / "parity-run"

    def test_native_boot_clean_run_passes_and_records_empty_findings(self) -> None:
        code, out, err, run_dir = self._run_with_report(_clean_native_report())
        self.assertEqual(code, 0, err)
        self.assertNotIn("browser-parity:", out)
        self.assertNotIn("BROWSER PARITY LIMIT EXCEEDED", err)
        saved = json.loads((run_dir / "boot-report.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["browser_parity_findings"], [])
        self.assertFalse(saved["browser_parity_failed"])

    def test_native_boot_warn_only_prints_warning_and_exits_0(self) -> None:
        rep = _clean_native_report()
        rep["threads"] = [{"thread_id": i + 1} for i in range(54)]
        code, out, err, run_dir = self._run_with_report(rep)
        self.assertEqual(code, 0, err)
        self.assertIn("browser-parity: 1 warn", out)
        self.assertIn("[WARN] thread_budget:", out)
        self.assertNotIn("BROWSER PARITY LIMIT EXCEEDED", err)
        saved = json.loads((run_dir / "boot-report.json").read_text(encoding="utf-8"))
        self.assertFalse(saved["browser_parity_failed"])
        self.assertEqual(len(saved["browser_parity_findings"]), 1)
        self.assertEqual(saved["browser_parity_findings"][0]["code"], "thread_budget")

    def test_native_boot_critical_violation_always_fails_with_exit_2_and_banner(self) -> None:
        rep = _clean_native_report()
        rep["threads"] = [{"thread_id": i + 1} for i in range(70)]
        rep["native_executor"]["layout_over_limit_pipelines"] = 2
        rep["blocked_waits"] = [
            {
                "thread_id": 9,
                "blocked_ms": 15_000.0,
                "objects": [{"handle": "0x99", "type": "event", "signaled_for_waiter": True}],
            }
        ]
        code, out, err, run_dir = self._run_with_report(rep)
        self.assertEqual(code, 2)
        self.assertIn("BROWSER PARITY LIMIT EXCEEDED", err)
        self.assertIn("thread_budget", err)
        self.assertIn("binding_limit_overflow", err)
        self.assertIn("blocked_wait_lost_wakeup", err)
        self.assertIn("BROWSER PARITY LIMIT EXCEEDED", (run_dir / "digest.txt").read_text(encoding="utf-8"))

        saved = json.loads((run_dir / "boot-report.json").read_text(encoding="utf-8"))
        self.assertTrue(saved["browser_parity_failed"])
        codes = {f["code"] for f in saved["browser_parity_findings"]}
        self.assertEqual(codes, {"thread_budget", "binding_limit_overflow", "blocked_wait_lost_wakeup"})

    def test_no_bypass_flag_exists_on_native_boot_parser(self) -> None:
        parser = rnb.build_arg_parser()
        option_strings = set(parser._option_string_actions.keys())
        for forbidden in ("--browser-limits", "--no-browser-limits", "--no-browser-parity", "--skip-browser-parity"):
            self.assertNotIn(forbidden, option_strings)


if __name__ == "__main__":
    unittest.main()
