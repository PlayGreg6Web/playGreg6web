#!/usr/bin/env python3
"""Unit tests for tools/wasm_symbol_resolver.py, digest integration, and --emit-symbol-map."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import browser_boot_diagnostics as bbd
from tools import build_guest_wasm as bgw
from tools import wasm_symbol_resolver as wsr


class TestWasmSymbolResolver(unittest.TestCase):
    def test_parse_symbol_map_text_handles_cpp_escapes_and_malformed_lines(self) -> None:
        raw = "\n".join(
            [
                "# Emscripten symbol map",
                "",
                "840:playgta6::gpu::StateBridge::create_texture",
                "9344:std::__2::vector<unsigned\\ char>::reserve(unsigned\\ long)",
                "not_a_num:ignored",
                "-5:negative_ignored",
                "42:",
                "missing_colon",
                "12:" + ("x" * 120),
            ]
        )
        parsed = wsr.parse_symbol_map_text(raw, max_name_len=40)
        self.assertEqual(parsed[840], "playgta6::gpu::StateBridge::create_texture"[:37] + "...")
        self.assertNotIn(42, parsed)
        self.assertNotIn(-5, parsed)
        self.assertEqual(len(parsed[12]), 40)
        self.assertTrue(parsed[12].endswith("..."))
        parsed_full = wsr.parse_symbol_map_text(raw, max_name_len=96)
        self.assertEqual(parsed_full[840], "playgta6::gpu::StateBridge::create_texture")
        self.assertEqual(
            parsed_full[9344],
            "std::__2::vector<unsigned char>::reserve(unsigned long)",
        )

    def test_resolve_wasm_frames_preserves_index_and_is_idempotent(self) -> None:
        symbols = {
            9344: "playgta6::gpu::parse_stage_reflection",
            840: "playgta6::wasm_boot::run_wasm_boot",
        }
        raw = "wasm-function[9344] < wasm-function[840] < wasm-function[77777]"
        once = wsr.resolve_wasm_frames(raw, symbols)
        self.assertEqual(
            once,
            "wasm-function[9344:playgta6::gpu::parse_stage_reflection] < "
            "wasm-function[840:playgta6::wasm_boot::run_wasm_boot] < wasm-function[77777]",
        )
        # Calling a second time must not re-annotate already-resolved frames.
        self.assertEqual(wsr.resolve_wasm_frames(once, symbols), once)
        # Empty / missing map returns the original string unchanged.
        self.assertEqual(wsr.resolve_wasm_frames(raw, None), raw)
        self.assertEqual(wsr.resolve_wasm_frames(raw, {}), raw)

    def test_load_symbol_map_discovery_cache_and_missing_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dist = Path(tmp)
            self.assertIsNone(wsr.find_default_symbol_map((dist,)))
            self.assertEqual(wsr.load_symbol_map(dist / "missing.symbols"), {})
            self.assertEqual(wsr.load_symbol_map(dist), {})

            wasm_sym = dist / "runtime.wasm.symbols"
            wasm_sym.write_text("10:fallback_fn\n", encoding="utf-8")
            self.assertEqual(wsr.find_default_symbol_map((dist,)), wasm_sym)
            self.assertEqual(wsr.load_symbol_map(dist), {10: "fallback_fn"})

            # runtime.js.symbols takes precedence over runtime.wasm.symbols.
            js_sym = dist / "runtime.js.symbols"
            js_sym.write_text("10:primary_fn\n9344:alloc_chunk\n", encoding="utf-8")
            self.assertEqual(wsr.find_default_symbol_map((dist,)), js_sym)
            self.assertEqual(wsr.load_symbol_map(dist), {10: "primary_fn", 9344: "alloc_chunk"})

            # Updating file contents invalidates the stat-keyed cache cleanly.
            js_sym.write_text("10:updated_primary_fn_v2\n", encoding="utf-8")
            self.assertEqual(wsr.load_symbol_map(js_sym), {10: "updated_primary_fn_v2"})

    def test_browser_boot_diagnostics_resolves_heap_growth_and_formats_host_owners(self) -> None:
        mib = 1024 * 1024
        diag = {
            "linear_memory": {
                "heap_size": 2048 * mib,
                "runtime": {"region": 1024 * mib, "break": 900 * mib, "malloc_used": 800 * mib},
                "pool": {"span": 1024 * mib, "committed": 512 * mib, "touched": 512 * mib},
                "owners": {"guest_heap": {"committed": 256 * mib, "live": 128 * mib}},
                "host_owners": {
                    "cmd_encoders": 88 * mib,
                    "stage_reflection": 160 * mib,
                    "httpfs_block_cache": 32 * mib,
                },
                "heap_growth": [
                    {
                        "bytes": 100 * mib,
                        "calls": 4,
                        "frames": "wasm-function[9344] < wasm-function[840] < wasm-function[99999]",
                    }
                ],
            }
        }
        summary = bbd.summarize_runtime_diagnostics({"runtimeDiagnostics": diag})
        self.assertIsNotNone(summary)
        assert summary is not None

        with tempfile.TemporaryDirectory() as tmp:
            sym_path = Path(tmp) / "runtime.js.symbols"
            sym_path.write_text(
                "9344:playgta6::os::vmem_commit_slab\n840:playgta6::boot::load_pack\n",
                encoding="utf-8",
            )
            digest = "\n".join(bbd.format_runtime_diagnostics_digest(summary, symbol_map=sym_path))
            self.assertIn(
                "linear_memory host_owners: stage_reflection=160.0MB, cmd_encoders=88.0MB, httpfs_block_cache=32.0MB",
                digest,
            )
            self.assertIn(
                "linear_memory heap_growth: 100.0MB in 4 grows: "
                "wasm-function[9344:playgta6::os::vmem_commit_slab] < "
                "wasm-function[840:playgta6::boot::load_pack] < wasm-function[99999]",
                digest,
            )

            # Graceful no-op when symbol file is absent or disabled.
            digest_missing = "\n".join(
                bbd.format_runtime_diagnostics_digest(summary, symbol_map=Path(tmp) / "absent.symbols")
            )
            self.assertIn(
                "linear_memory heap_growth: 100.0MB in 4 grows: "
                "wasm-function[9344] < wasm-function[840] < wasm-function[99999]",
                digest_missing,
            )
            digest_off = "\n".join(bbd.format_runtime_diagnostics_digest(summary, symbol_map=False))
            self.assertIn("wasm-function[9344] < wasm-function[840]", digest_off)


class TestEmitSymbolMapLinkFlag(unittest.TestCase):
    def test_resolve_link_flags_emit_symbol_map_behavior(self) -> None:
        # Default non-strip build stays byte-identical to existing contract.
        default_flags = bgw.resolve_link_flags()
        self.assertNotIn(bgw.EMIT_SYMBOL_MAP_FLAG, default_flags)

        # Stripped release links emit --emit-symbol-map automatically (zero runtime.wasm overhead).
        # emcc reads the name section after wasm-ld and strips it itself; -Wl,--strip-all would
        # drop it first and crash emcc's write_symbol_map (`assert names`).
        stripped = bgw.resolve_link_flags(strip=True)
        self.assertNotIn("-Wl,--strip-all", stripped)
        self.assertIn("-sASSERTIONS=0", stripped)
        self.assertIn("--emit-symbol-map", stripped)
        self.assertEqual(stripped.count("--emit-symbol-map"), 1)

        # No duplication when caller also passes --extra-link-flag=--emit-symbol-map.
        stripped_dup = bgw.resolve_link_flags(strip=True, extra_link_flags=("--emit-symbol-map",))
        self.assertEqual(stripped_dup.count("--emit-symbol-map"), 1)
        self.assertNotIn("-Wl,--strip-all", stripped_dup)
        extra_only = bgw.resolve_link_flags(
            strip=True, emit_symbol_map=False, extra_link_flags=("--emit-symbol-map",)
        )
        self.assertNotIn("-Wl,--strip-all", extra_only)

        # Explicit opt-out and opt-in overrides work cleanly.
        opt_out = bgw.resolve_link_flags(strip=True, emit_symbol_map=False)
        self.assertNotIn("--emit-symbol-map", opt_out)
        self.assertIn("-Wl,--strip-all", opt_out)
        opt_in = bgw.resolve_link_flags(strip=False, emit_symbol_map=True)
        self.assertIn("--emit-symbol-map", opt_in)

    def test_cli_dry_run_strip_and_no_emit_symbol_map(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            (src / "shard_000.ll").write_text("; empty ir\n", encoding="utf-8")
            repo = root / "repo"
            (repo / "runtime" / "build-wasm64").mkdir(parents=True)
            (repo / "runtime" / "build-wasm64" / "libplaygta6_core.a").write_bytes(b"!<arch>\n")
            emsdk_dir = repo / "work" / "emsdk" / "upstream" / "emscripten"
            emsdk_dir.mkdir(parents=True)
            for tool in ("emcc", "emcc.bat", "em++", "em++.bat"):
                (emsdk_dir / tool).write_text("rem fake\n", encoding="utf-8")

            from io import StringIO
            from contextlib import redirect_stdout

            def run_cli(extra_args: list[str]) -> dict:
                buf = StringIO()
                with redirect_stdout(buf):
                    code = bgw.main(
                        [
                            str(src),
                            "--dry-run",
                            "--json",
                            "--repo-root",
                            str(repo),
                            "--cache-dir",
                            str(root / "cache"),
                            "--out-dir",
                            str(root / "dist"),
                            *extra_args,
                        ]
                    )
                self.assertEqual(code, 0)
                return json.loads(buf.getvalue())

            payload_strip = run_cli(["--strip"])
            self.assertIn("--emit-symbol-map", payload_strip["link_flags"])
            self.assertIn("--emit-symbol-map", payload_strip["link_argv"])

            payload_no_sym = run_cli(["--strip", "--no-emit-symbol-map"])
            self.assertNotIn("--emit-symbol-map", payload_no_sym["link_flags"])
            self.assertNotIn("--emit-symbol-map", payload_no_sym["link_argv"])


if __name__ == "__main__":
    unittest.main()
