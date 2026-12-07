"""CLI argument parser, report formatters, and main entrypoint for build_guest_wasm."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .constants import (
    BOOT_LINKED_GUEST_DEFINE,
    BOOT_PROGRAM_DEFINE,
    DEFAULT_CACHE_DIR_REL,
    DEFAULT_CAPPED_SIDE_MODULE_MIB,
    DEFAULT_LINK_JOBS,
    DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS,
    DEFAULT_MAX_SIDE_MODULE_MIB,
    DEFAULT_OUT_DIR_REL,
    DEFAULT_REPO_ROOT,
    DEFAULT_SPLIT_NODE_MAX_OLD_SPACE_MB,
    DEFAULT_SPLIT_STRATEGY,
    MAIN_MODULE_FLAG,
    MAX_SIDE_MODULE_MIB_LIMIT,
    PIC_FLAG,
    PROXY_TO_PTHREAD_FLAG,
    RESPONSE_FILE_NAME,
    RESPONSE_FILE_THRESHOLD,
    SCHEMA_VERSION,
    SIDE_MODULE_FLAG,
    SIDE_MODULE_PRUNED_FLAG,
    SPLIT_DEFAULT_PTHREAD_POOL_SIZE,
)
from .models import (
    BuildGuestWasmError,
    BuildReport,
)
from .toolchain import sanitize_text
from .manifest import format_wasm_metrics_lines
from .orchestrator import run_build


def format_report_text(report: BuildReport, *, sanitize: bool = False) -> str:
    status = "PASS" if report.ok else "FAIL"
    lines = [
        f"Guest Wasm64 build [{status}] mode={report.mode}",
        f"  Toolchain: emcc={'yes' if report.toolchain and report.toolchain.emcc else 'no'} "
        f"em++={'yes' if report.toolchain and report.toolchain.emxx else 'no'} "
        f"origin={report.toolchain.origin if report.toolchain else 'n/a'}",
        f"  Jobs: {report.jobs}  Opt: -{report.opt}",
        f"  Compile flags: {' '.join(report.compile_flags)}",
        f"  Link flags: {' '.join(report.link_flags)}",
        f"  Sources: {len(report.sources)} (cache hits {report.cache_hits}, misses {report.cache_misses})",
    ]
    if report.mode != "check-only":
        lines.append(
            f"  Indirect dispatch: {report.indirect_dispatch} "
            f"(detected from {report.indirect_dispatch_source})"
        )
    if report.guest_dll_modules:
        lines.append("  Guest DLL modules: " + ", ".join(report.guest_dll_modules))
    if report.verify_max_table_imports is not None:
        lines.append(f"  Max table imports limit: {report.verify_max_table_imports}")
    if report.linked_guest_boot:
        lines.append("  Linked guest boot: yes")
    if report.no_link_opt:
        lines.append("  No link opt: yes (skipping link-time -Os/-Oz wasm-opt)")
    if report.opt_modules:
        pairs = ", ".join(f"{mod}=-{lvl}" for mod, lvl in sorted(report.opt_modules.items()))
        lines.append(f"  Module opt overrides: {pairs}")
    if report.shrink_largest_shards:
        lines.append(f"  Shrink largest shards: {report.shrink_largest_shards} (compiled at -Oz)")
    if report.wasm_exceptions:
        lines.append("  Wasm exceptions: yes (-fwasm-exceptions on C++ units and link)")
    if report.initial_memory:
        lines.append(f"  Initial memory: {report.initial_memory}")
    if report.stack_size:
        lines.append(
            f"  Stack size: {report.stack_size} "
            f"(-sSTACK_SIZE={report.stack_size} -sDEFAULT_PTHREAD_STACK_SIZE={report.stack_size})"
        )
    if report.assertions is not None:
        lines.append(f"  Assertions: {report.assertions} (-sASSERTIONS={report.assertions})")
    if report.browser_boot_exports:
        lines.append("  Browser boot exports: yes")
    if report.split_modules > 1:
        side_flag = (
            SIDE_MODULE_PRUNED_FLAG if report.side_module_mode == 2 else SIDE_MODULE_FLAG
        )
        split_extra = (
            f", max_side={report.max_side_module_mib}MiB"
            if report.split_strategy in ("asymmetric", "capped")
            else ""
        )
        lines.append(
            f"  Split modules: {report.split_modules} "
            f"(strategy={report.split_strategy}{split_extra}, {PIC_FLAG}, "
            f"{MAIN_MODULE_FLAG}, {side_flag})"
        )
    if report.reuse_side_modules:
        reuse_status = (
            "yes (reused existing guest_part_*.wasm)"
            if report.side_modules_reused
            else f"fallback ({report.side_modules_reuse_reason or 'not_reused'})"
        )
        lines.append(f"  Reuse side modules: {reuse_status}")
    if report.proxy_to_pthread:
        lines.append(f"  Proxy to pthread: yes ({PROXY_TO_PTHREAD_FLAG})")
    if report.split_runtime_js_patches is not None:
        applied = [
            k for k, v in report.split_runtime_js_patches.items() if v and k != "already_patched"
        ]
        if applied:
            lines.append(f"  Split runtime JS opt: {', '.join(applied)}")
    if report.node_max_old_space_mb is not None:
        lines.append(
            f"  Node max old space: {report.node_max_old_space_mb} MB "
            f"(NODE_OPTIONS=--max-old-space-size={report.node_max_old_space_mb})"
        )
    if report.response_file:
        lines.append(f"  Response file: @{report.response_file}")
    if report.sample:
        lines.append(f"  Sample: {report.sample} shards")
    if report.extrapolated:
        extra = report.extrapolated
        lines.append(
            "  Extrapolated: "
            f"{extra.get('compile_seconds', 0)}s compile, "
            f"{extra.get('object_bytes', 0)} bytes .o "
            f"(from {extra.get('sample_units', 0)} of {extra.get('total_shards', 0)} shards)"
        )
    if report.sources:
        lines.append("  Units:")
        for item in report.sources:
            tag = item.status.upper()
            module = f" [{item.unit.module}]" if item.unit.module else ""
            lines.append(f"    [{tag}] {item.unit.unit_id} ({item.unit.kind}){module}")
    if report.side_modules:
        lines.append("  Side modules:")
        for side in report.side_modules:
            size_part = ""
            if side.wasm_bytes:
                smib = side.wasm_bytes / (1024 * 1024)
                slimit = " [EXCEEDS V8 1 GiB LIMIT]" if side.exceeds_v8_1gib_limit else ""
                size_part = f" — {side.wasm_bytes} bytes ({smib:.2f} MiB){slimit}"
            elif side.estimated_bytes:
                emib = side.estimated_bytes / (1024 * 1024)
                size_part = f" — est. {side.estimated_bytes} bytes ({emib:.2f} MiB)"
            exports_part = (
                f", {side.exported_symbol_count} cross-exports"
                if side.exported_symbol_count is not None
                else ""
            )
            lines.append(
                f"    {side.name} ({len(side.shards)} shards, "
                f"SIDE_MODULE={side.side_module_mode}{exports_part}){size_part}"
            )
            if side.link_argv:
                lines.append("      Link: " + " ".join(side.link_argv))
    if report.link_argv:
        lines.append("  Link: " + " ".join(report.link_argv))
    if report.outputs:
        lines.append("  Outputs: " + ", ".join(report.outputs))
    if report.removed_stale_side_modules:
        stale_label = (
            "Stale side modules (would remove)"
            if report.mode == "dry-run"
            else "Removed stale side modules"
        )
        lines.append(f"  {stale_label}: " + ", ".join(report.removed_stale_side_modules))
    if report.wasm_bytes:
        mib = report.wasm_bytes / (1024 * 1024)
        limit_note = " [EXCEEDS V8 1 GiB LIMIT]" if report.exceeds_v8_1gib_limit else ""
        lines.append(f"  Wasm size: {report.wasm_bytes} bytes ({mib:.2f} MiB){limit_note}")
    if report.wasm_metrics is not None:
        lines.extend(format_wasm_metrics_lines(report.wasm_metrics))
    if report.guest_manifest:
        if report.stage_seconds:
            lines.append(
                "  Stage seconds: "
                + ", ".join(f"{k}={v}" for k, v in report.stage_seconds.items())
            )
        lines.append(f"  Guest manifest: {report.guest_manifest}")
    if report.verify is not None:
        vstat = "PASS" if report.verify.get("ok") else "FAIL"
        lines.append(f"  Verify: {vstat}")
    if report.errors:
        lines.append("  Errors:")
        for err in report.errors:
            lines.append(f"    - {err}")
    if report.warnings:
        lines.append("  Warnings:")
        for warn in report.warnings:
            lines.append(f"    - {warn}")
    text = "\n".join(lines)
    return sanitize_text(text) if sanitize else text

def report_to_json(report: BuildReport) -> str:
    data = report.to_dict()
    encoded = json.dumps(data, indent=2)
    return sanitize_text(encoded)

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compile sharded playgta6-recomp LLVM IR / C++ sources to Wasm64 with "
            "Emscripten and link web/dist/runtime.js + runtime.wasm."
        )
    )
    parser.add_argument(
        "source_dir",
        nargs="?",
        default=None,
        help="R9 recomp build output directory (sharded .ll/.c/.cpp). Optional with --check-only.",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Repository root (default: parent of tools/).",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="Parallel compile workers (default: CPU count).",
    )
    parser.add_argument(
        "--link-jobs",
        type=int,
        default=DEFAULT_LINK_JOBS,
        help=(
            "Side-module parts linked in parallel (default: %(default)s; each link can use "
            "several GiB of node heap, so keep this low on small machines)."
        ),
    )
    parser.add_argument(
        "--no-link-cache",
        action="store_true",
        help="Always relink parts/runtime and re-inspect wasm instead of reusing cached results.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help=f"Object cache directory (default: {DEFAULT_CACHE_DIR_REL.as_posix()}).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help=f"Link output directory for runtime.js/wasm (default: {DEFAULT_OUT_DIR_REL.as_posix()}).",
    )
    parser.add_argument(
        "--opt",
        default="O2",
        help="Optimization level: O0, O1, O2 (default), O3, Os, or Oz.",
    )
    parser.add_argument(
        "--opt-module",
        action="append",
        default=[],
        dest="opt_modules",
        metavar="MODULE=LEVEL",
        help=(
            "Per-module optimization level override (repeatable; e.g. "
            "--opt-module bink2scarlett=O3). Valid levels: O0, O1, O2, O3, Os, Oz."
        ),
    )
    parser.add_argument(
        "--runtime-lib",
        default=None,
        help="Path to libplaygta6_core.a (default: runtime/build-wasm64/libplaygta6_core.a).",
    )
    parser.add_argument(
        "--extra-object",
        action="append",
        default=[],
        dest="extra_objects",
        help="Additional object/archive to pass to the linker (repeatable).",
    )
    parser.add_argument(
        "--strip",
        action="store_true",
        help=(
            "Strip debug/name sections at link time (-Wl,--strip-all -sASSERTIONS=0) "
            "to reduce runtime.wasm size (also emits runtime.js.symbols sidecar unless "
            "--no-emit-symbol-map is passed)."
        ),
    )
    symbol_map_group = parser.add_mutually_exclusive_group()
    symbol_map_group.add_argument(
        "--emit-symbol-map",
        action="store_true",
        default=None,
        dest="emit_symbol_map",
        help=(
            "Pass --emit-symbol-map when linking runtime.js to emit a zero-overhead "
            "runtime.js.symbols sidecar (default: enabled automatically with --strip)."
        ),
    )
    symbol_map_group.add_argument(
        "--no-emit-symbol-map",
        action="store_false",
        dest="emit_symbol_map",
        help="Disable automatic --emit-symbol-map on --strip links.",
    )
    parser.add_argument(
        "--no-link-opt",
        action="store_true",
        help=(
            "Do not pass -Os/-Oz (or any -O* opt level) on the em++ link line, skipping "
            "full-module Binaryen wasm-opt while still compiling shards with --opt."
        ),
    )
    parser.add_argument(
        "--shrink-largest-shards",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Compile the top-N largest .ll shards at -Oz instead of --opt (must be >= 0; "
            "no-op when --opt is already Oz)."
        ),
    )
    parser.add_argument(
        "--wasm-exceptions",
        action="store_true",
        help=(
            "Enable native Wasm C++ exceptions (-fwasm-exceptions) on C++ translation units "
            "and on the em++ link line (never applied to .ll IR shards)."
        ),
    )
    parser.add_argument(
        "--initial-memory",
        default=None,
        metavar="SIZE",
        help="Pass -sINITIAL_MEMORY=SIZE on the link line (e.g. 64MB).",
    )
    parser.add_argument(
        "--stack-size",
        default=None,
        metavar="SIZE",
        help=(
            "Pass both -sSTACK_SIZE=SIZE and -sDEFAULT_PTHREAD_STACK_SIZE=SIZE on the link "
            "line (e.g. 8MB)."
        ),
    )
    parser.add_argument(
        "--assertions",
        type=int,
        default=None,
        metavar="0|1",
        help=(
            "Explicitly set -sASSERTIONS=0 or -sASSERTIONS=1 on the link line "
            "(overrides --strip's -sASSERTIONS=0 when set)."
        ),
    )
    parser.add_argument(
        "--browser-boot-exports",
        action="store_true",
        help=(
            "Export Emscripten 7.0.1 incoming Module JS API and runtime methods required by "
            "web/loader.js for browser boot."
        ),
    )
    parser.add_argument(
        "--split-modules",
        type=int,
        default=1,
        metavar="N",
        help=(
            "Split .ll shards into N Emscripten side modules (plus an extra side module for "
            "functions.ll registration tables) paired with a -sMAIN_MODULE=1 runtime loaded via "
            "Module.dynamicLibraries (must be >= 1; default: 1 = monolithic). Uses "
            f"{SIDE_MODULE_FLAG} unless --split-strategy asymmetric selects {SIDE_MODULE_PRUNED_FLAG}."
        ),
    )
    parser.add_argument(
        "--split-strategy",
        default=DEFAULT_SPLIT_STRATEGY,
        metavar="balanced|contiguous|asymmetric|capped",
        help=(
            "Shard bucketing strategy when --split-modules > 1: 'balanced' (default, greedy LPT "
            "size bin-packing), 'contiguous' (exact minimax contiguous partition in sorted "
            "unit_id / guest VA order), or 'asymmetric' (opt-in browser-proven contiguous pack "
            f"with part_0 capped at --max-side-module-mib / default {DEFAULT_MAX_SIDE_MODULE_MIB} "
            f"MiB and {SIDE_MODULE_PRUNED_FLAG} export pruning), or 'capped' (contiguous, parts "
            f"auto-sized to <= {DEFAULT_CAPPED_SIDE_MODULE_MIB} MiB each and balanced; --split-modules "
            "is only the upper bound; errors instead of emitting an over-cap part)."
        ),
    )
    parser.add_argument(
        "--max-side-module-mib",
        type=int,
        default=DEFAULT_MAX_SIDE_MODULE_MIB,
        metavar="MIB",
        help=(
            "Asymmetric part_0 ceiling in MiB when --split-strategy asymmetric "
            f"(default: {DEFAULT_MAX_SIDE_MODULE_MIB}; must be 1..{MAX_SIDE_MODULE_MIB_LIMIT}). "
            "Uses the same .o/source size estimate as balanced/contiguous partitioning."
        ),
    )
    parser.add_argument(
        "--collapse-single-side-module",
        action="store_true",
        help=(
            "When --split-strategy asymmetric is used and all code shards fit within "
            "--max-side-module-mib, collapse them into a single code side module "
            "(guest_part_0.wasm + registration guest_part_1.wasm) to eliminate cross-part "
            "sub_* JS stub bounces."
        ),
    )
    parser.add_argument(
        "--reuse-side-modules",
        action="store_true",
        help=(
            "Fast runtime-only relink when --split-modules > 1: reuse existing "
            "guest_part_*.wasm in --out-dir when guest_manifest.json and all side-module "
            "inputs (shards, program-manifest.json, split flags, toolchain version) match, "
            "skipping .ll shard compilation, cross_exports_nm, and side-module linking to "
            "relink only runtime.js + runtime.wasm. Automatically falls back to the full "
            "shard compile + split-module link on any mismatch or missing file."
        ),
    )
    parser.add_argument(
        "--proxy-to-pthread",
        action="store_true",
        help=(
            f"Pass {PROXY_TO_PTHREAD_FLAG} on the link line so main() runs on a dedicated "
            "pthread instead of blocking the coordinator worker JS event loop."
        ),
    )
    parser.add_argument(
        "--max-concurrent-pthread-loads",
        type=int,
        default=DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS,
        metavar="N",
        help=(
            "Max concurrent pthread CMD_LOAD instantiations in split-module runtime.js "
            f"post-link optimization (default: {DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS}; "
            "0 disables CMD_LOAD throttling)."
        ),
    )
    parser.add_argument(
        "--node-max-old-space-mb",
        type=int,
        default=None,
        metavar="MB",
        help=(
            f"Set NODE_OPTIONS=--max-old-space-size=MB for the main em++ link "
            f"(defaults to {DEFAULT_SPLIT_NODE_MAX_OLD_SPACE_MB} automatically when "
            f"--split-modules > 1 and NODE_OPTIONS does not already set "
            f"--max-old-space-size; untouched for --split-modules 1 unless set)."
        ),
    )
    parser.add_argument(
        "--extra-link-flag",
        action="append",
        default=[],
        dest="extra_link_flags",
        metavar="FLAG",
        help=(
            "Additional linker flag passed to em++ (repeatable; e.g. "
            "--extra-link-flag=-sINITIAL_MEMORY=2GB)."
        ),
    )
    parser.add_argument(
        "--pthread-pool-size",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Override -sPTHREAD_POOL_SIZE=N on the link line (must be >= 1; "
            f"default: 4 monolithic, {SPLIT_DEFAULT_PTHREAD_POOL_SIZE} when --split-modules > 1)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Discover sources and print compile/link commands without invoking emcc.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify emcc/em++ discovery (PATH, EMSDK, work/emsdk/upstream/emscripten) and exit.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="After linking, run tools/check_wasm_exports.py with Wasm64/shared/host-import checks.",
    )
    parser.add_argument(
        "--verify-max-table-imports",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Fail the build if total GOT.func imports or wasmTable footprint exceeds N "
            "(useful for enforcing shard-dispatch bounds in CI/local builds)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit a sanitized machine-readable JSON report.",
    )
    parser.add_argument(
        "--sanitize",
        action="store_true",
        help="Sanitize host paths and usernames in text output (JSON is always sanitized).",
    )
    parser.add_argument(
        "--response-file",
        action="store_true",
        help=(
            f"Pass objects to the linker via @{RESPONSE_FILE_NAME} "
            f"(auto-enabled when linking more than {RESPONSE_FILE_THRESHOLD} objects)."
        ),
    )
    parser.add_argument(
        "--no-response-file",
        action="store_true",
        help="Put every object path on the em++ command line even for large links.",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        metavar="N",
        help="Compile N evenly spaced shard-*.ll units, skip linking, and extrapolate time/size.",
    )
    parser.add_argument(
        "--link-guest-boot",
        action="store_true",
        help=(
            f"Compile runtime/main.cpp and runtime/wasm_boot.cpp with {BOOT_LINKED_GUEST_DEFINE} "
            f"(plus {BOOT_PROGRAM_DEFINE} for multi-module program builds) and include them in the wasm64 link."
        ),
    )
    parser.add_argument(
        "--guest-boot-entry",
        default=None,
        help="Entrypoint source for --link-guest-boot (default: runtime/main.cpp).",
    )
    return parser

def _normalize_cli_argv(
    argv: Sequence[str],
    parser: argparse.ArgumentParser,
) -> list[str]:
    """Allow `--extra-link-flag -Wl,...` in addition to `--extra-link-flag=-Wl,...`."""
    known_options: set[str] = set()
    for action in parser._actions:
        known_options.update(action.option_strings)

    out: list[str] = []
    idx = 0
    items = list(argv)
    while idx < len(items):
        token = items[idx]
        if token == "--":
            out.extend(items[idx:])
            break
        if (
            token == "--extra-link-flag"
            and idx + 1 < len(items)
            and items[idx + 1] not in known_options
            and items[idx + 1] != "--"
        ):
            out.append(f"--extra-link-flag={items[idx + 1]}")
            idx += 2
            continue
        out.append(token)
        idx += 1
    return out

def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(_normalize_cli_argv(raw_argv, parser))
    repo_root = Path(args.repo_root).resolve() if args.repo_root else DEFAULT_REPO_ROOT

    source = Path(args.source_dir) if args.source_dir else None
    cache_dir = Path(args.cache_dir) if args.cache_dir else repo_root / DEFAULT_CACHE_DIR_REL
    out_dir = Path(args.out_dir) if args.out_dir else repo_root / DEFAULT_OUT_DIR_REL
    runtime_lib = Path(args.runtime_lib) if args.runtime_lib else None
    extra_objects = [Path(p) for p in args.extra_objects]
    if args.response_file and args.no_response_file:
        parser.error("use either --response-file or --no-response-file, not both")
    response_file: bool | None
    if args.response_file:
        response_file = True
    elif args.no_response_file:
        response_file = False
    else:
        response_file = None
    guest_boot_entry = Path(args.guest_boot_entry) if args.guest_boot_entry else None

    try:
        report = run_build(
            source_dir=source,
            repo_root=repo_root,
            cache_dir=cache_dir,
            out_dir=out_dir,
            jobs=args.jobs,
            opt=args.opt,
            opt_modules=args.opt_modules,
            runtime_lib=runtime_lib,
            extra_objects=extra_objects,
            extra_link_flags=args.extra_link_flags,
            strip=args.strip,
            pthread_pool_size=args.pthread_pool_size,
            dry_run=args.dry_run,
            check_only=args.check_only,
            verify=args.verify,
            sample=args.sample,
            response_file=response_file,
            link_guest_boot=args.link_guest_boot,
            guest_boot_entry=guest_boot_entry,
            no_link_opt=args.no_link_opt,
            shrink_largest_shards=args.shrink_largest_shards,
            wasm_exceptions=args.wasm_exceptions,
            initial_memory=args.initial_memory,
            stack_size=args.stack_size,
            assertions=args.assertions,
            browser_boot_exports=args.browser_boot_exports,
            split_modules=args.split_modules,
            split_strategy=args.split_strategy,
            max_side_module_mib=args.max_side_module_mib,
            collapse_single_side_module=args.collapse_single_side_module,
            node_max_old_space_mb=args.node_max_old_space_mb,
            proxy_to_pthread=args.proxy_to_pthread,
            max_concurrent_pthread_loads=args.max_concurrent_pthread_loads,
            verify_max_table_imports=args.verify_max_table_imports,
            link_jobs=max(1, args.link_jobs),
            link_cache=not args.no_link_cache,
            reuse_side_modules=args.reuse_side_modules,
            emit_symbol_map=args.emit_symbol_map,
        )
    except BuildGuestWasmError as exc:
        err = sanitize_text(str(exc)) if (args.as_json or args.sanitize) else str(exc)
        if args.as_json:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "schema_version": SCHEMA_VERSION,
                        "errors": [err],
                    },
                    indent=2,
                )
            )
        else:
            print(f"Error: {err}", file=sys.stderr)
        return 2

    if args.as_json:
        print(report_to_json(report))
    else:
        print(format_report_text(report, sanitize=args.sanitize))
    return 0 if report.ok else 1
