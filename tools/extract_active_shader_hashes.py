#!/usr/bin/env python3
"""Extract deterministic active shader hashes from browser/native boot reports and logs.

Reads one or more browser Chrome diagnostic reports (`playgta6-diagnostic-report*.json`,
`telemetry.json`, `playgta6-missing-shaders-v1.json`), native `boot-report.json` files,
plain-text `boot.log` / hash-list files, or run directories containing them, and writes a
deterministic ascending-sorted list of `0x<16-hex>` shader hashes (all drawn, dispatched,
pending, rejected, skipped, fallback, or missing VS/PS/CS/MS hashes) for use with:

    playgta6-shaders pack-rdna2 ... --only-hashes-file <hashes.txt>
    .\\tools\\build_shader_pack.ps1 -Dump <dir> -MergeWith <prev> -FromReport <report>

Pure Python 3 stdlib only (zero external dependencies). Strictly sanitized: never emits
host paths, drive letters, usernames, raw shader dumps, or guest CPU virtual addresses.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPORT_SCHEMA = "playgta6-active-shader-hashes"
REPORT_VERSION = 1

_U64_MAX = 0xFFFFFFFFFFFFFFFF
_EXACT_HEX16_RE = re.compile(r"^(?:0[xX])?([0-9a-fA-F]{16})$")
_PREFIXED_HEX_RE = re.compile(r"^0[xX]([0-9a-fA-F]{1,16})$")
_STAGE_BOUND_0X_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:vertex|fragment|pixel|compute|mesh|vs|ps|fs|cs|ms)"
    r"(?:\s+shader)?(?:\s*[:=_-]\s*|\s+)0[xX]([0-9a-fA-F]{16})(?![0-9a-fA-F])",
    re.IGNORECASE,
)
_STAGE_BOUND_BARE_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:vertex|fragment|pixel|compute|mesh|vs|ps|fs|cs|ms)"
    r"(?:\s+shader)?(?:\s*[:=_-]\s*|\s+)([0-9a-fA-F]{16})(?![0-9a-fA-F])",
    re.IGNORECASE,
)
_EXPLICIT_0X16_RE = re.compile(r"(?<![0-9a-fA-F])0[xX]([0-9a-fA-F]{16})(?![0-9a-fA-F])")
_KEYED_BARE_HEX16_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:miss|hit|hash|identity|code_identity|shader|program)"
    r"(?:\s*[:=_-]\s*|\s+)([0-9a-fA-F]{16})(?![0-9a-fA-F])",
    re.IGNORECASE,
)
_SHADER_LOG_CONTEXT_RE = re.compile(
    r"\b(?:shader|shaders|wgsl|wgpk|pack|pipeline|pso|miss|misses|missing|pending|"
    r"reject|rejected|skip|skipped|drop|dropped|fallback|draw|draws|dispatch|dispatches|"
    r"compile|compiled|prewarm|vertex|fragment|pixel|compute|mesh|vs|ps|fs|cs|ms|"
    r"dxil|dxil_identity|native_identity|native_code_identity|embedded_code_identity|"
    r"code_identity|stage|wgpu|frame_graph_trace|firstzerooutputpasses|"
    r"vshash|fshash|pshash|cshash|mshash)\b",
    re.IGNORECASE,
)
_NON_SHADER_LOG_PREFIX_RE = re.compile(
    r"\b(?:rip|rsp|rbp|rax|rbx|rcx|rdx|va|addr|address|image_base|fault|trap)\s*[:=]\s*0[xX][0-9a-fA-F]+\b",
    re.IGNORECASE,
)

# JSON keys whose values (string/int/list of hashes) are explicitly shader hashes anywhere in a report.
_EXPLICIT_SHADER_HASH_KEYS: frozenset[str] = frozenset(
    {
        "vshash",
        "pshash",
        "fshash",
        "cshash",
        "mshash",
        "meshhash",
        "shaderhash",
        "programhash",
        "stagehash",
        "packhash",
        "code_identity",
        "dxil_identity",
        "native_identity",
        "native_code_identity",
        "embedded_code_identity",
        "vs_hash",
        "ps_hash",
        "fs_hash",
        "cs_hash",
        "ms_hash",
        "mesh_hash",
        "shader_hash",
        "program_hash",
        "stage_hash",
        "pack_hash",
        "vs_code_identity",
        "ps_code_identity",
        "cs_code_identity",
        "ms_code_identity",
        "activehashes",
        "active_hashes",
        "drawnhashes",
        "drawn_hashes",
        "dispatchedhashes",
        "dispatched_hashes",
        "pendinghashes",
        "pending_hashes",
        "rejectedhashes",
        "rejected_hashes",
        "skippedhashes",
        "skipped_hashes",
        "missinghashes",
        "missing_hashes",
        "failedhashes",
        "failed_hashes",
        "compiledhashes",
        "compiled_hashes",
        "loadedhashes",
        "loaded_hashes",
        "shaderhashes",
        "shader_hashes",
        "no_key_identities",
    }
)

# JSON container keys whose nested `"hash"`, `"hashHex"`, or hex-keyed dicts represent shader hashes.
_SHADER_TABLE_CONTAINER_KEYS: frozenset[str] = frozenset(
    {
        "gpu_drop_table",
        "gpudroptable",
        "frame_graph_trace",
        "framegraphtrace",
        "firstzerooutputpasses",
        "first_zero_output_passes",
        "nonzeroproducers",
        "swapchainchain",
        "binding_fallbacks",
        "pipeline_draws",
        "pipeline_pending",
        "pipeline_prewarm",
        "gpu_time",
        "drops_by_program",
        "missingshaders",
        "topmissingshaders",
        "missingshadersummary",
        "missing_shaders",
        "pipelinediagnostics",
        "toprenderpipelines",
        "topissuepipelines",
        "topcomputepipelines",
        "pendingpipelines",
        "rejectedpipelines",
        "skippedpipelines",
        "failedpipelines",
        "activeshaders",
        "active_shaders",
        "drawnshaders",
        "drawn_shaders",
        "dispatchedshaders",
        "dispatched_shaders",
        "pendingshaders",
        "pending_shaders",
        "rejectedshaders",
        "rejected_shaders",
        "skippedshaders",
        "skipped_shaders",
        "compiledshaders",
        "compiled_shaders",
        "failedshaders",
        "failed_shaders",
        "native_stages",
    }
)

# Keys whose `"hash"` / `"hashHex"` values are extracted ONLY when inside a shader-table container.
_CONTEXTUAL_HASH_KEYS: frozenset[str] = frozenset({"hash", "hashhex", "hash_hex", "hash_fnv1a64"})

# Warning/log arrays inside GPU/render sections that may embed stage-bound shader hashes in text.
_SHADER_TEXT_ARRAY_KEYS: frozenset[str] = frozenset(
    {"warnings", "gpuwarnings", "shaderwarnings", "errors"}
)

# Subtrees known to hold CPU virtual addresses, git commits, memory stats, or non-shader telemetry.
_IGNORED_SUBTREE_KEYS: frozenset[str] = frozenset(
    {
        "fault_record",
        "fault",
        "registers",
        "stack",
        "memory",
        "vmem",
        "modules",
        "build",
        "environment",
        "browser_parity",
        "audio",
        "audio_out",
        "dstorage",
        "input",
        "frame_times",
        "present_pacing",
        "gpumemory",
        "gpu_memory",
        "dxil_ids",
        "dxil",
    }
)

_RUN_DIR_CANDIDATE_FILES: tuple[str, ...] = (
    "boot-report.json",
    "telemetry.json",
    "boot.log",
)


def sanitize_label(path: str | Path) -> str:
    """Return a strictly sanitized basename label (no host paths, drive letters, or usernames)."""
    raw = str(path).strip().rstrip("/\\")
    if not raw:
        return "<unknown>"
    base = re.split(r"[/\\]+", raw)[-1]
    if not base or (len(base) == 2 and base[1] == ":"):
        return "<unknown>"
    return base


def parse_shader_hash(value: Any, *, allow_short_prefixed: bool = True) -> int | None:
    """Parse a non-zero unsigned 64-bit shader hash from a hex string or positive integer."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        if 0 < value <= _U64_MAX:
            return value
        return None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        m = _EXACT_HEX16_RE.fullmatch(s)
        if m is not None:
            parsed = int(m.group(1), 16)
            return parsed if parsed != 0 else None
        if allow_short_prefixed:
            m2 = _PREFIXED_HEX_RE.fullmatch(s)
            if m2 is not None:
                parsed = int(m2.group(1), 16)
                return parsed if parsed != 0 else None
    return None


def format_shader_hash(value: int) -> str:
    """Format a 64-bit hash as canonical lowercase `0x<16-hex>`."""
    return f"0x{value:016x}"


def extract_hashes_from_text_line(line: str) -> set[int]:
    """Extract shader hashes from a single log line or hash-list line."""
    found: set[int] = set()
    if len(line) < 16:
        return found

    # 1. Standalone priority/only-hashes file line (`[0x]<16-hex>` with optional `#` comment).
    code_part = line.split("#", 1)[0].strip()
    if code_part:
        standalone = _EXACT_HEX16_RE.fullmatch(code_part)
        if standalone is not None:
            val = int(standalone.group(1), 16)
            if val != 0:
                found.add(val)
            return found

    # 1b. Embedded `[frame_graph_trace] {...}` JSON line in boot.log / console logs.
    fgt_marker = line.find("[frame_graph_trace]")
    if fgt_marker >= 0:
        json_start = line.find("{", fgt_marker)
        if json_start >= 0:
            try:
                parsed_fgt = json.loads(line[json_start:])
            except ValueError:
                parsed_fgt = None
            if isinstance(parsed_fgt, (Mapping, Sequence)) and not isinstance(
                parsed_fgt, (str, bytes, bytearray)
            ):
                found.update(extract_hashes_from_json_doc(parsed_fgt))
                return found

    # Scrub known CPU register / fault VA tokens before scanning generic `0x<16-hex>` tokens.
    scrubbed = _NON_SHADER_LOG_PREFIX_RE.sub(" ", line)

    # 2. Explicitly stage-bound `0x<16-hex>` tokens (e.g. `VS 0x...`, `ps: 0x...`, `ms=0x...`).
    for m in _STAGE_BOUND_0X_RE.finditer(scrubbed):
        val = int(m.group(1), 16)
        if val != 0:
            found.add(val)

    # 3. Stage-bound bare 16-hex tokens (require a-f or leading 0000 to avoid decimal timestamps).
    for m in _STAGE_BOUND_BARE_RE.finditer(scrubbed):
        tok = m.group(1)
        if any(ch in "abcdefABCDEF" for ch in tok) or tok.startswith("0000"):
            val = int(tok, 16)
            if val != 0:
                found.add(val)

    # 4. General `0x<16-hex>` or keyed bare 16-hex tokens on lines with shader/pipeline context.
    if _SHADER_LOG_CONTEXT_RE.search(scrubbed):
        for m in _EXPLICIT_0X16_RE.finditer(scrubbed):
            val = int(m.group(1), 16)
            if val != 0:
                found.add(val)
        for m in _KEYED_BARE_HEX16_RE.finditer(scrubbed):
            tok = m.group(1)
            if any(ch in "abcdefABCDEF" for ch in tok) or tok.startswith("0000"):
                val = int(tok, 16)
                if val != 0:
                    found.add(val)

    return found


def extract_hashes_from_log_text(text: str) -> set[int]:
    """Extract all active/demanded shader hashes from plain-text log or hash-list content."""
    hashes: set[int] = set()
    for line in text.lstrip("\ufeff").splitlines():
        hashes.update(extract_hashes_from_text_line(line))
    return hashes


def _collect_hash_value(val: Any, out: set[int], *, allow_short_prefixed: bool = True) -> None:
    if isinstance(val, (str, int)) and not isinstance(val, bool):
        parsed = parse_shader_hash(val, allow_short_prefixed=allow_short_prefixed)
        if parsed is not None:
            out.add(parsed)
    elif isinstance(val, Sequence) and not isinstance(val, (bytes, bytearray)):
        for item in val:
            if isinstance(item, Mapping):
                _walk_json(item, out, in_shader_context=True, in_gpu_context=True)
            else:
                parsed = parse_shader_hash(item, allow_short_prefixed=allow_short_prefixed)
                if parsed is not None:
                    out.add(parsed)
    elif isinstance(val, Mapping):
        _walk_json(val, out, in_shader_context=True, in_gpu_context=True)


def _walk_json(
    node: Any,
    out: set[int],
    *,
    in_shader_context: bool = False,
    in_gpu_context: bool = False,
    depth: int = 0,
) -> None:
    if depth > 64:
        return
    if isinstance(node, Mapping):
        # Detect top-level `playgta6-missing-shaders-v1` or `playgta6-stage-reflection` documents.
        schema_tag = str(node.get("schema") or node.get("format") or "").strip().lower()
        node_shader_ctx = in_shader_context or schema_tag in (
            "playgta6-missing-shaders-v1",
            "playgta6-stage-reflection",
            "playgta6-pipeline-dump",
        )
        for raw_key, val in node.items():
            if not isinstance(raw_key, str):
                continue
            key_lower = raw_key.strip().lower()
            if key_lower in _IGNORED_SUBTREE_KEYS:
                continue

            # Dict keyed directly by 16-hex shader hashes (e.g. `drops_by_program`, `stages`).
            if node_shader_ctx:
                key_hash = parse_shader_hash(raw_key, allow_short_prefixed=False)
                if key_hash is not None:
                    out.add(key_hash)

            if key_lower in _EXPLICIT_SHADER_HASH_KEYS:
                _collect_hash_value(val, out)
                continue

            if key_lower in _CONTEXTUAL_HASH_KEYS and node_shader_ctx:
                _collect_hash_value(val, out)
                continue

            if key_lower == "stages" and isinstance(val, Mapping):
                # `stages` keyed by `0x<16hex>` in reflection sidecars or shader snapshots.
                _walk_json(val, out, in_shader_context=True, in_gpu_context=True, depth=depth + 1)
                continue

            if key_lower in _SHADER_TEXT_ARRAY_KEYS and (node_shader_ctx or in_gpu_context):
                if isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray)):
                    for item in val:
                        if isinstance(item, str):
                            out.update(extract_hashes_from_text_line(item))
                elif isinstance(val, str):
                    out.update(extract_hashes_from_text_line(val))
                continue

            child_shader_ctx = node_shader_ctx or (key_lower in _SHADER_TABLE_CONTAINER_KEYS)
            child_gpu_ctx = (
                in_gpu_context
                or child_shader_ctx
                or any(tok in key_lower for tok in ("gpu", "render", "shader", "pipeline", "wgpu"))
            )
            _walk_json(
                val,
                out,
                in_shader_context=child_shader_ctx,
                in_gpu_context=child_gpu_ctx,
                depth=depth + 1,
            )
    elif isinstance(node, Sequence) and not isinstance(node, (str, bytes, bytearray)):
        for item in node:
            if in_shader_context and isinstance(item, str):
                parsed = parse_shader_hash(item, allow_short_prefixed=False)
                if parsed is not None:
                    out.add(parsed)
                    continue
            _walk_json(
                item,
                out,
                in_shader_context=in_shader_context,
                in_gpu_context=in_gpu_context,
                depth=depth + 1,
            )


def extract_hashes_from_json_doc(doc: Any) -> set[int]:
    """Extract all active shader hashes from a parsed JSON report document."""
    out: set[int] = set()
    if isinstance(doc, Sequence) and not isinstance(doc, (str, bytes, bytearray)):
        _walk_json(doc, out, in_shader_context=True, in_gpu_context=True)
    else:
        _walk_json(doc, out, in_shader_context=False, in_gpu_context=False)
    return out


def _expand_input_paths(inputs: Sequence[str | Path]) -> list[Path]:
    resolved: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"report input not found: {sanitize_label(p)}")
        if p.is_dir():
            dir_hits: list[Path] = []
            for name in _RUN_DIR_CANDIDATE_FILES:
                cand = p / name
                if cand.is_file():
                    dir_hits.append(cand)
            for pattern in ("playgta6-diagnostic-report*.json", "*.frame_graph_trace.json"):
                for cand in sorted(p.glob(pattern)):
                    if cand.is_file() and cand not in dir_hits:
                        dir_hits.append(cand)
            if not dir_hits:
                raise ValueError(
                    f"directory '{sanitize_label(p)}' contains no boot-report.json, "
                    "playgta6-diagnostic-report*.json, telemetry.json, or boot.log"
                )
            resolved.extend(dir_hits)
        elif p.is_file():
            resolved.append(p)
        else:
            raise ValueError(f"report input is not a file or directory: {sanitize_label(p)}")
    return resolved


def extract_hashes_from_file(path: str | Path) -> set[int]:
    """Extract active shader hashes from a single JSON report or text log/hash file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8-sig", errors="replace")
    stripped = text.lstrip()
    if stripped.startswith(("{", "[")):
        try:
            doc = json.loads(stripped)
        except json.JSONDecodeError:
            if p.suffix.lower() == ".json":
                raise ValueError(f"invalid JSON in {sanitize_label(p)}") from None
            return extract_hashes_from_log_text(text)
        return extract_hashes_from_json_doc(doc)
    return extract_hashes_from_log_text(text)


def extract_active_shader_hashes(inputs: Sequence[str | Path]) -> tuple[list[int], list[str]]:
    """Extract sorted deduplicated active shader hashes across one or more reports/logs/dirs."""
    files = _expand_input_paths(inputs)
    combined: set[int] = set()
    labels: list[str] = []
    for file_path in files:
        labels.append(sanitize_label(file_path))
        combined.update(extract_hashes_from_file(file_path))
    return sorted(combined), labels


def write_hashes_file(out_path: str | Path, hashes: Sequence[int]) -> None:
    """Atomically write sorted `0x<16-hex>` shader hashes (one per line) to `out_path`."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = [format_shader_hash(h) for h in sorted(set(hashes))]
    payload = ("\n".join(lines) + "\n") if lines else ""
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(payload, encoding="utf-8", newline="\n")
        os.replace(tmp, dest)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Extract a deterministic sorted list of active 0x<16-hex> shader hashes from "
            "browser diagnostic reports, native boot-report.json files, and/or boot.log files."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="One or more boot-report.json, playgta6-diagnostic-report*.json, boot.log, hash list, or run directory paths.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Destination text file for sorted 0x<16-hex> hashes (compatible with pack-rdna2 --only-hashes-file).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print a strictly sanitized JSON summary to stdout.",
    )
    args = parser.parse_args(argv)

    try:
        hashes, input_labels = extract_active_shader_hashes(args.inputs)
        write_hashes_file(args.out, hashes)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        summary = {
            "schema": REPORT_SCHEMA,
            "version": REPORT_VERSION,
            "inputs": input_labels,
            "unique_hashes": len(hashes),
            "out": sanitize_label(args.out),
        }
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"[extract-hashes] extracted {len(hashes)} unique shader hash(es) from "
            f"{len(input_labels)} input(s) -> {sanitize_label(args.out)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
