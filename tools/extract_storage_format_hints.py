#!/usr/bin/env python3
"""Extract and merge WebGPU storage texture format hints for `pack-rdna2 --storage-format-hints` (#2419).

Reads one or more browser/native `boot-report.json` files (containing
`runtime_diagnostics.storage_format_hints` or `storage_texture_census.storage_format_hints`),
standalone `storage_format_hints.json` files (`{"version": 1, "hints": [...]}`),
raw diagnostics JSON payloads, or run directories (auto-resolving
`<dir>/boot-report.json` or `<dir>/storage_format_hints.json`).

Deduplicates hints by `(hash, group, binding)` with deterministic ascending sort,
sums observed hit counts when present, resolves format conflicts via
`--on-conflict` (default `prefer-highest-precision` for 100% lossless quality),
strictly validates output against the exact schema accepted by
`shaders/src/rdna2_pack/storage_format_hints.rs`, and atomically writes `--out`.

    python tools/extract_storage_format_hints.py <boot-report.json | hints.json | run_dir> ... --out work/storage_format_hints.json

Pure Python 3 stdlib only (zero external dependencies). Strictly sanitized: never emits
host paths, drive letters, usernames, or game data in summaries.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
SUMMARY_SCHEMA = "playgta6-storage-format-hints-summary"
HINTS_FILENAME = "storage_format_hints.json"
BOOT_REPORT_FILENAME = "boot-report.json"

CONFLICT_POLICIES: tuple[str, ...] = (
    "prefer-highest-precision",
    "keep-first",
    "keep-last",
    "error",
)
DEFAULT_CONFLICT_POLICY = "prefer-highest-precision"

_U32_MAX = (1 << 32) - 1
_U64_MAX = (1 << 64) - 1
_HEX_1_TO_16_RE = re.compile(r"^(?:0[xX])?([0-9a-fA-F]{1,16})$")
_CANONICAL_HASH_RE = re.compile(r"^0x[0-9a-f]{16}$")

# Exact 17 canonical WebGPU storage formats accepted by
# `shaders/src/rdna2_pack/storage_format_hints.rs::parse_storage_format_name`.
CANONICAL_STORAGE_FORMATS: frozenset[str] = frozenset(
    {
        "r32uint",
        "r32sint",
        "r32float",
        "rg32uint",
        "rg32sint",
        "rg32float",
        "rgba8unorm",
        "rgba8snorm",
        "rgba8uint",
        "rgba8sint",
        "rgba16uint",
        "rgba16sint",
        "rgba16float",
        "rgba32uint",
        "rgba32sint",
        "rgba32float",
        "bgra8unorm",
    }
)

# Lossless aliases redirected to canonical core WebGPU storage formats, matching
# `parse_storage_format_name` (sub-32-bit 1ch/2ch int widening) and
# `runtime/gpu/depth_twin_helpers.h::recommended_storage_hint_format` (sRGB views).
STORAGE_FORMAT_ALIASES: dict[str, str] = {
    "r8uint": "r32uint",
    "r16uint": "r32uint",
    "r8sint": "r32sint",
    "r16sint": "r32sint",
    "rg8uint": "rg32uint",
    "rg16uint": "rg32uint",
    "rg8sint": "rg32sint",
    "rg16sint": "rg32sint",
    "rgb10a2uint": "rgba32uint",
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
    "r8snorm": "rgba8snorm",
    "rg8snorm": "rgba8snorm",
    "r8unorm": "rgba8unorm",
    "rg8unorm": "rgba8unorm",
    "rgba8unorm-srgb": "rgba8unorm",
    "bgra8unorm-srgb": "bgra8unorm",
}

ALL_ACCEPTED_INPUT_FORMATS: frozenset[str] = CANONICAL_STORAGE_FORMATS | frozenset(
    STORAGE_FORMAT_ALIASES
)

# Strict total precision ordering across all 17 canonical WebGPU storage formats:
#   (total_bits, numeric_kind_tier, bits_per_channel, channels, channel_order_tie)
# where numeric_kind_tier ranks float (5) > sint (4) > uint (3) > snorm (2) > unorm (1).
# Ensures e.g. rgba32float > rgba16float > rgba8unorm and r32float/r32uint > rgba8unorm.
FORMAT_PRECISION_RANK: dict[str, tuple[int, int, int, int, int]] = {
    "rgba32float": (128, 5, 32, 4, 2),
    "rgba32sint": (128, 4, 32, 4, 2),
    "rgba32uint": (128, 3, 32, 4, 2),
    "rg32float": (64, 5, 32, 2, 2),
    "rgba16float": (64, 5, 16, 4, 2),
    "rg32sint": (64, 4, 32, 2, 2),
    "rgba16sint": (64, 4, 16, 4, 2),
    "rg32uint": (64, 3, 32, 2, 2),
    "rgba16uint": (64, 3, 16, 4, 2),
    "r32float": (32, 5, 32, 1, 2),
    "r32sint": (32, 4, 32, 1, 2),
    "rgba8sint": (32, 4, 8, 4, 2),
    "r32uint": (32, 3, 32, 1, 2),
    "rgba8uint": (32, 3, 8, 4, 2),
    "rgba8snorm": (32, 2, 8, 4, 2),
    "rgba8unorm": (32, 1, 8, 4, 2),
    "bgra8unorm": (32, 1, 8, 4, 1),
}

_VALID_STAGES: frozenset[str] = frozenset({"vertex", "fragment", "compute"})

_REPORT_WRAPPER_KEYS: tuple[str, ...] = (
    "runtime_diagnostics",
    "runtimeDiagnostics",
    "storage_texture_census",
    "storageTextureCensus",
    "boot_state",
    "bootState",
    "diagnostics",
    "bootDiagnostics",
    "gpu",
    "gpuTelemetry",
    "cold",
    "warm",
)

_HINT_BLOCK_KEYS: tuple[str, ...] = (
    "storage_format_hints",
    "storageFormatHints",
)


class StorageFormatHintsError(Exception):
    """Raised on malformed input documents, invalid schema, or `--on-conflict=error`."""


@dataclass(frozen=True)
class RawHintEntry:
    shader_hash: str
    group: int
    binding: int
    fmt: str
    stage: str
    hits: int | None
    source: str


@dataclass(frozen=True)
class ConflictRecord:
    shader_hash: str
    group: int
    binding: int
    observed_formats: tuple[str, ...]
    chosen_format: str
    policy: str
    sources: tuple[str, ...]


@dataclass
class MergeStats:
    entries_read: int = 0
    skipped_unsupported: int = 0
    skipped_zero_hash: int = 0
    total_hits: int = 0
    unique_shaders: int = 0
    conflicts: list[ConflictRecord] | None = None
    format_histogram: dict[str, int] | None = None

    def __post_init__(self) -> None:
        if self.conflicts is None:
            self.conflicts = []
        if self.format_histogram is None:
            self.format_histogram = {}


def sanitize_label(path: str | Path) -> str:
    """Return a strictly sanitized basename label (no host paths, drive letters, or usernames)."""
    raw = str(path).strip().rstrip("/\\")
    if not raw:
        return "<unknown>"
    base = re.split(r"[/\\]+", raw)[-1]
    if not base or (len(base) == 2 and base[1] == ":"):
        return "<unknown>"
    return base


def _is_uint32(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= _U32_MAX


def _is_non_neg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def parse_shader_hash_u64(raw: Any) -> int | None:
    """Parse an unsigned 64-bit shader hash (including 0) from hex string or integer, else None."""
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return raw if 0 <= raw <= _U64_MAX else None
    if isinstance(raw, str):
        m = _HEX_1_TO_16_RE.fullmatch(raw.strip())
        if m is not None:
            return int(m.group(1), 16)
    return None


def format_shader_hash(value: int) -> str:
    """Format a 64-bit hash as canonical lowercase `0x<16-hex>` (required by `storage_format_hints.rs`)."""
    return f"0x{value:016x}"


def normalize_stage(raw: Any) -> str:
    """Normalize runtime/standalone stage labels (`cs`/`ps`/`vs`/`compute`/...) to canonical names."""
    if raw is None or isinstance(raw, bool):
        return ""
    if isinstance(raw, int):
        return {1: "vertex", 2: "fragment", 4: "compute"}.get(raw, "")
    if not isinstance(raw, str):
        return ""
    s = raw.strip().lower()
    if s in ("vs", "vertex"):
        return "vertex"
    if s in ("ps", "fs", "pixel", "fragment"):
        return "fragment"
    if s in ("cs", "compute"):
        return "compute"
    return ""


def canonicalize_storage_format(raw: Any) -> str | None:
    """Map a format name to its canonical core WebGPU storage format, or None if unsupported."""
    if not isinstance(raw, str):
        return None
    norm = raw.strip().lower()
    if not norm or norm == "undefined":
        return None
    if norm in CANONICAL_STORAGE_FORMATS:
        return norm
    return STORAGE_FORMAT_ALIASES.get(norm)


def storage_format_precision_rank(fmt: str) -> tuple[int, int, int, int, int]:
    """Return the precision comparison key for a canonical WebGPU storage format."""
    if fmt not in FORMAT_PRECISION_RANK:
        raise StorageFormatHintsError(f"unknown canonical storage format: {fmt!r}")
    return FORMAT_PRECISION_RANK[fmt]


def _pick_entry_format(entry: Mapping[str, Any]) -> str | None:
    """Resolve the best canonical storage format from a runtime or standalone hint entry.

    Prefers `recommended_storage_format` (which already resolves depth twins and sRGB views),
    falling back to `format` and `wgpu_format`.
    """
    for key in (
        "recommended_storage_format",
        "recommendedStorageFormat",
        "format",
        "wgpu_format",
        "wgpuFormat",
    ):
        if key in entry:
            canonical = canonicalize_storage_format(entry.get(key))
            if canonical is not None:
                return canonical
    return None


def _parse_hits(entry: Mapping[str, Any], where: str) -> int | None:
    for key in ("hits", "count"):
        if key not in entry or entry[key] is None:
            continue
        val = entry[key]
        if not _is_non_neg_int(val):
            raise StorageFormatHintsError(f"{where}.{key} must be a non-negative integer")
        return int(val)
    return None


def _parse_single_entry(
    entry: Any,
    *,
    where: str,
    source_label: str,
    allow_zero_hash: bool,
) -> tuple[RawHintEntry | None, str | None]:
    """Parse one hint entry -> `(RawHintEntry, None)` or `(None, skip_reason)`."""
    if not isinstance(entry, Mapping):
        raise StorageFormatHintsError(f"{where}: expected a JSON object")

    raw_hash = None
    for hk in ("hash", "shader_hash", "shaderHash", "stage_hash", "stageHash"):
        if hk in entry and entry[hk] is not None:
            raw_hash = entry[hk]
            break
    hash_u64 = parse_shader_hash_u64(raw_hash)
    if hash_u64 is None:
        raise StorageFormatHintsError(f"{where}.hash must be a valid 64-bit hex hash")
    if hash_u64 == 0:
        if allow_zero_hash:
            return None, "zero_hash"
        raise StorageFormatHintsError(f"{where}.hash must be non-zero")

    group = entry.get("group")
    binding = entry.get("binding")
    if not _is_uint32(group):
        raise StorageFormatHintsError(f"{where}.group must be a uint32")
    if not _is_uint32(binding):
        raise StorageFormatHintsError(f"{where}.binding must be a uint32")

    fmt = _pick_entry_format(entry)
    if fmt is None:
        return None, "unsupported_format"

    stage = normalize_stage(entry.get("stage"))
    hits = _parse_hits(entry, where)
    return (
        RawHintEntry(
            shader_hash=format_shader_hash(hash_u64),
            group=int(group),
            binding=int(binding),
            fmt=fmt,
            stage=stage,
            hits=hits,
            source=source_label,
        ),
        None,
    )


def _extract_entries_from_hint_block(
    block: Any,
    *,
    where: str,
    source_label: str,
    allow_zero_hash: bool,
) -> tuple[list[RawHintEntry], int, int]:
    """Extract entries from a `storage_format_hints` object or list."""
    if block is None:
        return [], 0, 0

    raw_list: Any
    if isinstance(block, list):
        raw_list = block
    elif isinstance(block, Mapping):
        if "entries" in block and block["entries"] is not None:
            raw_list = block["entries"]
        elif "hints" in block and block["hints"] is not None:
            raw_list = block["hints"]
        else:
            # Empty `{}` or metadata-only block (`{"total": 0, "tracked": 0, "dropped": 0}`).
            return [], 0, 0
    else:
        raise StorageFormatHintsError(f"{where}: expected an object or array")

    if not isinstance(raw_list, list):
        raise StorageFormatHintsError(f"{where}: entries/hints must be an array")

    entries: list[RawHintEntry] = []
    skipped_unsupported = 0
    skipped_zero_hash = 0
    for idx, item in enumerate(raw_list):
        parsed, skip_reason = _parse_single_entry(
            item,
            where=f"{where}[{idx}]",
            source_label=source_label,
            allow_zero_hash=allow_zero_hash,
        )
        if parsed is not None:
            entries.append(parsed)
        elif skip_reason == "unsupported_format":
            skipped_unsupported += 1
        elif skip_reason == "zero_hash":
            skipped_zero_hash += 1
    return entries, skipped_unsupported, skipped_zero_hash


def _looks_like_direct_hints_json(doc: Mapping[str, Any]) -> bool:
    """True when `doc` is a direct `storage_format_hints_json()` payload (`{"total", "tracked", "entries"}`)."""
    raw_entries = doc.get("entries")
    if not isinstance(raw_entries, list):
        return False
    if raw_entries:
        first = raw_entries[0]
        if isinstance(first, Mapping) and any(
            k in first
            for k in (
                "recommended_storage_format",
                "recommendedStorageFormat",
                "declared_storage_format",
                "wgpu_format",
                "wgpuFormat",
            )
        ):
            return True
        return False
    return any(k in doc for k in ("tracked", "dropped", "total")) and not any(
        k in doc for k in ("other", "phases", "max_hashes")
    )


def _collect_hint_blocks(
    node: Mapping[str, Any],
    out: list[tuple[str, Any]],
    *,
    prefix: str,
    seen_ids: set[int],
    depth: int = 0,
) -> None:
    if depth > 4:
        return
    node_id = id(node)
    if node_id in seen_ids:
        return
    seen_ids.add(node_id)

    for hk in _HINT_BLOCK_KEYS:
        if hk in node and node[hk] is not None:
            out.append((f"{prefix}.{hk}" if prefix else hk, node[hk]))

    for ck in _REPORT_WRAPPER_KEYS:
        child = node.get(ck)
        if isinstance(child, Mapping):
            child_prefix = f"{prefix}.{ck}" if prefix else ck
            _collect_hint_blocks(child, out, prefix=child_prefix, seen_ids=seen_ids, depth=depth + 1)


def extract_hints_from_doc(
    doc: Any,
    *,
    source_label: str,
) -> tuple[list[RawHintEntry], int, int]:
    """Extract raw hint entries from a standalone hints file, `boot-report.json`, or raw diagnostics doc."""
    if not isinstance(doc, Mapping):
        raise StorageFormatHintsError(f"{source_label}: expected a JSON object at document root")

    # 1. Standalone `storage_format_hints.json`: `{"version": 1, "hints": [...]}`.
    if "hints" in doc and not any(k in doc for k in _HINT_BLOCK_KEYS) and not any(
        k in doc for k in ("runtime_diagnostics", "runtimeDiagnostics", "storage_texture_census")
    ):
        if "version" in doc:
            ver = doc["version"]
            if isinstance(ver, bool) or ver != SCHEMA_VERSION:
                raise StorageFormatHintsError(
                    f'{source_label}: expected "version": {SCHEMA_VERSION}'
                )
        raw_hints = doc["hints"]
        if not isinstance(raw_hints, list):
            raise StorageFormatHintsError(f'{source_label}: expected a "hints" array')
        return _extract_entries_from_hint_block(
            raw_hints,
            where=f"{source_label}: hints",
            source_label=source_label,
            allow_zero_hash=False,
        )

    # 2. Direct `storage_format_hints_json()` object: `{"total": ..., "tracked": ..., "entries": [...]}`.
    if _looks_like_direct_hints_json(doc) and not any(
        k in doc for k in (*_HINT_BLOCK_KEYS, *_REPORT_WRAPPER_KEYS)
    ):
        return _extract_entries_from_hint_block(
            doc,
            where=f"{source_label}: entries",
            source_label=source_label,
            allow_zero_hash=True,
        )

    # 3. `boot-report.json` / browser telemetry / native census / raw GPU diagnostics snapshot.
    blocks: list[tuple[str, Any]] = []
    _collect_hint_blocks(doc, blocks, prefix="", seen_ids=set(), depth=0)
    if not blocks:
        return [], 0, 0

    all_entries: list[RawHintEntry] = []
    total_unsup = 0
    total_zero = 0
    for block_path, block_val in blocks:
        entries, unsup, zhash = _extract_entries_from_hint_block(
            block_val,
            where=f"{source_label}: {block_path}",
            source_label=source_label,
            allow_zero_hash=True,
        )
        all_entries.extend(entries)
        total_unsup += unsup
        total_zero += zhash
    return all_entries, total_unsup, total_zero


def load_json_file(path: Path) -> Any:
    """Read and parse a UTF-8 JSON file, raising `StorageFormatHintsError` with sanitized label on error."""
    label = sanitize_label(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise StorageFormatHintsError(f"{label}: failed to read file ({exc.strerror or exc})") from exc
    try:
        return json.loads(text)
    except ValueError as exc:
        raise StorageFormatHintsError(f"{label}: invalid JSON ({exc})") from exc


def resolve_input_entries(
    inputs: Sequence[str | Path],
) -> tuple[list[RawHintEntry], int, int, list[str], list[str]]:
    """Load raw hint entries from files and/or run directories.

    For a run directory `<dir>`:
    - Checks `<dir>/boot-report.json` first; if it exists and yields hints, uses it (avoiding
      double-counting when `<dir>/storage_format_hints.json` was already extracted from it).
    - If `<dir>/boot-report.json` is absent or contains zero storage hints, checks
      `<dir>/storage_format_hints.json`.
    - If neither exists, falls back to `playgta6-diagnostic-report*.json` / `telemetry.json`.
    """
    all_entries: list[RawHintEntry] = []
    total_unsup = 0
    total_zero = 0
    loaded_labels: list[str] = []
    notes: list[str] = []

    for raw_in in inputs:
        p = Path(raw_in)
        label = sanitize_label(p)
        if not p.exists():
            raise StorageFormatHintsError(f"{label}: input path not found")

        if p.is_file():
            doc = load_json_file(p)
            entries, unsup, zhash = extract_hints_from_doc(doc, source_label=label)
            all_entries.extend(entries)
            total_unsup += unsup
            total_zero += zhash
            loaded_labels.append(label)
            continue

        if p.is_dir():
            boot_report = p / BOOT_REPORT_FILENAME
            hints_file = p / HINTS_FILENAME
            dir_loaded = False

            if boot_report.is_file():
                br_label = f"{label}/{BOOT_REPORT_FILENAME}"
                doc = load_json_file(boot_report)
                entries, unsup, zhash = extract_hints_from_doc(doc, source_label=br_label)
                all_entries.extend(entries)
                total_unsup += unsup
                total_zero += zhash
                loaded_labels.append(br_label)
                dir_loaded = True
                if not entries and hints_file.is_file():
                    hf_label = f"{label}/{HINTS_FILENAME}"
                    hdoc = load_json_file(hints_file)
                    hentries, hunsup, hzhash = extract_hints_from_doc(hdoc, source_label=hf_label)
                    all_entries.extend(hentries)
                    total_unsup += hunsup
                    total_zero += hzhash
                    loaded_labels.append(hf_label)
            elif hints_file.is_file():
                hf_label = f"{label}/{HINTS_FILENAME}"
                hdoc = load_json_file(hints_file)
                hentries, hunsup, hzhash = extract_hints_from_doc(hdoc, source_label=hf_label)
                all_entries.extend(hentries)
                total_unsup += hunsup
                total_zero += hzhash
                loaded_labels.append(hf_label)
                dir_loaded = True
            else:
                fallbacks: list[Path] = []
                for cand in sorted(p.glob("playgta6-diagnostic-report*.json")):
                    if cand.is_file():
                        fallbacks.append(cand)
                telemetry = p / "telemetry.json"
                if telemetry.is_file():
                    fallbacks.append(telemetry)
                for fb in fallbacks:
                    fb_label = f"{label}/{fb.name}"
                    fdoc = load_json_file(fb)
                    fentries, funsup, fzhash = extract_hints_from_doc(fdoc, source_label=fb_label)
                    all_entries.extend(fentries)
                    total_unsup += funsup
                    total_zero += fzhash
                    loaded_labels.append(fb_label)
                    dir_loaded = True

            if not dir_loaded:
                notes.append(
                    f"{label}: no {BOOT_REPORT_FILENAME} or {HINTS_FILENAME} found, skipped"
                )
            continue

        raise StorageFormatHintsError(f"{label}: input is neither a file nor a directory")

    if not loaded_labels:
        raise StorageFormatHintsError(
            f"no input contained a {BOOT_REPORT_FILENAME} or {HINTS_FILENAME}"
        )

    return all_entries, total_unsup, total_zero, loaded_labels, notes


def _choose_conflict_format(observed_order: list[str], *, policy: str) -> str:
    if policy == "keep-first":
        return observed_order[0]
    if policy == "keep-last":
        return observed_order[-1]
    if policy == "prefer-highest-precision":
        return max(observed_order, key=storage_format_precision_rank)
    raise StorageFormatHintsError(f"unsupported conflict policy: {policy!r}")


def merge_storage_format_hints(
    entries: Sequence[RawHintEntry],
    *,
    on_conflict: str = DEFAULT_CONFLICT_POLICY,
    skipped_unsupported: int = 0,
    skipped_zero_hash: int = 0,
) -> tuple[dict[str, Any], MergeStats]:
    """Deduplicate by `(hash, group, binding)`, merge hit counts, resolve conflicts, and sort deterministically."""
    if on_conflict not in CONFLICT_POLICIES:
        raise StorageFormatHintsError(
            f"invalid --on-conflict policy {on_conflict!r}; expected one of {', '.join(CONFLICT_POLICIES)}"
        )

    grouped: dict[tuple[str, int, int], list[RawHintEntry]] = {}
    for entry in entries:
        key = (entry.shader_hash, entry.group, entry.binding)
        grouped.setdefault(key, []).append(entry)

    hints_out: list[dict[str, Any]] = []
    conflicts: list[ConflictRecord] = []
    format_histogram: dict[str, int] = {}
    unique_shaders: set[str] = set()
    total_hits = 0

    for key in sorted(grouped.keys()):
        shader_hash, group, binding = key
        items = grouped[key]

        observed_order: list[str] = []
        observed_set: set[str] = set()
        sources_order: list[str] = []
        sources_set: set[str] = set()
        chosen_stage = ""
        has_hits = False
        slot_hits = 0

        for it in items:
            if it.fmt not in observed_set:
                observed_set.add(it.fmt)
                observed_order.append(it.fmt)
            if it.source not in sources_set:
                sources_set.add(it.source)
                sources_order.append(it.source)
            if not chosen_stage and it.stage:
                chosen_stage = it.stage
            if it.hits is not None:
                has_hits = True
                slot_hits += it.hits

        if len(observed_order) > 1:
            if on_conflict == "error":
                raise StorageFormatHintsError(
                    f"format conflict for {shader_hash} group={group} binding={binding}: "
                    f"{', '.join(observed_order)} (sources: {', '.join(sources_order)})"
                )
            chosen_fmt = _choose_conflict_format(observed_order, policy=on_conflict)
            conflicts.append(
                ConflictRecord(
                    shader_hash=shader_hash,
                    group=group,
                    binding=binding,
                    observed_formats=tuple(observed_order),
                    chosen_format=chosen_fmt,
                    policy=on_conflict,
                    sources=tuple(sources_order),
                )
            )
        else:
            chosen_fmt = observed_order[0]

        hint_obj: dict[str, Any] = {
            "hash": shader_hash,
            "group": group,
            "binding": binding,
            "format": chosen_fmt,
        }
        if chosen_stage:
            hint_obj["stage"] = chosen_stage
        if has_hits:
            hint_obj["hits"] = slot_hits
            total_hits += slot_hits

        hints_out.append(hint_obj)
        unique_shaders.add(shader_hash)
        format_histogram[chosen_fmt] = format_histogram.get(chosen_fmt, 0) + 1

    doc: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "hints": hints_out,
    }
    validate_storage_format_hints_doc(doc)

    sorted_hist = dict(sorted(format_histogram.items(), key=lambda kv: (-kv[1], kv[0])))
    stats = MergeStats(
        entries_read=len(entries),
        skipped_unsupported=skipped_unsupported,
        skipped_zero_hash=skipped_zero_hash,
        total_hits=total_hits,
        unique_shaders=len(unique_shaders),
        conflicts=conflicts,
        format_histogram=sorted_hist,
    )
    return doc, stats


def validate_storage_format_hints_doc(doc: Mapping[str, Any]) -> None:
    """Strictly validate `doc` against `shaders/src/rdna2_pack/storage_format_hints.rs::parse_storage_format_hints`."""
    if not isinstance(doc, Mapping):
        raise StorageFormatHintsError("output document must be a JSON object")
    ver = doc.get("version")
    if isinstance(ver, bool) or ver != SCHEMA_VERSION:
        raise StorageFormatHintsError(f'output document must have "version": {SCHEMA_VERSION}')
    hints = doc.get("hints")
    if not isinstance(hints, list):
        raise StorageFormatHintsError('output document must have a "hints" array')

    seen_keys: set[tuple[str, int, int]] = set()
    prev_key: tuple[str, int, int] | None = None
    for idx, item in enumerate(hints):
        if not isinstance(item, Mapping):
            raise StorageFormatHintsError(f"hints[{idx}] must be a JSON object")
        h = item.get("hash")
        if not isinstance(h, str) or _CANONICAL_HASH_RE.fullmatch(h) is None or h == "0x0000000000000000":
            raise StorageFormatHintsError(
                f"hints[{idx}].hash must be a non-zero canonical 0x<16 lowercase hex> string"
            )
        group = item.get("group")
        binding = item.get("binding")
        if not _is_uint32(group):
            raise StorageFormatHintsError(f"hints[{idx}].group must be a uint32")
        if not _is_uint32(binding):
            raise StorageFormatHintsError(f"hints[{idx}].binding must be a uint32")
        fmt = item.get("format")
        if not isinstance(fmt, str) or fmt not in CANONICAL_STORAGE_FORMATS:
            raise StorageFormatHintsError(
                f"hints[{idx}].format must be a canonical WebGPU storage format, got {fmt!r}"
            )
        if "stage" in item:
            st = item["stage"]
            if not isinstance(st, str) or st not in _VALID_STAGES:
                raise StorageFormatHintsError(f"hints[{idx}].stage must be one of vertex/fragment/compute")
        if "hits" in item and not _is_non_neg_int(item["hits"]):
            raise StorageFormatHintsError(f"hints[{idx}].hits must be a non-negative integer")

        key = (h, int(group), int(binding))
        if key in seen_keys:
            raise StorageFormatHintsError(f"duplicate hint key at hints[{idx}]: {key}")
        if prev_key is not None and key < prev_key:
            raise StorageFormatHintsError(f"hints are not deterministically sorted at hints[{idx}]")
        seen_keys.add(key)
        prev_key = key


def format_storage_format_hints_json(doc: Mapping[str, Any]) -> str:
    """Serialize a validated hints document in clean one-hint-per-line JSON."""
    validate_storage_format_hints_doc(doc)
    hints = doc["hints"]
    if not hints:
        return '{"version": 1, "hints": []}\n'
    rows = ",\n".join("  " + json.dumps(dict(h)) for h in hints)
    return '{"version": 1, "hints": [\n' + rows + "\n]}\n"


def write_storage_format_hints_atomic(out_path: str | Path, doc: Mapping[str, Any]) -> None:
    """Validate and atomically write `doc` to `out_path` via temp file + `os.replace`."""
    payload = format_storage_format_hints_json(doc)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=str(dest.parent),
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
        os.replace(tmp_path, dest)
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def extract_and_merge_paths(
    inputs: Sequence[str | Path],
    *,
    on_conflict: str = DEFAULT_CONFLICT_POLICY,
) -> tuple[dict[str, Any], MergeStats, list[str], list[str]]:
    """High-level entry point: resolve inputs, extract entries, merge, and validate."""
    entries, unsup, zhash, labels, notes = resolve_input_entries(inputs)
    doc, stats = merge_storage_format_hints(
        entries,
        on_conflict=on_conflict,
        skipped_unsupported=unsup,
        skipped_zero_hash=zhash,
    )
    return doc, stats, labels, notes


def build_summary_dict(
    doc: Mapping[str, Any],
    stats: MergeStats,
    *,
    input_labels: Sequence[str],
    out_path: str | Path | None,
    on_conflict: str,
) -> dict[str, Any]:
    """Build a strictly sanitized summary dict for `--json` or programmatic inspection."""
    return {
        "schema": SUMMARY_SCHEMA,
        "version": SCHEMA_VERSION,
        "inputs": list(input_labels),
        "out": sanitize_label(out_path) if out_path is not None else None,
        "on_conflict": on_conflict,
        "total_hints": len(doc["hints"]),
        "unique_shaders": stats.unique_shaders,
        "entries_read": stats.entries_read,
        "total_hits": stats.total_hits,
        "skipped_unsupported": stats.skipped_unsupported,
        "skipped_zero_hash": stats.skipped_zero_hash,
        "conflicts_count": len(stats.conflicts or ()),
        "conflicts": [
            {
                "hash": c.shader_hash,
                "group": c.group,
                "binding": c.binding,
                "observed_formats": list(c.observed_formats),
                "chosen_format": c.chosen_format,
                "policy": c.policy,
            }
            for c in (stats.conflicts or ())
        ],
        "format_histogram": dict(stats.format_histogram or {}),
    }


def format_human_summary(
    doc: Mapping[str, Any],
    stats: MergeStats,
    *,
    input_labels: Sequence[str],
    out_path: str | Path | None,
    on_conflict: str,
) -> str:
    """Format a concise, sanitized human-readable summary for stdout."""
    dest_label = sanitize_label(out_path) if out_path is not None else "(dry-run)"
    conflicts = stats.conflicts or []
    hist = stats.format_histogram or {}
    lines = [
        f"[storage-format-hints] {len(doc['hints'])} hint(s) across {stats.unique_shaders} "
        f"unique shader(s) from {len(input_labels)} input(s) "
        f"(read={stats.entries_read}, hits={stats.total_hits}, conflicts={len(conflicts)}, "
        f"skipped_unsupported={stats.skipped_unsupported}, skipped_zero_hash={stats.skipped_zero_hash}) "
        f"-> {dest_label}",
        f"  policy: {on_conflict}",
    ]
    if hist:
        hist_text = ", ".join(f"{fmt}={count}" for fmt, count in hist.items())
        lines.append(f"  formats: {hist_text}")
    else:
        lines.append("  formats: (none)")
    if conflicts:
        lines.append(f"  conflicts ({len(conflicts)}):")
        for c in conflicts:
            lines.append(
                f"    {c.shader_hash} group={c.group} binding={c.binding}: "
                f"{', '.join(c.observed_formats)} -> {c.chosen_format}"
            )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Extract and merge storage texture format hints from boot-report.json files, "
            "standalone storage_format_hints.json files, or run directories for "
            "pack-rdna2 --storage-format-hints."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help=(
            "One or more boot-report.json files, storage_format_hints.json files, "
            "diagnostics JSON files, or run directories."
        ),
    )
    parser.add_argument(
        "-o",
        "--out",
        default=None,
        help="Destination storage_format_hints.json path (written atomically when provided).",
    )
    parser.add_argument(
        "--on-conflict",
        choices=CONFLICT_POLICIES,
        default=DEFAULT_CONFLICT_POLICY,
        help=(
            "Conflict resolution strategy when the same (hash, group, binding) reports "
            "multiple distinct formats (default: prefer-highest-precision)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print a strictly sanitized JSON summary to stdout.",
    )
    args = parser.parse_args(argv)

    try:
        doc, stats, input_labels, notes = extract_and_merge_paths(
            args.inputs,
            on_conflict=args.on_conflict,
        )
        if args.out is not None:
            write_storage_format_hints_atomic(args.out, doc)
    except (StorageFormatHintsError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for note in notes:
        print(f"note: {note}", file=sys.stderr)
    for conflict in stats.conflicts or ():
        print(
            f"warning: conflict {conflict.shader_hash} group={conflict.group} "
            f"binding={conflict.binding}: {', '.join(conflict.observed_formats)} "
            f"-> {conflict.chosen_format} ({conflict.policy})",
            file=sys.stderr,
        )

    if args.json:
        summary = build_summary_dict(
            doc,
            stats,
            input_labels=input_labels,
            out_path=args.out,
            on_conflict=args.on_conflict,
        )
        print(json.dumps(summary, indent=2))
    else:
        print(
            format_human_summary(
                doc,
                stats,
                input_labels=input_labels,
                out_path=args.out,
                on_conflict=args.on_conflict,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
