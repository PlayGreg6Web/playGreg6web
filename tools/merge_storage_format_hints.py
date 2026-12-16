#!/usr/bin/env python3
"""Merge multiple runtime `storage_format_hints.json` files (and optional boot-report census entries)
into a single deduplicated file for `playgta6-shaders pack-rdna2 --storage-format-hints`.

Usage:
    python tools/merge_storage_format_hints.py <run dir | hints file> ... -o merged_storage_hints.json
    python tools/merge_storage_format_hints.py work/storage_format_hints.json work/native-boot/runs/live-69 \
        --policy latest -o work/storage_format_hints.merged.json

Inputs may be:
- `storage_format_hints.json` files (`{"version": 1, "hints": [...]}`)
- run directories containing `storage_format_hints.json` directly or inside timestamped child run
  subdirectories (discovered in deterministic sorted order)
- `--from-boot-report <boot-report.json | dir>` files containing
  `storage_texture_census.storage_format_hints.entries` (or top-level `storage_format_hints.entries`)

Each format name is normalized to its lossless core WebGPU storage format matching
`runtime/gpu/depth_twin_helpers.h` and `runtime/gpu/int_storage_redirect.h` (for example:
`r8uint`/`r16uint` -> `r32uint`; `rg11b10ufloat`/`r16float`/`rg16float`/`rgb10a2unorm` -> `rgba16float`).

Conflict resolution per `(hash, group, binding)` is controlled by `--policy`:
- `latest` (default): later input overrides earlier input (most-recent run wins; within a single
  boot-report, higher `hits` wins).
- `highest-priority`: higher format specificity/precision wins (non-default formats outrank
  `rgba8unorm`; 32-bit float > 16-bit float > snorm > unorm; wider int > narrower int; ties broken
  by later input / higher `hits`).
- `first`: first-seen input wins.

Optional `--reflect <pack>.reflect.json` checks each hint against the pack's `storage_texture`
bindings and `st_spill` entries, shifting fragment group-0 bindings by +128 when needed and
dropping hints on non-storage slots of known stages while keeping unknown stages.

Exit 0 on success, 2 on bad input or when no input contained a hints source.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

HINTS_NAME = "storage_format_hints.json"
BOOT_REPORT_NAME = "boot-report.json"
FRAGMENT_GROUP0_BASE = 128

_HEX_1_TO_16_RE = re.compile(r"^(?:wgpk:(?:(?:vertex|fragment|compute):)?)?(?:0[xX])?([0-9a-fA-F]{1,16})$")

# Canonical lossless core WebGPU storage format normalization matching
# `runtime/gpu/depth_twin_helpers.h` (`recommended_storage_hint_format`) and
# `runtime/gpu/int_storage_redirect.h` (`preferred_int_storage_intermediate_format`).
FORMAT_NORMALIZATION: dict[str, str] = {
    # Unsigned integer (narrow 1ch/2ch widened losslessly to 32-bit core storage formats)
    "r8uint": "r32uint",
    "r16uint": "r32uint",
    "r32uint": "r32uint",
    "stencil8": "r32uint",
    "rg8uint": "rg32uint",
    "rg16uint": "rg32uint",
    "rg32uint": "rg32uint",
    "rgba8uint": "rgba8uint",
    "rgba16uint": "rgba16uint",
    "rgb10a2uint": "rgba32uint",
    "rgba32uint": "rgba32uint",
    # Signed integer (narrow 1ch/2ch widened losslessly to 32-bit core storage formats)
    "r8sint": "r32sint",
    "r16sint": "r32sint",
    "r32sint": "r32sint",
    "rg8sint": "rg32sint",
    "rg16sint": "rg32sint",
    "rg32sint": "rg32sint",
    "rgba8sint": "rgba8sint",
    "rgba16sint": "rgba16sint",
    "rgba32sint": "rgba32sint",
    # 32-bit float & depth twins
    "r32float": "r32float",
    "depth16unorm": "r32float",
    "depth24plus": "r32float",
    "depth24plus-stencil8": "r32float",
    "depth32float": "r32float",
    "depth32float-stencil8": "r32float",
    "rg32float": "rg32float",
    "rgba32float": "rgba32float",
    # HDR / 16-bit float / 10-bit / 16-bit norm -> lossless rgba16float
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
    # 8-bit normalized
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

# Format specificity / lossless precision rank for `--policy highest-priority`.
# Higher value wins over lower value (fallback `rgba8unorm` has lowest rank).
FORMAT_PRIORITY: dict[str, int] = {
    "rgba8unorm": 10,
    "bgra8unorm": 15,
    "rgba8snorm": 20,
    "rgba16float": 40,
    "r32float": 50,
    "rg32float": 55,
    "rgba32float": 60,
    "rgba8uint": 65,
    "rgba8sint": 65,
    "rgba16uint": 70,
    "rgba16sint": 70,
    "r32uint": 80,
    "r32sint": 80,
    "rg32uint": 85,
    "rg32sint": 85,
    "rgba32uint": 90,
    "rgba32sint": 90,
}

POLICIES = ("latest", "highest-priority", "first")


class StorageHintsError(Exception):
    pass


def normalize_storage_format(raw: Any) -> str | None:
    """Map a WebGPU texture/storage format name to its lossless core WebGPU storage format, or None."""
    if not isinstance(raw, str):
        return None
    norm = raw.strip().lower()
    if not norm or norm == "undefined":
        return None
    return FORMAT_NORMALIZATION.get(norm)


def normalize_stage(stage: Any) -> str:
    if stage is None:
        return "compute"
    if isinstance(stage, int) and not isinstance(stage, bool):
        return {0: "vertex", 1: "fragment", 2: "compute"}.get(stage, "compute")
    s = str(stage).strip().lower()
    if s in ("vertex", "vs"):
        return "vertex"
    if s in ("fragment", "fs", "ps"):
        return "fragment"
    if s in ("compute", "cs"):
        return "compute"
    return s or "compute"


def normalize_hash(raw: Any, where: str, *, strict_len: bool = True) -> str:
    if not isinstance(raw, str):
        raise StorageHintsError(f"{where}.hash must be a hex string")
    s = raw.strip()
    if strict_len:
        hex_part = s.removeprefix("0x").removeprefix("0X")
        if len(hex_part) != 16:
            raise StorageHintsError(f"{where}.hash must be 16 hex digits")
        try:
            int(hex_part, 16)
        except ValueError as err:
            raise StorageHintsError(f"{where}.hash must be 16 hex digits") from err
        return "0x" + hex_part.lower()
    m = _HEX_1_TO_16_RE.match(s)
    if not m:
        raise StorageHintsError(f"{where}.hash must be 1..16 hex digits")
    full = "0x" + m.group(1).lower().zfill(16)
    if full == "0x0000000000000000":
        raise StorageHintsError(f"{where}.hash must be non-zero")
    return full


def _is_uint32(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 2**32


def load_hints_file(path: Path) -> list[dict[str, Any]]:
    """Load a `storage_format_hints.json` document (`{"version": 1, "hints": [...]}`)."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise StorageHintsError(f"{path}: {err}") from err
    if not isinstance(doc, dict) or doc.get("version") != 1 or not isinstance(doc.get("hints"), list):
        raise StorageHintsError(f'{path}: expected {{"version": 1, "hints": [...]}}')
    return doc["hints"]


def _find_storage_hint_entries(node: Any, depth: int = 0) -> list[dict[str, Any]]:
    if depth > 4 or not isinstance(node, dict):
        return []
    sfh = node.get("storage_format_hints")
    if isinstance(sfh, dict) and isinstance(sfh.get("entries"), list):
        return sfh["entries"]
    for key in ("storage_texture_census", "render_state", "renderStateDiagnostics", "gpu", "diagnostics"):
        child = node.get(key)
        if isinstance(child, dict):
            found = _find_storage_hint_entries(child, depth + 1)
            if found:
                return found
    return []


def load_boot_report_hints(path: Path) -> list[dict[str, Any]]:
    """Extract storage-format hints from a `boot-report.json` or a run directory containing one."""
    report_path = path / BOOT_REPORT_NAME if path.is_dir() else path
    if not report_path.is_file():
        raise StorageHintsError(f"{path}: {BOOT_REPORT_NAME} not found")
    try:
        doc = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise StorageHintsError(f"{report_path}: {err}") from err
    entries = _find_storage_hint_entries(doc)
    out: list[dict[str, Any]] = []
    for i, item in enumerate(entries):
        if not isinstance(item, dict):
            continue
        raw_hash = item.get("shader_hash") or item.get("hash")
        if not raw_hash:
            continue
        try:
            norm_hash = normalize_hash(raw_hash, f"{report_path}: entries[{i}]", strict_len=False)
        except StorageHintsError:
            continue
        group = item.get("group")
        binding = item.get("binding")
        if not _is_uint32(group) or not _is_uint32(binding):
            continue
        fmt = item.get("recommended_storage_format") or item.get("wgpu_format") or item.get("format")
        hits = item.get("hits", 1)
        if not isinstance(hits, int) or isinstance(hits, bool) or hits < 0:
            hits = 1
        out.append({
            "hash": norm_hash,
            "stage": normalize_stage(item.get("stage")),
            "group": group,
            "binding": binding,
            "format": fmt,
            "hits": hits,
        })
    return out


def resolve_inputs(args_inputs: Iterable[str]) -> list[Path]:
    """Resolve file or run-directory arguments into an ordered list of `storage_format_hints.json` paths."""
    resolved: list[Path] = []
    for arg in args_inputs:
        p = Path(arg)
        if p.is_file():
            resolved.append(p)
            continue
        if p.is_dir():
            direct = p / HINTS_NAME
            if direct.is_file():
                resolved.append(direct)
                continue
            nested = sorted(
                (f for f in p.rglob(HINTS_NAME) if f.is_file()),
                key=lambda f: (f.stat().st_mtime, str(f)),
            )
            if nested:
                resolved.extend(nested)
            else:
                print(f"note: {arg}: no {HINTS_NAME} found, skipped", file=sys.stderr)
            continue
        raise StorageHintsError(f"{arg}: not found")
    return resolved


def merge_storage_hints(
    sources: Iterable[tuple[str, list[dict[str, Any]]]],
    *,
    policy: str = "latest",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Merge ordered `(label, hints)` sources into deduplicated hints sorted by `(hash, group, binding)`."""
    if policy not in POLICIES:
        raise StorageHintsError(f"unknown merge policy '{policy}' (expected one of {', '.join(POLICIES)})")

    # Key: (hash, group, binding) -> (entry_dict, source_idx, hits, label)
    merged: dict[tuple[str, int, int], tuple[dict[str, Any], int, int, str]] = {}
    warnings: list[str] = []
    stats: dict[str, Any] = {
        "inputs": 0,
        "raw_hints": 0,
        "skipped_unknown_format": 0,
        "conflicts": 0,
        "overrides": 0,
    }

    for src_idx, (label, hints) in enumerate(sources):
        stats["inputs"] += 1
        for i, item in enumerate(hints):
            stats["raw_hints"] += 1
            where = f"{label}: hints[{i}]"
            if not isinstance(item, dict):
                raise StorageHintsError(f"{where}: not an object")
            norm_hash = normalize_hash(item.get("hash"), where, strict_len=True)
            group = item.get("group")
            binding = item.get("binding")
            if not _is_uint32(group):
                raise StorageHintsError(f"{where}.group must be a uint32")
            if not _is_uint32(binding):
                raise StorageHintsError(f"{where}.binding must be a uint32")
            stage = normalize_stage(item.get("stage"))
            raw_fmt = item.get("format")
            norm_fmt = normalize_storage_format(raw_fmt)
            if norm_fmt is None:
                stats["skipped_unknown_format"] += 1
                warnings.append(f"skipped unsupported format '{raw_fmt}' at {where}")
                continue
            hits = item.get("hits", 1)
            if not isinstance(hits, int) or isinstance(hits, bool) or hits < 0:
                hits = 1

            key = (norm_hash, group, binding)
            entry = {
                "hash": norm_hash,
                "stage": stage,
                "group": group,
                "binding": binding,
                "format": norm_fmt,
            }
            prev = merged.get(key)
            if prev is None:
                merged[key] = (entry, src_idx, hits, label)
                continue

            prev_entry, prev_src_idx, prev_hits, prev_label = prev
            if prev_entry["format"] == norm_fmt:
                # Same format: keep max hits (and latest stage if previously default).
                if hits > prev_hits:
                    merged[key] = (entry, src_idx, hits, label)
                continue

            stats["conflicts"] += 1
            replace = False
            if policy == "latest":
                if src_idx > prev_src_idx or (src_idx == prev_src_idx and hits > prev_hits):
                    replace = True
            elif policy == "highest-priority":
                new_prio = FORMAT_PRIORITY.get(norm_fmt, 0)
                old_prio = FORMAT_PRIORITY.get(prev_entry["format"], 0)
                if new_prio > old_prio or (
                    new_prio == old_prio and (src_idx > prev_src_idx or (src_idx == prev_src_idx and hits > prev_hits))
                ):
                    replace = True
            elif policy == "first":
                replace = False

            if replace:
                stats["overrides"] += 1
                warnings.append(
                    f"override {norm_hash} g{group} b{binding}: {prev_entry['format']} ({prev_label}) -> {norm_fmt} ({label})"
                )
                merged[key] = (entry, src_idx, hits, label)
            else:
                warnings.append(
                    f"kept {norm_hash} g{group} b{binding}: {prev_entry['format']} ({prev_label}) over {norm_fmt} ({label})"
                )

    ordered = [merged[k][0] for k in sorted(merged.keys())]
    stats["merged_hints"] = len(ordered)
    stats["unique_shaders"] = len({h["hash"] for h in ordered})
    stats["by_format"] = dict(sorted(Counter(h["format"] for h in ordered).items()))
    stats["warnings"] = warnings
    return ordered, stats


def load_storage_slots(path: Path) -> dict[str, set[tuple[int, int]]]:
    """`hash -> {(group, binding)}` of storage-texture & `st_spill` slots in a `.reflect.json` sidecar."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise StorageHintsError(f"{path}: {err}") from err
    stages = doc.get("stages") if isinstance(doc, dict) else None
    if not isinstance(stages, dict):
        raise StorageHintsError(f'{path}: expected a stage reflection sidecar ({{"stages": {{...}}}})')
    slots: dict[str, set[tuple[int, int]]] = {}
    for h, s in stages.items():
        if not isinstance(s, dict):
            continue
        norm_h = "0x" + h.removeprefix("0x").removeprefix("0X").lower().zfill(16)
        slot_set: set[tuple[int, int]] = set()
        for b in s.get("bindings", []):
            if b.get("kind") in ("storage_texture", "storage-texture"):
                slot_set.add((b["group"], b["binding"]))
        st_spill = s.get("st_spill")
        if isinstance(st_spill, dict):
            g = st_spill.get("group")
            if _is_uint32(g):
                for entry in st_spill.get("entries", []):
                    sl = entry.get("slot")
                    if _is_uint32(sl):
                        slot_set.add((g, sl))
        slots[norm_h] = slot_set
    return slots


def rebind_storage_hints(
    hints: list[dict[str, Any]],
    slots: dict[str, set[tuple[int, int]]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter/shift hints onto the pack's reflected storage-texture / `st_spill` slots."""
    out: list[dict[str, Any]] = []
    counts = {"kept": 0, "shifted": 0, "dropped": 0, "unknown_stage": 0}
    for h in hints:
        stage_slots = slots.get(h["hash"])
        if stage_slots is None:
            counts["unknown_stage"] += 1
            out.append(h)
        elif (h["group"], h["binding"]) in stage_slots:
            counts["kept"] += 1
            out.append(h)
        elif (
            h["stage"] == "fragment"
            and h["group"] == 0
            and (0, h["binding"] + FRAGMENT_GROUP0_BASE) in stage_slots
        ):
            counts["shifted"] += 1
            out.append({**h, "binding": h["binding"] + FRAGMENT_GROUP0_BASE})
        else:
            counts["dropped"] += 1
    return out, counts


def dumps(hints: list[dict[str, Any]]) -> str:
    """Serialize hints in canonical one-hint-per-line JSON format."""
    if not hints:
        return '{"version": 1, "hints": []}\n'
    rows = ",\n".join("  " + json.dumps(h, separators=(", ", ": ")) for h in hints)
    return '{"version": 1, "hints": [\n' + rows + "\n]}\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "inputs",
        nargs="*",
        help=f"run directories (their {HINTS_NAME}) or storage_format_hints.json files",
    )
    ap.add_argument(
        "--from-boot-report",
        action="append",
        default=[],
        help=f"boot-report.json or run directory to harvest storage_format_hints entries from (repeatable)",
    )
    ap.add_argument("-o", "--out", required=True, help="merged storage_format_hints.json file to write")
    ap.add_argument(
        "--policy",
        choices=POLICIES,
        default="latest",
        help="conflict resolution policy per (hash, group, binding): latest (default), highest-priority, or first",
    )
    ap.add_argument(
        "--reflect",
        help="the pack's .reflect.json: shift/drop hints that do not match its storage-texture or st_spill slots",
    )
    ap.add_argument(
        "--json-report",
        action="store_true",
        help="emit a sanitized JSON merge summary to stdout",
    )
    args = ap.parse_args(argv)

    if not args.inputs and not args.from_boot_report:
        print("error: provide at least one input file/directory or --from-boot-report", file=sys.stderr)
        return 2

    sources: list[tuple[str, list[dict[str, Any]]]] = []
    reflect_counts: dict[str, int] | None = None
    try:
        for path in resolve_inputs(args.inputs):
            sources.append((path.name if path.parent.name == "." else f"{path.parent.name}/{path.name}", load_hints_file(path)))
        for br_arg in args.from_boot_report:
            br_path = Path(br_arg)
            sources.append((f"boot-report:{br_path.name}", load_boot_report_hints(br_path)))
        if not sources:
            raise StorageHintsError(f"no input had a {HINTS_NAME}")
        hints, stats = merge_storage_hints(sources, policy=args.policy)
        if args.reflect:
            slot_map = load_storage_slots(Path(args.reflect))
            hints, reflect_counts = rebind_storage_hints(hints, slot_map)
            # Re-deduplicate if shifting collided with an existing binding.
            hints, post_stats = merge_storage_hints([("rebound", hints)], policy=args.policy)
            stats["merged_hints"] = post_stats["merged_hints"]
            stats["unique_shaders"] = post_stats["unique_shaders"]
            stats["by_format"] = post_stats["by_format"]
            stats["warnings"].extend(post_stats["warnings"])
    except StorageHintsError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    for w in stats["warnings"]:
        print(f"warning: {w}", file=sys.stderr)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dumps(hints), encoding="utf-8")

    if args.json_report:
        report = {
            "policy": args.policy,
            "inputs": stats["inputs"],
            "raw_hints": stats["raw_hints"],
            "merged_hints": stats["merged_hints"],
            "unique_shaders": stats["unique_shaders"],
            "conflicts": stats["conflicts"],
            "overrides": stats["overrides"],
            "skipped_unknown_format": stats["skipped_unknown_format"],
            "by_format": stats["by_format"],
        }
        if reflect_counts is not None:
            report["reflect"] = reflect_counts
        print(json.dumps(report, indent=2))
    else:
        fmt_summary = ", ".join(f"{k}={v}" for k, v in stats["by_format"].items())
        print(
            f"[storage-hints] merged {stats['merged_hints']} hint(s) across {stats['unique_shaders']} shader(s) "
            f"from {stats['inputs']} source(s) ({stats['raw_hints']} read, {stats['conflicts']} conflict(s), "
            f"{stats['overrides']} override(s), {stats['skipped_unknown_format']} skipped, policy={args.policy}) -> {args.out}"
        )
        if fmt_summary:
            print(f"[storage-hints] formats: {fmt_summary}")
        if reflect_counts is not None:
            print("[storage-hints] reflect: " + ", ".join(f"{k}={v}" for k, v in reflect_counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
