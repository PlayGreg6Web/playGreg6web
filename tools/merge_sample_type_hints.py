#!/usr/bin/env python3
"""Merge the `sample_type_hints.json` of several runs into one file for `pack-rdna2 --sample-type-hints` (#663).

Each native run records the stage slots that met an integer view on a `texture_*<f32>` slot (the native executor,
runtime/gpu/native_exec/sample_type_hints_model.h); a repacked boot reaches further and records new ones. This keeps
every `(hash, stage, group, binding)` once, in first-seen order. A slot two runs name with different sample types
(uint vs sint) or that also met a non-integer (float/unorm/depth/BC) texture view is reported and left out: neither
integer type is safe to declare. Hints with an unknown sample type are dropped (the translator skips them too).

    python tools/merge_sample_type_hints.py <run dir | hints file> ... -o merged_hints.json

A run directory means its `sample_type_hints.json`; a run without one (no hints recorded) is skipped with a note.
Optional `nonIntegerSlots` / `non_integer_slots` arrays in input hint files, `--non-integer-slots <json>`, and
`--demote-from-mismatches <boot-report.json>` strip any conflicting `(hash, stage, group, binding)` integer hint.
Exit 0 when written (conflicts only warn), 2 on a bad input or when no input had a hints file.

`--reflect <pack>.reflect.json` checks each hint against the texture bindings the pack declares (the translator
matches hints by its own `(group, binding)`, #2419). The browser recorder keys a fragment slot without the stage's
group-0 shift (binding 1 for the pack's 129) and, when it does not know the shifts, names every slot of a draw under
both the vertex and the fragment hash. A fragment hint whose binding is not a texture but `binding + 128` is moves
there; a hint on a non-texture slot of a known stage is dropped; hints for stages missing from the sidecar are kept.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

HINTS_NAME = "sample_type_hints.json"
BOOT_REPORT_NAME = "boot-report.json"
SAMPLE_TYPES = ("uint", "sint")
# First group-0 binding of a fragment stage in the pack (vertex and compute stages start at 0).
FRAGMENT_GROUP0_BASE = 128
_HEX_1_TO_16_RE = re.compile(r"^(?:wgpk:(?:(?:vertex|fragment|compute):)?)?(?:0[xX])?([0-9a-fA-F]{1,16})$")
_MISMATCH_LIST_KEYS = (
    "nonIntegerSlots",
    "non_integer_slots",
    "sampleTypeMismatches",
    "sample_type_mismatches",
    "sample_type_mismatch_slots",
    "mismatches",
)
_REPORT_CONTAINER_KEYS = (
    "render_state",
    "renderStateDiagnostics",
    "gpu",
    "diagnostics",
    "cold",
    "warm",
)


class HintsError(Exception):
    pass


def integer_sample_type_of(fmt: Any) -> str | None:
    """Return 'uint' or 'sint' for integer texture formats, else None (matches sample_type_hints.js)."""
    if not isinstance(fmt, str):
        return None
    norm = fmt.strip().lower()
    if not norm or norm == "undefined" or norm.startswith("depth"):
        return None
    if norm == "stencil8" or norm.endswith("uint"):
        return "uint"
    if norm.endswith("sint"):
        return "sint"
    return None


def _normalize_format(fmt: Any) -> str:
    if not isinstance(fmt, str):
        return ""
    norm = fmt.strip().lower()
    return "" if norm == "undefined" else norm


def _normalize_stage(stage: Any) -> str:
    if stage is None:
        return ""
    if isinstance(stage, int) and not isinstance(stage, bool):
        return {0: "vertex", 1: "fragment", 2: "compute"}.get(stage, "")
    s = str(stage).strip().lower()
    if s in ("vertex", "vs"):
        return "vertex"
    if s in ("fragment", "fs", "ps"):
        return "fragment"
    if s in ("compute", "cs"):
        return "compute"
    return s


def _normalize_hash_lenient(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    m = _HEX_1_TO_16_RE.match(raw.strip())
    if not m:
        return None
    full = "0x" + m.group(1).lower().zfill(16)
    return None if full == "0x0000000000000000" else full


def _is_uint32(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 2**32


def _hint_key(hint: Any, where: str) -> tuple[str, str, int, int]:
    if not isinstance(hint, dict):
        raise HintsError(f"{where}: not an object")
    h = hint.get("hash")
    if not isinstance(h, str) or len(h.removeprefix("0x")) != 16:
        raise HintsError(f"{where}.hash must be 16 hex digits")
    try:
        int(h.removeprefix("0x"), 16)
    except ValueError as err:
        raise HintsError(f"{where}.hash must be 16 hex digits") from err
    out = []
    for k in ("group", "binding"):
        v = hint.get(k)
        if not _is_uint32(v):
            raise HintsError(f"{where}.{k} must be a uint32")
        out.append(v)
    return "0x" + h.removeprefix("0x").lower(), _normalize_stage(hint.get("stage", "")), out[0], out[1]


def _extract_non_integer_slot(
    entry: Any,
    where: str,
    *,
    lenient: bool = False,
) -> tuple[tuple[str, str, int, int], str] | None:
    """Parse one non-integer slot / mismatch entry -> ((hash, stage, group, binding), format) or None."""
    if not isinstance(entry, dict):
        if lenient:
            return None
        raise HintsError(f"{where}: not an object")

    raw_hash = None
    for hk in ("hash", "shader_hash", "stage_hash", "shaderHash", "stageHash"):
        if entry.get(hk) is not None:
            raw_hash = entry.get(hk)
            break
    norm_hash = _normalize_hash_lenient(raw_hash)
    if norm_hash is None:
        if lenient:
            return None
        raise HintsError(f"{where}.hash must be 1..16 non-zero hex digits")

    raw_group = entry.get("group", 0 if lenient else None)
    raw_binding = entry.get("binding")
    if not _is_uint32(raw_group):
        if lenient:
            return None
        raise HintsError(f"{where}.group must be a uint32")
    if not _is_uint32(raw_binding):
        if lenient:
            return None
        raise HintsError(f"{where}.binding must be a uint32")

    raw_fmt = ""
    fmt_keys = (
        ("actual_format", "actualFormat", "texture_format", "textureFormat", "view_format", "viewFormat", "format")
        if lenient
        else ("format", "actual_format", "actualFormat")
    )
    for fk in fmt_keys:
        val = entry.get(fk)
        if isinstance(val, str) and val.strip():
            raw_fmt = val
            break
    norm_fmt = _normalize_format(raw_fmt)
    if norm_fmt and integer_sample_type_of(norm_fmt) is not None:
        return None
    if not norm_fmt:
        for stk in ("actual_sample_type", "actualSampleType", "sample_type", "sampleType"):
            st_val = entry.get(stk)
            if isinstance(st_val, str) and st_val.strip().lower() in SAMPLE_TYPES:
                return None

    stage = _normalize_stage(entry.get("stage", ""))
    return (norm_hash, stage, raw_group, raw_binding), norm_fmt


def _extract_doc_non_integer_slots(doc: dict[str, Any], path: Path) -> list[dict[str, Any]]:
    slots: list[dict[str, Any]] = []
    for key in ("nonIntegerSlots", "non_integer_slots"):
        if key not in doc or doc[key] is None:
            continue
        raw = doc[key]
        if not isinstance(raw, list):
            raise HintsError(f'{path}: "{key}" must be an array')
        slots.extend(raw)
    return slots


def load_hint_document(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load a hints JSON file and return `(hints, non_integer_slots)`."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise HintsError(f"{path}: {err}") from err
    if not isinstance(doc, dict) or doc.get("version") != 1 or not isinstance(doc.get("hints"), list):
        raise HintsError(f'{path}: expected {{"version": 1, "hints": [...]}}')
    return doc["hints"], _extract_doc_non_integer_slots(doc, path)


def load_hints(path: Path) -> list[dict[str, Any]]:
    return load_hint_document(path)[0]


def load_non_integer_slots(path: Path) -> list[dict[str, Any]]:
    """Load non-integer slot records from a standalone JSON array or document."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise HintsError(f"{path}: {err}") from err
    if isinstance(doc, list):
        return doc
    if isinstance(doc, dict):
        found = False
        slots: list[dict[str, Any]] = []
        for container in [doc] + [doc.get(k) for k in ("render_state", "renderStateDiagnostics")]:
            if not isinstance(container, dict):
                continue
            for key in ("nonIntegerSlots", "non_integer_slots"):
                if key in container and container[key] is not None:
                    raw = container[key]
                    if not isinstance(raw, list):
                        raise HintsError(f'{path}: "{key}" must be an array')
                    found = True
                    slots.extend(raw)
        if found:
            return slots
    raise HintsError(f'{path}: expected an array or object containing "nonIntegerSlots" / "non_integer_slots"')


def _collect_mismatch_entries(node: Any, out: list[Any], depth: int = 0) -> None:
    if depth > 4:
        return
    if isinstance(node, list):
        out.extend(node)
        return
    if not isinstance(node, dict):
        return
    for key in _MISMATCH_LIST_KEYS:
        val = node.get(key)
        if isinstance(val, list):
            out.extend(val)
    for ckey in _REPORT_CONTAINER_KEYS:
        child = node.get(ckey)
        if isinstance(child, dict):
            _collect_mismatch_entries(child, out, depth + 1)


def load_mismatches_as_non_integer_slots(path: Path) -> list[dict[str, Any]]:
    """Extract non-integer conflicting slots from a `boot-report.json`, mismatch JSON, or run directory."""
    files: list[Path] = []
    if path.is_dir():
        for name in (BOOT_REPORT_NAME, HINTS_NAME):
            candidate = path / name
            if candidate.is_file():
                files.append(candidate)
        if not files:
            raise HintsError(f"{path}: no {BOOT_REPORT_NAME} or {HINTS_NAME} found")
    elif path.is_file():
        files.append(path)
    else:
        raise HintsError(f"{path}: not found")

    raw_entries: list[Any] = []
    for fpath in files:
        try:
            doc = json.loads(fpath.read_text(encoding="utf-8"))
        except (OSError, ValueError) as err:
            raise HintsError(f"{fpath}: {err}") from err
        if not isinstance(doc, (dict, list)):
            raise HintsError(f"{fpath}: expected a JSON object or array")
        _collect_mismatch_entries(doc, raw_entries)

    normalized: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int, int]] = set()
    for i, item in enumerate(raw_entries):
        parsed = _extract_non_integer_slot(item, f"{path}: mismatches[{i}]", lenient=True)
        if parsed is None:
            continue
        key, fmt = parsed
        if key in seen:
            continue
        seen.add(key)
        normalized.append({
            "hash": key[0],
            "stage": key[1],
            "group": key[2],
            "binding": key[3],
            "format": fmt,
        })
    return normalized


def _index_non_integer_slots(
    non_integer_slots: Iterable[tuple[str, list[dict[str, Any]]]] | None,
) -> tuple[dict[tuple[str, str, int, int], set[str]], dict[tuple[str, int, int], set[str]]]:
    exact: dict[tuple[str, str, int, int], set[str]] = {}
    any_stage: dict[tuple[str, int, int], set[str]] = {}
    if non_integer_slots is None:
        return exact, any_stage
    for label, entries in non_integer_slots:
        for i, entry in enumerate(entries):
            parsed = _extract_non_integer_slot(entry, f"{label}: nonIntegerSlots[{i}]", lenient=False)
            if parsed is None:
                continue
            key, fmt = parsed
            tag = f"{label}=non-integer({fmt})" if fmt else f"{label}=non-integer"
            if key[1]:
                exact.setdefault(key, set()).add(tag)
            else:
                any_stage.setdefault((key[0], key[2], key[3]), set()).add(tag)
    return exact, any_stage


def merge(
    sources: Iterable[tuple[str, list[dict[str, Any]]]],
    non_integer_slots: Iterable[tuple[str, list[dict[str, Any]]]] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """The deduplicated hints and one warning line per conflicting slot (uint vs sint or non-integer)."""
    non_int_exact, non_int_any_stage = _index_non_integer_slots(non_integer_slots)
    merged: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    seen_in: dict[tuple[str, str, int, int], str] = {}
    conflicts: dict[tuple[str, str, int, int], set[str]] = {}
    for label, hints in sources:
        for i, hint in enumerate(hints):
            key = _hint_key(hint, f"{label}: hints[{i}]")
            st = hint.get("sample_type")
            if st not in SAMPLE_TYPES:
                continue
            non_int_tags = non_int_exact.get(key) or non_int_any_stage.get((key[0], key[2], key[3]))
            if non_int_tags:
                conflicts.setdefault(key, set(non_int_tags)).add(f"{label}={st}")
                if key in merged:
                    conflicts[key].add(f"{seen_in[key]}={merged[key]['sample_type']}")
                    del merged[key]
                continue
            if key in conflicts:
                conflicts[key].add(f"{label}={st}")
                continue
            prev = merged.get(key)
            if prev is None:
                merged[key] = {"hash": key[0], "stage": key[1], "group": key[2], "binding": key[3],
                               "sample_type": st, "format": hint.get("format", "")}
                seen_in[key] = label
            elif prev["sample_type"] != st:
                conflicts[key] = {f"{seen_in[key]}={prev['sample_type']}", f"{label}={st}"}
                del merged[key]
    warnings = [f"conflict {k[0]} {k[1]} group {k[2]} binding {k[3]}: {', '.join(sorted(v))} (skipped)"
                for k, v in conflicts.items()]
    return list(merged.values()), warnings


def load_texture_slots(path: Path) -> dict[str, set[tuple[int, int]]]:
    """`hash -> {(group, binding)}` of the texture bindings in a stage reflection sidecar."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise HintsError(f"{path}: {err}") from err
    stages = doc.get("stages") if isinstance(doc, dict) else None
    if not isinstance(stages, dict):
        raise HintsError(f'{path}: expected a stage reflection sidecar ({{"stages": {{...}}}})')
    return {
        "0x" + h.removeprefix("0x").lower(): {
            (b["group"], b["binding"]) for b in s.get("bindings", []) if b.get("kind") == "texture"
        }
        for h, s in stages.items()
        if isinstance(s, dict)
    }


def rebind(hints: list[dict[str, Any]], slots: dict[str, set[tuple[int, int]]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The hints moved onto the pack's texture bindings (see the module doc) and a count per outcome."""
    out: list[dict[str, Any]] = []
    counts = {"kept": 0, "shifted": 0, "dropped": 0, "unknown_stage": 0}
    for h in hints:
        tex = slots.get(h["hash"])
        if tex is None:
            counts["unknown_stage"] += 1
            out.append(h)
        elif (h["group"], h["binding"]) in tex:
            counts["kept"] += 1
            out.append(h)
        elif h["stage"] == "fragment" and h["group"] == 0 and (0, h["binding"] + FRAGMENT_GROUP0_BASE) in tex:
            counts["shifted"] += 1
            out.append({**h, "binding": h["binding"] + FRAGMENT_GROUP0_BASE})
        else:
            counts["dropped"] += 1
    return out, counts


def rebind_non_integer_slots(
    entries: list[dict[str, Any]],
    slots: dict[str, set[tuple[int, int]]],
) -> list[dict[str, Any]]:
    """Apply the same fragment group-0 binding shift as `rebind` to non-integer slot records."""
    out: list[dict[str, Any]] = []
    for i, entry in enumerate(entries):
        parsed = _extract_non_integer_slot(entry, f"nonIntegerSlots[{i}]", lenient=False)
        if parsed is None:
            continue
        (norm_hash, stage, group, binding), fmt = parsed
        tex = slots.get(norm_hash)
        if tex is None or (group, binding) in tex:
            out.append({"hash": norm_hash, "stage": stage, "group": group, "binding": binding, "format": fmt})
        elif stage in ("fragment", "") and group == 0 and (0, binding + FRAGMENT_GROUP0_BASE) in tex:
            out.append({
                "hash": norm_hash,
                "stage": stage,
                "group": 0,
                "binding": binding + FRAGMENT_GROUP0_BASE,
                "format": fmt,
            })
    return out


def resolve(arg: str) -> Path | None:
    p = Path(arg)
    if p.is_dir():
        f = p / HINTS_NAME
        return f if f.is_file() else None
    if p.is_file():
        return p
    raise HintsError(f"{arg}: not found")


def dumps(hints: list[dict[str, Any]]) -> str:
    """The layout the native executor writes (one hint per line)."""
    if not hints:
        return '{"version": 1, "hints": []}\n'
    rows = ",\n".join("  " + json.dumps(h) for h in hints)
    return '{"version": 1, "hints": [\n' + rows + "\n]}\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inputs", nargs="+", help=f"run directories (their {HINTS_NAME}) or hints files")
    ap.add_argument("-o", "--out", required=True, help="merged hints file to write")
    ap.add_argument("--reflect", help="the pack's .reflect.json: move/drop hints that miss its texture bindings")
    ap.add_argument(
        "--non-integer-slots",
        action="append",
        default=[],
        help="JSON file with observed non-integer texture slots to demote from merged hints (repeatable)",
    )
    ap.add_argument(
        "--demote-from-mismatches",
        action="append",
        default=[],
        help="boot-report.json, mismatch JSON, or run directory whose non-integer mismatches demote conflicting hints (repeatable)",
    )
    args = ap.parse_args(argv)
    counts = None
    sources = []
    non_int_sources: list[tuple[str, list[dict[str, Any]]]] = []
    try:
        for arg in args.inputs:
            path = resolve(arg)
            if path is None:
                print(f"note: {arg}: no {HINTS_NAME} (no hints recorded), skipped", file=sys.stderr)
                continue
            hints_list, doc_non_int = load_hint_document(path)
            sources.append((str(path), hints_list))
            if doc_non_int:
                non_int_sources.append((str(path), doc_non_int))
        if not sources:
            raise HintsError(f"no input had a {HINTS_NAME}")
        for ni_arg in args.non_integer_slots:
            ni_path = Path(ni_arg)
            non_int_sources.append((str(ni_path), load_non_integer_slots(ni_path)))
        for mm_arg in args.demote_from_mismatches:
            mm_path = Path(mm_arg)
            non_int_sources.append((str(mm_path), load_mismatches_as_non_integer_slots(mm_path)))
        hints, warnings = merge(sources, non_integer_slots=non_int_sources)
        if args.reflect:
            tex_slots = load_texture_slots(Path(args.reflect))
            hints, counts = rebind(hints, tex_slots)
            rebound_non_int = [
                (label, rebind_non_integer_slots(items, tex_slots))
                for label, items in non_int_sources
            ]
            hints, more = merge([("rebound", hints)], non_integer_slots=rebound_non_int)
            warnings += more
    except HintsError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)
    Path(args.out).write_text(dumps(hints), encoding="utf-8")
    total = sum(len(h) for _, h in sources)
    print(f"{len(hints)} hints from {len(sources)} file(s) ({total} read, {len(warnings)} conflicting slot(s) skipped)"
          f" -> {args.out}")
    if counts is not None:
        print("reflect: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
