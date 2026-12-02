#!/usr/bin/env python3
"""Merge the `sample_type_hints.json` of several runs into one file for `pack-rdna2 --sample-type-hints` (#663).

Each native run records the stage slots that met an integer view on a `texture_*<f32>` slot (the native executor,
runtime/gpu/native_exec/sample_type_hints_model.h); a repacked boot reaches further and records new ones. This keeps
every `(hash, stage, group, binding)` once, in first-seen order. A slot two runs name with different sample types
(uint vs sint) is reported and left out: neither type is safe to declare. Hints with an unknown sample type are
dropped (the translator skips them too).

    python tools/merge_sample_type_hints.py <run dir | hints file> ... -o merged_hints.json

A run directory means its `sample_type_hints.json`; a run without one (no hints recorded) is skipped with a note.
Exit 0 when written (conflicts only warn), 2 on a bad input or when no input had a hints file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

HINTS_NAME = "sample_type_hints.json"
SAMPLE_TYPES = ("uint", "sint")


class HintsError(Exception):
    pass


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
        if not isinstance(v, int) or isinstance(v, bool) or not 0 <= v < 2**32:
            raise HintsError(f"{where}.{k} must be a uint32")
        out.append(v)
    return "0x" + h.removeprefix("0x").lower(), str(hint.get("stage", "")), out[0], out[1]


def load_hints(path: Path) -> list[dict[str, Any]]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise HintsError(f"{path}: {err}") from err
    if not isinstance(doc, dict) or doc.get("version") != 1 or not isinstance(doc.get("hints"), list):
        raise HintsError(f'{path}: expected {{"version": 1, "hints": [...]}}')
    return doc["hints"]


def merge(sources: Iterable[tuple[str, list[dict[str, Any]]]]) -> tuple[list[dict[str, Any]], list[str]]:
    """The deduplicated hints and one warning line per conflicting slot."""
    merged: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    seen_in: dict[tuple[str, str, int, int], str] = {}
    conflicts: dict[tuple[str, str, int, int], set[str]] = {}
    for label, hints in sources:
        for i, hint in enumerate(hints):
            key = _hint_key(hint, f"{label}: hints[{i}]")
            st = hint.get("sample_type")
            if st not in SAMPLE_TYPES:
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
    args = ap.parse_args(argv)
    sources = []
    try:
        for arg in args.inputs:
            path = resolve(arg)
            if path is None:
                print(f"note: {arg}: no {HINTS_NAME} (no hints recorded), skipped", file=sys.stderr)
                continue
            sources.append((str(path), load_hints(path)))
        if not sources:
            raise HintsError(f"no input had a {HINTS_NAME}")
        hints, warnings = merge(sources)
    except HintsError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)
    Path(args.out).write_text(dumps(hints), encoding="utf-8")
    total = sum(len(h) for _, h in sources)
    print(f"{len(hints)} hints from {len(sources)} file(s) ({total} read, {len(warnings)} conflicting slot(s) skipped)"
          f" -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
