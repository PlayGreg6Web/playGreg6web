#!/usr/bin/env python3
"""Shader-pack staging and post-boot verification for `run_browser_boot.py`.

The server hands the page `splash.wgsl.pack` first, then `fallback.wgsl.pack`, then the first
`*.wgsl.pack` in sorted order. A `--shader-pack` with any other file name therefore lost silently to
the bundled pack while the run still reported `ok`. This module closes that gap:

* `plan_staging` stages the given pack under the canonical name (with its sidecars renamed to match), or
  serves it in place only when the server would discover that very file; `read_pack_identity` fails fast
  on a missing/non-WGPK pack.
* `evaluate_run` checks the finished run: the loaded pack (name, entry count, byte size, as far as the
  console/probe expose them) must match the given pack, else status `pack_mismatch`; a smoke demo in a
  run that did not ask for one is status `smoke_demo`. Both are never `ok`.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

CANONICAL_PACK_NAME = "splash.wgsl.pack"
PACK_SUFFIX = ".wgsl.pack"
WGPK_MAGIC = b"WGPK"
WGPK_HEADER_BYTES = 16
SIDECAR_KINDS = {
    ".reflect.json": "stage_reflection",
    ".interstage.json": "stage_interstage",
    ".stamp.json": "shader_stamp",
    ".prewarm.pg6w": "pack_sidecar",
    ".wgslmeta.json": "pack_sidecar",
    ".hdr": "pack_sidecar",
}
COMPANION_KINDS = {
    "reflection-manifest.json": "reflection_manifest",
    "README": "pack_readme",
    "README.md": "pack_readme",
    "README.txt": "pack_readme",
}

STATUS_PACK_MISMATCH = "pack_mismatch"
STATUS_SMOKE_DEMO = "smoke_demo"
GUARD_STATUSES = (STATUS_PACK_MISMATCH, STATUS_SMOKE_DEMO)

_PACK_NAME_RE = re.compile(r"([A-Za-z0-9_.\-]+\.wgsl\.pack)\b", re.IGNORECASE)
_PACK_LOG_LINE_RE = re.compile(r"wgsl|wgpk|shader\s*pack", re.IGNORECASE)
_PACK_LOAD_LINE_RE = re.compile(r"load|fetch|using|preferred|served|GET /", re.IGNORECASE)
# A count in prose ("99 shaders"), not a `key=<n> shaders=...` field such as the worker's GPU stall lines.
_LOG_ENTRIES_RE = re.compile(r"(?<![=\w])(\d+)\s+(?:shaders?|entries|entry)\b(?!\s*=)", re.IGNORECASE)
_LOG_BYTES_RE = re.compile(r"(?<![=\w])(\d+)\s+bytes\b(?!\s*=)", re.IGNORECASE)
_SMOKE_LOG_RE = re.compile(r"running_smoke|Starting WebGPU smoke demo", re.IGNORECASE)
_ENTRY_KEYS = ("shaderCount", "shaderPackShaders", "entryCount")
_BYTE_KEYS = ("totalPackBytes",)
_URL_KEYS = ("preferredShaderPackUrl", "shaderPackUrl")


class PackGuardError(Exception):
    """A given shader pack cannot be staged or is not a usable WGPK pack."""


@dataclass(frozen=True)
class PackIdentity:
    name: str  # the file the user gave
    bytes: int
    entries: int
    served_name: str = CANONICAL_PACK_NAME  # the file name the page is told to load


@dataclass(frozen=True)
class GuardResult:
    status: str | None  # None => the run status is left alone
    detail: str
    verified: str  # "verified" | "unverified" | "not_applicable"

    def banner(self) -> str:
        return f"!!! {(self.status or 'ok').upper()}: {self.detail}"


def read_pack_identity(pack: Path, served_name: str = CANONICAL_PACK_NAME) -> PackIdentity:
    """Size and entry count of a WGPK pack (v1 and v2 both keep the entry count u32 at offset 8)."""
    try:
        size = pack.stat().st_size
        with pack.open("rb") as fh:
            head = fh.read(WGPK_HEADER_BYTES)
    except OSError as exc:
        raise PackGuardError(f"shader pack unreadable: {pack.name} ({exc.__class__.__name__})") from exc
    if len(head) < WGPK_HEADER_BYTES or head[:4] != WGPK_MAGIC:
        raise PackGuardError(f"shader pack is not a WGPK pack (bad magic/short header): {pack.name}")
    return PackIdentity(pack.name, size, struct.unpack_from("<I", head, 8)[0], served_name)


def _sidecar_source(pack: Path, suffix: str) -> Path | None:
    stem = pack.name[: -len(PACK_SUFFIX)] if pack.name.lower().endswith(PACK_SUFFIX) else pack.stem
    for candidate in (
        pack.with_name(pack.name + suffix),
        pack.with_suffix(suffix),
        pack.with_name(stem + suffix),
    ):
        if candidate.is_file():
            return candidate
    return None


def plan_staging(pack: Path | None, stage_dir: Path, *, in_place: bool = False) -> list[dict[str, str]]:
    """Plan serving `pack`: staged as `splash.wgsl.pack` with renamed sidecars, or in place under its own name.

    The first entry is always the pack; its `name` is the file name the page will be told to load.
    """
    if pack is None:
        return []
    target_dir = pack.parent if in_place else stage_dir
    method = "in_place" if in_place else "hardlink_or_copy"

    def entry(kind: str, src: Path, staged_name: str) -> dict[str, str]:
        name = src.name if in_place else staged_name
        return {"kind": kind, "src": str(src), "dst": str(target_dir / name), "name": name, "method": method}

    entries = [entry("shader_pack", pack, CANONICAL_PACK_NAME)]
    for suffix, kind in SIDECAR_KINDS.items():
        src = _sidecar_source(pack, suffix)
        if src is not None:
            entries.append(entry(kind, src, CANONICAL_PACK_NAME + suffix))
    for companion, kind in COMPANION_KINDS.items():
        src = pack.parent / companion
        if src.is_file():
            entries.append(entry(kind, src, companion))
    return entries


def guard_session(session: Any, expected: PackIdentity | None, smoke_requested: bool) -> GuardResult:
    """Run `evaluate_run` on a finished session and downgrade an `ok` status to the guard status."""
    result = evaluate_run(
        expected=expected,
        console_lines=session.console_lines,
        probe=session.final_probe,
        smoke_requested=smoke_requested,
    )
    if result.status is not None and session.status == "ok":
        session.status = result.status
        session.ok = False
        session.exit_code = 1
        session.message = f"{result.status}: {result.detail}"
    return result


def _walk(node: Any, depth: int = 0):
    if depth > 12:
        return
    if isinstance(node, Mapping):
        for key, value in node.items():
            yield str(key), value
            yield from _walk(value, depth + 1)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from _walk(value, depth + 1)


def collect_observed(console_lines: Sequence[str] | None, probe: Mapping[str, Any] | None) -> dict[str, Any]:
    """Pack names / entry counts / byte sizes the page reported, from the probe and console log."""
    names: set[str] = set()
    entries: set[int] = set()
    sizes: set[int] = set()
    pack_count = 1
    for key, value in _walk(probe or {}):
        if isinstance(value, bool):
            continue
        if isinstance(value, str):
            if key in _URL_KEYS:
                names.update(m.lower() for m in _PACK_NAME_RE.findall(value))
        elif isinstance(value, int) and value > 0:
            if key in _ENTRY_KEYS:
                entries.add(value)
            elif key in _BYTE_KEYS:
                sizes.add(value)
            elif key == "packCount":
                pack_count = max(pack_count, value)
    for line in console_lines or ():
        if _PACK_LOAD_LINE_RE.search(line):
            names.update(m.lower() for m in _PACK_NAME_RE.findall(line))
        if _PACK_LOG_LINE_RE.search(line):
            entries.update(int(v) for v in _LOG_ENTRIES_RE.findall(line) if int(v) > 0)
            sizes.update(int(v) for v in _LOG_BYTES_RE.findall(line) if int(v) > 0)
    return {"names": names, "entries": entries, "bytes": sizes, "pack_count": pack_count}


def is_smoke_demo(console_lines: Sequence[str] | None, probe: Mapping[str, Any] | None) -> bool:
    boot = (probe or {}).get("bootState")
    if isinstance(boot, Mapping) and (boot.get("bootMode") == "smoke-demo" or boot.get("sessionState") == "running_smoke"):
        return True
    return any(_SMOKE_LOG_RE.search(line) for line in console_lines or ())


def evaluate_run(
    *,
    expected: PackIdentity | None,
    console_lines: Sequence[str] | None,
    probe: Mapping[str, Any] | None,
    smoke_requested: bool,
) -> GuardResult:
    """Classify a finished run: `smoke_demo`, `pack_mismatch`, or leave the status alone."""
    if not smoke_requested and is_smoke_demo(console_lines, probe):
        return GuardResult(
            STATUS_SMOKE_DEMO,
            "the smoke demo ran instead of the game (wrong or empty --boot-dir / missing boot assets?)",
            "unverified" if expected is not None else "not_applicable",
        )
    if expected is None:
        return GuardResult(None, "", "not_applicable")
    seen = collect_observed(console_lines, probe)
    problems: list[str] = []
    served = expected.served_name.lower()
    other_names = sorted(n for n in seen["names"] if n != served)
    if other_names:
        problems.append(f"loaded pack file(s) {', '.join(other_names)} instead of served {expected.served_name}")
    if seen["pack_count"] <= 1:
        if seen["entries"] and expected.entries not in seen["entries"]:
            problems.append(f"entry count {sorted(seen['entries'])} != given pack {expected.entries}")
        if seen["bytes"] and expected.bytes not in seen["bytes"]:
            problems.append(f"pack size {sorted(seen['bytes'])} != given pack {expected.bytes} bytes")
    if problems:
        return GuardResult(
            STATUS_PACK_MISMATCH,
            f"given pack {expected.name} ({expected.entries} entries, {expected.bytes} bytes) not in use: "
            + "; ".join(problems),
            "verified",
        )
    if served in seen["names"] or seen["entries"] or seen["bytes"]:
        return GuardResult(None, f"given pack {expected.name} confirmed in use", "verified")
    return GuardResult(None, f"given pack {expected.name} staged; the log did not identify the loaded pack", "unverified")
