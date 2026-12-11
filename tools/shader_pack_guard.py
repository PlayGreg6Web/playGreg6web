#!/usr/bin/env python3
"""Shader-pack staging and post-boot verification for `run_browser_boot.py`.

The runtime only asks for `splash.wgsl.pack` (then the bundled `fallback.wgsl.pack`). A `--shader-pack`
with any other file name, staged or served in place under that name, therefore lost silently to the
bundled pack while the run still reported `ok`. This module closes that gap:

* The loader asks `serve_local.py` (`/api/status` `preferredShaderPackUrl`) where the pack lives; the server
  maps `/shaders/<name>` to the `--shaders` directory whatever `--web-dir` is (full web tree or built dist).
  So the one place that matters is `<serving dir>/splash.wgsl.pack`, i.e. `/shaders/splash.wgsl.pack`;
  `check_server_status` verifies the server reports exactly that URL before Chrome is launched.
* `plan_staging` stages the given pack as `splash.wgsl.pack` (with its sidecars renamed to match); only a
  pack already named so may be served in place. A WGPK v2 pack streamed over HTTP Range (low-RAM / v2
  streaming mode) keeps its own name instead: the server reports `/shaders/<name>` and the loader streams
  from exactly that URL, so `served_name` is the pack's own name there. `verify_staged` checks, by file size, that the file the
  loader will fetch is the given pack. `read_pack_identity` fails fast on a missing/non-WGPK pack.
* `evaluate_run` checks the finished run: the loaded pack (file name from the probe URLs / pack-load
  console lines, entry count and byte size from the probe's `shaderPackStats`) must match the given
  pack's WGPK header, else status `pack_mismatch`; a smoke demo in a run that did not ask for one is
  status `smoke_demo`. A run with a given pack whose probe shows no real-pack draw (or whose captured
  canvas frames are all black) is status `pack_no_draws`. All three are never `ok`. Counts in console prose or `key=<n>` fields (GPU stall
  lines: `frame=`, `shaders=`, `wgslBytes=`) are never read as pack counts.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit

CANONICAL_PACK_NAME = "splash.wgsl.pack"
SERVED_URL_PREFIX = "/shaders/"
PACK_SUFFIX = ".wgsl.pack"
WGPK_MAGIC = b"WGPK"
WGPK_HEADER_BYTES = 16
SIDECAR_KINDS = {
    ".reflect.json": "stage_reflection",
    ".reflect.bin": "stage_reflection_bin",
    ".interstage.json": "stage_interstage",
    ".stamp.json": "shader_stamp",
    ".prewarm.pg6w": "pipeline_prewarm",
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
STATUS_NO_DRAWS = "pack_no_draws"
GUARD_STATUSES = (STATUS_PACK_MISMATCH, STATUS_SMOKE_DEMO, STATUS_NO_DRAWS)

_PACK_NAME_RE = re.compile(r"([A-Za-z0-9_.\-]+\.wgsl\.pack)\b", re.IGNORECASE)
_PACK_LOAD_LINE_RE = re.compile(r"load|fetch|using|preferred|served|GET /", re.IGNORECASE)
_PACK_MISS_LINE_RE = re.compile(r"\b404\b|not found|failed|error", re.IGNORECASE)
_SMOKE_LOG_RE = re.compile(r"running_smoke|Starting WebGPU smoke demo", re.IGNORECASE)
_PACK_STATS_KEY = "shaderPackStats"  # wgsl_pack_loader getStats() as the loader telemetry carries it
_URL_KEYS = ("preferredShaderPackUrl", "shaderPackUrl")


class PackGuardError(Exception):
    """A given shader pack cannot be staged or is not a usable WGPK pack."""


@dataclass(frozen=True)
class PackIdentity:
    name: str  # the file the user gave
    bytes: int
    entries: int
    served_name: str = CANONICAL_PACK_NAME  # the file name the page is told to load

    @property
    def served_url(self) -> str:
        """The URL path the page fetches the pack from (`serve_local.py` maps it to the `--shaders` dir)."""
        return SERVED_URL_PREFIX + self.served_name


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


def verify_staged(serving_dir: Path, pack: Path, served_name: str = CANONICAL_PACK_NAME) -> None:
    """The file the loader fetches (`served_name` in `serving_dir`) must be the given pack: same size."""
    served = serving_dir / served_name
    try:
        want = pack.stat().st_size
        got = served.stat().st_size
    except OSError as exc:
        raise PackGuardError(f"shader pack not staged: no {served_name} in the served directory") from exc
    if got != want:
        raise PackGuardError(f"staged {served_name} is {got} bytes, the given pack {pack.name} is {want} bytes")


def _url_path(url: str) -> str:
    return urlsplit(url).path


def check_server_status(expected: PackIdentity, api_status: Mapping[str, Any] | None) -> None:
    """`/api/status` of the server must point the loader at the staged pack's URL, nowhere else."""
    got = (api_status or {}).get("preferredShaderPackUrl")
    if not isinstance(got, str) or _url_path(got).lower() != expected.served_url.lower():
        raise PackGuardError(
            f"server would serve shader pack {got!r}, not the staged {expected.served_url} "
            f"(given pack {expected.name}); the page would load a different pack"
        )


def checked_server_wait(wait_fn: Any, expected: PackIdentity | None, error_cls: type[Exception] = PackGuardError) -> Any:
    """Wrap `wait_for_server_ready`: fail before Chrome starts when the server's pack URL is not the staged one."""
    if expected is None:
        return wait_fn

    def wait(*args: Any, **kwargs: Any) -> Any:
        ready = wait_fn(*args, **kwargs)
        try:
            check_server_status(expected, ready.get("api_status") if isinstance(ready, Mapping) else None)
        except PackGuardError as exc:
            raise error_cls(str(exc)) from exc
        return ready

    return wait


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


def plan_staging(
    pack: Path | None, stage_dir: Path, *, in_place: bool = False, served_name: str = CANONICAL_PACK_NAME
) -> list[dict[str, str]]:
    """Plan serving `pack`: staged as `served_name` with renamed sidecars, or in place under its own name.

    The first entry is always the pack; its `name` is the file name the page will be told to load.
    """
    if pack is None:
        return []
    target_dir = pack.parent if in_place else stage_dir
    method = "in_place" if in_place else "hardlink_or_copy"

    def entry(kind: str, src: Path, staged_name: str) -> dict[str, str]:
        name = src.name if in_place else staged_name
        return {"kind": kind, "src": str(src), "dst": str(target_dir / name), "name": name, "method": method}

    entries = [entry("shader_pack", pack, served_name)]
    for suffix, kind in SIDECAR_KINDS.items():
        src = _sidecar_source(pack, suffix)
        if src is not None:
            entries.append(entry(kind, src, served_name + suffix))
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
        non_black_frames=getattr(session, "non_black_canvas_frames", None),
        captured_frames=len(getattr(session, "captured_frames", None) or ()),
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


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def collect_observed(console_lines: Sequence[str] | None, probe: Mapping[str, Any] | None) -> dict[str, Any]:
    """Loaded pack names (probe URLs, pack-load console lines) and the probe's `shaderPackStats` counts.

    `entries` holds (count, exact) pairs: `staticShaderCount` (or `shaderCount` with `dynamicCount` 0) is the
    pack's own entry count; a plain `shaderCount` also counts runtime-added dynamic shaders, so it is only
    a lower bound for the header's entry count.
    """
    names: set[str] = set()
    paths: set[str] = set()
    entries: set[tuple[int, bool]] = set()
    sizes: set[int] = set()
    pack_count = 1
    draws: int | None = None
    for key, value in _walk(probe or {}):
        if key in _URL_KEYS and isinstance(value, str):
            names.update(m.lower() for m in _PACK_NAME_RE.findall(value))
            if _PACK_NAME_RE.search(value):
                paths.add(_url_path(value).lower())
        elif key == "realPackDrawCount" and _int(value) is not None:
            draws = max(draws or 0, _int(value) or 0)
        elif key == _PACK_STATS_KEY and isinstance(value, Mapping):
            pack_count = max(pack_count, _int(value.get("packCount")) or 1)
            static = _int(value.get("staticShaderCount"))
            total = _int(value.get("shaderCount"))
            if static:
                entries.add((static, True))
            elif total:
                entries.add((total, _int(value.get("dynamicCount")) == 0))
            size = _int(value.get("totalPackBytes"))
            if size and value.get("mode", "buffer") == "buffer":
                sizes.add(size)
    for line in console_lines or ():
        if _PACK_LOAD_LINE_RE.search(line) and not _PACK_MISS_LINE_RE.search(line):
            names.update(m.lower() for m in _PACK_NAME_RE.findall(line))
    return {"names": names, "paths": paths, "entries": entries, "bytes": sizes, "pack_count": pack_count, "real_draws": draws}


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
    non_black_frames: int | None = None,
    captured_frames: int = 0,
) -> GuardResult:
    """Classify a finished run: `smoke_demo`, `pack_mismatch`, `pack_no_draws`, or leave the status alone."""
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
    other_paths = sorted(p for p in seen["paths"] if p != expected.served_url.lower())
    if other_paths:
        problems.append(f"loaded pack URL {', '.join(other_paths)} instead of staged {expected.served_url}")
    if seen["pack_count"] <= 1:
        wrong = sorted(n for n, exact in seen["entries"] if n < expected.entries or (exact and n != expected.entries))
        if wrong:
            problems.append(f"loaded entry count {wrong} != given pack header {expected.entries}")
        if seen["bytes"] and expected.bytes not in seen["bytes"]:
            problems.append(f"pack size {sorted(seen['bytes'])} != given pack {expected.bytes} bytes")
    if problems:
        return GuardResult(
            STATUS_PACK_MISMATCH,
            f"given pack {expected.name} ({expected.entries} entries, {expected.bytes} bytes) not in use: "
            + "; ".join(problems),
            "verified",
        )
    black = non_black_frames == 0 and captured_frames > 0
    if not smoke_requested and (seen["real_draws"] == 0 or black):  # the smoke demo never draws from the pack
        why = "the probe counted 0 real-pack draws" if seen["real_draws"] == 0 else f"all {captured_frames} captured canvas frames are black"
        return GuardResult(
            STATUS_NO_DRAWS,
            f"given pack {expected.name} was loaded but never drawn: {why} (black screen)",
            "verified",
        )
    if served in seen["names"] or seen["entries"] or seen["bytes"]:
        return GuardResult(None, f"given pack {expected.name} confirmed in use", "verified")
    return GuardResult(None, f"given pack {expected.name} staged; the log did not identify the loaded pack", "unverified")
