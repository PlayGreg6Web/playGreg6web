#!/usr/bin/env python3
"""Parse Emscripten `.symbols` sidecars and annotate stripped `wasm-function[N]` frames.

Emscripten's `--emit-symbol-map` writes a zero-overhead text sidecar (`runtime.js.symbols`)
containing `<index>:<name>` lines without growing `runtime.wasm` by a single byte. This
module loads that sidecar (if present) and annotates `wasm-function[N]` frames in
`linear_memory.heap_growth` diagnostics as `wasm-function[N:<name>]`, preserving the index.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_DIST_DIR = Path(__file__).resolve().parent.parent / "web" / "dist"
DEFAULT_SYMBOL_MAP_NAMES: tuple[str, ...] = ("runtime.js.symbols", "runtime.wasm.symbols")
DEFAULT_MAX_NAME_LEN = 96
DEFAULT_MAX_FRAME_CHARS = 240
_MAX_CACHE_ENTRIES = 8

_WASM_FUNC_RE = re.compile(r"\bwasm-function\[(\d+)\]")
_CONTROL_WS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_MULTI_SPACE_RE = re.compile(r"\s+")

_CACHE: OrderedDict[tuple[str, int, int, int, bool], dict[int, str]] = OrderedDict()


def clean_symbol_name(raw_name: str, *, max_name_len: int = DEFAULT_MAX_NAME_LEN) -> str:
    """Normalize an Emscripten symbol map entry and bound its display length."""
    if not isinstance(raw_name, str):
        return ""
    name = raw_name.replace("\\ ", " ")
    name = _CONTROL_WS_RE.sub(" ", name)
    name = _MULTI_SPACE_RE.sub(" ", name).strip()
    if not name:
        return ""
    if max_name_len > 0 and len(name) > max_name_len:
        if max_name_len <= 3:
            return name[:max_name_len]
        return name[: max_name_len - 3].rstrip() + "..."
    return name


def _demangle_names(names: Sequence[str]) -> list[str]:
    """Batch-demangle Itanium C++ names via `c++filt` / `llvm-cxxfilt` when installed."""
    if not names or not any(n.startswith(("_Z", "__Z")) for n in names):
        return list(names)
    tool = shutil.which("c++filt") or shutil.which("llvm-cxxfilt")
    if not tool:
        return list(names)
    try:
        proc = subprocess.run(
            [tool], input="\n".join(names) + "\n", text=True, capture_output=True, timeout=5, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return list(names)
    lines = proc.stdout.splitlines() if proc.returncode == 0 else []
    return [out.strip() or orig for orig, out in zip(names, lines)] if len(lines) == len(names) else list(names)


def parse_symbol_map_text(
    text: str, *, max_name_len: int = DEFAULT_MAX_NAME_LEN, demangle: bool = False
) -> dict[int, str]:
    """Parse Emscripten `.symbols` text (`<index>:<name>` per line) into `{int: str}`."""
    if not isinstance(text, str) or not text:
        return {}
    entries: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        idx_str, raw_name = line.split(":", 1)
        idx_str = idx_str.strip()
        if not idx_str.isdigit():
            continue
        name = clean_symbol_name(raw_name, max_name_len=0 if demangle else max_name_len)
        if name:
            entries.append((int(idx_str), name))
    if not entries:
        return {}
    if demangle:
        demangled = _demangle_names([name for _, name in entries])
        return {
            idx: cleaned
            for (idx, _), raw in zip(entries, demangled)
            if (cleaned := clean_symbol_name(raw, max_name_len=max_name_len))
        }
    return dict(entries)


def find_default_symbol_map(search_dirs: Sequence[Path | str] | None = None) -> Path | None:
    """Locate `runtime.js.symbols` or `runtime.wasm.symbols` in `search_dirs` (default `web/dist/`)."""
    dirs = (DEFAULT_DIST_DIR,) if search_dirs is None else tuple(Path(d) for d in search_dirs)
    for directory in dirs:
        for filename in DEFAULT_SYMBOL_MAP_NAMES:
            candidate = directory / filename
            try:
                if candidate.is_file():
                    return candidate
            except OSError:
                continue
    return None


def load_symbol_map(
    path: Path | str | None, *, max_name_len: int = DEFAULT_MAX_NAME_LEN, demangle: bool = False
) -> dict[int, str]:
    """Load an Emscripten `.symbols` file (or dir containing one); returns `{}` if missing."""
    if path is None:
        return {}
    target = Path(path)
    try:
        if target.is_dir():
            found = find_default_symbol_map((target,))
            if found is None:
                return {}
            target = found
        if not target.is_file():
            return {}
        st = target.stat()
        key = (str(target.resolve()), st.st_mtime_ns, st.st_size, max_name_len, demangle)
    except OSError:
        return {}
    if (cached := _CACHE.get(key)) is not None:
        _CACHE.move_to_end(key)
        return dict(cached)
    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    parsed = parse_symbol_map_text(text, max_name_len=max_name_len, demangle=demangle)
    _CACHE[key] = parsed
    while len(_CACHE) > _MAX_CACHE_ENTRIES:
        _CACHE.popitem(last=False)
    return dict(parsed)


def resolve_symbol_map_arg(
    symbol_map: Path | str | Mapping[int, str] | bool | None = None,
    *,
    search_dirs: Sequence[Path | str] | None = None,
    max_name_len: int = DEFAULT_MAX_NAME_LEN,
    demangle: bool = False,
) -> Mapping[int, str]:
    """Resolve an optional symbol-map argument (`None`, `False`, path/dir, or preloaded mapping)."""
    if symbol_map is False:
        return {}
    if isinstance(symbol_map, Mapping):
        return symbol_map
    if isinstance(symbol_map, (Path, str)):
        return load_symbol_map(symbol_map, max_name_len=max_name_len, demangle=demangle)
    if symbol_map is None or symbol_map is True:
        return load_symbol_map(find_default_symbol_map(search_dirs), max_name_len=max_name_len, demangle=demangle)
    return {}


def resolve_wasm_frames(
    stack_str: str,
    symbols_map: Mapping[int, str] | None,
    *,
    max_name_len: int = DEFAULT_MAX_NAME_LEN,
) -> str:
    """Replace `wasm-function[N]` with `wasm-function[N:<name>]` while preserving indices."""
    if not isinstance(stack_str, str) or not stack_str or not symbols_map:
        return stack_str if isinstance(stack_str, str) else ""
    if "wasm-function[" not in stack_str:
        return stack_str

    def _replace(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        raw = symbols_map.get(idx)
        if not raw:
            return match.group(0)
        name = clean_symbol_name(raw, max_name_len=max_name_len)
        return f"wasm-function[{idx}:{name}]" if name else match.group(0)

    return _WASM_FUNC_RE.sub(_replace, stack_str)


def _format_mb(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return "0.0MB"
    return f"{int(value) / (1024 * 1024):.1f}MB"


def format_linear_memory_extra_lines(
    lm: Mapping[str, Any],
    *,
    symbol_map: Path | str | Mapping[int, str] | bool | None = None,
    max_sites: int = 8,
    max_frame_chars: int = DEFAULT_MAX_FRAME_CHARS,
    search_dirs: Sequence[Path | str] | None = None,
) -> list[str]:
    """Format `host_owners` and optionally symbol-resolved `heap_growth` digest lines."""
    lines: list[str] = []
    host_owners = lm.get("host_owners")
    if isinstance(host_owners, Mapping):
        ranked = [
            (str(k), int(v))
            for k, v in host_owners.items()
            if isinstance(k, str) and not isinstance(v, bool) and isinstance(v, int) and v > 0
        ]
        if ranked:
            ranked.sort(key=lambda kv: (-kv[1], kv[0]))
            parts = ", ".join(f"{k}={_format_mb(v)}" for k, v in ranked)
            lines.append(f"  linear_memory host_owners: {parts}")

    raw_growth = lm.get("heap_growth")
    entries = [g for g in (raw_growth or [])[:max_sites] if isinstance(g, Mapping)]
    if not entries:
        return lines

    needs_symbols = any("wasm-function[" in str(g.get("frames", "")) for g in entries)
    resolved_map: Mapping[int, str] = (
        resolve_symbol_map_arg(symbol_map, search_dirs=search_dirs) if needs_symbols else {}
    )
    for g in entries:
        frames = str(g.get("frames", ""))
        if resolved_map:
            frames = resolve_wasm_frames(frames, resolved_map)
        lines.append(
            f"  linear_memory heap_growth: {_format_mb(g.get('bytes'))} "
            f"in {g.get('calls', 0)} grows: {frames[:max_frame_chars]}"
        )
    return lines
