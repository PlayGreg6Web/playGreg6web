"""Sanitization helpers, Emscripten toolchain discovery, subprocess runner, and runtime libs."""

from __future__ import annotations

import inspect
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Mapping, Sequence

_TOOLS_DIR = str(Path(__file__).resolve().parent.parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
import build_yield  # noqa: E402
import emsdk_locator  # noqa: E402

from .constants import (
    CommandRunner,
    DEFAULT_RUNTIME_LIB_REL,
    DEFAULT_SPLIT_NODE_MAX_OLD_SPACE_MB,
    EMSDK_UPSTREAM_REL,
    RESPONSE_FILE_NAME,
    RUNTIME_JS,
    RUNTIME_WASM,
    WhichFn,
    _EMAR_NAMES,
    _EMCC_NAMES,
    _EMXX_NAMES,
    _LLVM_NM_NAMES,
    _NODE_MAX_OLD_SPACE_RE,
    _POSIX_PATH_RE,
    _UNC_PATH_RE,
    _WINDOWS_PATH_RE,
)
from .models import (
    CommandResult,
    Toolchain,
    _first_existing,
)
from .options import (
    parse_node_max_old_space_mb,
    parse_split_modules,
)


def _current_usernames() -> list[str]:
    names: list[str] = []
    for candidate in (
        os.environ.get("USERNAME", ""),
        os.environ.get("USER", ""),
        os.environ.get("LOGNAME", ""),
    ):
        cleaned = candidate.strip()
        if len(cleaned) >= 3 and cleaned not in names:
            names.append(cleaned)
    try:
        home_name = Path.home().name.strip()
        if len(home_name) >= 3 and home_name not in names:
            names.append(home_name)
    except (OSError, RuntimeError):
        pass
    return names

def sanitize_text(text: str) -> str:
    """Replace host paths and usernames in a free-form string."""
    sanitized = _WINDOWS_PATH_RE.sub("<path>", text)
    sanitized = _UNC_PATH_RE.sub("<path>", sanitized)
    sanitized = _POSIX_PATH_RE.sub("<path>", sanitized)
    for username in _current_usernames():
        pattern = re.compile(
            rf"(?<![A-Za-z0-9_]){re.escape(username)}(?![A-Za-z0-9_])",
            re.IGNORECASE,
        )
        sanitized = pattern.sub("<user>", sanitized)
    return sanitized

def sanitize_argv(argv: Sequence[str]) -> list[str]:
    """Keep flag tokens; replace filesystem operands with basenames / labels."""
    out: list[str] = []
    skip_next_as_file = False
    file_flags = {
        "-o",
        "-I",
        "--cache-dir",
        "--out-dir",
        "--runtime-lib",
        "--guest-boot-entry",
    }
    for idx, token in enumerate(argv):
        if skip_next_as_file:
            out.append(_sanitize_fs_token(token))
            skip_next_as_file = False
            continue
        if token in file_flags:
            out.append(token)
            skip_next_as_file = True
            continue
        if idx == 0:
            out.append(_tool_label(token))
            continue
        if token.startswith("-"):
            out.append(token)
            continue
        out.append(_sanitize_fs_token(token))
    return out

def _tool_label(token: str) -> str:
    normalized = token.replace("\\", "/")
    basename = normalized.rsplit("/", 1)[-1]
    name = basename.lower()
    if name.startswith("em++") or name.startswith("emxx"):
        return "em++"
    if name.startswith("emcc"):
        return "emcc"
    if name.startswith("emar"):
        return "emar"
    if name.startswith("llvm-nm"):
        return "llvm-nm"
    if name.startswith("python"):
        return "python"
    stem = Path(basename).stem
    return stem or "tool"

def _sanitize_fs_token(token: str) -> str:
    rsp_prefix = token.startswith("@")
    body = token[1:] if rsp_prefix else token
    normalized = body.replace("\\", "/")
    name = normalized.rsplit("/", 1)[-1]
    if name in {RUNTIME_JS, RUNTIME_WASM, "libplaygta6_core.a", RESPONSE_FILE_NAME}:
        return f"@{name}" if rsp_prefix else name
    suffix = Path(name).suffix.lower()
    if suffix in {".o", ".a", ".ll", ".c", ".cc", ".cpp", ".cxx", ".js", ".wasm", ".h", ".rsp"}:
        return f"@{name}" if rsp_prefix else name
    drive = len(body) >= 2 and body[1] == ":"
    if suffix or "/" in normalized or drive:
        label = name or "<path>"
        return f"@{label}" if rsp_prefix else label
    return token

def posix_rel(path: Path, root: Path) -> str:
    try:
        rel = path.resolve().relative_to(root.resolve())
        return rel.as_posix()
    except ValueError:
        return path.name

def discover_emscripten(
    *,
    repo_root: Path,
    env: Mapping[str, str] | None = None,
    which_fn: WhichFn | None = None,
) -> Toolchain:
    """Locate emcc/em++/emar/llvm-nm on PATH, EMSDK, or `work/emsdk/upstream`."""
    env_map = dict(os.environ if env is None else env)
    which = shutil.which if which_fn is None else which_fn

    emcc_path: Path | None = None
    emxx_path: Path | None = None
    emar_path: Path | None = None
    llvm_nm_path: Path | None = None
    origin = "missing"

    which_emcc = which("emcc")
    which_emxx = which("em++") or which("emxx")
    which_emar = which("emar")
    if which_emcc:
        emcc_path = Path(which_emcc)
        origin = "path"
    if which_emxx:
        emxx_path = Path(which_emxx)
        if origin == "missing":
            origin = "path"
    if which_emar:
        emar_path = Path(which_emar)

    search_dirs: list[tuple[str, Path]] = []
    emsdk = (env_map.get("EMSDK") or "").strip()
    if emsdk:
        search_dirs.append(("emsdk", Path(emsdk) / "upstream" / "emscripten"))
    search_dirs.append(("work/emsdk", repo_root / EMSDK_UPSTREAM_REL))
    if not _first_existing(repo_root / EMSDK_UPSTREAM_REL, _EMCC_NAMES):
        picked = emsdk_locator.select_work_emsdk(repo_root)
        if picked is not None:
            search_dirs.append(("work/**/emsdk", picked[0]))
            if which("emcc") is None and not (env_map.get("EMSDK") or "").strip():
                print(emsdk_locator.describe(repo_root, picked), file=sys.stderr)

    for label, directory in search_dirs:
        found_cc = _first_existing(directory, _EMCC_NAMES)
        found_xx = _first_existing(directory, _EMXX_NAMES)
        found_ar = _first_existing(directory, _EMAR_NAMES)
        if emcc_path is None and found_cc is not None:
            emcc_path = found_cc
            origin = label
        if emxx_path is None and found_xx is not None:
            emxx_path = found_xx
            if origin == "missing":
                origin = label
        if emar_path is None and found_ar is not None:
            emar_path = found_ar

    # Prefer llvm-nm from the discovered Emscripten toolchain's sibling LLVM bin/ dir,
    # then EMSDK / work/emsdk upstream/bin, then PATH.
    base_tool = emxx_path or emcc_path
    nm_dirs: list[Path] = []
    if base_tool is not None:
        nm_dirs.append(base_tool.parent.parent / "bin")
        nm_dirs.append(base_tool.parent)
    for _, directory in search_dirs:
        nm_dirs.append(directory.parent / "bin")
    for nm_dir in nm_dirs:
        found_nm = _first_existing(nm_dir, _LLVM_NM_NAMES)
        if found_nm is not None:
            llvm_nm_path = found_nm
            break
    if llvm_nm_path is None:
        which_nm = which("llvm-nm")
        if which_nm:
            llvm_nm_path = Path(which_nm)

    return Toolchain(
        emcc=emcc_path,
        emxx=emxx_path,
        origin=origin,
        emar=emar_path,
        llvm_nm=llvm_nm_path,
    )

def default_run_command(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
) -> CommandResult:
    if not argv:
        return CommandResult(returncode=1, stderr="empty command")
    gate = build_yield.gate()
    try:
        with gate.slot():
            proc = subprocess.run(
                gate.argv(argv),
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                env=dict(env) if env is not None else None,
                check=False,
                **build_yield.popen_kwargs(),
            )
    except OSError as exc:
        return CommandResult(returncode=127, stderr=str(exc))
    return CommandResult(
        returncode=int(proc.returncode),
        stdout=proc.stdout or "",
        stderr=proc.stderr or "",
    )

def _runner_accepts_env(runner: CommandRunner) -> bool:
    try:
        sig = inspect.signature(runner)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == "env" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False

def _invoke_runner(
    runner: CommandRunner,
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
) -> CommandResult:
    if env is not None and _runner_accepts_env(runner):
        return runner(argv, env=env)
    return runner(argv)

def _has_node_max_old_space_size(node_options: str) -> bool:
    return _NODE_MAX_OLD_SPACE_RE.search(node_options) is not None

def _strip_node_max_old_space_size(node_options: str) -> str:
    return _NODE_MAX_OLD_SPACE_RE.sub("", node_options).strip()

def build_link_env(
    base_env: Mapping[str, str] | None,
    *,
    split_modules: int = 1,
    node_max_old_space_mb: int | None = None,
) -> dict[str, str]:
    """Return a copy of `base_env` with `NODE_OPTIONS` scaled for large Emscripten links.

    - When `node_max_old_space_mb` is explicitly set, merges/replaces
      `--max-old-space-size=<N>` into `NODE_OPTIONS` while preserving other flags.
    - Otherwise, when `split_modules > 1` and `NODE_OPTIONS` does not already set
      `--max-old-space-size`, merges `--max-old-space-size=16384` without clobbering
      existing flags.
    - When `split_modules == 1` and `node_max_old_space_mb` is None, leaves
      `NODE_OPTIONS` completely untouched/unset.
    """
    split_count = parse_split_modules(split_modules)
    explicit_mb = parse_node_max_old_space_mb(node_max_old_space_mb)
    env_out = dict(os.environ if base_env is None else base_env)
    existing = env_out.get("NODE_OPTIONS", "")

    if explicit_mb is not None:
        cleaned = _strip_node_max_old_space_size(existing)
        flag = f"--max-old-space-size={explicit_mb}"
        env_out["NODE_OPTIONS"] = f"{cleaned} {flag}" if cleaned else flag
        return env_out

    if split_count > 1 and not _has_node_max_old_space_size(existing):
        flag = f"--max-old-space-size={DEFAULT_SPLIT_NODE_MAX_OLD_SPACE_MB}"
        stripped = existing.strip()
        env_out["NODE_OPTIONS"] = f"{stripped} {flag}" if stripped else flag
    return env_out

def _stat_file_size(path: Path | None) -> int | None:
    """Return file size in bytes if `path` is a regular file, else `None` (single `stat()` syscall)."""
    if path is None:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_size if stat.S_ISREG(st.st_mode) else None

def _resolved_path_key(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return path

def _is_companion_static_lib(path: Path) -> bool:
    """Return True for companion third-party static archives (e.g. `libopus.a`).

    Companion archives do not bundle playgta6 boot objects (`wasm_boot.cpp.o`,
    `main.cpp.o`), so split-module builds must preserve them directly without
    `emar d` filtering or `--whole-archive` wrapping.
    """
    return path.name.lower() == "libopus.a"

def _find_sibling_opus_lib(runtime_lib: Path) -> Path | None:
    """Locate CMake FetchContent `libopus.a` beside a built `libplaygta6_core.a`."""
    parent = runtime_lib.parent
    for candidate in (
        parent / "_deps" / "opus-build" / "libopus.a",
        parent / "libopus.a",
    ):
        if candidate.is_file():
            return candidate
    return None

def resolve_runtime_libs(
    *,
    repo_root: Path,
    runtime_lib: Path | None,
    extra_objects: Sequence[Path],
) -> list[Path]:
    libs: list[Path] = []
    seen: set[Path] = set()

    def _append_unique(path: Path) -> None:
        key = _resolved_path_key(path)
        if key not in seen:
            seen.add(key)
            libs.append(path)

    primary: Path | None = None
    if runtime_lib is not None:
        primary = runtime_lib
    else:
        default_lib = repo_root / DEFAULT_RUNTIME_LIB_REL
        if default_lib.is_file():
            primary = default_lib
        else:
            alt = repo_root / "runtime" / "libplaygta6_core.a"
            if alt.is_file():
                primary = alt

    if primary is not None:
        _append_unique(primary)
        if primary.is_file():
            sibling_opus = _find_sibling_opus_lib(primary)
            if sibling_opus is not None:
                _append_unique(sibling_opus)

    for extra in extra_objects:
        _append_unique(extra)
    return libs

def _object_bytes(path: Path | None) -> int:
    size = _stat_file_size(path)
    return 0 if size is None else size
