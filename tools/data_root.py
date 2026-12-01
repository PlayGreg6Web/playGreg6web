"""One switch for every per-user data location: `PLAYGTA6_DATA_ROOT` (or `--data-root DIR`).

Unset, nothing changes: each location keeps its own default (`%LOCALAPPDATA%/playgta6/<name>` on
Windows, the XDG dirs elsewhere). Set, the locations below live directly under `<root>/` with the same
subfolder names, so a move of the whole `%LOCALAPPDATA%\\playgta6` folder to `<root>` keeps everything
working (`tools/move_data_root.ps1`). The per-location overrides (`PLAYGTA6_OBJ_CACHE`,
`PLAYGTA6_SAVE_DIR`, `PLAYGTA6_PREBUILT_DIR`, `--cache-dir`, `--save-dir`, ...) still win over the root.

    objcache  objcache-lift  objcache-recomp  objcache-targets  native-exec  saves  recordings
    screenshots  dawn-cache  pipeline-warm  keymap.ini  native_window.ini  prebuilt  prebuilt-web  nb-<hash>

The C++ runtime reads the same variable (runtime/os/data_root.h).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import MutableMapping

ENV = "PLAYGTA6_DATA_ROOT"


def data_root(env=None) -> Path | None:
    """The configured root, or None when `PLAYGTA6_DATA_ROOT` is unset or blank."""
    env = os.environ if env is None else env
    raw = (env.get(ENV) or "").strip()
    return Path(raw).expanduser() if raw else None


def data_subdir(name: str, env=None) -> Path | None:
    """`<root>/<name>` when a data root is configured, else None (the caller keeps its own default)."""
    root = data_root(env)
    return root / name if root is not None else None


def add_data_root_arg(parser) -> None:
    parser.add_argument(
        "--data-root", type=Path, default=None, metavar="DIR",
        help=f"keep all per-user data (caches, saves, recordings, ...) under DIR (default ${ENV}; "
        "unset = the per-location defaults). Individual overrides still win.")


def apply_data_root_arg(value: Path | str | None, env: MutableMapping[str, str] | None = None) -> None:
    """Export a `--data-root` value so this process, its helpers and the harness it starts all agree."""
    if value is None or str(value).strip() == "":
        return
    env = os.environ if env is None else env
    env[ENV] = str(Path(value).expanduser().absolute())
