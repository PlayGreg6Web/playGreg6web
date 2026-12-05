"""Local browser pipeline warm list file for run_browser_boot.py `--pipeline-warm-list` (#2419).

One file per shader pack holds the pipelines a Chrome run created (web/workers/pipeline_warm_list.js).
Before a run it is staged into the boot dir (served at /boot/) and the page prewarms from it; the run
exports its updated list to the dump endpoint, and after the run that export replaces the file. So the
first run records, later runs replay and extend. A fresh Chrome profile has no OPFS list, which is why
the file lives outside the profile.

The list holds WGSL from the local pack: keep it on local disk next to other run outputs, never commit it.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

STAGED_NAME = "pipeline-warm.pg6w"
STAGED_URL = "/boot/" + STAGED_NAME
EXPORT_NAME = "pipeline-warm.pg6w"


def resolve_list_path(path: Path, shader_pack: Path | None) -> Path:
    """`path` itself, or `<path>/<pack name>.warm.pg6w` when `path` is a directory (one list per pack)."""
    if path.is_dir():
        stem = shader_pack.name if shader_pack is not None else "default"
        return path / f"{stem}.warm.pg6w"
    return path


def stage(list_path: Path, boot_dir: Path | None) -> list[tuple[str, str]]:
    """Copy an existing list into the boot dir; return the page query (replay URL when staged, plus export)."""
    params: list[tuple[str, str]] = []
    staged = boot_dir / STAGED_NAME if boot_dir is not None else None
    if staged is not None:
        if list_path.is_file() and list_path.stat().st_size > 0:
            shutil.copyfile(list_path, staged)
            params.append(("pipelineWarmUrl", STAGED_URL))
        elif staged.exists():
            staged.unlink()  # never replay a list left over from another pack
    params.append(("pipelineWarmExport", "1"))
    return params


def collect(dump_dir: Path, list_path: Path) -> int:
    """Replace `list_path` with the run's exported list. Returns its byte size (0 when the run saved none)."""
    exported = dump_dir / EXPORT_NAME
    if not exported.is_file() or exported.stat().st_size == 0:
        return 0
    list_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = list_path.with_name(list_path.name + ".tmp")
    shutil.copyfile(exported, tmp)
    os.replace(tmp, list_path)
    return list_path.stat().st_size
