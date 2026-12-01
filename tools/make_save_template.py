#!/usr/bin/env python3
"""Snapshot a save directory the game itself wrote as a template for `run_native_boot.py --preset world-direct`.

    python tools/make_save_template.py --out H:\\pg6-save-template [--run RUN_DIR | --from SAVE_DIR] [--force]

Do one normal run first (`play_native.ps1`, or `run_native_boot.py --play`, through the setup screens and into the
world, then close the window so the title has finished saving). The snapshot is a byte-for-byte copy of that run's
save directory (the XGameSave local store, `<config-id>/local/c-<container>/b-<blob>`, layout in
docs/SAVE_ZIP_FORMAT.md); nothing is edited, added or generated. `world-direct` copies it into a fresh per-run save
directory for every boot, so the template itself is never written to and the Legal / Terms screens are skipped.

Source of the copy: `--from DIR`; else `--run RUN_DIR` (the `--save-dir` in its `command.json`); else the
persistent play save directory (`$PLAYGTA6_SAVE_DIR`, `<data root>/saves`, `%LOCALAPPDATA%/playgta6/saves`). The
template location: `--out DIR`, else `$PLAYGTA6_SAVE_TEMPLATE`. An existing non-empty `--out` is only replaced
with `--force`. Skipped: symlinks and the runtime's `.new-*` crash-recovery temporaries (a run that was killed
mid-save); a source without any container blob is refused. The template is user data: keep it outside git.

Prints one JSON line (source, template, files, bytes, containers, sha256 of the tree). Exit code: 0 done, 2 usage
or source error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_root  # noqa: E402

SAVE_TEMPLATE_ENV = "PLAYGTA6_SAVE_TEMPLATE"
SAVE_DIR_ENV = "PLAYGTA6_SAVE_DIR"
TEMP_PREFIX = ".new-"  # xgamesave_local's crash-recovery directories / files
CHUNK = 1 << 20


class TemplateError(Exception):
    """Usage or source problem (exit code 2)."""


def default_save_root(env: Mapping[str, str]) -> Path:
    """The persistent play save directory (the same choice as run_native_boot.default_save_root)."""
    if env.get(SAVE_DIR_ENV):
        return Path(env[SAVE_DIR_ENV])
    rooted = data_root.data_subdir("saves", env)
    if rooted is not None:
        return rooted
    local = env.get("LOCALAPPDATA")
    return (Path(local) if local else Path.home() / ".local" / "share") / "playgta6" / "saves"


def save_dir_of_run(run_dir: Path) -> Path:
    """The `--save-dir` a run was started with, from its command.json."""
    try:
        command = json.loads((run_dir / "command.json").read_text(encoding="utf-8"))["command"]
    except (OSError, ValueError, KeyError) as exc:
        raise TemplateError(f"{run_dir}: no readable command.json ({exc})") from exc
    if "--save-dir" not in command or command.index("--save-dir") + 1 >= len(command):
        raise TemplateError(f"{run_dir}: the run had no --save-dir (a headless run without one writes to the "
                            "harness' working-directory default); pass --from DIR")
    return Path(command[command.index("--save-dir") + 1])


def _walk(root: Path) -> list[Path]:
    """Regular files below `root` (sorted, relative), without symlinks and `.new-*` temporaries."""
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(TEMP_PREFIX) and not (here / d).is_symlink())
        out += [(here / f).relative_to(root) for f in sorted(filenames)
                if not f.startswith(TEMP_PREFIX) and (here / f).is_file() and not (here / f).is_symlink()]
    return out


def _is_blob(rel: Path) -> bool:
    parts = rel.parts
    return len(parts) == 4 and parts[1] == "local" and parts[2].startswith("c-") and parts[3].startswith("b-")


def summarize(root: Path) -> dict:
    """{files, bytes, containers, sha256}: sha256 covers the sorted relative paths, sizes and file hashes."""
    tree = hashlib.sha256()
    total = 0
    files = _walk(root)
    for rel in files:
        h = hashlib.sha256()
        size = 0
        with (root / rel).open("rb") as fh:
            for chunk in iter(lambda: fh.read(CHUNK), b""):
                h.update(chunk)
                size += len(chunk)
        total += size
        tree.update(f"{rel.as_posix()}\0{size}\0{h.hexdigest()}\n".encode())
    containers = {rel.parts[:3] for rel in files if _is_blob(rel)}
    return {"files": len(files), "bytes": total, "containers": len(containers), "sha256": tree.hexdigest()}


def copy_tree(src: Path, dst: Path) -> None:
    """Copies exactly the files `summarize` counts into `dst` (created; must not hold anything yet)."""
    dst.mkdir(parents=True, exist_ok=True)
    if any(dst.iterdir()):
        raise TemplateError(f"{dst} is not empty")
    for rel in _walk(src):
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / rel, target)
        shutil.copystat(src / rel, target)


def validate_template(path: Path) -> dict:
    """The summary of a usable template (a directory holding at least one container blob)."""
    if not path.is_dir():
        raise TemplateError(f"save template not found: {path} (make one with tools/make_save_template.py)")
    info = summarize(path)
    if not info["containers"]:
        raise TemplateError(f"save template {path} holds no container blob (<config-id>/local/c-*/b-*)")
    return info


def make_template(src: Path, out: Path, force: bool = False) -> dict:
    if not src.is_dir():
        raise TemplateError(f"save directory not found: {src}")
    s, o = src.resolve(), out.resolve()
    if o == s or s in o.parents or o in s.parents:
        raise TemplateError("the source and the template directory must be separate directories")
    info = summarize(src)
    if not info["containers"]:
        raise TemplateError(f"{src} holds no container blob (<config-id>/local/c-*/b-*): run the game through "
                            "the setup screens into the world first, and close it so it has finished saving")
    if out.exists() and any(out.iterdir()) and not force:
        raise TemplateError(f"{out} already exists and is not empty (--force replaces it)")
    staging = out.with_name(out.name + f".tmp-{os.getpid()}")
    shutil.rmtree(staging, ignore_errors=True)
    copy_tree(src, staging)
    copied = summarize(staging)
    if copied != info:
        shutil.rmtree(staging, ignore_errors=True)
        raise TemplateError("the source changed while it was copied (is the game still running?)")
    if out.exists():
        shutil.rmtree(out)
    staging.replace(out)
    return {"source": str(src), "template": str(out), **copied}


def main(argv: list[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    env = os.environ if env is None else env
    p = argparse.ArgumentParser(description="Snapshot a game-written save directory as a world-direct template.")
    p.add_argument("--out", type=Path, help=f"template directory (default ${SAVE_TEMPLATE_ENV})")
    p.add_argument("--from", dest="src", type=Path, metavar="SAVE_DIR", help="the save directory to copy")
    p.add_argument("--run", type=Path, metavar="RUN_DIR", help="a run directory: copy the --save-dir of its command.json")
    p.add_argument("--force", action="store_true", help="replace an existing, non-empty template")
    data_root.add_data_root_arg(p)
    try:
        args = p.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code in (0, None) else 2
    env = dict(env)
    data_root.apply_data_root_arg(args.data_root, env)
    try:
        out = args.out or (Path(env[SAVE_TEMPLATE_ENV]) if env.get(SAVE_TEMPLATE_ENV) else None)
        if out is None:
            raise TemplateError(f"no destination: pass --out DIR or set ${SAVE_TEMPLATE_ENV}")
        if args.src and args.run:
            raise TemplateError("--from and --run are exclusive")
        src = args.src or (save_dir_of_run(args.run) if args.run else default_save_root(env))
        print(json.dumps(make_template(src, out, args.force)))
    except (TemplateError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
