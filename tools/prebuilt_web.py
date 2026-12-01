#!/usr/bin/env python3
"""Helpers for the prebuilt browser build (tools/update_prebuilt.ps1, tools/play_local.ps1 -Prebuilt).

A prebuilt directory is self-contained (no game bytes in git, it lives outside the repo):
    web/            copy of the repo web root plus web/dist (runtime.wasm, guest parts)
    boot/           the recompiled program served at /boot/
    build/          run_browser_boot.py build dir (staged-shaders/, runtime-pic/, wasm_obj_cache/)
    prebuilt.json   {"commit": ..., "built_at": ...}

    prebuilt_web.py prepare --repo R --dest D [--seed-from OLD]   copy web/ (without dist), hard-link the object cache from OLD
    prebuilt_web.py stamp   --repo R --dest D [--shader-pack F]                  write prebuilt.json (commit of R's HEAD)
    prebuilt_web.py info    --prebuilt D [--repo R]               print the source commit and how far behind origin/main
    prebuilt_web.py swap    --new N --target T                    replace T by N (the old one is removed after the rename)
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

try:
    from . import wgpk_io
except ImportError:
    import wgpk_io

MANIFEST = "prebuilt.json"


def _git(repo: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _link_or_copy(src: str, dst: str) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def prepare(repo: Path, dest: Path, seed_from: Path | None) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    web = dest / "web"
    if web.exists():
        shutil.rmtree(web)
    shutil.copytree(repo / "web", web, ignore=shutil.ignore_patterns("dist"))
    (web / "dist").mkdir(exist_ok=True)
    if seed_from is not None:
        old = seed_from / "build" / "wasm_obj_cache"
        if old.is_dir():
            shutil.copytree(old, dest / "build" / "wasm_obj_cache", copy_function=_link_or_copy, dirs_exist_ok=True)
            print(f"seeded wasm_obj_cache from {old}")


def stamp(repo: Path, dest: Path, shader_pack: Path | None = None) -> None:
    commit = _git(repo, "rev-parse", "HEAD")
    if not commit:
        raise SystemExit("cannot read the source commit")
    data = {
        "commit": commit,
        "built_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    if shader_pack is not None and shader_pack.is_file():
        with open(shader_pack, "rb") as f:
            _magic, version, count, _flags = struct.unpack("<4sIII", f.read(16))
        data["shader_pack"] = {"name": shader_pack.name, "bytes": shader_pack.stat().st_size, "wgpk_version": version, "stages": count}
    (dest / MANIFEST).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def stream_pack_problem(pack: Path) -> str | None:
    """Check the v2 header, complete reserved-byte table and sidecar before streaming.

    This is not a full payload/stage validator; the consumer validates the pack.
    The table is processed in bounded chunks without reading shader payloads.
    """
    if not pack.is_file():
        return f"{pack} does not exist"
    try:
        with open(pack, "rb") as f:
            magic, version, count, _flags = struct.unpack("<4sIII", f.read(16))
            if magic != b"WGPK" or version != 2:
                return f"{pack} is not a WGPK v2 pack (version {version})"
            if not Path(str(pack) + ".reflect.json").is_file():
                return f"{pack}.reflect.json (reflection sidecar) is missing"
            for _entry in wgpk_io.iter_toc_chunks(f, version, count):
                pass
    except (OSError, struct.error, EOFError, wgpk_io.ReservedBytesError):
        return f"{pack} has an unreadable or invalid WGPK header or entry table"
    return None


def resolve_stream_pack(explicit: str | None, env_value: str | None) -> Path | None:
    """The full pack to stream: `explicit` (must be valid, else SystemExit), else `env_value` when valid, else None."""
    if explicit:
        problem = stream_pack_problem(Path(explicit))
        if problem:
            raise SystemExit(f"stream-pack: {problem}")
        return Path(explicit)
    if env_value and stream_pack_problem(Path(env_value)) is None:
        return Path(env_value)
    return None


def info(prebuilt: Path, repo: Path | None) -> str:
    manifest = prebuilt / MANIFEST
    if not manifest.is_file():
        return f"prebuilt: {prebuilt} has no {MANIFEST} (run tools/update_prebuilt.ps1 -Web)"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    commit = str(data.get("commit", ""))
    line = f"prebuilt: commit {commit[:9]} built {data.get('built_at', '?')}"
    sp = data.get("shader_pack")
    if isinstance(sp, dict):
        line += f", shader pack {sp.get('stages')} stages / {int(sp.get('bytes', 0)) >> 20} MiB"
    if repo is not None:
        _git(repo, "fetch", "--quiet", "origin", "main")
        behind = _git(repo, "rev-list", "--count", f"{commit}..origin/main")
        if behind is None:
            line += " (not comparable to origin/main in this checkout)"
        elif behind == "0":
            line += " (up to date with origin/main)"
        else:
            line += f" ({behind} commits behind origin/main; refresh with tools/update_prebuilt.ps1 -Web)"
    return line


SWAP_ATTEMPTS = 5
SWAP_DELAYS = (0.5, 1.0, 2.0, 4.0)


def _retry(what: str, fn, *args) -> None:
    """Run fn(*args), retrying on OSError (a dir held open by a server/AV/indexer) with backoff."""
    last: OSError | None = None
    for attempt in range(SWAP_ATTEMPTS):
        try:
            fn(*args)
            return
        except OSError as e:
            last = e
            if attempt < SWAP_ATTEMPTS - 1:
                print(f"swap: {what} failed ({e}); retry {attempt + 1}/{SWAP_ATTEMPTS - 1} in {SWAP_DELAYS[attempt]}s",
                      file=sys.stderr)
                time.sleep(SWAP_DELAYS[attempt])
    raise OSError(f"swap: {what} still failing after {SWAP_ATTEMPTS} attempts; something is probably holding the "
                  f"directory open (a running server, antivirus, explorer): {last}") from last


def swap(new: Path, target: Path) -> None:
    old = target.with_name(target.name + ".old")
    if old.exists():
        _retry(f"removing stale {old}", shutil.rmtree, old)
    if target.exists():
        _retry(f"moving {target} aside to {old}", os.replace, target, old)
    try:
        _retry(f"moving {new} into {target}", os.replace, new, target)
    except OSError as e:
        if old.exists():
            try:
                _retry(f"rolling back {old} to {target}", os.replace, old, target)
            except OSError as rb:
                raise OSError(f"{e}; ROLLBACK ALSO FAILED, previous build is at {old}: {rb}") from e
        raise
    shutil.rmtree(old, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--repo", type=Path, required=True)
    a.add_argument("--dest", type=Path, required=True)
    a.add_argument("--seed-from", type=Path)
    a = sub.add_parser("stamp")
    a.add_argument("--repo", type=Path, required=True)
    a.add_argument("--dest", type=Path, required=True)
    a.add_argument("--shader-pack", type=Path)
    a = sub.add_parser("info")
    a.add_argument("--prebuilt", type=Path, required=True)
    a.add_argument("--repo", type=Path)
    a = sub.add_parser("stream-pack")
    a.add_argument("--explicit", default=None)
    a.add_argument("--env", default=None)
    a = sub.add_parser("swap")
    a.add_argument("--new", type=Path, required=True)
    a.add_argument("--target", type=Path, required=True)
    args = p.parse_args(argv)
    if args.cmd == "prepare":
        prepare(args.repo, args.dest, args.seed_from)
    elif args.cmd == "stamp":
        stamp(args.repo, args.dest, args.shader_pack)
    elif args.cmd == "info":
        print(info(args.prebuilt, args.repo))
    elif args.cmd == "stream-pack":
        found = resolve_stream_pack(args.explicit, args.env)
        print(found if found else "")
    else:
        swap(args.new, args.target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
