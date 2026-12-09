#!/usr/bin/env python3
"""Detects shader packs built by a translator older than the fixes the boot tools need.

A pack records the commit of the translator that built it (`<pack>.stamp.json` `git_head`, written by
tools/build_shader_pack.ps1; `build-info.json` `commit` next to the pack as a fallback). A merged (delta) pack also
records `source_git_heads`: the translator commits of the packs merged into it, since it keeps their entries for every
stage the delta did not rebuild. The pack itself carries no feature marker, so a pack is current when each of those
commits descends from every commit in `REQUIRED_FIXES` (`git merge-base --is-ancestor <fix> <pack commit>`). A pack
built before such a fix can hang the GPU (`gpu_device_lost`) or render wrong, so the boot tools warn about it, record
`shader_pack.stale` in the boot report, and tools/boot_ab.py refuses perf pairs on it unless `--allow-stale-pack`.

Statuses: `fresh`; `stale` (the translator commit is known and lacks a required fix); `unknown` (no stamp, no
commit, or a commit this checkout does not have: not stale, only noted).

Bump `REQUIRED_FIXES` when a translator fix lands that makes older packs hang or render wrong; keep the older entries.

Usage: tools/shader_pack_freshness.py PACK [--repo DIR] [--json]   (exit 0 fresh/unknown, 1 stale)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

REPO = Path(__file__).resolve().parent.parent

# (commit, what the pack lacks without it). Oldest first.
REQUIRED_FIXES: tuple[tuple[str, str], ...] = (
    ("fd3576a7cd9415577740d7a783925e125b7aba49",
     "#2651 shared nested-loop step budget (older packs can hang the GPU: gpu_device_lost)"),
    ("21ac50d5890dbdd957840f86ffff425222f84f6d",
     "#3130 EXEC-mask predication (older packs run inactive-lane writes on every lane: the deferred lighting"
     " vertex shaders cull all their tiles, so the lit target stays black)"),
)

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_GIT_TIMEOUT_S = 15.0

IsAncestor = Callable[[Path, str, str], "bool | None"]


def _sha(value: Any) -> str | None:
    text = value.strip().lower() if isinstance(value, str) else ""
    return text if _SHA_RE.match(text) else None


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _name_matches(pack_name: str, built_names: Sequence[str]) -> bool:
    if pack_name in built_names:
        return True
    if os.name == "nt":
        target = pack_name.lower()
        return any(name.lower() == target for name in built_names)
    return False


def _commit_from_build_info(
    info_path: Path,
    pack_name: str,
    *,
    keys: tuple[str, ...] = ("final", "merged", "pack"),
    require_listed: bool = False,
) -> str | None:
    info = _read_json(info_path)
    if not info or info.get("schema") != "playgta6-shader-pack-build-info":
        return None
    built = [re.split(r"[\\/]", str(info[k]))[-1] for k in keys if info.get(k)]
    if built:
        if not _name_matches(pack_name, built):
            return None
    elif require_listed:
        return None
    return _sha(info.get("commit"))


def translator_commit(pack: Path) -> tuple[str | None, str | None]:
    """(commit, source) of the translator that built `pack`: its stamp's git_head, else build-info.json's commit."""
    pack = Path(pack)
    for stamp_path in (Path(f"{pack}.stamp.json"), pack.with_suffix(".stamp.json")):
        stamp = _read_json(stamp_path)
        sha = _sha(stamp.get("git_head")) if stamp else None
        if sha:
            return sha, "stamp"
    sha = _commit_from_build_info(pack.parent / "build-info.json", pack.name)
    if sha:
        return sha, "build-info"
    # `tools/build_shader_pack.ps1` places the plain/delta part at `<OutDir>/parts/std.wgsl.pack`
    # while writing `<OutDir>/build-info.json` one level up.
    if pack.parent.name.lower() == "parts":
        sha = _commit_from_build_info(
            pack.parent.parent / "build-info.json",
            pack.name,
            keys=("pack",),
            require_listed=True,
        )
        if sha:
            return sha, "build-info"
    return None, None


def source_commits(pack: Path) -> list[str]:
    """Translator commits of the packs merged into `pack` (its stamp's `source_git_heads`)."""
    stamp = _read_json(Path(f"{pack}.stamp.json")) or _read_json(Path(pack).with_suffix(".stamp.json")) or {}
    heads = stamp.get("source_git_heads")
    return [sha for sha in (_sha(h) for h in heads) if sha] if isinstance(heads, list) else []


def git_is_ancestor(repo: Path, ancestor: str, descendant: str) -> bool | None:
    """True/False from `git merge-base --is-ancestor`; None when git or one of the commits is unavailable."""
    repo_str = str(Path(repo))
    try:
        rc = subprocess.run(
            ["git", "-C", repo_str, "merge-base", "--is-ancestor", ancestor, descendant],
            capture_output=True,
            timeout=_GIT_TIMEOUT_S,
        ).returncode
        if rc == 0:
            return True
        if rc != 1:
            return None
        for sha in (ancestor, descendant):
            if subprocess.run(
                ["git", "-C", repo_str, "cat-file", "-e", f"{sha}^{{commit}}"],
                capture_output=True,
                timeout=_GIT_TIMEOUT_S,
            ).returncode != 0:
                return None
    except (OSError, subprocess.SubprocessError):
        return None
    return False


def check_pack(pack: Path, repo: Path = REPO, *, allow_stale: bool = False,
               requirements: Sequence[tuple[str, str]] = REQUIRED_FIXES,
               is_ancestor: IsAncestor = git_is_ancestor) -> dict[str, Any]:
    """The `shader_pack` block of a boot report: name only (no host paths), status, stale flag, what is missing."""
    pack = Path(pack)
    repo = Path(repo)
    commit, source = translator_commit(pack)
    info: dict[str, Any] = {"name": pack.name, "status": "unknown", "stale": False, "allow_stale": bool(allow_stale),
                            "translator_commit": commit, "commit_source": source, "missing": []}
    if commit is None:
        info["reason"] = "no stamp or build-info with the translator commit"
        return info
    commits = [commit] + [c for c in source_commits(pack) if c != commit]
    if len(commits) > 1:
        info["source_commits"] = commits[1:]
    verdicts = []
    for fix, label in requirements:
        oks = [(c, is_ancestor(repo, fix, c)) for c in commits]
        lacking = [c for c, ok in oks if ok is False]
        if lacking and "stale_commit" not in info:
            info["stale_commit"] = lacking[0]
        verdicts.append((label, False if lacking else None if any(ok is None for _, ok in oks) else True))
    info["missing"] = [label for label, ok in verdicts if ok is False]
    if info["missing"]:
        info["status"], info["stale"] = "stale", True
    elif any(ok is None for _, ok in verdicts):
        info["reason"] = "translator commit or required fix not in this checkout (git fetch)"
    else:
        info["status"] = "fresh"
    return info


def warning_line(info: dict[str, Any] | None, prefix: str = "[pack]") -> str | None:
    """One line for the console / digest; None for a fresh pack."""
    if not info or info.get("status") == "fresh":
        return None
    name, commit = info.get("name"), (info.get("stale_commit") or info.get("translator_commit") or "")[:12]
    if info.get("stale"):
        built = "holds entries built by" if info.get("stale_commit") != info.get("translator_commit") else "was built by"
        text = (f"{prefix} WARNING: shader pack {name} {built} translator {commit} without "
                + "; ".join(info["missing"]) + ". Rebuild it (tools\\build_shader_pack.ps1)")
        return text + (" (--allow-stale-pack: accepted)." if info.get("allow_stale") else
                       " or pass --allow-stale-pack to accept it.")
    return f"{prefix} note: cannot tell which translator built shader pack {name} ({info.get('reason')})."


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pack", type=Path)
    p.add_argument("--repo", type=Path, default=REPO)
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    info = check_pack(args.pack, args.repo)
    print(json.dumps(info, indent=2) if args.json else (warning_line(info) or f"shader pack {info['name']}: fresh"))
    return 1 if info["stale"] else 0


if __name__ == "__main__":
    sys.exit(main())
