#!/usr/bin/env python3
"""Pick stock or patched Dawn for `update_prebuilt.ps1` (native) and record the choice in the build.

    prebuilt_dawn.py resolve [--stock-dawn] [--repo R] [--out FILE]   # prints one line, writes the decision as JSON
    prebuilt_dawn.py stamp --resolution FILE --dir PREBUILT_TMP        # adds "dawn" to prebuilt.json and build-info.json
    prebuilt_dawn.py describe --prebuilt DIR                           # one line for play_native.ps1 -Prebuilt

Patched Dawn (third_party/dawn/*.patch, `-DPLAYGTA6_DAWN_PATCHED=ON`) needs the Windows SDK 10.0.26100 or newer. It is
chosen by default when one is found: PLAYGTA6_WINSDK_DIR (a folder from tools/fetch_winsdk_nuget.py), the default fetch
folder <PLAYGTA6_DATA_ROOT>\\winsdk-26100 / %LOCALAPPDATA%\\playgta6\\winsdk-26100, or a system install. Otherwise the decision says `fetch_needed` (the script
offers the download) and, if that is declined or impossible, falls back to stock Dawn with the reason logged. An explicit
-DPLAYGTA6_DAWN_PATCHED=ON/OFF in PLAYGTA6_CMAKE_ARGS is respected. CI and default developer builds never go through here.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_root  # noqa: E402

MIN_SDK = (10, 0, 26100)
PATCHED_FLAG = "-DPLAYGTA6_DAWN_PATCHED"
CMAKE_ARGS_ENV = "PLAYGTA6_CMAKE_ARGS"
WINSDK_ENV = "PLAYGTA6_WINSDK_DIR"


def _ver(name: str) -> tuple[int, ...] | None:
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:\.\d+)?", name)
    return tuple(int(x) for x in m.groups()) if m else None


def sdk_version(path: Path) -> str | None:
    """Newest SDK version (>= 10.0.26100) under an SDK root holding Include/10.0.*/um/d3d12.h, else None."""
    inc = path / "Include"
    if not inc.is_dir():
        return None
    best: tuple[tuple[int, ...], str] | None = None
    for d in inc.iterdir():
        v = _ver(d.name)
        if v and v >= MIN_SDK and (d / "um" / "d3d12.h").is_file() and (best is None or v > best[0]):
            best = (v, d.name)
    return best[1] if best else None


def check_sdk_dir(path: str | os.PathLike[str]) -> tuple[Path, str] | None:
    """A fetch_winsdk_nuget.py folder (the dir, its sdk/ or its c/ subfolder) as patched_dawn.cmake accepts it.

    Returns (the PLAYGTA6_WINSDK_DIR value to use, version), or None. The NuGet layout also needs the x64 libraries."""
    base = Path(path)
    for cand in (base, base / "sdk"):
        for root in (cand, cand / "c"):
            ver = sdk_version(root)
            if ver and (root / "ucrt" / "x64").is_dir() and (root / "um" / "x64").is_dir():
                return cand, ver
    return None


def system_sdk(env: Mapping[str, str]) -> tuple[Path, str] | None:
    """A system-wide Windows SDK (Windows Kits\\10) at 10.0.26100 or newer."""
    for var in ("ProgramFiles(x86)", "ProgramFiles"):
        pf = env.get(var)
        if pf:
            root = Path(pf) / "Windows Kits" / "10"
            ver = sdk_version(root)
            if ver:
                return root, ver
    return None


def default_fetch_dir(env: Mapping[str, str]) -> Path:
    rooted = data_root.data_subdir("winsdk-26100", env)
    if rooted is not None:
        return rooted
    base = env.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "playgta6" / "winsdk-26100"


def patch_names(repo: Path) -> list[str]:
    return sorted(p.name for p in (repo / "third_party" / "dawn").glob("*.patch"))


def dawn_commit(repo: Path) -> str | None:
    try:
        text = (repo / "runtime" / "CMakeLists.txt").read_text(encoding="utf-8")
    except OSError:
        return None
    m = re.search(r'_pg6_dawn_commit\s+"([0-9a-f]{40})"', text)
    return m.group(1) if m else None


def explicit_choice(cmake_args: str) -> bool | None:
    """The last -DPLAYGTA6_DAWN_PATCHED=<ON|OFF> in PLAYGTA6_CMAKE_ARGS, or None when unset."""
    choice = None
    for tok in shlex.split(cmake_args or ""):
        if tok.startswith(PATCHED_FLAG) and "=" in tok:
            choice = tok.split("=", 1)[1].strip().upper() in ("ON", "1", "TRUE", "YES")
    return choice


def resolve(repo: Path, env: Mapping[str, str], stock: bool = False, windows: bool | None = None) -> dict:
    """Decide stock vs patched. Keys: mode (patched|stock), reason, patches, dawn_commit, cmake_args_add (list),
    winsdk_dir (value for PLAYGTA6_WINSDK_DIR or None), sdk_version, sdk_source, fetch_needed (bool), fetch_dir."""
    windows = (os.name == "nt") if windows is None else windows
    out: dict = {
        "mode": "stock", "reason": "", "patches": [], "dawn_commit": dawn_commit(repo), "cmake_args_add": [],
        "winsdk_dir": None, "sdk_version": None, "sdk_source": None, "fetch_needed": False,
        "fetch_dir": str(default_fetch_dir(env)),
    }
    explicit = explicit_choice(env.get(CMAKE_ARGS_ENV, ""))
    patched = patch_names(repo)

    def stock_with(reason: str) -> dict:
        out["mode"], out["reason"] = "stock", reason
        if explicit:  # PLAYGTA6_CMAKE_ARGS asked for ON but we were told stock: the later -D wins in cmake
            out["cmake_args_add"] = [f"{PATCHED_FLAG}=OFF"]
        return out

    if stock:
        return stock_with("-StockDawn")
    if explicit is False:
        return stock_with(f"{CMAKE_ARGS_ENV} sets {PATCHED_FLAG}=OFF")
    if not windows:
        return stock_with("patched Dawn needs the Windows SDK; not a Windows host")
    if not patched:
        return stock_with("no third_party/dawn/*.patch in this checkout")
    out["patches"] = patched

    found: tuple[Path | None, str, str] | None = None
    notes: list[str] = []
    env_dir = env.get(WINSDK_ENV)
    if env_dir:
        hit = check_sdk_dir(env_dir)
        if hit:
            found = (hit[0], hit[1], f"{WINSDK_ENV}")
        else:
            notes.append(f"{WINSDK_ENV}={env_dir} holds no Windows SDK >= 10.0.26100 (Include/10.0.*/um/d3d12.h, ucrt/x64, um/x64)")
    if not found:
        hit = check_sdk_dir(out["fetch_dir"])
        if hit:
            found = (hit[0], hit[1], "fetched (tools/fetch_winsdk_nuget.py)")
    if not found:
        sys_hit = system_sdk(env)
        if sys_hit:
            found = (None, sys_hit[1], "system install")
    if found:
        out.update(mode="patched", winsdk_dir=str(found[0]) if found[0] else None, sdk_version=found[1], sdk_source=found[2],
                   reason=f"Windows SDK {found[1]} ({found[2]})")
        if not explicit:
            out["cmake_args_add"] = [f"{PATCHED_FLAG}=ON"]
        return out
    if explicit:  # asked for explicitly: no silent fallback, the configure reports a missing SDK itself
        out.update(mode="patched", reason=f"{CMAKE_ARGS_ENV} sets {PATCHED_FLAG}=ON (Windows SDK not checked)")
        return out
    out["fetch_needed"] = True
    out["reason"] = "; ".join(notes + ["no Windows SDK >= 10.0.26100 found (system install, fetched folder or PLAYGTA6_WINSDK_DIR)"])
    return stock_with(out["reason"])


def describe(info: Mapping) -> str:
    if info.get("mode") == "patched":
        return f"patched ({', '.join(info.get('patches') or []) or 'cmake args'}); {info.get('reason', '')}".rstrip("; ")
    return f"stock ({info['reason']})" if info.get("reason") else "stock"


def stamp(res: Mapping, prebuilt_dir: Path) -> list[Path]:
    """Add the decision as "dawn" to prebuilt.json and every build-info.json under program/ (the one beside the exe)."""
    rec = {k: res.get(k) for k in ("mode", "patches", "dawn_commit", "sdk_version", "sdk_source", "reason")}
    rec["patched"] = res.get("mode") == "patched"
    files = [prebuilt_dir / "prebuilt.json"] + sorted((prebuilt_dir / "program").rglob("build-info.json"))
    done = []
    for f in files:
        if not f.is_file():
            continue
        doc = json.loads(f.read_text(encoding="utf-8-sig"))
        doc["dawn"] = rec
        f.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        done.append(f)
    return done


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("resolve")
    r.add_argument("--stock-dawn", action="store_true")
    r.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    r.add_argument("--out", type=Path)
    s = sub.add_parser("stamp")
    s.add_argument("--resolution", type=Path, required=True)
    s.add_argument("--dir", type=Path, required=True)
    d = sub.add_parser("describe")
    d.add_argument("--prebuilt", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "resolve":
        res = resolve(a.repo, os.environ, stock=a.stock_dawn)
        if a.out:
            a.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"[dawn] {describe(res)}" + (" -- fetch needed" if res["fetch_needed"] else ""))
        return 0
    if a.cmd == "stamp":
        res = json.loads(a.resolution.read_text(encoding="utf-8-sig"))
        files = stamp(res, a.dir)
        print(f"[dawn] recorded {describe(res)} in {', '.join(f.name for f in files)}")
        return 0
    try:
        doc = json.loads((a.prebuilt / "prebuilt.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return 0
    dawn = doc.get("dawn")
    if isinstance(dawn, dict):
        print(f"[prebuilt] Dawn: {describe(dawn)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
