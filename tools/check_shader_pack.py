#!/usr/bin/env python3
"""Offline WGSL gate for a `.wgsl.pack` (WGPK v1/v2): parse and validate every module with naga.

Runs the `check_wgsl_pack` example of the `playgta6-shaders` crate (building it first unless --no-build) and passes its
output and exit status through: counts by stage and by error class with up to N sample hashes, never any shader source.

    python tools/check_shader_pack.py <pack> [--samples N] [--jobs N] [--json-out report.json] [--detail-out f.tsv]
                                      [--tint <tint.exe> [--tint-timeout SECS]] [--no-build] [--debug]

Exit status: 0 every module parses and validates, 1 at least one fails, 2 usage / pack-format / build error.

--tint <tint.exe> (Dawn's CLI, from a Dawn build tree) also runs every module through Tint, the compiler the native
runtime uses, in parallel with a per-module timeout, and reports where naga and Tint disagree as their own classes. It
is optional: without it nothing changes (CI has no Tint).

naga is not Tint (Dawn): a module can fail in one and pass in the other, so use the counts as a gate that finds
`invalid_module` pipeline failures before a boot, and compare against `boot-report.json` when they matter. See
docs/SHADER_PACKS.md ("Verify a pack").
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = "check_wgsl_pack"


def example_path(profile: str) -> Path:
    exe = EXAMPLE + (".exe" if sys.platform == "win32" else "")
    return REPO / "target" / profile / "examples" / exe


def build(profile: str) -> None:
    cargo = shutil.which("cargo")
    if cargo is None:
        raise SystemExit("check_shader_pack: cargo not found (install Rust, or build the example elsewhere and use --no-build)")
    cmd = [cargo, "build", "-q", "-p", "playgta6-shaders", "--example", EXAMPLE]
    if profile == "release":
        cmd.append("--release")
    if subprocess.run(cmd, cwd=REPO).returncode != 0:
        raise SystemExit(2)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pack", help="a .wgsl.pack (WGPK v1 or v2)")
    ap.add_argument("--samples", type=int, default=5, help="sample hashes per error class (default 5)")
    ap.add_argument("--jobs", type=int, default=0, help="worker threads (default: all cores)")
    ap.add_argument("--json-out", help="also write the report as JSON")
    ap.add_argument("--detail-out", help="also write a TSV: hash, stage, unmasked first message of every failure (+ Tint columns)")
    ap.add_argument("--tint", help="path to Dawn's tint executable: also validate every module with Tint and report disagreements")
    ap.add_argument("--tint-timeout", type=float, default=30.0, help="per-module Tint timeout in seconds (default 30)")
    ap.add_argument("--no-build", action="store_true", help="use an existing build of the example")
    ap.add_argument("--debug", action="store_true", help="use the debug profile (faster to build, ~20x slower to run)")
    args = ap.parse_args(argv)

    pack = Path(args.pack)
    if not pack.is_file():
        print(f"check_shader_pack: pack not found: {pack}", file=sys.stderr)
        return 2
    profile = "debug" if args.debug else "release"
    if args.tint and not Path(args.tint).is_file():
        print(f"check_shader_pack: tint not found: {args.tint}", file=sys.stderr)
        return 2
    if not args.no_build:
        build(profile)
    exe = example_path(profile)
    if not exe.is_file():
        print(f"check_shader_pack: {exe} not built (drop --no-build)", file=sys.stderr)
        return 2
    cmd = [str(exe), str(pack), "--samples", str(args.samples)]
    if args.jobs > 0:
        cmd += ["--jobs", str(args.jobs)]
    if args.json_out:
        cmd += ["--json-out", args.json_out]
    if args.detail_out:
        cmd += ["--detail-out", args.detail_out]
    if args.tint:
        cmd += ["--tint", args.tint, "--tint-timeout", str(args.tint_timeout)]
    sys.stdout.flush()
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    sys.exit(main())
