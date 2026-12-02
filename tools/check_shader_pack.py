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
import ctypes
import math
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = "check_wgsl_pack"

_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000


def _create_kill_on_close_job() -> int | None:
    """Create an anonymous Windows Job Object that kills all descendants when its handle closes."""
    if sys.platform != "win32":
        return None
    try:
        from ctypes import wintypes

        class _BasicLimitInfo(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _IoCounters(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class _ExtendedLimitInfo(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BasicLimitInfo),
                ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _ExtendedLimitInfo()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = kernel32.SetInformationJobObject(
            job,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            kernel32.CloseHandle(job)
            return None
        return int(job)
    except Exception:
        return None


def _assign_to_job(job: int | None, proc: subprocess.Popen[bytes]) -> bool:
    if job is None or sys.platform != "win32":
        return False
    handle = getattr(proc, "_handle", None)
    if handle is None:
        return False
    try:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        return bool(kernel32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(int(handle))))
    except Exception:
        return False


def _close_job(job: int | None) -> None:
    if job is None or sys.platform != "win32":
        return
    try:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle(wintypes.HANDLE(job))
    except Exception:
        pass


def _run_subprocess(cmd: list[str], *, cwd: Path | None = None) -> int:
    """Run `cmd` and ensure Windows descendant trees are reaped cleanly on exit or interrupt."""
    job = _create_kill_on_close_job()
    proc: subprocess.Popen[bytes] | None = None
    try:
        proc = subprocess.Popen(cmd, cwd=cwd)
        _assign_to_job(job, proc)
        return proc.wait()
    except KeyboardInterrupt:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        return 130
    except OSError as exc:
        print(f"check_shader_pack: failed to run {cmd[0]}: {exc}", file=sys.stderr)
        return 2
    finally:
        # Closing the kill-on-close Job Object terminates any surviving grandchild processes
        # (such as a timed-out Windows .bat Tint shim's children) so handles/pipes never hang.
        _close_job(job)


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
    if _run_subprocess(cmd, cwd=REPO) != 0:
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
    if not math.isfinite(args.tint_timeout) or args.tint_timeout <= 0:
        print(f"check_shader_pack: invalid --tint-timeout: {args.tint_timeout}", file=sys.stderr)
        return 2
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
    return _run_subprocess(cmd)


if __name__ == "__main__":
    sys.exit(main())
