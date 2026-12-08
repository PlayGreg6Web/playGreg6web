"""Periodic read-only memory sampler for the Chrome processes of one browser boot run (`--proc-mem-sample-s N`).

Every N seconds it lists the running chrome.exe processes, keeps those whose command line carries this
run's `--user-data-dir` (so a second Chrome, or another boot agent's run, is never counted), and sums
their private bytes and working set per role: gpu-process, renderer, browser, utility (crashpad, network
and other helper types fold into utility). One CSV row per sample goes to `procmem.csv` next to the
report, with the machine's commit charge and limit; the peaks go into the report as `proc_mem`.

Nothing here opens a process for write, signals, suspends or kills anything: it only reads the process
list, command lines and `GetProcessMemoryInfo` counters (tools/chrome_host_memory.py). Every OS reader
is injectable, so the matching, role split and peak logic run offline on any platform.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from pathlib import Path
from typing import Any, Callable, Sequence

import chrome_host_memory as chm

ROLES = ("gpu", "renderer", "browser", "utility")
CSV_NAME = "procmem.csv"
CSV_COLUMNS = (
    ["t_s", "procs"]
    + [f"{role}_{kind}_mb" for role in ROLES for kind in ("private", "ws")]
    + ["total_private_mb", "total_ws_mb", "commit_used_mb", "commit_limit_mb"]
)
CHROME_EXES = ("chrome.exe", "msedge.exe", "chromium.exe")
_TYPE_RE = re.compile(r"--type=([A-Za-z0-9_-]+)")
_MIB = 1024 * 1024

ProcessLister = Callable[[], Sequence[tuple[int, str]]]  # (pid, command line) of every Chrome-family process
MemReader = Callable[[int], "tuple[int, int] | None"]  # pid -> (private bytes, working set bytes)
CommitReader = Callable[[], "tuple[int, int] | None"]  # (free commit bytes, commit limit bytes)


def positive_seconds(raw: str) -> float:
    """argparse type for `--proc-mem-sample-s`: a finite number of seconds of at least 0.1."""
    try:
        value = float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {raw!r}") from None
    if not value >= 0.1 or value == float("inf"):
        raise argparse.ArgumentTypeError("must be a finite number of seconds >= 0.1")
    return value


def _norm_path(text: str) -> str:
    return os.path.normcase(text.replace("/", "\\").replace('"', "").strip().rstrip("\\"))


def uses_profile(command_line: str, profile_dir: Path | str) -> bool:
    """True when `command_line` carries `--user-data-dir=<profile_dir>` (quoted or not, whole value)."""
    needle = "--user-data-dir=" + _norm_path(str(profile_dir))
    hay = _norm_path(command_line)
    at = hay.find(needle)
    while at >= 0:
        end = at + len(needle)
        if end == len(hay) or hay[end].isspace():
            return True
        at = hay.find(needle, at + 1)
    return False


def role_of(command_line: str) -> str:
    """gpu / renderer / browser / utility from the `--type=` switch (none = the browser process)."""
    m = _TYPE_RE.search(command_line)
    if m is None:
        return "browser"
    kind = m.group(1).lower()
    if kind in ("gpu-process", "gpu"):
        return "gpu"
    return "renderer" if kind == "renderer" else "utility"


class _WindowsLister:
    """Lists chrome.exe processes with their command lines; a command line is read once per pid."""

    def __init__(self) -> None:
        self._cmdlines: dict[int, str] = {}

    def __call__(self) -> list[tuple[int, str]]:
        _parents, names = chm.enumerate_windows_parent_map()
        live = {pid for pid, name in names.items() if name.lower() in CHROME_EXES}
        self._cmdlines = {pid: cmd for pid, cmd in self._cmdlines.items() if pid in live}
        for pid in sorted(live - set(self._cmdlines)):
            cmd = chm.read_process_command_line(pid)
            if cmd:
                self._cmdlines[pid] = cmd
        return sorted(self._cmdlines.items())


class ProcMemSampler:
    def __init__(
        self,
        profile_dir: Path | str,
        interval_s: float,
        csv_path: Path,
        *,
        list_fn: ProcessLister | None = None,
        mem_fn: MemReader | None = None,
        commit_fn: CommitReader | None = None,
    ) -> None:
        self.profile_dir = profile_dir
        self.interval_s = float(interval_s)
        self.csv_path = Path(csv_path)
        self._list = list_fn if list_fn is not None else _WindowsLister()
        self._mem = mem_fn if mem_fn is not None else chm.read_process_memory_bytes
        self._commit = commit_fn if commit_fn is not None else chm.read_system_commit_bytes
        self._next_s = 0.0
        self._wrote_header = False
        self.rows: list[dict[str, Any]] = []
        self.csv_error: str | None = None
        self.peak: dict[str, Any] = {}

    @classmethod
    def create(cls, interval_s: float | None, profile_dir: Path | str, csv_path: Path, **kw: Any) -> "ProcMemSampler | None":
        return cls(profile_dir, interval_s, csv_path, **kw) if interval_s else None

    def tick(self, elapsed_s: float) -> None:
        """Samples when `elapsed_s` reached the next sample time; call it from the run loop as often as convenient."""
        if elapsed_s >= self._next_s:
            self._next_s = elapsed_s + self.interval_s
            self.sample(elapsed_s)

    def sample(self, t_s: float) -> dict[str, Any]:
        sums = {role: [0, 0] for role in ROLES}
        procs = 0
        try:
            listed = list(self._list())
        except Exception:  # an OS reader failing must never end a boot run
            listed = []
        for pid, cmd in listed:
            if not uses_profile(cmd, self.profile_dir):
                continue
            mem = self._mem(pid)
            if mem is None:
                continue
            procs += 1
            acc = sums[role_of(cmd)]
            acc[0] += mem[0]
            acc[1] += mem[1]
        commit = self._commit()
        row: dict[str, Any] = {"t_s": round(t_s, 2), "procs": procs}
        for role in ROLES:
            row[f"{role}_private_mb"] = round(sums[role][0] / _MIB, 1)
            row[f"{role}_ws_mb"] = round(sums[role][1] / _MIB, 1)
        row["total_private_mb"] = round(sum(s[0] for s in sums.values()) / _MIB, 1)
        row["total_ws_mb"] = round(sum(s[1] for s in sums.values()) / _MIB, 1)
        row["commit_used_mb"] = round((commit[1] - commit[0]) / _MIB, 1) if commit else None
        row["commit_limit_mb"] = round(commit[1] / _MIB, 1) if commit else None
        self.rows.append(row)
        self._track_peaks(row)
        self._append_csv(row)
        return row

    def _track_peaks(self, row: dict[str, Any]) -> None:
        peak = self.peak
        for key in CSV_COLUMNS[2:-1]:
            value = row[key]
            if value is not None and value > peak.get(key, -1.0):
                peak[key] = value
                if key == "total_private_mb":
                    peak["total_private_at_s"] = row["t_s"]
        peak["procs"] = max(peak.get("procs", 0), row["procs"])

    def _append_csv(self, row: dict[str, Any]) -> None:
        try:
            with self.csv_path.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                if not self._wrote_header:
                    writer.writerow(CSV_COLUMNS)
                    self._wrote_header = True
                writer.writerow(["" if row[c] is None else row[c] for c in CSV_COLUMNS])
        except OSError as exc:
            self.csv_error = type(exc).__name__

    def report(self) -> dict[str, Any]:
        """The report's `proc_mem` object: settings, sample counts and the peaks (MiB)."""
        out: dict[str, Any] = {
            "interval_s": self.interval_s,
            "csv": self.csv_path.name,
            "samples": len(self.rows),
            "samples_with_processes": sum(1 for r in self.rows if r["procs"]),
        }
        if self.csv_error:
            out["csv_error"] = self.csv_error
        if self.peak:
            out["peak"] = dict(self.peak)
        return out
