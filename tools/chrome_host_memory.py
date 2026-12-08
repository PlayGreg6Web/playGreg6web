#!/usr/bin/env python3
"""Windows Chrome process-tree RAM + GPU VRAM sampler (pure Python stdlib, cross-platform safe).

Tracks host private-bytes / working-set RAM across a Chrome run's process tree
(browser, renderer, gpu_process, utility, other) via either a Windows Job Object
handle (`QueryInformationJobObject` / `JobObjectBasicProcessIdList`) or a root
Chrome PID (`CreateToolhelp32Snapshot` process-tree walk) paired with
`GetProcessMemoryInfo` (`PROCESS_MEMORY_COUNTERS_EX`), plus per-process and
adapter GPU VRAM via `pdh.dll` (`\\GPU Process Memory(pid_<gpu_pid>_*)\\Dedicated Usage`,
`\\Shared Usage`, and `\\GPU Adapter Memory(*)\\...`).

All Windows API calls are cleanly guarded behind `sys.platform == "win32"` and
dependency-injectable callbacks so the entire aggregation, peak-tracking,
role-classification, PDH-instance parsing, and digest-formatting logic is 100%
testable offline on any platform without spawning Chrome.
"""

from __future__ import annotations

import ctypes
import json
import math
import re
import subprocess
import sys
import time
from typing import Any, Callable, Collection, Mapping, Sequence

BYTES_PER_MIB = 1024.0 * 1024.0

CHROME_ROLES: tuple[str, ...] = ("browser", "renderer", "gpu_process", "utility", "other")

_ROLE_ALIASES: dict[str, str] = {
    "browser": "browser",
    "main": "browser",
    "root": "browser",
    "renderer": "renderer",
    "tab": "renderer",
    "page": "renderer",
    "gpu": "gpu_process",
    "gpu_process": "gpu_process",
    "gpu-process": "gpu_process",
    "utility": "utility",
    "network": "utility",
    "audio": "utility",
    "storage": "utility",
    "other": "other",
}

_CMDLINE_TYPE_RE = re.compile(r'--type=["\']?([A-Za-z0-9_-]+)', re.IGNORECASE)
_PDH_PID_RE = re.compile(r"^pid_(\d+)(?:_|$)", re.IGNORECASE)

# Windows API constants
_TH32CS_SNAPPROCESS = 0x00000002
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_PROCESS_QUERY_INFORMATION = 0x0400
_PROCESS_VM_READ = 0x0010
_JOB_OBJECT_BASIC_PROCESS_ID_LIST = 3
_ERROR_MORE_DATA = 234
_PROCESS_COMMAND_LINE_INFORMATION = 60
_STATUS_SUCCESS = 0x00000000
_STATUS_BUFFER_OVERFLOW = 0x80000005
_STATUS_INFO_LENGTH_MISMATCH = 0xC0000004
_STATUS_BUFFER_TOO_SMALL = 0xC0000023
_MAX_CMDLINE_BUFFER_BYTES = 1024 * 1024
_WIN_CREATE_NO_WINDOW = 0x08000000

# PDH constants (from Windows SDK pdh.h)
_PDH_FMT_LONG = 0x00000100
_PDH_FMT_DOUBLE = 0x00000200
_PDH_FMT_LARGE = 0x00000400
_PDH_MORE_DATA = 0x800007D2
_PDH_CSTATUS_VALID_DATA = 0x00000000
_PDH_CSTATUS_NEW_DATA = 0x00000001

PDH_GPU_PROC_DEDICATED_WILDCARD = r"\GPU Process Memory(*)\Dedicated Usage"
PDH_GPU_PROC_SHARED_WILDCARD = r"\GPU Process Memory(*)\Shared Usage"
PDH_GPU_ADAPTER_DEDICATED_WILDCARD = r"\GPU Adapter Memory(*)\Dedicated Usage"
PDH_GPU_ADAPTER_SHARED_WILDCARD = r"\GPU Adapter Memory(*)\Shared Usage"


# ---------------------------------------------------------------------------
# Pure-logic helpers (cross-platform, testable offline)
# ---------------------------------------------------------------------------


def bytes_to_mb(num_bytes: int | float | None, *, digits: int = 2) -> float:
    """Convert a non-negative byte count to MiB rounded to `digits` decimals."""
    if num_bytes is None or isinstance(num_bytes, bool):
        return 0.0
    try:
        val = float(num_bytes)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(val) or val <= 0.0:
        return 0.0
    return round(val / BYTES_PER_MIB, digits)


# One real-game browser boot commits ~45 GiB (renderer: the 16 GiB Wasm memory + ~5-9 GiB; GPU process: 17-21 GiB once
# in-game). Chrome terminates a process whose commit fails (0xE0000008), which shows up as a renderer crash (#2419).
BROWSER_BOOT_COMMIT_NEED_GIB = 48.0


def commit_headroom_warning(avail_bytes: int | None, limit_bytes: int | None,
                            need_gib: float = BROWSER_BOOT_COMMIT_NEED_GIB) -> str | None:
    """A warning when the system's free commit (commit limit minus commit charge) is below one boot's need, else None."""
    if not avail_bytes or not limit_bytes or avail_bytes >= need_gib * 1024 ** 3:
        return None
    return (f"only {avail_bytes / 1024 ** 3:.1f} GiB of system commit free (limit {limit_bytes / 1024 ** 3:.1f} GiB); a "
            f"browser boot needs ~{need_gib:.0f} GiB, so the renderer or GPU process may die out of memory: stop other "
            "boots/builds or enlarge the page file")


def read_system_commit_bytes() -> tuple[int, int] | None:
    """(free commit, commit limit) in bytes from GlobalMemoryStatusEx (ullAvailPageFile / ullTotalPageFile); Windows only."""
    if sys.platform != "win32":
        return None

    class _MemStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total_phys", "avail_phys", "total_page", "avail_page", "total_virt",
                                              "avail_virt", "avail_ext")]

    st = _MemStatus()
    st.dwLength = ctypes.sizeof(st)
    try:
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return None
    except (AttributeError, OSError):
        return None
    return int(st.avail_page), int(st.total_page)


def normalize_chrome_role(raw: str | None) -> str:
    """Normalize a Chrome process role name to one of `CHROME_ROLES`."""
    if not isinstance(raw, str):
        return "other"
    cleaned = raw.strip().lower().replace(" ", "_")
    return _ROLE_ALIASES.get(cleaned, "other")


def classify_chrome_role(
    pid: int,
    *,
    root_pid: int | None = None,
    role_map: Mapping[int, str] | None = None,
    command_line: str | None = None,
) -> str:
    """Classify a Chrome PID into `browser`, `renderer`, `gpu_process`, `utility`, or `other`."""
    if role_map and pid in role_map:
        return normalize_chrome_role(role_map[pid])
    if isinstance(command_line, str) and command_line:
        match = _CMDLINE_TYPE_RE.search(command_line)
        if match:
            proc_type = match.group(1).lower()
            if proc_type in ("gpu-process", "gpu_process", "gpu"):
                return "gpu_process"
            if proc_type == "renderer":
                return "renderer"
            if proc_type == "utility":
                return "utility"
            return "other"
        if root_pid is not None and pid == root_pid:
            return "browser"
    if root_pid is not None and pid == root_pid:
        return "browser"
    return "other"


def collect_descendant_pids(root_pid: int, parent_map: Mapping[int, int]) -> list[int]:
    """Return sorted unique PIDs in the process tree rooted at `root_pid` (cycle-safe)."""
    if not isinstance(root_pid, int) or isinstance(root_pid, bool) or root_pid <= 0:
        return []
    children_by_parent: dict[int, list[int]] = {}
    for pid, ppid in parent_map.items():
        if (
            isinstance(pid, int)
            and not isinstance(pid, bool)
            and pid > 0
            and isinstance(ppid, int)
            and not isinstance(ppid, bool)
            and ppid > 0
            and pid != ppid
        ):
            children_by_parent.setdefault(ppid, []).append(pid)

    visited: set[int] = set()
    queue: list[int] = [root_pid]
    while queue:
        cur = queue.pop(0)
        if cur in visited:
            continue
        visited.add(cur)
        for child in children_by_parent.get(cur, ()):
            if child not in visited:
                queue.append(child)
    return sorted(visited)


def build_gpu_process_counter_paths(gpu_pid: int) -> tuple[str, str]:
    """Build PDH wildcard counter paths for one Chrome GPU process PID."""
    if not isinstance(gpu_pid, int) or isinstance(gpu_pid, bool) or gpu_pid <= 0:
        raise ValueError("gpu_pid must be a positive integer")
    return (
        rf"\GPU Process Memory(pid_{gpu_pid}_*)\Dedicated Usage",
        rf"\GPU Process Memory(pid_{gpu_pid}_*)\Shared Usage",
    )


def parse_pdh_gpu_pid(instance_name: str | None) -> int | None:
    """Extract the PID from a Windows PDH GPU Process Memory instance name (`pid_<N>_luid_...`)."""
    if not isinstance(instance_name, str) or not instance_name:
        return None
    match = _PDH_PID_RE.match(instance_name.strip())
    if not match:
        return None
    try:
        pid = int(match.group(1))
    except ValueError:
        return None
    return pid if pid > 0 else None


def aggregate_process_memory(
    pid_mem_bytes: Mapping[int, tuple[int, ...]],
    *,
    root_pid: int | None = None,
    role_map: Mapping[int, str] | None = None,
    cmdline_map: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Aggregate `(private_bytes, working_set_bytes[, peak_private_bytes])` per Chrome role and total (in MiB).

    When readers supply the optional OS lifetime peak, each role also gets `os_peak_private_mb`:
    the largest single-process `PeakPagefileUsage` in that role (e.g. the renderer's private peak).
    """
    role_private_bytes: dict[str, int] = {}
    role_os_peak_bytes: dict[str, int] = {}
    role_ws_bytes: dict[str, int] = {}
    role_counts: dict[str, int] = {}

    total_private = 0
    total_ws = 0
    process_count = 0

    for pid in sorted(pid_mem_bytes):
        entry = pid_mem_bytes[pid]
        if not isinstance(entry, tuple) or len(entry) not in (2, 3):
            continue
        raw_priv, raw_ws = entry[0], entry[1]
        if (
            isinstance(raw_priv, bool)
            or isinstance(raw_ws, bool)
            or not isinstance(raw_priv, (int, float))
            or not isinstance(raw_ws, (int, float))
        ):
            continue
        priv = max(0, int(raw_priv))
        ws = max(0, int(raw_ws))
        cmdline = cmdline_map.get(pid) if cmdline_map else None
        role = classify_chrome_role(
            pid,
            root_pid=root_pid,
            role_map=role_map,
            command_line=cmdline,
        )
        role_private_bytes[role] = role_private_bytes.get(role, 0) + priv
        role_ws_bytes[role] = role_ws_bytes.get(role, 0) + ws
        role_counts[role] = role_counts.get(role, 0) + 1
        if len(entry) == 3:
            raw_peak = entry[2]
            if not isinstance(raw_peak, bool) and isinstance(raw_peak, (int, float)):
                peak = max(priv, int(raw_peak))
                role_os_peak_bytes[role] = max(role_os_peak_bytes.get(role, 0), peak)
        total_private += priv
        total_ws += ws
        process_count += 1

    by_role: dict[str, dict[str, Any]] = {}
    for role in CHROME_ROLES:
        if role in role_counts:
            by_role[role] = {
                "private_mb": bytes_to_mb(role_private_bytes[role]),
                "working_set_mb": bytes_to_mb(role_ws_bytes[role]),
                "process_count": role_counts[role],
            }
            if role in role_os_peak_bytes:
                by_role[role]["os_peak_private_mb"] = bytes_to_mb(role_os_peak_bytes[role])

    return {
        "private_mb": bytes_to_mb(total_private),
        "working_set_mb": bytes_to_mb(total_ws),
        "process_count": process_count,
        "by_role": by_role,
    }


def aggregate_gpu_memory_counters(
    proc_dedicated_bytes: Mapping[str, int | float] | None,
    proc_shared_bytes: Mapping[str, int | float] | None,
    *,
    adapter_dedicated_bytes: Mapping[str, int | float] | None = None,
    adapter_shared_bytes: Mapping[str, int | float] | None = None,
    target_pids: Collection[int] | None = None,
    gpu_pids: Collection[int] | None = None,
) -> dict[str, Any]:
    """Aggregate PDH GPU Process Memory + Adapter Memory byte samples into MiB.

    When `gpu_pids` is provided and matches at least one PDH instance, process GPU
    memory sums those `gpu_pids` (plus any other `target_pids` if `gpu_pids` is
    omitted). Passing `target_pids` limits matching strictly to the Chrome tree.
    """
    has_proc_counters = proc_dedicated_bytes is not None or proc_shared_bytes is not None
    has_adapter_counters = adapter_dedicated_bytes is not None or adapter_shared_bytes is not None
    if not has_proc_counters and not has_adapter_counters:
        return {
            "available": False,
            "gpu_local_mb": None,
            "gpu_shared_mb": None,
            "adapter_local_mb": None,
            "adapter_shared_mb": None,
            "matched_pids": [],
        }

    target_set: set[int] | None = (
        {int(p) for p in target_pids if isinstance(p, int) and not isinstance(p, bool) and p > 0}
        if target_pids is not None
        else None
    )
    gpu_set: set[int] | None = (
        {int(p) for p in gpu_pids if isinstance(p, int) and not isinstance(p, bool) and p > 0}
        if gpu_pids
        else None
    )

    def _sum_proc(samples: Mapping[str, int | float] | None, allowed: set[int] | None) -> tuple[int, set[int]]:
        if not samples:
            return 0, set()
        total = 0
        matched: set[int] = set()
        for inst_name, raw_val in samples.items():
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                continue
            if not math.isfinite(float(raw_val)) or raw_val < 0:
                continue
            pid = parse_pdh_gpu_pid(inst_name)
            if allowed is not None:
                if pid is None or pid not in allowed:
                    continue
            if pid is not None:
                matched.add(pid)
            total += int(raw_val)
        return total, matched

    def _sum_adapter(samples: Mapping[str, int | float] | None) -> int | None:
        if samples is None:
            return None
        total = 0
        for raw_val in samples.values():
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                continue
            if not math.isfinite(float(raw_val)) or raw_val < 0:
                continue
            total += int(raw_val)
        return total

    # Prefer gpu_pids when present and matched; otherwise fall back to full Chrome target_pids tree.
    allowed_pids = gpu_set if gpu_set else target_set
    ded_total, ded_pids = _sum_proc(proc_dedicated_bytes, allowed_pids)
    shr_total, shr_pids = _sum_proc(proc_shared_bytes, allowed_pids)
    matched_pids = ded_pids | shr_pids

    if gpu_set and not matched_pids and target_set and target_set != gpu_set:
        ded_total, ded_pids = _sum_proc(proc_dedicated_bytes, target_set)
        shr_total, shr_pids = _sum_proc(proc_shared_bytes, target_set)
        matched_pids = ded_pids | shr_pids

    adapter_ded = _sum_adapter(adapter_dedicated_bytes)
    adapter_shr = _sum_adapter(adapter_shared_bytes)

    return {
        "available": True,
        "gpu_local_mb": bytes_to_mb(ded_total) if has_proc_counters else None,
        "gpu_shared_mb": bytes_to_mb(shr_total) if has_proc_counters else None,
        "adapter_local_mb": bytes_to_mb(adapter_ded) if adapter_ded is not None else None,
        "adapter_shared_mb": bytes_to_mb(adapter_shr) if adapter_shr is not None else None,
        "matched_pids": sorted(matched_pids),
    }


def _empty_gpu_snapshot() -> dict[str, Any]:
    return {
        "available": False,
        "gpu_local_mb": None,
        "gpu_shared_mb": None,
        "adapter_local_mb": None,
        "adapter_shared_mb": None,
    }


def _empty_mem_snapshot() -> dict[str, Any]:
    return {
        "private_mb": 0.0,
        "working_set_mb": 0.0,
        "process_count": 0,
        "by_role": {},
        "gpu": _empty_gpu_snapshot(),
    }


def _max_optional(a: float | None, b: float | None) -> float | None:
    if a is None:
        return b
    if b is None:
        return a
    return a if a >= b else b


def _with_os_peak(
    role_vals: dict[str, Any],
    peak_vals: Mapping[str, Any] | None,
    cur_vals: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Carry the max `os_peak_private_mb` of `peak_vals` / `cur_vals` into `role_vals` when either has one."""
    best: float | None = None
    for vals in (peak_vals, cur_vals):
        if isinstance(vals, Mapping) and vals.get("os_peak_private_mb") is not None:
            best = _max_optional(best, float(vals["os_peak_private_mb"]))
    if best is not None:
        role_vals["os_peak_private_mb"] = best
    return role_vals


def merge_peak_snapshot(peak: Mapping[str, Any] | None, current: Mapping[str, Any]) -> dict[str, Any]:
    """Update a running peak host-memory + GPU-VRAM snapshot with a new `current` sample."""
    if not peak:
        cur_gpu = current.get("gpu") if isinstance(current.get("gpu"), Mapping) else _empty_gpu_snapshot()
        cur_roles = current.get("by_role") if isinstance(current.get("by_role"), Mapping) else {}
        return {
            "private_mb": float(current.get("private_mb", 0.0)),
            "working_set_mb": float(current.get("working_set_mb", 0.0)),
            "process_count": int(current.get("process_count", 0)),
            "by_role": {
                role: _with_os_peak(
                    {
                        "private_mb": float(vals.get("private_mb", 0.0)),
                        "working_set_mb": float(vals.get("working_set_mb", 0.0)),
                        "process_count": int(vals.get("process_count", 0)),
                    },
                    None,
                    vals,
                )
                for role, vals in cur_roles.items()
                if isinstance(vals, Mapping)
            },
            "gpu": {
                "available": bool(cur_gpu.get("available", False)),
                "gpu_local_mb": cur_gpu.get("gpu_local_mb"),
                "gpu_shared_mb": cur_gpu.get("gpu_shared_mb"),
                "adapter_local_mb": cur_gpu.get("adapter_local_mb"),
                "adapter_shared_mb": cur_gpu.get("adapter_shared_mb"),
            },
        }

    peak_roles_in = peak.get("by_role") if isinstance(peak.get("by_role"), Mapping) else {}
    cur_roles_in = current.get("by_role") if isinstance(current.get("by_role"), Mapping) else {}
    merged_roles: dict[str, dict[str, Any]] = {}
    for role in CHROME_ROLES:
        p_r = peak_roles_in.get(role)
        c_r = cur_roles_in.get(role)
        if not isinstance(p_r, Mapping) and not isinstance(c_r, Mapping):
            continue
        p_priv = float(p_r.get("private_mb", 0.0)) if isinstance(p_r, Mapping) else 0.0
        p_ws = float(p_r.get("working_set_mb", 0.0)) if isinstance(p_r, Mapping) else 0.0
        p_cnt = int(p_r.get("process_count", 0)) if isinstance(p_r, Mapping) else 0
        c_priv = float(c_r.get("private_mb", 0.0)) if isinstance(c_r, Mapping) else 0.0
        c_ws = float(c_r.get("working_set_mb", 0.0)) if isinstance(c_r, Mapping) else 0.0
        c_cnt = int(c_r.get("process_count", 0)) if isinstance(c_r, Mapping) else 0
        merged_roles[role] = _with_os_peak(
            {
                "private_mb": max(p_priv, c_priv),
                "working_set_mb": max(p_ws, c_ws),
                "process_count": max(p_cnt, c_cnt),
            },
            p_r,
            c_r,
        )

    p_gpu = peak.get("gpu") if isinstance(peak.get("gpu"), Mapping) else _empty_gpu_snapshot()
    c_gpu = current.get("gpu") if isinstance(current.get("gpu"), Mapping) else _empty_gpu_snapshot()
    gpu_avail = bool(p_gpu.get("available", False)) or bool(c_gpu.get("available", False))

    return {
        "private_mb": max(float(peak.get("private_mb", 0.0)), float(current.get("private_mb", 0.0))),
        "working_set_mb": max(
            float(peak.get("working_set_mb", 0.0)),
            float(current.get("working_set_mb", 0.0)),
        ),
        "process_count": max(int(peak.get("process_count", 0)), int(current.get("process_count", 0))),
        "by_role": merged_roles,
        "gpu": {
            "available": gpu_avail,
            "gpu_local_mb": _max_optional(p_gpu.get("gpu_local_mb"), c_gpu.get("gpu_local_mb")),
            "gpu_shared_mb": _max_optional(p_gpu.get("gpu_shared_mb"), c_gpu.get("gpu_shared_mb")),
            "adapter_local_mb": _max_optional(
                p_gpu.get("adapter_local_mb"),
                c_gpu.get("adapter_local_mb"),
            ),
            "adapter_shared_mb": _max_optional(
                p_gpu.get("adapter_shared_mb"),
                c_gpu.get("adapter_shared_mb"),
            ),
        },
    }


def format_host_memory_digest_line(summary: Mapping[str, Any] | None) -> str:
    """Format a compact single-line host RAM + GPU VRAM digest from `ChromeHostMemorySampler.summary()`."""
    if not isinstance(summary, Mapping) or not summary:
        return ""
    if not summary.get("available"):
        return "chrome_host_memory: unavailable"

    cur = summary.get("current") if isinstance(summary.get("current"), Mapping) else {}
    peak = summary.get("peak") if isinstance(summary.get("peak"), Mapping) else cur

    cur_priv = float(cur.get("private_mb", 0.0))
    peak_priv = float(peak.get("private_mb", cur_priv))
    cur_ws = float(cur.get("working_set_mb", 0.0))
    peak_ws = float(peak.get("working_set_mb", cur_ws))
    procs = int(cur.get("process_count", 0))

    parts = [
        f"private={cur_priv:.1f}MB (peak {peak_priv:.1f}MB)",
        f"ws={cur_ws:.1f}MB (peak {peak_ws:.1f}MB)",
        f"procs={procs}",
    ]

    roles_src = cur.get("by_role") if isinstance(cur.get("by_role"), Mapping) and cur.get("by_role") else peak.get("by_role")
    if isinstance(roles_src, Mapping) and roles_src:
        role_items = [
            f"{role}={float(roles_src[role].get('private_mb', 0.0)):.1f}MB"
            for role in CHROME_ROLES
            if role in roles_src and isinstance(roles_src[role], Mapping)
        ]
        if role_items:
            parts.append(f"roles=[{', '.join(role_items)}]")

    peak_roles = peak.get("by_role") if isinstance(peak.get("by_role"), Mapping) else {}
    os_peak_items = [
        f"{role}={float(peak_roles[role]['os_peak_private_mb']):.1f}MB"
        for role in CHROME_ROLES
        if isinstance(peak_roles.get(role), Mapping) and peak_roles[role].get("os_peak_private_mb") is not None
    ]
    if os_peak_items:
        parts.append(f"os_peak_private=[{', '.join(os_peak_items)}]")

    cur_gpu = cur.get("gpu") if isinstance(cur.get("gpu"), Mapping) else {}
    peak_gpu = peak.get("gpu") if isinstance(peak.get("gpu"), Mapping) else cur_gpu
    if cur_gpu.get("available") or peak_gpu.get("available"):
        loc = cur_gpu.get("gpu_local_mb")
        peak_loc = peak_gpu.get("gpu_local_mb")
        shr = cur_gpu.get("gpu_shared_mb")
        peak_shr = peak_gpu.get("gpu_shared_mb")
        if loc is not None:
            loc_str = f"{float(loc):.1f}MB"
            if peak_loc is not None:
                loc_str += f" (peak {float(peak_loc):.1f}MB)"
            parts.append(f"gpu_local={loc_str}")
        if shr is not None:
            shr_str = f"{float(shr):.1f}MB"
            if peak_shr is not None:
                shr_str += f" (peak {float(peak_shr):.1f}MB)"
            parts.append(f"gpu_shared={shr_str}")
        ad_loc = cur_gpu.get("adapter_local_mb")
        if ad_loc is not None:
            parts.append(f"adapter_local={float(ad_loc):.1f}MB")
    else:
        parts.append("gpu_vram=unavailable")

    return "chrome_host_memory: " + ", ".join(parts)


# ---------------------------------------------------------------------------
# Windows Win32 + PDH bindings (guarded for non-Windows)
# ---------------------------------------------------------------------------


def query_job_object_pids(job_handle: int | None) -> list[int]:
    """Query process IDs assigned to a Windows Job Object (`JobObjectBasicProcessIdList`)."""
    if sys.platform != "win32" or not job_handle:
        return []
    try:
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.QueryInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        k32.QueryInformationJobObject.restype = wintypes.BOOL

        capacity = 64
        ptr_size = ctypes.sizeof(ctypes.c_size_t)
        header_size = 8  # DWORD NumberOfAssignedProcesses + DWORD NumberOfProcessIdsInList
        for _ in range(4):
            buf_size = header_size + capacity * ptr_size
            buf = (ctypes.c_ubyte * buf_size)()
            ret_len = wintypes.DWORD(0)
            ok = k32.QueryInformationJobObject(
                wintypes.HANDLE(int(job_handle)),
                _JOB_OBJECT_BASIC_PROCESS_ID_LIST,
                ctypes.byref(buf),
                buf_size,
                ctypes.byref(ret_len),
            )
            err = ctypes.get_last_error()
            if not ok and err != _ERROR_MORE_DATA:
                return []
            assigned = ctypes.c_uint32.from_buffer(buf, 0).value
            in_list = ctypes.c_uint32.from_buffer(buf, 4).value
            if not ok and assigned > capacity:
                capacity = int(assigned) + 16
                continue
            if assigned > in_list and assigned > capacity:
                capacity = int(assigned) + 16
                continue
            count = min(int(in_list), capacity)
            pids: list[int] = []
            for idx in range(count):
                val = ctypes.c_size_t.from_buffer(buf, header_size + idx * ptr_size).value
                if val > 0:
                    pids.append(int(val))
            return sorted(set(pids))
    except (OSError, AttributeError, ValueError, TypeError):
        return []
    return []


def enumerate_windows_parent_map() -> tuple[dict[int, int], dict[int, str]]:
    """Walk all running processes via `CreateToolhelp32Snapshot`, returning `(parent_map, exe_names)`."""
    if sys.platform != "win32":
        return {}, {}
    try:
        from ctypes import wintypes

        class PROCESSENTRY32W(ctypes.Structure):
            _fields_ = [
                ("dwSize", wintypes.DWORD),
                ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", ctypes.c_long),
                ("dwFlags", wintypes.DWORD),
                ("szExeFile", ctypes.c_wchar * 260),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
        k32.Process32FirstW.restype = wintypes.BOOL
        k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
        k32.Process32NextW.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL

        snap = k32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
        invalid = wintypes.HANDLE(-1).value
        if not snap or snap == invalid:
            return {}, {}

        parents: dict[int, int] = {}
        names: dict[int, str] = {}
        try:
            entry = PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
            ok = k32.Process32FirstW(snap, ctypes.byref(entry))
            while ok:
                pid = int(entry.th32ProcessID)
                ppid = int(entry.th32ParentProcessID)
                if pid > 0:
                    parents[pid] = ppid
                    names[pid] = str(entry.szExeFile)
                ok = k32.Process32NextW(snap, ctypes.byref(entry))
        finally:
            k32.CloseHandle(snap)
        return parents, names
    except (OSError, AttributeError, ValueError):
        return {}, {}


def read_process_memory_bytes(pid: int) -> tuple[int, int, int] | None:
    """Read `(private_bytes, working_set_bytes, peak_private_bytes)` for `pid` via `GetProcessMemoryInfo`.

    `peak_private_bytes` is the OS-tracked lifetime peak of the process's private commit
    (`PeakPagefileUsage`), so a spike between two samples is still caught (#2419).
    """
    if sys.platform != "win32" or not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    try:
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL

        get_mem = getattr(k32, "K32GetProcessMemoryInfo", None)
        if get_mem is None:
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            get_mem = psapi.GetProcessMemoryInfo
        get_mem.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
            wintypes.DWORD,
        ]
        get_mem.restype = wintypes.BOOL

        handle = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            handle = k32.OpenProcess(_PROCESS_QUERY_INFORMATION | _PROCESS_VM_READ, False, pid)
        if not handle:
            return None
        try:
            counters = PROCESS_MEMORY_COUNTERS_EX()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
            if not get_mem(handle, ctypes.byref(counters), counters.cb):
                return None
            private_bytes = int(counters.PrivateUsage or counters.PagefileUsage)
            working_set_bytes = int(counters.WorkingSetSize)
            peak_private_bytes = max(private_bytes, int(counters.PeakPagefileUsage))
            return private_bytes, working_set_bytes, peak_private_bytes
        finally:
            k32.CloseHandle(handle)
    except (OSError, AttributeError, ValueError):
        return None


def parse_cim_process_command_lines_json(raw_json: str | None) -> dict[int, str]:
    """Parse JSON from PowerShell `Get-CimInstance Win32_Process | Select-Object ProcessId,CommandLine`."""
    if not isinstance(raw_json, str) or not raw_json.strip():
        return {}
    try:
        parsed = json.loads(raw_json)
    except (ValueError, TypeError):
        return {}
    entries: list[Any]
    if isinstance(parsed, Mapping):
        entries = [parsed]
    elif isinstance(parsed, list):
        entries = parsed
    else:
        return {}
    out: dict[int, str] = {}
    for item in entries:
        if not isinstance(item, Mapping):
            continue
        raw_pid = item.get("ProcessId")
        if raw_pid is None:
            raw_pid = item.get("processId")
        if isinstance(raw_pid, bool):
            continue
        try:
            pid = int(raw_pid)
        except (TypeError, ValueError):
            continue
        if pid <= 0:
            continue
        cmdline = item.get("CommandLine")
        if cmdline is None:
            cmdline = item.get("commandLine")
        if isinstance(cmdline, str) and cmdline.strip():
            out[pid] = cmdline
    return out


def read_process_command_line(pid: int) -> str | None:
    """Read a Windows process's command line via `NtQueryInformationProcess(ProcessCommandLineInformation)`."""
    if sys.platform != "win32" or not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    try:
        from ctypes import wintypes

        class _UNICODE_STRING(ctypes.Structure):
            _fields_ = [
                ("Length", wintypes.USHORT),
                ("MaximumLength", wintypes.USHORT),
                ("Buffer", ctypes.c_void_p),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL

        ntdll = ctypes.WinDLL("ntdll", use_last_error=True)
        ntdll.NtQueryInformationProcess.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.ULONG,
            ctypes.POINTER(wintypes.ULONG),
        ]
        ntdll.NtQueryInformationProcess.restype = ctypes.c_long

        handle = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            handle = k32.OpenProcess(_PROCESS_QUERY_INFORMATION, False, pid)
        if not handle:
            return None
        try:
            ret_len = wintypes.ULONG(0)
            buf_size = 512
            for _ in range(4):
                if buf_size <= 0 or buf_size > _MAX_CMDLINE_BUFFER_BYTES:
                    return None
                buf = (ctypes.c_ubyte * buf_size)()
                status = ntdll.NtQueryInformationProcess(
                    handle,
                    _PROCESS_COMMAND_LINE_INFORMATION,
                    ctypes.byref(buf),
                    buf_size,
                    ctypes.byref(ret_len),
                )
                ustatus = int(status) & 0xFFFFFFFF
                if ustatus == _STATUS_SUCCESS:
                    if buf_size < ctypes.sizeof(_UNICODE_STRING):
                        return None
                    us = _UNICODE_STRING.from_buffer(buf)
                    byte_len = int(us.Length)
                    buf_ptr = us.Buffer
                    if not buf_ptr or byte_len <= 0:
                        return ""
                    base_addr = ctypes.addressof(buf)
                    if buf_ptr < base_addr or (buf_ptr + byte_len) > (base_addr + buf_size):
                        return None
                    return ctypes.wstring_at(buf_ptr, byte_len // 2)
                if ustatus in (
                    _STATUS_INFO_LENGTH_MISMATCH,
                    _STATUS_BUFFER_TOO_SMALL,
                    _STATUS_BUFFER_OVERFLOW,
                ):
                    needed = int(ret_len.value)
                    if needed <= buf_size:
                        needed = buf_size * 2
                    else:
                        needed += 64
                    buf_size = needed
                    continue
                return None
        finally:
            k32.CloseHandle(handle)
    except (OSError, AttributeError, ValueError, TypeError):
        return None
    return None


def query_windows_process_command_lines_cim(
    pids: Collection[int] | None = None,
    *,
    timeout_s: float = 3.0,
) -> dict[int, str]:
    """Fallback batch Windows command-line lookup via PowerShell `Get-CimInstance Win32_Process`."""
    if sys.platform != "win32":
        return {}
    clean_pids: list[int] | None = None
    if pids is not None:
        clean_pids = sorted(
            {int(p) for p in pids if isinstance(p, int) and not isinstance(p, bool) and p > 0}
        )
        if not clean_pids:
            return {}
    if clean_pids is not None and len(clean_pids) <= 64:
        wql_filter = " OR ".join(f"ProcessId={pid}" for pid in clean_pids)
    else:
        wql_filter = "Name='chrome.exe' OR Name='msedge.exe' OR Name='chromium.exe'"
    ps_cmd = (
        f"Get-CimInstance Win32_Process -Filter \"{wql_filter}\" "
        "| Select-Object ProcessId,CommandLine "
        "| ConvertTo-Json -Compress"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=max(0.5, float(timeout_s)),
            creationflags=_WIN_CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}
    if proc.returncode != 0 or not proc.stdout:
        return {}
    parsed = parse_cim_process_command_lines_json(proc.stdout)
    if clean_pids is not None:
        allowed = set(clean_pids)
        return {pid: cmd for pid, cmd in parsed.items() if pid in allowed}
    return parsed


class _PdhGpuMemoryReader:
    """Guarded Windows `pdh.dll` reader for GPU Process Memory + GPU Adapter Memory."""

    def __init__(self) -> None:
        self._pdh: Any = None
        self._query: Any = None
        self._counters: dict[str, Any] = {}
        self._available = False
        self._initialized = False

    def _init_if_needed(self) -> bool:
        if self._initialized:
            return self._available
        self._initialized = True
        if sys.platform != "win32":
            return False
        try:
            from ctypes import wintypes

            pdh = ctypes.WinDLL("pdh", use_last_error=True)
            pdh.PdhOpenQueryW.argtypes = [wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(wintypes.HANDLE)]
            pdh.PdhOpenQueryW.restype = wintypes.LONG
            pdh.PdhCloseQuery.argtypes = [wintypes.HANDLE]
            pdh.PdhCloseQuery.restype = wintypes.LONG
            pdh.PdhCollectQueryData.argtypes = [wintypes.HANDLE]
            pdh.PdhCollectQueryData.restype = wintypes.LONG

            add_counter = getattr(pdh, "PdhAddEnglishCounterW", None)
            if add_counter is None:
                add_counter = pdh.PdhAddCounterW
            add_counter.argtypes = [
                wintypes.HANDLE,
                wintypes.LPCWSTR,
                ctypes.c_size_t,
                ctypes.POINTER(wintypes.HANDLE),
            ]
            add_counter.restype = wintypes.LONG

            pdh.PdhGetFormattedCounterArrayW.argtypes = [
                wintypes.HANDLE,
                wintypes.DWORD,
                ctypes.POINTER(wintypes.DWORD),
                ctypes.POINTER(wintypes.DWORD),
                ctypes.c_void_p,
            ]
            pdh.PdhGetFormattedCounterArrayW.restype = wintypes.LONG

            query = wintypes.HANDLE()
            if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) != 0:
                return False

            counter_specs = (
                ("proc_dedicated", PDH_GPU_PROC_DEDICATED_WILDCARD),
                ("proc_shared", PDH_GPU_PROC_SHARED_WILDCARD),
                ("adapter_dedicated", PDH_GPU_ADAPTER_DEDICATED_WILDCARD),
                ("adapter_shared", PDH_GPU_ADAPTER_SHARED_WILDCARD),
            )
            handles: dict[str, Any] = {}
            for key, path in counter_specs:
                h = wintypes.HANDLE()
                if add_counter(query, path, 0, ctypes.byref(h)) == 0:
                    handles[key] = h

            if not handles:
                pdh.PdhCloseQuery(query)
                return False

            self._pdh = pdh
            self._query = query
            self._counters = handles
            self._available = True
            return True
        except (OSError, AttributeError, ValueError):
            self._available = False
            return False

    def _read_counter_array(self, handle: Any) -> dict[str, int] | None:
        if not self._available or self._pdh is None:
            return None
        try:
            from ctypes import wintypes

            class _PDH_FMT_VALUE_UNION(ctypes.Union):
                _fields_ = [
                    ("longValue", wintypes.LONG),
                    ("doubleValue", ctypes.c_double),
                    ("largeValue", ctypes.c_int64),
                    ("AnsiStringValue", wintypes.LPCSTR),
                    ("WideStringValue", wintypes.LPCWSTR),
                ]

            class _PDH_FMT_COUNTERVALUE(ctypes.Structure):
                _fields_ = [
                    ("CStatus", wintypes.DWORD),
                    ("u", _PDH_FMT_VALUE_UNION),
                ]

            class _PDH_FMT_COUNTERVALUE_ITEM_W(ctypes.Structure):
                _fields_ = [
                    ("szName", wintypes.LPWSTR),
                    ("FmtValue", _PDH_FMT_COUNTERVALUE),
                ]

            buf_size = wintypes.DWORD(0)
            item_count = wintypes.DWORD(0)
            status = self._pdh.PdhGetFormattedCounterArrayW(
                handle,
                _PDH_FMT_LARGE,
                ctypes.byref(buf_size),
                ctypes.byref(item_count),
                None,
            )
            # Mask to unsigned 32-bit for PDH_MORE_DATA comparison
            if (status & 0xFFFFFFFF) != _PDH_MORE_DATA or buf_size.value == 0:
                return {} if status == 0 else None

            raw_buf = (ctypes.c_ubyte * buf_size.value)()
            status = self._pdh.PdhGetFormattedCounterArrayW(
                handle,
                _PDH_FMT_LARGE,
                ctypes.byref(buf_size),
                ctypes.byref(item_count),
                ctypes.byref(raw_buf),
            )
            if status != 0:
                return None

            item_size = ctypes.sizeof(_PDH_FMT_COUNTERVALUE_ITEM_W)
            results: dict[str, int] = {}
            max_items = min(int(item_count.value), buf_size.value // item_size)
            for idx in range(max_items):
                item = _PDH_FMT_COUNTERVALUE_ITEM_W.from_buffer(raw_buf, idx * item_size)
                cstatus = int(item.FmtValue.CStatus)
                if cstatus not in (_PDH_CSTATUS_VALID_DATA, _PDH_CSTATUS_NEW_DATA):
                    continue
                name = item.szName or ""
                val = int(item.FmtValue.u.largeValue)
                if name and val >= 0:
                    results[name] = results.get(name, 0) + val
            return results
        except (OSError, AttributeError, ValueError):
            return None

    def read(
        self,
        *,
        target_pids: Collection[int] | None = None,
        gpu_pids: Collection[int] | None = None,
    ) -> dict[str, Any]:
        if not self._init_if_needed():
            return aggregate_gpu_memory_counters(None, None)
        try:
            if self._pdh.PdhCollectQueryData(self._query) != 0:
                return aggregate_gpu_memory_counters(None, None)
            proc_ded = (
                self._read_counter_array(self._counters["proc_dedicated"])
                if "proc_dedicated" in self._counters
                else None
            )
            proc_shr = (
                self._read_counter_array(self._counters["proc_shared"])
                if "proc_shared" in self._counters
                else None
            )
            ad_ded = (
                self._read_counter_array(self._counters["adapter_dedicated"])
                if "adapter_dedicated" in self._counters
                else None
            )
            ad_shr = (
                self._read_counter_array(self._counters["adapter_shared"])
                if "adapter_shared" in self._counters
                else None
            )
            return aggregate_gpu_memory_counters(
                proc_ded,
                proc_shr,
                adapter_dedicated_bytes=ad_ded,
                adapter_shared_bytes=ad_shr,
                target_pids=target_pids,
                gpu_pids=gpu_pids,
            )
        except (OSError, AttributeError, ValueError):
            return aggregate_gpu_memory_counters(None, None)

    def close(self) -> None:
        if self._pdh is not None and self._query is not None:
            try:
                self._pdh.PdhCloseQuery(self._query)
            except (OSError, AttributeError, ValueError):
                pass
        self._query = None
        self._counters = {}
        self._available = False

    def __del__(self) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Public Sampler
# ---------------------------------------------------------------------------


PidProvider = Callable[[], Sequence[int]]
MemoryReader = Callable[[int], tuple[int, ...] | None]
GpuReader = Callable[[Collection[int], Collection[int]], Mapping[str, Any]]
CmdlineReader = Callable[[int], str | None]
CmdlineBatchReader = Callable[[Sequence[int]], Mapping[int, str]]


class ChromeHostMemorySampler:
    """Stateful Windows Chrome process-tree RAM + GPU VRAM sampler.

    Tracks `current` and `peak` private/working-set RAM (total and per Chrome role)
    along with PDH GPU Dedicated (local) and Shared VRAM.

    On non-Windows hosts (when no custom `pid_provider`/`memory_reader` is injected),
    safely degrades to `available: False` without raising.
    """

    def __init__(
        self,
        *,
        job_handle: int | None = None,
        root_pid: int | None = None,
        role_map: Mapping[int, str] | None = None,
        cmdline_map: Mapping[int, str] | None = None,
        pid_provider: PidProvider | None = None,
        memory_reader: MemoryReader | None = None,
        gpu_reader: GpuReader | None = None,
        cmdline_reader: CmdlineReader | None = None,
        cmdline_batch_reader: CmdlineBatchReader | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._job_handle = job_handle
        self._root_pid = root_pid
        self._role_map: dict[int, str] = {}
        if role_map:
            self.update_role_map(role_map)
        self._cmdline_map: dict[int, str] = dict(cmdline_map) if cmdline_map else {}
        self._auto_cmdline_map: dict[int, str] = {}
        self._cmdline_fallback_attempted: set[int] = set()
        self._pid_provider = pid_provider
        self._memory_reader = memory_reader
        self._gpu_reader = gpu_reader
        self._cmdline_reader = cmdline_reader
        self._cmdline_batch_reader = cmdline_batch_reader
        self._pdh_reader: _PdhGpuMemoryReader | None = None
        self._clock = clock

        self._sample_count = 0
        self._last_sample_at: float | None = None
        self._current: dict[str, Any] = _empty_mem_snapshot()
        self._peak: dict[str, Any] | None = None
        self._available = (
            sys.platform == "win32"
            or pid_provider is not None
            or memory_reader is not None
            or gpu_reader is not None
        )

    def update_role_map(self, role_map: Mapping[int, str]) -> None:
        """Merge additional `{pid: role}` mappings (e.g. from CDP `SystemInfo.getProcessInfo`)."""
        for pid, role in role_map.items():
            if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
                self._role_map[pid] = normalize_chrome_role(role)

    def set_pid_role(self, pid: int, role: str) -> None:
        """Assign or update the Chrome role for one PID."""
        if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
            self._role_map[pid] = normalize_chrome_role(role)

    def _collect_pids(self) -> list[int]:
        if self._pid_provider is not None:
            raw = self._pid_provider()
            return sorted(
                {int(p) for p in raw if isinstance(p, int) and not isinstance(p, bool) and p > 0}
            )
        if sys.platform != "win32":
            return []
        if self._job_handle:
            job_pids = query_job_object_pids(self._job_handle)
            if job_pids:
                return job_pids
        if self._root_pid is not None and self._root_pid > 0:
            parent_map, _ = enumerate_windows_parent_map()
            if self._root_pid in parent_map:
                return collect_descendant_pids(self._root_pid, parent_map)
            return [self._root_pid]
        return []

    def _read_gpu(self, target_pids: Sequence[int], gpu_pids: Sequence[int]) -> dict[str, Any]:
        if self._gpu_reader is not None:
            raw = self._gpu_reader(target_pids, gpu_pids)
            if not isinstance(raw, Mapping) or not raw.get("available"):
                return _empty_gpu_snapshot()
            return {
                "available": True,
                "gpu_local_mb": (
                    round(float(raw["gpu_local_mb"]), 2)
                    if isinstance(raw.get("gpu_local_mb"), (int, float))
                    and not isinstance(raw.get("gpu_local_mb"), bool)
                    and math.isfinite(float(raw["gpu_local_mb"]))
                    else None
                ),
                "gpu_shared_mb": (
                    round(float(raw["gpu_shared_mb"]), 2)
                    if isinstance(raw.get("gpu_shared_mb"), (int, float))
                    and not isinstance(raw.get("gpu_shared_mb"), bool)
                    and math.isfinite(float(raw["gpu_shared_mb"]))
                    else None
                ),
                "adapter_local_mb": (
                    round(float(raw["adapter_local_mb"]), 2)
                    if isinstance(raw.get("adapter_local_mb"), (int, float))
                    and not isinstance(raw.get("adapter_local_mb"), bool)
                    and math.isfinite(float(raw["adapter_local_mb"]))
                    else None
                ),
                "adapter_shared_mb": (
                    round(float(raw["adapter_shared_mb"]), 2)
                    if isinstance(raw.get("adapter_shared_mb"), (int, float))
                    and not isinstance(raw.get("adapter_shared_mb"), bool)
                    and math.isfinite(float(raw["adapter_shared_mb"]))
                    else None
                ),
            }
        if sys.platform != "win32":
            return _empty_gpu_snapshot()
        if self._pdh_reader is None:
            self._pdh_reader = _PdhGpuMemoryReader()
        res = self._pdh_reader.read(target_pids=target_pids, gpu_pids=gpu_pids)
        return {
            "available": bool(res.get("available", False)),
            "gpu_local_mb": res.get("gpu_local_mb"),
            "gpu_shared_mb": res.get("gpu_shared_mb"),
            "adapter_local_mb": res.get("adapter_local_mb"),
            "adapter_shared_mb": res.get("adapter_shared_mb"),
        }

    def _resolve_command_lines(self, pids: Sequence[int]) -> dict[int, str]:
        """Resolve and cache command lines for active PIDs without unbounded cache growth."""
        active_set = set(pids)
        if self._auto_cmdline_map:
            self._auto_cmdline_map = {
                pid: cmd for pid, cmd in self._auto_cmdline_map.items() if pid in active_set
            }
        if self._cmdline_fallback_attempted:
            self._cmdline_fallback_attempted.intersection_update(active_set)

        missing_pids = [
            pid
            for pid in pids
            if pid not in self._role_map
            and pid not in self._cmdline_map
            and pid not in self._auto_cmdline_map
            and (self._root_pid is None or pid != self._root_pid)
        ]

        if missing_pids:
            use_native_win32 = (
                sys.platform == "win32"
                and self._pid_provider is None
                and self._cmdline_reader is None
                and self._cmdline_batch_reader is None
            )
            single_reader: CmdlineReader | None = (
                self._cmdline_reader
                if self._cmdline_reader is not None
                else (read_process_command_line if use_native_win32 else None)
            )
            still_missing: list[int] = []
            if single_reader is not None:
                for pid in missing_pids:
                    try:
                        cmd = single_reader(pid)
                    except Exception:
                        cmd = None
                    if isinstance(cmd, str) and cmd.strip():
                        self._auto_cmdline_map[pid] = cmd
                    else:
                        still_missing.append(pid)
            else:
                still_missing = list(missing_pids)

            batch_missing = [pid for pid in still_missing if pid not in self._cmdline_fallback_attempted]
            if batch_missing:
                batch_reader: CmdlineBatchReader | None = (
                    self._cmdline_batch_reader
                    if self._cmdline_batch_reader is not None
                    else (query_windows_process_command_lines_cim if use_native_win32 else None)
                )
                if batch_reader is not None:
                    self._cmdline_fallback_attempted.update(batch_missing)
                    try:
                        batch_res = batch_reader(batch_missing)
                    except Exception:
                        batch_res = {}
                    if isinstance(batch_res, Mapping):
                        for pid, cmd in batch_res.items():
                            if (
                                isinstance(pid, int)
                                and not isinstance(pid, bool)
                                and pid in active_set
                                and isinstance(cmd, str)
                                and cmd.strip()
                            ):
                                self._auto_cmdline_map[pid] = cmd

        if not self._auto_cmdline_map:
            return self._cmdline_map
        if not self._cmdline_map:
            return self._auto_cmdline_map
        merged = dict(self._auto_cmdline_map)
        merged.update(self._cmdline_map)
        return merged

    def sample(self) -> dict[str, Any]:
        """Take one process-tree RAM + GPU VRAM sample and update current/peak state."""
        if not self._available:
            return _empty_mem_snapshot()

        pids = self._collect_pids()
        effective_cmdlines = self._resolve_command_lines(pids)
        reader = self._memory_reader or read_process_memory_bytes
        pid_mem: dict[int, tuple[int, ...]] = {}
        gpu_pids: list[int] = []
        for pid in pids:
            mem = reader(pid)
            if mem is not None:
                pid_mem[pid] = mem
            role = classify_chrome_role(
                pid,
                root_pid=self._root_pid,
                role_map=self._role_map,
                command_line=effective_cmdlines.get(pid),
            )
            if role == "gpu_process":
                gpu_pids.append(pid)

        agg = aggregate_process_memory(
            pid_mem,
            root_pid=self._root_pid,
            role_map=self._role_map,
            cmdline_map=effective_cmdlines,
        )
        agg["gpu"] = self._read_gpu(pids, gpu_pids)

        self._current = agg
        self._peak = merge_peak_snapshot(self._peak, agg)
        self._sample_count += 1
        self._last_sample_at = float(self._clock())
        return dict(agg)

    def summary(self) -> dict[str, Any]:
        """Return a sanitized, JSON-serializable summary of current and peak RAM/VRAM."""
        if not self._available:
            return {
                "available": False,
                "sample_count": 0,
                "current": _empty_mem_snapshot(),
                "peak": _empty_mem_snapshot(),
            }
        return {
            "available": True,
            "sample_count": self._sample_count,
            "current": self._current,
            "peak": self._peak if self._peak is not None else _empty_mem_snapshot(),
        }

    def format_digest_line(self) -> str:
        """Render a concise single-line digest string for `digest.txt` / stdout."""
        return format_host_memory_digest_line(self.summary())

    def close(self) -> None:
        if self._pdh_reader is not None:
            self._pdh_reader.close()
            self._pdh_reader = None

    def __enter__(self) -> "ChromeHostMemorySampler":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
