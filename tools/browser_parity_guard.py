#!/usr/bin/env python3
"""Browser-parity guardrail checks for native and browser boot/diagnostic reports.

Detects regressions that silently pass on native Windows (OS threads, local disk,
unbounded VRAM/RAM) but crash or stall under Chrome + Wasm64 + WebGPU:
  - Excessive thread / pthread counts (>48 warn, >64 critical), including host_memory.peak/end.threads.count
  - Peak GPU / VRAM memory (>2.0 GiB warn, >3.0 GiB critical, including host_memory.peak/end.gpu.local_usage)
    and texture churn (>2.0x warn)
  - Peak host private RAM (>8.0 GiB warn, >12.0 GiB critical; prefers host_memory.peak/end.process.private
    over legacy memory_budget.host_private_bytes)
  - Concurrent pipeline compile bursts (>8 in-flight warn via host_memory.compile.max_in_flight)
  - Live runtime browser_parity_limit hard-stop faults (critical)
  - DirectStorage worker stalls (>30 s critical, matching sub_142215A60 hang watchdog)
  - HTTPFS read amplification (>2.0x when >=64 MiB transferred, warn)
  - WebGPU per-stage binding-limit overflows (critical), validation/device errors (critical),
    and auto-layout fallbacks (warn)
  - 30 s title hang watchdog trap (0x142215C40 / sub_142215A60, critical)
  - Lost-wakeup blocked_waits (signaled_for_waiter=true, critical) and >30 s blocked waits (warn)

All outputs hold counts, ratios, byte totals, addresses, and symbol names only (no host paths
or game bytes). Clean reports or reports lacking relevant telemetry produce zero findings.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

Severity = Literal["warn", "critical"]

_KIB = 1024
_MIB = 1024**2
_GIB = 1024**3

_LIMIT_FAULT_KINDS = frozenset({"stop_requested", "dispatch_limit", "wall_time_limit"})
_DSTORAGE_BUSY_RE = re.compile(r"worker\s+busy\s+([0-9]+(?:\.[0-9]+)?)\s*ms\b", re.IGNORECASE)


@dataclass(frozen=True)
class BrowserParityThresholds:
    """Configurable budgets matching Chrome Wasm64 + WebGPU runtime constraints."""

    max_threads_warn: int = 48
    max_threads_crit: int = 64
    max_peak_vram_bytes_warn: int = 2 * _GIB
    max_peak_vram_bytes_crit: int = 3 * _GIB
    max_texture_churn_ratio_warn: float = 2.0
    min_live_texture_bytes_for_churn: int = 256 * _MIB
    max_dstorage_busy_ms_warn: float = 30_000.0
    max_read_amp_warn: float = 2.0
    min_bytes_transferred_for_read_amp: int = 64 * _MIB
    max_binding_limit_pipelines_warn: int = 1
    watchdog_fault_va: int = 0x142215C40
    watchdog_function_va: int = 0x142215A60
    max_long_blocked_wait_ms_warn: float = 30_000.0
    max_host_private_bytes_warn: int = 8 * _GIB
    max_host_private_bytes_crit: int = 12 * _GIB
    max_compile_in_flight_warn: int = 8


@dataclass(frozen=True)
class BrowserParityFinding:
    """One structured browser-parity guardrail finding."""

    code: str
    severity: Severity
    metric: str
    value: Any
    threshold: Any
    summary: str
    hint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "metric": self.metric,
            "value": self.value,
            "threshold": self.threshold,
            "summary": self.summary,
            "hint": self.hint,
        }


@dataclass(frozen=True)
class BrowserParityEnforcement:
    """Outcome of enforcing browser-parity limits against a boot/diagnostic report."""

    exit_code: int
    banner: str
    findings: list[BrowserParityFinding]
    breached: list[BrowserParityFinding]

    @property
    def failed(self) -> bool:
        return self.exit_code != 0


def _d(v: Any) -> Mapping[str, Any]:
    return v if isinstance(v, Mapping) else {}


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        f = float(v)
        return f if math.isfinite(f) and f >= 0.0 else None
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return None
        try:
            if s.lower().startswith("0x"):
                n = int(s, 16)
                return float(n) if n >= 0 else None
            f = float(s)
            return f if math.isfinite(f) and f >= 0.0 else None
        except ValueError:
            return None
    return None


def _whole_int(v: Any) -> int | None:
    n = _num(v)
    if n is None or not n.is_integer():
        return None
    return int(n)


def _va(v: Any) -> int | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int):
        return v if v >= 0 else None
    if isinstance(v, str):
        s = v.strip().lower()
        if s.startswith("0x"):
            try:
                val = int(s, 16)
                return val if val >= 0 else None
            except ValueError:
                return None
    return None


def _fmt_bytes_gib(n: float) -> str:
    if n >= _GIB:
        return f"{n / _GIB:.2f} GiB"
    if n >= _MIB:
        return f"{n / _MIB:.1f} MiB"
    if n >= _KIB:
        return f"{n / _KIB:.1f} KiB"
    return f"{int(n)} B"


def _runtime_diag_containers(report: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Return candidate containers that may hold runtime diagnostics (dstorage, blocked_waits, live_threads)."""
    boot_diag = _d(report.get("bootDiagnostics"))
    boot_state = _d(report.get("boot_state"))
    boot_state_camel = _d(report.get("bootState"))
    cands = (
        report,
        _d(report.get("runtime_diagnostics")),
        _d(report.get("runtimeDiagnostics")),
        _d(boot_diag.get("runtimeDiagnostics")),
        _d(boot_diag.get("runtime_diagnostics")),
        _d(boot_state.get("runtimeDiagnostics")),
        _d(boot_state.get("runtime_diagnostics")),
        _d(boot_state_camel.get("runtimeDiagnostics")),
        _d(boot_state_camel.get("runtime_diagnostics")),
    )
    return [c for c in cands if c]


def _extract_blocked_waits(report: Mapping[str, Any]) -> tuple[list[Mapping[str, Any]], int]:
    """Return (wait_entries, total_wait_count) from the first populated blocked_waits source."""
    for container in _runtime_diag_containers(report):
        raw = container.get("blocked_waits")
        if isinstance(raw, list) and raw:
            entries = [e for e in raw if isinstance(e, Mapping)]
            if entries:
                return entries, len(entries)
        elif isinstance(raw, Mapping) and raw:
            longest = [e for e in (raw.get("longest") or []) if isinstance(e, Mapping)]
            total = _whole_int(raw.get("total"))
            if longest or (total is not None and total > 0):
                return longest, max(total or 0, len(longest))
    return [], 0


def _thread_meta(src: Mapping[str, Any], wasm_eq: int) -> dict[str, Any]:
    meta: dict[str, Any] = {"wasm_eq": wasm_eq}
    for dst, key in (
        ("guest", "guest"),
        ("exe", "exe"),
        ("native_only", "native_only"),
        ("external_dll", "external_dll"),
        ("total", "count"),
    ):
        val = _whole_int(src.get(key))
        if val is not None:
            meta[dst] = val
    by_mod = _d(src.get("by_module"))
    if by_mod:
        ranked_items: list[tuple[str, int]] = []
        for mod_name, raw_cnt in by_mod.items():
            cnt = _whole_int(raw_cnt)
            if cnt is not None and cnt > 0:
                ranked_items.append((str(mod_name), cnt))
        ranked_items.sort(key=lambda kv: (-kv[1], kv[0]))
        if ranked_items:
            meta["top_modules"] = ranked_items[:4]
    return meta


def _format_thread_breakdown_detail(meta: Mapping[str, Any]) -> str:
    if not meta:
        return ""
    parts: list[str] = []
    for key in ("wasm_eq", "guest", "runtime", "allowance", "external_dll", "total"):
        val = meta.get(key)
        if isinstance(val, int):
            parts.append(f"{key}={val}")
    top = meta.get("top_modules")
    if isinstance(top, list) and top:
        mod_str = ", ".join(f"{name}={cnt}" for name, cnt in top)
        parts.append(f"top: {mod_str}")
    return f" ({', '.join(parts)})" if parts else ""


def _host_memory_os_thread_context(report: Mapping[str, Any]) -> dict[str, Any]:
    hm = _d(report.get("host_memory"))
    if not hm:
        return {}
    for sample_key in ("peak", "end"):
        sample = _d(hm.get(sample_key))
        for threads_key in ("threads", "thread_stacks"):
            src = _d(sample.get(threads_key))
            if not src:
                continue
            ctx: dict[str, Any] = {}
            ext = _whole_int(src.get("external_dll"))
            if ext is not None:
                ctx["external_dll"] = ext
            total = _whole_int(src.get("count"))
            if total is not None:
                ctx["total"] = total
            by_mod = _d(src.get("by_module"))
            if by_mod:
                ranked_items: list[tuple[str, int]] = []
                for mod_name, raw_cnt in by_mod.items():
                    cnt = _whole_int(raw_cnt)
                    if cnt is not None and cnt > 0:
                        ranked_items.append((str(mod_name), cnt))
                ranked_items.sort(key=lambda kv: (-kv[1], kv[0]))
                if ranked_items:
                    ctx["top_modules"] = ranked_items[:4]
            if ctx:
                return ctx
    return {}


def _extract_thread_peak(report: Mapping[str, Any]) -> tuple[int | None, str, dict[str, Any]]:
    # Exact lock-free Wasm64 em-pthread peak emitted by native boot (`wasm_threads.peak`) takes
    # priority over OS thread snapshots (`host_memory.peak.threads.*`) so Dawn's statically-linked
    # GPU-process WorkerTaskPool does not false-trigger the 64-thread Chrome Wasm64 ceiling.
    wt = _d(report.get("wasm_threads"))
    wt_peak = _whole_int(wt.get("peak"))
    if wt_peak is not None and wt_peak > 0:
        meta: dict[str, Any] = {"wasm_eq": wt_peak}
        for dst, key in (
            ("guest", "guest_peak"),
            ("runtime", "runtime_peak"),
            ("allowance", "allowance"),
        ):
            val = _whole_int(wt.get(key))
            if val is not None:
                meta[dst] = val
        meta.update(_host_memory_os_thread_context(report))
        return wt_peak, "wasm_threads.peak", meta

    best: int | None = None
    best_metric = ""
    best_meta: dict[str, Any] = {}

    def consider(val: int | None, metric: str, meta: dict[str, Any] | None = None) -> None:
        nonlocal best, best_metric, best_meta
        if val is None or val <= 0:
            return
        if best is None or val > best:
            best = val
            best_metric = metric
            best_meta = dict(meta) if meta else {}

    threads = report.get("threads")
    if isinstance(threads, list) and threads:
        consider(len(threads), "threads.count")
    elif isinstance(threads, Mapping):
        wasm_eq = _whole_int(threads.get("wasm_equivalent"))
        if wasm_eq is not None and wasm_eq > 0:
            consider(wasm_eq, "threads.wasm_equivalent", _thread_meta(threads, wasm_eq))
        else:
            for k in ("peak", "created", "active", "live", "count", "total"):
                consider(_whole_int(threads.get(k)), f"threads.{k}")

    summary = _d(report.get("summary"))
    extra = _d(report.get("extra"))
    boot_diag = _d(report.get("bootDiagnostics"))
    boot_snap = _d(boot_diag.get("bootSnapshot"))
    boot_state = _d(report.get("boot_state"))
    boot_state_camel = _d(report.get("bootState"))
    telemetry = _d(report.get("telemetry"))
    perf = _d(report.get("perf"))

    pthread_sources: tuple[tuple[str, Mapping[str, Any]], ...] = (
        ("", report),
        ("summary", summary),
        ("pthread", _d(report.get("pthread"))),
        ("telemetry.pthread", _d(telemetry.get("pthread"))),
        ("extra", extra),
        ("extra.pthread", _d(extra.get("pthread"))),
        ("bootSnapshot", boot_snap),
        ("bootSnapshot.pthread", _d(boot_snap.get("pthread"))),
        ("boot_state", boot_state),
        ("boot_state.pthread", _d(boot_state.get("pthread"))),
        ("bootState", boot_state_camel),
        ("bootState.pthread", _d(boot_state_camel.get("pthread"))),
        ("perf", perf),
        ("perf.pthread", _d(perf.get("pthread"))),
    )
    for prefix, src in pthread_sources:
        if not src:
            continue
        for key in ("pthreadPeakCount", "pthreadActiveCount", "pthreadSpawnedCount", "pthread_peak", "pthread_active"):
            val = _whole_int(src.get(key))
            if val is not None:
                metric = f"{prefix}.{key}" if prefix else key
                consider(val, metric)

    for container in _runtime_diag_containers(report):
        lt = container.get("live_threads")
        if isinstance(lt, list) and lt:
            consider(len(lt), "live_threads.count")
        elif isinstance(lt, Mapping):
            consider(_whole_int(lt.get("total")), "live_threads.total")

    # Native host_memory attribution (#2622 / #2419): prefer threads.wasm_equivalent when present
    # (guest + runtime/os + runtime/gpu, excluding external Windows/GPU driver DLL threads),
    # falling back to raw threads.count on older reports.
    hm = _d(report.get("host_memory"))
    if hm:
        for sample_key in ("peak", "end"):
            sample = _d(hm.get(sample_key))
            hm_threads = _d(sample.get("threads"))
            if hm_threads:
                wasm_eq = _whole_int(hm_threads.get("wasm_equivalent"))
                if wasm_eq is not None and wasm_eq > 0:
                    consider(
                        wasm_eq,
                        f"host_memory.{sample_key}.threads.wasm_equivalent",
                        _thread_meta(hm_threads, wasm_eq),
                    )
                else:
                    consider(_whole_int(hm_threads.get("count")), f"host_memory.{sample_key}.threads.count")
            hm_stacks = _d(sample.get("thread_stacks"))
            if hm_stacks:
                wasm_eq = _whole_int(hm_stacks.get("wasm_equivalent"))
                if wasm_eq is not None and wasm_eq > 0:
                    consider(
                        wasm_eq,
                        f"host_memory.{sample_key}.thread_stacks.wasm_equivalent",
                        _thread_meta(hm_stacks, wasm_eq),
                    )
                else:
                    consider(_whole_int(hm_stacks.get("count")), f"host_memory.{sample_key}.thread_stacks.count")

    # Fallback when explicit thread counts are absent: blocked_waits + active threads.
    if best is None:
        _, blocked_total = _extract_blocked_waits(report)
        active_extra = 0
        for container in _runtime_diag_containers(report):
            lt = _d(container.get("live_threads"))
            n = _whole_int(lt.get("not_in_blocked_waits_count"))
            if n is None and isinstance(lt.get("not_in_blocked_waits"), list):
                n = len(lt["not_in_blocked_waits"])
            if n is not None and n > active_extra:
                active_extra = n
        if blocked_total + active_extra > 0:
            consider(blocked_total + active_extra, "blocked_waits+active_threads")

    return best, best_metric, best_meta


def _gpu_memory_sources(report: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    summary = _d(report.get("summary"))
    extra = _d(report.get("extra"))
    boot_diag = _d(report.get("bootDiagnostics"))
    boot_snap = _d(boot_diag.get("bootSnapshot"))
    boot_state = _d(report.get("boot_state"))
    boot_state_camel = _d(report.get("bootState"))
    telemetry = _d(report.get("telemetry"))
    ne = _d(report.get("native_executor"))

    raw_sources = (
        ("gpu_memory", _d(report.get("gpu_memory"))),
        ("summary.gpu_memory", _d(summary.get("gpu_memory"))),
        ("memory_stats", _d(report.get("memory_stats"))),
        ("summary.memory_stats", _d(summary.get("memory_stats"))),
        ("extra.memory_stats", _d(extra.get("memory_stats"))),
        ("bootDiagnostics.gpuTelemetry", _d(boot_diag.get("gpuTelemetry"))),
        ("bootSnapshot.memory", _d(boot_snap.get("memory"))),
        ("boot_state.gpuMemoryStats", _d(boot_state.get("gpuMemoryStats"))),
        ("bootState.gpuMemoryStats", _d(boot_state_camel.get("gpuMemoryStats"))),
        ("memory", _d(report.get("memory"))),
        ("telemetry.memory", _d(telemetry.get("memory"))),
        ("native_executor.gpu_memory", _d(ne.get("gpu_memory"))),
    )
    return [(name, src) for name, src in raw_sources if src]


def _extract_gpu_memory_metrics(
    report: Mapping[str, Any],
) -> tuple[float | None, str, float | None, float | None]:
    """Return (peak_vram_bytes, peak_metric, peak_texture_bytes, live_texture_bytes)."""
    peak_bytes: float | None = None
    peak_metric = ""
    peak_tex: float | None = None
    live_tex: float | None = None

    def consider_peak(val: float | None, metric: str) -> None:
        nonlocal peak_bytes, peak_metric
        if val is None or val <= 0.0:
            return
        if peak_bytes is None or val > peak_bytes:
            peak_bytes = val
            peak_metric = metric

    def consider_peak_tex(val: float | None) -> None:
        nonlocal peak_tex
        if val is not None and val > 0.0 and (peak_tex is None or val > peak_tex):
            peak_tex = val

    def consider_live_tex(val: float | None) -> None:
        nonlocal live_tex
        if val is not None and val > 0.0 and (live_tex is None or val > live_tex):
            live_tex = val

    byte_peak_keys = (
        "vramPeakBytes",
        "vram_peak_bytes",
        "peakGpuBytes",
        "peak_gpu_bytes",
        "vramBytes",
        "vram_bytes",
        "totalLiveGpuBytes",
        "total_live_gpu_bytes",
        "peakTextureBytes",
        "peak_texture_bytes",
        "gpu_texture_peak_bytes",
        "peakBufferBytes",
        "peak_buffer_bytes",
    )
    mb_peak_keys = ("vram_peak_mb", "vramPeakMb", "texture_mb")

    for prefix, src in _gpu_memory_sources(report):
        for k in byte_peak_keys:
            consider_peak(_num(src.get(k)), f"{prefix}.{k}")
        for k in mb_peak_keys:
            mb = _num(src.get(k))
            if mb is not None:
                consider_peak(mb * _MIB, f"{prefix}.{k}")
        for k in ("peakTextureBytes", "peak_texture_bytes", "gpu_texture_peak_bytes"):
            consider_peak_tex(_num(src.get(k)))
        for k in ("liveTextureBytes", "live_texture_bytes", "gpu_texture_bytes"):
            consider_live_tex(_num(src.get(k)))

    # Native memory_budget GPU-only fields (never guest_arena CPU virtual memory).
    mb = _d(report.get("memory_budget"))
    if mb:
        for k in ("gpu_visible_bytes", "gpu_texture_peak_bytes", "gpu_texture_bytes", "vram_peak_bytes", "vram_bytes"):
            consider_peak(_num(mb.get(k)), f"memory_budget.{k}")
        consider_peak_tex(_num(mb.get("gpu_texture_peak_bytes")))
        consider_live_tex(_num(mb.get("gpu_texture_bytes")))

    # Native executor texture_mb / vram_peak_mb when present directly.
    ne = _d(report.get("native_executor"))
    if ne:
        for k in ("vram_peak_mb", "texture_mb"):
            val = _num(ne.get(k))
            if val is not None:
                consider_peak(val * _MIB, f"native_executor.{k}")

    # Native host_memory DXGI GPU local usage (#2622): host_memory.{peak,end}.gpu.local_usage
    hm = _d(report.get("host_memory"))
    if hm:
        for sample_key in ("peak", "end"):
            sample = _d(hm.get(sample_key))
            gpu = _d(sample.get("gpu"))
            if gpu:
                consider_peak(_num(gpu.get("local_usage")), f"host_memory.{sample_key}.gpu.local_usage")

    return peak_bytes, peak_metric, peak_tex, live_tex


def _extract_host_private_bytes(report: Mapping[str, Any]) -> tuple[float | None, str]:
    """Return (peak_host_private_bytes, metric) from OS process private commit or legacy memory_budget.

    Prefers real OS process private commit (`host_memory.{peak,end}.process.{private,peak_private}`)
    whenever present and > 0 so legacy `memory_budget.host_private_bytes` / `memory.host_private_bytes`
    (which include mapped/reserved guest arena heuristics) do not override or false-trigger the ceiling.
    Falls back to `memory_budget.host_private_bytes` / `memory.host_private_bytes` only when OS process
    private commit is absent or 0.
    """
    best: float | None = None
    best_metric = ""

    def consider(val: float | None, metric: str) -> None:
        nonlocal best, best_metric
        if val is None or val <= 0.0:
            return
        if best is None or val > best:
            best = val
            best_metric = metric

    hm = _d(report.get("host_memory"))
    if hm:
        for sample_key in ("peak", "end"):
            sample = _d(hm.get(sample_key))
            proc = _d(sample.get("process"))
            if proc:
                consider(_num(proc.get("private")), f"host_memory.{sample_key}.process.private")
                consider(_num(proc.get("peak_private")), f"host_memory.{sample_key}.process.peak_private")
        if best is not None:
            return best, best_metric

    mb = _d(report.get("memory_budget"))
    if mb:
        consider(_num(mb.get("host_private_bytes")), "memory_budget.host_private_bytes")

    mem = _d(report.get("memory"))
    if mem:
        consider(_num(mem.get("host_private_bytes")), "memory.host_private_bytes")

    return best, best_metric


def _extract_compile_burst(report: Mapping[str, Any]) -> tuple[int | None, float | None, str]:
    """Return (max_in_flight, max_peak_delta_bytes, metric) from host_memory.compile (#2622)."""
    hm = _d(report.get("host_memory"))
    cf = _d(hm.get("compile"))
    if not cf:
        return None, None, ""
    max_in_flight = _whole_int(cf.get("max_in_flight"))
    if max_in_flight is None or max_in_flight <= 0:
        return None, None, ""
    return max_in_flight, _num(cf.get("max_peak_delta")), "host_memory.compile.max_in_flight"


def _first_nonempty_str(*vals: Any) -> str:
    for v in vals:
        if isinstance(v, str):
            s = v.strip()
            if s:
                return s
    return ""


def _extract_live_browser_parity_stop(report: Mapping[str, Any]) -> tuple[bool, str, str]:
    """Detect a live runtime `browser_parity_limit` hard stop and preserve its detail message."""
    boot_diag = _d(report.get("bootDiagnostics"))
    boot_snap = _d(boot_diag.get("bootSnapshot"))

    for metric, rec in (
        ("fault_record.kind", _d(report.get("fault_record"))),
        ("fault.kind", _d(report.get("fault"))),
        ("bootDiagnostics.bootSnapshot.fault.kind", _d(boot_snap.get("fault"))),
    ):
        if not rec:
            continue
        kind = str(rec.get("kind") or rec.get("trap_kind") or "").strip().lower()
        if kind == "browser_parity_limit":
            detail = _first_nonempty_str(
                rec.get("detail"),
                rec.get("message"),
                rec.get("reason"),
                rec.get("summary"),
                report.get("detail"),
                report.get("message"),
            )
            return True, detail, metric

    for key in ("outcome", "status"):
        val = str(report.get(key) or "").strip().lower()
        if val == "browser_parity_limit":
            rec = _d(report.get("fault_record"))
            detail = _first_nonempty_str(
                rec.get("detail"),
                rec.get("message"),
                report.get("detail"),
                report.get("message"),
                report.get("reason"),
            )
            return True, detail, key

    return False, "", ""


def _extract_dstorage_busy_ms(report: Mapping[str, Any]) -> tuple[float | None, str]:
    best: float | None = None
    best_metric = ""

    def consider(val: float | None, metric: str) -> None:
        nonlocal best, best_metric
        if val is None or val <= 0.0:
            return
        if best is None or val > best:
            best = val
            best_metric = metric

    for container in _runtime_diag_containers(report):
        ds = _d(container.get("dstorage"))
        if not ds:
            continue
        for k in ("worker_busy_ms", "workerBusyMs", "max_worker_busy_ms", "stall_ms"):
            consider(_num(ds.get(k)), f"dstorage.{k}")
        dbg = ds.get("debug_state")
        if isinstance(dbg, str) and dbg:
            for match in _DSTORAGE_BUSY_RE.finditer(dbg):
                consider(_num(match.group(1)), "dstorage.debug_state")

    return best, best_metric


def _extract_io_read_amp(report: Mapping[str, Any]) -> tuple[float | None, float, float]:
    boot_diag = _d(report.get("bootDiagnostics"))
    boot_state = _d(report.get("boot_state"))
    boot_state_camel = _d(report.get("bootState"))
    extra = _d(report.get("extra"))
    summary = _d(report.get("summary"))
    telemetry = _d(report.get("telemetry"))

    sources = (
        _d(report.get("ioWorkerStats")),
        _d(report.get("io_worker_stats")),
        _d(report.get("httpfs")),
        _d(report.get("io")),
        _d(boot_state.get("ioWorkerStats")),
        _d(boot_state_camel.get("ioWorkerStats")),
        _d(boot_diag.get("ioWorkerStats")),
        _d(extra.get("ioWorkerStats")),
        _d(telemetry.get("ioWorkerStats")),
        _d(summary.get("ioWorkerStats")),
        report,
    )
    fetched_keys = ("bytesFetched", "bytes_fetched", "bytesFetchedFromNetwork", "bytes_fetched_from_network")
    transferred_keys = ("bytesTransferred", "bytes_transferred", "bytesDelivered", "bytes_delivered")

    for src in sources:
        if not src:
            continue
        fetched: float | None = None
        transferred: float | None = None
        for k in fetched_keys:
            v = _num(src.get(k))
            if v is not None:
                fetched = v
                break
        for k in transferred_keys:
            v = _num(src.get(k))
            if v is not None:
                transferred = v
                break
        if fetched is not None and transferred is not None and transferred > 0.0:
            return fetched / transferred, fetched, transferred

    return None, 0.0, 0.0


def _extract_binding_limit_pipelines(report: Mapping[str, Any]) -> tuple[int | None, str]:
    best: int | None = None
    best_metric = ""

    def consider(val: int | None, metric: str) -> None:
        nonlocal best, best_metric
        if val is None or val <= 0:
            return
        if best is None or val > best:
            best = val
            best_metric = metric

    ne = _d(report.get("native_executor"))
    gw = _d(report.get("gpu_work"))
    rs = _d(report.get("render_state"))
    rs_camel = _d(report.get("renderStateStats"))
    boot_diag = _d(report.get("bootDiagnostics"))
    gpu_tel = _d(boot_diag.get("gpuTelemetry"))
    gpu_tel_rs = _d(gpu_tel.get("renderStateStats"))
    pd = _d(report.get("pipeline_diagnostics"))
    pd_camel = _d(report.get("pipelineDiagnostics"))
    summary = _d(report.get("summary"))

    sources: tuple[tuple[str, Mapping[str, Any]], ...] = (
        ("", report),
        ("native_executor", ne),
        ("gpu_work", gw),
        ("render_state", rs),
        ("renderStateStats", rs_camel),
        ("gpuTelemetry.renderStateStats", gpu_tel_rs),
        ("pipeline_diagnostics", pd),
        ("pipelineDiagnostics", pd_camel),
        ("summary", summary),
    )
    keys = (
        "layout_over_limit_pipelines",
        "pipelines_over_binding_limit",
        "binding_limit_pipelines",
        "remapLayoutsOverLimits",
    )
    for prefix, src in sources:
        if not src:
            continue
        for k in keys:
            val = _whole_int(src.get(k))
            if val is not None:
                consider(val, f"{prefix}.{k}" if prefix else k)

    lol = ne.get("layout_over_limit")
    if isinstance(lol, list) and lol:
        rows = [r for r in lol if isinstance(r, Mapping)]
        if rows:
            consider(len(rows), "native_executor.layout_over_limit")

    return best, best_metric


def _extract_gpu_validation_errors(report: Mapping[str, Any]) -> tuple[int | None, str]:
    best: int | None = None
    best_metric = ""

    def consider(val: int | None, metric: str) -> None:
        nonlocal best, best_metric
        if val is None or val <= 0:
            return
        if best is None or val > best:
            best = val
            best_metric = metric

    counters = _d(report.get("counters"))
    summary = _d(report.get("summary"))
    extra = _d(report.get("extra"))
    boot_diag = _d(report.get("bootDiagnostics"))
    gpu_tel = _d(boot_diag.get("gpuTelemetry"))
    ne = _d(report.get("native_executor"))

    consider(_whole_int(_d(report.get("gpuValidationErrors")).get("totalCount")), "gpuValidationErrors.totalCount")
    consider(_whole_int(_d(extra.get("gpuValidationErrors")).get("totalCount")), "extra.gpuValidationErrors.totalCount")
    consider(_whole_int(report.get("validationErrorCount")), "validationErrorCount")
    consider(_whole_int(summary.get("validationErrorCount")), "summary.validationErrorCount")
    consider(_whole_int(gpu_tel.get("validationErrorCount")), "bootDiagnostics.gpuTelemetry.validationErrorCount")
    consider(_whole_int(_d(report.get("gpuTelemetry")).get("validationErrorCount")), "gpuTelemetry.validationErrorCount")
    consider(_whole_int(counters.get("gpu_validation_errors")), "counters.gpu_validation_errors")
    consider(_whole_int(summary.get("gpu_validation_errors")), "summary.gpu_validation_errors")
    consider(_whole_int(report.get("gpu_validation_errors")), "gpu_validation_errors")
    consider(_whole_int(ne.get("device_errors")), "native_executor.device_errors")
    if best is None:
        consider(_whole_int(_d(ne.get("device_error_kinds")).get("root_total")), "native_executor.device_error_kinds.root_total")

    return best, best_metric


def _extract_auto_layout_fallbacks(report: Mapping[str, Any]) -> tuple[int | None, str]:
    best: int | None = None
    best_metric = ""

    def consider(val: int | None, metric: str) -> None:
        nonlocal best, best_metric
        if val is None or val <= 0:
            return
        if best is None or val > best:
            best = val
            best_metric = metric

    boot_diag = _d(report.get("bootDiagnostics"))
    gpu_tel = _d(boot_diag.get("gpuTelemetry"))
    sources: tuple[tuple[str, Mapping[str, Any]], ...] = (
        ("", report),
        ("render_state", _d(report.get("render_state"))),
        ("renderStateStats", _d(report.get("renderStateStats"))),
        ("gpuTelemetry.renderStateStats", _d(gpu_tel.get("renderStateStats"))),
        ("gpu", _d(report.get("gpu"))),
        ("summary", _d(report.get("summary"))),
        ("pipeline_diagnostics", _d(report.get("pipeline_diagnostics"))),
        ("pipelineDiagnostics", _d(report.get("pipelineDiagnostics"))),
        ("gpuTelemetry.pipelineDiagnostics", _d(gpu_tel.get("pipelineDiagnostics"))),
    )
    for prefix, src in sources:
        if not src:
            continue
        for k in ("autoLayoutFallbacks", "auto_layout_fallbacks", "autoLayoutRenderPipelines"):
            val = _whole_int(src.get(k))
            if val is not None:
                consider(val, f"{prefix}.{k}" if prefix else k)

    return best, best_metric


def _detect_watchdog_hang(report: Mapping[str, Any], thresholds: BrowserParityThresholds) -> bool:
    va_hex = f"0x{thresholds.watchdog_fault_va:x}"
    fn_name = f"sub_{thresholds.watchdog_function_va:x}"

    def text_matches(raw: Any) -> bool:
        if not isinstance(raw, str) or not raw:
            return False
        low = raw.lower()
        return va_hex in low or fn_name in low

    def fault_matches(rec: Mapping[str, Any]) -> bool:
        if not rec:
            return False
        kind = str(rec.get("kind") or "")
        if kind in _LIMIT_FAULT_KINDS:
            return False
        for k in ("rip", "target", "va"):
            addr = _va(rec.get(k))
            if addr is not None and addr in (thresholds.watchdog_fault_va, thresholds.watchdog_function_va):
                return True
        fn = rec.get("function")
        if isinstance(fn, Mapping):
            entry = _va(fn.get("entry"))
            if entry is not None and entry in (thresholds.watchdog_fault_va, thresholds.watchdog_function_va):
                return True
            if text_matches(fn.get("name")):
                return True
        elif text_matches(fn):
            return True
        for k in ("detail", "message", "summary"):
            if text_matches(rec.get(k)):
                return True
        return False

    boot_diag = _d(report.get("bootDiagnostics"))
    boot_snap = _d(boot_diag.get("bootSnapshot"))

    for rec in (
        _d(report.get("fault_record")),
        _d(report.get("fault")),
        _d(boot_snap.get("fault")),
        _d(boot_snap.get("lastError")),
    ):
        if fault_matches(rec):
            return True

    if text_matches(report.get("message")):
        return True

    for err_list in (report.get("errors"), boot_diag.get("classifiedErrors")):
        if isinstance(err_list, list):
            for item in err_list:
                if isinstance(item, Mapping):
                    if fault_matches(item):
                        return True
                elif text_matches(item):
                    return True

    return False


def _is_lost_wakeup(entry: Mapping[str, Any]) -> bool:
    if entry.get("signaled_for_waiter") is True:
        return True
    objs = entry.get("objects")
    if isinstance(objs, list) and objs:
        valid_objs = [o for o in objs if isinstance(o, Mapping)]
        if not valid_objs:
            return False
        if entry.get("wait_all") is True:
            return all(o.get("signaled_for_waiter") is True for o in valid_objs)
        return any(o.get("signaled_for_waiter") is True for o in valid_objs)
    return False


def evaluate_browser_parity(
    report: Mapping[str, Any] | None,
    thresholds: BrowserParityThresholds | None = None,
) -> list[BrowserParityFinding]:
    """Evaluate a native or browser boot/diagnostic report against Chrome Wasm64 + WebGPU limits.

    Returns an empty list when the report is clean or lacks the relevant telemetry fields.
    Critical findings are ordered before warnings.
    """
    if not isinstance(report, Mapping) or not report:
        return []
    th = thresholds or BrowserParityThresholds()
    findings: list[BrowserParityFinding] = []

    # 0. Live runtime browser_parity_limit hard stop
    live_stopped, live_detail, live_metric = _extract_live_browser_parity_stop(report)
    if live_stopped:
        summary = (
            f"live browser-parity hard stop triggered: {live_detail}"
            if live_detail
            else "live browser-parity hard stop triggered (browser_parity_limit)"
        )
        findings.append(
            BrowserParityFinding(
                code="LIVE_BROWSER_PARITY_HARD_STOP",
                severity="critical",
                metric=live_metric,
                value="browser_parity_limit",
                threshold="none",
                summary=summary,
                hint=(
                    "Runtime aborted because a live Chrome/Wasm64/WebGPU parity limit was exceeded; "
                    "fix this browser limit first before continuing native-only work."
                ),
            )
        )

    # 1. Thread / pthread budget
    peak_threads, thread_metric, thread_meta = _extract_thread_peak(report)
    if peak_threads is not None:
        thread_detail = _format_thread_breakdown_detail(thread_meta)
        if peak_threads > th.max_threads_crit:
            findings.append(
                BrowserParityFinding(
                    code="thread_budget",
                    severity="critical",
                    metric=thread_metric,
                    value=peak_threads,
                    threshold=th.max_threads_crit,
                    summary=(
                        f"peak threads {peak_threads} exceeds Chrome Wasm64 limit "
                        f"(> {th.max_threads_crit}){thread_detail}"
                    ),
                    hint=(
                        "Cap guest/worker thread pools; Chrome exhausts Web Worker / ArrayBuffer Isolate "
                        "memory above ~64 pthreads."
                    ),
                )
            )
        elif peak_threads > th.max_threads_warn:
            findings.append(
                BrowserParityFinding(
                    code="thread_budget",
                    severity="warn",
                    metric=thread_metric,
                    value=peak_threads,
                    threshold=th.max_threads_warn,
                    summary=(
                        f"peak threads {peak_threads} approaching Chrome Wasm64 limit "
                        f"(> {th.max_threads_warn}){thread_detail}"
                    ),
                    hint="Keep peak threads <= 48 so Chrome pthreads stay safely below the 64-worker cliff.",
                )
            )

    # 2. Peak GPU / VRAM memory & texture churn
    peak_vram, vram_metric, peak_tex, live_tex = _extract_gpu_memory_metrics(report)
    if peak_vram is not None:
        if peak_vram > th.max_peak_vram_bytes_crit:
            findings.append(
                BrowserParityFinding(
                    code="peak_vram",
                    severity="critical",
                    metric=vram_metric,
                    value=int(peak_vram),
                    threshold=th.max_peak_vram_bytes_crit,
                    summary=(
                        f"peak GPU memory {_fmt_bytes_gib(peak_vram)} exceeds Chrome WebGPU limit "
                        f"(> {_fmt_bytes_gib(th.max_peak_vram_bytes_crit)})"
                    ),
                    hint="Reduce peak VRAM residency or transient GPU uploads to prevent Chrome OOM/device-lost.",
                )
            )
        elif peak_vram > th.max_peak_vram_bytes_warn:
            findings.append(
                BrowserParityFinding(
                    code="peak_vram",
                    severity="warn",
                    metric=vram_metric,
                    value=int(peak_vram),
                    threshold=th.max_peak_vram_bytes_warn,
                    summary=(
                        f"peak GPU memory {_fmt_bytes_gib(peak_vram)} exceeds browser budget "
                        f"(> {_fmt_bytes_gib(th.max_peak_vram_bytes_warn)})"
                    ),
                    hint="Audit peak texture/buffer residency before it crosses the 3.0 GiB browser limit.",
                )
            )

    if (
        peak_tex is not None
        and live_tex is not None
        and live_tex >= th.min_live_texture_bytes_for_churn
        and live_tex > 0.0
    ):
        churn = peak_tex / live_tex
        if churn > th.max_texture_churn_ratio_warn:
            findings.append(
                BrowserParityFinding(
                    code="texture_churn",
                    severity="warn",
                    metric="gpu_memory.texture_churn_ratio",
                    value=round(churn, 2),
                    threshold=th.max_texture_churn_ratio_warn,
                    summary=(
                        f"texture churn {churn:.2f}x ({_fmt_bytes_gib(peak_tex)} peak vs "
                        f"{_fmt_bytes_gib(live_tex)} live) exceeds {th.max_texture_churn_ratio_warn:.1f}x"
                    ),
                    hint="Check texture pool reuse and deferred destruction so transient uploads do not spike VRAM.",
                )
            )

    # 2b. Peak host private RAM (prefers host_memory.{peak,end}.process.private over legacy memory_budget.host_private_bytes)
    host_private, host_private_metric = _extract_host_private_bytes(report)
    if host_private is not None:
        if host_private > th.max_host_private_bytes_crit:
            findings.append(
                BrowserParityFinding(
                    code="HOST_PRIVATE_MEMORY_EXCEEDED",
                    severity="critical",
                    metric=host_private_metric,
                    value=int(host_private),
                    threshold=th.max_host_private_bytes_crit,
                    summary=(
                        f"peak host private RAM {_fmt_bytes_gib(host_private)} exceeds Chrome/Wasm64 limit "
                        f"(> {_fmt_bytes_gib(th.max_host_private_bytes_crit)})"
                    ),
                    hint=(
                        "Cut host private memory (Dawn/DXC compile bursts, mimalloc heap, unattributed buffers, "
                        "guest arena) before continuing native-only work; Chrome renderer/GPU processes OOM well below native RAM."
                    ),
                )
            )
        elif host_private > th.max_host_private_bytes_warn:
            findings.append(
                BrowserParityFinding(
                    code="HOST_PRIVATE_MEMORY_EXCEEDED",
                    severity="warn",
                    metric=host_private_metric,
                    value=int(host_private),
                    threshold=th.max_host_private_bytes_warn,
                    summary=(
                        f"peak host private RAM {_fmt_bytes_gib(host_private)} exceeds browser budget "
                        f"(> {_fmt_bytes_gib(th.max_host_private_bytes_warn)})"
                    ),
                    hint=(
                        "Audit host_memory breakdown (guest_arena, mimalloc, thread_stacks, remaining_unattributed) "
                        "before private RAM crosses the 12.0 GiB critical Chrome/Wasm64 limit."
                    ),
                )
            )

    # 2c. Concurrent pipeline compile bursts (host_memory.compile.max_in_flight)
    max_in_flight, max_peak_delta, compile_metric = _extract_compile_burst(report)
    if max_in_flight is not None and max_in_flight > th.max_compile_in_flight_warn:
        delta_note = (
            f", peak compile RAM delta +{_fmt_bytes_gib(max_peak_delta)}"
            if max_peak_delta is not None and max_peak_delta > 0.0
            else ""
        )
        findings.append(
            BrowserParityFinding(
                code="PIPELINE_COMPILE_BURST_HIGH",
                severity="warn",
                metric=compile_metric,
                value=max_in_flight,
                threshold=th.max_compile_in_flight_warn,
                summary=(
                    f"concurrent pipeline compiles {max_in_flight} exceeds browser burst budget "
                    f"(> {th.max_compile_in_flight_warn}{delta_note})"
                ),
                hint=(
                    "Cap concurrent pipeline compiles (see #2629); unbounded compile bursts spike Chrome GPU "
                    "process RAM and trigger OOM/device-lost."
                ),
            )
        )

    # 3. DirectStorage worker stall (> 30 s matches sub_142215A60 hang watchdog)
    ds_busy_ms, ds_metric = _extract_dstorage_busy_ms(report)
    if ds_busy_ms is not None and ds_busy_ms > th.max_dstorage_busy_ms_warn:
        findings.append(
            BrowserParityFinding(
                code="dstorage_stall",
                severity="critical",
                metric=ds_metric,
                value=round(ds_busy_ms, 1),
                threshold=th.max_dstorage_busy_ms_warn,
                summary=(
                    f"DirectStorage worker busy {ds_busy_ms:,.0f} ms exceeds "
                    f"{th.max_dstorage_busy_ms_warn:,.0f} ms watchdog limit"
                ),
                hint=(
                    f"DirectStorage stall > 30 s trips the title's hang watchdog "
                    f"(sub_{th.watchdog_function_va:X}); check worker saturation or blocked I/O."
                ),
            )
        )

    # 4. HTTPFS read amplification
    read_amp, bytes_fetched, bytes_transferred = _extract_io_read_amp(report)
    if (
        read_amp is not None
        and bytes_transferred >= th.min_bytes_transferred_for_read_amp
        and read_amp > th.max_read_amp_warn
    ):
        findings.append(
            BrowserParityFinding(
                code="httpfs_read_amp",
                severity="warn",
                metric="ioWorkerStats.read_amplification",
                value=round(read_amp, 2),
                threshold=th.max_read_amp_warn,
                summary=(
                    f"HTTPFS read amplification {read_amp:.2f}x ({_fmt_bytes_gib(bytes_fetched)} fetched / "
                    f"{_fmt_bytes_gib(bytes_transferred)} transferred) exceeds {th.max_read_amp_warn:.1f}x"
                ),
                hint="Check HTTPFS range/slab sizing and OPFS cache hits to avoid excessive browser network reads.",
            )
        )

    # 5. WebGPU per-stage binding-limit overflows, validation errors, and auto-layout fallbacks
    over_limit, over_limit_metric = _extract_binding_limit_pipelines(report)
    if over_limit is not None and over_limit >= th.max_binding_limit_pipelines_warn:
        findings.append(
            BrowserParityFinding(
                code="binding_limit_overflow",
                severity="critical",
                metric=over_limit_metric,
                value=over_limit,
                threshold=th.max_binding_limit_pipelines_warn,
                summary=f"{over_limit} pipeline(s) exceed WebGPU per-stage binding limits ({over_limit_metric}={over_limit})",
                hint="Reduce per-stage bindings or compact layouts so Chrome WebGPU pipeline creation succeeds.",
            )
        )

    val_errors, val_metric = _extract_gpu_validation_errors(report)
    if val_errors is not None and val_errors > 0:
        findings.append(
            BrowserParityFinding(
                code="gpu_validation_errors",
                severity="critical",
                metric=val_metric,
                value=val_errors,
                threshold=0,
                summary=f"{val_errors} WebGPU validation/device error(s) ({val_metric}={val_errors})",
                hint="Fix WebGPU validation errors; Chrome rejects invalid layouts, bind groups, or render passes.",
            )
        )

    auto_fallbacks, auto_metric = _extract_auto_layout_fallbacks(report)
    if auto_fallbacks is not None and auto_fallbacks > 0:
        findings.append(
            BrowserParityFinding(
                code="auto_layout_fallback",
                severity="warn",
                metric=auto_metric,
                value=auto_fallbacks,
                threshold=0,
                summary=f"{auto_fallbacks} pipeline(s) fell back to WebGPU auto layout ({auto_metric}={auto_fallbacks})",
                hint="Verify shader reflection / root-signature layout matching to prevent Chrome bind-group mismatches.",
            )
        )

    # 6. Title 30 s hang watchdog (0x142215C40 / sub_142215A60)
    if _detect_watchdog_hang(report, th):
        findings.append(
            BrowserParityFinding(
                code="watchdog_hang",
                severity="critical",
                metric="fault.va",
                value=f"0x{th.watchdog_fault_va:x}",
                threshold="none",
                summary=(
                    f"title 30 s hang watchdog triggered "
                    f"(0x{th.watchdog_fault_va:x} / sub_{th.watchdog_function_va:X})"
                ),
                hint="Inspect blocked_waits, dstorage stalls, and pthread starvation to locate the > 30 s stall.",
            )
        )

    # 7. blocked_waits: lost wakeup (critical) and long waits > 30 s (warn)
    wait_entries, _ = _extract_blocked_waits(report)
    if wait_entries:
        lost_waits: list[tuple[float, Any]] = []
        long_waits: list[tuple[float, Any]] = []
        for entry in wait_entries:
            wait_ms = _num(entry.get("blocked_ms"))
            if wait_ms is None:
                wait_ms = _num(entry.get("wait_ms"))
            tid = entry.get("thread_id") if entry.get("thread_id") is not None else entry.get("tid")
            if _is_lost_wakeup(entry):
                lost_waits.append((wait_ms if wait_ms is not None else 0.0, tid))
            if wait_ms is not None and wait_ms > th.max_long_blocked_wait_ms_warn:
                long_waits.append((wait_ms, tid))

        if lost_waits:
            worst_ms, worst_tid = max(lost_waits, key=lambda item: item[0])
            detail = ""
            if worst_tid is not None and not isinstance(worst_tid, bool):
                detail = f", e.g. tid={worst_tid}" + (f" {worst_ms:,.0f} ms" if worst_ms > 0 else "")
            findings.append(
                BrowserParityFinding(
                    code="blocked_wait_lost_wakeup",
                    severity="critical",
                    metric="blocked_waits.lost_wakeup_count",
                    value=len(lost_waits),
                    threshold=0,
                    summary=f"{len(lost_waits)} blocked wait(s) with signaled_for_waiter=true (lost wakeup{detail})",
                    hint="A waiter missed a wakeup on an already-signaled object; check win32_sync wakeups and handoff.",
                )
            )

        if long_waits:
            max_ms, worst_tid = max(long_waits, key=lambda item: item[0])
            tid_part = (
                f", tid={worst_tid}"
                if worst_tid is not None and not isinstance(worst_tid, bool)
                else ""
            )
            findings.append(
                BrowserParityFinding(
                    code="blocked_wait_long",
                    severity="warn",
                    metric="blocked_waits.max_blocked_ms",
                    value=round(max_ms, 1),
                    threshold=th.max_long_blocked_wait_ms_warn,
                    summary=(
                        f"{len(long_waits)} thread(s) blocked > {th.max_long_blocked_wait_ms_warn:,.0f} ms "
                        f"(max {max_ms:,.0f} ms{tid_part})"
                    ),
                    hint="Cross-check blocked_waits with dstorage and streaming_drain for stalled I/O or lock contention.",
                )
            )

    findings.sort(key=lambda f: 0 if f.severity == "critical" else 1)
    return findings


def format_browser_parity_lines(findings: Sequence[BrowserParityFinding]) -> list[str]:
    """Format findings into compact summary lines; returns [] when there are no findings."""
    if not findings:
        return []
    crit_count = sum(1 for f in findings if f.severity == "critical")
    warn_count = sum(1 for f in findings if f.severity == "warn")
    parts: list[str] = []
    if crit_count:
        parts.append(f"{crit_count} critical")
    if warn_count:
        parts.append(f"{warn_count} warn")
    lines = [f"browser-parity: {', '.join(parts)}"]
    for f in findings:
        tag = "CRITICAL" if f.severity == "critical" else "WARN"
        lines.append(f"  [{tag}] {f.code}: {f.summary} -- {f.hint}")
    return lines


def format_browser_parity_diff_lines(
    baseline_findings: Sequence[BrowserParityFinding],
    candidate_findings: Sequence[BrowserParityFinding],
) -> list[str]:
    """Summarize newly introduced, escalated, or resolved browser-parity findings between runs A and B."""
    rank = {"warn": 1, "critical": 2}
    base_by_code = {f.code: f for f in baseline_findings}
    cand_by_code = {f.code: f for f in candidate_findings}

    regressions: list[str] = []
    resolved: list[str] = []

    for f in candidate_findings:
        prev = base_by_code.get(f.code)
        tag = "CRITICAL" if f.severity == "critical" else "WARN"
        if prev is None:
            regressions.append(f"  + [{tag}] {f.code}: {f.summary}  [REGRESSION]")
        elif rank[f.severity] > rank[prev.severity]:
            regressions.append(f"  ^ [{prev.severity.upper()}->{tag}] {f.code}: {f.summary}  [REGRESSION]")

    for f in baseline_findings:
        curr = cand_by_code.get(f.code)
        if curr is None:
            resolved.append(f"  - [{f.severity.upper()}] {f.code}: resolved  [improvement]")
        elif rank[curr.severity] < rank[f.severity]:
            resolved.append(
                f"  v [{f.severity.upper()}->{curr.severity.upper()}] {f.code}: downgraded  [improvement]"
            )

    if not regressions and not resolved:
        return []

    header_bits: list[str] = []
    if regressions:
        header_bits.append(f"{len(regressions)} new/escalated")
    if resolved:
        header_bits.append(f"{len(resolved)} resolved/downgraded")
    return [f"browser-parity diff: {', '.join(header_bits)}", *regressions, *resolved]


def format_browser_parity_failure_banner(breached: Sequence[BrowserParityFinding]) -> str:
    """Format a loud failure banner listing every breached browser/WebGPU parity limit."""
    if not breached:
        return ""
    crit_count = sum(1 for f in breached if f.severity == "critical")
    warn_count = sum(1 for f in breached if f.severity == "warn")
    counts: list[str] = []
    if crit_count:
        counts.append(f"{crit_count} critical")
    if warn_count:
        counts.append(f"{warn_count} warn")
    bar = "=" * 72
    lines = [
        bar,
        "BROWSER PARITY LIMIT EXCEEDED — fix these Chrome/Wasm64 limits first before continuing native-only work (always-on, no opt-out).",
        f"Breached limits ({', '.join(counts)}):",
        bar,
    ]
    for f in breached:
        tag = "CRITICAL" if f.severity == "critical" else "WARN"
        lines.append(f"  [{tag}] {f.code}: {f.summary}")
        lines.append(f"    metric: {f.metric} = {f.value} (limit: {f.threshold})")
        lines.append(f"    hint: {f.hint}")
    lines.append(bar)
    return "\n".join(lines)


def enforce_browser_parity(
    report: Mapping[str, Any] | None,
    *,
    strict: bool = False,
    include_warnings: bool = False,
    thresholds: BrowserParityThresholds | None = None,
    findings: Sequence[BrowserParityFinding] | None = None,
) -> BrowserParityEnforcement:
    """Enforce browser-parity limits against a report.

    Always fails (exit_code=2) with a `BROWSER PARITY LIMIT EXCEEDED` banner when any `critical`
    limit is breached. When `strict=True` or `include_warnings=True`, `warn` findings also fail.
    """
    resolved = list(findings) if findings is not None else evaluate_browser_parity(report, thresholds)
    fail_on_warn = strict or include_warnings
    breached = [
        f for f in resolved if f.severity == "critical" or (fail_on_warn and f.severity == "warn")
    ]
    if not breached:
        return BrowserParityEnforcement(exit_code=0, banner="", findings=resolved, breached=[])
    return BrowserParityEnforcement(
        exit_code=2,
        banner=format_browser_parity_failure_banner(breached),
        findings=resolved,
        breached=breached,
    )
