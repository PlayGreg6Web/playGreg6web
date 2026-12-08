"""Query-string flags for run_browser_boot.py, kept out of the runner to stay under its line budget."""

from __future__ import annotations


def add_pipeline_wait_args(p) -> None:
    p.add_argument("--pipeline-wait-ms", type=int, default=None, metavar="MS", help="opt-in: per-frame budget for building still-compiling swapchain-pass pipelines synchronously (?pipelineWaitMs=MS, 1..1000, #2419)")
    p.add_argument("--no-twin-lazy", action="store_true", default=False, help="eager texture-twin refresh at every pass begin instead of the default lazy one (?twinLazy=0, web/workers/wgpu_twin_lazy_refresh.js, #2419)")
    p.add_argument("--pipeline-wait-all", action="store_true", default=False, help="with --pipeline-wait-ms: wait in every render pass, not only the swapchain pass (?pipelineWaitAll=1, #2419)")
    p.add_argument("--gpu-budget-mb", type=int, default=None, metavar="MB", help="override browser GPU texture residency budget in MiB (?gpuBudgetMb=MB, 256..8192, #2419)")
    p.add_argument("--gpu-ring-mb", type=int, default=None, metavar="MB", help="override browser SAB GPU command ring capacity in MiB, power of two (?gpuRingMb=MB, 1..64, #2419)")


def trace_query(args) -> list[tuple[str, str]]:
    """?bgTrace / ?rbTrace / ?gpuCallTiming / ?gpuObjLog, in that order, then ?twinLazy=0 for --no-twin-lazy."""
    flags = (
        ("bgTrace", args.bg_trace),
        ("rbTrace", args.rb_trace),
        ("gpuCallTiming", args.gpu_call_timing),
        ("gpuObjLog", getattr(args, "gpu_obj_log", False)),
    )
    query = [(name, "1") for name, on in flags if on]
    return query + [("twinLazy", "0")] if getattr(args, "no_twin_lazy", False) else query


def pipeline_wait_query(args, error_cls) -> list[tuple[str, str]]:
    query: list[tuple[str, str]] = []
    if args.pipeline_wait_ms is not None:
        if not 1 <= args.pipeline_wait_ms <= 1000:
            raise error_cls("--pipeline-wait-ms must be 1..1000")
        query.append(("pipelineWaitMs", str(args.pipeline_wait_ms)))
        if args.pipeline_wait_all:
            query.append(("pipelineWaitAll", "1"))
    elif args.pipeline_wait_all:
        raise error_cls("--pipeline-wait-all needs --pipeline-wait-ms")
    gpu_budget_mb = getattr(args, "gpu_budget_mb", None)
    if gpu_budget_mb is not None:
        if not 256 <= gpu_budget_mb <= 8192:
            raise error_cls("--gpu-budget-mb must be 256..8192")
        query.append(("gpuBudgetMb", str(gpu_budget_mb)))
    gpu_ring_mb = getattr(args, "gpu_ring_mb", None)
    if gpu_ring_mb is not None:
        if not (1 <= gpu_ring_mb <= 64 and (gpu_ring_mb & (gpu_ring_mb - 1)) == 0):
            raise error_cls("--gpu-ring-mb must be a power of two in 1..64")
        query.append(("gpuRingMb", str(gpu_ring_mb)))
    return query
