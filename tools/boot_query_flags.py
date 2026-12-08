"""Query-string flags for run_browser_boot.py, kept out of the runner to stay under its line budget."""

from __future__ import annotations


def add_pipeline_wait_args(p) -> None:
    p.add_argument("--pipeline-wait-ms", type=int, default=None, metavar="MS", help="opt-in: per-frame budget for building still-compiling swapchain-pass pipelines synchronously (?pipelineWaitMs=MS, 1..1000, #2419)")
    p.add_argument("--no-twin-lazy", action="store_true", default=False, help="eager texture-twin refresh at every pass begin instead of the default lazy one (?twinLazy=0, web/workers/wgpu_twin_lazy_refresh.js, #2419)")
    p.add_argument("--pipeline-wait-all", action="store_true", default=False, help="with --pipeline-wait-ms: wait in every render pass, not only the swapchain pass (?pipelineWaitAll=1, #2419)")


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
    if args.pipeline_wait_ms is None:
        if args.pipeline_wait_all:
            raise error_cls("--pipeline-wait-all needs --pipeline-wait-ms")
        return []
    if not 1 <= args.pipeline_wait_ms <= 1000:
        raise error_cls("--pipeline-wait-ms must be 1..1000")
    query = [("pipelineWaitMs", str(args.pipeline_wait_ms))]
    return query + [("pipelineWaitAll", "1")] if args.pipeline_wait_all else query
