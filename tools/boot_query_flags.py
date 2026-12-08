"""Query-string flags for run_browser_boot.py, kept out of the runner to stay under its line budget."""

from __future__ import annotations


def add_gpu_diag_args(p) -> None:
    """Register GPU diagnostic and submit-tuning CLI flags for run_browser_boot.py."""
    p.add_argument(
        "--lazy-pso",
        action="store_true",
        help="opt-in lazy PSO compile (?lazyPso=1, web/workers/lazy_pso_compile.js; #2419)",
    )
    p.add_argument(
        "--gpu-breadcrumbs",
        nargs="?",
        type=int,
        const=1,
        default=None,
        metavar="N",
        help="opt-in GPU submit breadcrumbs (?gpuBreadcrumbs=N, web/workers/gpu_submit_breadcrumbs.js): small "
        "submits (N dispatches each, default 8); a device loss logs the unfinished ones as [gpu_breadcrumbs] (#2419)",
    )
    p.add_argument(
        "--bg-trace",
        action="store_true",
        help="opt-in bind-group id lifecycle trace (?bgTrace=1, web/workers/bind_group_lifecycle_trace.js): "
        "classifies SetBindGroup2 of unknown ids as [bg_trace] lines; pair with --boot-options "
        "'{\"bind_group_trace\": true}' for the runtime side ([bg_trace_rt]) (#2419)",
    )
    p.add_argument(
        "--rb-trace",
        action="store_true",
        help="opt-in read-back / ring-drain stall trace (?rbTrace=1, web/workers/readback_stall_trace.js): "
        "per-10 s [rb_trace] lines with read-back latencies and worker idle split by cause (#2419)",
    )
    p.add_argument(
        "--no-bg-fast-path",
        action="store_true",
        help="turn off the GPU worker's setBindGroup dedup and lazy replay-log bind groups (?bgFastPath=0, "
        "web/workers/pass_bind_group_dedup.js, replay_bind_group_stage.js); the dedup then only counts calls (#2419)",
    )
    p.add_argument(
        "--gpu-call-timing",
        action="store_true",
        help="opt-in WebGPU call timing (?gpuCallTiming=1, web/workers/gpu_call_timing.js): one "
        "[gpu_call_slow] line per WebGPU call over 250 ms and a per-second [gpu_call] histogram (#2419)",
    )
    p.add_argument(
        "--gpu-obj-log",
        action="store_true",
        help="opt-in WebGPU object census (?gpuObjLog=1, web/workers/gpu_object_census.js): a [gpu_obj] line per 5 s with created / destroyed / collected objects per kind, live bytes, pipeline / shader-module / compile-queue sizes (#2419)",
    )
    p.add_argument(
        "--submit-cap",
        type=int,
        default=None,
        metavar="N",
        help="GPU submit cap (?submitCap=N, web/workers/gpu_submit_cap.js, default 8): N compute dispatches "
        "per queue.submit (1..64; passes and draws scale with N) without the breadcrumb bookkeeping; 0 = off (#2419)",
    )
    add_pipeline_wait_args(p)
    p.add_argument(
        "--submit-batch",
        type=int,
        default=None,
        metavar="K",
        help="K mid-frame chunks per queue.submit (?submitBatch=K, 2..64, default 8; 0 = off, #2419)",
    )
    p.add_argument(
        "--gpu-pass-time",
        type=int,
        default=None,
        metavar="MS",
        help="opt-in per-pass GPU timestamps (?gpuPassTime=MS, web/workers/gpu_pass_timestamps.js): logs passes "
        "at or over MS of GPU time (1 = 100 ms), a histogram every 60 s and on device loss (#2419)",
    )
    p.add_argument(
        "--frame-graph-trace",
        nargs="?",
        const=1,
        type=int,
        default=None,
        metavar="N",
        help="opt-in 1-frame backwards swapchain tracer (?frameGraphTrace=N, web/workers/frame_graph_tracer.js): "
        "1 (default) triggers on first present after 360 s or present #4000; N >= 10 triggers on present #N (#2419)",
    )
    p.add_argument(
        "--shader-churn",
        action="store_true",
        help="opt-in shader-module churn counters (?shaderChurn=1, web/workers/shader_module_churn.js): "
        "per-45 s [shader-churn] lines with createShaderModule calls, re-creations and shadow-LRU misses (#2419)",
    )
    p.add_argument(
        "--shader-module-mb",
        type=int,
        default=None,
        metavar="N",
        help="worker shader-module LRU WGSL budget in MiB (?shaderModuleMb=N, 8..1024; default 32 MiB; "
        "web/workers/shader_module_lru.js) (#2419)",
    )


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
