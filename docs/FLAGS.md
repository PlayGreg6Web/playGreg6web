# Flags, environment variables and tool options

One page for the knobs of the native harness (`playgta6_boot`), the headless executor (`pg6_native_exec`), the build, the play scripts and the A/B tooling. Entries are one line each; the source of truth is the argument parser or `getenv` call named in the section intro, and `playgta6_boot --help` for the harness.

How to read the tables:

- **Default** is what you get when you set nothing. `-1` / "auto" means the option is not given and the value comes from the machine or a model header.
- **Ceiling / PR** names the browser-parity ceiling the knob serves ([NATIVE_PERF_NOTES.md](NATIVE_PERF_NOTES.md) section 10: threads > 64, GPU local > 3 GiB, host private > 12 GiB, DirectStorage stall > 30 s) or the issue it came from (#663 native speed, #2419 browser parity), and the PR that added it.
- **Profile** says whether `--browser-profile` (env `PG6_BROWSER_PROFILE=1`) touches the knob and to what ("cap 4" never raises it, "= 512" pins it, "no" = not in the profile). The whole policy is one table, `kKnobs` in `runtime/guest/browser_profile.h`; a flag or env var you set yourself always wins and the boot report's `browser_profile` block says so per knob. Browser-fitting profile choices marked there as "profile choice" have no measured number yet.
- A flag and its env var: for the options that have both, the flag wins.
- Where a "Profile" cell is "n/a" the knob is not a resource knob (diagnostics, paths, scripts).

See also: [PLAY_LOCALLY.md](PLAY_LOCALLY.md) (how to run), [NATIVE_EXECUTOR_DESIGN.md](NATIVE_EXECUTOR_DESIGN.md), [WHEN_IT_CRASHES.md](WHEN_IT_CRASHES.md).

## 1. Executor / GPU (`playgta6_boot --window`, `--live-executor`, `pg6_native_exec`)

Parsed in `runtime/guest/boot_main.cpp` (`parse`) and `runtime/gpu/native_exec/pg6_native_exec_main.cpp`; defaults are `ExecutorOptions` in `runtime/gpu/native_exec/native_executor.h`. `pg6_native_exec` accepts the same executor options with the same names.

| Name | Default | What it does | Ceiling / PR | Profile |
|---|---|---|---|---|
| `--window` | off | live GPU stream into the Dawn native executor in a window (PLAYGTA6_NATIVE_EXECUTOR builds) | #663 | n/a |
| `--live-executor` | off | the same live path into an offscreen swapchain, no window (CI / smoke / A/B boots) | #663 | n/a |
| `--present-mode auto\|fifo\|mailbox\|immediate` | auto | window present mode (auto: mailbox, immediate, fifo; unsupported falls back, logged) | #663 | n/a |
| `--max-fps N` | 0 (off) | host-side present cap; guest pacing is unchanged | #663 | n/a |
| `--present-interval honor\|min1` | min1 | title-driven present gap: honor = the title's sync interval (console timing, `-ConsoleTiming`), min1 = 1 vblank | #1861 | n/a |
| `--no-present-pacing` | pacing on | turns guest present pacing off (benchmarks) | #663 | n/a |
| `--timer-resolution 1ms\|default` | 1ms | Windows timer resolution for guest `Sleep`; `default` keeps the OS tick as an A/B baseline (the harness also opts out of execution-speed throttling, #2599) | #1975 | n/a |
| `--submit-budget-ms N` | 250 (0 off) | cut a submit at a pass boundary once its estimated GPU time (measured average per pass) reaches N ms (TDR safety) | #663 | no |
| `--submit-worst-budget-ms N` | 1000 (0 off) | the same cut on the recent worst-case GPU-time estimate (decayed max per pass) | #2608, #663 | no |
| `--compute-pass-max-dispatches N` | 128 (0 off) | end a compute pass and begin a new one after N dispatches so the budgets can cut inside one huge pass | #2627, #663 | no |
| `--submit-max-passes N` | 512 (0 off) | cut the open submit at a pass boundary after N passes, whatever the GPU-time estimates say | #2639, #663 | = 512 (device loss on over-long submits) |
| `--submit-max-indirect N` | 256 (0 off) | the same after N indirect dispatches / draws | #2639, #663 | = 256 |
| `--split-passes` / `--no-split-passes` | off | one command buffer per pass (a bad pass no longer drops the whole frame; much slower) | #663 | no |
| `--usage-snapshots` / `--no-usage-snapshots` | off | snapshot a read binding of a resource the same draw writes (copies GBs in the in-world scene) | #663 | no |
| `--no-async-pipelines` | async on | create pipelines synchronously instead of with Create*PipelineAsync | #663 | no |
| `--pipeline-wait-ms N\|inf` | 500 | per-frame wait for a still-compiling async pipeline; past it the draw is skipped (drop reason `pipeline_pending`) | #663 | no |
| `--pipeline-wait-fullscreen-ms N\|inf` | 1000 | the same wait for vertex-buffer-less (fullscreen) pipelines | #663 | no |
| `--dawn-trim on\|off` | on | hand Dawn's unused pooled heaps back to the OS when allocator slack passes a pressure-aware threshold | GPU local > 3 GiB; host private > 12 GiB; #2659, #2673 | = on |
| `PG6_ALIAS_SHARE=1\|0` | off (0 forces off) | read-only bindings of one buffer in a dispatch share one scratch copy instead of one each (byte-exact vs the CPU model) | GPU local > 3 GiB (alias scratch 866 MiB at the peak); #2660, #2670 | = on |
| `PG6_BG_SHARE=0` | share on | create a Dawn bind group per cache miss again (A/B of bind-group sharing) | #663, #2305 | no |
| `PG6_BIND_GROUP_BUDGET` | 131072 | live Dawn bind groups the executor keeps; older ones are dropped and rebuilt from the journal | GPU local > 3 GiB; #2203 | no |
| `PG6_GUEST_BIND_GROUP_BUDGET` (also `PLAYGTA6_GUEST_BIND_GROUP_BUDGET`, `PLAYGTA6_BIND_GROUP_BUDGET`) | 16384 (0 = unlimited) | guest-side bind-group budget LRU of the D3D12 bridge | #1077, #2561 | no |
| `PG6_NO_BINDING_ACCESS` | unset | set (any value) turns the per-binding access tracking off (diagnosis) | #663 | n/a |
| `PG6_FORCE_WARP=1` | unset | use Dawn's software adapter (D3D12 WARP) even where the caller did not ask for it (GPU-less CI, tests) | #2667 | n/a |
| `--adapter warp\|gpu` (`pg6_native_exec`) | gpu | request WARP instead of a GPU | CI smoke | n/a |
| `--gpu-validation` | off | strict Dawn validation and an error scope per packet (slow, diagnosis) | #663 | no |
| `--gpu-error-scopes` | off | attribute device errors (phase, present, shader hashes) in the report | #663 | no |
| `--no-fragment-binding-shift` | shift on | keep a pre-#1868 pack's fragment `@group(0)` numbering instead of renumbering | #1868 | no |
| `--wgpu-features <mask>` | browser player's negotiated set | WebGPU feature bits of the device that replays the run (texture format choice) | #2419 | no |
| `PG6_KEEP_WGSL` | unset | set keeps the pack's WGSL text after its module and scans exist (default drops it to save host memory) | #2084 | n/a |
| `PG6_LOG_UNFILTERABLE` | unset | set logs the first 40 unfilterable-texture dummy substitutions | #663 | n/a |
| `PG6_DEBUG_GPU_HANG_AT_FRAME=N` | 0 (never) | inject an on-purpose GPU hang after frame N's submit (stall / recovery tests) | #2616 | n/a |

## 2. Memory (host and GPU)

| Name | Default | What it does | Ceiling / PR | Profile |
|---|---|---|---|---|
| `PLAYGTA6_COLD_PARK=N` | 64 | idle precollects before a cold write-watched granule parks; 0 = never | host private > 12 GiB; #2410 | no |
| `PG6_HOST_ALLOC_TAGS=0` | tags on | turn the mimalloc per-subsystem attribution (`mimalloc_tags`, 8192 sites) off | host private > 12 GiB; #2663, #2680 | n/a |
| `PG6_MI_PURGE=burst\|always` | off | mimalloc purge delay 0 while a compile runs (`burst`, the compile gate) or for the whole run (`always`); otherwise 10 ms. mimalloc purges a freed span only when its owner thread next touches the segment, so threads that go quiet after a compile keep the commit | host private > 12 GiB; #2419 | no |
| `PG6_HOST_ALLOC_TAG_INTERVAL_KB=N` | 128 | byte-sampling gap of the tag scopes | #2663 | n/a |
| `-DPLAYGTA6_MIMALLOC=ON\|OFF` (CMake) | ON | route the native harness's `operator new/delete` through mimalloc (2.5.5) | #2518, #2618 | n/a |
| `--recovery-journal-cap-mb N` / `PG6_RECOVERY_JOURNAL_CAP_MB` | 0 = off | opt-in cap of the device-loss journal; dropped content comes back empty after a loss (owner decision pending) | host private > 12 GiB (journal ~1.1 GiB); #2679 | **no** (deliberately) |
| `--recovery-journal-offthread` / `PG6_RECOVERY_JOURNAL_OFFTHREAD=1` | off | the device-loss journal's copies (~4.5% of the executor thread) run on the GPU stall watcher thread instead (no new thread; needs D3D12 and the stall watch); a recovery waits for pending copies first, so it replays the same journal. Report: `journal_offthread_*` in `native_executor` | executor ms/frame; #663 | no |
| `PG6_DAWN_D3D12_OWN_HEAP_MIN_KIB=N` / `PG6_DAWN_D3D12_OWN_HEAP_MAX_KIB=M` | off / 4096 | patched Dawn only (`third_party/dawn/0005`): D3D12 resources of a size in [N, M) KiB are committed at their exact size instead of a power-of-two block in a 4 MiB buddy heap; smaller ones stay sub-allocated. Read at device creation | GPU local > 3 GiB vs host private > 12 GiB; #2419 | no |
| `--dawn-cache <dir\|off>` | `<data root>\dawn-cache`, else `%LOCALAPPDATA%\playgta6\dawn-cache` | persistent Dawn blob cache (compiled pipelines per title / Dawn build / adapter) | host private > 12 GiB (cold cache ~ +9 GiB burst); #2617 | n/a |
| `--dawn-cache-max-mb N` | 2048 (0 = unbounded) | LRU cap of the title's cache directory | #663 | n/a |
| `--pipeline-warm-list <file\|off>` | per title under the cache dir | warm list of pipelines to compile ahead of use | #2503, #2512 | n/a |
| `--bcpack-tables <file>` / `PLAYGTA6_BCPACK_TABLES` | none (BCPack requests fail `E_NOTIMPL`) | your own BCPack table file; layout checked by `tools/check_bcpack_tables.py` | #2521, [BCPACK.md](BCPACK.md) | n/a |
| `--host-stack-mb N` | 4096 | host stack reserved for the guest's main thread | #663 | no |
| `--data-root DIR` (tools) / `PLAYGTA6_DATA_ROOT` | unset | one root for every per-user folder (caches, saves, screenshots, `keymap.ini`, dawn-cache, prebuilt, runs, ...); per-location overrides still win | #2688 | n/a |

Not switchable (no flag, by design, #2633): the live browser-parity hard stop on threads > 64, host private > 12 GiB, GPU local > 3 GiB and a DirectStorage worker stall > 30 s; the lossless <= 2 GiB VRAM budget and the 1536 MiB texture LRU (#2656, #2674); the 8-processor guest cap (#2657).

## 3. Threads and compile

| Name | Default | What it does | Ceiling / PR | Profile |
|---|---|---|---|---|
| `--compile-concurrency N` / `PG6_COMPILE_CONCURRENCY` | -1 = by RAM: <= 16 GiB 4, <= 32 GiB 6, else 8 (0 = unbounded) | most pipeline compiles at once (shader jobs, async pipelines, replay builders, sync creations share one gate); flag wins over env | threads > 64; host private > 12 GiB; warn at 8 in flight; #2629, #2668 | cap 4 |
| `PG6_COMPILE_BUDGET_MB` (env only) | unset = what is left under 12 GiB private, within 512 MiB..2 GiB (0 = unbounded) | bytes budget for shader-module compiles: each reserves 220 x its WGSL (Tint peak, measured 205x) and waits while the running ones hold the budget; one is always admitted alone; report `compile_budget_*` | host private > 12 GiB; #2708 | n/a |
| `PG6_SHADER_WORKERS=N` | hw/4 clamped to 1..2 (0 = off, max 16) | shader worker threads that materialize pack shaders (a ~3 MB WGSL parse each) | threads > 64; host private > 12 GiB | cap 2 |
| `--pipeline-replay-threads N` | 0 = record only | background threads that recreate the recorded pipelines at boot (not a clear win; use `--prewarm-only`) | threads > 64; compiles in flight; #2617 | cap 2 |
| `--pipeline-replay <file\|off>` | beside the Dawn cache (`pipeline-replay-<pack id>.pg6r`) | pipeline descriptor replay file; async pipelines the title creates are recorded into it | #2617 | n/a |
| `--prewarm-only` (`pg6_native_exec`) | off | no trace: recreate the pack's recorded pipelines on the title's Dawn cache, print replay counters, exit | #2617 | n/a |
| `--replay-threads N` (`pg6_native_exec --prewarm-only`) | 0 | builders of the prewarm, capped by `--compile-concurrency` | #2617 | n/a |
| `--title <name>` (`pg6_native_exec --prewarm-only`) | `title` | cache sub-folder name; `play_native.ps1 -Prewarm` passes the exe file name | #2678 | n/a |
| `--dstorage-workers N` | 1 (1..16) | DirectStorage worker threads | threads > 64; DirectStorage stall > 30 s; #518, #2594, #2650 | cap 4 |
| `-DPLAYGTA6_NATIVE_EXECUTOR=ON` (CMake) | OFF (the play scripts turn it on) | build the Dawn-backed executor (`--window`, `pg6_native_exec`) | #663 | n/a |

Fixed thread bookkeeping (no switch): exact Wasm64-equivalent thread count with per-module attribution and a 64-thread parity check (#2665, #2666), bounded XTaskQueue / delay-timer / helper threads (#2650).

## 4. Recovery and stall

| Name | Default | What it does | Ceiling / PR | Profile |
|---|---|---|---|---|
| `--gpu-stall-ms N` / `PG6_GPU_STALL_MS` | 10000 (0 = off) | the GPU completed nothing for N ms while work was pending = a stall (D3D12 backend; flag wins) | diagnosis; #2616, #2635 | no (deliberately) |
| `--gpu-stall-action stop\|recover\|report` | stop | stop ends the run with fault kind `gpu_stall` and the oldest unfinished submit's record; recover removes the device so the device-loss recovery continues; report only logs and counts | #2616 | no |
| `PG6_GPU_STALL_REMOVE=1` | unset | earlier opt-in switch for `recover` (used only when `--gpu-stall-action` is not given) | #2616 | n/a |
| `--breadcrumbs` | off | submit every pass on its own so a device loss names the first unfinished pass and its shaders (`device_lost_breadcrumb`); slow | #2640, #663 | no |
| `--recovery-journal-cap-mb N` | 0 = off | see section 2 | #2679 | no |
| `--skip-shader <hash>` (repeatable) / `--skip-shader-file <file>` | none | skip every draw / dispatch of that shader (quarantine of known GPU-hang shaders) | #1946, #2514 | n/a |
| `--auto-quarantine <path>` / `--no-quarantine-list` | off | quarantine failed pipelines into a list / ignore the repo's built-in quarantine list | #1984, #1946 | n/a |
| `PG6_RUN_GPU_STALL_E2E=1` (ctest) | unset | run the 30+ s WARP stall end-to-end test (`test_native_exec_gpu_stall`); CI sets it with `PG6_FORCE_WARP` | #2635, #2667 | n/a |
| `--dump-on-fault` / `--no-dump-guest-memory` | off / guest memory included | write a minidump on a guest fault / make it host-only (guest stacks and register-referenced memory are included by default) | #2507 | n/a |
| `--no-fault-record` | fault record on | no fault_record / entry ring (benchmarks) | #663 | n/a |
| `--max-ms N` / `--watchdog-ms N` | 0 (off) | stop after N ms (not a fault) / turn a stuck boot into a watchdog fault | #2498 | n/a |
| `PLAYGTA6_HARD_STOP_SLOTS` | unset | `iface/slot/section;...` allow-list of hard-stop slots for the stop message | [HARD_STOPS.md](HARD_STOPS.md) | n/a |

## 5. Diagnostics and measurement

| Name | Default | What it does | Ceiling / PR | Profile |
|---|---|---|---|---|
| `--browser-profile` / `PG6_BROWSER_PROFILE=1` | off | every knob that serves a browser ceiling at its browser-fitting value, from one table; your own flags / env win | #2419; #2658, #2668 | (this switch) |
| `--overlay` | off | start with the stats overlay on (F3 toggles) | #663 | n/a |
| `--gpu-time-split` | off | per-pipeline GPU timing inside a pass (timestamps in passes) | #2630 | n/a |
| `--gpu-time-per-dispatch` | off | a pass per dispatch / draw batch so GPU time lands on single shader hashes (`gpu_time.top_by_max`); slow | #2570 | n/a |
| `--gpu-time-log <file>` | off | with `--window`, one `gpu_time` snapshot line per second | #663 | n/a |
| `--reorder-measure` | off | census of passes a compute / render reordering window would remove (measurement only) | #2606, #2614 | n/a |
| `--watch-pipeline <hash\|dxil id>[,...]` (repeatable) | none | always track these pipelines in the report's `pipeline_draws`; `cs:0x<hash>` entries log dispatches | #2569, #2571 | n/a |
| `--dump-targets-at N,...` / `--dump-targets-dir D` | off | write every render / storage target of those presents as PNG + `index.txt` | #663 | n/a |
| `--dump-probe all\|0x<hash>,...` / `--dump-inputs 0x<hash>,...` | off | per-draw occlusion probes / copy what the first draws read (whole bound ranges up to 64 MiB, non-zero span printed) | #2597 | n/a |
| `--screenshot-at N,...` / `--screenshot-dir D` | off / `%LOCALAPPDATA%\playgta6\screenshots` | save those presents as PNG (F12 always works) | #1827 | n/a |
| `--show-target <selector>` | off | present this render target / texture instead of the swapchain image | #663 | n/a |
| `--profile <file>` / `--profile-interval-us N` / `--profile-start-ms N` | off / 2000 / 0 | per-thread host PC samples (Windows) | #663 | n/a |
| `--profile-guest[=hz]` | off (1000 Hz) | per-function flat + inclusive guest profile and collapsed stacks | #663 | n/a |
| `--profile-split-ms <ms>[,<ms>]` | off | extra collapsed-stack files per time window (a screen's window) | #2528 | n/a |
| `PG6_WAIT_PROFILE=1` / `PG6_WAIT_PROFILE_MS=N` | off / 10000 | per-site `Sleep` / `WaitFor*` profile: overshoot, signal-to-wake latency, signaler site | #2529 | n/a |
| boot option `wait_profile_ms` (browser: `run_browser_boot.py --boot-options`) | 0 (off) | the same per-site profile (plus condvar sleeps) in N ms windows on the boot clock, last 64 windows x 12 busiest sites, symbolized, in `runtime_diagnostics.wait_profile` and the digest | #2419 | n/a |
| `PG6_EVENT_TRACE=1` / `PG6_EVENT_TRACE_HANDLES=0x15f,...` | off / `0x15f` | trace SetEvent / ReleaseSemaphore / waits on the chosen handles with thread and guest caller | #663 | n/a |
| boot options `section_open_va` / `section_close_va` / `section_report_ms` + build `--probe-functions` with both VAs | off / off / 30000 | watched sections: log opens / closes (thread, caller) and list sections open >= N ms in the report and `runtime_diagnostics.watched_sections` | #2419 | n/a |
| `--wasm-symbols` (`tools/run_browser_boot.py`) | off (stripped) | link runtime.wasm and the guest `guest_part_*.wasm` with function names + `runtime.js.symbols` (same optimization) so a trap's `wasm-function[N]` frames in console.log and `--cpu-profile` frames are named; relinks a stripped build | #2419 | n/a |
| `--cpu-profile START-END` (`tools/run_browser_boot.py`) | off | Chrome trace with V8's sampling CPU profiler (~1 ms, every thread incl. workers/pthreads) from START to END s after navigation: `cpu-trace.json.gz` (DevTools Performance / chrome://tracing) + per-thread self time by function and kind (guest `sub_*` / runtime wasm / JS / V8) in `cpu-profile.txt`; re-slice with `tools/browser_cpu_profile.py summarize <trace> --window A-B`. Blocked waits count as the waiting frame's self time. Pair with `--wasm-symbols` | #2419 | n/a |
| boot option `indirect_writer_trace` / `PG6_INDIRECT_WRITER_TRACE=N` | 0 (off) | N sampled ExecuteIndirects (every 7th mesh / type-105, every 97th other) get their argument record read back before the clamp pass and are classified against the writable storage buffer bindings of the compute dispatches recorded before them (same buffer / other buffer over the same GPU addresses / storage relocation home / dropped / elsewhere / none); logs `[i105w]` lines and a summary every 200 (`gpu/indirect_writer_trace.h`). Records in CPU-visible guest memory also log the guest CPU view (`cpu x y z`), and one the CPU sees as >= 32768 groups is always sampled (at most 64) | #2419 | n/a |
| boot option `indirect_writer_trace_from_ms` / `PG6_INDIRECT_WRITER_TRACE_FROM_MS=MS` | 0 | no writer-trace samples before MS after boot (late world frames) | #2419 | n/a |
| boot option `indirect_writer_trace_cs` / `PG6_INDIRECT_WRITER_TRACE_CS=hex,hex` | empty | writer trace samples only (every command of) these type-105 compute shaders; `new`: the first 16 commands of each type-105 shader first seen after `_from_ms` (late consumers whose hashes are unknown) | #2419 | n/a |
| boot option `eager_pso` / `PG6_EAGER_PSO=1` | off | create each PSO's predicted WebGPU pipeline (its own RTV / DSV formats, topology type, tight vertex strides) when the title creates the PSO instead of at its first draw / dispatch; the worker compiles it as a not-yet-drawn (speculative) pipeline and a first draw with the same key reuses it. At most 64 eager requests may wait for their first draw; a PSO created at that cap sends nothing (dropped) and compiles lazily at its first draw. After a device recovery a not yet drawn eager pipeline is requested again by its first draw. `[eager_pso]` lines count emitted / shared / skipped / dropped / re-requested and first-use hit / miss with the differing key part (targets, depth, primitive, multisample, vertex, other); `[eager_pso] window` lines give sent / dropped / hit / miss every 10 s (`gpu/eager_pso.h`) | #2419 | n/a |
| boot option `readback_guard_ms` / `PG6_READBACK_GUARD_MS=N` | 0 (off) | compute read-back scratch buffers get canaries, are poisoned on release and quarantined N ms; logs `[readback-guard]` OUT-OF-ORDER / UNDELIVERED / WRITE-AFTER-FREE / CANARY / DROPPED (`gpu/readback_scratch_guard.h`) | #2419 | n/a |
| boot options `compute_readback_min_presents` / `compute_readback_kb_per_present` | 0 / 0 (off) | speculative compute-texture read-backs (re-tiled into guest memory for CPU reads the runtime cannot observe): each texture at most once every N present epochs, at most M KiB per present epoch (the first of an epoch always passes); skipped textures keep their last re-tile. Report `gpu_readback` `compute_*`, work counter `compute_texture_retile_unchanged` (read-backs that brought no new bytes) | #2419 | n/a |
| boot option `readback_nonblocking_kinds` | 0 (every read-back holds) | bitmask of read-back kinds (1 buffer copy, 2 texture copy, 4 occlusion resolve, 8 timestamp resolve, 128 other resolve) whose read-back no longer holds the queue signals behind it; the bytes land in guest memory when delivered (`gpu/readback_hold_trace.h`) | #2419 | n/a |
| boot option `readback_hold_trace_ms` | 0 (off) | logs `[rb_hold] {...}` (cumulative read-back gate stats: issued / bytes per kind, held signals and held ms per kind of the read-back they waited for, held signals whose fence had a guest waiter) at most every N ms (`gpu/readback_hold_trace.h`) | #2419 | n/a |
| `PG6_COM_TRACE=1` / `PG6_AUDIO_TRACE=1` / `PG6_XMA_DUMP=<dir>` | off | COM call trace / raw audio-parameter bytes and voice trace / XMA context + input dump | #663 | n/a |
| `PG6_DUMP_PIPELINES=<dir>` / `--dump-pipelines <dir>` | off | dump the title's pipelines (dir outside the repo or under `work/`) | #663 | n/a |
| `--import-trace <file>` / `--import-trace-limit N` | off / 200000 | names + arguments of every import call | #663 | n/a |
| `--probe SPEC` / `--probe-file F` / `--hw-watch ...` / `--watch-guest-va ...` / `--watch-gpu-va ...` | none | guest function probes, hardware watchpoints, VA watches (see `playgta6_boot --help`) | #2486, #2485 | n/a |
| boot option `probes` (browser: `run_browser_boot.py --boot-options '{"probes": "SPEC; SPEC"}'`) | none | the same guest function probes in a browser run, specs separated by `;`, each hit logged as a `[probe-hit] {...}` line | #2419 | n/a |
| boot option `xmem_ring_start_ms` (browser) | off | record XMem window-slot events (maps, relocations, DirectStorage writes) from that many ms after boot; probes with `ring=REG` and guest faults dump them as `[xmem-ring]` lines (docs/WHEN_IT_CRASHES.md) | #2419 | n/a |
| `--bg-trace` (`tools/run_browser_boot.py`, `?bgTrace=1`) + boot option `bind_group_trace` | off | bind-group id lifecycle trace: the worker classifies every `SetBindGroup2: unknown bind group` by the id's history (`[bg_trace]` lines: destroyed / never created / not created yet / worker evicted or pruned / create failed, with create-failure reasons); the runtime tags every retired id with its reason and checks each executed list for sets of retired ids, first and re-executions (`[bg_trace_rt]` lines). Layouts and pipelines too: the worker classifies a reference to a bind group layout / pipeline layout / pipeline it does not hold (CreateBindGroup2, CreatePipelineLayout, pipeline creates, SetPipeline not found) by the id's last state (never created / create failed / destroyed / pending / async failed / ranged wait) as `[bg_trace] {"unknownObject"…}` lines; the runtime checks every layout reference written to the worker against the layouts written before it (`[bg_trace_rt] {"unsent_layout"…}`, summary `unsent_layout_refs`) | #2419 | n/a |
| `--gpu-call-timing` (`tools/run_browser_boot.py`, `?gpuCallTiming=1`) | off | WebGPU call timing in the GPU worker (`web/workers/gpu_call_timing.js`): every `GPUDevice`/`GPUQueue`/encoder/buffer/texture call is timed with `performance.now()`; calls over 250 ms log one `[gpu_call_slow]` line (method, argument sizes/formats, frame, packet opcode, ring read/write position, PSO queue), and a `[gpu_call]` line per second carries the call-duration histogram and top methods. The run report's `frame_breakdown` line also shows `worst_wall_ms` (longest present-to-present wall time) and `phase_over_wall_frames` (frames whose phase sum exceeds their wall time: a timing artifact) | #2419 | n/a |
| `--proc-mem-sample-s N` (`tools/run_browser_boot.py`, `tools/browser_proc_mem.py`) | off | Read-only memory sampler: every N s (>= 0.1) the private bytes and working set of the chrome.exe processes whose command line carries this run's `--user-data-dir` are summed per gpu / renderer / browser / utility (helper types fold into utility), with the machine's commit used and limit, into `procmem.csv` in the run dir; the report's `proc_mem` holds the sample count and the peaks (MiB, with the time of the peak total). Nothing is opened for write, signalled or killed. The report's `worker_busy` (parsed from the `--rb-trace` `[rb_trace]` lines: busy %, idle % split by cause, and from `--gpu-call-timing` `[gpu_call]` lines: time inside WebGPU calls) covers the windows after the IN_GAME milestone and the whole run | #2419 | n/a |
| `--submit-cap N` (`tools/run_browser_boot.py`, `?submitCap=N`) | off | Smaller GPU submits in the GPU worker (`web/workers/gpu_submit_cap.js`): lowers the pass dispatcher's mid-frame submit limits (defaults 64 dispatches / 32 passes / 128 draws) to N dispatches, ceil(N/2) passes and 8*N draws per `queue.submit` (N 1..64; `8` equals the `--gpu-breadcrumbs` split) without the breadcrumb completion callbacks, to check whether small submits alone avoid the `DXGI_ERROR_DEVICE_HUNG` device loss | #2419 | n/a |
| `--submit-batch K` (`tools/run_browser_boot.py`, `?submitBatch=K`) | off | Submits K mid-frame chunks per `queue.submit` (`web/workers/gpu_submit_batch.js`, 2..64) instead of one each. Chunk cuts and queue order are unchanged: held command buffers go out ahead of any other submit, and are submitted before any `writeBuffer`/`writeTexture`/`onSubmittedWorkDone`, deferred destroy drain and at the end of every `_flushPresent`. Dawn D3D12 records one submit as one `ExecuteCommandLists`, so on the GPU a batch is K chunks long. Logs `[submit_batch]` (chunks and submits per present, cut reasons) every 10 s. Off with `--gpu-breadcrumbs` | #2419 | n/a |
| `?pipelineWaitMs=X` | `0` (off) | Short stall for swapchain pipelines (`web/workers/present_pipeline_wait.js`): a draw in a render pass that writes the swapchain whose render pipeline is still compiling builds it synchronously (the `?computeNoSkip` path) instead of being skipped, while the frame has spent < X ms (max 1000) in such compiles. Only pipelines whose WGSL is already fetched and <= 64 KiB; one compile may run past X. Counters in a `[pipeline_wait]` log line | #2419 | n/a |
| `?pipelineWaitAll=1` (`run_browser_boot.py --pipeline-wait-ms X --pipeline-wait-all`) | off | With `?pipelineWaitMs=X`: wait in every render pass, not only the swapchain pass, and lift the 64 KiB WGSL limit (the per-frame budget still bounds the stall). At world entry most scene pipelines are still compiling; their draws were dropped, the scene targets stayed black and whole frames presented black | #2419 | n/a |
| `?remapCache=N` (URL only) | 4096 | Size of the GPU worker's layout:'auto' remapped bind-group cache (`remappedBindGroupCacheLimit`, N 256..65536). Remapped groups fold the root-constant dynamic offsets into their key, so a frame whose (pipeline, bind group, offset) set is larger than the cache thrashes it and every remap becomes a `createBindGroup`. Check the `auto_remap_*` sites of the per-site `createBindGroup` counters and `remappedBindGroupEvictions`; `tools/bench_worker_packet_decode.mjs --auto-layout --remap-cache N` shows the effect without a browser | #2419 | n/a |
| `--frame-graph-trace [N]` (`tools/run_browser_boot.py`, `?frameGraphTrace=N`) | off | Opt-in 1-frame backwards swapchain tracer ("RenderDoc-lite", `web/workers/frame_graph_tracer.js`): `1` (default) triggers on the first present after 360 s or present #4000, `N >= 10` triggers on present #N. Records up to 512 render/compute passes, probes up to 24 copy-compatible 2D color targets via one reusable staging buffer, walks backwards from the swapchain (`depth <= 12`, cycle-safe) to report `firstZeroOutputPasses` and `nonZeroProducers` in a sanitized `[frame_graph_trace]` JSON line (`boot.log` + `boot-report.json`), and auto-disarms after capture | #2419 | n/a |
| `?presentPolicy=always\|lastGood\|lastGoodAny` + `?presentHoldMs=N` + `?presentHoldFrames=N` | `always` | Present policy for frames with skipped draws (`web/workers/present_policy.js`): `lastGood` draws the last fully rendered canvas image over a frame whose swapchain-writing render passes skipped a draw (pipeline still compiling or failed), `lastGoodAny` does so for any skipped draw. Both modes also hold a frame that dropped any draw or compute dispatch while its pipeline compiled asynchronously (`pendingAsyncPipelineSkips`, any pass: the scene passes feed the composite). Every good frame is copied into a same-size texture (needs the canvas COPY_SRC usage, which the policy pins on the swapchain so resize/recovery reconfigures keep it; a canvas reconfigured without it pauses the capture, re-requests COPY_SRC and re-arms). After `presentHoldMs` (default 2000) and `presentHoldFrames` (default 120) held frames without a good frame the frames are presented as rendered (both must pass, so frames seconds apart keep the last good frame). Counters in the telemetry snapshot `presentPolicy` and every 10 s in `[present_policy] window` lines (frames, captured, held, tainted draws, async pipeline drops `async_skips` / `async_frames`, frames presented as rendered by reason) | #2419 | n/a |
| `--no-bg-fast-path` (`tools/run_browser_boot.py`, `?bgFastPath=0`) | on | GPU worker bind-group fast path: `web/workers/pass_bind_group_dedup.js` skips a pass `setBindGroup` when the same encoder already has that group with the same dynamic offsets in the slot (the flag leaves the wrapper in count-only mode; `--rb-trace` lines carry `setBindGroup.issued/skipped`), and `web/workers/replay_bind_group_stage.js` stages CreateBindGroup records for the device-loss replay log and moves them into the log only when a reader needs them (bind groups destroyed while staged never touch the log) | #2419 | n/a |
| `--gpu-capture <file>` and `--gpu-capture-frames/-payloads/-thin-uploads/-start-ms/-start-at-script` | off (10 frames) | record the GPU packet stream to a `.pg6trace` for replay | #663 | n/a |
| `--input-script <file>` + `--host-input` | none | scripted controller buttons, then your real keyboard / pad take over (handover logged) | #2519, #2621 | n/a |
| `--record-input <file>` / `--keymap <file>` | off / `%LOCALAPPDATA%\playgta6\keymap.ini` | record real input / rebind keys and mouse | #663 | n/a |
| `--audio-out` / `--audio-dump <wav>` / `--audio-mmcss pro-audio\|audio\|off` | off | live WASAPI playback / WAV of the stereo mix / render-thread MMCSS class (`PLAYGTA6_AUDIO_MMCSS`) | #663 | n/a |
| `--console-mode N` / `--sandbox-id ID` / `--user-age-group unknown\|child\|teen\|adult` / `--save-dir D` | Series X / `RETAIL` / unknown / persistent | title-facing environment settings | #663 | n/a |
| `--survey` / `--no-tls-callbacks` / `--no-entry` / `--quiet` / `--max-calls N` / `--stack B` / `--survey-return A` | off | bring-up and survey switches of the harness | #663 | n/a |
| `--flush-full` / `--flush-crosscheck [n]` / `--no-xmem-shared-pages` / `--native-pipelines` / `--fence-lag` / `--eager-gpu-objects` | off | GPU flush and D3D12-object bridge A/B switches | #663 | n/a |
| `--arena-log-limit N` | 4096 | arena log entries kept in the report | #663 | n/a |

## 6. Build

| Name | Default | What it does | Ceiling / PR | Profile |
|---|---|---|---|---|
| `PLAYGTA6_CMAKE_ARGS` | unset | extra `cmake` configure arguments for the harness, shell-split (e.g. `-DPLAYGTA6_DAWN_PATCHED=ON`) | #2603, #2523 | n/a |
| `-DPLAYGTA6_DAWN_PATCHED=ON\|OFF` | OFF (`update_prebuilt.ps1` turns it ON when the SDK is there) | build Dawn from the pinned commit with `third_party/dawn/*.patch` (reused indirect-dispatch validation bind group, ~17 % faster heavy frames) instead of the prebuilt release | #2523, #2615, #2628, #2641 | n/a |
| `PLAYGTA6_WINSDK_DIR` | unset | folder with the Windows SDK 10.0.26100+ (NuGet layout from `tools/fetch_winsdk_nuget.py <dir>`, ~2.5 GB) for the patched Dawn sub-build | #2615 | n/a |
| `PLAYGTA6_DAWN_JOBS=N` | all cores | caps Dawn's `/MP` and the generator's parallel projects (many-core hosts run out of compiler heap, C1060) | #2615 | n/a |
| `PLAYGTA6_DAWN_CACHE_DIR` | `%LOCALAPPDATA%\playgta6\cache\dawn` (`~/.cache/playgta6/dawn`) | where the patched Dawn is built once per (commit, patch set) | #2523 | n/a |
| `PLAYGTA6_OBJ_CACHE` / `PLAYGTA6_OBJ_CACHE_MAX_GB` / `PLAYGTA6_CACHE_ROOT` | `<cache root>\objcache` / see tool help | shared object cache of the native build, its size cap and the cache root | [BUILD_CACHING.md](BUILD_CACHING.md) | n/a |
| `PLAYGTA6_CACHE_MAX_GB` | 40 (0 = no cap) | size cap over ALL the build caches together (object, lift, shard, recomp, targets, wasm, Dawn blob, patched-Dawn build and the `<cache root>\fc` FetchContent downloads, the latter only after 7 days idle): at the end of `build_native_boot.py`, `run_native_boot.py` and `run_browser_boot.py` the least recently used entries of any cache are removed until the total fits; entries used in the last hour, locks/temporaries and each cache's newest entry are never removed (concurrent builds are safe, vanished files are skipped) | [BUILD_CACHING.md](BUILD_CACHING.md) | n/a |
| `PLAYGTA6_RUNS_KEEP` / `PLAYGTA6_RUNS_KEEP_DAYS` | 20 / 7 (`PLAYGTA6_RUNS_KEEP=0` = never remove runs; `PLAYGTA6_RUNS_KEEP_DAYS=0` = no age test) | run directory retention, applied with the cache cap at the end of `build_native_boot.py`, `run_native_boot.py` and `run_browser_boot.py` (and by `python tools/trim_caches.py --apply`): per runs root every run beyond the newest N that is also older than D days is removed; the newest N, younger runs, runs with a fresh lock and anything inside a prebuilt stay; not part of `PLAYGTA6_CACHE_MAX_GB` | [BUILD_CACHING.md](BUILD_CACHING.md) | n/a |
| `PLAYGTA6_LIFT_CACHE` / `PLAYGTA6_RECOMP_CACHE` / `PLAYGTA6_LLVM_BIN` | see tool help | lift cache, recomp cache and LLVM tool directory | [BUILD_CACHING.md](BUILD_CACHING.md), [LLVM_TOOLCHAIN.md](LLVM_TOOLCHAIN.md) | n/a |
| `build_native_boot.py --native-executor`, `-O t\|f\|0..3`, `--jobs N`, `--cache-dir`, `--cache-max-gb`, `--data-root` | executor off, `-O t`, all cores | build options of the native harness build | #663 | n/a |
| `build_shader_pack.ps1 -Verify` / `check_wgsl_pack.py --tint --detail-out` | off | offline WGSL gate of a shader pack (naga, optionally Tint) with a per-module failure table | #2583, #2596, #2590 | n/a |

## 7. Play scripts

`tools/play_native.ps1` (native, `-Help` prints a summary), `tools/play_local.ps1` (browser build in a headed Chrome), `tools/update_prebuilt.ps1` (ready-made builds).

| Name | Default | What it does | Ceiling / PR | Profile |
|---|---|---|---|---|
| `play_native -Prebuilt` | off | play the build made by `update_prebuilt.ps1` (never builds; prints its source commit and how far behind `origin/main` it is) | #1862 | n/a |
| `play_native -BrowserProfile` | off | passes `--browser-profile` to the harness | #2658 | (this switch) |
| `play_native -Prewarm` | off | before playing, compile the pack's recorded pipelines into the play run's Dawn cache (`pg6_native_exec --prewarm-only --title <exe name>`); fails without an earlier recording | #2678, #2617 | n/a |
| `play_native -ExtraArgs a,b` | none | further `playgta6_boot` options, appended after `--` (with `-File`, a lone `--opt,v1,v2` string is split) | #2514, #2516 | n/a |
| `play_native -SkipShader h1,h2` / `-SafeSkips` | none / off | one `--skip-shader` per hash / skip the known GPU-hang shader `0x1d5ef96dc60f41ea` (until #2435) | #2514, #2531 | n/a |
| `play_native -InputScript menu-to-ingame` (and other presets) | none | scripted menus first, then your keyboard / pad take over | #2519, #2621 | n/a |
| `play_native -PresentMode` / `-MaxFps` / `-ConsoleTiming` / `-AudioMmcss` | auto / 0 / off / default | window present mode / present cap / honor the title's sync interval / audio render-thread class | #663 | n/a |
| `play_native -BcpackTables <file>` | `$env:PLAYGTA6_BCPACK_TABLES` | your BCPack tables; layout checked first | #2521 | n/a |
| `play_native -FreshSetup` / `-Record` / `-RecordFile` / `-Keymap` / `-SaveDir` | off | new empty save dir / record real input / key rebinding file / save directory | #663 | n/a |
| `play_native -DataRoot <dir>` / `play_local -DataRoot` / `update_prebuilt -DataRoot` | `$env:PLAYGTA6_DATA_ROOT` | keep every per-user folder under `<dir>`; `tools\move_data_root.ps1` moves existing data | #2688 | n/a |
| `play_native -NoBuild` / `-TrustBuild` / `-NoBootLock` / `-Update` / `-DryRun` | off | build and checkout control; `-DryRun` skips `git fetch` (hermetic) | #2623, #2645 | n/a |
| `update_prebuilt -StockDawn` | patched when the SDK is found | force the stock (prebuilt) Dawn | #2641 | n/a |
| `update_prebuilt -FetchWinSdk` | asks | fetch the Windows SDK NuGet packages without asking (to build the patched Dawn) | #2641, #2615 | n/a |
| `update_prebuilt -SkipSmoke` | smoke on | skip the ~75 s headless menu-flow smoke boot that gates the swap | #1862 | n/a |
| `update_prebuilt -Web` | native | build the browser prebuilt (`play_local -Prebuilt`; dir `-Dir`, `PLAYGTA6_PREBUILT_WEB_DIR`, else `<data root>\prebuilt-web`) | #1862 | n/a |
| `play_local -Prebuilt` / `-PrebuiltDir` | off | play the browser build made by `update_prebuilt.ps1 -Web` without compiling (serves `$env:PLAYGTA6_NATIVE_SHADER_PACK` via automatic >64 MiB HTTP Range streaming when present, else falls back to the staged v1 subset) | #1862, #2598 | n/a |
| `play_local -LowRam` / `-NoLowRam` / `-PthreadPoolSize N` | auto on when host RAM <= 20 GB (`PLAYGTA6_HOST_RAM_GB` overrides) | 16 GB browser mode: lazy Wasm flags, bounded pthread pool, ramProfile=low | #2419, #1077 | n/a |
| `play_local -SkipShader` / `-SafeSkips` | none / off | `?skipShaders=` / `?safeSkips=1` (browser shader quarantine) | #2562 | n/a |
| `play_local -SkipShaderRepack` / `-AllowStale` | off | bypass automatic shader repacking / allow a stale build (amber STALE BUILD badge) | #2579 | n/a |
| `PLAYGTA6_EXE` / `GTA6_GAME_DIR` / `PLAYGTA6_NATIVE_SHADER_PACK` / `PLAYGTA6_SHADER_PACK` | unset | game exe, package dir, std pack for native play, shader pack for the browser build | [PLAY_LOCALLY.md](PLAY_LOCALLY.md) | n/a |
| `PLAYGTA6_PREBUILT_DIR` / `PLAYGTA6_PREBUILT_WEB_DIR` | `<data root>\prebuilt`, `...\prebuilt-web` | where the prebuilt builds live | #1862 | n/a |
| `PLAYGTA6_CHROME_ARGS` | unset | extra Chrome switches (shell-split) appended to the browser runners' launch args, for headless/headed experiments | #663 | n/a |
| `PLAYGTA6_CHROME` / `CHROME_PATH` / `PLAYGTA6_PIPELINE_DUMP` / `PLAYGTA6_SAVE_DIR` | auto-detected / unset | Chrome binary, pipeline dump dir for auto-repack, save directory | #663 | n/a |

## 8. A/B tooling

| Name | Default | What it does | Ceiling / PR | Profile |
|---|---|---|---|---|
| `tools/boot_ab.py --control-harness A --candidate-harness B -- <run_native_boot args>` | repeats 2 | back-to-back control / candidate boots, one table (heavy-frame ms, executor / encode / flush / GPU ms, device errors, traps, sleep overshoot) | #2604 | per side |
| `--repeats N` / `--alternate` / `--order control-first\|candidate-first` | 2 / off / control-first | runs per side; flip the order each repeat (AB BA) so host drift does not favour one side | #2604 | n/a |
| `--allow-stale-pack` (`tools/boot_ab.py`) | off: refuse | a `--shader-pack` (after `--` or in `--<side>-args`) built by a translator older than the required fixes (`REQUIRED_FIXES` in `tools/shader_pack_freshness.py`; now #2651's nested-loop step budget, whose absence can hang the GPU: `gpu_device_lost`) is an error (exit 2) before any boot, so a measurement never silently uses a hang-prone pack; with the flag it runs and the table notes `STALE shader pack (allowed)`. `--control-run` / `--candidate-run` are judged by the `shader_pack.stale` of their report. `--dry-run` only warns. A pack with no stamp (`unknown`) is only noted | #2706, #2651 | n/a |
| `--allow-stale-pack` (`tools/run_native_boot.py`, `tools/run_browser_boot.py`) | off: warn | with a `--shader-pack` built by a translator without the required fixes the run prints `WARNING: shader pack ... without #2651 ...` (also in `digest.txt` for native) and records `shader_pack` = `{name, status: fresh\|stale\|unknown, stale, allow_stale, translator_commit, commit_source, missing}` in `boot-report.json`; it never fails, the flag only turns the warning into `accepted`. The translator commit is the pack's `<pack>.stamp.json` `git_head`, else `build-info.json` `commit`; stale = it does not descend from the fix (`git merge-base --is-ancestor`); `python tools/shader_pack_freshness.py PACK` checks one pack (exit 1 = stale) | #2706, #2651 | n/a |
| `--control-boot-args` / `--candidate-boot-args` | none | `playgta6_boot` options after `--` for one side only | #2640, #663 | n/a |
| `--control-env KEY=VALUE` / `--candidate-env KEY=VALUE` | none | same-binary A/B of an environment switch (e.g. `PG6_ALIAS_SHARE=1`); repeatable | #2660 | n/a |
| `--browser-profile` / `--control-browser-profile` / `--candidate-browser-profile` | off | `--browser-profile` on both / one side | #2658 | (this switch) |
| `--draws LO-HI` / `--first-seconds N` | 100-999 / whole run | which presents count as heavy frames / only the first N seconds | #2604 | n/a |
| `--hold-lock pair\|session` / `--no-boot-lock` / `--boot-lock-timeout-min` / `--expected-run-min` | pair | hold the boot lock per pair (others interleave) or for the whole session; ETA basis of the queue | #2604, #2645 | n/a |
| `--overshoot-p90-limit-ms MS` / `--heavy-process PATTERN` | 2 | `HOST BUSY` threshold on guest_sleep overshoot p90 / extra info-only process patterns | #2605 | n/a |
| `--host-load-tls-ref-ms` / `--host-load-first-present-ref-s` / `--host-load-factor` / `--host-load-overshoot-p90-ms` / `--host-load-other-cores` / `--host-load-other-pct` (`run_native_boot.py`) | 340 ms / 3 s / 2 / 2 ms / 1 core / 15 % | thresholds of the report's `host_loaded` verdict: slow TLS_INIT or FIRST_PRESENT, sleep overshoot p90, other processes' CPU during the boot | #2605 | n/a |
| `PG6_NO_BOOT_LOCK=1` / `--no-boot-lock` | lock on | skip the machine-wide boot lock (intentional parallel runs) | #2604 | n/a |
| `PG6_BOOT_LOCK_PRIORITY=normal\|interactive` / `--boot-lock-priority` | auto (interactive for `--play`) | FIFO queue priority; interactive play goes ahead of queued boots, never preempts the holder | #2645 | n/a |
| `PG6_BOOT_LANE=perf\|correctness` / `--lane` (`--lane-ram-gib`, `--lane-vram-gib`; `PG6_BOOT_LANE_RAM_GIB`, `PG6_BOOT_LANE_VRAM_GIB`, `PG6_BOOT_LANE_MAX`) | perf | correctness-lane boots queue separately and run next to each other and one perf boot while free RAM / GPU memory allow; boots they overlap are marked host busy | n/a | n/a |
| `PLAYGTA6_BUILD_PRIORITY=below_normal\|idle\|normal` | below_normal | Windows priority class of every compiler tree the build entry points start (`build_native_boot.py` cmake/ninja/msbuild/llc/clang, `run_native_boot.py` cargo + harness build, `build_guest_wasm.py` emcc, `build_shader_pack.ps1`, `play_native.ps1 -Prewarm`, `live_vs_replay.py`, `native_replay_compare.py`); children inherit it. `normal` opts out; no effect off Windows | n/a | n/a |
| `PLAYGTA6_BUILD_YIELD=off` / `PLAYGTA6_BUILD_YIELD_MAX_WAIT_MIN` / `PLAYGTA6_BUILD_YIELD_JOBS` | on / 15 / 2 | builds do not start a new step while a perf-lane boot holds `boot.lock`; after the max wait (once per run) they go on with `--parallel` and concurrent steps capped to N. Nothing is killed; the correctness lane does not make a build wait. `host_load.window.build_processes` in `boot-report.json` (peak / mean build tools next to the boot) and the HOST BUSY warning say how many builds ran during a boot | n/a | n/a |
| `tools/build_yield.py status \| run -- CMD` | n/a | show the build priority / pause settings and whether a perf boot holds the lock / run CMD as a build step (priority + pause) | n/a | n/a |
| `PG6_BOOT_LOCK_DIR` / `PG6_BOOT_LOCK_HELD_BY` | `<data root>` / set by a session holder | lock directory / pid of a parent that holds the lock for a whole session (children inherit it) | #2604 | n/a |
| `tools/boot_lock.py status [--json] \| wait \| run [--name L] [--expected-min N] [--interactive] [--lane correctness] -- CMD` | n/a | inspect the queue with ETAs / wait for the lock / hold it around any command | #2604, #2645 | n/a |
| `tools/boot_compare.py`, `tools/compare_boot_reports.py --ignore P --time-tolerance R --count-tolerance R` | see help | compare finished runs / reports | #663 | n/a |
