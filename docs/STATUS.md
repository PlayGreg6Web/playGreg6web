# Status: how to play, how far it gets, what to use when it stops

Short and kept current: update the numbers below whenever a PR changes them. Details live in the linked
docs. No game files are in this repo; the executable and package stay outside (see [PLAY_LOCALLY.md](PLAY_LOCALLY.md)).

## Play natively (Windows, Dawn executor): the recommended way

```
$env:PLAYGTA6_EXE = "D:\game\game.exe"; $env:GTA6_GAME_DIR = "D:\game\package"
.\tools\play_native.ps1 -FreshSetup  # new empty save dir so the setup screens appear
.\tools\play_native.ps1              # later runs: builds what is stale, live window with audio and input
.\tools\update_prebuilt.ps1          # build once into a folder (atomic swap, prebuilt.json), incremental after
.\tools\play_native.ps1 -Prebuilt   # start that build in seconds: never compiles, prints its commit and how far behind main it is
.\tools\play_native.ps1 -Prebuilt -ShaderPack <pack> -SafeSkips -InputScript menu-to-ingame   # the way to reach the 3D phase today
.\tools\play_native.ps1 -ShaderPack <pack> -Prewarm   # once per pack, after one recorded run: compile the title's pipelines up front
```

- Env vars: `PLAYGTA6_EXE`, `GTA6_GAME_DIR`, `PLAYGTA6_NATIVE_SHADER_PACK` (else the newest `*.wgsl.pack`
  under `work/` is picked and printed; the std pack is picked automatically), `PLAYGTA6_PREBUILT_DIR` (native
  prebuilt, default `%LOCALAPPDATA%\playgta6\prebuilt`), `PLAYGTA6_PREBUILT_WEB_DIR` (browser prebuilt, default
  `...\prebuilt-web`). Flags: `-Prebuilt` (#1854, #1866), `-ShaderPack`, `-SafeSkips`, `-SkipShader <hash[]>`, `-ExtraArgs` (#2514, #2516),
  `-ConsoleTiming`, `-MaxMs`, `-SaveDir`, `-InputScript`, `-NoBuild`, `-DryRun`.
- **Playing today:** use a prebuilt, pass the std shader pack, and keep `-SafeSkips` on (it skips the known GPU-hang
  shader, see [How far the boot gets](#how-far-the-boot-gets)) until the translator fix lands. `-InputScript menu-to-ingame`
  plays the menus, then hands over to the real keyboard/pad when the script ends or on the first real key/pad event
  (#2519); Enter/Space = A.
- `-DryRun` (#1930) prints the resolved command and exits without building or launching. `-Prebuilt` prints a
  one-line staleness hint (commits to runtime, recomp, harness or shaders since that build; never blocks; #1926).
- `update_prebuilt.ps1` boots the fresh build headless first and swaps it in only if that smoke boot passes;
  on failure the old prebuilt and the `.new` folder stay. `-SkipSmoke` opts out, `-DryRun` prints the plan (#1948).
  A prebuilt is read-only for runners: run dirs, lock and marker go outside it, deletions inside it refuse (#1950);
  each gate run uses its own smoke run name, reads only its own report, and keeps the last 3 smoke runs (#1972).
- `--audio-mmcss pro-audio|audio|off` (env `PLAYGTA6_AUDIO_MMCSS`, `play_native -AudioMmcss`) sets the WASAPI render
  thread's MMCSS class; the mode and registration result show in the `audio_out` report (#1951).
- Input: the most recently active XInput pad drives the local user (switch on activity, reconnect in another slot
  works; rumble follows it, #1965); keys held with Alt never reach the guest, so Alt+Enter no longer taps A (#1964);
  focus loss releases the pad too (#1961).
- `-ConsoleTiming` (#1861) honors the title's present sync interval: menus run at the console's 30 fps instead of
  about 60 (default `--present-interval min1`); gameplay at interval 1 is the same.
- `python tools\trim_caches.py [--apply]` reports and LRU-trims all build caches to budgets (dry run by default); builders
  auto-trim when free disk < `PLAYGTA6_MIN_FREE_GB` (default 20). See [BUILD_CACHING.md](BUILD_CACHING.md).
- One cache root (`PLAYGTA6_CACHE_ROOT`, default `%LOCALAPPDATA%\playgta6\cache`, or `auto` = drive with most free space) holds the
  object, lift, shard-lift, recomp, targets and wasm caches for every tool; legacy dirs get a one-time hint, nothing is moved.
- F3 toggles a stats overlay (fps, frame-time graph, present mode, draws, GPU ms, underruns, fault text; #1852).
  All window hotkeys sit in one table, rebindable in `keymap.ini [hotkeys]`; `--show-target` keys are Ctrl+F7..F10 (#1844).
- A GPU device loss is recovered by the native executor instead of ending the run (#1836). Headless run of the same
  live path: `run_native_boot.py --live-executor` (#1847), no window.
- Build speed: runtime libs build while shards compile, precompiled headers (#1853); the default object pass list is
  tuned (`build_native_boot.py -O t`; `-O f` is faster codegen; #1878).
- Build times (game exe, warm caches; details in [BUILD_CACHING.md](BUILD_CACHING.md)): runtime-only change ~20-60 s;
  shim/no-op ~1 min; lifter change ~1.5-2 min + cargo (discovery cache hit, few shards); discovery rule change ~3.5-4 min
  (discovery ~155 s, 1 shard); new exe or cold cache ~8-9 min (compile 281 s). Players use `-Prebuilt` and never compile.
- Controls: keyboard and the first XInput pad; the key table is in [PLAY_LOCALLY.md](PLAY_LOCALLY.md)
  (Enter/Space = A, Backspace = B, WASD = left stick, arrows = D-pad, Esc = Menu). F11 toggles fullscreen, F12 saves a PNG screenshot (#1827).
- Mouse look is opt-in: `keymap.ini` `[mouse] look = on` captures the cursor via Raw Input; F8 releases it (all window hotkeys: keymap.ini `[hotkeys]`), a click
  re-captures (#1828). Also: key rebinding via `keymap.ini` (#1822), `-PresentMode`/`-MaxFps` (#1812), `-Record`
  (#1801), rumble forwarded to the XInput pad (#1809).
- The window scales per monitor DPI, keeps a minimum size, restores its last size and position, and the frame
  is letterboxed into it (#1736, #1739). Timer resolution is raised and `[live]` fps telemetry is printed (#1743).
- A persistent Dawn blob cache makes later starts faster (#1750). A live-mode stall is fixed (#1733).
- Window title shows `fps | frame | draws/frame`. Close the window or press Ctrl+C to stop.
- At a guest fault the window stays open on the last frame, titled `GUEST FAULT ...`, and the console prints
  the `fault_report.py` output right away. Close the window to finish the report.
- Saves persist under `%LOCALAPPDATA%\playgta6\saves`; `tools/saves.py` exports/imports them as a zip (#1811).
- Stability: concurrent-decommit faults in GPU buffer hashing and flush are fixed (#1817, #1818).
- `-Update` (native and browser scripts) fast-forwards the checkout to `origin/main` when it has no uncommitted tracked changes; otherwise it says why and continues. Every start warns when behind `origin/main`.

## Play in the browser

```
.\tools\play_local.ps1             # build if stale, local server, headed Chrome
.\tools\play_local.ps1 -InputScript chrome-to-ingame   # scripted input from the Chrome screens to in-game
```

- Needs Emscripten: the script finds `emcc` on PATH, `EMSDK`, or an install under `work/**/emsdk` and prints
  a fix hint otherwise (#1651). Also needs a shader pack (`work/splash.wgsl.pack` is picked up automatically).
- `.\tools\update_prebuilt.ps1 -Web` then `.\tools\play_local.ps1 -Prebuilt` plays a prebuilt browser build without
  compiling (#1862, #1877). With `PLAYGTA6_NATIVE_SHADER_PACK` pointing at a v2 std pack it serves the whole pack
  and the browser streams packs > 64 MiB automatically with HTTP Range (#1876, #2598); otherwise `update_prebuilt -Web` derives a
  v1 subset from the std pack (#1873). Dir: `PLAYGTA6_PREBUILT_WEB_DIR`.
- Default `-InputScript` is `calibration-skip`; `none` turns scripting off. Details and the boot options are in
  [PLAY_LOCALLY.md](PLAY_LOCALLY.md).

## How far the boot gets

How to run it: [quick start](PLAY_LOCALLY.md#quick-start-play-natively-windows).

Native gets through the account picker and the setup screens; the intro video and the loading art render; the title
then streams its world and reaches the **3D phase at about 35 to 80 s, where it runs at about 3 fps**. Std shader
pack reflection covers 31,777 of 31,822 shaders (#1735). Opus/PCM audio plays (14.7k voices, 0 failed), but **XMA music and ambience
are silent**: the decoder's codebooks are not the real ones (0 of 530k frames decoded) and the way forward is an owner decision
([XMA_AUDIO_DECISION.md](XMA_AUDIO_DECISION.md), #2527); the audio probe counters in the boot report (#1737) show it. The report's
"audio files N failed" counts probes of loose files that do not exist in the package, not real failures; #2626 splits them out. The page-table crash is fixed (#2101).

- **The 3D scene layer is black** (stdpack4, pack7 and pack9 alike). The visibility pass draws thousands of instanced
  draws with no coverage because its b6 per-instance buffer is 100% zero; b6 is written by 18 compute shaders that all run,
  but 17 of them run on null placeholder inputs (73 CBV/SRV entries with no source in the sidecar: 60
  `dynamic_offset_unbounded`, 13 `unsupported_salu_op`). No runtime-side link is left; the fix is in the translator
  (tracked on #663). The runtime logs the unresolved binding entries per shader (#2485) and `tools/program_census.py`
  counts them. Chain and numbers: [NATIVE_PERF_NOTES.md](NATIVE_PERF_NOTES.md#4-the-3d-scene-is-still-black-translator-side).
  **Root cause is translator-side, confirmed on the visibility VS itself** (2026-12-01, #663 comment 7313011320): the generated WGSL has no
  `instance_index` (the native VS reads InstanceID from v3, so every instance reads instance 0) and the user SGPRs s10-s13 it reads as
  scalars have no `root_constants` binding (they fold to 0), so every draw reads record 0 and is culled. The runtime-side checks found nothing.
  The slot-trace labels that made buffers look like `null res` were a runtime logging bug, fixed in #2696.
- **Known GPU hang.** One compute shader hangs the GPU (`0x1d5ef96dc60f41ea`: its loop bound comes from a wrapped 256 B dynamic-offset view;
  `0x15610435fedb6f03`, `0xc44a01d3b461347b` and `0x07e8dcfdd420edb4` load the same way but did not hang in a 1200 s boot
  with only the first skipped); the hang ends in a device loss and the title's 30 s watchdog. `-SafeSkips`
  skips it (#2514); `--watch-gpu-va cs:0x<hash>` is the diagnosis tool (#2418). The translator fix is not merged
  yet (#2435 was closed unmerged), so keep the skips on.
- **Frame time is executor-bound.** Heavy 3D frames (100-999 draws) take about 320-350 ms on a quiet host with the std pack
  (stdpack4), **279 ms with the opt-in patched Dawn**; the older 800-900 ms figure came from slower boots and earlier builds.
  About 85-90% of the frame is the single executor thread (pump, encode, bind groups), GPU ~85-120 ms. Steps so far: address-texture
  misses queue packets (#2329), stale depth twins copied only when read (#2346), pass-command allocation out of line (#2357),
  faster `CreateBindGroup2` resolution (#2380), `operator new`/`delete` on mimalloc (#2518), the patched Dawn (-13%, #2523, #2615),
  and pipeline prewarm (-24% in one scene, #2617). Compare long boots with `tools/boot_compare.py`, and A/B changes with
  `tools/boot_ab.py`. Encode is mostly recording the frame's ~3,200 passes (Dawn submit `RecordCommands`, indirect-dispatch
  validation, pass Begin/End). Ruled out with numbers: bind group reuse (~4%), dynamic offsets (<=2%), render pass merging and a
  compute/render reordering window (<=2%, ~0.3% hazard-checked), deferring read-back flushes (slower), a bigger Dawn allocator pool,
  skipping redundant `SetBindGroup` (0.18%), trimming unused bindings (4.5%), a prewarm gate change, Dawn toggles. On the GPU side one
  title compute shader is 49% of the frame and our storage-alias kernels 12%. Everything, with the numbers:
  [NATIVE_PERF_NOTES.md](NATIVE_PERF_NOTES.md).
- **Pipeline prewarm.** The first minutes wait on Dawn compiling the title's pipelines (~100 s in a measured run). Record once, prewarm
  once per pack, then play: `play_native.ps1 -ShaderPack <pack> -Prewarm` (wait 101 s to 2.2 s,
  [PLAY_LOCALLY.md](PLAY_LOCALLY.md#pipeline-prewarm--prewarm)).
- **Loading is about 45-60 s to the first 3D frame**, of which ~15 s is a fixed-length intro screen the title plays to the end.
  `menu-to-ingame` presses A as soon as the start screen is steady (#2621) and the boot report's `load_timing` gives time to 3D from the
  first accepted A. Chain: [NATIVE_PERF_NOTES.md](NATIVE_PERF_NOTES.md#7-loading-timeline-boot-to-first-3d-present).
- **A heavy submit can still lose the GPU device.** One submit of ~3,250 tiny passes runs 2-3 s and hits the TDR; the submit budgets
  (#2608, #2627) do not see it. A GPU stall now ends the run cleanly with a `gpu_stall` fault and record instead of waiting for the
  title's 30 s watchdog (#2616); `--gpu-stall-action recover` keeps going instead.
- **Memory.** A run peaks at ~21.5 GiB private (working set ~17.5 GiB), about 8-10 GiB of it tied to the GPU device and ~9 GiB mimalloc
  (mimalloc 2.5.5, #2618, #2624); the boot report has a `host_memory` block (#2622). A cold Dawn cache adds ~9 GiB. A 16 GB host does not
  fit it yet ([NATIVE_PERF_NOTES.md](NATIVE_PERF_NOTES.md#8-memory-host)).
- **Browser parity stop (#2633, always on).** A native boot ends with `fault_record.kind = browser_parity_limit` when it crosses a Chrome Wasm64
  ceiling: threads > 64, host private > 12 GiB, GPU local > 3 GiB, DirectStorage stall > 30 s (owner decision, #2419). Threads now pass
  (62 / 64, #2650 / #2656 / #2657 / #2666); the run stops on GPU local ~4.84 GiB at ~53 s, before 3D, with host private at ~92 % (11.1 GiB)
  and DirectStorage no risk (max 1.28 s). Owner decisions pending: mip drops, recovery journal cap (#2679), a display resolution option.
  Builds from before #2633 still run past the guard. `tools/boot_trend.py` (#2698, merged) now tabulates these runs; its medians for
  2026-12-01, first half of the runs against the second half: frame time 29 to 19 ms, time to 3D 84 to 60 s, threads ~92 % of the limit, GPU memory ~83 %
  (the Chrome percents come from `browser_parity.peaks`; runs on a busy host are left out). Per-ceiling owners, peaks line (#2655), `--browser-profile`, how to measure:
  [NATIVE_PERF_NOTES.md](NATIVE_PERF_NOTES.md#10-browser-parity-the-ceilings-native-boots-now-stop-at).
- **Runtime ASan (#2699, open).** `PLAYGTA6_ASAN=ON` builds the native tree with AddressSanitizer (mimalloc and STL container annotations off;
  recipe in `docs/RUNTIME_ASAN.md` once the PR merges). Its first run over the ctest suite found two defects, both fixed in the same PR: a
  heap-use-after-free in `reset_com_bridge()` (host objects destroyed in hash order) and a stack-use-after-scope read of padding in `CompileCap`.
- **Open flake: `win32_loader` heap stress (#2700, open).** It failed 4 times in 24 h on CI (2 on main, 2 on PR branches): a live 90-210 KB block
  reads back mostly zero from +0, `HeapSize` intact. It never reproduces locally (1800 pinned runs). #2700 only adds checks to the test
  (a refused fill is counted; each block is read back right after its own fill) to tell "never written" from "clobbered later"; no runtime change, cause unknown.
- **Perf numbers need a quiet host.** A build or test run next to a boot makes it 3.5-7x slower from process start and also
  triggers the title's own pool-exhausted `int3` in a long loading window. The boot lock only serialises boots; `host_loaded` in
  the boot report (#2605) and `HOST BUSY` in `boot_ab.py` flag loaded runs ([PLAY_LOCALLY.md](PLAY_LOCALLY.md#one-boot-at-a-time-the-machine-wide-boot-lock)).
- **Shader packs.** stdpack4 stays the play pack; pack9 parses (`invalid_module` 238 to 1) but is not better in a boot. Offline
  gate: `build_shader_pack.ps1 -Verify` (naga) and `-Tint <tint.exe>` (Dawn's compiler; the only pack9 rejects are the parser
  depth limit). Lineage and rebuild: [SHADER_PACKS.md](SHADER_PACKS.md).

Owner decisions (full table in [HARD_STOPS.md](HARD_STOPS.md)) are implemented as recommended (#2029, #2031): the device
id answers `E_NOTIMPL`, `XUser` reports local sign-in state, `XStore` slots 28/65 answer truthfully offline; the store
licence slots stay offline / not-found with no ownership claims.

Pending owner decisions for the native runtime (agents implement none of them):

- The patched Dawn build (merged opt-in, #2523, `-DPLAYGTA6_DAWN_PATCHED=ON`): caches the indirect-dispatch validation params
  buffer and bind group so each `DispatchWorkgroupsIndirect` stops creating resources; patches under `third_party/dawn/`, built once
  into a per-user cache. A/B on main (600 s each): heavy frames **-13%** (322 to 279 ms), executor -18%, no new errors or traps (patch 0003's
  video-memory leak is fixed, #2628). Making it the default waits on a repeated quiet-host A/B (n=1 per side so far; the guest trap
  seen in earlier patched boots is the title's loading-window pool assert under host load, not the patch).
- The XMA codebooks licence: where the decoder's codebook data may come from (options and recommendation: [XMA_AUDIO_DECISION.md](XMA_AUDIO_DECISION.md)).
- The BCPack tables file: none is created or committed here, you supply it at run time (`--bcpack-tables`, [BCPACK.md](BCPACK.md)).

Also open: `XUserGetTokenAndSignatureResult` (slot 25) offline HRESULT. `XNetworking` slots 3/4/5/8/9/10/14 already
answer offline (network unreachable, #1872); the security/certificate ones are hard stops and never vouch for a server.

Open investigations:

- Title job-graph stall: a run stalls with the title's own `int3` assert in its job graph; the fault record gives
  the address and call stack (see [WHEN_IT_CRASHES.md](WHEN_IT_CRASHES.md)).
- Browser: an `INDIRECT_CALL_MISS` ending is waiting for a crash report from a real browser run
  ([WHEN_IT_CRASHES.md](WHEN_IT_CRASHES.md) says what to send).
- The brightness calibration screen is not visible during native playback (#2405).

Earlier native changes (before this status rewrite) are in `git log` and the PRs; this page keeps the current state only.

Repo rename: the project is now PlayGreg6Web (`PlayGreg6Web/playGreg6web`); main history was rewritten, so old clones and branches must be re-cloned or recreated from `origin/main`. Old GitHub URLs redirect. The local save folder is still `%LOCALAPPDATA%\playgta6\saves`.

Other contributors, merged (one line each):

Marc: GPU descriptor heap / command ring / readback gate hardening (#1977), web loading splash and HUD telemetry (#1979).

Marc, one line each: GPU sRGB+UAV and HDR compute fixes (#1978), colour/gamma frame audit CLI (#1911), `interpolate(flat)` / location patching (#1986), Wasm64 SIMD128 hot loops (#1997), `[fault-record]` delivery and `/pg6_dump` flush (#1996), UCRT path shims (#1998), WGSL discard / EXP fixes (#1999), `pdata_interior` and jump-table recovery (#2001), `render_state_packets` hardening (#2003), pooled FD budget fix (#2004), opaque alpha on the base plane (#2006), Wave-4/5 GPU hang guards, probe timeout and device-lost replay (#2007, #2016, #2018), loader Present backpressure (#2008), RT BVH prelude race and console WebGPU features (#1990), high-throughput Range server and OPFS L2 (#1980), Win32/COM and XMA2/Opus audio hardening (#1976).

Marc, one line each: web ClearTexture (opcode 63) in worker and `render_state_packets` (#2042), loader `SHARED_WASM_STUB_*` TDZ fix (#2041), RDNA2 divergent-branch descriptor load defs (sampler-heap RootDescriptor leaks, #2038), async replay bind-group loss and dump caps (#2037), precompiled/reused split side modules and bounded caches (#2035).

GDemay, one line each: GFX10 texture copies of contiguous runs (#2088), 4 KiB sparse buffer shadows (#2089), only selected small XG texture mips are snapshotted (#2096), no redundant snapshots for shared web texture uploads (#2094), GPU clears for pooled Wasm guest textures (#2092), first-fit address reservations skip occupied prefixes (#2065), Dawn blob-cache eviction with a min-heap (#2063), web FNV64 verification (#2061), bootset accounting scans (#2062) and PGIM relocation validation (#2064) made cheaper.

Marc, one line each: deferred ranged preload shader compiles remove a 26-40 s GPU stall and device.lost (#2056), sRGB viewFormats / STORAGE_BINDING view fix (#2072), `v_nop_e64` literal consumption and FSSM `s_swappc_b64` vertex fetch inputs (#2077), 1-roundtrip HTTPFS Stat, real DStorage `file_size_` and live `ioWorkerStats` (#2075).

Marc, one line each: FSSM `@location` remap in the web path (#2113), `CopyTexture` (opcode 62) in the WebGPU worker (#2114), async pipeline prewarm queue and GPU pass timestamp bridge (#2116), per-stage WGSL binding compaction and audit for WebGPU/D3D12 limits (#2118), `wgpu_worker.js` wiring of FSSM remap, prewarm bridge and `gpu_timer` (#2124), mixed-version PGIM range downloads rejected before caching (#2125).

Marc, one line each: provably sound low-overhead LLVM IR lifting optimizations (#2146), post-lowering Naga IR optimization pass (#2145), staging pool and `render_state_packets` hot-path allocations removed (#2144), hardware-adaptive RAM/VRAM web profiles (#2141), RDNA2 mesh-to-compute lowering coverage (#2127), per-stage WGSL binding compaction and audit (#2118, listed above).

Marc, one line each: lifter optimizations (bulk `rep movs/stos`, SIMD lowering #2186; bitops intrinsics, flag fusion, `lea` cleanup #2200), shader `ir_opt` passes (CSE and store-to-load forwarding #2176, WebGPU subgroups wave lowering #2187, pow2 strength reduction and select identities #2198), web perf profiles and display clamp (#2168, #2184), zero-copy ring / range cache paths (#2172, #2183, #2195, #2197), WGSL text released after compile (#2170).

GDemay, one line each: preserve shader metadata across pack changes (#2165), batched WGSL binding scans (#2166), XMA twiddle cache (#2171), IR module capacity reserve (#2175), descriptor overlap scans skip disjoint heaps (#2181), staging of only sparse dirty pages (#2182), live-local analysis indexing (#2189).

## Ray tracing

Runtime pieces are merged (residency of BVH/address sources, fault readback, WGSL helper with CPU twin;
#1802, #1808, #1815, #1823) but RT stays **off** until the translator emits RT shaders. See
[RAYTRACING_DESIGN.md](RAYTRACING_DESIGN.md).

## Speed today

- Native live window: about 55 to 60 fps in the menus (30 fps with `-ConsoleTiming`).
- Native headless: about 58 fps.
- 3D phase (100 to 999 draws per frame): about 3 fps; heavy frames about 320-350 ms on a quiet host (279 ms patched Dawn; 411 to
  311 ms after prewarm in one scene), executor-bound (see above and [NATIVE_PERF_NOTES.md](NATIVE_PERF_NOTES.md)). Run-to-run swing is
  about +-15%, more on a loaded host.
  `--profile-guest` also samples the pump thread (thread_id 4294901761).
- Rough, scene-dependent figures; refresh them from a boot report (`gpu_time_top.py`, `[live]` lines, window title).

## Diagnostic tools

A run stopped or crashed? Start with [WHEN_IT_CRASHES.md](WHEN_IT_CRASHES.md).

| Tool | Use it for |
|---|---|
| `tools/fault_report.py <boot-report.json>` | Compact fault record: rip, lifted function, call stack, last dispatched entries |
| `tools/triage_fault.py <boot-report.json> --pe <exe>` | Fault to recompiler explanation of the faulting indirect site and a fix category (triage, #1688) |
| `tools/program_census.py` | Why shader programs cannot run, by reason, count and unresolved binding kind ([PROGRAM_CENSUS.md](PROGRAM_CENSUS.md), #1738) |
| `tools/disk_report.py` | Read-only disk usage of `pg6*` dirs and `work/`: size, kind, in-use marks, safe-to-delete hint plus the command to run yourself (never deletes) |
| `tools/gpu_time_top.py <boot-report.json> [--by max]` | Top GPU-time pipelines from the report (`--by max`: longest single pass; with `--gpu-time-per-dispatch`, per shader; slow, diagnosis only) |
| `tools/replay_compare.py` | Same capture through two builds, to prove identical rendering ([REPLAY_COMPARE.md](REPLAY_COMPARE.md)) |
| `playgta6-recomp survey-jumps <exe>` | Census of unresolved indirect jumps, classified; recorded targets extend reachability ([INDIRECT_JUMP_SURVEY.md](INDIRECT_JUMP_SURVEY.md), #1770) |
| `playgta6-recomp opcode-census <exe>` | Instruction mix of the executable, to prioritise lifter work |
| `tools/boot_summary.py <report|run dir>` | Short human summary of a boot report (ending incl. fault symbols and hard-stop status, screens, fps percentiles, GPU errors, shader pack, drops, audio, bink, memory, prewarm); `--compare A B` (run dirs or report paths) shows a side-by-side A->B diff (fps, hitches, underruns by class, drops and binding fallbacks per phase, fault kind/site, wall time) with regressions and improvements marked, `--compare-last [N]` diffs the newest run against the one N before it (run_history discovery, `--root`, default H:/); `run_native_boot.py` / `play_native.ps1` print it after every run |
| `tools/boot_compare.py RUN RUN [RUN ...] [--draws 100-999] [--first-seconds N]` | One fixed table over a matched span for perf comparisons of long boots: frames, mean / median / p90 ms per frame (presents with the given draw count, in the first N seconds), executor ms and its split, render-thread flush, GPU ms, device errors root vs follow-on, device lost. Marks a run SUSPECT when the boot lock was off or its time span overlaps another listed run; warns when run lengths differ and no cutoff is set. Executor / flush / GPU rows are the whole-run draw-bucket phase, or all-draw 5 s windows when `--first-seconds` is set (the `basis` row says which) |
| `tools/boot_ab.py [--control-harness A] [--candidate-harness B] [--repeats N] [--alternate] -- <run_native_boot args>` | Boots a control and a candidate back to back, each pair under one boot lock (released and re-queued between pairs; `--hold-lock session` for the whole session), and prints one table of per-side means (heavy-frame ms mean / median / p90, executor / encode / flush / GPU ms, device errors, traps, guest_sleep overshoot p50 / p90 / p99, power state) with delta and delta %. Flags a run HOST BUSY (exit 1) on guest_sleep overshoot p90 > 2 ms, another heavy process around the run, the lock off, or overlapping spans. `tools/boot_lock.py status\|wait\|run -- CMD` takes the same machine-wide lock for any other launcher |
| `tools/run_history.py --root H:/ [--pattern 'pg6*'] [--since 3d] [--group-by commit] [--fail-on-regression]` | Read-only time-sorted table of past boot runs (commit from report/prebuilt.json, preset, duration, ending + hard-stop status, max screen, fps p50/p5, GPU errors, pack misses, underruns, private peak); `--group-by commit` compares commits per preset, `--fail-on-regression` exits 1 for scripted use |
| `tools/make_save_template.py [--out DIR]` + `run_native_boot.py --preset world-direct --save-template DIR` | Boot straight into the world without the Legal / Terms setup screens, from a byte-for-byte copy of a save the game wrote itself (#2697, not yet boot-verified end to end; [PLAY_LOCALLY.md](PLAY_LOCALLY.md#straight-into-the-world---preset-world-direct)) |
| `tools/boot_trend.py --root H:/ [--pattern 'pg6*'] [--since 3d] [--include-busy-in-summary] [--out FILE]` | Read-only Markdown trend over many boot reports: a five-line summary (first half of the runs against the second half: frame time, time to 3D, threads / host RAM / GPU memory as a percent of the Chrome limits), then one row per run (commit, settings without paths, host busy or ok, furthest screen, time to 3D, fps p50, GPU errors, the three Chrome percents). Built on `run_history.py` discovery; a run's own stop limit counts as ended, not as a fault |
| `--dump-inputs`, `--dump-probe`, target dumps (`pg6_native_exec`) | Bound inputs per draw with the slot trace (#2455, #2471), coverage probe and raw integer target dumps with per-draw pipeline state (#2447), `--dump-targets-at` (#2212), `--screenshot-dir` (#2428) |
| `--watch-gpu-va cs:0x<hash>` | Dispatch watch for GPU-hang diagnosis; names the dispatch and the resolved resource (#2418, #2485) |
| Minidumps (`--dump-on-fault`) | Host-fault and hang dumps carry guest thread stacks and register-referenced guest memory (#2507); `--hw-watch` write watchpoints (#2263, #2486) |

Also: `tools/surface_survey.py` (static ranked survey of trapping COM slots and unresolved imports reachable from boot, #1870),
`tools/minidump_stack.py` (host stack of a fault minidump, #1858). Boot reports carry build/run metadata (commit, dirty,
profile, executor, preset; #1864) and a whole-run per-phase frame-time histogram with 1%/0.1% lows (`frame_times`, #1879)
that `boot_summary.py` and `run_history.py` print; both also read browser run dirs (#1874). `frame_breakdown` splits each
phase's (and each 5 s window's) mean frame into the present thread's CPU (guest code vs our D3D12 flush / append / submit),
its blocked spans (guest waits, condvars, contended locks, sleeps, frame events, pacer, executor backpressure), process CPU,
executor time (split by phase, #2347, with per-command timers by kind, #2406) and upload / shadow-compare volume; `live_pump` adds the executor queue's totals; the report's top-K tables list the worst drops and fallbacks (#2493).
`--profile-guest[=hz]` adds a sampling profiler (per-thread flat and inclusive counts in `guest_profile`, collapsed
stacks for flamegraph tools; #1967; `--profile-split-ms 30000,60000` also writes one collapsed file per run-time window, `<report>.guest-profile.<from>-<to>ms.collapsed.txt`, max 64 split points); `--gpu-error-scopes` attributes Dawn errors (#1956); `streaming_drain` shows
what the title's drain-all-streaming loop waits on (#1966); recomp `--timings` gives per-phase discovery times (#1971).
