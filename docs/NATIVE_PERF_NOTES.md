# Native path: where heavy-frame time goes, what was ruled out, what is still open

Measurements from the 2026-11-30 benchmark day on the native Dawn executor, kept so nobody repeats them. Counts, hashes and
timings only. "Heavy frame" = a present with 100-999 draws, i.e. the 3D phase. All runs use the play pack (stdpack4,
see [SHADER_PACKS.md](SHADER_PACKS.md)) unless stated, `--live-executor`, preset `menu-to-ingame`, the hang shader skipped
(`-SafeSkips`), solo under the boot lock. Current-state summary: [STATUS.md](STATUS.md). Discussion: #663, #2523, #2585.

**Treat single runs as +-15%.** Run-to-run swing on identical builds is large (one pack4 pair: 509 vs 1,468 ms wall per
heavy frame), and a loaded host makes it much worse (last section). Use `tools/boot_ab.py` for A/B, never two separate boots.

## 1. Where a heavy frame goes

Reference (`base1130b`, main `6233b48b`, 1,284 heavy frames in 1,200 s): **873 ms mean / 757 median / 961 p90 wall**, of which
**788 ms is the executor thread** (encode 557, bind groups 106, textures 1, events 23, other 101) and only **~123 ms is GPU**.
So the frame is CPU-bound on one thread, and about 70% of that thread's time is encode. Per heavy frame: ~3,200 render+compute passes, ~280
draws, ~6,400 direct and ~6,700 indirect dispatches, ~32k `SetBindGroup`, ~6,500 bind groups created, ~21 submits (18 of them
early read-back flushes). Time to the 3D phase is 35-115 s depending on the run.

All 100+ PRs merged that day did not move this number on the same pack (heavy frames 8% slower than the previous baseline,
mostly noise plus a device loss in one run). The earlier 881 to 796 ms step (#2518) is the last measured win.

### What "encode" is (profiled, `--profile-guest`, 300 s)

"Encode" is the read-back flush path (`flush_readbacks_now`, ~18 per frame), not Present. Recording is 72%, Finish + Submit 28%.
Share of encode samples, about ms per heavy frame:

| item | share | ms / frame |
|---|---|---|
| Submit (Dawn D3D12 `RecordCommands`) | 30.8% | 129 |
| `TransformIndirectDispatchBuffer` (Dawn's indirect-dispatch validation) | 24.2% | 101 |
| ... of which `CreateBufferFromData` | 19.8% | 83 |
| pass End / pass Begin | 7.9% / 7.5% | 33 / 31 |
| heap alloc | 7.1% | |
| `prepare_dispatch`, `flush_binds_impl`, direct dispatch, `remap_set_group0` | 6.1 / 4.2 / 4.1 / 3.5% | |
| draw / drop stats tables | 3.0% | |

A flat priority index for the stats table's eviction (`BoundedHashCounts`, 2.5% to 0.5% of samples) was merged (#2609); its
wall-clock effect is inside the noise.

### Raw-Dawn microbenchmark (no game data): `tests/bench_dawn_pass_cost.cpp` (#2610)

3,000 x (compute pass with one direct and one indirect dispatch, then a render pass with one draw), four bind groups,
5 attachments, queries. Per call, microseconds:

| | stock | patched (0001) | patched, title-sized working set | + loaded host |
|---|---|---|---|---|
| BeginRenderPass / End | 2.4 / 2.6 | 2.1 / 2.2 | 2.1 / 2.6 | 4.9 / 8.6 |
| `SetBindGroup` x4 | 4.1 | 3.5 | 6.1 | 29.7 |
| `DispatchWorkgroupsIndirect` | 22.1 | 2.4 | 2.4 | 6.4 |
| encode per pass pair / Submit per pair | 32.9 / 16.4 | 11.7 / 12.6 | 14.8 / 16.8 | 55.2 / 70.5 |

- Dawn's own Begin/End cost is ~2 us; the 7.5 / 10.6 us seen in game is cache misses over a title-sized object set on a
  loaded host. The cost scales with (passes x bound resources): `SetBindGroup` usage tracking (a hash-map insert per bound
  texture, rebuilt per pass), `End` moving usage scopes, and `Submit`'s lazy-clear and barrier check per texture per pass.
- **Dawn toggles do not help**, A/B'd twice each idle and game-like: `use_d3d12_render_pass`, lazy clear off, mapped-at-creation
  clear, not-zeroed heaps, residency management off, resource heap tier 2, implicit device sync. Only `skip_validation` moves
  anything (indirect validation plus a little Begin), and running release play without validation is not acceptable. No toggle PR.

## 2. Tried and ruled out

| Idea | Result | Why |
|---|---|---|
| Content-keyed bind group reuse (#2585, open, do not merge) | Reuse **3.7-4%** (1.65 M cache evictions); the run was slower (wall 1,340 vs 679 ms in the same 600 s windows, GPU up too, so partly noise) | Groups that survive the D3D12 layer's own sharing almost never bind identical objects. Dawn cost per created group 6.3 to 15 us with ~30k extra live groups |
| Dynamic offsets for CBV entries | At most **~18%** of group creations, ~19 of ~106 ms bind group time, ~2% of the frame. Not built | Of missed groups: 76.6% differ in a bound **buffer object**, 16.1% only in offsets, 3.9% in a size, 1.8% in a texture/sampler, 1.7% identical. Limits: 10 dynamic uniform / 4 dynamic storage per layout. Design (mark CBV-sourced entries `HasDynamicOffset` in `intern_pipeline_layout_locked`) is posted on #2585 |
| Merging bound buffers per guest region | <1 point over plain dynamic offsets (estimated reuse 19% vs 18.7% in a frame) | ~625 distinct buffers/frame: 250 dedicated storage-relocation homes (avg 2.1 MB), 326 per-resource buffers (avg 1.7 MB), 31 shared 1 MiB CBV chunks, 18 dummies. Neighbouring buffers are not slices of a few big regions; a 16 MiB-gap merge only looks good because the storage homes have fake monotonic VAs. The one structural lever left is the 250 storage homes (an arena plus dynamic offsets, guest side) |
| Lazy render-pass begin / deferred end / pass merging | **<2%**; no PR | 861k explicit render passes in the census: 95.3% are separated by a compute pass, 3.6% by an attachment change, 1.0% by an encoder break, only **26 (0.003%)** are mergeable. The stream alternates ~1 compute and ~1 render pass, so WebGPU forces almost every boundary. Begin/End is ~54 ms/frame, ~75% inside Dawn |
| Deferring early read-back flushes (`--defer-readback-flush`, not merged) | Not a win: heavy 743 to 839 ms mean, submits only -12% | 93.8% of the 31k read-backs are compute-texture read-backs the title polls for later, and nobody waits on them (95% could be deferred), but a later `WriteBuffer`/`WriteTexture` forces most deferred submits one batch later. Submit time is the cost of recording the frame's passes, not of the number of submits |
| Prewarm busy gate (more busy builds while the compile backlog is small) | Heavy wall -6% (inside noise); async pipeline wait slightly worse | It only lets more module-only entries through; full-pipeline prewarm (1,610, only ~545 hit) and Dawn blob misses (~6,120) are identical. The ~700 ms wait per cold-cache pipeline is the frame's wait budget (500 ms + 1,000 ms fullscreen), not one compile |
| Dawn toggles | no effect, see section 1 | |
| E-core confinement as cause of slow boots | Not reproduced | An idle host with EcoQoS forced on kept precise sleeps. Process opt-out from execution-speed throttling was merged anyway (#2599) |

## 3. Levers still open

1. **Patched Dawn 0001 (merged opt-in, #2523): ~80-110 ms/frame.** It caches the indirect-dispatch validation params buffer; in
   the microbenchmark indirect dispatch goes 22 to 2.4 us. Build with `-DPLAYGTA6_DAWN_PATCHED=ON`
   (`PLAYGTA6_CMAKE_ARGS`, Windows SDK 10.0.26100+; [NATIVE_EXECUTOR_DESIGN.md](NATIVE_EXECUTOR_DESIGN.md)). It is not the default:
   two patched boots hit a guest `int3` ("pool exhausted" at `0x140031f50`), which turned out to be the title's own per-frame pool
   assert when its loading window runs long (the window is 2.5 s on a quiet host and 20-50 s on a loaded one, because the title
   polls its streaming drain with `Sleep(1)`). The patch does not cause it; builds without the patch show the same window. A
   quiet-host A/B of patched vs stock (`tools/boot_ab.py`) is still the thing that has to be run before it becomes the default.
2. **Patch 0003 (proposed, not in a PR): cache the validation bind group** per (indirect buffer, aligned offset, size, params,
   scratch). Measured 4.9 to 3.1 us per indirect dispatch, ~5 ms/frame; needs a Dawn rebuild (SDK 26100). The bigger follow-up is batching
   validation per pass instead of per dispatch.
3. **Compute / render reordering window.** `--reorder-measure` (#2606) is measurement only, default off, nothing is reordered.
   First number (300 s, 82 heavy frames): ignoring dependencies, up to **47% of passes** could go (~549/frame), all on the
   compute side (compute runs fold into one pass per segment, 96.5% of them); render passes join only 1.8% of the time even
   then. That would save roughly 25 ms/frame of Begin/End, plus whatever the lower pass count does to `SetBindGroup` and `Submit` (section 1).
   The hazard-checked numbers (W=8 / W=64) removed almost nothing yet because 97% of units are "unknown" (a binding the census
   cannot trace to a resource); #2606 now breaks that down. Only if the checked number stays near the upper bound is the
   real implementation worth it. Design (units, access sets, segment barriers at read-backs/copies/queries/encoder breaks,
   exact encode-time bound groups) is on #663.
4. **Descriptor replay prewarm.** On a cold Dawn blob cache the executor blocks ~264 ms per heavy frame on async pipeline
   waits (pack9: 165-196 s of waits over a run; blob misses 6,107 cold vs 277 warm; one-time per pack). Only ~1/3 of the
   pre-built pipelines match what the title later creates. The lever is to persist the executor-side Dawn descriptors seen in
   a run and replay them at boot before the title loads, or an offline `--prewarm-only` pass that fills the blob cache for a new pack. A separate task.
5. **Worst-case submit split.** One GPU device loss (frame 3676, 1,735 draws, 3,476 dispatches, 3,253 passes in one submit)
   came after submits of 1-2 s (`submit_gpu` max 2,154 ms, TDR at 2 s). `cut()` compares the *average* per-pass estimate (15 ms
   for that frame shape) against the 250 ms budget, while the summed per-pass *maxima* were ~3.5 s, so the submit was never
   split (3 splits in the whole run). Proposal: also split at pass boundaries when `sub_est_max_ns` passes a TDR headroom budget (e.g. 1,000 ms);
   results do not change, heavy frames get more submits. Needs a boot A/B.
6. **Guest-side storage arena** for the 250 relocation homes per frame (see section 2); only worth it with dynamic offsets.

Not worth doing (measured): bind group reuse, a lazy/deferred pass begin, flush deferral, Dawn toggles, a prewarm gate change.

## 4. The 3D scene is still black (translator side)

Every in-world frame since stdpack4 is fully black even though 220-320 draws are issued, with stdpack4, pack7 and pack9
(21 of 24 screenshots pure black; the rest show only a controller-hint box). Causal chain for pack9, run to 773 s:

1. The **visibility pass** (VS `0x96ad4e188e3b83cd`, FS `0x5ee5cc8022e7958a`) issues thousands of draws, none skipped (38,964 draws
   over a 1,200 s run in stdpack4; 5,421 from present 3704 in a 600 s pack9 run), with no vertex buffers and 1,026-4,450 instances per
   draw. Its probe reports **NO COVERAGE for every draw**, and the main depth texture stays 0.0% non-zero.
2. The VS reads per-instance data from **b6, a 47 MB read-only storage buffer that is 100% zero** (0 of 11.8 M dwords). Camera and
   other inputs (b5, b0, b3, b4) are real.
3. b6 is written by **18 compute shaders; all run, none skipped**, but **17 of them run with null (all-zero dummy) inputs**:
   73 bound entries (their CBV at b4/b5, 1-6 SRVs, the texture at b1) have no source in the sidecar. That is exactly
   pack9's reflection: 60 `dynamic_offset_unbounded` + 13 `unsupported_salu_op`. The 18th writer has no sidecar entry at all.
4. Verdict: no runtime-side link left (pipelines build, dispatches are executed, aliasing and layouts are fine). Resolving the
   CBV (b4/b5) of the 17 writers, which likely carry the instance counts and offsets, is the first lever. Those entries carry a
   register/space of `0xFFFFFFFF`, so the runtime has no location to resolve them from.

Secondary: ~550 pipelines have a layout over a per-stage binding limit (worst 45 storage buffers vs the 16 the adapter allows),
which shows up as ~380 root device errors per run (storage buffers in compute, uniform buffers in fragment) and ~35-90 async
pipeline failures. They are the same families in every run; the boot report lists them per shader hash
(`native_executor.layout_over_limit`, #2588).

**Known GPU hang** (separate from the black scene): one compute shader (`0x1d5ef96dc60f41ea`, kept out by `-SafeSkips`) can hang the
GPU; a run without any skip hung on the translator's long-running pass `0x56d744a4394aeb41`, which contains it. Placeholder inputs
do not make loops unbounded (every translated loop has a 65,536-step cap; null CBV words mask lanes off, so the shader does less
work). A later hang at 773 s in a pack9 run looks like a slow but finite heavy submit crossing the TDR timeout: see "worst-case
submit split" above. The device-loss recovery rebuilds in ~6 s and replays (52,635 packets, 0 errors); recovery re-raises had
double-counted device errors in one report (#2491).

## 5. Shader pack lineage and checking

Lineage, counts and the rebuild command are in [SHADER_PACKS.md](SHADER_PACKS.md); only the conclusions are repeated here.

- **Play pack is still stdpack4.** pack5 regressed badly, pack6 typed every fragment output Float (manifest lost), pack7 added 238
  WGSL parse errors, pack8 is the analysis pack (reasons for unresolved bindings), and **pack9** (`270309d4`) fixes the parse class
  (`invalid_module` 238 to 1) and has 91 vs 41 async failures (stage limits). The same 40,170-stage dump is re-translated every time.
- **pack9 vs stdpack4, heavy frames (offline, different binaries, so not a pure A/B):** per-frame work is within +-10%
  (passes 3,104 vs 3,215, dispatches 6,509 vs 6,420, bind groups 6,267 vs 6,504). Fewer pipelines fail (failed hashes 279 to 100),
  so ~+10% more draws and dispatches are emitted, worth ~+70-110 ms. The rest is a **cold Dawn blob cache** on pack9's first run
  (1,698 vs 1,304 ms wall warm), and GPU-coupled spikes (30 of 101 windows with executor >1.5 s/frame, where encode tracks GPU
  ms at r 0.85, i.e. early read-back flushes and submits wait on the GPU). Steady windows match stdpack4 (627 vs 632 ms executor).
- **Offline checker:** `tools/check_shader_pack.py` / `build_shader_pack.ps1 -Verify` parses and validates every module with naga
  (RT prelude applied, #2586; 218 false positives to 0 on stdpack4). `--tint <tint.exe>` (#2596) also runs every module through
  Dawn's real Tint: stdpack4 41,650 of 41,650 pass both; pack9 49,144 of 49,148 pass Tint, and the 4 rejects are all
  "maximum parser recursive depth reached" (2 naga internal errors on deep `v_min3`/`v_max3` chains, 216 and 429 levels, plus 2
  fragments at depth 179-180). Tint's limit is 128 open brackets; the checker gates it (#2591) even without `--tint`.
  `--detail-out` writes hash, stage and message per failing module (#2590). A naga pass is a gate and a lead, not proof; confirm in a boot
  (`async_failure_kinds.invalid_module`).
- **Fix list for the translator** (from the offline checks): cfg_join_conflict, RightShiftedPtr hi-word, non-pow2 CBV stride
  and exact SALU origins went in with #2587; `dynamic_offset_unbounded` (65,407 bindings) and `unsupported_salu_op` (2,071)
  are what is left on the b6 writers.

## 6. Host load decides whether a boot is valid

A build running next to a boot (the boot lock covers boots only, not builds or tests) makes the boot 3.5-7x slower from process start:
`TLS_INIT` 1.2-1.3 s vs 0.34 s, `D3D12_CREATE_DEVICE` 2.1 s vs 0.56 s, `FIRST_PRESENT` 12-21 s vs ~3 s, `BINK_OPEN` 44-56 s vs 8 s,
guest sleep overshoot in the 8-16 ms bucket instead of under 1 ms. The same binary was fast or slow depending on the time of day.
Consequences seen on one day: the "intro never finishes in 300 s" boots (host load, not a regression); the patched-Dawn trap
at the title's pool assert (the loading window grows with `Sleep(1)` overshoot); a 300 s boot not reaching the 3D phase at all.

- **Boot lock**: one boot at a time machine-wide (`tools/boot_lock.py status|wait|run -- CMD`; PID-reuse detection, #2604).
  `boot-report.json` records `boot_lock.waited_s` (up to 429 s was seen); `boot_compare.py` marks a run SUSPECT when the lock was off or
  spans overlap. It does not keep builds out of a boot's window.
- **`host_loaded`** (#2605): `run_native_boot.py` samples host CPU % and the count of cl/ninja/cargo/rustc processes at boot start,
  records `host_loaded` / `host_load` in the report, and compares `TLS_INIT` / `FIRST_PRESENT` with the quiet-host reference. A loaded
  run is not valid for timing.
- **`tools/boot_ab.py`**: control and candidate back to back under one lock, per-side means and deltas; `HOST BUSY` (exit 1) on guest
  sleep overshoot p90 above 2 ms, another heavy process, the lock off, or overlapping spans. This is the tool for every perf claim.
- Details and flags: [PLAY_LOCALLY.md](PLAY_LOCALLY.md#one-boot-at-a-time-the-machine-wide-boot-lock).
- Benchmark habits: quiet host, prebuilt harness, 600 s minimum for the 3D phase (300 s often does not reach it), compare the
  same preset and pack, and quote median and p90 (the report's frame-time histogram saturates at 512 ms). Preset timing is wall-clock based,
  so scenes drift between runs (first heavy present varies by hundreds of presents).
