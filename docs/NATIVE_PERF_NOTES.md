# Native path: where heavy-frame time goes, what was ruled out, what is still open

Measurements from the 2026-11-30 benchmark day and the overnight work after it (to 2026-12-01, PRs up to #2630) on the native
Dawn executor, kept so nobody repeats them. Counts, hashes and timings only. "Heavy frame" = a present with 100-999 draws, i.e. the 3D phase. All runs use the play pack (stdpack4,
see [SHADER_PACKS.md](SHADER_PACKS.md)) unless stated, `--live-executor`, preset `menu-to-ingame`, the hang shader skipped
(`-SafeSkips`), solo under the boot lock. Current-state summary: [STATUS.md](STATUS.md). Discussion: #663, #2523, #2585. Every flag and env var named here (defaults, ceilings, `--browser-profile` membership): [FLAGS.md](FLAGS.md).

**Short version.** Heavy frames are CPU-bound on the executor thread. Two things moved the number: the patched Dawn (-13% heavy
frame time) and a prewarmed pipeline cache (-24% in one scene). Everything else tried (pass merging, reordering, read-back
deferral, bind group reuse, allocator pool, redundant-bind skipping, trimming unused bindings) is worth under ~2% or nothing.
Next lever on the CPU side is the title's own pass count; on the GPU side one title compute shader (49% of the GPU frame).
Since #2633 native boots also hard-stop at the Chrome Wasm64 ceilings (threads, memory, VRAM): [section 10](#10-browser-parity-the-ceilings-native-boots-now-stop-at).

**Treat single runs as +-15%.** Run-to-run swing on identical builds is large (one pack4 pair: 509 vs 1,468 ms wall per
heavy frame), and a loaded host makes it much worse (last section). Use `tools/boot_ab.py` for A/B, never two separate boots.

## 1. Where a heavy frame goes

Reference (`base1130b`, main `6233b48b`, 1,284 heavy frames in 1,200 s): **873 ms mean / 757 median / 961 p90 wall**, of which
**788 ms is the executor thread** (encode 557, bind groups 106, textures 1, events 23, other 101) and only **~123 ms is GPU**.
So the frame is CPU-bound on one thread, and about 70% of that thread's time is encode. Per heavy frame: ~3,200 render+compute passes, ~280
draws, ~6,400 direct and ~6,700 indirect dispatches, ~32k `SetBindGroup`, ~6,500 bind groups created, ~21 submits (18 of them
early read-back flushes). Time to the 3D phase is 35-115 s depending on the run.

All 100+ PRs merged that day did not move this number on the same pack (heavy frames 8% slower than the previous baseline,
mostly noise plus a device loss in one run). The earlier 881 to 796 ms step (#2518) was the last win on main itself.

**Later, faster runs (same scene type, quiet host, warm cache, hang shader skipped).** Quiet-host controls on later main
measure 320-350 ms wall per heavy frame (executor ~290-320, GPU ~85) against 873 ms for the 1,200 s baseline above; that gap is
more than the +-15% swing, so treat absolute numbers from different days and builds as not comparable. Compare only inside one
A/B (`boot_ab.py`). With the patched Dawn (section 3) the same scene is 279 ms.
Another quiet run (stdpack4, 1,870 heavy frames): 291 ms mean, executor 265, encode 168, bind groups 45.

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

### The GPU side of a heavy frame (`--gpu-time-split`, #2630)

One 600 s boot, 1,583 heavy frames, 325 ms wall each; heavy-only seconds. **GPU 118 ms per frame: title shaders 103.5 (87.5%),
our own helper work 14.7 (12.4%).** Timestamps drain the pipeline, so read helper shares as upper bounds and shader shares as
lower bounds; one run, +-15%.

- The only helper that matters is the **storage-alias kernels**: 133 dispatches per frame at 109 us each, 14.5 ms (12.3%).
  A read-only binding that overlaps a writable binding of the same buffer is bound through a scratch copy (`plan_alias_copies`,
  one `copy1` dispatch over the whole binding range). 109 us against a 2.5 us trivial dispatch means the copies are large. Ways to
  cut it: copy only the overlapping part, a wider kernel (4 words per thread), or fix the aliasing in the layout. Not built:
  the size distribution of those copies is not recorded yet (next step: a per-dispatch byte histogram).
- Everything else we add is under 0.2 ms per frame on the GPU: read-back copies 0.15, snapshots 0.017, clears 0.010, twin
  refreshes 0.009. Their cost is CPU encode/submit, not GPU.
- Title shaders: the top compute shader (`0xd410621bdd8c9a5d`, 7.3 passes at ~8 ms) is **49%** of the GPU frame, the top four are
  73%. That is the translator's domain, not the runtime's.
- Whole run: 192.9 s GPU over 27,540 submits; 5,085 submits (574,819 passes) were skipped by the query ring, so the table
  undercounts the heaviest submits.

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
- With patches 0001+0002+0003 built in, `DispatchWorkgroupsIndirect` is 1.5 us per call, encode 10.8 and Submit 11.8 us per pass pair
  (0001 alone: 2.4 us; stock 22.1 us).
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
| Larger Dawn command-allocator pool (`kMaxCommandAllocators` 32) | No effect | Wall per frame equals GPU time at in-flight depths 4, 16 and 32 in a raw-Dawn bench; the allocator wait is plain GPU backpressure, the other 31 submits keep the GPU busy. Not batching the read-back submits either: submit count does not set the cost (same as the deferral row) |
| Skipping redundant `SetBindGroup` | **0.18%** of 57.8 M requests elided (threshold was 10%) | The per-pass tracker (#2268) already drops same-group-same-offsets repeats and keeps bindings across `SetPipeline` (60k re-binds elided). 2.6% re-issue the same group with new dynamic offsets, which is needed. The cost is ~11.9 M distinct bind groups, not repeated calls. Counters not merged |
| Trimming bound entries the shader never uses | **4.5%** of bound entries (weighted by draws and dispatches); 1.4% over all stages | Reflection already lists only what the stage names; 17% of storage and 4.7% of read-only-storage entries are unreferenced, textures and samplers ~0%. Trimming needs the `layout:'auto'` remap path, which builds a second bind group per (pipeline, group) and costs more than it saves |
| Compute / render reordering window (`--reorder-measure`, #2606, #2614) | **~0.3%** of passes removable with hazards checked (1.0% of heavy-frame passes, ~13 per frame; 0.4% with tight ranges) | Without dependencies 91% of heavy-frame passes could go, but 98% of units stop at the first group they would pass because of a read/write overlap: every compute run feeds the next render pass. Measurement code stays, default off; not worth implementing |
| Dawn toggles | no effect, see section 1 | |
| E-core confinement as cause of slow boots | Not reproduced | An idle host with EcoQoS forced on kept precise sleeps. Process opt-out from execution-speed throttling was merged anyway (#2599) |

### Re-check of the perf verdicts with the robust `boot_ab` verdict (2026-12-01, no new boots)

`tools/boot_ab_stats.py` (#2711) re-run on the saved report pairs behind the verdicts above. Per-frame ms of the heavy presents
(100-999 draws), frames 120 to the shortest run's end, candidate minus control, block-bootstrap 95% CI (blocks of 60 frames, 2,000
resamples). The CI covers the frames of the runs, not run-to-run noise: with n=1 per side only the "run-to-run spread" and "one pass
dominates" rules guard against it. Candidate is the changed side (patched Dawn, alias share, `--dawn-trim off`, `--browser-profile`, ...).

| Decision | Pairs used | Median diff, 95% CI | Verdict |
|---|---|---|---|
| Patched Dawn is faster (default for play prebuilts; was **-17.6%** heavy mean, n=3) | 1 (the n=3 and patch-0001 report sets were deleted; the surviving pair: patched vs stock, same commit) | **-44 ms (-12.8%)** [-56.5, -31.0]; p90 -38 [-64, -18]; mean -33 (-9.0%) [-66.5, +4.6] | **Conclusive** on the median (no dominating range or pass). The mean CI crosses 0 (a few long frames), and n=1 only covers frame noise: the -17.6% mean is not reproducible from saved data, the direction is. Holds |
| Alias share opt-in (`PG6_ALIAS_SHARE=1`; was heavy -8.6%, n=1) | n=1 pair | -22 ms (-6.1%) [-35, -9]; mean -35 [-73, +5] | Inconclusive: one GPU pass carries 56% of the GPU movement (7,711 -> 3,750 passes of one shader), n=1 |
| (same, 3x alternating A/B) | 3 | -9 ms (-2.7%) [-15, -1]; p90 -29 [-41, -17]; mean -15 [-35, +4] | Inconclusive: one pass carries 68% of the GPU movement, run-to-run median spread 17 / 9 ms >= the 9 ms difference. Stays opt-in holds |
| (same, all 4 pairs) | 4 | -12 ms (-3.6%) [-21, -4]; mean -20 [-39, -1] | Inconclusive: run-to-run median spread 39 / 20 ms >= the difference |
| Wide alias kernel (-9% alias time, no PR) | 1 | -8 ms (-2.5%) [-17, +2]; mean -2 [-30, +24] | Inconclusive: CI crosses 0 and one compute pass carries 72% of the GPU movement. The heavy-frame gain is not distinguishable from 0. Not shipping holds |
| Dawn `ReduceMemoryUsage` trim (`--dawn-trim off`), "no effect" | 2 of 4 (the first 2 control runs have no heavy-frame series: too short) | -3 ms (-0.9%) [-12, +6]; mean +0 [-24, +25] | Inconclusive (CI crosses 0, one pass 85%, spread 15 ms). "No effect" is really "no effect above ~±12 ms (±3.5%)" |
| `--browser-profile` cost (profile on vs off, same binary) | 2 | +5 ms (+1.3%) [-14, +21]; mean +7 [-22, +36] | Inconclusive. Bounds the cost of the profile to about +5% of the median at worst |
| Count-based submit cut on vs off (`--submit-max-indirect/-passes`) | 2 | -9 ms (-2.6%) [-33, +16]; p90 +10 [-33, +88] | Inconclusive (control spread 25 ms >= 9 ms). A cost above ~+5% median is excluded, "free" is not shown |
| Per-dispatch compute pass cut (`--compute-pass-max-dispatches 1`) vs default | 2 | **+739 ms (+286%)** [+686, +817] | The tool says inconclusive only because the pass-dominance rule fires (passes 6,674 -> 73,310 per run); by the CI it is conclusively 3.9x slower. Rejecting per-dispatch submits holds |
| Cold-park (#2410, flush 123 -> 115 ms, parked) | 3 | -19 ms (-5.9%) [-66.5, +13.5] | Inconclusive (CI crosses 0, spread 30 / 39 ms). Parked holds |
| Two further A/Bs of the same days, unlabelled in the run metadata: `cps` (same commit, dirty candidate) and `cpucap` (two commits, 300 s, both sides HOST BUSY) | 3 and 1 | cps -13 ms (-3.6%) [-33, +7]; cpucap -23 ms (-6.8%) [-97, +41] | Both inconclusive; cpucap's timings are not evidence (host busy) |

Not re-analysable (no per-frame pair exists): in-thread journal tweaks (4.5% -> 4.2% of executor; the reports are gone), unused
bindings and render-pass merging (offline census, no A/B), the diagnostics-cost A/B (no run directories found) and patch 0001's
-13% (reports deleted).

**No verdict flips direction or ship/no-ship.** Three claims weaken: the patched-Dawn magnitude (median -12.8%, not -17.6%, from n=1),
"Dawn trim: no effect" (no detectable effect within about ±3.5%), and "alias share overlaps": the frame-level CI of the 3-pair
median excludes 0 (-9 ms), but run-to-run spread is as large as the gain, so it stays opt-in until a repeat with one pass fixed.
Only a pair that is conclusive and `n >= 3` per side should change a default. Tool note for #2711: the one-pass-dominates rule
also fires when a candidate multiplies the pass count (per-dispatch cut), where the median CI alone is decisive.

## 3. What landed, what is still open

**Landed**

1. **Patched Dawn (#2523, opt-in).** Patch 0001 caches the indirect-dispatch validation params buffer, 0002 is a small helper,
   0003 (#2615) reuses the validation bind group per (indirect buffer, aligned offset, size, params, scratch). Build with
   `-DPLAYGTA6_DAWN_PATCHED=ON` (`PLAYGTA6_CMAKE_ARGS`, Windows SDK 10.0.26100+; `tools/fetch_winsdk_nuget.py` plus
   `-DPLAYGTA6_WINSDK_DIR` supply the SDK without a system install; `PLAYGTA6_DAWN_JOBS=N` caps compile parallelism, unlimited `/MP`
   ran out of heap on 24 cores; [NATIVE_EXECUTOR_DESIGN.md](NATIVE_EXECUTOR_DESIGN.md)).
   - **A/B (patch 0001, 600 s each, one boot lock, quiet guest clock):** heavy frames **-13%** (mean 321.8 to 279.0 ms, median
     -14%, p90 -11%), executor **-17.9%** (288.1 to 236.5), encode -26.7% (186.5 to 136.7), flush and GPU flat (56 / 85 ms), 1,947 vs
     1,672 heavy frames in the same 600 s. Device errors, losses and traps are the same as control (324 / 321 root errors, 0 lost, 0 traps).
     The saving is ~50 ms per frame, below the 80-110 ms hoped for. Caveats: n=1 per side, and `boot_ab` flagged both runs HOST BUSY
     (another session's MSBuild ran around them; guest sleep p90 was 1.0 ms in both).
   - The guest `int3` ("pool exhausted" at `0x140031f50`) seen in earlier patched boots was the title's own loading-window assert
     under host load (section 6), not the patch; it did not recur once #2599 (execution-speed opt-out) was in. The patch stays
     opt-in until a repeated quiet-host A/B exists. Play recipe: build with `PLAYGTA6_CMAKE_ARGS=-DPLAYGTA6_DAWN_PATCHED=ON`
     through `update_prebuilt.ps1 -Dir <dir>` (it now picks patched Dawn by itself when the SDK is there, `-StockDawn` opts out; PLAY_LOCALLY.md), then `PLAYGTA6_PREBUILT_DIR=<dir>` and `play_native.ps1 -Prebuilt`.
   - **0003 follow-up (#2628):** the cached validation bind groups kept released title buffers alive in video memory until the
     4,096-entry clear. They are now dropped when their buffer is released (leak fixed).
   - **0004 (#2419): D3D12 `ReduceMemoryUsage` releases the pooled resource heaps.** Resources up to 4 MiB live in 4 MiB buddy heaps;
     an emptied heap goes to a pool that stock Dawn (pinned and upstream) only empties in the device destructor, so the executor's
     slack trim freed 0 MiB on D3D12. With 0004, one boot on main `4307765b` freed 1,076 MiB over 10 trims, but GPU local still
     stopped at 4.09 GiB (Dawn allocated 4,202 MiB for 1,540 MiB of objects): most of that slack sits in 4 MiB heaps that a few live
     small resources keep, which no trim can return. `test_dawn_pooled_heap_trim` (WARP) checks both builds.
   - **0005 (#2419, opt-in, off by default):** `PG6_DAWN_D3D12_OWN_HEAP_MIN_KIB` / `_MAX_KIB` commit D3D12 resources of a size in
     [min, max) at their exact size instead of a power-of-two block in a 4 MiB buddy heap (WARP test `test_dawn_own_heap_midsize`).
     One boot each on 0001-0005, menu-to-ingame, pack10: GPU local at the parity stop 3.70 GiB (off) / 3.38 ([1, 4) MiB) / 3.47
     ([256 KiB, 4 MiB)), host private at the stop 9.43 / 9.20 / 9.02 GiB, so no host-private cost (unlike committing every
     resource, ~+6 GiB). Not enough: Dawn's slack (allocated - used) was only 5-15% in every sample, and the stop is a ~2.5 GiB rise
     of live textures and buffers within ~3 s (used 3.24 of 3.37 GiB allocated just before it).
2. **Pipeline prewarm (#2617): the biggest win after the Dawn patch.** The live executor records every async pipeline
   descriptor the title creates (bounded, atomic, on by default); `pg6_native_exec --prewarm-only` compiles them into the Dawn blob
   cache without booting the game; `play_native.ps1 -Prewarm` does that before playing. On pack9 (2,457 descriptors, 6 threads,
   ~10.6 min once per pack): pipeline wait **101 s to 2.2 s**, pending-pipeline skips 112,908 to 0, skipped draws 30,338 to 396,
   heavy frames **-24%** (411 to 311 ms mean, p90 521 to 410). 99% of the title's descriptors match the recorded ones, and the
   prewarm device produces the same Dawn cache keys as the boot (2,437 of 2,437 hits). Replaying at boot inside the run is off by
   default (`--pipeline-replay-threads N`): on a cold cache the title reaches 1,802 of 2,457 descriptors before the replay does, and
   the extra compiles compete with the title (first A/B: pipeline wait -26% but heavy frames 6-23% slower). A title request for a
   pipeline a replay thread is still compiling now joins that compile instead of starting a second one. Caveat: both replay runs
   ended in DEVICE_HUNG (376 s, 437 s) and the control did not, so the win is not a clean 600 s number (heavy figures cover 437 s);
   the hang is the known heavy-submit class (item 3), though without pending-pipeline skips the title reaches that submit sooner.
   **Recipe: first run records, `-Prewarm` once per pack (repeat after a Dawn or pack change), then play.** Follow-up #2625:
   replay registries drop destroyed shader modules and layouts.
3. **Submit safety (TDR).** `cut()` used the average per-pass GPU estimate; #2608 also splits when the summed per-key recent
   worst case reaches 1,000 ms (`--submit-worst-budget-ms`, 0 = off, decayed 1/32 per sample). #2627 ends a compute pass after N
   dispatches (`--compute-pass-max-dispatches`, default 128, 0 = off) so a cut can fall inside one huge pass; the title's biggest
   pass holds ~2,560 dispatches. A/B on pack9 (2 runs per side, host busy): -1.1% mean (336.7 vs 340.4 ms), no slowdown.
   **They do not stop the device loss we still see.** The lost submit is the same on both sides: DEVICE_HUNG at ~2.1-2.4 s, one
   command buffer with ~3,250 passes of ~1 dispatch each (~3,300 indirect). The average estimate says 15 ms, the worst-case estimate
   peaked at 609 ms (under the 1 s budget), and it is not one big pass, so neither trigger fires. 3 submits over 1 s in a 600 s run,
   longest 2,144 ms: the estimate under-predicts ~3.5x. Next: a count-based cut (passes or indirect dispatches per submit), a
   lower worst-case budget (250-400 ms), or finding which of the ~3,300 indirect dispatches runs long.
4. **GPU stall stop (#2616).** A fence-based watch ends a stuck run instead of waiting for the title's 30 s watchdog: no GPU
   progress for 10 s while work is pending (`--gpu-stall-ms`, `PG6_GPU_STALL_MS`, 0 = off) raises a `gpu_stall` fault with a record of
   the oldest unfinished submit (seq, frame, draws/dispatches, compute shaders, top pass) and removes the device so blocked waits
   return. `--gpu-stall-action recover` (opt-in) continues through device-loss recovery. It is a diagnosis and clean-exit tool, not a
   fix for the hang; the stop path has only been driven by a fake fence, not a real hang.
5. **Lean dispatch observer (#2619).** In the loading profile the per-indirect-call observer was ~24% of the main thread's samples in
   its CPU-bound windows. With no fault record, target recording, wall bound or event trace on, lifted targets are only counted;
   default runs (fault record on) are unchanged. The effect on time to 3D is below what one A/B resolves.
6. Smaller: flat priority index for the stats-table eviction (#2609), `--gpu-time-split` (#2630), `--reorder-measure` census (#2606, #2614).

**Still open**

1. **The title's pass count is the CPU lever that is left.** Encode cost scales with passes x bound resources (section 1) and every
   cheap runtime idea is measured and small (section 2). What remains is guest/translator side: the ~250 storage-relocation homes per
   frame (an arena plus dynamic offsets, ~2% at best) and the compute passes the title feeds into each render pass.
2. **Storage-alias kernel size**, 12.3% of the GPU frame (section 1). Every copied read range lies inside a writer that really
   writes (a wider kernel: -9% alias time, no PR). Shared copies (`PG6_ALIAS_SHARE=1`, opt-in): read-only bindings of one buffer
   in one dispatch share one copy, which covers 22% of the copies and 26% of the bytes. A/B n=1: bytes per alias binding -16%,
   GPU ms/frame -19%, heavy frame -8.6%, the same 325 device errors. Not the default until a repeat confirms it. The 98% of copies
   that repeat the previous copy's range cannot be skipped without proof the dispatch in between did not write it (#663).
3. **A repeated quiet-host A/B of patched vs stock** (n >= 3, candidate-first repeat) before the patch becomes the default.
4. **Batching indirect-dispatch validation per pass** instead of per dispatch (patch 0003 alone saves ~5 ms per frame: 4.9 to
   3.1 us per indirect dispatch).
5. **A submit cut that predicts the 2-3 s submit** (item 3 above).

Not worth doing (measured): bind group reuse, dynamic-offset CBVs (~2%), a lazy/deferred pass begin, pass merging, a reordering
window, flush deferral, a bigger allocator pool, skipping redundant binds, trimming unused entries, Dawn toggles, a prewarm gate change.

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

Update 2026-12-01 (#663 comment 7313011320): static analysis of the visibility VS itself (pack10) adds a second translator-side cause that
applies before any b6 data matters. The generated WGSL has no `@builtin(instance_index)`, so the native VS's InstanceID (v3) is 0 and
every instance of a draw reads the same b6 range; and the user SGPRs s10-s13, which the VS reads as scalars (b4 record index, LOD
branch, width terms), have no `root_constants` binding in the sidecar and fold to 0, so every draw reads b4 record 0. The VS culls a
ribbon unless a per-instance b6 value is above 1e-4, which gives the observed zero coverage. Runtime-side checks (b6 binds the whole
resource at +0, no alias offset, b3/b4/b5 decode to real ranges) found nothing. Translator asks, in order: `instance_index` into v3,
then `root_constants` bindings for scalar-read user SGPRs. The earlier `[slot-trace]` `null res` labels were a runtime logging bug (#2696).

Secondary: ~550 pipelines have a layout over a per-stage binding limit (worst 45 storage buffers vs the 16 the adapter allows),
which shows up as ~380 root device errors per run (storage buffers in compute, uniform buffers in fragment) and ~35-90 async
pipeline failures. They are the same families in every run; the boot report lists them per shader hash
(`native_executor.layout_over_limit`, #2588).

**Known GPU hang** (separate from the black scene): one compute shader (`0x1d5ef96dc60f41ea`, kept out by `-SafeSkips`) can hang the
GPU; a run without any skip hung on the translator's long-running pass `0x56d744a4394aeb41`, which contains it. Placeholder inputs
do not make loops unbounded (every translated loop has a 65,536-step cap; null CBV words mask lanes off, so the shader does less
work). A later hang at 773 s in a pack9 run looks like a slow but finite heavy submit crossing the TDR timeout: see "Submit safety"
in section 3. The device-loss recovery rebuilds in ~6 s and replays (52,635 packets, 0 errors); recovery re-raises had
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

- **Boot lock**: one boot at a time machine-wide (`tools/boot_lock.py status|wait|run -- CMD`; PID-reuse detection, #2604), FIFO
  ticket queue with ETAs in `status`, `boot_ab.py` holds it per control+candidate pair and re-queues between pairs.
  `boot-report.json` records `boot_lock.waited_s` (up to 429 s was seen); `boot_compare.py` marks a run SUSPECT when the lock was off or
  spans overlap. It does not keep builds out of a boot's window.
- **`host_loaded`** (#2605): `run_native_boot.py` samples host CPU % and the count of cl/ninja/cargo/rustc processes at boot start,
  records `host_loaded` / `host_load` in the report, and compares `TLS_INIT` / `FIRST_PRESENT` with the quiet-host reference. A loaded
  run is not valid for timing.
- **`tools/boot_ab.py`**: control and candidate back to back under one lock, per-side means and deltas; `HOST BUSY` (exit 1) on guest
  sleep overshoot p90 above 2 ms, another heavy process, the lock off, or overlapping spans. This is the tool for every perf claim.
  It also prints a robust verdict (`tools/boot_ab_stats.py`, no extra boots): per-frame median / p90 / mean over the shared
  steady-state window with a block-bootstrap 95% CI of candidate - control, and **INCONCLUSIVE** when the median CI crosses 0, one
  frame range or one GPU pass (`gpu_time.top`) carries over half of the difference (the top one is named), or the run-to-run spread
  of a side's repeats is as large as the difference. n=1 per side cannot show run-to-run noise: repeat before trusting a small win.
- **Why a long loading window is host load, not a defect.** The title's streaming-drain wait is `while (counters != 0) {
  Sleep(1); ... }`, so its wall time scales with how long `Sleep(1)` really takes. In long-window runs most sleeps land in the
  8-16 ms bucket (4,721 of 6,016), about 10x slower than 1 ms: 2.5 s on a quiet host becomes 20-50 s. The overshoot is bimodal per
  run (nearly all sleeps stretched or nearly none), not proportional to CPU use (40-50% in the stretched runs). E-core confinement
  of a minimized window was tried as the cause and **not reproduced**: a boot with EcoQoS forced from outside kept precise
  sleeps. #2599 clears the execution-speed throttle anyway; with it both A/B boots ran with sleep p99 at 1.0 ms and no trap.
- Details and flags: [PLAY_LOCALLY.md](PLAY_LOCALLY.md#one-boot-at-a-time-the-machine-wide-boot-lock).
- Benchmark habits: quiet host, prebuilt harness, 600 s minimum for the 3D phase (300 s often does not reach it), compare the
  same preset and pack, and quote median and p90 (the report's frame-time histogram saturates at 512 ms). Preset timing is wall-clock based,
  so scenes drift between runs (first heavy present varies by hundreds of presents).

## 7. Loading timeline (boot to first 3D present)

One profiled 300 s boot (`--profile-guest`, 363 Hz per thread, quiet host): first present with 100+ draws at **58.5 s**.

| span | what happens | main thread |
|---|---|---|
| 0-20 s | init, device, first present, then the intro | 2-4% busy, idle in `Sleep` |
| 20-25 s | pre-load burst (XCRD requests, offline license call failing `E_NOTIMPL`, pack mounts) | 72% busy |
| 25-35 s | **fixed-length intro screen**, 60 Hz with 2-6 draws, frame-pacing `Sleep` | 5% busy |
| 35-45 s | main-thread burst | 50-93% busy |
| 45-58 s | worker-parallel phase, ~6 busy cores | waits on workers |

- The process averages ~2 cores over loading and the main thread is busy 24% of it. "Loading is main-thread CPU" holds only for the
  ~10 s bursts; there the dispatch observer was ~24% of samples (leaner path: #2619, section 3) and dispatcher cache misses are negligible.
- **The intro screen is title-fixed.** Over 50 earlier reports it starts 20.1-20.5 s after the A at 20 s and ends 15.1-15.4 s
  later every time, on fast and slow builds. Holding A for 4 s, or sending no input for 14 s, does not change it: not press-to-skip,
  not hold-to-skip. Nothing is outstanding in the runtime during it (no completion, timer or async op), and the steady 60 Hz present
  cadence argues against a slow movie clock. About 15 s of the 58 s is not ours to remove.
- **The preset set another ~15 s.** `menu-to-ingame` pressed the first A at a fixed 20 s. #2621 waits for the start screen (14 draws,
  held 1 s, 20 s timeout = the old behaviour) and presses A then: first A at ~6.4 s, 3D scene at 44.8 s (38.3 s after the first
  accepted A) instead of ~58 s.
- **`load_timing` metric (#2621):** the boot report and `boot_summary.py` (also a `--compare` fact) give first press, first accepted
  A, 3D scene time, scene time minus each press, and how long the start screen waited. Measure load work from the first accepted A
  (plus the fixed intro), not from boot start. Preset timing is still wall-clock, so scenes drift between runs.

## 8. Memory (host)

Process **private 21.3-21.8 GiB at peak, working set 17.3-17.5 GiB**, plus 11.8 GiB of mapped commit; a 16 GB host does not fit it.
The old "11.0 GiB host private" figure is arena plus shadows only. `boot-report.json` now has a `host_memory` block with a peak and an
end sample (#2622); its mimalloc numbers come from mimalloc's own stats text (an earlier version used the process-wide commit and was wrong).
Peak sample of a 300 s boot (GiB, 2^30):

| term | GiB |
|---|---|
| guest arena, private (plus 7.3 mapped commit, not private) | 2.5 |
| private outside the arena | 19.1 |
| ... mimalloc committed (lifetime peak; 11.0 reserved) | <= 9.3 |
| ... of that journal 1.2, host shadows 0.09, stage reflection 0.12, pack index 0.002 | 1.4 |
| ... thread stacks (95 threads, 4.1 reserved) | 0.003 committed |
| ... remaining: D3D12 / Dawn / driver / DXC, CRT, staging | >= 9.8 |
| GPU local / non-local (DXGI) | 7.9 / 0.34 |

- **The unattributed ~8-10 GiB lives and dies with the GPU device.** At the end sample (device torn down) private fell ~8 GiB while
  mimalloc stayed at 9.1-9.3 and GPU local fell 7.9 to 0.5: roughly 1:1 with GPU local use. Across five plain boots private minus GPU
  local was 13.2-14.5 GiB. Whether that is WDDM backing commit or Dawn/D3D12 host heap is not known; first check whether D3D12
  upload/readback heaps count as process private on this driver (compare `gpu_nonlocal` against the drop).
- Staging, read-back and twins are not resident terms (6.5 GB uploaded and 9.4 GB read back over 62,007 read-backs, 0 held; twins 112 MB;
  shader modules are dropped after compile).
- **Cold compile state is the other swing:** a first boot with an empty blob cache peaks at ~29.9 GiB private (+9), 23.5 after prewarm, 20.5-21.7 with a
  warm cache. Compile bursts: up to 59 compiles in flight, +1.06 GiB transient per burst, up to +0.97 GiB retained afterwards.
- **Allocator:** mimalloc 2.1.7 to **2.5.5** (#2618; the old version handed out a huge block uncommitted after a failed commit), and aligned
  `operator new/delete` replaced on MSVC (#2624; main CI had gone red after #2618).
- **Candidates, none built:** (1) cap concurrent compiles by free memory and `mi_collect(true)` after a compile burst or prewarm;
  (2) cap the recovery journal (`clamp(avail/8, 512 MiB, 2 GiB)`, 1.2 GiB here) at 256-384 MiB on hosts with <= 24 GB, which trades
  device-loss fidelity and so needs a decision; (3) shrink what Dawn keeps resident (alias scratch buffers 0.84, twins, Dawn internal ~2.3).
  A 16 GB target needs about -6 GiB of working set; these plausibly give -3 to -6, unverified. Not worth it: thread stacks, the pack
  index, shadows, arena commit-only pages (commit charge, not RAM), XMem (97% resident).

## 9. Audio

- **What works:** Opus/PCM through XApu: 14,735 voices started, 1.13 M packets decoded, 0 failed, 0 unhandled commands; the mixer is
  non-silent in 59 of 60 10 s windows (intro/Bink peak ~0.3, scene 0.22-0.36 for ~90 s, then a steady floor around -50 dB RMS). Which
  part is music and which is UI/SFX is not known (a per-voice level tap would say). Bink: 57 opens, 10,962 frames, 0 lookup nulls.
- **Music is silent because of XMA, by construction.** The music controller initialises once (37.8 s) and 7 of 8 lookup slots are set (the
  8th is "nothing registered": 2 of its 3 name hashes exist). The decoder factory is asked for codec 5 (XMA) 1,472 times: 350 contexts,
  42,255 enable commands, 530,453 frames walked, **0 decoded** (a rejected frame writes zeros and is counted nowhere). The scale-factor
  and spectral codebooks in `xma_decoder.cpp` are not the real ones, so XMA music and ambience stay silent **until the owner decides
  where a decoder's codebooks may come from** ([XMA_AUDIO_DECISION.md](XMA_AUDIO_DECISION.md), #2527). Nothing else on the audio side is blocked.
- **"audio files 2 ok / 23 failed" is a misleading health signal (#2626).** All 23 are probes of loose files that do not exist in the
  package (8 distinct paths, repeated: three `ccs_story000_audio*.meta`, two `audio/*_story000.rpf`, three `levels/americas/audio/*.rpf`),
  answered `ERROR_FILE_NOT_FOUND` by design: the title asks for a loose copy or changeset override first and reads the packed copy
  from the RPF (`audio.rpf` opens: the 2 ok). About 180 non-audio paths fail the same way. #2626 splits file-not-found probe misses from real
  open failures in the boot report; #2620 fixed the digest line `audio probes: 0/2 called` (it read the wrong keys; the probes were hit).

## 10. Browser parity: the ceilings native boots now stop at

Since #2633 (repo-owner decision, stated by @MarcBlattmann on #2419), a native boot **hard-stops** when it crosses a limit that breaks
the Chrome Wasm64 build. There is no opt-out flag. The reason is #2419 / #663: the browser is the end target ([END_GOAL.md](END_GOAL.md)),
and the same title crashed Chrome with `RangeError: Array buffer allocation failed` at 67 active pthreads, ~3 GiB streamed and 2.79 GiB
peak texture bytes, while native ran past all of that without a fault. Native-only speed work is meant to wait behind these.

**Status per ceiling** (main `1b355a7a` plus later merges; menu-to-ingame, stdpack4; last refreshed 2026-12-01 ~12:30Z, from #2419 / #663):

| ceiling | status today | owners (what the number is made of) | in progress |
|---|---|---|---|
| threads > 64 (`em-pthread` workers) | **passes**: exact Wasm-equivalent count peaks at **62 / 64** at 6.0 s (56 title threads + 4 runtime helpers + 2 allowance), margin 0-1; 86 raw OS threads, of which Dawn, shader workers, harness and driver threads do not exist in Chrome's worker count. Before #2650 / #2656 / #2657 / #2666: ~99 at the stop (~3.7 s) | The title's own threads (main + `CreateThread`, 55 live / 58 created) are 56 of the 62. Per the guest thread inventory (#2419) most of them are idle waiters, so there is little left to cut from the helpers. #2657 (processor cap 8) removes no guest thread: no group is sized by CPU count | Landed: #2650 (bounded XTaskQueue pool, one delay timer, lazy DirectStorage workers), #2657, #2665 (per-module table), #2666 (exact counter, `wasm_threads` block), #2671 (WARP budget test), #2675 (ComparePool / GameInput counted). Open: nothing structural; one more Bink IO thread appears later in a boot, so keep the margin watched |
| GPU local > 3 GiB | **stops at ~4.84 GiB at 52.9 s**, before 3D (2,430 presents, still in the Bink / menu phase). Pre-#2633 builds reached 8.0 GiB | Dawn heaps 7.75 GiB at the old 8 GiB peak = 6.09 live (textures ~3.0, buffers ~2.5) + 1.66 slack. Textures peaked at 3.18 GiB, of which **1.7 GiB cannot be evicted** (render targets 676 MiB, depth 201, storage 594, executor twins / pools 204 MiB); sampled textures 1.7 GiB, level 0 alone is 64 % of that | Landed: #2656 (2 GiB lossless LRU budget), #2664 (cold storage homes), #2662 + #2670 (bounded alias scratch pool), #2673 + #2677 (pressure-aware slack trim, retired-resource purge mid-burst), #2674 (default texture LRU 1536 MiB). Not yet measured on `main` after #2670 / #2673 / #2674 / #2677. Marc's iter-7 branch build (`05e159ae`, before the last three) reached 3D streaming at 158-188 s and stopped at 3.39 GiB, of which 1.78 GiB was live data (`dead_textures_pinned` 614 MiB, Dawn slack 724 MiB: what #2677 / #2673 target) |
| host private > 12 GiB | **11.07 GiB = 92 % at the 52.9 s stop**: trips next if VRAM alone is fixed. Pre-#2633 full boots: 21.5 GiB (Marc's iter-7 branch build: 8.7 GiB at 188 s) | mimalloc 9.77 GiB committed = **6.4 live + 3.4 retention**. Live: descriptor bookkeeping 3.35 (`BindGroupCache::resolve_entries` 0.57 and other vectors in `descriptor_heap.cpp` / `state_bridge.cpp`), recovery journal 1.28 (`journal_record` 1.02), Dawn's WGSL source copy 1.02 (one per shader module, Dawn's own `ShaderModuleBase`) | Landed: #2629 (compile cap, at most 8 in flight; browser profile 4), #2634, #2661 (streaming reflection parser, ~0.4 GiB at startup), #2663 + #2680 (mimalloc tags, 8192 sites), #2669 (open: exact byte counters for the named owners). Open decision: journal cap (below). Nothing yet cuts the descriptor bookkeeping or the retention |
| DirectStorage worker stall > 30 s | **no risk**: max 1.28 s over 89 pre-guard runs (exit snapshots); 497 ms peak (1.7 %) in the latest live run, 0.4 s in iter 7 | Time since the active-batch count went 0 -> 1; it only grows if batches overlap without draining. BCPack `E_NOTIMPL` failures return at once and do not correlate with a stall | None needed. Browser side: #2594 (parallel intra-batch decode) |

**Owner decisions pending** (all three touch quality or fidelity, which [AGENTS.md](../AGENTS.md) forbids slipping in):
- **Texture mips.** Dropping the top mip level of the large sampled textures would free ~1.1 GiB and is the only large texture lever that
  fits under the ceiling; it is lossy. Not built.
- **Recovery journal cap** (#2679, opt-in, default off; details below).
- **Display / render resolution option**, if one lands: shrinking render or storage targets is the only other way under 2-3 GiB, and also
  lossy. No PR yet; it would need the same owner call.

**Per-ceiling peaks in the report (#2655).** `browser_parity.peaks` (every native boot report, and `browser_parity_peaks` in a
`browser_parity_limit` fault record) holds the running peak of each ceiling with the sample time and the phase it was seen in;
`python tools/boot_summary.py <run dir>` prints it as `parity margins (N ms samples): threads 62/64 (96.9%) at 6.0 s [...]; ...`, so a boot that
passes still shows how close it came. Warn levels in `tools/browser_parity_guard.py`: 48 threads, 2 GiB GPU local, 8 GiB private,
8 compiles in flight, texture churn > 2x. The live stop checks the four ceilings above once a second; the guard reads the finished
report (also WebGPU validation and binding-limit errors, HTTPFS read amplification > 2x).

**Budget time series (#2419).** `budget_series` in a native boot report (columns + rows, one row a second from the same monitor
thread as the peaks, in bytes) shows how the GPU memory moves up to a stop: texture budget use / cap / pending, the pinned, non-evictable and
evictable split, executor buffer bytes, Dawn allocator heaps allocated / used, GPU local usage, and LRU evictions since the previous row.
Reporting only: it reads the budget's and the executor's counters and changes no budget or eviction decision.

**I/O and wait timeline (#2419).** `runtime_diagnostics.io_timeline` in a browser boot report (columns + rows, one row a second, plus the boot
milestones on the same clock) shows what the guest waited on while it loaded: file reads through the HTTPFS client (count, bytes, summed
latency, peak reads in flight, errors), DirectStorage requests (submitted / completed / failed, bytes), guest `Sleep` and finite timed waits
(count, requested vs actual ms, timed-out waits). Rows are changes per interval and come from `os/io_timeline.h`: any read or wait that finds
a second elapsed takes the row (one relaxed load otherwise), and the runtime-diagnostics poll takes one too, so there is no extra thread.
`digest.txt` prints the run total and the totals between `FIRST_PRESENT` and `BINK_OPEN` (rows cut by a milestone count pro rata). Infinite
waits are not recorded, so a thread parked on an event shows only in the gap between the rows' wait time and the interval. Reporting only.

**Other open items on the same loop:** unresolved bindings (shaders side, Marc): 50,547 after #2638; #2654 (lossless per-stage binding
compaction) landed. A cold Dawn cache adds ~9 GiB of private memory outside the live-stop window (#2629 bounds the compile burst).

**One switch for the browser-fitting knobs: `--browser-profile`** (env `PG6_BROWSER_PROFILE=1`; `play_native.ps1 -BrowserProfile`,
`run_native_boot.py --browser-profile`, `boot_ab.py --browser-profile` or `--candidate-browser-profile` for a one-sided A/B). Off by
default (the owner and Marc decide when it becomes the default). It sets every knob that exists on `main` and serves a ceiling above to
its browser-fitting value, from one table, `kKnobs` in `runtime/guest/browser_profile.h` (each row names its ceiling): DirectStorage
workers (capped at the browser clamp 4), shader workers (`PG6_SHADER_WORKERS`, capped at 2), pipeline-replay threads (capped at 2),
the submit size caps (`--submit-max-passes` / `--submit-max-indirect`, pinned at 512 / 256 so profile runs stay comparable), the
compile concurrency cap (`--compile-concurrency` / `PG6_COMPILE_CONCURRENCY`, capped at 4 = the <= 16 GiB RAM tier of #2629, half the
guard's warn level of 8; the 4 compile threads count toward the 64-thread budget), the Dawn slack trim (`--dawn-trim`, pinned on, #2659)
and shared storage-alias copies (`PG6_ALIAS_SHARE`, pinned on, #2660: byte-exact against the CPU model and against the option off in the
WARP suite, so it is lossless; its single A/B is not repeated yet, which is why it is off natively). A cap never raises a knob; a flag or
env var you set yourself always wins. The boot report's `browser_profile` block lists, per knob, the value before, the effective value
and why (`profile`, `explicit`, `native_fits`). The values marked "profile choice" in the table have no measured number yet.
**Deliberately not rows:** the GPU stall watch (`--gpu-stall-ms` / `--gpu-stall-action`, #2616) stays at its default (stop at 10 s) because
it is a diagnosis tool, not a ceiling knob; the 2 GiB VRAM budget (#2656) and the 8-processor guest cap (#2657) are unconditional
(no flag, nothing to set); there is no `--submit-max-dispatches` on `main` (only the pass-level `--compute-pass-max-dispatches`, which
this profile leaves at its default). **Registering a knob a later PR adds** (host thread pools #2650, texture budget, ...): append one
row to `kKnobs` and add its branch to `apply_browser_profile` in `runtime/guest/boot_main.cpp`; until then the knob is simply not part of
the profile. Unit tests: `tests/test_browser_profile.cpp`.

**Shader workers under `--browser-profile`, cold cache: 2 vs 4 (one knob, #2419, #663).** The profile caps `PG6_SHADER_WORKERS` at 2; the first
profile A/B showed the cold wait moving from the async pipelines to the shader workers (shader wait 1.2 s -> 39.8 s). Same binary and
`--browser-profile` on both sides, only `PG6_SHADER_WORKERS` differs (2 = the profile cap, 4 set explicitly, so it wins), a fresh `--dawn-cache`
per run, menu-to-ingame, 600 s, std pack, `boot_ab.py`; harness `b08b1965^` plus the profile PRs (`main`'s live stop ends a cold run at ~60 s
before 3D, so `main` cannot be timed). Two pairs, second pair run candidate-first, n = 1 per cell, **all four runs HOST BUSY** (other builds,
8-12 cores): direction is evidence, the magnitudes are not.

| | pair 1, 2 workers | pair 1, 4 workers | pair 2, 2 workers | pair 2, 4 workers |
|---|---|---|---|---|
| 3D scene, after first accepted A | 72.5 s | **50.0 s** | 83.1 s | **51.4 s** |
| shader async wait (total) | 1.6 s | 0.4 s | 0.2 s | 0.3 s |
| async pipeline wait (total) | 119.6 s | 87.9 s | 245.1 s | 96.7 s |
| peak threads (raw OS) | 92 | 93 | 89 | 92 |
| peak host private | 32.2 GiB | 32.6 GiB | 31.7 GiB | 33.2 GiB |

Reading: 4 workers reach 3D 22-32 s (31-38 %) sooner on a cold cache and cut the pipeline wait; the 39.8 s shader wait did not reproduce (it was
at most 1.6 s with 2 workers here), so the worker count is not the bottleneck the first A/B suggested, it only feeds the pipeline compiles
faster. Cost: +1..+3 raw threads and +0.4..+1.5 GiB private. That is what blocks a new default: the exact Wasm-equivalent thread count peaks at
62 / 64 (section 10), so 2 more workers leave no margin, and the private ceiling is already over. **The profile stays at cap 2**; raise the
row in `kKnobs` once the thread margin is freed (#2650 follow-ups), then re-run this pair on `main`. Cold-cache wait is a one-off cost: warm
boots had 0.4 s of shader wait with 2 workers.

**Off-thread recovery journal (opt-in, `--recovery-journal-offthread` / `PG6_RECOVERY_JOURNAL_OFFTHREAD=1`).** The journal copies (~4.5% of the executor thread; in-thread tweaks only reached 4.2%) run on the existing GPU stall watcher thread, fed one item per live-pump batch (the batch bytes are kept until copied); no new thread. A recovery, a bind group rebuilt from its journaled packet and the stats wait for pending copies first (WARP test `test_device_loss_journal_offthread`). One 600 s menu-to-ingame pair, pack10, live executor, on b08b1965^ (main stops at the parity guard): executor 452.5 -> 428.9 ms/frame (-5.2%), heavy mean 533 -> 507 ms (-5.0%), thread peak 91 / 91, 18.1 s of copies moved off-thread, 391 fences waited 0.40 s. The candidate run was flagged HOST BUSY, so it stays out of `--browser-profile` until a quiet rerun confirms it.

**Recovery journal cap: owner decision pending.** The device-loss journal is the largest named host-private item (1.09-1.2 GiB of ~11 GiB
private at the GPU-local stop; `host_memory` `mimalloc_journal`). `--recovery-journal-cap-mb N` / `PG6_RECOVERY_JOURNAL_CAP_MB` (0 = off,
the default, so behaviour is unchanged) holds the journal to N MiB; a 256-384 MiB cap would save about 0.75 GiB. It is **not** in
`--browser-profile` and nothing sets it: whether the browser build should run with it is the owner's call.
- **What is kept first:** the creations (shaders, layouts, pipelines, bind groups, buffer / texture objects) are what a recovery cannot do
  without. Content (buffer pages, texture writes) shares the cap with them and goes first: the resources rewritten in 4+ frames, largest
  first (the title uploads them again anyway), then the incoming write's resource. Creations alone may exceed the cap, up to the normal
  budget; only past that is a recovery impossible, as without a cap.
- **What it costs:** every resource whose content was dropped is re-created **empty** by a recovery and stays unjournaled until destroyed,
  so a texture or buffer the title uploaded once and never rewrites (streamed textures, static geometry) is blank after a device loss
  until the title writes it again. The retained resources come back byte-exact (WARP test `test_device_loss_journal_cap`). Without a loss
  there is no visible difference; a loss with a tight cap shows up as missing content for the resources counted in `contents_lost`.
- **Boot report:** `native_executor.recovery_journal` = `{cap_mb, bytes, bytes_peak, dropped_bytes, evicted_resources, recoveries,
  recoveries_with_cap, contents_lost}`. `dropped_bytes` is the content evicted plus the writes refused for the budget / cap (a write to an
  already dropped resource is not counted again); `recoveries_with_cap` counts recoveries that ran with a cap in force, read it with
  `contents_lost` to see whether the cap cost anything. Not measured yet on a full boot: the saving above is the journal size, not a
  before / after of host private.

**How to measure.** Native `boot-report.json`:
- `host_memory.peak` / `host_memory.end`: `process.private`, `gpu.local_usage`, `threads.count` (stacks), mimalloc, named heaps;
  `host_memory.compile.max_in_flight` and per-burst deltas; `host_memory.guest_resources` and each `memory_timeline` sample's Dawn
  allocator numbers (#2642).
- `fault_record.kind == "browser_parity_limit"` with a `message` (`[browser-parity] HARD STOP: ...`) when the live stop ended the run;
  non-zero exit.
- `python tools/boot_summary.py <run dir>` prints `ended: FAULT browser_parity_limit` and the `BROWSER PARITY LIMIT EXCEEDED` banner;
  `run_native_boot.py` runs the guard on every report and exits 2 on a critical finding (`browser_parity_findings`,
  `browser_parity_failed` in the report) (#2602, #2632). `--compare` and `run_history.py` show the same fields across runs.

**Players:** a play build from before #2633 has no live stop and still runs past the ceilings (3,437-3,570 presents in 300 s). A build
of current `main` stops at the first ceiling it crosses; `-Prebuilt` prints the commit it was built from.
