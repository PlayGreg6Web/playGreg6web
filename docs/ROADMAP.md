# PlayGreg6Web Roadmap

Single source of truth for project milestones, verified visual checkpoints, and active priorities.
Read [AGENTS.md](../AGENTS.md) before opening any PR.

> [!IMPORTANT]
> **Current Rule: Correctness & Real Pixels First.**
> **Speculative micro-optimization waves (`web/workers/`, `runtime/gpu/`, `shaders/ir_opt/`) are FROZEN** until **Phase 1** (first visible 3D world pixels) is checked off and visually verified. Do not open PRs for unmeasured perf tweaks, mini-fixes, or multi-pass mega-PRs.

---

## Verified Visual Checkpoints (Source of Truth)

Progress is measured by **actual rendered screenshots in the emulator on a fresh/delta shader pack**, never by `0 GPU errors`, draw counts, or `liveTextures` heuristics.

| Checkpoint | Native Dawn (`play_native.ps1`) | Browser Wasm64 (`play_local.ps1`) | Notes |
|---|---|---|---|
| **1. Splash / Boot** | Working | Working | Clean boot to first present |
| **2. Legal / License Text** | Working (pre-regression) | Working | Clean text on a fresh pack in Chrome on 2026-12-21 (`#3448`); earlier black fills were fixed by `#3383` |
| **3. Loading & Intro Video (Bink2)** | Working (~55–60 FPS) | Working (30 FPS) | Chrome plays the intro at the movie's 30 FPS with no RGB static on 2026-12-21 (`#3417`) |
| **4. Interactive Main Menu** | Needs fresh visual capture | Not yet verified clean | Must pass visual check without blue bar / missing art |
| **5. First Visible 3D World Frame** | **BLOCKED (0% depth / black)** | **BLOCKED** | Native reaches 3D phase in 45 s (when `#2633` cap is bypassed), draws 220–320 draws/frame, outputs pure black |
| **6. Sustained 30 FPS Playable World** | ~3 FPS (280–350 ms/frame) | Not yet reached | Blocked on Phase 1–3 |

---

## Phase 0: Stabilize, Fix Verified Regressions & Enforce Visual Gates

Fix the concrete regressions already root-caused in code before doing anything else.

- [x] **S1** Fix Emscripten `Module.arguments` stripping so `?gpuBudgetMb=` and adaptive texture budgets reach `runtime/guest/boot.cpp` (#3375) `DONE`
- [x] **S2** Fix `#3286` `binding_pack_ro_hoist` / `ro_opt` clobbering `#3129` `ro_pack_direct` (`pg6_ro_direct_*` bit-31 dispatch) and `oneshot_loop_opt` treating WGSL `discard;` as a loop exit (`shaders/src/rdna2_to_wgsl/wgsl_emit.rs`, `shaders/src/ir_opt/oneshot_loop_opt.rs`) (already fixed by #3384; regression tests confirmed, #3449) `DONE`
- [x] **S3** Fix black/clipped UI text regressions: `A8_UNORM` SRV swizzle double-mapping, missing `swizzle` view cache key, `'texture-component-swizzle'` & `'dual-source-blending'` feature guards, `wgpu_pass_copy_hoist` leaking `scissorRect`/`viewport`/`stencilReference`/`blendConstant` across merged passes, and deferred clear / lazy twin first-use sync (`runtime/gpu/state_bridge.cpp`, `web/workers/`) (verified clean in Chrome, #3448) `DONE`
- [x] **S4** Add `--no-ir-opt` / `--ir-opt-disable` CLI flags and release-mode WGSL round-trip parse validation (before packing, including `wgsl_minify`) so shader regressions can be bisected in minutes (`shaders/`; `build_shader_pack.ps1 -NoIrOpt` / `-IrOptDisable` / `-StrictWgsl`, #3437) `DONE`
- [x] **S5** Wire golden 5-checkpoint visual diff verification (`tools/visual_frame_audit.py`) and remove fake `FIRST_VISIBLE_FRAME` fallback / `liveTextures >= 2000` world-entry heuristics (`tools/luma_sampler.py`, `web/workers/wgpu_present_surface.js`) (`tools/golden_checkpoints.py`, #3436) `DONE`

---

## Phase 1: First Real 3D World Pixels (Native Dawn First)

Native Dawn (`play_native.ps1`) shares 100% of `shaders/`, `runtime/os/`, `runtime/guest/`, `runtime/gpu/`, and Dawn/Tint, and boots to the 3D phase in **45 s** with 60 FPS Bink2. Get real 3D pixels working here first.

- [x] **N1** Demote `#2633` (`runtime/guest/browser_parity_limit.h`) on native boots from an unconditional hard-kill at 52 s to a report metric / `--browser-profile` opt-in so native can reach and inspect the 3D phase `DONE`
- [ ] **N2** Fix Visibility Pass `NO COVERAGE` / pure-black 3D frames: wire `@builtin(instance_index)` and scalar user-SGPR `root_constants` into Visibility VS (`0x96ad4e188e3b83cd`) and verify non-zero depth + visible 3D pixels on Native
- [ ] **N3** Fix or cleanly resolve GPU-hang compute shader (`0x1d5ef96dc60f41ea`) and diagnose the bottom blue-bar artifact (`--dump-targets-at` / `--show-target`)
- [ ] **N4** Address the top `dynamic_offset_unbounded` bindless read blockers affecting visible 3D world materials/lighting (architectural runtime indirection rather than growing `origin_lattice.rs`)

---

## Phase 2: Fast Shader Iteration, Browser Memory (<20 GB) & Bink2 Unblock

Once Phase 1 renders real 3D world pixels on Native, bring clean 3D rendering to Chrome without OOM crashes or 50-minute rebuilds.

- [x] **B1** Content-addressed per-shader disk cache (`work/shader_cache/`) + key `.prewarm.pg6w` by RDNA2 `code_identity` instead of exact WGSL bytes (cut full pack rebuilds from ~50 min to ~30 s and stop prewarm invalidation) (#3416, #3421) `DONE`
- [ ] **B2** Cut GPU process RAM from 18–25 GB to <6 GB via true idle-LRU eviction of drawn Dawn pipelines (`web/workers/pipeline_memory_budget.js`)
- [ ] **B3** Cut Renderer RAM from 21–37 GB to <14 GB: replace monolithic 206 MB `.reflect.json` with ranged binary per-stage reflection (+ zstd WGPK v2 entries), replace 1:1 4 KiB buffer `shadow_chunks_` with 8-byte page hashes, and drive device-loss recovery from C++ instead of the JS replay log
- [x] **B4** Unblock Browser Bink2: add a dev `--host-dll bink2scarlett.dll` skip mode for fast iteration, compile `bink2scarlett` at `-O3` (and decide on offline `.bk2` -> WebCodecs path for 60 FPS browser video) (`bink_skip` + `-O3` in #3419; Chrome plays at 30 FPS, WebCodecs path not needed, #3417) `DONE`

---

## Phase 3: Simplified GPU Bridge & Sustained 30 FPS (M6)

Only start after clean, crash-free 3D world frames render in both Native and Chrome.

- [ ] **P1** Eliminate C++ packet/pass explosion at the source: compile desktop-limit (`32/32`) shader variants to drop most `ro_pack` splits, batch indirect clamps into 1 mega-dispatch per command list, and hoist copies in C++ instead of gluing passes back together in JS
- [ ] **P2** Collapse `web/workers/` from 17 stacked monkey-patch layers into a thin, stateless encoder (or evaluate Emscripten `emdawnwebgpu` for the hot encoding loop)
- [ ] **P3** Optimize the measured top Native/Browser 3D GPU & CPU hotspots (guided strictly by `--gpu-time-per-dispatch` / real frame profiles) toward sustained **30 FPS** + IndexedDB `/userdata` save persistence

---

## Phase 4: Completed Foundations (M0–M4)

- [x] **F1** Core repo, CI guardrails (no game files, Rust/C++/Python/JS tests), COOP/COEP + HTTP `206` Range server (`server/serve_local.py`) `DONE`
- [x] **F2** Static PE64 / RPF9 inspection (`recomp/`, `tools/`), x86-64 -> LLVM IR -> Wasm64 + native x86-64 lifter, Xbox GDK / Win32 OS shims (`runtime/os/`) `DONE`
- [x] **F3** Shared `d3d12_xs` -> WebGPU/Dawn command bridge (`runtime/gpu/`), RDNA2 -> WGSL translator (`shaders/`), Native Dawn executor (`play_native.ps1`), audio ring, and `InputBridge` `DONE`
- [x] **F4** Real game executable boots live in Chrome Wasm64 and Native Dawn through splash, audio, and Start/Setup screens `DONE`
