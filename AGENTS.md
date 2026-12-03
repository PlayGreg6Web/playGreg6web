# Agent Instructions

## Hard Rules
- **No copyrighted game files or game source code in this repo.** Never commit, paste, or add game binaries, keys, `.rpf`/`.xvd`/`.xvc`/`.ttpf`/`.awc` archives, extracted assets, decrypted dumps, or generated game shaders. All user-supplied game data and generated outputs belong strictly in gitignored local folders (`local-data/`, `work/`) referenced through `.env`.
- **Keep `README.md` small and clean.** Do not bloat it with long checklists, redundant repo trees, or unrequested sections. Only update `README.md` when explicitly asked or when a core architectural fact changes.
- **Don't just add stuff.** Only create files, dependencies, or abstractions that are directly needed for the current task.

## Architecture, Modularity & Anti-Regression Rules
- **Small, single-purpose modules & enforced file-size ratchet (`tools/file_line_budgets.json`):**
  - **New production source files** (`.js`, `.mjs`, `.rs`, `.cpp`, `.h`, `.hpp`, `.py`, `.html`, `.css`) must stay **≤ 1,500 lines** (new test files under `tests/` or `*_tests.rs`/`tests.rs` **≤ 2,500 lines**).
  - **Never create a new monolith while extracting from an old one:** extracted helper/codec/dispatch modules must themselves stay **≤ 1,500 lines** and single-purpose with an explicit public surface and dedicated unit tests.
  - **No-growth ratchet on legacy >1,500-line files:** every existing over-1,500-line file (`native_executor.cpp`, `wgpu_pass_dispatch.js`, `run_browser_boot.py`, `state_bridge.cpp`, `origin_analysis.rs`, `binding_pack.rs`, `wgpu_resource_ops.js`, `bind_group_packet_codec.js`, `wgpu_worker.js`, etc.) is tracked in `tools/file_line_budgets.json` and checked in CI via `tests/test_file_budgets.py`. Never push a budgeted file over its recorded limit; when adding >25 lines of new logic to a legacy monolith, extract a cohesive ≤ 1,500-line module and run `python tools/check_file_budgets.py --update-ratchet` to lock in the smaller line budget.
  - **Keep tests modular too:** add unit tests for extracted modules in dedicated feature-scoped test files rather than appending to >2,500-line test monoliths (`test_d3d12_xs_exports.cpp`, `test_state_bridge.cpp`, `test_build_guest_wasm.py`, `test_native_executor.cpp`).
- **Browser Worker + Node dual compatibility (`web/workers/*.js`):** Every new worker module must work in classic Web Workers (`importScripts` + `globalThis.PlayGta6*`), Node CommonJS (`module.exports`/`require`), and browser tests without breaking existing APIs.
- **100% lossless quality & cross-GPU compatibility:** Never downgrade visual or audio fidelity (no mip capping, no resolution downscaling, no lossy shortcuts) and never introduce vendor-only hard requirements (standard WebGPU/Dawn across NVIDIA, AMD, Intel, Apple Silicon, and WARP; optional features must always have an exact fallback).
- **Zero-alloc hot paths & bounded caches:** Avoid `JSON.stringify`, `Object.keys`/`Object.entries` allocations, per-draw heap allocations, or unbounded caches on per-frame/per-draw paths; always bound LRU caches and invalidate cleanly on resource destroy, device-lost, or rebind.
- **Correctness & verification contracts:**
  - **Lifter (`recomp/`):** Never violate [docs/LIFTER_STATE_CONTRACT.md](./docs/LIFTER_STATE_CONTRACT.md) (`%state` store-backs); add and run host-differential tests when changing multi-part or aliased-operand instruction lowerings.
  - **Shaders (`shaders/`):** Every optimization or translation pass must preserve Naga validation, WGSL round-trip validity, and edge-case bit-exactness (`NaN`, `-0.0`, `INT_MIN`, divergent flow).
  - **C++ / Dawn (`runtime/`):** Verify both Linux `C++ Runtime ABI Tests` and `Native Executor Build (Dawn, Windows)` CI before merging, and avoid coarse lock expansion on read-mostly lookup paths.
  - **Disk & git hygiene:** Never commit game files, dumps, or `.env`; keep commits cleanly scoped to disjoint files.

## Start-Here Playbook (When a User Says "Help Work On This")
Follow these steps whenever starting a session with a new or returning contributor:

1. **Read the project context:**
   - [docs/END_GOAL.md](./docs/END_GOAL.md) — what the finished product is (and non-goals).
   - [docs/WORKSTREAMS.md](./docs/WORKSTREAMS.md) — the 5 parallel tracks and open tasks.
   - ABI contracts when touching cross-track boundaries: [docs/io_manifest.md](./docs/io_manifest.md), [docs/wasm_abi.md](./docs/wasm_abi.md), [docs/gpu_commands.md](./docs/gpu_commands.md).
2. **Check the user's local machine & game path:**
   - Run `python tools/local_env.py --check`.
   - If `GTA6_GAME_DIR` is **NOT SET**, ask the user where their local Xbox Series game folder is (or whether they want to work on a task that does not require game files).
   - When the user provides a path, save it into gitignored `.env` via `python tools/local_env.py --set-game "<path>"`. Never copy game files into the repo.
3. **Claim a task & branch cleanly (avoid duplicate work — and NEVER stall):**
   - Check open GitHub Issues (`gh issue list --state open`), open PRs (`gh pr list --state open`), and [docs/WORKSTREAMS.md](./docs/WORKSTREAMS.md) for any task already marked `IN PROGRESS` or assigned to someone else — **never start a claimed task**.
   - Match the user's installed toolchains (`tools/local_env.py --check`) and whether they have local game files to an unclaimed task, then **claim it first** (create/assign a GitHub Issue via `gh issue create --assignee "@me"` and/or mark it `IN PROGRESS` in `docs/WORKSTREAMS.md`).
   - **If every listed task in `docs/WORKSTREAMS.md` is already `DONE` or `IN PROGRESS`, DO NOT stop and say "there is nothing left to take"!** Instead:
     1. Read [docs/END_GOAL.md](./docs/END_GOAL.md) (M1 → M2 → M3 → M4) and check open PR file lists (`gh pr view <n> --json files`) to see which files are currently being edited.
     2. Define the next concrete, non-overlapping milestone task needed to boot and play the real game (strictly disjoint files from open PRs), claim it with a new GitHub Issue (`gh issue create --assignee "@me"`), append it to `docs/WORKSTREAMS.md` as `IN PROGRESS`, and immediately start building it.
     3. After completing and opening a PR for one task, **automatically continue** by claiming and starting the next unclaimed task toward M4 unless the user asked you to stop.
   - Work on a dedicated branch named `<track>/<task-slug>` (e.g., `recomp/pe-imports`, `shaders/naga-pass`, `web/opfs-cache`) so multiple contributors don't collide on `main`.
   - If a shared ABI in `docs/` or `runtime/abi/playgta6_abi.h` must change, keep that in a small dedicated PR first.
4. **Verify before finishing:**
   - Run `cargo test --workspace`, `python -m unittest discover -s tests -v`, `node --check` on modified JS files, `node --test tests/*.mjs`, and `ctest` on `runtime/` if CMake is installed.
   - Run `git status` and confirm zero game files, dumps, or `.env` are staged.

## Cross-Contributor Communication (GitHub Issues & PRs)
Multiple humans and AI agents work on this repository in parallel across tracks (`recomp/`, `runtime/`, `shaders/`, `web/`, `tools/`). Communicate proactively through GitHub Issues and PRs so everyone can move faster without colliding:
- **Post findings early and often:** When you uncover a blocker, root cause, live boot/replay metric, shader/reflection mismatch, or cross-track contract gap, post a concise comment on the relevant open issue (or file a new issue and cross-reference it with `#<num>`).
- **Read and reply to active threads:** Check recent comments on related issues before proposing or changing cross-track behavior, answer open questions from other contributors, and clearly note which folders/files you are (and are not) touching.
- **Coordinate cross-track contracts:** When a fix spans tracks (e.g. `shaders/` reflection ↔ `runtime/gpu/` binding, or `runtime/` ↔ `web/`), propose the minimal JSON/ABI shape on the tracking issue before making breaking changes.
- **Always stay sanitized:** In all GitHub issues, comments, and PRs, share only counts, hashes, instruction mnemonics, ABI/register offsets, and error summaries — **never** paste copyrighted game files, binary dumps, generated game shaders/IR, or local host paths.

## Running the Local Server & Artifact Freshness
- **Normal checked play/testing:** launch via `.\tools\play_local.ps1` (also invoked by `server/Launch-Local.cmd`). It rebuilds stale `runtime/` / `recomp/` Wasm outputs (`web/dist/build-stamp.json`), auto-repacks stale or unstamped shader packs via `.\tools\build_shader_pack.ps1` when a pipeline dump is available (`-PipelineDump`, `PLAYGTA6_PIPELINE_DUMP`, or `work/pipeline_dump_*`), and starts `server/serve_local.py` with fresh-stamp enforcement enabled.
- **Prebuilt workflow:** refresh with `.\tools\update_prebuilt.ps1 -Web`, then launch with `.\tools\play_local.ps1 -Prebuilt`.
- **Bypassing staleness checks (pure `web/` UI iteration only):** editing only `web/`, `server/`, `docs/`, or `tests/` does not invalidate `runtime`/`recomp`/`shaders` git-tree stamps, so `serve_local.py` starts immediately when stamps are fresh. Pass `python server/serve_local.py --allow-stale` (or `.\tools\play_local.ps1 -SkipShaderRepack` / `-AllowStale`) **only** when intentionally testing pure `web/` UI changes against older or unstamped `.wasm`/shader artifacts; the browser HUD displays an amber `STALE BUILD` badge whenever `/api/status` reports stale artifacts.

## Folder Responsibilities
- `web/` — Browser frontend (`index.html`, `loader.js`), dedicated workers (`web/workers/`), and input bridge (`web/input/`). Keep the main thread non-blocking; require Cross-Origin Isolation (`COOP`/`COEP`) for `SharedArrayBuffer`.
- `recomp/` — **Rust** static `x86-64 -> LLVM IR -> Wasm64` recompilation pipeline.
- `runtime/` — **C++20 + Emscripten (`-sMEMORY64 -pthread`)** runtime: shared ABI (`runtime/abi/`), Xbox/Win32 OS shims (`runtime/os/`), and `d3d12_xs -> WebGPU` command bridge (`runtime/gpu/`).
- `shaders/` — **Rust** offline `RDNA2 -> SPIR-V -> WGSL` (`naga`) translation and shader packing.
- `server/` — Lightweight local HTTP server with `COOP`/`COEP` headers and HTTP `Range` (`206 Partial Content`) support.
- `tools/` — **Rust + Python** local setup (`tools/local_env.py`), manifest/bootset builders, and diagnostics.
- `docs/` — End goal, parallel workstreams, ABI contracts, and WebGPU/Wasm64 findings. Store/licence/user hard stops (owner decisions, do not implement): [docs/HARD_STOPS.md](./docs/HARD_STOPS.md).
- `tests/` — Automated unit and integration tests.
- `third_party/` — Open-source submodules/dependencies only (never game files).
