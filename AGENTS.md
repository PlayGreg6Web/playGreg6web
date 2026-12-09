# Agent & Contributor Rules

This is the single rulebook for all humans and AI agents working on `playgta6web`.
Start by reading [docs/ROADMAP.md](./docs/ROADMAP.md) for the current milestone, ordered phases, and frozen areas.

---

## 1. Hard Rules (Non-Negotiable)
- **Zero copyrighted game files or game source code in git, issues, or PRs.** Never commit, paste, or upload game binaries, keys, `.rpf`/`.xvd`/`.xvc`/`.ttpf`/`.awc` archives, extracted assets, decrypted dumps, generated game shaders/IR, or local host paths. User-supplied game data and generated outputs stay strictly in gitignored `local-data/` and `work/` referenced via `.env`.
- **Respect [docs/HARD_STOPS.md](./docs/HARD_STOPS.md).** Never implement store, licence, entitlement, attestation, or sign-in stubs marked as owner decisions.
- **Read the code directly — do not invent or bloat docs.** Keep `README.md` small and clean. Do not add new summary/status markdown files; update [docs/ROADMAP.md](./docs/ROADMAP.md) when a milestone changes.
- **100% lossless quality & cross-GPU compatibility.** Never downgrade visual/audio fidelity (no mip capping, no resolution downscaling, no lossy shortcuts) and never introduce vendor-only hard requirements (standard WebGPU/Dawn across NVIDIA, AMD, Intel, Apple Silicon, and WARP; optional features must always check `device.features.has(...)` with an exact fallback).

---

## 2. PR Policy & Real-Emulator Proof (Read Carefully)
- **No auto-merge by agents.** Agents must **never** enable auto-merge or merge PRs on their own. Open the PR cleanly and let a human review and merge it.
- **No "never stall / auto-continue" busywork.** Do **not** invent unrequested tasks, speculative optimization waves, or tiny mini-fix PRs just to keep moving. Work strictly from the active phase in [docs/ROADMAP.md](./docs/ROADMAP.md) or an explicit user request.
- **One complete problem per PR — coordinate, claim & stack (no micro-PR spam).**
  - **Check & claim first:** Before writing code, run `gh pr list --state open` and `gh issue list --state open`. Never duplicate a problem that already has an open PR. If your [docs/ROADMAP.md](./docs/ROADMAP.md) item has no tracking issue yet, open one first (using the PM-friendly issue template) and comment `Claiming #<id>` before starting.
  - **Keep coupled fixes in ONE PR:** Do not split one roadmap milestone into 5–10 tiny PRs (e.g., separate 50-line PRs for two halves of the same bug or a debug flag). If you already have an open PR for an issue/milestone, push follow-up fixes for that same issue into the **existing PR branch** instead of opening a second PR.
  - **Stack cleanly instead of conflicting off old `main`:** If you finish one milestone and move to the next dependent milestone before a human merges your first PR, **stack** the new PR directly on top of your open PR branch (`--base <prev-branch>`, clearly noting `Stacked on #<pr>`) so reviewers get a clean, linear, conflict-free sequence of complete milestone PRs instead of a pile of conflicting branches off old `main`.
- **Human / Product-Manager-Friendly PRs & Issues (Mandatory):**
  Humans review and merge every PR. Put a **Plain-English Summary** right at the top of every PR and Issue (zero jargon — what a player/user saw, what changed, why it matters, a **"Safe to Merge?"** decision table, and a **Before vs. After Visual Proof** table), and tuck engineer-level details (file paths, root cause, test logs) inside a collapsible `<details><summary>Technical Details (For Engineers)</summary>` block below.
  - **Screenshots for Ready visual/emulator PRs:** Include real before/after emulator screenshots in the PR's Visual Proof section (attached via GitHub UI drag-and-drop `user-attachments` — **never commit PNG/JPG files into git**; CLI agents must include the checkpoint table + saved screenshot filenames and deliver the screenshots to the human reviewer).
- **Mandatory real-emulator proof before opening a Ready PR:**
  Every PR touching `shaders/`, `runtime/`, `recomp/`, or `web/` rendering/execution paths must clearly state:
  1. **Plain-English Summary & Safe-to-Merge Card:** Non-technical explanation of the bug, fix, risk level, and merge verdict.
  2. **Visual Proof & Emulator Verification (No Regressions + Real Progress):** Tested in the real emulator (`.\tools\play_native.ps1` or `.\tools\play_local.ps1`, using a fresh or delta shader pack whenever `shaders/` changed), confirming visual checkpoints did **not** regress and showing concrete before/after progress with screenshots.
  3. **Technical Details (collapsible):** Roadmap item from [docs/ROADMAP.md](./docs/ROADMAP.md), root cause, what changed, and automated check results.
  - **If you cannot run the real emulator** (e.g., no local game files on your machine), you **must** open the PR as a **`DRAFT`** explicitly marked `UNVERIFIED IN EMULATOR` — never as a ready-to-merge PR.
- **No unmeasured perf PRs.** While Phase 1 (first visible 3D world pixels) is open, speculative performance micro-optimizations are **frozen**. Once unlocked, any perf PR requires a real boot profile proving the hotspot plus before/after boot measurements and visual regression checks.

---

## 3. Architecture & Code Hygiene
- **File-size ratchet (`tools/file_line_budgets.json`):** New production files `<= 1,500` lines; new test files `<= 2,500` lines. Never grow budgeted legacy monoliths over their recorded limit (checked by `tests/test_file_budgets.py`); extract cohesive, single-purpose modules and run `python tools/check_file_budgets.py --update-ratchet`.
- **Browser Worker + Node dual compatibility (`web/workers/*.js`):** Worker modules must work in classic Web Workers (`importScripts` + `globalThis.PlayGta6*`), Node CommonJS (`module.exports`/`require`), and browser tests.
- **Hot paths & bounded caches:** Avoid `JSON.stringify`, `Object.keys`/`Object.entries`, per-draw heap allocations, and unbounded caches on per-frame/per-draw paths; always bound LRU caches and clean up on destroy/device-lost.
- **Correctness contracts:**
  - **Lifter (`recomp/`):** Preserve `%state` store-backs (`recomp/src/lift/`) and run host-differential tests on instruction-lowering changes.
  - **Shaders (`shaders/`):** Every pass must preserve Naga validation, WGSL round-trip parsing, and edge-case bit-exactness (`NaN`, `-0.0`, `INT_MIN`, `discard;`, divergent flow). Never ship post-validation unverified WGSL mutations.
  - **C++ / Dawn (`runtime/`):** Keep Linux `C++ Runtime ABI Tests` and Windows `Native Executor Build (Dawn)` green.

---

## 4. Local Setup, Branching & Verification
- **Local environment:** Run `python tools/local_env.py --check`. Set a user's game folder into gitignored `.env` via `python tools/local_env.py --set-game "<path>"`. How to run locally: [docs/PLAY_LOCALLY.md](./docs/PLAY_LOCALLY.md).
- **Branches:** Always branch off `main` as `<track>/<slug>` (e.g. `shaders/fix-ro-hoist`, `gpu/fix-swizzle`, `web/fix-pass-hoist`). Keep commits scoped and clean.
- **Required local checks before opening a PR:**
  - `cargo test --workspace`
  - `python -m unittest discover -s tests -v`
  - `node --check` on modified JS files and `node --test tests/*.mjs`
  - `ctest` on `runtime/` if CMake is installed
  - `git status` confirming zero game files, dumps, or `.env` are staged
- **Coordination:** Post sanitized findings (counts, hashes, file/line root causes, visual checkpoint results — never game data or local paths) on the active Phase issue for that work.

---

## 5. Folder Map
- `recomp/` — Rust static `x86-64 -> LLVM IR -> Wasm64 / native x86-64` recompiler.
- `runtime/` — C++20 runtime: shared ABI (`runtime/abi/playgta6_abi.h`), Xbox/Win32 OS shims (`runtime/os/`), guest boot (`runtime/guest/`), and `d3d12_xs -> WebGPU/Dawn` bridge (`runtime/gpu/`).
- `shaders/` — Rust offline `RDNA2 -> IR -> WGSL` translator and packer.
- `web/` — Browser frontend (`index.html`, `loader.js`), WebGPU/IO/Audio workers (`web/workers/`), and `web/input/`.
- `server/` — Local COOP/COEP + HTTP `206` Range server (`server/serve_local.py`).
- `tools/` — Build, boot, shader-pack, and visual/telemetry diagnostic scripts.
- `docs/` — [ROADMAP.md](./docs/ROADMAP.md), [HARD_STOPS.md](./docs/HARD_STOPS.md), [PLAY_LOCALLY.md](./docs/PLAY_LOCALLY.md), [WHEN_IT_CRASHES.md](./docs/WHEN_IT_CRASHES.md), and [imports_required.md](./docs/imports_required.md).
- `tests/` — Automated unit and integration tests.
