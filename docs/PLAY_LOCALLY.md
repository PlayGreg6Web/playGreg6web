# Play locally

## Quick start: play natively (Windows)

**One-time setup.** Set three user environment variables (System Properties > Environment Variables, or `setx`), then
open a **new** PowerShell window so they are picked up:

| Variable | Value |
|---|---|
| `PLAYGTA6_EXE` | full path to your game `.exe` |
| `GTA6_GAME_DIR` | your game package directory |
| `PLAYGTA6_NATIVE_SHADER_PACK` | full path to the standard `*.wgsl.pack` shader pack |

**Play.** From the repo folder, in PowerShell:

```powershell
.\tools\play_native.ps1 -Update
```

`-Update` first fast-forwards the checkout to the latest `main` (it never discards local changes), then builds what is
stale and opens the game window. Add `-FreshSetup` to see the setup screens again (uses an empty save dir).
`.\tools\play_native.ps1 -Help` prints a short summary of the switches.

If it stops or crashes, see [WHEN_IT_CRASHES.md](WHEN_IT_CRASHES.md) for where the report is and what to send.
Every runtime flag, environment variable and script switch (what it does, default, ceiling, whether `--browser-profile` sets it) is listed in [FLAGS.md](FLAGS.md).

**Play without compiling (prebuilt).** `tools\update_prebuilt.ps1` builds once into a folder (default
`%LOCALAPPDATA%\playgta6\prebuilt` or `<PLAYGTA6_DATA_ROOT>\prebuilt`, or `-Dir` / `PLAYGTA6_PREBUILT_DIR`) into a temp dir and swaps it in only when the
build succeeded, so your playable copy is never broken; it records the source commit in `prebuilt.json`. Before the swap (native) it runs a ~75 s headless smoke boot from the new copy (`--live-executor`, menu-flow, no window) and swaps only if it reached presents > 0 and ended without a fault or on a known hard stop (`tools/prebuilt_smoke.py`); otherwise the old copy stays, the new build is left as `<dir>.new` and the stop line and run dir are printed (exit 3). `-SkipSmoke` opts out; `-DryRun` prints the plan. The browser build has no headless smoke boot (its build-only check is the gate).

**Browser: play headed.** The browser runners default to a headless Chrome (`--headless=new`) for CI-style runs, but with the real game that is
much slower to start than a headed window: on the same machine the headed build was presenting ~40 s after launch, while headless needed ~90 s between
"userdata restored" and "runtime initialized" (the 2 x ~470 MB guest modules) and most 150 s headless runs never got there. Workers, cross-origin
isolation and WebGPU (the NVIDIA adapter) are identical in both, and neither the background-throttling / occlusion / EcoQoS switches nor GPU
rasterization / uncapped frame-rate switches changed it (tried via `PLAYGTA6_CHROME_ARGS`, extra Chrome switches for such experiments). So for real
boots use `play_local.ps1` (headed), not `--headless`. The runner kills the whole Chrome tree on exit (Job Object), so a finished or interrupted run leaves no browser behind.

**Patched Dawn (recommended; the default when it can be built).** The native prebuilt uses the patched Dawn (`third_party/dawn/*.patch`; in a
3 x 600 s A/B heavy frames were ~18% faster and the executor ~22%, #2523) whenever the Windows SDK 10.0.26100 or newer is available: a system
install, a folder made by `python tools/fetch_winsdk_nuget.py <dir>` (point `PLAYGTA6_WINSDK_DIR=<dir>/sdk` at it; the default folder
`%LOCALAPPDATA%\playgta6\winsdk-26100` is found without that), and `update_prebuilt.ps1` offers to download it (~2.5 GB) when it is missing
(`-FetchWinSdk` skips the question). If no SDK is found and none is fetched, it logs `WARNING: building STOCK Dawn ...` with the reason and
builds the stock Dawn instead; `-StockDawn` picks stock on purpose. The first patched build compiles Dawn once (long; cached under
`%LOCALAPPDATA%\playgta6\cache\dawn`). An explicit `-DPLAYGTA6_DAWN_PATCHED=ON/OFF` in `PLAYGTA6_CMAKE_ARGS` is respected. The choice is recorded
as `dawn` (`patched`, `patches`, `dawn_commit`, SDK version/source, reason) in `prebuilt.json` and in the `build-info.json` beside the exe, and
`play_native.ps1 -Prebuilt` prints it (`[prebuilt] Dawn: patched (...)`). One caveat: that A/B saw one recovered GPU hang on the patched side
(stock 0 of 3), most likely the data-dependent long-submit class the submit caps address (#2639). To compare, build the other flavour into a
second folder (`.\tools\update_prebuilt.ps1 -StockDawn -Dir H:\pg6-stock`) and play both via `PLAYGTA6_PREBUILT_DIR`, or A/B them with
`tools/boot_ab.py`. Default developer builds and CI are unchanged: stock Dawn, the patched one stays opt-in via `-DPLAYGTA6_DAWN_PATCHED=ON`.

Then
`.\tools\play_native.ps1 -Prebuilt` starts it with `-TrustBuild` semantics (never builds) and prints the build's commit and
how many commits it is behind `origin/main`. If commits since then touched `runtime/`, `recomp/`, `shaders/` or the boot harness, it also prints one "Prebuilt is N runtime commits behind" line plus the 3 newest subjects (`tools/prebuilt_stale.py`; informational only, never blocks or rebuilds). To use another folder: `$env:PLAYGTA6_PREBUILT_DIR = "D:\pg6-play"`.

**Skipping shaders that hang the GPU.** `-SafeSkips` skips the known hang shader `0x1d5ef96dc60f41ea` (until the translator fix #2435
lands); `-SkipShader h1,h2` adds your own (each becomes a `--skip-shader`), and `-ExtraArgs` passes any other
`playgta6_boot` option through:

```powershell
.\tools\play_native.ps1 -Prebuilt -ShaderPack <pack> -SafeSkips
```

**A prebuilt is read-only for the runners.** Runs from a prebuilt (any directory holding `prebuilt.json`, native or web) go to
`%LOCALAPPDATA%\playgta6
uns\<prebuilt-name>\<run>\` (else the sibling `<dir>-runs`); `-DryRun` and the run print that path. Nothing is created inside
the prebuilt: no `runs/`, no `.build.lock` (it lives next to the runs), no `.playgta6-build-dir` marker. An explicit `--runs-dir` inside a prebuilt is an
error, and `lift_cache.clear_program`, `clean_build_dirs` and its `remove_tree` refuse any target inside a prebuilt (`tools/prebuilt_guard.py`), so a
"delete program/" cleanup can never empty it. `tools/run_history.py` finds both the new location and legacy runs inside a prebuilt.

**Controls** (full table and `keymap.ini` details further down):

| Key | Action |
|---|---|
| Enter / Space | A |
| Backspace | B |
| Arrow keys | D-pad |
| W A S D | Left stick |
| I J K L | Right stick |
| R / F | X / Y |
| Q / E | LB / RB |
| Z / C | LT / RT |
| Tab / Esc | View / Menu |
| F11 / Alt+Enter | Toggle borderless fullscreen |
| F12 | Save a screenshot (PNG) to `%LOCALAPPDATA%\playgta6\screenshots` |
| F8 | Release / re-capture the mouse-look cursor |
| F3 | Stats overlay on / off (fps, frame-time graph, present mode, draws, GPU ms, audio underruns, fault text); `--overlay` starts with it on |
| Ctrl+F7 / F8 / F9 / F10 | `--show-target` only: next mip / next layer / previous target / next target |

Window focus loss releases every key, button, stick and the pad too (and stops rumble), so nothing sticks; F-key hotkeys are consumed by the window and never reach the game. Real input is never mixed with `--input-script`: the script drives first, then host input takes over for good (see `--host-input` below). The most recently active XInput pad (any button, trigger or stick past the deadzone) drives the single local user and switches on activity, so a second controller or a pad that reconnects in another slot just works; empty slots are re-scanned about once a second. No extra users or sign-in.

These window hotkeys live in one table (`runtime/os/window_hotkeys.h`) and are rebindable in `keymap.ini` `[hotkeys]`
(see "Rebinding keys"); `play_native.ps1 -Help` lists them. Esc stays the pad Menu button.

Rebind anything in `%LOCALAPPDATA%\playgta6\keymap.ini` (written on first run; see "Rebinding keys" below), or point at
another file with `-Keymap <file>`.

**Mouse look** (off by default): set `look = on` under `[mouse]` in `keymap.ini`. The window then captures the cursor
(Raw Input, hidden and clipped) and the mouse drives the right stick. **F8** (`release_key`) releases or re-captures it
by hand; a click in the window re-captures. Focus loss releases it automatically. Details in "Rebinding keys" below.
The active XInput pad also gets the game's rumble.

**Overlay:** F3 draws a small box top-left (fps and frame time, a graph of the last 120 frames, present mode, draws per frame, GPU ms when the adapter has timestamps, live-audio underruns). When the guest stops on a fault the box also shows the reason, so it is readable in fullscreen where the title bar is not. It is drawn after the game's frame is copied for `--live-digest` and screenshots, so those never contain it.

**Present interval (60 vs 30 fps in menus):** the title presents with sync interval 2 in menus (30 Hz on the console) and sets
SetFrameIntervalX(33333 us, period 3). By default (`--present-interval min1`) the runtime only enforces a 1-vblank (16.7 ms) minimum
gap between presents in title-driven mode, so menus run at about 60 fps, faster than the console. `-ConsoleTiming` (`--present-interval honor`)
waits interval x vblank between presents, so those menus run at 30 fps like the console. Gameplay at interval 1 is the same in both.
The active mode shows in the window title (`interval honor|min1`), the overlay (`HONOR` after the present mode) and the boot report
(`present_pacing.present_interval`).

**Screenshots:** F12 saves the presented frame as a PNG; `--screenshot-at N,N,...` does it at chosen present indices (frame numbers, not milliseconds; see `present_pacing.presents` in the boot report) in scripted runs, into `--screenshot-dir` (`tools/run_native_boot.py` defaults it to `<run>/screenshots`; otherwise the folder above). The report's `screenshots_unreached` counts indices the run never got to.

**Saves tools:** `python tools/saves.py list|export|import` lists native saves or moves them as a zip (format in
[SAVE_ZIP_FORMAT.md](SAVE_ZIP_FORMAT.md)); it reads `%LOCALAPPDATA%\playgta6\saves` by default (older builds used `...\playgta6web\saves`;
`saves.py migrate --from <old> --to <new>` copies them over). The runtime itself falls back to the older folder for a run when the new one has no saves for the title yet (it prints the `migrate` command; nothing is moved; `--save-dir` always wins). `python tools/disk_report.py` is a read-only report of what `pg6*` dirs and `work/` use
(it never deletes).

**Useful switches:** `-PresentMode auto|fifo|mailbox|immediate`, `-MaxFps N` (cap the window present rate, 0 = off),
`-ConsoleTiming` (honor the title's present sync interval, `--present-interval honor`), `-Record` (save your real input to `%LOCALAPPDATA%\playgta6\recordings\`), `-Keymap <file>`, `-FreshSetup`, `-NoBuild`,
`-BcpackTables <file>` (your own BCPack table file, default env `PLAYGTA6_BCPACK_TABLES`; without it BCPack textures fail `E_NOTIMPL`, see `docs/BCPACK.md` "How to enable"),
`-DryRun`, `-Name <run name>`.

**Ray tracing** is wired in the runtime (residency, BVH helper, fault readback) but stays off until the translator
emits RT shaders ([RAYTRACING_DESIGN.md](RAYTRACING_DESIGN.md)).

**What to expect today.** Setup screens, loading, then the Bink videos. After about 110 s the game stops at the
device-ID owner decision (`XSystemGetAppSpecificDeviceId`, see [HARD_STOPS.md](HARD_STOPS.md)). The window stays open
on the last frame with the title `GUEST FAULT ...`, and the console prints the fault report. Close the window to exit.
Nothing past that point has been seen yet.

**Troubleshooting**
- Use **PowerShell**, not `cmd.exe` (the `.ps1` scripts and `$env:` variables do not work in cmd).
- "Pass -Exe and -GameDir": the variables are not visible; set them and open a new PowerShell window.
- Warning that the checkout is **detached** or **behind origin/main**: run with `-Update`.
- Browser build says **emsdk not found**: see Prerequisites below (clone emsdk into `work/emsdk`, `emsdk install 7.0.1`,
  `emsdk activate 7.0.1`). The native path does not need emsdk.
- `run directory ... already exists`: that run name was used before; drop `-Name` (a unique name is generated) or pick
  another.

## Moving the data to another drive (`PLAYGTA6_DATA_ROOT`)

Everything the tools and the runtime keep per user lives under `%LOCALAPPDATA%\playgta6` and can reach 100 GB. One variable
moves all of it: set `PLAYGTA6_DATA_ROOT` (or pass `-DataRoot <dir>` to `play_native.ps1` / `play_local.ps1` /
`update_prebuilt.ps1`, `--data-root <dir>` to `run_native_boot.py`, `build_native_boot.py` and `saves.py`) and each folder
below is used as `<root>\<same name>` instead of `%LOCALAPPDATA%\playgta6\<name>`. Unset, nothing changes.

| Folder under the root | What |
|---|---|
| `cache` (`objcache`, `objcache-lift`, `objcache-lift-shards`, `objcache-recomp`, `objcache-targets`, `native-exec`, `wasm_obj_cache`) | build caches, the largest part; `PLAYGTA6_CACHE_ROOT` ([BUILD_CACHING.md](BUILD_CACHING.md)) still wins over `<root>\cache` |
| `prebuilt`, `prebuilt-web`, `runs\<prebuilt name>` | `update_prebuilt.ps1` builds and the runs made from them |
| `saves`, `recordings`, `screenshots` | native saves, `-Record` files, F12 PNGs |
| `dawn-cache`, `pipeline-warm`, `winsdk-26100` | GPU shader/pipeline caches, the fetched Windows SDK |
| `keymap.ini`, `native_window.ini`, `boot.lock` | key bindings, remembered window state, the boot lock |
| `nb-<hash>` | short build dirs used for deep checkouts on Windows |

Any single override still wins over the root: `PLAYGTA6_OBJ_CACHE` / `--cache-dir`, `PLAYGTA6_LIFT_CACHE`,
`PLAYGTA6_RECOMP_CACHE`, `PLAYGTA6_PREBUILT_DIR`, `PLAYGTA6_PREBUILT_WEB_DIR`, `PLAYGTA6_SAVE_DIR` / `--save-dir`,
`PG6_BOOT_LOCK_DIR`, `--dawn-cache`, `--keymap`. A variable that still points at the old folder keeps using the old folder,
so unset it.

To move what already exists (close the game first):

```powershell
.\tools\move_data_root.ps1 -To D:\pg6-data -DryRun    # what would move, free space on D:, nothing changed
.\tools\move_data_root.ps1 -To D:\pg6-data            # robocopy /MOVE, then prints the variable to set
setx PLAYGTA6_DATA_ROOT "D:\pg6-data"                 # new PowerShell windows pick it up
```

The script refuses while `playgta6_boot`, `pg6_native_exec` or `play_native` runs, when the target is not empty
(`-Resume` continues an interrupted move), or when source and target contain each other. It never sets the variable itself.
The `nb-<hash>` build directories stay where they are (CMake build trees keep absolute paths and are rebuilt from the caches;
delete them, or pass `-IncludeBuildDirs`). Cache folders that live elsewhere (`PLAYGTA6_CACHE_ROOT`, `pg6nb-objcache*`) are not touched.

---

# Play the browser build locally

Build and watch the game in a headed Chrome on your own machine. Game files stay outside the repo.

## Prerequisites
- Windows, Chrome (or Edge/Chromium), Python 3, Rust (cargo), CMake, Ninja.
- Emscripten (emsdk) **7.0.1**, on PATH (`emcc`, `emcmake`), or `EMSDK` set, or installed anywhere under `work/**/emsdk` (e.g. `work/emsdk`, `work/real/o36/emsdk`). The build tooling (`tools/emsdk_locator.py`) picks the install whose `upstream/emscripten/emscripten-version.txt` is 7.0.1, else the newest, and prints which one it uses. If none is found `play_local.ps1` prints a one-line fix (clone emsdk into `work/emsdk`, `emsdk install 7.0.1`, `emsdk activate 7.0.1`).
- Your own game executable and package directory (never committed).
- RAM: plan for ~20-30 GB free.

## Quick start
```powershell
.\tools\play_local.ps1 -Exe <path-to-game.exe> -GameDir <package-dir> -Port 8141 -BuildDir work/browser-boot
```
This calls `tools/run_browser_boot.py --preset long --headed`: it rebuilds stale stages (recomp lift, PIC runtime lib,
guest Wasm, shader pack, staging), starts the local COOP/COEP server and launches Chrome with its own profile.
Useful switches: `-NoBuild` (fail on stale), `-TrustBuild` (reuse artifacts), `-DryRun` (resolve everything and print the exact `python tools/run_*_boot.py ...` command, plus the prebuilt staleness line, then exit 0 without building or launching; same in `play_native.ps1`),
`-Chrome <path>`, `-DurationS`. Input presets: start-screen, menu-flow, calibration-skip, intro-watch,
legal-notices, chrome-menu-flow, chrome-menu-flow-2, chrome-menu-flow-4, chrome-menu-flow-5, chrome-full-boot,
menu-to-ingame, chrome-to-ingame (every preset `tools/run_browser_boot.py` accepts; `chrome-to-ingame` goes through
the LEGAL NOTICES and ROCKSTAR GAMES LEGAL TERMS screens automatically, then into the Main Menu / in-game). Defaults come from the env vars `PLAYGTA6_EXE`, `GTA6_GAME_DIR`, `CHROME_PATH` and `PLAYGTA6_SHADER_PACK`.

### Prebuilt (no compiling when you just want to play)
Build once (hours the first time, incremental after; never starts Chrome), then start in seconds:
```powershell
.\tools\update_prebuilt.ps1 -Web          # builds into a temp dir, swaps it in atomically on success
.\tools\play_local.ps1 -Prebuilt         # never builds; prints the source commit and how far behind origin/main it is
```
The directory is `-Dir` (update) / `-PrebuiltDir` (play), else `$env:PLAYGTA6_PREBUILT_WEB_DIR`, else `%LOCALAPPDATA%\playgta6\prebuilt-web`; it holds
`web/`, `boot/`, `build/` (staged shader pack, caches) and `prebuilt.json` (the source commit). It reuses the lift cache and
the previous object cache, so refreshes are incremental. `-Jobs N` caps the parallel build jobs (default: CPU count). `tools/run_browser_boot.py --build-only` runs just the build stages
(no server, no Chrome); `--web-dir` serves a web root other than `<repo>/web`.
`-InputScript` defaults to `calibration-skip` (`-InputScript none` turns it off). `-ShaderPack` defaults to
`$env:PLAYGTA6_SHADER_PACK`, else `work/splash.wgsl.pack`; if none exists the script prints the build command and stops.
`tools/update_prebuilt.ps1 -Web` derives its browser pack from the full native pack (`-StdPack` / `PLAYGTA6_NATIVE_SHADER_PACK`) with
`tools/subset_wgsl_pack.py`: same stages, WGPK v1 (a pack over 64 MiB is Range-streamed per shader, so its size costs disk, not
browser memory), per-shader cap 4 MiB (the runtime's own compile cap), total cap the v1 u32 limit, stages of `PLAYGTA6_SHADER_PACK`
kept first, plus the filtered `.reflect.json`. An explicit `-ShaderPack` wins. (The old 256 KiB / 1.6 GB defaults dropped ~11% of the stages.)
A browser pack built only from `pack-rdna2 --max-wgsl-bytes` can miss shaders the title uses after the terms (black loading screen with a spinner).
**Full shader pack (default for `-Prebuilt`).** When `$env:PLAYGTA6_NATIVE_SHADER_PACK` names a WGPK **v2** std pack with its
`.reflect.json` sidecar, `-Prebuilt` serves that whole pack (all stages) instead of the staged v1 subset.
The web runtime automatically streams any WGPK pack larger than 64 MiB on demand with HTTP `Range` (the local server `server/serve_local.py` answers 206),
while small packs `<= 64 MiB` load directly in memory.
Unambiguous packs are served in place (zero copy) or hard-linked (else copied) into `build/staged-shaders-stream/` so `/shaders/` holds only that pack.
An explicit `-ShaderPack <file>` always wins; a missing/v1 `$env:PLAYGTA6_NATIVE_SHADER_PACK` or missing sidecar silently falls back to the staged subset.
`.	ools\play_local.ps1 -Prebuilt -Exe ... -GameDir ...` is all you need.
Each run gets a unique name (`play-local-YYYYMMDD-HHMMSS`, override with `-Name`), so reruns never collide.

## Troubleshooting: stuck on loading artwork
- Without a shader pack nothing renders: check that the page's debug panel shows **Shader Packs** = 1 and that
  **Pack Hits** climbs. If not, build one (`cargo run --release -p playgta6-shaders -- pack-rdna2 <input-dir> --out
  work/splash.wgsl.pack`) and pass `-ShaderPack` or set `PLAYGTA6_SHADER_PACK`.
- The title waits on its first (calibration) screen and the keyboard may not get past it. Keep the default
  `-InputScript calibration-skip` (do not pass `-InputScript none`).
- Stuck on the COPYRIGHT text page (BACK (B) in the corner, 60 fps, nothing else moves): `calibration-skip` only
  presses A. On a profile without a save (fresh or new `--user-data-dir`), the setup screens and LEGAL NOTICES
  appear, A opens the Copyright row and only B leaves it. A profile whose IndexedDB `/userdata` save has already
  accepted the terms skips these screens, which is why the same command reaches the world on one machine and not on
  another. On a fresh profile use `-InputScript chrome-to-ingame`.

A shader pack is required to see anything: without a pack the panel shows "Shader Packs: 0 packs" and every draw is dropped.
Build one with `playgta6-shaders pack-rdna2 --max-wgsl-bytes 262144` plus `tools/stage_reflection_sidecar.py` (see the build recipe below); the `.reflect.json` sidecar is staged next to the pack.
"Manifest/Bootset: Missing" in the readiness panel is fine for local play and can be ignored.

Stop: close the Chrome window or press Ctrl+C in the script's terminal (the server ends with it).

## Build recipe (issue #687, manual)
`build-program --memory-model window-runs --indirect-dispatch shard --shard-size 2048 --shard-instructions 65536`;
runtime lib via `emcmake cmake -S runtime -G Ninja -DCMAKE_BUILD_TYPE=Release` with
`-sMEMORY64=1 -pthread -fwasm-exceptions -fPIC`; `tools/build_guest_wasm.py --split-modules 2 --split-strategy capped
--wasm-exceptions --proxy-to-pthread --link-guest-boot --browser-boot-exports --pthread-pool-size 8`;
shader pack via `playgta6-shaders pack-rdna2` + `tools/stage_reflection_sidecar.py`; then `tools/stage_browser_boot.py`.
`run_browser_boot.py` does all of this for you.

## Boot options (bisecting a browser regression)
`boot-options.json` (next to the staged boot) accepts these switches. All are optional booleans and default to true
unless noted; they mirror the `playgta6_boot` harness flags, so a regression can be bisected without a rebuild.

| Option | Default | Effect when false (harness flag) |
|---|---|---|
| `present_pacing` | true | presents do not wait for the 60 Hz vblank (`--no-present-pacing`) |
| `verify_window_marks` | false | true: readers also compare unmarked window slots |
| `fence_publish_lag` | false | true: fences complete at the next present instead of at once (`--fence-lag`) |
| `defer_gpu_objects` | true | GPU objects are written at creation, not on first use (`--eager-gpu-objects`) |
| `xmem_shared_pages` | true | XMem pages mapped at several addresses get per-address copies (`--no-xmem-shared-pages`) |
| `present_frame_waits` | true | `WaitFrameEventX(PRESENT, token)` takes the pacer tick instead of waiting for the token's present |
| `audio_endpoint` | true | the MMDevice enumerator is not registered (no default render endpoint) |

## Expected timings
First frame about 30 s after load; the intro follows later. The first build takes a long time (Wasm link); later runs reuse the cache.

## Keyboard mapping
| Key | Pad |
|---|---|
| Enter / Space | A |
| Backspace | B |
| Arrow keys | D-pad |
| W A S D | Left stick |
| R | X |
| F | Y |
| Q / E | LB / RB |
| Tab | View |
| Esc | Menu |

### Native build: `--host-input`
`playgta6_boot --host-input` feeds the host's first connected XInput pad and the keyboard into GameInput. The harness has
no window of its own, so the flag is opt-in and keys are read globally. It uses the table above plus I J K L (right
stick), Shift / Ctrl (L3 / R3) and Z / C (LT / RT). Raw values pass through; the title's adapter applies the deadzones;
the pad wins per axis when it is deflected more.

With `--input-script` too, the script drives until it finishes or until your first real key/pad event (any button, a
stick or trigger past a drift deadzone, window focused), whichever comes first; the script then releases what it holds,
and from there on only your keyboard/pad is read. This happens once per run and is logged:
`[harness] input: script finished, host input active` (or `input: host key/pad event, script stopped, host input active`).
`play_native.ps1 -InputScript <preset>` does exactly this.

### Rebinding keys and mouse look: `keymap.ini`
`--host-input` loads `%LOCALAPPDATA%\playgta6\keymap.ini` (written with the documented defaults on the first run) or the
file given by `--keymap <file>` (`play_native.ps1 -Keymap`). Lines are `Key = target` under `[keys]` (e.g. `Enter = a`,
`X = right_trigger`, `Mouse_Left = right_trigger`); the file is applied on top of the table above, `Key = none` unbinds,
and each key may appear once. `[mouse]` has `look = on|off` (real mouse movement drives the right stick),
`sensitivity` (stick deflection per pixel per 8 ms poll, default 0.05), `invert_y` and `release_key` (default `F8`, same as `[hotkeys] mouse_release`).
`[hotkeys]` rebinds the live window's own keys as `name = Key` or `name = Ctrl+Key`: `fullscreen` (F11), `screenshot` (F12),
`mouse_release` (F8), `overlay` (F3), `target_mip` / `target_layer` / `target_prev` / `target_next` (Ctrl+F7..F10). Two hotkeys cannot share
a key and a plain hotkey cannot reuse a key bound in `[keys]`; either is a clear load error (`[hotkeys]: hotkeys 'a' and
'b' are bound to the same key`).
With mouse look on, the live window uses Win32 Raw Input (relative deltas, only while the window is focused) and
captures the cursor: it is hidden and confined to the window, so looking never stops at the screen edge. The deflection
decays after the mouse stops, like a released stick. The capture is released on focus loss and when minimised; the
release key toggles it by hand and a click in the window re-captures. Esc stays the pad Menu button. Without a live
window the old cursor-delta path is used. A bad file stops the
run with `file: line N: ...` messages. Only real host input is mapped.

### Recording and replaying a session: `--record-input`
`playgta6_boot --host-input --record-input <file>` writes every real keyboard/pad reading (each change of the
state, nothing synthesized) in the `--input-script` format: a `# playgta6-input-script v2` line, then
`state <present> <buttons> <lx> <ly> <rx> <ry> <lt> <rt>   # <ms> ms` lines. `--input-script <file>` replays it: each
state is written once the present counter reaches its index, so the sequence is the same however fast the run is.
`play_native.ps1 -Record` records to `%LOCALAPPDATA%/playgta6/recordings/<name>.txt` (`-RecordFile` for a path).

## Native play: one command

```powershell
.\tools\play_native.ps1            # PLAYGTA6_EXE / GTA6_GAME_DIR as for play_local.ps1
.\tools\play_native.ps1 -FreshSetup  # new empty save dir: the setup screens appear again
```

Builds what is stale (recompiler, lift, harness with the Dawn executor on, all from the content-keyed caches below),
then runs `playgta6_boot --window --audio-out --host-input --shader-pack <pack>`: a window with the live frames, WASAPI
audio, keyboard and pad.

**Browser-parity stop (#2633).** Native boots now end with `browser_parity_limit` when they pass a Chrome Wasm64 ceiling (threads > 64,
host private > 12 GiB, GPU local > 3 GiB, DirectStorage stall > 30 s; always on, no flag). Today native is over the thread limit and stops a few
seconds in, so a prebuilt of current `main` may not reach the 3D phase. A prebuilt from before #2633 still runs past the guard (`prebuilt.json`
has its commit). Details: [NATIVE_PERF_NOTES.md](NATIVE_PERF_NOTES.md#10-browser-parity-the-ceilings-native-boots-now-stop-at); the stop is
explained by `tools\boot_summary.py <run dir>`.

### Pipeline prewarm: `-Prewarm`

The first minutes of a run wait on Dawn compiling the title's pipelines (about 100 s of waiting in a measured run, on a cold Dawn cache). Every run
records the pipeline descriptors the title creates into `pipeline-replay-<pack id>.pg6r` beside the Dawn cache (bounded,
written atomically; `--pipeline-replay off` disables it). Recipe: **first run records; run prewarm once per pack; then play.**

```powershell
.	ools\play_native.ps1 -ShaderPack <pack>             # 1. play (or boot) once: the file is recorded
.	ools\play_native.ps1 -ShaderPack <pack> -Prewarm    # 2. compiles the recorded pipelines into the Dawn cache, then plays
```

`-Prewarm` runs `pg6_native_exec --prewarm-only --pack <pack> --title <exe file name> --dawn-cache <dir>` (no game boot; prints the replay counters) first. Title and cache dir are the ones the play run uses (the exe file name, e.g. `game_scarlett_master.exe` -> `%LOCALAPPDATA%\playgta6\dawn-cache\game_scarlett_master_exe`; `-ExtraArgs '--dawn-cache,<dir>'` / `--name` / `--pipeline-replay` are honored, so pass the same ones to both steps). With no recorded `pipeline-replay-*.pg6r` for that title it fails with a message to play once normally first. In one
measured run it cut the pipeline wait from 101 s to 2.2 s and the draws skipped for a pending pipeline from 112,908 to 0
(heavy ms/frame 411 -> 311). Replaying at boot inside the run (`--pipeline-replay-threads N`, off by default) was not a clear
win; a title request for a pipeline a replay thread is still compiling joins that compile instead of starting a second one.
Prewarm once per pack (about 10 min standalone for ~2,500 pipelines) and again after a Dawn or pack change: the blob cache is keyed by both.
A prewarmed cache also lowers the host memory peak (~23.5 GiB private against ~29.9 with an empty cache). More: [NATIVE_PERF_NOTES.md](NATIVE_PERF_NOTES.md).

### Staying current: `-Update`

Both `play_native.ps1` and `play_local.ps1` warn at every start when the checkout is N commits behind `origin/main`.
Pass `-Update` to fast-forward: with no uncommitted tracked changes it switches to `main` if HEAD is detached, runs
`git fetch origin` and `git merge --ff-only origin/main`, and prints `old -> new`. With local changes, on another branch,
or if `main` cannot fast-forward it prints why and continues with the current code; it never resets or discards anything.
Logic: `tools/repo_update.py` (tests: `tests/test_repo_update.py`).


- **Shader pack.** `-ShaderPack` wins, then `$env:PLAYGTA6_NATIVE_SHADER_PACK`, then the newest `*.wgsl.pack` found under
  `work/` (and under `$env:PLAYGTA6_SHADER_PACK_DIR` if set). The chosen file is printed (`[play] shader pack: ...`).
  With none, the run stops before building (nothing would be drawn). The env var beats the "newest" pick, so after
  building a new pack update it (or pass `-ShaderPack`); `play_local.ps1` / `update_prebuilt.ps1 -Web` use
  `PLAYGTA6_SHADER_PACK` / `-ShaderPack` instead.
- **Rebuilding the pack from current `main`.** The translator keeps improving, so a pack built long ago misses fixes.
  `.\tools\build_shader_pack.ps1 -Dump <pipeline-dump-dir> [-MergeWith <old merged.wgsl.pack>...] [-OutDir <new-dir>]` runs
  `pack-rdna2` via the `pack_rdna2_reasons` example (so the sidecar keeps each unresolved binding's reason,
  `{"unresolved": "<reason>"}`, instead of a bare `true`; given the dump's `manifest.json` via `--manifest` automatically: it carries the pipelines'
  `rtv_formats`, without it uint/sint fragment outputs are typed Float and those pipelines fail to create) +
  `stage_reflection_sidecar.py --unresolved-sources` + `merge_wgsl_packs.py` and writes a new
  `work/shader-packs/<commit>/` (never overwrites an existing dir; the printed `merged.wgsl.pack` is the one to use).
  Steps: (1) update the checkout (`-Update`), (2) make a **fresh** dump with a native boot
  (`python tools/run_native_boot.py --preset long --dump-pipelines <dir> ...`; the pack only holds what the dump has),
  (3) run the script, (4) `$env:PLAYGTA6_NATIVE_SHADER_PACK = "<printed path>"; .\tools\play_native.ps1 -Prebuilt`.
  Measured on a boot: a pack rebuilt from `main` with translator fixes #2345/#2349/#2363 (async pipeline failures
  81 -> 41, skipped indirect dispatches 68% -> 17.5%, GPU hang later) beat the older std pack. The outputs derive from
  the game's shaders: keep them outside git.
  Which dump and which pack to merge over, how to verify the result, the packs built so far and why stdpack4 is still the play
  pack: [SHADER_PACKS.md](SHADER_PACKS.md). The script records its inputs in `<OutDir>\build-info.json`.
- **Saves.** Persistent by default in `%LOCALAPPDATA%\playgta6\saves` (`$env:PLAYGTA6_SAVE_DIR` overrides, `-SaveDir`
  wins). `-FreshSetup` uses a new empty `%LOCALAPPDATA%\playgta6resh-<timestamp>` so the setup screens appear; the
  persistent saves are left alone.
- **Window title** shows `fps | frame N | draws/frame | ok`. **F11** toggles borderless fullscreen. Esc is not
  handled by the window: it reaches the title as Menu (see the keyboard table).
- **Guest fault.** The window stays open on the last frame with the title `GUEST FAULT ...`; the console prints the
  `tools/fault_report.py` output right away. Close the window to exit (the report is then finalised as usual).

Skip the menus, then play yourself: `.\tools\play_native.ps1 -InputScript menu-to-ingame` presses through the account
picker and menus, and your keyboard/pad takes over when the script ends or at your first press (e.g. Enter on the picker
if you are faster than the script). `-InputScript none` (the default) leaves everything to you. `menu-to-ingame` presses the first A
when the start screen is steady (up to 20 s); the report's `load_timing` gives the time to the first 3D frame from that first accepted A (the title's
intro screen adds a fixed ~15 s, [NATIVE_PERF_NOTES.md](NATIVE_PERF_NOTES.md#7-loading-timeline-boot-to-first-3d-present)).

Other options: `-InputScript none|start-screen|menu-flow|menu-flow-2|menu-flow-3|menu-flow-4|menu-to-ingame|menu-to-ingame-setup`
(scripted setup input instead of waiting for you; default `none`), `-MaxMs` (default 2 h; closes the window
when reached), `-NoBuild`, `-TrustBuild`, `-DryRun`, `-BuildDir`. The report lands in `<build-dir>/runs/<name>/`
(`boot-report.json`: presents, `audio_out` counters). Stop with Ctrl+C or by closing the window.
Same thing from Python: `python tools/run_native_boot.py --play [--fresh-setup] [--save-dir DIR] ...`
(or `--native-executor` for just the build).

### Straight into the world: `--preset world-direct`

The Legal / Terms setup screens only appear on a save the game has not written yet. Make one real run first (through
the setup screens into the world, then close the window so the title has finished saving), snapshot its save directory,
and every later boot starts from a copy of it:

```
python tools/make_save_template.py --out H:\pg6-save-template        # from the persistent play saves; --run RUN_DIR / --from DIR otherwise
python tools/run_native_boot.py --preset world-direct --save-template H:\pg6-save-template
```

`make_save_template.py` copies the game-written files byte for byte (nothing is edited or generated; `.new-*` crash
temporaries are skipped; a source without a container blob is refused). `world-direct` copies the template into a fresh
`<run>/saves` and boots with it as `--save-dir`, so the template is never written to; the run's `command.json` records
the copy's file count, size and tree hash. `$PLAYGTA6_SAVE_TEMPLATE` replaces `--save-template`; `--save-template` cannot
be combined with `--save-dir` or `--fresh-setup`. Keep the template outside git (it is user data).

### A/B the audio thread's MMCSS class: `-AudioMmcss`

The WASAPI render thread registers with MMCSS ("Pro Audio") for glitch-free output. If `--audio-out` runs show a lower fps
or more missed vblanks than without audio, A/B the scheduling class:
`.\tools\play_native.ps1 -AudioMmcss off` (also `audio`, `pro-audio`; default `pro-audio`). Same switch: `--audio-mmcss
pro-audio|audio|off` on `playgta6_boot` / `run_native_boot.py --play`, or env `PLAYGTA6_AUDIO_MMCSS` (the flag wins).
`off` leaves the thread at normal priority (no MMCSS, no priority boost). The `audio_out` block of `boot-report.json` records `mmcss_mode`
and `mmcss_registered` (false when `off` or when avrt.dll refused), so compare fps p5 / missed vblanks per mode.

### A/B the guest Sleep timer: `--timer-resolution`

The harness raises the Windows timer resolution to 1 ms by default. `--timer-resolution default` keeps the OS tick as an A/B baseline (`1ms` is the default). The `guest_sleep` block of `boot-report.json` records requested vs actual wall time of every guest `Sleep(ms)` (count, mean/max, overshoot histogram), so compare it per mode.
The `guest_timed_wait` block does the same for guest waits with a finite timeout (`WaitForSingleObject` and friends): `timed_out` carries the overshoot histogram, `signalled` only the count and mean/max wait; `tools/boot_summary.py` shows the overshoot p50/p99 and `--compare` marks a higher overshoot as a regression.

### Debugging a black or garbled screen: `--show-target`

`playgta6_boot --window ... --show-target <selector>` (from `run_native_boot.py --play`: `-- --show-target <selector>`)
shows any render target instead of the swapchain image, read-only (the game's frame is not changed). Start with
`--show-target cycle` and press **Ctrl+F10** / **Ctrl+F9** to walk the frame's render targets (the title bar names the
current one), **Ctrl+F8** for the next array layer, **Ctrl+F7** for the next mip (they only act with `--show-target`, so
plain F8 stays the mouse release; rebind via `[hotkeys]` `target_*`). Or pick directly: `pass:12` (the colour
target of the 12th render pass of the frame), `last`, `<texture id>`, `depth:<id>` (grey; add `@range=0.9:1` for
reverse-Z or tight depth), `@layer=2`, `@mip=1`. Offline: `pg6_native_exec --trace f.pg6trace --show-target pass:5
--digest-at 30` runs headless and the digest / non-black counts it prints are those of the shown target (the headless swapchain).
Details: `docs/NATIVE_EXECUTOR_DESIGN.md`, "Present any target".

Headless, all targets at once: `--dump-targets-at 2450,2500` (with `--live-executor` or `--window`, also
`pg6_native_exec`) writes every render target of those presents (each colour attachment and the depth of every pass)
and every storage texture a dispatch wrote as PNGs into `<screenshot dir>/targets/present-N/` (`--dump-targets-dir D`).
`index.txt` there lists each pass with the draws / dispatches that ran and were skipped (pipeline failed / pending, usage
scope) up to the next pass, and per target `BLACK` / `FLAT` / `ok`, its max and mean: the first `BLACK` stage is where
to look. PNGs are scaled by the target's own max, so dim HDR targets stay visible.

A full 3D frame has thousands of passes; copying all of them stalls that frame long enough for the title's own GPU
watchdog to fault the guest. `--dump-targets-only depth` (kinds: `colour`, `depth`, `storage`, `bound`, `run-end`, or
`none`) copies only those targets and keeps the index. `--dump-inputs indirect` reads back the arguments of every
indirect draw of the frame into `inputs.txt` (`EMPTY` when a draw has zero vertices or instances), which shows at once
whether GPU-written draw counts are zero.

## One boot at a time: the machine-wide boot lock

`tools/run_native_boot.py` (and so `play_native.ps1`, `play_local.ps1`, `live_vs_replay.py` and the `update_prebuilt.ps1` smoke gate)
takes a lock file, `%LOCALAPPDATA%\playgta6\boot.lock` (PID, start time, run name), around the game launch only (not the build), so
several agents or terminals on one PC do not skew each other's timings or trip watchdogs: an overlapping boot stretches guest sleeps
and frame times and ruins A/B comparisons. A second boot prints who holds the lock and waits (`--boot-lock-timeout-min`, default 60,
then it errors). A lock whose PID is dead (crash, kill) or was reused by a newer process is broken; it is released on exit. The wait
is recorded in `boot-report.json` as `boot_lock.waited_s`. For intentional parallel runs pass `--no-boot-lock` (`-NoBootLock` for
`play_native.ps1`) or set `PG6_NO_BOOT_LOCK=1`. An interactive `--play` session holds the lock while the window is open.

Waiting is first come, first served: a waiter takes a ticket (`<lock dir>\queue\<number>.ticket`: PID, label, requested duration;
numbers only grow) and only the head of the queue may take the lock, so with several agents on one PC the order is the order of
arrival, not whoever polls first. Tickets of dead PIDs are dropped, and the lock timeout also removes a waiter's ticket. A person
playing (`--play`, so `play_native.ps1` / `play_local.ps1`) goes ahead of every queued boot, but never interrupts the boot that is
running: it prints how many boots it passes and that `-NoBootLock` / `--no-boot-lock` starts right now next to the running one
(both get slower). `PG6_BOOT_LOCK_PRIORITY=normal` (or `run_native_boot.py --boot-lock-priority normal`) lines a `--play` session up
like any other boot; `interactive` does the opposite for something else that a person waits on. A process from a checkout without
the queue just races for the lock file as before, so keep checkouts current when order matters.

Anything that starts `playgta6_boot` by other means takes the same lock with the CLI:

```
python tools/boot_lock.py status                         # holder + queue with ETAs (exit 0 free, 1 held)
python tools/boot_lock.py wait --timeout-min 30          # block until it is free
python tools/boot_lock.py run --name mytest --expected-min 10 -- C:\path\playgta6_boot.exe ...   # queue, then hold it while the command runs
```

`status` shows the holder with its elapsed time and, when it said how long it needs (`run_native_boot.py` passes its `--max-ms`,
`boot_ab.py` its pair, `boot_lock.py run --expected-min`), the time it has left, then the queue: position, label, requested duration
and when that boot can start (the holder's remaining time plus the durations asked by the tickets ahead; `~` when a guess of 5 min
stands in for a missing duration). `--json` adds `elapsed_s`, `remaining_s` and `queue` (with `position`, `eta_s`, `eta_approx`) to the old keys.

### Two lanes: perf and correctness

With many agents on one PC the single queue gets long, and most queued boots do not need clean timings: they check that a build
reaches the world, collect coverage or reproduce a crash. Such a boot declares the **correctness lane** and does not wait for
the perf queue:

```
python tools/run_native_boot.py --lane correctness ...        # or PG6_BOOT_LANE=correctness (play_native.ps1 / play_local.ps1 pass it on)
python tools/boot_lock.py run --lane correctness --name crash-repro -- C:\path\playgta6_boot.exe ...
```

- **perf** (the default, `boot_ab.py` pairs, `--play`) is everything described above: one boot at a time among perf boots, FIFO.
  It does not wait for correctness boots and does not take their places.
- **correctness** boots have a FIFO queue of their own (`<lock dir>\lane-correctness\queue`) and run next to each other and next to
  one perf boot. The head of that queue starts when the host has room, otherwise it keeps its place and says why (`waiting,
  queue position 3 (2 ahead): free RAM 21.0 GiB < 32.0 GiB ...`). The rule (`boot_lock.admit`):
  an idle host always admits one boot (as before the lanes); at most `PG6_BOOT_LANE_MAX` correctness boots (default 8, a safety net
  for CPU contention); the newest running boot started 90 s ago or more, so its memory already shows in the free figures; free RAM
  and free GPU memory cover one boot's need, plus a second need kept free for the next perf boot while the perf lane is idle, so
  correctness boots cannot crowd a perf boot out.
- **What one boot needs**: the largest peak of the newest 12 boot reports in `--runs-dir` (`host_memory.peak`: private bytes of the
  process and local GPU usage) plus 15%, or 16 GiB RAM / 4 GiB GPU memory when no report has them. Override with
  `--lane-ram-gib` / `--lane-vram-gib` (or `PG6_BOOT_LANE_RAM_GIB` / `PG6_BOOT_LANE_VRAM_GIB`). Free RAM is the OS's available
  physical memory; free GPU memory comes from `nvidia-smi` and is not checked when it is not installed (RAM and the boot cap
  still apply).
- **Host busy**: a correctness boot shares the PC, so its timings are not evidence. Any boot whose run overlapped one (a perf boot
  next to a correctness boot; a correctness boot next to any other boot) lists the overlapping runs in `boot-report.json`
  `boot_lock.overlaps` and sets `host_loaded` with that reason, so the digest warns and `boot_ab.py` / `boot_compare.py` /
  `compare_boot_reports.py` mark the comparison unreliable. `boot_lock.lane` records the lane. Finished boots are remembered for 6 h
  (`<lock dir>\lane-done`) so a boot that ended meanwhile still counts. To get a clean perf number, boot in the perf lane
  and rerun if the report says a correctness boot overlapped.
- `boot_lock.py status` adds a `correctness lane:` block (running boots with time left, the lane's queue with the earliest start
  per ticket, the per-boot need against the free RAM / GPU memory now; `--json`: `lanes.correctness`). The perf holder and queue
  lines are unchanged, as is the exit code (1 only while the perf lock is held).
- A session that holds the perf lock (`boot_ab.py`, `boot_lock.py run` without `--lane`) always boots in the perf lane, whatever
  `PG6_BOOT_LANE` says. `--no-boot-lock` skips both lanes. `--boot-lock-timeout-min` applies to the correctness queue too.

### Builds yield to perf boots

A compiler tree next to a perf boot is the main reason a comparison comes back `HOST BUSY`, so the build entry points
(`build_native_boot.py`, the build steps of `run_native_boot.py` / `play_local.ps1` / `play_native.ps1`, `build_guest_wasm.py`,
`build_shader_pack.ps1`; `tools/build_yield.py run -- CMD` for anything else) start their cmake / ninja / msbuild / cargo / emcc /
llc trees at below-normal priority on Windows and do not start a new build step while a **perf-lane** boot holds the lock. The pause is
bounded: after `PLAYGTA6_BUILD_YIELD_MAX_WAIT_MIN` (15) minutes the build continues, once, with `--parallel` and concurrent steps capped
to `PLAYGTA6_BUILD_YIELD_JOBS` (2), so a long queue of boots cannot starve it. A step that is already running is only
slowed by its lowered priority, never stopped. `PLAYGTA6_BUILD_PRIORITY=normal` and `PLAYGTA6_BUILD_YIELD=off` opt out. The boot report's
`host_load.window.build_processes` (`peak`, `peak_by_name`, `mean`) counts the build tools that ran outside the boot's tree during it.

### A/B comparison of two harnesses

`tools/boot_ab.py` boots a control and a candidate harness back to back (same flags, N repeats, `--alternate` flips the order each
repeat), then prints one table of the means per side with delta and delta %: heavy
frame ms (mean / median / p90, as `tools/boot_compare.py`), executor / encode / flush / GPU ms, device errors, traps, guest_sleep
overshoot p50 / p90 / p99 and the power state (execution-speed opt-out, OS throttling, timer resolution). A run is flagged
`HOST BUSY` (exit code 1: do not trust its timings) when its guest_sleep overshoot p90 is above 2 ms, the run's `host_loaded` is
set (slow TLS_INIT / FIRST_PRESENT, or other processes burned more than 1 core / 15% of all cores on average during the boot),
the lock was off, or its time span overlaps another run's. Processes that are merely present (idle `MSBuild.exe` node-reuse
processes, a parked `cl.exe`) are listed as `[info: ...]` next to the run, together with the top CPU consumers; they flag nothing.

```
python tools/boot_ab.py --control-harness A\playgta6_boot.exe --candidate-harness B\playgta6_boot.exe --repeats 3 --alternate ^
    --first-seconds 240 -- --preset long --trust-build --exe <game.exe> --game-dir <package> --max-ms 300000
```

Everything after `--` goes to `run_native_boot.py` for every run; `--control-build-dir` / `--candidate-build-dir` and
`--control-args` / `--candidate-args` set per-side options. Use the same harness for both sides (A/A) to see the noise floor.
`--control-run RUN` / `--candidate-run RUN` compare finished runs without booting; `--dry-run` prints the commands.

Each pair (one control and one candidate run back to back; `--repeats 3` is three pairs) holds the boot lock, so no other boot
lands between control and candidate and the host conditions of the two sides match. The lock is released after every pair and
queued for again, behind everyone who arrived meanwhile: other agents' boots interleave instead of waiting for the whole session
(an A/B of several repeats used to block the machine for the full time). `--hold-lock session` restores holding it from the first
run to the last. The timeout (`--boot-lock-timeout-min`) applies to each pair; if a later pair times out the session stops and
compares the pairs it finished. `--expected-run-min MIN` (default: the `--max-ms` after `--`) feeds the queue's ETAs.

A build running next to a boot (the lock does not cover builds) makes it 3.5-7x slower from the start. `run_native_boot.py` samples host CPU % and the cl/ninja/cargo/rustc process count at boot start (information only: a process that is present but idle costs nothing) and records `host_loaded` / `host_load` in `boot-report.json`: true when TLS_INIT or FIRST_PRESENT exceed 2x their reference (~340 ms / ~3 s), the guest sleep overshoot p90 is above 2 ms, or other processes (everything outside the boot's own process tree) used more than 1 core or 15% of all cores on average during the boot, measured from per-process CPU time sampled at the start, every 5 s and at the end (`host_load.window` in the report holds the average, peak and top consumers; `--host-load-*` flags tune the limits). A loaded boot prints a WARNING, and `boot_ab.py` / `boot_compare.py` / `compare_boot_reports.py` mark comparisons that involve it as unreliable.

## Native boot: fast, safe repeat builds

`python tools/run_native_boot.py --build-only ...` runs only the (timed) build stages
(`recomp`, `program`, `harness`) and exits before the run; each stage prints `done in N s`.
Repeat builds avoid the three expensive stages by content-keyed caches that sit beside the
object cache (`<object cache>-lift`, `<object cache>-recomp`):

| Stage | Skipped when | Key |
|---|---|---|
| `recomp` (cargo release build, cold in a fresh worktree) | a binary for the same recompiler sources is cached; or the stamp `target/release/playgta6-recomp.key` matches | sha256 of every workspace crate's `src/`, manifests, `build.rs`, `Cargo.lock`, plus `rustc -vV` |
| `program` (discovery + lift) | the lift cache has the entry, or `program/.lift-key` matches (#1475) | recompiler sources, exe, offered DLLs, shim headers, lift options |
| `program`, discovery per module (on a whole-program miss) | `<shard lift cache>/discovery` has the module's entry | discovery sources (all but the lifter) + `rustc -vV`, module and guest image bytes, seeds ([BUILD_CACHING.md](BUILD_CACHING.md)) |
| `program`, per shard (on a whole-program miss) | the shard lift cache `<object cache>-lift-shards` has the shard | per shard: its functions' CFGs and callee flag summaries, lifter source hash, target, memory model, dispatch, probes ([BUILD_CACHING.md](BUILD_CACHING.md)) |
| `harness` (~389 shards) | the object cache has every shard object | per shard: IR hash, target triple, CPU, `-O` level, PIC mode, LLVM tool version, retarget code fingerprint |

Overrides: `PLAYGTA6_RECOMP_CACHE=<dir>|off`, `PLAYGTA6_LIFT_CACHE=<dir>|off`,
`PLAYGTA6_SHARD_LIFT_CACHE=<dir>|off` (size cap `PLAYGTA6_SHARD_LIFT_CACHE_GB`, default 24), `--cache-dir`.
Shards are cut at hash-chosen anchor functions, so a recompiler change recompiles only the shard objects
whose functions it changed ([BUILD_CACHING.md](BUILD_CACHING.md)).
Caches hold only hashes, binaries and generated IR, never game bytes in git.

Extra CMake options for the harness configure go through `PLAYGTA6_CMAKE_ARGS` (shell-split), e.g.
`$env:PLAYGTA6_CMAKE_ARGS = "-DPLAYGTA6_DAWN_PATCHED=ON"` before `run_native_boot.py --native-executor`, `play_native.ps1`
or `update_prebuilt.ps1`, to build against the opt-in patched Dawn ([NATIVE_EXECUTOR_DESIGN.md](NATIVE_EXECUTOR_DESIGN.md)); it needs the Windows SDK 10.0.26100 or newer,
which `python tools/fetch_winsdk_nuget.py <dir>` fetches without a system install (then `-DPLAYGTA6_WINSDK_DIR=<dir>/sdk`), and `PLAYGTA6_DAWN_JOBS=N`
caps the Dawn compile parallelism on big machines. Measured: heavy frames about 18% faster. `update_prebuilt.ps1` selects the patched Dawn by itself when the SDK is available (`-StockDawn` opts out; see "Patched Dawn" above).

**Build-dir lock.** A run holds `<build-dir>/.build.lock` (heartbeat-kept, taken over after
120 s without heartbeat when its process died) for the whole build and run. A second run on
the same build dir fails immediately with `build directory ... is in use by another run` and
exit code 2; give each parallel run its own `--build-dir` (the default `work/native-boot` is
per checkout, so separate worktrees never collide). Never kill cargo/rustc/python to free a
lock; wait or pick another build dir.
