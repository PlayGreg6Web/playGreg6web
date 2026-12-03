# Shader packs: lineage and how to rebuild

A shader pack (`*.wgsl.pack` + `*.wgsl.pack.reflect.json` sidecar) is the translator's output for the title's shaders.
It is derived from the game, so packs live outside git (`work/shader-packs/`, or a folder on another drive) and this page
records them by path, command and count only. Playing with a pack: [PLAY_LOCALLY.md](PLAY_LOCALLY.md) (`-ShaderPack` /
`PLAYGTA6_NATIVE_SHADER_PACK`).

## Which pack to play today

`H:\pg6b-pack4\stdpack4\merged.wgsl.pack` (stdpack4, built 2026-11-29). Every newer pack so far has been worse in a boot,
for a different reason each time (table below): pack5 regressed, pack6 typed every fragment output as Float, pack7 fixed
that but adds 238 WGSL parse errors from the newer translator, pack8 has the same shaders as pack7 plus unresolved reasons. pack10 (#2638 `s_getpc_b64` pools, #2643 `index_offset`) is the first pack whose b6 writers have no unresolved bindings and the first with a non-zero b6, but the 3D scene is still black.
stdpack4 is the reference: 41 async pipeline failures and 0 `invalid_module` in a boot, with the known hang shader
skipped by `-SafeSkips`. **Switch only when a boot of the new pack beats stdpack4** on `async_pipeline_failures`, `invalid_module`,
root device errors, skipped indirect dispatches and the hang point (see "Verify a pack"), and the 3D scene renders.

## Rebuild (canonical command)

```powershell
git switch main; git pull --ff-only          # translator = current main
.\tools\build_shader_pack.ps1 -Dump H:\pg6b-pack4\dump -MergeWith H:\pg6b-pack8\merged.wgsl.pack
$env:PLAYGTA6_NATIVE_SHADER_PACK = "<printed merged.wgsl.pack>"; .\tools\play_native.ps1 -Prebuilt
```

It writes `work/shader-packs/<short commit>[-N]/` (never overwrites; `-OutDir` picks another) with `merged.wgsl.pack`
(+ `.reflect.json`), `parts/` (the plain new pack and `pack.json`) and `build-info.json` (the lineage record,
below). Cost: a release build of the translator, a few minutes of translation, ~4 GB of output. `-Verify` runs the offline WGSL check on the result (below); `-DryRun` prints the plan,
the resolved manifest and the `build-info.json` it would write.

**Which dump.** `-Dump` is a directory of stage blobs written by a native boot (`python tools/run_native_boot.py --preset
long --dump-pipelines <dir> ...`) with its `manifest.json`; the translator only packs what the dump holds. The dump in use
is `H:\pg6b-pack4\dump` (2026-11-29, 80,340 blobs -> 40,170 stages). It is the only dump so far, so every pack from
stdpack4 to pack8 re-translates the same 40,170 stages; a pack is better than the last only because the translator is.
A deeper or longer boot gives a dump with more stages: make a new one when the title reaches stages the old dump never saw.

**Which pack to merge over.** The newest *good* merged pack, because it already carries the union of every stage seen so far
(stdpack3's 31,829 merged with stdpack4's 40,170 gave 41,650; adding the pack6/7/8 translation gave 49,148 hashes). Stages missing from the dump (8,978 of the
49,148) are kept from it unchanged and are the stale tail: they keep their old types and bare `unresolved: true` entries
(5,325 "unspecified" bindings in pack8). Merging with nothing gives a pack of only the 40,170 dump stages. `--prefer-first`
(always on in the script) makes the new translation win every hash it has, so an old entry with more resolved bindings never
hides a translator fix. The old pack must have its `.reflect.json` next to it.

**Integer texture slots (#663).** The translator types every non-depth texture `f32`; a native run records each slot
that met an integer view (bound as a zero dummy) in `<run dir>\sample_type_hints.json`. The loop: boot, merge the hints
of every run so far, repack with them, boot again (it reaches further and records new slots), repeat until a run adds none.

```powershell
python tools/merge_sample_type_hints.py <run dir> <run dir> ... -o H:\pg6-hints\merged.json   # uint/sint conflicts: warned, skipped
.\tools\build_shader_pack.ps1 -Dump ... -MergeWith ... -SampleTypeHints H:\pg6-hints\merged.json
```

Browser hints: add `--reflect <merge-with pack>.reflect.json`. Runs before #2419's recorder fix keyed some fragment slots
without the 128 group-0 shift and named a draw's slots under both the vertex and the fragment hash; the flag moves those
onto the pack's texture bindings and drops the rest (`reflect: kept/shifted/dropped/unknown_stage`). The recorder now
keys slots in pack numbering and notes them when the bind group is created, under every pipeline created on its bind
group layout (also before a draw runs), so `--reflect` mostly drops the slots of pipelines that share a layout. A hinted
sampled slot is retyped too: each sample / gather of it becomes the `textureLoad` of the texel(s) point filtering hits
(clamp addressing, explicit LOD rounded to a mip, level 0 otherwise). Depth / compare and sampled cube slots stay `f32`.

Keep real hints files out of the repo (they name the title's shader hashes).

## What the tools do

| Step | Tool | Flags that matter |
|---|---|---|
| translate | `cargo run --release -p playgta6-shaders -- pack-rdna2` | `--manifest <dump>/manifest.json` pairs stages and gives the render-target formats (`rtv_formats`); without it every uint/sint fragment output is typed Float and the pipeline fails (pack6). `--best-effort` records a vertex shader that lacks outputs a paired fragment shader reads as a failure and packs the rest; without it one such pair fails the whole pack (16 failures in pack7/8). `--json` writes the ~145 MB per-stage summary including each unresolved binding's `unresolved_reason` (redirected to `pack.json`), `--jobs N` threads |
| sidecar | `tools/stage_reflection_sidecar.py` | `--unresolved-sources` keeps stages with unresolved bindings (otherwise they get no entry) and reads each binding's `unresolved_reason` directly from `pack.json` into `{"unresolved": "<reason>"}`, `--verify-pack` checks TOC against sidecar |
| merge | `tools/merge_wgsl_packs.py` | `--prefer-first` (above), `--verify` streams the written pack back (UTF-8, SHA-256, TOC vs sidecar), stage conflicts (same hash, different stage) are counted in the report; WGPK v1 while offsets fit in u32, else v2 |
| check | `tools/check_shader_pack.py` (`-Verify` in the script) | naga parse + validate of every module, errors by class with sample hashes; `--samples N`, `--json-out`; exit 1 on any failure (step 4 below) |

`-Manifest` overrides the dump's `manifest.json`, `-Jobs` limits threads. The script warns when the dump has no manifest.

## Verify a pack

Run these on the new `merged.wgsl.pack` and compare with the table (the numbers from stdpack4 are the baseline).

1. **Entry and stage counts, no failures:** the script's `pack.json` (`translated_ok`, `failed`, `failures`) and the merge
   report (`input_entries`, `merged_entries`, `stage_conflicts`; pack6 had 603 conflicts, pack7 2).
2. **Uint fragment outputs** (the manifest/`rtv_formats` check; 0 means the manifest was lost):
   The one-off script is below the list.
3. **Unresolved bindings by reason** (`sidecar_unresolved_by_reason`; all `unspecified` means the reasons were not passed):
   `python tools/program_census.py --pack <pack> --reflect <pack>.reflect.json --json-out census.json` (the markdown on stdout
   has the table "Sidecar unresolved bindings by reason").
4. **WGSL parse errors, offline.** The translator's own `naga_validated` checks the IR before it writes WGSL, so text the
   WGSL parser rejects used to show up only as `invalid_module` async failures in a boot. `python tools/check_shader_pack.py
   <pack>` (or `build_shader_pack.ps1 -Verify`, which writes `<OutDir>\wgsl-check.json`) streams the pack (WGPK v1/v2),
   parses and validates every module with naga (modules that call `pg6_load32` / `pg6_bvh_intersect` without defining them
   get the runtime's RT prelude from `runtime/gpu/rt_bvh.cpp` first, exactly as the web loader and native executor do at
   load time; the translator emits no definitions, so without that every RT module looked broken) and prints the counts by stage and by error class with sample hashes
   (`--samples N`, default 5; `--detail-out f.tsv` also writes hash, stage and the unmasked first message line of every failure, i.e. the identifier names the classes mask; no shader source is printed). Exit 1 if any module fails, 2 on a bad pack or build. Cost: a
   release build of the `check_wgsl_pack` example (`shaders/examples/`), then ~10-25 minutes on all cores for a 4-9 GB pack
   (one run per pack; do not repeat it needlessly). `check_wgsl_pack <pack> --explain <0xhash>` prints one module's unmasked
   front-end message (an identifier name, no source).
   `--tint <tint.exe>` (optional; `tint.exe` is in a Dawn build tree, e.g. `<build>\_deps\dawn_prebuilt-src\bin\tint.exe`)
   also runs every module, with the same RT prelude, through Tint (`tint --format wgsl`), the compiler the native runtime
   really uses, `--jobs` at a time, each with a timeout (`--tint-timeout SECS`, default 30; a timeout is "no verdict", not a
   rejection). Tint is then authoritative: the nesting-depth stand-in gate is off, and the report adds `tint: N ok, M
   rejected`, the Tint classes (message with names and numbers masked), and the modules the two disagree on as their own
   classes: "tint rejects, naga accepts" (by Tint class) and "naga rejects, tint accepts" (by naga class), plus the count
   both reject. `--json-out` gets a `tint` object, `--detail-out` becomes `hash, stage, naga message, tint message,
   agreement` (`tint-only`, `naga-only`, `both-reject`, `tint-unavailable`) for every module naga rejects or Tint does
   not accept. Exit 1 if naga or Tint rejects anything, or Tint timed out; exit 2 if the `tint.exe` cannot validate a
   trivial module. `build_shader_pack.ps1 -Verify -Tint <tint.exe>` passes it through (and writes `<OutDir>\wgsl-check.tsv`). Without `--tint` nothing changes (CI has no Tint). Cost: one `tint.exe` process per module on top of
   the naga pass (about 20 ms each, spread over the cores).
   naga is not Tint: Dawn may reject a few modules naga accepts and the reverse, so read it as a gate and a lead (look a
   sample hash up with `inspect_wgsl_pack.py`), and confirm against `boot-report.json` (`async_failure_kinds.invalid_module`
   (stdpack4: 0, pack7: 238 more), `async_pipeline_failures` (stdpack4: 41), `failed_pipeline_hashes`).
   `inspect_wgsl_pack.py inspect <pack> --verify-wgsl-syntax` only catches known lexical violations, not these.
   Measured 2026-11-30 (all naga parse errors; a boot only builds the pipelines the title asks for, so `invalid_module` there is a subset):
   stdpack4 0 of 41,650 fail (an earlier run without the RT prelude reported 218: 178 `pg6_load32`, 40 `pg6_bvh_intersect`, all
   false positives, the runtime defines them at load time); pack7 before the prelude fix: 7,469 of 49,148 fail (7,196 use an
   identifier that is never declared, 219 `pg6_load32`, 52 `pg6_bvh_intersect`, 2 internal front-end errors; the 271 helper
   ones are the same false positive, not re-measured). The 7,196 undeclared identifiers are all mesh-as-compute modules whose `let` fell out of scope when a barrier was split; #2578 fixed it, and pack9 (`270309d4`) has 0 of them (49,146 of 49,148 ok before the nesting gate below). The 2 internal front-end errors are naga's parser recursion limit (200): a long single-use `v_min3`/`v_max3` chain folds into one nested `min(min(a, b), min(min(...)))` expression (`alu_vector.rs`, `0x151 | 0x154`), 216 and 429 levels deep; Dawn's Tint rejects them too (`maximum parser recursive depth reached`, its limit is 128 open `(`/`[`/`{`), so they are real `invalid_module` pipelines. The checker now reports that cause, and gates the Tint limit as well: pack9 has 2 more modules (fragment, depth 179 and 180) that naga accepts and Tint rejects. Measured against Dawn's real `tint.exe` (`--tint`, same day, ~20 min per pack): stdpack4 41,650 of 41,650 pass in both naga and Tint; pack9 49,144 of 49,148 pass Tint, and the 4 it rejects are all `maximum parser recursive depth reached` (the 2 naga internal errors plus the 2 fragments above), so the depth gate was complete for these packs: no other naga-vs-Tint disagreement.
5. **A boot** (`python tools/boot_summary.py --compare A B`): async pipeline failures, device errors, skipped
   draws/dispatches, hang point, screenshots.

Counting uint fragment shaders (fragment `PsOut` structs with a `u32` render-target output; about 3 s per pack, it
reads only the fragment stages; run from the repo root, pass the pack as the last argument):

```powershell
@'
import re, struct, sys
sys.path.insert(0, "tools"); import wgpk_io
f = open(sys.argv[1], "rb"); _, ver, n, _ = struct.unpack("<4sIII", f.read(16))
toc = list(wgpk_io.iter_toc_chunks(f, ver, n)); uint = 0
for _, h, stage, off, ln in toc:
    if stage != 2: continue
    f.seek(off); m = re.search(r"struct PsOut \{[^}]*\}", f.read(ln).decode("utf8", "replace"))
    uint += bool(m and re.search(r"@location\(\d+\) \w+: (vec\d<)?u32", m.group(0)))
print("uint fragment shaders:", uint)
'@ | python - H:\pg6b-pack8\merged.wgsl.pack
```

## Packs built so far

Build commit is the translator's `main` commit; "inferred" means worked out from the build worktree or file times.
Hashes of old-only stages are carried from the merge input. Sizes are `merged.wgsl.pack`.

| Pack | Built | Build commit | Dump / merged over | Hashes (v/f/c), uint FS | Unresolved bindings | Status |
|---|---|---|---|---|---|---|
| stdpack2 | ~2026-11-28 | after #2118 | earlier dump | not recorded | not recorded | Not kept. Compute layouts still 32-42 storage buffers (limit 16) |
| stdpack3 | ~2026-11-29 | main before #2345/#2349/#2363 | dump from `C:\pg6b`; merged 31,829 | 27,528 stages std; merged 31,829 | not recorded | Replaced; `C:\pg6b\stdpack3` may be gone |
| **stdpack4** | 2026-11-29 | ~`917a0334` (inferred; includes #2345/#2349/#2363) | `H:\pg6b-pack4\dump`; std 40,170 over stdpack3 merged (no `--prefer-first`) | 41,650 (11,458/18,505/11,687), uint FS 381; v2, 9.4 GB | 74,859, all `unspecified` | **Play pack** |
| pack5 (stdpack5) | 2026-11-29 | main + #2388/#2389 | fresh dump, `build_shader_pack.ps1` | not recorded | not recorded | Deleted: regressed (async fails 42 -> 242, root errors 320 -> 191,906, host access violation at 1234 s) |
| pack6 | 2026-11-30 15:29 | `c2e4b489` | `H:\pg6b-pack4\dump` **without the manifest**; over stdpack4 (inferred) | 49,148 (11,458/17,902/19,788), uint FS **0**; v1, 4.05 GB | 73,518, all `unspecified` | Not used: every fragment output Float, visibility pipeline fails (RG32Uint target) |
| pack7 | 2026-11-30 17:19 | `2922c47d` + #2567 (`d144f27b`) | `H:\pg6b-pack4\dump` with manifest + `--best-effort` | 49,148 (11,458/18,507/19,183), uint FS 645; 4.04 GB; std alone 40,170 stages, 16 failed | 73,510, all `unspecified` | Not used: +290 async fails (238 `invalid_module` parse errors: unresolved in shift/or, NaN literal). The visibility pass draws (18,787 draws) but no 3D content |
| pack8 | 2026-11-30 19:24 | `6233b48b` + #2572 (`4a9656cd`) | `H:\pg6b-pack4\dump` with manifest; over pack6 | same shaders as pack7 (49,148, uint FS 645); sidecar 183 MB | 73,510: dynamic_offset_unbounded 64,276, unspecified 5,325, unsupported_salu_op 2,070, cfg_join_conflict 1,006, descriptor_loaded_from_cbv_or_buffer 809, vgpr_spill_untracked 22, loaded_from_unknown_ptr 2 | Analysis pack (reasons for the unresolved bindings that block the b6 writers); not played |
| pack9 | 2026-11-30 21:22 | `270309d4` (includes #2578, #2581, #2582) | `H:\pg6b-pack4\dump` with manifest + `--best-effort`; over pack8 | 49,148 (11,458/18,507/19,183), uint FS 645; 4.0 GB; std alone 40,167 stages (3 compute skipped: writable binding without source) | 73,740: dynamic_offset_unbounded 65,407, unspecified 4,481, unsupported_salu_op 2,071, cfg_join_conflict 842, descriptor_loaded_from_cbv_or_buffer 824, loaded_from_unknown_ptr 94, vgpr_spill_untracked 21 | Boot (600 s, menu-to-ingame, `--live-executor`, hang shader skipped): 1 `invalid_module` (pack7: 238), 91 async pipeline failures (47 storage-buffer, 32 storage-texture, 6 uniform, 5 sampled-texture stage limits), 381 root device errors, 0 lost, visibility FS `0x5ee5cc8022e7958a` executes 5,421 draws from present 3704 (111 s); 3D frames ~2.8 s each; not the play pack |
| pack10 | 2026-12-01 | `a7b8d419` (includes #2638, #2643) | `H:\pg6b-pack4\dump` with manifest + `--best-effort`; over pack9 | 49,148 (11,458/18,507/19,183), uint FS 645; 3.9 GB; std alone 40,166 stages (4 compute skipped: writable binding without source) | 70,327: dynamic_offset_unbounded 64,612, unspecified 4,481, descriptor_loaded_from_cbv_or_buffer 651, cfg_join_conflict 447, loaded_from_unknown_ptr 118, vgpr_spill_untracked 14, unsupported_salu_op 4; 1,046 `index_offset` bindings | Checker with `-Tint`: 49,148 of 49,148 ok in naga and Tint (pack9: 4 Tint rejects). Boot (600 s, menu-to-ingame, `--live-executor`, hang shader skipped; harness main `a7b8d419` with the #2633 parity monitor removed locally): 0 `invalid_module`, 92 async pipeline failures (stage limits), 394 root device errors, 0 lost; **b6 no longer all zero** (4.9% of 11.8 M dwords non-zero at present 3300, 5 of 45 MiB chunks written), 8 of 9 tracked writers dispatch with no null binds, but the visibility FS `0x5ee5cc8022e7958a` still has NO COVERAGE for every probed draw and the screenshots stay black; not the play pack |

Notes on the table: pack6, pack7 and pack8 have the same 49,148 hashes (new std over the stdpack4 union), so which of
pack6 or stdpack4 each was merged over cannot be told from the files; pack8's merge input is as reported by its builder.
Tool fixes that shaped the lineage: #2411 `build_shader_pack.ps1`, #2414 `--prefer-first`, #2567 manifest + best-effort,
#2572 unresolved reasons. Before them packs were built by hand (`pack-rdna2`, sidecar, merge) and nothing recorded the inputs.

## Record the lineage: `build-info.json`

`build_shader_pack.ps1` writes `<OutDir>\build-info.json` (status `started` while building, `done` at the end) with the
translator commit and whether the tree was dirty, the dump, the manifest, each merge input (path, bytes, mtime), the flags
(`best_effort`, `prefer_first`, `unresolved_sources`, `unresolved_reasons`, `jobs`) and the output paths. Add one row to the
table above for every pack worth keeping, then delete packs you will not use (4 GB each; `python tools/disk_report.py`).
Packs built before this existed have no record: this page is it.
