# Dynamic descriptor heap view: binding ABI for `dynamic_offset_unbounded` (#2419)

Status: **proposal**. The runtime half is in `runtime/gpu/dyn_heap_arena.{h,cpp}` (tests: `tests/test_dyn_heap_arena.cpp`)
for buffers, and in `runtime/gpu/dyn_index_chain.{h,cpp}` (tests: `tests/test_dyn_index_chain.cpp`) for textures and
samplers (section 6).
The buffer half is wired into the state bridge behind the boot option `dynamic_descriptors` (default off; section 5). The translator half (`shaders/`) is Marc's call, and nothing changes until the
reflection shape below is agreed on #2419.

## 1. The problem

- `dynamic_offset_unbounded` means that a stage loads a descriptor from a table or heap at an offset computed at run time,
  and the translator cannot bound that offset. Typical sources: an index read from a buffer (bindless), an index per
  workgroup, or SM 6.6 `ResourceDescriptorHeap[i]` where `i` comes from data.
- Example: the instance/LOD cull `006bb1ae`.
  - It reads a heap index from a heap buffer (`b9`), shifts it by 5 (32-byte slots) and `s_load`s the V# words from the
    implicit heap-base SGPR at that offset.
  - The translator reflects that word read as a 256-byte `root_descriptor` uniform at the heap SGPR (`b4`) and clamps the
    index to 64 dwords.
  - It rewrites the V# from structured to raw, then reads that buffer through `s_buffer_load` (`b5`, the item count) and
    `buffer_load` (`b10`). Both are reflected `unresolved` and bound as zero dummies, so the stage writes nothing.
  - `f56a7bf6` and `08fc4c3c` (`b6`/`b12`) follow the same pattern.
- So `b4` is not a runtime bug of its own. Binding real heap words there would only expose slots 0 to 7, and the index is
  data-dependent. With this ABI, `b4` is replaced by `pg6_dyn_word`.
- Scale, in the pack `bafd423c-hints2`:

  | Stage | Texture | Sampler | `read_only_storage` | `uniform` | Stages with at least one |
  |---|---:|---:|---:|---:|---:|
  | compute | 4,759 | 0 | 298 | 123 | 4,053 |
  | fragment | 17,105 | 1,297 | 0 | 0 | 6,702 |
  | vertex | 337 | 0 | 0 | 0 | 307 |

  Buffers are the small part, but they are the part on the GPU-driven geometry path. Textures need a different route
  (section 6).

## 2. Constraints

- WebGPU core has no bindless, no binding arrays and no buffer device addresses. A stage reaches only the buffers bound
  in its at most 4 bind groups.
- `maxStorageBuffersPerShaderStage` is 8 by default. The cull stages already use 5 to 7.
- `maxStorageBufferBindingSize` is capped at 512 MiB by the worker.
- So a buffer picked at run time has to live inside one buffer that is bound up front.
- The RT C3 arena (`docs/RAYTRACING_DESIGN.md` section 3: 4 x 512 MiB plus a directory plus stats, 6 storage bindings,
  64 KiB pages) is too wide for these stages, and its pages are filled from guest memory. Some of the buffers here are
  written on the GPU.
- The native executor runs the same packs on Dawn, so it has the same limits. The console uses real bindless. Per the
  browser-first rule, this ABI targets WebGPU core only.

## 3. Design: V# addresses resolved through a resource arena

The stage keeps the V# words as run-time values, exactly as the hardware does. The runtime makes the buffers those words
can name resident in one read-only arena, and publishes a sorted VA-to-arena range table. A WGSL prelude owned by the
runtime resolves a V# base address against that table. Because the lookup is keyed by address, how the V# was obtained
does not matter: heap or table slot at a dynamic offset, words loaded from a CBV or buffer, or a CFG join of different
descriptors. This covers `descriptor_loaded_from_cbv_or_buffer` and `cfg_join_conflict` buffers too.

**Bindings** (group 3; the translated stages use only group 0; RT C3 keeps 16-21):

| Binding | Name | Type | Content |
|---|---|---|---|
| 24 | `pg6_dyn_meta` | `array<u32>`, read storage | header, heap words, ranges (below); one per shader-visible resource heap |
| 25 | `pg6_dyn_arena` | `array<u32>`, read storage | resident buffer resources, 256-byte aligned |
| 26 | `pg6_dyn_ctx` | uniform, 32 bytes | `base_byte: array<vec4<u32>, 2>`: byte offset in the heap words of the table (or heap start) that the stage's base `k` names, per dispatch |

**`pg6_dyn_meta` layout** (dwords):

- `[0..8)` header:
  - `magic` = `0x48443650` (`"P6DH"`), `version` = 1;
  - `heap_slots`, `words_dw` (= 8);
  - `range_count`, `ranges_dw`;
  - `arena_bytes`, and one reserved dword.
- `[words_dw, words_dw + heap_slots * 8)`: the console descriptor words of the heap, 32 bytes per slot. These are the
  words `descriptor_words.cpp` already writes into title memory.
- `[ranges_dw, ranges_dw + range_count * 4)`: ranges `{va_lo, va_hi (bits 47:32), bytes, arena_byte_offset}`. They are
  sorted by VA and do not overlap.

**Prelude** (`dyn_heap::kPreludeWgsl`; validated with naga 30). The loader prepends it the same way as the RT prelude.

- `pg6_dyn_word(base_id, byte_off) -> u32`: one dword of a table or heap slot. Reads past the heap return 0.
- `pg6_dyn_resolve(vs: vec4<u32>) -> vec2<u32>`: returns `(arena byte offset, valid bytes)` for the V# base. It
  binary-searches the ranges.
  - It keeps any delta the stage added to the base.
  - The bound is `min(resident bytes past the base, V# size)`. The V# size is `num_records * stride` for a structured
    V# (stride != 0 and `oob_select` != 3), else `num_records`.
  - It returns `(0, 0)` when the base is not resident.
- `pg6_dyn_load32(r, byte_off) -> u32`: a dword read with raw-buffer out-of-bounds semantics (0 out of bounds).
- CPU twins are `dyn_heap::twin_word`, `twin_resolve` and `twin_load32`, and the unit test pins them.

**Coherency.**

- The arena is a snapshot taken before the dispatch.
- A resource is copied into its arena range when it is placed, and again before the next dyn dispatch after a compute
  dispatch bound it writable (an earlier cull pass). The copy runs on the GPU before the dispatch.
- A CPU upload into a resident resource (shadow flush of a CPU-visible buffer, execute-time `CopyBufferRegion`) is
  written into its arena range too, as a queue write next to the upload itself. Nothing is re-copied per command list.
- So GPU-written inputs are seen, and unchanged resources cost nothing.
- Writes by the same dispatch through another binding are not visible through the arena. On hardware that would be a
  race without a barrier anyway. Render-pass storage writes are not tracked.

**Residency policy** (runtime):

- The candidates are the buffer resources the bound heap's buffer descriptors name (`dyn_heap::collect_heap_buffers`),
  deduplicated, in slot order. They are rescanned only when the heap's generation changes.
- Only candidates that hold content are selected: ones a CPU upload or a compute dispatch wrote since boot. A buffer
  nothing wrote reads 0 through the arena or without it. The most recently written come first; a resource above a
  quarter of the budget is left out (`oversized`), and the selection stops at the budget (`over_budget`). It is
  recomputed at most once per command list, when the candidates or the written set changed.
  - The reflection has no bound on the slots a stage can reach (the index is data), so this is the narrowest set the
    runtime can prove without the translator. A per-dispatch set needs an index chain for buffer V#s in the
    reflection (section 6.3's evaluator could run it where the index is draw-uniform).
- The arena is sized to the selection: a power of two from 4 MiB up to the budget (default 256 MiB, at most 512 MiB),
  replaced by a larger buffer when the selection outgrows it. LRU eviction runs across dispatches and never evicts
  something the current dispatch wants.
- At most 64 resources (32 MiB) are placed per dispatch; the rest wait for later dispatches (`deferred`).
- Skips are counted by reason: `empty`, `too_large`, `overlap` (aliased placed resources: the first one wins),
  `arena_full`, `deferred`. A skipped buffer reads as 0, the same as today.
- Lifetime: a copy's source is pinned in the list before its copy bind group is made, and a copy whose source was
  released meanwhile is dropped. A replaced meta or arena buffer and the group-3 bind groups over it, and the copy and
  group-3 bind groups the bounded caches evict, are destroyed only once no unexecuted command list records them.
- Boot report: resident resources and bytes, copies and bytes, evictions, skips by reason, selection counts, arena
  grows, mirrored uploads and bytes, dropped copies.
- Binding a small set of real buffers directly instead of copying needs one binding per buffer, and the stage has one
  arena binding (WebGPU core has no buffer arrays). It is not done.

## 4. Reflection contract (proposal for `shaders/`)

Stage level, next to `ro_pack` and `st_spill` (sidecar version 4):

```json
"dyn_heap": {
  "version": 1,
  "bases": [ {"user_sgpr": 7}, {"user_sgpr": 4} ],
  "words": true,
  "buffers": true
}
```

- `bases[k]` is the SGPR the stage's descriptor loads start from. It is either the SM 6.6 implicit resource-heap SGPR
  or a descriptor-table pointer SGPR.
- The runtime fills `pg6_dyn_ctx.base_byte[k]`: 0 for the heap, or the table's first slot times 32. It gets the table
  slot from the root table handle, the same way the existing table joins do.
- `words` is set when the stage reads raw descriptor words. `buffers` is set when it accesses buffers through
  `pg6_dyn_resolve`.

The three bindings are listed like the other runtime-provided bindings:

```json
{"group": 3, "binding": 24, "kind": "read_only_storage", "source": {"dyn_heap": "meta"}},
{"group": 3, "binding": 25, "kind": "read_only_storage", "source": {"dyn_heap": "arena"}},
{"group": 3, "binding": 26, "kind": "uniform", "min_binding_size_bytes": 32, "source": {"dyn_heap": "ctx"}}
```

Lowering, to be decided by the translator:

1. An `s_load_dword*` whose base is a `bases[k]` SGPR, at an unbounded offset, becomes `pg6_dyn_word(k, off + 4 * i)`
   per dword. Today's uniform `root_descriptor` on the heap SGPR (`b4`) becomes the same call, and that binding
   disappears.
2. A buffer access through a V# that is not resolved statically becomes `let r = pg6_dyn_resolve(vsharp)` at the V#
   definition (hoisted, one search per V#) and `pg6_dyn_load32(r, offset)` per dword. This covers
   `s_buffer_load_dword*`, `buffer_load_dword*` and `buffer_load_format_x` on 32-bit formats.
3. Version 1 is read-only. Writable dynamic buffers and atomics stay a failure (`writable binding without source`).
   Typed formats other than 32-bit stay `unresolved`.
4. If the three added bindings push the stage over a stage limit, it keeps today's `unresolved` bindings and reports
   `limit_violations`.

## 5. Runtime work

| Step | What | State |
|---|---|---|
| R1 | Planner: residency, LRU, version copies, meta packing, heap scan, prelude and CPU twins, tests | **done** (#3066) |
| R2 | Reflection parse of the `{"dyn_heap": ...}` binding sources (group 3, 24-26) and the layout join (compute only) | **done**, behind boot option `dynamic_descriptors` (default off) |
| R3 | Bridge (`gpu/dyn_heap_bridge.h`, `gpu/state_bridge_dyn_heap.cpp`): device-wide meta / arena / ctx buffers, heap words re-read when the heap or its generation changes (at most once per command list, changed runs written), selection of the written candidates, arena sized to it, arena copies through the ro_pack compute copy pipeline before the dispatch, CPU uploads mirrored, group-3 bind group. Content version = serial of the last compute dispatch that bound the buffer writable. `pg6_dyn_ctx` is all zero: every base is taken as the heap start (a table base is counted, not resolved). No worker change: the translator prototype (#3068) inlines the prelude | **done (prototype)** |
| R4 | Boot-report counters (`"dyn_heap"` in the native report and the browser diagnostics); browser run of the cull chain | counters **done**; run results on #2419 |
| R5 | Optional: a read-write fault log (compute only) for VAs that are not resident; writable dynamic buffers | later |

## 6. Textures and samplers: draw-uniform index chains

Textures cannot live in a buffer arena, and WebGPU core has no bindless textures and no texture binding arrays. This
section covers the 22,201 textures and 1,297 samplers.

### 6.1 What the pack has

From the reflection of `bafd423c-hints2`:

- **Stages:** 10,857 stages have at least one dynamic texture or sampler: 6,702 fragment, 3,848 compute, 307 vertex.
- **Dynamic textures per stage:**

  | Count | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | Stages | 5,584 | 2,323 | 857 | 1,374 | 467 | 190 | 43 | 16 |

- **Dimensions:** 17,621 `2d`, 4,542 `2d-array`, 38 `cube`. 20 are `depth`; the rest have no sample type, so they are
  float.
- **Samplers:** 679 stages have dynamic samplers, 1 to 3 each. 676 of those stages also have dynamic textures.
- **Other textures in the same stages:** 56,024 table, 17,165 `cbv_indexed_resource_heap`, 4,005
  `lane_indexed_resource_heap`. A stage with dynamic textures can have up to 40+ textures in total.

The reflection does not say how the index is formed, so the T# loads were classified from the stage binaries. This was
a local analysis; only counts are published.

- It covers 7,220 of the 10,857 stages. The rest are not in the analysed dump.
- **Clean stages:** 3,292 stages have no other heap-indexed texture. There, every dynamic `s_load_dwordx8` that feeds an
  image instruction's T# belongs to one of these bindings. There are 26,083 such loads for 9,582 bindings, because the
  same descriptor is loaded on several paths.
- RDNA2 keeps every T# in SGPRs, so the index is always at least wave-uniform. "Per-pixel divergent" exists only as a
  waterfall loop (`v_readfirstlane`).

| Shape of the heap byte offset (clean stages; each load counted once) | Loads | Share |
|---|---:|---:|
| `CBV[sgpr + k] << 5` (`s_add_i32`, `s_buffer_load_dword`, `s_lshl_b32`) | 20,099 | 77.1% |
| `CBV[sgpr] << 5` | 2,909 | 11.2% |
| other single-CBV shapes (`CBV[k]`, `CBV[k * k2]`, masks), or no load (`sgpr << 5`, constants) | 338 | 1.3% |
| two to four CBV levels (`CBV[CBV[...] * k + k] << 5`, with `and`/`or`/`shr`/`bfe`) | 385 | 1.5% |
| loop-varying: the offset changes per loop iteration (light, decal or layer lists) | 1,791 | 6.9% |
| per-wave (`v_readfirstlane` waterfall) | 520 | 2.0% |
| other (`m0`, `vcc`, `exec`-derived) | 43 | 0.2% |

- **By stage:** 2,817 of the 3,292 clean stages (86%, 8,313 bindings) have only draw-uniform loads. 447 stages have a
  loop-varying load. 8 have a per-wave load.
- **Index sources:** in every draw-uniform shape the CBV's V# comes from a descriptor table, and `sgpr` is a user SGPR
  that is not written in the stage. So the CPU can compute the index before the draw from the root arguments and guest
  memory, as long as the CBV is CPU-written.

### 6.2 Options

| Option | What | Coverage (clean-stage loads) | Cost |
|---|---|---:|---|
| (a) Per-draw resolution | The translator emits the offset as a chain. The runtime evaluates it per draw, looks up the heap slot and binds that view at the binding's fixed slot. | 91.0% (all draw-uniform shapes) | No shader change apart from the reflection. Each distinct choice is one bind group, keyed by slot and slot generation. |
| (a2) Loop window | For loop-varying chains: evaluate the chain for `i = 0..M-1`, bind M views, and let the shader pick one with a `switch` on `i`. Iterations from M on read the dummy. | +6.9% | Shader change. Uses M of the `maxSampledTexturesPerShaderStage` slots (16 guaranteed; the worker asks for the adapter value, capped at 256). |
| (b) Texture arrays by (format, size) class | Copy the textures the heap names into `texture_2d_array`s per (format, size, mips) class, with an indirection table. | Per-wave and loop cases | A copy per heap texture, a large VRAM cost, and every class array is bound to every stage. All layers of an array must share size and format, so classes split. Not worth it for 2% of the loads. |
| (c) Dummy with counters | Today's behaviour, now counted by reason. | Rest | None. |

**Recommendation:** (a) now, and (c) for whatever (a) refuses.

- Most of (a) needs no new runtime path. `cbv_indexed_resource_heap` with `index_offset: {user_sgpr, stride: 1}` already
  computes `CBV[byte_offset + (rc & ~3)]`. That equals `CBV[(rc + k) & ~3]` when `k % 4 == 0`, so `CBV[sgpr + k]` is
  `byte_offset: k`.
- So the translator could resolve about 88% of these loads today by accepting the `s_add_i32 sgpr, k` (and the plain
  `sgpr`) form in front of the CBV load.
  - Why the `CBV[sgpr]` loads stay unresolved today is not known (perhaps the `s_and_b32 -4` guard or the SGPR join).
    Worth a look on the translator side.
- The general chain (section 6.3) covers the rest: deeper CBV chains, non-multiple-of-4 adds, and `bfe`/`and`/`or`
  masks. It replaces the fixed depth-1 `cbv_index_offset` shape.
- (a2) is the follow-up for the 447 stages with light or decal loops. (b) stays unscheduled.

### 6.3 Index chain ABI (proposal for `shaders/`)

Per binding, next to `source`, for a `texture` or `sampler` that would otherwise be `dynamic_offset_unbounded`:

```json
{"group": 0, "binding": 3, "kind": "texture", "view_dimension": "2d",
 "source": {"index_chain": {
   "version": 1,
   "heap": "resource",
   "cbvs": [ {"user_sgpr": 4, "table_byte_offset": 64} ],
   "ops": [ ["sgpr", 12], ["const", 16], "add", ["cbv", 0], ["const", 5], "shl" ]
 }}}
```

- **`ops`:** a postfix program over u32 values with SALU semantics (wrap-around; shift amounts `& 31`). Its result is
  the heap byte offset the stage's `s_load` reads, that is the SMEM `soffset` plus the instruction's immediate offset.
  - `["const", k]` and `["sgpr", s]` push a value. `s` is a user SGPR that the bridge joins to a root-constant dword.
  - `["cbv", r]` pops a byte offset and pushes the dword of `cbvs[r]` at `offset & ~3`.
  - `add sub mul shl shr ashr and or xor min max bfe` pop `b`, then `a`, and push `a op b`.
    - `min`/`max` are unsigned.
    - `bfe` is `s_bfe_u32`: `b = offset | width << 16`.
- **Limits:** 48 ops, stack depth 8, 8 CBV reads, 4 CBV refs.
- **`cbvs[r]`:** the CBV reference shapes `cbv_indexed_*` already uses: `{"user_sgpr", "root_descriptor": true}`,
  `{"user_sgpr", "table_byte_offset"}` or `{"user_sgpr", "root_constants": true}`.
- **`heap`:** `"resource"` or `"sampler"`. The resource heap has 32-byte slots, the sampler heap 16-byte slots.
- **Lowering:** none. The binding stays an ordinary `texture_*` or `sampler` at its group-0 slot. Only the reflection
  changes, so a runtime without this feature behaves exactly as today.
- **Not emitted:** for loop-varying and per-wave offsets, and for chains that read a buffer through a V# that does not
  come from a table or root parameter. These keep `dynamic_offset_unbounded`.

**Runtime** (`dyn_index::DrawResolver`, behind `Options::enabled`, default off):

1. Validate the program: stack depth, CBV refs and limits.
2. Evaluate it against the draw's root arguments. `Inputs::sgpr` reads root-constant dwords; `Inputs::cbv_dword` reads
   guest memory through the root CBV, the table slot's CBV or the root constants, as `read_cbv_dword_at` does today.
3. Turn the heap byte offset into a heap slot. It must be aligned to the heap increment and inside the heap.
4. Check the slot:
   - A texture binding needs an SRV texture whose dimension can make the binding's view: a `2d` view of a 1-layer
     array, a `2d-array` view of a 2D texture or a cube, a `cube` view of a 6-layer array.
   - A sampler binding needs a sampler.
5. Return one choice per binding, plus a bind-group key over (binding, slot, slot generation).

When the runtime refuses, the binding gets the dummy and the reason is counted: `disabled`, `no_program`,
`bad_program`, `sgpr_unavailable`, `cbv_unavailable`, `gpu_written` (the CBV was written on the GPU in the frame),
`no_heap`, `misaligned`, `out_of_range`, `empty_slot`, `wrong_kind`, `dimension_mismatch`.

| Step | What | State |
|---|---|---|
| T1 | Chain validation and evaluation, heap slot to view or sampler, per-draw resolver and key, counters, tests | **done** (`dyn_index_chain`) |
| T2 | Reflection parse of `index_chain`, and the join from SGPR to root constant and from CBV ref to root parameter (reusing the `cbv_indexed_*` join) | **done** (`dyn_index_join`), behind boot option `dynamic_descriptors` (default off; `PG6_DYN_INDEX_CHAIN=0\|1` overrides) |
| T3 | Bridge: the joined chain makes the binding heap-indexed; the bind-group compiler evaluates it per draw (`heap_byte_offset`) and binds the slot it names, keyed by the offset; counters `"index_chain"` inside `"dyn_heap"` (totals, last frame, max per frame, fallbacks by reason) | **done** (no slot kind / dimension check yet: an incompatible slot binds what `table_entry` makes of it) |
| T4 | Translator: `CBV[sgpr + k]` into the existing `cbv_indexed_resource_heap` (no runtime change); then `index_chain` for the rest | Marc |
| T5 | Optional: (a2) loop window | later |
