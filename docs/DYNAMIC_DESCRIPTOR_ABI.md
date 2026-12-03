# Dynamic descriptor heap view: binding ABI for `dynamic_offset_unbounded` (#2419)

Status: **proposal**. The runtime half is in `runtime/gpu/dyn_heap_arena.{h,cpp}` (tests: `tests/test_dyn_heap_arena.cpp`).
It is not wired into the state bridge yet. The translator half (`shaders/`) is Marc's call, and nothing changes until the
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
- For each resource whose content version changed (CPU upload or GPU write), the runtime encodes a `copyBufferToBuffer`
  from the resource's own buffer into its arena range, outside the pass.
- So GPU-written inputs (an earlier cull pass) are seen, and unchanged resources cost nothing.
- Writes by the same dispatch through another binding are not visible through the arena. On hardware that would be a
  race without a barrier anyway.

**Residency policy** (runtime):

- The candidates are the buffer resources the bound heap's buffer descriptors name (`dyn_heap::collect_heap_buffers`),
  deduplicated, in slot order. They are rescanned only when the heap's generation changes.
- The arena has a budget (default 256 MiB, at most the adapter limit and 512 MiB). LRU eviction runs across dispatches
  and never evicts something the current dispatch wants.
- Skips are counted by reason: `empty`, `too_large`, `overlap` (aliased placed resources: the first one wins),
  `arena_full`. A skipped buffer reads as 0, the same as today.
- Boot report: resident resources and bytes, copies and bytes, evictions, skips by reason.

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
| R1 | Planner: residency, LRU, version copies, meta packing, heap scan, prelude and CPU twins, tests | **done** (this PR) |
| R2 | Reflection parse of `dyn_heap` (v4), behind `BridgeOptions::dyn_heap` (default off) | after agreement on #2419 |
| R3 | Bridge: per-heap meta buffer (rebuilt on heap generation), arena buffer, ctx per dispatch, copies before the pass, group-3 bind group; worker: prelude prepend | after R2 |
| R4 | Boot-report counters; browser run of the cull chain (`006bb1ae` -> `f56a7bf6` -> mesh args non-zero) | after the translator emits it |
| R5 | Optional: a read-write fault log (compute only) for VAs that are not resident; writable dynamic buffers | later |

## 6. Not covered: dynamic textures and samplers (most of the count)

Textures cannot live in a buffer arena, and WebGPU core has no texture binding arrays. Two routes, both proposals:

- **Draw-uniform index chain (exact):** most of these indices are wave-uniform (SGPR). If the translator emits the index
  as a short chain over sources the CPU can read, the runtime evaluates it per draw from guest memory and binds that
  descriptor.
  - The sources are a root constant, a CBV dword, and a dword of a buffer named by a table or heap V#. This extends
    `cbv_index_offset` by a buffer-dword step.
  - It refuses (binds a dummy, counted) when a buffer in the chain was written on the GPU in the frame.
- **Lane-varying indices:** these stay `lane_indexed_*` (binding-array windows, off by default).
