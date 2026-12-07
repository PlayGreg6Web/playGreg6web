# Wasm64 ↔ JS Host ABI (`runtime/` ↔ `web/loader.js`)

ABI version is defined in `runtime/abi/playgta6_abi.h` (`playgta6::kAbiVersion = 1`).

## Required Browser Capabilities
- `self.crossOriginIsolated === true` (`SharedArrayBuffer` enabled)
- `navigator.gpu` (WebGPU on `OffscreenCanvas`)
- WebAssembly `memory64` (Wasm64, built via Emscripten `-sMEMORY64=1 -pthread`)

## Host Imports (`env`)
Declared in `runtime/os/os_shim.cpp`:

| Function | Signature | Purpose |
| :--- | :--- | :--- |
| `host_log` | `(ptr: i64, len: i64) -> ()` | UTF-8 log line to console / progress channel |
| `host_httpfs_open` | `(path_ptr: i64, path_len: i64) -> i32` | Open relative `/data/` path; returns handle `>= 0` or `-1` |
| `host_httpfs_read` | `(handle: i32, offset: i64, dst_ptr: i64, len: i64) -> i64` | Range read via `io_worker.js` |
| `host_httpfs_close` | `(handle: i32) -> ()` | Close virtual file handle |
| `host_httpfs_readv` | `(items_ptr: i64, count: i64) -> i32` | Optional. Batch of `count` (<= 16) range reads, 40-byte items `{i32 handle, i32 pad, u64 offset, u64 dst, u64 len, i64 result}`; `result` is written back per item. Several requests stay in flight on the calling thread. Returns `-1` when the host cannot run the batch (the runtime then reads the items one by one) |
| `host_wgpu_submit` | `(cmd_ptr: i64, cmd_len: i64) -> ()` | Forward binary command buffer to `wgpu_worker.js` |
| `host_wgpu_device_generation` | `() -> i32` | Optional. The GPU worker's device recovery generation (GpuRing header word 8, `wgpu_recovery_gen.js`), bumped after each WebGPU device-loss recovery; `0` without a ring. The runtime's `gpu/device_generation.h` polls it at submit |

## Shared Input Block (`InputState`, 40 bytes)
Written into a `SharedArrayBuffer` by `web/input/input_bridge.js` (`Int32Array` / `Float32Array`) matching `playgta6::InputState`:
- `0..4`: `seq` (`u32`, incremented via `Atomics.add` after each update)
- `4..8`: `buttons` (`u32` bitmask)
- `8..12`: `mouse_dx` (`i32`)
- `12..16`: `mouse_dy` (`i32`)
- `16..40`: `left_stick_x/y`, `right_stick_x/y`, `left_trigger`, `right_trigger` (`6 × f32`)

## Recompiled Guest Code (`GuestState`, 704 bytes)
Lifted x86-64 functions (`recomp/src/lift`) run on a guest CPU state matching `playgta6::GuestState` (little endian, one per guest thread):

| Offset | Size | Field |
| :--- | :--- | :--- |
| `0` | `16 × 8` | `gpr[16]`: `rax rcx rdx rbx rsp rbp rsi rdi r8..r15` (x86 encoding order) |
| `128` | `8` | `rip` (reserved for the runtime; lifted code does not maintain it) |
| `136` | `8 × 1` | `flags`: `CF PF AF ZF SF OF DF pad`, each `0` or `1` |
| `144` | `8` | `fs_base` |
| `152` | `8` | `gs_base` (TEB on Win64) |
| `160` | `16 × 16` | `xmm0..xmm15` = bits `0..127` of `ymm0..ymm15` (low qword first) |
| `416` | `16 × 16` | `ymm_hi`: bits `128..255` of `ymm0..ymm15` (low qword first) |
| `672` | `4` | `mxcsr` (initialise to `0x1F80`, `kGuestMxcsrDefault`) |
| `676` | `4` | reserved (zero) |
| `680` | `8` | `dispatch_ring`: the runtime's `Pg6DispatchRing*` for the thread running the state, or null (set by the runtime; see [Indirect-call inline cache](#indirect-call-inline-cache)) |
| `688` | `8` | `resume_rip`: where a pending context restore continues |
| `696` | `1` | `unwind_pending`: `1` while a context restore (exception unwind, `longjmp`) propagates |
| `697` | `7` | reserved (zero) |

The layout is append-only: fields are only ever added at the end (bumping the size), existing offsets never move. The runtime zero-initialises a new thread's state except `rsp`, `gs_base` and `mxcsr = 0x1F80`. Legacy-SSE instructions leave `ymm_hi` untouched; VEX-128 instructions zero the destination's `ymm_hi`, exactly like hardware.

Calling convention:
- Every lifted function is `void sub_<VA-hex>(GuestState* state)` (`LiftedFn`); arguments and results travel in the state per the Win64 ABI (`rcx rdx r8 r9` / `xmm0..3`, fifth argument at `rsp + 40` on entry, result in `rax` / `xmm0`).
- The guest stack lives in guest memory and is addressed through `rsp`. A direct `call T` pushes the return address and calls `sub_T(state)`; `ret [imm16]` pops it (unchecked) and returns, so host and guest call stacks stay in lockstep.
- Lifted code turns a guest virtual address into a host address with the translation of the [Guest Address Space](#guest-address-space) (`fs:`/`gs:` operands add `fs_base`/`gs_base` to the guest address first). The `GuestState` pointer itself is a host pointer.
- Context restores (`RtlRestoreContext`, the end of `RtlUnwindEx`, `longjmp`) continue at an arbitrary `rip` inside a function while host frames of the abandoned guest frames are still active. The runtime writes the restored registers into the state, sets `resume_rip` and `unwind_pending = 1` and returns. Every lifted activation (and every runtime frame that called guest code) seeing `unwind_pending` after a call returns to its caller immediately, without writing registers back; the activation whose entry `rsp` lies above the restored `rsp` clears the flag, reloads its registers from the state and branches to the block at `resume_rip`.

Runtime helpers (C linkage, defined by the runtime, all take the state pointer first):

| Function | Signature | Contract |
| :--- | :--- | :--- |
| `__playgta6_indirect_call` | `(state: ptr, target: i64) -> ()` | Run the guest code at `target` as if called (return address already pushed); returns when it executes `ret`. Used for indirect `call`/`jmp`, IAT calls and unresolved switch targets. |
| `__playgta6_trap` | `(state: ptr, va: i64) -> !` | Trap instruction, invalid/unmapped code, or code after an assumed non-returning call at `va`. |
| `__playgta6_unimplemented` | `(state: ptr, va: i64) -> !` | The instruction at `va` could not be lifted. |
| `__playgta6_divide_error` | `(state: ptr, va: i64) -> !` | `#DE` from `div`/`idiv` at `va`. |
| `__playgta6_indirect_call_ic` | `(state: ptr, target: i64, site: ptr) -> ()` | Miss path of an inline-cached call site: as `__playgta6_indirect_call`, and repoints the site word when `target` may be cached. |
| `__playgta6_ic_tick` | `(state: ptr, target: i64) -> ()` | A cache hit made the ring's `untold` reach 256: hands the batch to the dispatch filter's tick (may leave like the observer). |

CPU identification helpers take only the state pointer, `(state: ptr) -> ()`. Lifted code stores its registers and flags to the state before the call and reloads them after; the helper touches only the GPR slots and stores 32-bit results zero-extended.

| Function | In | Out |
| :--- | :--- | :--- |
| `__playgta6_cpuid` | `EAX` leaf, `ECX` sub-leaf | `EAX EBX ECX EDX` |
| `__playgta6_rdtsc` | - | `EDX:EAX` = time-stamp counter (monotonic per thread) |
| `__playgta6_rdtscp` | - | `EDX:EAX` as `rdtsc`, `ECX` = `IA32_TSC_AUX` (processor id) |
| `__playgta6_xgetbv` | `ECX` XCR index | `EDX:EAX` = `XCR[ECX]`; an index without an XCR raises `#GP` and does not return |

The advertised `cpuid` features must not exceed what the lifter implements.

### Shard-Level Indirect Dispatch (`Pg6ShardDispatchTable`)
Registering every lifted function individually as a `LiftedFn` function pointer (`Pg6LiftedFunctionEntry`) places one `wasmTable` slot per lifted function in every Emscripten pthread worker. For the full recompiled binary (437,801 functions) across 52+ guest threads (~22.7M `WasmFuncRef` objects), this exhausts Chromium's shared 4 GiB V8 pointer-compression cage.

To eliminate per-function `wasmTable` slots and function-pointer relocations, `runtime/abi/playgta6_abi.h` defines an additive shard-level dispatch ABI (`kPg6ShardDispatchVersion = 1`):
- Each lifted LLVM IR shard exports one dispatcher function `Pg6ShardDispatchFn`: `void (*)(uint32_t local_idx, Pg6GuestState* state)` (an internal `br_table` switch over that shard's lifted functions). This shrinks `wasmTable` from ~437,801 entries to ~379 shard dispatchers (~1,155x reduction).
- `Pg6ShardFunctionEntry` (16 bytes, 8-byte aligned) stores pure data with zero function-pointer relocations: `guest_va` (`uint64_t`, offset `0`), `shard_idx` (`uint32_t`, offset `8`), `local_idx` (`uint32_t`, offset `12`).
- `Pg6ShardDispatchTable` (32 bytes on 64-bit targets, 8-byte aligned): `version` (`uint32_t`, offset `0`), `shard_count` (`uint32_t`, offset `4`), `entry_count` (`uint64_t`, offset `8`), `shards` (`const Pg6ShardDispatchFn*`, offset `16`), `entries` (`const Pg6ShardFunctionEntry*`, offset `24`).
- `playgta6::guest::ShardDispatchRegistry` (`runtime/guest/shard_dispatch.h`) validates and merges per-module tables (`game.exe`, guest DLLs), remaps each table's local `shard_idx` into a unified dispatcher vector, and serves lock-free O(log N) binary-search `lookup()` / `dispatch()` after registration.
- Both dispatch modes sit behind the same per-thread direct-mapped cache in `__playgta6_indirect_call` (guest VA -> `LiftedFn` or dispatcher + `local_idx`, 4096 entries per thread). A registry generation bumped after every registration invalidates it; misses and synthetic addresses are never cached, so unknown targets fault as before. `tests/bench_indirect_call.cpp` measures it.

### Indirect-call inline cache
Modules lifted with the inline cache (the `build`/`build-program` default; `--no-indirect-call-cache` turns it off; the runtime boot option `indirect_call_cache: false` switches it off without a relift) give every indirect `call`/`jmp` an 8-byte site word (internal, zero-initialised) and route it through a module-internal `__pg6_ic_dispatch(state, target, site, return_address)` instead of calling `__playgta6_indirect_call` directly (`recomp/src/lift/mod.rs`, "Indirect-call inline cache"):
- The runtime publishes `Pg6IcTable* __playgta6_ic_table` (`runtime/abi/playgta6_abi.h`): `epoch` (`u32`, offset `0`), `record` (`u32`, offset `4`), `count` (`u64`, offset `8`), then `kPg6IcCapacity` entries of 24 bytes from offset `16`: `va` (`u64`), `fn` (`LiftedFn` or `Pg6ShardDispatchFn`), `local_idx` (`u32`), `kind` (`u32`: `1` lifted, `2` shard). It is null while the dispatch cache or the inline cache is off and while a dispatch observer without a filter needs every call.
- A site word is `(epoch << 32) | id`, read in one aligned 8-byte atomic load. A hit needs the table's current `epoch` and `entries[id].va == target`; it stores `rip`, records the dispatch when `record` is set and calls `fn` directly. Anything else calls `__playgta6_indirect_call_ic`, which dispatches as usual and, for a lifted target the filter does not watch, writes the site word (after the entry). Entries are written once and never change while guest code runs (a lifted VA always resolves to the same function); a change of what may be cached only bumps `epoch`. A racing update can therefore make a site miss, never call another target's function.
- Recording (`record`, set while a dispatch filter is installed) keeps the fault record's entry ring exact: a hit writes `{target, return address at [rsp], rcx, rdx}` to `Pg6DispatchRing` at `GuestState::dispatch_ring` (`count` at offset `0`, `untold` at `8`, 64 entries of 32 bytes from `16`) and counts `untold`; at 256 it calls `__playgta6_ic_tick`. The ring is the same per-thread ring `__playgta6_indirect_call` fills for filtered dispatches; the runtime points `dispatch_ring` at it on every `call_guest` and on every miss, and never frees it.
- A site that already names another target of the current epoch is repointed at most 16 times (counted per site address in the runtime); after that it keeps its entry and other targets just miss, so sites with several live targets stop paying the refill on most calls. `counters.ic_capped_sites` counts them.
- The boot report's `counters.ic_misses` / `counters.ic_entries` count misses and cached targets (hit rate = 1 - `ic_misses` / `dispatches` while a filter counts every dispatch).

## Guest Address Space
Guest virtual addresses (VAs) reach host memory through **one** translation, shared by lifted code, the import bridge (`pg6_guest_seam.h`, `pg6_seam_host_ptr` / `pg6_seam_guest_addr`) and the runtime (`VirtualMemoryArena`, the image loader, guest stacks, heaps):

```
host address = __playgta6_guest_base + guest VA        (64-bit wrapping add)
```

| Symbol / constant | Defined in | Meaning |
| :--- | :--- | :--- |
| `__playgta6_guest_base` | runtime (`uint64_t`, C linkage) | Translation base. Set before any guest code runs, constant while guest code runs. `0` = identity. |
| `kGuestAddressSpaceBase` | `runtime/abi/playgta6_abi.h` | `0x1'0000'0000`: lowest guest VA the runtime hands out (`VirtualAlloc`, heaps, stacks, images). |

- The runtime backs the guest address space with **one contiguous host region**: guest VAs `[kGuestAddressSpaceBase, kGuestAddressSpaceBase + size)` are contiguous host memory, so a guest pointer stays valid across page and allocation boundaries and `host_ptr(va + n) == host_ptr(va) + n`. Reserve / commit / decommit / protect / `VirtualQuery` bookkeeping (Win32 semantics, 4 KiB pages, 64 KiB allocation granularity, zero-filled commits) lives on top of it.
- Lifted code reads `__playgta6_guest_base` (an invariant load, hoisted per function) and adds it to every guest address. A module may instead be lifted against a fixed constant base; a constant `0` (identity) adds nothing to the address computation. A constant-base module must only run with a runtime whose `__playgta6_guest_base` equals that constant.
- The bridge maps null to null in both directions; every other value uses the formula above. A host pointer outside the guest region (e.g. runtime `malloc` memory) round-trips to a guest VA that lifted code can dereference.

### Browser (wasm64): identity
- `__playgta6_guest_base == 0`: a guest VA *is* the linear-memory offset; host pointers and guest pointers are interchangeable.
- Linear memory `[0, 4 GiB)` belongs to the runtime (Emscripten static data, stacks, `malloc`); `sbrk` is fenced so the runtime heap never grows past `kGuestAddressSpaceBase`. Linear memory `[4 GiB, 16 GiB)` is the guest address space (12 GiB): the game image sits at its preferred base `0x1'4000'0000` inside it.
- The memory is shared (pthreads), declared with a 16 GiB maximum (the browser limit for memory64) and starts small; it grows on demand when guest pages are committed (it covers the highest committed guest page) and never shrinks. Decommitted guest pages are zeroed again before they are reused.
- Guest VAs at or above the current memory size trap (out of bounds). Null and other VAs below 4 GiB do **not** trap: they read and write runtime memory.
- Page protections are tracked (for `VirtualQuery` / `VirtualProtect` and for the runtime's own checked accesses) but cannot be enforced on lifted code.

### Native host builds
- The runtime reserves the guest address space from the OS and commits pages on demand. The process arena is placed at its own VAs (identity) when the OS allows it; otherwise (or for additional arenas, e.g. in tests) `__playgta6_guest_base` is non-zero and the VAs below `kGuestAddressSpaceBase` are reserved inaccessible, so null and small guest pointers fault.
- Page protections are enforced with OS page protection (execute is treated as read).

### Translated CPU window (browser target)
The title reserves a 16 GiB CPU window (24 GiB on another console profile) and maps 64 KiB pool pages at arbitrary window slots; it cannot be backed inside the 12 GiB identity pool. The window is therefore placed above the wasm64 memory and every guest access to it translates through a per-slot table:

```
va in [kGuestWindowBase, kGuestWindowBase + kGuestWindowSize):
    host address = va + __playgta6_window_table[(va - kGuestWindowBase) >> 16]
otherwise:
    host address = __playgta6_guest_base + va
```

| Symbol / constant | Defined in | Meaning |
| :--- | :--- | :--- |
| `kGuestWindowBase` | `runtime/abi/playgta6_abi.h` | `0x4'0000'0000` (16 GiB): first guest VA of the window, above any wasm64 memory. |
| `kGuestWindowSize` | `runtime/abi/playgta6_abi.h` | `0x6'0000'0000` (24 GiB): window range (covers both console profiles). |
| `kGuestWindowSlotBytes` | `runtime/abi/playgta6_abi.h` | `65536`: one table slot. |
| `kGuestWindowTrapDelta` | `runtime/abi/playgta6_abi.h` | `2^63`: delta of an unmapped slot; the address lands beyond any memory (wasm: "out of bounds" trap, native: non-canonical fault). |
| `__playgta6_window_table` | runtime (`int64_t[kGuestWindowSize / 65536]`, C linkage) | Delta per slot. Changes at run time (map / unmap): lifted code reads entries with ordinary loads, never invariant ones. |
| `__playgta6_window_dirty` | runtime (`uint8_t[kGuestWindowSize / 65536 + 1]`, C linkage) | Write mark per slot (O37). Lifted code sets a slot's byte to 1 after every store into it, with an atomic release store of one byte; a branch-free window check stores the spare last entry for addresses outside the window. Host code that writes window memory (the slow-path helpers, segmented copies, marshaled buffers, slot remapping) marks too. A reader that keeps a copy of window memory clears a slot's mark before comparing the slot, so a racing write is reported again at its next comparison. |

- Lifted code is built with the lifter's `MemoryModel::Windowed` at these constants, with `stack_flat` (stack-pointer-relative accesses skip the window check: guest stacks never lie in the window). An access of `n > 1` bytes whose offset in its slot exceeds `65536 - n` may straddle two slots and calls the slow-path helpers below; naturally aligned accesses (atomics) never straddle. `rep movs` / `rep stos` over a range touching the window call the segmented helpers.
- Runtime helpers (C linkage): `void* __playgta6_guest_read(u64 va, u64 n)` (copies `n <= 64` bytes into a per-thread scratch buffer and returns it), `void* __playgta6_guest_scratch()`, `void __playgta6_guest_write(u64 va, u64 n)` (copies the scratch buffer to `va`), `void __playgta6_guest_memmove(u64 dst, u64 src, u64 n)`, `void __playgta6_guest_memset(u64 dst, u8 value, u64 n)`. An unmapped slot raises a guest fault.
- Host code that receives a guest pointer that may point into the window must translate it with the runtime's shared function (`os/guest_window.h`) and must not assume a guest buffer is host-contiguous across 64 KiB slots (segmented copies or a contiguous view).
- Page protections inside the window are not tracked per slot; an unmapped slot always traps.
- Write tracking: the browser's linear memory has no OS write watch, so the window keeps its own per-slot write marks (`__playgta6_window_dirty`). A store that may straddle two slots without the slow path (runtimes that keep window runs contiguous) marks both slots.
