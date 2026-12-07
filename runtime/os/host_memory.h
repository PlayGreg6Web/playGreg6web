#pragma once

// Platform side of the host memory attribution (os/host_memory_attribution.h): gathers a sample from the
// process, the commit map, mimalloc, the thread stacks and DXGI, keeps the sample at the highest private
// commit and the pipeline compile footprint, and renders the boot report's `host_memory` object. Samples
// are cheap (no per-page working-set query) except the one the report takes at its end.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "os/host_memory_attribution.h"

namespace playgta6::os {

// mimalloc is linked into the native harness only (os/host_alloc_stats.cpp, playgta6_host_alloc registers
// itself here); without it the mimalloc fields stay invalid. `with_text` also captures the reserved /
// committed lines of mi_stats_print_out (a few KiB of formatting, report time only).
using HostAllocStatsFn = bool (*)(HostAllocStats* out, bool with_text);
void set_host_alloc_stats_provider(HostAllocStatsFn fn);

// Optional host allocator reclamation hook (`mi_collect(force)` when mimalloc is linked). Returns true if a
// collector was registered and ran, false safely when none is registered (e.g. Emscripten / non-mimalloc).
using HostAllocCollectFn = void (*)(bool force);
void set_host_alloc_collect_provider(HostAllocCollectFn fn);
bool host_alloc_collect(bool force);

// Compile gate events for the allocator's purge-delay governor (os/host_alloc_purge.h): a compile starts,
// ends, or the device they belonged to is gone. No-ops unless the harness registered a governor (PG6_MI_PURGE).
using HostAllocPurgeFn = void (*)(int event);  // 0 enter, 1 leave, 2 reset
void set_host_alloc_purge_provider(HostAllocPurgeFn fn);
void host_alloc_purge_enter();
void host_alloc_purge_leave();
void host_alloc_purge_reset();

// Per-subsystem attribution of the mimalloc heap (os/host_alloc_tags.h), reported as
// `host_memory.mimalloc_tags`. `mi_committed`: mimalloc's committed bytes at the report (0: unknown).
// Returns the JSON object, "" when the attribution is off.
using HostAllocTagsFn = std::string (*)(uint64_t mi_committed);
void set_host_alloc_tags_provider(HostAllocTagsFn fn);

// Threads of this process with their stack reservation / commit. False when unavailable.
bool thread_stack_summary(ThreadStackSummary* out);

// JSON array of every OS thread of the process (boot report `host_threads`): start module, thread description,
// created_ms (into the boot; `boot_elapsed_ms` is the boot's age now), scheduling state and wait reason, CPU
// time, affinity, ideal processor, priority. "[]" off Windows. Report time only.
std::string host_threads_json(uint64_t boot_elapsed_ms);

// The guest arena's host range (the commit map splits private commit by it); set once the arena exists.
void set_host_memory_arena_range(uint64_t lo, uint64_t hi);

// Holders in the mimalloc heap only the boot knows (host shadows, shader pack index, stage reflection).
struct HostMemoryNamed {
    uint64_t shadow_resident = 0, shader_pack_index = 0, stage_reflection = 0;
};
using HostMemoryNamedFn = HostMemoryNamed (*)();
void set_host_memory_named_provider(HostMemoryNamedFn fn);
// JSON members (`"key": value, ...`, no braces) appended to the report object at its end: owners only the
// boot knows (the guest's D3D12 resources by kind). Empty string: nothing to add.
using HostMemoryExtraFn = std::string (*)();
void set_host_memory_extra_provider(HostMemoryExtraFn fn);
// The executor's recovery journal (also mimalloc heap).
void host_memory_set_journal_bytes(uint64_t bytes);
// Bytes one owner holds now (HostOwner, os/host_memory_attribution.h); the next sample reports it.
void host_memory_set_owner_bytes(HostOwner owner, uint64_t bytes);
// Owners counted as a running total (allocations and frees from any thread).
void host_memory_add_owner_bytes(HostOwner owner, int64_t delta);
// Lock-free atomic read of one HostOwner gauge (0 on invalid enum or signed underflow).
uint64_t host_memory_owner_bytes(HostOwner owner) noexcept;
// Lock-free, zero-alloc snapshot of all HostOwner byte gauges (works on native & Emscripten).
void host_memory_owner_snapshot(uint64_t out[static_cast<size_t>(HostOwner::kCount)]) noexcept;
// Compact JSON object of non-zero HostOwner gauges (e.g. {"cmd_encoders":1024}), or "{}" if all zero.
std::string format_host_memory_nonzero_owners_json(
    const uint64_t owners[static_cast<size_t>(HostOwner::kCount)]);
// Lock-free snapshot formatted as compact JSON of non-zero HostOwner gauges.
std::string host_memory_nonzero_owners_json();

// Wasm64 runtime heap-growth profiler helpers (#2419): per-thread sampling gate, stripped
// `wasm-function[N]` allocator-frame skip set + calibration-pair prefix extraction, and caller-key
// hashing. Kept platform-independent so native unit tests exercise the exact logic used by
// `vmem_backing.cpp`'s `__wrap_sbrk` profiler.
inline constexpr uint64_t kHeapGrowthSampleThresholdBytes = uint64_t{256} << 10;  // 256 KiB
inline constexpr int kHeapGrowthKeyFrames = 3;
inline constexpr int kHeapGrowthMaxFrames = 6;

struct HeapGrowthSampleDecision {
    bool should_capture = false;
    uint64_t attributed_bytes = 0;
    uint64_t attributed_calls = 0;
};

struct HeapGrowthThreadSampler {
    uint64_t pending_bytes = 0;
    uint64_t pending_calls = 0;

    // Captures immediately for increments >= threshold_bytes, or once a thread's accumulated
    // unsampled increments cross threshold_bytes, attributing 100% of sampled bytes accurately.
    HeapGrowthSampleDecision observe(uint64_t increment_bytes,
                                     uint64_t threshold_bytes = kHeapGrowthSampleThresholdBytes) noexcept;
};

struct HeapGrowthAllocatorSkipSet {
    static constexpr size_t kMaxIds = 32;
    uint32_t ids[kMaxIds] = {};
    size_t count = 0;

    bool contains(uint32_t fn_id) const noexcept;
    bool add(uint32_t fn_id) noexcept;
};

struct HeapGrowthCallerKey {
    size_t frames_len = 0;
    size_t key_len = 0;
    uint64_t hash = 0;
    int kept_frames = 0;
    int skipped_frames = 0;
};

// Extracts a canonical frame name from one raw V8/Emscripten stack line (`wasm-function[N]` for
// stripped Wasm frames, symbol name for named C++/JS frames; empty for headers/blank lines).
std::string_view normalize_heap_growth_frame_name(std::string_view raw_line) noexcept;

// Parses exact `wasm-function[N]` into `out_id`.
bool parse_wasm_function_frame_id(std::string_view name, uint32_t* out_id) noexcept;

// True if `name` is an allocator/profiler wrapper frame (by name or calibrated stripped Wasm ID).
bool is_heap_growth_allocator_frame(std::string_view name,
                                    const HeapGrowthAllocatorSkipSet* skip_set) noexcept;

// Records stripped `wasm-function[N]` IDs from the longest common prefix of two calibration stacks
// produced by distinct noinline probes calling the same allocator entry point. Returns newly added count.
size_t record_allocator_skip_ids_from_pair(std::string_view stack_a,
                                           std::string_view stack_b,
                                           HeapGrowthAllocatorSkipSet* skip_set) noexcept;

// Formats up to `max_frames` caller frames above allocator wrappers into `out` ("a < b < c") and
// computes the FNV-1a 64-bit hash over the first `key_frames` caller frames. Zero heap allocations.
HeapGrowthCallerKey extract_heap_growth_caller_key(std::string_view raw_stack,
                                                   const HeapGrowthAllocatorSkipSet* skip_set,
                                                   char* out,
                                                   size_t cap,
                                                   int key_frames = kHeapGrowthKeyFrames,
                                                   int max_frames = kHeapGrowthMaxFrames) noexcept;

// One-time init calibration probe for stripped Wasm64 builds (implemented in vmem_backing.cpp;
// no-op on non-Emscripten targets). Safe to call multiple times.
void calibrate_heap_growth_profiler();

// An object count the time series is read against (HostCounter, os/host_memory_attribution.h).
void host_memory_set_counter(HostCounter counter, uint64_t value);

// One fresh sample. `deep`: the commit map's resident-page query and the mimalloc stats text (report end).
HostMemorySample host_memory_sample(bool deep);

// Samples into the peak tracker (the executor's periodic memory sample calls this).
void host_memory_sample_periodic();

// Pipeline compile bursts: `active` is the number of compiles in flight (sync + async). Cheap when idle:
// reads the process private commit only while a compile is in flight or a burst is still open.
void host_memory_compile_observe(uint64_t active);

// {"peak": ..., "end": ..., "compile": ...} (os/host_memory_attribution.h).
std::string host_memory_report_json_now();

}  // namespace playgta6::os
