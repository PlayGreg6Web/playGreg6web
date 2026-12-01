#pragma once

// Platform side of the host memory attribution (os/host_memory_attribution.h): gathers a sample from the
// process, the commit map, mimalloc, the thread stacks and DXGI, keeps the sample at the highest private
// commit and the pipeline compile footprint, and renders the boot report's `host_memory` object. Samples
// are cheap (no per-page working-set query) except the one the report takes at its end.

#include <cstdint>
#include <string>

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
