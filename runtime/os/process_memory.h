#pragma once

#include <cstdint>

namespace playgta6::os {

// Private commit and working set of this host process (boot report only). False when the platform
// call is unavailable; the outputs are left untouched then.
bool process_memory_bytes(uint64_t* private_bytes, uint64_t* working_set_bytes, uint64_t* peak_private_bytes = nullptr);

// Free physical memory of the machine in bytes; 0 when the platform call is unavailable.
uint64_t available_physical_bytes();

// Installed physical memory of the machine in bytes; 0 when the platform call is unavailable.
uint64_t total_physical_bytes();

// Dedicated video memory of the largest hardware adapter (DXGI) in bytes; 0 when unknown.
uint64_t dedicated_video_memory_bytes();

// This process's video memory use on the largest hardware adapter (DXGI QueryVideoMemoryInfo): the local
// (dedicated VRAM) and non-local (shared system memory) segment groups with the OS budgets. False when
// unavailable (no DXGI 1.4, not Windows); the adapter is looked up once and kept.
struct GpuMemoryUsage {
    uint64_t local_usage = 0, local_budget = 0;
    uint64_t nonlocal_usage = 0, nonlocal_budget = 0;
};
bool gpu_memory_usage(GpuMemoryUsage* out);

// The system-wide commit charge and commit limit in bytes. False when unavailable.
bool system_commit_bytes(uint64_t* commit_total, uint64_t* commit_limit);

// Committed bytes of the process by kind, from a VirtualQuery walk (boot report only; the walk is
// cheap, a few thousand regions). `arena_lo`..`arena_hi` is the guest arena's host range.
struct ProcessCommitMap {
    uint64_t arena_private = 0;  // MEM_PRIVATE commit inside the arena range
    uint64_t arena_mapped = 0;   // MEM_MAPPED commit inside the arena range (shared page views)
    uint64_t other_private = 0;  // MEM_PRIVATE commit elsewhere (heaps, Dawn, staging, stacks)
    uint64_t other_mapped = 0;
    uint64_t image = 0;          // MEM_IMAGE commit (the harness exe, DLLs)
    // Of the private commit, the bytes actually resident in the working set (touched pages).
    uint64_t arena_private_resident = 0;
    uint64_t other_private_resident = 0;
    // Private allocations of >= 4 MiB outside the arena by exact allocation size: the 8 most common.
    static constexpr int kSizes = 8;
    uint64_t size_bytes[kSizes] = {};
    uint64_t size_count[kSizes] = {};
    // Largest private allocations outside the arena (AllocationBase merged), descending.
    static constexpr int kTop = 8;
    uint64_t top_bytes[kTop] = {};
    uint64_t top_base[kTop] = {};
};
// `with_resident` false skips the per-page working-set query (the *_resident fields stay 0): that query
// walks every committed page and costs far more than the region walk itself, so periodic sampling skips it.
bool process_commit_map(uint64_t arena_lo, uint64_t arena_hi, ProcessCommitMap* out, bool with_resident = true);

}  // namespace playgta6::os
