#pragma once

#include <cstdint>

namespace playgta6::os {

// Private commit, working set, and peak private commit of this host process. Any output pointer may be
// null when the caller does not need that value. False when the platform call is unavailable; the outputs
// are left untouched then.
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

// The system-wide commit charge and commit limit in bytes. Any output pointer may be null. False when unavailable.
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
    uint64_t top_span[kTop] = {};      // the whole reservation of that AllocationBase (commit + reserved part)
    uint64_t top_resident[kTop] = {};  // resident bytes of its commit (with_resident only)
    // Private allocations outside the arena by the size of their whole reservation (every region of one
    // AllocationBase), with the commit and, when queried, the resident bytes they hold (#2419: what the
    // process private commit outside mimalloc is made of; see span_class_name()).
    static constexpr int kSpanClasses = 8;
    struct SpanClass {
        uint64_t allocs = 0, committed = 0, resident = 0;
    };
    SpanClass span_class[kSpanClasses];
    // MEM_MAPPED commit outside the arena by backing file (basename; "" = pagefile-backed section): the
    // 6 largest, and the number of views / distinct names.
    static constexpr int kMapped = 6;
    char mapped_name[kMapped][48] = {};
    uint64_t mapped_bytes[kMapped] = {};
    uint64_t mapped_views[kMapped] = {};
    uint64_t mapped_files = 0;
};
// Index of the span class of an allocation whose reservation is `span` bytes: 0 <= 64 KiB, 1 <= 1 MiB,
// 2 < 4 MiB, 3 = 4 MiB exactly, 4 <= 16 MiB, 5 <= 64 MiB, 6 <= 256 MiB, 7 > 256 MiB.
inline int span_class_index(uint64_t span) {
    constexpr uint64_t kib = 1024, mib = 1024 * kib;
    if (span <= 64 * kib) return 0;
    if (span <= mib) return 1;
    if (span < 4 * mib) return 2;
    if (span == 4 * mib) return 3;
    if (span <= 16 * mib) return 4;
    if (span <= 64 * mib) return 5;
    if (span <= 256 * mib) return 6;
    return 7;
}
inline const char* span_class_name(int i) {
    static constexpr const char* kNames[ProcessCommitMap::kSpanClasses] = {
        "le_64k", "le_1m", "lt_4m", "eq_4m", "le_16m", "le_64m", "le_256m", "gt_256m"};
    return (i >= 0 && i < ProcessCommitMap::kSpanClasses) ? kNames[i] : "?";
}
// `with_resident` false skips the per-page working-set query (the *_resident fields stay 0): that query
// walks every committed page and costs far more than the region walk itself, so periodic sampling skips it.
bool process_commit_map(uint64_t arena_lo, uint64_t arena_hi, ProcessCommitMap* out, bool with_resident = true);

// The process's Win32 heaps (GetProcessHeaps + HeapSummary): the CRT / default heap and every heap the
// driver, the D3D12 runtime or the compilers created. Committed bytes of each, the largest first.
struct ProcessHeaps {
    uint32_t count = 0;
    uint64_t committed = 0, allocated = 0;
    static constexpr int kTop = 6;
    uint64_t top_committed[kTop] = {};
    uint64_t top_allocated[kTop] = {};
    uint64_t top_handle[kTop] = {};
};
bool process_heaps(ProcessHeaps* out);

}  // namespace playgta6::os
