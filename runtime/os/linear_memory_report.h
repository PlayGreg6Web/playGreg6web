#pragma once

// #2419: what the browser's wasm linear memory is made of (runtime_diagnostics "linear_memory").
// The memory never shrinks and its size tracks the highest committed guest page (os/vmem.h), so
// it is NOT a sum of owners: this map splits it into the runtime region [0, guest base), the
// guest pool pages that are committed now, pages committed once and decommitted since (still
// resident: linear memory cannot give them back) and pages never touched (the browser commits
// them, but they cost no physical memory). Owner totals come from the subsystems' own counters.
// Pure composition (no dependencies besides the standard library and vmem.h), unit-tested.

#include <cstdint>
#include <string>

#include "os/vmem.h"

namespace playgta6::os {

struct LinearMemoryInput {
    uint64_t heap_size = 0;       // linear memory size (emscripten_get_heap_size)
    uint64_t runtime_limit = 0;   // the runtime region's end: the guest pool starts here
    uint64_t runtime_break = 0;   // sbrk(0): the runtime heap's top
    uint64_t malloc_used = 0;     // mallinfo().uordblks
    uint64_t malloc_free = 0;     // mallinfo().fordblks (free inside the heap, not returned)
    uint64_t arena_reserved = 0;
    uint64_t arena_committed = 0;
    uint64_t arena_peak_committed = 0;
    uint64_t arena_decommitted_total = 0;
    uint64_t arena_space_base = 0;
    VirtualMemoryArena::CommittedLayout layout;
    // Owners inside the guest pool (committed bytes unless noted).
    uint64_t guest_heap_committed = 0;
    uint64_t guest_heap_live = 0;
    uint64_t guest_heap_large_live = 0;
    uint64_t guest_heap_family_live[3] = {};  // Crt, XMem, Other
    uint64_t xmem_heap_bytes = 0;
    uint64_t xmem_virtual_committed = 0;
    uint64_t xmem_virtual_reserved = 0;
    uint64_t xmem_pages_nominal = 0;
    uint64_t xmem_pages_resident = 0;
    uint64_t xmem_pages_store = 0;
    uint64_t compact_slab_bytes = 0;
    uint64_t compact_slab_count = 0;
    uint64_t compact_slab_max_end = 0;
    uint64_t compact_slabs_released = 0;
    uint64_t retired = 0;
    uint64_t retired_forced = 0;
    uint64_t over_limit_grows = 0;
    // Runtime-heap owners (below runtime_limit).
    uint64_t shadow_resident = 0;
    uint64_t shadow_covered = 0;
    // Who grew the runtime heap (runtime_heap_growth_json, os/vmem.h): a JSON array, "" = none.
    std::string heap_growth;
};

inline uint64_t linear_memory_sub(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }

inline std::string linear_memory_json(const LinearMemoryInput& in) {
    auto n = [](uint64_t v) { return std::to_string(v); };
    auto hex = [](uint64_t v) {
        static constexpr char kDigits[] = "0123456789abcdef";
        std::string s = "\"0x";
        bool started = false;
        for (int shift = 60; shift >= 0; shift -= 4) {
            const unsigned d = static_cast<unsigned>((v >> shift) & 0xFu);
            if (d != 0 || started || shift == 0) {
                s.push_back(kDigits[d]);
                started = true;
            }
        }
        return s + "\"";
    };
    const VirtualMemoryArena::CommittedLayout& l = in.layout;
    const uint64_t runtime_region = in.heap_size < in.runtime_limit ? in.heap_size : in.runtime_limit;
    const uint64_t pool_span = linear_memory_sub(in.heap_size, in.runtime_limit);
    // Without touch tracking (native) count the committed pages as the touched ones.
    const uint64_t touched = l.touched_bytes != 0 ? l.touched_bytes : in.arena_committed;
    std::string o = "{\"heap_size\":" + n(in.heap_size) + ",\"runtime\":{\"region\":" + n(runtime_region) +
                    ",\"break\":" + n(in.runtime_break) + ",\"above_break\":" +
                    n(linear_memory_sub(runtime_region, in.runtime_break)) + ",\"malloc_used\":" +
                    n(in.malloc_used) + ",\"malloc_free\":" + n(in.malloc_free) +
                    ",\"shadow_resident\":" + n(in.shadow_resident) + ",\"shadow_covered\":" +
                    n(in.shadow_covered) + "},\"pool\":{\"span\":" + n(pool_span) + ",\"committed\":" +
                    n(in.arena_committed) + ",\"touched\":" + n(touched) + ",\"decommitted_resident\":" +
                    n(linear_memory_sub(touched, in.arena_committed)) + ",\"never_touched\":" +
                    n(linear_memory_sub(pool_span, touched)) + ",\"reserved\":" + n(in.arena_reserved) +
                    ",\"peak_committed\":" + n(in.arena_peak_committed) + ",\"decommitted_total\":" +
                    n(in.arena_decommitted_total) + ",\"highest_committed_end\":" + hex(l.highest_committed_end) +
                    "},\"owners\":{\"guest_heap\":{\"committed\":" + n(in.guest_heap_committed) +
                    ",\"live\":" + n(in.guest_heap_live) + ",\"large_live\":" + n(in.guest_heap_large_live) +
                    ",\"crt_live\":" + n(in.guest_heap_family_live[0]) + ",\"xmem_live\":" +
                    n(in.guest_heap_family_live[1]) + ",\"other_live\":" + n(in.guest_heap_family_live[2]) +
                    "},\"xmem\":{\"heap\":" + n(in.xmem_heap_bytes) + ",\"virtual_committed\":" +
                    n(in.xmem_virtual_committed) + ",\"virtual_reserved\":" + n(in.xmem_virtual_reserved) +
                    ",\"pages_nominal\":" + n(in.xmem_pages_nominal) + ",\"pages_resident\":" +
                    n(in.xmem_pages_resident) + ",\"pages_in_store\":" + n(in.xmem_pages_store) +
                    "},\"compact_slabs\":{\"bytes\":" + n(in.compact_slab_bytes) + ",\"count\":" +
                    n(in.compact_slab_count) + ",\"max_end\":" + hex(in.compact_slab_max_end) +
                    ",\"released\":" + n(in.compact_slabs_released) + ",\"retired\":" + n(in.retired) +
                    ",\"retired_forced\":" + n(in.retired_forced) +
                    ",\"over_limit_grows\":" + n(in.over_limit_grows) + "}},\"band_size\":" + n(l.band_size) +
                    ",\"bands\":[";
    // Only bands holding something: [base, committed, touched].
    bool first = true;
    for (size_t i = 0; i < l.band_committed.size(); ++i) {
        const uint64_t t = i < l.band_touched.size() ? l.band_touched[i] : 0;
        if (l.band_committed[i] == 0 && t == 0) {
            continue;
        }
        o += (first ? "[" : ",[") + hex(in.arena_space_base + uint64_t{i} * l.band_size) + "," +
             n(l.band_committed[i]) + "," + n(t) + "]";
        first = false;
    }
    auto rows = [&](const std::vector<VirtualMemoryArena::LayoutReservation>& list) {
        std::string r = "[";
        for (size_t i = 0; i < list.size(); ++i) {
            const auto& row = list[i];
            r += (i ? ",{\"base\":" : "{\"base\":") + hex(row.base) + ",\"size\":" + n(row.size) +
                 ",\"committed\":" + n(row.committed) + ",\"committed_end\":" + hex(row.committed_end) + "}";
        }
        return r + "]";
    };
    o += "],\"top_committed\":" + rows(l.top) + ",\"highest\":" + rows(l.highest);
    if (!in.heap_growth.empty()) {
        o += ",\"heap_growth\":" + in.heap_growth;
    }
    o += "}";
    return o;
}

}  // namespace playgta6::os
