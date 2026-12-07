#pragma once

#include <cstdint>

namespace playgta6::gpu::d3d12_guest {

// Looks up an existing GPU storage/UAV relocation home covering [va, va + need) at a
// `alignment`-byte aligned sub-offset. When found, invokes `touch_lru(entry)` and writes
// the shared GPU buffer ID and byte offset so uniform consumers (e.g. HDR fragment shaders
// reading a GPU-written pre-exposure CBV) bind the live GPU buffer instead of stale CPU RAM.
template <typename StorageMap, typename KeyT, typename TouchFn>
inline bool find_shared_storage_home_for_uniform(StorageMap& storage_relocations, uint64_t va, uint64_t need,
                                                 uint64_t alignment, TouchFn&& touch_lru, uint32_t* buffer_id,
                                                 uint64_t* offset) {
    const auto try_match = [&](auto& rs, uint64_t base_va) -> bool {
        if (va < base_va) {
            return false;
        }
        const uint64_t rel = va - base_va;
        if ((rel % alignment) != 0 || rel + need > rs.slot_capacity) {
            return false;
        }
        touch_lru(rs);
        *buffer_id = rs.buffer_id;
        *offset = rs.offset + rel;
        return true;
    };
    auto sit = storage_relocations.lower_bound(KeyT{va, 0, false});
    for (auto it = sit; it != storage_relocations.end() && it->first.va == va; ++it) {
        if (try_match(it->second, it->first.va)) {
            return true;
        }
    }
    if (sit != storage_relocations.begin()) {
        auto prev = sit;
        --prev;
        if (try_match(prev->second, prev->first.va)) {
            return true;
        }
    }
    return false;
}

}  // namespace playgta6::gpu::d3d12_guest
