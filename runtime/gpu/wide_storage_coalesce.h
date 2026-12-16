#pragma once

// Adaptive dense coalescing + multi-tier lossless eviction for wide raw-root storage homes
// (gpu/root_descriptor_reloc.h: 2 MiB-aligned 4 MiB windows over the streamed geometry arena).
//
// Why two mechanisms are needed:
// 1. Overlapping 2 MiB-aligned 4 MiB windows duplicate every byte twice across adjacent slots
//    ([B, B+4), [B+2, B+6), [B+4, B+8), [B+6, B+10) consume 16 MiB for 10 MiB of geometry).
//    When a second distinct 2 MiB slot hits inside the same 8 MiB block, promoting to a single
//    10 MiB coalesced home [B, B+10 MiB) and retiring superseded 4 MiB sub-homes cuts dense VRAM
//    by 37.5% (+60% effective arena capacity inside kRawRootWideBudgetBytes) while keeping sparse
//    single-slot accesses at 4 MiB and staying within [kMinSparseBytes (4 MiB), kMaxBytes (16 MiB)].
// 2. When the wide budget fills across consecutive frames, in-place buffer reuse requires
//    `present >= used + 3` (`kReuseAfterPresents`) so in-flight GPU draws are not overwritten.
//    However, defer-destroying a prior-frame (`used < present`) wide home via
//    `destroy_or_defer_resource` and allocating a fresh GPU buffer never overwrites in-flight
//    data: the old buffer stays alive until its frame finishes, eliminating StorageWideRefused
//    fallbacks to truncated 512 KiB slabs during multi-frame world streaming.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/root_descriptor_reloc.h"

namespace playgta6::gpu::wide_storage {

inline constexpr uint64_t kCoalesceAlign = uint64_t{8u} << 20;   // 8 MiB block (4 x 2 MiB slots)
inline constexpr uint64_t kCoalesceBytes = uint64_t{10u} << 20;  // 8 MiB + 2 MiB overhang covers all 4 slots

struct WideTarget {
    uint64_t va = 0;
    uint64_t size = 0;
    bool coalesced = false;
};

template <typename MapT, typename KeyT>
struct WideEvictionPlan {
    using Iter = typename MapT::iterator;
    bool allowed = false;
    Iter reuse_victim{};
    std::vector<Iter> retire_subhomes;  // smaller wide homes fully covered by the coalesced target
    std::vector<Iter> evict_victims;    // settled or prior-frame wide homes to defer-destroy
};

// Removes all occurrences of `key` from `wide_keys` (swap-and-pop).
template <typename KeyT>
inline void erase_wide_key(std::vector<KeyT>& wide_keys, const KeyT& key) {
    for (size_t i = 0; i < wide_keys.size();) {
        if (!(wide_keys[i] < key) && !(key < wide_keys[i])) {
            wide_keys[i] = wide_keys.back();
            wide_keys.pop_back();
            continue;
        }
        ++i;
    }
}

// Removes stale keys from `wide_keys` and computes total live wide bytes.
template <typename MapT, typename KeyT>
inline uint64_t prune_and_sum_wide(MapT& map, std::vector<KeyT>& wide_keys) {
    uint64_t bytes = 0;
    for (size_t i = 0; i < wide_keys.size();) {
        const auto it = map.find(wide_keys[i]);
        if (it == map.end()) {
            wide_keys[i] = wide_keys.back();
            wide_keys.pop_back();
            continue;
        }
        bytes += it->second.slot_capacity;
        ++i;
    }
    return bytes;
}

// Decides whether a wide miss at `va` (size `req_size` == 4 MiB, 2 MiB-aligned) should allocate a
// standalone 4 MiB home (sparse) or promote to an 8 MiB-aligned 10 MiB coalesced home (dense:
// another live wide home already resides in [block_base, block_base + 8 MiB)).
template <typename MapT, typename KeyT>
inline WideTarget choose_wide_target(MapT& map, std::vector<KeyT>& wide_keys, uint64_t va, uint64_t req_size) {
    WideTarget t{va, req_size, false};
    const uint64_t block_base = va & ~(kCoalesceAlign - 1u);
    if (block_base == 0 || req_size != bridge::kRawRootWideBytes ||
        (va & (bridge::kRawRootWideAlign - 1u)) != 0) {
        return t;
    }
    for (size_t i = 0; i < wide_keys.size();) {
        const auto it = map.find(wide_keys[i]);
        if (it == map.end()) {
            wide_keys[i] = wide_keys.back();
            wide_keys.pop_back();
            continue;
        }
        const uint64_t entry_va = it->second.va;
        const uint64_t entry_size = it->second.size;
        if (entry_va >= block_base && entry_va < block_base + kCoalesceAlign && entry_size < kCoalesceBytes) {
            t.va = block_base;
            t.size = kCoalesceBytes;
            t.coalesced = true;
            return t;
        }
        ++i;
    }
    return t;
}

// Plans wide budget eviction for placing a wide home covering `[target_va, target_va + target_size)`
// of aligned byte capacity `need` under `budget`.
// - Any live wide homes completely covered by `[target_va, target_va + target_size)` are added to
//   `retire_subhomes` (their bytes are reclaimed when they are defer-destroyed).
// - Tier 1: If over budget, reuses one settled (`present >= used + reuse_after_presents`) victim of
//   exact capacity `need` in-place when that suffices.
// - Tier 2: Otherwise collects oldest settled (`present >= used + reuse_after_presents`) victims to
//   defer-destroy until within budget.
// - Tier 3: If still over budget, collects oldest prior-frame (`used < present`) victims to
//   defer-destroy until within budget.
// - Never evicts current-frame (`used == present`) homes unless they are superseded sub-homes of the
//   new coalesced home.
template <typename MapT, typename KeyT>
inline WideEvictionPlan<MapT, KeyT> plan_wide_eviction(MapT& map,
                                                       std::vector<KeyT>& wide_keys,
                                                       uint64_t target_va,
                                                       uint64_t target_size,
                                                       uint64_t need,
                                                       uint64_t present,
                                                       uint64_t reuse_after_presents,
                                                       uint64_t budget) {
    WideEvictionPlan<MapT, KeyT> plan{};
    plan.reuse_victim = map.end();

    struct Cand {
        typename MapT::iterator it;
        uint64_t used = 0;
        uint64_t cap = 0;
    };
    uint64_t total_bytes = 0;
    uint64_t retired_bytes = 0;
    std::vector<Cand> settled_cands;
    std::vector<Cand> prior_cands;
    auto exact_reuse = map.end();
    uint64_t exact_reuse_used = UINT64_MAX;

    std::vector<const void*> seen_entries;
    seen_entries.reserve(wide_keys.size());
    const uint64_t target_end = target_va + target_size;
    for (size_t i = 0; i < wide_keys.size();) {
        const auto it = map.find(wide_keys[i]);
        if (it == map.end()) {
            wide_keys[i] = wide_keys.back();
            wide_keys.pop_back();
            continue;
        }
        const void* ptr = &it->second;
        if (std::find(seen_entries.begin(), seen_entries.end(), ptr) != seen_entries.end()) {
            wide_keys[i] = wide_keys.back();
            wide_keys.pop_back();
            continue;
        }
        seen_entries.push_back(ptr);
        const uint64_t cap = it->second.slot_capacity;
        total_bytes += cap;
        const uint64_t ev_va = it->second.va;
        const uint64_t ev_end = ev_va + it->second.size;
        if (ev_va >= target_va && ev_end <= target_end && it->second.size < target_size) {
            plan.retire_subhomes.push_back(it);
            retired_bytes += cap;
            ++i;
            continue;
        }
        const uint64_t used = it->second.lru_node.last_used_present;
        if (present >= used + reuse_after_presents) {
            settled_cands.push_back(Cand{it, used, cap});
            if (cap == need && used < exact_reuse_used) {
                exact_reuse = it;
                exact_reuse_used = used;
            }
        } else if (used < present) {
            prior_cands.push_back(Cand{it, used, cap});
        }
        ++i;
    }

    const uint64_t live_after_retire = total_bytes - std::min(total_bytes, retired_bytes);
    if (live_after_retire + need <= budget) {
        plan.allowed = true;
        return plan;
    }

    const uint64_t deficit = live_after_retire + need - budget;
    // Tier 1: single settled victim of identical capacity reused in-place.
    if (exact_reuse != map.end() && exact_reuse->second.slot_capacity >= deficit) {
        plan.reuse_victim = exact_reuse;
        plan.allowed = true;
        return plan;
    }

    // Tier 2 + Tier 3: oldest settled victims first, then oldest prior-frame victims (defer-destroyed).
    const auto by_oldest = [](const Cand& a, const Cand& b) {
        return a.used != b.used ? a.used < b.used : a.cap > b.cap;
    };
    std::sort(settled_cands.begin(), settled_cands.end(), by_oldest);
    uint64_t freed = 0;
    for (const Cand& c : settled_cands) {
        plan.evict_victims.push_back(c.it);
        freed += c.cap;
        if (freed >= deficit) {
            plan.allowed = true;
            return plan;
        }
    }
    std::sort(prior_cands.begin(), prior_cands.end(), by_oldest);
    for (const Cand& c : prior_cands) {
        plan.evict_victims.push_back(c.it);
        freed += c.cap;
        if (freed >= deficit) {
            plan.allowed = true;
            return plan;
        }
    }
    plan.evict_victims.clear();
    plan.retire_subhomes.clear();
    plan.allowed = false;
    return plan;
}

}  // namespace playgta6::gpu::wide_storage
