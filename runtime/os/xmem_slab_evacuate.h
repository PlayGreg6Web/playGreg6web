#pragma once

// Compact-slab release and downward-evacuation helpers for XMem (#2419).
//
// Bridges xmem_slab_reclaim::plan_downward_evacuation() into XMemState without growing
// xbox_scarlett.cpp:
//   1. Releases completely empty compact slabs (0 mapped, 0 retired) back to the arena,
//      evacuating any tiny stray tail (<= min(slab.size / 16, 512 KiB)) to GuestHeap stores.
//   2. When compact_slabs exceed the soft byte limit, populates SlabDescriptors into a reusable
//      scratch buffer, plans strictly downward moves of unmapped homed frames (dst.base_va <
//      src.base_va), and executes them without GuestHeap churn or RelocationScope.
//   3. When still above the soft limit, evacuates sparse live mapped window runs from high-VA
//      donor slabs strictly downward into lower-VA slabs (never growing new slabs or bouncing up),
//      sweeps safe retired frames, releases emptied slabs, and records telemetry.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "os/guest_heap.h"
#include "os/guest_window.h"
#include "os/vmem.h"
#include "os/xmem_lazy_commit.h"
#include "os/xmem_slab_reclaim.h"

namespace playgta6::os::xmem_slab_evacuate {

inline constexpr uint64_t kFrameSizeBytes = xmem_slab_reclaim::kFrameSizeBytes;
inline constexpr uint32_t kMaxUnmappedMovesPerPass = 64u;
inline constexpr uint32_t kMaxEvacFramesPerPass = 256u;  // 16 MiB cap per XMemMapPhysicalPages call
inline constexpr uint32_t kMaxLiveDonorsPerPass = 4u;    // <= 4 live donor slabs per call
inline constexpr uint32_t kMaxDonorFillPct = 50u;        // sparse donors <= 50% fill

// Bottom-up committed frame slab backing contiguous translated-window runs when the streaming
// pool view stays deferred in phantom VA space. Kept sorted by `base` for O(log S) lookup.
struct CompactSlab {
    uint64_t base = 0;
    uint64_t size = 0;
    uint32_t mapped_frames = 0;   // frames owned by a PhysicalPage with !window_slots.empty()
    uint32_t homed_frames = 0;    // frames owned by any PhysicalPage (mapped or unmapped)
    uint32_t retired_frames = 0;  // frames currently present in st.retired_frames
};

inline CompactSlab* find_slab_mut(std::vector<CompactSlab>& slabs, uint64_t va) noexcept {
    if (slabs.empty()) {
        return nullptr;
    }
    auto it = std::upper_bound(slabs.begin(), slabs.end(), va,
                               [](uint64_t addr, const CompactSlab& s) { return addr < s.base; });
    if (it == slabs.begin()) {
        return nullptr;
    }
    --it;
    return va - it->base < it->size ? &*it : nullptr;
}

inline const CompactSlab* find_slab(const std::vector<CompactSlab>& slabs, uint64_t va) noexcept {
    if (slabs.empty()) {
        return nullptr;
    }
    auto it = std::upper_bound(slabs.begin(), slabs.end(), va,
                               [](uint64_t addr, const CompactSlab& s) { return addr < s.base; });
    if (it == slabs.begin()) {
        return nullptr;
    }
    --it;
    return va - it->base < it->size ? &*it : nullptr;
}

inline void insert_slab(std::vector<CompactSlab>& slabs,
                        uint64_t& total_bytes,
                        uint64_t base,
                        uint64_t size) {
    auto it = std::lower_bound(slabs.begin(), slabs.end(), base,
                               [](const CompactSlab& s, uint64_t addr) { return s.base < addr; });
    slabs.insert(it, CompactSlab{base, size, 0, 0, 0});
    total_bytes += size;
}

inline void note_home_added(std::vector<CompactSlab>& slabs, uint64_t va, bool mapped) noexcept {
    if (va == 0 || slabs.empty()) {
        return;
    }
    if (CompactSlab* slab = find_slab_mut(slabs, va)) {
        ++slab->homed_frames;
        if (mapped) {
            ++slab->mapped_frames;
        }
    }
}

inline void note_home_removed(std::vector<CompactSlab>& slabs, uint64_t va, bool mapped) noexcept {
    if (va == 0 || slabs.empty()) {
        return;
    }
    if (CompactSlab* slab = find_slab_mut(slabs, va)) {
        if (slab->homed_frames > 0) {
            --slab->homed_frames;
        }
        if (mapped && slab->mapped_frames > 0) {
            --slab->mapped_frames;
        }
    }
}

inline void note_mapped_state_changed(std::vector<CompactSlab>& slabs,
                                      uint64_t home_va,
                                      bool was_mapped,
                                      bool now_mapped) noexcept {
    if (home_va == 0 || was_mapped == now_mapped || slabs.empty()) {
        return;
    }
    if (CompactSlab* slab = find_slab_mut(slabs, home_va)) {
        if (now_mapped) {
            ++slab->mapped_frames;
        } else if (slab->mapped_frames > 0) {
            --slab->mapped_frames;
        }
    }
}

inline void note_retired_added(std::vector<CompactSlab>& slabs, uint64_t va) noexcept {
    if (va == 0 || slabs.empty()) {
        return;
    }
    if (CompactSlab* slab = find_slab_mut(slabs, va)) {
        ++slab->retired_frames;
    }
}

inline void note_retired_removed(std::vector<CompactSlab>& slabs, uint64_t va) noexcept {
    if (va == 0 || slabs.empty()) {
        return;
    }
    if (CompactSlab* slab = find_slab_mut(slabs, va)) {
        if (slab->retired_frames > 0) {
            --slab->retired_frames;
        }
    }
}

template <typename Ops>
int find_live_run_in_slab(Ops& ops,
                          uint64_t va,
                          uint64_t slab_base,
                          uint64_t slab_end,
                          uint64_t* out_first,
                          uint64_t* out_len) {
    auto* owner = ops.slab_owner(va);
    if (owner == nullptr || owner->window_slots.empty()) {
        return 0;
    }
    if (owner->page_size != kFrameSizeBytes || owner->view != nullptr) {
        return -1;
    }
    uint64_t slot = owner->window_slots[0];
    for (const uint64_t s : owner->window_slots) {
        if (s < guest_window::kRuntimeRangeBase) {
            slot = s;
            break;
        }
    }
    uint64_t first = slot;
    while (ops.window_neighbour(first, -static_cast<int64_t>(kFrameSizeBytes)) != nullptr) {
        first -= kFrameSizeBytes;
    }
    uint64_t last = slot;
    while (ops.window_neighbour(last, static_cast<int64_t>(kFrameSizeBytes)) != nullptr) {
        last += kFrameSizeBytes;
    }
    const uint64_t len = (last - first) / kFrameSizeBytes + 1;
    for (uint64_t i = 0; i < len; ++i) {
        auto* m = ops.window_page(first + i * kFrameSizeBytes);
        if (m == nullptr || m->page_size != kFrameSizeBytes ||
            m->home_va < slab_base || m->home_va >= slab_end) {
            return -1;
        }
    }
    *out_first = first;
    *out_len = len;
    return 1;
}

enum class LiveRelocStatus { Ok, Failed, NeedWaitPin };

struct EvacuationPassResult {
    uint32_t moves_executed = 0;
    uint32_t frames_executed = 0;
    uint32_t slabs_released = 0;
    uint64_t bytes_reclaimed = 0;

    bool made_progress() const noexcept {
        return frames_executed != 0 || slabs_released != 0;
    }
};

// Releases completely empty compact slabs (0 mapped frames AND 0 retired frames) back to the arena
// so subsequent allocations reuse lower VAs instead of monotonically pushing linear memory higher.
// Retains at least 1 active slab (preferring the lowest-VA slab) to avoid alloc/release thrashing.
// Caller must hold XMemState::mutex and MUST NOT hold guest_window::RelocationScope.
template <typename Slabs, typename Ops>
size_t release_empty_compact_slabs(Slabs& compact_slabs, Ops& ops) {
    if (compact_slabs.size() <= 1) {
        return 0;
    }
    size_t released = 0;
    for (size_t i = compact_slabs.size(); i > 0 && compact_slabs.size() > 1; --i) {
        const size_t idx = i - 1;
        const auto slab = compact_slabs[idx];
        if (slab.mapped_frames != 0 || slab.retired_frames != 0) {
            continue;
        }
        bool abort_release = false;
        if (slab.homed_frames != 0) {
            using PagePtr = decltype(ops.slab_owner(uint64_t{0}));
            std::vector<std::pair<PagePtr, uint64_t>> zero_to_evacuate;
            std::vector<std::pair<PagePtr, uint64_t>> non_zero_to_evacuate;
            for (uint64_t va = slab.base; va + kFrameSizeBytes <= slab.base + slab.size;
                 va += kFrameSizeBytes) {
                PagePtr owner = ops.slab_owner(va);
                if (owner == nullptr) {
                    continue;
                }
                if (!owner->window_slots.empty()) {
                    abort_release = true;
                    break;
                }
                const auto* bytes = static_cast<const uint8_t*>(ops.host_of(va));
                const size_t len = static_cast<size_t>(owner->page_size);
                if (xmem_lazy::is_all_zero_or_unmaterialized(bytes, len)) {
                    zero_to_evacuate.emplace_back(owner, va);
                } else {
                    non_zero_to_evacuate.emplace_back(owner, va);
                }
            }
            if (abort_release) {
                continue;
            }
            // Avoid spiking GuestHeap / fragmenting freed 8 MiB arena holes with 2 MiB GuestHeap
            // segments by copying substantial live non-zero unmapped pages out of a slab. Release
            // immediately when 0 non-zero pages remain or when only a tiny stray tail
            // (<= min(slab.size / 16, 512 KiB)) is pinning the slab.
            const uint64_t max_evacuate_non_zero_bytes =
                std::min<uint64_t>(slab.size / 16, uint64_t{512} << 10);
            if (non_zero_to_evacuate.size() * kFrameSizeBytes > max_evacuate_non_zero_bytes) {
                continue;
            }
            std::vector<uint64_t> new_stores;
            new_stores.reserve(non_zero_to_evacuate.size());
            GuestHeap& heap = default_guest_heap();
            for (const auto& [owner, va] : non_zero_to_evacuate) {
                const auto* bytes = static_cast<const uint8_t*>(ops.host_of(va));
                const size_t len = static_cast<size_t>(owner->page_size);
                const uint64_t store = heap.alloc(len, kPageSize, HeapFamily::XMem);
                if (store == 0) {
                    abort_release = true;
                    break;
                }
                std::memcpy(heap.to_host(store), bytes, len);
                new_stores.push_back(store);
            }
            if (abort_release) {
                for (const uint64_t store : new_stores) {
                    if (store != 0) {
                        heap.free(store);
                    }
                }
                continue;
            }
            for (const auto& [owner, va] : zero_to_evacuate) {
                if (owner->store_va != 0) {
                    heap.free(owner->store_va);
                    owner->store_va = 0;
                }
                owner->home_va = 0;
                ops.erase_moved_home(va);
            }
            for (size_t k = 0; k < non_zero_to_evacuate.size(); ++k) {
                PagePtr owner = non_zero_to_evacuate[k].first;
                const uint64_t va = non_zero_to_evacuate[k].second;
                if (owner->store_va != 0) {
                    heap.free(owner->store_va);
                }
                owner->store_va = new_stores[k];
                owner->home_va = 0;
                ops.erase_moved_home(va);
            }
        }
        ops.release_slab_at(idx, slab.base, slab.size);
        ++released;
    }
    return released;
}

// O(S) check for any slab with 0 mapped frames; sweeps safe retired frames only when a 0-mapped
// slab is blocked solely by retired frames, then releases all empty slabs.
template <typename Slabs, typename Ops>
void maybe_release_empty_compact_slabs(Slabs& compact_slabs, bool has_retired_queue, Ops& ops) {
    if (compact_slabs.size() <= 1) {
        return;
    }
    bool any_empty = false;
    bool any_retired_only = false;
    for (const auto& slab : compact_slabs) {
        if (slab.mapped_frames == 0) {
            if (slab.retired_frames == 0) {
                any_empty = true;
            } else {
                any_retired_only = true;
            }
        }
    }
    if (any_retired_only && has_retired_queue) {
        ops.sweep_safe_retired();
        any_empty = true;
    }
    if (any_empty) {
        release_empty_compact_slabs(compact_slabs, ops);
    }
}

template <typename Slabs>
void populate_slab_descriptors(const Slabs& compact_slabs,
                               std::vector<xmem_slab_reclaim::SlabDescriptor>& out) {
    out.clear();
    if (out.capacity() < compact_slabs.size()) {
        out.reserve(compact_slabs.size());
    }
    for (size_t i = 0; i < compact_slabs.size(); ++i) {
        const auto& s = compact_slabs[i];
        const uint32_t total = static_cast<uint32_t>(s.size / kFrameSizeBytes);
        const uint32_t unmapped_homed =
            s.homed_frames > s.mapped_frames ? (s.homed_frames - s.mapped_frames) : 0u;
        const uint32_t used = s.homed_frames + s.retired_frames;
        const uint32_t free_f = total > used ? (total - used) : 0u;
        out.push_back(xmem_slab_reclaim::SlabDescriptor{
            static_cast<uint32_t>(i),
            s.base,
            s.size,
            s.mapped_frames,
            s.retired_frames,
            unmapped_homed,
            free_f,
        });
    }
}

template <typename Slabs, typename Ops>
void execute_unmapped_plan_moves(const Slabs& compact_slabs,
                                 const xmem_slab_reclaim::SlabReclaimPlan& plan,
                                 Ops& ops,
                                 uint32_t& out_moves,
                                 uint32_t& out_frames) {
    for (const auto& mv : plan.moves) {
        if (mv.frame_count == 0 || mv.src_slab == mv.dst_slab ||
            mv.src_slab >= compact_slabs.size() || mv.dst_slab >= compact_slabs.size()) {
            continue;
        }
        const auto& src = compact_slabs[mv.src_slab];
        const auto& dst = compact_slabs[mv.dst_slab];
        if (dst.base >= src.base || src.mapped_frames != 0 || src.retired_frames != 0) {
            continue;
        }
        uint32_t moved = 0;
        uint64_t dst_va = dst.base;
        const uint64_t dst_end = dst.base + dst.size;
        const uint64_t src_end = src.base + src.size;
        for (uint64_t src_va = src.base;
             src_va + kFrameSizeBytes <= src_end && moved < mv.frame_count;
             src_va += kFrameSizeBytes) {
            auto* owner = ops.slab_owner(src_va);
            if (owner == nullptr || !owner->window_slots.empty() ||
                owner->page_size != kFrameSizeBytes) {
                continue;
            }
            const auto* src_bytes = static_cast<const uint8_t*>(ops.host_of(src_va));
            if (xmem_lazy::is_all_zero_or_unmaterialized(src_bytes, kFrameSizeBytes)) {
                ops.unhome_zero_page(owner);
                ++moved;
                ++out_frames;
                continue;
            }
            while (dst_va + kFrameSizeBytes <= dst_end && !ops.is_frame_free(dst_va)) {
                dst_va += kFrameSizeBytes;
            }
            if (dst_va + kFrameSizeBytes > dst_end) {
                break;
            }
            std::memcpy(ops.host_of(dst_va), src_bytes, kFrameSizeBytes);
            ops.set_page_home(owner, dst_va);
            dst_va += kFrameSizeBytes;
            ++moved;
            ++out_frames;
        }
        if (moved != 0) {
            ++out_moves;
        }
    }
}

template <typename Slabs, typename Ops>
void evacuate_sparse_live_slabs(const Slabs& compact_slabs,
                                uint64_t soft_limit_bytes,
                                uint32_t remaining_frames,
                                std::vector<std::pair<uint64_t, uint64_t>>& run_scratch,
                                Ops& ops,
                                uint32_t& out_moves,
                                uint32_t& out_frames) {
    const size_t slab_count = compact_slabs.size();
    if (slab_count <= 1 || remaining_frames == 0) {
        return;
    }

    uint64_t prefix_non_blocked = 0;
    for (size_t i = 0; i < slab_count; ++i) {
        const auto& s = compact_slabs[i];
        const uint32_t total = static_cast<uint32_t>(s.size / kFrameSizeBytes);
        const uint32_t blocked = s.mapped_frames + s.retired_frames;
        prefix_non_blocked += total > blocked ? (total - blocked) : 0u;
    }

    uint64_t projected_bytes = ops.total_slab_bytes();
    uint32_t donors_attempted = 0;
    for (size_t donor_idx = slab_count - 1; donor_idx > 0; --donor_idx) {
        const auto& slab = compact_slabs[donor_idx];
        const uint32_t slab_frames = static_cast<uint32_t>(slab.size / kFrameSizeBytes);
        const uint32_t blocked = slab.mapped_frames + slab.retired_frames;
        const uint32_t donor_non_blocked = slab_frames > blocked ? (slab_frames - blocked) : 0u;
        prefix_non_blocked =
            prefix_non_blocked > donor_non_blocked ? (prefix_non_blocked - donor_non_blocked) : 0u;

        if (projected_bytes <= soft_limit_bytes || donors_attempted >= kMaxLiveDonorsPerPass ||
            remaining_frames == 0) {
            break;
        }
        if (slab.mapped_frames == 0 || slab.retired_frames != 0 || slab_frames == 0) {
            continue;
        }
        if (static_cast<uint64_t>(slab.mapped_frames) * 100ULL >
            static_cast<uint64_t>(slab_frames) * static_cast<uint64_t>(kMaxDonorFillPct)) {
            continue;
        }
        if (slab.mapped_frames > remaining_frames || slab.mapped_frames > prefix_non_blocked) {
            continue;
        }

        run_scratch.clear();
        uint64_t total_run_frames = 0;
        bool donor_ok = true;
        const uint64_t slab_end = slab.base + slab.size;
        for (uint64_t va = slab.base; va + kFrameSizeBytes <= slab_end; va += kFrameSizeBytes) {
            uint64_t run_first = 0;
            uint64_t run_len = 0;
            const int found = find_live_run_in_slab(ops, va, slab.base, slab_end, &run_first, &run_len);
            if (found == 0) {
                continue;
            }
            if (found < 0 || run_len == 0) {
                donor_ok = false;
                break;
            }
            bool seen = false;
            for (const auto& existing : run_scratch) {
                if (existing.first == run_first) {
                    seen = true;
                    break;
                }
            }
            if (seen) {
                continue;
            }
            total_run_frames += run_len;
            if (total_run_frames > remaining_frames || total_run_frames > prefix_non_blocked) {
                donor_ok = false;
                break;
            }
            run_scratch.emplace_back(run_first, run_len);
        }
        if (!donor_ok || run_scratch.empty()) {
            continue;
        }

        ++donors_attempted;
        bool all_moved = true;
        for (const auto& [run_first, run_len] : run_scratch) {
            const LiveRelocStatus st = ops.relocate_live_run_downward(run_first, run_len, donor_idx);
            if (st != LiveRelocStatus::Ok) {
                all_moved = false;
                break;
            }
            ++out_moves;
            out_frames += static_cast<uint32_t>(run_len);
            remaining_frames -= static_cast<uint32_t>(run_len);
            prefix_non_blocked =
                prefix_non_blocked > run_len ? (prefix_non_blocked - run_len) : 0u;
        }
        if (all_moved && compact_slabs[donor_idx].mapped_frames == 0) {
            projected_bytes -= std::min(projected_bytes, slab.size);
        }
    }
}

template <typename Slabs, typename Ops>
EvacuationPassResult run_downward_evacuation_pass(
    Slabs& compact_slabs,
    uint64_t soft_limit_bytes,
    std::vector<xmem_slab_reclaim::SlabDescriptor>& desc_scratch,
    std::vector<std::pair<uint64_t, uint64_t>>& run_scratch,
    xmem_slab_reclaim::SlabReclaimPlan& plan,
    xmem_slab_reclaim::SlabReclaimTelemetry& telemetry,
    Ops& ops) {
    EvacuationPassResult res{};
    if (compact_slabs.size() <= 1 || ops.total_slab_bytes() <= soft_limit_bytes) {
        return res;
    }

    auto run_unmapped_phase = [&](uint32_t frame_budget) {
        if (compact_slabs.size() <= 1 || ops.total_slab_bytes() <= soft_limit_bytes ||
            frame_budget == 0) {
            return;
        }
        populate_slab_descriptors(compact_slabs, desc_scratch);
        xmem_slab_reclaim::SlabReclaimConfig cfg;
        cfg.soft_limit_bytes = soft_limit_bytes;
        cfg.target_bytes = soft_limit_bytes;
        cfg.min_retained_slabs = 1;
        cfg.max_donor_fill_pct = kMaxDonorFillPct;
        cfg.max_moves_per_pass = kMaxUnmappedMovesPerPass;
        cfg.max_frames_per_pass = frame_budget;
        xmem_slab_reclaim::plan_downward_evacuation(
            desc_scratch.data(), desc_scratch.size(), cfg, plan);
        xmem_slab_reclaim::record_plan(telemetry, plan);
        if (!plan.triggered) {
            return;
        }
        uint32_t moves_exec = 0;
        uint32_t frames_exec = 0;
        if (!plan.moves.empty()) {
            execute_unmapped_plan_moves(compact_slabs, plan, ops, moves_exec, frames_exec);
        }
        uint32_t rel_slabs = 0;
        uint64_t rel_bytes = 0;
        if (!plan.releasable_slabs.empty() || frames_exec != 0) {
            const uint64_t bytes_before = ops.total_slab_bytes();
            rel_slabs = static_cast<uint32_t>(release_empty_compact_slabs(compact_slabs, ops));
            const uint64_t bytes_after = ops.total_slab_bytes();
            rel_bytes = bytes_before > bytes_after ? (bytes_before - bytes_after) : 0;
        }
        if (moves_exec != 0 || frames_exec != 0 || rel_slabs != 0 || rel_bytes != 0) {
            xmem_slab_reclaim::record_execution(
                telemetry, moves_exec, frames_exec, rel_slabs, rel_bytes);
            res.moves_executed += moves_exec;
            res.frames_executed += frames_exec;
            res.slabs_released += rel_slabs;
            res.bytes_reclaimed += rel_bytes;
        }
    };

    // Phase 1: Drain sparse unmapped-homed high-VA slabs strictly downward (zero RelocationScope).
    run_unmapped_phase(kMaxEvacFramesPerPass);

    // Phase 2: If still over soft_limit_bytes, relocate sparse live mapped window runs strictly
    // downward, sweep safe retired frames, and release newly emptied slabs.
    if (compact_slabs.size() > 1 && ops.total_slab_bytes() > soft_limit_bytes &&
        res.frames_executed < kMaxEvacFramesPerPass) {
        const uint32_t budget_left = kMaxEvacFramesPerPass - res.frames_executed;
        uint32_t live_moves = 0;
        uint32_t live_frames = 0;
        evacuate_sparse_live_slabs(
            compact_slabs, soft_limit_bytes, budget_left, run_scratch, ops, live_moves, live_frames);
        if (live_frames != 0) {
            ops.sweep_safe_retired();
            const uint64_t bytes_before = ops.total_slab_bytes();
            const uint32_t rel_slabs =
                static_cast<uint32_t>(release_empty_compact_slabs(compact_slabs, ops));
            const uint64_t bytes_after = ops.total_slab_bytes();
            const uint64_t rel_bytes = bytes_before > bytes_after ? (bytes_before - bytes_after) : 0;
            xmem_slab_reclaim::record_execution(
                telemetry, live_moves, live_frames, rel_slabs, rel_bytes);
            res.moves_executed += live_moves;
            res.frames_executed += live_frames;
            res.slabs_released += rel_slabs;
            res.bytes_reclaimed += rel_bytes;

            // Phase 1b: Any donor whose live runs just moved down may now be pinned solely by
            // unmapped homed frames — drain those downward too if budget remains.
            if (compact_slabs.size() > 1 && ops.total_slab_bytes() > soft_limit_bytes &&
                res.frames_executed < kMaxEvacFramesPerPass) {
                run_unmapped_phase(kMaxEvacFramesPerPass - res.frames_executed);
            }
        }
    }

    return res;
}

}  // namespace playgta6::os::xmem_slab_evacuate
