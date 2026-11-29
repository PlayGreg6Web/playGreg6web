// Dirty-slot tracker for translated-window flushes (#2154, #663).
//
// In the browser (wasm64 + translated CPU window, os/guest_window.h) there is no OS write watch:
// Device::flush_cpu_buffers scans the window write-mark table once per submission (MarkPass::take_dirty)
// and receives the list of dirty 64 KiB slots. WindowSlotTracker<T> partitions live tracked entries
// into two disjoint sets so each flush visits O(dirty + unindexed) entries instead of linearly
// scanning every live buffer or relocated uniform / storage / IA home:
//   - indexed: entries whose [cpu_va, cpu_va + size) lies in the translated window and has been
//     primed, indexed by 64 KiB slot in os::guest_window::SlotIndex.
//   - unindexed: newly created entries, entries outside the translated window, or entries awaiting
//     re-indexing after a mode or alias-window transition.
//
// Not thread-safe: the owner holds its table lock.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_set>
#include <vector>

#include "os/guest_window.h"

namespace playgta6::gpu::d3d12_guest {

template <typename T>
class WindowSlotTracker {
public:
    // Registers a newly inserted entry as unindexed so the next window flush visits it.
    void note_new(T* entry) {
        if (entry != nullptr) {
            unindexed_.insert(entry);
        }
    }

    // Removes an entry on destruction or eviction from both the slot index and unindexed set.
    void erase(T* entry) {
        if (entry == nullptr) {
            return;
        }
        slot_index_.remove(entry);
        unindexed_.erase(entry);
    }

    // Indexes `entry` over translated-window range [cpu_va, cpu_va + size). If the range is empty
    // or outside the translated window, keeps `entry` unindexed and returns false.
    bool index(T* entry, uint64_t cpu_va, uint64_t size) {
        if (entry == nullptr) {
            return false;
        }
        if (!os::guest_window::in_window(cpu_va) || size == 0) {
            mark_unindexed(entry);
            return false;
        }
        slot_index_.add(entry, cpu_va, size);
        unindexed_.erase(entry);
        return true;
    }

    // Removes `entry` from the slot index and marks it unindexed (visited on every window flush).
    void mark_unindexed(T* entry) {
        if (entry == nullptr) {
            return;
        }
        slot_index_.remove(entry);
        unindexed_.insert(entry);
    }

    // Clears both the slot index and the unindexed set.
    void clear() {
        slot_index_.clear();
        unindexed_.clear();
    }

    // Clears the slot index and populates `unindexed_` with every live entry yielded by `for_each_live`
    // (invoked with a callback `void(T*)`). Used when entering/leaving window-indexed mode or when
    // GPU->CPU alias windows change.
    template <typename ForEach>
    void reset_all(ForEach&& for_each_live) {
        slot_index_.clear();
        unindexed_.clear();
        for_each_live([this](T* entry) {
            if (entry != nullptr) {
                unindexed_.insert(entry);
            }
        });
    }

    // Appends every indexed entry overlapping `dirty_slots` plus every unindexed entry into `out`,
    // sorted by `less` and deduplicated. Reuses `scratch` to avoid per-flush heap allocations.
    template <typename Less>
    void collect_candidates(const std::vector<uint64_t>& dirty_slots,
                            std::vector<const void*>* scratch,
                            std::vector<T*>* out,
                            Less&& less) const {
        out->clear();
        if (dirty_slots.empty() && unindexed_.empty()) {
            return;
        }
        scratch->clear();
        if (!dirty_slots.empty() && slot_index_.size() != 0) {
            slot_index_.collect(dirty_slots, scratch);
        }
        if (scratch->empty() && unindexed_.empty()) {
            return;
        }
        out->reserve(scratch->size() + unindexed_.size());
        for (const void* key : *scratch) {
            out->push_back(const_cast<T*>(static_cast<const T*>(key)));
        }
        out->insert(out->end(), unindexed_.begin(), unindexed_.end());
        if (out->size() > 1) {
            std::sort(out->begin(), out->end(), less);
            out->erase(std::unique(out->begin(), out->end()), out->end());
        }
    }

    size_t indexed_count() const { return slot_index_.size(); }
    size_t unindexed_count() const { return unindexed_.size(); }
    bool is_unindexed(const T* entry) const { return unindexed_.count(const_cast<T*>(entry)) != 0; }

private:
    os::guest_window::SlotIndex slot_index_;
    std::unordered_set<T*> unindexed_;
};

}  // namespace playgta6::gpu::d3d12_guest
