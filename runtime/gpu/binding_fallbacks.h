// Per shader-hash table of the draws / dispatches that were recorded with at least one binding bound
// to a null/dummy resource because the sidecar entry was unresolved or the descriptor slot was empty
// (descriptor_heap BindResourceKind::Null). No draw is dropped by this; the picture may be wrong.
// Whole-run and per draws/frame phase (phase_hash_counts.h). Only the fallback path touches it (one
// mutex + hash-map update per draw that bound a null entry), never a clean draw.
#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

#include "gpu/phase_hash_counts.h"
#include "gpu/stage_reflection.h"

namespace playgta6::gpu::d3d12_guest {

class BindingFallbackTable {
public:
    enum class Reason : uint8_t { Unresolved, EmptySlot, Count };
    static constexpr size_t kReasons = static_cast<size_t>(Reason::Count);
    static constexpr size_t kMaxHashes = BoundedHashCounts<kReasons>::kMaxHashes;
    static constexpr size_t kUnresolvedReasonKinds = kUnresolvedReasonKindCount;
    using Counts = HashCounts<kReasons>;
    using UnresolvedReasonCounts = HashCounts<kUnresolvedReasonKinds>;

    static const char* reason_name(size_t r) { return r == 0 ? "unresolved_entry" : r == 1 ? "empty_slot" : "?"; }

    void record(uint64_t hash, Reason reason, bool dispatch, uint64_t n = 1) {
        total_.fetch_add(n, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(mu_);
        const size_t r = static_cast<size_t>(reason);
        map_.add(hash, r, dispatch, n);
        phases_.add(current_gpu_phase(), hash, r, dispatch, n);
        if (reason == Reason::Unresolved) {
            constexpr size_t u = static_cast<size_t>(UnresolvedReasonKind::Unspecified);
            (dispatch ? unresolved_reasons_.dispatches : unresolved_reasons_.draws)[u] += n;
        }
    }
    void record_unresolved(uint64_t hash, UnresolvedReasonKind unresolved_reason, bool dispatch, uint64_t n = 1) {
        total_.fetch_add(n, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(mu_);
        constexpr size_t r = static_cast<size_t>(Reason::Unresolved);
        map_.add(hash, r, dispatch, n);
        phases_.add(current_gpu_phase(), hash, r, dispatch, n);
        const size_t idx = static_cast<size_t>(unresolved_reason);
        const size_t slot = idx < kUnresolvedReasonKinds ? idx : static_cast<size_t>(UnresolvedReasonKind::Other);
        (dispatch ? unresolved_reasons_.dispatches : unresolved_reasons_.draws)[slot] += n;
        if (slot > 0 && slot < 32) {
            auto it = per_hash_unresolved_masks_.find(hash);
            if (it != per_hash_unresolved_masks_.end()) {
                it->second |= (uint32_t{1} << slot);
            } else if (per_hash_unresolved_masks_.size() < kMaxHashes) {
                per_hash_unresolved_masks_.emplace(hash, uint32_t{1} << slot);
            }
        }
    }
    void record_unresolved(uint64_t hash, std::string_view unresolved_reason, bool dispatch, uint64_t n = 1) {
        record_unresolved(hash, classify_unresolved_reason(unresolved_reason), dispatch, n);
    }
    void reset() {
        std::lock_guard<std::mutex> lock(mu_);
        map_.clear();
        phases_.clear();
        unresolved_reasons_ = {};
        per_hash_unresolved_masks_.clear();
    }
    // Draws + dispatches recorded with a null / dummy binding so far (lock-free: the GPU stall watcher reads it).
    uint64_t total() const { return total_.load(std::memory_order_relaxed); }
    size_t tracked() const {
        std::lock_guard<std::mutex> lock(mu_);
        return map_.tracked();
    }
    UnresolvedReasonCounts unresolved_reason_counts() const {
        std::lock_guard<std::mutex> lock(mu_);
        return unresolved_reasons_;
    }
    uint32_t unresolved_reason_mask_for(uint64_t hash) const {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = per_hash_unresolved_masks_.find(hash);
        return it != per_hash_unresolved_masks_.end() ? it->second : 0u;
    }
    // {"tracked","max_hashes","evicted","other":{...},"entries":[...],"phases":[...],"unresolved_reasons":{...}}
    std::string detail_json() const;

private:
    mutable std::mutex mu_;
    BoundedHashCounts<kReasons> map_;
    PhaseHashMaps<kReasons> phases_;
    UnresolvedReasonCounts unresolved_reasons_{};
    std::unordered_map<uint64_t, uint32_t> per_hash_unresolved_masks_;  // bounded to kMaxHashes
    std::atomic<uint64_t> total_{0};
};

BindingFallbackTable& binding_fallback_table();

}  // namespace playgta6::gpu::d3d12_guest
