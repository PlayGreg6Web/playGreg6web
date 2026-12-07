#pragma once

// Effective soft eviction bounds, single-pass upload span planning, and lossless dirty-prefix
// tracking for storage relocation homes (Device::relocate_storage_buffer, #2419 / Wave 7K).
//
// Keeps 3D gameplay storage working sets (> 512 entries) resident up to 4096 entries / 384 MiB
// without thrashing settled homes, decides fresh vs reused slots BEFORE encoding WriteBuffer
// packets (eliminating speculative fresh_writes encoding + discard), and tracks each slot's
// high-water bound byte length so reused slots skip guaranteed-zero tail bytes losslessly (even
// when prior occupants may have been written by GPU UAVs inside [0, old_size)).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "gpu/upload_diff_helpers.h"

namespace playgta6::gpu::reloc_policy {

// Effective soft bounds for Device::relocate_storage_buffer:
// - 4096 entries (up from legacy 512) keeps 3D gameplay working sets resident across presents.
// - 384 MiB soft byte cap bounds settled VRAM well below the 1 GiB hard bound.
inline constexpr size_t kSoftMaxEntries = 4096;
inline constexpr uint64_t kSoftMaxBytes = uint64_t{384u} << 20;
// Bounded settled victims evicted per miss when over kSoftMaxBytes so each miss stays O(1).
inline constexpr size_t kSoftByteEvictCap = 16;
// Minimum ring-upload bytes saved (and >= 75% zero fraction) before destroying a settled dirty
// dedicated buffer in favor of a fresh WebGPU zero-initialized CreateBuffer.
inline constexpr uint64_t kDedicatedFreshZeroMinSavedBytes = uint64_t{256u} << 10;

inline constexpr uint64_t align_up_4(uint64_t v) noexcept {
    return (v + 3u) & ~uint64_t{3u};
}

inline bool over_soft_bytes(uint64_t live_bytes, uint64_t need) noexcept {
    return need > kSoftMaxBytes || live_bytes > kSoftMaxBytes - need;
}

inline bool over_soft_bound(size_t live_entries, uint64_t live_bytes, uint64_t need) noexcept {
    return live_entries >= kSoftMaxEntries || over_soft_bytes(live_bytes, need);
}

inline bool over_hard_bound(size_t live_entries, uint64_t live_bytes, uint64_t need, size_t hard_max_entries,
                            uint64_t hard_max_bytes) noexcept {
    return live_entries >= hard_max_entries || need > hard_max_bytes || live_bytes > hard_max_bytes - need;
}

// True when reusing a settled dedicated buffer whose [0, prior_dirty_end) may hold stale data
// would force >= kDedicatedFreshZeroMinSavedBytes (and >= 75% of overwrite_end) of redundant zero
// WriteBuffer traffic compared to destroying it and allocating a fresh zero-initialized buffer.
inline bool should_prefer_fresh_dedicated_home(bool dedicated, uint64_t prior_dirty_end, uint64_t write_len,
                                               uint64_t fresh_upload_bytes) noexcept {
    if (!dedicated || write_len < kDedicatedFreshZeroMinSavedBytes) {
        return false;
    }
    const uint64_t overwrite_end = std::min<uint64_t>(write_len, align_up_4(prior_dirty_end));
    if (overwrite_end < kDedicatedFreshZeroMinSavedBytes || fresh_upload_bytes >= overwrite_end) {
        return false;
    }
    const uint64_t saved = overwrite_end - fresh_upload_bytes;
    return saved >= kDedicatedFreshZeroMinSavedBytes && fresh_upload_bytes * 4u <= overwrite_end;
}

// Scans `[data, data + write_len)` outside locks to find coalesced non-zero spans for a fresh
// zero-initialized home without encoding any CommandEncoder packets or touching ring_bytes stats.
inline uint64_t plan_fresh_nonzero_spans(const uint8_t* data, uint64_t write_len,
                                         std::vector<upload_diff::DirtySpan>* out_spans,
                                         uint64_t gap_merge_bytes = upload_diff::kDefaultGapMergeBytes) {
    out_spans->clear();
    if (data == nullptr || write_len == 0u) {
        return 0u;
    }
    if (upload_diff::all_zero_bytes_simd(data, static_cast<size_t>(write_len))) {
        return 0u;
    }
    if (write_len <= 256u) {
        out_spans->push_back(upload_diff::DirtySpan{0u, write_len});
        return write_len;
    }
    upload_diff::append_dirty_spans(0u, nullptr, data, static_cast<size_t>(write_len), write_len, gap_merge_bytes,
                                    out_spans);
    uint64_t total = 0u;
    for (const upload_diff::DirtySpan& sp : *out_spans) {
        total += sp.length;
    }
    return total;
}

// Combines a reused slot's potentially dirty prefix `[0, min(prior_dirty_end, write_len))` with
// precomputed `fresh_spans` (non-zero spans in `[0, write_len)`) in O(fresh_spans.size()) without
// re-scanning guest bytes. Bytes in `[prior_dirty_end, write_len)` are guaranteed WebGPU-zeroed,
// so zero stretches there are skipped losslessly. Returns total bytes to encode in WriteBuffer.
inline uint64_t build_reloc_upload_spans(uint64_t write_len, uint64_t prior_dirty_end,
                                         const std::vector<upload_diff::DirtySpan>& fresh_spans,
                                         std::vector<upload_diff::DirtySpan>* out_spans,
                                         uint64_t gap_merge_bytes = upload_diff::kDefaultGapMergeBytes) {
    out_spans->clear();
    if (write_len == 0u) {
        return 0u;
    }
    const uint64_t overwrite_end = std::min<uint64_t>(write_len, align_up_4(prior_dirty_end));
    if (overwrite_end == 0u) {
        *out_spans = fresh_spans;
        uint64_t total = 0u;
        for (const upload_diff::DirtySpan& sp : *out_spans) {
            total += sp.length;
        }
        return total;
    }
    if (overwrite_end >= write_len) {
        out_spans->push_back(upload_diff::DirtySpan{0u, write_len});
        return write_len;
    }
    out_spans->push_back(upload_diff::DirtySpan{0u, overwrite_end});
    for (const upload_diff::DirtySpan& sp : fresh_spans) {
        const uint64_t sp_end = sp.offset + sp.length;
        if (sp_end <= overwrite_end) {
            continue;
        }
        const uint64_t start = std::max<uint64_t>(sp.offset, overwrite_end);
        upload_diff::DirtySpan& prev = out_spans->back();
        const uint64_t prev_end = prev.offset + prev.length;
        if (start <= prev_end + gap_merge_bytes) {
            prev.length = sp_end - prev.offset;
        } else {
            out_spans->push_back(upload_diff::DirtySpan{start, sp_end - start});
        }
    }
    uint64_t total = 0u;
    for (const upload_diff::DirtySpan& sp : *out_spans) {
        total += sp.length;
    }
    return total;
}

// Bounded, thread-safe tracker of the maximum bound/written byte extent of each storage relocation
// slot `(owner, buffer_id, offset)` since its WebGPU CreateBuffer. Missing entries fall back
// conservatively to `fallback_capacity` (full overwrite), preserving 100% losslessness under any
// eviction or concurrent GPU UAV write.
class SlotDirtyTracker {
public:
    static constexpr size_t kMaxTrackedSlots = 131072;

    explicit SlotDirtyTracker(size_t max_slots = kMaxTrackedSlots) noexcept
        : max_slots_(max_slots != 0u ? max_slots : 1u) {}

    void clear_buffer(const void* owner, uint32_t buffer_id) {
        std::lock_guard<std::mutex> lock(mutex_);
        const BufferKey key{reinterpret_cast<uintptr_t>(owner), buffer_id};
        const auto it = by_buffer_.find(key);
        if (it == by_buffer_.end()) {
            return;
        }
        total_slots_ -= std::min(total_slots_, it->second.size());
        by_buffer_.erase(it);
    }

    uint64_t lookup_dirty_end(const void* owner, uint32_t buffer_id, uint64_t offset,
                              uint64_t fallback_capacity) const {
        std::lock_guard<std::mutex> lock(mutex_);
        const BufferKey key{reinterpret_cast<uintptr_t>(owner), buffer_id};
        const auto bit = by_buffer_.find(key);
        if (bit == by_buffer_.end()) {
            return fallback_capacity;
        }
        const auto oit = bit->second.find(offset);
        if (oit == bit->second.end()) {
            return fallback_capacity;
        }
        return std::min(oit->second, fallback_capacity);
    }

    void note_bound(const void* owner, uint32_t buffer_id, uint64_t offset, uint64_t bound_end) {
        std::lock_guard<std::mutex> lock(mutex_);
        const BufferKey key{reinterpret_cast<uintptr_t>(owner), buffer_id};
        auto& offsets = by_buffer_[key];
        const auto [oit, inserted] = offsets.emplace(offset, bound_end);
        if (!inserted) {
            if (bound_end > oit->second) {
                oit->second = bound_end;
            }
            return;
        }
        ++total_slots_;
        while (total_slots_ > max_slots_ && by_buffer_.size() > 1u) {
            auto victim = by_buffer_.begin();
            if (victim->first == key) {
                ++victim;
            }
            total_slots_ -= std::min(total_slots_, victim->second.size());
            by_buffer_.erase(victim);
        }
        if (total_slots_ > max_slots_) {
            total_slots_ -= std::min(total_slots_, offsets.size());
            offsets.clear();
            offsets.emplace(offset, bound_end);
            total_slots_ = 1u;
        }
    }

    size_t tracked_slots() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return total_slots_;
    }

private:
    struct BufferKey {
        uintptr_t owner = 0;
        uint32_t buffer_id = 0;
        bool operator==(const BufferKey& o) const noexcept { return owner == o.owner && buffer_id == o.buffer_id; }
    };
    struct BufferKeyHash {
        size_t operator()(const BufferKey& k) const noexcept {
            const uint64_t h = static_cast<uint64_t>(k.owner) * 0x9e3779b97f4a7c15ull ^
                               (static_cast<uint64_t>(k.buffer_id) * 0xbf58476d1ce4e5b9ull);
            return static_cast<size_t>(h ^ (h >> 32u));
        }
    };

    size_t max_slots_;
    mutable std::mutex mutex_;
    std::unordered_map<BufferKey, std::unordered_map<uint64_t, uint64_t>, BufferKeyHash> by_buffer_;
    size_t total_slots_ = 0;
};

inline SlotDirtyTracker& global_slot_dirty_tracker() {
    static SlotDirtyTracker tracker;
    return tracker;
}

}  // namespace playgta6::gpu::reloc_policy
