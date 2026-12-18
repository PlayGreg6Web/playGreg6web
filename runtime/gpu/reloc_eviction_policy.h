#pragma once

// Effective soft eviction bounds, single-pass upload span planning, lossless dirty-prefix
// tracking, and zero-alloc policy counters for storage relocation homes
// (Device::relocate_storage_buffer, #2419 / Wave 7K / Wave 9F).
//
// Keeps 3D gameplay storage working sets resident up to 12288 entries / 512 MiB without thrashing
// settled homes, decides fresh vs reused slots BEFORE encoding WriteBuffer packets (eliminating
// speculative fresh_writes encoding + discard), and tracks each slot's high-water bound byte
// length so reused slots skip guaranteed-zero tail bytes losslessly (even when prior occupants may
// have been written by GPU UAVs inside [0, old_size)).

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "gpu/upload_diff_helpers.h"

namespace playgta6::gpu::reloc_policy {

// Effective soft bounds for Device::relocate_storage_buffer:
// - 12288 entries keeps in-world 3D gameplay storage working sets resident across presents.
// - 512 MiB soft byte cap prevents intra-frame thrashing of active scene storage working sets while
//   2-present idle reclaim promptly sheds cold wide/dedicated homes.
inline constexpr size_t kSoftMaxEntries = 12288;
inline constexpr uint64_t kSoftMaxBytes = uint64_t{512u} << 20;
// Bounded victims evicted per miss when over kSoftMaxEntries / kSoftMaxBytes so each miss stays O(1).
inline constexpr size_t kSoftByteEvictCap = 64;
// Bounded prior-frame non-wide dedicated buffers defer-destroyed per miss when tiny LRU-front
// shared slots fail to bring total bytes back under soft_max_bytes().
inline constexpr size_t kSoftDedicatedByteEvictCap = 16;

// Any prior-frame home (`last_used_present < present`) may be safely evicted from the relocation map
// when over soft bounds: dedicated buffers are defer-destroyed (`destroy_or_defer_resource`), and
// unsettled shared-chunk slots are dropped without recycling so in-flight GPU draws never observe
// overwritten bytes. Current-frame homes (`last_used_present >= present`) are never soft-evicted.
inline constexpr bool can_evict_soft_home(uint64_t present, uint64_t last_used_present) noexcept {
    return last_used_present < present;
}

// Effective idle presents before reclaiming cold dedicated storage homes (both wide & non-wide):
// 2 idle presents protects current & previous present active scene buffers while promptly
// reclaiming genuinely cold wide/dedicated homes.
inline constexpr uint64_t kColdReclaimIdlePresents = 2;

// Wide storage homes count toward total `soft_max_bytes()` enforcement once idle for at least
// `kColdReclaimIdlePresents` presents (never evicting homes used in the current or previous present).
inline constexpr bool can_evict_soft_wide_home(uint64_t present, uint64_t last_used_present) noexcept {
    return present >= last_used_present + kColdReclaimIdlePresents;
}

// A shared-chunk slot may only be returned to `storage_relocation_free_` for immediate in-place
// overwrite once at least `reuse_after_presents` presents have elapsed since its last bind.
inline constexpr bool can_recycle_shared_slot(uint64_t present, uint64_t last_used_present,
                                              uint64_t reuse_after_presents) noexcept {
    return present >= last_used_present + reuse_after_presents;
}
// Minimum ring-upload bytes saved (and >= 75% zero fraction) before destroying a settled dirty
// dedicated buffer in favor of a fresh WebGPU zero-initialized CreateBuffer.
inline constexpr uint64_t kDedicatedFreshZeroMinSavedBytes = uint64_t{32u} << 10;
// Extra capacity slack allowed when reusing a settled slot for a smaller request.
inline constexpr uint64_t kMaxReuseSlackBytes = uint64_t{64u} << 10;

inline constexpr uint64_t max_reuse_capacity(uint64_t need) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t doubled = need <= kMax / 2u ? need * 2u : kMax;
    const uint64_t padded = need <= kMax - kMaxReuseSlackBytes ? need + kMaxReuseSlackBytes : kMax;
    return doubled > padded ? doubled : padded;
}

enum class EvictReason : uint8_t {
    SoftEntry = 0,
    SoftBytes = 1,
    Hard = 2,
    ColdReclaim = 3,
};

inline constexpr EvictReason classify_eviction(bool hard, bool soft_bytes) noexcept {
    return hard ? EvictReason::Hard : (soft_bytes ? EvictReason::SoftBytes : EvictReason::SoftEntry);
}

template <typename ResT, typename BridgeT>
inline bool is_unaligned_resource_va(const BridgeT* bridge, uint64_t va, uint64_t alignment,
                                     bool require_zero_offset) {
    if (bridge == nullptr) {
        return false;
    }
    ResT res{};
    return bridge->resolve_gpu_va(va, &res) && res.offset != 0u &&
           ((res.offset % alignment) != 0u || require_zero_offset);
}

// Fixed-size, zero-alloc, lock-free power-of-2 ring of recently evicted guest VAs for detecting
// thrash re-misses in Device::relocate_storage_buffer (#2419).
class RelocRecentlyEvictedRing {
public:
    static constexpr size_t kCapacity = 512;
    static_assert((kCapacity & (kCapacity - 1u)) == 0u, "kCapacity must be a power of two");

    RelocRecentlyEvictedRing() noexcept { reset(); }

    void note_evicted_va(uint64_t va) noexcept {
        if (va == 0u) {
            return;
        }
        const uint64_t slot = cursor_.fetch_add(1u, std::memory_order_relaxed) & (kCapacity - 1u);
        vas_[static_cast<size_t>(slot)].store(va, std::memory_order_relaxed);
    }

    bool was_recently_evicted(uint64_t va) const noexcept {
        if (va == 0u) {
            return false;
        }
        const uint64_t written = cursor_.load(std::memory_order_relaxed);
        const size_t limit = written < kCapacity ? static_cast<size_t>(written) : kCapacity;
        for (size_t i = 0; i < limit; ++i) {
            if (vas_[i].load(std::memory_order_relaxed) == va) {
                return true;
            }
        }
        return false;
    }

    void reset() noexcept {
        for (auto& slot : vas_) {
            slot.store(0u, std::memory_order_relaxed);
        }
        cursor_.store(0u, std::memory_order_relaxed);
    }

private:
    std::array<std::atomic<uint64_t>, kCapacity> vas_{};
    std::atomic<uint64_t> cursor_{0};
};

struct RelocPolicyStatsSnapshot {
    uint64_t misses_dedicated = 0;
    uint64_t misses_shared = 0;
    uint64_t misses_from_unaligned_resource = 0;
    uint64_t reused_slots = 0;
    uint64_t fresh_slots = 0;
    uint64_t soft_entry_evicts = 0;
    uint64_t soft_byte_evicts = 0;
    uint64_t hard_evicts = 0;
    uint64_t re_misses_recently_evicted = 0;
    uint64_t uploaded_bytes = 0;
    uint64_t fresh_nonzero_bytes = 0;
};

// Zero-alloc, relaxed-atomic counters + recently-evicted VA ring for storage relocation policy
// attribution (#2419).
struct RelocPolicyStats {
    std::atomic<uint64_t> misses_dedicated{0};
    std::atomic<uint64_t> misses_shared{0};
    std::atomic<uint64_t> misses_from_unaligned_resource{0};
    std::atomic<uint64_t> reused_slots{0};
    std::atomic<uint64_t> fresh_slots{0};
    std::atomic<uint64_t> soft_entry_evicts{0};
    std::atomic<uint64_t> soft_byte_evicts{0};
    std::atomic<uint64_t> hard_evicts{0};
    std::atomic<uint64_t> re_misses_recently_evicted{0};
    std::atomic<uint64_t> uploaded_bytes{0};
    std::atomic<uint64_t> fresh_nonzero_bytes{0};
    RelocRecentlyEvictedRing recently_evicted;

    void note_evicted_va(uint64_t va) noexcept { recently_evicted.note_evicted_va(va); }
    bool was_recently_evicted(uint64_t va) const noexcept { return recently_evicted.was_recently_evicted(va); }

    void note_miss(uint64_t va, bool dedicated, bool from_unaligned_resource, uint64_t fresh_nonzero) noexcept {
        (dedicated ? misses_dedicated : misses_shared).fetch_add(1u, std::memory_order_relaxed);
        if (from_unaligned_resource) {
            misses_from_unaligned_resource.fetch_add(1u, std::memory_order_relaxed);
        }
        if (was_recently_evicted(va)) {
            re_misses_recently_evicted.fetch_add(1u, std::memory_order_relaxed);
        }
        if (fresh_nonzero != 0u) {
            fresh_nonzero_bytes.fetch_add(fresh_nonzero, std::memory_order_relaxed);
        }
    }

    void note_eviction(uint64_t va, EvictReason reason) noexcept {
        note_evicted_va(va);
        switch (reason) {
            case EvictReason::SoftEntry:
                soft_entry_evicts.fetch_add(1u, std::memory_order_relaxed);
                break;
            case EvictReason::SoftBytes:
                soft_byte_evicts.fetch_add(1u, std::memory_order_relaxed);
                break;
            case EvictReason::Hard:
                hard_evicts.fetch_add(1u, std::memory_order_relaxed);
                break;
            case EvictReason::ColdReclaim:
                break;
        }
    }

    void note_placement(bool reused, uint64_t uploaded) noexcept {
        (reused ? reused_slots : fresh_slots).fetch_add(1u, std::memory_order_relaxed);
        if (uploaded != 0u) {
            uploaded_bytes.fetch_add(uploaded, std::memory_order_relaxed);
        }
    }

    RelocPolicyStatsSnapshot snapshot() const noexcept {
        RelocPolicyStatsSnapshot s{};
        s.misses_dedicated = misses_dedicated.load(std::memory_order_relaxed);
        s.misses_shared = misses_shared.load(std::memory_order_relaxed);
        s.misses_from_unaligned_resource = misses_from_unaligned_resource.load(std::memory_order_relaxed);
        s.reused_slots = reused_slots.load(std::memory_order_relaxed);
        s.fresh_slots = fresh_slots.load(std::memory_order_relaxed);
        s.soft_entry_evicts = soft_entry_evicts.load(std::memory_order_relaxed);
        s.soft_byte_evicts = soft_byte_evicts.load(std::memory_order_relaxed);
        s.hard_evicts = hard_evicts.load(std::memory_order_relaxed);
        s.re_misses_recently_evicted = re_misses_recently_evicted.load(std::memory_order_relaxed);
        s.uploaded_bytes = uploaded_bytes.load(std::memory_order_relaxed);
        s.fresh_nonzero_bytes = fresh_nonzero_bytes.load(std::memory_order_relaxed);
        return s;
    }

    void reset() noexcept {
        misses_dedicated.store(0u, std::memory_order_relaxed);
        misses_shared.store(0u, std::memory_order_relaxed);
        misses_from_unaligned_resource.store(0u, std::memory_order_relaxed);
        reused_slots.store(0u, std::memory_order_relaxed);
        fresh_slots.store(0u, std::memory_order_relaxed);
        soft_entry_evicts.store(0u, std::memory_order_relaxed);
        soft_byte_evicts.store(0u, std::memory_order_relaxed);
        hard_evicts.store(0u, std::memory_order_relaxed);
        re_misses_recently_evicted.store(0u, std::memory_order_relaxed);
        uploaded_bytes.store(0u, std::memory_order_relaxed);
        fresh_nonzero_bytes.store(0u, std::memory_order_relaxed);
        recently_evicted.reset();
    }
};

inline constexpr uint64_t align_up_4(uint64_t v) noexcept {
    return (v + 3u) & ~uint64_t{3u};
}

// Upper limits of the soft bounds' boot overrides (Device::kStorageRelocationHardBytes / Entries).
inline constexpr uint64_t kSoftMaxBytesLimit = uint64_t{1u} << 30;
inline constexpr size_t kSoftMaxEntriesLimit = 65536;

namespace detail {
inline std::atomic<uint64_t> g_soft_max_bytes{kSoftMaxBytes};
inline std::atomic<size_t> g_soft_max_entries{kSoftMaxEntries};
}  // namespace detail

// Effective soft bounds (boot options "storage_reloc_cap_mb" / "storage_reloc_max_entries", #2419).
inline uint64_t soft_max_bytes() noexcept { return detail::g_soft_max_bytes.load(std::memory_order_relaxed); }
inline size_t soft_max_entries() noexcept { return detail::g_soft_max_entries.load(std::memory_order_relaxed); }
// 0 restores the default; other values are clamped to [1 MiB, kSoftMaxBytesLimit] / [64, kSoftMaxEntriesLimit].
inline void set_soft_max_bytes(uint64_t bytes) noexcept {
    detail::g_soft_max_bytes.store(bytes == 0 ? kSoftMaxBytes : std::clamp<uint64_t>(bytes, uint64_t{1u} << 20,
                                                                                     kSoftMaxBytesLimit),
                                   std::memory_order_relaxed);
}
inline void set_soft_max_entries(size_t entries) noexcept {
    detail::g_soft_max_entries.store(entries == 0 ? kSoftMaxEntries
                                                  : std::clamp<size_t>(entries, 64, kSoftMaxEntriesLimit),
                                     std::memory_order_relaxed);
}

inline bool over_soft_bytes(uint64_t live_bytes, uint64_t need) noexcept {
    const uint64_t cap = soft_max_bytes();
    return need > cap || live_bytes > cap - need;
}

inline bool over_soft_bound(size_t live_entries, uint64_t live_bytes, uint64_t need) noexcept {
    return live_entries >= soft_max_entries() || over_soft_bytes(live_bytes, need);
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
