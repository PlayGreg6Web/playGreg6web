// Native executor: bounded storage-alias scratch buffer pool model (#2419, #663).
//
// When a compute dispatch binds a writable storage range that overlaps another binding of the
// same buffer, the executor copies the aliased range into a scratch buffer (view_alias_model.h).
// Previously, `alias_scratch` rounded every size up to a full power of 2 (up to ~100% internal
// waste, e.g. 65 MiB -> 128 MiB) and kept every allocated scratch buffer resident for the
// lifetime of the device — measured at 866 MiB of GPU local VRAM (and ~866 MiB of WDDM host
// private commit) in docs/NATIVE_PERF_NOTES.md (#2642).
//
// This pure C++20 model (no WebGPU/Dawn headers) provides:
//   1. 1/4-step sub-bucket size classes above 1 KiB (4 linear subdivisions per power of 2,
//      aligned to 256 B; e.g. 64M, 80M, 96M, 112M, 128M), capping internal overhead to <= 25%.
//   2. Flat O(1) class indexing with per-dispatch borrow cursors (`begin_dispatch` /
//      `end_dispatch` in O(borrowed buckets)) and zero heap allocations on steady-state paths.
//   3. Frame-age + soft-budget LRU trimming (`trim_idle`) that evicts non-borrowed entries
//      unused for >= `idle_frames` and sheds bursts above `soft_budget_bytes` once unused for
//      >= `pressure_min_idle_frames` (default 2), invoking the caller's destroy callback.
//   4. Upsized reuse on a miss: an idle entry of a larger class (<= 2x) serves the request instead of a
//      new buffer, so copies of different sizes in successive dispatches share one large buffer.
#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace playgta6::gpu::native_exec {

inline constexpr uint64_t kAliasScratchMinBytes = 256;
inline constexpr uint64_t kAliasScratchAlignment = 256;
inline constexpr uint64_t kAliasScratchSubBucketBase = 1024;
inline constexpr unsigned kAliasScratchSubBucketShift = 2;  // 4 subdivisions per power of 2
// Largest 1/4-step size class representable in uint64_t without overflow: 7 * 2^61 (14 EiB).
inline constexpr uint64_t kAliasScratchMaxBytes = uint64_t{7} << 61;
// 4 linear 256 B classes [256..1024] + 53 bands * 4 sub-buckets [1280..2^63] + 3 top classes.
inline constexpr uint16_t kAliasScratchNumClasses = 219;

inline constexpr uint64_t kAliasScratchDefaultSoftBudgetBytes = uint64_t{64} << 20;  // 64 MiB
inline constexpr uint64_t kAliasScratchDefaultIdleFrames = 16;
inline constexpr uint64_t kAliasScratchPressureMinIdleFrames = 2;
inline constexpr uint64_t kAliasScratchUrgentBytes = uint64_t{128} << 20;           // 128 MiB
inline constexpr uint64_t kAliasScratchVramPressureBytes = uint64_t{1800} << 20;    // 1.8 GiB
inline constexpr uint64_t kAliasScratchTrimDawnMinFreedBytes = uint64_t{32} << 20;  // 32 MiB
// A miss may borrow an idle entry of a larger class up to this many times the requested class bytes.
inline constexpr uint64_t kAliasScratchUpsizeFactor = 2;

struct AliasScratchClass {
    uint16_t index = 0;  // [0, kAliasScratchNumClasses) when bytes != 0
    uint64_t bytes = 0;  // 0 on overflow (requested > kAliasScratchMaxBytes)
};

// Maps a requested byte size to its 256 B-aligned 1/4-step sub-bucket class.
// - size == 0 -> 256 B (minimum class)
// - 1..1024   -> 256, 512, 768, 1024 (256 B steps)
// - > 1024    -> 4 linear subdivisions per power of 2 (step = floor_pow2(size - 1) / 4),
//                giving strictly < 25% internal fragmentation (e.g. 64M, 80M, 96M, 112M, 128M).
// - > kAliasScratchMaxBytes -> {0, 0} (overflow sentinel; never wraps or loops).
constexpr AliasScratchClass alias_scratch_classify(uint64_t size) noexcept {
    if (size > kAliasScratchMaxBytes) {
        return AliasScratchClass{0, 0};
    }
    if (size <= kAliasScratchSubBucketBase) {
        const uint64_t clamped = size == 0 ? 1 : size;
        const uint64_t units = (clamped - 1) >> 8;  // 0..3
        return AliasScratchClass{
            static_cast<uint16_t>(units),
            (units + 1) << 8,
        };
    }
    const unsigned bit = static_cast<unsigned>(std::bit_width(size - 1) - 1);  // 10..63
    const uint64_t base = uint64_t{1} << bit;                                  // base < size <= 2*base
    const unsigned step_shift = bit - kAliasScratchSubBucketShift;             // >= 8 (step >= 256)
    const uint64_t offset = size - base;                                       // 1..base
    const uint64_t sub = (offset - 1) >> step_shift;                           // 0..3 (0..2 when bit==63)
    const uint64_t bytes = base + ((sub + 1) << step_shift);
    const uint16_t index = static_cast<uint16_t>(4u + (bit - 10u) * 4u + static_cast<unsigned>(sub));
    return AliasScratchClass{index, bytes};
}

constexpr uint64_t alias_scratch_size_class(uint64_t size) noexcept {
    return alias_scratch_classify(size).bytes;
}

struct AliasScratchPolicy {
    uint64_t soft_budget_bytes = kAliasScratchDefaultSoftBudgetBytes;
    uint64_t idle_frames = kAliasScratchDefaultIdleFrames;
    uint64_t pressure_min_idle_frames = kAliasScratchPressureMinIdleFrames;
};

// Computes the effective post-submit trim policy for the alias scratch pool.
// Normally preserves 2-frame in-flight protection for small working sets, but drops
// `pressure_min_idle_frames` to 0 for immediate post-submit eviction when live scratch
// bytes exceed max(soft_budget_bytes, 128 MiB) or when live_bytes > soft_budget_bytes
// while Dawn's allocator footprint is under VRAM pressure (>= 1.8 GiB).
constexpr AliasScratchPolicy alias_scratch_effective_policy(uint64_t live_bytes,
                                                            uint64_t soft_budget_bytes,
                                                            uint64_t idle_frames,
                                                            uint64_t allocator_allocated_bytes = 0) noexcept {
    const uint64_t clamped_idle =
        idle_frames < kAliasScratchPressureMinIdleFrames ? kAliasScratchPressureMinIdleFrames : idle_frames;
    const uint64_t urgent_threshold =
        soft_budget_bytes > kAliasScratchUrgentBytes ? soft_budget_bytes : kAliasScratchUrgentBytes;
    const bool urgent =
        live_bytes > urgent_threshold ||
        (live_bytes > soft_budget_bytes && allocator_allocated_bytes >= kAliasScratchVramPressureBytes);
    return AliasScratchPolicy{
        soft_budget_bytes,
        clamped_idle,
        urgent ? uint64_t{0} : kAliasScratchPressureMinIdleFrames,
    };
}

// True when a safe mid-frame post-submit trim of the alias scratch pool should run:
// live scratch bytes exceed `soft_budget_bytes` and no dispatch currently holds borrowed
// buffers, pending twin-writer merges, or pre-dispatch snapshots (#2419, #663).
constexpr bool should_trim_alias_scratch_midframe(uint64_t live_bytes,
                                                  uint64_t soft_budget_bytes,
                                                  size_t borrowed_buckets,
                                                  size_t pending_merges,
                                                  size_t pending_snaps) noexcept {
    return live_bytes > soft_budget_bytes && borrowed_buckets == 0 && pending_merges == 0 && pending_snaps == 0;
}

struct AliasScratchStats {
    uint64_t live_count = 0;
    uint64_t live_bytes = 0;
    uint64_t peak_bytes = 0;
    uint64_t hits = 0;
    uint64_t upsized = 0;  // hits served by an idle entry of a larger class (borrow_larger)
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t evicted_bytes = 0;
};

// Pure, GPU-independent bounded alias-scratch buffer pool templated on handle type `T`
// (e.g. `wgpu::Buffer` in native_executor.cpp or a lightweight mock handle in tests).
template <class T>
class AliasScratchPool {
public:
    struct Entry {
        T handle{};
        uint64_t bytes = 0;
        uint64_t last_used_frame = 0;
    };

    // Resets per-bucket borrow cursors in O(buckets borrowed since the previous reset).
    // Zero heap allocations. Call at the start of each aliasing dispatch.
    void begin_dispatch() noexcept {
        for (uint16_t i = 0; i < borrowed_count_; ++i) {
            Bucket& b = buckets_[borrowed_buckets_[i]];
            b.used = 0;
            b.in_borrowed_list = false;
        }
        borrowed_count_ = 0;
    }

    // Releases all active per-dispatch borrows so buffers become eligible for `trim_idle`.
    // Equivalent to `begin_dispatch()` in cost (O(borrowed buckets), zero allocations).
    void end_dispatch() noexcept { begin_dispatch(); }

    // Acquires a scratch buffer of at least `requested_bytes` for `current_frame`.
    // On a miss, invokes `create_fn(uint64_t class_bytes)` to allocate a new handle.
    // Returns default-constructed `T{}` without calling `create_fn` if `requested_bytes`
    // exceeds `kAliasScratchMaxBytes`.
    // Steady-state hits perform zero heap allocations.
    template <class CreateFn>
    T acquire(uint64_t requested_bytes, uint64_t current_frame, CreateFn&& create_fn) {
        const AliasScratchClass cls = alias_scratch_classify(requested_bytes);
        if (cls.bytes == 0) {
            return T{};
        }
        Bucket& b = buckets_[cls.index];
        if (b.used < b.entries.size()) {
            Entry& e = b.entries[b.used++];
            e.last_used_frame = current_frame;
            mark_borrowed(cls.index, b);
            ++stats_.hits;
            return e.handle;
        }
        if (Entry* up = borrow_larger(cls, current_frame)) {
            return up->handle;
        }
        T created = create_fn(cls.bytes);
        const bool was_empty = b.entries.empty();
        b.entries.push_back(Entry{std::move(created), cls.bytes, current_frame});
        if (was_empty) {
            b.class_bytes = cls.bytes;
            b.populated_pos = populated_count_;
            populated_buckets_[populated_count_++] = cls.index;
        }
        ++b.used;
        mark_borrowed(cls.index, b);
        ++stats_.misses;
        ++stats_.live_count;
        stats_.live_bytes += cls.bytes;
        if (stats_.live_bytes > stats_.peak_bytes) {
            stats_.peak_bytes = stats_.live_bytes;
        }
        return b.entries.back().handle;
    }

    // Searches all non-borrowed entries in populated buckets of class_bytes >= `min_bytes` for the
    // first entry satisfying `match_pred(const T&)`. On match, swaps it into the borrowed prefix
    // of its bucket, updates `last_used_frame`, increments `hits`, writes `*out_handle`, and
    // returns true (zero allocations). Enables content-aware scratch reuse across buckets (e.g.
    // sub-range hits inside a larger cached scratch buffer) without clobbering sibling entries.
    template <class MatchPred>
    bool try_borrow_matching(uint64_t min_bytes, uint64_t current_frame, MatchPred&& match_pred, T* out_handle) {
        for (uint16_t p = 0; p < populated_count_; ++p) {
            const uint16_t idx = populated_buckets_[p];
            Bucket& b = buckets_[idx];
            if (b.class_bytes < min_bytes || b.used >= b.entries.size()) continue;
            for (size_t i = b.used; i < b.entries.size(); ++i) {
                if (!match_pred(b.entries[i].handle)) continue;
                if (i != b.used) std::swap(b.entries[i], b.entries[b.used]);
                Entry& e = b.entries[b.used++];
                e.last_used_frame = current_frame;
                mark_borrowed(idx, b);
                ++stats_.hits;
                if (out_handle) *out_handle = e.handle;
                return true;
            }
        }
        return false;
    }

    // Like `acquire`, but when borrowing an idle entry from the requested class (or a larger class
    // via `borrow_larger`) prefers an entry where `!is_cached(const T&)` so a miss or twin writer
    // does not overwrite a still-valid cached read-only scratch buffer in another slot.
    template <class IsCachedPred, class CreateFn>
    T acquire_prefer_uncached(uint64_t requested_bytes, uint64_t current_frame, IsCachedPred&& is_cached,
                              CreateFn&& create_fn) {
        const AliasScratchClass cls = alias_scratch_classify(requested_bytes);
        if (cls.bytes == 0) {
            return T{};
        }
        Bucket& b = buckets_[cls.index];
        if (b.used < b.entries.size()) {
            size_t pick = b.used;
            for (size_t i = b.used; i < b.entries.size(); ++i) {
                if (!is_cached(b.entries[i].handle)) {
                    pick = i;
                    break;
                }
            }
            if (pick != b.used) std::swap(b.entries[pick], b.entries[b.used]);
            Entry& e = b.entries[b.used++];
            e.last_used_frame = current_frame;
            mark_borrowed(cls.index, b);
            ++stats_.hits;
            return e.handle;
        }
        if (Entry* up = borrow_larger_prefer_uncached(cls, current_frame, is_cached)) {
            return up->handle;
        }
        return acquire(requested_bytes, current_frame, std::forward<CreateFn>(create_fn));
    }

    // Trims idle buffers according to `policy`:
    //   1. Evicts every non-borrowed entry unused for >= `policy.idle_frames`.
    //   2. If `live_bytes > policy.soft_budget_bytes`, evicts oldest non-borrowed entries
    //      unused for >= `policy.pressure_min_idle_frames` (breaking equal-age ties by
    //      evicting larger size classes first) until `live_bytes <= policy.soft_budget_bytes`
    //      or no eligible entry remains.
    // Invokes `fn(T&)` once per evicted entry after detaching it from the pool.
    // Performs zero heap allocations on both no-op and eviction paths.
    // Returns the number of evicted buffers.
    // Same as `trim_idle`, except Pass 2 (soft-budget pressure) prefers evicting entries where
    // `!is_cached(const T&)` before live cached read-only scratch buffers of the same or newer age.
    template <class IsCachedPred, class OnDestroy>
    size_t trim_idle_prefer_uncached(uint64_t current_frame, const AliasScratchPolicy& policy,
                                     IsCachedPred&& is_cached, OnDestroy&& fn) {
        size_t evicted = 0;

        auto evict_entry = [&](uint16_t bucket_idx, size_t entry_idx) {
            Bucket& b = buckets_[bucket_idx];
            const uint64_t bytes = b.entries[entry_idx].bytes;
            T doomed = std::move(b.entries[entry_idx].handle);
            if (entry_idx + 1 < b.entries.size()) {
                b.entries[entry_idx] = std::move(b.entries.back());
            }
            b.entries.pop_back();
            --stats_.live_count;
            stats_.live_bytes -= bytes;
            ++stats_.evictions;
            stats_.evicted_bytes += bytes;
            if (b.entries.empty()) {
                remove_populated(bucket_idx);
            }
            ++evicted;
            fn(doomed);
        };

        // Pass 1: age-based idle eviction across populated buckets.
        for (uint16_t p = populated_count_; p > 0; --p) {
            const uint16_t bucket_idx = populated_buckets_[p - 1];
            Bucket& b = buckets_[bucket_idx];
            for (size_t i = b.used; i < b.entries.size();) {
                const uint64_t last = b.entries[i].last_used_frame;
                const uint64_t age = current_frame >= last ? (current_frame - last) : 0;
                if (age >= policy.idle_frames) {
                    evict_entry(bucket_idx, i);
                } else {
                    ++i;
                }
            }
        }

        // Pass 2: soft-budget pressure eviction (uncached entries first, then oldest, then largest).
        while (stats_.live_bytes > policy.soft_budget_bytes) {
            bool found = false;
            bool best_cached = true;
            uint16_t best_bucket = 0;
            size_t best_entry = 0;
            uint64_t best_frame = 0;
            uint64_t best_bytes = 0;

            for (uint16_t p = 0; p < populated_count_; ++p) {
                const uint16_t bucket_idx = populated_buckets_[p];
                const Bucket& b = buckets_[bucket_idx];
                for (size_t i = b.used; i < b.entries.size(); ++i) {
                    const Entry& e = b.entries[i];
                    if (current_frame < e.last_used_frame) continue;
                    const uint64_t age = current_frame - e.last_used_frame;
                    if (age < policy.pressure_min_idle_frames) continue;
                    const bool cached = static_cast<bool>(is_cached(e.handle));
                    const bool better =
                        !found || (!cached && best_cached) ||
                        (cached == best_cached &&
                         (e.last_used_frame < best_frame ||
                          (e.last_used_frame == best_frame && e.bytes > best_bytes) ||
                          (e.last_used_frame == best_frame && e.bytes == best_bytes && bucket_idx > best_bucket)));
                    if (better) {
                        found = true;
                        best_cached = cached;
                        best_bucket = bucket_idx;
                        best_entry = i;
                        best_frame = e.last_used_frame;
                        best_bytes = e.bytes;
                    }
                }
            }
            if (!found) {
                break;
            }
            evict_entry(best_bucket, best_entry);
        }

        return evicted;
    }

    template <class OnDestroy>
    size_t trim_idle(uint64_t current_frame, const AliasScratchPolicy& policy, OnDestroy&& fn) {
        return trim_idle_prefer_uncached(
            current_frame, policy, [](const T&) noexcept { return false; }, std::forward<OnDestroy>(fn));
    }

    template <class OnDestroy>
    size_t trim_idle(uint64_t current_frame, uint64_t soft_budget_bytes, uint64_t idle_frames, OnDestroy&& fn) {
        return trim_idle(
            current_frame,
            AliasScratchPolicy{soft_budget_bytes, idle_frames, kAliasScratchPressureMinIdleFrames},
            std::forward<OnDestroy>(fn));
    }

    template <class OnDestroy>
    size_t trim_idle(uint64_t current_frame, OnDestroy&& fn) {
        return trim_idle(current_frame, AliasScratchPolicy{}, std::forward<OnDestroy>(fn));
    }

    // Device-loss / shutdown teardown: releases every live entry (borrowed and idle), invoking
    // `fn(T&)` for each handle. Cumulative telemetry (`peak_bytes`, `hits`, `misses`,
    // `evictions`, `evicted_bytes`) is preserved; `live_count` and `live_bytes` become 0.
    template <class OnDestroy>
    void clear(OnDestroy&& fn) {
        for (uint16_t i = 0; i < borrowed_count_; ++i) {
            Bucket& b = buckets_[borrowed_buckets_[i]];
            b.used = 0;
            b.in_borrowed_list = false;
        }
        borrowed_count_ = 0;

        for (uint16_t p = 0; p < populated_count_; ++p) {
            Bucket& b = buckets_[populated_buckets_[p]];
            b.used = 0;
            b.in_borrowed_list = false;
            b.populated_pos = 0;
            while (!b.entries.empty()) {
                const uint64_t bytes = b.entries.back().bytes;
                T doomed = std::move(b.entries.back().handle);
                b.entries.pop_back();
                --stats_.live_count;
                stats_.live_bytes -= bytes;
                fn(doomed);
            }
        }
        populated_count_ = 0;
    }

    void clear() {
        clear([](const T&) noexcept {});
    }

    void reset_stats() noexcept {
        stats_.hits = 0;
        stats_.upsized = 0;
        stats_.misses = 0;
        stats_.evictions = 0;
        stats_.evicted_bytes = 0;
        stats_.peak_bytes = stats_.live_bytes;
    }

    const AliasScratchStats& stats() const noexcept { return stats_; }
    uint64_t live_count() const noexcept { return stats_.live_count; }
    uint64_t live_bytes() const noexcept { return stats_.live_bytes; }
    uint64_t peak_bytes() const noexcept { return stats_.peak_bytes; }
    size_t active_buckets() const noexcept { return populated_count_; }
    size_t borrowed_buckets() const noexcept { return borrowed_count_; }
    bool empty() const noexcept { return stats_.live_count == 0; }

private:
    struct Bucket {
        std::vector<Entry> entries;
        size_t used = 0;
        uint64_t class_bytes = 0;
        uint16_t populated_pos = 0;
        bool in_borrowed_list = false;
    };

    // A miss in the requested class: lend an idle entry of the smallest larger populated class of at most
    // kAliasScratchUpsizeFactor x the class bytes instead of creating a new buffer (dispatches whose copies
    // differ in size, e.g. a 150 MiB and a 174 MiB range of one buffer, share one 192 MiB buffer instead of a
    // 160 MiB and a 192 MiB one). The entry stays in its own bucket. O(populated buckets), misses only.
    Entry* borrow_larger(const AliasScratchClass& cls, uint64_t current_frame) noexcept {
        const uint64_t limit = cls.bytes > kAliasScratchMaxBytes / kAliasScratchUpsizeFactor
                                   ? kAliasScratchMaxBytes
                                   : cls.bytes * kAliasScratchUpsizeFactor;
        uint16_t best = kAliasScratchNumClasses;
        for (uint16_t p = 0; p < populated_count_; ++p) {
            const uint16_t idx = populated_buckets_[p];
            const Bucket& b = buckets_[idx];
            if (idx > cls.index && idx < best && b.class_bytes <= limit && b.used < b.entries.size()) best = idx;
        }
        if (best == kAliasScratchNumClasses) return nullptr;
        Bucket& b = buckets_[best];
        Entry& e = b.entries[b.used++];
        e.last_used_frame = current_frame;
        mark_borrowed(best, b);
        ++stats_.hits;
        ++stats_.upsized;
        return &e;
    }

    template <class IsCachedPred>
    Entry* borrow_larger_prefer_uncached(const AliasScratchClass& cls, uint64_t current_frame,
                                         IsCachedPred&& is_cached) noexcept {
        const uint64_t limit = cls.bytes > kAliasScratchMaxBytes / kAliasScratchUpsizeFactor
                                   ? kAliasScratchMaxBytes
                                   : cls.bytes * kAliasScratchUpsizeFactor;
        uint16_t best_uncached = kAliasScratchNumClasses;
        size_t best_uncached_i = 0;
        uint16_t best_any = kAliasScratchNumClasses;
        for (uint16_t p = 0; p < populated_count_; ++p) {
            const uint16_t idx = populated_buckets_[p];
            const Bucket& b = buckets_[idx];
            if (idx <= cls.index || b.class_bytes > limit || b.used >= b.entries.size()) continue;
            if (idx < best_any) best_any = idx;
            if (idx < best_uncached) {
                for (size_t i = b.used; i < b.entries.size(); ++i) {
                    if (!is_cached(b.entries[i].handle)) {
                        best_uncached = idx;
                        best_uncached_i = i;
                        break;
                    }
                }
            }
        }
        const uint16_t chosen = best_uncached != kAliasScratchNumClasses ? best_uncached : best_any;
        if (chosen == kAliasScratchNumClasses) return nullptr;
        Bucket& b = buckets_[chosen];
        if (best_uncached != kAliasScratchNumClasses && best_uncached_i != b.used) {
            std::swap(b.entries[best_uncached_i], b.entries[b.used]);
        }
        Entry& e = b.entries[b.used++];
        e.last_used_frame = current_frame;
        mark_borrowed(chosen, b);
        ++stats_.hits;
        ++stats_.upsized;
        return &e;
    }

    void mark_borrowed(uint16_t bucket_idx, Bucket& b) noexcept {
        if (!b.in_borrowed_list) {
            b.in_borrowed_list = true;
            borrowed_buckets_[borrowed_count_++] = bucket_idx;
        }
    }

    void remove_populated(uint16_t bucket_idx) noexcept {
        Bucket& b = buckets_[bucket_idx];
        const uint16_t pos = b.populated_pos;
        const uint16_t last_idx = populated_buckets_[--populated_count_];
        if (pos < populated_count_) {
            populated_buckets_[pos] = last_idx;
            buckets_[last_idx].populated_pos = pos;
        }
        b.populated_pos = 0;
    }

    std::array<Bucket, kAliasScratchNumClasses> buckets_{};
    std::array<uint16_t, kAliasScratchNumClasses> populated_buckets_{};
    std::array<uint16_t, kAliasScratchNumClasses> borrowed_buckets_{};
    uint16_t populated_count_ = 0;
    uint16_t borrowed_count_ = 0;
    AliasScratchStats stats_{};
};

}  // namespace playgta6::gpu::native_exec
