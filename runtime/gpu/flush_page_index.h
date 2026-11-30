// Host page index for the CPU-visible buffer flush (#1963, #663).
//
// Device::flush_cpu_buffers used to visit every tracked buffer and memcmp every relocated uniform
// range at every ExecuteCommandLists. On native builds the OS write tracking (MEM_WRITE_WATCH plus
// the shared page views, os/vmem.h) already says which host pages were written; this index maps
// host address ranges (buffers, relocated ranges) to keys, so one take over the merged ranges
// (hulls()) names the few keys whose bytes can have changed (collect_pages).
//
// Keys are 64 KiB granules apart at most: a key is listed in every granule its range touches, and a
// query checks the exact range against the pages, so overlapping and page-straddling ranges and
// ranges sharing a granule are all handled. add() with a new range for a known key re-keys it (a
// remap or a resize); remove() drops it. Not thread-safe: the owner locks.
// A write landing after the flush's take is uploaded at the next submission, as on the old path
// (writes after a buffer's own take went next time too); nothing is lost. --flush-crosscheck counts
// these as gpu_work.flush_crosscheck_late (only flush_crosscheck_misses would be a bug).
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace playgta6::gpu::d3d12_guest {

class HostPageIndex {
public:
    using Range = std::pair<uintptr_t, uintptr_t>;  // [first, second)
    static constexpr unsigned kGranuleShift = 16;
    static constexpr uintptr_t kGranuleBytes = uintptr_t{1} << kGranuleShift;

    // Indexes [lo, hi) under `key`; an earlier range of the key is replaced. An empty range removes it.
    void add(const void* key, uintptr_t lo, uintptr_t hi);
    void remove(const void* key);
    bool contains(const void* key) const { return find_key(key) != kEmptyId; }
    // The indexed range of `key` (false when it is not indexed).
    bool range_of(const void* key, uintptr_t* lo, uintptr_t* hi) const;
    void clear();
    size_t size() const { return key_count_; }

    // Appends once each key whose range overlaps any page [p, p + page_bytes) of `pages` (sorted,
    // unique, page-aligned host addresses).
    void collect_pages(const std::vector<uintptr_t>& pages, uintptr_t page_bytes, std::vector<const void*>* out) const;
    // Appends once each key whose range overlaps [lo, hi).
    void collect_range(uintptr_t lo, uintptr_t hi, std::vector<const void*>* out) const;
    // Sorted, disjoint ranges covering every indexed range: each range widened to whole 4 KiB pages,
    // and ranges at most kHullGap apart merged (fewer takes; only small gaps are taken in addition).
    static constexpr uintptr_t kHullPage = 4096;
    static constexpr uintptr_t kHullGap = 4 * kHullPage;
    const std::vector<Range>& hulls() const;

private:
    static constexpr uint32_t kEmptyId = 0xFFFFFFFFu;
    static constexpr uintptr_t kMaxGranule = std::numeric_limits<uintptr_t>::max();
    static constexpr uintptr_t kDirectProbeGranules = 64;

    struct Entry {
        const void* key = nullptr;
        uintptr_t lo = 0;
        uintptr_t hi = 0;  // live iff lo < hi
        mutable uint64_t last_seen_gen = 0;
    };
    struct BucketItem {
        uintptr_t lo = 0;
        uintptr_t hi = 0;
        uint32_t id = 0;
    };
    struct Bucket {
        static constexpr uint32_t kInlineCap = 4;
        uint32_t count = 0;
        bool on_heap = false;
        BucketItem inline_items[kInlineCap]{};
        std::vector<BucketItem> heap_items;

        const BucketItem* data() const { return on_heap ? heap_items.data() : inline_items; }
        BucketItem* data() { return on_heap ? heap_items.data() : inline_items; }
        void push(const BucketItem& item) {
            if (!on_heap) {
                if (count < kInlineCap) {
                    inline_items[count++] = item;
                    return;
                }
                heap_items.assign(inline_items, inline_items + count);
                on_heap = true;
            }
            heap_items.push_back(item);
            ++count;
        }
        void erase_at(uint32_t idx) {
            --count;
            if (on_heap) {
                heap_items[idx] = heap_items[count];
                heap_items.pop_back();
            } else {
                inline_items[idx] = inline_items[count];
            }
        }
        void reset() {
            count = 0;
            on_heap = false;
            heap_items.clear();
        }
    };
    struct KeySlot {
        const void* key = nullptr;
        uint32_t id = kEmptyId;
    };
    struct GranuleSlot {
        uintptr_t granule = 0;
        uint32_t bucket_idx = kEmptyId;
    };

    static size_t hash_u64(uint64_t x) noexcept {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ull;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebull;
        x ^= x >> 31;
        return static_cast<size_t>(x);
    }

    uint32_t find_key(const void* key) const noexcept;
    void insert_key(const void* key, uint32_t id);
    uint32_t erase_key(const void* key) noexcept;
    void rehash_keys(size_t new_cap);

    uint32_t find_granule(uintptr_t g) const noexcept;
    uint32_t get_or_create_granule(uintptr_t g);
    void erase_granule(uintptr_t g) noexcept;
    void rehash_granules(size_t new_cap);

    std::vector<KeySlot> key_slots_;
    size_t key_count_ = 0;
    std::vector<Entry> pool_;
    std::vector<uint32_t> free_ids_;
    std::vector<GranuleSlot> granule_slots_;
    size_t granule_count_ = 0;
    std::vector<Bucket> buckets_;
    std::vector<uint32_t> free_buckets_;
    mutable uintptr_t min_granule_ = kMaxGranule;
    mutable uintptr_t max_granule_ = 0;
    mutable std::vector<Range> hulls_;
    mutable bool hulls_dirty_ = false;
    // #663: hulls() kept up to date by merging, not re-sorting every range at each flush. sorted_ is
    // the page-aligned ranges of the live entries (a multiset, sorted) as of the last hulls(); the
    // aligned ranges added and removed since are applied with one linear merge (O(n + k log k)).
    // A backlog larger than the index (hulls() not asked for meanwhile) rebuilds from the pool.
    mutable std::vector<Range> sorted_;
    mutable std::vector<Range> pending_add_;
    mutable std::vector<Range> pending_remove_;
    mutable std::vector<Range> merge_scratch_;
    mutable bool rebuild_sorted_ = false;
    mutable uint64_t visit_gen_ = 0;

    uint64_t next_visit_gen() const;
    static Range aligned(uintptr_t lo, uintptr_t hi);
    void note_hull_change(const Range* removed, const Range* added);
    void link_granules(const BucketItem& item, uintptr_t g_lo, uintptr_t g_hi);
    void unlink_granules(uint32_t id, uintptr_t g_lo, uintptr_t g_hi);
    void update_granules_inplace(uint32_t id, uintptr_t lo, uintptr_t hi, uintptr_t g_lo, uintptr_t g_hi);
};

// Sorted disjoint ranges (HostPageIndex::hulls, merge_ranges) cover [lo, hi) as a whole.
bool ranges_cover(const std::vector<HostPageIndex::Range>& sorted, uintptr_t lo, uintptr_t hi);
// Sorts `ranges` and merges overlapping or touching ones in place.
void merge_ranges(std::vector<HostPageIndex::Range>* ranges);

}  // namespace playgta6::gpu::d3d12_guest
