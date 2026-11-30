#include "gpu/flush_page_index.h"

#include <algorithm>
#include <iterator>
#include <limits>

namespace playgta6::gpu::d3d12_guest {

uint32_t HostPageIndex::find_key(const void* key) const noexcept {
    if (key_slots_.empty()) {
        return kEmptyId;
    }
    const size_t mask = key_slots_.size() - 1;
    size_t idx = hash_u64(reinterpret_cast<uintptr_t>(key)) & mask;
    for (;;) {
        const KeySlot& s = key_slots_[idx];
        if (s.id == kEmptyId) {
            return kEmptyId;
        }
        if (s.key == key) {
            return s.id;
        }
        idx = (idx + 1) & mask;
    }
}

void HostPageIndex::rehash_keys(size_t new_cap) {
    std::vector<KeySlot> next(new_cap);
    const size_t mask = new_cap - 1;
    for (const KeySlot& s : key_slots_) {
        if (s.id == kEmptyId) {
            continue;
        }
        size_t idx = hash_u64(reinterpret_cast<uintptr_t>(s.key)) & mask;
        while (next[idx].id != kEmptyId) {
            idx = (idx + 1) & mask;
        }
        next[idx] = s;
    }
    key_slots_.swap(next);
}

void HostPageIndex::insert_key(const void* key, uint32_t id) {
    if ((key_count_ + 1) * 10 > key_slots_.size() * 7) {
        rehash_keys(key_slots_.empty() ? 16 : key_slots_.size() * 2);
    }
    const size_t mask = key_slots_.size() - 1;
    size_t idx = hash_u64(reinterpret_cast<uintptr_t>(key)) & mask;
    for (;;) {
        KeySlot& s = key_slots_[idx];
        if (s.id == kEmptyId) {
            s.key = key;
            s.id = id;
            ++key_count_;
            return;
        }
        if (s.key == key) {
            s.id = id;
            return;
        }
        idx = (idx + 1) & mask;
    }
}

uint32_t HostPageIndex::erase_key(const void* key) noexcept {
    if (key_slots_.empty()) {
        return kEmptyId;
    }
    const size_t mask = key_slots_.size() - 1;
    size_t pos = hash_u64(reinterpret_cast<uintptr_t>(key)) & mask;
    for (;;) {
        const KeySlot& s = key_slots_[pos];
        if (s.id == kEmptyId) {
            return kEmptyId;
        }
        if (s.key == key) {
            break;
        }
        pos = (pos + 1) & mask;
    }
    const uint32_t removed_id = key_slots_[pos].id;
    size_t empty = pos;
    size_t cur = (pos + 1) & mask;
    while (key_slots_[cur].id != kEmptyId) {
        const size_t home = hash_u64(reinterpret_cast<uintptr_t>(key_slots_[cur].key)) & mask;
        if (((empty - home) & mask) < ((cur - home) & mask)) {
            key_slots_[empty] = key_slots_[cur];
            empty = cur;
        }
        cur = (cur + 1) & mask;
    }
    key_slots_[empty].key = nullptr;
    key_slots_[empty].id = kEmptyId;
    --key_count_;
    return removed_id;
}

uint32_t HostPageIndex::find_granule(uintptr_t g) const noexcept {
    if (granule_slots_.empty()) {
        return kEmptyId;
    }
    const size_t mask = granule_slots_.size() - 1;
    size_t idx = hash_u64(static_cast<uint64_t>(g)) & mask;
    for (;;) {
        const GranuleSlot& s = granule_slots_[idx];
        if (s.bucket_idx == kEmptyId) {
            return kEmptyId;
        }
        if (s.granule == g) {
            return s.bucket_idx;
        }
        idx = (idx + 1) & mask;
    }
}

void HostPageIndex::rehash_granules(size_t new_cap) {
    std::vector<GranuleSlot> next(new_cap);
    const size_t mask = new_cap - 1;
    for (const GranuleSlot& s : granule_slots_) {
        if (s.bucket_idx == kEmptyId) {
            continue;
        }
        size_t idx = hash_u64(static_cast<uint64_t>(s.granule)) & mask;
        while (next[idx].bucket_idx != kEmptyId) {
            idx = (idx + 1) & mask;
        }
        next[idx] = s;
    }
    granule_slots_.swap(next);
}

uint32_t HostPageIndex::get_or_create_granule(uintptr_t g) {
    if ((granule_count_ + 1) * 10 > granule_slots_.size() * 7) {
        rehash_granules(granule_slots_.empty() ? 16 : granule_slots_.size() * 2);
    }
    const size_t mask = granule_slots_.size() - 1;
    size_t idx = hash_u64(static_cast<uint64_t>(g)) & mask;
    for (;;) {
        GranuleSlot& s = granule_slots_[idx];
        if (s.bucket_idx == kEmptyId) {
            uint32_t bidx = 0;
            if (!free_buckets_.empty()) {
                bidx = free_buckets_.back();
                free_buckets_.pop_back();
            } else {
                bidx = static_cast<uint32_t>(buckets_.size());
                buckets_.emplace_back();
            }
            s.granule = g;
            s.bucket_idx = bidx;
            ++granule_count_;
            return bidx;
        }
        if (s.granule == g) {
            return s.bucket_idx;
        }
        idx = (idx + 1) & mask;
    }
}

void HostPageIndex::erase_granule(uintptr_t g) noexcept {
    if (granule_slots_.empty()) {
        return;
    }
    const size_t mask = granule_slots_.size() - 1;
    size_t pos = hash_u64(static_cast<uint64_t>(g)) & mask;
    for (;;) {
        const GranuleSlot& s = granule_slots_[pos];
        if (s.bucket_idx == kEmptyId) {
            return;
        }
        if (s.granule == g) {
            break;
        }
        pos = (pos + 1) & mask;
    }
    size_t empty = pos;
    size_t cur = (pos + 1) & mask;
    while (granule_slots_[cur].bucket_idx != kEmptyId) {
        const size_t home = hash_u64(static_cast<uint64_t>(granule_slots_[cur].granule)) & mask;
        if (((empty - home) & mask) < ((cur - home) & mask)) {
            granule_slots_[empty] = granule_slots_[cur];
            empty = cur;
        }
        cur = (cur + 1) & mask;
    }
    granule_slots_[empty].granule = 0;
    granule_slots_[empty].bucket_idx = kEmptyId;
    --granule_count_;
}

uint64_t HostPageIndex::next_visit_gen() const {
    if (++visit_gen_ == 0) {
        for (const Entry& e : pool_) {
            e.last_seen_gen = 0;
        }
        visit_gen_ = 1;
    }
    return visit_gen_;
}

HostPageIndex::Range HostPageIndex::aligned(uintptr_t lo, uintptr_t hi) {
    constexpr uintptr_t kMaxAddr = std::numeric_limits<uintptr_t>::max();
    const uintptr_t aligned_lo = lo & ~(kHullPage - 1);
    const uintptr_t aligned_hi =
        (hi > kMaxAddr - (kHullPage - 1)) ? kMaxAddr : ((hi + kHullPage - 1) & ~(kHullPage - 1));
    return Range(aligned_lo, aligned_hi);
}

void HostPageIndex::note_hull_change(const Range* removed, const Range* added) {
    hulls_dirty_ = true;
    if (rebuild_sorted_) {
        return;
    }
    if (removed != nullptr) {
        pending_remove_.push_back(*removed);
    }
    if (added != nullptr) {
        pending_add_.push_back(*added);
    }
    if (pending_add_.size() + pending_remove_.size() > 2 * pool_.size() + 1024) {
        rebuild_sorted_ = true;  // cheaper to sort the live ranges again than to merge the backlog
        pending_add_.clear();
        pending_remove_.clear();
    }
}

void HostPageIndex::link_granules(const BucketItem& item, uintptr_t g_lo, uintptr_t g_hi) {
    for (uintptr_t g = g_lo;; ++g) {
        const uint32_t bidx = get_or_create_granule(g);
        buckets_[bidx].push(item);
        if (g == g_hi) {
            break;
        }
    }
}

void HostPageIndex::unlink_granules(uint32_t id, uintptr_t g_lo, uintptr_t g_hi) {
    for (uintptr_t g = g_lo;; ++g) {
        const uint32_t bidx = find_granule(g);
        if (bidx != kEmptyId) {
            Bucket& bucket = buckets_[bidx];
            BucketItem* items = bucket.data();
            const uint32_t count = bucket.count;
            for (uint32_t idx = 0; idx < count; ++idx) {
                if (items[idx].id == id) {
                    bucket.erase_at(idx);
                    break;
                }
            }
            if (bucket.count == 0) {
                bucket.reset();
                free_buckets_.push_back(bidx);
                erase_granule(g);
            }
        }
        if (g == g_hi) {
            break;
        }
    }
}

void HostPageIndex::update_granules_inplace(uint32_t id, uintptr_t lo, uintptr_t hi, uintptr_t g_lo, uintptr_t g_hi) {
    for (uintptr_t g = g_lo;; ++g) {
        const uint32_t bidx = find_granule(g);
        if (bidx != kEmptyId) {
            Bucket& bucket = buckets_[bidx];
            BucketItem* items = bucket.data();
            const uint32_t count = bucket.count;
            for (uint32_t idx = 0; idx < count; ++idx) {
                if (items[idx].id == id) {
                    items[idx].lo = lo;
                    items[idx].hi = hi;
                    break;
                }
            }
        }
        if (g == g_hi) {
            break;
        }
    }
}

void HostPageIndex::add(const void* key, uintptr_t lo, uintptr_t hi) {
    if (hi <= lo) {
        remove(key);
        return;
    }
    const uintptr_t new_g_lo = lo >> kGranuleShift;
    const uintptr_t new_g_hi = (hi - 1) >> kGranuleShift;
    uint32_t id = find_key(key);
    if (id != kEmptyId) {
        Entry& e = pool_[id];
        if (e.lo == lo && e.hi == hi) {
            return;
        }
        const uintptr_t old_lo = e.lo;
        const uintptr_t old_hi = e.hi;
        const uintptr_t old_g_lo = old_lo >> kGranuleShift;
        const uintptr_t old_g_hi = (old_hi - 1) >> kGranuleShift;
        e.lo = lo;
        e.hi = hi;
        if (new_g_lo < min_granule_) {
            min_granule_ = new_g_lo;
        }
        if (new_g_hi > max_granule_) {
            max_granule_ = new_g_hi;
        }
        {
            const Range was = aligned(old_lo, old_hi);
            const Range now = aligned(lo, hi);
            if (was != now) {
                note_hull_change(&was, &now);
            }
        }
        if (old_g_lo == new_g_lo && old_g_hi == new_g_hi) {
            update_granules_inplace(id, lo, hi, new_g_lo, new_g_hi);
            return;
        }
        const BucketItem item{lo, hi, id};
        if (old_g_lo <= new_g_hi && new_g_lo <= old_g_hi) {
            const uintptr_t ov_lo = std::max(old_g_lo, new_g_lo);
            const uintptr_t ov_hi = std::min(old_g_hi, new_g_hi);
            update_granules_inplace(id, lo, hi, ov_lo, ov_hi);
            if (old_g_lo < ov_lo) {
                unlink_granules(id, old_g_lo, ov_lo - 1);
            }
            if (ov_hi < old_g_hi) {
                unlink_granules(id, ov_hi + 1, old_g_hi);
            }
            if (new_g_lo < ov_lo) {
                link_granules(item, new_g_lo, ov_lo - 1);
            }
            if (ov_hi < new_g_hi) {
                link_granules(item, ov_hi + 1, new_g_hi);
            }
            return;
        }
        unlink_granules(id, old_g_lo, old_g_hi);
        link_granules(item, new_g_lo, new_g_hi);
        return;
    }

    if (!free_ids_.empty()) {
        id = free_ids_.back();
        free_ids_.pop_back();
        Entry& e = pool_[id];
        e.key = key;
        e.lo = lo;
        e.hi = hi;
        e.last_seen_gen = 0;
    } else {
        id = static_cast<uint32_t>(pool_.size());
        pool_.push_back(Entry{key, lo, hi, 0});
    }
    insert_key(key, id);
    if (new_g_lo < min_granule_) {
        min_granule_ = new_g_lo;
    }
    if (new_g_hi > max_granule_) {
        max_granule_ = new_g_hi;
    }
    const Range now = aligned(lo, hi);
    note_hull_change(nullptr, &now);
    const BucketItem item{lo, hi, id};
    link_granules(item, new_g_lo, new_g_hi);
}

void HostPageIndex::remove(const void* key) {
    const uint32_t id = erase_key(key);
    if (id == kEmptyId) {
        return;
    }
    Entry& e = pool_[id];
    const uintptr_t old_lo = e.lo;
    const uintptr_t old_hi = e.hi;
    e.key = nullptr;
    e.lo = 0;
    e.hi = 0;
    e.last_seen_gen = 0;
    unlink_granules(id, old_lo >> kGranuleShift, (old_hi - 1) >> kGranuleShift);
    const Range was = aligned(old_lo, old_hi);
    note_hull_change(&was, nullptr);
    if (key_count_ == 0) {
        pool_.clear();
        free_ids_.clear();
        sorted_.clear();
        pending_add_.clear();
        pending_remove_.clear();
        rebuild_sorted_ = false;
        min_granule_ = kMaxGranule;
        max_granule_ = 0;
    } else {
        free_ids_.push_back(id);
    }
}

bool HostPageIndex::range_of(const void* key, uintptr_t* lo, uintptr_t* hi) const {
    const uint32_t id = find_key(key);
    if (id == kEmptyId) {
        return false;
    }
    const Entry& e = pool_[id];
    *lo = e.lo;
    *hi = e.hi;
    return true;
}

void HostPageIndex::clear() {
    if (key_slots_.size() <= 4096) {
        for (KeySlot& s : key_slots_) {
            s.key = nullptr;
            s.id = kEmptyId;
        }
    } else {
        key_slots_.clear();
    }
    key_count_ = 0;
    pool_.clear();
    free_ids_.clear();
    if (granule_slots_.size() <= 4096) {
        for (GranuleSlot& s : granule_slots_) {
            s.granule = 0;
            s.bucket_idx = kEmptyId;
        }
    } else {
        granule_slots_.clear();
    }
    granule_count_ = 0;
    buckets_.clear();
    free_buckets_.clear();
    min_granule_ = kMaxGranule;
    max_granule_ = 0;
    hulls_.clear();
    hulls_dirty_ = false;
    sorted_.clear();
    pending_add_.clear();
    pending_remove_.clear();
    rebuild_sorted_ = false;
    visit_gen_ = 0;
}

void HostPageIndex::collect_pages(const std::vector<uintptr_t>& pages, uintptr_t page_bytes,
                                  std::vector<const void*>* out) const {
    if (pages.empty() || page_bytes == 0 || key_count_ == 0) {
        return;
    }
    constexpr uintptr_t kMaxAddr = std::numeric_limits<uintptr_t>::max();
    if ((pages.front() >> kGranuleShift) > max_granule_) {
        return;
    }
    const uintptr_t back_p = pages.back();
    const uintptr_t back_end_incl = (back_p > kMaxAddr - (page_bytes - 1)) ? kMaxAddr : (back_p + (page_bytes - 1));
    if ((back_end_incl >> kGranuleShift) < min_granule_) {
        return;
    }
    const auto less_page_end = [page_bytes](uintptr_t v, uintptr_t page) {
        return v < page || (v - page) < page_bytes;
    };
    if (page_bytes > kDirectProbeGranules * kGranuleBytes) {
        for (const Entry& e : pool_) {
            if (e.lo >= e.hi) {
                continue;
            }
            const auto p = std::upper_bound(pages.begin(), pages.end(), e.lo, less_page_end);
            if (p != pages.end() && *p < e.hi) {
                out->push_back(e.key);
            }
        }
        return;
    }

    const uint64_t gen = next_visit_gen();
    size_t i = 0;
    const size_t n_pages = pages.size();
    const uintptr_t* const page_data = pages.data();
    const uintptr_t min_addr = min_granule_ << kGranuleShift;
    if (n_pages > 8 && page_data[0] < min_addr) {
        const auto start_it = std::upper_bound(pages.begin(), pages.end(), min_addr, less_page_end);
        i = static_cast<size_t>(start_it - pages.begin());
    }

    const bool is_4k = (page_bytes == kHullPage);
    while (i < n_pages) {
        const uintptr_t run_lo = page_data[i];
        const uintptr_t g = run_lo >> kGranuleShift;
        if (g > max_granule_) {
            break;
        }
        size_t j = i + 1;
        uint32_t run_mask = 0;
        uintptr_t misaligned = run_lo;
        if (is_4k) {
            run_mask = 1u << ((run_lo >> 12) & 15u);
            while (j < n_pages && (page_data[j] >> kGranuleShift) == g) {
                const uintptr_t pj = page_data[j];
                misaligned |= pj;
                run_mask |= 1u << ((pj >> 12) & 15u);
                ++j;
            }
        } else {
            while (j < n_pages && (page_data[j] >> kGranuleShift) == g) {
                ++j;
            }
        }
        const uintptr_t last_p = page_data[j - 1];
        const uintptr_t last_end_incl =
            (last_p > kMaxAddr - (page_bytes - 1)) ? kMaxAddr : (last_p + (page_bytes - 1));
        const uintptr_t g_last = last_end_incl >> kGranuleShift;
        if (g_last < min_granule_) {
            i = j;
            continue;
        }
        const bool run_hi_wraps = (last_p > kMaxAddr - page_bytes);
        const uintptr_t run_hi = run_hi_wraps ? kMaxAddr : (last_p + page_bytes);
        const bool single_page = (j == i + 1);
        const bool use_4k_mask = is_4k && !single_page && ((misaligned & (kHullPage - 1)) == 0);

        if (use_4k_mask) {
            // Every page in [i, j) is 4 KiB-aligned inside granule g, so g_last == g.
            const uint32_t bidx = find_granule(g);
            if (bidx != kEmptyId) {
                const uintptr_t g_base = g << kGranuleShift;
                const Bucket& bucket = buckets_[bidx];
                const BucketItem* const items = bucket.data();
                const uint32_t count = bucket.count;
                for (uint32_t k = 0; k < count; ++k) {
                    const BucketItem& item = items[k];
                    if (item.hi <= run_lo || (!run_hi_wraps && item.lo >= run_hi)) {
                        continue;
                    }
                    const Entry& e = pool_[item.id];
                    if (e.last_seen_gen == gen) {
                        continue;
                    }
                    const uint32_t lo_p = (item.lo <= g_base) ? 0u : static_cast<uint32_t>((item.lo - g_base) >> 12);
                    const uintptr_t hi_off = (item.hi - 1) - g_base;
                    const uint32_t hi_p = (hi_off >= kGranuleBytes - 1) ? 15u : static_cast<uint32_t>(hi_off >> 12);
                    const uint32_t item_mask = ((2u << hi_p) - 1u) & ~((1u << lo_p) - 1u);
                    if ((run_mask & item_mask) != 0) {
                        e.last_seen_gen = gen;
                        out->push_back(e.key);
                    }
                }
            }
            i = j;
            continue;
        }

        const auto run_begin = pages.begin() + static_cast<std::ptrdiff_t>(i);
        const auto run_end = pages.begin() + static_cast<std::ptrdiff_t>(j);
        const uintptr_t gk_lo = std::max(g, min_granule_);
        const uintptr_t gk_hi = std::min(g_last, max_granule_);
        for (uintptr_t gk = gk_lo;; ++gk) {
            const uint32_t bidx = find_granule(gk);
            if (bidx != kEmptyId) {
                const Bucket& bucket = buckets_[bidx];
                const BucketItem* const items = bucket.data();
                const uint32_t count = bucket.count;
                for (uint32_t k = 0; k < count; ++k) {
                    const BucketItem& item = items[k];
                    if (item.hi <= run_lo || (!run_hi_wraps && item.lo >= run_hi)) {
                        continue;
                    }
                    const Entry& e = pool_[item.id];
                    if (e.last_seen_gen == gen) {
                        continue;
                    }
                    if (single_page) {
                        e.last_seen_gen = gen;
                        out->push_back(e.key);
                    } else {
                        const auto p = std::upper_bound(run_begin, run_end, item.lo, less_page_end);
                        if (p != run_end && *p < item.hi) {
                            e.last_seen_gen = gen;
                            out->push_back(e.key);
                        }
                    }
                }
            }
            if (gk == gk_hi) {
                break;
            }
        }
        i = j;
    }
}

void HostPageIndex::collect_range(uintptr_t lo, uintptr_t hi, std::vector<const void*>* out) const {
    if (hi <= lo || key_count_ == 0) {
        return;
    }
    uintptr_t g_lo = lo >> kGranuleShift;
    uintptr_t g_hi = (hi - 1) >> kGranuleShift;
    if (g_hi < min_granule_ || g_lo > max_granule_) {
        return;
    }
    g_lo = std::max(g_lo, min_granule_);
    g_hi = std::min(g_hi, max_granule_);
    if (g_lo == g_hi) {
        const uint32_t bidx = find_granule(g_lo);
        if (bidx != kEmptyId) {
            const Bucket& bucket = buckets_[bidx];
            const BucketItem* const items = bucket.data();
            const uint32_t count = bucket.count;
            for (uint32_t k = 0; k < count; ++k) {
                const BucketItem& item = items[k];
                if (item.lo < hi && lo < item.hi) {
                    out->push_back(pool_[item.id].key);
                }
            }
        }
        return;
    }
    if (g_hi - g_lo > kDirectProbeGranules) {
        for (const Entry& e : pool_) {
            if (e.lo < e.hi && e.lo < hi && lo < e.hi) {
                out->push_back(e.key);
            }
        }
        return;
    }
    const uint64_t gen = next_visit_gen();
    for (uintptr_t g = g_lo;; ++g) {
        const uint32_t bidx = find_granule(g);
        if (bidx != kEmptyId) {
            const Bucket& bucket = buckets_[bidx];
            const BucketItem* const items = bucket.data();
            const uint32_t count = bucket.count;
            for (uint32_t k = 0; k < count; ++k) {
                const BucketItem& item = items[k];
                if (item.lo < hi && lo < item.hi) {
                    const Entry& e = pool_[item.id];
                    if (e.last_seen_gen != gen) {
                        e.last_seen_gen = gen;
                        out->push_back(e.key);
                    }
                }
            }
        }
        if (g == g_hi) {
            break;
        }
    }
}

const std::vector<HostPageIndex::Range>& HostPageIndex::hulls() const {
    if (hulls_dirty_) {
        if (rebuild_sorted_) {
            sorted_.clear();
            if (sorted_.capacity() < key_count_) {
                sorted_.reserve(key_count_);
            }
            for (const Entry& e : pool_) {
                if (e.lo < e.hi) {
                    sorted_.push_back(aligned(e.lo, e.hi));
                }
            }
            std::sort(sorted_.begin(), sorted_.end());
            rebuild_sorted_ = false;
        } else if (!pending_add_.empty() || !pending_remove_.empty()) {
            // sorted_ + added - removed (multisets): every removed range is in sorted_ or was added.
            if (pending_add_.size() > 1) {
                std::sort(pending_add_.begin(), pending_add_.end());
            }
            if (pending_remove_.size() > 1) {
                std::sort(pending_remove_.begin(), pending_remove_.end());
            }
            if (pending_remove_.empty()) {
                merge_scratch_.clear();
                merge_scratch_.reserve(sorted_.size() + pending_add_.size());
                std::merge(sorted_.begin(), sorted_.end(), pending_add_.begin(), pending_add_.end(),
                           std::back_inserter(merge_scratch_));
                sorted_.swap(merge_scratch_);
            } else if (pending_add_.empty()) {
                merge_scratch_.clear();
                merge_scratch_.reserve(sorted_.size());
                std::set_difference(sorted_.begin(), sorted_.end(), pending_remove_.begin(),
                                    pending_remove_.end(), std::back_inserter(merge_scratch_));
                sorted_.swap(merge_scratch_);
            } else {
                merge_scratch_.clear();
                merge_scratch_.reserve(sorted_.size() + pending_add_.size());
                std::merge(sorted_.begin(), sorted_.end(), pending_add_.begin(), pending_add_.end(),
                           std::back_inserter(merge_scratch_));
                sorted_.clear();
                std::set_difference(merge_scratch_.begin(), merge_scratch_.end(), pending_remove_.begin(),
                                    pending_remove_.end(), std::back_inserter(sorted_));
            }
        }
        pending_add_.clear();
        pending_remove_.clear();
        hulls_.clear();
        if (hulls_.capacity() < sorted_.size()) {
            hulls_.reserve(sorted_.size());
        }
        for (const Range& r : sorted_) {
            if (!hulls_.empty()) {
                const uintptr_t prev_hi = hulls_.back().second;
                if (r.first <= prev_hi || r.first - prev_hi <= kHullGap) {
                    hulls_.back().second = std::max(prev_hi, r.second);
                    continue;
                }
            }
            hulls_.push_back(r);
        }
        if (hulls_.empty()) {
            min_granule_ = kMaxGranule;
            max_granule_ = 0;
        } else {
            min_granule_ = hulls_.front().first >> kGranuleShift;
            max_granule_ = (hulls_.back().second - 1) >> kGranuleShift;
        }
        hulls_dirty_ = false;
    }
    return hulls_;
}

bool ranges_cover(const std::vector<HostPageIndex::Range>& sorted, uintptr_t lo, uintptr_t hi) {
    if (hi <= lo) {
        return false;
    }
    // The last range starting at or before lo.
    auto it = std::upper_bound(sorted.begin(), sorted.end(), lo,
                               [](uintptr_t v, const HostPageIndex::Range& r) { return v < r.first; });
    if (it == sorted.begin()) {
        return false;
    }
    --it;
    return it->first <= lo && hi <= it->second;
}

void merge_ranges(std::vector<HostPageIndex::Range>* ranges) {
    std::sort(ranges->begin(), ranges->end());
    size_t n = 0;
    for (const auto& r : *ranges) {
        if (r.second <= r.first) {
            continue;
        }
        if (n != 0 && r.first <= (*ranges)[n - 1].second) {
            (*ranges)[n - 1].second = std::max((*ranges)[n - 1].second, r.second);
        } else {
            (*ranges)[n++] = r;
        }
    }
    ranges->resize(n);
}

}  // namespace playgta6::gpu::d3d12_guest
