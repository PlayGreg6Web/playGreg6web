// Unaligned writable Storage UAV relocation pool implementation (Wave 3 / R8 #2, #2419).
#include "gpu/storage_home_reloc.h"

#include <algorithm>
#include <limits>

namespace playgta6::gpu::storage_home_reloc {

uint64_t bucket_size_for(uint64_t bytes) noexcept {
    if (bytes <= kHomeAlignment) {
        return kHomeAlignment;
    }
    if (bytes >= kMaxBucketBytes) {
        return (bytes + (kHomeAlignment - 1ull)) & ~(kHomeAlignment - 1ull);
    }
    uint64_t bucket = kHomeAlignment;
    while (bucket < bytes && bucket < kMaxBucketBytes) {
        bucket <<= 1u;
    }
    return bucket;
}

bool Pool::acquire(uint32_t orig_id,
                   uint64_t orig_offset,
                   uint64_t copy_bytes,
                   const std::function<uint32_t()>& allocate_id,
                   HomeBinding* out,
                   bool* out_created,
                   std::vector<uint32_t>* evicted_to_destroy) {
    if (orig_id == 0u || copy_bytes < 4ull || (orig_offset & 3ull) != 0ull || (copy_bytes & 3ull) != 0ull ||
        out == nullptr || out_created == nullptr) {
        return false;
    }
    const uint64_t bucket = bucket_size_for(copy_bytes);
    std::lock_guard lock(mutex_);

    // 1. Fast hit check in fixed inline table (zero heap allocations).
    size_t free_slot = kMaxEntries;
    for (size_t i = 0; i < kMaxEntries; ++i) {
        Entry& e = entries_[i];
        if (!e.occupied) {
            if (free_slot == kMaxEntries) {
                free_slot = i;
            }
            continue;
        }
        if (e.orig_id == orig_id && e.orig_offset == orig_offset && e.copy_bytes == copy_bytes) {
            e.last_use = ++tick_;
            ++stats_.hits;
            *out = HomeBinding{e.home_id, 0ull, e.bucket_bytes, e.orig_id, e.orig_offset, e.copy_bytes};
            *out_created = false;
            return true;
        }
    }

    ++stats_.misses;

    // 2. Check free list for an already-allocated home buffer of the exact matching bucket size.
    uint32_t reused_id = 0u;
    uint64_t reused_bucket = 0ull;
    for (uint32_t i = 0; i < free_count_; ++i) {
        if (free_buffers_[i].bucket_bytes == bucket) {
            reused_id = free_buffers_[i].home_id;
            reused_bucket = free_buffers_[i].bucket_bytes;
            free_buffers_[i] = free_buffers_[--free_count_];
            ++stats_.reuses;
            break;
        }
    }

    // 3. Enforce bounded entry count and byte budget via LRU eviction.
    auto needs_eviction = [&]() -> bool {
        if (live_ >= kMaxEntries) {
            return true;
        }
        const uint64_t added = reused_id != 0u ? 0ull : bucket;
        return live_ > 0u && total_bytes_ + added > kMaxTotalBytes;
    };

    bool epoch_bumped = reused_id != 0u;
    while (needs_eviction()) {
        size_t victim = kMaxEntries;
        uint64_t oldest = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < kMaxEntries; ++i) {
            if (entries_[i].occupied && entries_[i].last_use < oldest) {
                oldest = entries_[i].last_use;
                victim = i;
            }
        }
        if (victim == kMaxEntries) {
            break;
        }
        Entry& v = entries_[victim];
        ++stats_.evictions;
        epoch_bumped = true;
        if (reused_id == 0u && v.bucket_bytes == bucket) {
            // Reassign the victim's GPU buffer directly (same bucket size -> zero CreateBuffer,
            // zero DestroyResource, total_bytes_ unchanged).
            reused_id = v.home_id;
            reused_bucket = v.bucket_bytes;
            ++stats_.reuses;
        } else {
            total_bytes_ = total_bytes_ >= v.bucket_bytes ? (total_bytes_ - v.bucket_bytes) : 0ull;
            if (evicted_to_destroy != nullptr) {
                evicted_to_destroy->push_back(v.home_id);
            }
        }
        v = Entry{};
        --live_;
        if (free_slot == kMaxEntries) {
            free_slot = victim;
        }
    }

    if (free_slot == kMaxEntries) {
        return false;
    }

    uint32_t home_id = reused_id;
    bool created = false;
    if (home_id == 0u) {
        if (!allocate_id) {
            return false;
        }
        home_id = allocate_id();
        if (home_id == 0u) {
            return false;
        }
        created = true;
        total_bytes_ += bucket;
        ++stats_.allocations;
    } else if (reused_bucket == 0ull) {
        reused_bucket = bucket;
    }

    Entry& slot = entries_[free_slot];
    slot.occupied = true;
    slot.home_id = home_id;
    slot.bucket_bytes = created ? bucket : reused_bucket;
    slot.orig_id = orig_id;
    slot.orig_offset = orig_offset;
    slot.copy_bytes = copy_bytes;
    slot.last_use = ++tick_;
    ++live_;
    live_count_.store(live_, std::memory_order_release);
    if (epoch_bumped) {
        epoch_.fetch_add(1u, std::memory_order_acq_rel);
    }

    *out = HomeBinding{slot.home_id, 0ull, slot.bucket_bytes, slot.orig_id, slot.orig_offset, slot.copy_bytes};
    *out_created = created;
    return true;
}

bool Pool::lookup_home(uint32_t home_id,
                       uint64_t home_offset,
                       uint32_t* orig_id,
                       uint64_t* orig_offset,
                       uint64_t* copy_bytes) const {
    if (home_id == 0u || home_offset != 0ull || live_count_.load(std::memory_order_acquire) == 0u) {
        return false;
    }
    std::lock_guard lock(mutex_);
    for (const Entry& e : entries_) {
        if (e.occupied && e.home_id == home_id) {
            if (orig_id != nullptr) *orig_id = e.orig_id;
            if (orig_offset != nullptr) *orig_offset = e.orig_offset;
            if (copy_bytes != nullptr) *copy_bytes = e.copy_bytes;
            return true;
        }
    }
    return false;
}

bool Pool::is_pool_home(uint32_t buffer_id) const {
    if (buffer_id == 0u || live_count_.load(std::memory_order_acquire) == 0u) {
        return false;
    }
    std::lock_guard lock(mutex_);
    for (const Entry& e : entries_) {
        if (e.occupied && e.home_id == buffer_id) {
            return true;
        }
    }
    return false;
}

bool Pool::still_valid(uint32_t home_id, uint32_t orig_id, uint64_t orig_offset, uint64_t copy_bytes) {
    if (home_id == 0u || live_count_.load(std::memory_order_acquire) == 0u) {
        return false;
    }
    std::lock_guard lock(mutex_);
    for (Entry& e : entries_) {
        if (e.occupied && e.home_id == home_id) {
            if (e.orig_id == orig_id && e.orig_offset == orig_offset && e.copy_bytes == copy_bytes) {
                e.last_use = ++tick_;
                return true;
            }
            return false;
        }
    }
    return false;
}

void Pool::invalidate_origin(uint32_t orig_id, std::vector<uint32_t>* destroyed_home_ids) {
    if (orig_id == 0u || live_count_.load(std::memory_order_acquire) == 0u) {
        return;
    }
    std::lock_guard lock(mutex_);
    bool any = false;
    for (Entry& e : entries_) {
        if (!e.occupied || e.orig_id != orig_id) {
            continue;
        }
        any = true;
        ++stats_.invalidations;
        total_bytes_ = total_bytes_ >= e.bucket_bytes ? (total_bytes_ - e.bucket_bytes) : 0ull;
        if (destroyed_home_ids != nullptr) {
            destroyed_home_ids->push_back(e.home_id);
        }
        e = Entry{};
        --live_;
    }
    if (any) {
        live_count_.store(live_, std::memory_order_release);
        epoch_.fetch_add(1u, std::memory_order_acq_rel);
    }
}

void Pool::reset(std::vector<uint32_t>* destroyed_home_ids) {
    std::lock_guard lock(mutex_);
    for (Entry& e : entries_) {
        if (e.occupied) {
            if (destroyed_home_ids != nullptr) {
                destroyed_home_ids->push_back(e.home_id);
            }
            e = Entry{};
        }
    }
    for (uint32_t i = 0; i < free_count_; ++i) {
        if (destroyed_home_ids != nullptr && free_buffers_[i].home_id != 0u) {
            destroyed_home_ids->push_back(free_buffers_[i].home_id);
        }
        free_buffers_[i] = FreeBuffer{};
    }
    free_count_ = 0u;
    live_ = 0u;
    total_bytes_ = 0ull;
    live_count_.store(0u, std::memory_order_release);
    epoch_.fetch_add(1u, std::memory_order_acq_rel);
}

PoolStats Pool::stats() const {
    std::lock_guard lock(mutex_);
    PoolStats s = stats_;
    s.live_entries = live_;
    s.live_bytes = total_bytes_;
    return s;
}

}  // namespace playgta6::gpu::storage_home_reloc
