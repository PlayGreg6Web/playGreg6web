#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace playgta6::gpu::bridge {

// Device-wide count, per resource id, of the unexecuted command lists whose recording references the
// resource (#2419). StateBridgeDevice::is_resource_recorded asks it in O(1) under one shard lock
// instead of locking and searching every command-list bridge: the texture LRU reclaim asked that per
// candidate with the texture LRU lock held, stalling every recording thread behind it.
//
// Each shard lock is a leaf: taken under a bridge's recorded_mutex_ (the counts change exactly when a
// bridge's has_recorded_resource answer does) and under the LRU scan's locks, never the other way round.
class RecordedResourceCounts {
public:
    void add(uint32_t resource_id) {
        if (resource_id == 0) {
            return;
        }
        Shard& s = shard(resource_id);
        std::lock_guard lock(s.mutex);
        ++s.counts[resource_id];
    }

    void release(uint32_t resource_id) {
        if (resource_id == 0) {
            return;
        }
        Shard& s = shard(resource_id);
        std::lock_guard lock(s.mutex);
        const auto it = s.counts.find(resource_id);
        if (it != s.counts.end() && --it->second == 0u) {
            s.counts.erase(it);
        }
    }

    template <typename Ids>
    void add_all(const Ids& resource_ids) {
        for (const uint32_t id : resource_ids) {
            add(id);
        }
    }

    template <typename Ids>
    void release_all(const Ids& resource_ids) {
        for (const uint32_t id : resource_ids) {
            release(id);
        }
    }

    bool contains(uint32_t resource_id) const { return count(resource_id) != 0u; }

    uint32_t count(uint32_t resource_id) const {
        if (resource_id == 0) {
            return 0u;
        }
        const Shard& s = shard(resource_id);
        std::lock_guard lock(s.mutex);
        const auto it = s.counts.find(resource_id);
        return it != s.counts.end() ? it->second : 0u;
    }

    // Adds every id with a non-zero count to `out` (one shard lock at a time).
    template <typename Set>
    void collect(Set* out) const {
        for (const Shard& s : shards_) {
            std::lock_guard lock(s.mutex);
            for (const auto& kv : s.counts) {
                out->insert(kv.first);
            }
        }
    }

    // Distinct ids with a non-zero count (tests and diagnostics).
    size_t size() const {
        size_t n = 0;
        for (const Shard& s : shards_) {
            std::lock_guard lock(s.mutex);
            n += s.counts.size();
        }
        return n;
    }

private:
    static constexpr size_t kShardBits = 6;
    struct alignas(64) Shard {
        mutable std::mutex mutex;
        std::unordered_map<uint32_t, uint32_t> counts;
    };
    static size_t shard_index(uint32_t resource_id) noexcept {
        return static_cast<size_t>((resource_id * 0x9E3779B1u) >> (32u - kShardBits));
    }
    Shard& shard(uint32_t resource_id) noexcept { return shards_[shard_index(resource_id)]; }
    const Shard& shard(uint32_t resource_id) const noexcept { return shards_[shard_index(resource_id)]; }

    std::array<Shard, size_t{1} << kShardBits> shards_;
};

}  // namespace playgta6::gpu::bridge
