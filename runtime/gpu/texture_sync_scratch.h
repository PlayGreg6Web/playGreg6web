#pragma once

// Bounded device-wide scratch buffer pool and bounded LRU metadata cache for texture sync
// and shader-digest indexing (#2419, R13 Task 4).
//
// Replaces permanent per-thread 32 MiB SyncScratch/PadScratch allocations with a device-wide pool
// capped at 4 buffers / 24 MiB total, auto-releasing any buffer > 2 MiB on return while keeping
// steady-state <= 2 MiB hits zero-allocation.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace playgta6::gpu::texture_sync_scratch {

inline constexpr size_t kDefaultMaxBuffers = 4;
inline constexpr size_t kDefaultMaxPoolBytes = size_t{24u} << 20;
inline constexpr size_t kDefaultMaxRetainedBufferBytes = size_t{2u} << 20;

struct Buffer {
    std::unique_ptr<uint8_t[]> data;
    size_t capacity = 0;
    size_t size = 0;
};

struct PoolStats {
    size_t pooled_buffers = 0;
    size_t pooled_bytes = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t auto_released = 0;
    uint64_t cap_evictions = 0;
};

class Pool {
public:
    explicit Pool(size_t max_buffers = kDefaultMaxBuffers,
                  size_t max_pool_bytes = kDefaultMaxPoolBytes,
                  size_t max_retained_buffer_bytes = kDefaultMaxRetainedBufferBytes) noexcept;
    ~Pool() = default;

    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    // Borrows a best-fit buffer with capacity >= min_bytes from the pool, or allocates a fresh one
    // outside the lock on a miss.
    Buffer acquire(size_t min_bytes);

    // Returns a buffer to the pool, auto-releasing immediately if capacity > max_retained_buffer_bytes_
    // or evicting oldest pooled entries to stay within max_buffers_ and max_pool_bytes_.
    void release(Buffer&& buf) noexcept;

    void clear() noexcept;
    PoolStats stats() const noexcept;

    size_t max_buffers() const noexcept { return max_buffers_; }
    size_t max_pool_bytes() const noexcept { return max_pool_bytes_; }
    size_t max_retained_buffer_bytes() const noexcept { return max_retained_buffer_bytes_; }

private:
    size_t max_buffers_;
    size_t max_pool_bytes_;
    size_t max_retained_buffer_bytes_;

    mutable std::mutex mutex_;
    std::vector<Buffer> buffers_;  // oldest first, newest last
    size_t total_bytes_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t cap_evictions_ = 0;
    std::atomic<uint64_t> auto_released_{0};
};

// Lazy RAII scratch lease backed by a Pool: acquires nothing and takes no lock unless ensure()
// is actually called with bytes > 0, and automatically returns (or auto-releases) on destruction.
class Lease {
public:
    explicit Lease(Pool* pool = nullptr) noexcept : pool_(pool) {}
    ~Lease() noexcept { release(); }

    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;

    Lease(Lease&& other) noexcept : pool_(other.pool_), buf_(std::move(other.buf_)) {
        other.pool_ = nullptr;
        other.buf_.capacity = 0;
        other.buf_.size = 0;
    }

    Lease& operator=(Lease&& other) noexcept {
        if (this != &other) {
            release();
            pool_ = other.pool_;
            buf_ = std::move(other.buf_);
            other.pool_ = nullptr;
            other.buf_.capacity = 0;
            other.buf_.size = 0;
        }
        return *this;
    }

    uint8_t* ensure(size_t bytes);
    void release() noexcept;
    void reset_size() noexcept { buf_.size = 0; }

    uint8_t* data() const noexcept { return buf_.data.get(); }
    size_t size() const noexcept { return buf_.size; }
    size_t capacity() const noexcept { return buf_.capacity; }

private:
    Pool* pool_ = nullptr;
    Buffer buf_{};
};

// Bounded O(1) LRU map for metadata caches such as Device::native_by_digest_.
// Caller holds the owning mutex (e.g., Device::shader_mutex_).
template <typename Key, typename Value, typename Hash, size_t kMaxEntries = 4096>
class BoundedLruMap {
public:
    static constexpr size_t max_entries() noexcept { return kMaxEntries; }

    bool emplace(const Key& key, const Value& value) {
        if constexpr (kMaxEntries == 0) {
            return false;
        }
        auto it = map_.find(key);
        if (it != map_.end()) {
            lru_.splice(lru_.end(), lru_, it->second.lru_it);
            return false;
        }
        while (map_.size() >= kMaxEntries && !lru_.empty()) {
            map_.erase(lru_.front());
            lru_.pop_front();
        }
        lru_.push_back(key);
        auto lru_it = std::prev(lru_.end());
        map_.emplace(key, Entry{value, lru_it});
        return true;
    }

    bool find_and_touch(const Key& key, Value* out) const {
        auto it = map_.find(key);
        if (it == map_.end()) {
            return false;
        }
        lru_.splice(lru_.end(), lru_, it->second.lru_it);
        if (out != nullptr) {
            *out = it->second.value;
        }
        return true;
    }

    size_t size() const noexcept { return map_.size(); }
    bool empty() const noexcept { return map_.empty(); }

    void clear() noexcept {
        map_.clear();
        lru_.clear();
    }

private:
    struct Entry {
        Value value;
        typename std::list<Key>::iterator lru_it;
    };
    mutable std::list<Key> lru_;
    mutable std::unordered_map<Key, Entry, Hash> map_;
};

}  // namespace playgta6::gpu::texture_sync_scratch
