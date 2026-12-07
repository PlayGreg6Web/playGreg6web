#include "gpu/texture_sync_scratch.h"

#include <limits>

namespace playgta6::gpu::texture_sync_scratch {

Pool::Pool(size_t max_buffers, size_t max_pool_bytes, size_t max_retained_buffer_bytes) noexcept
    : max_buffers_(max_buffers),
      max_pool_bytes_(max_pool_bytes),
      max_retained_buffer_bytes_(max_retained_buffer_bytes) {}

Buffer Pool::acquire(size_t min_bytes) {
    if (min_bytes == 0) {
        return Buffer{};
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        size_t best_idx = std::numeric_limits<size_t>::max();
        size_t best_cap = std::numeric_limits<size_t>::max();
        for (size_t i = 0; i < buffers_.size(); ++i) {
            const size_t cap = buffers_[i].capacity;
            if (cap >= min_bytes && cap < best_cap) {
                best_cap = cap;
                best_idx = i;
            }
        }
        if (best_idx != std::numeric_limits<size_t>::max()) {
            Buffer out = std::move(buffers_[best_idx]);
            buffers_.erase(buffers_.begin() + static_cast<std::ptrdiff_t>(best_idx));
            total_bytes_ -= out.capacity;
            ++hits_;
            out.size = min_bytes;
            return out;
        }
        ++misses_;
    }
    Buffer fresh;
    fresh.data.reset(new uint8_t[min_bytes]);
    fresh.capacity = min_bytes;
    fresh.size = min_bytes;
    return fresh;
}

void Pool::release(Buffer&& buf) noexcept {
    if (!buf.data || buf.capacity == 0) {
        buf.data.reset();
        buf.capacity = 0;
        buf.size = 0;
        return;
    }
    buf.size = 0;
    if (max_buffers_ == 0 || buf.capacity > max_retained_buffer_bytes_ || buf.capacity > max_pool_bytes_) {
        buf.data.reset();
        buf.capacity = 0;
        auto_released_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    std::vector<Buffer> evicted;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        while (!buffers_.empty() &&
               (buffers_.size() >= max_buffers_ || total_bytes_ + buf.capacity > max_pool_bytes_)) {
            total_bytes_ -= buffers_.front().capacity;
            evicted.push_back(std::move(buffers_.front()));
            buffers_.erase(buffers_.begin());
            ++cap_evictions_;
        }
        total_bytes_ += buf.capacity;
        buffers_.push_back(std::move(buf));
    }
    // Evicted buffers are destroyed outside the pool mutex.
}

void Pool::clear() noexcept {
    std::vector<Buffer> drop;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        drop.swap(buffers_);
        total_bytes_ = 0;
    }
}

PoolStats Pool::stats() const noexcept {
    PoolStats s{};
    {
        std::lock_guard<std::mutex> lock(mutex_);
        s.pooled_buffers = buffers_.size();
        s.pooled_bytes = total_bytes_;
        s.hits = hits_;
        s.misses = misses_;
        s.cap_evictions = cap_evictions_;
    }
    s.auto_released = auto_released_.load(std::memory_order_relaxed);
    return s;
}

uint8_t* Lease::ensure(size_t bytes) {
    if (bytes == 0) {
        buf_.size = 0;
        return buf_.data.get();
    }
    if (buf_.capacity >= bytes && buf_.data) {
        buf_.size = bytes;
        return buf_.data.get();
    }
    if (buf_.data) {
        release();
    }
    if (pool_ != nullptr) {
        buf_ = pool_->acquire(bytes);
    } else {
        buf_.data.reset(new uint8_t[bytes]);
        buf_.capacity = bytes;
        buf_.size = bytes;
    }
    return buf_.data.get();
}

void Lease::release() noexcept {
    if (!buf_.data) {
        buf_.capacity = 0;
        buf_.size = 0;
        return;
    }
    if (pool_ != nullptr) {
        pool_->release(std::move(buf_));
    }
    buf_.data.reset();
    buf_.capacity = 0;
    buf_.size = 0;
}

}  // namespace playgta6::gpu::texture_sync_scratch
