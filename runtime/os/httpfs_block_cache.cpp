#include "os/httpfs_block_cache.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <shared_mutex>

namespace playgta6::os {

namespace {

size_t floor_pow2(size_t v) noexcept {
    if (v <= 1u) {
        return 1u;
    }
    size_t p = 1u;
    while (p <= v / 2u) {
        p <<= 1u;
    }
    return p;
}

bool parse_unsigned_u64(const char* text, uint64_t& out) noexcept {
    if (text == nullptr || *text == '\0') {
        return false;
    }
    uint64_t val = 0;
    const char* p = text;
    while (*p == ' ' || *p == '\t') {
        ++p;
    }
    if (*p < '0' || *p > '9') {
        return false;
    }
    while (*p >= '0' && *p <= '9') {
        const uint64_t digit = static_cast<uint64_t>(*p - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - digit) / 10u) {
            return false;
        }
        val = val * 10u + digit;
        ++p;
    }
    while (*p == ' ' || *p == '\t') {
        ++p;
    }
    if (*p != '\0') {
        return false;
    }
    out = val;
    return true;
}

}  // namespace

HttpfsBlockCacheConfig resolve_httpfs_block_cache_config_from_env(HttpfsBlockCacheConfig base) {
    const char* raw = std::getenv("PG6_HTTPFS_L0_CACHE_MB");
    uint64_t mb = 0;
    if (parse_unsigned_u64(raw, mb)) {
        if (mb == 0u) {
            base.enabled = false;
            base.total_bytes = 0u;
        } else {
            constexpr uint64_t kMaxCacheMiB = 512u;
            const uint64_t clamped_mb = std::min<uint64_t>(mb, kMaxCacheMiB);
            base.enabled = true;
            base.total_bytes = static_cast<size_t>(clamped_mb) * 1024u * 1024u;
        }
    }
    return base;
}

HttpfsBlockCache::HttpfsBlockCache(HttpfsBlockCacheConfig config) {
    for (auto& flag : fast_immutable_) {
        flag.store(false, std::memory_order_relaxed);
    }
    for (auto& gen : fast_generation_) {
        gen.store(0u, std::memory_order_relaxed);
    }

    sequential_threshold_ = std::max<uint32_t>(1u, config.sequential_threshold);
    block_bytes_ = config.block_bytes >= 4096u ? config.block_bytes
                                               : kHttpfsBlockCacheDefaultBlockBytes;
    if (!config.enabled || config.total_bytes < block_bytes_) {
        enabled_ = false;
        capacity_blocks_ = 0u;
        return;
    }

    const size_t total_blocks = config.total_bytes / block_bytes_;
    const size_t requested_shards = std::clamp<size_t>(
        config.num_shards == 0u ? kHttpfsBlockCacheDefaultShards : config.num_shards,
        1u,
        64u);
    const size_t eff_shards = floor_pow2(std::min(requested_shards, total_blocks));
    const size_t base_per_shard = total_blocks / eff_shards;
    const size_t remainder = total_blocks % eff_shards;

    enabled_ = true;
    shard_mask_ = eff_shards - 1u;
    shards_.reserve(eff_shards);
    capacity_blocks_ = 0u;

    for (size_t s = 0; s < eff_shards; ++s) {
        auto shard = std::make_unique<BlockShard>();
        const size_t count = base_per_shard + (s < remainder ? 1u : 0u);
        shard->slots.resize(count);
        if (config.preallocate_blocks) {
            for (Slot& slot : shard->slots) {
                slot.data = std::make_unique<uint8_t[]>(block_bytes_);
            }
        }
        capacity_blocks_ += count;
        shards_.push_back(std::move(shard));
    }
}

size_t HttpfsBlockCache::shard_index(uint32_t handle, uint64_t block_index) const noexcept {
    // Spread sequential blocks of the same handle evenly across all shards.
    uint64_t h = (static_cast<uint64_t>(handle) * 0x9E3779B97F4A7C15ull) ^
                 (block_index * 0xBF58476D1CE4E5B9ull);
    h ^= h >> 30;
    h *= 0x94D049BB133111EBull;
    h ^= h >> 31;
    return static_cast<size_t>(h) & shard_mask_;
}

HttpfsBlockCache::HandleMeta* HttpfsBlockCache::find_handle_meta_locked(HandleShard& hs,
                                                                        uint32_t handle,
                                                                        bool create) {
    if (handle < kFastHandleCount) {
        return &hs.fast[handle / kHandleShards];
    }
    auto it = hs.overflow.find(handle);
    if (it != hs.overflow.end()) {
        return &it->second;
    }
    if (!create) {
        return nullptr;
    }
    return &hs.overflow[handle];
}

const HttpfsBlockCache::HandleMeta* HttpfsBlockCache::find_handle_meta_const_locked(
    const HandleShard& hs, uint32_t handle) const noexcept {
    if (handle < kFastHandleCount) {
        return &hs.fast[handle / kHandleShards];
    }
    const auto it = hs.overflow.find(handle);
    return it == hs.overflow.end() ? nullptr : &it->second;
}

uint64_t HttpfsBlockCache::current_handle_generation(uint32_t handle) const noexcept {
    if (handle < kFastHandleCount) {
        return fast_generation_[handle].load(std::memory_order_acquire);
    }
    const HandleShard& hs = handle_shards_[handle & (kHandleShards - 1u)];
    std::shared_lock<SrwLock> lock(hs.lock);
    const HandleMeta* meta = find_handle_meta_const_locked(hs, handle);
    return meta != nullptr ? meta->generation : 0u;
}

size_t HttpfsBlockCache::live_blocks() const noexcept {
    if (!enabled_) {
        return 0u;
    }
    size_t count = 0u;
    for (const auto& shard : shards_) {
        std::shared_lock<SrwLock> lock(shard->lock);
        for (const Slot& slot : shard->slots) {
            if (slot.valid) {
                ++count;
            }
        }
    }
    return count;
}

HttpfsBlockCacheStats HttpfsBlockCache::stats() const noexcept {
    HttpfsBlockCacheStats s;
    s.hits = hits_.load(std::memory_order_relaxed);
    s.misses = misses_.load(std::memory_order_relaxed);
    s.bytes_served_from_cache = bytes_served_from_cache_.load(std::memory_order_relaxed);
    s.bytes_fetched = bytes_fetched_.load(std::memory_order_relaxed);
    s.evictions = evictions_.load(std::memory_order_relaxed);
    s.readahead_fetches = readahead_fetches_.load(std::memory_order_relaxed);
    s.invalidations = invalidations_.load(std::memory_order_relaxed);
    return s;
}

void HttpfsBlockCache::reset_stats() noexcept {
    hits_.store(0u, std::memory_order_relaxed);
    misses_.store(0u, std::memory_order_relaxed);
    bytes_served_from_cache_.store(0u, std::memory_order_relaxed);
    bytes_fetched_.store(0u, std::memory_order_relaxed);
    evictions_.store(0u, std::memory_order_relaxed);
    readahead_fetches_.store(0u, std::memory_order_relaxed);
    invalidations_.store(0u, std::memory_order_relaxed);
}

void HttpfsBlockCache::register_handle(uint32_t handle, bool immutable, uint64_t known_size) {
    if (!enabled_) {
        return;
    }
    {
        HandleShard& hs = handle_shards_[handle & (kHandleShards - 1u)];
        std::unique_lock<SrwLock> lock(hs.lock);
        HandleMeta* meta = find_handle_meta_locked(hs, handle, /*create=*/immutable);
        if (meta != nullptr) {
            if (handle < kFastHandleCount) {
                ++meta->generation;
            } else {
                meta->generation = hs.next_overflow_gen++;
            }
            meta->immutable = immutable;
            meta->has_last_end = false;
            meta->seq_streak = 0u;
            meta->last_end_offset = 0u;
            meta->known_size = known_size;
            if (handle < kFastHandleCount) {
                fast_generation_[handle].store(meta->generation, std::memory_order_release);
                fast_immutable_[handle].store(immutable, std::memory_order_release);
            }
        }
    }
    // Drop any leftover cached blocks from a previously closed handle reusing this numeric ID.
    (void)invalidate_blocks_only(handle);
}

void HttpfsBlockCache::set_handle_file_size(uint32_t handle, uint64_t file_size) {
    if (!enabled_) {
        return;
    }
    HandleShard& hs = handle_shards_[handle & (kHandleShards - 1u)];
    std::unique_lock<SrwLock> lock(hs.lock);
    HandleMeta* meta = find_handle_meta_locked(hs, handle, /*create=*/false);
    if (meta != nullptr && meta->immutable) {
        meta->known_size = file_size;
    }
}

bool HttpfsBlockCache::is_handle_immutable(uint32_t handle) const noexcept {
    if (!enabled_) {
        return false;
    }
    if (handle < kFastHandleCount) {
        return fast_immutable_[handle].load(std::memory_order_acquire);
    }
    const HandleShard& hs = handle_shards_[handle & (kHandleShards - 1u)];
    std::shared_lock<SrwLock> lock(hs.lock);
    const HandleMeta* meta = find_handle_meta_const_locked(hs, handle);
    return meta != nullptr && meta->immutable;
}

HttpfsHandleReadContext HttpfsBlockCache::begin_read(uint32_t handle,
                                                     uint64_t offset,
                                                     size_t len) {
    HttpfsHandleReadContext ctx;
    if (!enabled_) {
        return ctx;
    }
    HandleShard& hs = handle_shards_[handle & (kHandleShards - 1u)];
    std::unique_lock<SrwLock> lock(hs.lock);
    HandleMeta* meta = find_handle_meta_locked(hs, handle, /*create=*/false);
    if (meta == nullptr || !meta->immutable) {
        return ctx;
    }
    ctx.immutable = true;
    ctx.known_size = meta->known_size;
    ctx.generation = meta->generation;
    if (len > 0u) {
        if (meta->has_last_end && offset == meta->last_end_offset) {
            if (meta->seq_streak < std::numeric_limits<uint32_t>::max()) {
                ++meta->seq_streak;
            }
        } else {
            meta->seq_streak = 1u;
        }
        ctx.sequential_readahead = (meta->seq_streak >= sequential_threshold_);
    }
    return ctx;
}

void HttpfsBlockCache::record_read_end(uint32_t handle,
                                       uint64_t end_offset,
                                       uint64_t expected_generation) {
    if (!enabled_) {
        return;
    }
    HandleShard& hs = handle_shards_[handle & (kHandleShards - 1u)];
    std::unique_lock<SrwLock> lock(hs.lock);
    HandleMeta* meta = find_handle_meta_locked(hs, handle, /*create=*/false);
    if (meta != nullptr && meta->immutable && meta->generation == expected_generation) {
        meta->last_end_offset = end_offset;
        meta->has_last_end = true;
    }
}

void HttpfsBlockCache::record_eof_size(uint32_t handle,
                                       uint64_t eof_size,
                                       uint64_t expected_generation) {
    if (!enabled_) {
        return;
    }
    HandleShard& hs = handle_shards_[handle & (kHandleShards - 1u)];
    std::unique_lock<SrwLock> lock(hs.lock);
    HandleMeta* meta = find_handle_meta_locked(hs, handle, /*create=*/false);
    if (meta != nullptr && meta->immutable && meta->generation == expected_generation) {
        if (meta->known_size == kHttpfsUnknownFileSize || eof_size < meta->known_size) {
            meta->known_size = eof_size;
        }
    }
}

bool HttpfsBlockCache::lookup_copy(uint32_t handle,
                                   uint64_t block_index,
                                   size_t in_block_offset,
                                   uint8_t* dst,
                                   size_t max_len,
                                   size_t* out_copied,
                                   bool* out_eof,
                                   bool count_miss) {
    if (!enabled_ || in_block_offset >= block_bytes_) {
        return false;
    }
    BlockShard& shard = *shards_[shard_index(handle, block_index)];
    std::shared_lock<SrwLock> lock(shard.lock);
    for (Slot& slot : shard.slots) {
        if (!slot.valid || slot.handle != handle || slot.block_index != block_index) {
            continue;
        }
        const uint64_t tick = shard.clock.fetch_add(1u, std::memory_order_relaxed) + 1u;
        slot.last_used.store(tick, std::memory_order_relaxed);

        size_t copied = 0u;
        bool eof = false;
        if (in_block_offset >= slot.valid_len) {
            copied = 0u;
            eof = true;
        } else {
            const size_t avail = static_cast<size_t>(slot.valid_len) - in_block_offset;
            copied = std::min(max_len, avail);
            if (copied > 0u && dst != nullptr) {
                std::memcpy(dst, slot.data.get() + in_block_offset, copied);
            }
            eof = slot.eof && (in_block_offset + copied >= slot.valid_len);
        }
        hits_.fetch_add(1u, std::memory_order_relaxed);
        bytes_served_from_cache_.fetch_add(copied, std::memory_order_relaxed);
        if (out_copied != nullptr) {
            *out_copied = copied;
        }
        if (out_eof != nullptr) {
            *out_eof = eof;
        }
        return true;
    }
    if (count_miss) {
        misses_.fetch_add(1u, std::memory_order_relaxed);
    }
    return false;
}

bool HttpfsBlockCache::contains(uint32_t handle, uint64_t block_index) const noexcept {
    if (!enabled_) {
        return false;
    }
    const BlockShard& shard = *shards_[shard_index(handle, block_index)];
    std::shared_lock<SrwLock> lock(shard.lock);
    for (const Slot& slot : shard.slots) {
        if (slot.valid && slot.handle == handle && slot.block_index == block_index) {
            return true;
        }
    }
    return false;
}

bool HttpfsBlockCache::insert_block(uint32_t handle,
                                    uint64_t block_index,
                                    const uint8_t* data,
                                    size_t valid_len,
                                    bool eof,
                                    uint64_t expected_generation) {
    if (!enabled_ || data == nullptr || valid_len == 0u || valid_len > block_bytes_) {
        return false;
    }

    BlockShard& shard = *shards_[shard_index(handle, block_index)];
    std::unique_lock<SrwLock> lock(shard.lock);

    // Re-verify generation under the shard lock so a concurrent invalidate_handle() never
    // leaves a stale block behind (lock order: block_shard -> handle_shard, never reversed).
    if (current_handle_generation(handle) != expected_generation) {
        return false;
    }

    constexpr size_t kNoSlot = std::numeric_limits<size_t>::max();
    size_t free_idx = kNoSlot;
    size_t lru_idx = 0u;
    uint64_t lru_tick = std::numeric_limits<uint64_t>::max();

    for (size_t i = 0; i < shard.slots.size(); ++i) {
        Slot& slot = shard.slots[i];
        if (slot.valid && slot.handle == handle && slot.block_index == block_index) {
            if (slot.data == nullptr) {
                slot.data = std::make_unique<uint8_t[]>(block_bytes_);
            }
            std::memcpy(slot.data.get(), data, valid_len);
            slot.valid_len = static_cast<uint32_t>(valid_len);
            slot.eof = eof;
            const uint64_t tick = shard.clock.fetch_add(1u, std::memory_order_relaxed) + 1u;
            slot.last_used.store(tick, std::memory_order_relaxed);
            return true;
        }
        if (!slot.valid) {
            if (free_idx == kNoSlot) {
                free_idx = i;
            }
        } else {
            const uint64_t t = slot.last_used.load(std::memory_order_relaxed);
            if (t < lru_tick) {
                lru_tick = t;
                lru_idx = i;
            }
        }
    }

    size_t victim_idx = free_idx;
    if (victim_idx == kNoSlot) {
        victim_idx = lru_idx;
        evictions_.fetch_add(1u, std::memory_order_relaxed);
    }

    Slot& dst_slot = shard.slots[victim_idx];
    if (dst_slot.data == nullptr) {
        dst_slot.data = std::make_unique<uint8_t[]>(block_bytes_);
    }
    std::memcpy(dst_slot.data.get(), data, valid_len);
    dst_slot.handle = handle;
    dst_slot.block_index = block_index;
    dst_slot.valid_len = static_cast<uint32_t>(valid_len);
    dst_slot.eof = eof;
    dst_slot.valid = true;
    const uint64_t tick = shard.clock.fetch_add(1u, std::memory_order_relaxed) + 1u;
    dst_slot.last_used.store(tick, std::memory_order_relaxed);
    return true;
}

void HttpfsBlockCache::record_fetch(size_t bytes_fetched, bool is_readahead) noexcept {
    bytes_fetched_.fetch_add(bytes_fetched, std::memory_order_relaxed);
    if (is_readahead) {
        readahead_fetches_.fetch_add(1u, std::memory_order_relaxed);
    }
}

size_t HttpfsBlockCache::invalidate_blocks_only(uint32_t handle) {
    if (!enabled_) {
        return 0u;
    }
    size_t dropped = 0u;
    for (auto& shard : shards_) {
        std::unique_lock<SrwLock> lock(shard->lock);
        for (Slot& slot : shard->slots) {
            if (slot.valid && slot.handle == handle) {
                slot.valid = false;
                slot.valid_len = 0u;
                slot.eof = false;
                ++dropped;
            }
        }
    }
    if (dropped > 0u) {
        invalidations_.fetch_add(dropped, std::memory_order_relaxed);
    }
    return dropped;
}

size_t HttpfsBlockCache::invalidate_handle(uint32_t handle) {
    if (!enabled_) {
        return 0u;
    }
    {
        HandleShard& hs = handle_shards_[handle & (kHandleShards - 1u)];
        std::unique_lock<SrwLock> lock(hs.lock);
        if (handle < kFastHandleCount) {
            HandleMeta& meta = hs.fast[handle / kHandleShards];
            ++meta.generation;
            meta.immutable = false;
            meta.has_last_end = false;
            meta.seq_streak = 0u;
            meta.last_end_offset = 0u;
            meta.known_size = kHttpfsUnknownFileSize;
            fast_generation_[handle].store(meta.generation, std::memory_order_release);
            fast_immutable_[handle].store(false, std::memory_order_release);
        } else {
            hs.overflow.erase(handle);
        }
    }
    return invalidate_blocks_only(handle);
}

void HttpfsBlockCache::clear(bool release_buffers) {
    if (!enabled_) {
        return;
    }
    for (size_t s = 0; s < kHandleShards; ++s) {
        HandleShard& hs = handle_shards_[s];
        std::unique_lock<SrwLock> lock(hs.lock);
        for (size_t i = 0; i < hs.fast.size(); ++i) {
            const uint32_t handle = static_cast<uint32_t>(i * kHandleShards + s);
            HandleMeta& meta = hs.fast[i];
            ++meta.generation;
            meta.immutable = false;
            meta.has_last_end = false;
            meta.seq_streak = 0u;
            meta.last_end_offset = 0u;
            meta.known_size = kHttpfsUnknownFileSize;
            fast_generation_[handle].store(meta.generation, std::memory_order_release);
            fast_immutable_[handle].store(false, std::memory_order_release);
        }
        hs.overflow.clear();
    }
    for (auto& shard : shards_) {
        std::unique_lock<SrwLock> lock(shard->lock);
        for (Slot& slot : shard->slots) {
            slot.valid = false;
            slot.valid_len = 0u;
            slot.eof = false;
            slot.last_used.store(0u, std::memory_order_relaxed);
            if (release_buffers) {
                slot.data.reset();
            }
        }
    }
}

}  // namespace playgta6::os
