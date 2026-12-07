#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <unordered_map>
#include <vector>

#include "os/threading.h"

namespace playgta6::os {

// Default geometry for the Wasm-side L0 HTTPFS block cache:
// 16 shards x 16 blocks/shard x 128 KiB/block = 256 blocks = 32 MiB total.
inline constexpr size_t kHttpfsBlockCacheDefaultShards = 16;
inline constexpr size_t kHttpfsBlockCacheDefaultBlockBytes = 128u * 1024u;          // 128 KiB
inline constexpr size_t kHttpfsBlockCacheDefaultTotalBytes = 32u * 1024u * 1024u;   // 32 MiB
inline constexpr uint64_t kHttpfsUnknownFileSize = std::numeric_limits<uint64_t>::max();
inline constexpr uint32_t kHttpfsSequentialReadaheadThreshold = 2;

// Enabled by default on browser Wasm64 builds where every HTTPFS read crosses Wasm -> JS ->
// SharedArrayBuffer Atomics.wait to io_worker.js (~109k round-trips without an L0 cache).
// Off by default in native and PLAYGTA6_WASM_TESTS unit-test builds so existing mock-responder
// tests preserve deterministic backend call counts unless explicitly enabled via
// HttpfsMailboxClient::configure_block_cache() or PG6_HTTPFS_L0_CACHE_MB.
#ifndef PLAYGTA6_HTTPFS_L0_CACHE_DEFAULT_ON
#if defined(__EMSCRIPTEN__) && !defined(PLAYGTA6_WASM_TESTS)
#define PLAYGTA6_HTTPFS_L0_CACHE_DEFAULT_ON 1
#else
#define PLAYGTA6_HTTPFS_L0_CACHE_DEFAULT_ON 0
#endif
#endif

struct HttpfsBlockCacheConfig {
    bool enabled = (PLAYGTA6_HTTPFS_L0_CACHE_DEFAULT_ON != 0);
    size_t total_bytes = kHttpfsBlockCacheDefaultTotalBytes;
    size_t block_bytes = kHttpfsBlockCacheDefaultBlockBytes;
    size_t num_shards = kHttpfsBlockCacheDefaultShards;
    uint32_t sequential_threshold = kHttpfsSequentialReadaheadThreshold;
    // When false, each slot's block buffer is allocated lazily on its first fill and reused
    // forever across LRU evictions and handle invalidations (zero heap allocations once warm).
    // When true, all slot buffers are allocated up front in the constructor.
    bool preallocate_blocks = false;
};

// Applies the optional PG6_HTTPFS_L0_CACHE_MB environment override on top of `base`:
//   - "0" disables the L0 cache
//   - positive integer N (clamped to [1, 512]) enables the L0 cache with N MiB capacity
HttpfsBlockCacheConfig resolve_httpfs_block_cache_config_from_env(
    HttpfsBlockCacheConfig base = HttpfsBlockCacheConfig{});

struct HttpfsBlockCacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t bytes_served_from_cache = 0;
    uint64_t bytes_fetched = 0;
    uint64_t evictions = 0;
    uint64_t readahead_fetches = 0;
    uint64_t invalidations = 0;
};

struct HttpfsHandleReadContext {
    bool immutable = false;
    bool sequential_readahead = false;
    uint64_t known_size = kHttpfsUnknownFileSize;
    uint64_t generation = 0;
};

// Bounded, 16-way sharded, Wasm-side L0 block cache for immutable read-only HTTPFS handles.
//
// Design properties:
// - 16 cache-line-aligned shards (configurable power-of-2), each guarded by a lock-free 64-bit
//   SrwLock: cache hits take shared_lock (parallel readers on hot TOC/header blocks), while
//   inserts/evictions/invalidations take unique_lock on a single shard.
// - Flat slot array per shard with exact LRU eviction (monotonic per-shard access tick). Once a
//   slot's block buffer is allocated, evictions and invalidations reuse it with zero allocations.
// - Per-handle generation counter prevents stale in-flight miss fetches from re-populating a
//   handle after close/reuse (ABA-safe, lock-order-safe).
// - Per-handle contiguous sequential-read detector triggers 256 KiB (2 x 128 KiB) single-roundtrip
//   read-ahead fetches for streaming small ReadFile workloads.
class HttpfsBlockCache {
public:
    explicit HttpfsBlockCache(HttpfsBlockCacheConfig config = HttpfsBlockCacheConfig{});
    ~HttpfsBlockCache() = default;

    HttpfsBlockCache(const HttpfsBlockCache&) = delete;
    HttpfsBlockCache& operator=(const HttpfsBlockCache&) = delete;

    bool enabled() const noexcept { return enabled_; }
    size_t block_bytes() const noexcept { return block_bytes_; }
    size_t num_shards() const noexcept { return shards_.size(); }
    size_t capacity_blocks() const noexcept { return capacity_blocks_; }
    size_t capacity_bytes() const noexcept { return capacity_blocks_ * block_bytes_; }
    size_t live_blocks() const noexcept;

    HttpfsBlockCacheStats stats() const noexcept;
    void reset_stats() noexcept;

    // Handle lifecycle: only handles explicitly registered as immutable are ever cached.
    // Re-registering an existing handle ID invalidates all previously cached blocks for it.
    void register_handle(uint32_t handle,
                         bool immutable,
                         uint64_t known_size = kHttpfsUnknownFileSize);
    void set_handle_file_size(uint32_t handle, uint64_t file_size);
    bool is_handle_immutable(uint32_t handle) const noexcept;

    // Captures immutability, known file size, handle generation, and sequential-stream state at
    // the start of a read. Call record_read_end() once the read completes.
    HttpfsHandleReadContext begin_read(uint32_t handle, uint64_t offset, size_t len);
    void record_read_end(uint32_t handle, uint64_t end_offset, uint64_t expected_generation);
    void record_eof_size(uint32_t handle, uint64_t eof_size, uint64_t expected_generation);

    // Looks up `(handle, block_index)` under a shared shard lock and copies up to `max_len` bytes
    // starting at `in_block_offset` into `dst`.
    // Returns true on cache hit (setting `*out_copied` and `*out_eof`); returns false on miss.
    bool lookup_copy(uint32_t handle,
                     uint64_t block_index,
                     size_t in_block_offset,
                     uint8_t* dst,
                     size_t max_len,
                     size_t* out_copied,
                     bool* out_eof,
                     bool count_miss = true);

    // Non-mutating presence check (used to avoid redundant read-ahead of an already-cached block).
    bool contains(uint32_t handle, uint64_t block_index) const noexcept;

    // Inserts or updates `(handle, block_index)` if the handle's current generation still matches
    // `expected_generation` (preventing stale inserts after close/reuse).
    // Never call with error results or valid_len == 0.
    bool insert_block(uint32_t handle,
                      uint64_t block_index,
                      const uint8_t* data,
                      size_t valid_len,
                      bool eof,
                      uint64_t expected_generation);

    void record_fetch(size_t bytes_fetched, bool is_readahead) noexcept;

    // Invalidates all cached blocks and metadata for `handle`. Returns number of blocks dropped.
    size_t invalidate_handle(uint32_t handle);

    // Clears all cached blocks and handle metadata across all shards.
    void clear(bool release_buffers = false);

private:
    static constexpr size_t kFastHandleCount = 256;
    static constexpr size_t kHandleShards = 16;

    struct Slot {
        uint32_t handle = 0;
        uint32_t valid_len = 0;
        uint64_t block_index = 0;
        std::atomic<uint64_t> last_used{0};
        bool valid = false;
        bool eof = false;
        std::unique_ptr<uint8_t[]> data;

        Slot() = default;
        Slot(Slot&& other) noexcept
            : handle(other.handle),
              valid_len(other.valid_len),
              block_index(other.block_index),
              last_used(other.last_used.load(std::memory_order_relaxed)),
              valid(other.valid),
              eof(other.eof),
              data(std::move(other.data)) {}
        Slot& operator=(Slot&& other) noexcept {
            if (this != &other) {
                handle = other.handle;
                valid_len = other.valid_len;
                block_index = other.block_index;
                last_used.store(other.last_used.load(std::memory_order_relaxed),
                                std::memory_order_relaxed);
                valid = other.valid;
                eof = other.eof;
                data = std::move(other.data);
            }
            return *this;
        }
        Slot(const Slot&) = delete;
        Slot& operator=(const Slot&) = delete;
    };

    struct alignas(64) BlockShard {
        mutable SrwLock lock;
        std::atomic<uint64_t> clock{0};
        std::vector<Slot> slots;
    };

    struct HandleMeta {
        bool immutable = false;
        bool has_last_end = false;
        uint32_t seq_streak = 0;
        uint64_t known_size = kHttpfsUnknownFileSize;
        uint64_t last_end_offset = 0;
        uint64_t generation = 0;
    };

    struct alignas(64) HandleShard {
        mutable SrwLock lock;
        uint64_t next_overflow_gen = 1;
        std::array<HandleMeta, kFastHandleCount / kHandleShards> fast{};
        std::unordered_map<uint32_t, HandleMeta> overflow;
    };

    size_t shard_index(uint32_t handle, uint64_t block_index) const noexcept;
    HandleMeta* find_handle_meta_locked(HandleShard& hs, uint32_t handle, bool create);
    const HandleMeta* find_handle_meta_const_locked(const HandleShard& hs,
                                                    uint32_t handle) const noexcept;
    uint64_t current_handle_generation(uint32_t handle) const noexcept;
    size_t invalidate_blocks_only(uint32_t handle);

    bool enabled_ = false;
    size_t block_bytes_ = kHttpfsBlockCacheDefaultBlockBytes;
    size_t shard_mask_ = 0;
    size_t capacity_blocks_ = 0;
    uint32_t sequential_threshold_ = kHttpfsSequentialReadaheadThreshold;

    std::vector<std::unique_ptr<BlockShard>> shards_;
    std::array<HandleShard, kHandleShards> handle_shards_{};
    std::array<std::atomic<bool>, kFastHandleCount> fast_immutable_{};
    std::array<std::atomic<uint64_t>, kFastHandleCount> fast_generation_{};

    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> misses_{0};
    std::atomic<uint64_t> bytes_served_from_cache_{0};
    std::atomic<uint64_t> bytes_fetched_{0};
    std::atomic<uint64_t> evictions_{0};
    std::atomic<uint64_t> readahead_fetches_{0};
    std::atomic<uint64_t> invalidations_{0};
};

}  // namespace playgta6::os
