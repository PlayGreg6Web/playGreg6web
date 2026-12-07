// Unaligned writable Storage UAV relocation pool & render-pass home copy tracker (Wave 3 / R8 #2, #2419).
//
// WebGPU requires storage buffer binding offsets to be multiples of minStorageBufferOffsetAlignment
// (256 bytes). When a D3D12 compute OR graphics/fragment shader binds a writable Storage UAV at a
// non-256-byte-aligned byte offset (e.g. offset % 256 != 0, still 4-byte aligned), this module
// allocates or reuses a bounded 256-byte-aligned Storage | CopySrc | CopyDst home buffer covering
// [offset, offset + size):
//   - Before the compute dispatch OR graphics render pass (BeginRenderPass), the bridge copies
//     orig[offset .. offset + size) -> home[0 .. size) (copy-in).
//   - After the compute dispatch OR graphics render pass (EndRenderPass), the bridge copies
//     home[0 .. size) -> orig[offset .. offset + size) (copy-out) so subsequent compute or graphics
//     readers of `orig` observe the exact GPU UAV writes.
//
// Design constraints:
//   - Bounded LRU pool (fixed inline entry table, bounded total bytes, zero per-hit heap allocs).
//   - Clean invalidation on origin resource destroy (`invalidate_origin`) or device reset (`reset`).
//   - Zero-alloc inline pass tracker (`PassTracker`) and writable UAV ID list (`WritableBufList`).
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <vector>

namespace playgta6::gpu::storage_home_reloc {

// WebGPU minStorageBufferOffsetAlignment.
inline constexpr uint64_t kHomeAlignment = 256ull;
// Bounded LRU capacity and memory budget for bridge-owned writable UAV relocation homes.
inline constexpr size_t kMaxEntries = 128u;
inline constexpr uint64_t kMaxTotalBytes = 32ull * 1024ull * 1024ull;
inline constexpr uint64_t kMaxBucketBytes = 16ull * 1024ull * 1024ull;
// Maximum root-UAV copy window when a root descriptor provides no explicit byte size.
inline constexpr uint64_t kMaxRootWritableRelocBytes = 64ull * 1024ull;

// Compact (home_id, home_offset, view_bytes) reference used by both compute and graphics home copies.
struct HomeEntry {
    uint32_t id = 0;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    bool writable = false;

    bool operator==(const HomeEntry& o) const noexcept {
        return id == o.id && offset == o.offset && bytes == o.bytes;
    }
};

// Result returned by Pool::acquire().
struct HomeBinding {
    uint32_t home_id = 0;
    uint64_t home_offset = 0;
    uint64_t bucket_bytes = 0;
    uint32_t orig_id = 0;
    uint64_t orig_offset = 0;
    uint64_t copy_bytes = 0;
};

struct PoolStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t allocations = 0;
    uint64_t reuses = 0;
    uint64_t evictions = 0;
    uint64_t invalidations = 0;
    uint32_t live_entries = 0;
    uint64_t live_bytes = 0;
};

// Rounds `bytes` up to a 256-byte-aligned power-of-two bucket size (clamped to multiples of 256
// above kMaxBucketBytes so arbitrarily large views still relocate losslessly).
uint64_t bucket_size_for(uint64_t bytes) noexcept;

// Bounded, thread-safe, zero-alloc-on-hit LRU pool of 256-byte-aligned Storage|CopySrc|CopyDst
// home buffers mapping (orig_id, orig_offset, copy_bytes) <-> (home_id, 0, bucket_bytes).
class Pool {
public:
    Pool() = default;

    // Acquires a 256-byte-aligned home buffer covering `orig_id[orig_offset .. orig_offset + copy_bytes)`.
    // Returns false if parameters are invalid (orig_id == 0, copy_bytes < 4, or non-4-byte aligned).
    // On success:
    //   - `*out` receives the home binding (`home_offset` is always 0, 256-byte aligned).
    //   - `*out_created` is set to true iff the caller must emit CreateBuffer(out->home_id,
    //     out->bucket_bytes, Storage | CopySrc | CopyDst).
    //   - Any LRU-evicted home buffers that were NOT reused are appended to `evicted_to_destroy`
    //     so the caller can defer DestroyResource and invalidate cached bind groups.
    bool acquire(uint32_t orig_id,
                 uint64_t orig_offset,
                 uint64_t copy_bytes,
                 const std::function<uint32_t()>& allocate_id,
                 HomeBinding* out,
                 bool* out_created,
                 std::vector<uint32_t>* evicted_to_destroy);

    // Resolves a pool-owned home buffer back to its origin range.
    // Fast lock-free false when live_count() == 0.
    bool lookup_home(uint32_t home_id,
                     uint64_t home_offset,
                     uint32_t* orig_id,
                     uint64_t* orig_offset,
                     uint64_t* copy_bytes) const;

    // Returns true iff `buffer_id` is currently a live home buffer owned by this pool.
    // Fast lock-free false when live_count() == 0.
    bool is_pool_home(uint32_t buffer_id) const;

    // Returns true iff `home_id` is still mapped to `(orig_id, orig_offset, copy_bytes)` and
    // touches its LRU stamp. Used by CommandListBridge::relocations_moved().
    bool still_valid(uint32_t home_id, uint32_t orig_id, uint64_t orig_offset, uint64_t copy_bytes);

    // Invalidates every home entry whose origin is `orig_id`, appending their home buffer IDs
    // to `destroyed_home_ids` (caller defers DestroyResource and invalidates bind groups).
    // Fast lock-free no-op when live_count() == 0.
    void invalidate_origin(uint32_t orig_id, std::vector<uint32_t>* destroyed_home_ids);

    // Clears all live entries and recycled buffers (device reset / shutdown), appending all
    // owned buffer IDs to `destroyed_home_ids` when non-null.
    void reset(std::vector<uint32_t>* destroyed_home_ids = nullptr);

    uint64_t epoch() const noexcept { return epoch_.load(std::memory_order_acquire); }
    uint32_t live_count() const noexcept { return live_count_.load(std::memory_order_acquire); }
    PoolStats stats() const;

private:
    struct Entry {
        bool occupied = false;
        uint32_t home_id = 0;
        uint64_t bucket_bytes = 0;
        uint32_t orig_id = 0;
        uint64_t orig_offset = 0;
        uint64_t copy_bytes = 0;
        uint64_t last_use = 0;
    };

    struct FreeBuffer {
        uint32_t home_id = 0;
        uint64_t bucket_bytes = 0;
    };

    static constexpr size_t kMaxFreeBuffers = 32u;

    mutable std::mutex mutex_;
    std::array<Entry, kMaxEntries> entries_{};
    std::array<FreeBuffer, kMaxFreeBuffers> free_buffers_{};
    uint32_t free_count_ = 0;
    uint32_t live_ = 0;
    uint64_t total_bytes_ = 0;
    uint64_t tick_ = 0;
    PoolStats stats_{};
    std::atomic<uint64_t> epoch_{0};
    std::atomic<uint32_t> live_count_{0};
};

// Zero-alloc, fixed-capacity command-list cache of relocation-home ranges currently known to be
// synchronized (`home == real`) at the current point in the GPU command stream (Wave 6A / R20, #2419).
// Survives render-pass boundaries (`PassTracker::clear_pass_only()`) and resets cleanly on
// `CommandListBridge::Reset()` (`PassTracker::clear()`), `CopyBuffer`, UAV writes, or epoch bumps.
class FreshnessCache {
public:
    static constexpr size_t kCapacity = 32u;

    struct Entry {
        bool valid = false;
        uint32_t home_id = 0;
        uint64_t home_offset = 0;
        uint32_t real_id = 0;
        uint64_t real_offset = 0;
        uint64_t size_bytes = 0;
        uint64_t tick = 0;
    };

    struct Stats {
        uint64_t fresh_skips_in = 0;
        uint64_t copies_emitted_in = 0;
        uint64_t copies_emitted_out = 0;
        uint64_t invalidations = 0;
    };

    bool empty() const noexcept { return live_count_ == 0u; }
    uint32_t count() const noexcept { return live_count_; }
    const Stats& stats() const noexcept { return stats_; }
    uint64_t fresh_skips_in() const noexcept { return stats_.fresh_skips_in; }
    uint64_t copies_emitted_in() const noexcept { return stats_.copies_emitted_in; }
    uint64_t copies_emitted_out() const noexcept { return stats_.copies_emitted_out; }
    uint64_t invalidations() const noexcept { return stats_.invalidations; }

    bool is_fresh(uint32_t home_id,
                  uint64_t home_offset,
                  uint32_t real_id,
                  uint64_t real_offset,
                  uint64_t size_bytes) const noexcept {
        if (live_count_ == 0u || home_id == 0u || real_id == 0u || size_bytes == 0ull) {
            return false;
        }
        for (const Entry& e : entries_) {
            if (!e.valid || e.home_id != home_id || e.real_id != real_id || size_bytes > e.size_bytes) {
                continue;
            }
            if (home_offset >= e.home_offset && real_offset >= e.real_offset) {
                const uint64_t rel = home_offset - e.home_offset;
                if (rel == (real_offset - e.real_offset) && rel <= (e.size_bytes - size_bytes)) {
                    return true;
                }
            }
        }
        return false;
    }

    void mark_fresh(uint32_t home_id,
                    uint64_t home_offset,
                    uint32_t real_id,
                    uint64_t real_offset,
                    uint64_t size_bytes) noexcept {
        if (home_id == 0u || real_id == 0u || size_bytes == 0ull) {
            return;
        }
        size_t free_slot = kCapacity;
        size_t lru_slot = 0u;
        uint64_t lru_tick = UINT64_MAX;
        for (size_t i = 0; i < kCapacity; ++i) {
            Entry& e = entries_[i];
            if (!e.valid) {
                if (free_slot == kCapacity) {
                    free_slot = i;
                }
                continue;
            }
            if (e.home_id == home_id && e.home_offset == home_offset && e.real_id == real_id &&
                e.real_offset == real_offset) {
                if (size_bytes > e.size_bytes) {
                    e.size_bytes = size_bytes;
                }
                e.tick = ++tick_;
                return;
            }
            if (e.tick < lru_tick) {
                lru_tick = e.tick;
                lru_slot = i;
            }
        }
        const size_t dst = free_slot != kCapacity ? free_slot : lru_slot;
        if (!entries_[dst].valid) {
            ++live_count_;
        }
        entries_[dst] = Entry{true, home_id, home_offset, real_id, real_offset, size_bytes, ++tick_};
    }

    void invalidate_real(uint32_t real_id) noexcept {
        if (live_count_ == 0u || real_id == 0u) {
            return;
        }
        for (Entry& e : entries_) {
            if (e.valid && e.real_id == real_id) {
                e.valid = false;
                --live_count_;
                ++stats_.invalidations;
            }
        }
    }

    void invalidate_home(uint32_t home_id) noexcept {
        if (live_count_ == 0u || home_id == 0u) {
            return;
        }
        for (Entry& e : entries_) {
            if (e.valid && e.home_id == home_id) {
                e.valid = false;
                --live_count_;
                ++stats_.invalidations;
            }
        }
    }

    void invalidate_real_except(uint32_t real_id,
                                uint32_t keep_home_id,
                                uint64_t keep_home_offset,
                                uint64_t keep_real_offset,
                                uint64_t keep_size_bytes) noexcept {
        if (live_count_ == 0u || real_id == 0u) {
            return;
        }
        for (Entry& e : entries_) {
            if (!e.valid || e.real_id != real_id) {
                continue;
            }
            if (e.home_id == keep_home_id && e.home_offset == keep_home_offset &&
                e.real_offset == keep_real_offset && e.size_bytes == keep_size_bytes) {
                continue;
            }
            e.valid = false;
            --live_count_;
            ++stats_.invalidations;
        }
    }

    void invalidate_all() noexcept {
        if (live_count_ == 0u) {
            return;
        }
        for (Entry& e : entries_) {
            if (e.valid) {
                e.valid = false;
                ++stats_.invalidations;
            }
        }
        live_count_ = 0u;
    }

    void sync_epoch(uint64_t epoch) noexcept {
        if (!epoch_initialized_) {
            epoch_ = epoch;
            epoch_initialized_ = true;
            return;
        }
        if (epoch_ != epoch) {
            invalidate_all();
            epoch_ = epoch;
        }
    }

    void note_fresh_skip_in() noexcept { ++stats_.fresh_skips_in; }
    void note_copy_in() noexcept { ++stats_.copies_emitted_in; }
    void note_copy_out() noexcept { ++stats_.copies_emitted_out; }

    void clear() noexcept {
        for (Entry& e : entries_) {
            e.valid = false;
        }
        live_count_ = 0u;
        tick_ = 0ull;
        epoch_ = 0ull;
        epoch_initialized_ = false;
    }

private:
    std::array<Entry, kCapacity> entries_{};
    uint32_t live_count_ = 0u;
    uint64_t tick_ = 0ull;
    uint64_t epoch_ = 0ull;
    bool epoch_initialized_ = false;
    Stats stats_{};
};

// Zero-alloc inline tracker of relocated storage homes active in the currently open graphics
// render pass, plus a command-list-scoped FreshnessCache preserved across render-pass boundaries.
class PassTracker {
public:
    static constexpr size_t kMaxPassHomes = 32u;

    bool empty() const noexcept { return copied_in_count_ == 0u && write_count_ == 0u; }
    bool has_writes() const noexcept { return write_count_ != 0u; }

    FreshnessCache& freshness() noexcept { return freshness_; }
    const FreshnessCache& freshness() const noexcept { return freshness_; }

    bool is_copied_in(const HomeEntry& h) const noexcept {
        for (uint32_t i = 0; i < copied_in_count_; ++i) {
            if (copied_in_[i] == h) {
                return true;
            }
        }
        return false;
    }

    bool note_copied_in(const HomeEntry& h, bool writable) noexcept {
        if (!is_copied_in(h)) {
            if (copied_in_count_ >= kMaxPassHomes) {
                return false;
            }
            copied_in_[copied_in_count_++] = h;
        }
        if (writable) {
            return note_write(h);
        }
        return true;
    }

    bool note_write(const HomeEntry& h) noexcept {
        for (uint32_t i = 0; i < write_count_; ++i) {
            if (writes_[i] == h) {
                return true;
            }
        }
        if (write_count_ >= kMaxPassHomes) {
            return false;
        }
        writes_[write_count_++] = h;
        return true;
    }

    std::span<const HomeEntry> writes() const noexcept {
        return std::span<const HomeEntry>(writes_.data(), write_count_);
    }

    std::span<const HomeEntry> copied_in() const noexcept {
        return std::span<const HomeEntry>(copied_in_.data(), copied_in_count_);
    }

    // Clears per-render-pass tracking on EndRenderPass while preserving command-list FreshnessCache.
    void clear_pass_only() noexcept {
        copied_in_count_ = 0u;
        write_count_ = 0u;
    }

    // Full command-list reset (called from CommandListBridge::Reset).
    void clear() noexcept {
        clear_pass_only();
        freshness_.clear();
    }

private:
    std::array<HomeEntry, kMaxPassHomes> copied_in_{};
    std::array<HomeEntry, kMaxPassHomes> writes_{};
    uint32_t copied_in_count_ = 0u;
    uint32_t write_count_ = 0u;
    FreshnessCache freshness_{};
};

// Zero-alloc inline list of writable Storage buffer IDs bound in one compute BoundGroup.
// Used by DispatchClampBatch to detect intervening UAV writes to indirect argument/count buffers.
struct WritableBufList {
    static constexpr size_t kCapacity = 16u;
    std::array<uint32_t, kCapacity> ids{};
    uint8_t count = 0u;
    bool overflow = false;

    void clear() noexcept {
        count = 0u;
        overflow = false;
    }

    void push(uint32_t id) noexcept {
        if (id == 0u || overflow) {
            return;
        }
        for (uint8_t i = 0; i < count; ++i) {
            if (ids[i] == id) {
                return;
            }
        }
        if (count >= kCapacity) {
            overflow = true;
            return;
        }
        ids[count++] = id;
    }
};

}  // namespace playgta6::gpu::storage_home_reloc
