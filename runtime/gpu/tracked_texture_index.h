#pragma once

// Lock-free L1-resident presence pre-filter + per-map bitsets for Device tracked textures (#2419).
//
// Keeps Device::texture_sync_generation_for() and Device::tracked_texture_info() off both
// tracked_textures_mutex_ and std::unordered_map / std::unordered_set probes for the common case
// (untracked / GPU-only SRV textures, or tracked textures not in copy_destinations_ / readback_owned_):
//   - Lock-free atomic union bitset: fixed 8 KiB std::array<std::atomic<uint64_t>, 1024> covering
//     direct IDs [0, 65536) + std::atomic<uint32_t> overflow counter for IDs >= 65536. Never
//     reallocates, so maybe_any(id) is 100% data-race-free under C++20 without any lock.
//   - Per-map DeferredIdBitset mirrors (tracked_textures_, copy_destinations_, readback_owned_)
//     read under std::shared_lock<std::shared_mutex> and mutated under std::unique_lock.
//
// Ordering protocol (0% false negatives, C++20 race-free):
//   - Insert: mutate map/set FIRST under unique_lock, then call insert_*(id) (memory_order_release)
//     before releasing unique_lock.
//   - Erase:  erase from map/set FIRST under unique_lock, then call erase_*(id) / erase_all(id)
//     (memory_order_release) before releasing unique_lock.
//   - Read:   maybe_any(id) uses memory_order_acquire; if false, id is absent from all 3 maps;
//     if true, acquire std::shared_lock<std::shared_mutex> and guard each map probe with
//     maybe_*_locked(id).

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <unordered_map>

#include "gpu/deferred_id_bitset.h"

namespace playgta6::gpu {

class TrackedTexturePresenceIndex {
public:
    static constexpr uint32_t kDirectLimit = DeferredIdBitset::kDirectLimit;  // 65536
    static constexpr size_t kWordCount = static_cast<size_t>(kDirectLimit / 64u);  // 1024 (8 KiB)

    TrackedTexturePresenceIndex() noexcept {
        for (auto& word : any_words_) {
            word.store(0ull, std::memory_order_relaxed);
        }
    }

    TrackedTexturePresenceIndex(const TrackedTexturePresenceIndex&) = delete;
    TrackedTexturePresenceIndex& operator=(const TrackedTexturePresenceIndex&) = delete;
    TrackedTexturePresenceIndex(TrackedTexturePresenceIndex&&) = delete;
    TrackedTexturePresenceIndex& operator=(TrackedTexturePresenceIndex&&) = delete;

    // Lock-free fast-path: returns false only when `id` is guaranteed absent from all 3 maps.
    [[nodiscard]] bool maybe_any(uint32_t id) const noexcept {
        if (id < kDirectLimit) {
            const uint64_t word = any_words_[static_cast<size_t>(id >> 6)].load(std::memory_order_acquire);
            return ((word >> (id & 63u)) & 1ull) != 0ull;
        }
        return any_overflow_count_.load(std::memory_order_acquire) != 0u;
    }

    [[nodiscard]] uint32_t overflow_count() const noexcept {
        return any_overflow_count_.load(std::memory_order_acquire);
    }

    // Per-map bitset guards (caller must hold shared_lock or unique_lock on tracked_textures_mutex_).
    [[nodiscard]] bool maybe_tracked_locked(uint32_t id) const noexcept { return tracked_bits_.maybe_contains(id); }
    [[nodiscard]] bool maybe_copy_dest_locked(uint32_t id) const noexcept { return copy_dest_bits_.maybe_contains(id); }
    [[nodiscard]] bool maybe_readback_owned_locked(uint32_t id) const noexcept {
        return readback_owned_bits_.maybe_contains(id);
    }

    // Mutators (caller must hold unique_lock on tracked_textures_mutex_).
    void insert_tracked(uint32_t id) {
        tracked_bits_.insert(id);
        set_union_bit_locked(id, kBitTracked);
    }

    void erase_tracked(uint32_t id) {
        tracked_bits_.erase(id);
        clear_union_bit_locked(id, kBitTracked);
    }

    void insert_copy_dest(uint32_t id) {
        copy_dest_bits_.insert(id);
        set_union_bit_locked(id, kBitCopyDest);
    }

    void erase_copy_dest(uint32_t id) {
        copy_dest_bits_.erase(id);
        clear_union_bit_locked(id, kBitCopyDest);
    }

    void insert_readback_owned(uint32_t id) {
        readback_owned_bits_.insert(id);
        set_union_bit_locked(id, kBitReadbackOwned);
    }

    void erase_readback_owned(uint32_t id) {
        readback_owned_bits_.erase(id);
        clear_union_bit_locked(id, kBitReadbackOwned);
    }

    void erase_all(uint32_t id) {
        tracked_bits_.erase(id);
        copy_dest_bits_.erase(id);
        readback_owned_bits_.erase(id);
        if (id < kDirectLimit) {
            const size_t w = static_cast<size_t>(id >> 6);
            const uint64_t mask = 1ull << (id & 63u);
            if ((any_words_[w].load(std::memory_order_relaxed) & mask) != 0ull) {
                any_words_[w].fetch_and(~mask, std::memory_order_release);
            }
            return;
        }
        if (overflow_mask_.erase(id) != 0u) {
            any_overflow_count_.fetch_sub(1u, std::memory_order_release);
        }
    }

    void clear() noexcept {
        tracked_bits_.clear();
        copy_dest_bits_.clear();
        readback_owned_bits_.clear();
        overflow_mask_.clear();
        any_overflow_count_.store(0u, std::memory_order_release);
        for (auto& word : any_words_) {
            if (word.load(std::memory_order_relaxed) != 0ull) {
                word.store(0ull, std::memory_order_release);
            }
        }
    }

private:
    static constexpr uint8_t kBitTracked = 1u << 0;
    static constexpr uint8_t kBitCopyDest = 1u << 1;
    static constexpr uint8_t kBitReadbackOwned = 1u << 2;

    void set_union_bit_locked(uint32_t id, uint8_t map_bit) {
        if (id < kDirectLimit) {
            const size_t w = static_cast<size_t>(id >> 6);
            const uint64_t mask = 1ull << (id & 63u);
            if ((any_words_[w].load(std::memory_order_relaxed) & mask) == 0ull) {
                any_words_[w].fetch_or(mask, std::memory_order_release);
            }
            return;
        }
        uint8_t& mask = overflow_mask_[id];
        const bool was_empty = (mask == 0u);
        mask |= map_bit;
        if (was_empty) {
            any_overflow_count_.fetch_add(1u, std::memory_order_release);
        }
    }

    void clear_union_bit_locked(uint32_t id, uint8_t map_bit) {
        if (id < kDirectLimit) {
            // For id < kDirectLimit, DeferredIdBitset::maybe_contains() is exact (0% FP/FN).
            if (!tracked_bits_.maybe_contains(id) && !copy_dest_bits_.maybe_contains(id) &&
                !readback_owned_bits_.maybe_contains(id)) {
                const size_t w = static_cast<size_t>(id >> 6);
                const uint64_t mask = 1ull << (id & 63u);
                if ((any_words_[w].load(std::memory_order_relaxed) & mask) != 0ull) {
                    any_words_[w].fetch_and(~mask, std::memory_order_release);
                }
            }
            return;
        }
        const auto it = overflow_mask_.find(id);
        if (it == overflow_mask_.end()) {
            return;
        }
        it->second = static_cast<uint8_t>(it->second & static_cast<uint8_t>(~map_bit));
        if (it->second == 0u) {
            overflow_mask_.erase(it);
            any_overflow_count_.fetch_sub(1u, std::memory_order_release);
        }
    }

    std::array<std::atomic<uint64_t>, kWordCount> any_words_;
    std::atomic<uint32_t> any_overflow_count_{0u};
    DeferredIdBitset tracked_bits_;
    DeferredIdBitset copy_dest_bits_;
    DeferredIdBitset readback_owned_bits_;
    std::unordered_map<uint32_t, uint8_t> overflow_mask_;
};

}  // namespace playgta6::gpu
