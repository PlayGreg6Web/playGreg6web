#pragma once

// Compact L1-resident bitset filter for deferred GPU object IDs (#2419).
//
// Keeps Device::emit_locked() off std::unordered_map::find() probes under submit_mutex_ on the
// hot path when deferred_creates_ / deferred_device_objects_ are non-empty during gameplay:
//   - Direct IDs [0, kDirectLimit): exact 1-bit-per-ID lazy-grown bitset (<= 8 KiB, 0% FP/FN).
//   - Overflow IDs [kDirectLimit, UINT32_MAX]: lazy 4 KiB counting filter backed by an exact
//     cold overflow ID set updated only on insert/erase (never touched on maybe_contains()), so
//     maybe_contains() stays O(1), noexcept, L1-resident, and 0% FN with idempotent set semantics.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_set>
#include <vector>

namespace playgta6::gpu {

class DeferredIdBitset {
public:
    static constexpr uint32_t kDirectLimit = 65536u;
    static constexpr size_t kOverflowFilterSize = 4096u;  // 4 KiB, power of two

    void insert(uint32_t id) {
        if (id < kDirectLimit) {
            const size_t word = static_cast<size_t>(id >> 6);
            if (word >= words_.size()) {
                words_.resize(word + 1u, 0ull);
            }
            const uint64_t mask = 1ull << (id & 63u);
            if ((words_[word] & mask) == 0ull) {
                words_[word] |= mask;
                ++direct_count_;
            }
            return;
        }
        if (overflow_filter_.empty()) {
            overflow_filter_.resize(kOverflowFilterSize, 0u);
        }
        if (overflow_ids_.insert(id).second) {
            ++overflow_count_;
            uint8_t& slot = overflow_filter_[overflow_slot(id)];
            if (slot < 255u) {
                ++slot;
            }
        }
    }

    void erase(uint32_t id) {
        if (id < kDirectLimit) {
            const size_t word = static_cast<size_t>(id >> 6);
            if (word < words_.size()) {
                const uint64_t mask = 1ull << (id & 63u);
                if ((words_[word] & mask) != 0ull) {
                    words_[word] &= ~mask;
                    --direct_count_;
                }
            }
            return;
        }
        if (overflow_count_ == 0u) {
            return;
        }
        if (overflow_ids_.erase(id) != 0u) {
            --overflow_count_;
            if (overflow_count_ == 0u) {
                std::fill(overflow_filter_.begin(), overflow_filter_.end(), uint8_t{0});
            } else {
                uint8_t& slot = overflow_filter_[overflow_slot(id)];
                if (slot > 0u && slot < 255u) {
                    --slot;
                }
            }
        }
    }

    [[nodiscard]] bool maybe_contains(uint32_t id) const noexcept {
        if (id < kDirectLimit) {
            const size_t word = static_cast<size_t>(id >> 6);
            return word < words_.size() && ((words_[word] >> (id & 63u)) & 1ull) != 0ull;
        }
        if (overflow_count_ == 0u) {
            return false;
        }
        return overflow_filter_[overflow_slot(id)] != 0u;
    }

    void clear() noexcept {
        std::fill(words_.begin(), words_.end(), 0ull);
        overflow_ids_.clear();
        std::fill(overflow_filter_.begin(), overflow_filter_.end(), uint8_t{0});
        direct_count_ = 0u;
        overflow_count_ = 0u;
    }

    [[nodiscard]] bool empty() const noexcept { return direct_count_ == 0u && overflow_count_ == 0u; }
    [[nodiscard]] size_t size() const noexcept { return static_cast<size_t>(direct_count_) + overflow_count_; }
    [[nodiscard]] uint32_t overflow_count() const noexcept { return overflow_count_; }

private:
    static size_t overflow_slot(uint32_t id) noexcept {
        uint32_t x = id;
        x ^= x >> 16;
        x *= 0x7FEB352Du;
        x ^= x >> 15;
        return static_cast<size_t>(x) & (kOverflowFilterSize - 1u);
    }

    std::vector<uint64_t> words_;
    std::unordered_set<uint32_t> overflow_ids_;
    std::vector<uint8_t> overflow_filter_;
    uint32_t direct_count_ = 0u;
    uint32_t overflow_count_ = 0u;
};

}  // namespace playgta6::gpu
