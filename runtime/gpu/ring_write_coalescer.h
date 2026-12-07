#pragma once

// Coalesced + content-deduped ring buffer uploads for CommandListBridge (#2419).
//
// Root-constant uploads (256 B) and ExecuteIndirect clamp params (32 B) target
// the device's 256-byte-aligned root-constant ring with 92%-98% duplicate
// content per present. RingWriteCoalescer pairs:
//   1. A bounded 64-entry (32-set x 2-way) per-ring-lap content-dedup cache
//      with O(1) epoch invalidation on ring wrap or CommandListBridge::Reset().
//      Identical payloads written earlier in the same recording and ring lap
//      reuse the existing ring offset with zero ring allocation and zero
//      WriteBuffer packets emitted.
//   2. A contiguous CPU staging span [base_offset, base_offset + size) for
//      adjacent 256-byte ring slots that flushes as one single WriteBuffer
//      packet before consuming work, on non-contiguous allocation, or on wrap.
//
// Ordering safety:
//   - Every dedup entry tracks `visible_after`, the CommandEncoder byte offset
//     immediately after the WriteBuffer that populated its ring slot (or
//     kPendingVisible while still buffered in the staging span).
//   - Inline callers accept any current-lap entry and flush before consumers.
//   - Out-of-order batch patchers (ExecuteIndirect clamp batching) require
//     `visible_after <= patch_offset`, ensuring the WriteBuffer precedes the
//     patched consumer slot.
//   - on_ring_wrap() flushes any pending previous-lap span BEFORE clearing the
//     dedup table so previous-lap writes are never dropped and stale offsets
//     are never returned.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"

namespace playgta6::gpu {

struct RingWriteCoalescerStats {
    uint64_t dedup_hits = 0;
    uint64_t dedup_misses = 0;
    uint64_t writes_coalesced = 0;
    uint64_t write_packets_emitted = 0;
    uint64_t bytes_flushed = 0;
    uint64_t ring_wraps = 0;
};

class RingWriteCoalescer {
public:
    static constexpr uint32_t kSlotAlignment = 256u;
    static constexpr size_t kDedupSets = 32u;
    static constexpr size_t kDedupWays = 2u;
    static constexpr size_t kDedupSlots = kDedupSets * kDedupWays;
    static constexpr uint32_t kMaxDedupBytes = 256u;
    static constexpr size_t kMaxStagedBytes = 65536u;
    static constexpr size_t kStagedTrimFloor = 4096u;
    static constexpr size_t kPendingVisible = ~size_t{0};

    static constexpr uint32_t align_up_slot(uint32_t bytes) noexcept {
        const uint32_t n = bytes == 0u ? 1u : bytes;
        return (n + (kSlotAlignment - 1u)) & ~(kSlotAlignment - 1u);
    }

    static uint64_t hash_payload(const void* data, uint32_t size) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        uint64_t h = 14695981039346656037ull ^ (uint64_t{size} * 0x9E3779B97F4A7C15ull);
        uint32_t i = 0u;
        for (; i + 8u <= size; i += 8u) {
            uint64_t word = 0u;
            std::memcpy(&word, p + i, sizeof(word));
            h ^= word;
            h *= 1099511628211ull;
        }
        for (; i < size; ++i) {
            h ^= p[i];
            h *= 1099511628211ull;
        }
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        return h;
    }

    // Const lookup in the current ring lap's dedup table. Returns true if an
    // identical payload is already cached and writes its ring offset (and
    // optional `visible_after` encoder offset).
    bool lookup(const void* data,
                uint32_t size,
                uint32_t* out_offset,
                size_t* out_visible_after = nullptr) const noexcept {
        if (data == nullptr || size == 0u || size > kMaxDedupBytes || out_offset == nullptr) {
            return false;
        }
        const uint64_t h = hash_payload(data, size);
        const size_t base = static_cast<size_t>(h & (kDedupSets - 1u)) * kDedupWays;
        for (size_t w = 0u; w < kDedupWays; ++w) {
            const DedupEntry& e = dedup_[base + w];
            if (e.epoch == epoch_ && e.hash == h && e.payload_bytes == size &&
                std::memcmp(e.bytes.data(), data, size) == 0) {
                *out_offset = e.ring_offset;
                if (out_visible_after != nullptr) {
                    *out_visible_after = e.visible_after;
                }
                return true;
            }
        }
        return false;
    }

    void note_dedup_hit() noexcept { ++stats_.dedup_hits; }

    // Records a WriteBuffer emitted outside upload() (e.g. a patched or inline
    // indirect clamp pass) so later uploads in the same lap can deduplicate.
    void record_external_write(const void* data,
                               uint32_t size,
                               uint32_t ring_offset,
                               size_t visible_after) noexcept {
        ++stats_.dedup_misses;
        if (data == nullptr || size == 0u || size > kMaxDedupBytes) {
            return;
        }
        const uint64_t h = hash_payload(data, size);
        insert_dedup(h, data, size, ring_offset, visible_after);
    }

    // Uploads `size` bytes into `buffer_id`, deduplicating against the current
    // ring lap and coalescing adjacent 256-byte ring slots into one WriteBuffer
    // packet. `alloc(size)` returns the 256-byte-aligned ring offset and may
    // invoke on_ring_wrap(encoder) if the ring wrapped.
    template <typename Alloc>
    uint32_t upload(CommandEncoder& encoder,
                    uint32_t buffer_id,
                    const void* data,
                    uint32_t size,
                    Alloc&& alloc,
                    bool defer_flush = false,
                    bool* out_wrote = nullptr) {
        if (data == nullptr || size == 0u) {
            if (out_wrote != nullptr) {
                *out_wrote = false;
            }
            return 0u;
        }
        const bool dedup_eligible = size <= kMaxDedupBytes;
        const uint64_t h = dedup_eligible ? hash_payload(data, size) : 0ull;
        if (dedup_eligible) {
            const size_t base = static_cast<size_t>(h & (kDedupSets - 1u)) * kDedupWays;
            for (size_t w = 0u; w < kDedupWays; ++w) {
                const DedupEntry& e = dedup_[base + w];
                if (e.epoch == epoch_ && e.hash == h && e.payload_bytes == size &&
                    std::memcmp(e.bytes.data(), data, size) == 0) {
                    ++stats_.dedup_hits;
                    if (out_wrote != nullptr) {
                        *out_wrote = false;
                    }
                    return e.ring_offset;
                }
            }
        }
        ++stats_.dedup_misses;
        const uint32_t aligned_slot = align_up_slot(size);
        // alloc() may trigger on_ring_wrap(encoder), flushing any prior-lap span
        // and bumping epoch_ before returning the new lap's offset.
        const uint32_t offset = alloc(size);
        const auto* bytes = static_cast<const uint8_t*>(data);

        const bool can_coalesce =
            !staged_.empty() && buffer_id == staged_buffer_id_ && offset == staged_slot_end_ &&
            offset >= staged_base_offset_ &&
            static_cast<size_t>(offset - staged_base_offset_) + size <= kMaxStagedBytes &&
            pending_dedup_count_ < kDedupSlots;
        if (!staged_.empty() && !can_coalesce) {
            flush(encoder);
        }
        if (staged_.empty()) {
            staged_buffer_id_ = buffer_id;
            staged_base_offset_ = offset;
            staged_.assign(bytes, bytes + size);
            staged_slot_end_ = offset + aligned_slot;
        } else {
            const size_t target_rel = static_cast<size_t>(offset - staged_base_offset_);
            if (target_rel > staged_.size()) {
                staged_.resize(target_rel, 0u);
            }
            staged_.insert(staged_.end(), bytes, bytes + size);
            staged_slot_end_ = offset + aligned_slot;
            ++stats_.writes_coalesced;
        }

        if (dedup_eligible) {
            const uint8_t slot_idx = insert_dedup(h, data, size, offset, kPendingVisible);
            if (pending_dedup_count_ < kDedupSlots) {
                pending_dedup_indices_[pending_dedup_count_++] = slot_idx;
            }
        }
        if (!defer_flush) {
            flush(encoder);
        }
        if (out_wrote != nullptr) {
            *out_wrote = true;
        }
        return offset;
    }

    // Emits one single WriteBuffer packet for the buffered contiguous span and
    // marks all pending dedup entries visible at the resulting encoder offset.
    void flush(CommandEncoder& encoder) {
        if (staged_.empty()) {
            staged_buffer_id_ = 0u;
            staged_base_offset_ = 0u;
            staged_slot_end_ = 0u;
            pending_dedup_count_ = 0u;
            return;
        }
        if (staged_buffer_id_ != 0u) {
            if ((staged_.size() & 3u) != 0u) {
                staged_.resize((staged_.size() + 3u) & ~size_t{3u}, 0u);
            }
            encoder.write_buffer(staged_buffer_id_, staged_base_offset_, staged_.data(),
                                 static_cast<uint32_t>(staged_.size()));
            const size_t visible_after = encoder.size();
            for (uint8_t i = 0u; i < pending_dedup_count_; ++i) {
                DedupEntry& e = dedup_[pending_dedup_indices_[i]];
                if (e.epoch == epoch_ && e.visible_after == kPendingVisible) {
                    e.visible_after = visible_after;
                }
            }
            ++stats_.write_packets_emitted;
            stats_.bytes_flushed += staged_.size();
        }
        staged_.clear();
        staged_buffer_id_ = 0u;
        staged_base_offset_ = 0u;
        staged_slot_end_ = 0u;
        pending_dedup_count_ = 0u;
    }

    // Called when the ring wraps to a new lap: flushes any pending previous-lap
    // writes first so they are never lost, then invalidates all dedup entries.
    void on_ring_wrap(CommandEncoder& encoder) {
        flush(encoder);
        clear_dedup();
        ++stats_.ring_wraps;
    }

    // Clears staged bytes (trimming bloated capacity) and invalidates dedup cache.
    void reset() noexcept {
        staged_.clear();
        if (staged_.capacity() > kStagedTrimFloor) {
            std::vector<uint8_t>().swap(staged_);
        }
        staged_buffer_id_ = 0u;
        staged_base_offset_ = 0u;
        staged_slot_end_ = 0u;
        clear_dedup();
    }

    void clear_dedup() noexcept {
        pending_dedup_count_ = 0u;
        victim_way_.fill(0u);
        ++epoch_;
        if (epoch_ == 0u) {
            for (DedupEntry& e : dedup_) {
                e.epoch = 0u;
            }
            epoch_ = 1u;
        }
    }

    bool has_pending() const noexcept { return !staged_.empty(); }
    size_t pending_bytes() const noexcept { return staged_.size(); }
    const RingWriteCoalescerStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = {}; }

private:
    struct DedupEntry {
        uint64_t hash = 0u;
        uint32_t ring_offset = 0u;
        uint32_t payload_bytes = 0u;
        size_t visible_after = 0u;
        uint32_t epoch = 0u;
        std::array<uint8_t, kMaxDedupBytes> bytes{};
    };

    uint8_t insert_dedup(uint64_t h,
                         const void* data,
                         uint32_t size,
                         uint32_t ring_offset,
                         size_t visible_after) noexcept {
        const size_t set = static_cast<size_t>(h & (kDedupSets - 1u));
        const size_t base = set * kDedupWays;
        size_t target = base + victim_way_[set];
        for (size_t w = 0u; w < kDedupWays; ++w) {
            const DedupEntry& e = dedup_[base + w];
            if (e.epoch != epoch_) {
                target = base + w;
                break;
            }
            if (e.hash == h && e.payload_bytes == size && std::memcmp(e.bytes.data(), data, size) == 0) {
                target = base + w;
                break;
            }
        }
        if (target == base + victim_way_[set]) {
            victim_way_[set] ^= 1u;
        }
        DedupEntry& dst = dedup_[target];
        dst.hash = h;
        dst.ring_offset = ring_offset;
        dst.payload_bytes = size;
        dst.visible_after = visible_after;
        dst.epoch = epoch_;
        std::memcpy(dst.bytes.data(), data, size);
        return static_cast<uint8_t>(target);
    }

    uint32_t epoch_ = 1u;
    uint32_t staged_buffer_id_ = 0u;
    uint32_t staged_base_offset_ = 0u;
    uint32_t staged_slot_end_ = 0u;
    uint8_t pending_dedup_count_ = 0u;
    std::vector<uint8_t> staged_;
    std::array<uint8_t, kDedupSlots> pending_dedup_indices_{};
    std::array<uint8_t, kDedupSets> victim_way_{};
    std::array<DedupEntry, kDedupSlots> dedup_{};
    RingWriteCoalescerStats stats_{};
};

}  // namespace playgta6::gpu
