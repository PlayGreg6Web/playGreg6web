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
#include <span>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/ro_pack_bridge.h"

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

// Writes `header_bytes` at `hdr_off` and `CopyPassParams` at `params_off` as one contiguous
// WriteBuffer packet when they occupy adjacent 256-byte ring slots (zero heap alloc for <= 256 B).
inline void write_merged_header_and_params(CommandEncoder& encoder,
                                           uint32_t params_ring_id,
                                           uint32_t hdr_off,
                                           const uint32_t* chunk_src,
                                           uint32_t chunk_bytes,
                                           uint32_t params_off,
                                           const ro_pack::CopyPassParams& params) {
    const size_t rel = static_cast<size_t>(params_off - hdr_off);
    const size_t total = rel + sizeof(params);
    if (total <= 512u) {
        uint8_t stack_buf[512] = {};
        std::memcpy(stack_buf, chunk_src, chunk_bytes);
        std::memcpy(stack_buf + rel, &params, sizeof(params));
        encoder.write_buffer(params_ring_id, hdr_off, stack_buf, static_cast<uint32_t>(total));
        return;
    }
    std::vector<uint8_t> buf(total, 0u);
    std::memcpy(buf.data(), chunk_src, chunk_bytes);
    std::memcpy(buf.data() + rel, &params, sizeof(params));
    encoder.write_buffer(params_ring_id, hdr_off, buf.data(), static_cast<uint32_t>(total));
}

// Coalesced + deduped variant of ro_pack::emit_gpu_ordered_header_copy (#2419).
//   - Non-skippable (`skippable_segment == false`): routes header words (and CopyPassParams when
//     !copy_as_packet) through `coalescer` with `defer_flush = true`, so identical <= 256 B headers
//     deduplicate across the ring lap and distinct adjacent writes merge into one WriteBuffer.
//   - Skippable (`skippable_segment == true`, inside a ro_pack_reuse segment): caller must have
//     flushed `coalescer` before segment_begin. Performs read-only dedup lookup against already-
//     flushed unconditional writes without inserting skippable offsets (so Send::None / Send::Part
//     skipping can never poison later callers) and keeps [segment_begin, header_end) self-contained,
//     merging adjacent header + CopyPassParams into one WriteBuffer when !copy_as_packet.
template <typename Alloc>
bool emit_coalesced_header_copy(CommandEncoder& encoder,
                                RingWriteCoalescer& coalescer,
                                bool skippable_segment,
                                uint32_t copy_pipeline_id,
                                uint32_t copy_bind_group_id,
                                uint32_t params_ring_id,
                                uint32_t ring_capacity_bytes,
                                Alloc&& alloc_ring,
                                uint32_t dst_buffer_id,
                                uint64_t dst_byte_offset,
                                std::span<const uint32_t> header_words,
                                uint32_t min_zero_words) {
    if (dst_buffer_id == 0u || dst_byte_offset > uint64_t{UINT32_MAX}) {
        return false;
    }
    static constexpr uint32_t kZeroWords[16] = {};
    const uint32_t* src_words = header_words.data();
    uint32_t total_words = static_cast<uint32_t>(header_words.size());
    if (src_words == nullptr || total_words == 0u) {
        src_words = kZeroWords;
        total_words = std::min<uint32_t>(std::max<uint32_t>(min_zero_words, 4u), 16u);
    }
    if (copy_pipeline_id == 0u || copy_bind_group_id == 0u || params_ring_id == 0u ||
        ring_capacity_bytes < 2u * ro_pack::kSliceAlignBytes) {
        encoder.write_buffer(dst_buffer_id, static_cast<uint32_t>(dst_byte_offset), src_words,
                             total_words * static_cast<uint32_t>(sizeof(uint32_t)));
        return false;
    }
    const uint32_t max_chunk_bytes =
        (ring_capacity_bytes - ro_pack::kSliceAlignBytes) & ~(ro_pack::kSliceAlignBytes - 1u);
    const uint32_t max_chunk_words = std::max<uint32_t>(max_chunk_bytes / 4u, 1u);
    uint32_t word_pos = 0u;
    bool dispatched = false;
    while (word_pos < total_words) {
        const uint32_t chunk_words = std::min<uint32_t>(total_words - word_pos, max_chunk_words);
        const uint32_t chunk_bytes = chunk_words * static_cast<uint32_t>(sizeof(uint32_t));
        const uint32_t* chunk_src = src_words + word_pos;

        if (!skippable_segment) {
            uint32_t hdr_off = coalescer.upload(encoder, params_ring_id, chunk_src, chunk_bytes, alloc_ring,
                                                /*defer_flush=*/true);
            ro_pack::CopyOp op{};
            op.src_buffer_id = params_ring_id;
            op.dst_buffer_id = dst_buffer_id;
            op.src_byte_offset = hdr_off;
            op.dst_byte_offset = dst_byte_offset + static_cast<uint64_t>(word_pos) * 4ull;
            op.word_offset = word_pos;
            op.word_len = chunk_words;
            if (ro_pack::copy_as_packet(op)) {
                ro_pack::emit_copy_buffer(encoder, op);
            } else {
                const uint64_t wraps_before = coalescer.stats().ring_wraps;
                ro_pack::CopyPassParams params = ro_pack::copy_pass_params(op);
                uint32_t params_off =
                    coalescer.upload(encoder, params_ring_id, &params, static_cast<uint32_t>(sizeof(params)),
                                     alloc_ring, /*defer_flush=*/true);
                if (coalescer.stats().ring_wraps != wraps_before) {
                    hdr_off = coalescer.upload(encoder, params_ring_id, chunk_src, chunk_bytes, alloc_ring,
                                               /*defer_flush=*/true);
                    op.src_byte_offset = hdr_off;
                    params = ro_pack::copy_pass_params(op);
                    params_off = coalescer.upload(encoder, params_ring_id, &params,
                                                  static_cast<uint32_t>(sizeof(params)), alloc_ring,
                                                  /*defer_flush=*/true);
                }
                ro_pack::emit_copy_dispatch(encoder, copy_pipeline_id, copy_bind_group_id, params_ring_id, params_off,
                                            op, /*write_params=*/false);
                dispatched = true;
            }
            word_pos += chunk_words;
            continue;
        }

        // Skippable ro_pack_reuse segment: read-only lookup against unconditional writes flushed
        // before segment_begin; never insert into coalescer or leave staged bytes past header_end.
        uint32_t hdr_off = 0u;
        size_t hdr_vis = 0u;
        bool hdr_hit = coalescer.lookup(chunk_src, chunk_bytes, &hdr_off, &hdr_vis) &&
                       hdr_vis != RingWriteCoalescer::kPendingVisible;
        if (hdr_hit) {
            coalescer.note_dedup_hit();
        } else {
            hdr_off = alloc_ring(chunk_bytes);
        }
        ro_pack::CopyOp op{};
        op.src_buffer_id = params_ring_id;
        op.dst_buffer_id = dst_buffer_id;
        op.src_byte_offset = hdr_off;
        op.dst_byte_offset = dst_byte_offset + static_cast<uint64_t>(word_pos) * 4ull;
        op.word_offset = word_pos;
        op.word_len = chunk_words;
        if (ro_pack::copy_as_packet(op)) {
            if (!hdr_hit) {
                encoder.write_buffer(params_ring_id, hdr_off, chunk_src, chunk_bytes);
            }
            ro_pack::emit_copy_buffer(encoder, op);
        } else {
            ro_pack::CopyPassParams params = ro_pack::copy_pass_params(op);
            uint32_t params_off = 0u;
            size_t params_vis = 0u;
            const bool params_hit =
                coalescer.lookup(&params, static_cast<uint32_t>(sizeof(params)), &params_off, &params_vis) &&
                params_vis != RingWriteCoalescer::kPendingVisible;
            if (params_hit) {
                coalescer.note_dedup_hit();
                if (!hdr_hit) {
                    encoder.write_buffer(params_ring_id, hdr_off, chunk_src, chunk_bytes);
                }
                ro_pack::emit_copy_dispatch(encoder, copy_pipeline_id, copy_bind_group_id, params_ring_id, params_off,
                                            op, /*write_params=*/false);
            } else {
                const uint64_t wraps_before = coalescer.stats().ring_wraps;
                params_off = alloc_ring(static_cast<uint32_t>(sizeof(params)));
                if (hdr_hit && coalescer.stats().ring_wraps != wraps_before) {
                    // Wrap while allocating params_off invalidated prior-lap hdr_off; allocate a fresh
                    // slot in the new lap so hdr_off and params_off cannot alias.
                    hdr_hit = false;
                    hdr_off = alloc_ring(chunk_bytes);
                    op.src_byte_offset = hdr_off;
                    params = ro_pack::copy_pass_params(op);
                }
                const uint32_t aligned_hdr = RingWriteCoalescer::align_up_slot(chunk_bytes);
                if (!hdr_hit && params_off >= hdr_off && params_off - hdr_off == aligned_hdr &&
                    static_cast<size_t>(params_off - hdr_off) + sizeof(params) <= RingWriteCoalescer::kMaxStagedBytes) {
                    write_merged_header_and_params(encoder, params_ring_id, hdr_off, chunk_src, chunk_bytes, params_off,
                                                   params);
                    ro_pack::emit_copy_dispatch(encoder, copy_pipeline_id, copy_bind_group_id, params_ring_id,
                                                params_off, op, /*write_params=*/false);
                } else {
                    if (!hdr_hit) {
                        encoder.write_buffer(params_ring_id, hdr_off, chunk_src, chunk_bytes);
                    }
                    ro_pack::emit_copy_dispatch(encoder, copy_pipeline_id, copy_bind_group_id, params_ring_id,
                                                params_off, op, /*write_params=*/true);
                }
            }
            dispatched = true;
        }
        word_pos += chunk_words;
    }
    return dispatched;
}

}  // namespace playgta6::gpu
