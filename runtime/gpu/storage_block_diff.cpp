#include "gpu/storage_block_diff.h"

#include <algorithm>
#include <cstring>

#include "gpu/upload_diff_helpers.h"

namespace playgta6::gpu::storage_block_diff {

namespace {

// Writes [begin, end) of `src`; `end == size` with size % 4 != 0 pads the tail to 4.
// When the final body chunk plus 4-byte padded tail fits within both `max_packet_bytes` and
// `kMaxMergedWriteBytes`, coalesces them into a single WriteBuffer packet without crossing
// caller packet boundaries.
uint64_t write_run(CommandEncoder& encoder, uint32_t buffer_id, uint64_t home_offset, const uint8_t* src,
                   uint64_t size, uint64_t begin, uint64_t end, uint64_t max_packet_bytes) {
    const uint64_t body_end = end == size ? end & ~uint64_t{3} : end;
    const bool has_tail = body_end < end;
    const uint64_t merge_cap = std::min<uint64_t>(max_packet_bytes, CommandEncoder::kMaxMergedWriteBytes);
    bool merge_tail = false;
    for (uint64_t off = begin; off < body_end; off += max_packet_bytes) {
        const uint64_t n = std::min(max_packet_bytes, body_end - off);
        if (has_tail && off + n == body_end && n + 4u <= merge_cap) {
            encoder.break_merge();
            encoder.write_buffer_merging(buffer_id, static_cast<uint32_t>(home_offset + off), src + off,
                                         static_cast<uint32_t>(n));
            merge_tail = true;
        } else {
            encoder.write_buffer(buffer_id, static_cast<uint32_t>(home_offset + off), src + off,
                                 static_cast<uint32_t>(n));
        }
    }
    if (has_tail) {
        uint8_t tail[4] = {0, 0, 0, 0};
        std::memcpy(tail, src + body_end, static_cast<size_t>(end - body_end));
        if (merge_tail) {
            encoder.write_buffer_merging(buffer_id, static_cast<uint32_t>(home_offset + body_end), tail, sizeof(tail));
            encoder.break_merge();
        } else {
            encoder.write_buffer(buffer_id, static_cast<uint32_t>(home_offset + body_end), tail, sizeof(tail));
        }
        return body_end - begin + sizeof(tail);
    }
    return end - begin;
}

inline uint64_t root_hash_of(const std::vector<uint64_t>& blocks) noexcept {
    return blocks.empty() ? 0u : upload_diff::content_hash_simd(blocks.data(), blocks.size() * sizeof(uint64_t));
}

inline bool is_power_of_two(uint64_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

}  // namespace

void hash_blocks(const uint8_t* data, uint64_t size, std::vector<uint64_t>* out) {
    if (out == nullptr) {
        return;
    }
    if (size == 0 || data == nullptr) {
        out->clear();
        return;
    }
    const size_t blocks = static_cast<size_t>((size + kBlockBytes - 1) / kBlockBytes);
    out->resize(blocks);
    for (size_t b = 0; b < blocks; ++b) {
        const uint64_t off = uint64_t{b} * kBlockBytes;
        const size_t len = static_cast<size_t>(std::min(kBlockBytes, size - off));
        (*out)[b] = upload_diff::content_hash_simd(data + off, len);
    }
}

uint64_t hash_blocks_and_root(const uint8_t* data, uint64_t size, std::vector<uint64_t>* out_blocks) {
    return hash_blocks_and_root(data, size, nullptr, 0u, false, nullptr, out_blocks).root_hash;
}

HashResult hash_blocks_and_root(const uint8_t* data,
                                uint64_t size,
                                const std::vector<uint64_t>* prev_blocks,
                                uint64_t prev_hash,
                                bool ever_uploaded,
                                const DirtySlotFilter* dirty_slots,
                                std::vector<uint64_t>* out_blocks) {
    if (size == 0 || data == nullptr) {
        if (out_blocks != nullptr) {
            out_blocks->clear();
        }
        return HashResult{0u, false};
    }
    if (size <= kBlockBytes) {
        if (out_blocks != nullptr) {
            out_blocks->clear();
        }
        const uint64_t h = upload_diff::content_hash_simd(data, static_cast<size_t>(size));
        return HashResult{h, !ever_uploaded || h != prev_hash};
    }

    const size_t expected_blocks = static_cast<size_t>((size + kBlockBytes - 1) / kBlockBytes);
    std::vector<uint64_t> local_blocks;
    std::vector<uint64_t>* dst = out_blocks != nullptr ? out_blocks : &local_blocks;

    if (!ever_uploaded || prev_blocks == nullptr || prev_blocks->size() != expected_blocks) {
        hash_blocks(data, size, dst);
        const uint64_t root = root_hash_of(*dst);
        return HashResult{root, !ever_uploaded || root != prev_hash};
    }

    const bool use_dirty_filter =
        dirty_slots != nullptr && is_power_of_two(dirty_slots->slot_bytes) &&
        (dirty_slots->count == 0 || dirty_slots->offsets != nullptr);

    bool changed = false;
    if (use_dirty_filter) {
        const uint64_t slot_bytes = dirty_slots->slot_bytes;
        const uint64_t slot_mask = slot_bytes - 1u;
        size_t next_block = 0;
        bool sorted = true;
        uint64_t prev_dirty_lo = 0;
        for (size_t s = 0; s < dirty_slots->count; ++s) {
            const uint64_t dirty_lo = dirty_slots->offsets[s];
            if (s > 0 && dirty_lo < prev_dirty_lo) {
                sorted = false;
            }
            prev_dirty_lo = dirty_lo;
            if (dirty_lo >= size) {
                continue;
            }
            const uint64_t slot_rem = slot_bytes - ((dirty_slots->base_va + dirty_lo) & slot_mask);
            const uint64_t dirty_hi = dirty_lo + std::min<uint64_t>(size - dirty_lo, slot_rem);
            if (dirty_hi <= dirty_lo) {
                continue;
            }
            size_t b = static_cast<size_t>(dirty_lo / kBlockBytes);
            const size_t end_b =
                std::min<size_t>(expected_blocks, static_cast<size_t>((dirty_hi + kBlockBytes - 1u) / kBlockBytes));
            if (sorted && b < next_block) {
                b = next_block;
            }
            for (; b < end_b; ++b) {
                const uint64_t off = uint64_t{b} * kBlockBytes;
                const size_t len = static_cast<size_t>(std::min(kBlockBytes, size - off));
                const uint64_t h = upload_diff::content_hash_simd(data + off, len);
                if (!changed) {
                    if (h != (*prev_blocks)[b]) {
                        changed = true;
                        if (dst != prev_blocks) {
                            *dst = *prev_blocks;
                        }
                        (*dst)[b] = h;
                    }
                } else {
                    (*dst)[b] = h;
                }
            }
            if (end_b > next_block) {
                next_block = end_b;
            }
        }
    } else {
        for (size_t b = 0; b < expected_blocks; ++b) {
            const uint64_t off = uint64_t{b} * kBlockBytes;
            const size_t len = static_cast<size_t>(std::min(kBlockBytes, size - off));
            const uint64_t h = upload_diff::content_hash_simd(data + off, len);
            if (!changed) {
                if (h != (*prev_blocks)[b]) {
                    changed = true;
                    if (dst != prev_blocks) {
                        dst->resize(expected_blocks);
                        if (b > 0) {
                            std::memcpy(dst->data(), prev_blocks->data(), b * sizeof(uint64_t));
                        }
                    }
                    (*dst)[b] = h;
                }
            } else {
                (*dst)[b] = h;
            }
        }
    }

    if (!changed) {
        const uint64_t root = prev_hash != 0u ? prev_hash : root_hash_of(*prev_blocks);
        return HashResult{root, false};
    }
    return HashResult{root_hash_of(*dst), true};
}

uint64_t encode_changed(CommandEncoder& encoder, uint32_t buffer_id, uint64_t home_offset, const uint8_t* src,
                        uint64_t size, const std::vector<uint64_t>& prev, const std::vector<uint64_t>& cur,
                        uint64_t max_packet_bytes) {
    if (size == 0 || src == nullptr || max_packet_bytes < 4) {
        return 0;
    }
    max_packet_bytes &= ~uint64_t{3};
    const size_t expected_blocks = static_cast<size_t>((size + kBlockBytes - 1) / kBlockBytes);
    if (prev.size() != cur.size() || cur.size() != expected_blocks) {
        return write_run(encoder, buffer_id, home_offset, src, size, 0, size, max_packet_bytes);
    }

    uint64_t written = 0;
    bool run_open = false;
    size_t run_begin = 0;
    size_t run_end = 0;

    auto flush_run = [&]() {
        if (!run_open) {
            return;
        }
        const uint64_t begin = uint64_t{run_begin} * kBlockBytes;
        const uint64_t end = std::min(size, uint64_t{run_end} * kBlockBytes);
        written += write_run(encoder, buffer_id, home_offset, src, size, begin, end, max_packet_bytes);
        run_open = false;
    };

    const size_t total_blocks = cur.size();
    size_t b = 0;
    while (b < total_blocks) {
        const size_t page_end = std::min(total_blocks, b + kBlocksPerCoarsePage);
        const size_t page_blocks = page_end - b;
        // Level 1 (4 KiB coarse fast-skip): skip an unchanged 4 KiB page (16 x 256 B = 128 B of
        // hashes) in one SIMD compare.
        if (page_blocks == kBlocksPerCoarsePage &&
            upload_diff::same_bytes_simd(reinterpret_cast<const uint8_t*>(prev.data() + b),
                                         reinterpret_cast<const uint8_t*>(cur.data() + b),
                                         kBlocksPerCoarsePage * sizeof(uint64_t))) {
            flush_run();
            b = page_end;
            continue;
        }
        // Level 2 (256 B sub-block diff): coalesce strictly contiguous dirty sub-blocks (including
        // across 4 KiB coarse page boundaries) into WriteBuffer runs. Clean sub-blocks are never
        // bridged because relocated storage homes can also receive GPU UAV writes.
        for (size_t i = b; i < page_end; ++i) {
            if (prev[i] != cur[i]) {
                if (!run_open) {
                    run_begin = i;
                    run_end = i + 1;
                    run_open = true;
                } else {
                    run_end = i + 1;
                }
            } else {
                flush_run();
            }
        }
        b = page_end;
    }
    flush_run();
    return written;
}

DiffEncodeResult hash_and_encode(CommandEncoder& encoder,
                                 uint32_t buffer_id,
                                 uint64_t home_offset,
                                 const uint8_t* src,
                                 uint64_t size,
                                 const std::vector<uint64_t>* prev_blocks,
                                 uint64_t prev_hash,
                                 bool ever_uploaded,
                                 const DirtySlotFilter* dirty_slots,
                                 uint64_t max_packet_bytes,
                                 std::vector<uint64_t>* out_blocks) {
    const HashResult h = hash_blocks_and_root(src, size, prev_blocks, prev_hash, ever_uploaded, dirty_slots, out_blocks);
    if (!h.changed) {
        return DiffEncodeResult{h.root_hash, 0u, false};
    }
    static const std::vector<uint64_t> kEmpty;
    const bool valid_prev = ever_uploaded && prev_blocks != nullptr && prev_blocks != out_blocks;
    const std::vector<uint64_t>& prev_ref = valid_prev ? *prev_blocks : kEmpty;
    const std::vector<uint64_t>& cur_ref = out_blocks != nullptr ? *out_blocks : kEmpty;
    const uint64_t uploaded =
        encode_changed(encoder, buffer_id, home_offset, src, size, prev_ref, cur_ref, max_packet_bytes);
    return DiffEncodeResult{h.root_hash, uploaded, true};
}

}  // namespace playgta6::gpu::storage_block_diff
