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

}  // namespace playgta6::gpu::storage_block_diff
