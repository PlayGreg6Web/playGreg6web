#pragma once

// Changed-block uploads of relocated storage ranges (#2419). A flush that finds a range's bytes
// changed re-sent the whole range to its home; most of a large range is usually what the previous
// upload left there. Each range keeps one 64-bit SIMD content hash per kBlockBytes (256 B) sub-block
// (3.125% metadata, zero shadow copy). During diffing, unchanged kCoarsePageBytes (4 KiB) pages are
// skipped in one SIMD compare across their 16 sub-block hashes, while changed pages emit only the
// modified 256 B sub-blocks, coalesced across contiguous runs (including across 4 KiB page boundaries).

#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/cmd_encoder.h"

namespace playgta6::gpu::storage_block_diff {

inline constexpr uint64_t kCoarsePageBytes = 4096;
inline constexpr uint64_t kBlockBytes = 256;
inline constexpr size_t kBlocksPerCoarsePage = static_cast<size_t>(kCoarsePageBytes / kBlockBytes);

// Hashes `size` bytes of `data` per kBlockBytes (256 B) sub-block (the last one partial) into `out`
// using the SIMD-accelerated content hash.
void hash_blocks(const uint8_t* data, uint64_t size, std::vector<uint64_t>* out);

// Encodes WriteBuffers to `buffer_id` at `home_offset` for the 256 B sub-blocks of `src` whose hash
// in `cur` (hash_blocks of `src`) differs from `prev`, skipping unchanged 4 KiB coarse pages in one
// SIMD compare, coalescing adjacent changed sub-blocks into contiguous runs, and splitting runs at
// `max_packet_bytes`. Every block is written when `prev` has another block count (no previous upload).
// A range whose size is not a multiple of 4 ends with its tail zero-padded to 4, as WriteBuffer needs.
// Returns the data bytes encoded.
uint64_t encode_changed(CommandEncoder& encoder, uint32_t buffer_id, uint64_t home_offset, const uint8_t* src,
                        uint64_t size, const std::vector<uint64_t>& prev, const std::vector<uint64_t>& cur,
                        uint64_t max_packet_bytes);

}  // namespace playgta6::gpu::storage_block_diff
