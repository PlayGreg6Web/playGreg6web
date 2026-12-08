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

// Result of single-pass block + root hashing (`hash_blocks_and_root`).
struct HashResult {
    uint64_t root_hash = 0;
    bool changed = false;
};

// Result of combined single-pass hash + changed-block encoding (`hash_and_encode`).
struct DiffEncodeResult {
    uint64_t root_hash = 0;
    uint64_t upload_bytes = 0;
    bool changed = false;
};

// Optional sorted list of dirty fixed-size slot byte offsets relative to `base_va`
// (as produced by `os::guest_window::MarkPass::take(base_va, size, &offsets)`).
// `slot_bytes` must be a non-zero power of two (e.g. 64 KiB). Each `offsets[i]` marks
// `[offsets[i], min(size, offsets[i] + slot_bytes - ((base_va + offsets[i]) & (slot_bytes - 1))))`
// as possibly modified; clean slots outside this set preserve their previous block hashes.
struct DirtySlotFilter {
    uint64_t base_va = 0;
    uint64_t slot_bytes = 0;
    const uint64_t* offsets = nullptr;
    size_t count = 0;
};

// Hashes `size` bytes of `data` per kBlockBytes (256 B) sub-block (the last one partial) into `out`
// using the SIMD-accelerated content hash.
void hash_blocks(const uint8_t* data, uint64_t size, std::vector<uint64_t>* out);

// Single-pass block + root hash for a newly created range. When `size <= kBlockBytes`, clears
// `*out_blocks` (avoiding single-element heap allocations) and returns `content_hash_simd(data, size)`.
// When `size > kBlockBytes`, populates `*out_blocks` in one pass and returns the root hash over
// `*out_blocks` (`content_hash_simd(out_blocks->data(), out_blocks->size() * sizeof(uint64_t))`).
uint64_t hash_blocks_and_root(const uint8_t* data, uint64_t size, std::vector<uint64_t>* out_blocks);

// Single-pass change-detecting block + root hash against `prev_blocks` / `prev_hash`.
// - When `size <= kBlockBytes`: hashes `data` once, clears `*out_blocks`, and reports
//   `changed = !ever_uploaded || root_hash != prev_hash`.
// - When `size > kBlockBytes` and `ever_uploaded` with matching `prev_blocks->size()`: compares
//   hashed blocks inline against `*prev_blocks`. When `dirty_slots` is provided with a valid
//   power-of-two `slot_bytes`, hashes ONLY the 256 B sub-blocks overlapping dirty slots and skips
//   clean slots. If no hashed block differs, performs zero allocations for `*out_blocks` and
//   returns `{prev_hash, false}`. Otherwise materializes `*out_blocks` and returns `{root_hash, true}`.
// - Otherwise (first upload or block-count mismatch): hashes all blocks in one pass and returns
//   `{root_hash, !ever_uploaded || root_hash != prev_hash}`.
HashResult hash_blocks_and_root(const uint8_t* data,
                                uint64_t size,
                                const std::vector<uint64_t>* prev_blocks,
                                uint64_t prev_hash,
                                bool ever_uploaded,
                                const DirtySlotFilter* dirty_slots,
                                std::vector<uint64_t>* out_blocks);

// Encodes WriteBuffers to `buffer_id` at `home_offset` for the 256 B sub-blocks of `src` whose hash
// in `cur` (hash_blocks of `src`) differs from `prev`, skipping unchanged 4 KiB coarse pages in one
// SIMD compare, coalescing adjacent changed sub-blocks into contiguous runs, and splitting runs at
// `max_packet_bytes`. Every block is written when `prev` has another block count (no previous upload).
// A range whose size is not a multiple of 4 ends with its tail zero-padded to 4, as WriteBuffer needs.
// Returns the data bytes encoded.
uint64_t encode_changed(CommandEncoder& encoder, uint32_t buffer_id, uint64_t home_offset, const uint8_t* src,
                        uint64_t size, const std::vector<uint64_t>& prev, const std::vector<uint64_t>& cur,
                        uint64_t max_packet_bytes);

// Single-pass `hash_blocks_and_root` followed by `encode_changed` when `changed` is true.
// `out_blocks` must not alias `prev_blocks`.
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
                                 std::vector<uint64_t>* out_blocks);

}  // namespace playgta6::gpu::storage_block_diff
