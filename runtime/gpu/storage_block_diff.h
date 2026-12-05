#pragma once

// Changed-block uploads of relocated storage ranges (#2419). A flush that finds a range's bytes
// changed re-sent the whole range to its home; most of a large range is usually what the previous
// upload left there. Each range keeps a hash per kBlockBytes block of its last upload, and only the
// runs of blocks whose hash changed are written (the rest of the home keeps the bytes it has, as
// for an unchanged range).

#include <cstdint>
#include <vector>

#include "gpu/cmd_encoder.h"

namespace playgta6::gpu::storage_block_diff {

inline constexpr uint64_t kBlockBytes = 4096;

// Hashes `size` bytes of `data` per kBlockBytes block (the last one partial) into `out`.
void hash_blocks(const uint8_t* data, uint64_t size, std::vector<uint64_t>* out);

// Encodes WriteBuffers to `buffer_id` at `home_offset` for the blocks of `src` whose hash in `cur`
// (hash_blocks of `src`) differs from `prev`, joined into runs and split at `max_packet_bytes`. Every
// block is written when `prev` has another block count (no previous upload). A range whose size is
// not a multiple of 4 ends with its tail zero-padded to 4, as WriteBuffer needs. Returns the data
// bytes encoded.
uint64_t encode_changed(CommandEncoder& encoder, uint32_t buffer_id, uint64_t home_offset, const uint8_t* src,
                        uint64_t size, const std::vector<uint64_t>& prev, const std::vector<uint64_t>& cur,
                        uint64_t max_packet_bytes);

}  // namespace playgta6::gpu::storage_block_diff
