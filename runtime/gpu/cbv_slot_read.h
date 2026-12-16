#pragma once

// RDNA2 SMEM (s_buffer_load_dword) constant-buffer descriptor (V#) decoding helpers for
// dynamic heap index chains and CBV-indexed descriptor lookups (#2419).
//
// On GFX10/RDNA2, scalar buffer loads read base[47:0], stride[13:0], num_records[31:0],
// oob_select[1:0], and type[1:0] == 0, while completely ignoring dst_sel, format (BUF_FMT),
// index_stride, add_tid_enable, resource_level, and reserved MUBUF bits. Routing SMEM CBV
// reads through `gfx10::classify_slot` / `plausible_buffer` falsely rejected title-authored
// raw SMEM V# descriptors with format == 0 or custom word3 fields, and `buffer_byte_size`
// under-reported `Oob::Complete` descriptors with non-zero stride.

#include <cstdint>

#include "gpu/gfx10_descriptors.h"

namespace playgta6::gpu::cbv_slot_read {

// Decodes a 4-dword (16-byte) RDNA2 V# descriptor for scalar buffer loads (`s_buffer_load_*`).
// Returns false for zero slots, non-buffer descriptors (image T# / BVH where type != 0),
// zero base addresses, or disabled-OOB descriptors with num_records == 0.
// On success sets `*gpu_va` to the 48-bit buffer base and `*byte_size` to the byte bound
// (`0` means unbounded, e.g. `Oob::NumRecords0` with `num_records != 0`).
inline bool decode_smem_buffer_va_and_size(const uint32_t words[gfx10::kBufferDwords],
                                           uint64_t* gpu_va,
                                           uint64_t* byte_size) noexcept {
    if (words == nullptr || gpu_va == nullptr || byte_size == nullptr) {
        return false;
    }
    if ((words[0] | words[1] | words[2] | words[3]) == 0u) {
        return false;
    }
    // Buffer V# has SQ_BUF_RSRC_WORD3[31:30] == 0; image T# (type 8..15) and BVH (type 8)
    // have bit 31 set, so checking (words[3] >> 30) != 0 rejects all non-buffer descriptors.
    if ((words[3] >> 30) != 0u) {
        return false;
    }
    const gfx10::BufferResource b = gfx10::decode_buffer(words);
    if (b.base == 0 || (b.oob_select == gfx10::Oob::NumRecords0 && b.num_records == 0u)) {
        return false;
    }
    *gpu_va = b.base;
    if (b.oob_select == gfx10::Oob::NumRecords0) {
        *byte_size = 0ull;
    } else if (b.stride != 0u) {
        *byte_size = uint64_t{b.num_records} * uint64_t{b.stride};
    } else {
        *byte_size = uint64_t{b.num_records};
    }
    return true;
}

}  // namespace playgta6::gpu::cbv_slot_read
