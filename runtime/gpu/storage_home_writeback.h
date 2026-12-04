// Writable storage views bound through a relocation home (#2419).
//
// A buffer UAV at an address WebGPU cannot bind (not a multiple of minStorageBufferOffsetAlignment)
// is bound as a storage relocation home: a copy of the range at an aligned offset of a runtime
// buffer (Device::relocate_storage_buffer). The home is filled from the guest's CPU bytes, so on its
// own a dispatch writing through it leaves the result in the home and the real buffer (an
// ExecuteIndirect argument buffer, a later reader's aligned view) never sees it, and a dispatch
// reading back what an earlier GPU writer put in the real buffer sees the CPU bytes instead.
//
// The bridge therefore copies the real range into the home right before such a dispatch and the
// home back into the real range right after it, as compute copies in stream order (the ro_pack copy
// pass: each dispatch of a compute pass is its own usage scope). This header is the planning half:
// which home bytes map to which real bytes, word-aligned for the u32 copy shader.
#pragma once

#include <cstdint>

namespace playgta6::gpu::home_writeback {

// One relocated range: the home bytes [home_offset, home_offset + size) of `home_id` copy the guest
// GPU range [va, va + size), which lives at `real_offset` of `real_id`.
struct Range {
    uint32_t home_id = 0;
    uint64_t home_offset = 0;
    uint64_t size = 0;
    uint32_t real_id = 0;
    uint64_t real_offset = 0;
};

// A word-aligned copy between the home and the real buffer (both offsets multiples of 4).
struct Copy {
    uint32_t home_id = 0;
    uint64_t home_offset = 0;
    uint32_t real_id = 0;
    uint64_t real_offset = 0;
    uint64_t bytes = 0;      // a multiple of 4
    uint64_t dropped = 0;    // view bytes outside the aligned words (unaligned head / tail), not copied
};

enum class Outcome : uint8_t {
    Copied,       // `*out` holds the copy
    Empty,        // the view does not overlap the range, or has no whole word
    Misaligned,   // home and real offsets differ modulo 4: no u32 copy can pair them
};

// Plans the copy for a writable view binding home bytes [view_offset, view_offset + view_bytes) of
// `r.home_id` (view_bytes 0: through the end of the range).
Outcome plan(const Range& r, uint64_t view_offset, uint64_t view_bytes, Copy* out);

}  // namespace playgta6::gpu::home_writeback
