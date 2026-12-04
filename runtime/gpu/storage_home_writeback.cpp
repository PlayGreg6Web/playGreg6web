#include "gpu/storage_home_writeback.h"

#include <algorithm>

namespace playgta6::gpu::home_writeback {

Outcome plan(const Range& r, uint64_t view_offset, uint64_t view_bytes, Copy* out) {
    const uint64_t range_end = r.home_offset + r.size;
    const uint64_t view_end = view_bytes != 0 ? view_offset + view_bytes : range_end;
    const uint64_t start = std::max(view_offset, r.home_offset);
    const uint64_t end = std::min(view_end, range_end);
    if (r.home_id == 0 || r.real_id == 0 || r.size == 0 || start >= end) {
        return Outcome::Empty;
    }
    const uint64_t real_start = r.real_offset + (start - r.home_offset);
    if ((start & 3u) != (real_start & 3u)) {
        return Outcome::Misaligned;
    }
    // Whole u32 words only: a partial word would carry home bytes the view does not cover over the
    // real buffer's (written by someone else in between).
    const uint64_t head = (4u - (start & 3u)) & 3u;
    const uint64_t first = start + head;
    const uint64_t last = end & ~uint64_t{3};
    if (first >= last) {
        return Outcome::Empty;
    }
    out->home_id = r.home_id;
    out->home_offset = first;
    out->real_id = r.real_id;
    out->real_offset = real_start + head;
    out->bytes = last - first;
    out->dropped = (end - start) - out->bytes;
    return Outcome::Copied;
}

}  // namespace playgta6::gpu::home_writeback
