// The flush half of gpu/storage_sparse_sync.h: hashes and encodes a storage relocation home whose guest
// range is not mapped in one piece from the pages its committed runs report written.
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

#include "gpu/storage_block_diff.h"
#include "gpu/storage_sparse_sync.h"
#include "guest/com_bridge.h"
#include "os/guest_window.h"
#include "os/vmem.h"

namespace playgta6::gpu::storage_sparse_sync {

// guest_memory().query in collect_extents' shape.
inline bool query_guest_region(uint64_t at, uint64_t* region_end, bool* committed) {
    const os::MemoryBasicInfo mi = guest::com::guest_memory().query(at);
    *region_end = mi.base_address + mi.region_size;
    *committed = mi.state == os::MemState::Commit;
    return mi.region_size != 0;
}

// Reads a large range committed run by committed run, holes as zero (a wide raw root window over the
// streamed geometry arena often starts in a hole). False when it is not such a range or no byte of it
// is committed: the caller reads it the plain way.
inline bool read_sparse_range(uint64_t cpu, uint64_t size, uint8_t* dst) {
    std::vector<Extent> extents;
    if (size < kMinSparseBytes || os::guest_window::in_window(cpu) ||
        !collect_extents(cpu, size, query_guest_region, &extents) || extents.empty()) {
        return false;
    }
    std::memset(dst, 0, static_cast<size_t>(size));
    for (const Extent& e : extents) {
        if (!guest::com::read_guest(cpu + e.offset, dst + e.offset, static_cast<size_t>(e.length))) {
            return false;
        }
    }
    return true;
}

// `job` is a Device::StorageHashJob (cpu, size, entry, created_epoch, ever_uploaded, last_hash, prev_blocks,
// buffer_id, offset in; read_ok, changed, hash, upload_bytes, blocks, packets_begin / packets_end out).
// False when the range is not one for this path (small, not page aligned, in the translated window, or a
// run without a view in one piece): the caller reads it whole as before.
template <typename Job>
bool flush_sparse_job(FlushState<os::WriteCursor>& state, CommandEncoder& encoder, Job& job, uint64_t flush,
                      uint64_t max_packet_bytes) {
    if (job.size < kMinSparseBytes || (job.cpu & (os::kWrittenPageSize - 1u)) != 0 ||
        os::guest_window::in_window(job.cpu)) {
        return false;
    }
    if (!collect_extents(job.cpu, job.size, query_guest_region, &state.extents)) {
        return false;
    }
    if (state.scratch.size() < job.size) {
        state.scratch.resize(static_cast<size_t>(job.size));
    }
    if (flush % FlushState<os::WriteCursor>::kForgetAfterFlushes == 0) {
        state.forget_stale(flush);
    }
    const auto view = [&](uint64_t off, uint64_t len, const auto& use) {
        const guest::com::GuestRangeView v(job.cpu + off, static_cast<size_t>(len));
        if (v.data() == nullptr) {
            return false;
        }
        use(v.data());
        return true;
    };
    const auto take = [](const uint8_t* host, uint64_t len, os::WriteCursor* cursor, std::vector<uint64_t>* pages) {
        return os::take_written_pages(host, len, cursor, pages);
    };
    const GatherResult g = gather(job.size, state.extents, !job.ever_uploaded, os::kWrittenPageSize,
                                  &state.runs_for(job.entry, job.created_epoch, flush), state.scratch.data(),
                                  &state.dirty, view, take);
    if (!g.ok) {
        return false;
    }
    job.read_ok = true;
    if (!g.full && state.dirty.empty()) {
        return true;  // no page written since the last gather: same bytes
    }
    const storage_block_diff::DirtySlotFilter filter{job.cpu, os::kWrittenPageSize, state.dirty.data(),
                                                     state.dirty.size()};
    job.packets_begin = encoder.size();
    const auto res = storage_block_diff::hash_and_encode(
        encoder, job.buffer_id, job.offset, state.scratch.data(), job.size,
        job.ever_uploaded ? &job.prev_blocks : nullptr, job.last_hash, job.ever_uploaded, g.full ? nullptr : &filter,
        max_packet_bytes, &job.blocks);
    job.packets_end = encoder.size();
    job.hash = res.root_hash;
    job.changed = res.changed;
    job.upload_bytes = res.upload_bytes;
    return true;
}

}  // namespace playgta6::gpu::storage_sparse_sync
