// Write-tracked sync of a relocated storage range that is not mapped in one piece (ROADMAP N2).
//
// A storage relocation home (Device::relocate_storage_buffer) is kept equal to its guest range by the
// flush: a range mapped in one piece is write tracked (os::take_written_pages) and only re-hashed when a
// page of it was written. A range over a sparse reservation (committed runs with reserved holes, as the
// title's streamed geometry arena) has no single host view, so it used to be read and hashed whole at
// every flush. For the wide raw root windows (gpu/root_descriptor_reloc.h, tens of MiB) that is most
// of a frame.
//
// Here each committed run of such a range keeps its own write cursor. A flush reads only the pages the
// tracking reports written (whole runs while a cursor is not primed) into a scratch copy of the range,
// and hands their offsets to the block diff as its dirty-slot filter. A change of the run layout (pages
// committed or decommitted) refreshes the whole range, holes as zero, like a first upload.
#pragma once

#include <algorithm>
#include <iterator>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace playgta6::gpu::storage_sparse_sync {

// Ranges at least this large take the sparse path when they are not mapped in one piece.
inline constexpr uint64_t kMinSparseBytes = uint64_t{4} << 20;

// A committed run of the range: [offset, offset + length) relative to the range start.
struct Extent {
    uint64_t offset = 0;
    uint64_t length = 0;
};

template <typename Cursor>
struct Run {
    uint64_t offset = 0;
    uint64_t length = 0;
    Cursor cursor{};
    bool primed = false;
};

// The committed runs of [start, start + size): `query(addr, &region_end, &committed)` describes the
// region holding addr (region_end > addr). False when a query fails.
template <typename Query>
bool collect_extents(uint64_t start, uint64_t size, Query&& query, std::vector<Extent>* out) {
    out->clear();
    const uint64_t end = start + size;
    for (uint64_t at = start; at < end;) {
        uint64_t region_end = 0;
        bool committed = false;
        if (!query(at, &region_end, &committed) || region_end <= at) {
            return false;
        }
        const uint64_t run_end = std::min(end, region_end);
        if (committed) {
            if (!out->empty() && out->back().offset + out->back().length == at - start) {
                out->back().length += run_end - at;  // adjacent committed regions are one run
            } else {
                out->push_back(Extent{at - start, run_end - at});
            }
        }
        at = run_end;
    }
    return true;
}

template <typename Cursor>
bool same_layout(const std::vector<Run<Cursor>>& runs, const std::vector<Extent>& extents) {
    if (runs.size() != extents.size()) {
        return false;
    }
    for (size_t i = 0; i < runs.size(); ++i) {
        if (runs[i].offset != extents[i].offset || runs[i].length != extents[i].length) {
            return false;
        }
    }
    return true;
}

struct GatherResult {
    bool ok = false;    // false: a run had no host view (the caller reads the range the old way)
    bool full = false;  // the whole range is in `scratch` (first upload or new layout): diff every block
};

// Fills `scratch` (at least `size` bytes) with the bytes of the range that may have changed since the
// previous gather, and `dirty` with the offsets of those pages (page_bytes each, relative to the range
// start; the range start is page aligned). `view(offset, length, use)` calls use(host bytes of the run)
// while they stay mapped, false when the run is not mapped in one piece; `take(host, length, &cursor,
// &pages)` reports the pages written since the cursor (offsets relative to host) and re-arms it, false
// when it cannot tell.
template <typename Cursor, typename View, typename Take>
GatherResult gather(uint64_t size, const std::vector<Extent>& extents, bool force_full, uint64_t page_bytes,
                    std::vector<Run<Cursor>>* runs, uint8_t* scratch, std::vector<uint64_t>* dirty, View&& view,
                    Take&& take) {
    GatherResult result{};
    dirty->clear();
    const bool full = force_full || !same_layout(*runs, extents);
    if (full) {
        runs->clear();
        for (const Extent& e : extents) {
            runs->push_back(Run<Cursor>{e.offset, e.length, Cursor{}, false});
        }
        std::memset(scratch, 0, static_cast<size_t>(size));  // holes read as zero
    }
    std::vector<uint64_t> pages;
    for (Run<Cursor>& run : *runs) {
        const bool viewed = view(run.offset, run.length, [&](const uint8_t* host) {
            // Take before reading: a write racing the copy is reported by the next take.
            pages.clear();
            const bool tracked = take(host, run.length, &run.cursor, &pages);
            const bool whole = full || !tracked || !run.primed;
            run.primed = tracked;
            if (whole) {
                std::memcpy(scratch + run.offset, host, static_cast<size_t>(run.length));
                if (!full) {
                    for (uint64_t at = 0; at < run.length; at += page_bytes) {
                        dirty->push_back(run.offset + at);
                    }
                }
                return;
            }
            for (const uint64_t page : pages) {
                if (page >= run.length) {
                    continue;
                }
                const uint64_t n = std::min(page_bytes, run.length - page);
                std::memcpy(scratch + run.offset + page, host + page, static_cast<size_t>(n));
                dirty->push_back(run.offset + page);
            }
        });
        if (!viewed) {
            runs->clear();  // the next gather starts over
            return result;
        }
    }
    std::sort(dirty->begin(), dirty->end());
    result.ok = true;
    result.full = full;
    return result;
}

// The flush's state for ranges not mapped in one piece (under the device's flush mutex): the scratch of a
// range read whole, and per sparse-tracked range (keyed by its entry and the entry's creation epoch) its
// runs. An entry not visited for kForgetAfterFlushes flushes is dropped (evicted ranges).
template <typename Cursor>
struct FlushState {
    static constexpr uint64_t kForgetAfterFlushes = 256;
    struct Tracked {
        uint64_t epoch = 0;
        uint64_t last_flush = 0;
        std::vector<Run<Cursor>> runs;
    };
    std::vector<uint8_t> unmapped_bytes;  // a range read whole (not sparse tracked)
    std::vector<uint8_t> scratch;         // a sparse range's bytes (only its changed pages are current)
    std::vector<Extent> extents;
    std::vector<uint64_t> dirty;
    std::unordered_map<const void*, Tracked> tracked;

    // The runs of entry `key` (created at `epoch`), empty for an entry not seen before.
    std::vector<Run<Cursor>>& runs_for(const void* key, uint64_t epoch, uint64_t flush) {
        Tracked& t = tracked[key];
        if (t.epoch != epoch) {
            t.runs.clear();
            t.epoch = epoch;
        }
        t.last_flush = flush;
        return t.runs;
    }
    void forget_stale(uint64_t flush) {
        for (auto it = tracked.begin(); it != tracked.end();) {
            it = it->second.last_flush + kForgetAfterFlushes < flush ? tracked.erase(it) : std::next(it);
        }
    }
};

}  // namespace playgta6::gpu::storage_sparse_sync
