#include "gpu/storage_sparse_sync.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <map>
#include <vector>

using namespace playgta6::gpu::storage_sparse_sync;

namespace {

constexpr uint64_t kPage = 4096;

// A synthetic reservation: committed runs (offset -> bytes) with a per-run list of pages written since
// the last take; everything else is reserved.
struct FakeMemory {
    uint64_t base = 0x10000000;
    uint64_t size = 0;
    std::map<uint64_t, std::vector<uint8_t>> runs;  // offset -> bytes
    std::map<uint64_t, std::vector<uint64_t>> written;
    bool tracking = true;

    bool query(uint64_t at, uint64_t* region_end, bool* committed) const {
        const uint64_t off = at - base;
        for (const auto& [o, bytes] : runs) {
            if (off >= o && off < o + bytes.size()) {
                *region_end = base + o + bytes.size();
                *committed = true;
                return true;
            }
            if (o > off) {
                *region_end = base + o;
                *committed = false;
                return true;
            }
        }
        *region_end = base + size;
        *committed = false;
        return true;
    }
    void write(uint64_t off, uint8_t value) {
        for (auto& [o, bytes] : runs) {
            if (off >= o && off < o + bytes.size()) {
                bytes[off - o] = value;
                const uint64_t page = (off - o) / kPage * kPage;
                written[o].push_back(page);
                return;
            }
        }
        assert(false && "write outside a committed run");
    }
};

struct Cursor {
    int takes = 0;
};

GatherResult run_gather(FakeMemory& mem, std::vector<Run<Cursor>>* runs, bool force_full, std::vector<uint8_t>* scratch,
                        std::vector<uint64_t>* dirty) {
    std::vector<Extent> extents;
    const bool ok = collect_extents(
        mem.base, mem.size, [&](uint64_t at, uint64_t* end, bool* committed) { return mem.query(at, end, committed); },
        &extents);
    assert(ok);
    const auto view = [&](uint64_t off, uint64_t len, const auto& use) {
        const auto it = mem.runs.find(off);
        if (it == mem.runs.end() || it->second.size() != len) {
            return false;
        }
        use(it->second.data());
        return true;
    };
    const auto take = [&](const uint8_t* host, uint64_t, Cursor* cursor, std::vector<uint64_t>* pages) {
        ++cursor->takes;
        for (auto& [o, bytes] : mem.runs) {
            if (bytes.data() == host) {
                *pages = mem.written[o];
                mem.written[o].clear();
            }
        }
        return mem.tracking;
    };
    return gather(mem.size, extents, force_full, kPage, runs, scratch->data(), dirty, view, take);
}

void test_collect_extents_merges_adjacent_committed_regions() {
    FakeMemory mem;
    mem.size = 16 * kPage;
    mem.runs[0] = std::vector<uint8_t>(2 * kPage, 1);
    mem.runs[2 * kPage] = std::vector<uint8_t>(kPage, 2);  // adjacent: one run
    mem.runs[8 * kPage] = std::vector<uint8_t>(4 * kPage, 3);
    std::vector<Extent> extents;
    assert(collect_extents(
        mem.base, mem.size, [&](uint64_t at, uint64_t* end, bool* c) { return mem.query(at, end, c); }, &extents));
    assert(extents.size() == 2);
    assert(extents[0].offset == 0 && extents[0].length == 3 * kPage);
    assert(extents[1].offset == 8 * kPage && extents[1].length == 4 * kPage);
}

void test_first_gather_is_full_with_zero_holes() {
    FakeMemory mem;
    mem.size = 8 * kPage;
    mem.runs[kPage] = std::vector<uint8_t>(kPage, 0xAB);
    mem.runs[4 * kPage] = std::vector<uint8_t>(2 * kPage, 0xCD);
    std::vector<uint8_t> scratch(mem.size, 0xFF);
    std::vector<uint64_t> dirty;
    std::vector<Run<Cursor>> runs;
    const GatherResult g = run_gather(mem, &runs, true, &scratch, &dirty);
    assert(g.ok && g.full);
    assert(dirty.empty());
    assert(scratch[0] == 0 && scratch[kPage] == 0xAB && scratch[2 * kPage] == 0 && scratch[4 * kPage] == 0xCD);
    assert(scratch[8 * kPage - 1] == 0);
    assert(runs.size() == 2 && runs[0].primed && runs[1].primed);
}

void test_tracked_gather_reports_only_written_pages() {
    FakeMemory mem;
    mem.size = 8 * kPage;
    mem.runs[0] = std::vector<uint8_t>(4 * kPage, 1);
    mem.runs[6 * kPage] = std::vector<uint8_t>(2 * kPage, 2);
    std::vector<uint8_t> scratch(mem.size, 0);
    std::vector<uint64_t> dirty;
    std::vector<Run<Cursor>> runs;
    run_gather(mem, &runs, true, &scratch, &dirty);

    // Nothing written: nothing to compare.
    GatherResult g = run_gather(mem, &runs, false, &scratch, &dirty);
    assert(g.ok && !g.full && dirty.empty());

    mem.write(2 * kPage + 17, 9);
    mem.write(6 * kPage + kPage + 3, 7);
    g = run_gather(mem, &runs, false, &scratch, &dirty);
    assert(g.ok && !g.full);
    assert(dirty.size() == 2 && dirty[0] == 2 * kPage && dirty[1] == 7 * kPage);
    assert(scratch[2 * kPage + 17] == 9 && scratch[7 * kPage + 3] == 7);
}

void test_layout_change_refreshes_whole_range() {
    FakeMemory mem;
    mem.size = 8 * kPage;
    mem.runs[0] = std::vector<uint8_t>(kPage, 1);
    std::vector<uint8_t> scratch(mem.size, 0);
    std::vector<uint64_t> dirty;
    std::vector<Run<Cursor>> runs;
    run_gather(mem, &runs, true, &scratch, &dirty);

    mem.runs[5 * kPage] = std::vector<uint8_t>(kPage, 5);  // newly committed pages
    const GatherResult g = run_gather(mem, &runs, false, &scratch, &dirty);
    assert(g.ok && g.full);
    assert(runs.size() == 2);
    assert(scratch[5 * kPage] == 5);
}

void test_untracked_run_is_wholly_dirty() {
    FakeMemory mem;
    mem.size = 4 * kPage;
    mem.runs[0] = std::vector<uint8_t>(2 * kPage, 1);
    std::vector<uint8_t> scratch(mem.size, 0);
    std::vector<uint64_t> dirty;
    std::vector<Run<Cursor>> runs;
    run_gather(mem, &runs, true, &scratch, &dirty);

    mem.tracking = false;
    GatherResult g = run_gather(mem, &runs, false, &scratch, &dirty);
    assert(g.ok && !g.full && dirty.size() == 2 && dirty[0] == 0 && dirty[1] == kPage);
    assert(!runs[0].primed);
    // Primed again by a take that tells: still whole once (the cursor was not primed before it).
    mem.tracking = true;
    g = run_gather(mem, &runs, false, &scratch, &dirty);
    assert(g.ok && dirty.size() == 2);
    g = run_gather(mem, &runs, false, &scratch, &dirty);
    assert(g.ok && dirty.empty());
}

void test_unviewable_run_fails_and_restarts() {
    FakeMemory mem;
    mem.size = 4 * kPage;
    mem.runs[0] = std::vector<uint8_t>(2 * kPage, 1);
    std::vector<uint8_t> scratch(mem.size, 0);
    std::vector<uint64_t> dirty;
    std::vector<Run<Cursor>> runs{Run<Cursor>{0, 3 * kPage, Cursor{}, true}};  // stale layout
    std::vector<Extent> extents{Extent{0, 3 * kPage}};  // view cannot map it in one piece
    const auto view = [&](uint64_t off, uint64_t len, const auto& use) {
        const auto it = mem.runs.find(off);
        if (it == mem.runs.end() || it->second.size() != len) {
            return false;
        }
        use(it->second.data());
        return true;
    };
    const auto take = [](const uint8_t*, uint64_t, Cursor*, std::vector<uint64_t>*) { return true; };
    const GatherResult g = gather(mem.size, extents, false, kPage, &runs, scratch.data(), &dirty, view, take);
    assert(!g.ok);
    assert(runs.empty());
}

}  // namespace

int main() {
    test_collect_extents_merges_adjacent_committed_regions();
    test_first_gather_is_full_with_zero_holes();
    test_tracked_gather_reports_only_written_pages();
    test_layout_change_refreshes_whole_range();
    test_untracked_run_is_wholly_dirty();
    test_unviewable_run_fails_and_restarts();
    std::printf("test_storage_sparse_sync: OK\n");
    return 0;
}
