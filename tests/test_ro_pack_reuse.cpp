// ro_pack packed-set reuse (#2419, gpu/ro_pack_reuse.h): an identical set binds its earlier slice
// again until a GPU write or a pool reset; slots with the same range share one copy; the window
// line reports per-present counters. The simulation packs into a CPU model of the pool's slabs and
// checks every slot a draw reads against its live source, with and without reuse.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "gpu/ro_pack_reuse.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

using namespace playgta6::gpu;
using ro_pack::EntryKey;
using ro_pack::ResolvedEntry;
using ro_pack::Slice;

std::vector<EntryKey> keys_of(const std::vector<ResolvedEntry>& set) {
    std::vector<EntryKey> keys;
    for (const ResolvedEntry& e : set) {
        keys.push_back({e.buffer_id, 0u, e.src_byte_offset, e.src_byte_size});
    }
    return keys;
}

void test_plan_shares_identical_ranges() {
    ro_pack::PackPlan plan;
    const std::vector<ResolvedEntry> set = {{7, 0, 64}, {8, 16, 32}, {7, 0, 64}, {7, 0, 32}, {0, 0, 0}};
    ro_pack::build_pack_plan(set, &plan);
    CHECK(plan.copies.size() == 3u);  // slot 2 shares slot 0; slot 3 has another length
    CHECK(plan.shared_entries == 1u);
    CHECK(plan.non_zero_entries == 4u);
    CHECK(plan.zero_entries == 1u);
    CHECK(plan.header_words[4] == plan.header_words[0] && plan.header_words[5] == plan.header_words[1]);
    CHECK(plan.header_words[6] != plan.header_words[0] && plan.header_words[7] == 8u);
    CHECK(plan.header_words[8] == 0u && plan.header_words[9] == 0u);
}

void test_cache_match_and_drop() {
    ro_pack::SetCache cache;
    const std::vector<EntryKey> a = {{1, 0, 0, 64}, {2, 0, 256, 128}};
    const std::vector<EntryKey> b = {{1, 0, 0, 64}, {2, 0, 256, 132}};
    const Slice sa{100, 0, 256};
    Slice out{};
    CHECK(!cache.find(a, 5, &out));
    cache.remember(a, 5, sa);
    CHECK(cache.any());
    CHECK(cache.find(a, 5, &out) && out.buffer_id == 100 && out.byte_offset == 0);
    CHECK(!cache.find(b, 5, &out));
    CHECK(!cache.find(std::vector<EntryKey>(a.begin(), a.begin() + 1), 5, &out));
    CHECK(!cache.find(a, 6, &out));  // the pool reset since: dropped
    CHECK(!cache.any());
    cache.remember(a, 6, sa);
    cache.invalidate();
    CHECK(!cache.find(a, 6, &out));
    cache.set_suspended(true);
    cache.remember(a, 6, sa);
    CHECK(!cache.any() && !cache.find(a, 6, &out));
    cache.set_suspended(false);
    cache.remember(a, 6, Slice{});  // invalid slice: not remembered
    CHECK(!cache.any());
}

void test_cache_keeps_recent_ways() {
    ro_pack::SetCache cache;
    for (uint32_t i = 0; i < ro_pack::SetCache::kWays + 2; ++i) {
        const std::vector<EntryKey> k = {{i + 1, 0, 0, 16}};
        cache.remember(k, 1, Slice{50 + i, 256ull * i, 32});
    }
    Slice out{};
    CHECK(!cache.find(std::vector<EntryKey>{{1, 0, 0, 16}}, 1, &out));  // oldest two evicted
    CHECK(!cache.find(std::vector<EntryKey>{{2, 0, 0, 16}}, 1, &out));
    CHECK(cache.find(std::vector<EntryKey>{{3, 0, 0, 16}}, 1, &out) && out.buffer_id == 52);
    CHECK(cache.find(std::vector<EntryKey>{{ro_pack::SetCache::kWays + 2, 0, 0, 16}}, 1, &out));
}

void test_note_write_drops_only_readers() {
    ro_pack::SetCache cache;
    const std::vector<EntryKey> a = {{1, 0, 0, 64}, {2, 0, 0, 64}};
    const std::vector<EntryKey> b = {{3, 0, 0, 64}};
    const std::vector<EntryKey> rc = {{1, ro_pack::kKeyRootConstants, 0x1234, 16}};
    cache.remember(a, 1, Slice{10, 0, 256});
    cache.remember(b, 1, Slice{10, 256, 256});
    cache.remember(rc, 1, Slice{10, 512, 256});
    CHECK(cache.held(EntryKey{2, 0, 0, 64}) && !cache.held(EntryKey{2, 0, 0, 68}));
    cache.note_write(2);  // a reads buffer 2; b and the root-constant set do not
    Slice out{};
    CHECK(!cache.find(a, 1, &out));
    CHECK(cache.find(b, 1, &out) && out.byte_offset == 256);
    CHECK(cache.find(rc, 1, &out) && out.byte_offset == 512);  // keyed by value, not by the ring buffer
    CHECK(!cache.held(EntryKey{2, 0, 0, 64}));
    cache.note_write(1);
    CHECK(cache.find(rc, 1, &out));
    cache.note_write(3);
    CHECK(!cache.find(b, 1, &out));
}

// CPU model: guest buffers, pool slabs, and a recording that packs (or reuses) per draw.
struct Model {
    std::map<uint32_t, std::vector<uint32_t>> buffers;  // id -> words
    ro_pack::MegaBufferPool pool{ro_pack::PoolConfig{1024, 1024, 2, 2048}};
    ro_pack::SetCache cache;
    uint32_t next_id = 1000;
    uint64_t copies = 0;
    uint64_t packs = 0;

    uint64_t generation() const { return pool.stats().reset_generation; }

    Slice draw(const std::vector<ResolvedEntry>& set, bool reuse) {
        const std::vector<EntryKey> keys = keys_of(set);
        const uint64_t gen = generation();
        Slice slice{};
        if (cache.find(keys, gen, &slice) && reuse) {
            return slice;
        }
        ro_pack::PackPlan plan;
        ro_pack::build_pack_plan(set, &plan);
        std::vector<uint32_t> retired;
        slice = pool.allocate_slice(
            plan.total_bytes, [this] { return next_id++; },
            [this](uint32_t id, uint64_t bytes) { buffers[id].assign(bytes / 4u, 0xDEADu); }, &retired);
        ro_pack::populate_slice_offsets(&plan, slice);
        std::vector<uint32_t>& dst = buffers[slice.buffer_id];
        const uint32_t base = static_cast<uint32_t>(slice.byte_offset / 4u);
        for (size_t i = 0; i < plan.header_words.size(); ++i) {
            dst[base + i] = plan.header_words[i];
        }
        for (const ro_pack::CopyOp& op : plan.copies) {
            const std::vector<uint32_t>& src = buffers[op.src_buffer_id];
            for (uint32_t w = 0; w < op.word_len; ++w) {
                dst[op.dst_byte_offset / 4u + w] = src[op.src_byte_offset / 4u + w];
            }
            ++copies;
        }
        ++packs;
        cache.remember(keys, gen, slice);
        return slice;
    }

    // What the shader reads for every slot equals the source range.
    bool reads_match(const Slice& slice, const std::vector<ResolvedEntry>& set) {
        const std::vector<uint32_t>& pack = buffers[slice.buffer_id];
        const uint32_t base = static_cast<uint32_t>(slice.byte_offset / 4u);
        for (size_t k = 0; k < set.size(); ++k) {
            const uint32_t off = pack[base + 2 * k], len = pack[base + 2 * k + 1];
            const std::vector<uint32_t>& src = buffers[set[k].buffer_id];
            if (len != set[k].src_byte_size / 4u) {
                return false;
            }
            for (uint32_t w = 0; w < len; ++w) {
                if (pack[base + off + w] != src[set[k].src_byte_offset / 4u + w]) {
                    return false;
                }
            }
        }
        return true;
    }
};

void run_sequence(bool reuse, uint64_t* copies, uint64_t* packs) {
    Model m;
    for (uint32_t id = 1; id <= 3; ++id) {
        m.buffers[id].resize(64);
        for (uint32_t w = 0; w < 64; ++w) {
            m.buffers[id][w] = id * 1000 + w;
        }
    }
    const std::vector<ResolvedEntry> a = {{1, 0, 64}, {2, 16, 32}, {1, 0, 64}};
    const std::vector<ResolvedEntry> b = {{3, 0, 128}};
    // Two draws of A, one of B, A again, a GPU write to buffer 1, A, then many sets to wrap the pool.
    CHECK(m.reads_match(m.draw(a, reuse), a));
    CHECK(m.reads_match(m.draw(a, reuse), a));
    CHECK(m.reads_match(m.draw(b, reuse), b));
    CHECK(m.reads_match(m.draw(a, reuse), a));
    m.buffers[1][3] = 77;
    m.cache.note_write(1);
    CHECK(m.reads_match(m.draw(a, reuse), a));
    CHECK(m.reads_match(m.draw(a, reuse), a));
    for (uint32_t i = 0; i < 40; ++i) {  // distinct sets: the slabs wrap and old slices get overwritten
        const std::vector<ResolvedEntry> c = {{1 + i % 3, 4ull * (i % 8), 64}};
        CHECK(m.reads_match(m.draw(c, reuse), c));
    }
    CHECK(m.generation() != 0);
    CHECK(m.reads_match(m.draw(a, reuse), a));  // evicted and its slab reused: packed again
    *copies = m.copies;
    *packs = m.packs;
}

void test_reuse_reads_same_bytes_with_fewer_copies() {
    uint64_t copies_off = 0, packs_off = 0, copies_on = 0, packs_on = 0;
    run_sequence(false, &copies_off, &packs_off);
    run_sequence(true, &copies_on, &packs_on);
    CHECK(packs_off == 47u);
    CHECK(packs_on == 44u);  // draws 2, 4 and 6 of A bind the remembered slice
    CHECK(copies_on < copies_off);
    CHECK(copies_off == 47u * 1u + 6u);  // A packs 2 copies (slot 2 shares slot 0), others 1
}

void test_window_line() {
    CHECK(ro_pack::report_window(10).empty());  // arms
    ro_pack::counters().prepares.fetch_add(40);
    ro_pack::counters().bytes.fetch_add(20ull << 20);
    ro_pack::counters().bucket_entries[ro_pack::size_bucket(1u << 20)].fetch_add(20);
    const std::string line = ro_pack::report_window(30);
    CHECK(line.rfind("[ro_pack] presents=20 ", 0) == 0);
    CHECK(line.find("sets=2 ") != std::string::npos);
    CHECK(line.find("copy_mb=1.0 ") != std::string::npos);
    CHECK(line.find(" 0/0.0 0/0.0 0/0.0 1/0.0 0/0.0 0/0.0") != std::string::npos);
    CHECK(ro_pack::size_bucket(256) == 0 && ro_pack::size_bucket(257) == 1);
    CHECK(ro_pack::size_bucket(ro_pack::kDefaultMaxEntryBytes) == 5);
}

}  // namespace

int main() {
    test_plan_shares_identical_ranges();
    test_cache_match_and_drop();
    test_cache_keeps_recent_ways();
    test_note_write_drops_only_readers();
    test_reuse_reads_same_bytes_with_fewer_copies();
    test_window_line();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("ro_pack_reuse tests passed");
    return 0;
}
