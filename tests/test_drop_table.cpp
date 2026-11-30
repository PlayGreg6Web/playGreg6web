// Synthetic tests for the per-shader-hash drop table (gpu/drop_table.h).
#include <cstdio>
#include <string>

#include "gpu/drop_table.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_drop_table.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)
using playgta6::gpu::d3d12_guest::DropTable;
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }
}  // namespace

int main() {
    DropTable t;
    t.record(0xabc, DropTable::Reason::NoModule, false, 3);
    t.record(0xabc, DropTable::Reason::Bridge, true);
    t.record(0x1, DropTable::Reason::MeshRefused, false);
    CHECK(t.tracked() == 2);
    const std::string by = t.by_program_json();
    CHECK(by == "{\"0x0000000000000abc\": 4, \"0x0000000000000001\": 1}");
    const std::string d = t.detail_json();
    CHECK(has(d, "\"hash\": \"0x0000000000000abc\", \"draws\": 3, \"dispatches\": 1"));
    CHECK(has(d, "\"no_shader_module\":3"));
    CHECK(has(d, "\"mesh_refused\":1"));
    DropTable ind;  // an ExecuteIndirect the layer does not express, keyed by the shader hash
    ind.record(0xbeef, DropTable::Reason::IndirectSkipped, true, 5);
    CHECK(has(ind.detail_json(), "\"indirect_skipped\":5"));

    DropTable pp;  // a draw skipped while its pipeline is still compiling, keyed by the shader hash
    pp.record(0xfeed, DropTable::Reason::PipelinePending, false, 2);
    CHECK(has(pp.detail_json(), "\"pipeline_pending\":2"));

    // Bounded: the table never grows past the cap; evicted counts land in "other".
    DropTable b;
    for (uint64_t i = 1; i <= DropTable::kMaxHashes + 10; ++i) {
        b.record(i, DropTable::Reason::NoModule, false);
    }
    CHECK(b.tracked() == DropTable::kMaxHashes);
    CHECK(has(b.detail_json(), "\"evicted\": 10, \"other\": {\"draws\": 10, \"dispatches\": 0"));
    CHECK(!has(b.by_program_json(), "other"));

    // A heavy hitter that first shows up after the table is full still ends up on top, even when each of
    // its records is interleaved with several one-off hashes.
    DropTable h;
    for (uint64_t i = 1; i <= DropTable::kMaxHashes; ++i) {
        h.record(i, DropTable::Reason::NoModule, false, 3);
    }
    const uint64_t kHeavy = 0xbeef, kHits = 2000;
    uint64_t next = 0x10000;
    for (uint64_t i = 0; i < kHits; ++i) {
        h.record(kHeavy, DropTable::Reason::PipelinePending, i % 2 == 0);
        for (int k = 0; k < 3; ++k) {
            h.record(next++, DropTable::Reason::NoModule, false);
        }
    }
    CHECK(h.tracked() == DropTable::kMaxHashes);
    const std::string hb = h.by_program_json();
    CHECK(hb.rfind("{\"0x000000000000beef\": ", 0) == 0);  // first = heaviest
    const std::string hd = h.detail_json();
    CHECK(has(hd, "\"hash\": \"0x000000000000beef\", \"draws\": 1000, \"dispatches\": 1000"));
    CHECK(has(hd, "\"pipeline_pending\":2000"));

    // Every record is accounted for: tracked entries plus "other" add up to everything recorded.
    using Bounded = playgta6::gpu::d3d12_guest::BoundedHashCounts<2>;
    Bounded bc;
    uint64_t recorded = 0;
    for (uint64_t i = 0; i < 5000; ++i) {
        const uint64_t hash = (i * 2654435761u) % 3000, n = 1 + i % 4;
        bc.add(hash, i % 2, i % 3 == 0, n);
        recorded += n;
    }
    uint64_t kept = bc.other().total();
    for (const auto& e : bc.entries()) {
        kept += e.second.counts.total();
    }
    CHECK(bc.tracked() == Bounded::kMaxHashes);
    CHECK(kept == recorded);
    CHECK(bc.evictions() > 0);

    // The flat priority index picks the same victim as a scan of the entries (lowest priority, ties by
    // lowest hash), also after take() swap-removes slots.
    Bounded ref_check;
    bool same_victims = true;
    for (uint64_t i = 0; i < 20000 && same_victims; ++i) {
        const uint64_t hash = (i * 2654435761u) % 1500 + 1;
        if (i % 97 == 0) {
            Bounded::Entry gone;
            (void)ref_check.take(hash, &gone);
            continue;
        }
        const bool full = ref_check.tracked() == Bounded::kMaxHashes && !ref_check.entries().contains(hash);
        uint64_t want = 0, want_prio = ~uint64_t{0};
        if (full) {
            for (const auto& e : ref_check.entries()) {
                const uint64_t p = e.second.priority();
                if (p < want_prio || (p == want_prio && e.first < want)) want = e.first, want_prio = p;
            }
        }
        ref_check.add(hash, 0, false, 1 + i % 3);
        if (full) same_victims = !ref_check.entries().contains(want) && ref_check.entries().at(hash).floor == want_prio;
    }
    CHECK(same_victims);

    b.reset();
    CHECK(b.tracked() == 0 && b.by_program_json() == "{}");
    if (g_failures == 0) {
        std::printf("test_drop_table: ok\n");
    }
    return g_failures == 0 ? 0 : 1;
}
