// Synthetic tests for the per-pipeline draw table and the --watch-pipeline list (gpu/pipeline_draw_table.h).
#include <cstdio>
#include <string>
#include <vector>

#include "gpu/pipeline_draw_table.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_pipeline_draw_table.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)
using playgta6::gpu::PipelineDrawTable;
using Outcome = PipelineDrawTable::Outcome;
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }
}  // namespace

int main() {
    // Executed and skipped outcomes per hash, with the first / last present.
    PipelineDrawTable t;
    t.record(0xabc, Outcome::Executed, false, 7);
    t.record(0xabc, Outcome::Executed, false, 9);
    t.record(0xabc, Outcome::Executed, true, 8);
    t.record(0xabc, Outcome::PipelinePending, false, 5);
    t.record(0xabc, Outcome::PipelineFailed, true, 12);
    t.record(0xabc, Outcome::Quarantined, false, 6);
    t.record(0xabc, Outcome::InvalidBindGroup, false, 6);
    t.record(0xabc, Outcome::InvalidBindGroup, true, 6);
    t.record(0, Outcome::Executed, false, 1);  // hash 0 (unknown stage) is ignored
    CHECK(t.tracked() == 1);
    PipelineDrawTable::Row r;
    CHECK(t.find(0xabc, &r));
    CHECK(r.executed_draws() == 2 && r.executed_dispatches() == 1);
    CHECK(r.skipped(static_cast<size_t>(Outcome::PipelinePending)) == 1);
    CHECK(r.skipped(static_cast<size_t>(Outcome::PipelineFailed)) == 1);
    CHECK(r.skipped(static_cast<size_t>(Outcome::Quarantined)) == 1);
    CHECK(r.skipped(static_cast<size_t>(Outcome::InvalidBindGroup)) == 2);
    CHECK(r.first_present == 5 && r.last_present == 12);
    CHECK(!r.watched);
    const std::string j = t.json();
    CHECK(has(j, "\"hash\": \"0x0000000000000abc\", \"draws\": 2, \"dispatches\": 1"));
    CHECK(has(j, "\"pipeline_failed\": 1"));
    CHECK(has(j, "\"pipeline_pending\": 1"));
    CHECK(has(j, "\"quarantined\": 1"));
    CHECK(has(j, "\"invalid_bind_group\": 2"));
    CHECK(has(j, "\"first_present\": 5, \"last_present\": 12"));
    CHECK(has(j, "\"watched\": []"));

    // Bounded: heavy hashes stay, one-off hashes are evicted into "other", and the counts add up.
    PipelineDrawTable b;
    for (uint64_t i = 1; i <= PipelineDrawTable::kMaxHashes; ++i) b.record(i, Outcome::Executed, false, 1);
    for (int k = 0; k < 50; ++k) b.record(0xbeef, Outcome::Executed, false, 100 + k);  // arrives after the table is full
    CHECK(b.tracked() == PipelineDrawTable::kMaxHashes);
    CHECK(b.evictions() > 0);
    CHECK(b.find(0xbeef, &r) && r.executed_draws() == 50 && r.last_present == 149);
    CHECK(has(b.json(), "\"entries\": [{\"hash\": \"0x000000000000beef\""));  // heaviest first

    // The watch list: tracked and reported even when never seen, and held outside the top-K (a flood of other
    // hashes cannot evict it).
    PipelineDrawTable w;
    w.watch(0x5ee5cc8022e7958a);
    w.watch(0x96ad4e188e3b83cd);
    w.watch(0x96ad4e188e3b83cd);  // idempotent
    CHECK(w.has_watch());
    std::string wj = w.json();
    CHECK(has(wj, "\"hash\": \"0x5ee5cc8022e7958a\", \"draws\": 0, \"dispatches\": 0, \"skipped\": {}, \"first_present\": null"));
    CHECK(has(wj, "\"hash\": \"0x96ad4e188e3b83cd\""));
    CHECK(w.find(0x5ee5cc8022e7958a, &r) && r.watched && r.first_present == PipelineDrawTable::Table::kNoTick);
    CHECK(w.record(0x5ee5cc8022e7958a, Outcome::PipelinePending, false, 3) == false);  // a skip is not an execution
    CHECK(w.record(0x5ee5cc8022e7958a, Outcome::Executed, false, 4) == true);           // first executed draw
    CHECK(w.record(0x5ee5cc8022e7958a, Outcome::Executed, false, 5) == false);          // announced once
    CHECK(w.record(0x96ad4e188e3b83cd, Outcome::Executed, true, 6) == true);            // a dispatch counts too
    for (uint64_t i = 1; i <= PipelineDrawTable::kMaxHashes * 3; ++i) w.record(i, Outcome::Executed, false, 9);
    CHECK(w.tracked() == PipelineDrawTable::kMaxHashes);  // the watched hashes are not part of the top-K
    CHECK(w.find(0x5ee5cc8022e7958a, &r));
    CHECK(r.watched && r.executed_draws() == 2 && r.first_present == 3 && r.last_present == 5);
    CHECK(r.skipped(static_cast<size_t>(Outcome::PipelinePending)) == 1);
    wj = w.json();
    CHECK(has(wj, "\"watched\": [{\"hash\": \"0x5ee5cc8022e7958a\", \"draws\": 2, \"dispatches\": 0, \"skipped\": {\"pipeline_pending\": 1}, \"first_present\": 3, \"last_present\": 5, \"dxil_ids\": []}"));
    CHECK(has(wj, "\"hash\": \"0x96ad4e188e3b83cd\", \"draws\": 0, \"dispatches\": 1"));

    // reset forgets the counts, keeps the watch list (and re-announces the first execution).
    w.reset();
    CHECK(w.tracked() == 0 && w.has_watch());
    CHECK(w.find(0x5ee5cc8022e7958a, &r) && r.executed_draws() == 0);
    CHECK(w.record(0x5ee5cc8022e7958a, Outcome::Executed, false, 1) == true);

    // Two identities per shader: a watch given as a DXIL id matches a pipeline keyed by its native hash,
    // and one given as the native hash matches a record made under the DXIL id.
    constexpr uint64_t kNative = 0x1111222233334444ull, kDxil = 0xaaaabbbbccccddddull;
    constexpr uint64_t kNative2 = 0x5555666677778888ull, kDxil2 = 0x9999eeeeffff0001ull;
    PipelineDrawTable a;
    a.watch(kDxil);       // before the link is known: held under its own value
    a.watch(kNative2);    // native-hash watch whose DXIL id is linked below
    a.note_alias(kDxil, kNative);
    a.note_alias(kDxil2, kNative2);
    a.note_alias(kDxil2, kNative2);  // idempotent
    a.note_alias(kNative, kNative);  // same value: no-op
    CHECK(a.record(kNative, Outcome::Executed, true, 4) == true);   // keyed by the native hash
    CHECK(a.record(kNative, Outcome::Executed, true, 6) == false);
    CHECK(a.record(kDxil2, Outcome::Executed, false, 5) == true);   // keyed by the DXIL id
    CHECK(a.find(kDxil, &r) && r.watched && r.hash == kNative && r.executed_dispatches() == 2);
    CHECK(a.find(kNative, &r) && r.executed_dispatches() == 2 && r.first_present == 4 && r.last_present == 6);
    CHECK(r.dxil_ids.size() == 1 && r.dxil_ids[0] == kDxil && r.watch_ids.size() == 1 && r.watch_ids[0] == kDxil);
    CHECK(a.find(kNative2, &r) && r.watched && r.executed_draws() == 1 && r.dxil_ids.size() == 1 && r.dxil_ids[0] == kDxil2);
    CHECK(a.tracked() == 0);
    const std::string aj = a.json();
    CHECK(has(aj, "\"hash\": \"0x1111222233334444\", \"draws\": 0, \"dispatches\": 2"));
    CHECK(has(aj, "\"dxil_ids\": [\"0xaaaabbbbccccdddd\"], \"watch\": [\"0xaaaabbbbccccdddd\"]"));
    CHECK(!has(aj, "\"hash\": \"0xaaaabbbbccccdddd\""));  // no separate row for the DXIL id
    // A watch added after the link, and a pipeline already counted in the top-K table before it is watched.
    PipelineDrawTable c;
    c.note_alias(kDxil, kNative);
    c.record(kNative, Outcome::Executed, true, 3);
    CHECK(c.tracked() == 1);
    CHECK(c.find(kDxil, &r) && !r.watched && r.hash == kNative && r.executed_dispatches() == 1);  // DXIL id finds a tracked row
    CHECK(has(c.json(), "\"dxil_ids\": [\"0xaaaabbbbccccdddd\"]"));  // every row lists both ids
    c.watch(kDxil);
    CHECK(c.tracked() == 0 && c.find(kNative, &r) && r.watched && r.executed_dispatches() == 1 && r.first_present == 3);
    CHECK(c.record(kNative, Outcome::Executed, true, 8) == true);  // not announced before: first watched execution
    // An id that is never linked stays a row of its own (counts zero), still listed.
    PipelineDrawTable u;
    u.watch(kDxil);
    CHECK(u.find(kDxil, &r) && r.hash == kDxil && r.watched && r.executed_draws() == 0);
    u.reset();
    u.note_alias(kDxil, kNative);
    CHECK(u.find(kNative, &r) && r.watched && r.watch_ids.size() == 1);  // watch survives reset and joins at link time
    u.reset();
    CHECK(u.find(kNative, &r) && r.watch_ids.size() == 1);

    // --watch-pipeline values.
    std::vector<uint64_t> h;
    std::string err;
    CHECK(PipelineDrawTable::parse_hashes("0x5ee5cc8022e7958a", &h, &err) && h.size() == 1 && h[0] == 0x5ee5cc8022e7958aull);
    CHECK(PipelineDrawTable::parse_hashes("96ad4e188e3b83cd,0X10", &h, &err) && h.size() == 3 &&
          h[1] == 0x96ad4e188e3b83cdull && h[2] == 0x10);
    std::vector<uint64_t> bad;
    CHECK(!PipelineDrawTable::parse_hashes("0xzz", &bad, &err) && has(err, "not a shader hash"));
    CHECK(!PipelineDrawTable::parse_hashes("", &bad, &err) && has(err, "no hash"));
    CHECK(!PipelineDrawTable::parse_hashes("0x0", &bad, &err));
    CHECK(!PipelineDrawTable::parse_hashes("-1", &bad, &err));

    if (g_failures == 0) std::printf("test_pipeline_draw_table: ok\n");
    return g_failures == 0 ? 0 : 1;
}
