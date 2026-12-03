// Synthetic tests for the ExecuteIndirect argument writer trace (gpu/indirect_writer_trace.h).
#include <cstdio>
#include <string>
#include <vector>

#include "gpu/indirect_writer_trace.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_indirect_writer_trace.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

namespace wt = playgta6::gpu::writer_trace;

wt::Write write(uint32_t id, uint64_t offset, uint64_t bytes, uint64_t va, bool emitted = true, uint64_t frame = 5) {
    wt::Write w;
    w.resource_id = id;
    w.offset = offset;
    w.bytes = bytes;
    w.va = va;
    w.emitted = emitted;
    w.frame = frame;
    return w;
}

void test_classify() {
    wt::WriteLog log(8);
    // Record at buffer 7 offset 160 (GPU address 0x10000 + 160).
    CHECK(wt::bucket_index(log.classify(7, 160, 0x10000 + 160, 12, 0)) == 0);  // none
    log.note(write(7, 0, 4096, 0x10000));                                      // whole-buffer fill
    wt::Verdict v = log.classify(7, 160, 0x10000 + 160, 12, 0);
    CHECK(v.same == 1 && std::string(wt::bucket_name(v)) == "same" && v.last.offset == 0);
    log.note(write(7, 256, 256, 0x10000 + 256));  // another slot of the same buffer
    v = log.classify(7, 160, 0x10000 + 160, 12, 0);
    CHECK(v.same == 1 && v.elsewhere == 1);
    // A write through another buffer over the same addresses (aliasing placed resources).
    log.note(write(9, 64, 64, 0x10000 + 128));
    v = log.classify(7, 160, 0x10000 + 160, 12, 0);
    CHECK(v.alias == 1 && v.last.resource_id == 9);
    // A dropped covering dispatch; the newest covering write is reported last.
    log.note(write(7, 128, 64, 0x10000 + 128, /*emitted=*/false));
    v = log.classify(7, 160, 0x10000 + 160, 12, 0);
    CHECK(v.dropped == 1 && v.last.resource_id == 7 && !v.last.emitted);
    // A record straddling the end of a binding is not covered.
    v = log.classify(7, 186, 0x10000 + 186, 12, 0);
    CHECK(v.dropped == 0 && v.same == 1);
    // Writes before the frame window are ignored.
    CHECK(wt::bucket_index(log.classify(7, 160, 0x10000 + 160, 12, 6)) == 0);
}

void test_ring_bound() {
    wt::WriteLog log(4);
    log.note(write(7, 0, 64, 0x10000));
    for (int i = 0; i < 4; ++i) {
        log.note(write(8, 0, 64, 0x20000));
    }
    CHECK(log.size() == 4);
    CHECK(wt::bucket_index(log.classify(7, 0, 0x10000, 12, 0)) == 0);  // evicted
}

void test_relocation_map() {
    wt::RelocationMap m;
    m.note(40, 512, 0x10000 + 160, 32);
    CHECK(m.va_of(40, 512) == 0x10000 + 160);
    CHECK(m.va_of(40, 512 + 31) == 0x10000 + 191);
    CHECK(m.va_of(40, 512 + 32) == 0);
    CHECK(m.va_of(40, 256) == 0);
    CHECK(m.va_of(41, 512) == 0);
}

void test_trace_relocated_and_sample() {
    wt::Trace t;
    std::vector<std::string> lines;
    t.configure(4, [&](const std::string& l) { lines.push_back(l); });
    CHECK(t.enabled());
    // A UAV view at a non-256-aligned address went to relocation home 40 at offset 512.
    t.note_relocation(40, 512, 0x10000 + 160, 32);
    wt::Write w = write(40, 512, 32, 0);
    w.emitted = true;
    t.note_write(w);
    wt::Sample* s = t.begin_sample(105, 7, 160, 0x10000 + 160, 0x1234);
    CHECK(s != nullptr);
    CHECK(s != nullptr && s->verdict.relocated == 1 && std::string(wt::bucket_name(s->verdict)) == "relocated");
    CHECK(s != nullptr && s->verdict.last.relocated && s->verdict.last.va == 0x10000 + 160);
    // Not sampled: the next six type-105 commands.
    for (int i = 0; i < 6; ++i) {
        CHECK(t.begin_sample(105, 7, 160, 0x10000 + 160, 0x1234) == nullptr);
    }
    // The read-back lands: X = 0 is reported with its bucket.
    if (s != nullptr) {
        s->words[0] = 0;
        s->words[1] = 1;
        s->words[2] = 1;
        s->done[0].store(1);
    }
    t.poll();
    CHECK(lines.size() == 1 && lines[0].find("xyz 0 1 1") != std::string::npos &&
          lines[0].find("| relocated") != std::string::npos);
    CHECK(t.summary().find("relocated 1/0") != std::string::npos);
}

void test_writer_samples() {
    wt::Trace t;
    std::vector<std::string> lines;
    t.configure(4, [&](const std::string& l) { lines.push_back(l); });
    // Buffer 7 is not an argument buffer yet: not sampled.
    CHECK(t.begin_writer_sample(7, 0, 64, 0xabc, false) == nullptr);
    CHECK(t.begin_sample(10, 7, 32, 0, 0) != nullptr);
    wt::WriterSample* w = t.begin_writer_sample(7, 0, 64, 0xabc, true);
    CHECK(w != nullptr && w->bytes == 64);
    CHECK(t.begin_writer_sample(7, 0, 64, 0xabc, true) == nullptr);  // one per frame
    if (w != nullptr) {
        w->after[8] = 5;  // the dispatch wrote X of the record at byte 32
        w->done_before[0].store(1);
        w->done_after[0].store(1);
        CHECK(wt::changed_words(*w) == 1);
    }
    t.poll();
    bool found = false;
    for (const std::string& l : lines) {
        found = found || (l.find("[i105w] writer cs 0000000000000abc indirect buf 7") != std::string::npos &&
                          l.find("changed_words 1") != std::string::npos);
    }
    CHECK(found);
}

}  // namespace

int main() {
    test_classify();
    test_ring_bound();
    test_relocation_map();
    test_trace_relocated_and_sample();
    test_writer_samples();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_indirect_writer_trace: ok");
    return 0;
}
