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

void test_gate_and_cpu_view() {
    wt::Trace t;
    std::vector<std::string> lines;
    t.configure(4, [&](const std::string& l) { lines.push_back(l); });
    bool open = false;
    t.set_sample_gate([&] { return open; });
    const uint32_t cpu[3] = {0xFF00u, 1, 1};
    t.note_cpu_view(9, 64, cpu);
    CHECK(t.begin_sample(105, 9, 64, 0, 0) == nullptr);  // gate closed: nothing sampled
    CHECK(t.begin_writer_sample(9, 0, 64, 0x2, false) == nullptr);
    open = true;
    // The pending view was consumed by the gated call: this sample has none.
    wt::Sample* plain = t.begin_sample(105, 9, 64, 0, 0);
    CHECK(plain != nullptr && !plain->cpu_visible);
    const uint32_t small[3] = {12, 1, 1};
    t.note_cpu_view(9, 32, small);
    CHECK(t.begin_sample(105, 9, 32, 0, 0) == nullptr);  // small CPU view, off-stride: not sampled
    for (int i = 0; i < 4; ++i) {
        t.note_cpu_view(9, 128, cpu);  // a view for another record is dropped, not carried over
        CHECK(t.begin_sample(105, 9, 96, 0, 0) == nullptr);
    }
    t.note_cpu_view(9, 64, cpu);
    wt::Sample* s = t.begin_sample(105, 9, 64, 0, 0);
    CHECK(s != nullptr && s->cpu_visible && s->cpu_words[0] == 0xFF00u);  // huge CPU view: forced
    for (wt::Sample* x : {plain, s}) {
        if (x != nullptr) {
            x->words[0] = 0xFF00u;
            x->words[1] = 1;
            x->words[2] = 1;
            x->done[0].store(1);
        }
    }
    t.poll();
    bool with_cpu = false;
    bool without_cpu = false;
    for (const std::string& l : lines) {
        with_cpu = with_cpu || l.find("xyz 65280 1 1") != std::string::npos && l.find("cpu 65280 1 1") != std::string::npos;
        without_cpu = without_cpu || l.find("xyz 65280 1 1") != std::string::npos && l.find("cpu -") != std::string::npos;
    }
    CHECK(with_cpu && without_cpu);
    // A consumer filter: every command of a listed shader, nothing else.
    CHECK(wt::parse_consumers("77, x,0,abc").size() == 2);
    t.set_consumers(wt::parse_consumers("77"));
    CHECK(t.begin_sample(105, 9, 512, 0, 0x88) == nullptr);
    CHECK(t.begin_sample(105, 9, 512, 0, 0x77) != nullptr);
    CHECK(t.begin_sample(105, 9, 512, 0, 0x77) != nullptr);
    CHECK(t.begin_sample(105, 9, 512, 0, 0x77) == nullptr);  // all 4 slots taken
}

void test_new_consumers() {
    wt::Trace t;
    t.configure(64, nullptr);
    bool open = false;
    t.set_sample_gate([&] { return open; });
    CHECK(wt::is_new_consumers("new") && !wt::is_new_consumers("77"));
    t.set_new_consumers(true);
    CHECK(t.begin_sample(105, 9, 0, 0, 0x11) == nullptr);  // gate closed: 0x11 is an early shader
    open = true;
    CHECK(t.begin_sample(105, 9, 0, 0, 0x11) == nullptr);  // seen before the gate: never sampled
    CHECK(t.begin_sample(10, 9, 0, 0, 0) == nullptr);      // mesh: not a type-105 consumer
    int late = 0;
    for (int i = 0; i < 20; ++i) {
        late += t.begin_sample(105, 9, 0, 0, 0x22) != nullptr ? 1 : 0;
    }
    CHECK(late == 16);  // a late shader: its first 16 commands, every one of them
}

}  // namespace

int main() {
    test_classify();
    test_ring_bound();
    test_relocation_map();
    test_trace_relocated_and_sample();
    test_writer_samples();
    test_gate_and_cpu_view();
    test_new_consumers();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_indirect_writer_trace: ok");
    return 0;
}
