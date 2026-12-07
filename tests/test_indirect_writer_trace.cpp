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

void test_zero_workgroup_yz0_classification() {
    wt::Trace t;
    std::vector<std::string> lines;
    t.configure(16, [&](const std::string& l) { lines.push_back(l); });
    uint64_t frame = 1;
    t.set_present_count([&] { return frame; });
    // Register a covering write on buffer 7 so samples classify into the "same" bucket.
    t.note_write(write(7, 0, 4096, 0x10000, /*emitted=*/true, /*frame=*/1));
    // Consumer filter ensures every type-105 command of shader 0x55 is sampled.
    t.set_consumers({0x55});

    auto land = [&](wt::Sample* s, uint32_t x, uint32_t y, uint32_t z) {
        CHECK(s != nullptr);
        if (s != nullptr) {
            s->words[0] = x;
            s->words[1] = y;
            s->words[2] = z;
            s->done[0].store(1);
        }
    };

    // [360, 0, 0] (y==0 && z==0): must be counted in yz0, NOT active xyz>0.
    land(t.begin_sample(105, 7, 0, 0x10000, 0x55), 360, 0, 0);
    // [360, 1, 0] (z==0): yz0.
    land(t.begin_sample(105, 7, 16, 0x10010, 0x55), 360, 1, 0);
    // [360, 0, 1] (y==0): yz0.
    land(t.begin_sample(105, 7, 32, 0x10020, 0x55), 360, 0, 1);
    // [0, 1, 1] (x==0): x0.
    land(t.begin_sample(105, 7, 48, 0x10030, 0x55), 0, 1, 1);
    // [360, 1, 1] (x>0, y>0, z>0): truly active xyz>0.
    land(t.begin_sample(105, 7, 64, 0x10040, 0x55), 360, 1, 1);
    // Unwritten sentinel: counted in unwritten, not in x0/xyz>0/yz0.
    wt::Sample* unw = t.begin_sample(105, 7, 80, 0x10050, 0x55);
    CHECK(unw != nullptr);
    if (unw != nullptr) {
        unw->done[0].store(1);
    }
    t.poll();

    const std::string sum = t.summary();
    CHECK(sum.find("(x0/xyz>0/yz0):") != std::string::npos);
    CHECK(sum.find("unwritten 1") != std::string::npos);
    CHECK(sum.find("yz0 3") != std::string::npos);
    // same bucket: 1 x0 ([0,1,1]), 1 active ([360,1,1]), 3 yz0 ([360,0,0], [360,1,0], [360,0,1]).
    CHECK(sum.find("same 1/1/3") != std::string::npos);

    // Draw / DrawIndexed records: words[2] is start_vertex/start_index (normally 0), so only
    // instance_count == 0 (words[1] == 0) is yz0; [36, 1, 0] must stay active.
    wt::Trace draw_trace;
    draw_trace.configure(8, nullptr);
    draw_trace.set_consumers({});
    uint64_t draw_frame = 1;
    draw_trace.set_present_count([&] { return draw_frame; });
    draw_trace.note_write(write(8, 0, 4096, 0x20000, /*emitted=*/true, /*frame=*/1));
    // Every 97th non-10/105 sample is taken (seen == 0, 97).
    wt::Sample* d_active = draw_trace.begin_sample(0, 8, 0, 0x20000, 0);
    for (int i = 0; i < 96; ++i) {
        CHECK(draw_trace.begin_sample(0, 8, 0, 0x20000, 0) == nullptr);
    }
    wt::Sample* d_zero_inst = draw_trace.begin_sample(1, 8, 16, 0x20010, 0);
    land(d_active, 36, 1, 0);     // 36 vertices, 1 instance, start_vertex 0 -> active
    land(d_zero_inst, 36, 0, 0);  // 36 indices, 0 instances -> zero work (yz0)
    draw_trace.poll();
    const std::string dsum = draw_trace.summary();
    CHECK(dsum.find("yz0 1") != std::string::npos);
    CHECK(dsum.find("same 0/1/1") != std::string::npos);

    // After 400 samples, zero-work yz0 ([360, 0, 0]) is still logged while small active is suppressed.
    wt::Trace cap_trace;
    std::vector<std::string> cap_lines;
    cap_trace.configure(410, [&](const std::string& l) { cap_lines.push_back(l); });
    cap_trace.set_consumers({0x77});
    for (uint32_t i = 0; i < 402; ++i) {
        wt::Sample* s = cap_trace.begin_sample(105, 9, 0, 0, 0x77);
        land(s, 360, 1, 1);  // small active
    }
    wt::Sample* late_yz0 = cap_trace.begin_sample(105, 9, 0, 0, 0x77);
    land(late_yz0, 360, 0, 0);
    cap_trace.poll();
    bool saw_late_yz0 = false;
    for (const std::string& l : cap_lines) {
        if (l.find("xyz 360 0 0") != std::string::npos) {
            saw_late_yz0 = true;
        }
    }
    CHECK(saw_late_yz0);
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
    test_zero_workgroup_yz0_classification();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_indirect_writer_trace: ok");
    return 0;
}
