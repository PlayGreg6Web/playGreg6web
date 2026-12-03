#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "guest/guest_probe.h"
#include "test_scratch.h"

namespace {
int g_failures = 0;
#define CHECK(expr)                                                                        \
    do {                                                                                   \
        if (!(expr)) {                                                                     \
            std::fprintf(stderr, "FAIL [test_guest_probe.cpp:%d]: %s\n", __LINE__, #expr); \
            ++g_failures;                                                                  \
        }                                                                                  \
    } while (0)

using namespace playgta6::guest;

// Fake guest memory: [lo, hi) readable, filled with the low byte of the address; counts calls.
struct FakeMem {
    uint64_t lo = 0x100000, hi = 0x102000;
    int calls = 0;
    ProbeReadFn fn() {
        return [this](uint64_t va, void* dst, size_t len) {
            ++calls;
            if (va < lo || va + len > hi) return false;
            for (size_t i = 0; i < len; ++i) static_cast<uint8_t*>(dst)[i] = static_cast<uint8_t>(va + i);
            return true;
        };
    }
};

void test_parse() {
    ProbeSpec s;
    std::string e;
    CHECK(parse_probe_spec("0x140123456", &s, &e) && s.addr == 0x140123456ull && s.name.empty() && s.args == 0);
    CHECK(parse_probe_spec("140123456:my_fn:args=6:ret:mem=rcx+10,32:mem=rdx-8,16:max=5", &s, &e));
    CHECK(s.addr == 0x140123456ull && s.name == "my_fn" && s.args == 6 && s.ret && s.max_lines == 5);
    CHECK(s.mem.size() == 2 && s.mem[0].reg == 1 && s.mem[0].off == 0x10 && s.mem[0].len == 32);
    CHECK(s.mem[1].reg == 2 && s.mem[1].off == -8 && s.mem[1].len == 16);
    CHECK(parse_probe_spec("0x1000:name=a.b-c:mem=rsp,8", &s, &e) && s.name == "a.b-c" && s.mem[0].off == 0);
    CHECK(parse_probe_spec("game.dll+0x1f40:x", &s, &e) && s.module == "game.dll" && s.addr == 0x1f40);
    CHECK(!parse_probe_spec("", &s, &e));
    CHECK(!parse_probe_spec("0", &s, &e));
    CHECK(!parse_probe_spec("zz", &s, &e));
    CHECK(!parse_probe_spec("0x1000:args=9", &s, &e));
    CHECK(!parse_probe_spec("0x1000:args=", &s, &e));
    CHECK(!parse_probe_spec("0x1000:mem=rcx+10", &s, &e));
    CHECK(!parse_probe_spec("0x1000:mem=rcx+10,0", &s, &e));
    CHECK(!parse_probe_spec("0x1000:mem=rcx+10,257", &s, &e));
    CHECK(!parse_probe_spec("0x1000:mem=foo+10,8", &s, &e));
    CHECK(!parse_probe_spec("0x1000:max=0", &s, &e));
    CHECK(!parse_probe_spec("0x1000:a:b", &s, &e));  // a second bare name
    CHECK(!parse_probe_spec("0x1000::x", &s, &e));
    CHECK(!parse_probe_spec("0x1000:bad name", &s, &e));
    CHECK(!parse_probe_spec("0x1000:mem=rax,8:mem=rax,8:mem=rax,8:mem=rax,8:mem=rax,8", &s, &e));
    CHECK(probe_reg_index("r15") == 15 && probe_reg_index("rsp") == 4 && probe_reg_index("eax") == -1);
    CHECK(parse_probe_spec("0x1000:when=rdx+38,3000:when=r9-10,0.5", &s, &e) && s.when.size() == 2);
    CHECK(s.when[0].reg == 2 && s.when[0].off == 0x38 && s.when[0].min_abs == 3000.0f);
    CHECK(s.when[1].reg == 9 && s.when[1].off == -0x10 && s.when[1].min_abs == 0.5f);
    CHECK(!parse_probe_spec("0x1000:when=rdx+38", &s, &e));
    CHECK(!parse_probe_spec("0x1000:when=rdx+38,", &s, &e));
    CHECK(!parse_probe_spec("0x1000:when=rdx+38,-1", &s, &e));
    CHECK(!parse_probe_spec("0x1000:when=rdx+38,1x", &s, &e));
    CHECK(!parse_probe_spec("0x1000:when=foo,1", &s, &e));
}

void test_when() {
    // Memory holding chosen floats: [0x1000] = 2.5, [0x1004] = -40000, [0x1008] = NaN.
    const float vals[3] = {2.5f, -40000.0f, std::numeric_limits<float>::quiet_NaN()};
    const ProbeReadFn read = [&](uint64_t va, void* dst, size_t len) {
        if (va < 0x10000 || va + len > 0x10000 + sizeof(vals)) return false;
        std::memcpy(dst, reinterpret_cast<const uint8_t*>(vals) + (va - 0x10000), len);
        return true;
    };
    ProbeSpec s;
    std::string e;
    uint64_t regs[16] = {};
    regs[2] = 0x10000;  // rdx
    CHECK(parse_probe_spec("0x1000", &s, &e) && probe_when_matches(s, regs, read));  // no condition
    CHECK(parse_probe_spec("0x1000:when=rdx+0,3000", &s, &e) && !probe_when_matches(s, regs, read));
    CHECK(parse_probe_spec("0x1000:when=rdx+0,2.5", &s, &e) && probe_when_matches(s, regs, read));
    CHECK(parse_probe_spec("0x1000:when=rdx+0,3000:when=rdx+4,3000", &s, &e) && probe_when_matches(s, regs, read));
    CHECK(parse_probe_spec("0x1000:when=rdx+8,1e30", &s, &e) && probe_when_matches(s, regs, read));  // NaN
    CHECK(parse_probe_spec("0x1000:when=rdx+40,0", &s, &e) && !probe_when_matches(s, regs, read));   // unreadable
}

void test_caller() {
    // [0x10000] holds the return address 0x140001234.
    const uint64_t ret = 0x140001234ull;
    const ProbeReadFn read = [&](uint64_t va, void* dst, size_t len) {
        if (va < 0x10000 || va + len > 0x10000 + sizeof(ret)) return false;
        std::memcpy(dst, reinterpret_cast<const uint8_t*>(&ret) + (va - 0x10000), len);
        return true;
    };
    ProbeSpec s;
    std::string e;
    uint64_t regs[16] = {};
    regs[4] = 0x10000;  // rsp
    CHECK(parse_probe_spec("0x1000", &s, &e) && s.callers.empty() && probe_caller_matches(s, regs, read));
    CHECK(parse_probe_spec("0x1000:caller=0x140001234", &s, &e) && s.callers.size() == 1 &&
          probe_caller_matches(s, regs, read));
    CHECK(parse_probe_spec("0x1000:caller=140009999:caller=140001234", &s, &e) && s.callers.size() == 2 &&
          probe_caller_matches(s, regs, read));
    CHECK(parse_probe_spec("0x1000:caller=0x140009999", &s, &e) && !probe_caller_matches(s, regs, read));
    regs[4] = 0x20000;  // unreadable return address never matches
    CHECK(parse_probe_spec("0x1000:caller=0x140001234", &s, &e) && !probe_caller_matches(s, regs, read));
    CHECK(!parse_probe_spec("0x1000:caller=", &s, &e));
    CHECK(!parse_probe_spec("0x1000:caller=0", &s, &e));
    CHECK(!parse_probe_spec("0x1000:caller=zz", &s, &e));
    CHECK(!parse_probe_spec("0x1000:caller=1:caller=2:caller=3:caller=4:caller=5", &s, &e));
    // `ring=REG` (#2419): the register whose address a hit dumps the XMem event ring for.
    CHECK(parse_probe_spec("0x1000", &s, &e) && s.ring_reg == -1);
    CHECK(parse_probe_spec("0x1000:fail:ring=r14", &s, &e) && s.ring_reg == probe_reg_index("r14") && s.name == "fail");
    CHECK(!parse_probe_spec("0x1000:ring=", &s, &e));
    CHECK(!parse_probe_spec("0x1000:ring=zz", &s, &e));
}

void test_safe_read() {
    FakeMem m;
    uint8_t buf[64];
    SafeReadResult r = safe_read(m.fn(), 0x100010, buf, 16);
    CHECK(r.status == ReadStatus::Ok && r.bytes_ok == 16 && buf[0] == 0x10 && buf[15] == 0x1f);
    // Raw small values and the null page never reach the reader.
    m.calls = 0;
    CHECK(safe_read(m.fn(), 0x21, buf, 8).status == ReadStatus::NullPage);
    CHECK(safe_read(m.fn(), 0, buf, 8).status == ReadStatus::NullPage);
    CHECK(safe_read(m.fn(), 0xffff800000000000ull, buf, 8).status == ReadStatus::OutOfRange);
    CHECK(safe_read(m.fn(), 0x00007fffffffffffull, buf, 8).status == ReadStatus::Overflow);
    CHECK(safe_read(m.fn(), 0xffffffffffffffffull, buf, 8).status == ReadStatus::OutOfRange);
    CHECK(m.calls == 0);
    // Unmapped.
    CHECK(safe_read(m.fn(), 0x200000, buf, 8).status == ReadStatus::Unmapped);
    // A range that runs off the end of the mapping: readable prefix reported, page-wise.
    m.lo = 0x100000;
    m.hi = 0x101000;
    std::memset(buf, 0, sizeof(buf));
    r = safe_read(m.fn(), 0x100ff0, buf, 64);
    CHECK(r.status == ReadStatus::Partial && r.bytes_ok == 16 && buf[0] == 0xf0 && buf[15] == 0xff);
    // Zero length and a missing reader are harmless.
    CHECK(safe_read(m.fn(), 0x21, buf, 0).status == ReadStatus::Ok);
    CHECK(safe_read(ProbeReadFn(), 0x100000, buf, 8).status == ReadStatus::Unmapped);
}

void test_format_line() {
    FakeMem m;
    ProbeSpec s;
    std::string e;
    CHECK(parse_probe_spec("0x140001000:fn:args=6:ret:mem=rcx+4,4:mem=rdx,8:mem=r8,4", &s, &e));
    ProbeHit h;
    h.seq = 7;
    h.t_ms = 1234;
    h.thread = 3;
    h.source = "entry";
    h.regs[1] = 0x100100;  // rcx: mapped
    h.regs[2] = 0x21;      // rdx: a raw value, not a pointer
    h.regs[8] = 0x1fffe;   // r8: null page neighbour... below 0x100000 but above 0x10000, unmapped
    h.regs[4] = 0x101000 - 0x40;  // rsp: caller slot and stack args readable
    const std::string line = format_probe_line(s, 0x140001000ull, h, m.fn());
    CHECK(line.find("\"seq\":7") != std::string::npos && line.find("\"thread\":3") != std::string::npos);
    CHECK(line.find("\"src\":\"entry\"") != std::string::npos && line.find("\"name\":\"fn\"") != std::string::npos);
    CHECK(line.find("\"caller\":\"0x") != std::string::npos);
    CHECK(line.find("\"args\":[\"0x100100\",\"0x21\"") != std::string::npos);
    CHECK(line.find("\"ret\":\"pending\"") != std::string::npos);
    CHECK(line.find("\"reg\":\"rcx\",\"off\":4,\"addr\":\"0x100104\",\"len\":4,\"status\":\"ok\",\"hex\":\"04050607\"") !=
          std::string::npos);
    CHECK(line.find("\"reg\":\"rdx\",\"off\":0,\"addr\":\"0x21\",\"len\":8,\"status\":\"null_page\"") != std::string::npos);
    CHECK(line.find("\"reg\":\"r8\"") != std::string::npos && line.find("\"status\":\"unmapped\"") != std::string::npos);
    CHECK(line.front() == '{' && line.back() == '}' && line.find('\n') == std::string::npos);
    // A bogus stack pointer: no caller, null stack args, still a well-formed line.
    h.regs[4] = 0x21;
    const std::string bad = format_probe_line(s, 0x140001000ull, h, m.fn());
    CHECK(bad.find("\"caller\":null") != std::string::npos && bad.back() == '}');
}

void test_probe_set() {
    ProbeSet set;
    CHECK(!set.active() && set.find(0x1000) == -1);
    std::vector<ProbeSpec> specs(2);
    std::string e;
    CHECK(parse_probe_spec("0x2000:b:max=2:args=1", &specs[0], &e));
    CHECK(parse_probe_spec("0x1000:a:args=2", &specs[1], &e));
    const std::string path = pg6_test::scratch_path("test_guest_probe_out.jsonl");
    set.configure(specs, path, 100);
    CHECK(set.active() && set.size() == 2);
    CHECK(set.find(0x1000) == 0 && set.find(0x2000) == 1 && set.find(0x1800) == -1 && set.find(0x3000) == -1 &&
          set.find(0x10) == -1);
    FakeMem m;
    ProbeHit h;
    h.regs[4] = 0x100100;
    for (int i = 0; i < 5; ++i) {
        if (set.count_hit(1, i % 2 == 0)) set.log_hit(1, h, m.fn());
    }
    CHECK(set.calls(1) == 5 && set.logged(1) == 2 && set.entry_calls(1) == 3);  // max=2: rate limited
    const std::string json = set.to_json();
    CHECK(json.find("\"calls\": 5") != std::string::npos && json.find("\"rate_limited\": 3") != std::string::npos);
    set.clear();
    std::ifstream in(path);
    std::string l1, l2, l3;
    CHECK(std::getline(in, l1) && std::getline(in, l2) && !std::getline(in, l3));
    CHECK(l1.find("\"seq\":1") != std::string::npos && l2.find("\"seq\":2") != std::string::npos);
    in.close();
    std::remove(path.c_str());
    // The global budget limits all probes together.
    std::vector<ProbeSpec> one(1);
    CHECK(parse_probe_spec("0x1000:a", &one[0], &e));
    set.configure(one, "", 3);
    int approved = 0;
    for (int i = 0; i < 10; ++i) approved += set.count_hit(0, false) ? 1 : 0;
    CHECK(approved == 3 && set.calls(0) == 10);
}

void test_frames_and_exit_lines() {
    ProbeFrames f;
    ProbeFrames::Frame out;
    // A nested call chain: A (rsp 0x1000) calls B (0xff0) which calls A again (0xfe0, recursion).
    f.push(0, 0xA, 0x1000, 1);
    f.push(1, 0xB, 0xff0, 2);
    f.push(0, 0xA, 0xfe0, 3);
    CHECK(f.depth() == 3);
    CHECK(f.pop(0xA, 0xfe8, &out) && out.entry_seq == 3 && f.depth() == 2);  // the inner A, not the outer
    CHECK(f.pop(0xB, 0xff8, &out) && out.entry_seq == 2 && out.idx == 1);
    CHECK(f.pop(0xA, 0x1008, &out) && out.entry_seq == 1 && f.depth() == 0);
    // An exit nobody pushed (the entry ran before the probe was armed) stays unpaired.
    CHECK(!f.pop(0xA, 0x1008, &out));
    // An unwind past C and D: they never exit. The caller's exit drops them.
    f.push(0, 0xA, 0x2000, 10);
    f.push(2, 0xC, 0x1ff0, 11);
    f.push(3, 0xD, 0x1fe0, 12);
    CHECK(f.pop(0xA, 0x2008, &out) && out.entry_seq == 10 && f.depth() == 0 && f.dropped() == 2);
    // A stale frame (its owner was unwound) is dropped when a new activation starts above it, so a
    // later exit of the same function at the same depth pairs with the new entry.
    f.push(1, 0xB, 0x3000, 20);
    f.push(1, 0xB, 0x3000, 21);  // same slot again: the first one was unwound
    CHECK(f.depth() == 1 && f.pop(0xB, 0x3008, &out) && out.entry_seq == 21);
    // Wrong rsp: no frame matches, the stack is untouched.
    f.push(0, 0xA, 0x4000, 30);
    CHECK(!f.pop(0xA, 0x4010, &out) && f.depth() == 1);
    // The depth is bounded.
    ProbeFrames deep;
    for (uint64_t i = 0; i < ProbeFrames::kMaxDepth + 10; ++i) deep.push(0, 0xA, 0x100000 - i * 16, i + 1);
    CHECK(deep.depth() == ProbeFrames::kMaxDepth);

    ProbeSpec s;
    std::string e;
    CHECK(parse_probe_spec("0x1000:fn:ret", &s, &e));
    const uint64_t xmm0[2] = {0x3ff0000000000000ull, 0};
    const std::string line = format_probe_exit_line(s, 0x1000, 9, 55, 2, 4, true, 0xdead, xmm0);
    CHECK(line == "{\"seq\":9,\"t_ms\":55,\"thread\":2,\"src\":\"exit\",\"name\":\"fn\",\"addr\":\"0x1000\","
                  "\"entry_seq\":4,\"paired\":true,\"rax\":\"0xdead\",\"xmm0\":[\"0x3ff0000000000000\",\"0x0\"]}");
    const std::string loose = format_probe_exit_line(s, 0x1000, 10, 56, 2, 0, false, 1, xmm0);
    CHECK(loose.find("\"entry_seq\":null,\"paired\":false") != std::string::npos);

    // Through the probe set: the exit line names the entry line's seq.
    ProbeSet set;
    std::vector<ProbeSpec> specs(1);
    CHECK(parse_probe_spec("0x1000:fn:ret", &specs[0], &e));
    const std::string path = pg6_test::scratch_path("test_guest_probe_exit.jsonl");
    set.configure(specs, path, 100);
    FakeMem m;
    ProbeHit h;
    h.regs[4] = 0x100100;
    CHECK(set.count_hit(0, true));
    const uint64_t entry_seq = set.log_hit(0, h, m.fn());
    CHECK(entry_seq == 1);
    set.log_exit(0, 1, 5, entry_seq, true, 0x2a, xmm0);
    set.log_exit(0, 1, 6, 0, false, 0x2b, xmm0);
    CHECK(set.exit_calls(0) == 2 && set.exit_unpaired(0) == 1);
    CHECK(set.to_json().find("\"exit_calls\": 2, \"exit_unpaired\": 1") != std::string::npos);
    set.clear();
    std::ifstream in(path);
    std::string l1, l2, l3, l4;
    CHECK(std::getline(in, l1) && std::getline(in, l2) && std::getline(in, l3) && !std::getline(in, l4));
    CHECK(l2.find("\"src\":\"exit\"") != std::string::npos && l2.find("\"entry_seq\":1") != std::string::npos &&
          l2.find("\"rax\":\"0x2a\"") != std::string::npos);
    CHECK(l3.find("\"paired\":false") != std::string::npos);
    in.close();
    std::remove(path.c_str());
}

// The browser boot has no probe file: a line sink gets every entry and exit line (boot option "probes").
void test_line_sink() {
    ProbeSet set;
    std::vector<ProbeSpec> specs(1);
    std::string e;
    CHECK(parse_probe_spec("0x1000:fn:args=1:ret", &specs[0], &e));
    set.configure(specs, "", 100);
    std::vector<std::string> lines;
    set.set_line_sink([&](std::string_view line) { lines.emplace_back(line); });
    FakeMem m;
    ProbeHit h;
    h.regs[1] = 0x2a;
    CHECK(set.count_hit(0, true));
    const uint64_t seq = set.log_hit(0, h, m.fn());
    const uint64_t xmm0[2] = {0, 0};
    set.log_exit(0, 1, 5, seq, true, 0x7, xmm0);
    CHECK(lines.size() == 2);
    CHECK(lines[0].front() == '{' && lines[0].back() == '}' && lines[0].find("\"name\":\"fn\"") != std::string::npos);
    CHECK(lines[1].find("\"src\":\"exit\"") != std::string::npos && lines[1].back() == '}');
    set.clear();  // drops the sink with the specs
    set.configure(specs, "", 100);
    CHECK(set.count_hit(0, true));
    set.log_hit(0, h, m.fn());
    CHECK(lines.size() == 2);
}

void test_disabled_fast_path_and_bounds() {
    ProbeSet set;
    CHECK(!set.active() && set.size() == 0);
    CHECK(set.find(0) == -1 && set.find(0x140001000ull) == -1 && set.find(UINT64_MAX) == -1);
    CHECK(!set.count_hit(0, true) && !set.count_hit(0, false));
    set.count_filtered(0, true);
    set.count_exit_only(0);
    FakeMem m;
    ProbeHit h;
    CHECK(set.log_hit(0, h, m.fn()) == 0);
    const uint64_t xmm0[2] = {0, 0};
    set.log_exit(0, 1, 0, 1, true, 0, xmm0);
    CHECK(set.to_json().find("\"enabled\": false") != std::string::npos);

    // Binary search path (> 8 probes) and kMaxProbes clamping.
    std::vector<ProbeSpec> many;
    std::string e;
    for (size_t i = 0; i < ProbeSet::kMaxProbes + 10; ++i) {
        ProbeSpec ps;
        char spec_txt[64];
        std::snprintf(spec_txt, sizeof(spec_txt), "0x%zx:p%zu", 0x10000 + (ProbeSet::kMaxProbes + 10 - i) * 0x100, i);
        CHECK(parse_probe_spec(spec_txt, &ps, &e));
        many.push_back(std::move(ps));
    }
    set.configure(many, "", 1000);
    CHECK(set.active() && set.size() == ProbeSet::kMaxProbes);
    CHECK(set.find(0x10000) == -1);  // below min
    CHECK(set.find(0x10000 + 200 * 0x100) == -1);  // above max
    for (size_t i = 0; i < set.size(); ++i) {
        const uint64_t addr = set.address(i);
        CHECK(set.find(addr) == static_cast<long>(i));
        CHECK(set.find(addr + 1) == -1);
    }
    set.clear();
    CHECK(!set.active() && set.size() == 0 && set.find(0x10100) == -1);
}

void test_ring_buffer_wrap_and_concurrency() {
    // ProbeFrames O(1) ring buffer wrap-around and LIFO pop across wrap boundary.
    ProbeFrames f;
    ProbeFrames::Frame out;
    constexpr uint64_t kTotal = ProbeFrames::kMaxDepth + 50;
    for (uint64_t i = 0; i < kTotal; ++i) {
        f.push(static_cast<long>(i % 7), 0x2000 + (i % 13), 0x1000000 - i * 16, i + 1);
    }
    CHECK(f.depth() == ProbeFrames::kMaxDepth);
    CHECK(f.dropped() == 50);
    // Pop newest 100 frames (crosses the ring buffer wrap boundary at 50).
    for (uint64_t k = 0; k < 100; ++k) {
        const uint64_t idx = kTotal - 1 - k;
        const uint64_t rsp = 0x1000000 - idx * 16;
        CHECK(f.pop(0x2000 + (idx % 13), rsp + 8, &out));
        CHECK(out.entry_seq == idx + 1 && out.idx == static_cast<long>(idx % 7));
    }
    CHECK(f.depth() == ProbeFrames::kMaxDepth - 100);
    // Push more frames while head_ != 0 and size_ < kMaxDepth, then pop them back.
    const uint64_t base_rsp = 0x1000000 - (kTotal - 100) * 16;
    for (uint64_t j = 1; j <= 20; ++j) {
        f.push(3, 0x9999, base_rsp - j * 16, 90000 + j);
    }
    for (uint64_t j = 20; j >= 1; --j) {
        CHECK(f.pop(0x9999, base_rsp - j * 16 + 8, &out) && out.entry_seq == 90000 + j);
    }
    // Evicted oldest frame (i = 0) must not match.
    CHECK(!f.pop(0x2000, 0x1000000 + 8, &out));

    // Format edge cases: partial read with ok_bytes + hex, 0 and UINT64_MAX values.
    FakeMem m;
    m.lo = 0x100000;
    m.hi = 0x101000;
    ProbeSpec ps;
    std::string err;
    CHECK(parse_probe_spec("0x1000:edge:args=2:mem=rcx,32", &ps, &err));
    ProbeHit hit;
    hit.seq = 1;
    hit.t_ms = 0;
    hit.thread = 0;
    hit.regs[1] = 0x100ff8;  // 8 readable bytes, 24 unmapped -> Partial
    hit.regs[2] = UINT64_MAX;
    hit.regs[4] = 0;
    const std::string edge_line = format_probe_line(ps, 0x1000, hit, m.fn());
    CHECK(edge_line.find("\"args\":[\"0x100ff8\",\"0xffffffffffffffff\"]") != std::string::npos);
    CHECK(edge_line.find("\"status\":\"partial\",\"ok_bytes\":8,\"hex\":\"f8f9fafbfcfdfeff\"") != std::string::npos);

    // Multi-threaded ProbeSet concurrency and bounded budget check.
    ProbeSet set;
    std::vector<ProbeSpec> specs(4);
    for (int i = 0; i < 4; ++i) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "0x%x:t%d:ret:max=100", 0x3000 + i * 0x100, i);
        CHECK(parse_probe_spec(buf, &specs[i], &err));
    }
    const std::string path = pg6_test::scratch_path("test_guest_probe_mt.jsonl");
    constexpr uint64_t kBudget = 40;
    set.configure(specs, path, kBudget);
    std::vector<std::thread> workers;
    constexpr int kThreads = 4;
    constexpr int kIters = 100;
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t] {
            FakeMem local_mem;
            const ProbeReadFn reader = local_mem.fn();
            const uint64_t xmm0[2] = {static_cast<uint64_t>(t), 0xdeadbeefull};
            for (int i = 0; i < kIters; ++i) {
                const uint64_t va = 0x3000 + static_cast<uint64_t>((t + i) % 4) * 0x100;
                const long idx = set.find(va);
                if (idx >= 0 && set.count_hit(static_cast<size_t>(idx), true)) {
                    ProbeHit ph;
                    ph.t_ms = static_cast<uint64_t>(i);
                    ph.thread = static_cast<uint32_t>(t);
                    ph.source = "entry";
                    ph.regs[4] = 0x100100;
                    const uint64_t seq = set.log_hit(static_cast<size_t>(idx), ph, reader);
                    set.log_exit(static_cast<size_t>(idx), static_cast<uint32_t>(t), static_cast<uint64_t>(i), seq, true,
                                 0x1234, xmm0);
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    uint64_t total_calls = 0, total_logged = 0, total_exits = 0;
    for (size_t i = 0; i < set.size(); ++i) {
        total_calls += set.calls(i);
        total_logged += set.logged(i);
        total_exits += set.exit_calls(i);
    }
    CHECK(total_calls == kThreads * kIters);
    CHECK(total_logged <= kBudget && total_logged > 0);
    CHECK(total_exits == total_logged);
    set.clear();
    std::ifstream in(path);
    std::string line;
    uint64_t file_lines = 0;
    while (std::getline(in, line)) {
        CHECK(!line.empty() && line.front() == '{' && line.back() == '}');
        ++file_lines;
    }
    CHECK(file_lines == total_logged + total_exits);
    in.close();
    std::remove(path.c_str());
}

}  // namespace

int main() {
    test_parse();
    test_when();
    test_caller();
    test_safe_read();
    test_format_line();
    test_probe_set();
    test_frames_and_exit_lines();
    test_line_sink();
    test_disabled_fast_path_and_bounds();
    test_ring_buffer_wrap_and_concurrency();
    if (g_failures == 0) {
        std::puts("test_guest_probe: ok");
    }
    return g_failures == 0 ? 0 : 1;
}
