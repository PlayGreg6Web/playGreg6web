#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "guest/section_tracker.h"

namespace {
int g_failures = 0;
#define CHECK(expr)                                                                            \
    do {                                                                                       \
        if (!(expr)) {                                                                         \
            std::fprintf(stderr, "FAIL [test_section_tracker.cpp:%d]: %s\n", __LINE__, #expr); \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

using playgta6::guest::SectionTracker;

constexpr uint64_t kOpen = 0x140B5B6B0;
constexpr uint64_t kClose = 0x140B5B6F0;

std::string symbol(uint64_t va) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "sub_%llX+0x10", static_cast<unsigned long long>(va - 0x10));
    return buf;
}

bool contains(const std::string& s, const std::string& part) {
    return s.find(part) != std::string::npos;
}

// Off until both VAs are set; unrelated entries are ignored.
void test_off_and_unrelated() {
    SectionTracker t;
    CHECK(!t.active());
    CHECK(!t.on_entry(kOpen, 1, 0x1400, 0, symbol, nullptr));
    CHECK(t.report_json(0, symbol).empty());
    t.configure(kOpen, kClose, 1000);
    CHECK(t.active());
    CHECK(!t.on_entry(0x140000000, 1, 0x1400, 0, symbol, nullptr));
}

// Per-thread LIFO: a nested open closes first; the section left open past report_min_ms is listed
// with its thread, caller and open time; a close with nothing open is counted as unmatched.
void test_open_close_report() {
    SectionTracker t;
    std::vector<std::string> lines;
    const auto log = [&](const std::string& line) { lines.push_back(line); };
    t.configure(kOpen, kClose, 1000, /*log_limit=*/3);
    CHECK(t.on_entry(kOpen, 7, 0x140CC4510, 100, symbol, log));    // outer, stays open
    CHECK(t.on_entry(kOpen, 7, 0x141D83500, 200, symbol, log));    // nested
    CHECK(t.on_entry(kClose, 7, 0x141D83520, 250, symbol, log));   // closes the nested one
    CHECK(t.on_entry(kOpen, 9, 0x142474600, 5000, symbol, log));   // young: below report_min_ms
    CHECK(t.on_entry(kClose, 11, 0x142474620, 5100, symbol, log)); // nothing open on 11
    CHECK(lines.size() == 3);  // log_limit
    CHECK(contains(lines[0], "thread=7 open caller=0x140cc4510 sub_140CC4500+0x10 depth=1"));
    CHECK(contains(lines[2], "thread=7 close") && contains(lines[2], "held=50ms"));

    const std::string r = t.report_json(5500, symbol);
    CHECK(contains(r, "\"opens\": 3, \"closes\": 1, \"unmatched_closes\": 1, \"open_now\": 2"));
    CHECK(contains(r, "\"oldest_open_ms\": 5400"));
    CHECK(contains(r, "{\"thread\": 7, \"caller\": \"0x140cc4510\", \"caller_fn\": \"sub_140CC4500+0x10\", "
                      "\"opened_ms\": 100, \"open_ms\": 5400, \"depth\": 1}"));
    CHECK(!contains(r, "\"thread\": 9"));  // open 500 ms < 1000

    // The outer one closes: nothing old is open any more.
    CHECK(t.on_entry(kClose, 7, 0x140CC4530, 5800, symbol, log));
    const std::string after = t.report_json(5800, symbol);
    CHECK(contains(after, "\"open_now\": 1") && contains(after, "\"open\": []"));
}

}  // namespace

int main() {
    test_off_and_unrelated();
    test_open_close_report();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_section_tracker: ok\n");
    return 0;
}
