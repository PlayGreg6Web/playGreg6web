// --profile-split-ms window splitting (guest/profile_windows.h) and the executor's slow-create
// counters (gpu/native_exec/create_time_model.h). Pure logic, no host calls.
#include <cstdio>
#include <string>
#include <vector>

#include "gpu/native_exec/create_time_model.h"
#include "guest/profile_windows.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

using namespace playgta6::guest;
using playgta6::gpu::native_exec::CreateTimeStats;
using playgta6::gpu::native_exec::kSlowCreateNs;

using Splits = std::vector<uint64_t>;

void test_parse() {
    Splits s;
    CHECK(parse_profile_splits("5000", s) && s == Splits{5000});
    CHECK(parse_profile_splits("9000,3000,6000", s) && s == (Splits{3000, 6000, 9000}));
    CHECK(parse_profile_splits("0x10,32", s) && s == (Splits{16, 32}));
    CHECK(parse_profile_splits("100,100,200", s) && s == (Splits{100, 200}));  // duplicates collapse

    // Bad input fails and leaves the previous value alone.
    s = {1, 2};
    for (const char* bad : {"", ",", "100,", ",100", "100,,200", "abc", "100,x", "12ms"}) {
        CHECK(!parse_profile_splits(bad, s));
        CHECK(s == (Splits{1, 2}));
    }
}

void test_parse_cap() {
    auto list = [](size_t n) {
        std::string out;
        for (size_t i = 0; i < n; ++i) out += (i ? "," : "") + std::to_string((i + 1) * 100);
        return out;
    };
    Splits s;
    CHECK(parse_profile_splits(list(kMaxProfileSplits), s) && s.size() == kMaxProfileSplits);
    s = {7};
    CHECK(!parse_profile_splits(list(kMaxProfileSplits + 1), s));
    CHECK(s == Splits{7});
    // Duplicates do not count against the cap: they are one file.
    CHECK(parse_profile_splits(list(kMaxProfileSplits) + ",100,100", s) && s.size() == kMaxProfileSplits);
}

void test_window_index() {
    const Splits s{1000, 2000};
    CHECK(profile_window_index(s, 0) == 0);
    CHECK(profile_window_index(s, 999) == 0);
    CHECK(profile_window_index(s, 1000) == 1);  // a split point starts the next window
    CHECK(profile_window_index(s, 1999) == 1);
    CHECK(profile_window_index(s, 2000) == 2);
    CHECK(profile_window_index(s, UINT64_MAX) == 2);
    CHECK(profile_window_index(Splits{}, 12345) == 0);
}

void test_labels() {
    const Splits s{1000, 2000};
    CHECK(profile_window_label(s, 0, 0) == "0-1000ms");
    CHECK(profile_window_label(s, 500, 0) == "500-1000ms");  // window 0 starts at --profile-start-ms
    CHECK(profile_window_label(s, 500, 1) == "1000-2000ms");
    CHECK(profile_window_label(s, 500, 2) == "2000-endms");
}

void test_samples_land_in_window() {
    const Splits s{1000, 2000};
    ProfileWindows w;
    w.configure(s.size(), 100);
    CHECK(w.size() == 3);

    // (run time, stack): the sample at exactly 1000 / 2000 goes to the window that starts there.
    const std::vector<std::pair<uint64_t, std::string>> samples = {
        {10, "a;b"}, {999, "a;b"}, {1000, "a;c"}, {1500, "a;c"}, {1999, "a;d"}, {2000, "a;e"}, {5000, "a;e"}, {5001, "a;b"}};
    for (const auto& [ms, stack] : samples) w.add(profile_window_index(s, ms), stack);

    CHECK(w.window(0).size() == 1 && w.window(0).at("a;b") == 2);
    CHECK(w.window(1).size() == 2 && w.window(1).at("a;c") == 2 && w.window(1).at("a;d") == 1);
    CHECK(w.window(2).size() == 2 && w.window(2).at("a;e") == 2 && w.window(2).at("a;b") == 1);
    CHECK(w.text(0) == "a;b 2\n");
    CHECK(w.text(1) == "a;c 2\na;d 1\n");
    CHECK(w.dropped() == 0);

    // A window with no samples is still there, empty.
    ProfileWindows e;
    e.configure(2, 100);
    e.add(0, "x");
    CHECK(e.size() == 3 && e.text(1).empty() && e.text(2).empty());

    // An out-of-range window is ignored, not written out of bounds.
    e.add(3, "x");
    CHECK(e.size() == 3 && e.dropped() == 0);
}

void test_key_cap() {
    ProfileWindows w;
    w.configure(1, 2);  // two distinct stacks per window
    w.add(0, "a");
    w.add(0, "b");
    w.add(0, "c");  // new stack past the bound: dropped
    w.add(0, "a");  // a known stack keeps counting
    w.add(1, "c");  // the bound is per window
    CHECK(w.window(0).size() == 2 && w.window(0).at("a") == 2 && w.window(0).count("c") == 0);
    CHECK(w.window(1).at("c") == 1);
    CHECK(w.dropped() == 1);

    // No split points -> no windows, so no extra files.
    ProfileWindows none;
    none.configure(0, 10);
    none.add(0, "a");
    CHECK(none.size() == 0);
}

void test_file_count_cap() {
    // The most files one run can write: every split point plus the trailing window.
    Splits s;
    std::string list;
    for (size_t i = 1; i <= kMaxProfileSplits; ++i) list += (i > 1 ? "," : "") + std::to_string(i * 10);
    CHECK(parse_profile_splits(list, s));
    ProfileWindows w;
    w.configure(s.size(), 10);
    CHECK(w.size() == kMaxProfileSplits + 1);
}

void test_slow_create_counter() {
    CreateTimeStats c;
    c.note(0);
    c.note(kSlowCreateNs - 1);  // just under 1 ms: counted in the total, not slow
    CHECK(c.total_ns == kSlowCreateNs - 1 && c.slow == 0 && c.slow_ns == 0);

    c.note(kSlowCreateNs);  // exactly 1 ms is slow
    CHECK(c.slow == 1 && c.slow_ns == kSlowCreateNs);

    c.note(5 * kSlowCreateNs);
    CHECK(c.slow == 2 && c.slow_ns == 6 * kSlowCreateNs);
    CHECK(c.total_ns == (kSlowCreateNs - 1) + 6 * kSlowCreateNs);
    CHECK(c.slow_ns <= c.total_ns);
}

}  // namespace

int main() {
    test_parse();
    test_parse_cap();
    test_window_index();
    test_labels();
    test_samples_land_in_window();
    test_key_cap();
    test_file_count_cap();
    test_slow_create_counter();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_profile_windows: %d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_profile_windows: ok");
    return 0;
}
