// Host memory attribution of the boot report (os/host_memory_attribution.h): the breakdown with its
// "remaining unattributed" line, the peak tracker, the compile-burst footprint and the report JSON, all
// with fake numbers.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "os/host_memory_attribution.h"

namespace {

int g_failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

using namespace playgta6::os;

constexpr uint64_t GiB = 1ull << 30;
constexpr uint64_t MiB = 1ull << 20;

// A boot shaped like the #663 finding: 21 GiB private, ~10 GiB of it the arena.
HostMemorySample fake_boot() {
    HostMemorySample s;
    s.t_ms = 90000;
    s.private_bytes = 21 * GiB;
    s.working_set = 18 * GiB;
    s.peak_private = 22 * GiB;
    s.have_commit_map = true;
    s.arena_private = 10 * GiB;
    s.other_private = 11 * GiB;
    s.mi.valid = true;
    s.mi.committed = 3 * GiB;
    s.mi.peak_committed = 4 * GiB;
    s.mi.reserved = 4 * GiB;
    s.mi.peak_reserved = 5 * GiB;
    std::snprintf(s.mi.reserved_line, sizeof(s.mi.reserved_line), "%s", "reserved: 4.0 GiB");
    std::snprintf(s.mi.committed_line, sizeof(s.mi.committed_line), "%s", "committed: 3.0 GiB");
    s.stacks.valid = true;
    s.stacks.threads = 120;
    s.stacks.reserved = 200 * MiB;
    s.stacks.committed = 40 * MiB;
    s.stacks.largest_reserved = 8 * MiB;
    s.have_gpu = true;
    s.gpu_local_usage = 6 * GiB;
    s.gpu_local_budget = 14 * GiB;
    s.gpu_nonlocal_usage = 2 * GiB;
    s.gpu_nonlocal_budget = 30 * GiB;
    s.journal_bytes = 1117 * MiB;  // 1.09 GiB
    s.shadow_resident = 256 * MiB;
    s.shader_pack_index = 100 * MiB;
    s.stage_reflection = 40 * MiB;
    return s;
}

void test_breakdown() {
    const HostMemorySample s = fake_boot();
    const HostMemoryBreakdown b = host_memory_breakdown(s);
    CHECK(b.private_bytes == 21 * GiB);
    CHECK(b.arena == 10 * GiB);
    CHECK(b.outside_arena == 11 * GiB);
    CHECK(b.mimalloc == 3 * GiB);
    CHECK(b.stacks == 40 * MiB);
    CHECK(b.remaining == 11 * GiB - 3 * GiB - 40 * MiB);
    // The named holders live inside mimalloc and are not subtracted twice.
    CHECK(b.named_in_mimalloc == (1117 + 256 + 100 + 40) * MiB);
    CHECK(b.mimalloc_other == 3 * GiB - b.named_in_mimalloc);
    CHECK(b.mimalloc + b.stacks + b.remaining == b.outside_arena);
}

void test_breakdown_clamps_and_fallbacks() {
    // mimalloc larger than what is outside the arena (a stale / racing sample): clamped, never underflows.
    HostMemorySample s = fake_boot();
    s.mi.committed = 50 * GiB;
    HostMemoryBreakdown b = host_memory_breakdown(s);
    CHECK(b.mimalloc == 11 * GiB && b.stacks == 0 && b.remaining == 0);
    CHECK(b.named_in_mimalloc <= b.mimalloc);
    // Named holders larger than mimalloc's commit: clamped to it, mimalloc_other 0.
    s = fake_boot();
    s.mi.committed = 100 * MiB;
    b = host_memory_breakdown(s);
    CHECK(b.named_in_mimalloc == 100 * MiB && b.mimalloc_other == 0);
    // No commit map (arena range unknown): everything counts as outside the arena.
    s = fake_boot();
    s.have_commit_map = false;
    b = host_memory_breakdown(s);
    CHECK(b.arena == 0 && b.outside_arena == 21 * GiB);
    // No mimalloc / stacks (non-Windows or no provider): everything outside the arena stays unattributed.
    s = fake_boot();
    s.mi = HostAllocStats{};
    s.stacks = ThreadStackSummary{};
    b = host_memory_breakdown(s);
    CHECK(b.mimalloc == 0 && b.stacks == 0 && b.remaining == 11 * GiB);
}

void test_sample_json() {
    const std::string j = host_memory_sample_json(fake_boot());
    CHECK(j.find("\"private\": 22548578304") != std::string::npos);  // 21 GiB
    CHECK(j.find("\"guest_arena\": 10737418240") != std::string::npos);
    CHECK(j.find("\"mimalloc\": 3221225472") != std::string::npos);
    CHECK(j.find("\"mimalloc_journal\": 1171259392") != std::string::npos);
    CHECK(j.find("\"thread_stacks\": 41943040") != std::string::npos);
    CHECK(j.find("\"remaining_unattributed\": 8547991552") != std::string::npos);
    CHECK(j.find("\"peak_committed\": 4294967296") != std::string::npos);
    CHECK(j.find("\"reserved\": 4294967296, \"peak_reserved\": 5368709120") != std::string::npos);
    CHECK(j.find("\"reserved_line\": \"reserved: 4.0 GiB\"") != std::string::npos);
    CHECK(j.find("\"count\": 120") != std::string::npos);
    CHECK(j.find("\"nonlocal_usage\": 2147483648") != std::string::npos);
    CHECK(j.back() == '}');

    HostMemorySample none;
    none.private_bytes = GiB;
    const std::string n = host_memory_sample_json(none);
    CHECK(n.find("\"commit_map\": null") != std::string::npos);
    CHECK(n.find("\"mimalloc\": null") != std::string::npos);
    CHECK(n.find("\"threads\": null") != std::string::npos);
    CHECK(n.find("\"gpu\": null") != std::string::npos);
    CHECK(n.find("\"remaining_unattributed\": 1073741824") != std::string::npos);

    // Quotes and backslashes in the captured mimalloc lines must not break the JSON.
    HostMemorySample q = fake_boot();
    std::snprintf(q.mi.reserved_line, sizeof(q.mi.reserved_line), "%s", "re\"served\\ 1");
    CHECK(host_memory_sample_json(q).find("\"reserved_line\": \"re\\\"served\\\\ 1\"") != std::string::npos);
}

void test_parse_mi_stat_line() {
    uint64_t peak = 0, total = 0, cur = 0;
    // The lines of a real boot's mi_stats_print_out (peak, total, current columns).
    CHECK(parse_mi_stat_line("committed:     9.3 GiB   136.7 GiB     9.1 GiB                          ", &peak, &total, &cur));
    // 9.3 / 136.7 / 9.1 GiB (the text carries one decimal, so within 0.01 GiB)
    CHECK(peak > 9.29 * GiB && peak < 9.31 * GiB);
    CHECK(total > 136.69 * GiB && total < 136.71 * GiB);
    CHECK(cur > 9.09 * GiB && cur < 9.11 * GiB);
    CHECK(parse_mi_stat_line("reserved:    11.0 GiB    11.0 GiB    11.0 GiB", &peak, &total, &cur));
    CHECK(peak == 11 * GiB && cur == 11 * GiB);
    CHECK(parse_mi_stat_line("committed: 512 KiB 2 MiB 0 B", &peak, &total, &cur));
    CHECK(peak == 512 * 1024 && total == 2 * MiB && cur == 0);
    CHECK(parse_mi_stat_line("committed: 0 0 7", &peak, &total, &cur) && cur == 7);  // unit-less zero columns
    CHECK(!parse_mi_stat_line("committed: 9.3 GiB", &peak, &total, &cur));
    CHECK(!parse_mi_stat_line("", &peak, &total, &cur));
    CHECK(!parse_mi_stat_line("no colon here 1 2 3", &peak, &total, &cur));
}

void test_peak_tracker() {
    HostMemoryPeak p;
    CHECK(!p.have());
    HostMemorySample a = fake_boot();
    a.private_bytes = 5 * GiB;
    a.t_ms = 1000;
    HostMemorySample b = fake_boot();
    b.private_bytes = 23 * GiB;
    b.t_ms = 2000;
    HostMemorySample c = fake_boot();
    c.private_bytes = 20 * GiB;
    c.t_ms = 3000;
    p.note(a);
    p.note(b);
    p.note(c);
    CHECK(p.have() && p.peak().t_ms == 2000 && p.peak().private_bytes == 23 * GiB);
}

void test_compile_footprint() {
    CompileFootprint f;
    f.observe(0, 5 * GiB, 100);  // idle: nothing opens
    CHECK(!f.is_open() && f.bursts() == 0);
    f.observe(3, 5 * GiB, 1000);  // burst opens at 5 GiB
    CHECK(f.is_open());
    f.observe(8, 9 * GiB, 2000);
    f.observe(2, 14 * GiB, 3000);  // transient peak: +9 GiB
    f.observe(0, 6 * GiB, 4000);   // closes; 1 GiB stayed
    CHECK(!f.is_open() && f.bursts() == 1);
    CHECK(f.max_peak_delta() == 9 * GiB);
    CHECK(f.sum_retained_delta() == 1 * GiB);
    // A second, smaller burst: sums grow, the maxima stay.
    f.observe(1, 6 * GiB, 5000);
    f.observe(0, 7 * GiB, 5500);
    CHECK(f.bursts() == 2 && f.max_peak_delta() == 9 * GiB && f.sum_retained_delta() == 2 * GiB);
    // Memory that dropped below the opening commit counts as 0 retained, not an underflow.
    f.observe(1, 8 * GiB, 6000);
    f.observe(0, 7 * GiB, 6500);
    CHECK(f.bursts() == 3 && f.sum_retained_delta() == 2 * GiB);
    const std::string j = f.json();
    CHECK(j.find("\"bursts\": 3") != std::string::npos);
    CHECK(j.find("\"max_in_flight\": 8") != std::string::npos);
    CHECK(j.find("\"max_peak_delta\": 9663676416") != std::string::npos);
    CHECK(j.find("\"max_burst_ms\": 3000") != std::string::npos);
    CHECK(j.find("\"max_burst_base_private\": 5368709120") != std::string::npos);
    CHECK(j.find("\"max_retained_delta\": 1073741824") != std::string::npos);
    CHECK(j.find("\"open\": false") != std::string::npos);
}

void test_report_json() {
    HostMemoryPeak p;
    CompileFootprint f;
    const std::string empty = host_memory_report_json(p, fake_boot(), f);
    CHECK(empty.find("{\"peak\": null, \"end\": {") == 0);
    CHECK(empty.find("\"compile\": {\"bursts\": 0") != std::string::npos);
    p.note(fake_boot());
    const std::string full = host_memory_report_json(p, fake_boot(), f);
    CHECK(full.find("{\"peak\": {") == 0);
    CHECK(full.back() == '}');
}

}  // namespace

int main() {
    test_breakdown();
    test_breakdown_clamps_and_fallbacks();
    test_sample_json();
    test_parse_mi_stat_line();
    test_peak_tracker();
    test_compile_footprint();
    test_report_json();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_host_memory_attribution: ok");
    return 0;
}
