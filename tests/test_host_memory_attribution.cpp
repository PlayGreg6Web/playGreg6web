// Host memory attribution of the boot report (os/host_memory_attribution.h): the breakdown with its
// "remaining unattributed" line, the peak tracker, the compile-burst footprint and the report JSON, all
// with fake numbers.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "gpu/guest_resource_kinds.h"
#include "os/host_memory.h"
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
    CHECK(empty.find("\"collect_count\": 0") != std::string::npos);
    p.note(fake_boot());
    const std::string full = host_memory_report_json(p, fake_boot(), f);
    CHECK(full.find("{\"peak\": {") == 0);
    CHECK(full.back() == '}');
}

void test_collect_trigger_policy() {
    // Small single compile below retained threshold does not trigger collect.
    CHECK(!should_collect_after_compile_burst(1, 31 * MiB, 5000, 0, false));
    CHECK(!should_collect_after_compile_burst(0, 0, 5000, 0, false));
    // First qualifying burst triggers even at t_ms == 0 when no previous collect ran.
    CHECK(should_collect_after_compile_burst(2, 0, 0, 0, false));
    CHECK(should_collect_after_compile_burst(1, 32 * MiB, 0, 0, false));
    // Cooldown suppresses immediate repeat collects, then allows once elapsed.
    CHECK(!should_collect_after_compile_burst(4, 128 * MiB, 1000, 1000, true));
    CHECK(!should_collect_after_compile_burst(4, 128 * MiB, 2999, 1000, true));
    CHECK(should_collect_after_compile_burst(4, 128 * MiB, 3000, 1000, true));
    // Clock regression (now < last) is safely treated as within cooldown (no unsigned wraparound).
    CHECK(!should_collect_after_compile_burst(4, 128 * MiB, 500, 1000, true));
    // Custom cooldown works.
    CHECK(!should_collect_after_compile_burst(2, 0, 1499, 1000, true, 500));
    CHECK(should_collect_after_compile_burst(2, 0, 1500, 1000, true, 500));

    // Periodic high-water pressure policy (>= 6 GiB, 15 s cooldown).
    CHECK(!should_collect_on_periodic_pressure(6 * GiB - 1, 0, 0, false));
    CHECK(should_collect_on_periodic_pressure(6 * GiB, 0, 0, false));
    CHECK(!should_collect_on_periodic_pressure(8 * GiB, 15999, 1000, true));
    CHECK(should_collect_on_periodic_pressure(8 * GiB, 16000, 1000, true));
    CHECK(!should_collect_on_periodic_pressure(8 * GiB, 500, 1000, true));
}

void test_compile_footprint_note_collect() {
    CompileFootprint f;
    f.observe(3, 5 * GiB, 1000);
    f.observe(3, 6 * GiB, 1500);
    f.observe(0, 5 * GiB + 900 * MiB, 2000);
    CHECK(f.bursts() == 1);
    CHECK(f.last_burst_max_active() == 3);
    CHECK(f.last_retained_delta() == 900 * MiB);
    CHECK(f.max_retained_delta() == 900 * MiB);
    CHECK(f.sum_retained_delta() == 900 * MiB);

    // Forced collect reclaims 800 MiB -> post-collect retained drops from 900 MiB to 100 MiB.
    f.note_collect(1, true, 5 * GiB + 900 * MiB, 5 * GiB + 100 * MiB);
    CHECK(f.collect_count() == 1);
    CHECK(f.collect_reclaimed_bytes() == 800 * MiB);
    CHECK(f.last_retained_delta() == 100 * MiB);
    CHECK(f.max_retained_delta() == 100 * MiB);
    CHECK(f.sum_retained_delta() == 100 * MiB);
    const std::string j1 = f.json();
    CHECK(j1.find("\"collect_count\": 1") != std::string::npos);
    CHECK(j1.find("\"collect_reclaimed_bytes\": 838860800") != std::string::npos);

    // Second burst where collect reclaims past the opening commit -> post-collect retained clamps to 0
    // and max_retained_delta restores burst 1's 100 MiB.
    f.observe(2, 5 * GiB + 100 * MiB, 5000);
    f.observe(0, 5 * GiB + 600 * MiB, 5500);
    CHECK(f.bursts() == 2 && f.max_retained_delta() == 500 * MiB);
    f.note_collect(2, true, 5 * GiB + 600 * MiB, 5 * GiB);
    CHECK(f.collect_count() == 2);
    CHECK(f.collect_reclaimed_bytes() == 1400 * MiB);
    CHECK(f.last_retained_delta() == 0);
    CHECK(f.max_retained_delta() == 100 * MiB);
    CHECK(f.sum_retained_delta() == 100 * MiB);

    // Stale burst id or unavailable post-collect sample still increments collect_count safely.
    f.note_collect(1, true, 5 * GiB + 200 * MiB, 5 * GiB + 100 * MiB);
    CHECK(f.collect_count() == 3 && f.collect_reclaimed_bytes() == 1500 * MiB);
    CHECK(f.last_retained_delta() == 0 && f.max_retained_delta() == 100 * MiB);
    f.note_collect(2, false, 0, 0);
    CHECK(f.collect_count() == 4 && f.collect_reclaimed_bytes() == 1500 * MiB);
}

std::atomic<int> g_mock_collect_calls{0};
std::atomic<int> g_mock_collect_forced{0};
void mock_collect_provider(bool force) {
    g_mock_collect_calls.fetch_add(1, std::memory_order_relaxed);
    if (force) g_mock_collect_forced.fetch_add(1, std::memory_order_relaxed);
}

void test_host_memory_compile_observe_collect() {
    // 1. Safe no-op when no collector is registered (e.g. Emscripten / non-mimalloc builds).
    set_host_alloc_collect_provider(nullptr);
    CHECK(!host_alloc_collect(true));
    CHECK(!host_alloc_collect(false));
    host_memory_compile_observe(2);
    host_memory_compile_observe(0);
    const std::string r0 = host_memory_report_json_now();
    CHECK(r0.find("\"collect_count\": 0") != std::string::npos);

    // 2. Registering a collector enables direct host_alloc_collect(...) calls.
    g_mock_collect_calls.store(0, std::memory_order_relaxed);
    g_mock_collect_forced.store(0, std::memory_order_relaxed);
    set_host_alloc_collect_provider(&mock_collect_provider);
    CHECK(host_alloc_collect(true));
    CHECK(host_alloc_collect(false));
    CHECK(g_mock_collect_calls.load(std::memory_order_relaxed) == 2);
    CHECK(g_mock_collect_forced.load(std::memory_order_relaxed) == 1);

    // 3. Single small compile (max_in_flight == 1, no 32 MiB jump) does not invoke collector.
    g_mock_collect_calls.store(0, std::memory_order_relaxed);
    g_mock_collect_forced.store(0, std::memory_order_relaxed);
    host_memory_compile_observe(1);
    host_memory_compile_observe(0);
    CHECK(g_mock_collect_calls.load(std::memory_order_relaxed) == 0);
    CHECK(host_memory_report_json_now().find("\"collect_count\": 0") != std::string::npos);

    // 4. Closing a multi-compile burst (max_in_flight >= 2) invokes collector(true) and increments collect_count.
    host_memory_compile_observe(2);
    host_memory_compile_observe(3);
    host_memory_compile_observe(0);
    CHECK(g_mock_collect_calls.load(std::memory_order_relaxed) == 1);
    CHECK(g_mock_collect_forced.load(std::memory_order_relaxed) == 1);
    CHECK(host_memory_report_json_now().find("\"collect_count\": 1") != std::string::npos);

    // 5. Immediate back-to-back burst is rate-limited by the 2000 ms cooldown.
    host_memory_compile_observe(4);
    host_memory_compile_observe(0);
    CHECK(g_mock_collect_calls.load(std::memory_order_relaxed) == 1);
    CHECK(host_memory_report_json_now().find("\"collect_count\": 1") != std::string::npos);

    // Clean up global provider.
    set_host_alloc_collect_provider(nullptr);
    CHECK(!host_alloc_collect(true));
}

// The guest's D3D12 resources by kind (gpu/guest_resource_kinds.h) and the member the report appends.
void test_guest_resources() {
    using namespace playgta6::gpu::d3d12_guest;
    GuestResKindTable t{};
    t[static_cast<size_t>(GuestResKind::BufferCommittedGpu)] = {2, 300};
    t[static_cast<size_t>(GuestResKind::BufferAtAddress)] = {1, 4096};
    t[static_cast<size_t>(GuestResKind::TextureRenderTarget)] = {1, 64};
    t[static_cast<size_t>(GuestResKind::TextureOther)] = {3, 36};
    const std::string m = guest_resources_json_member(t, 5, 777);
    CHECK(m.find("\"guest_resources\": {\"buffer_committed_gpu\": {\"count\": 2, \"bytes\": 300}") == 0);
    CHECK(m.find("\"buffer_at_address\": {\"count\": 1, \"bytes\": 4096}") != std::string::npos);
    CHECK(m.find("\"texture_depth\": {\"count\": 0, \"bytes\": 0}") != std::string::npos);
    CHECK(m.find("\"buffer_bytes\": 4396, \"texture_bytes_estimate\": 100, \"heaps\": 5, \"upload_bytes\": 777}") != std::string::npos);
    for (size_t i = 0; i < kGuestResKindCount; ++i) CHECK(std::strcmp(guest_res_kind_name(i), "unknown") != 0);
    CHECK(guest_res_kind_is_buffer(static_cast<size_t>(GuestResKind::BufferReserved)));
    CHECK(!guest_res_kind_is_buffer(static_cast<size_t>(GuestResKind::TextureDepth)));

    // The provider's members land inside the report object, after the compile block.
    set_host_memory_extra_provider([]() -> std::string { return "\"extra_test\": 1"; });
    const std::string with = host_memory_report_json_now();
    CHECK(with.find("\"compile\": {") != std::string::npos);
    CHECK(with.size() > 18 && with.compare(with.size() - 18, 18, ", \"extra_test\": 1}") == 0);
    set_host_memory_extra_provider([]() -> std::string { return std::string(); });  // nothing to add: untouched
    const std::string without = host_memory_report_json_now();
    CHECK(without.find("extra_test") == std::string::npos && without.back() == '}');
    set_host_memory_extra_provider(nullptr);
}

}  // namespace

int main() {
    test_guest_resources();
    test_breakdown();
    test_breakdown_clamps_and_fallbacks();
    test_sample_json();
    test_parse_mi_stat_line();
    test_peak_tracker();
    test_compile_footprint();
    test_report_json();
    test_collect_trigger_policy();
    test_compile_footprint_note_collect();
    test_host_memory_compile_observe_collect();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_host_memory_attribution: ok");
    return 0;
}
