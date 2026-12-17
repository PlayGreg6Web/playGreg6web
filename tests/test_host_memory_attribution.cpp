// Host memory attribution of the boot report (os/host_memory_attribution.h): the breakdown with its
// "remaining unattributed" line, the peak tracker, the compile-burst footprint and the report JSON, all
// with fake numbers.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>


#include "gpu/cmd_encoder.h"
#include "gpu/descriptor_heap.h"
#include "gpu/guest_resource_kinds.h"
#include "os/host_alloc_purge.h"
#include "os/host_memory.h"
#include "os/host_memory_attribution.h"
#include "os/thread_name.h"
#include "os/win32_kernel.h"
#include "os/win32_sync.h"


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

void test_thread_attribution_helpers() {
    // Native-only tag classification: only explicit harness/prewarm/executor/Dawn tags are excluded.
    CHECK(is_native_only_thread_name("pg6-native-parity"));
    CHECK(is_native_only_thread_name("pg6-native-watchdog"));
    CHECK(is_native_only_thread_name("pg6-native-input"));
    CHECK(is_native_only_thread_name("pg6-native-profiler"));
    CHECK(is_native_only_thread_name("pg6-prewarm"));
    CHECK(is_native_only_thread_name("pg6-shader-worker"));
    CHECK(is_native_only_thread_name("pg6-live-pump"));
    CHECK(is_native_only_thread_name("pg6-host-input"));
    CHECK(is_native_only_thread_name("pg6-input-script"));
    CHECK(is_native_only_thread_name("pg6-audio-out"));
    CHECK(is_native_only_thread_name("PG6-NATIVE-CUSTOM"));
    CHECK(is_native_only_thread_name("DawnWorker"));

    // Unnamed threads and all guest / runtime/os / runtime/gpu threads must NEVER be excluded.
    CHECK(!is_native_only_thread_name(""));
    CHECK(!is_native_only_thread_name("pg6-guest-thread"));
    CHECK(!is_native_only_thread_name("pg6-xtask-pool"));
    CHECK(!is_native_only_thread_name("pg6-xtask-worker"));
    CHECK(!is_native_only_thread_name("pg6-delay-timer"));
    CHECK(!is_native_only_thread_name("pg6-xma"));
    CHECK(!is_native_only_thread_name("pg6-mmdevice"));
    CHECK(!is_native_only_thread_name("pg6-gameinput"));
    CHECK(!is_native_only_thread_name("pg6-lag-publisher"));
    CHECK(!is_native_only_thread_name("pg6-readback-poller"));
    CHECK(!is_native_only_thread_name("pg6-frame-events"));

    // MSVC dynamic CRT trampoline DLLs vs external OS / GPU driver DLLs.
    CHECK(is_crt_thread_trampoline_module("ucrtbase.dll"));
    CHECK(is_crt_thread_trampoline_module("UCRTBASED.DLL"));
    CHECK(is_crt_thread_trampoline_module("msvcp140.dll"));
    CHECK(is_crt_thread_trampoline_module("vcruntime140.dll"));
    CHECK(!is_crt_thread_trampoline_module("nvwgf2umx.dll"));
    CHECK(!is_crt_thread_trampoline_module("d3d12core.dll"));
    CHECK(!is_crt_thread_trampoline_module("dxgi.dll"));
    CHECK(!is_crt_thread_trampoline_module("ntdll.dll"));
    CHECK(!is_crt_thread_trampoline_module("mmdevapi.dll"));
    CHECK(!is_crt_thread_trampoline_module("msvcrt.dll"));

    // Wasm-equivalent calculation: (exe - native_only) floored at guest_threads; fallback to total when exe == 0.
    CHECK(compute_wasm_equivalent_threads(90, 57, 3, 52) == 54);
    CHECK(compute_wasm_equivalent_threads(90, 50, 3, 66) == 66);
    CHECK(compute_wasm_equivalent_threads(10, 2, 5, 1) == 1);
    CHECK(compute_wasm_equivalent_threads(10, 2, 5, 0) == 0);
    CHECK(compute_wasm_equivalent_threads(70, 0, 0, 0) == 70);
    CHECK(compute_wasm_equivalent_threads(50, 0, 0, 65) == 65);

    // Zero-alloc per-module accumulation, lowercasing, sorting, and top-8 truncation.
    ThreadModuleCount mods[16] = {};
    uint32_t mod_count = 0;
    for (int i = 0; i < 18; ++i) record_thread_module(mods, mod_count, 16, "NVWGF2UMX.DLL");
    for (int i = 0; i < 6; ++i) record_thread_module(mods, mod_count, 16, "d3d12core.dll");
    for (int i = 0; i < 7; ++i) record_thread_module(mods, mod_count, 16, "ntdll.dll");
    for (int i = 0; i < 2; ++i) record_thread_module(mods, mod_count, 16, "MMDevApi.dll");
    for (int i = 0; i < 2; ++i) record_thread_module(mods, mod_count, 16, "combase.dll");
    record_thread_module(mods, mod_count, 16, "dxgi.dll");
    record_thread_module(mods, mod_count, 16, "rpcrt4.dll");
    record_thread_module(mods, mod_count, 16, "sechost.dll");
    record_thread_module(mods, mod_count, 16, "winmm.dll");
    record_thread_module(mods, mod_count, 16, "ucrtbase.dll");

    ThreadStackSummary summary;
    summary.valid = true;
    summary.threads = 90;
    summary.guest_threads = 52;
    summary.exe_threads = 57;
    summary.native_only_threads = 3;
    summary.external_dll_threads = 33;
    summary.wasm_equivalent_threads = 54;
    finalize_top_thread_modules(mods, mod_count, summary);
    CHECK(summary.top_module_count == kMaxThreadModules);
    CHECK(std::strcmp(summary.top_modules[0].name, "nvwgf2umx.dll") == 0 && summary.top_modules[0].count == 18);
    CHECK(std::strcmp(summary.top_modules[1].name, "ntdll.dll") == 0 && summary.top_modules[1].count == 7);
    CHECK(std::strcmp(summary.top_modules[2].name, "d3d12core.dll") == 0 && summary.top_modules[2].count == 6);
    // Tie-break at count == 2: combase.dll < mmdevapi.dll
    CHECK(std::strcmp(summary.top_modules[3].name, "combase.dll") == 0 && summary.top_modules[3].count == 2);
    CHECK(std::strcmp(summary.top_modules[4].name, "mmdevapi.dll") == 0 && summary.top_modules[4].count == 2);

    HostMemorySample sample = fake_boot();
    sample.stacks = summary;
    const std::string j = host_memory_sample_json(sample);
    CHECK(j.find("\"count\": 90, \"wasm_equivalent\": 54, \"guest\": 52, \"exe\": 57, "
                 "\"native_only\": 3, \"external_dll\": 33") != std::string::npos);
    CHECK(j.find("\"by_module\": {\"nvwgf2umx.dll\": 18, \"ntdll.dll\": 7, \"d3d12core.dll\": 6") != std::string::npos);
}

struct GuestWaitArg {
    win32::Handle gate = win32::kNullHandle;
    std::atomic<uint32_t>* ready = nullptr;
};

uint32_t guest_wait_proc(void* raw) {
    auto* arg = static_cast<GuestWaitArg*>(raw);
    arg->ready->fetch_add(1, std::memory_order_release);
    win32::WaitForSingleObject(arg->gate, 5000u);
    return 0;
}

void test_live_guest_thread_counter_and_snapshot() {
    CHECK(win32::live_guest_thread_count() == 0);
    const win32::Handle gate = win32::CreateEventA(nullptr, true, false, nullptr);
    CHECK(gate != win32::kNullHandle);

    std::atomic<uint32_t> ready{0};
    GuestWaitArg arg{gate, &ready};

    // CREATE_SUSPENDED thread must NOT increment live_guest_thread_count until resumed.
    const win32::Handle suspended =
        win32::CreateThread(nullptr, 0, &guest_wait_proc, &arg, win32::CREATE_SUSPENDED, nullptr);
    CHECK(suspended != win32::kNullHandle);
    CHECK(win32::live_guest_thread_count() == 0);

    const win32::Handle active = win32::CreateThread(nullptr, 0, &guest_wait_proc, &arg, 0, nullptr);
    CHECK(active != win32::kNullHandle);
    CHECK(win32::live_guest_thread_count() == 1);

    CHECK(win32::ResumeThread(suspended) == 1);
    CHECK(win32::live_guest_thread_count() == 2);

    while (ready.load(std::memory_order_acquire) < 2) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    // Spawn a tagged native-only thread alongside the 2 guest threads and verify live Windows attribution.
    std::atomic<bool> native_ready{false};
    std::atomic<bool> native_stop{false};
    std::thread native_helper([&] {
        name_this_thread(L"pg6-native-watchdog");
        native_ready.store(true, std::memory_order_release);
        while (!native_stop.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });
    while (!native_ready.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

#if defined(_WIN64)
    ThreadStackSummary live{};
    CHECK(thread_stack_summary(&live));
    CHECK(live.valid);
    CHECK(live.threads >= 4);
    CHECK(live.guest_threads == 2);
    CHECK(live.exe_threads >= 4);
    CHECK(live.native_only_threads >= 1);
    CHECK(live.wasm_equivalent_threads >= 2);
    CHECK(live.wasm_equivalent_threads < live.exe_threads);
    CHECK(live.top_module_count >= 1);
#endif

    native_stop.store(true, std::memory_order_release);
    native_helper.join();

    CHECK(win32::SetEvent(gate));
    CHECK(win32::WaitForSingleObject(active, 5000) == win32::WAIT_OBJECT_0);
    CHECK(win32::WaitForSingleObject(suspended, 5000) == win32::WAIT_OBJECT_0);
    CHECK(win32::live_guest_thread_count() == 0);
    CHECK(win32::CloseHandle(active));
    CHECK(win32::CloseHandle(suspended));
    CHECK(win32::CloseHandle(gate));
}

// Host-heap owners with their own counters: reported per owner in every sample, the running totals follow
// the command encoders' capacity and the descriptor heaps' CPU mirrors.
void test_owners() {
    auto owner = [](HostOwner o) { return host_memory_sample(false).owners[static_cast<size_t>(o)]; };
    HostMemorySample s = fake_boot();
    s.owners[static_cast<size_t>(HostOwner::kShaderWgsl)] = 7 * MiB;
    const std::string j = host_memory_sample_json(s);
    CHECK(j.find("\"owners\": {\"shader_wgsl\": 7340032, \"deferred_pipelines\": 0, \"replay_text\": 0, "
                 "\"live_queue\": 0, \"cmd_encoders\": 0, \"descriptor_mirrors\": 0, "
                 "\"stage_reflection\": 0, \"shader_pack_index\": 0, \"httpfs_block_cache\": 0, "
                 "\"vmem_metadata\": 0, \"xmem_metadata\": 0}") != std::string::npos);

    host_memory_set_owner_bytes(HostOwner::kStageReflection, 4 * MiB);
    host_memory_set_owner_bytes(HostOwner::kShaderPackIndex, 512 * 1024);
    host_memory_set_owner_bytes(HostOwner::kHttpfsBlockCache, 32 * MiB);
    host_memory_set_owner_bytes(HostOwner::kVmemMetadata, 2 * MiB);
    host_memory_set_owner_bytes(HostOwner::kXmemMetadata, 1 * MiB);
    CHECK(owner(HostOwner::kStageReflection) == 4 * MiB);
    CHECK(owner(HostOwner::kShaderPackIndex) == 512 * 1024);
    CHECK(owner(HostOwner::kHttpfsBlockCache) == 32 * MiB);
    CHECK(owner(HostOwner::kVmemMetadata) == 2 * MiB);
    CHECK(owner(HostOwner::kXmemMetadata) == 1 * MiB);
    host_memory_set_owner_bytes(HostOwner::kStageReflection, 0);
    host_memory_set_owner_bytes(HostOwner::kShaderPackIndex, 0);
    host_memory_set_owner_bytes(HostOwner::kHttpfsBlockCache, 0);
    host_memory_set_owner_bytes(HostOwner::kVmemMetadata, 0);
    host_memory_set_owner_bytes(HostOwner::kXmemMetadata, 0);

    host_memory_set_owner_bytes(HostOwner::kLiveQueue, 1234);
    CHECK(owner(HostOwner::kLiveQueue) == 1234);
    host_memory_set_owner_bytes(HostOwner::kLiveQueue, 0);

    const uint64_t enc0 = owner(HostOwner::kCmdEncoders);
    {
        playgta6::gpu::CommandEncoder a;
        a.reserve(1 * MiB);
        CHECK(owner(HostOwner::kCmdEncoders) == enc0 + a.capacity());
        playgta6::gpu::CommandEncoder b(std::move(a));  // moved: the same bytes, counted once
        CHECK(owner(HostOwner::kCmdEncoders) == enc0 + b.capacity());
        a = b;  // a copy allocates its size (0 bytes written: nothing)
        b.reserve(4 * MiB);
        CHECK(owner(HostOwner::kCmdEncoders) == enc0 + a.capacity() + b.capacity());
        b.reset_and_shrink(64 << 10);
        CHECK(b.capacity() == (64u << 10) && owner(HostOwner::kCmdEncoders) == enc0 + a.capacity() + b.capacity());
        b = std::move(a);
        CHECK(owner(HostOwner::kCmdEncoders) == enc0 + b.capacity());
    }
    CHECK(owner(HostOwner::kCmdEncoders) == enc0);

    using namespace playgta6::gpu::d3d12_state;
    const uint64_t desc0 = owner(HostOwner::kDescriptorMirrors);
    DescriptorHeapRegistry reg;
    DescriptorHeapDesc d;
    d.type = DescriptorHeapType::CbvSrvUav;
    d.num_descriptors = 4096;
    DescriptorHeap* h = nullptr;
    CHECK(reg.create_heap(d, &h) == Status::Ok && h != nullptr);
    const uint64_t dir_bytes = h->mirror_bytes();
    CHECK(h->allocated_page_count() == 0);
    CHECK(dir_bytes > 0 && dir_bytes < 4096 * sizeof(ViewDescriptor));
    CHECK(owner(HostOwner::kDescriptorMirrors) == desc0 + dir_bytes);
    ConstantBufferViewDesc cbv{0x1000, 256};
    CHECK(reg.create_constant_buffer_view(&cbv, h->cpu_handle(100)) == Status::Ok);
    CHECK(h->allocated_page_count() == 1);
    CHECK(h->mirror_bytes() > dir_bytes);
    CHECK(owner(HostOwner::kDescriptorMirrors) == desc0 + h->mirror_bytes());
    CHECK(reg.create_constant_buffer_view(&cbv, h->cpu_handle(3000)) == Status::Ok);
    CHECK(h->allocated_page_count() == 2);
    CHECK(owner(HostOwner::kDescriptorMirrors) == desc0 + h->mirror_bytes());
    reg.destroy_heap(h);
    CHECK(owner(HostOwner::kDescriptorMirrors) == desc0);
}

}  // namespace

void test_span_classes_and_report_fields() {
    constexpr uint64_t KiB = 1024;
    CHECK(span_class_index(4 * KiB) == 0 && span_class_index(64 * KiB) == 0);
    CHECK(span_class_index(64 * KiB + 1) == 1 && span_class_index(MiB) == 1);
    CHECK(span_class_index(MiB + 1) == 2 && span_class_index(4 * MiB - 1) == 2);
    CHECK(span_class_index(4 * MiB) == 3);
    CHECK(span_class_index(4 * MiB + 1) == 4 && span_class_index(16 * MiB) == 4);
    CHECK(span_class_index(64 * MiB) == 5 && span_class_index(256 * MiB) == 6);
    CHECK(span_class_index(256 * MiB + 1) == 7 && span_class_index(~uint64_t{0}) == 7);
    CHECK(std::strcmp(span_class_name(3), "eq_4m") == 0 && std::strcmp(span_class_name(7), "gt_256m") == 0);

    HostMemorySample s = fake_boot();
    s.map.span_class[3].allocs = 1152;
    s.map.span_class[3].committed = 4608 * MiB;
    s.map.span_class[3].resident = 12 * MiB;
    s.map.top_bytes[0] = 975 * MiB;
    s.map.top_base[0] = 0x500000000000ull;
    s.map.top_span[0] = 1024 * MiB;
    s.map.top_resident[0] = 900 * MiB;
    s.map.mapped_files = 3;
    std::snprintf(s.map.mapped_name[0], sizeof(s.map.mapped_name[0]), "%s", "pack\"1.bin");
    s.map.mapped_bytes[0] = 2 * GiB;
    s.map.mapped_views[0] = 5;
    s.heaps.count = 4;
    s.heaps.committed = 300 * MiB;
    s.heaps.allocated = 200 * MiB;
    s.heaps.top_committed[0] = 250 * MiB;
    s.heaps.top_allocated[0] = 190 * MiB;
    s.heaps.top_handle[0] = 0x1234;
    s.counters[static_cast<size_t>(HostCounter::kShaderModules)] = 75000;
    s.counters[static_cast<size_t>(HostCounter::kDawnAllocated)] = 3 * GiB;
    s.cost_us = 1500;
    const std::string j = host_memory_sample_json(s);
    CHECK(j.find("\"eq_4m\": {\"allocs\": 1152, \"committed\": 4831838208, \"resident\": 12582912}") != std::string::npos);
    CHECK(j.find("\"le_64k\": {\"allocs\": 0") != std::string::npos);
    CHECK(j.find("\"top_private\": [{\"base\": 87960930222080, \"committed\": 1022361600, \"reserved_span\": 1073741824, "
                 "\"resident\": 943718400}]") != std::string::npos);
    CHECK(j.find("\"mapped_files\": 3, \"mapped_top\": [{\"file\": \"pack\\\"1.bin\", \"bytes\": 2147483648, \"views\": 5}]") !=
          std::string::npos);
    CHECK(j.find("\"heaps\": {\"count\": 4, \"committed\": 314572800, \"allocated\": 209715200, \"top\": [{\"handle\": 4660, "
                 "\"committed\": 262144000, \"allocated\": 199229440}]}") != std::string::npos);
    CHECK(j.find("\"counters\": {\"shader_modules\": 75000, \"render_pipelines\": 0, \"compute_pipelines\": 0, "
                 "\"dawn_allocated_bytes\": 3221225472}") != std::string::npos);
    CHECK(j.find("\"sample_us\": 1500}") != std::string::npos && j.back() == '}');
    // Not queried: no heaps, no mapped / top rows.
    const std::string n = host_memory_sample_json(fake_boot());
    CHECK(n.find("\"heaps\": null") != std::string::npos);
    CHECK(n.find("\"top_private\": []") != std::string::npos);
    CHECK(n.find("\"mapped_top\": []") != std::string::npos);
}


std::atomic<long> g_delay_ms{-1};
std::atomic<int> g_applies{0};
void record_delay(long ms) {
    g_delay_ms = ms;
    ++g_applies;
}

void test_purge_governor() {
    CHECK(parse_purge_mode(nullptr) == PurgeMode::kBurst);
    CHECK(parse_purge_mode("") == PurgeMode::kBurst);
    CHECK(parse_purge_mode("0") == PurgeMode::kOff);
    CHECK(parse_purge_mode("off") == PurgeMode::kOff);
    CHECK(parse_purge_mode("1") == PurgeMode::kBurst);
    CHECK(parse_purge_mode("burst") == PurgeMode::kBurst);
    CHECK(parse_purge_mode("always") == PurgeMode::kAlways);
    CHECK(parse_purge_mode("bogus") == PurgeMode::kOff);
    CHECK(std::strcmp(purge_mode_name(PurgeMode::kBurst), "burst") == 0);

    // off: never touches the delay
    g_delay_ms = -1;
    g_applies = 0;
    PurgeDelayGovernor off(PurgeMode::kOff, 10, &record_delay);
    off.start();
    off.enter();
    off.leave();
    CHECK(g_applies == 0 && g_delay_ms == -1);

    // always: 0 from the start, compiles do not change it
    PurgeDelayGovernor always(PurgeMode::kAlways, 10, &record_delay);
    always.start();
    CHECK(g_delay_ms == 0 && g_applies == 1);
    always.enter();
    always.leave();
    CHECK(g_delay_ms == 0 && g_applies == 1);

    // burst: 0 from the first compile to the last one, normal delay in between bursts
    g_delay_ms = -1;
    g_applies = 0;
    PurgeDelayGovernor burst(PurgeMode::kBurst, 10, &record_delay);
    burst.start();
    CHECK(g_applies == 0);
    burst.enter();
    CHECK(g_delay_ms == 0 && g_applies == 1 && burst.active() == 1);
    burst.enter();  // overlapping compile: no switch
    burst.leave();
    CHECK(g_delay_ms == 0 && g_applies == 1 && burst.active() == 1);
    burst.leave();
    CHECK(g_delay_ms == 10 && g_applies == 2 && burst.active() == 0);
    burst.leave();  // an unbalanced end is ignored (a late callback after a reset)
    CHECK(g_delay_ms == 10 && g_applies == 2 && burst.active() == 0);
    burst.enter();
    burst.reset();  // the device is gone: back to the normal delay
    CHECK(g_delay_ms == 10 && burst.active() == 0);
    CHECK(burst.transitions() == static_cast<uint64_t>(g_applies.load()));

    // concurrent compiles end balanced: the delay is back to normal and the count is zero
    PurgeDelayGovernor conc(PurgeMode::kBurst, 10, [](long ms) { g_delay_ms = ms; });
    std::vector<std::thread> ts;
    for (int t = 0; t < 4; ++t) {
        ts.emplace_back([&conc] {
            for (int i = 0; i < 20000; ++i) {
                conc.enter();
                conc.leave();
            }
        });
    }
    for (auto& t : ts) t.join();
    CHECK(conc.active() == 0 && g_delay_ms == 10);
}

int main() {
    test_purge_governor();
    test_owners();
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
    test_thread_attribution_helpers();
    test_live_guest_thread_counter_and_snapshot();
    test_span_classes_and_report_fields();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_host_memory_attribution: ok");
    return 0;
}
