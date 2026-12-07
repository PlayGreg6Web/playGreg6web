// Integration tests for XMem race-free wait_past_unlocked (NeedWaitEpoch) and downward compact-slab
// evacuation (plan_downward_evacuation + sparse live-run downward relocation, #2419). Synthetic data.

#include "os/guest_window.h"
#include "os/reader_epochs.h"
#include "os/vmem.h"
#include "os/win32_kernel.h"
#include "os/xbox_scarlett.h"
#include "os/xmem_slab_reclaim.h"
#include "os/xmem_windows.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

namespace gw = playgta6::os::guest_window;
namespace re = playgta6::os::reader_epochs;
namespace sr = playgta6::os::xmem_slab_reclaim;
namespace xw = playgta6::os::xmem_windows;

namespace playgta6::os::scarlett {
void xmem_set_defer_pool_view_commit_for_testing(bool enabled);
void xmem_set_compact_slab_reclaim_threshold_for_testing(uint64_t bytes);
void xmem_set_retired_over_limit_cap_for_testing(uint64_t bytes);
void xmem_set_over_limit_reader_wait_for_testing(uint64_t us);
void xmem_set_retire_clock_for_testing(uint64_t us);
uint64_t xmem_compact_slab_bytes_for_testing();
size_t xmem_compact_slab_count_for_testing();
uint64_t xmem_compact_slab_max_va_for_testing();
uint64_t xmem_compact_slabs_released_for_testing();
size_t xmem_retired_frame_count_for_testing();
bool xmem_verify_compact_slab_invariants_for_testing();
sr::SlabReclaimTelemetry xmem_slab_reclaim_telemetry_for_testing();
}  // namespace playgta6::os::scarlett

using namespace playgta6::os::scarlett;

namespace {

int g_failures = 0;
uint64_t g_violation = 0;

void check_impl(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [test_xbox_scarlett_slab_evacuate.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

void record_violation(uint64_t va) { g_violation = va; }

constexpr uint64_t k64K = kXMemPageSize64K;
constexpr uint64_t MiB = uint64_t{1} << 20;
constexpr uint64_t GiB = uint64_t{1} << 30;
constexpr uint64_t W = gw::kWindowBase;
constexpr uint32_t kWindowType = 0x20402000u;
constexpr uint32_t kCpuProtect = playgta6::os::win32::PAGE_READWRITE | 0x2000u;

struct DeferredPoolFixture {
    void* cpu = nullptr;
    void* pool = nullptr;
    std::vector<uint64_t> pfn;

    bool init(size_t pool_pages) {
        xmem_reset_for_testing();
        xmem_set_retire_clock_for_testing(0);
        gw::reset_for_testing();
        gw::set_enabled(true);
        xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);
        gw::set_contiguous_runs_required(true, &record_violation);
        g_violation = 0;
        xmem_set_defer_pool_view_commit_for_testing(true);
        cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
        pool = pg6_xbox_XMemVirtualAlloc(nullptr, 2 * GiB, kWindowType, 0x23u, kCpuProtect);
        if (cpu == nullptr || pool == nullptr) {
            return false;
        }
        size_t count = pool_pages;
        pfn.assign(pool_pages, 0);
        return pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn.data()) == 1 &&
               count == pool_pages &&
               pg6_xbox_XMemMapPhysicalPages(pool, pool_pages, pfn.data()) == pool;
    }

    ~DeferredPoolFixture() {
        gw::set_contiguous_runs_required(false);
        if (pool != nullptr) xmem_virtual_free(pool);
        if (cpu != nullptr) xmem_virtual_free(cpu);
        if (!pfn.empty()) pg6_xbox_XMemFreePhysicalPages(pfn.size(), pfn.data());
        xmem_reset_for_testing();
        gw::reset_for_testing();
    }
};

uint64_t page_pattern(uint32_t prefix, size_t idx, uint32_t off_tag) {
    return (static_cast<uint64_t>(prefix | static_cast<uint32_t>(idx)) << 32) ^
           (static_cast<uint64_t>(off_tag) * 0x9E3779B97F4A7C15ULL);
}

void stamp_page(uint64_t va, uint32_t prefix, size_t idx) {
    const uint64_t w0 = page_pattern(prefix, idx, 1u);
    const uint64_t w1 = page_pattern(prefix, idx, 2u);
    const uint64_t w2 = page_pattern(prefix, idx, 3u);
    CHECK(gw::copy_to_guest(va, &w0, sizeof(w0)));
    CHECK(gw::copy_to_guest(va + k64K / 2, &w1, sizeof(w1)));
    CHECK(gw::copy_to_guest(va + k64K - sizeof(w2), &w2, sizeof(w2)));
}

void verify_page(uint64_t va, uint32_t prefix, size_t idx) {
    uint64_t g0 = 0, g1 = 0, g2 = 0;
    CHECK(gw::copy_from_guest(&g0, va, sizeof(g0)));
    CHECK(gw::copy_from_guest(&g1, va + k64K / 2, sizeof(g1)));
    CHECK(gw::copy_from_guest(&g2, va + k64K - sizeof(g2), sizeof(g2)));
    CHECK(g0 == page_pattern(prefix, idx, 1u) && g1 == page_pattern(prefix, idx, 2u) &&
          g2 == page_pattern(prefix, idx, 3u));
}

void map_run_and_stamp(const std::vector<uint64_t>& pfn, size_t pfn_base, uint64_t run_base,
                       size_t len, uint32_t prefix, size_t stamp_limit = SIZE_MAX) {
    const size_t limit = std::min(len, stamp_limit);
    const uint64_t s0 = run_base, s1 = run_base + k64K;
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&s1, 1, &pfn[pfn_base + 1]) == 1);
    if (1 < limit) stamp_page(s1, prefix, 1);
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&s0, 1, &pfn[pfn_base]) == 1);
    if (0 < limit) stamp_page(s0, prefix, 0);
    for (size_t i = 2; i < len; ++i) {
        const uint64_t si = run_base + i * k64K;
        CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&si, 1, &pfn[pfn_base + i]) == 1);
        if (i < limit) stamp_page(si, prefix, i);
    }
}

void map_run_batch(const std::vector<uint64_t>& pfn, size_t pfn_base, uint64_t run_base,
                   size_t len, uint32_t prefix) {
    std::vector<uint64_t> vas(len);
    for (size_t i = 0; i < len; ++i) vas[i] = run_base + i * k64K;
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(vas.data(), len, &pfn[pfn_base]) == 1);
    for (size_t i = 0; i < len; ++i) stamp_page(vas[i], prefix, i);
}

void verify_run(uint64_t run_base, size_t len, uint32_t prefix) {
    const auto* h0 = static_cast<const uint8_t*>(gw::slot_host(run_base));
    CHECK(h0 != nullptr);
    for (size_t i = 0; i < len; ++i) {
        const uint64_t si = run_base + i * k64K;
        CHECK(static_cast<const uint8_t*>(gw::slot_host(si)) == h0 + i * k64K);
        verify_page(si, prefix, i);
    }
}

void unmap_run(uint64_t run_base, size_t len) {
    std::vector<uint64_t> vas(len, 0), zeros(len, 0);
    for (size_t i = 0; i < len; ++i) vas[i] = run_base + i * k64K;
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(vas.data(), len, zeros.data()) == 1);
}

// 1. Online reader thread blocked trying to enter XMemMapPhysicalPages while another thread hits
//    over-limit reclaim: NeedWaitEpoch drops st.mutex via wait_past_unlocked so both threads make
//    rapid progress with forced == 0 and grows == 0.
void test_over_limit_wait_past_unlocked_no_deadlock() {
    DeferredPoolFixture fx;
    CHECK(fx.init(1024));
    xmem_set_compact_slab_reclaim_threshold_for_testing(16 * MiB);
    xmem_set_retired_over_limit_cap_for_testing(0);
    xmem_set_over_limit_reader_wait_for_testing(500'000);  // 500 ms: deadlock is immediately visible
    xmem_set_retire_clock_for_testing(1'000'000);

    const uint64_t run_a = W + 64 * k64K, run_b = W + 320 * k64K;
    const uint64_t run_c = W + 576 * k64K, run_d = W + 832 * k64K;
    map_run_batch(fx.pfn, 0, run_a, 64, 0x11000000u);
    map_run_batch(fx.pfn, 100, run_c, 48, 0x13000000u);
    map_run_batch(fx.pfn, 200, run_b, 64, 0x12000000u);
    map_run_batch(fx.pfn, 300, run_d, 48, 0x14000000u);
    CHECK(xmem_compact_slab_bytes_for_testing() >= 16 * MiB);

    std::atomic<bool> reader_online{false}, go_map{false}, reader_mapped{false};
    const uint64_t reader_slot = W + 8192 * k64K, reader_pfn = fx.pfn[900], zero = 0;
    std::thread reader([&] {
        const re::GuestCodeScope online;
        re::quiesce();
        reader_online.store(true, std::memory_order_release);
        while (!go_map.load(std::memory_order_acquire)) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (pg6_xbox_XMemMapPhysicalPagesScatter(&reader_slot, 1, &reader_pfn) == 1 &&
            pg6_xbox_XMemMapPhysicalPagesScatter(&reader_slot, 1, &zero) == 1) {
            reader_mapped.store(true, std::memory_order_release);
        }
        re::quiesce();
    });
    while (!reader_online.load(std::memory_order_acquire)) std::this_thread::yield();

    // Relocate run_a -> retires 64 frames in Slab 0 (stamped past reader) and fills Slab 2.
    for (size_t i = 64; i < 88; ++i) {
        const uint64_t si = run_a + i * k64K;
        CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&si, 1, &fx.pfn[i]) == 1);
        stamp_page(si, 0x11000000u, i);
    }
    CHECK(xmem_retired_frame_count_for_testing() >= 64);

    const auto before = xmem_compact_slab_summary();
    const auto t0 = std::chrono::steady_clock::now();
    go_map.store(true, std::memory_order_release);
    const uint64_t run_e = W + 1280 * k64K;
    map_run_batch(fx.pfn, 400, run_e, 64, 0x15000000u);
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0).count();
    reader.join();

    const auto after = xmem_compact_slab_summary();
    std::printf("  unlocked wait: elapsed=%lld ms, reader_mapped=%d, waits=%llu, hits=%llu, "
                "forced=%llu, grows=%llu\n",
                static_cast<long long>(elapsed_ms), reader_mapped.load() ? 1 : 0,
                static_cast<unsigned long long>(after.over_limit_reader_waits - before.over_limit_reader_waits),
                static_cast<unsigned long long>(after.over_limit_reader_wait_hits - before.over_limit_reader_wait_hits),
                static_cast<unsigned long long>(after.retired_forced - before.retired_forced),
                static_cast<unsigned long long>(after.over_limit_grows - before.over_limit_grows));
    CHECK(reader_mapped.load());
    CHECK(after.over_limit_reader_waits > before.over_limit_reader_waits);
    CHECK(after.over_limit_reader_wait_hits > before.over_limit_reader_wait_hits);
    CHECK(after.retired_forced == before.retired_forced);
    CHECK(after.over_limit_grows == before.over_limit_grows);
    CHECK(elapsed_ms < 400);
    CHECK(g_violation == 0 && gw::stats().split_pairs == 0);
    verify_run(run_a, 88, 0x11000000u);
    verify_run(run_b, 64, 0x12000000u);
    verify_run(run_c, 48, 0x13000000u);
    verify_run(run_d, 48, 0x14000000u);
    verify_run(run_e, 64, 0x15000000u);
    CHECK(xmem_verify_compact_slab_invariants_for_testing());
    xmem_set_retire_clock_for_testing(0);
}

// 2. High-VA slabs pinned by sparse unmapped homed pages (>512 KiB non-zero, skipped by plain
//    release) are evacuated strictly downward by plan_downward_evacuation() and released losslessly.
void test_downward_evacuation_unmapped_homed_slabs() {
    DeferredPoolFixture fx;
    CHECK(fx.init(1024));
    xmem_set_compact_slab_reclaim_threshold_for_testing(256 * MiB);

    const uint64_t live_base = W + 64 * k64K, filler_base = W + 128 * k64K;
    map_run_and_stamp(fx.pfn, 0, live_base, 16, 0x20000000u);
    map_run_and_stamp(fx.pfn, 32, filler_base, 80, 0x2F000000u);

    constexpr size_t kHighRuns = 3, kHighLen = 80, kKeepUnmapped = 32;
    for (size_t r = 0; r < kHighRuns; ++r) {
        map_run_and_stamp(fx.pfn, 128 + r * 128, W + (256 + r * 256) * k64K, kHighLen,
                          static_cast<uint32_t>((0x21u + r) << 24), kKeepUnmapped);
    }
    const size_t slabs_before = xmem_compact_slab_count_for_testing();
    const uint64_t max_va_before = xmem_compact_slab_max_va_for_testing();
    CHECK(slabs_before >= 4 && xmem_compact_slab_bytes_for_testing() >= 32 * MiB);

    unmap_run(filler_base, 80);
    CHECK(pg6_xbox_XMemFreePhysicalPages(80, &fx.pfn[32]) == 1);
    for (size_t r = 0; r < kHighRuns; ++r) {
        unmap_run(W + (256 + r * 256) * k64K, kHighLen);
        CHECK(pg6_xbox_XMemFreePhysicalPages(kHighLen - kKeepUnmapped,
                                             &fx.pfn[128 + r * 128 + kKeepUnmapped]) == 1);
    }
    CHECK(xmem_compact_slab_count_for_testing() == slabs_before);

    xmem_set_compact_slab_reclaim_threshold_for_testing(8 * MiB);
    const uint64_t trigger_slot = W + 7000 * k64K, zero = 0;
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&trigger_slot, 1, &zero) == 1);

    const sr::SlabReclaimTelemetry tel = xmem_slab_reclaim_telemetry_for_testing();
    std::printf("  unmapped downward evac: slabs %zu->%zu, reclaimed=%llu MiB, frames=%llu\n",
                slabs_before, xmem_compact_slab_count_for_testing(),
                static_cast<unsigned long long>(tel.total_bytes_reclaimed >> 20),
                static_cast<unsigned long long>(tel.total_frames_executed));
    CHECK(xmem_compact_slab_count_for_testing() == 1);
    CHECK(xmem_compact_slab_bytes_for_testing() == 8 * MiB);
    CHECK(xmem_compact_slab_max_va_for_testing() < max_va_before);
    CHECK(tel.triggered_plans > 0 && tel.total_frames_executed >= kHighRuns * kKeepUnmapped);
    CHECK(tel.total_slabs_released >= kHighRuns && tel.total_bytes_reclaimed >= kHighRuns * 8 * MiB);
    verify_run(live_base, 16, 0x20000000u);

    const uint64_t probe_slot = W + 4096 * k64K;
    for (size_t r = 0; r < kHighRuns; ++r) {
        const uint32_t prefix = static_cast<uint32_t>((0x21u + r) << 24);
        for (size_t p = 0; p < kKeepUnmapped; ++p) {
            CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&probe_slot, 1, &fx.pfn[128 + r * 128 + p]) == 1);
            verify_page(probe_slot, prefix, p);
            CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&probe_slot, 1, &zero) == 1);
        }
    }
    for (size_t r = kHighRuns; r-- > 0;) {
        fx.pfn.erase(fx.pfn.begin() + static_cast<std::ptrdiff_t>(128 + r * 128 + kKeepUnmapped),
                     fx.pfn.begin() + static_cast<std::ptrdiff_t>(128 + r * 128 + kHighLen));
    }
    fx.pfn.erase(fx.pfn.begin() + 32, fx.pfn.begin() + 112);
    CHECK(g_violation == 0 && gw::stats().split_pairs == 0);
    CHECK(xmem_verify_compact_slab_invariants_for_testing());
}

// 3. Fragmented high-VA slabs with sparse live runs evacuate strictly downward (respecting active
//    WritePins), release emptied high-VA slabs, and preserve exact page bytes & contiguity.
void test_downward_evacuation_sparse_live_runs_and_write_pin() {
    DeferredPoolFixture fx;
    CHECK(fx.init(1024));
    xmem_set_compact_slab_reclaim_threshold_for_testing(16 * MiB);

    constexpr size_t kRunLen = 80;
    const uint64_t r0 = W + 64 * k64K, r1 = W + 320 * k64K;
    const uint64_t r2 = W + 576 * k64K, r3 = W + 832 * k64K;
    map_run_and_stamp(fx.pfn, 0, r0, kRunLen, 0x40000000u);
    map_run_and_stamp(fx.pfn, 128, r1, kRunLen, 0x41000000u);
    map_run_and_stamp(fx.pfn, 256, r2, kRunLen, 0x42000000u);
    map_run_and_stamp(fx.pfn, 384, r3, kRunLen, 0x43000000u);

    const size_t slabs_peak = xmem_compact_slab_count_for_testing();
    const uint64_t max_va_peak = xmem_compact_slab_max_va_for_testing();
    CHECK(slabs_peak >= 4 && xmem_compact_slab_bytes_for_testing() >= 32 * MiB);

    std::atomic<bool> pin_ready{false}, release_pin{false};
    std::thread pinner([&] {
        gw::WritePin pin(r3, 24 * k64K);
        pin_ready.store(true, std::memory_order_release);
        while (!release_pin.load(std::memory_order_acquire)) std::this_thread::yield();
        pin.release();
    });
    while (!pin_ready.load(std::memory_order_acquire)) std::this_thread::yield();

    unmap_run(r2 + 24 * k64K, kRunLen - 24);
    unmap_run(r3 + 24 * k64K, kRunLen - 24);
    CHECK(pg6_xbox_XMemFreePhysicalPages(kRunLen - 24, &fx.pfn[256 + 24]) == 1);
    CHECK(pg6_xbox_XMemFreePhysicalPages(kRunLen - 24, &fx.pfn[384 + 24]) == 1);
    fx.pfn.erase(fx.pfn.begin() + 384 + 24, fx.pfn.begin() + 384 + kRunLen);
    fx.pfn.erase(fx.pfn.begin() + 256 + 24, fx.pfn.begin() + 256 + kRunLen);

    unmap_run(r1, kRunLen);
    verify_run(r0, kRunLen, 0x40000000u);
    verify_run(r2, 24, 0x42000000u);
    verify_run(r3, 24, 0x43000000u);

    release_pin.store(true, std::memory_order_release);
    pinner.join();

    const uint64_t trigger_slot = W + 7000 * k64K, zero = 0;
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&trigger_slot, 1, &zero) == 1);

    std::printf("  live downward evac: slabs %zu->%zu, bytes=%llu MiB, released=%llu\n",
                slabs_peak, xmem_compact_slab_count_for_testing(),
                static_cast<unsigned long long>(xmem_compact_slab_bytes_for_testing() >> 20),
                static_cast<unsigned long long>(xmem_compact_slabs_released_for_testing()));
    CHECK(xmem_compact_slab_count_for_testing() <= 2);
    CHECK(xmem_compact_slab_bytes_for_testing() <= 16 * MiB);
    CHECK(xmem_compact_slab_max_va_for_testing() < max_va_peak);
    CHECK(xmem_compact_slabs_released_for_testing() >= 2);
    CHECK(g_violation == 0 && gw::stats().split_pairs == 0);
    verify_run(r0, kRunLen, 0x40000000u);
    verify_run(r2, 24, 0x42000000u);
    verify_run(r3, 24, 0x43000000u);
    CHECK(xmem_verify_compact_slab_invariants_for_testing());
}

}  // namespace

int main() {
    std::printf("test_xbox_scarlett_slab_evacuate\n");
    test_over_limit_wait_past_unlocked_no_deadlock();
    test_downward_evacuation_unmapped_homed_slabs();
    test_downward_evacuation_sparse_live_runs_and_write_pin();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_xbox_scarlett_slab_evacuate: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_xbox_scarlett_slab_evacuate: all tests passed\n");
    return 0;
}
