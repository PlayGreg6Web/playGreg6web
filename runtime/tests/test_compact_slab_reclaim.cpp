#include "os/guest_heap.h"
#include "os/guest_window.h"
#include "os/reader_epochs.h"
#include "os/vmem.h"
#include "os/win32_kernel.h"
#include "os/xbox_scarlett.h"
#include "os/xmem_windows.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

namespace gw = playgta6::os::guest_window;
namespace xw = playgta6::os::xmem_windows;
using playgta6::os::PageProtect;
using playgta6::os::VirtualMemoryArena;
using playgta6::os::scarlett::kXMemPageSize64K;
using playgta6::os::scarlett::xmem_reset_for_testing;
using playgta6::os::scarlett::xmem_virtual_free;

namespace playgta6::os::scarlett {
void xmem_set_defer_pool_view_commit_for_testing(bool enabled);
void xmem_set_compact_slab_reclaim_threshold_for_testing(uint64_t bytes);
void xmem_set_retired_over_limit_cap_for_testing(uint64_t bytes);
void xmem_set_retire_clock_for_testing(uint64_t us);
uint64_t xmem_compact_slab_bytes_for_testing();
size_t xmem_compact_slab_count_for_testing();
uint64_t xmem_compact_slab_max_va_for_testing();
uint64_t xmem_compact_slabs_released_for_testing();
size_t xmem_retired_frame_count_for_testing();
size_t xmem_retired_store_count_for_testing();
uint64_t xmem_retired_stores_reclaimed_for_testing();
bool xmem_verify_compact_slab_invariants_for_testing();
}  // namespace playgta6::os::scarlett

using playgta6::os::scarlett::xmem_compact_slab_bytes_for_testing;
using playgta6::os::scarlett::xmem_compact_slab_count_for_testing;
using playgta6::os::scarlett::xmem_compact_slab_max_va_for_testing;
using playgta6::os::scarlett::xmem_compact_slabs_released_for_testing;
using playgta6::os::scarlett::xmem_retired_frame_count_for_testing;
using playgta6::os::scarlett::xmem_retired_store_count_for_testing;
using playgta6::os::scarlett::xmem_retired_stores_reclaimed_for_testing;
using playgta6::os::scarlett::xmem_set_compact_slab_reclaim_threshold_for_testing;
using playgta6::os::scarlett::xmem_set_defer_pool_view_commit_for_testing;
using playgta6::os::scarlett::xmem_set_retire_clock_for_testing;
using playgta6::os::scarlett::xmem_set_retired_over_limit_cap_for_testing;
using playgta6::os::scarlett::xmem_verify_compact_slab_invariants_for_testing;

namespace {

int g_failures = 0;
uint64_t g_violation = 0;

void check_impl(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [test_compact_slab_reclaim.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

void record_violation(uint64_t va) { g_violation = va; }

constexpr uint64_t k64K = kXMemPageSize64K;
constexpr uint64_t MiB = uint64_t{1} << 20;
constexpr uint64_t GiB = uint64_t{1} << 30;
constexpr uint64_t W = gw::kWindowBase;
constexpr uint32_t kWindowType = 0x20402000u;  // MEM_RESERVE | MEM_64K_PAGES | MEM_PHYSICAL bit
constexpr uint32_t kCpuProtect = playgta6::os::win32::PAGE_READWRITE | 0x2000u;

VirtualMemoryArena& arena() { return *playgta6::os::win32::get_vmem_arena(); }

uint64_t host_va_of_slot(uint64_t slot_va) {
    void* h = gw::slot_host(slot_va);
    if (h == nullptr) {
        return 0;
    }
    return reinterpret_cast<uint64_t>(h) - arena().guest_base();
}

struct DeferredPoolFixture {
    void* cpu = nullptr;
    void* pool = nullptr;
    std::vector<uint64_t> pfn;

    bool init(size_t pool_pages, uint64_t pool_view_bytes = 2 * GiB) {
        xmem_reset_for_testing();
        xmem_set_retire_clock_for_testing(0);
        gw::reset_for_testing();
        gw::set_enabled(true);
        xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);
        gw::set_contiguous_runs_required(true, &record_violation);
        g_violation = 0;
        xmem_set_defer_pool_view_commit_for_testing(true);

        cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
        pool = pg6_xbox_XMemVirtualAlloc(nullptr, pool_view_bytes, kWindowType, 0x23u, kCpuProtect);
        if (cpu == nullptr || pool == nullptr) {
            return false;
        }
        size_t count = pool_pages;
        pfn.assign(pool_pages, 0);
        if (pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn.data()) != 1 ||
            count != pool_pages) {
            return false;
        }
        return pg6_xbox_XMemMapPhysicalPages(pool, pool_pages, pfn.data()) == pool;
    }

    ~DeferredPoolFixture() {
        gw::set_contiguous_runs_required(false);
        if (pool != nullptr) {
            xmem_virtual_free(pool);
        }
        if (cpu != nullptr) {
            xmem_virtual_free(cpu);
        }
        if (!pfn.empty()) {
            pg6_xbox_XMemFreePhysicalPages(pfn.size(), pfn.data());
        }
        xmem_reset_for_testing();
        gw::reset_for_testing();
    }
};

// Maps `len` pages starting at `run_base` using PFNs starting at `pfn_base` in an order that
// forces placement into a CompactSlab (map slot 1, then slot 0 to trigger relocation, then 2..len-1).
void map_run_and_stamp(const std::vector<uint64_t>& pfn,
                       size_t pfn_base,
                       uint64_t run_base,
                       size_t len,
                       uint32_t tag_prefix) {
    CHECK(len >= 2);
    const uint64_t s0 = run_base;
    const uint64_t s1 = run_base + k64K;
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&s1, 1, &pfn[pfn_base + 1]) == 1);
    const uint32_t t1 = tag_prefix | 1u;
    CHECK(gw::copy_to_guest(s1, &t1, sizeof(t1)));
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&s0, 1, &pfn[pfn_base]) == 1);
    const uint32_t t0 = tag_prefix | 0u;
    CHECK(gw::copy_to_guest(s0, &t0, sizeof(t0)));
    for (size_t i = 2; i < len; ++i) {
        const uint64_t si = run_base + i * k64K;
        CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&si, 1, &pfn[pfn_base + i]) == 1);
        const uint32_t ti = tag_prefix | static_cast<uint32_t>(i);
        CHECK(gw::copy_to_guest(si, &ti, sizeof(ti)));
    }
}

void verify_run_stamps(uint64_t run_base, size_t len, uint32_t tag_prefix) {
    const uint8_t* h0 = static_cast<const uint8_t*>(gw::slot_host(run_base));
    CHECK(h0 != nullptr);
    for (size_t i = 0; i < len; ++i) {
        const uint64_t si = run_base + i * k64K;
        CHECK(static_cast<const uint8_t*>(gw::slot_host(si)) == h0 + i * k64K);
        uint32_t got = 0;
        CHECK(gw::copy_from_guest(&got, si, sizeof(got)));
        CHECK(got == (tag_prefix | static_cast<uint32_t>(i)));
    }
}

// A guest thread that went online and then stopped passing epochs (descheduled, or stuck in a
// load-only loop): retired frames whose source slots stay mapped must wait for it.
class LaggingReader {
public:
    LaggingReader()
        : thread_([this] {
              const playgta6::os::reader_epochs::GuestCodeScope online;
              for (uint32_t seen = 0;;) {
                  const uint32_t want = quiesce_requests_.load(std::memory_order_acquire);
                  if (want != seen) {
                      playgta6::os::reader_epochs::quiesce();
                      seen = want;
                      quiesced_.store(seen, std::memory_order_release);
                  }
                  if (stop_.load(std::memory_order_acquire)) {
                      return;
                  }
                  std::this_thread::sleep_for(std::chrono::milliseconds(1));
              }
          }) {
        quiesce();  // online from here
    }
    ~LaggingReader() {
        stop_.store(true, std::memory_order_release);
        thread_.join();
    }
    // Lets the reader pass the current epoch once (an import call) and waits until it did.
    void quiesce() {
        const uint32_t want = quiesce_requests_.fetch_add(1, std::memory_order_acq_rel) + 1;
        while (quiesced_.load(std::memory_order_acquire) != want) {
            std::this_thread::yield();
        }
    }

private:
    std::atomic<uint32_t> quiesce_requests_{0};
    std::atomic<uint32_t> quiesced_{0};
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

uint64_t retired_forced() {
    return playgta6::os::scarlett::xmem_compact_slab_summary().retired_forced;
}

void unmap_run(uint64_t run_base, size_t len) {
    std::vector<uint64_t> vas(len, 0);
    std::vector<uint64_t> zeros(len, 0);
    for (size_t i = 0; i < len; ++i) {
        vas[i] = run_base + i * k64K;
    }
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(vas.data(), len, zeros.data()) == 1);
}

// 1. Tight padding (right_pad = clamp(n/2, 8, 64), mid_left_pad = clamp(n, 8, 32)) and
//    8 MiB minimum / +4 MiB max extra slab sizing.
void test_8mib_slab_sizing_and_tight_padding() {
    DeferredPoolFixture fx;
    CHECK(fx.init(512));

    // First small 4-page run allocates an exact 8 MiB minimum CompactSlab (down from 32 MiB).
    map_run_and_stamp(fx.pfn, 0, W + 16 * k64K, 4, 0x10000000u);
    CHECK(xmem_compact_slab_count_for_testing() == 1);
    CHECK(xmem_compact_slab_bytes_for_testing() == 8 * MiB);
    CHECK(xmem_verify_compact_slab_invariants_for_testing());

    // Pack 5 more 8-page runs (40 pages = 2.5 MiB). With tight right_pad/mid_left_pad (8..16 pages),
    // multiple runs coexist inside the single 8 MiB slab instead of triggering 32+ MiB slab growth.
    for (size_t r = 0; r < 5; ++r) {
        const uint64_t base = W + (64 + r * 32) * k64K;
        map_run_and_stamp(fx.pfn, 16 + r * 8, base, 8, static_cast<uint32_t>((r + 2) << 24));
    }
    CHECK(g_violation == 0);
    CHECK(gw::stats().split_pairs == 0);
    CHECK(xmem_compact_slab_bytes_for_testing() <= 16 * MiB);
    CHECK(xmem_verify_compact_slab_invariants_for_testing());

    // A 160-page (10 MiB) run grows a slab with at most +4 MiB extra headroom (<= 14 MiB),
    // instead of the old +32 MiB headroom.
    const uint64_t bytes_before_big = xmem_compact_slab_bytes_for_testing();
    map_run_and_stamp(fx.pfn, 128, W + 512 * k64K, 160, 0x77000000u);
    const uint64_t bytes_after_big = xmem_compact_slab_bytes_for_testing();
    // Peak increase for the 10 MiB run is bounded (at most ~14 MiB for the final slab plus any
    // transiently alive intermediate slab while the 10 MiB run grows through 8 MiB).
    CHECK(bytes_after_big - bytes_before_big <= 24 * MiB);
    verify_run_stamps(W + 512 * k64K, 160, 0x77000000u);
    CHECK(g_violation == 0);
    CHECK(gw::stats().split_pairs == 0);
    CHECK(xmem_verify_compact_slab_invariants_for_testing());
}

// 2. Releasing completely empty CompactSlabs (0 mapped frames AND 0 retired frames) back to
//    xmem_arena(), evacuating sparse unmapped homed pages without data loss, and reusing lower VAs.
void test_empty_slab_release_and_lower_va_reuse() {
    DeferredPoolFixture fx;
    CHECK(fx.init(1024));

    // Create 4 separate 96-page (6 MiB) runs -> forces >= 3 distinct 8 MiB slabs (24-32 MiB).
    // Stamp only the first 8 pages of runs 1..3 (512 KiB non-zero, 5.5 MiB zero) so unmapping
    // leaves a sparse stray tail (<= 512 KiB) that evacuates cleanly while releasing the slabs.
    constexpr size_t kRuns = 4;
    constexpr size_t kRunPages = 96;
    constexpr size_t kStampedTail = 8;
    uint64_t max_initial_va = 0;
    for (size_t r = 0; r < kRuns; ++r) {
        const uint64_t slot_base = W + (128 + r * 256) * k64K;
        const uint32_t prefix = static_cast<uint32_t>((0x20u + r) << 24);
        if (r == 0) {
            map_run_and_stamp(fx.pfn, r * kRunPages, slot_base, kRunPages, prefix);
        } else {
            const uint64_t s0 = slot_base;
            const uint64_t s1 = slot_base + k64K;
            CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&s1, 1, &fx.pfn[r * kRunPages + 1]) == 1);
            const uint32_t t1 = prefix | 1u;
            CHECK(gw::copy_to_guest(s1, &t1, sizeof(t1)));
            CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&s0, 1, &fx.pfn[r * kRunPages]) == 1);
            const uint32_t t0 = prefix | 0u;
            CHECK(gw::copy_to_guest(s0, &t0, sizeof(t0)));
            for (size_t i = 2; i < kRunPages; ++i) {
                const uint64_t si = slot_base + i * k64K;
                CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&si, 1, &fx.pfn[r * kRunPages + i]) == 1);
                if (i < kStampedTail) {
                    const uint32_t ti = prefix | static_cast<uint32_t>(i);
                    CHECK(gw::copy_to_guest(si, &ti, sizeof(ti)));
                }
            }
        }
        const uint64_t end_va = host_va_of_slot(slot_base + (kRunPages - 1) * k64K) + k64K;
        max_initial_va = std::max(max_initial_va, end_va);
    }
    const size_t initial_slabs = xmem_compact_slab_count_for_testing();
    const uint64_t initial_bytes = xmem_compact_slab_bytes_for_testing();
    CHECK(initial_slabs >= 3);
    CHECK(initial_bytes >= 24 * MiB);
    CHECK(xmem_verify_compact_slab_invariants_for_testing());

    // Unmap runs 1, 2, 3 (leaving run 0 live in its slab). Every emptied slab must be released
    // cleanly back to xmem_arena(), shrinking compact_slabs back down to 1 active slab.
    for (size_t r = 1; r < kRuns; ++r) {
        const uint64_t slot_base = W + (128 + r * 256) * k64K;
        unmap_run(slot_base, kRunPages);
    }
    CHECK(xmem_compact_slabs_released_for_testing() >= initial_slabs - 1);
    CHECK(xmem_compact_slab_count_for_testing() == 1);
    CHECK(xmem_compact_slab_bytes_for_testing() < initial_bytes);
    CHECK(xmem_verify_compact_slab_invariants_for_testing());

    // Run 0 is still completely intact.
    verify_run_stamps(W + 128 * k64K, kRunPages, 0x20000000u);

    // Remap a stamped page from each unmapped run and verify its evacuated non-zero bytes survived!
    for (size_t r = 1; r < kRuns; ++r) {
        const uint64_t probe_slot = W + (4096 + r * 16) * k64K;
        const size_t sample_idx = 7;
        CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&probe_slot, 1,
                                                   &fx.pfn[r * kRunPages + sample_idx]) == 1);
        uint32_t got = 0;
        CHECK(gw::copy_from_guest(&got, probe_slot, sizeof(got)));
        CHECK(got == (static_cast<uint32_t>((0x20u + r) << 24) | static_cast<uint32_t>(sample_idx)));
        const uint64_t zero = 0;
        CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&probe_slot, 1, &zero) == 1);
    }

    // Allocate 3 fresh 96-page runs reusing the released lower VA space (no monotonic climb
    // past `max_initial_va`!).
    uint64_t max_reused_va = 0;
    for (size_t r = 0; r < 3; ++r) {
        const uint64_t slot_base = W + (2048 + r * 256) * k64K;
        map_run_and_stamp(fx.pfn, 512 + r * kRunPages, slot_base, kRunPages,
                          static_cast<uint32_t>((0x50u + r) << 24));
        const uint64_t end_va = host_va_of_slot(slot_base + (kRunPages - 1) * k64K) + k64K;
        max_reused_va = std::max(max_reused_va, end_va);
    }
    CHECK(max_reused_va <= max_initial_va + 8 * MiB);
    CHECK(g_violation == 0);
    CHECK(gw::stats().split_pairs == 0);
    CHECK(xmem_verify_compact_slab_invariants_for_testing());
}

// 3. Above the reclaim-before-grow threshold (1.5 GiB default; lowered to 16 MiB here) with the
//    retired backlog over its cap (0 here), Pass-1 reclaims non-pinned retired frames BEFORE
//    allocating a new CompactSlab (forced) while respecting active WritePins from other threads.
void test_pass1_reclaim_before_growth_above_threshold_and_write_pin_safety() {
    DeferredPoolFixture fx;
    CHECK(fx.init(1024));

    // Set threshold to 16 MiB (2 x 8 MiB slabs).
    xmem_set_compact_slab_reclaim_threshold_for_testing(16 * MiB);
    xmem_set_retired_over_limit_cap_for_testing(0);
    // Pin the fallback grace clock and keep a reader behind so the retired frames stay until
    // Pass-1 needs them.
    xmem_set_retire_clock_for_testing(1'000'000);
    LaggingReader reader;

    // Fill 2 slabs (16 MiB total) by mapping two 80-page (5 MiB) runs -> reaches 16 MiB threshold.
    const uint64_t run_a = W + 64 * k64K;
    const uint64_t run_b = W + 512 * k64K;
    map_run_and_stamp(fx.pfn, 0, run_a, 80, 0x31000000u);
    map_run_and_stamp(fx.pfn, 128, run_b, 80, 0x32000000u);
    const uint64_t bytes_at_two_slabs = xmem_compact_slab_bytes_for_testing();
    CHECK(bytes_at_two_slabs >= 16 * MiB);
    CHECK(xmem_verify_compact_slab_invariants_for_testing());

    // Extend run_a by 24 pages so run_a relocates and leaves freshly retired frames whose
    // `source_slot` lies inside run_a (still mapped, the reader has not passed them).
    for (size_t i = 80; i < 104; ++i) {
        const uint64_t si = run_a + i * k64K;
        CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&si, 1, &fx.pfn[i]) == 1);
        const uint32_t ti = 0x31000000u | static_cast<uint32_t>(i);
        CHECK(gw::copy_to_guest(si, &ti, sizeof(ti)));
    }
    const size_t retired_after_run_a = xmem_retired_frame_count_for_testing();
    CHECK(retired_after_run_a > 0);
    CHECK(xmem_verify_compact_slab_invariants_for_testing());
    // The reader passes run_a's retirements (their frames become reusable by the next sweep) and
    // then lags behind every retirement of the churn below.
    reader.quiesce();

    // Hold a WritePin on run_a from another thread while churning runs above the threshold:
    // Pass-1 must preserve run_a's pinned retired frames while reclaiming non-pinned retired
    // frames in place rather than endlessly growing slabs, with zero data corruption or deadlock.
    std::atomic<bool> pin_ready{false};
    std::atomic<bool> stop_pin{false};
    std::atomic<uint64_t> pin_errors{0};
    std::thread pinner([&] {
        gw::WritePin pin(run_a, 104 * k64K);
        pin_ready.store(true, std::memory_order_release);
        while (!stop_pin.load(std::memory_order_acquire)) {
            uint32_t v = 0;
            if (!gw::copy_from_guest(&v, run_a, sizeof(v)) || v != 0x31000000u) {
                pin_errors.fetch_add(1, std::memory_order_relaxed);
            }
            std::this_thread::yield();
        }
        pin.release();
    });
    while (!pin_ready.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }

    // Churn several medium runs while the reader lags: without Pass-1 reclaim-before-grow, retired
    // frames would block reuse and balloon slabs far past 32 MiB.
    for (size_t iter = 0; iter < 12; ++iter) {
        const uint64_t churn_base = W + (1024 + (iter % 2) * 128) * k64K;
        const size_t pfn_off = 256 + (iter % 4) * 64;
        map_run_and_stamp(fx.pfn, pfn_off, churn_base, 48,
                          static_cast<uint32_t>((0x40u + iter) << 24));
        verify_run_stamps(churn_base, 48, static_cast<uint32_t>((0x40u + iter) << 24));
        unmap_run(churn_base, 48);
    }

    stop_pin.store(true, std::memory_order_release);
    pinner.join();

    CHECK(pin_errors.load() == 0);
    CHECK(g_violation == 0);
    CHECK(gw::stats().split_pairs == 0);
    // CompactSlabs stayed tightly bounded near the active working set (never ballooned).
    CHECK(xmem_compact_slab_bytes_for_testing() <= 32 * MiB);
    CHECK(retired_forced() > 0);
    verify_run_stamps(run_a, 104, 0x31000000u);
    verify_run_stamps(run_b, 80, 0x32000000u);
    CHECK(xmem_verify_compact_slab_invariants_for_testing());
    xmem_set_retire_clock_for_testing(0);
}

// 4. Mapped retired frames wait for a reader that has not passed their epoch, however long it
//    takes (the old 20 ms grace is gone), go as soon as it passes one, and a reader that never does
//    holds them back only for the fallback grace (counted as forced).
void test_retired_frames_wait_for_lagging_reader() {
    DeferredPoolFixture fx;
    CHECK(fx.init(512));
    xmem_set_retire_clock_for_testing(1'000'000);
    auto reader = std::make_unique<LaggingReader>();

    // Create a run, block its rightward growth, then extend it: it relocates and retires its old
    // slab frames while its window slots stay mapped.
    const uint64_t run_base = W + 64 * k64K;
    map_run_and_stamp(fx.pfn, 0, run_base, 24, 0x61000000u);
    const uint64_t blocker = W + 256 * k64K;
    map_run_and_stamp(fx.pfn, 100, blocker, 100, 0x62000000u);
    for (size_t i = 24; i < 64; ++i) {
        const uint64_t si = run_base + i * k64K;
        CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&si, 1, &fx.pfn[i]) == 1);
        const uint32_t ti = 0x61000000u | static_cast<uint32_t>(i);
        CHECK(gw::copy_to_guest(si, &ti, sizeof(ti)));
    }
    CHECK(xmem_verify_compact_slab_invariants_for_testing());
    CHECK(xmem_retired_frame_count_for_testing() > 0);

    // 30 ms later (past the old 20 ms grace) an unmap sweeps: run_base's retired frames stay.
    xmem_set_retire_clock_for_testing(1'030'000);
    unmap_run(blocker, 100);
    const size_t held = xmem_retired_frame_count_for_testing();
    CHECK(held > 0);

    // The reader passes an epoch (an import call): the next sweep reuses them, nothing forced.
    reader->quiesce();
    const uint64_t probe = W + 1024 * k64K;
    map_run_and_stamp(fx.pfn, 300, probe, 4, 0x63000000u);
    xmem_set_retire_clock_for_testing(1'060'000);
    reader->quiesce();
    unmap_run(probe, 4);
    CHECK(xmem_retired_frame_count_for_testing() == 0);
    CHECK(retired_forced() == 0);
    verify_run_stamps(run_base, 64, 0x61000000u);

    // Retire again while the reader lags: only the fallback grace (1 s) frees them, counted.
    const uint64_t run2 = W + 1536 * k64K;
    map_run_and_stamp(fx.pfn, 320, run2, 8, 0x65000000u);
    const uint64_t blocker2 = W + 2048 * k64K;
    map_run_and_stamp(fx.pfn, 400, blocker2, 40, 0x64000000u);
    for (size_t i = 8; i < 40; ++i) {
        const uint64_t si = run2 + i * k64K;
        CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&si, 1, &fx.pfn[320 + i]) == 1);
        const uint32_t ti = 0x65000000u | static_cast<uint32_t>(i);
        CHECK(gw::copy_to_guest(si, &ti, sizeof(ti)));
    }
    xmem_set_retire_clock_for_testing(1'500'000);
    unmap_run(blocker2, 40);
    CHECK(xmem_retired_frame_count_for_testing() > 0);
    CHECK(retired_forced() == 0);
    xmem_set_retire_clock_for_testing(2'200'000);
    map_run_and_stamp(fx.pfn, 450, blocker2, 2, 0x66000000u);
    unmap_run(blocker2, 2);
    CHECK(xmem_retired_frame_count_for_testing() == 0);
    CHECK(retired_forced() > 0);
    verify_run_stamps(run2, 40, 0x65000000u);

    reader.reset();
    CHECK(xmem_verify_compact_slab_invariants_for_testing());
    verify_run_stamps(run_base, 64, 0x61000000u);
    xmem_set_retire_clock_for_testing(0);
}

// 5. Sustained streaming stress: 40 cycles of interleaved map / grow / relocate / unmap (>200 MiB
//    cumulative streaming traffic) with a concurrent reader thread — verifies bounded CompactSlab
//    footprint, bounded highest arena VA, empty slab release, zero corruption, and full invariants.
void test_stress_streaming_cycles_bounded_va_and_data_integrity() {
    DeferredPoolFixture fx;
    CHECK(fx.init(2048));

    // Keep a stable live run read continuously by a background thread throughout all churn cycles.
    const uint64_t stable_base = W + 16 * k64K;
    map_run_and_stamp(fx.pfn, 0, stable_base, 16, 0xA5000000u);

    std::atomic<bool> stop_reader{false};
    std::atomic<uint64_t> reader_errors{0};
    std::atomic<uint64_t> reader_checks{0};
    std::thread reader([&] {
        while (!stop_reader.load(std::memory_order_acquire)) {
            for (size_t i = 0; i < 16; ++i) {
                uint32_t v = 0;
                if (!gw::copy_from_guest(&v, stable_base + i * k64K, sizeof(v)) ||
                    v != (0xA5000000u | static_cast<uint32_t>(i))) {
                    reader_errors.fetch_add(1, std::memory_order_relaxed);
                }
            }
            reader_checks.fetch_add(1, std::memory_order_release);
        }
    });
    while (reader_checks.load(std::memory_order_acquire) == 0) {
        std::this_thread::yield();
    }

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t peak_slab_bytes = 0;
    uint64_t warmup_max_va = 0;
    uint64_t late_max_va = 0;

    constexpr size_t kCycles = 40;
    constexpr size_t kSlotsPerCycle = 3;
    constexpr size_t kRunLen = 32;  // 2 MiB per run -> 6 MiB per cycle -> 240 MiB cumulative!
    // Cycle across a fixed 12-run (24 MiB) physical-page working set, mirroring the title's
    // fixed streaming pool reusing pages across 40 streaming rounds (240 MiB cumulative).
    for (size_t c = 0; c < kCycles; ++c) {
        for (size_t r = 0; r < kSlotsPerCycle; ++r) {
            const uint64_t base = W + (256 + r * 128) * k64K;
            const size_t pfn_off = 64 + ((c * kSlotsPerCycle + r) % 12) * kRunLen;
            const uint32_t tag = static_cast<uint32_t>(((c * 4 + r + 1) & 0xFFu) << 24);
            map_run_and_stamp(fx.pfn, pfn_off, base, kRunLen, tag);
            verify_run_stamps(base, kRunLen, tag);
            const uint64_t slab_hi = xmem_compact_slab_max_va_for_testing();
            if (c < 6) {
                warmup_max_va = std::max(warmup_max_va, slab_hi);
            } else {
                late_max_va = std::max(late_max_va, slab_hi);
            }
        }
        peak_slab_bytes = std::max(peak_slab_bytes, xmem_compact_slab_bytes_for_testing());
        CHECK(xmem_verify_compact_slab_invariants_for_testing());
        for (size_t r = 0; r < kSlotsPerCycle; ++r) {
            const uint64_t base = W + (256 + r * 128) * k64K;
            unmap_run(base, kRunLen);
        }
        CHECK(xmem_verify_compact_slab_invariants_for_testing());
    }

    stop_reader.store(true, std::memory_order_release);
    reader.join();

    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
    CHECK(reader_errors.load() == 0);
    CHECK(reader_checks.load() > 0);
    CHECK(g_violation == 0);
    CHECK(gw::stats().split_pairs == 0);
    CHECK(elapsed_ms < 10000);
    // Peak compact slab footprint must stay bounded to a tiny fraction of the 240 MiB streamed.
    CHECK(peak_slab_bytes <= 32 * MiB);
    // Late cycles (cycles 6..39, >200 MiB streamed) must reuse existing/released lower slab VAs
    // without monotonic VA climbing.
    if (!(late_max_va <= warmup_max_va + 8 * MiB)) {
        const auto gs = playgta6::os::default_guest_heap().stats();
        std::fprintf(
            stderr,
            "  [diag] elapsed_ms=%lld peak_slab=%llu MiB slabs=%zu warmup_max_va=0x%llx "
            "late_max_va=0x%llx released=%llu heap_segs=%llu heap_reclaimed=%llu\n",
            static_cast<long long>(elapsed_ms),
            static_cast<unsigned long long>(peak_slab_bytes >> 20),
            xmem_compact_slab_count_for_testing(),
            static_cast<unsigned long long>(warmup_max_va),
            static_cast<unsigned long long>(late_max_va),
            static_cast<unsigned long long>(xmem_compact_slabs_released_for_testing()),
            static_cast<unsigned long long>(gs.active_segments),
            static_cast<unsigned long long>(gs.segments_reclaimed));
    }
    CHECK(late_max_va <= warmup_max_va + 8 * MiB);
    // Retired GuestHeap stores drained cleanly without pinning segments.
    CHECK(xmem_retired_stores_reclaimed_for_testing() > 0);
    CHECK(xmem_retired_store_count_for_testing() <= 32);
    // Growing a temporary 224-page (14 MiB) run across slabs and unmapping/reusing its pages
    // must also release emptied slabs cleanly back to xmem_arena().
    const uint64_t released_before_big = xmem_compact_slabs_released_for_testing();
    const uint64_t big_base = W + 2048 * k64K;
    map_run_and_stamp(fx.pfn, 600, big_base, 224, 0xEE000000u);
    verify_run_stamps(big_base, 224, 0xEE000000u);
    unmap_run(big_base, 224);
    CHECK(pg6_xbox_XMemFreePhysicalPages(224, &fx.pfn[600]) == 1);
    fx.pfn.erase(fx.pfn.begin() + 600, fx.pfn.begin() + 600 + 224);
    CHECK(xmem_compact_slabs_released_for_testing() > released_before_big);
    verify_run_stamps(stable_base, 16, 0xA5000000u);
    CHECK(xmem_verify_compact_slab_invariants_for_testing());
}

// 6. One XMemMapPhysicalPagesScatter call over a long run of consecutive slots (how the title maps
//    a large allocation): the slab for the run is sized for the pages still to come in the call, so
//    each page moves about once. Before, the run outgrew its +4 MiB headroom every ~64 pages and was
//    copied whole to a new slab each time (quadratic: ~2 GiB copied for a 128 MiB run, seconds of CPU).
void test_single_scatter_call_long_run_moves_each_page_once() {
    constexpr size_t kPages = 2048;  // 128 MiB
    DeferredPoolFixture fx;
    CHECK(fx.init(kPages));
    const auto before = playgta6::os::scarlett::xmem_window_contiguity();
    const uint64_t base = W + 4096 * k64K;
    std::vector<uint64_t> vas(kPages);
    for (size_t i = 0; i < kPages; ++i) {
        vas[i] = base + i * k64K;
    }
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(vas.data(), kPages, fx.pfn.data()) == 1);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const auto after = playgta6::os::scarlett::xmem_window_contiguity();
    const uint64_t moved = after.run_bytes_moved - before.run_bytes_moved;
    const uint64_t relocations = after.run_relocations - before.run_relocations;
    std::printf("  single scatter call, %zu pages: %.1f ms, %llu relocation(s), %llu MiB moved, slabs %llu MiB\n",
                kPages, ms, static_cast<unsigned long long>(relocations),
                static_cast<unsigned long long>(moved / MiB),
                static_cast<unsigned long long>(xmem_compact_slab_bytes_for_testing() / MiB));
    CHECK(g_violation == 0);
    CHECK(relocations <= 2);
    CHECK(moved <= 2 * kPages * k64K);
    // The run's slab is sized for the run plus the usual headroom, not more.
    CHECK(xmem_compact_slab_bytes_for_testing() <= kPages * k64K + 8 * MiB);
    for (size_t i = 0; i < kPages; ++i) {
        const uint32_t tag = 0x5C000000u | static_cast<uint32_t>(i);
        CHECK(gw::copy_to_guest(vas[i], &tag, sizeof(tag)));
    }
    const uint8_t* h0 = static_cast<const uint8_t*>(gw::slot_host(base));
    for (size_t i = 0; i < kPages; ++i) {
        uint32_t got = 0;
        CHECK(static_cast<const uint8_t*>(gw::slot_host(vas[i])) == h0 + i * k64K);
        CHECK(gw::copy_from_guest(&got, vas[i], sizeof(got)));
        CHECK(got == (0x5C000000u | static_cast<uint32_t>(i)));
    }
    CHECK(xmem_verify_compact_slab_invariants_for_testing());
}

// 7. Over the reclaim threshold with a reader paused between loading a delta (run_a's host base)
//    and reading through it, while run_a relocates and other runs churn. With the default retired
//    backlog cap, slabs grow past the threshold instead of reusing the frames the reader holds: no
//    torn read, nothing forced. With the cap at 0 (the hard limit) the same pressure forces reuse,
//    counted.
void run_over_limit_with_paused_reader(uint64_t cap, bool expect_forced) {
    namespace re = playgta6::os::reader_epochs;
    DeferredPoolFixture fx;
    CHECK(fx.init(1024));
    xmem_set_compact_slab_reclaim_threshold_for_testing(16 * MiB);
    if (cap != UINT64_MAX) {
        xmem_set_retired_over_limit_cap_for_testing(cap);
    }
    xmem_set_retire_clock_for_testing(1'000'000);  // the 1 s fallback never fires

    constexpr size_t kRunA = 200;
    const uint64_t run_a = W + 64 * k64K;
    const uint64_t run_b = W + 512 * k64K;
    map_run_and_stamp(fx.pfn, 0, run_a, 80, 0x71000000u);
    map_run_and_stamp(fx.pfn, 128, run_b, 80, 0x72000000u);
    CHECK(xmem_compact_slab_bytes_for_testing() >= 16 * MiB);
    const uint64_t forced_before = retired_forced();
    const uint64_t grows_before = playgta6::os::scarlett::xmem_compact_slab_summary().over_limit_grows;

    std::atomic<int> phase{0};
    std::atomic<uint64_t> torn{0};
    std::thread reader([&] {
        const re::GuestCodeScope online;
        re::quiesce();  // an import call, then lifted code loads the delta...
        const uint8_t* base = static_cast<const uint8_t*>(gw::slot_host(run_a));
        phase.store(1, std::memory_order_release);
        while (phase.load(std::memory_order_acquire) != 2) {  // ...and is descheduled
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        for (size_t i = 0; i < 80; ++i) {
            uint32_t v = 0;
            std::memcpy(&v, base + i * k64K, sizeof(v));
            if (v != (0x71000000u | static_cast<uint32_t>(i))) {
                torn.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });
    while (phase.load(std::memory_order_acquire) != 1) {
        std::this_thread::yield();
    }

    // run_a grows by more than its +4 MiB headroom: it relocates and retires the frames the reader
    // still reads.
    const void* base_before = gw::slot_host(run_a);
    for (size_t i = 80; i < kRunA; ++i) {
        const uint64_t si = run_a + i * k64K;
        CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&si, 1, &fx.pfn[600 + i - 80]) == 1);
        const uint32_t ti = 0x71000000u | static_cast<uint32_t>(i);
        CHECK(gw::copy_to_guest(si, &ti, sizeof(ti)));
    }
    CHECK(gw::slot_host(run_a) != base_before);
    CHECK(xmem_retired_frame_count_for_testing() > 0);
    // Churn above the threshold: every new run needs frames the slabs do not have free.
    for (size_t iter = 0; iter < 12; ++iter) {
        const uint64_t churn_base = W + (1024 + (iter % 2) * 128) * k64K;
        const size_t pfn_off = 256 + (iter % 4) * 64;
        const uint32_t tag = static_cast<uint32_t>((0x80u + iter) << 24);
        map_run_and_stamp(fx.pfn, pfn_off, churn_base, 48, tag);
        verify_run_stamps(churn_base, 48, tag);
        unmap_run(churn_base, 48);
    }
    phase.store(2, std::memory_order_release);
    reader.join();

    const auto summary = playgta6::os::scarlett::xmem_compact_slab_summary();
    std::printf("  over limit, paused reader, cap %s: torn %llu, forced %llu, grows %llu, slabs %llu MiB\n",
                cap == UINT64_MAX ? "default" : "0",
                static_cast<unsigned long long>(torn.load()),
                static_cast<unsigned long long>(summary.retired_forced - forced_before),
                static_cast<unsigned long long>(summary.over_limit_grows - grows_before),
                static_cast<unsigned long long>(summary.bytes / MiB));
    if (expect_forced) {
        CHECK(summary.retired_forced > forced_before);
    } else {
        CHECK(torn.load() == 0);
        CHECK(summary.retired_forced == forced_before);
        CHECK(summary.over_limit_grows > grows_before);
    }
    CHECK(g_violation == 0);
    verify_run_stamps(run_a, kRunA, 0x71000000u);
    verify_run_stamps(run_b, 80, 0x72000000u);
    CHECK(xmem_verify_compact_slab_invariants_for_testing());
    xmem_set_retire_clock_for_testing(0);
}

void test_over_limit_grows_instead_of_reusing_frames_a_paused_reader_holds() {
    run_over_limit_with_paused_reader(UINT64_MAX, /*expect_forced=*/false);
    run_over_limit_with_paused_reader(0, /*expect_forced=*/true);
}

// 8. Over the reclaim threshold with a reader that keeps passing epochs (an import call every
//    ~100 us): the bounded wait or the safe sweep finds the retired frames, so slabs stay near the
//    threshold and nothing is forced.
void test_over_limit_reuses_frames_an_active_reader_passed() {
    namespace re = playgta6::os::reader_epochs;
    DeferredPoolFixture fx;
    CHECK(fx.init(1024));
    xmem_set_compact_slab_reclaim_threshold_for_testing(16 * MiB);
    xmem_set_retire_clock_for_testing(1'000'000);
    std::atomic<bool> stop{false};
    std::atomic<bool> started{false};
    std::thread reader([&] {
        const re::GuestCodeScope online;
        started.store(true, std::memory_order_release);
        while (!stop.load(std::memory_order_acquire)) {
            re::quiesce();
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    });
    while (!started.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    const uint64_t run_a = W + 64 * k64K;
    map_run_and_stamp(fx.pfn, 0, run_a, 80, 0x91000000u);
    map_run_and_stamp(fx.pfn, 128, W + 512 * k64K, 80, 0x92000000u);
    for (size_t iter = 0; iter < 12; ++iter) {
        const uint64_t churn_base = W + (1024 + (iter % 2) * 128) * k64K;
        const size_t pfn_off = 256 + (iter % 4) * 64;
        const uint32_t tag = static_cast<uint32_t>((0xA0u + iter) << 24);
        map_run_and_stamp(fx.pfn, pfn_off, churn_base, 48, tag);
        verify_run_stamps(churn_base, 48, tag);
        unmap_run(churn_base, 48);
    }
    stop.store(true, std::memory_order_release);
    reader.join();
    CHECK(retired_forced() == 0);
    CHECK(xmem_compact_slab_bytes_for_testing() <= 32 * MiB);
    verify_run_stamps(run_a, 80, 0x91000000u);
    CHECK(xmem_verify_compact_slab_invariants_for_testing());
    xmem_set_retire_clock_for_testing(0);
}

}  // namespace

// 9. #3423: reading a never-written page of the deferred pool view (the GPU page table does it for
//    streamed textures) returns zeros without making a 64 KiB store for the page; a written page
//    still reads its bytes.
void test_reading_an_untouched_pool_page_makes_no_store() {
    using playgta6::os::scarlett::xmem_memory_summary;
    using playgta6::os::scarlett::xmem_read_mapped_page;
    DeferredPoolFixture fx;
    CHECK(fx.init(16));
    const uint64_t pool_va = arena().guest_address(fx.pool);
    const auto before = xmem_memory_summary();
    const uint64_t heap_before = playgta6::os::default_guest_heap().stats().live_bytes;

    uint8_t buf[64];
    std::memset(buf, 0xCC, sizeof(buf));
    CHECK(xmem_read_mapped_page(pool_va + 3 * k64K, 4096, buf, sizeof(buf)));
    CHECK(std::all_of(buf, buf + sizeof(buf), [](uint8_t b) { return b == 0; }));
    const auto after = xmem_memory_summary();
    CHECK(after.pages_unbacked == before.pages_unbacked);
    CHECK(after.pages_in_store == before.pages_in_store);
    CHECK(after.zero_page_reads == before.zero_page_reads + 1);
    CHECK(playgta6::os::default_guest_heap().stats().live_bytes == heap_before);

    const uint64_t slot = W + 32 * k64K;
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&slot, 1, &fx.pfn[3]) == 1);
    const uint32_t tag = 0x3423A5A5u;
    CHECK(gw::copy_to_guest(slot + 4096, &tag, sizeof(tag)));
    unmap_run(slot, 1);
    uint32_t got = 0;
    CHECK(xmem_read_mapped_page(pool_va + 3 * k64K, 4096, &got, sizeof(got)));
    CHECK(got == tag);
    CHECK(xmem_memory_summary().zero_page_reads == before.zero_page_reads + 1);
}

// 10. #3423: a page mapped into the CPU window and never written there (a buffer only the GPU
//     fills) drops its zeroed 64 KiB store when it leaves the window, and reads as zero when it is
//     mapped again; a page written there keeps its store and its bytes.
void test_unwritten_page_drops_its_zero_store_when_unmapped() {
    using playgta6::os::scarlett::xmem_memory_summary;
    DeferredPoolFixture fx;
    CHECK(fx.init(16));
    const uint64_t a = W + 64 * k64K;  // isolated slots: their pages live in stores, not slabs
    const uint64_t b = W + 96 * k64K;
    const auto before = xmem_memory_summary();
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&a, 1, &fx.pfn[0]) == 1);
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&b, 1, &fx.pfn[1]) == 1);
    CHECK(xmem_memory_summary().pages_in_store == before.pages_in_store + 2);
    const uint32_t tag = 0x5EED3423u;
    CHECK(gw::copy_to_guest(b + 128, &tag, sizeof(tag)));

    unmap_run(a, 1);
    unmap_run(b, 1);
    const auto after = xmem_memory_summary();
    CHECK(after.pages_in_store == before.pages_in_store + 1);
    CHECK(after.pages_unbacked == before.pages_unbacked - 1);
    CHECK(after.zero_stores_dropped == before.zero_stores_dropped + 1);

    // Mapped again (b at a's old slot, a at b's): a reads zeros, b its bytes.
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&b, 1, &fx.pfn[0]) == 1);
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&a, 1, &fx.pfn[1]) == 1);
    uint32_t got_a = 0xFFFFFFFFu;
    uint32_t got_b = 0;
    CHECK(gw::copy_from_guest(&got_a, b + 128, sizeof(got_a)));
    CHECK(gw::copy_from_guest(&got_b, a + 128, sizeof(got_b)));
    CHECK(got_a == 0);
    CHECK(got_b == tag);
    unmap_run(a, 1);
    unmap_run(b, 1);
    CHECK(xmem_memory_summary().zero_stores_dropped == before.zero_stores_dropped + 2);
    CHECK(xmem_verify_compact_slab_invariants_for_testing());
}

int main() {
    std::printf("test_compact_slab_reclaim\n");
    test_8mib_slab_sizing_and_tight_padding();
    test_empty_slab_release_and_lower_va_reuse();
    test_pass1_reclaim_before_growth_above_threshold_and_write_pin_safety();
    test_retired_frames_wait_for_lagging_reader();
    test_stress_streaming_cycles_bounded_va_and_data_integrity();
    test_single_scatter_call_long_run_moves_each_page_once();
    test_over_limit_grows_instead_of_reusing_frames_a_paused_reader_holds();
    test_over_limit_reuses_frames_an_active_reader_passed();
    test_reading_an_untouched_pool_page_makes_no_store();
    test_unwritten_page_drops_its_zero_store_when_unmapped();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_compact_slab_reclaim: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_compact_slab_reclaim: all tests passed\n");
    return 0;
}
