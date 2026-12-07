// Regression & unit tests for Wave 7I (R26 Rank 1, Refs #2419):
// 1. FramePacer::wait_event eliminates the 34ms -> 66.7ms (15 FPS) quantization cliff when a frame
//    finishes slightly past a 30 Hz vblank boundary, and advances `last = current` to prevent
//    multi-tick catch-up micro-stutter bursts while still pacing fast frames smoothly to 30 Hz.
// 2. First missed cross-thread WaitFrameEventX(PRESENT) token wait caps at <= 34 ms (not 500 ms),
//    while timely cross-thread PresentX arrivals still wake cleanly.
// 3. Title-driven PresentPacer::present() skips redundant sleeps by default so enabling
//    `--present-pacing=1` alongside SetFrameIntervalX / WaitFrameEventX never double-waits.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <thread>
#include <vector>

#include "gpu/d3d12_guest_objects.h"
#include "gpu/d3d12_xs_exports.h"
#include "gpu/d3d12_xs_xbox.h"
#include "gpu/present_pacing.h"
#include "guest/com_bridge.h"
#include "os/host_sleep.h"
#include "os/vmem.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);       \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

namespace dg = playgta6::gpu::d3d12_guest;
namespace xb = playgta6::gpu::d3d12_guest::xbox;
namespace com = playgta6::guest::com;
namespace os = playgta6::os;
using playgta6::gpu::PresentPacer;
using Clock = std::chrono::steady_clock;

void sleep_ms(int ms) {
    os::host_sleep::sleep_for(std::chrono::milliseconds(ms));
}

void test_fast_frame_paces_smoothly_to_30hz_boundary() {
    xb::FramePacer pacer;
    pacer.set_interval(33333u, 1u);  // 30 Hz

    uint64_t f0 = 0;
    CHECK(pacer.wait_event(0, 1000, &f0) == xb::FramePacer::WaitResult::Ok);
    const auto t_frame0 = Clock::now();

    // Fast frame: 10 ms of CPU work (< 33.3 ms) must still sleep to the next 30 Hz boundary.
    sleep_ms(10);
    uint64_t f1 = 0;
    const auto t_wait1_start = Clock::now();
    CHECK(pacer.wait_event(0, 1000, &f1) == xb::FramePacer::WaitResult::Ok);
    const auto t_frame1 = Clock::now();

    const auto wait1_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t_frame1 - t_wait1_start).count();
    const auto frame1_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t_frame1 - t_frame0).count();
    CHECK(f1 > f0);
    CHECK(pacer.last_event_tick(0) == f1);
    CHECK(wait1_ms >= 15);
    CHECK(frame1_ms >= 28 && frame1_ms < 120);

    // A second immediate wait on the same kind never ends on the same tick.
    uint64_t f2 = 0;
    const auto t_wait2_start = Clock::now();
    CHECK(pacer.wait_event(0, 1000, &f2) == xb::FramePacer::WaitResult::Ok);
    const auto wait2_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t_wait2_start).count();
    CHECK(f2 > f1);
    CHECK(wait2_ms >= 20 && wait2_ms < 120);
}

void test_slightly_late_frame_no_quantization_cliff() {
    xb::FramePacer pacer;
    pacer.set_interval(33333u, 1u);  // 30 Hz (33.333 ms)

    uint64_t f0 = 0;
    CHECK(pacer.wait_event(0, 1000, &f0) == xb::FramePacer::WaitResult::Ok);

    // Repeat 3 slightly-late frames (~34 ms each, landing at `current == last + 1`):
    // Previously `current > last + 1` failed and slept another ~32.6 ms (quantizing 29.4 FPS -> 15 FPS).
    std::vector<int64_t> wait_us_samples;
    uint64_t prev = f0;
    for (int i = 0; i < 3; ++i) {
        sleep_ms(34);
        // Ensure the clock actually crossed the 33.333 ms tick boundary even if host sleep woke slightly early.
        const auto guard_deadline = Clock::now() + std::chrono::milliseconds(10);
        while (pacer.current_frame() <= prev && Clock::now() < guard_deadline) {
            std::this_thread::yield();
        }
        const uint64_t cur_at_entry = pacer.current_frame();
        CHECK(cur_at_entry >= prev + 1);

        uint64_t f_late = 0;
        const auto t_wait_start = Clock::now();
        CHECK(pacer.wait_event(0, 1000, &f_late) == xb::FramePacer::WaitResult::Ok);
        const auto wait_us =
            std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t_wait_start).count();
        wait_us_samples.push_back(wait_us);

        CHECK(f_late >= cur_at_entry);
        CHECK(pacer.last_event_tick(0) == f_late);
        // Must NEVER hit the ~32.6 ms quantization cliff.
        CHECK(wait_us < 10'000);
        prev = f_late;
    }
    std::sort(wait_us_samples.begin(), wait_us_samples.end());
    // Median immediate return is strictly < 2 ms (typically < 0.05 ms).
    CHECK(wait_us_samples[wait_us_samples.size() / 2] < 2'000);

    // Immediately after a slightly late frame returns, a fast 10 ms frame must sleep cleanly to
    // the next 30 Hz boundary (proving `last = current` prevents bursty catch-up stutter).
    xb::FramePacer fresh_pacer;
    fresh_pacer.set_interval(33333u, 1u);
    uint64_t g0 = 0;
    CHECK(fresh_pacer.wait_event(0, 1000, &g0) == xb::FramePacer::WaitResult::Ok);
    sleep_ms(34);
    const auto fresh_guard = Clock::now() + std::chrono::milliseconds(10);
    while (fresh_pacer.current_frame() <= g0 && Clock::now() < fresh_guard) {
        std::this_thread::yield();
    }
    uint64_t g1 = 0;
    const auto t_g1_wait = Clock::now();
    CHECK(fresh_pacer.wait_event(0, 1000, &g1) == xb::FramePacer::WaitResult::Ok);
    CHECK(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t_g1_wait).count() < 10);
    CHECK(g1 >= g0 + 1);

    const auto t_next_frame_start = Clock::now();
    sleep_ms(10);
    uint64_t g2 = 0;
    const auto t_next_wait_start = Clock::now();
    CHECK(fresh_pacer.wait_event(0, 1000, &g2) == xb::FramePacer::WaitResult::Ok);
    const auto t_next_done = Clock::now();
    const auto next_wait_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t_next_done - t_next_wait_start).count();
    const auto next_frame_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t_next_done - t_next_frame_start).count();
    CHECK(g2 > g1);
    CHECK(next_wait_ms >= 10);
    CHECK(next_frame_ms >= 22 && next_frame_ms < 120);
}

void test_multi_tick_stall_advances_to_current_no_catchup_burst() {
    xb::FramePacer pacer;
    pacer.set_interval(20000u, 1u);  // 20 ms

    uint64_t f0 = 0;
    CHECK(pacer.wait_event(1, 1000, &f0) == xb::FramePacer::WaitResult::Ok);

    // Simulate a 75 ms hitch (~3.75 ticks behind).
    sleep_ms(75);
    const uint64_t cur = pacer.current_frame();
    CHECK(cur >= f0 + 3);

    uint64_t f1 = 0;
    const auto t0 = Clock::now();
    CHECK(pacer.wait_event(1, 1000, &f1) == xb::FramePacer::WaitResult::Ok);
    const auto catchup_us =
        std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count();
    // Returns immediately AND jumps directly to `current` (NOT `f0 + 1`).
    CHECK(catchup_us < 5'000);
    CHECK(f1 >= cur);
    CHECK(pacer.last_event_tick(1) == f1);

    // Next two waits immediately after the hitch must pace tick-by-tick (`f1 + 1`, `f1 + 2`),
    // spanning at least one full 20 ms interval regardless of where `sleep_ms(75)` landed in phase.
    // Under the old `last = last + 1` bug, both `f2` and `f3` returned in 0 ms (catch-up burst!).
    uint64_t f2 = 0;
    uint64_t f3 = 0;
    const auto t1 = Clock::now();
    CHECK(pacer.wait_event(1, 1000, &f2) == xb::FramePacer::WaitResult::Ok);
    CHECK(pacer.wait_event(1, 1000, &f3) == xb::FramePacer::WaitResult::Ok);
    const auto two_ticks_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t1).count();
    CHECK(f2 > f1 && f3 > f2);
    CHECK(two_ticks_ms >= 18 && two_ticks_ms < 150);

    // Shutdown still takes precedence over the overdue fast-path.
    sleep_ms(30);
    pacer.shutdown();
    uint64_t f_shut = 0;
    CHECK(pacer.wait_event(1, 1000, &f_shut) == xb::FramePacer::WaitResult::Shutdown);
}

void test_missed_present_token_caps_at_34ms() {
    auto arena = std::make_shared<os::VirtualMemoryArena>();
    com::set_guest_memory(arena.get());
    playgta6::gpu::present_pacer().reset_for_testing();
    playgta6::gpu::present_pacer().set_enabled(false);

    dg::DeviceOptions opts;
    opts.sink = [](const uint8_t*, size_t) {};
    opts.fence_publish_lag = false;
    com::Ref<dg::Device> dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
    CHECK(static_cast<bool>(dev));
    dev->initialize_guest_payload();

    dg::GuestCommandQueueDesc qdesc{};
    com::Ref<dg::CommandQueue> queue =
        com::create_object<dg::CommandQueue>(com::implements(dg::kID3D12CommandQueue), dev, qdesc);
    CHECK(static_cast<bool>(queue));

    // Set 30 Hz interval (33333 us).
    CHECK(dev->SetFrameIntervalX(0, 33333u, 1u, 0u) == dg::kSOk);

    const uint64_t guest_page = arena->reserve(0, os::kPageSize, os::PageProtect::ReadWrite);
    CHECK(guest_page != 0 && arena->commit(guest_page, os::kPageSize, os::PageProtect::ReadWrite));
    const uint64_t origin_va = guest_page;
    const uint64_t wait_va = guest_page + 0x10;
    const uint64_t plane_va = guest_page + 0x40;
    const uint64_t params_va = guest_page + 0x100;
    const uint32_t immediate_param = 1u;
    CHECK(arena->write(params_va, &immediate_param, sizeof(immediate_param)));

    // 1) VERY FIRST missed cross-thread PRESENT token wait (consecutive_unpresented_waits_ == 0)
    //    must cap at <= 34 ms (one 30 Hz frame), NOT burn 500 ms!
    {
        const uint64_t zero = 0;
        CHECK(arena->write(origin_va, &zero, sizeof(zero)));
        CHECK(dev->WaitFrameEventX(0, 0, 0, 2, dg::GuestPtr<uint64_t>(origin_va)) == dg::kSOk);
        uint64_t missed_tok = 0;
        CHECK(arena->read(origin_va, &missed_tok, sizeof(missed_tok)));
        CHECK(missed_tok != 0);
        CHECK(arena->write(wait_va, &missed_tok, sizeof(missed_tok)));

        int64_t wait_ms = -1;
        dg::HResult wait_hr = -1;
        std::thread worker([&] {
            const auto t0 = Clock::now();
            wait_hr = dev->WaitFrameEventX(2, 0xFFFFFFFFu, 0, 0, dg::GuestPtr<uint64_t>(wait_va));
            wait_ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
        });
        worker.join();

        CHECK(wait_hr == dg::kSOk);
        // Must have waited near the 34 ms cap, and definitely nowhere near the old 500 ms stall.
        CHECK(wait_ms >= 20);
        CHECK(wait_ms < 150);
        CHECK(dev->counter(xb::Counter::PresentWaitsUnpresented) == 1);
    }

    // 2) A timely cross-thread PresentX arriving within 10 ms (< 34 ms cap) still satisfies the wait.
    {
        // Reset backoff with a satisfied present first so consecutive_unpresented_waits_ == 0 again.
        const uint64_t zero = 0;
        CHECK(arena->write(origin_va, &zero, sizeof(zero)));
        CHECK(dev->WaitFrameEventX(0, 0, 0, 2, dg::GuestPtr<uint64_t>(origin_va)) == dg::kSOk);
        uint64_t tok = 0;
        CHECK(arena->read(origin_va, &tok, sizeof(tok)));
        CHECK(arena->write(wait_va, &tok, sizeof(tok)));

        std::atomic<bool> entered{false};
        std::atomic<bool> woke{false};
        dg::HResult wait_hr = -1;
        std::thread worker([&] {
            entered.store(true, std::memory_order_release);
            wait_hr = dev->WaitFrameEventX(2, 0xFFFFFFFFu, 0, 0, dg::GuestPtr<uint64_t>(wait_va));
            woke.store(true, std::memory_order_release);
        });
        while (!entered.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        sleep_ms(10);
        CHECK(!woke.load(std::memory_order_acquire));

        xb::GuestPresentPlaneX plane{};
        plane.Token = tok;
        CHECK(arena->write(plane_va, &plane, sizeof(plane)));
        CHECK(queue->PresentX(1u, plane_va, params_va) == dg::kSOk);
        worker.join();

        CHECK(wait_hr == dg::kSOk);
        CHECK(woke.load(std::memory_order_acquire));
        CHECK(dev->counter(xb::Counter::PresentWaitsSatisfied) == 1);
    }

    dev->shutdown_frame_events();
    queue.reset();
    dev.reset();
    arena->release(guest_page);
    com::reset_com_bridge();
    playgta6::gpu::d3d12_xs_exports::reset_for_tests();
    playgta6::gpu::present_pacer().reset_for_testing();
}

void test_title_driven_present_pacer_no_double_wait() {
    // 1) Unit test on PresentPacer with FakeClock: title-driven default (!honor_interval) never
    //    sleeps even on tight consecutive presents with interval > 0.
    {
        PresentPacer p;
        const auto origin = PresentPacer::Clock::time_point{} + std::chrono::hours(1);
        auto now = origin + std::chrono::milliseconds(5);
        std::vector<PresentPacer::Clock::time_point> sleeps;
        p.set_clock_for_testing(
            [&] { return now; },
            [&](PresentPacer::Clock::time_point t) {
                sleeps.push_back(t);
                if (t > now) now = t;
            },
            origin);
        p.set_enabled(true);
        p.set_title_driven(true);
        CHECK(p.title_driven());
        CHECK(!p.honor_interval());

        // Simulate Frame 1 presenting late, then Frame 2 presenting only 8 ms later (< 16.67 ms).
        (void)p.present(2);
        now += std::chrono::milliseconds(8);
        (void)p.present(2);
        // Back-to-back 0 ms spacing with interval 1 and 3: still zero redundant sleeps.
        (void)p.present(1);
        (void)p.present(3);
        (void)p.present(0);

        CHECK(sleeps.empty());
        const auto s = p.stats();
        CHECK(s.presents == 5 && s.immediate == 5 && s.waits == 0 && s.wait_us == 0);

        // Turning title_driven off restores standard 60 Hz vblank-grid pacing.
        p.set_title_driven(false);
        (void)p.present(1);
        CHECK(sleeps.size() == 1 && p.stats().waits == 1);
    }

    // 2) End-to-end integration test: `--present-pacing=1` (present_pacer enabled, honor_interval
    //    false) alongside Device::SetFrameIntervalX + WaitFrameEventX(ORIGIN) + PresentX.
    {
        auto arena = std::make_shared<os::VirtualMemoryArena>();
        com::set_guest_memory(arena.get());
        auto& pp = playgta6::gpu::present_pacer();
        pp.reset_for_testing();
        pp.set_enabled(true);
        pp.set_honor_interval(false);

        dg::DeviceOptions opts;
        opts.sink = [](const uint8_t*, size_t) {};
        opts.fence_publish_lag = false;
        com::Ref<dg::Device> dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        CHECK(static_cast<bool>(dev));
        dev->initialize_guest_payload();

        dg::GuestCommandQueueDesc qdesc{};
        com::Ref<dg::CommandQueue> queue =
            com::create_object<dg::CommandQueue>(com::implements(dg::kID3D12CommandQueue), dev, qdesc);
        CHECK(static_cast<bool>(queue));

        CHECK(dev->SetFrameIntervalX(0, 33333u, 1u, 0u) == dg::kSOk);
        CHECK(pp.title_driven());

        const uint64_t guest_page = arena->reserve(0, os::kPageSize, os::PageProtect::ReadWrite);
        CHECK(guest_page != 0 && arena->commit(guest_page, os::kPageSize, os::PageProtect::ReadWrite));
        const uint64_t tok_va = guest_page;
        const uint64_t plane_va = guest_page + 0x40;
        const uint64_t params_va = guest_page + 0x100;
        const uint32_t non_immediate = 0u;  // interval = 2 vblanks (30 Hz)
        CHECK(arena->write(params_va, &non_immediate, sizeof(non_immediate)));
        xb::GuestPresentPlaneX plane{};
        CHECK(arena->write(plane_va, &plane, sizeof(plane)));

        // Frame 1: WaitFrameEventX(ORIGIN), slow 26 ms render, PresentX (non-immediate, interval 2).
        CHECK(dev->WaitFrameEventX(0, 1000, 0, 0, dg::GuestPtr<uint64_t>(tok_va)) == dg::kSOk);
        sleep_ms(26);
        CHECK(queue->PresentX(1u, plane_va, params_va) == dg::kSOk);

        // Frame 2: WaitFrameEventX(ORIGIN) sleeps ~7 ms to the 30 Hz boundary, fast 4 ms render,
        // PresentX arrives only ~11 ms (< 16.67 ms) after Frame 1's PresentX!
        CHECK(dev->WaitFrameEventX(0, 1000, 0, 0, dg::GuestPtr<uint64_t>(tok_va)) == dg::kSOk);
        sleep_ms(4);
        const auto t_present = Clock::now();
        CHECK(queue->PresentX(1u, plane_va, params_va) == dg::kSOk);
        const auto present_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t_present).count();

        // PresentPacer MUST NOT double-sleep!
        CHECK(present_ms < 5);
        const auto s = pp.stats();
        CHECK(s.presents == 2 && s.immediate == 2 && s.waits == 0 && s.wait_us == 0);

        dev->shutdown_frame_events();
        queue.reset();
        dev.reset();
        arena->release(guest_page);
        com::reset_com_bridge();
        playgta6::gpu::d3d12_xs_exports::reset_for_tests();
        pp.reset_for_testing();
    }
}

}  // namespace

int main() {
    os::host_sleep::raise_timer_resolution();
    std::printf("test_frame_pacer_no_quantize_cliff\n");
    test_fast_frame_paces_smoothly_to_30hz_boundary();
    test_slightly_late_frame_no_quantization_cliff();
    test_multi_tick_stall_advances_to_current_no_catchup_burst();
    test_missed_present_token_caps_at_34ms();
    test_title_driven_present_pacer_no_double_wait();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_frame_pacer_no_quantize_cliff: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_frame_pacer_no_quantize_cliff: all tests passed\n");
    return 0;
}
