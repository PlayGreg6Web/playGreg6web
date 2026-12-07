// Unit tests for Wave 4 / R13 host sleep pacing, Emscripten overshoot calibration,
// lock-free thread_state wall-clock caching, and adaptive Win32 pre-park spinning (#2419).

#include "os/host_sleep.h"
#include "os/thread_state_table.h"
#include "os/win32_sync.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace hs = playgta6::os::host_sleep;
namespace ts = playgta6::os::thread_state;
namespace w32 = playgta6::os::win32;

namespace {

int g_failures = 0;

void check_impl(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [test_host_sleep_pacing.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

// ---------------------------------------------------------------------------
// 1. EmscriptenSleepCalibrator EMA convergence, clamping, and concurrency
// ---------------------------------------------------------------------------

void test_emscripten_sleep_calibrator_ema_and_clamping() {
    hs::EmscriptenSleepCalibrator cal;
    CHECK(cal.ema_overshoot_us() == 0);
    CHECK(cal.sample_count() == 0);
    CHECK(cal.active_spinners() == 0);

    // Negative overshoot (early wakeup) clamps to 0.
    CHECK(cal.record_sample(5000, 3000) == 0);
    CHECK(cal.ema_overshoot_us() == 0);
    CHECK(cal.sample_count() == 1);

    // Extreme overshoot (50 ms) clamps to 8 ms (kMaxOvershootUs).
    CHECK(cal.record_sample(1000, 51000) == hs::EmscriptenSleepCalibrator::kMaxOvershootUs);
    for (int i = 0; i < 200; ++i) {
        CHECK(cal.record_sample(1000, 40000) == hs::EmscriptenSleepCalibrator::kMaxOvershootUs);
        CHECK(cal.ema_overshoot_us() <= hs::EmscriptenSleepCalibrator::kMaxOvershootUs);
        CHECK(cal.ema_overshoot_us() >= 0);
    }
    CHECK(cal.ema_overshoot_us() == hs::EmscriptenSleepCalibrator::kMaxOvershootUs);

    // Reset and verify convergence to realistic +3.53 ms (3530 us) browser Atomics.wait overshoot.
    cal.reset();
    CHECK(cal.ema_overshoot_us() == 0);
    CHECK(cal.sample_count() == 0);
    int64_t prev = 0;
    for (int i = 0; i < 80; ++i) {
        CHECK(cal.record_sample(4000, 4000 + 3530) == 3530);
        const int64_t cur = cal.ema_overshoot_us();
        CHECK(cur >= prev);
        CHECK(cur <= 3530);
        prev = cur;
    }
    CHECK(cal.ema_overshoot_us() >= 3520 && cal.ema_overshoot_us() <= 3530);

    // Downward adaptation when overshoot drops to 400 us.
    prev = cal.ema_overshoot_us();
    for (int i = 0; i < 120; ++i) {
        cal.record_sample(4000, 4400);
        const int64_t cur = cal.ema_overshoot_us();
        CHECK(cur <= prev);
        CHECK(cur >= 400);
        prev = cur;
    }
    CHECK(cal.ema_overshoot_us() >= 400 && cal.ema_overshoot_us() <= 410);

    // Lock-free multi-threaded sampling stays bounded and counts every sample.
    cal.reset();
    constexpr int kThreads = 8;
    constexpr int kSamplesPerThread = 500;
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t] {
            for (int i = 0; i < kSamplesPerThread; ++i) {
                const int64_t over = static_cast<int64_t>((t * 1500 + i * 37) % 12000);
                cal.record_sample(2000, 2000 + over);
            }
        });
    }
    for (auto& th : workers) {
        th.join();
    }
    CHECK(cal.sample_count() == static_cast<uint64_t>(kThreads * kSamplesPerThread));
    CHECK(cal.ema_overshoot_us() >= 0 && cal.ema_overshoot_us() <= hs::EmscriptenSleepCalibrator::kMaxOvershootUs);
}

// ---------------------------------------------------------------------------
// 2. EmscriptenSleepCalibrator::plan_sleep early-wake bounds
// ---------------------------------------------------------------------------

void test_emscripten_sleep_plan_bounds() {
    hs::EmscriptenSleepCalibrator cal;
    for (int i = 0; i < 100; ++i) {
        cal.record_sample(5000, 5000 + 3530);
    }
    const int64_t ema = cal.ema_overshoot_us();
    CHECK(ema >= 3525 && ema <= 3530);

    // Non-positive remaining: already due.
    {
        const auto p0 = cal.plan_sleep(0);
        CHECK(p0.park_us == 0 && p0.slack_us == 0 && !p0.allow_spin_tail);
        const auto pneg = cal.plan_sleep(-250);
        CHECK(pneg.park_us == 0 && pneg.slack_us == 0 && !pneg.allow_spin_tail);
    }

    // Short sleeps <= 1500 us are never compensated (no busy-spinning short sleeps).
    for (int64_t rem : {int64_t{1}, int64_t{500}, int64_t{1000}, int64_t{1500}}) {
        const auto p = cal.plan_sleep(rem);
        CHECK(p.park_us == rem);
        CHECK(p.slack_us == 0);
        CHECK(!p.allow_spin_tail);
    }

    // Just above 1500 us: slack clamped to remaining - 500 so park floor is 500 us.
    {
        const auto p = cal.plan_sleep(1501);
        CHECK(p.slack_us == 1001);
        CHECK(p.park_us == 500);
        CHECK(p.allow_spin_tail);
    }
    {
        const auto p = cal.plan_sleep(2000);
        CHECK(p.slack_us == 1500);
        CHECK(p.park_us == 500);
        CHECK(p.allow_spin_tail);
    }

    // Long sleep: full EMA slack subtracted, park_us = remaining - ema.
    {
        const auto p = cal.plan_sleep(10000);
        CHECK(p.slack_us == ema);
        CHECK(p.park_us == 10000 - ema);
        CHECK(p.allow_spin_tail);
    }

    // Cold calibrator (ema == 0): no slack, no spin-tail.
    cal.reset();
    {
        const auto p = cal.plan_sleep(10000);
        CHECK(p.slack_us == 0);
        CHECK(p.park_us == 10000);
        CHECK(!p.allow_spin_tail);
    }
}

// ---------------------------------------------------------------------------
// 3. Calibrated sleep execution: overshoot reduction, <= 1 ms spin-tail, spinner cap
// ---------------------------------------------------------------------------

void test_calibrated_sleep_execution_and_spin_tail_bounds() {
    // 3a. Simulate 10 ms sleeps on an Atomics.wait backend with +3530 us mean overshoot (+/- 250 us jitter).
    hs::EmscriptenSleepCalibrator cal;
    int64_t sim_clock_us = 1000000;
    int64_t steady_state_total_over_us = 0;
    int steady_state_count = 0;
    int64_t max_spin_tail_us = 0;

    for (int i = 0; i < 160; ++i) {
        const int64_t req_us = 10000;
        const int64_t start_us = sim_clock_us;
        const int64_t deadline_us = start_us + req_us;
        const int64_t jitter_us = ((i % 5) - 2) * 125;  // -250 .. +250 us
        const int64_t injected_over_us = 3530 + jitter_us;

        const auto out = hs::run_calibrated_sleep_until(
            deadline_us, cal, [&]() { return sim_clock_us; },
            [&](int64_t dur_us) { sim_clock_us += dur_us + injected_over_us; },
            [&]() { sim_clock_us += 20; });

        CHECK(out.spin_tail_us <= hs::EmscriptenSleepCalibrator::kMaxSpinTailUs);
        if (out.spin_tail_us > max_spin_tail_us) {
            max_spin_tail_us = out.spin_tail_us;
        }
        CHECK(sim_clock_us >= deadline_us);
        if (i >= 40) {
            steady_state_total_over_us += (sim_clock_us - deadline_us);
            ++steady_state_count;
        }
    }
    const double mean_over_us = static_cast<double>(steady_state_total_over_us) / steady_state_count;
    CHECK(mean_over_us < 150.0);  // Slashed from 3530 us down to ~60 us!
    CHECK(max_spin_tail_us <= hs::EmscriptenSleepCalibrator::kMaxSpinTailUs);

    // 3b. Overshoot already past deadline: exits cleanly with zero spin.
    {
        const int64_t start_us = sim_clock_us;
        const auto out = hs::run_calibrated_sleep_until(
            start_us + 10000, cal, [&]() { return sim_clock_us; },
            [&](int64_t dur_us) { sim_clock_us += dur_us + 4500; },
            [&]() { sim_clock_us += 10; });
        CHECK(!out.used_spin_tail);
        CHECK(out.spin_tail_us == 0);
        CHECK(!out.fell_back_to_second_park);
    }

    // 3c. Early wake within <= 1 ms tail (300 us remaining): finishes cleanly with bounded spin-tail.
    {
        hs::EmscriptenSleepCalibrator c2;
        for (int i = 0; i < 100; ++i) c2.record_sample(5000, 8500);  // ema = 3500 us
        int64_t clk = 500000;
        const int64_t deadline = clk + 10000;
        // plan.park_us = 6500; inject 3200 us overshoot -> wakes at +9700 (300 us tail).
        const auto out = hs::run_calibrated_sleep_until(
            deadline, c2, [&]() { return clk; },
            [&](int64_t dur_us) { clk += dur_us + 3200; },
            [&]() { clk += 10; });
        CHECK(out.used_spin_tail);
        CHECK(out.spin_tail_us == 300);
        CHECK(clk == deadline);
        CHECK(!out.fell_back_to_second_park);
    }

    // 3d. Sudden overshoot drop leaving > 1 ms tail: must NOT spin > 1 ms; falls back to second park.
    {
        hs::EmscriptenSleepCalibrator c3;
        for (int i = 0; i < 100; ++i) c3.record_sample(5000, 9000);  // ema = 4000 us
        int64_t clk = 500000;
        const int64_t deadline = clk + 10000;
        int park_calls = 0;
        const int64_t ema_before = c3.ema_overshoot_us();
        // plan.park_us = 6000; inject 500 us overshoot -> wakes at +6500 (3500 us tail > 1000 us).
        const auto out = hs::run_calibrated_sleep_until(
            deadline, c3, [&]() { return clk; },
            [&](int64_t dur_us) {
                ++park_calls;
                clk += dur_us + 500;
            },
            [&]() { clk += 10; });
        CHECK(!out.used_spin_tail);
        CHECK(out.spin_tail_us == 0);
        CHECK(out.fell_back_to_second_park);
        CHECK(park_calls == 2);
        CHECK(clk >= deadline);
        CHECK(c3.ema_overshoot_us() < ema_before);
    }

    // 3e. Concurrent spinner cap prevents starvation across 65 pthreads.
    {
        hs::EmscriptenSleepCalibrator c4;
        for (int i = 0; i < 100; ++i) c4.record_sample(5000, 8500);
        std::vector<std::unique_ptr<hs::EmscriptenSleepCalibrator::SpinLease>> leases;
        for (uint32_t i = 0; i < hs::EmscriptenSleepCalibrator::kMaxConcurrentSpinners; ++i) {
            leases.push_back(std::make_unique<hs::EmscriptenSleepCalibrator::SpinLease>(c4.spin_gate()));
            CHECK(leases.back()->acquired());
        }
        CHECK(c4.active_spinners() == hs::EmscriptenSleepCalibrator::kMaxConcurrentSpinners);
        // One more lease must fail.
        {
            hs::EmscriptenSleepCalibrator::SpinLease extra(c4.spin_gate());
            CHECK(!extra.acquired());
        }
        // Calibrated sleep with 300 us tail must skip spinning while all slots are occupied.
        int64_t clk = 100000;
        const auto out = hs::run_calibrated_sleep_until(
            clk + 10000, c4, [&]() { return clk; },
            [&](int64_t dur_us) { clk += dur_us + 3200; },
            [&]() { clk += 10; });
        CHECK(!out.used_spin_tail);
        CHECK(out.spin_tail_us == 0);

        leases.clear();
        CHECK(c4.active_spinners() == 0);
    }
}

// ---------------------------------------------------------------------------
// 4. CachedWallClock: zero hot-path JS crossings, monotonicity, tear rejection, hang refresh
// ---------------------------------------------------------------------------

void test_cached_wall_clock_zero_crossings_and_monotonicity() {
    ts::CachedWallClock clock;
    uint32_t ops = 0;
    double last_hb = 0.0;
    int fallback_calls = 0;
    double real_wall_ms = 1700000000000.0;
    auto fallback = [&]() -> double {
        ++fallback_calls;
        return real_wall_ms;
    };

    // Cold read initializes via fallback once.
    CHECK(clock.read(0.0, ops, last_hb, fallback) == real_wall_ms);
    CHECK(fallback_calls == 1);

    // 200 coordinator heartbeats (500 ms each) * 500 hot reads/beat = 100,000 reads with ZERO fallback calls!
    double prev = real_wall_ms;
    for (int beat = 1; beat <= 200; ++beat) {
        real_wall_ms += 500.0;
        const double hb = real_wall_ms;
        for (int i = 0; i < 500; ++i) {
            const double t = clock.read(hb, ops, last_hb, fallback);
            CHECK(t >= prev);
            CHECK(t == hb);
            prev = t;
        }
    }
    CHECK(fallback_calls == 1);  // ZERO JS crossings across 100,000 hot calls!

    // Stale / backwards heartbeat is ignored (strict monotonicity).
    const double stale_t = clock.read(real_wall_ms - 5000.0, ops, last_hb, fallback);
    CHECK(stale_t == real_wall_ms);
    CHECK(fallback_calls == 1);

    // Bogus / torn heartbeats (NaN, Inf, negative, +17.5 min IEEE-754 high-word tear) must not corrupt clock.
    const double before_tear = clock.load();
    CHECK(clock.read(std::numeric_limits<double>::quiet_NaN(), ops, last_hb, fallback) == before_tear);
    CHECK(clock.read(std::numeric_limits<double>::infinity(), ops, last_hb, fallback) == before_tear);
    CHECK(clock.read(-123.0, ops, last_hb, fallback) == before_tear);
    const int calls_before_jump = fallback_calls;
    const double after_tear = clock.read(before_tear + 1048576.0, ops, last_hb, fallback);
    CHECK(after_tear == real_wall_ms);  // Verified against real_wall_ms, NOT the torn +1,048,576 ms!
    CHECK(fallback_calls == calls_before_jump + 1);

    // Frozen coordinator heartbeat: fallback fires only every kFallbackRefreshStride (4096) reads.
    const double frozen_hb = real_wall_ms;
    const int calls_before_freeze = fallback_calls;
    ops = 0;
    last_hb = frozen_hb;
    prev = clock.load();
    for (uint32_t i = 0; i < ts::CachedWallClock::kFallbackRefreshStride * 4u; ++i) {
        real_wall_ms += 0.1;
        const double t = clock.read(frozen_hb, ops, last_hb, fallback);
        CHECK(t >= prev);
        prev = t;
    }
    CHECK(fallback_calls - calls_before_freeze == 4);  // 16,384 reads -> only 4 fallback calls!
    CHECK(clock.load() > frozen_hb);

    // Explicit publish (simulating sliced 2 s futex refresh) advances immediately even with frozen heartbeat.
    const double explicit_ms = real_wall_ms + 2000.0;
    CHECK(clock.publish(explicit_ms) == explicit_ms);
    CHECK(clock.load() == explicit_ms);
    CHECK(clock.publish(explicit_ms - 500.0) == explicit_ms);  // Monotonic publish never moves backwards.

    // Multi-threaded concurrent reads + publishes stay strictly monotonic.
    clock.reset_for_testing();
    clock.publish(1700000000000.0);
    std::atomic<double> shared_hb{1700000000000.0};
    std::atomic<int> mt_errors{0};
    std::vector<std::thread> readers;
    for (int t = 0; t < 8; ++t) {
        readers.emplace_back([&, t] {
            uint32_t local_ops = 0;
            double local_hb = 0.0;
            double local_prev = 0.0;
            for (int i = 0; i < 4000; ++i) {
                if (t == 0 && (i % 100) == 0) {
                    shared_hb.store(1700000000000.0 + static_cast<double>(i), std::memory_order_relaxed);
                }
                const double v = clock.read(shared_hb.load(std::memory_order_relaxed), local_ops, local_hb,
                                            [&]() { return shared_hb.load(std::memory_order_relaxed); });
                if (!std::isfinite(v) || v < local_prev) {
                    mt_errors.fetch_add(1, std::memory_order_relaxed);
                }
                local_prev = v;
            }
        });
    }
    for (auto& th : readers) {
        th.join();
    }
    CHECK(mt_errors.load() == 0);
}

// ---------------------------------------------------------------------------
// 5. thread_state table: Scope & futex monotonicity and hang preservation
// ---------------------------------------------------------------------------

template <typename T>
T read_table_at(size_t offset) {
    T v{};
    std::memcpy(&v, ts::table() + offset, sizeof(T));
    return v;
}

int find_slot_by_name(const char* name) {
    const uint32_t used = read_table_at<uint32_t>(20);
    for (uint32_t i = 0; i < used; ++i) {
        const size_t base = ts::kHeaderBytes + static_cast<size_t>(i) * ts::kSlotBytes;
        if (read_table_at<uint32_t>(base) != 0 &&
            std::strcmp(reinterpret_cast<const char*>(ts::table() + base + 96), name) == 0) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

void test_thread_state_scope_and_futex_monotonicity() {
    ts::set_name("pacing-test");
    const int slot = find_slot_by_name("pacing-test");
    CHECK(slot >= 0);
    if (slot < 0) return;

    const size_t base = ts::kHeaderBytes + static_cast<size_t>(slot) * ts::kSlotBytes;
    const double t0 = ts::refresh_clock_ms();
    CHECK(t0 > 0.0 && std::isfinite(t0));

    double entered_ms = 0.0;
    {
        const ts::Scope sc(ts::State::Wait, "event", 0x1234, 0x5678);
        entered_ms = read_table_at<double>(base + 32);
        CHECK(entered_ms >= t0);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const double progress_after_scope = read_table_at<double>(base + 40);
    CHECK(progress_after_scope >= entered_ms);

    // Hung/sliced futex wait keeps its original start timestamp across slices while refresh advances clock.
    const uintptr_t addr = 0x2000;
    ts::futex_begin(addr, false);
    const double futex_start = read_table_at<double>(base + 56);
    CHECK(futex_start >= progress_after_scope);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    const double refreshed = ts::refresh_clock_ms();
    CHECK(refreshed > futex_start);  // Real wait duration > 0 preserved!
    ts::futex_end(true);
    CHECK(ts::futex_continues(addr));
    ts::futex_begin(addr, true);
    CHECK(read_table_at<double>(base + 56) == futex_start);  // Original start preserved for hang age.
    ts::futex_end(false);
    CHECK(!ts::futex_continues(addr));
    const double progress_after_wake = read_table_at<double>(base + 40);
    CHECK(progress_after_wake >= refreshed);
}

// ---------------------------------------------------------------------------
// 6. AdaptiveWaitSpinPolicy + live win32_sync fast-signal spin wakeup
// ---------------------------------------------------------------------------

void test_adaptive_wait_spin_policy_and_fast_wakeup() {
    using Policy = hs::AdaptiveWaitSpinPolicy;

    // Emscripten policy: idle/long waits get 0 us (no timed spin); short timeouts (<= 2 ms) get 40 us;
    // recently contended (credit > 0) ramps 30 -> 35 -> 40 us.
    CHECK(Policy::budget_us(500, false, 0, true) == 0);
    CHECK(Policy::budget_us(w32::INFINITE_TIMEOUT, true, 0, true) == 0);
    CHECK(Policy::budget_us(1, false, 0, true) == Policy::kAdaptiveMaxUs);
    CHECK(Policy::budget_us(2, false, 0, true) == Policy::kAdaptiveMaxUs);
    CHECK(Policy::budget_us(3, false, 0, true) == 0);
    CHECK(Policy::budget_us(w32::INFINITE_TIMEOUT, true, 1, true) == 30);
    CHECK(Policy::budget_us(w32::INFINITE_TIMEOUT, true, 2, true) == 35);
    CHECK(Policy::budget_us(w32::INFINITE_TIMEOUT, true, 3, true) == 40);
    CHECK(Policy::budget_us(w32::INFINITE_TIMEOUT, true, 8, true) == 40);

    // Native policy: cold wait keeps 20 us; short timeout / contended scales up to 40 us.
    CHECK(Policy::budget_us(500, false, 0, false) == Policy::kNativeColdUs);
    CHECK(Policy::budget_us(1, false, 0, false) == Policy::kAdaptiveMaxUs);
    CHECK(Policy::budget_us(w32::INFINITE_TIMEOUT, true, 4, false) == Policy::kAdaptiveMaxUs);

    // Credit saturation (+2 on hit, capped at 8) and decay (-1 on miss, floored at 0).
    uint8_t credit = 0;
    for (int i = 0; i < 6; ++i) credit = Policy::next_credit(credit, true);
    CHECK(credit == Policy::kMaxCredit);
    for (int i = 0; i < 12; ++i) credit = Policy::next_credit(credit, false);
    CHECK(credit == 0);

    // Live win32_sync fast-signal wakeup (short timeout <= 2 ms + contended INFINITE handoff).
    const w32::Handle ev_a = w32::CreateEventA(nullptr, false, false, nullptr);
    const w32::Handle ev_b = w32::CreateEventA(nullptr, false, false, nullptr);
    CHECK(ev_a != w32::kNullHandle && ev_b != w32::kNullHandle);

    // Unsignaled short wait times out cleanly.
    CHECK(w32::WaitForSingleObject(ev_a, 1) == w32::WAIT_TIMEOUT);

    // Ping-pong fast signal between two threads: exercises spin_for_single_signal fast wakeup path.
    constexpr int kRounds = 40;
    std::atomic<int> worker_ok{0};
    std::vector<double> rtt_ms;
    rtt_ms.reserve(kRounds);

    std::thread pong([&] {
        for (int i = 0; i < kRounds; ++i) {
            const uint32_t timeout = (i & 1) ? 2u : w32::INFINITE_TIMEOUT;
            uint32_t r = w32::WaitForSingleObject(ev_a, timeout);
            if (r == w32::WAIT_TIMEOUT) {
                r = w32::WaitForSingleObject(ev_a, 5000);
            }
            if (r == w32::WAIT_OBJECT_0) {
                worker_ok.fetch_add(1, std::memory_order_relaxed);
                w32::SetEvent(ev_b);
            }
        }
    });

    for (int i = 0; i < kRounds; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(w32::SetEvent(ev_a));
        const uint32_t r = w32::WaitForSingleObject(ev_b, 5000);
        const auto t1 = std::chrono::steady_clock::now();
        CHECK(r == w32::WAIT_OBJECT_0);
        rtt_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    pong.join();
    CHECK(worker_ok.load() == kRounds);
    std::sort(rtt_ms.begin(), rtt_ms.end());
    const double median_ms = rtt_ms[rtt_ms.size() / 2];
    std::printf("  win32_sync fast-signal ping-pong median %.3f ms, max %.3f ms (%d rounds)\n",
                median_ms, rtt_ms.back(), kRounds);
    CHECK(median_ms < 5.0);

    CHECK(w32::CloseHandle(ev_a));
    CHECK(w32::CloseHandle(ev_b));
}

}  // namespace

int main() {
    std::printf("test_host_sleep_pacing\n");
    test_emscripten_sleep_calibrator_ema_and_clamping();
    test_emscripten_sleep_plan_bounds();
    test_calibrated_sleep_execution_and_spin_tail_bounds();
    test_cached_wall_clock_zero_crossings_and_monotonicity();
    test_thread_state_scope_and_futex_monotonicity();
    test_adaptive_wait_spin_policy_and_fast_wakeup();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_host_sleep_pacing: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_host_sleep_pacing: all checks passed\n");
    return 0;
}
