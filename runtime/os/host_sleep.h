#pragma once

// Precise host sleeps (R40). On Windows a plain Sleep / std::this_thread::sleep_until wakes on the
// system timer tick, 15.6 ms by default: a guest Sleep(1) poll took ~16 ms instead of ~1 ms, and a
// paced present that should wake at its vblank woke up to a tick late and missed it. The console's
// timers are fine-grained, so these waits use a high-resolution waitable timer (Windows 10 1803+),
// which ignores the timer tick; elsewhere (and if that timer cannot be created) the standard sleep.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>

namespace playgta6::os::host_sleep {

// Blocks until `deadline` (steady clock).
void sleep_until(std::chrono::steady_clock::time_point deadline);

inline void sleep_for(std::chrono::steady_clock::duration duration) {
    sleep_until(std::chrono::steady_clock::now() + duration);
}

// Lock-free concurrency gate limiting simultaneous spin-waiters so 65+ pthreads never starve
// audio/GPU/IO workers on Emscripten.
class ConcurrentSpinGate {
public:
    static constexpr uint32_t kDefaultMaxSpinners = 4u;

    explicit constexpr ConcurrentSpinGate(uint32_t limit = kDefaultMaxSpinners) noexcept : limit_(limit) {}

    bool try_acquire() noexcept {
        uint32_t cur = active_.load(std::memory_order_relaxed);
        while (cur < limit_) {
            if (active_.compare_exchange_weak(cur, cur + 1u, std::memory_order_acquire,
                                              std::memory_order_relaxed)) {
                return true;
            }
        }
        return false;
    }

    void release() noexcept { active_.fetch_sub(1u, std::memory_order_release); }
    uint32_t active() const noexcept { return active_.load(std::memory_order_relaxed); }
    void reset_for_testing() noexcept { active_.store(0u, std::memory_order_relaxed); }

    class Lease {
    public:
        explicit Lease(ConcurrentSpinGate& gate) noexcept : gate_(gate), acquired_(gate.try_acquire()) {}
        ~Lease() noexcept {
            if (acquired_) {
                gate_.release();
            }
        }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        bool acquired() const noexcept { return acquired_; }

    private:
        ConcurrentSpinGate& gate_;
        bool acquired_;
    };

private:
    const uint32_t limit_;
    std::atomic<uint32_t> active_{0};
};

// Adaptive pre-park spin budget policy for Win32 WaitForSingleObject (win32_sync.cpp).
// Returns the adaptive spin window in microseconds (0 when an idle/long-waiting Emscripten thread
// should park immediately after its brief pure-atomic poll).
struct AdaptiveWaitSpinPolicy {
    static constexpr uint32_t kShortTimeoutMs = 2u;
    static constexpr uint8_t kMaxCredit = 8u;
    static constexpr int64_t kNativeColdUs = 20;
    static constexpr int64_t kContendedMinUs = 25;
    static constexpr int64_t kAdaptiveMaxUs = 40;

    static int64_t budget_us(uint32_t timeout_ms, bool infinite, uint8_t credit, bool emscripten) noexcept {
        const bool short_timeout = !infinite && timeout_ms > 0u && timeout_ms <= kShortTimeoutMs;
        if (short_timeout) {
            return kAdaptiveMaxUs;
        }
        if (credit > 0u) {
            const int64_t scaled = kContendedMinUs + static_cast<int64_t>(credit) * 5;
            return scaled < kAdaptiveMaxUs ? scaled : kAdaptiveMaxUs;
        }
        return emscripten ? 0 : kNativeColdUs;
    }

    static uint8_t next_credit(uint8_t cur, bool hit) noexcept {
        if (hit) {
            return cur + 2u <= kMaxCredit ? static_cast<uint8_t>(cur + 2u) : kMaxCredit;
        }
        return cur > 0u ? static_cast<uint8_t>(cur - 1u) : 0u;
    }
};

// Early-wake plan produced by EmscriptenSleepCalibrator::plan_sleep().
struct EmscriptenSleepPlan {
    int64_t park_us = 0;         // duration to pass to Atomics.wait / sleep_for (0 => already due)
    int64_t slack_us = 0;        // early-wake slack subtracted from remaining_us
    bool allow_spin_tail = false;
};

// Outcome reported by run_calibrated_sleep_until() (primarily for unit tests & diagnostics).
struct CalibratedSleepOutcome {
    int64_t requested_park_us = 0;
    int64_t actual_park_us = 0;
    int64_t spin_tail_us = 0;
    bool used_spin_tail = false;
    bool fell_back_to_second_park = false;
};

// Lock-free EMA overshoot estimator & pacing controller for Emscripten Atomics.wait sleeps (#2419).
// Browser Atomics.wait(..., timeout_ms) overshoots by ~3.5 ms/call on average; this tracks the raw
// park overshoot (clamped to [0, 8 ms]), subtracts min(ema_us, remaining_us - 500) when
// remaining_us > 1500, and bounds any post-wake spin-tail to <= 1.0 ms with a concurrency cap so
// 65+ pthreads never starve each other. Testable on both native and Emscripten builds.
class EmscriptenSleepCalibrator {
public:
    static constexpr int64_t kMinOvershootUs = 0;
    static constexpr int64_t kMaxOvershootUs = 8000;          // 8.0 ms clamp
    static constexpr int64_t kMinCompensationSleepUs = 1500;  // only compensate sleeps > 1.5 ms
    static constexpr int64_t kMinParkFloorUs = 500;           // never shorten park below 0.5 ms
    static constexpr int64_t kMaxSpinTailUs = 1000;           // strictly <= 1.0 ms spin-tail
    static constexpr uint32_t kMaxConcurrentSpinners = ConcurrentSpinGate::kDefaultMaxSpinners;
    static constexpr int kFracBits = 8;
    static constexpr int kEmaDenom = 8;                       // alpha = 1/8

    int64_t ema_overshoot_us() const noexcept {
        const int64_t scaled = ema_scaled_.load(std::memory_order_relaxed);
        return (scaled + (int64_t{1} << (kFracBits - 1))) >> kFracBits;
    }

    uint64_t sample_count() const noexcept {
        return samples_.load(std::memory_order_relaxed);
    }

    uint32_t active_spinners() const noexcept {
        return spin_gate_.active();
    }

    void reset() noexcept {
        ema_scaled_.store(0, std::memory_order_relaxed);
        samples_.store(0, std::memory_order_relaxed);
        spin_gate_.reset_for_testing();
    }

    // Records one completed raw park call: overshoot = clamp(actual_us - requested_us, [0, 8000]).
    int64_t record_sample(int64_t requested_us, int64_t actual_us) noexcept {
        const int64_t raw_over = actual_us > requested_us ? (actual_us - requested_us) : 0;
        const int64_t clamped_us = std::clamp(raw_over, kMinOvershootUs, kMaxOvershootUs);
        const int64_t sample_scaled = clamped_us << kFracBits;
        const int64_t max_scaled = kMaxOvershootUs << kFracBits;
        int64_t cur = ema_scaled_.load(std::memory_order_relaxed);
        for (;;) {
            const int64_t diff = sample_scaled - cur;
            int64_t step = diff / kEmaDenom;
            if (step == 0 && diff != 0) {
                step = diff > 0 ? 1 : -1;
            }
            const int64_t next = std::clamp(cur + step, int64_t{0}, max_scaled);
            if (ema_scaled_.compare_exchange_weak(cur, next, std::memory_order_relaxed)) {
                break;
            }
        }
        samples_.fetch_add(1, std::memory_order_relaxed);
        return clamped_us;
    }

    // Computes early-wake slack and raw park duration for a sleep with `remaining_us` left.
    EmscriptenSleepPlan plan_sleep(int64_t remaining_us) const noexcept {
        if (remaining_us <= 0) {
            return {0, 0, false};
        }
        if (remaining_us <= kMinCompensationSleepUs) {
            return {remaining_us, 0, false};
        }
        const int64_t max_slack = remaining_us - kMinParkFloorUs;
        const int64_t slack = std::clamp(ema_overshoot_us(), int64_t{0}, max_slack);
        return {remaining_us - slack, slack, slack > 0};
    }

    bool try_enter_spin() noexcept { return spin_gate_.try_acquire(); }
    void leave_spin() noexcept { spin_gate_.release(); }

    using SpinLease = ConcurrentSpinGate::Lease;
    ConcurrentSpinGate& spin_gate() noexcept { return spin_gate_; }

private:
    std::atomic<int64_t> ema_scaled_{0};
    std::atomic<uint64_t> samples_{0};
    ConcurrentSpinGate spin_gate_{kMaxConcurrentSpinners};
};

EmscriptenSleepCalibrator& emscripten_sleep_calibrator() noexcept;

// Executes one calibrated sleep until `deadline_us` (monotonic microseconds):
//   1. Plans early-wake park via `cal.plan_sleep(remaining_us)`.
//   2. Parks via `park_us(plan.park_us)` and feeds raw park overshoot into `cal.record_sample()`.
//   3. If overshoot already reached/passed `deadline_us`, returns immediately (zero spin).
//   4. If `0 < tail_us <= kMaxSpinTailUs` and a concurrent spin slot is free, finishes with a
//      bounded spin-tail strictly capped at <= 1.0 ms.
//   5. If `tail_us > kMaxSpinTailUs` (overshoot dropped sharply or spurious early wake), parks
//      once more for the remainder instead of spinning > 1.0 ms.
template <typename NowUsFn, typename ParkUsFn, typename SpinStepFn>
inline CalibratedSleepOutcome run_calibrated_sleep_until(int64_t deadline_us,
                                                         EmscriptenSleepCalibrator& cal,
                                                         NowUsFn&& now_us,
                                                         ParkUsFn&& park_us,
                                                         SpinStepFn&& spin_step) {
    CalibratedSleepOutcome out{};
    const int64_t start_us = now_us();
    const int64_t remaining_us = deadline_us - start_us;
    if (remaining_us <= 0) {
        return out;
    }

    const EmscriptenSleepPlan plan = cal.plan_sleep(remaining_us);
    out.requested_park_us = plan.park_us;
    park_us(plan.park_us);

    const int64_t wake_us = now_us();
    out.actual_park_us = wake_us > start_us ? (wake_us - start_us) : 0;
    cal.record_sample(plan.park_us, out.actual_park_us);

    const int64_t tail_us = deadline_us - wake_us;
    if (tail_us <= 0) {
        return out;
    }

    if (plan.allow_spin_tail && tail_us <= EmscriptenSleepCalibrator::kMaxSpinTailUs) {
        EmscriptenSleepCalibrator::SpinLease lease(cal.spin_gate());
        if (lease.acquired()) {
            out.used_spin_tail = true;
            const int64_t spin_cap_us =
                std::min(deadline_us, wake_us + EmscriptenSleepCalibrator::kMaxSpinTailUs);
            constexpr uint32_t kMaxSpinChecks = 16384u;
            int64_t cur_us = wake_us;
            for (uint32_t check = 0; check < kMaxSpinChecks && cur_us < spin_cap_us; ++check) {
                spin_step();
                cur_us = now_us();
            }
            out.spin_tail_us = cur_us > wake_us ? (cur_us - wake_us) : 0;
            return out;
        }
        // All concurrent spinner slots are busy: avoid starving 65 pthreads.
        if (tail_us > EmscriptenSleepCalibrator::kMinParkFloorUs) {
            out.fell_back_to_second_park = true;
            park_us(tail_us);
        }
        return out;
    }

    if (tail_us > EmscriptenSleepCalibrator::kMaxSpinTailUs) {
        out.fell_back_to_second_park = true;
        park_us(tail_us);
    }
    return out;
}

// Raises the process timer resolution (Windows: 1 ms instead of the 15.6 ms default tick; no-op
// elsewhere). Without it every timed guest wait (WaitForSingleObject / SleepConditionVariable with a
// few ms timeout, the title's own frame limiter) wakes on the next 15.6 ms tick, so a 16.7 ms frame
// limit becomes 16-31 ms frames and the title settles near 40 fps. Idempotent; the OS restores the
// resolution at process exit. In every mode it also opts the process out of Windows 11 execution-speed
// throttling (efficiency cores only while the window is minimized or occluded).
void raise_timer_resolution();

// --timer-resolution 1ms|default. `default` keeps the OS tick: raise_timer_resolution() leaves the
// timer resolution alone and sleep_until uses the plain standard sleep (the A/B baseline). Set before the first use.
enum class Mode { OneMs, Default };
void set_mode(Mode mode);
Mode mode();

// Guest Sleep(ms) latency: requested vs actual wall time, as a histogram of the overshoot
// (actual - requested). Recorded by the guest Sleep thunk; thread-safe, lock-free.
void record_guest_sleep(std::chrono::steady_clock::duration requested, std::chrono::steady_clock::duration actual);
void reset_guest_sleep_stats();
// JSON object for the boot report: mode, count, mean/max requested and actual ms, overshoot buckets and
// p50/p90/p99 (bucket bounds), plus "power" (power_state_json()).
std::string guest_sleep_stats_json();
// Process power state for the boot report: whether the execution-speed throttling opt-out in
// raise_timer_resolution() succeeded (or its GetLastError), the throttling masks the OS reports back, and the
// timer resolution in effect (ms). Windows-only fields are omitted elsewhere.
std::string power_state_json();

// Guest timed waits (WaitForSingleObject[Ex] / WaitForMultipleObjects[Ex] / SleepConditionVariable*) with a
// finite non-zero timeout, split by outcome. Timed-out waits get the overshoot histogram (actual - requested);
// signalled waits get count / mean requested / mean actual. Infinite and zero timeouts are not recorded.
void record_guest_timed_wait(uint32_t requested_ms, std::chrono::steady_clock::duration actual, bool timed_out);
void reset_guest_timed_wait_stats();
std::string guest_timed_wait_stats_json();

// Running totals of guest Sleep and finite timed waits (microseconds, no histogram): what the per-second
// io timeline (os/io_timeline.h) differences. `wait_*` covers signalled and timed-out waits together.
struct GuestWaitTotals {
    uint64_t sleep_calls = 0, sleep_req_us = 0, sleep_act_us = 0;
    uint64_t wait_calls = 0, wait_req_us = 0, wait_act_us = 0, wait_timed_out = 0;
};
GuestWaitTotals guest_wait_totals();

// A window in which every thread of the process is suspended on purpose (the minidump helper). Sleeps and
// timed waits overlapping it are counted separately ("frozen_by_dump") and kept out of the overshoot stats.
void frozen_window_begin();
void frozen_window_end();

// Construct before the wait, call done() with the outcome afterwards.
class GuestTimedWait {
public:
    explicit GuestTimedWait(uint32_t timeout_ms)
        : timeout_ms_(timeout_ms), active_(timeout_ms != 0 && timeout_ms != 0xFFFFFFFFu) {
        if (active_) t0_ = std::chrono::steady_clock::now();
    }
    void done(bool timed_out) const {
        if (active_) record_guest_timed_wait(timeout_ms_, std::chrono::steady_clock::now() - t0_, timed_out);
    }

private:
    uint32_t timeout_ms_;
    bool active_;
    std::chrono::steady_clock::time_point t0_{};
};

}  // namespace playgta6::os::host_sleep
