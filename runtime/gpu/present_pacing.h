#pragma once

// Present pacing (O36): a present honours the title's sync interval against a 60 Hz display, as
// the console does. Interval 0 does not wait; interval n waits for the n-th vblank after the
// previous paced present (1 = the next vblank). A present that comes after that vblank has passed
// flips at the next one, and the vblanks it was late by are counted as missed.
//
// The vblank clock is monotonic and process-wide (one display), the same in the native and the
// browser build, so title logic that counts frames sees console timing instead of however fast the
// host can present. Native boots enable pacing by default (--no-present-pacing turns it off for
// benchmarks); Emscripten/browser boots default to off (avoiding synthetic 60 Hz double-pacing on
// top of the browser compositor; opt in via boot option "present_pacing": true or
// --present-pacing=1).

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>

namespace playgta6::gpu {

class PresentPacer {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr int64_t kVblankNs = 16'666'667;  // 60 Hz
    // Hard upper bound on sync interval (6 vblanks = 100 ms, matching Xbox FramePacer's
    // kMaxIntervalUs = 100,000 us and covering DXGI 0..4) so malformed intervals or stacked
    // waits can never sleep unboundedly or poison pacing anchors.
    static constexpr uint32_t kMaxInterval = 6;
    static constexpr int64_t kMaxSleepNs = static_cast<int64_t>(kMaxInterval) * kVblankNs;

    PresentPacer();

    // The vblank index at `t` (0 at the clock's origin) and the start of vblank `v`.
    uint64_t vblank_at(Clock::time_point t) const;
    Clock::time_point vblank_start(uint64_t v) const;

    // A present with sync interval `interval` (vblanks). Waits as described above (not while
    // pacing is off) and returns the vblank the present flips at (0 via a single atomic check
    // with zero mutex/clock syscalls while pacing is off).
    uint64_t present(uint32_t interval);

    struct Stats {
        uint64_t presents = 0;        // paced presents (pacing on)
        uint64_t immediate = 0;       // ... with interval 0
        uint64_t waits = 0;           // ... that waited for a vblank
        uint64_t wait_us = 0;         // total time waited
        uint64_t missed_vblanks = 0;  // vblanks presents came late by
        uint32_t last_interval = 0;
    };
    Stats stats() const;

    // The title drives the frame interval (SetFrameIntervalX / WaitFrameEventX): by default
    // (`honor_interval() == false`), `present()` records stats and returns immediately without
    // sleeping so enabling `--present-pacing=1` never double-waits on top of `FramePacer`.
    // Opt-in `--present-interval honor` (`honor_interval() == true`) enforces `interval` vblanks
    // from the previous present without quantizing to the global 60 Hz vblank grid.
    void set_title_driven(bool on);
    bool title_driven() const;

    // Title-driven present-sleep policy for interval > 0 presents. false (default): skip the
    // redundant PresentPacer sleep so FramePacer owns pacing with zero double-wait. true ("honor",
    // --present-interval honor / -ConsoleTiming): enforce interval vblanks from the previous present.
    void set_honor_interval(bool on);
    bool honor_interval() const;
    // The gap in vblanks title-driven mode enforces for `interval` (> 0) in each mode.
    static uint32_t title_gap_vblanks(uint32_t interval, bool honor) {
        if (!honor) {
            return 1u;
        }
        if (interval < 1u) {
            return 1u;
        }
        return interval > kMaxInterval ? kMaxInterval : interval;
    }

    void set_enabled(bool on);
    bool enabled() const;

    // Called at the start of every present, paced or not (the boot report's first_present and
    // FIRST_PRESENT milestone, guest/boot.h mark_first_present); nullptr: none.
    using Observer = void (*)();
    void set_observer(Observer observer);

    // Tests: the clock, its origin and the wait (default: steady_clock and sleep_until).
    void set_clock_for_testing(std::function<Clock::time_point()> now,
                               std::function<void(Clock::time_point)> sleep_until,
                               Clock::time_point origin);
    void reset_for_testing();

private:
    uint64_t vblank_at_locked(Clock::time_point t) const;
    Clock::time_point vblank_start_locked(uint64_t v) const;

    mutable std::mutex mutex_;
    Clock::time_point origin_;
    std::function<Clock::time_point()> now_;
    std::function<void(Clock::time_point)> sleep_until_;
    std::atomic<Observer> observer_{nullptr};
    std::atomic<bool> enabled_{true};
    bool title_driven_ = false;
    bool honor_interval_ = false;
    bool have_last_ = false;
    bool have_last_present_time_ = false;
    uint64_t last_flip_ = 0;
    Clock::time_point last_present_time_{};
    uint64_t generation_ = 0;
    Stats stats_{};
};

// The process's display (shared by every queue and device).
PresentPacer& present_pacer();

}  // namespace playgta6::gpu
