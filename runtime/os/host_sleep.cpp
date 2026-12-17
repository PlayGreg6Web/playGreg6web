// Precise host sleeps (R40). Design: host_sleep.h.

#include "os/host_sleep.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "os/io_timeline.h"
#include "os/thread_name.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <timeapi.h>
#ifdef _MSC_VER
#pragma comment(lib, "winmm.lib")
#endif
#endif

namespace playgta6::os::host_sleep {

namespace {

std::atomic<Mode> g_mode{Mode::OneMs};
EmscriptenSleepCalibrator g_emscripten_calibrator;

constexpr int kBuckets = 8;  // overshoot < 0.5, 1, 2, 4, 8, 16, 32 ms, >= 32 ms
constexpr double kBucketMs[kBuckets - 1] = {0.5, 1, 2, 4, 8, 16, 32};
std::atomic<uint64_t> g_count{0}, g_req_us{0}, g_act_us{0}, g_max_act_us{0}, g_max_over_us{0};
std::atomic<uint64_t> g_hist[kBuckets];

struct TimedWaitAgg {
    std::atomic<uint64_t> count{0}, req_us{0}, act_us{0}, max_act_us{0}, max_over_us{0};
    std::atomic<uint64_t> hist[kBuckets];
    void reset() {
        count = 0;
        req_us = 0;
        act_us = 0;
        max_act_us = 0;
        max_over_us = 0;
        for (auto& h : hist) h = 0;
    }
};
TimedWaitAgg g_tw_timed_out, g_tw_signalled;

void atomic_max(std::atomic<uint64_t>& m, uint64_t v) {
    uint64_t cur = m.load(std::memory_order_relaxed);
    while (v > cur && !m.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
    }
}

// Outlier capture: every guest Sleep / timed wait overshooting >= 32 ms is logged (the first 24: kind, thread,
// end time since process start). Waits overlapping the minidump helper's freeze are excluded (frozen_by_dump).
constexpr int64_t kOutlierOverUs = 32000;
constexpr size_t kMaxOutliers = 24;
const std::chrono::steady_clock::time_point g_t0 = std::chrono::steady_clock::now();
std::mutex g_out_mu;
std::vector<std::string> g_outliers;
std::atomic<uint64_t> g_outlier_total{0};
// Frozen window (steady_clock ns since g_t0): start of the open window (-1 = none), last closed [start, end].
std::atomic<int64_t> g_frozen_open{-1}, g_frozen_last_start{-1}, g_frozen_last_end{-1};
std::atomic<uint64_t> g_frozen_count{0};

int64_t ns_since_start(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t - g_t0).count();
}

// True when [end - actual, end] overlaps a frozen window (open or the last closed one).
bool overlaps_frozen(std::chrono::steady_clock::duration actual) {
    const int64_t end = ns_since_start(std::chrono::steady_clock::now());
    const int64_t start = end - std::chrono::duration_cast<std::chrono::nanoseconds>(actual).count();
    const int64_t open = g_frozen_open.load(std::memory_order_acquire);
    if (open >= 0 && end >= open) return true;
    const int64_t ls = g_frozen_last_start.load(std::memory_order_acquire);
    const int64_t le = g_frozen_last_end.load(std::memory_order_acquire);
    return ls >= 0 && start <= le && end >= ls;
}

double since_start_ms(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::microseconds>(t - g_t0).count() / 1000.0;
}

void note_outlier(const char* kind, int64_t req_us, int64_t act_us, int64_t over_us, bool timed_out) {
    g_outlier_total.fetch_add(1, std::memory_order_relaxed);
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(g_out_mu);
    if (g_outliers.size() >= kMaxOutliers) return;
    char b[320];
    std::snprintf(b, sizeof(b),
                  "{\"kind\": \"%s\", \"thread\": %lu, \"end_ms\": %.1f, \"requested_ms\": %.1f, \"actual_ms\": %.1f, "
                  "\"overshoot_ms\": %.1f, \"timed_out\": %s}",
                  kind,
#ifdef _WIN32
                  static_cast<unsigned long>(GetCurrentThreadId()),
#else
                  0ul,
#endif
                  since_start_ms(now), req_us / 1000.0, act_us / 1000.0, over_us / 1000.0, timed_out ? "true" : "false");
    g_outliers.emplace_back(b);
}

std::string outliers_json() {
    std::lock_guard<std::mutex> lk(g_out_mu);
    auto join = [](const std::vector<std::string>& v) {
        std::string o = "[";
        for (size_t i = 0; i < v.size(); ++i) o += (i ? ", " : "") + v[i];
        return o + "]";
    };
    return "{\"frozen_by_dump\": " + std::to_string(g_frozen_count.load()) + ", \"total\": " + std::to_string(g_outlier_total.load()) + ", \"list\": " + join(g_outliers) +
           "}";
}

std::string agg_json(const TimedWaitAgg& a, bool with_hist) {
    const uint64_t n = a.count.load();
    char buf[512];
    const int len = std::snprintf(buf, sizeof(buf),
                                  "{\"count\": %llu, \"mean_requested_ms\": %.3f, \"mean_actual_ms\": %.3f, "
                                  "\"max_actual_ms\": %.3f",
                                  static_cast<unsigned long long>(n),
                                  n ? a.req_us.load() / 1000.0 / static_cast<double>(n) : 0.0,
                                  n ? a.act_us.load() / 1000.0 / static_cast<double>(n) : 0.0,
                                  a.max_act_us.load() / 1000.0);
    const size_t safe_len = len > 0 ? std::min<size_t>(static_cast<size_t>(len), sizeof(buf) - 1) : 0u;
    std::string o(buf, safe_len);
    if (with_hist) {
        std::snprintf(buf, sizeof(buf),
                      ", \"max_overshoot_ms\": %.3f, \"overshoot_ms_buckets\": {\"lt0.5\": %llu, \"lt1\": %llu, "
                      "\"lt2\": %llu, \"lt4\": %llu, \"lt8\": %llu, \"lt16\": %llu, \"lt32\": %llu, \"ge32\": %llu}",
                      a.max_over_us.load() / 1000.0, static_cast<unsigned long long>(a.hist[0].load()),
                      static_cast<unsigned long long>(a.hist[1].load()), static_cast<unsigned long long>(a.hist[2].load()),
                      static_cast<unsigned long long>(a.hist[3].load()), static_cast<unsigned long long>(a.hist[4].load()),
                      static_cast<unsigned long long>(a.hist[5].load()), static_cast<unsigned long long>(a.hist[6].load()),
                      static_cast<unsigned long long>(a.hist[7].load()));
        o += buf;
    }
    return o + "}";
}


// Result of the process power-throttling opt-out in raise_timer_resolution() (reported in the boot report).
std::atomic<int> g_throttle_applied{0};  // 0 = not attempted, 1 = ok, -1 = failed / unavailable
std::atomic<unsigned long> g_throttle_error{0};

// Overshoot (ms) at quantile q, as the upper bound of the histogram bucket holding it (the last bucket reports its lower bound).
double overshoot_quantile_ms(const std::atomic<uint64_t>* hist, uint64_t total, double q) {
    if (total == 0) return 0.0;
    const uint64_t rank = static_cast<uint64_t>(q * static_cast<double>(total - 1)) + 1;
    uint64_t seen = 0;
    for (int b = 0; b < kBuckets; ++b) {
        seen += hist[b].load();
        if (seen >= rank) return b < kBuckets - 1 ? kBucketMs[b] : kBucketMs[kBuckets - 2];
    }
    return kBucketMs[kBuckets - 2];
}

#ifdef _WIN32
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

// One timer per thread (a waitable timer is waited on by the thread that set it); null when the
// OS has no high-resolution timers.
HANDLE thread_timer() {
    struct Timer {
        HANDLE handle = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                               TIMER_ALL_ACCESS);
        ~Timer() {
            if (handle != nullptr) {
                CloseHandle(handle);
            }
        }
    };
    thread_local Timer timer;
    return timer.handle;
}
#endif

}  // namespace

std::string power_state_json() {
    char buf[512];
    size_t pos = 0;
    const auto advance = [&](int ret) {
        if (ret > 0) {
            const size_t avail = sizeof(buf) - 1 - pos;
            pos += std::min<size_t>(static_cast<size_t>(ret), avail);
        }
    };
    const int applied = g_throttle_applied.load();
    advance(std::snprintf(buf, sizeof(buf), "{\"execution_speed_optout\": \"%s\", \"error\": %lu",
                          applied > 0 ? "applied" : applied < 0 ? "failed" : "not_attempted", g_throttle_error.load()));
#ifdef _WIN32
    // What the OS reports for the process now (not what we asked for).
    PROCESS_POWER_THROTTLING_STATE st{};
    st.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    if (GetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &st, sizeof(st)) != 0) {
        advance(std::snprintf(buf + pos, sizeof(buf) - pos,
                              ", \"os_control_mask\": %lu, \"os_state_mask\": %lu",
                              static_cast<unsigned long>(st.ControlMask), static_cast<unsigned long>(st.StateMask)));
    } else {
        advance(std::snprintf(buf + pos, sizeof(buf) - pos, ", \"os_control_mask\": null, \"os_state_mask\": null"));
    }
    // Timer resolution in effect, in ms (NtQueryTimerResolution: 100 ns units; the current value is what timeBeginPeriod gave us).
    using QueryFn = LONG(NTAPI*)(PULONG, PULONG, PULONG);
    const HMODULE nt = GetModuleHandleW(L"ntdll");
    const auto query = nt ? reinterpret_cast<QueryFn>(reinterpret_cast<void*>(GetProcAddress(nt, "NtQueryTimerResolution"))) : nullptr;
    ULONG coarsest = 0, finest = 0, current = 0;
    if (query && query(&coarsest, &finest, &current) >= 0) {
        advance(std::snprintf(buf + pos, sizeof(buf) - pos,
                              ", \"timer_resolution_ms\": {\"current\": %.3f, \"finest\": %.3f, \"coarsest\": %.3f}",
                              current / 10000.0, finest / 10000.0, coarsest / 10000.0));
    } else {
        advance(std::snprintf(buf + pos, sizeof(buf) - pos, ", \"timer_resolution_ms\": null"));
    }
#endif
    advance(std::snprintf(buf + pos, sizeof(buf) - pos, "}"));
    buf[pos] = '\0';
    return std::string(buf, pos);
}

EmscriptenSleepCalibrator& emscripten_sleep_calibrator() noexcept {
    return g_emscripten_calibrator;
}

void set_mode(Mode m) { g_mode.store(m); }
Mode mode() { return g_mode.load(); }

void frozen_window_begin() { g_frozen_open.store(ns_since_start(std::chrono::steady_clock::now()), std::memory_order_release); }

void frozen_window_end() {
    const int64_t open = g_frozen_open.load(std::memory_order_acquire);
    if (open < 0) return;
    g_frozen_last_start.store(open, std::memory_order_release);
    g_frozen_last_end.store(ns_since_start(std::chrono::steady_clock::now()), std::memory_order_release);
    g_frozen_open.store(-1, std::memory_order_release);
}

void record_guest_sleep(std::chrono::steady_clock::duration requested, std::chrono::steady_clock::duration actual) {
    if (overlaps_frozen(actual)) {
        g_frozen_count.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    using std::chrono::duration_cast;
    using std::chrono::microseconds;
    const int64_t req = duration_cast<microseconds>(requested).count();
    const int64_t act = duration_cast<microseconds>(actual).count();
    const int64_t over = act > req ? act - req : 0;
    int b = 0;
    while (b < kBuckets - 1 && over >= static_cast<int64_t>(kBucketMs[b] * 1000.0)) ++b;
    g_hist[b].fetch_add(1, std::memory_order_relaxed);
    if (over >= kOutlierOverUs) note_outlier("sleep", req, act, over, true);
    g_count.fetch_add(1, std::memory_order_relaxed);
    g_req_us.fetch_add(static_cast<uint64_t>(req), std::memory_order_relaxed);
    g_act_us.fetch_add(static_cast<uint64_t>(act), std::memory_order_relaxed);
    for (auto* m : {&g_max_act_us, &g_max_over_us}) {
        const uint64_t v = static_cast<uint64_t>(m == &g_max_act_us ? act : over);
        uint64_t cur = m->load(std::memory_order_relaxed);
        while (v > cur && !m->compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
        }
    }
    io_timeline::maybe_sample();
}

void reset_guest_sleep_stats() {
    g_count = 0;
    g_req_us = 0;
    g_act_us = 0;
    g_max_act_us = 0;
    g_max_over_us = 0;
    for (auto& h : g_hist) h = 0;
}

std::string guest_sleep_stats_json() {
    const uint64_t n = g_count.load();
    char buf[768];
    std::snprintf(buf, sizeof(buf),
                  "{\"timer_resolution\": \"%s\", \"count\": %llu, \"mean_requested_ms\": %.3f, "
                  "\"mean_actual_ms\": %.3f, \"max_actual_ms\": %.3f, \"max_overshoot_ms\": %.3f, "
                  "\"overshoot_ms_buckets\": {\"lt0.5\": %llu, \"lt1\": %llu, \"lt2\": %llu, \"lt4\": %llu, "
                  "\"lt8\": %llu, \"lt16\": %llu, \"lt32\": %llu, \"ge32\": %llu}, "
                  "\"overshoot_ms_p50\": %.1f, \"overshoot_ms_p90\": %.1f, \"overshoot_ms_p99\": %.1f, \"power\": ",
                  mode() == Mode::OneMs ? "1ms" : "default", static_cast<unsigned long long>(n),
                  n ? g_req_us.load() / 1000.0 / static_cast<double>(n) : 0.0,
                  n ? g_act_us.load() / 1000.0 / static_cast<double>(n) : 0.0, g_max_act_us.load() / 1000.0,
                  g_max_over_us.load() / 1000.0, static_cast<unsigned long long>(g_hist[0].load()),
                  static_cast<unsigned long long>(g_hist[1].load()), static_cast<unsigned long long>(g_hist[2].load()),
                  static_cast<unsigned long long>(g_hist[3].load()), static_cast<unsigned long long>(g_hist[4].load()),
                  static_cast<unsigned long long>(g_hist[5].load()), static_cast<unsigned long long>(g_hist[6].load()),
                  static_cast<unsigned long long>(g_hist[7].load()), overshoot_quantile_ms(g_hist, n, 0.5),
                  overshoot_quantile_ms(g_hist, n, 0.9), overshoot_quantile_ms(g_hist, n, 0.99));
    return std::string(buf) + power_state_json() + "}";
}

void record_guest_timed_wait(uint32_t requested_ms, std::chrono::steady_clock::duration actual, bool timed_out) {
    if (overlaps_frozen(actual)) {
        g_frozen_count.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const int64_t req = static_cast<int64_t>(requested_ms) * 1000;
    int64_t act = std::chrono::duration_cast<std::chrono::microseconds>(actual).count();
    if (act < 0) act = 0;
    const int64_t over = act > req ? act - req : 0;
    TimedWaitAgg& a = timed_out ? g_tw_timed_out : g_tw_signalled;
    int b = 0;
    while (b < kBuckets - 1 && over >= static_cast<int64_t>(kBucketMs[b] * 1000.0)) ++b;
    if (over >= kOutlierOverUs) note_outlier(timed_out ? "timed_wait" : "signalled_wait", req, act, over, timed_out);
    if (timed_out) a.hist[b].fetch_add(1, std::memory_order_relaxed);
    a.count.fetch_add(1, std::memory_order_relaxed);
    a.req_us.fetch_add(static_cast<uint64_t>(req), std::memory_order_relaxed);
    a.act_us.fetch_add(static_cast<uint64_t>(act), std::memory_order_relaxed);
    atomic_max(a.max_act_us, static_cast<uint64_t>(act));
    atomic_max(a.max_over_us, static_cast<uint64_t>(over));
    io_timeline::maybe_sample();
}

GuestWaitTotals guest_wait_totals() {
    GuestWaitTotals t;
    t.sleep_calls = g_count.load(std::memory_order_relaxed);
    t.sleep_req_us = g_req_us.load(std::memory_order_relaxed);
    t.sleep_act_us = g_act_us.load(std::memory_order_relaxed);
    t.wait_timed_out = g_tw_timed_out.count.load(std::memory_order_relaxed);
    t.wait_calls = t.wait_timed_out + g_tw_signalled.count.load(std::memory_order_relaxed);
    t.wait_req_us = g_tw_timed_out.req_us.load(std::memory_order_relaxed) + g_tw_signalled.req_us.load(std::memory_order_relaxed);
    t.wait_act_us = g_tw_timed_out.act_us.load(std::memory_order_relaxed) + g_tw_signalled.act_us.load(std::memory_order_relaxed);
    return t;
}

void reset_guest_timed_wait_stats() {
    g_tw_timed_out.reset();
    g_tw_signalled.reset();
}

std::string guest_timed_wait_stats_json() {
    return "{\"timed_out\": " + agg_json(g_tw_timed_out, true) + ", \"signalled\": " + agg_json(g_tw_signalled, false) +
           ", \"outliers\": " + outliers_json() + "}";
}

void raise_timer_resolution() {
#ifdef _WIN32
    // Windows 11 gives a process whose window is minimized or occluded (another window in front)
    // low QoS: on hybrid CPUs all its threads run on the efficiency cores only, where ~50 guest
    // threads plus the GPU thread saturate them and every Sleep(1) / short timed wait waits for a
    // quantum end (~15 ms). A title load phase polling with Sleep(1) then runs ~10x slower. Opting
    // out of execution-speed throttling keeps the process on all cores whatever its window state.
    PROCESS_POWER_THROTTLING_STATE st{};
    st.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    st.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    st.StateMask = 0;
    if (mode() == Mode::OneMs) {
        // Do not let a windowless / occluded process have its timer resolution ignored either.
        st.ControlMask |= PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
    }
    // Harmless where the API is missing (pre-Windows 11 / older builds): the failure is only reported.
    if (SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &st, sizeof(st)) != 0) {
        g_throttle_applied = 1;
        g_throttle_error = 0;
    } else {
        g_throttle_applied = -1;
        g_throttle_error = GetLastError();
    }
#endif
    if (mode() == Mode::Default) return;
#ifdef _WIN32
    static const bool done = [] {
        timeBeginPeriod(1);  // 1 ms tick; the OS restores it at process exit
        return true;
    }();
    (void)done;
#endif
}

void sleep_until(std::chrono::steady_clock::time_point deadline) {
#ifdef _WIN32
    if (mode() == Mode::OneMs)
    if (HANDLE timer = thread_timer()) {
        for (;;) {
            const auto left = deadline - std::chrono::steady_clock::now();
            if (left <= std::chrono::steady_clock::duration::zero()) {
                return;
            }
            LARGE_INTEGER due;
            // Relative due time in 100 ns units (negative), rounded up.
            due.QuadPart = -static_cast<LONGLONG>(
                (std::chrono::duration_cast<std::chrono::nanoseconds>(left).count() + 99) / 100);
            if (!SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE) ||
                WaitForSingleObject(timer, INFINITE) != WAIT_OBJECT_0) {
                break;  // fall back to the standard sleep
            }
        }
    }
#elif defined(__EMSCRIPTEN__)
    if (mode() == Mode::OneMs) {
        const auto steady_us = []() noexcept -> int64_t {
            return std::chrono::duration_cast<std::chrono::microseconds>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };
        const int64_t deadline_us =
            std::chrono::duration_cast<std::chrono::microseconds>(deadline.time_since_epoch()).count();
        run_calibrated_sleep_until(
            deadline_us, g_emscripten_calibrator, steady_us,
            [](int64_t dur_us) {
                if (dur_us > 0) {
                    std::this_thread::sleep_for(std::chrono::microseconds(dur_us));
                }
            },
            []() noexcept {
                // Brief fence batch between clock reads to limit Wasm->JS performance.now() traffic.
                for (uint32_t i = 0; i < 64u; ++i) {
                    std::atomic_signal_fence(std::memory_order_seq_cst);
                }
            });
        return;
    }
#endif
    std::this_thread::sleep_until(deadline);
}

}  // namespace playgta6::os::host_sleep
