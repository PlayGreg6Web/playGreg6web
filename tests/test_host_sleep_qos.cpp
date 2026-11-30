// Windows only: raise_timer_resolution() must opt the process out of execution-speed throttling in
// both --timer-resolution modes. Without it Windows 11 runs every thread of a process whose window
// is minimized or occluded on the efficiency cores only, and Sleep(1) stretches to ~15 ms there
// (#2523). It must also keep the timer-resolution opt-out in 1ms mode and leave it unset in default.
#ifdef _WIN32
#include "os/host_sleep.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <chrono>
#include <cstdio>
#include <string>

namespace hs = playgta6::os::host_sleep;

static int g_failures = 0;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

static PROCESS_POWER_THROTTLING_STATE query() {
    PROCESS_POWER_THROTTLING_STATE st{};
    st.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    check(GetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &st, sizeof(st)) != 0,
          "GetProcessInformation(ProcessPowerThrottling)");
    return st;
}

int main() {
    hs::set_mode(hs::Mode::Default);
    hs::raise_timer_resolution();
    PROCESS_POWER_THROTTLING_STATE st = query();
    check((st.ControlMask & PROCESS_POWER_THROTTLING_EXECUTION_SPEED) != 0, "default: execution speed controlled");
    check((st.StateMask & PROCESS_POWER_THROTTLING_EXECUTION_SPEED) == 0, "default: execution speed not throttled");
    check((st.ControlMask & PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION) == 0,
          "default: timer resolution policy left to the OS");

    hs::set_mode(hs::Mode::OneMs);
    hs::raise_timer_resolution();
    st = query();
    check((st.ControlMask & PROCESS_POWER_THROTTLING_EXECUTION_SPEED) != 0, "1ms: execution speed controlled");
    check((st.StateMask & PROCESS_POWER_THROTTLING_EXECUTION_SPEED) == 0, "1ms: execution speed not throttled");
    check((st.ControlMask & PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION) != 0, "1ms: timer resolution controlled");
    check((st.StateMask & PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION) == 0, "1ms: timer resolution honoured");

    // The boot report states what was applied and the timer resolution in effect.
    const std::string power = hs::power_state_json();
    check(power.find("\"execution_speed_optout\": \"applied\"") != std::string::npos, "report: opt-out applied");
    check(power.find("\"os_state_mask\": 0") != std::string::npos, "report: OS state mask has no throttling");
    check(power.find("\"timer_resolution_ms\": {\"current\"") != std::string::npos, "report: timer resolution present");

    // Sleep overshoot percentiles come from the histogram (bucket upper bounds).
    using ms = std::chrono::milliseconds;
    hs::reset_guest_sleep_stats();
    for (int i = 0; i < 98; ++i) hs::record_guest_sleep(ms(1), ms(1));      // overshoot 0 -> lt0.5
    hs::record_guest_sleep(ms(1), ms(13));                                    // 12 ms -> lt16
    hs::record_guest_sleep(ms(1), ms(41));                                    // 40 ms -> ge32
    const std::string stats = hs::guest_sleep_stats_json();
    check(stats.find("\"overshoot_ms_p50\": 0.5") != std::string::npos, "p50 in the first bucket");
    check(stats.find("\"overshoot_ms_p99\": 16.0") != std::string::npos, "p99 reaches the lt16 bucket");
    check(stats.find("\"power\": {") != std::string::npos, "sleep stats embed the power state");

    if (g_failures == 0) std::printf("host_sleep qos: ok\n");
    return g_failures == 0 ? 0 : 1;
}
#else
int main() { return 0; }
#endif
