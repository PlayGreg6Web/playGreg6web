// #2419: per-present guest clock cap (os/win32_kernel.h SetGuestClockPresentCap).
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>

#include "os/win32_compat.h"
#include "os/win32_kernel.h"

namespace {

int g_failures = 0;

void check_impl(bool ok, const char* expr, int line) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "CHECK failed at line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6::os::win32;
constexpr int64_t ms = 1'000'000LL;

int64_t at(int64_t raw_ms) {
    return GuestClockNsAtForTesting(raw_ms * ms) / ms;
}

// Guest ms at every 10 ms of host time in [from, to] never decreases.
bool monotonic(int64_t from_ms, int64_t to_ms) {
    int64_t last = at(from_ms);
    for (int64_t t = from_ms; t <= to_ms; t += 10) {
        const int64_t v = at(t);
        if (v < last) {
            return false;
        }
        last = v;
    }
    return true;
}

// The clock holds once a frame used its budget and runs again at the next present.
void test_hold_and_release() {
    ResetHostStallForTesting();
    SetHostGpuWaitCompensation(100 * ms, 10'000 * ms);
    SetGuestClockPresentCap(100 * ms, 1000 * ms, 1000 * ms);
    CHECK(at(1000) == 1000);
    CHECK(at(1050) == 1050);
    CHECK(at(1100) == 1100);
    CHECK(at(1500) == 1100);
    CHECK(monotonic(1000, 1500));
    NoteGuestPresentAtForTesting(1500 * ms);
    CHECK(at(1500) == 1100);
    CHECK(at(1550) == 1150);
    CHECK(at(1600) == 1200);
    CHECK(at(1700) == 1200);
    GuestClockCapStats s = GuestClockPresentCapStats();
    CHECK(s.budget_ns == 100 * ms);
    CHECK(s.held_ns == 400 * ms);
    CHECK(s.holds == 1);
    CHECK(s.presents == 1);
    // A present inside the budget releases nothing and starts a fresh budget.
    NoteGuestPresentAtForTesting(1700 * ms);  // held 100 ms
    NoteGuestPresentAtForTesting(1750 * ms);  // 50 ms used
    CHECK(at(1750) == 1250);
    CHECK(at(1850) == 1350);
    CHECK(at(1900) == 1350);
    s = GuestClockPresentCapStats();
    CHECK(s.held_ns == 500 * ms);
    CHECK(s.holds == 2);
    CHECK(s.presents == 3);
    // No present at all: the hold ends after max_hold, continuously.
    CHECK(at(2850) == 1350);
    CHECK(at(2900) == 1400);
    CHECK(monotonic(1500, 3000));
    NoteGuestPresentAtForTesting(3000 * ms);
    CHECK(at(3000) == 1500);
    CHECK(GuestClockPresentCapStats().held_ns == 1500 * ms);
    // Off: the clock runs on from where it is.
    SetGuestClockPresentCap(0, kGuestClockCapMaxHoldNs, 3000 * ms);
    CHECK(at(3000) == 1500);
    CHECK(at(5000) == 3500);
    ResetHostStallForTesting();
}

// The cap sits on top of the GPU-wait hold: a GPU freeze does not use up the frame's budget, the
// two holds split overlapping time without counting it twice, and the clock stays continuous.
void test_with_gpu_wait_hold() {
    ResetHostStallForTesting();
    SetHostGpuWaitCompensation(100 * ms, 10'000 * ms);
    SetGuestClockPresentCap(300 * ms, 10'000 * ms, 1000 * ms);
    const int64_t w = BeginHostGpuWaitAtForTesting(1000 * ms);
    CHECK(at(1100) == 1100);
    CHECK(at(2000) == 1100);  // GPU hold
    EndHostGpuWaitAtForTesting(w, 3000 * ms);
    CHECK(at(3000) == 1100);
    CHECK(at(3150) == 1250);
    CHECK(at(3200) == 1300);  // the budget is used: cap hold
    CHECK(at(4000) == 1300);
    // A GPU wait that starts while the cap holds hides nothing the cap already holds back.
    const int64_t w2 = BeginHostGpuWaitAtForTesting(4000 * ms);
    EndHostGpuWaitAtForTesting(w2, 5000 * ms);
    CHECK(at(5000) == 1300);
    CHECK(monotonic(1000, 5000));
    NoteGuestPresentAtForTesting(5000 * ms);
    CHECK(at(5000) == 1300);
    CHECK(GuestClockPresentCapStats().held_ns == 900 * ms);  // GPU hold took the other 900 ms
    CHECK(at(5200) == 1500);
    CHECK(monotonic(5000, 6000));
    CHECK(at(6000) == 1600);
    CHECK(TotalHostGpuWaitNs() == 2800 * ms);
    SetGuestClockPresentCap(0, kGuestClockCapMaxHoldNs, 6000 * ms);
    SetHostGpuWaitCompensation(kHostGpuWaitThresholdNs, kHostGpuWaitMaxFreezeNs);
    ResetHostStallForTesting();
}

// Live: a guest Sleep(100) follows the held clock, a short Sleep stays in host time, and
// QueryPerformanceCounter stays monotonic across holds and presents.
void test_sleep_follows_cap() {
    ResetHostStallForTesting();
    SetGuestClockPresentCap(1 * ms);
    int64_t q0 = 0;
    QueryPerformanceCounter(&q0);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));  // the budget is used: clock held
    std::atomic<bool> slept{false};
    std::thread sleeper([&] {
        pg6_win32_sleep(100);
        slept.store(true);
    });
    const auto t0 = std::chrono::steady_clock::now();
    pg6_win32_sleep(10);
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(300));
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    CHECK(!slept.load());
    int64_t q1 = 0;
    QueryPerformanceCounter(&q1);
    CHECK(q1 >= q0);
    NoteGuestPresent();
    int64_t q2 = 0;
    QueryPerformanceCounter(&q2);
    CHECK(q2 >= q1);
    const auto released = std::chrono::steady_clock::now();
    SetGuestClockPresentCap(0);
    sleeper.join();
    CHECK(slept.load());
    CHECK(std::chrono::steady_clock::now() - released >= std::chrono::milliseconds(80));
    CHECK(GuestClockPresentCapStats().holds >= 1);
    ResetHostStallForTesting();
}

}  // namespace

int main() {
    test_hold_and_release();
    test_with_gpu_wait_hold();
    test_sleep_follows_cap();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_guest_clock_cap failed with %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("All test_guest_clock_cap tests passed.\n");
    return 0;
}
