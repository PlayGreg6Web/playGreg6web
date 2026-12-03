// os::futex_wait / os::futex_wake_all (runtime/os/futex_wait.h) and the locks built on them (#2419):
// the guest arena RW lock, guest SRW locks and CRITICAL_SECTIONs (64-bit words), and the compat RW lock: a wait on a changed word returns at once, a wake releases every waiter promptly, and
// readers / writers queued behind the arena lock resume as soon as it is released instead of sleeping
// out a backoff. std::atomic::wait in Emscripten's libc++ is a sleep-poll that no notify wakes
// (up to 8 ms per poll); the wake-latency checks below catch a fallback to it in a browser build.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <thread>
#include <vector>

#include "os/futex_wait.h"
#include "os/threading.h"
#include "os/vmem.h"
#include "os/win32_compat_internal.h"
#include "os/win32_kernel.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_futex_wait.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6::os;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

double ms_between(Clock::time_point from, int64_t to_ns) {
    return std::chrono::duration<double, std::milli>(Clock::duration(to_ns) - from.time_since_epoch()).count();
}

double report_median(const char* what, std::vector<double>& latencies) {
    std::sort(latencies.begin(), latencies.end());
    const double median = latencies[latencies.size() / 2];
    std::printf("  %s median %.3f ms, max %.3f ms (%zu waits)\n", what, median, latencies.back(), latencies.size());
    return median;
}

void test_wait_on_changed_word_returns() {
    std::atomic<uint32_t> word{7};
    const auto t0 = Clock::now();
    futex_wait(word, 6);  // the word is not 6: nothing to wait for
    CHECK(ms_since(t0) < 1000.0);
    futex_wake_all(word);  // no waiters: a no-op
    CHECK(word.load() == 7u);
}

// Every waiter parked on the word is released by one wake. Each waiter sleeps well past libc++'s
// 128 ms backoff threshold first, so a sleep-poll would add up to 8 ms per waiter; the median wake
// latency must stay far below that.
void test_wake_releases_all_waiters_promptly() {
    constexpr int kWaiters = 4;
    constexpr int kRounds = 8;
    std::vector<double> latencies;
    for (int round = 0; round < kRounds; ++round) {
        std::atomic<uint32_t> word{0};
        std::atomic<int> parked{0};
        std::atomic<int64_t> woken_at_ns[kWaiters] = {};
        std::vector<std::thread> threads;
        for (int i = 0; i < kWaiters; ++i) {
            threads.emplace_back([&, i] {
                parked.fetch_add(1);
                while (word.load(std::memory_order_acquire) == 0u) {
                    futex_wait(word, 0u);
                }
                woken_at_ns[i] = Clock::now().time_since_epoch().count();
            });
        }
        while (parked.load() != kWaiters) {
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        const auto release = Clock::now();
        word.store(1u, std::memory_order_release);
        futex_wake_all(word);
        for (std::thread& t : threads) {
            t.join();
        }
        for (const auto& w : woken_at_ns) {
            latencies.push_back(std::chrono::duration<double, std::milli>(
                                    Clock::duration(w.load()) - release.time_since_epoch())
                                    .count());
        }
    }
    std::sort(latencies.begin(), latencies.end());
    const double median = latencies[latencies.size() / 2];
    std::printf("  wake latency median %.3f ms, max %.3f ms (%zu waits)\n", median, latencies.back(),
                latencies.size());
    CHECK(median < 3.0);
}

// Readers that arrive while a writer waits for a held view queue behind it (writer preference); once
// the view is released the writer runs and every queued reader gets the lock right after it, and sees
// the write whole.
void test_arena_lock_handoff_is_prompt() {
    VirtualMemoryArena arena;
    CHECK(arena.valid());
    const uint64_t a = arena.virtual_alloc(0, 64u << 10, kMemReserve | kMemCommit, PageProtect::ReadWrite);
    CHECK(a != 0);
    constexpr int kRounds = 6;
    constexpr int kReaders = 4;
    std::vector<double> latencies;
    for (int round = 0; round < kRounds; ++round) {
        const uint32_t value = 0x01010101u * static_cast<uint32_t>(round + 1);
        VirtualMemoryArena::ReadHold hold;
        CHECK(arena.host_ptr_const_held(a, kPageSize, hold) != nullptr);
        std::atomic<bool> written{false};
        std::thread writer([&] {
            const std::vector<uint32_t> page(kPageSize / 4, value);
            CHECK(arena.write(a, page.data(), kPageSize));  // exclusive: waits for `hold`
            written = true;
        });
        // Start the readers only once the writer has queued: a reader that got in before it would
        // read the previous round's bytes (a loaded CI VM can delay the writer thread for > 30 ms).
        const auto queued_by = Clock::now() + std::chrono::seconds(10);
        while (!arena.exclusive_pending_for_testing() && Clock::now() < queued_by) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(arena.exclusive_pending_for_testing());
        std::atomic<int64_t> done_at_ns[kReaders] = {};
        std::atomic<int> torn{0};
        std::vector<std::thread> readers;
        for (int i = 0; i < kReaders; ++i) {
            readers.emplace_back([&, i] {
                VirtualMemoryArena::ReadHold mine;
                const auto* p = reinterpret_cast<const uint32_t*>(arena.host_ptr_const_held(a, kPageSize, mine));
                done_at_ns[i] = Clock::now().time_since_epoch().count();
                if (p == nullptr || !std::all_of(p, p + kPageSize / 4, [&](uint32_t v) { return v == value; })) {
                    torn.fetch_add(1);
                }
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));  // past libc++'s 128 ms backoff step
        CHECK(!written.load());
        const auto release = Clock::now();
        hold.unlock();
        writer.join();
        for (std::thread& t : readers) {
            t.join();
        }
        CHECK(written.load());
        CHECK(torn.load() == 0);
        for (const auto& d : done_at_ns) {
            latencies.push_back(std::chrono::duration<double, std::milli>(
                                    Clock::duration(d.load()) - release.time_since_epoch())
                                    .count());
        }
    }
    std::sort(latencies.begin(), latencies.end());
    const double median = latencies[latencies.size() / 2];
    std::printf("  arena handoff median %.3f ms, max %.3f ms (%zu readers)\n", median, latencies.back(),
                latencies.size());
    // Two hand-offs (reader -> writer -> readers): a sleep-poll costs up to 8 ms each, while a loaded
    // CI runner already puts the futex path at 3-5 ms here, so the bound sits between the two.
    CHECK(median < 6.0);
}

// A 64-bit word waits on a hashed 32-bit epoch in the browser. The change here only touches the high
// half, so a wait that compared just the low 32 bits would never return.
void test_wake_64bit_word_promptly() {
    constexpr int kWaiters = 4;
    constexpr int kRounds = 6;
    std::vector<double> latencies;
    for (int round = 0; round < kRounds; ++round) {
        uint64_t word = 0;
        std::atomic<int> parked{0};
        std::atomic<int64_t> woken_at_ns[kWaiters] = {};
        std::vector<std::thread> threads;
        for (int i = 0; i < kWaiters; ++i) {
            threads.emplace_back([&, i] {
                parked.fetch_add(1);
                while (std::atomic_ref<uint64_t>(word).load(std::memory_order_acquire) == 0u) {
                    futex_wait_value(word, uint64_t{0});
                }
                woken_at_ns[i] = Clock::now().time_since_epoch().count();
            });
        }
        while (parked.load() != kWaiters) {
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        const auto release = Clock::now();
        std::atomic_ref<uint64_t>(word).store(uint64_t{1} << 40, std::memory_order_release);
        futex_wake_all_value(word);
        for (std::thread& t : threads) {
            t.join();
        }
        for (const auto& w : woken_at_ns) {
            latencies.push_back(ms_between(release, w.load()));
        }
    }
    CHECK(report_median("64-bit wake", latencies) < 3.0);
}

// `hold` takes the lock exclusively, then waiters block in `acquire` (and release in `release`)
// while it is held past libc++'s 128 ms backoff step. Measures release -> each waiter's acquire.
void check_lock_handoff(const char* what, const std::function<void()>& hold, const std::function<void()>& unhold,
                        const std::function<void()>& acquire, const std::function<void()>& release) {
    constexpr int kRounds = 6;
    constexpr int kWaiters = 4;
    std::vector<double> latencies;
    for (int round = 0; round < kRounds; ++round) {
        hold();
        std::atomic<int64_t> done_at_ns[kWaiters] = {};
        std::vector<std::thread> waiters;
        for (int i = 0; i < kWaiters; ++i) {
            waiters.emplace_back([&, i] {
                acquire();
                done_at_ns[i] = Clock::now().time_since_epoch().count();
                release();
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        bool early = false;
        for (const auto& d : done_at_ns) {
            early |= d.load() != 0;
        }
        CHECK(!early);
        const auto release_at = Clock::now();
        unhold();
        for (std::thread& t : waiters) {
            t.join();
        }
        for (const auto& d : done_at_ns) {
            latencies.push_back(ms_between(release_at, d.load()));
        }
    }
    CHECK(report_median(what, latencies) < 3.0);
}

void test_guest_srw_handoff_is_prompt() {
    uint64_t word = 0;
    auto hold = [&] { srw_word::lock_exclusive(word); };
    auto unhold = [&] { srw_word::unlock_exclusive(word); };
    check_lock_handoff("srw shared handoff", hold, unhold, [&] { srw_word::lock_shared(word); },
                       [&] { srw_word::unlock_shared(word); });
    check_lock_handoff("srw exclusive handoff", hold, unhold, [&] { srw_word::lock_exclusive(word); },
                       [&] { srw_word::unlock_exclusive(word); });
    CHECK(word == 0u);
}

void test_critical_section_handoff_is_prompt() {
    win32::CriticalSection cs{};
    win32::InitializeCriticalSectionWithSpinCount(&cs, 0);
    auto enter = [&] { win32::EnterCriticalSection(&cs); };
    auto leave = [&] { win32::LeaveCriticalSection(&cs); };
    check_lock_handoff("critical section handoff", enter, leave, enter, leave);
    win32::DeleteCriticalSection(&cs);
}

void test_compat_rw_lock_handoff_is_prompt() {
    win32::compat_detail::AtomicRwLock lock;
    auto hold = [&] { lock.lock_exclusive(); };
    auto unhold = [&] { lock.unlock_exclusive(); };
    check_lock_handoff("compat rw shared handoff", hold, unhold, [&] { lock.lock_shared(); },
                       [&] { lock.unlock_shared(); });
    check_lock_handoff("compat rw exclusive handoff", hold, unhold, [&] { lock.lock_exclusive(); },
                       [&] { lock.unlock_exclusive(); });
}

}  // namespace

int main() {
    std::printf("test_futex_wait\n");
    test_wait_on_changed_word_returns();
    test_wake_releases_all_waiters_promptly();
    test_arena_lock_handoff_is_prompt();
    test_wake_64bit_word_promptly();
    test_guest_srw_handoff_is_prompt();
    test_critical_section_handoff_is_prompt();
    test_compat_rw_lock_handoff_is_prompt();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_futex_wait: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_futex_wait: ok\n");
    return 0;
}
