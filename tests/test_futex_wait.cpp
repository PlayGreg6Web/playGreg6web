// os::futex_wait / os::futex_wake_all (runtime/os/futex_wait.h) and the guest arena RW lock built on
// them (#2419): a wait on a changed word returns at once, a wake releases every waiter promptly, and
// readers / writers queued behind the arena lock resume as soon as it is released instead of sleeping
// out a backoff. std::atomic::wait in Emscripten's libc++ is a sleep-poll that no notify wakes
// (up to 8 ms per poll); the wake-latency checks below catch a fallback to it in a browser build.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

#include "os/futex_wait.h"
#include "os/vmem.h"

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
    CHECK(median < 3.0);
}

}  // namespace

int main() {
    std::printf("test_futex_wait\n");
    test_wait_on_changed_word_returns();
    test_wake_releases_all_waiters_promptly();
    test_arena_lock_handoff_is_prompt();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_futex_wait: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_futex_wait: ok\n");
    return 0;
}
