// Multi-threaded stress & correctness tests for runtime/os/ TLS, FLS, SRWLock, CriticalSection,
// WaitOnAddress / WakeByAddress*, WaitForSingleObject census, XTaskQueue, QueryPerformanceCounter,
// and HttpfsFairMutex hot paths.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

#include "os/httpfs_mailbox.h"
#include "os/threading.h"
#include "os/win32_kernel.h"
#include "os/win32_rtl.h"
#include "os/win32_sync.h"
#include "os/xgameruntime.h"

namespace {

std::atomic<int> g_failures{0};

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_os_sync_stress.cpp:%d]: %s\n", line, expr);
        g_failures.fetch_add(1, std::memory_order_relaxed);
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

// ---------------------------------------------------------------------------
// 1. 16-thread TLS stress (inline < 128, overflow >= 128, alloc/free reuse, multi-table)
// ---------------------------------------------------------------------------

void test_tls_multithreaded_stress() {
    using namespace playgta6::os;
    using namespace playgta6::os::win32;

    TlsTable table;
    TlsTable secondary;

    // Allocate 200 persistent slots (covers both inline < 128 and overflow >= 128).
    constexpr uint32_t kPersistentSlots = 200;
    std::vector<uint32_t> persistent;
    persistent.reserve(kPersistentSlots);
    for (uint32_t i = 0; i < kPersistentSlots; ++i) {
        const uint32_t idx = table.tls_alloc();
        CHECK(idx != TlsTable::kInvalidIndex);
        persistent.push_back(idx);
    }
    const uint32_t sec_slot = secondary.tls_alloc();
    CHECK(sec_slot != TlsTable::kInvalidIndex);

    // 16 worker threads hammering tls_set / tls_get across inline + overflow slots AND
    // 4 churn threads concurrently allocating, setting, reading, and freeing slots for ABA safety.
    constexpr int kWorkers = 16;
    constexpr int kChurners = 4;
    std::atomic<bool> stop_churn{false};
    std::atomic<int> worker_errors{0};
    std::atomic<int> churn_errors{0};

    std::vector<std::thread> churners;
    churners.reserve(kChurners);
    for (int c = 0; c < kChurners; ++c) {
        churners.emplace_back([&, c]() {
            uint64_t iter = 0;
            while (!stop_churn.load(std::memory_order_acquire)) {
                const uint32_t idx = table.tls_alloc();
                if (idx == TlsTable::kInvalidIndex) {
                    std::this_thread::yield();
                    continue;
                }
                // Newly allocated (or reused) slot MUST read nullptr before first set.
                if (table.tls_get(idx) != nullptr) {
                    churn_errors.fetch_add(1, std::memory_order_relaxed);
                }
                void* tag = reinterpret_cast<void*>(
                    static_cast<uintptr_t>(0x10000u + (static_cast<uintptr_t>(c) << 24) + (++iter)));
                if (!table.tls_set(idx, tag) || table.tls_get(idx) != tag) {
                    churn_errors.fetch_add(1, std::memory_order_relaxed);
                }
                if (!table.tls_free(idx)) {
                    churn_errors.fetch_add(1, std::memory_order_relaxed);
                }
                // After free, even if another churner immediately reallocated `idx` on a newer
                // generation, this thread's stale value MUST NOT leak back via tls_get(idx).
                if (table.tls_get(idx) != nullptr) {
                    churn_errors.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    std::vector<std::thread> workers;
    workers.reserve(kWorkers);
    for (int t = 0; t < kWorkers; ++t) {
        workers.emplace_back([&, t]() {
            void* sec_val = reinterpret_cast<void*>(static_cast<uintptr_t>(0xBEEF0000u + t));
            if (!secondary.tls_set(sec_slot, sec_val)) {
                worker_errors.fetch_add(1, std::memory_order_relaxed);
            }
            for (int round = 0; round < 200; ++round) {
                for (uint32_t i = 0; i < kPersistentSlots; ++i) {
                    const uint32_t slot = persistent[i];
                    void* expected = reinterpret_cast<void*>(static_cast<uintptr_t>(
                        (static_cast<uintptr_t>(t + 1) << 20) | (static_cast<uintptr_t>(round) << 10) | i));
                    if (!table.tls_set(slot, expected)) {
                        worker_errors.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (table.tls_get(slot) != expected) {
                        worker_errors.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                if (secondary.tls_get(sec_slot) != sec_val) {
                    worker_errors.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    for (auto& w : workers) {
        w.join();
    }
    stop_churn.store(true, std::memory_order_release);
    for (auto& ch : churners) {
        ch.join();
    }

    CHECK(worker_errors.load() == 0);
    CHECK(churn_errors.load() == 0);

    for (uint32_t idx : persistent) {
        CHECK(table.tls_free(idx));
    }
    // Single-threaded post-free checks: freed slots must read nullptr and reject tls_set.
    CHECK(table.tls_get(persistent[0]) == nullptr);
    CHECK(!table.tls_set(persistent[0], &table));
    CHECK(table.tls_get(persistent.back()) == nullptr);
    CHECK(!table.tls_set(persistent.back(), &table));
    CHECK(secondary.tls_free(sec_slot));
    CHECK(table.allocated_count() == 0);

    // Win32 TlsAlloc/TlsSetValue/TlsGetValue/TlsFree C-ABI round-trip across 16 threads.
    const uint32_t wslot = TlsAlloc();
    CHECK(wslot != TLS_OUT_OF_INDEXES);
    std::atomic<int> w_ok{0};
    std::vector<std::thread> wthreads;
    for (int t = 0; t < 16; ++t) {
        wthreads.emplace_back([wslot, t, &w_ok]() {
            void* val = reinterpret_cast<void*>(static_cast<uintptr_t>(0xCAFE00u + t));
            if (TlsGetValue(wslot) != nullptr) {
                return;
            }
            if (!TlsSetValue(wslot, val)) {
                return;
            }
            SetLastError(12345);
            if (TlsGetValue(wslot) == val && GetLastError() == ERROR_SUCCESS) {
                w_ok.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& th : wthreads) {
        th.join();
    }
    CHECK(w_ok.load() == 16);
    CHECK(TlsFree(wslot));
}

// ---------------------------------------------------------------------------
// 2. 16-thread FLS stress (inline < 64, overflow >= 64, concurrent alloc/free)
// ---------------------------------------------------------------------------

void test_fls_multithreaded_stress() {
    using namespace playgta6::os::win32;
    fls_reset_for_tests();

    constexpr uint32_t kSlots = 96;  // spans inline chunk [1..63] and overflow chunk [64..96]
    std::vector<uint32_t> slots;
    slots.reserve(kSlots);
    for (uint32_t i = 0; i < kSlots; ++i) {
        const uint32_t idx = FlsAlloc(0);
        CHECK(idx != FLS_OUT_OF_INDEXES);
        slots.push_back(idx);
    }

    constexpr int kWorkers = 16;
    std::atomic<bool> stop_churn{false};
    std::atomic<int> errors{0};

    std::thread churn([&]() {
        uint64_t iter = 0;
        while (!stop_churn.load(std::memory_order_acquire)) {
            const uint32_t idx = FlsAlloc(0);
            if (idx == FLS_OUT_OF_INDEXES) {
                continue;
            }
            if (FlsGetValue(idx) != 0) {
                errors.fetch_add(1, std::memory_order_relaxed);
            }
            const uint64_t v = 0x55AA00000000ULL | (++iter);
            if (!FlsSetValue(idx, v) || FlsGetValue(idx) != v) {
                errors.fetch_add(1, std::memory_order_relaxed);
            }
            if (!FlsFree(idx)) {
                errors.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });

    std::vector<std::thread> workers;
    workers.reserve(kWorkers);
    for (int t = 0; t < kWorkers; ++t) {
        workers.emplace_back([&, t]() {
            for (int r = 0; r < 100; ++r) {
                for (uint32_t i = 0; i < kSlots; ++i) {
                    const uint64_t expected =
                        (static_cast<uint64_t>(t + 1) << 32) | (static_cast<uint64_t>(r) << 16) | i;
                    if (!FlsSetValue(slots[i], expected) || FlsGetValue(slots[i]) != expected) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
    }

    for (auto& w : workers) {
        w.join();
    }
    stop_churn.store(true, std::memory_order_release);
    churn.join();

    CHECK(errors.load() == 0);
    for (uint32_t idx : slots) {
        CHECK(FlsFree(idx));
    }
    fls_reset_for_tests();
}

// ---------------------------------------------------------------------------
// 3. 16-thread SRWLock stress (playgta6::os::SrwLock, Win32 aligned + misaligned)
// ---------------------------------------------------------------------------

void test_srwlock_contended_stress() {
    using namespace playgta6::os;
    using namespace playgta6::os::win32;

    // 3a. playgta6::os::SrwLock: 12 readers + 4 writers.
    {
        playgta6::os::SrwLock lock;
        uint64_t a = 0;
        uint64_t b = 0;
        std::atomic<bool> stop{false};
        std::atomic<int> invariant_breaks{0};
        std::atomic<uint64_t> total_reads{0};

        std::vector<std::thread> readers;
        for (int r = 0; r < 12; ++r) {
            readers.emplace_back([&]() {
                uint64_t local_reads = 0;
                while (!stop.load(std::memory_order_acquire)) {
                    std::shared_lock<playgta6::os::SrwLock> guard(lock);
                    if (a != b * 3) {
                        invariant_breaks.fetch_add(1, std::memory_order_relaxed);
                    }
                    ++local_reads;
                }
                total_reads.fetch_add(local_reads, std::memory_order_relaxed);
            });
        }

        constexpr uint64_t kWritesPerWriter = 4000;
        std::vector<std::thread> writers;
        for (int w = 0; w < 4; ++w) {
            writers.emplace_back([&]() {
                for (uint64_t i = 0; i < kWritesPerWriter; ++i) {
                    std::unique_lock<playgta6::os::SrwLock> guard(lock);
                    ++b;
                    a = b * 3;
                }
            });
        }

        for (auto& w : writers) {
            w.join();
        }
        stop.store(true, std::memory_order_release);
        for (auto& r : readers) {
            r.join();
        }

        CHECK(invariant_breaks.load() == 0);
        CHECK(b == 4 * kWritesPerWriter);
        CHECK(a == b * 3);
        CHECK(total_reads.load() > 0);
    }

    // 3b. Win32 Pg6SrwLock in-place aligned fast path: 12 readers + 4 writers + TryAcquire.
    {
        alignas(8) Pg6SrwLock srw{};
        InitializeSRWLock(&srw);
        uint64_t a = 0;
        uint64_t b = 0;
        std::atomic<bool> stop{false};
        std::atomic<int> breaks{0};

        std::vector<std::thread> readers;
        for (int r = 0; r < 12; ++r) {
            readers.emplace_back([&, r]() {
                while (!stop.load(std::memory_order_acquire)) {
                    if ((r & 1) == 0 && TryAcquireSRWLockShared(&srw)) {
                        if (a != b * 5) {
                            breaks.fetch_add(1, std::memory_order_relaxed);
                        }
                        ReleaseSRWLockShared(&srw);
                    } else {
                        AcquireSRWLockShared(&srw);
                        if (a != b * 5) {
                            breaks.fetch_add(1, std::memory_order_relaxed);
                        }
                        ReleaseSRWLockShared(&srw);
                    }
                }
            });
        }

        constexpr uint64_t kWrites = 3000;
        std::vector<std::thread> writers;
        for (int w = 0; w < 4; ++w) {
            writers.emplace_back([&]() {
                for (uint64_t i = 0; i < kWrites; ++i) {
                    AcquireSRWLockExclusive(&srw);
                    ++b;
                    a = b * 5;
                    ReleaseSRWLockExclusive(&srw);
                }
            });
        }

        for (auto& w : writers) {
            w.join();
        }
        stop.store(true, std::memory_order_release);
        for (auto& r : readers) {
            r.join();
        }

        CHECK(breaks.load() == 0);
        CHECK(b == 4 * kWrites);
        CHECK(a == b * 5);
        CHECK(srw.reserved == 0);  // clean unlocked state
    }

    // 3c. Misaligned Pg6SrwLock fallback (offset +4 in raw buffer).
    {
        alignas(8) unsigned char raw[16]{};
        auto* srw = reinterpret_cast<Pg6SrwLock*>(raw + 4);
        InitializeSRWLock(srw);
        uint64_t counter = 0;
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([&]() {
                for (int i = 0; i < 500; ++i) {
                    AcquireSRWLockExclusive(srw);
                    ++counter;
                    ReleaseSRWLockExclusive(srw);
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
        CHECK(counter == 8u * 500u);
    }
}

// ---------------------------------------------------------------------------
// 4. 16-thread CriticalSection stress (aligned in-place + misaligned + recursion + CV)
// ---------------------------------------------------------------------------

void test_critical_section_contended_stress() {
    using namespace playgta6::os::win32;

    // 4a. 16 threads contending with recursive entry + spin count.
    {
        CriticalSection cs{};
        InitializeCriticalSectionWithSpinCount(&cs, 128);
        uint64_t counter = 0;
        std::atomic<int> active{0};
        std::atomic<int> overlaps{0};

        constexpr int kThreads = 16;
        constexpr int kIters = 2000;
        std::vector<std::thread> threads;
        threads.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&, t]() {
                for (int i = 0; i < kIters; ++i) {
                    if ((i & 7) == 0 && TryEnterCriticalSection(&cs)) {
                        // Already entered via TryEnter.
                    } else {
                        EnterCriticalSection(&cs);
                    }
                    if ((t & 1) == 0) {
                        EnterCriticalSection(&cs);  // recursive entry
                    }
                    if (active.fetch_add(1, std::memory_order_acq_rel) != 0) {
                        overlaps.fetch_add(1, std::memory_order_relaxed);
                    }
                    ++counter;
                    active.fetch_sub(1, std::memory_order_acq_rel);
                    if ((t & 1) == 0) {
                        LeaveCriticalSection(&cs);
                    }
                    LeaveCriticalSection(&cs);
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
        CHECK(overlaps.load() == 0);
        CHECK(counter == static_cast<uint64_t>(kThreads) * kIters);
        CHECK(cs.recursion_count == 0);
        CHECK(cs.owning_thread == 0);
        DeleteCriticalSection(&cs);
    }

    // 4b. Misaligned CriticalSection fallback.
    {
        alignas(8) unsigned char raw[64]{};
        auto* cs = reinterpret_cast<CriticalSection*>(raw + 4);
        InitializeCriticalSection(cs);
        uint64_t counter = 0;
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([&]() {
                for (int i = 0; i < 500; ++i) {
                    EnterCriticalSection(cs);
                    ++counter;
                    LeaveCriticalSection(cs);
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
        CHECK(counter == 8u * 500u);
        DeleteCriticalSection(cs);
    }
}

// ---------------------------------------------------------------------------
// 5. WaitOnAddress / WakeByAddressSingle / WakeByAddressAll correctness + lost-wakeup stress
// ---------------------------------------------------------------------------

void test_wait_on_address_correctness_and_stress() {
    using namespace playgta6::os::win32;

    // 5a. Parameter validation, all 4 sizes, immediate unequal return, and finite timeout.
    {
        uint64_t val = 0;
        uint64_t cmp = 0;
        CHECK(!WaitOnAddress(nullptr, &cmp, 4, 0));
        CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
        CHECK(!WaitOnAddress(&val, nullptr, 4, 0));
        CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
        CHECK(!WaitOnAddress(&val, &cmp, 3, 0));
        CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
        CHECK(!WaitOnAddress(&val, &cmp, 16, 0));
        CHECK(GetLastError() == ERROR_INVALID_PARAMETER);

        // 1-, 2-, 4-, 8-byte unequal fast path returns true immediately.
        uint8_t v1 = 7, c1 = 8;
        uint16_t v2 = 0x1234, c2 = 0x1235;
        uint32_t v4 = 0xDEADBEEFu, c4 = 0xCAFEBABEu;
        uint64_t v8 = 0x0123456789ABCDEFULL, c8 = 0x0123456789ABCDE0ULL;
        CHECK(WaitOnAddress(&v1, &c1, 1, INFINITE_TIMEOUT));
        CHECK(WaitOnAddress(&v2, &c2, 2, INFINITE_TIMEOUT));
        CHECK(WaitOnAddress(&v4, &c4, 4, INFINITE_TIMEOUT));
        CHECK(WaitOnAddress(&v8, &c8, 8, INFINITE_TIMEOUT));

        // Zero timeout when equal returns false with ERROR_TIMEOUT.
        c4 = v4;
        CHECK(!WaitOnAddress(&v4, &c4, 4, 0));
        CHECK(GetLastError() == ERROR_TIMEOUT);

        // Finite timeout waits at least the requested duration.
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(!WaitOnAddress(&v4, &c4, 4, 25));
        CHECK(GetLastError() == ERROR_TIMEOUT);
        CHECK(std::chrono::steady_clock::now() - t0 >= std::chrono::milliseconds(20));

        // Wake with no waiters is a fast no-op.
        WakeByAddressSingle(nullptr);
        WakeByAddressAll(nullptr);
        WakeByAddressSingle(&v4);
        WakeByAddressAll(&v4);
    }

    // 5b. 16-thread WakeByAddressAll multi-generation broadcast barrier (lost-wakeup stress).
    {
        constexpr int kWaiters = 16;
        constexpr uint32_t kRounds = 250;
        std::atomic<uint32_t> generation{0};
        std::atomic<int> arrived{0};
        std::atomic<int> timeouts{0};

        std::vector<std::thread> waiters;
        waiters.reserve(kWaiters);
        for (int i = 0; i < kWaiters; ++i) {
            waiters.emplace_back([&]() {
                for (uint32_t expected = 0; expected < kRounds; ++expected) {
                    arrived.fetch_add(1, std::memory_order_acq_rel);
                    while (generation.load(std::memory_order_acquire) == expected) {
                        uint32_t cmp = expected;
                        if (!WaitOnAddress(&generation, &cmp, sizeof(uint32_t), 5000)) {
                            timeouts.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            });
        }

        for (uint32_t r = 1; r <= kRounds; ++r) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (arrived.load(std::memory_order_acquire) < static_cast<int>(r) * kWaiters) {
                if (std::chrono::steady_clock::now() > deadline) {
                    timeouts.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
                std::this_thread::yield();
            }
            generation.store(r, std::memory_order_release);
            WakeByAddressAll(&generation);
        }

        for (auto& w : waiters) {
            w.join();
        }
        CHECK(timeouts.load() == 0);
        CHECK(generation.load() == kRounds);
    }

    // 5c. 16-thread WakeByAddressSingle token-passing / semaphore stress across 16 sharded slots.
    {
        constexpr int kThreads = 16;
        constexpr uint64_t kSteps = 400;
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)  // intentional cache-line alignment padding
#endif
        struct alignas(64) Slot {
            std::atomic<uint64_t> state{0};
        };
#ifdef _MSC_VER
#pragma warning(pop)
#endif
        std::array<Slot, kThreads> slots{};
        std::atomic<int> timeouts{0};
        std::atomic<uint64_t> total_handoffs{0};

        // Ring of 16 threads: thread i waits for slots[i] == round, then bumps slots[(i+1)%16].
        std::vector<std::thread> ring;
        ring.reserve(kThreads);
        for (int i = 0; i < kThreads; ++i) {
            ring.emplace_back([&, i]() {
                for (uint64_t round = 1; round <= kSteps; ++round) {
                    while (slots[i].state.load(std::memory_order_acquire) < round) {
                        uint64_t cmp = round - 1;
                        if (!WaitOnAddress(&slots[i].state, &cmp, sizeof(uint64_t), 5000)) {
                            timeouts.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                    }
                    total_handoffs.fetch_add(1, std::memory_order_relaxed);
                    const int next = (i + 1) % kThreads;
                    const uint64_t next_round = next == 0 ? round + 1 : round;
                    slots[next].state.store(next_round, std::memory_order_release);
                    WakeByAddressSingle(&slots[next].state);
                }
            });
        }

        // Kick off thread 0 at round 1.
        slots[0].state.store(1, std::memory_order_release);
        WakeByAddressSingle(&slots[0].state);

        for (auto& th : ring) {
            th.join();
        }
        CHECK(timeouts.load() == 0);
        CHECK(total_handoffs.load() == static_cast<uint64_t>(kThreads) * kSteps);
    }
}

// ---------------------------------------------------------------------------
// 6. 16-thread WaitForSingleObject + per-thread BlockedWait census stress
// ---------------------------------------------------------------------------

void test_wait_for_single_object_census_stress() {
    using namespace playgta6::os::win32;

    constexpr int kWorkers = 16;
    constexpr int kRounds = 150;
    const Handle sem = CreateSemaphoreA(nullptr, 0, kWorkers * kRounds, nullptr);
    CHECK(sem != kNullHandle && sem != INVALID_HANDLE_VALUE);

    std::atomic<int> consumed{0};
    std::atomic<int> errors{0};
    std::vector<std::thread> workers;
    workers.reserve(kWorkers);
    for (int i = 0; i < kWorkers; ++i) {
        workers.emplace_back([&]() {
            for (int r = 0; r < kRounds; ++r) {
                if (WaitForSingleObject(sem, 5000) != WAIT_OBJECT_0) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                consumed.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    // Periodically snapshot blocked_waits_json concurrently with 16 parking/waking threads.
    for (int r = 0; r < kRounds; ++r) {
        if ((r & 31) == 0) {
            const std::string json = blocked_waits_json(0);
            CHECK(!json.empty() && json.front() == '[' && json.back() == ']');
        }
        CHECK(ReleaseSemaphore(sem, kWorkers, nullptr));
    }

    for (auto& w : workers) {
        w.join();
    }
    CHECK(errors.load() == 0);
    CHECK(consumed.load() == kWorkers * kRounds);
    CHECK(CloseHandle(sem));
}

// ---------------------------------------------------------------------------
// 7. XTaskQueue dispatch order, TaskRing growth, raw callbacks, and 16-thread stress
// ---------------------------------------------------------------------------

struct RawCbRecord {
    std::atomic<uint64_t>* sum = nullptr;
    std::atomic<uint64_t>* count = nullptr;
    uint64_t value = 0;
};

void raw_sum_callback(void* ctx, bool canceled) {
    auto* rec = static_cast<RawCbRecord*>(ctx);
    if (!canceled) {
        rec->sum->fetch_add(rec->value, std::memory_order_relaxed);
        rec->count->fetch_add(1, std::memory_order_relaxed);
    }
}

void test_xtask_queue_order_and_stress() {
    using namespace playgta6::os;
    using namespace playgta6::os::gdk;

    // 7a. Manual dispatch FIFO order across > 256 entries (exercises TaskRing growth & wrap-around).
    {
        XTaskQueue q(XTaskQueue::DispatchMode::Manual, XTaskQueue::DispatchMode::Manual);
        std::vector<int> order;
        constexpr int kBatch1 = 80;
        constexpr int kBatch2 = 200;
        order.reserve(kBatch1 + kBatch2);

        for (int i = 0; i < kBatch1; ++i) {
            CHECK(q.submit_work([&order, i]() { order.push_back(i); }));
        }
        // Drain half so head_ advances mid-buffer, then push kBatch2 to force wrap-around + grow.
        for (int i = 0; i < 40; ++i) {
            CHECK(q.dispatch_work(0));
        }
        for (int i = kBatch1; i < kBatch1 + kBatch2; ++i) {
            CHECK(q.submit_work([&order, i]() { order.push_back(i); }));
        }
        const size_t drained = q.drain_work();
        CHECK(drained == static_cast<size_t>((kBatch1 - 40) + kBatch2));
        CHECK(order.size() == static_cast<size_t>(kBatch1 + kBatch2));
        for (int i = 0; i < kBatch1 + kBatch2; ++i) {
            CHECK(order[static_cast<size_t>(i)] == i);
        }
    }

    // 7b. 16 producer threads hammering ThreadPool work + completion ports via C-ABI raw callbacks.
    {
        XTaskQueueHandle queue = nullptr;
        CHECK(XTaskQueueCreate(XTaskQueueDispatchMode::ThreadPool,
                               XTaskQueueDispatchMode::SerializedThreadPool,
                               &queue) == S_OK_HR);
        CHECK(queue != nullptr);

        constexpr int kProducers = 16;
        constexpr int kPerProducer = 500;
        constexpr size_t kTotal = static_cast<size_t>(kProducers) * kPerProducer;

        std::atomic<uint64_t> work_sum{0};
        std::atomic<uint64_t> work_count{0};
        std::atomic<uint64_t> comp_count{0};
        std::atomic<int> comp_active{0};
        std::atomic<int> comp_overlaps{0};

        std::vector<RawCbRecord> records(kTotal);
        for (size_t i = 0; i < kTotal; ++i) {
            records[i] = RawCbRecord{&work_sum, &work_count, static_cast<uint64_t>(i + 1)};
        }

        struct CompCtx {
            std::atomic<uint64_t>* count;
            std::atomic<int>* active;
            std::atomic<int>* overlaps;
        } comp_ctx{&comp_count, &comp_active, &comp_overlaps};

        auto comp_cb = [](void* ctx, bool canceled) {
            auto* c = static_cast<CompCtx*>(ctx);
            if (!canceled) {
                if (c->active->fetch_add(1, std::memory_order_acq_rel) != 0) {
                    c->overlaps->fetch_add(1, std::memory_order_relaxed);
                }
                c->count->fetch_add(1, std::memory_order_relaxed);
                c->active->fetch_sub(1, std::memory_order_acq_rel);
            }
        };

        std::vector<std::thread> producers;
        producers.reserve(kProducers);
        for (int p = 0; p < kProducers; ++p) {
            producers.emplace_back([&, p]() {
                for (int i = 0; i < kPerProducer; ++i) {
                    const size_t idx = static_cast<size_t>(p) * kPerProducer + static_cast<size_t>(i);
                    CHECK(XTaskQueueSubmitCallback(queue, XTaskQueuePort::Work,
                                                   &records[idx], &raw_sum_callback) == S_OK_HR);
                    CHECK(XTaskQueueSubmitCallback(queue, XTaskQueuePort::Completion,
                                                   &comp_ctx, comp_cb) == S_OK_HR);
                }
            });
        }
        for (auto& pr : producers) {
            pr.join();
        }

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while ((work_count.load(std::memory_order_acquire) < kTotal ||
                comp_count.load(std::memory_order_acquire) < kTotal) &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        CHECK(XTaskQueueTerminate(queue, true, nullptr, nullptr) == S_OK_HR);
        XTaskQueueCloseHandle(queue);

        const uint64_t expected_sum = (static_cast<uint64_t>(kTotal) * (kTotal + 1)) / 2;
        CHECK(work_count.load() == kTotal);
        CHECK(work_sum.load() == expected_sum);
        CHECK(comp_count.load() == kTotal);
        CHECK(comp_overlaps.load() == 0);
    }
}

// ---------------------------------------------------------------------------
// 8. 16-thread QueryPerformanceCounter monotonicity under concurrent ReportHostStall
// ---------------------------------------------------------------------------

void test_qpc_monotonicity_under_stalls() {
    using namespace playgta6::os::win32;
    ResetHostStallForTesting();

    constexpr int kThreads = 16;
    std::atomic<bool> stop{false};
    std::atomic<int> regressions{0};

    std::vector<std::thread> readers;
    readers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        readers.emplace_back([&]() {
            int64_t prev = 0;
            QueryPerformanceCounter(&prev);
            while (!stop.load(std::memory_order_acquire)) {
                int64_t cur = 0;
                QueryPerformanceCounter(&cur);
                if (cur < prev) {
                    regressions.fetch_add(1, std::memory_order_relaxed);
                }
                prev = cur;
            }
        });
    }

    for (int i = 0; i < 20; ++i) {
        ReportHostStall(kHostStallThresholdNs + 10'000'000LL);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    stop.store(true, std::memory_order_release);
    for (auto& r : readers) {
        r.join();
    }

    CHECK(regressions.load() == 0);
    CHECK(TotalHostStallNs() == 20LL * (kHostStallThresholdNs + 10'000'000LL));
    ResetHostStallForTesting();
}

// ---------------------------------------------------------------------------
// 9. 16-thread HttpfsFairMutex exclusion & fairness stress
// ---------------------------------------------------------------------------

void test_httpfs_fair_mutex_stress() {
    using namespace playgta6::os;

    HttpfsFairMutex mtx;
    constexpr int kThreads = 16;
    constexpr int kIters = 1500;
    std::atomic<int> inside{0};
    std::atomic<int> overlaps{0};
    uint64_t counter = 0;

    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&]() {
            for (int i = 0; i < kIters; ++i) {
                std::lock_guard<HttpfsFairMutex> guard(mtx);
                if (inside.fetch_add(1, std::memory_order_acq_rel) != 0) {
                    overlaps.fetch_add(1, std::memory_order_relaxed);
                }
                ++counter;
                inside.fetch_sub(1, std::memory_order_acq_rel);
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    CHECK(overlaps.load() == 0);
    CHECK(counter == static_cast<uint64_t>(kThreads) * kIters);
}

}  // namespace

int main() {
    test_tls_multithreaded_stress();
    test_fls_multithreaded_stress();
    test_srwlock_contended_stress();
    test_critical_section_contended_stress();
    test_wait_on_address_correctness_and_stress();
    test_wait_for_single_object_census_stress();
    test_xtask_queue_order_and_stress();
    test_qpc_monotonicity_under_stalls();
    test_httpfs_fair_mutex_stress();

    const int fails = g_failures.load();
    if (fails == 0) {
        std::printf("PASS: test_os_sync_stress (all 9 multi-threaded stress suites passed)\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED: test_os_sync_stress (%d failures)\n", fails);
    return 1;
}
