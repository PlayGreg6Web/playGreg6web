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

#include "os/guest_window.h"
#include "os/httpfs_mailbox.h"
#include "os/threading.h"
#include "os/win32_compat.h"
#include "os/win32_compat_internal.h"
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

// ---------------------------------------------------------------------------
// 10. guest_window::enabled() bounce-buffer & slot-relocation sync stress
// ---------------------------------------------------------------------------

void test_guest_window_sync_bounce_and_relocation() {
    namespace gw = playgta6::os::guest_window;
    using namespace playgta6::os::win32;

    struct WindowResetGuard {
        WindowResetGuard() { gw::reset_for_testing(); }
        ~WindowResetGuard() { gw::reset_for_testing(); }
    } reset_guard;

    gw::set_enabled(true);

    // Allocate distinct host 64 KiB pages with guard padding between them so slot 0 and slot 1
    // are guaranteed non-adjacent in host memory (forcing Buffers::range_window to bounce any
    // object that straddles the slot 0 / slot 1 boundary).
    constexpr size_t kPage = static_cast<size_t>(gw::kSlotBytes);
    std::vector<uint8_t> backing(kPage * 10, 0);
    uint8_t* page0 = backing.data() + kPage * 0;
    uint8_t* page1 = backing.data() + kPage * 2;  // deliberately non-adjacent to page0
    uint8_t* frame_a = backing.data() + kPage * 4;
    uint8_t* frame_b = backing.data() + kPage * 6;
    uint8_t* frame_c = backing.data() + kPage * 8;

    const uint64_t slot0_va = gw::kWindowBase + 0 * gw::kSlotBytes;
    const uint64_t slot1_va = gw::kWindowBase + 1 * gw::kSlotBytes;
    const uint64_t slot2_va = gw::kWindowBase + 2 * gw::kSlotBytes;
    const uint64_t slot3_va = gw::kWindowBase + 3 * gw::kSlotBytes;

    CHECK(gw::map_slot(slot0_va, page0));
    CHECK(gw::map_slot(slot1_va, page1));
    CHECK(gw::map_slot(slot2_va, frame_a));
    CHECK(gw::map_slot(slot3_va, frame_c));

    // --- 10A. CriticalSection straddling non-contiguous slots (bounce buffers) ---
    {
        const uint64_t cs_va = slot0_va + gw::kSlotBytes - 16;  // 16B in slot0 + 24B in slot1
        {
            gw::Buffers init_buf;
            auto* cs = static_cast<CriticalSection*>(init_buf.range(cs_va, sizeof(CriticalSection), true));
            CHECK(init_buf.bounce_count() == 1);
            CHECK(gw::resolve_window_va(cs) == cs_va);
            InitializeCriticalSectionWithSpinCount(cs, 32);
        }

        constexpr int kThreads = 8;
        constexpr int kIters = 400;
        std::atomic<int> inside{0};
        std::atomic<int> overlaps{0};
        std::atomic<bool> stop_try{false};
        uint64_t counter = 0;

        // Concurrent TryEnter thread hammering bounce copies while workers contend.
        std::thread try_hammer([&]() {
            while (!stop_try.load(std::memory_order_acquire)) {
                gw::Buffers b;
                auto* cs = static_cast<CriticalSection*>(b.range(cs_va, sizeof(CriticalSection), true));
                if (TryEnterCriticalSection(cs)) {
                    if (inside.fetch_add(1, std::memory_order_acq_rel) != 0) {
                        overlaps.fetch_add(1, std::memory_order_relaxed);
                    }
                    inside.fetch_sub(1, std::memory_order_acq_rel);
                    LeaveCriticalSection(cs);
                }
            }
        });

        std::vector<std::thread> threads;
        threads.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&]() {
                for (int i = 0; i < kIters; ++i) {
                    {
                        gw::Buffers b_enter;
                        auto* cs = static_cast<CriticalSection*>(
                            b_enter.range(cs_va, sizeof(CriticalSection), true));
                        CHECK(b_enter.bounce_count() == 1);
                        EnterCriticalSection(cs);
                        if ((i & 3) == 0) {
                            CHECK(TryEnterCriticalSection(cs));
                        }
                    }
                    if (inside.fetch_add(1, std::memory_order_acq_rel) != 0) {
                        overlaps.fetch_add(1, std::memory_order_relaxed);
                    }
                    ++counter;
                    inside.fetch_sub(1, std::memory_order_acq_rel);
                    {
                        gw::Buffers b_leave;
                        auto* cs = static_cast<CriticalSection*>(
                            b_leave.range(cs_va, sizeof(CriticalSection), true));
                        if ((i & 3) == 0) {
                            LeaveCriticalSection(cs);
                        }
                        LeaveCriticalSection(cs);
                    }
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
        stop_try.store(true, std::memory_order_release);
        try_hammer.join();

        CHECK(overlaps.load() == 0);
        CHECK(counter == static_cast<uint64_t>(kThreads) * kIters);

        gw::Buffers del_buf;
        auto* cs = static_cast<CriticalSection*>(del_buf.range(cs_va, sizeof(CriticalSection), true));
        DeleteCriticalSection(cs);
    }

    // --- 10B. CriticalSection deterministic slot relocation while waiter is blocked ---
    {
        const uint64_t cs_va = slot2_va + 0x100;
        auto* cs_a = static_cast<CriticalSection*>(gw::translate(cs_va));
        InitializeCriticalSection(cs_a);
        EnterCriticalSection(cs_a);

        std::atomic<bool> waiter_entering{false};
        std::atomic<bool> waiter_acquired{false};
        std::thread waiter([&]() {
            waiter_entering.store(true, std::memory_order_release);
            // Blocks using frame_a pointer; slot2 will relocate to frame_b before Leave.
            EnterCriticalSection(cs_a);
            waiter_acquired.store(true, std::memory_order_release);
            auto* cs_now = static_cast<CriticalSection*>(gw::translate(cs_va));
            CHECK(cs_now->recursion_count == 1);
            LeaveCriticalSection(cs_now);
        });

        while (!waiter_entering.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

        // Relocate slot 2 from frame_a to frame_b while waiter is parked.
        std::memcpy(frame_b, frame_a, kPage);
        CHECK(gw::map_slot(slot2_va, frame_b));
        auto* cs_b = static_cast<CriticalSection*>(gw::translate(cs_va));
        CHECK(cs_b != cs_a);

        LeaveCriticalSection(cs_b);
        waiter.join();
        CHECK(waiter_acquired.load());
        DeleteCriticalSection(cs_b);
    }

    // --- 10C. SRWLock straddling bounce buffers + deterministic slot relocation ---
    {
        const uint64_t srw_va = slot0_va + gw::kSlotBytes - 4;  // 4B in slot0 + 4B in slot1
        {
            gw::Buffers init_buf;
            auto* srw = static_cast<SrwLock*>(init_buf.range(srw_va, sizeof(SrwLock), true));
            CHECK(init_buf.bounce_count() == 1);
            InitializeSRWLock(srw);
        }

        constexpr int kWriters = 4;
        constexpr int kReaders = 4;
        constexpr int kIters = 400;
        std::atomic<int> active_writers{0};
        std::atomic<int> active_readers{0};
        std::atomic<int> violations{0};
        uint64_t shared_data = 0;

        std::vector<std::thread> threads;
        for (int w = 0; w < kWriters; ++w) {
            threads.emplace_back([&]() {
                for (int i = 0; i < kIters; ++i) {
                    {
                        gw::Buffers b;
                        auto* srw = static_cast<SrwLock*>(b.range(srw_va, sizeof(SrwLock), true));
                        CHECK(b.bounce_count() == 1);
                        AcquireSRWLockExclusive(srw);
                    }
                    if (active_writers.fetch_add(1, std::memory_order_acq_rel) != 0 ||
                        active_readers.load(std::memory_order_acquire) != 0) {
                        violations.fetch_add(1, std::memory_order_relaxed);
                    }
                    ++shared_data;
                    active_writers.fetch_sub(1, std::memory_order_acq_rel);
                    {
                        gw::Buffers b;
                        auto* srw = static_cast<SrwLock*>(b.range(srw_va, sizeof(SrwLock), true));
                        ReleaseSRWLockExclusive(srw);
                    }
                }
            });
        }
        for (int r = 0; r < kReaders; ++r) {
            threads.emplace_back([&]() {
                for (int i = 0; i < kIters; ++i) {
                    {
                        gw::Buffers b;
                        auto* srw = static_cast<SrwLock*>(b.range(srw_va, sizeof(SrwLock), true));
                        AcquireSRWLockShared(srw);
                    }
                    active_readers.fetch_add(1, std::memory_order_acq_rel);
                    if (active_writers.load(std::memory_order_acquire) != 0) {
                        violations.fetch_add(1, std::memory_order_relaxed);
                    }
                    active_readers.fetch_sub(1, std::memory_order_acq_rel);
                    {
                        gw::Buffers b;
                        auto* srw = static_cast<SrwLock*>(b.range(srw_va, sizeof(SrwLock), true));
                        ReleaseSRWLockShared(srw);
                    }
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
        CHECK(violations.load() == 0);
        CHECK(shared_data == static_cast<uint64_t>(kWriters) * kIters);

        // Deterministic relocation while exclusive waiter is parked.
        CHECK(gw::map_slot(slot2_va, frame_a));
        const uint64_t reloc_srw_va = slot2_va + 0x200;
        auto* srw_a = static_cast<SrwLock*>(gw::translate(reloc_srw_va));
        InitializeSRWLock(srw_a);
        AcquireSRWLockExclusive(srw_a);

        std::atomic<bool> waiter_entered{false};
        std::atomic<bool> waiter_done{false};
        std::thread waiter([&]() {
            waiter_entered.store(true, std::memory_order_release);
            AcquireSRWLockExclusive(srw_a);
            waiter_done.store(true, std::memory_order_release);
            auto* srw_now = static_cast<SrwLock*>(gw::translate(reloc_srw_va));
            ReleaseSRWLockExclusive(srw_now);
        });
        while (!waiter_entered.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

        std::memcpy(frame_b, frame_a, kPage);
        CHECK(gw::map_slot(slot2_va, frame_b));
        auto* srw_b = static_cast<SrwLock*>(gw::translate(reloc_srw_va));
        CHECK(srw_b != srw_a);
        ReleaseSRWLockExclusive(srw_b);
        waiter.join();
        CHECK(waiter_done.load());
    }

    // --- 10D. ConditionVariable (CS & SRW) across slot relocation and bounce buffers ---
    {
        CHECK(gw::map_slot(slot2_va, frame_a));
        const uint64_t cv_va = slot2_va + 0x300;
        const uint64_t cs_va = slot2_va + 0x340;
        const uint64_t srw_va = slot2_va + 0x380;
        auto* cv_a = static_cast<ConditionVariable*>(gw::translate(cv_va));
        auto* cs_a = static_cast<CriticalSection*>(gw::translate(cs_va));
        auto* srw_a = static_cast<SrwLock*>(gw::translate(srw_va));
        InitializeConditionVariable(cv_a);
        InitializeCriticalSection(cs_a);
        InitializeSRWLock(srw_a);

        // CS + CV with slot relocation while parked.
        bool ready = false;
        std::atomic<bool> parked{false};
        std::atomic<bool> woke_ok{false};
        std::thread cs_waiter([&]() {
            EnterCriticalSection(cs_a);
            parked.store(true, std::memory_order_release);
            while (!ready) {
                if (!SleepConditionVariableCS(cv_a, cs_a, 5000)) {
                    break;
                }
            }
            woke_ok.store(ready, std::memory_order_release);
            auto* cs_now = static_cast<CriticalSection*>(gw::translate(cs_va));
            LeaveCriticalSection(cs_now);
        });
        while (!parked.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

        EnterCriticalSection(cs_a);
        std::memcpy(frame_b, frame_a, kPage);
        CHECK(gw::map_slot(slot2_va, frame_b));
        auto* cv_b = static_cast<ConditionVariable*>(gw::translate(cv_va));
        auto* cs_b = static_cast<CriticalSection*>(gw::translate(cs_va));
        CHECK(cv_b != cv_a);
        ready = true;
        WakeConditionVariable(cv_b);
        LeaveCriticalSection(cs_b);
        cs_waiter.join();
        CHECK(woke_ok.load());
        DeleteCriticalSection(cs_b);

        // SRW + CV with slot relocation back to frame_a while parked.
        ready = false;
        parked.store(false, std::memory_order_release);
        woke_ok.store(false, std::memory_order_release);
        auto* srw_b = static_cast<SrwLock*>(gw::translate(srw_va));
        std::thread srw_waiter([&]() {
            AcquireSRWLockExclusive(srw_b);
            parked.store(true, std::memory_order_release);
            while (!ready) {
                if (!SleepConditionVariableSRW(cv_b, srw_b, 5000, 0)) {
                    break;
                }
            }
            woke_ok.store(ready, std::memory_order_release);
            auto* srw_now = static_cast<SrwLock*>(gw::translate(srw_va));
            ReleaseSRWLockExclusive(srw_now);
        });
        while (!parked.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

        AcquireSRWLockExclusive(srw_b);
        std::memcpy(frame_a, frame_b, kPage);
        CHECK(gw::map_slot(slot2_va, frame_a));
        ready = true;
        WakeAllConditionVariable(cv_a);
        ReleaseSRWLockExclusive(srw_a);
        srw_waiter.join();
        CHECK(woke_ok.load());
    }

    // --- 10E. WaitOnAddress / WakeByAddress* across slot relocation & straddling bounce ---
    {
        CHECK(gw::map_slot(slot2_va, frame_a));
        const uint64_t val_va = slot2_va + 0x400;
        auto* val_a = static_cast<uint32_t*>(gw::translate(val_va));
        *val_a = 1;

        std::atomic<bool> waiter_started{false};
        std::atomic<bool> waiter_woke{false};
        std::thread addr_waiter([&]() {
            uint32_t expected = 1;
            waiter_started.store(true, std::memory_order_release);
            const bool ok = WaitOnAddress(val_a, &expected, sizeof(expected), 5000);
            waiter_woke.store(ok, std::memory_order_release);
        });
        while (!waiter_started.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

        // Relocate slot 2 from frame_a to frame_b, update val_b, wake via val_b.
        std::memcpy(frame_b, frame_a, kPage);
        CHECK(gw::map_slot(slot2_va, frame_b));
        auto* val_b = static_cast<uint32_t*>(gw::translate(val_va));
        CHECK(val_b != val_a);
        std::atomic_ref<uint32_t>(*val_b).store(2, std::memory_order_release);
        WakeByAddressSingle(val_b);
        addr_waiter.join();
        CHECK(waiter_woke.load());

        // Straddling WaitOnAddress across non-contiguous slot 0 / slot 1 via bounce copies.
        const uint64_t bounce_va = slot0_va + gw::kSlotBytes - 2;  // 2B in slot0 + 2B in slot1
        uint32_t initial = 42;
        CHECK(gw::copy_to_guest(bounce_va, &initial, sizeof(initial)));

        constexpr int kWaiters = 4;
        std::atomic<int> ready_waiters{0};
        std::atomic<int> woke_waiters{0};
        std::vector<std::thread> waiters;
        waiters.reserve(kWaiters);
        for (int i = 0; i < kWaiters; ++i) {
            waiters.emplace_back([&]() {
                gw::Buffers b;
                void* bounced = b.range(bounce_va, sizeof(uint32_t), false);
                CHECK(b.bounce_count() == 1);
                uint32_t expected = 42;
                ready_waiters.fetch_add(1, std::memory_order_release);
                if (WaitOnAddress(bounced, &expected, sizeof(expected), 5000)) {
                    woke_waiters.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        while (ready_waiters.load(std::memory_order_acquire) < kWaiters) {
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

        const uint32_t updated = 99;
        CHECK(gw::copy_to_guest(bounce_va, &updated, sizeof(updated)));
        {
            gw::Buffers wb;
            void* wake_ptr = wb.range(bounce_va, sizeof(uint32_t), false);
            CHECK(wb.bounce_count() == 1);
            WakeByAddressAll(wake_ptr);
        }
        for (auto& w : waiters) {
            w.join();
        }
        CHECK(woke_waiters.load() == kWaiters);
    }

    // --- 10F. InitOnceExecuteOnce across slot relocation ---
    {
        CHECK(gw::map_slot(slot2_va, frame_a));
        const uint64_t once_va = slot2_va + 0x500;
        auto* once_a = static_cast<InitOnce*>(gw::translate(once_va));
        once_a->ptr = 0;

        std::atomic<int> runs{0};
        std::atomic<bool> in_body{false};
        std::atomic<bool> allow_finish{false};
        constexpr uintptr_t kExpectedCtx = 0x12340;

        struct OnceCtx {
            std::atomic<int>* runs;
            std::atomic<bool>* in_body;
            std::atomic<bool>* allow_finish;
        } ctx{&runs, &in_body, &allow_finish};

        auto init_fn = [](Pg6InitOnce*, void* param, void** out) -> int32_t {
            auto* c = static_cast<OnceCtx*>(param);
            c->runs->fetch_add(1, std::memory_order_relaxed);
            c->in_body->store(true, std::memory_order_release);
            while (!c->allow_finish->load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            *out = reinterpret_cast<void*>(kExpectedCtx);
            return 1;
        };

        constexpr int kRacers = 6;
        std::atomic<int> ok_count{0};
        std::vector<std::thread> racers;
        racers.reserve(kRacers);
        for (int i = 0; i < kRacers; ++i) {
            racers.emplace_back([&]() {
                void* got = nullptr;
                auto* ptr = static_cast<InitOnce*>(gw::translate(once_va));
                if (InitOnceExecuteOnce(ptr, init_fn, &ctx, &got) &&
                    reinterpret_cast<uintptr_t>(got) == kExpectedCtx) {
                    ok_count.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }

        while (!in_body.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));

        // Relocate slot 2 mid-InitOnce callback while other racers are waiting!
        std::memcpy(frame_b, frame_a, kPage);
        CHECK(gw::map_slot(slot2_va, frame_b));
        allow_finish.store(true, std::memory_order_release);

        for (auto& r : racers) {
            r.join();
        }
        CHECK(runs.load() == 1);
        CHECK(ok_count.load() == kRacers);
    }
}

// ---------------------------------------------------------------------------
// 11. Sharded flat KernelHandleTable churn, rehash growth & backward-shift delete stress
// ---------------------------------------------------------------------------

void test_kernel_handle_table_sharded_churn_stress() {
    using namespace playgta6::os::win32;

    const KernelHandleCounts base = live_kernel_handles();

    constexpr size_t kPinned = 64;
    std::vector<Handle> pinned;
    pinned.reserve(kPinned);
    for (size_t i = 0; i < kPinned; ++i) {
        const Handle ev = CreateEventW(nullptr, true, true, nullptr);
        CHECK(ev != kNullHandle && ev != INVALID_HANDLE_VALUE);
        pinned.push_back(ev);
    }

    constexpr int kReaders = 12;
    constexpr int kChurners = 4;
    constexpr int kChurnIters = 1500;
    std::atomic<bool> stop_readers{false};
    std::atomic<int> errors{0};

    std::vector<std::thread> readers;
    readers.reserve(kReaders);
    for (int r = 0; r < kReaders; ++r) {
        readers.emplace_back([&, r]() {
            size_t idx = static_cast<size_t>(r);
            while (!stop_readers.load(std::memory_order_acquire)) {
                const Handle h = pinned[idx & (kPinned - 1)];
                if (WaitForSingleObject(h, 0) != WAIT_OBJECT_0 || !SetEvent(h)) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                }
                ++idx;
            }
        });
    }

    // Churn threads hold small batches of ephemeral handles so shard tables grow past initial
    // capacity (16) and heavily exercise backward-shift deletion under concurrent readers.
    std::vector<std::thread> churners;
    churners.reserve(kChurners);
    for (int c = 0; c < kChurners; ++c) {
        churners.emplace_back([&]() {
            constexpr size_t kBatch = 16;
            std::array<Handle, kBatch> batch{};
            for (int iter = 0; iter < kChurnIters / static_cast<int>(kBatch); ++iter) {
                for (size_t b = 0; b < kBatch; ++b) {
                    const Handle h = ((b & 1u) == 0u)
                                         ? CreateEventW(nullptr, false, true, nullptr)
                                         : CreateSemaphoreA(nullptr, 1, 4, nullptr);
                    if (h == kNullHandle || h == INVALID_HANDLE_VALUE) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                        batch[b] = kNullHandle;
                        continue;
                    }
                    batch[b] = h;
                    if (WaitForSingleObject(h, 0) != WAIT_OBJECT_0 ||
                        WaitForSingleObject(h, 0) != WAIT_TIMEOUT) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                // Close in scrambled order to maximize backward-shift probe-chain repairs.
                for (size_t b = 0; b < kBatch; ++b) {
                    const Handle h = batch[(b * 5u + 3u) % kBatch];
                    if (h != kNullHandle && !CloseHandle(h)) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
    }

    for (auto& ch : churners) {
        ch.join();
    }
    stop_readers.store(true, std::memory_order_release);
    for (auto& rd : readers) {
        rd.join();
    }

    CHECK(errors.load() == 0);
    for (Handle h : pinned) {
        CHECK(WaitForSingleObject(h, 0) == WAIT_OBJECT_0);
        CHECK(CloseHandle(h));
        CHECK(WaitForSingleObject(h, 0) == WAIT_FAILED);
    }
    const KernelHandleCounts after = live_kernel_handles();
    CHECK(after.dispatcher == base.dispatcher);
    CHECK(after.file == base.file);
    CHECK(after.opaque == base.opaque);
}

// ---------------------------------------------------------------------------
// 12. Futex-backed AtomicRwLock writer-fairness & mutual-exclusion stress
// ---------------------------------------------------------------------------

void test_atomic_rwlock_futex_stress() {
    using namespace playgta6::os::win32::compat_detail;

    AtomicRwLock lock;
    uint64_t a = 0;
    uint64_t b = 0;
    std::atomic<bool> stop{false};
    std::atomic<int> breaks{0};
    std::atomic<uint64_t> total_reads{0};

    constexpr int kReaders = 12;
    constexpr int kWriters = 4;
    constexpr uint64_t kWritesPerWriter = 3000;

    std::vector<std::thread> readers;
    readers.reserve(kReaders);
    for (int r = 0; r < kReaders; ++r) {
        readers.emplace_back([&]() {
            uint64_t reads = 0;
            while (!stop.load(std::memory_order_acquire)) {
                SharedRwGuard guard(lock);
                if (a != b * 7u) {
                    breaks.fetch_add(1, std::memory_order_relaxed);
                }
                ++reads;
            }
            total_reads.fetch_add(reads, std::memory_order_relaxed);
        });
    }

    std::vector<std::thread> writers;
    writers.reserve(kWriters);
    for (int w = 0; w < kWriters; ++w) {
        writers.emplace_back([&]() {
            for (uint64_t i = 0; i < kWritesPerWriter; ++i) {
                UniqueRwGuard guard(lock);
                ++b;
                a = b * 7u;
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
    CHECK(b == static_cast<uint64_t>(kWriters) * kWritesPerWriter);
    CHECK(a == b * 7u);
    CHECK(total_reads.load() > 0u);
}

// ---------------------------------------------------------------------------
// 13. Lock-free wait/event/thread fast paths & adaptive spin-yield policy
// ---------------------------------------------------------------------------

void test_sync_lockfree_fast_paths_and_spin_yield_policy() {
    using namespace playgta6::os::win32;

    // 13a. Manual-reset event fast paths + concurrent parked waiter wakeups.
    {
        const Handle ev = CreateEventW(nullptr, true, false, nullptr);
        CHECK(ev != kNullHandle && ev != INVALID_HANDLE_VALUE);
        CHECK(WaitForSingleObject(ev, 0) == WAIT_TIMEOUT);
        CHECK(ResetEvent(ev));  // already unsignaled lock-free no-op
        CHECK(SetEvent(ev));
        CHECK(WaitForSingleObject(ev, 0) == WAIT_OBJECT_0);
        CHECK(WaitForSingleObject(ev, 0) == WAIT_OBJECT_0);
        CHECK(SetEvent(ev));  // already signaled with no waiters lock-free fast path
        CHECK(ResetEvent(ev));
        CHECK(WaitForSingleObject(ev, 0) == WAIT_TIMEOUT);

        // Verify parked waiters are never missed when toggling SetEvent/ResetEvent across threads.
        constexpr int kWaiters = 8;
        constexpr int kRounds = 120;
        std::atomic<int> arrived{0};
        std::atomic<int> woke{0};
        std::atomic<int> timeouts{0};
        const Handle gate = CreateEventW(nullptr, true, false, nullptr);
        CHECK(gate != kNullHandle);

        std::vector<std::thread> waiters;
        waiters.reserve(kWaiters);
        for (int i = 0; i < kWaiters; ++i) {
            waiters.emplace_back([&]() {
                for (int r = 0; r < kRounds; ++r) {
                    arrived.fetch_add(1, std::memory_order_acq_rel);
                    if (WaitForSingleObject(ev, 5000) != WAIT_OBJECT_0) {
                        timeouts.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    woke.fetch_add(1, std::memory_order_acq_rel);
                    if (WaitForSingleObject(gate, 5000) != WAIT_OBJECT_0) {
                        timeouts.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            });
        }

        for (int r = 1; r <= kRounds; ++r) {
            while (arrived.load(std::memory_order_acquire) < r * kWaiters) {
                std::this_thread::yield();
            }
            CHECK(ResetEvent(gate));
            CHECK(SetEvent(ev));
            while (woke.load(std::memory_order_acquire) < r * kWaiters) {
                std::this_thread::yield();
            }
            CHECK(ResetEvent(ev));
            CHECK(SetEvent(gate));
        }

        for (auto& w : waiters) {
            w.join();
        }
        CHECK(timeouts.load() == 0);
        CHECK(woke.load() == kRounds * kWaiters);
        CHECK(CloseHandle(gate));
        CHECK(CloseHandle(ev));
    }

    // 13b. Semaphore zero-timeout atomic poll + exited thread handle fast path.
    {
        const Handle sem = CreateSemaphoreA(nullptr, 0, 4, nullptr);
        CHECK(sem != kNullHandle);
        CHECK(WaitForSingleObject(sem, 0) == WAIT_TIMEOUT);
        int32_t prev = -1;
        CHECK(ReleaseSemaphore(sem, 2, &prev) && prev == 0);
        CHECK(WaitForSingleObject(sem, 0) == WAIT_OBJECT_0);
        CHECK(WaitForSingleObject(sem, 0) == WAIT_OBJECT_0);
        CHECK(WaitForSingleObject(sem, 0) == WAIT_TIMEOUT);
        CHECK(CloseHandle(sem));

        std::atomic<bool> release_worker{false};
        const Handle th = CreateThread(
            nullptr, 0,
            [](void* param) -> uint32_t {
                auto* flag = static_cast<std::atomic<bool>*>(param);
                while (!flag->load(std::memory_order_acquire)) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                return 0x42u;
            },
            &release_worker, 0, nullptr);
        CHECK(th != kNullHandle);
        CHECK(WaitForSingleObject(th, 0) == WAIT_TIMEOUT);
        release_worker.store(true, std::memory_order_release);
        CHECK(WaitForSingleObject(th, 5000) == WAIT_OBJECT_0);
        // Repeated zero-timeout waits hit the exited_atomic lock-free fast path.
        CHECK(WaitForSingleObject(th, 0) == WAIT_OBJECT_0);
        CHECK(WaitForSingleObject(th, 0) == WAIT_OBJECT_0);
        CHECK(CloseHandle(th));
    }

    // 13c. Adaptive spin-yield backoff policy (used by Sleep(0) / SwitchToThread on Wasm64).
    {
        uint32_t streak = 0;
        int64_t window_start_ns = 0;
        constexpr int64_t kMs = 1'000'000;

        // First probe initializes the window and does not pause.
        CHECK(compat_detail::compute_spin_yield_pause_us(streak, window_start_ns, 10 * kMs) == 0u);
        CHECK(streak == 0u);

        // Occasional yields (> 2 ms apart) never trigger a pause.
        CHECK(compat_detail::compute_spin_yield_pause_us(streak, window_start_ns, 13 * kMs) == 0u);
        CHECK(streak == 0u);

        // Sustained tight spin (< 2 ms between 16-call probes) ramps 50 -> 100 -> 250 -> 500 -> 500 us.
        CHECK(compat_detail::compute_spin_yield_pause_us(streak, window_start_ns, 13 * kMs + 200'000) == 50u);
        CHECK(compat_detail::compute_spin_yield_pause_us(streak, window_start_ns, 13 * kMs + 400'000) == 100u);
        CHECK(compat_detail::compute_spin_yield_pause_us(streak, window_start_ns, 13 * kMs + 600'000) == 250u);
        CHECK(compat_detail::compute_spin_yield_pause_us(streak, window_start_ns, 13 * kMs + 800'000) == 500u);
        CHECK(compat_detail::compute_spin_yield_pause_us(streak, window_start_ns, 14 * kMs) == 500u);
        CHECK(streak == 4u);

        // Any quiet gap > 2 ms immediately resets the streak so normal scheduling stays zero-latency.
        CHECK(compat_detail::compute_spin_yield_pause_us(streak, window_start_ns, 17 * kMs) == 0u);
        CHECK(streak == 0u);

        // Smoke-check Sleep(0) and SwitchToThread() return cleanly.
        pg6_win32_sleep(0);
        CHECK(SwitchToThread());
    }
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
    test_guest_window_sync_bounce_and_relocation();
    test_kernel_handle_table_sharded_churn_stress();
    test_atomic_rwlock_futex_stress();
    test_sync_lockfree_fast_paths_and_spin_yield_policy();

    const int fails = g_failures.load();
    if (fails == 0) {
        std::printf("PASS: test_os_sync_stress (all 13 multi-threaded stress suites passed)\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED: test_os_sync_stress (%d failures)\n", fails);
    return 1;
}
