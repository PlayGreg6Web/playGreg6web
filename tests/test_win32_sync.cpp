#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "os/host_sleep.h"
#include "os/win32_compat.h"
#include "os/win32_kernel.h"
#include "os/win32_sync.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_win32_sync.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6::os::win32;

// Upper bound for waits that must succeed; only reached when something is broken.
constexpr uint32_t kLongWait = 5000;
// Short window used to assert that something does NOT happen.
constexpr uint32_t kNegativeWait = 25;

static_assert(sizeof(Pg6ConditionVariable) == 8, "CONDITION_VARIABLE must stay pointer-sized");
static_assert(sizeof(Pg6CriticalSection) <= 40, "CRITICAL_SECTION guest storage is 40 bytes");

bool valid(Handle h) {
    return h != kNullHandle && h != INVALID_HANDLE_VALUE;
}

// ---------------------------------------------------------------------------
// 1. Semaphores
// ---------------------------------------------------------------------------

// live_kernel_handles counts dispatcher objects in the handle table until they are closed.
void test_live_kernel_handle_counts() {
    const KernelHandleCounts before = live_kernel_handles();
    const Handle a = CreateSemaphoreW(nullptr, 1, 3, nullptr);
    const Handle b = CreateSemaphoreW(nullptr, 0, 1, nullptr);
    CHECK(valid(a) && valid(b));
    CHECK(live_kernel_handles().dispatcher == before.dispatcher + 2);
    CHECK(CloseHandle(a) && CloseHandle(b));
    CHECK(live_kernel_handles().dispatcher == before.dispatcher);
}

void test_semaphores() {
    // Parameter validation.
    CHECK(CreateSemaphoreW(nullptr, 2, 1, nullptr) == kNullHandle);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(CreateSemaphoreW(nullptr, 0, 0, nullptr) == kNullHandle);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(pg6_win32_create_semaphore_a(nullptr, -1, 4, nullptr) == kNullHandle);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);

    // Counting, maximum and previous-count reporting.
    {
        const Handle sem = CreateSemaphoreW(nullptr, 1, 3, nullptr);
        CHECK(valid(sem));
        CHECK(GetLastError() == ERROR_SUCCESS);
        CHECK(WaitForSingleObject(sem, 0) == WAIT_OBJECT_0);
        CHECK(WaitForSingleObject(sem, 0) == WAIT_TIMEOUT);

        int32_t prev = -7;
        CHECK(ReleaseSemaphore(sem, 2, &prev));
        CHECK(prev == 0);
        prev = -7;
        CHECK(!ReleaseSemaphore(sem, 2, &prev));
        CHECK(GetLastError() == ERROR_TOO_MANY_POSTS);
        CHECK(prev == -7);
        CHECK(pg6_win32_release_semaphore(sem, 1, &prev) == 1);
        CHECK(prev == 2);
        CHECK(!ReleaseSemaphore(sem, 1, nullptr));
        CHECK(GetLastError() == ERROR_TOO_MANY_POSTS);
        CHECK(!ReleaseSemaphore(sem, 0, nullptr));
        CHECK(GetLastError() == ERROR_INVALID_PARAMETER);

        for (int i = 0; i < 3; ++i) {
            CHECK(WaitForSingleObject(sem, 0) == WAIT_OBJECT_0);
        }
        CHECK(pg6_win32_wait_for_single_object_ex(sem, 0, 1) == WAIT_TIMEOUT);
        CHECK(CloseHandle(sem));
    }

    // Producer / consumers: every released count is consumed exactly once.
    {
        constexpr int kConsumers = 4;
        constexpr int kItems = 1000;
        const Handle sem = CreateSemaphoreA(nullptr, 0, kItems, nullptr);
        CHECK(valid(sem));

        std::atomic<int> consumed{0};
        std::atomic<int> wait_errors{0};
        std::vector<std::thread> consumers;
        for (int c = 0; c < kConsumers; ++c) {
            consumers.emplace_back([&]() {
                for (int i = 0; i < kItems / kConsumers; ++i) {
                    if (WaitForSingleObject(sem, kLongWait) != WAIT_OBJECT_0) {
                        wait_errors.fetch_add(1);
                        return;
                    }
                    consumed.fetch_add(1);
                }
            });
        }
        for (int i = 0; i < kItems; ++i) {
            CHECK(ReleaseSemaphore(sem, 1, nullptr));
        }
        for (auto& t : consumers) {
            t.join();
        }
        CHECK(wait_errors.load() == 0);
        CHECK(consumed.load() == kItems);
        CHECK(WaitForSingleObject(sem, 0) == WAIT_TIMEOUT);
        CHECK(CloseHandle(sem));
    }

    // Named semaphores share one object; the name namespace is shared with events.
    {
        const Handle a = CreateSemaphoreA(nullptr, 0, 5, "pg6_sync_test_sem");
        CHECK(valid(a));
        CHECK(GetLastError() == ERROR_SUCCESS);
        const Handle b = pg6_win32_create_semaphore_w(nullptr, 3, 5, u"pg6_sync_test_sem");
        CHECK(valid(b) && b != a);
        CHECK(GetLastError() == ERROR_ALREADY_EXISTS);
        CHECK(WaitForSingleObject(a, 0) == WAIT_TIMEOUT);  // initial count of the alias is ignored
        CHECK(ReleaseSemaphore(b, 1, nullptr));
        CHECK(WaitForSingleObject(a, 0) == WAIT_OBJECT_0);

        CHECK(CreateEventA(nullptr, false, false, "pg6_sync_test_sem") == kNullHandle);
        CHECK(GetLastError() == ERROR_INVALID_HANDLE);

        // Wrong-type operations are rejected.
        CHECK(!SetEvent(a));
        CHECK(GetLastError() == ERROR_INVALID_HANDLE);
        CHECK(!ReleaseMutex(a));
        CHECK(GetLastError() == ERROR_INVALID_HANDLE);

        CHECK(CloseHandle(a));
        CHECK(CloseHandle(b));

        // Once every handle is closed the name can be reused by another object type.
        const Handle ev = CreateEventA(nullptr, false, false, "pg6_sync_test_sem");
        CHECK(valid(ev));
        CHECK(GetLastError() == ERROR_SUCCESS);
        CHECK(!ReleaseSemaphore(ev, 1, nullptr));
        CHECK(GetLastError() == ERROR_INVALID_HANDLE);
        CHECK(CloseHandle(ev));
    }
}

// ---------------------------------------------------------------------------
// 2. Mutexes: recursion, ownership, contention, abandonment
// ---------------------------------------------------------------------------

uint32_t lock_and_exit_routine(void* param) {
    const Handle mutex = *static_cast<const Handle*>(param);
    return WaitForSingleObject(mutex, kLongWait) == WAIT_OBJECT_0 ? 7u : 99u;
}

void test_mutexes() {
    // Recursion and ownership.
    {
        const Handle m = CreateMutexW(nullptr, true, nullptr);
        CHECK(valid(m));
        CHECK(WaitForSingleObject(m, 0) == WAIT_OBJECT_0);
        CHECK(WaitForSingleObject(m, 0) == WAIT_OBJECT_0);  // recursion depth 3

        std::atomic<uint32_t> other_wait{0};
        std::atomic<bool> other_release{true};
        std::atomic<uint32_t> other_error{0};
        std::thread probe([&]() {
            other_wait.store(WaitForSingleObject(m, 0));
            other_release.store(ReleaseMutex(m));
            other_error.store(GetLastError());
        });
        probe.join();
        CHECK(other_wait.load() == WAIT_TIMEOUT);
        CHECK(!other_release.load());
        CHECK(other_error.load() == ERROR_NOT_OWNER);

        CHECK(ReleaseMutex(m));
        CHECK(ReleaseMutex(m));
        CHECK(pg6_win32_release_mutex(m) == 1);
        CHECK(!ReleaseMutex(m));
        CHECK(GetLastError() == ERROR_NOT_OWNER);

        std::thread taker([&]() {
            other_wait.store(WaitForSingleObject(m, 0));
            other_release.store(ReleaseMutex(m));
        });
        taker.join();
        CHECK(other_wait.load() == WAIT_OBJECT_0);
        CHECK(other_release.load());
        CHECK(CloseHandle(m));
    }

    // Contention on a shared counter.
    {
        const Handle m = pg6_win32_create_mutex_a(nullptr, 0, nullptr);
        CHECK(valid(m));
        constexpr int kThreads = 4;
        constexpr int kIterations = 2000;
        int counter = 0;
        std::atomic<int> errors{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&]() {
                for (int i = 0; i < kIterations; ++i) {
                    if (WaitForSingleObject(m, kLongWait) != WAIT_OBJECT_0) {
                        errors.fetch_add(1);
                        return;
                    }
                    ++counter;
                    if (!ReleaseMutex(m)) {
                        errors.fetch_add(1);
                    }
                }
            });
        }
        for (auto& t : threads) {
            t.join();
        }
        CHECK(errors.load() == 0);
        CHECK(counter == kThreads * kIterations);
        CHECK(CloseHandle(m));
    }

    // Abandonment by a CreateThread thread: observable as soon as its handle is signaled.
    {
        Handle m = CreateMutexA(nullptr, false, nullptr);
        CHECK(valid(m));
        const Handle th = CreateThread(nullptr, 0, lock_and_exit_routine, &m, 0, nullptr);
        CHECK(valid(th));
        CHECK(WaitForSingleObject(th, kLongWait) == WAIT_OBJECT_0);
        uint32_t code = 0;
        CHECK(GetExitCodeThread(th, &code));
        CHECK(code == 7u);

        CHECK(WaitForSingleObject(m, 0) == WAIT_ABANDONED_0);
        CHECK(ReleaseMutex(m));
        CHECK(WaitForSingleObject(m, 0) == WAIT_OBJECT_0);  // abandonment is reported once
        CHECK(ReleaseMutex(m));
        CHECK(CloseHandle(th));
        CHECK(CloseHandle(m));
    }

    // Abandonment by a host thread (thread-exit path), reported through wait-any.
    {
        const Handle ev = CreateEventA(nullptr, true, false, nullptr);
        const Handle m = CreateMutexA(nullptr, false, nullptr);
        std::atomic<uint32_t> got{0};
        std::thread owner([&]() { got.store(WaitForSingleObject(m, 0)); });
        owner.join();
        CHECK(got.load() == WAIT_OBJECT_0);

        const Handle set[2] = {ev, m};
        CHECK(WaitForMultipleObjects(2, set, false, 0) == WAIT_ABANDONED_0 + 1);
        CHECK(ReleaseMutex(m));
        CHECK(CloseHandle(ev));
        CHECK(CloseHandle(m));
    }

    // Opening an existing named mutex ignores bInitialOwner.
    {
        const Handle m = CreateMutexA(nullptr, false, "pg6_sync_test_mutex");
        CHECK(valid(m));
        std::atomic<uint32_t> open_error{0};
        std::atomic<bool> open_ok{false};
        std::thread opener([&]() {
            const Handle alias = CreateMutexW(nullptr, true, u"pg6_sync_test_mutex");
            open_error.store(GetLastError());
            open_ok.store(valid(alias) && CloseHandle(alias));
        });
        opener.join();
        CHECK(open_ok.load());
        CHECK(open_error.load() == ERROR_ALREADY_EXISTS);
        CHECK(WaitForSingleObject(m, 0) == WAIT_OBJECT_0);  // neither owned nor abandoned
        CHECK(ReleaseMutex(m));
        CHECK(CloseHandle(m));
    }
}

// ---------------------------------------------------------------------------
// 3. Events on the shared dispatcher & timeouts
// ---------------------------------------------------------------------------

void test_events_and_timeouts() {
    // Auto-reset: each SetEvent releases exactly one waiter.
    {
        constexpr int kWaiters = 4;
        const Handle ev = CreateEventW(nullptr, false, false, nullptr);
        const Handle done = CreateSemaphoreA(nullptr, 0, kWaiters, nullptr);
        std::atomic<int> woken{0};
        std::atomic<int> errors{0};
        std::vector<std::thread> waiters;
        for (int i = 0; i < kWaiters; ++i) {
            waiters.emplace_back([&]() {
                if (WaitForSingleObject(ev, kLongWait) != WAIT_OBJECT_0) {
                    errors.fetch_add(1);
                }
                woken.fetch_add(1);
                ReleaseSemaphore(done, 1, nullptr);
            });
        }
        for (int round = 1; round <= kWaiters; ++round) {
            CHECK(SetEvent(ev));
            CHECK(WaitForSingleObject(done, kLongWait) == WAIT_OBJECT_0);
            if (round < kWaiters) {
                CHECK(WaitForSingleObject(done, kNegativeWait) == WAIT_TIMEOUT);
            }
            CHECK(woken.load() == round);
        }
        for (auto& t : waiters) {
            t.join();
        }
        CHECK(errors.load() == 0);
        CHECK(WaitForSingleObject(ev, 0) == WAIT_TIMEOUT);
        CHECK(CloseHandle(ev));
        CHECK(CloseHandle(done));
    }

    // Manual-reset: wakes every waiter, stays signaled until ResetEvent.
    {
        constexpr int kWaiters = 3;
        const Handle ev = CreateEventA(nullptr, true, false, nullptr);
        std::atomic<int> woken{0};
        std::vector<std::thread> waiters;
        for (int i = 0; i < kWaiters; ++i) {
            waiters.emplace_back([&]() {
                if (WaitForSingleObject(ev, kLongWait) == WAIT_OBJECT_0) {
                    woken.fetch_add(1);
                }
            });
        }
        CHECK(SetEvent(ev));
        for (auto& t : waiters) {
            t.join();
        }
        CHECK(woken.load() == kWaiters);
        CHECK(WaitForSingleObject(ev, 0) == WAIT_OBJECT_0);
        CHECK(ResetEvent(ev));
        CHECK(WaitForSingleObject(ev, 0) == WAIT_TIMEOUT);
        CHECK(CloseHandle(ev));
    }

    // Finite timeouts use the monotonic clock and never return early.
    {
        const Handle ev = CreateEventA(nullptr, false, false, nullptr);
        const auto start = std::chrono::steady_clock::now();
        CHECK(WaitForSingleObject(ev, 50) == WAIT_TIMEOUT);
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
        CHECK(elapsed >= 50);
        CHECK(elapsed < 3000);

        const Handle set[1] = {ev};
        const auto start2 = std::chrono::steady_clock::now();
        CHECK(WaitForMultipleObjectsEx(1, set, true, 30, true) == WAIT_TIMEOUT);
        CHECK(std::chrono::steady_clock::now() - start2 >= std::chrono::milliseconds(30));
        CHECK(CloseHandle(ev));
    }
}

// ---------------------------------------------------------------------------
// 4. WaitForMultipleObjects
// ---------------------------------------------------------------------------

uint32_t count_and_return_routine(void* param) {
    auto* counter = static_cast<std::atomic<uint32_t>*>(param);
    return counter->fetch_add(1) + 100u;
}

void test_wait_multiple() {
    const Handle e0 = CreateEventA(nullptr, true, false, nullptr);
    const Handle e1 = CreateEventA(nullptr, true, false, nullptr);
    const Handle sem = CreateSemaphoreA(nullptr, 0, 10, nullptr);
    CHECK(valid(e0) && valid(e1) && valid(sem));

    // Parameter and handle validation.
    {
        Handle set[MAXIMUM_WAIT_OBJECTS + 1];
        for (auto& h : set) {
            h = e0;
        }
        CHECK(WaitForMultipleObjects(0, set, false, 0) == WAIT_FAILED);
        CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
        CHECK(WaitForMultipleObjects(MAXIMUM_WAIT_OBJECTS + 1, set, false, 0) == WAIT_FAILED);
        CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
        CHECK(WaitForMultipleObjects(1, nullptr, false, 0) == WAIT_FAILED);
        CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
        // Duplicates are fine for wait-any, rejected for wait-all.
        CHECK(WaitForMultipleObjects(MAXIMUM_WAIT_OBJECTS, set, false, 0) == WAIT_TIMEOUT);
        CHECK(WaitForMultipleObjects(2, set, true, 0) == WAIT_FAILED);
        CHECK(GetLastError() == ERROR_INVALID_PARAMETER);

        const Handle closed = CreateEventA(nullptr, false, false, nullptr);
        CHECK(CloseHandle(closed));
        const Handle with_bad[3] = {e0, closed, e1};
        CHECK(WaitForMultipleObjects(3, with_bad, false, 0) == WAIT_FAILED);
        CHECK(GetLastError() == ERROR_INVALID_HANDLE);
    }

    // Wait-any: lowest signaled index wins; consumes only that object.
    {
        const Handle set[3] = {e0, e1, sem};
        CHECK(WaitForMultipleObjects(3, set, false, 0) == WAIT_TIMEOUT);
        CHECK(SetEvent(e1));
        CHECK(WaitForMultipleObjects(3, set, false, 0) == WAIT_OBJECT_0 + 1);
        CHECK(ResetEvent(e1));
        CHECK(ReleaseSemaphore(sem, 1, nullptr));
        CHECK(pg6_win32_wait_for_multiple_objects(3, set, 0, 0) == WAIT_OBJECT_0 + 2);
        CHECK(WaitForMultipleObjects(3, set, false, 0) == WAIT_TIMEOUT);
        CHECK(SetEvent(e0));
        CHECK(SetEvent(e1));
        CHECK(WaitForMultipleObjects(3, set, false, 0) == WAIT_OBJECT_0);
        CHECK(ResetEvent(e0));
        CHECK(ResetEvent(e1));
    }

    // Wait-all never acquires a subset.
    {
        const Handle a = CreateEventA(nullptr, false, false, nullptr);
        const Handle b = CreateEventA(nullptr, false, false, nullptr);
        const Handle set[2] = {a, b};
        CHECK(SetEvent(a));
        CHECK(WaitForMultipleObjects(2, set, true, 0) == WAIT_TIMEOUT);
        CHECK(WaitForMultipleObjects(2, set, true, kNegativeWait) == WAIT_TIMEOUT);
        CHECK(WaitForSingleObject(a, 0) == WAIT_OBJECT_0);  // still signaled: not consumed
        CHECK(SetEvent(a));
        CHECK(SetEvent(b));
        CHECK(pg6_win32_wait_for_multiple_objects_ex(2, set, 1, 0, 0) == WAIT_OBJECT_0);
        CHECK(WaitForMultipleObjects(2, set, false, 0) == WAIT_TIMEOUT);  // both consumed
        CHECK(CloseHandle(a));
        CHECK(CloseHandle(b));
    }

    // Wait-all across a semaphore and a mutex held by another thread.
    {
        const Handle s1 = CreateSemaphoreA(nullptr, 1, 1, nullptr);
        const Handle m = CreateMutexA(nullptr, false, nullptr);
        const Handle held = CreateEventA(nullptr, true, false, nullptr);
        const Handle release = CreateEventA(nullptr, true, false, nullptr);
        std::atomic<bool> owner_ok{true};
        std::thread owner([&]() {
            if (WaitForSingleObject(m, kLongWait) != WAIT_OBJECT_0) {
                owner_ok.store(false);
            }
            SetEvent(held);
            if (WaitForSingleObject(release, kLongWait) != WAIT_OBJECT_0 || !ReleaseMutex(m)) {
                owner_ok.store(false);
            }
        });
        CHECK(WaitForSingleObject(held, kLongWait) == WAIT_OBJECT_0);

        const Handle set[2] = {s1, m};
        CHECK(WaitForMultipleObjects(2, set, true, kNegativeWait) == WAIT_TIMEOUT);
        // Semaphore was not decremented by the failed wait-all: it is still at its maximum.
        CHECK(!ReleaseSemaphore(s1, 1, nullptr));
        CHECK(GetLastError() == ERROR_TOO_MANY_POSTS);

        CHECK(SetEvent(release));
        CHECK(WaitForMultipleObjects(2, set, true, kLongWait) == WAIT_OBJECT_0);
        owner.join();
        CHECK(owner_ok.load());
        CHECK(WaitForSingleObject(s1, 0) == WAIT_TIMEOUT);
        CHECK(ReleaseMutex(m));
        for (Handle h : {s1, m, held, release}) {
            CHECK(CloseHandle(h));
        }
    }

    // A blocked wait-all is released only once every object is signaled.
    {
        const Handle x = CreateEventA(nullptr, false, false, nullptr);
        const Handle y = CreateEventA(nullptr, false, false, nullptr);
        const Handle done = CreateEventA(nullptr, true, false, nullptr);
        std::atomic<uint32_t> result{WAIT_FAILED};
        std::thread waiter([&]() {
            const Handle set[2] = {x, y};
            result.store(WaitForMultipleObjects(2, set, true, kLongWait));
            SetEvent(done);
        });
        CHECK(SetEvent(x));
        CHECK(WaitForSingleObject(done, kNegativeWait) == WAIT_TIMEOUT);
        CHECK(SetEvent(y));
        CHECK(WaitForSingleObject(done, kLongWait) == WAIT_OBJECT_0);
        waiter.join();
        CHECK(result.load() == WAIT_OBJECT_0);
        const Handle set[2] = {x, y};
        CHECK(WaitForMultipleObjects(2, set, false, 0) == WAIT_TIMEOUT);
        for (Handle h : {x, y, done}) {
            CHECK(CloseHandle(h));
        }
    }

    // Thread handles in a wait-all set.
    {
        constexpr int kThreads = 6;
        std::atomic<uint32_t> counter{0};
        Handle threads[kThreads];
        for (auto& h : threads) {
            h = CreateThread(nullptr, 0, count_and_return_routine, &counter, 0, nullptr);
            CHECK(valid(h));
        }
        CHECK(WaitForMultipleObjects(kThreads, threads, true, kLongWait) == WAIT_OBJECT_0);
        CHECK(counter.load() == kThreads);
        std::set<uint32_t> codes;
        for (Handle h : threads) {
            uint32_t code = 0;
            CHECK(GetExitCodeThread(h, &code));
            codes.insert(code);
            CHECK(CloseHandle(h));
        }
        CHECK(codes.size() == static_cast<size_t>(kThreads));
        CHECK(*codes.begin() == 100u);
    }

    for (Handle h : {e0, e1, sem}) {
        CHECK(CloseHandle(h));
    }
}

// ---------------------------------------------------------------------------
// 5. Condition variables
// ---------------------------------------------------------------------------

void test_condition_variables() {
    // Timeout: returns FALSE / ERROR_TIMEOUT with the lock re-acquired.
    {
        ConditionVariable cv{};
        InitializeConditionVariable(&cv);
        SrwLock srw{};
        InitializeSRWLock(&srw);

        AcquireSRWLockExclusive(&srw);
        CHECK(!SleepConditionVariableSRW(&cv, &srw, 20, 0));
        CHECK(GetLastError() == ERROR_TIMEOUT);
        std::atomic<bool> other_got_lock{true};
        std::thread probe([&]() { other_got_lock.store(TryAcquireSRWLockExclusive(&srw)); });
        probe.join();
        CHECK(!other_got_lock.load());
        CHECK(pg6_win32_sleep_condition_variable_srw(&cv, &srw, 0, 0) == 0);
        CHECK(GetLastError() == ERROR_TIMEOUT);
        ReleaseSRWLockExclusive(&srw);

        CHECK(!SleepConditionVariableSRW(nullptr, &srw, 0, 0));
        CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
        CHECK(!SleepConditionVariableSRW(&cv, &srw, 0, 0x2u));
        CHECK(GetLastError() == ERROR_INVALID_PARAMETER);

        // Waking with no waiters is a no-op and does not leave a pending signal.
        WakeConditionVariable(&cv);
        pg6_win32_wake_all_condition_variable(&cv);
        AcquireSRWLockExclusive(&srw);
        CHECK(!SleepConditionVariableSRW(&cv, &srw, 0, 0));
        ReleaseSRWLockExclusive(&srw);
        CHECK(cv.reserved == 0);  // guest storage is never written
    }

    // WakeConditionVariable releases exactly one waiter; WakeAll releases the rest.
    {
        constexpr int kWaiters = 4;
        ConditionVariable cv{};
        SrwLock srw{};
        int waiting = 0;  // guarded by srw
        std::atomic<int> returned{0};
        std::atomic<int> errors{0};
        const Handle done = CreateSemaphoreA(nullptr, 0, kWaiters, nullptr);

        std::vector<std::thread> waiters;
        for (int i = 0; i < kWaiters; ++i) {
            waiters.emplace_back([&]() {
                AcquireSRWLockExclusive(&srw);
                ++waiting;
                if (!SleepConditionVariableSRW(&cv, &srw, INFINITE_TIMEOUT, 0)) {
                    errors.fetch_add(1);
                }
                returned.fetch_add(1);
                ReleaseSRWLockExclusive(&srw);
                ReleaseSemaphore(done, 1, nullptr);
            });
        }

        // Every waiter increments `waiting` and queues itself before releasing the lock.
        const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (true) {
            AcquireSRWLockExclusive(&srw);
            const int n = waiting;
            ReleaseSRWLockExclusive(&srw);
            if (n == kWaiters || std::chrono::steady_clock::now() > give_up) {
                break;
            }
            std::this_thread::yield();
        }

        pg6_win32_wake_condition_variable(&cv);
        CHECK(WaitForSingleObject(done, kLongWait) == WAIT_OBJECT_0);
        CHECK(WaitForSingleObject(done, kNegativeWait) == WAIT_TIMEOUT);
        CHECK(returned.load() == 1);

        WakeAllConditionVariable(&cv);
        for (int i = 1; i < kWaiters; ++i) {
            CHECK(WaitForSingleObject(done, kLongWait) == WAIT_OBJECT_0);
        }
        for (auto& t : waiters) {
            t.join();
        }
        CHECK(errors.load() == 0);
        CHECK(returned.load() == kWaiters);
        CHECK(CloseHandle(done));
    }

    // Shared-mode sleepers re-acquire the SRW lock in shared mode.
    {
        constexpr int kReaders = 3;
        ConditionVariable cv{};
        SrwLock srw{};
        bool go = false;  // guarded by srw
        std::atomic<int> resumed{0};
        std::atomic<int> errors{0};
        std::vector<std::thread> readers;
        for (int i = 0; i < kReaders; ++i) {
            readers.emplace_back([&]() {
                AcquireSRWLockShared(&srw);
                while (!go) {
                    if (!SleepConditionVariableSRW(&cv, &srw, kLongWait,
                                                   CONDITION_VARIABLE_LOCKMODE_SHARED)) {
                        errors.fetch_add(1);
                        break;
                    }
                }
                // Holding the lock shared: another shared acquire succeeds, exclusive fails.
                if (TryAcquireSRWLockExclusive(&srw)) {
                    errors.fetch_add(1);
                }
                resumed.fetch_add(1);
                ReleaseSRWLockShared(&srw);
            });
        }
        AcquireSRWLockExclusive(&srw);
        go = true;
        ReleaseSRWLockExclusive(&srw);
        WakeAllConditionVariable(&cv);
        for (auto& t : readers) {
            t.join();
        }
        CHECK(errors.load() == 0);
        CHECK(resumed.load() == kReaders);
    }

    // Bounded producer / consumer queue on an SRW lock with two condition variables.
    {
        constexpr int kProducers = 2;
        constexpr int kConsumers = 2;
        constexpr int kPerProducer = 2000;
        constexpr size_t kCapacity = 8;
        ConditionVariable not_full{};
        ConditionVariable not_empty{};
        SrwLock srw{};
        std::deque<int> queue;
        int produced_done = 0;
        long long consumed_sum = 0;
        int consumed_count = 0;

        std::vector<std::thread> threads;
        for (int p = 0; p < kProducers; ++p) {
            threads.emplace_back([&]() {
                for (int i = 1; i <= kPerProducer; ++i) {
                    AcquireSRWLockExclusive(&srw);
                    while (queue.size() >= kCapacity) {
                        SleepConditionVariableSRW(&not_full, &srw, INFINITE_TIMEOUT, 0);
                    }
                    queue.push_back(i);
                    ReleaseSRWLockExclusive(&srw);
                    WakeConditionVariable(&not_empty);
                }
                AcquireSRWLockExclusive(&srw);
                ++produced_done;
                ReleaseSRWLockExclusive(&srw);
                WakeAllConditionVariable(&not_empty);
            });
        }
        for (int c = 0; c < kConsumers; ++c) {
            threads.emplace_back([&]() {
                while (true) {
                    AcquireSRWLockExclusive(&srw);
                    while (queue.empty() && produced_done < kProducers) {
                        SleepConditionVariableSRW(&not_empty, &srw, INFINITE_TIMEOUT, 0);
                    }
                    if (queue.empty()) {
                        ReleaseSRWLockExclusive(&srw);
                        return;
                    }
                    consumed_sum += queue.front();
                    ++consumed_count;
                    queue.pop_front();
                    ReleaseSRWLockExclusive(&srw);
                    WakeConditionVariable(&not_full);
                }
            });
        }
        for (auto& t : threads) {
            t.join();
        }
        constexpr long long kExpectedSum =
            static_cast<long long>(kProducers) * kPerProducer * (kPerProducer + 1) / 2;
        CHECK(consumed_count == kProducers * kPerProducer);
        CHECK(consumed_sum == kExpectedSum);
    }

    // Critical-section variant.
    {
        ConditionVariable cv{};
        CriticalSection cs{};
        InitializeCriticalSection(&cs);
        std::deque<int> queue;
        constexpr int kItems = 2000;
        long long sum = 0;

        std::thread consumer([&]() {
            for (int received = 0; received < kItems; ++received) {
                EnterCriticalSection(&cs);
                while (queue.empty()) {
                    SleepConditionVariableCS(&cv, &cs, INFINITE_TIMEOUT);
                }
                sum += queue.front();
                queue.pop_front();
                LeaveCriticalSection(&cs);
            }
        });
        for (int i = 1; i <= kItems; ++i) {
            EnterCriticalSection(&cs);
            queue.push_back(i);
            WakeConditionVariable(&cv);  // waking while holding the lock is also valid
            LeaveCriticalSection(&cs);
        }
        consumer.join();
        CHECK(sum == static_cast<long long>(kItems) * (kItems + 1) / 2);

        EnterCriticalSection(&cs);
        CHECK(pg6_win32_sleep_condition_variable_cs(&cv, &cs, 10) == 0);
        CHECK(GetLastError() == ERROR_TIMEOUT);
        CHECK(TryEnterCriticalSection(&cs));  // re-entered by the sleeper
        LeaveCriticalSection(&cs);
        LeaveCriticalSection(&cs);
        DeleteCriticalSection(&cs);

        CHECK(!SleepConditionVariableCS(&cv, &cs, 0));  // section not entered
        CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    }
}

// ---------------------------------------------------------------------------
// 6. Threads
// ---------------------------------------------------------------------------

struct ThreadProbe {
    std::atomic<uint32_t> observed_id{0};
    std::atomic<uint64_t> affinity_seen{0};
    std::atomic<int> ran{0};
    Handle gate = kNullHandle;
    Handle done = kNullHandle;
};

uint32_t probe_routine(void* param) {
    auto* probe = static_cast<ThreadProbe*>(param);
    probe->observed_id.store(GetCurrentThreadId());
    probe->affinity_seen.store(SetThreadAffinityMask(GetCurrentThread(), 0x4));
    probe->ran.fetch_add(1);
    return 42;
}

uint32_t gated_routine(void* param) {
    auto* probe = static_cast<ThreadProbe*>(param);
    const uint32_t r = WaitForSingleObject(probe->gate, kLongWait);
    probe->ran.fetch_add(1);
    SetEvent(probe->done);
    return r;
}

struct ParkProbeThread {
    Handle event = kNullHandle;
    uint32_t timeout_ms = 0;
    bool sleep = false;  // Sleep(timeout_ms) instead of waiting on `event`
};

uint32_t park_probe_routine(void* parameter) {
    auto* t = static_cast<ParkProbeThread*>(parameter);
    if (t->sleep) {
        pg6_win32_sleep(t->timeout_ms);
    } else {
        WaitForSingleObject(t->event, t->timeout_ms);
    }
    return 0;
}

bool wait_for_parkable(uint32_t expected) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kLongWait);
    while (parkable_guest_thread_count() != expected) {
        if (std::chrono::steady_clock::now() > deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

// PG6_PARK_PROBE: CreateThread threads in a wait with a timeout >= the threshold (or INFINITE)
// count as parkable; shorter waits, host threads and a disabled probe do not.
void test_park_probe() {
    CHECK(park_probe_min_timeout_ms() == 0);
    const Handle gate = CreateEventA(nullptr, true, false, nullptr);
    CHECK(valid(gate));

    // Off: an INFINITE waiter is not counted.
    ParkProbeThread off{gate, INFINITE_TIMEOUT, false};
    const Handle off_thread = CreateThread(nullptr, 0, park_probe_routine, &off, 0, nullptr);
    std::this_thread::sleep_for(std::chrono::milliseconds(kNegativeWait));
    CHECK(parkable_guest_thread_count() == 0);
    CHECK(SetEvent(gate));
    CHECK(WaitForSingleObject(off_thread, kLongWait) == WAIT_OBJECT_0);
    CHECK(CloseHandle(off_thread));
    CHECK(ResetEvent(gate));

    set_park_probe_min_timeout_ms(100);
    CHECK(park_probe_min_timeout_ms() == 100);
    ParkProbeThread infinite{gate, INFINITE_TIMEOUT, false};
    ParkProbeThread long_timed{gate, kLongWait, false};
    ParkProbeThread short_timed{gate, 99, false};
    ParkProbeThread sleeper{kNullHandle, 400, true};
    const Handle a = CreateThread(nullptr, 0, park_probe_routine, &infinite, 0, nullptr);
    const Handle b = CreateThread(nullptr, 0, park_probe_routine, &long_timed, 0, nullptr);
    const Handle c = CreateThread(nullptr, 0, park_probe_routine, &short_timed, 0, nullptr);
    const Handle d = CreateThread(nullptr, 0, park_probe_routine, &sleeper, 0, nullptr);
    CHECK(valid(a) && valid(b) && valid(c) && valid(d));
    CHECK(wait_for_parkable(3));  // infinite + long_timed + sleeper; short_timed is below 100 ms
    CHECK(WaitForSingleObject(gate, kNegativeWait) == WAIT_TIMEOUT);  // a host-thread wait: not counted
    CHECK(parkable_guest_thread_count() == 3);
    CHECK(WaitForSingleObject(d, kLongWait) == WAIT_OBJECT_0);
    CHECK(WaitForSingleObject(c, kLongWait) == WAIT_OBJECT_0);
    CHECK(parkable_guest_thread_count() == 2);
    CHECK(long_blocked_guest_thread_count(0) == 2);
    CHECK(long_blocked_guest_thread_count(60'000) == 0);
    CHECK(SetEvent(gate));
    CHECK(WaitForSingleObject(a, kLongWait) == WAIT_OBJECT_0);
    CHECK(WaitForSingleObject(b, kLongWait) == WAIT_OBJECT_0);
    CHECK(parkable_guest_thread_count() == 0);
    CHECK(long_blocked_guest_thread_count(0) == 0);
    for (const Handle h : {a, b, c, d, gate}) {
        CHECK(CloseHandle(h));
    }
    set_park_probe_min_timeout_ms(0);
}

void test_threads() {
    CHECK(CreateThread(nullptr, 0, nullptr, nullptr, 0, nullptr) == kNullHandle);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);

    const uint32_t main_id = GetCurrentThreadId();
    CHECK(main_id != 0 && (main_id % 4) == 0);
    CHECK(pg6_win32_get_current_thread_id() == main_id);
    CHECK(pg6_win32_get_current_thread() == kCurrentThreadPseudoHandle);
    CHECK(GetCurrentThread() == kCurrentThreadPseudoHandle);

    // Basic thread: id reporting, exit code, waitable handle.
    {
        ThreadProbe probe;
        uint32_t tid = 0;
        const Handle th = pg6_win32_create_thread(nullptr, 64 * 1024, probe_routine, &probe, 0, &tid);
        CHECK(valid(th));
        CHECK(tid != 0 && (tid % 4) == 0 && tid != main_id);
        CHECK(WaitForSingleObject(th, kLongWait) == WAIT_OBJECT_0);
        CHECK(probe.observed_id.load() == tid);
        CHECK(probe.affinity_seen.load() == get_process_affinity_mask());
        uint32_t code = 0;
        CHECK(pg6_win32_get_exit_code_thread(th, &code) == 1);
        CHECK(code == 42u);
        CHECK(!GetExitCodeThread(th, nullptr));
        CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
        CHECK(CloseHandle(th));
    }

    // CREATE_SUSPENDED: nothing runs until ResumeThread; affinity set from outside is visible inside.
    {
        ThreadProbe probe;
        const Handle th = CreateThread(nullptr, 0, probe_routine, &probe, CREATE_SUSPENDED, nullptr);
        CHECK(valid(th));
        CHECK(WaitForSingleObject(th, kNegativeWait) == WAIT_TIMEOUT);
        uint32_t code = 0;
        CHECK(GetExitCodeThread(th, &code));
        CHECK(code == STILL_ACTIVE);
        CHECK(probe.ran.load() == 0);

        CHECK(SetThreadAffinityMask(th, 0x2) == get_process_affinity_mask());
        CHECK(pg6_win32_resume_thread(th) == 1u);
        CHECK(WaitForSingleObject(th, kLongWait) == WAIT_OBJECT_0);
        CHECK(probe.ran.load() == 1);
        CHECK(probe.affinity_seen.load() == 0x2u);
        CHECK(SetThreadAffinityMask(th, 0x1) == 0x4u);  // value the thread set for itself
        CHECK(ResumeThread(th) == 0u);
        CHECK(CloseHandle(th));
    }

    // Closing the handle does not stop the thread.
    {
        ThreadProbe probe;
        probe.gate = CreateEventA(nullptr, true, false, nullptr);
        probe.done = CreateEventA(nullptr, true, false, nullptr);
        const Handle th = CreateThread(nullptr, 0, gated_routine, &probe, 0, nullptr);
        CHECK(valid(th));
        CHECK(CloseHandle(th));
        CHECK(WaitForSingleObject(th, 0) == WAIT_FAILED);
        CHECK(SetEvent(probe.gate));
        CHECK(WaitForSingleObject(probe.done, kLongWait) == WAIT_OBJECT_0);
        CHECK(probe.ran.load() == 1);
        CHECK(CloseHandle(probe.gate));
        CHECK(CloseHandle(probe.done));
    }

    // Affinity validation for the current thread.
    {
        const uint64_t process_mask = get_process_affinity_mask();
        CHECK(process_mask == kDefaultProcessAffinityMask);
        CHECK(SetThreadAffinityMask(GetCurrentThread(), 0x1) == process_mask);
        CHECK(pg6_win32_set_thread_affinity_mask(GetCurrentThread(), 0x3) == 0x1u);
        CHECK(SetThreadAffinityMask(GetCurrentThread(), 0) == 0);
        CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
        CHECK(SetThreadAffinityMask(GetCurrentThread(), uint64_t{1} << 40) == 0);
        CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
        CHECK(SetThreadAffinityMask(0x7777777, 0x1) == 0);
        CHECK(GetLastError() == ERROR_INVALID_HANDLE);

        CHECK(!set_process_affinity_mask(0));
        CHECK(set_process_affinity_mask(0xFF));
        CHECK(SetThreadAffinityMask(GetCurrentThread(), 0x100) == 0);
        CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
        CHECK(set_process_affinity_mask(kDefaultProcessAffinityMask));
        CHECK(SetThreadAffinityMask(GetCurrentThread(), process_mask) == 0x3u);

        // Per-thread state: other threads still see the default.
        std::atomic<uint64_t> other_prev{0};
        std::thread other([&]() {
            other_prev.store(SetThreadAffinityMask(GetCurrentThread(), 0x8));
        });
        other.join();
        CHECK(other_prev.load() == process_mask);
    }

    // Thread ids are unique and stable per thread.
    {
        constexpr int kThreads = 8;
        std::vector<std::atomic<uint32_t>> ids(kThreads);
        std::atomic<int> unstable{0};
        std::vector<std::thread> threads;
        for (int i = 0; i < kThreads; ++i) {
            threads.emplace_back([&, i]() {
                const uint32_t id = GetCurrentThreadId();
                ids[static_cast<size_t>(i)].store(id);
                if (GetCurrentThreadId() != id) {
                    unstable.fetch_add(1);
                }
            });
        }
        for (auto& t : threads) {
            t.join();
        }
        std::set<uint32_t> unique{main_id};
        for (auto& id : ids) {
            CHECK(id.load() != 0);
            unique.insert(id.load());
        }
        CHECK(unique.size() == static_cast<size_t>(kThreads + 1));
        CHECK(unstable.load() == 0);
        CHECK(GetCurrentThreadId() == main_id);
    }

    // Invalid handles and wrong object types.
    {
        CHECK(ResumeThread(0x7777777) == RESUME_THREAD_FAILED);
        CHECK(GetLastError() == ERROR_INVALID_HANDLE);
        const Handle ev = CreateEventA(nullptr, false, false, nullptr);
        uint32_t code = 0;
        CHECK(!GetExitCodeThread(ev, &code));
        CHECK(GetLastError() == ERROR_INVALID_HANDLE);
        CHECK(SetThreadAffinityMask(ev, 0x1) == 0);
        CHECK(GetLastError() == ERROR_INVALID_HANDLE);
        CHECK(CloseHandle(ev));
    }
}

// ---------------------------------------------------------------------------
// 7. Thread pool
// ---------------------------------------------------------------------------

struct PoolProbe {
    Pg6TpWork* expected_work = nullptr;
    std::atomic<int> count{0};
    std::atomic<int> concurrent{0};
    std::atomic<int> max_concurrent{0};
    std::atomic<int> wrong_args{0};
    std::mutex ids_mutex;
    std::set<uint32_t> thread_ids;
    Handle gate = kNullHandle;
    Handle started = kNullHandle;
    Handle done = kNullHandle;
};

void counting_work(Pg6TpCallbackInstance* instance, void* context, Pg6TpWork* work) {
    auto* probe = static_cast<PoolProbe*>(context);
    if (instance == nullptr || work != probe->expected_work) {
        probe->wrong_args.fetch_add(1);
    }
    const int now = probe->concurrent.fetch_add(1) + 1;
    int seen = probe->max_concurrent.load();
    while (now > seen && !probe->max_concurrent.compare_exchange_weak(seen, now)) {
    }
    {
        std::lock_guard<std::mutex> lock(probe->ids_mutex);
        probe->thread_ids.insert(GetCurrentThreadId());
    }
    std::this_thread::yield();
    probe->concurrent.fetch_sub(1);
    probe->count.fetch_add(1);
}

void blocking_work(Pg6TpCallbackInstance*, void* context, Pg6TpWork*) {
    auto* probe = static_cast<PoolProbe*>(context);
    SetEvent(probe->started);
    WaitForSingleObject(probe->gate, kLongWait);
}

void signaling_work(Pg6TpCallbackInstance*, void* context, Pg6TpWork*) {
    auto* probe = static_cast<PoolProbe*>(context);
    probe->count.fetch_add(1);
    ReleaseSemaphore(probe->done, 1, nullptr);
}

void simple_callback(Pg6TpCallbackInstance* instance, void* context) {
    auto* probe = static_cast<PoolProbe*>(context);
    if (instance == nullptr) {
        probe->wrong_args.fetch_add(1);
    }
    probe->count.fetch_add(1);
    if (probe->done != kNullHandle) {
        ReleaseSemaphore(probe->done, 1, nullptr);
    }
}

void test_thread_pool() {
    CHECK(thread_pool_max_threads() == kDefaultThreadPoolThreads);
    CHECK(!set_thread_pool_max_threads(0));
    CHECK(!set_thread_pool_max_threads(kMaxThreadPoolThreads + 1));
    shutdown_thread_pool();
    CHECK(set_thread_pool_max_threads(3));
    CHECK(thread_pool_max_threads() == 3);

    CHECK(CreateThreadpoolWork(nullptr, nullptr, nullptr) == nullptr);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(!TrySubmitThreadpoolCallback(nullptr, nullptr, nullptr));
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);

    // N submissions of one work object run N times on at most 3 workers.
    {
        PoolProbe probe;
        Pg6TpWork* work = pg6_win32_create_threadpool_work(counting_work, &probe, nullptr);
        CHECK(work != nullptr);
        probe.expected_work = work;
        constexpr int kSubmissions = 200;
        for (int i = 0; i < kSubmissions; ++i) {
            pg6_win32_submit_threadpool_work(work);
        }
        pg6_win32_wait_for_threadpool_work_callbacks(work, 0);
        CHECK(probe.count.load() == kSubmissions);
        CHECK(probe.wrong_args.load() == 0);
        CHECK(probe.max_concurrent.load() >= 1 && probe.max_concurrent.load() <= 3);
        CHECK(!probe.thread_ids.empty() && probe.thread_ids.size() <= 3);
        CHECK(probe.thread_ids.count(GetCurrentThreadId()) == 0);

        // Waiting on an idle work object returns immediately.
        WaitForThreadpoolWorkCallbacks(work, false);
        pg6_win32_close_threadpool_work(work);
    }

    // Cancel pending callbacks queued behind a busy single worker.
    shutdown_thread_pool();
    CHECK(set_thread_pool_max_threads(1));
    {
        PoolProbe blocker_probe;
        blocker_probe.gate = CreateEventA(nullptr, true, false, nullptr);
        blocker_probe.started = CreateEventA(nullptr, true, false, nullptr);
        PoolProbe counted;

        Pg6TpWork* blocker = CreateThreadpoolWork(blocking_work, &blocker_probe, nullptr);
        Pg6TpWork* work = CreateThreadpoolWork(counting_work, &counted, nullptr);
        counted.expected_work = work;
        SubmitThreadpoolWork(blocker);
        CHECK(WaitForSingleObject(blocker_probe.started, kLongWait) == WAIT_OBJECT_0);
        for (int i = 0; i < 5; ++i) {
            SubmitThreadpoolWork(work);
        }
        WaitForThreadpoolWorkCallbacks(work, true);  // nothing of `work` is running yet
        CHECK(counted.count.load() == 0);

        CHECK(SetEvent(blocker_probe.gate));
        WaitForThreadpoolWorkCallbacks(blocker, false);
        SubmitThreadpoolWork(work);
        WaitForThreadpoolWorkCallbacks(work, false);
        CHECK(counted.count.load() == 1);  // canceled callbacks never ran

        CloseThreadpoolWork(blocker);
        CloseThreadpoolWork(work);
        CHECK(CloseHandle(blocker_probe.gate));
        CHECK(CloseHandle(blocker_probe.started));
    }
    shutdown_thread_pool();
    CHECK(set_thread_pool_max_threads(kDefaultThreadPoolThreads));

    // Closing a work object with outstanding callbacks lets them finish.
    {
        constexpr int kSubmissions = 10;
        PoolProbe probe;
        probe.done = CreateSemaphoreA(nullptr, 0, kSubmissions, nullptr);
        Pg6TpWork* work = CreateThreadpoolWork(signaling_work, &probe, nullptr);
        for (int i = 0; i < kSubmissions; ++i) {
            SubmitThreadpoolWork(work);
        }
        CloseThreadpoolWork(work);
        for (int i = 0; i < kSubmissions; ++i) {
            CHECK(WaitForSingleObject(probe.done, kLongWait) == WAIT_OBJECT_0);
        }
        CHECK(probe.count.load() == kSubmissions);
        CHECK(CloseHandle(probe.done));
    }

    // TrySubmitThreadpoolCallback.
    {
        constexpr int kCallbacks = 50;
        PoolProbe probe;
        probe.done = CreateSemaphoreA(nullptr, 0, kCallbacks, nullptr);
        for (int i = 0; i < kCallbacks; ++i) {
            CHECK(pg6_win32_try_submit_threadpool_callback(simple_callback, &probe, nullptr) == 1);
        }
        for (int i = 0; i < kCallbacks; ++i) {
            CHECK(WaitForSingleObject(probe.done, kLongWait) == WAIT_OBJECT_0);
        }
        CHECK(probe.count.load() == kCallbacks);
        CHECK(probe.wrong_args.load() == 0);
        CHECK(CloseHandle(probe.done));
    }

    // Shutdown drains queued callbacks before joining the workers.
    {
        PoolProbe probe;
        for (int i = 0; i < 20; ++i) {
            CHECK(TrySubmitThreadpoolCallback(simple_callback, &probe, nullptr));
        }
        shutdown_thread_pool();
        CHECK(probe.count.load() == 20);
    }

    // 100+ concurrent work + simple callbacks strictly reuse at most 2 bounded workers,
    // and CREATE_SUSPENDED threads defer host OS thread spawning until ResumeThread.
    {
        shutdown_thread_pool();
        CHECK(set_thread_pool_max_threads(2));

        // 19 never-resumed suspended threads closed cleanly + 1 resumed and verified.
        ThreadProbe resumed_probe;
        Handle to_resume = kNullHandle;
        for (int i = 0; i < 20; ++i) {
            const Handle th = CreateThread(nullptr, 0, probe_routine, &resumed_probe, CREATE_SUSPENDED, nullptr);
            CHECK(valid(th));
            if (i == 19) {
                to_resume = th;
            } else {
                CHECK(CloseHandle(th));
            }
        }
        CHECK(resumed_probe.ran.load() == 0);
        CHECK(ResumeThread(to_resume) == 1u);
        CHECK(WaitForSingleObject(to_resume, kLongWait) == WAIT_OBJECT_0);
        CHECK(resumed_probe.ran.load() == 1);
        CHECK(CloseHandle(to_resume));

        // 120 work items + 120 simple callbacks on a 2-worker pool.
        constexpr int kBurst = 120;
        PoolProbe work_probe;
        Pg6TpWork* work = CreateThreadpoolWork(counting_work, &work_probe, nullptr);
        CHECK(work != nullptr);
        work_probe.expected_work = work;
        PoolProbe simple_probe;
        simple_probe.done = CreateSemaphoreA(nullptr, 0, kBurst, nullptr);
        for (int i = 0; i < kBurst; ++i) {
            CHECK(SubmitThreadpoolWork(work));
            CHECK(TrySubmitThreadpoolCallback(simple_callback, &simple_probe, nullptr));
        }
        WaitForThreadpoolWorkCallbacks(work, false);
        for (int i = 0; i < kBurst; ++i) {
            CHECK(WaitForSingleObject(simple_probe.done, kLongWait) == WAIT_OBJECT_0);
        }
        CHECK(work_probe.count.load() == kBurst);
        CHECK(simple_probe.count.load() == kBurst);
        CHECK(!work_probe.thread_ids.empty() && work_probe.thread_ids.size() <= 2);
        CloseThreadpoolWork(work);
        CHECK(CloseHandle(simple_probe.done));
        shutdown_thread_pool();
        CHECK(set_thread_pool_max_threads(kDefaultThreadPoolThreads));
    }
}

// ---------------------------------------------------------------------------
// 8. Handle error paths shared with os/win32_kernel
// ---------------------------------------------------------------------------

void test_handle_errors() {
    CHECK(WaitForSingleObject(kNullHandle, 0) == WAIT_FAILED);
    CHECK(GetLastError() == ERROR_INVALID_HANDLE);
    CHECK(WaitForSingleObjectEx(INVALID_HANDLE_VALUE, 0, false) == WAIT_FAILED);
    CHECK(GetLastError() == ERROR_INVALID_HANDLE);

    const Handle sem = CreateSemaphoreA(nullptr, 0, 1, nullptr);
    const Handle m = CreateMutexA(nullptr, false, nullptr);
    CHECK(CloseHandle(sem));
    CHECK(!CloseHandle(sem));
    CHECK(GetLastError() == ERROR_INVALID_HANDLE);
    CHECK(!ReleaseSemaphore(sem, 1, nullptr));
    CHECK(GetLastError() == ERROR_INVALID_HANDLE);
    CHECK(WaitForSingleObject(sem, 0) == WAIT_FAILED);
    CHECK(!ResetEvent(m));
    CHECK(GetLastError() == ERROR_INVALID_HANDLE);
    CHECK(pg6_win32_close_handle(m) == 1);
    CHECK(!ReleaseMutex(m));
    CHECK(GetLastError() == ERROR_INVALID_HANDLE);
}

// Microbench (printed, loose bounds only): uncontended lock fast paths and an auto-reset event
// ping-pong between two threads. Guest worker threads (Bink decode, render) hammer these.
template <typename F>
double ns_per_op(int iterations, F&& body) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) {
        body();
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    return std::chrono::duration<double, std::nano>(elapsed).count() / iterations;
}

void test_sync_microbench() {
    constexpr int kIters = 200000;

    CriticalSection cs{};
    InitializeCriticalSection(&cs);
    const double cs_ns = ns_per_op(kIters, [&]() {
        EnterCriticalSection(&cs);
        LeaveCriticalSection(&cs);
    });
    CHECK(cs.recursion_count == 0 && cs.owning_thread == 0);
    DeleteCriticalSection(&cs);

    SrwLock srw{};
    InitializeSRWLock(&srw);
    const double srw_ns = ns_per_op(kIters, [&]() {
        AcquireSRWLockExclusive(&srw);
        ReleaseSRWLockExclusive(&srw);
    });
    const double srw_shared_ns = ns_per_op(kIters, [&]() {
        AcquireSRWLockShared(&srw);
        ReleaseSRWLockShared(&srw);
    });

    // Ping-pong: each round trip is two SetEvent -> WaitForSingleObject wakeups.
    constexpr int kRounds = 5000;
    const Handle ping = CreateEventW(nullptr, false, false, nullptr);
    const Handle pong = CreateEventW(nullptr, false, false, nullptr);
    std::thread partner([&]() {
        for (int i = 0; i < kRounds; ++i) {
            CHECK(WaitForSingleObject(ping, kLongWait) == WAIT_OBJECT_0);
            CHECK(SetEvent(pong));
        }
    });
    const double rt_ns = ns_per_op(kRounds, [&]() {
        CHECK(SetEvent(ping));
        CHECK(WaitForSingleObject(pong, kLongWait) == WAIT_OBJECT_0);
    });
    partner.join();
    CloseHandle(ping);
    CloseHandle(pong);

    std::printf("sync microbench: CS enter+leave %.1f ns, SRW excl %.1f ns, SRW shared %.1f ns, "
                "event ping-pong round trip %.0f ns\n",
                cs_ns, srw_ns, srw_shared_ns, rt_ns);
    // Generous sanity bounds (CI machines are noisy): an uncontended pair must stay sub-microsecond.
    CHECK(cs_ns < 1000.0);
    CHECK(srw_ns < 1000.0);
}

// Contention microbench (printed only): independent ping-pong pairs running at once, which a single
// process-wide dispatcher lock serialises, plus many producers/consumers on one shared semaphore.
void test_sync_contention_microbench() {
    constexpr int kPairs = 4;
    constexpr int kRounds = 5000;
    std::vector<Handle> pings(kPairs);
    std::vector<Handle> pongs(kPairs);
    for (int p = 0; p < kPairs; ++p) {
        pings[p] = CreateEventW(nullptr, false, false, nullptr);
        pongs[p] = CreateEventW(nullptr, false, false, nullptr);
    }
    std::vector<std::thread> threads;
    const auto pairs_start = std::chrono::steady_clock::now();
    for (int p = 0; p < kPairs; ++p) {
        threads.emplace_back([&, p]() {
            for (int i = 0; i < kRounds; ++i) {
                CHECK(WaitForSingleObject(pings[p], kLongWait) == WAIT_OBJECT_0);
                CHECK(SetEvent(pongs[p]));
            }
        });
        threads.emplace_back([&, p]() {
            for (int i = 0; i < kRounds; ++i) {
                CHECK(SetEvent(pings[p]));
                CHECK(WaitForSingleObject(pongs[p], kLongWait) == WAIT_OBJECT_0);
            }
        });
    }
    for (auto& t : threads) {
        t.join();
    }
    const double pairs_ns =
        std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - pairs_start).count() /
        (static_cast<double>(kPairs) * kRounds);
    threads.clear();
    for (int p = 0; p < kPairs; ++p) {
        CloseHandle(pings[p]);
        CloseHandle(pongs[p]);
    }

    // Shared semaphore: producers release one unit at a time, consumers take them (and also poll a
    // per-consumer event via wait-any so the multi-object path is exercised under contention).
    constexpr int kWorkers = 4;
    constexpr int kItems = 20000;
    const Handle sem = CreateSemaphoreW(nullptr, 0, kWorkers * kItems, nullptr);
    std::atomic<int> consumed{0};
    const auto sem_start = std::chrono::steady_clock::now();
    for (int w = 0; w < kWorkers; ++w) {
        threads.emplace_back([&]() {
            for (int i = 0; i < kItems; ++i) {
                CHECK(ReleaseSemaphore(sem, 1, nullptr));
            }
        });
        threads.emplace_back([&]() {
            const Handle idle = CreateEventW(nullptr, true, false, nullptr);
            const Handle set[2] = {idle, sem};
            for (int i = 0; i < kItems; ++i) {
                CHECK(WaitForMultipleObjects(2, set, false, kLongWait) == WAIT_OBJECT_0 + 1);
                consumed.fetch_add(1, std::memory_order_relaxed);
            }
            CloseHandle(idle);
        });
    }
    for (auto& t : threads) {
        t.join();
    }
    const double sem_ns =
        std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - sem_start).count() /
        (static_cast<double>(kWorkers) * kItems);
    CHECK(consumed.load() == kWorkers * kItems);
    CHECK(WaitForSingleObject(sem, 0) == WAIT_TIMEOUT);
    CloseHandle(sem);

    std::printf("sync contention microbench: %d concurrent event ping-pong pairs %.0f ns/round trip, "
                "%d+%d semaphore producers/consumers %.0f ns/item\n",
                kPairs, pairs_ns, kWorkers, kWorkers, sem_ns);
}

// Wait-all vs. wait-any contention on the same objects: every unit released must be taken exactly
// once, and a wait-all must take both semaphores atomically (never one without the other).
void test_wait_all_any_stress() {
    constexpr int kRounds = 3000;
    const Handle a = CreateSemaphoreW(nullptr, 0, 1 << 20, nullptr);
    const Handle b = CreateSemaphoreW(nullptr, 0, 1 << 20, nullptr);
    std::atomic<int> taken_a{0};
    std::atomic<int> taken_b{0};
    std::atomic<bool> stop{false};
    std::vector<std::thread> threads;
    for (int w = 0; w < 2; ++w) {
        threads.emplace_back([&]() {  // wait-all consumer
            const Handle set[2] = {a, b};
            while (!stop.load()) {
                const uint32_t r = WaitForMultipleObjects(2, set, true, 1);
                if (r == WAIT_OBJECT_0) {
                    taken_a.fetch_add(1);
                    taken_b.fetch_add(1);
                } else {
                    CHECK(r == WAIT_TIMEOUT);
                }
            }
        });
        threads.emplace_back([&]() {  // wait-any consumer
            const Handle set[2] = {b, a};
            while (!stop.load()) {
                const uint32_t r = WaitForMultipleObjects(2, set, false, 1);
                if (r == WAIT_OBJECT_0) {
                    taken_b.fetch_add(1);
                } else if (r == WAIT_OBJECT_0 + 1) {
                    taken_a.fetch_add(1);
                } else {
                    CHECK(r == WAIT_TIMEOUT);
                }
            }
        });
    }
    for (int i = 0; i < kRounds; ++i) {
        CHECK(ReleaseSemaphore(a, 1, nullptr));
        CHECK(ReleaseSemaphore(b, 1, nullptr));
    }
    // Drain: consumers keep running until every unit is gone.
    const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while ((taken_a.load() < kRounds || taken_b.load() < kRounds) &&
           std::chrono::steady_clock::now() < give_up) {
        std::this_thread::yield();
    }
    stop.store(true);
    for (auto& t : threads) {
        t.join();
    }
    CHECK(taken_a.load() == kRounds);
    CHECK(taken_b.load() == kRounds);
    CHECK(WaitForSingleObject(a, 0) == WAIT_TIMEOUT);
    CHECK(WaitForSingleObject(b, 0) == WAIT_TIMEOUT);
    CloseHandle(a);
    CloseHandle(b);
}

}  // namespace

// Critical sections live in guest memory the runtime must not interpret: uninitialized bytes,
// re-initialization after Delete, and zero-initialized sections entered without an init call.
void test_critical_section_guest_storage() {
    alignas(8) unsigned char storage[40];
    auto* cs = reinterpret_cast<CriticalSection*>(storage);

    // Garbage that looks like a pointer must not be dereferenced or freed.
    std::memset(storage, 0xCD, sizeof(storage));
    InitializeCriticalSection(cs);
    CHECK(cs->lock_count == -1 && cs->recursion_count == 0 && cs->owning_thread == 0);
    CHECK(cs->debug_info == ~uint64_t{0});
    EnterCriticalSection(cs);
    EnterCriticalSection(cs);
    CHECK(cs->recursion_count == 2 && cs->owning_thread != 0);
    LeaveCriticalSection(cs);
    CHECK(cs->recursion_count == 1 && cs->owning_thread != 0);
    LeaveCriticalSection(cs);
    CHECK(cs->recursion_count == 0 && cs->owning_thread == 0);
    DeleteCriticalSection(cs);

    // Delete, then Initialize again (also over garbage), via the spin-count variant.
    std::memset(storage, 0xAB, sizeof(storage));
    CHECK(pg6_win32_initialize_critical_section_and_spin_count(cs, 4000) == 1);
    CHECK(cs->spin_count == 4000 && cs->recursion_count == 0);
    CHECK(TryEnterCriticalSection(cs));
    LeaveCriticalSection(cs);
    DeleteCriticalSection(cs);
    InitializeCriticalSection(cs);
    EnterCriticalSection(cs);
    LeaveCriticalSection(cs);
    DeleteCriticalSection(cs);

    // A statically zero-initialized section entered without Initialize works and excludes.
    std::memset(storage, 0, sizeof(storage));
    std::atomic<int> inside{0};
    std::atomic<int> overlaps{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&]() {
            for (int i = 0; i < 500; ++i) {
                EnterCriticalSection(cs);
                if (inside.fetch_add(1) != 0) {
                    overlaps.fetch_add(1);
                }
                inside.fetch_sub(1);
                LeaveCriticalSection(cs);
            }
        });
    }
    for (auto& t : threads) {
        t.join();
    }
    CHECK(overlaps.load() == 0);
    CHECK(cs->recursion_count == 0 && cs->owning_thread == 0);
    DeleteCriticalSection(cs);

    // Leaving a section that was never entered or initialized reports an error, no crash.
    std::memset(storage, 0x11, sizeof(storage));
    SetLastError(0);
    LeaveCriticalSection(cs);
    CHECK(GetLastError() == ERROR_INVALID_HANDLE);
}

// PG6_EVENT_TRACE: only the listed handles are traced, and a traced line asks the boot's hook for
// the guest caller. The environment is read once, on the first traced call, so main sets it first.
std::atomic<int> g_trace_caller_calls{0};

uint64_t fake_guest_caller() {
    g_trace_caller_calls.fetch_add(1);
    return 0x140001234u;
}

void test_event_trace_selection() {
    CHECK(event_trace_enabled(0x7ffff001u));
    CHECK(event_trace_enabled(0x7ffff002u));
    CHECK(!event_trace_enabled(0x7ffff003u));
    set_event_trace_caller(&fake_guest_caller);
    event_trace_note("test", 0x7ffff003u, "untraced");
    CHECK(g_trace_caller_calls.load() == 0);
    event_trace_note("test", 0x7ffff001u, "traced");
    CHECK(g_trace_caller_calls.load() == 1);
    set_event_trace_caller(nullptr);
}

// ---------------------------------------------------------------------------
// 9. O47: Single-object fast paths, reusable waiter blocks & CV wake fast path
// ---------------------------------------------------------------------------

void test_single_object_fast_paths_and_reusable_wait_block() {
    // Immediate signaled wait & zero-timeout poll across events, semaphores, mutexes, and
    // count == 1 WaitForMultipleObjects (both wait-any and wait-all).
    {
        const Handle manual = CreateEventA(nullptr, true, false, nullptr);
        const Handle auto_ev = CreateEventA(nullptr, false, true, nullptr);
        const Handle sem = CreateSemaphoreA(nullptr, 3, 3, nullptr);
        const Handle mtx = CreateMutexA(nullptr, false, nullptr);
        CHECK(valid(manual) && valid(auto_ev) && valid(sem) && valid(mtx));

        // Zero-timeout polls on unsignaled vs signaled objects.
        CHECK(WaitForSingleObject(manual, 0) == WAIT_TIMEOUT);
        CHECK(WaitForSingleObjectEx(manual, 0, true) == WAIT_TIMEOUT);
        CHECK(WaitForMultipleObjects(1, &manual, false, 0) == WAIT_TIMEOUT);
        CHECK(WaitForMultipleObjects(1, &manual, true, 0) == WAIT_TIMEOUT);

        CHECK(SetEvent(manual));
        CHECK(WaitForSingleObject(manual, 0) == WAIT_OBJECT_0);
        CHECK(WaitForSingleObject(manual, INFINITE_TIMEOUT) == WAIT_OBJECT_0);
        CHECK(WaitForSingleObjectEx(manual, 100, false) == WAIT_OBJECT_0);
        CHECK(WaitForMultipleObjects(1, &manual, false, 0) == WAIT_OBJECT_0);
        CHECK(WaitForMultipleObjects(1, &manual, true, 100) == WAIT_OBJECT_0);

        // Auto-reset event: first immediate wait consumes, second polls WAIT_TIMEOUT.
        CHECK(WaitForSingleObject(auto_ev, INFINITE_TIMEOUT) == WAIT_OBJECT_0);
        CHECK(WaitForSingleObject(auto_ev, 0) == WAIT_TIMEOUT);

        // Semaphore: drains count immediately, then polls WAIT_TIMEOUT.
        CHECK(WaitForSingleObject(sem, 0) == WAIT_OBJECT_0);
        CHECK(WaitForSingleObjectEx(sem, 10, true) == WAIT_OBJECT_0);
        CHECK(WaitForMultipleObjects(1, &sem, false, INFINITE_TIMEOUT) == WAIT_OBJECT_0);
        CHECK(WaitForSingleObject(sem, 0) == WAIT_TIMEOUT);

        // Mutex: immediate acquire + recursive acquire + release.
        CHECK(WaitForSingleObject(mtx, 0) == WAIT_OBJECT_0);
        CHECK(WaitForSingleObject(mtx, 0) == WAIT_OBJECT_0);
        CHECK(ReleaseMutex(mtx));
        CHECK(ReleaseMutex(mtx));
        CHECK(!ReleaseMutex(mtx));
        CHECK(GetLastError() == ERROR_NOT_OWNER);

        // Invalid handle on single-object paths.
        const Handle bad = kNullHandle;
        CHECK(WaitForSingleObject(bad, 0) == WAIT_FAILED);
        CHECK(GetLastError() == ERROR_INVALID_HANDLE);
        CHECK(WaitForMultipleObjects(1, &bad, true, 0) == WAIT_FAILED);
        CHECK(GetLastError() == ERROR_INVALID_HANDLE);

        // Abandoned mutex: blocking single-object handoff reports WAIT_ABANDONED_0.
        const Handle m_abandoned = CreateMutexA(nullptr, false, nullptr);
        const Handle locked = CreateEventA(nullptr, true, false, nullptr);
        const Handle let_exit = CreateEventA(nullptr, true, false, nullptr);
        std::thread holder([&]() {
            if (WaitForSingleObject(m_abandoned, kLongWait) == WAIT_OBJECT_0) {
                SetEvent(locked);
                WaitForSingleObject(let_exit, kLongWait);
            }
        });
        CHECK(WaitForSingleObject(locked, kLongWait) == WAIT_OBJECT_0);
        std::thread releaser([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            SetEvent(let_exit);
        });
        CHECK(WaitForSingleObject(m_abandoned, kLongWait) == WAIT_ABANDONED_0);
        CHECK(ReleaseMutex(m_abandoned));
        holder.join();
        releaser.join();

        for (Handle h : {manual, auto_ev, sem, mtx, m_abandoned, locked, let_exit}) {
            CHECK(CloseHandle(h));
        }
    }

    // Reusable thread_local WaitBlock across repeated blocking waits, timeouts, handoffs,
    // wait-any, wait-all, events, semaphores, and mutexes on the same thread.
    {
        constexpr int kRounds = 40;
        const Handle ev = CreateEventA(nullptr, false, false, nullptr);
        const Handle ev_idle = CreateEventA(nullptr, true, false, nullptr);
        const Handle sem = CreateSemaphoreA(nullptr, 0, kRounds, nullptr);
        const Handle mtx = CreateMutexA(nullptr, false, nullptr);
        const Handle all_a = CreateEventA(nullptr, false, false, nullptr);
        const Handle all_b = CreateEventA(nullptr, false, false, nullptr);
        const Handle step_ready = CreateSemaphoreA(nullptr, 0, kRounds * 6, nullptr);

        std::atomic<int> worker_errors{0};
        std::thread worker([&]() {
            const Handle any_set[2] = {ev_idle, sem};
            const Handle all_set[2] = {all_a, all_b};
            for (int r = 0; r < kRounds; ++r) {
                // 1. Single-object blocking wait on auto-reset event.
                ReleaseSemaphore(step_ready, 1, nullptr);
                if (WaitForSingleObject(ev, kLongWait) != WAIT_OBJECT_0) {
                    worker_errors.fetch_add(1);
                    return;
                }
                // 2. Short-timeout single-object wait (exercises kTimedOut -> reset).
                if (WaitForSingleObject(ev_idle, 1) != WAIT_TIMEOUT) {
                    worker_errors.fetch_add(1);
                    return;
                }
                // 3. Single-object blocking wait on semaphore.
                ReleaseSemaphore(step_ready, 1, nullptr);
                if (WaitForSingleObject(sem, kLongWait) != WAIT_OBJECT_0) {
                    worker_errors.fetch_add(1);
                    return;
                }
                // 4. Single-object blocking wait on mutex + ownership verification via ReleaseMutex.
                ReleaseSemaphore(step_ready, 1, nullptr);
                if (WaitForSingleObject(mtx, kLongWait) != WAIT_OBJECT_0 || !ReleaseMutex(mtx)) {
                    worker_errors.fetch_add(1);
                    return;
                }
                // 5. Multi-object wait-any blocking wait.
                ReleaseSemaphore(step_ready, 1, nullptr);
                if (WaitForMultipleObjects(2, any_set, false, kLongWait) != WAIT_OBJECT_0 + 1) {
                    worker_errors.fetch_add(1);
                    return;
                }
                // 6. Multi-object wait-any short timeout + immediate poll.
                if (WaitForMultipleObjects(2, any_set, false, 0) != WAIT_TIMEOUT ||
                    WaitForMultipleObjects(2, any_set, false, 1) != WAIT_TIMEOUT) {
                    worker_errors.fetch_add(1);
                    return;
                }
                // 7. Multi-object wait-all blocking wait (switches wait_all true -> false next round).
                ReleaseSemaphore(step_ready, 1, nullptr);
                if (WaitForMultipleObjects(2, all_set, true, kLongWait) != WAIT_OBJECT_0) {
                    worker_errors.fetch_add(1);
                    return;
                }
            }
        });

        for (int r = 0; r < kRounds; ++r) {
            CHECK(WaitForSingleObject(step_ready, kLongWait) == WAIT_OBJECT_0);
            CHECK(SetEvent(ev));

            CHECK(WaitForSingleObject(step_ready, kLongWait) == WAIT_OBJECT_0);
            CHECK(ReleaseSemaphore(sem, 1, nullptr));

            // Hold mutex briefly before handing off to worker.
            CHECK(WaitForSingleObject(mtx, kLongWait) == WAIT_OBJECT_0);
            CHECK(WaitForSingleObject(step_ready, kLongWait) == WAIT_OBJECT_0);
            std::this_thread::yield();
            CHECK(ReleaseMutex(mtx));

            CHECK(WaitForSingleObject(step_ready, kLongWait) == WAIT_OBJECT_0);
            CHECK(ReleaseSemaphore(sem, 1, nullptr));

            CHECK(WaitForSingleObject(step_ready, kLongWait) == WAIT_OBJECT_0);
            CHECK(SetEvent(all_a));
            CHECK(SetEvent(all_b));
        }

        worker.join();
        CHECK(worker_errors.load() == 0);
        for (Handle h : {ev, ev_idle, sem, mtx, all_a, all_b, step_ready}) {
            CHECK(CloseHandle(h));
        }
    }
}

void test_wait_timeout_and_handoff_stress() {
    // Multi-thread stress mixing WaitForSingleObject, WaitForMultipleObjects (wait-any & wait-all),
    // zero/short timeouts, and concurrent handoffs: every semaphore unit must be acquired once.
    {
        constexpr int kTokensPerSem = 3000;
        const Handle s0 = CreateSemaphoreA(nullptr, 0, kTokensPerSem, nullptr);
        const Handle s1 = CreateSemaphoreA(nullptr, 0, kTokensPerSem, nullptr);
        const Handle idle = CreateEventA(nullptr, true, false, nullptr);
        std::atomic<int> taken0{0};
        std::atomic<int> taken1{0};
        std::atomic<int> errors{0};
        std::atomic<bool> stop{false};

        std::vector<std::thread> workers;
        // 2 single-object waiters with rotating timeouts (0, 1, 2 ms).
        for (int w = 0; w < 2; ++w) {
            workers.emplace_back([&, w]() {
                const Handle target = (w == 0) ? s0 : s1;
                std::atomic<int>& counter = (w == 0) ? taken0 : taken1;
                uint32_t iter = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    const uint32_t timeout = iter++ % 3u;
                    const uint32_t r = WaitForSingleObject(target, timeout);
                    if (r == WAIT_OBJECT_0) {
                        counter.fetch_add(1, std::memory_order_relaxed);
                    } else if (r != WAIT_TIMEOUT) {
                        errors.fetch_add(1);
                        return;
                    }
                }
            });
        }
        // 2 wait-any waiters racing short timeouts against handoffs.
        for (int w = 0; w < 2; ++w) {
            workers.emplace_back([&, w]() {
                const Handle set[3] = {idle, (w == 0) ? s0 : s1, (w == 0) ? s1 : s0};
                uint32_t iter = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    const uint32_t timeout = iter++ % 3u;
                    const uint32_t r = WaitForMultipleObjects(3, set, false, timeout);
                    if (r == WAIT_OBJECT_0 + 1) {
                        (w == 0 ? taken0 : taken1).fetch_add(1, std::memory_order_relaxed);
                    } else if (r == WAIT_OBJECT_0 + 2) {
                        (w == 0 ? taken1 : taken0).fetch_add(1, std::memory_order_relaxed);
                    } else if (r != WAIT_TIMEOUT) {
                        errors.fetch_add(1);
                        return;
                    }
                }
            });
        }
        // 2 wait-all waiters acquiring (s0, s1) atomically under short timeouts.
        for (int w = 0; w < 2; ++w) {
            workers.emplace_back([&]() {
                const Handle set[2] = {s0, s1};
                uint32_t iter = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    const uint32_t timeout = iter++ % 3u;
                    const uint32_t r = WaitForMultipleObjects(2, set, true, timeout);
                    if (r == WAIT_OBJECT_0) {
                        taken0.fetch_add(1, std::memory_order_relaxed);
                        taken1.fetch_add(1, std::memory_order_relaxed);
                    } else if (r != WAIT_TIMEOUT) {
                        errors.fetch_add(1);
                        return;
                    }
                }
            });
        }

        for (int i = 0; i < kTokensPerSem; ++i) {
            CHECK(ReleaseSemaphore(s0, 1, nullptr));
            CHECK(ReleaseSemaphore(s1, 1, nullptr));
            if ((i & 31) == 0) {
                std::this_thread::yield();
            }
        }

        const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while ((taken0.load() < kTokensPerSem || taken1.load() < kTokensPerSem) &&
               std::chrono::steady_clock::now() < give_up) {
            std::this_thread::yield();
        }
        stop.store(true, std::memory_order_relaxed);
        for (auto& t : workers) {
            t.join();
        }

        CHECK(errors.load() == 0);
        CHECK(taken0.load() == kTokensPerSem);
        CHECK(taken1.load() == kTokensPerSem);
        CHECK(WaitForSingleObject(s0, 0) == WAIT_TIMEOUT);
        CHECK(WaitForSingleObject(s1, 0) == WAIT_TIMEOUT);
        for (Handle h : {s0, s1, idle}) {
            CHECK(CloseHandle(h));
        }
    }

    // Mutex handoff under short-timeout contention across both single- and multi-object waits.
    {
        constexpr int kThreads = 4;
        constexpr int kAcquiresPerThread = 600;
        const Handle mtx = CreateMutexA(nullptr, false, nullptr);
        const Handle idle = CreateEventA(nullptr, true, false, nullptr);
        int shared_counter = 0;
        std::atomic<int> errors{0};

        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&, t]() {
                const Handle set[2] = {idle, mtx};
                for (int acquired = 0; acquired < kAcquiresPerThread;) {
                    const uint32_t timeout = static_cast<uint32_t>((acquired + t) % 2);
                    uint32_t r = WAIT_FAILED;
                    if (((acquired + t) & 1) == 0) {
                        r = WaitForSingleObject(mtx, timeout);
                        if (r == WAIT_OBJECT_0) {
                            ++shared_counter;
                            if (!ReleaseMutex(mtx)) {
                                errors.fetch_add(1);
                                return;
                            }
                            ++acquired;
                        } else if (r != WAIT_TIMEOUT) {
                            errors.fetch_add(1);
                            return;
                        }
                    } else {
                        r = WaitForMultipleObjects(2, set, false, timeout);
                        if (r == WAIT_OBJECT_0 + 1) {
                            ++shared_counter;
                            if (!ReleaseMutex(mtx)) {
                                errors.fetch_add(1);
                                return;
                            }
                            ++acquired;
                        } else if (r != WAIT_TIMEOUT) {
                            errors.fetch_add(1);
                            return;
                        }
                    }
                }
            });
        }
        for (auto& t : threads) {
            t.join();
        }
        CHECK(errors.load() == 0);
        CHECK(shared_counter == kThreads * kAcquiresPerThread);
        CHECK(CloseHandle(mtx));
        CHECK(CloseHandle(idle));
    }
}

void test_cv_fast_path_and_stress() {
    // Uncontended WakeConditionVariable / WakeAllConditionVariable fast path (zero waiters).
    {
        ConditionVariable cvs[4]{};
        for (auto& cv : cvs) {
            InitializeConditionVariable(&cv);
        }
        for (int i = 0; i < 10000; ++i) {
            WakeConditionVariable(&cvs[i & 3]);
            WakeAllConditionVariable(&cvs[(i + 1) & 3]);
        }
        SrwLock srw{};
        InitializeSRWLock(&srw);
        AcquireSRWLockExclusive(&srw);
        for (auto& cv : cvs) {
            CHECK(!SleepConditionVariableSRW(&cv, &srw, 0, 0));
            CHECK(GetLastError() == ERROR_TIMEOUT);
        }
        ReleaseSRWLockExclusive(&srw);
    }

    // High-contention multi-thread SRWLock producer-consumer stress (tiny capacity = 2 forces
    // rapid transitions between 0 and >0 waiters, verifying zero lost wakeups on both the
    // atomic waiter_count wake fast path and reusable thread_local CvWaiter).
    {
        constexpr int kProducers = 4;
        constexpr int kConsumers = 4;
        constexpr int kPerProducer = 3000;
        constexpr size_t kCapacity = 2;

        ConditionVariable not_full{};
        ConditionVariable not_empty{};
        SrwLock srw{};
        InitializeConditionVariable(&not_full);
        InitializeConditionVariable(&not_empty);
        InitializeSRWLock(&srw);

        std::deque<int> queue;
        int producers_done = 0;
        long long consumed_sum = 0;
        int consumed_count = 0;

        std::vector<std::thread> threads;
        for (int p = 0; p < kProducers; ++p) {
            threads.emplace_back([&, p]() {
                for (int i = 1; i <= kPerProducer; ++i) {
                    AcquireSRWLockExclusive(&srw);
                    while (queue.size() >= kCapacity) {
                        const uint32_t timeout = ((i + p) & 15) == 0 ? 1u : INFINITE_TIMEOUT;
                        SleepConditionVariableSRW(&not_full, &srw, timeout, 0);
                    }
                    queue.push_back(i);
                    const bool wake_under_lock = ((i + p) & 7) == 0;
                    if (wake_under_lock) {
                        WakeConditionVariable(&not_empty);
                    }
                    ReleaseSRWLockExclusive(&srw);
                    if (!wake_under_lock) {
                        if (((i + p) & 31) == 0) {
                            WakeAllConditionVariable(&not_empty);
                        } else {
                            WakeConditionVariable(&not_empty);
                        }
                    }
                }
                AcquireSRWLockExclusive(&srw);
                ++producers_done;
                ReleaseSRWLockExclusive(&srw);
                WakeAllConditionVariable(&not_empty);
            });
        }
        for (int c = 0; c < kConsumers; ++c) {
            threads.emplace_back([&, c]() {
                int iter = 0;
                for (;;) {
                    AcquireSRWLockExclusive(&srw);
                    while (queue.empty() && producers_done < kProducers) {
                        const uint32_t timeout = ((iter++ + c) & 15) == 0 ? 1u : INFINITE_TIMEOUT;
                        SleepConditionVariableSRW(&not_empty, &srw, timeout, 0);
                    }
                    if (queue.empty()) {
                        ReleaseSRWLockExclusive(&srw);
                        return;
                    }
                    consumed_sum += queue.front();
                    ++consumed_count;
                    queue.pop_front();
                    ReleaseSRWLockExclusive(&srw);
                    WakeConditionVariable(&not_full);
                }
            });
        }
        for (auto& t : threads) {
            t.join();
        }

        constexpr long long kExpectedSum =
            static_cast<long long>(kProducers) * kPerProducer * (kPerProducer + 1) / 2;
        CHECK(consumed_count == kProducers * kPerProducer);
        CHECK(consumed_sum == kExpectedSum);
    }

    // High-contention multi-thread CriticalSection producer-consumer stress (zero lost wakeups).
    {
        constexpr int kProducers = 3;
        constexpr int kConsumers = 3;
        constexpr int kPerProducer = 2500;
        constexpr size_t kCapacity = 2;

        ConditionVariable not_full{};
        ConditionVariable not_empty{};
        CriticalSection cs{};
        InitializeConditionVariable(&not_full);
        InitializeConditionVariable(&not_empty);
        InitializeCriticalSection(&cs);

        std::deque<int> queue;
        int producers_done = 0;
        long long consumed_sum = 0;
        int consumed_count = 0;

        std::vector<std::thread> threads;
        for (int p = 0; p < kProducers; ++p) {
            threads.emplace_back([&, p]() {
                for (int i = 1; i <= kPerProducer; ++i) {
                    EnterCriticalSection(&cs);
                    while (queue.size() >= kCapacity) {
                        const uint32_t timeout = ((i + p) & 15) == 0 ? 1u : INFINITE_TIMEOUT;
                        SleepConditionVariableCS(&not_full, &cs, timeout);
                    }
                    queue.push_back(i);
                    LeaveCriticalSection(&cs);
                    if (((i + p) & 31) == 0) {
                        WakeAllConditionVariable(&not_empty);
                    } else {
                        WakeConditionVariable(&not_empty);
                    }
                }
                EnterCriticalSection(&cs);
                ++producers_done;
                LeaveCriticalSection(&cs);
                WakeAllConditionVariable(&not_empty);
            });
        }
        for (int c = 0; c < kConsumers; ++c) {
            threads.emplace_back([&, c]() {
                int iter = 0;
                for (;;) {
                    EnterCriticalSection(&cs);
                    while (queue.empty() && producers_done < kProducers) {
                        const uint32_t timeout = ((iter++ + c) & 15) == 0 ? 1u : INFINITE_TIMEOUT;
                        SleepConditionVariableCS(&not_empty, &cs, timeout);
                    }
                    if (queue.empty()) {
                        LeaveCriticalSection(&cs);
                        return;
                    }
                    consumed_sum += queue.front();
                    ++consumed_count;
                    queue.pop_front();
                    LeaveCriticalSection(&cs);
                    WakeConditionVariable(&not_full);
                }
            });
        }
        for (auto& t : threads) {
            t.join();
        }
        DeleteCriticalSection(&cs);

        constexpr long long kExpectedSum =
            static_cast<long long>(kProducers) * kPerProducer * (kPerProducer + 1) / 2;
        CHECK(consumed_count == kProducers * kPerProducer);
        CHECK(consumed_sum == kExpectedSum);
    }
}

void test_cs_owning_thread_lock_count_and_recursive_cv() {
    CriticalSection cs{};
    InitializeCriticalSection(&cs);
    CHECK(cs.lock_count == -1);
    CHECK(cs.recursion_count == 0);
    CHECK(cs.owning_thread == 0);

    const uint32_t self_tid = GetCurrentThreadId();
    EnterCriticalSection(&cs);
    CHECK(cs.owning_thread == self_tid);
    CHECK(cs.recursion_count == 1);
    CHECK(cs.lock_count == 0);

    CHECK(TryEnterCriticalSection(&cs));
    CHECK(cs.owning_thread == self_tid);
    CHECK(cs.recursion_count == 2);
    CHECK(cs.lock_count == 1);

    // Recursive SleepConditionVariableCS must release ALL recursion levels while sleeping so a
    // producer thread can enter the CS and wake the waiter without deadlocking.
    ConditionVariable cv{};
    InitializeConditionVariable(&cv);
    bool ready = false;
    std::thread producer([&]() {
        EnterCriticalSection(&cs);
        CHECK(cs.owning_thread == GetCurrentThreadId());
        CHECK(cs.recursion_count == 1);
        CHECK(cs.lock_count == 0);
        ready = true;
        LeaveCriticalSection(&cs);
        WakeConditionVariable(&cv);
    });

    while (!ready) {
        CHECK(SleepConditionVariableCS(&cv, &cs, 5000));
    }
    CHECK(cs.owning_thread == self_tid);
    CHECK(cs.recursion_count == 2);
    CHECK(cs.lock_count == 1);
    producer.join();

    LeaveCriticalSection(&cs);
    CHECK(cs.recursion_count == 1);
    CHECK(cs.lock_count == 0);
    CHECK(cs.owning_thread == self_tid);

    LeaveCriticalSection(&cs);
    CHECK(cs.recursion_count == 0);
    CHECK(cs.lock_count == -1);
    CHECK(cs.owning_thread == 0);
    DeleteCriticalSection(&cs);
}

void test_open_thread_by_id_and_affinity_query() {
    Handle gate = CreateEventW(nullptr, true, false, nullptr);
    CHECK(gate != kNullHandle);
    struct WorkerCtx {
        Handle gate;
    } ctx{gate};
    uint32_t worker_tid = 0;
    Handle created = CreateThread(
        nullptr, 0,
        [](void* p) -> uint32_t {
            auto* c = static_cast<WorkerCtx*>(p);
            WaitForSingleObject(c->gate, 5000);
            return 77u;
        },
        &ctx, 0, &worker_tid);
    CHECK(created != kNullHandle && worker_tid != 0);

    Handle opened = OpenThreadById(worker_tid);
    CHECK(opened != kNullHandle && opened != created && opened != kCurrentThreadPseudoHandle);

    const uint64_t prev_mask = SetThreadAffinityMask(opened, 0x1ULL);
    CHECK(prev_mask != 0);
    uint64_t queried_mask = 0;
    CHECK(GetThreadAffinityMask(opened, &queried_mask));
    CHECK(queried_mask == 0x1ULL);

    CHECK(SetEvent(gate));
    CHECK(WaitForSingleObject(opened, 5000) == WAIT_OBJECT_0);
    uint32_t exit_code = 0;
    CHECK(GetExitCodeThread(opened, &exit_code) && exit_code == 77u);
    CHECK(CloseHandle(opened));
    CHECK(CloseHandle(created));
    CHECK(CloseHandle(gate));
}

// blocked_waits_json lists a parked waiter with the object's state, and drops it once satisfied.
void test_blocked_wait_census() {
    const Handle event = CreateEventW(nullptr, false, false, nullptr);
    CHECK(valid(event));
    std::atomic<uint32_t> waiter_tid{0};
    std::atomic<uint32_t> result{0xffffffffu};
    std::thread waiter([&] {
        waiter_tid.store(GetCurrentThreadId());
        result.store(WaitForSingleObject(event, kLongWait));
    });
    const std::string tid_key = [&] {
        while (waiter_tid.load() == 0) {
            std::this_thread::yield();
        }
        return "\"thread_id\": " + std::to_string(waiter_tid.load()) + ",";
    }();
    std::string parked;
    for (int i = 0; i < 500 && parked.find(tid_key) == std::string::npos; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        parked = blocked_waits_json(0);
    }
    CHECK(parked.find(tid_key) != std::string::npos);
    CHECK(parked.find("\"type\": \"event\", \"state\": 0, \"signaled_for_waiter\": false, \"queued\": true") !=
          std::string::npos);
    CHECK(parked.find("\"signals_during_wait\": 0") != std::string::npos);
    CHECK(blocked_waits_json(60000).find(tid_key) == std::string::npos);  // not parked that long
    CHECK(SetEvent(event));
    waiter.join();
    CHECK(result.load() == WAIT_OBJECT_0);
    CHECK(blocked_waits_json(0).find(tid_key) == std::string::npos);
    CHECK(CloseHandle(event));
}

// With the boot's diagnostic hooks installed, a blocked wait names its guest caller (address and
// symbol), its start in boot ms and the object's name (#2419).
uint64_t census_fake_caller() {
    return 0x140001234;
}
std::string census_fake_symbol(uint64_t va) {
    return va == 0x140001234 ? "sub_140001200+0x34" : "";
}
uint64_t census_fake_clock() {
    return 4242;
}

void test_blocked_wait_census_caller_and_name() {
    set_event_trace_caller(&census_fake_caller);
    set_wait_diag_hooks(&census_fake_symbol, &census_fake_clock);
    const Handle event = CreateEventA(nullptr, false, false, "census\"evt");
    CHECK(valid(event));
    std::atomic<uint32_t> waiter_tid{0};
    std::thread waiter([&] {
        waiter_tid.store(GetCurrentThreadId());
        (void)WaitForSingleObject(event, kLongWait);
    });
    while (waiter_tid.load() == 0) {
        std::this_thread::yield();
    }
    const std::string tid_key = "\"thread_id\": " + std::to_string(waiter_tid.load()) + ",";
    std::string parked;
    for (int i = 0; i < 500 && parked.find(tid_key) == std::string::npos; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        parked = blocked_waits_json(0);
    }
    CHECK(parked.find(tid_key) != std::string::npos);
    CHECK(parked.find("\"caller\": \"0x140001234\", \"caller_fn\": \"sub_140001200+0x34\", \"since_ms\": 4242") !=
          std::string::npos);
    CHECK(parked.find("\"name\": \"census\\\"evt\"}") != std::string::npos);
    CHECK(SetEvent(event));
    waiter.join();
    CHECK(CloseHandle(event));
    set_wait_diag_hooks(nullptr, nullptr);
    set_event_trace_caller(nullptr);
}

const ThreadInventoryEntry* inventory_entry(const std::vector<ThreadInventoryEntry>& all, uint32_t thread_id) {
    for (const ThreadInventoryEntry& e : all) {
        if (e.thread_id == thread_id) {
            return &e;
        }
    }
    return nullptr;
}

struct InventoryThreadArgs {
    Handle event = kNullHandle;
    std::atomic<uint32_t> tid{0};
};

uint32_t inventory_thread_main(void* parameter) {
    auto* args = static_cast<InventoryThreadArgs*>(parameter);
    args->tid.store(GetCurrentThreadId());
    return WaitForSingleObject(args->event, kLongWait);
}

// Thread inventory (boot report `threads[]`): creation facts, scheduling hints the title set, the wait a
// thread is parked in, its longest park, and the state after it exits.
void test_thread_inventory() {
    InventoryThreadArgs args;
    args.event = CreateEventW(nullptr, false, false, nullptr);
    CHECK(valid(args.event));
    const uint32_t creator = GetCurrentThreadId();
    const int64_t before_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::steady_clock::now().time_since_epoch()).count();
    uint32_t thread_id = 0;
    const Handle thread = CreateThread(nullptr, 0, &inventory_thread_main, &args, 0, &thread_id);
    CHECK(valid(thread) && thread_id != 0);
    set_thread_entry(thread_id, 0x142215EA0ull);
    CHECK(pg6_win32_set_thread_priority(thread, 2) == 1);
    const Pg6ProcessorNumber ideal{0, 0, 0};
    CHECK(pg6_win32_set_thread_ideal_processor_ex(thread, &ideal, nullptr) == 1);

    // Parked on an event: the inventory shows what and for how long.
    const ThreadInventoryEntry* parked = nullptr;
    std::vector<ThreadInventoryEntry> all;
    for (int i = 0; i < 500; ++i) {
        all = thread_inventory();
        parked = inventory_entry(all, thread_id);
        if (parked != nullptr && parked->wait_kind != nullptr) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    CHECK(parked != nullptr);
    if (parked != nullptr) {
        CHECK(parked->created_ns >= before_ns && parked->created_ns <= parked->now_ns);
        CHECK(parked->creator_thread_id == creator);
        CHECK(parked->entry == 0x142215EA0ull);
        CHECK(parked->priority == 2);
        CHECK(parked->ideal_processor == 0);
        CHECK(parked->affinity_mask == get_process_affinity_mask());
        CHECK(!parked->exited);
        CHECK(parked->wait_kind != nullptr && std::strcmp(parked->wait_kind, "event") == 0);
        CHECK(parked->longest_wait_kind != nullptr && std::strcmp(parked->longest_wait_kind, "event") == 0);
    }
    const ThreadInventoryEntry* me = inventory_entry(all, creator);
    CHECK(me != nullptr && me->creator_thread_id == 0 && me->entry == 0);

    // After the signal the park is the thread's longest wait; the entry stays and reads exited.
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    CHECK(SetEvent(args.event));
    CHECK(WaitForSingleObject(thread, kLongWait) == WAIT_OBJECT_0);
    bool exited = false;
    for (int i = 0; i < 500 && !exited; ++i) {
        all = thread_inventory();
        const ThreadInventoryEntry* done = inventory_entry(all, thread_id);
        exited = done != nullptr && done->exited;
        if (!exited) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }
    const ThreadInventoryEntry* done = inventory_entry(all, thread_id);
    CHECK(exited && done != nullptr);
    if (done != nullptr) {
        CHECK(done->wait_kind == nullptr);
        CHECK(done->longest_wait_ns >= 30ull * 1000 * 1000);
        CHECK(done->longest_wait_kind != nullptr && std::strcmp(done->longest_wait_kind, "event") == 0);
    }

    // A sleeping thread reports "sleep" as what it is parked on.
    std::atomic<uint32_t> sleeper_tid{0};
    std::thread sleeper([&] {
        sleeper_tid.store(GetCurrentThreadId());
        pg6_win32_sleep(200);
    });
    bool sleeping = false;
    for (int i = 0; i < 100 && !sleeping; ++i) {
        const std::vector<ThreadInventoryEntry> snapshot = thread_inventory();
        const ThreadInventoryEntry* s = inventory_entry(snapshot, sleeper_tid.load());
        sleeping = s != nullptr && s->wait_kind != nullptr && std::strcmp(s->wait_kind, "sleep") == 0;
        if (!sleeping) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }
    CHECK(sleeping);
    sleeper.join();

    // Regression: a first active park observed on the same tick (wait_ns == 0, when the worker enters
    // ScopedThreadWait after thread_inventory() samples `now`) must still populate longest_wait_kind.
    for (int iter = 0; iter < 16; ++iter) {
        InventoryThreadArgs race_args;
        race_args.event = CreateEventW(nullptr, false, false, nullptr);
        CHECK(valid(race_args.event));
        uint32_t race_tid = 0;
        const Handle race_thread =
            CreateThread(nullptr, 0, &inventory_thread_main, &race_args, 0, &race_tid);
        CHECK(valid(race_thread) && race_tid != 0);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        const ThreadInventoryEntry* observed = nullptr;
        std::vector<ThreadInventoryEntry> snap;
        while (std::chrono::steady_clock::now() < deadline) {
            snap = thread_inventory();
            observed = inventory_entry(snap, race_tid);
            if (observed != nullptr && observed->wait_kind != nullptr) {
                break;
            }
            std::this_thread::yield();
        }
        CHECK(observed != nullptr && observed->wait_kind != nullptr &&
              std::strcmp(observed->wait_kind, "event") == 0);
        CHECK(observed != nullptr && observed->longest_wait_kind != nullptr &&
              std::strcmp(observed->longest_wait_kind, "event") == 0);
        CHECK(SetEvent(race_args.event));
        CHECK(WaitForSingleObject(race_thread, kLongWait) == WAIT_OBJECT_0);
        CHECK(CloseHandle(race_thread));
        CHECK(CloseHandle(race_args.event));
    }

    CHECK(CloseHandle(thread));
    CHECK(CloseHandle(args.event));
}

// The title's job-counter wait (sub_145098940 and its workers): the waiter sets a flag bit in the
// pending-job counter and parks on an auto-reset event only if jobs are left; the worker that
// takes the counter to "flag only" sets the event. Jobs are handed to workers through a
// semaphore. A lost wakeup anywhere in the event/semaphore handoff shows up as a timed-out wait.
void test_job_counter_wait_pattern_stress() {
    constexpr uint32_t kWaitFlag = 0x80000000u;
    constexpr int kWorkers = 6;
    constexpr int kRounds = 3000;
    const Handle jobs = CreateSemaphoreW(nullptr, 0, 0x7fff, nullptr);
    const Handle done = CreateEventW(nullptr, false, false, nullptr);
    CHECK(valid(jobs) && valid(done));
    std::atomic<uint32_t> pending{0};
    std::atomic<bool> stop{false};
    std::vector<std::thread> workers;
    for (int w = 0; w < kWorkers; ++w) {
        workers.emplace_back([&] {
            for (;;) {
                if (WaitForSingleObject(jobs, kLongWait) != WAIT_OBJECT_0 || stop.load()) {
                    return;
                }
                if (pending.fetch_sub(1) == kWaitFlag + 1) {
                    CHECK(SetEvent(done));
                }
            }
        });
    }
    int lost = 0;
    for (int round = 0; round < kRounds && lost == 0; ++round) {
        const uint32_t n = 1 + static_cast<uint32_t>(round % 9);
        pending.store(n);
        CHECK(ReleaseSemaphore(jobs, static_cast<int32_t>(n), nullptr));
        const uint32_t before = pending.fetch_add(kWaitFlag);
        if ((before & ~kWaitFlag) != 0 && WaitForSingleObject(done, kLongWait) != WAIT_OBJECT_0) {
            ++lost;
            std::fprintf(stderr, "job-counter wait lost a wakeup in round %d: %s\n", round,
                         blocked_waits_json(0).c_str());
        }
        CHECK(pending.load() == kWaitFlag);
    }
    CHECK(lost == 0);
    stop.store(true);
    CHECK(ReleaseSemaphore(jobs, kWorkers, nullptr));
    for (std::thread& t : workers) {
        t.join();
    }
    CHECK(CloseHandle(jobs) && CloseHandle(done));
}

// ---------------------------------------------------------------------------
// Timer precision and signal -> wake latency (the paced loops of a loading screen)
// ---------------------------------------------------------------------------

double percentile_ms(std::vector<double> samples, size_t pct) {
    if (samples.empty()) {
        return 0.0;
    }
    std::sort(samples.begin(), samples.end());
    const size_t idx = (samples.size() - 1u) * pct / 100u;
    return samples[idx];
}

double median_ms(std::vector<double> samples) {
    return percentile_ms(std::move(samples), 50u);
}

// Wait until `waiter_tid` is enrolled on `handle`'s wait queue according to the blocked-wait census.
// The census snapshots the queue under the object lock, so a subsequent SetEvent takes the same
// lock and deterministically observes the parked waiter.
bool wait_until_queued_on_handle(const std::atomic<uint32_t>& waiter_tid,
                                 Handle handle,
                                 std::chrono::milliseconds timeout) {
    char handle_key[64];
    std::snprintf(handle_key, sizeof(handle_key), "\"handle\": \"0x%llx\"",
                  static_cast<unsigned long long>(handle));
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        const uint32_t tid = waiter_tid.load(std::memory_order_acquire);
        if (tid != 0) {
            const std::string report = blocked_waits_json(0);
            const std::string key = "\"thread_id\": " + std::to_string(tid) + ",";
            const size_t entry = report.find(key);
            if (entry != std::string::npos) {
                const size_t end = report.find("]}", entry);
                const size_t object = report.find(handle_key, entry);
                if (end != std::string::npos && object != std::string::npos && object < end) {
                    const size_t object_end = report.find('}', object);
                    const size_t queued = report.find("\"queued\": true", object);
                    if (object_end != std::string::npos && object_end < end &&
                        queued != std::string::npos && queued < object_end) {
                        return true;
                    }
                }
            }
        }
        std::this_thread::yield();
    }
    return false;
}

// A guest Sleep(1) poll must not stretch to the 15.6 ms host timer tick. Warm up one tick-aligned
// call so a regression to the 15.6 ms tick keeps every subsequent sample >= ~15 ms (caught by
// p25 < 12 ms), while allowing shared Windows CI runners to pause threads briefly under parallel
// CTest load (median < 50 ms).
void test_sleep_precision() {
    playgta6::os::host_sleep::raise_timer_resolution();
    pg6_win32_sleep(1);  // warmup: align past any initial tick phase
    std::vector<double> took;
    took.reserve(25);
    for (int i = 0; i < 25; ++i) {
        const auto start = std::chrono::steady_clock::now();
        pg6_win32_sleep(1);
        took.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    CHECK(*std::min_element(took.begin(), took.end()) >= 1.0);  // never early
    CHECK(percentile_ms(took, 25u) < 12.0);                     // below the 15.6 ms default OS tick
    CHECK(median_ms(took) < 50.0);
}

// A waiter parked on an event (past the spin phase) runs again soon after SetEvent, and a timed
// wait that times out is not stretched to a timer tick either.
void test_wake_latency() {
    playgta6::os::host_sleep::raise_timer_resolution();
    const Handle ev = CreateEventW(nullptr, false, false, nullptr);
    const Handle back = CreateEventW(nullptr, false, false, nullptr);
    std::atomic<uint32_t> waiter_tid{0};
    std::atomic<int64_t> signaled_ns{0};
    std::vector<double> latency;
    std::thread waiter([&]() {
        waiter_tid.store(GetCurrentThreadId(), std::memory_order_release);
        for (int i = 0; i < 20; ++i) {
            if (WaitForSingleObject(ev, kLongWait) != WAIT_OBJECT_0) {
                break;
            }
            const int64_t now = std::chrono::steady_clock::now().time_since_epoch().count();
            latency.push_back(static_cast<double>(now - signaled_ns.load()) / 1e6);
            SetEvent(back);
        }
    });
    for (int i = 0; i < 20; ++i) {
        CHECK(wait_until_queued_on_handle(waiter_tid, ev, std::chrono::seconds(5)));
        signaled_ns.store(std::chrono::steady_clock::now().time_since_epoch().count());
        CHECK(SetEvent(ev));
        CHECK(WaitForSingleObject(back, kLongWait) == WAIT_OBJECT_0);
    }
    waiter.join();
    CHECK(latency.size() == 20);
    if (!latency.empty()) {
        CHECK(percentile_ms(latency, 25u) < 10.0);
        CHECK(median_ms(latency) < 25.0);
    }

    CHECK(WaitForSingleObject(ev, 2) == WAIT_TIMEOUT);  // warmup: align past any initial tick phase
    std::vector<double> timed;
    timed.reserve(20);
    for (int i = 0; i < 20; ++i) {
        const auto start = std::chrono::steady_clock::now();
        CHECK(WaitForSingleObject(ev, 2) == WAIT_TIMEOUT);
        timed.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    CHECK(*std::min_element(timed.begin(), timed.end()) >= 2.0);
    CHECK(percentile_ms(timed, 25u) < 12.0);  // below the 15.6 ms default OS tick
    CHECK(median_ms(timed) < 50.0);
    CHECK(CloseHandle(ev));
    CHECK(CloseHandle(back));
}

// PG6_WAIT_PROFILE (enabled in main): sleeps report their request and overshoot, parked waits
// their signal -> wake latency; each report starts a new window.
void test_wait_profile() {
    CHECK(wait_profile_enabled());
    (void)wait_profile_take_report();
    for (int i = 0; i < 3; ++i) {
        pg6_win32_sleep(2);
    }
    const Handle ev = CreateEventW(nullptr, false, false, nullptr);
    std::atomic<uint32_t> waiter_tid{0};
    uint32_t waiter_result = WAIT_FAILED;
    std::thread waiter([&]() {
        waiter_tid.store(GetCurrentThreadId(), std::memory_order_release);
        waiter_result = WaitForSingleObject(ev, kLongWait);
    });
    CHECK(wait_until_queued_on_handle(waiter_tid, ev, std::chrono::seconds(5)));
    CHECK(SetEvent(ev));
    waiter.join();
    CHECK(waiter_result == WAIT_OBJECT_0);
    CHECK(WaitForSingleObject(ev, 1) == WAIT_TIMEOUT);
    const std::string report = wait_profile_take_report();
    CHECK(report.find("[wait-profile] window") == 0);
    CHECK(report.find("sleep site=0x0 signaler=0x0 calls=3 ") != std::string::npos);
    CHECK(report.find("requested_avg=2.000 ms") != std::string::npos);
    CHECK(report.find("parked=1 wake_avg=") != std::string::npos);
    CHECK(report.find("timeouts=1") != std::string::npos);
    CHECK(wait_profile_take_report().find(", 0 sites") != std::string::npos);
    CHECK(CloseHandle(ev));
}

// wait_profile_keep_windows (the browser boot): no reporter, windows roll on the next recorded wait
// and come back as JSON.
void test_wait_profile_kept_windows() {
    CHECK(wait_profile_windows_json().empty());
    wait_profile_keep_windows(1);
    pg6_win32_sleep(2);
    pg6_win32_sleep(2);
    const Handle ev = CreateEventW(nullptr, false, false, nullptr);
    CHECK(WaitForSingleObject(ev, 2) == WAIT_TIMEOUT);
    const std::string json = wait_profile_windows_json();
    CHECK(json.find("{\"interval_ms\":1,\"windows\":[{\"from_ms\":") == 0);
    CHECK(json.find("{\"kind\":\"sleep\",\"site\":\"0x0\",\"calls\":1,\"timeouts\":0,") !=
          std::string::npos);
    CHECK(json.find("\"requested_ms\":2.0}") != std::string::npos);
    CHECK(json.ends_with("]}]}"));
    CHECK(CloseHandle(ev));
}

int main() {
#if defined(_WIN32)
    _putenv_s("PG6_EVENT_TRACE", "1");
    _putenv_s("PG6_EVENT_TRACE_HANDLES", "0x7ffff001,0x7ffff002");
    _putenv_s("PG6_WAIT_PROFILE", "1");
    _putenv_s("PG6_WAIT_PROFILE_MS", "3600000");
#else
    setenv("PG6_EVENT_TRACE", "1", 1);
    setenv("PG6_EVENT_TRACE_HANDLES", "0x7ffff001,0x7ffff002", 1);
    setenv("PG6_WAIT_PROFILE", "1", 1);
    setenv("PG6_WAIT_PROFILE_MS", "3600000", 1);
#endif
    test_wait_profile();
    test_wait_profile_kept_windows();
    test_sleep_precision();
    test_wake_latency();
    test_event_trace_selection();
    test_critical_section_guest_storage();
    test_cs_owning_thread_lock_count_and_recursive_cv();
    test_open_thread_by_id_and_affinity_query();
    test_sync_microbench();
    test_sync_contention_microbench();
    test_wait_all_any_stress();
    test_single_object_fast_paths_and_reusable_wait_block();
    test_wait_timeout_and_handoff_stress();
    test_cv_fast_path_and_stress();
    test_semaphores();
    test_live_kernel_handle_counts();
    test_mutexes();
    test_events_and_timeouts();
    test_wait_multiple();
    test_condition_variables();
    test_threads();
    test_park_probe();
    test_thread_pool();
    test_handle_errors();
    test_blocked_wait_census();
    test_blocked_wait_census_caller_and_name();
    test_thread_inventory();
    test_job_counter_wait_pattern_stress();
    shutdown_thread_pool();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_win32_sync failed with %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("All playgta6_win32_sync_tests passed.\n");
    return 0;
}
