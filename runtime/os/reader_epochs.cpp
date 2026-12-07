#include "os/reader_epochs.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <mutex>
#include <thread>

#if defined(__EMSCRIPTEN_PTHREADS__)
#include <cerrno>
#include <emscripten/threading.h>
#endif

namespace playgta6::os::reader_epochs {

namespace {

struct alignas(64) Slot {
    std::atomic<uint64_t> epoch{0};  // published epoch while online, 0 while offline
    std::atomic<uint32_t> used{0};
};

Slot g_slots[kMaxThreads];
std::atomic<uint32_t> g_high_water{0};
std::atomic<uint64_t> g_epoch{1};
std::atomic<uint32_t> g_untracked_online{0};

// Wait/wake coordination for wait_past() / wait_past_unlocked().
// Readers only touch g_waiters when publishing a newer epoch (g != cur) or going offline, never on
// the common quiesce() fast path where g == cur.
alignas(64) std::atomic<uint32_t> g_waiters{0};
alignas(64) std::atomic<uint32_t> g_progress_seq{0};
static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t), "futex word must be 32 bits");
std::atomic<uint64_t> g_progress_notifies{0};

#if defined(__EMSCRIPTEN__)
// Bounded slice for Emscripten wait_past backoff (avoids no-op std::this_thread::yield() spinning
// while staying responsive if a waiter needs to re-check horizon).
constexpr uint64_t kEmscriptenWaitSliceUs = 100;
#else
// Immortal singleton so thread-exit SlotRelease destructors during process shutdown never touch a
// destroyed mutex or condition_variable.
struct WaitSync {
    std::mutex mtx;
    std::condition_variable cv;
};
WaitSync& wait_sync() noexcept {
    static WaitSync* sync = new WaitSync();
    return *sync;
}
#endif

void notify_progress() noexcept {
    g_progress_notifies.fetch_add(1u, std::memory_order_relaxed);
#if defined(__EMSCRIPTEN_PTHREADS__)
    g_progress_seq.fetch_add(1u, std::memory_order_seq_cst);
    emscripten_futex_wake(&g_progress_seq, INT_MAX);
#elif defined(__EMSCRIPTEN__)
    g_progress_seq.fetch_add(1u, std::memory_order_seq_cst);
#else
    WaitSync& sync = wait_sync();
    {
        std::lock_guard<std::mutex> lk(sync.mtx);
        g_progress_seq.fetch_add(1u, std::memory_order_seq_cst);
        sync.cv.notify_all();
    }
#endif
}

inline void notify_progress_if_waiters() noexcept {
    if (g_waiters.load(std::memory_order_seq_cst) != 0) {
        notify_progress();
    }
}

// Kept trivial so quiesce() reads it without a TLS init guard; t_release frees the slot at exit.
thread_local Slot* t_slot = nullptr;
thread_local bool t_claim_tried = false;
thread_local bool t_untracked_online = false;

struct SlotRelease {
    ~SlotRelease() {
        bool went_offline = false;
        if (t_slot != nullptr) {
            const uint64_t prev = t_slot->epoch.exchange(0, std::memory_order_seq_cst);
            t_slot->used.store(0, std::memory_order_release);
            t_slot = nullptr;
            went_offline = (prev != 0);
        }
        if (t_untracked_online) {
            t_untracked_online = false;
            g_untracked_online.fetch_sub(1, std::memory_order_seq_cst);
            went_offline = true;
        }
        if (went_offline) {
            notify_progress_if_waiters();
        }
    }
};
thread_local SlotRelease t_release;

void claim() noexcept {
    t_claim_tried = true;
    for (uint32_t i = 0; i < kMaxThreads; ++i) {
        uint32_t expected = 0;
        if (g_slots[i].used.load(std::memory_order_relaxed) == 0 &&
            g_slots[i].used.compare_exchange_strong(expected, 1, std::memory_order_seq_cst)) {
            uint32_t hw = g_high_water.load(std::memory_order_relaxed);
            while (hw < i + 1 &&
                   !g_high_water.compare_exchange_weak(hw, i + 1, std::memory_order_seq_cst)) {
            }
            (void)&t_release;  // registers the exit hook
            t_slot = &g_slots[i];
            return;
        }
    }
}

// Store-then-fence: a reclaimer that still read this slot as offline ordered its scan before the
// fence, so every delta this thread loads afterwards is one published before that scan.
void go_online() noexcept {
    if (t_slot != nullptr) {
        t_slot->epoch.store(g_epoch.load(std::memory_order_seq_cst), std::memory_order_seq_cst);
    } else {
        t_untracked_online = true;
        g_untracked_online.fetch_add(1, std::memory_order_seq_cst);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void go_offline() noexcept {
    if (t_slot != nullptr) {
        t_slot->epoch.store(0, std::memory_order_seq_cst);
    } else {
        t_untracked_online = false;
        g_untracked_online.fetch_sub(1, std::memory_order_seq_cst);
    }
    notify_progress_if_waiters();
}

bool online() noexcept {
    return t_slot != nullptr ? t_slot->epoch.load(std::memory_order_relaxed) != 0 : t_untracked_online;
}

void wait_for_progress(uint32_t seen_seq,
                       std::chrono::steady_clock::time_point now,
                       std::chrono::steady_clock::time_point deadline) noexcept {
    const auto remaining = deadline - now;
    if (remaining <= std::chrono::steady_clock::duration::zero()) {
        return;
    }
#if defined(__EMSCRIPTEN_PTHREADS__)
    const uint64_t remaining_us = std::max<uint64_t>(
        1u, static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(remaining).count()));
    const uint64_t slice_us = std::min<uint64_t>(remaining_us, kEmscriptenWaitSliceUs);
    const double wait_ms = static_cast<double>(slice_us) / 1000.0;
    const int rc = emscripten_futex_wait(&g_progress_seq, seen_seq, wait_ms);
    if (rc == -EPERM) {
        // Fallback if called on a non-blocking thread where Atomics.wait is disallowed.
        std::this_thread::sleep_for(std::chrono::microseconds(slice_us));
    }
#elif defined(__EMSCRIPTEN__)
    (void)seen_seq;
    const uint64_t remaining_us = std::max<uint64_t>(
        1u, static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(remaining).count()));
    const uint64_t slice_us = std::min<uint64_t>(remaining_us, kEmscriptenWaitSliceUs);
    std::this_thread::sleep_for(std::chrono::microseconds(slice_us));
#else
    WaitSync& sync = wait_sync();
    std::unique_lock<std::mutex> lk(sync.mtx);
    sync.cv.wait_until(lk, deadline, [seen_seq]() noexcept {
        return g_progress_seq.load(std::memory_order_acquire) != seen_seq;
    });
#endif
}

bool wait_past_loop(uint64_t stamp, uint64_t timeout_us, Horizon* out_horizon) noexcept {
    Horizon h = horizon();
    if (safe(h, stamp)) {
        if (out_horizon != nullptr) {
            *out_horizon = h;
        }
        return true;
    }
    if (timeout_us == 0) {
        if (out_horizon != nullptr) {
            *out_horizon = h;
        }
        return false;
    }

    struct WaiterGuard {
        WaiterGuard() noexcept { g_waiters.fetch_add(1u, std::memory_order_seq_cst); }
        ~WaiterGuard() noexcept { g_waiters.fetch_sub(1u, std::memory_order_acq_rel); }
        WaiterGuard(const WaiterGuard&) = delete;
        WaiterGuard& operator=(const WaiterGuard&) = delete;
    } waiter_guard;

    // Not steady_microseconds(): tests freeze that clock.
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::microseconds(timeout_us);
    for (;;) {
        const uint32_t seen_seq = g_progress_seq.load(std::memory_order_seq_cst);
        h = horizon();
        if (safe(h, stamp)) {
            if (out_horizon != nullptr) {
                *out_horizon = h;
            }
            return true;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            break;
        }
        wait_for_progress(seen_seq, now, deadline);
    }
    h = horizon();
    if (out_horizon != nullptr) {
        *out_horizon = h;
    }
    return safe(h, stamp);
}

class ScopedUnlock {
public:
    explicit ScopedUnlock(std::unique_lock<std::mutex>& lock) noexcept
        : lock_(lock), relock_(lock.owns_lock()) {
        if (relock_) {
            lock_.unlock();
        }
    }
    ~ScopedUnlock() noexcept {
        if (relock_) {
            lock_.lock();
        }
    }
    ScopedUnlock(const ScopedUnlock&) = delete;
    ScopedUnlock& operator=(const ScopedUnlock&) = delete;

private:
    std::unique_lock<std::mutex>& lock_;
    bool relock_ = false;
};

}  // namespace

uint64_t advance() noexcept {
    return g_epoch.fetch_add(1, std::memory_order_seq_cst) + 1;
}

void quiesce() noexcept {
    Slot* s = t_slot;
    if (s == nullptr) {
        return;
    }
    const uint64_t cur = s->epoch.load(std::memory_order_relaxed);
    if (cur == 0) {
        return;
    }
    const uint64_t g = g_epoch.load(std::memory_order_acquire);
    if (g != cur) {
        s->epoch.store(g, std::memory_order_seq_cst);
        notify_progress_if_waiters();
    }
}

Horizon horizon() noexcept {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    Horizon h;
    if (g_untracked_online.load(std::memory_order_seq_cst) > (t_untracked_online ? 1u : 0u)) {
        h.epoch = 0;
        return h;
    }
    const Slot* self = t_slot;
    const uint32_t n = g_high_water.load(std::memory_order_seq_cst);
    for (uint32_t i = 0; i < n; ++i) {
        if (&g_slots[i] == self) {
            continue;
        }
        const uint64_t e = g_slots[i].epoch.load(std::memory_order_seq_cst);
        if (e != 0 && e < h.epoch) {
            h.epoch = e;
            h.lagging_slot = i + 1;
        }
    }
    return h;
}

GuestCodeScope::GuestCodeScope() noexcept {
    if (!t_claim_tried) {
        claim();
    }
    if (!online()) {
        go_online();
        entered_ = true;
    }
}

GuestCodeScope::~GuestCodeScope() noexcept {
    if (entered_) {
        go_offline();
    }
}

OfflineScope::OfflineScope() noexcept {
    if (online()) {
        go_offline();
        left_ = true;
    }
}

OfflineScope::~OfflineScope() noexcept {
    if (left_) {
        go_online();
    }
}

bool wait_past(PastWait& w, uint64_t stamp, uint64_t timeout_us) noexcept {
    if (stamp == 0) {
        return false;
    }
    Horizon h = horizon();
    if (safe(h, stamp)) {
        return true;
    }
    if (h.lagging_slot == w.stuck_slot && h.epoch == w.stuck_epoch) {
        return false;
    }
    ++w.waits;
    if (wait_past_loop(stamp, timeout_us, &h)) {
        ++w.hits;
        return true;
    }
    w.stuck_slot = h.lagging_slot;
    w.stuck_epoch = h.epoch;
    return false;
}

bool wait_past_unlocked(PastWait& w,
                        uint64_t target_epoch,
                        std::unique_lock<std::mutex>& lock,
                        uint32_t max_wait_us) noexcept {
    if (target_epoch == 0) {
        return false;
    }
    Horizon h = horizon();
    if (safe(h, target_epoch)) {
        return true;
    }
    if (h.lagging_slot == w.stuck_slot && h.epoch == w.stuck_epoch) {
        return false;
    }
    ++w.waits;
    if (max_wait_us == 0) {
        w.stuck_slot = h.lagging_slot;
        w.stuck_epoch = h.epoch;
        return false;
    }
    bool passed = false;
    {
        const OfflineScope offline;
        const ScopedUnlock unlock(lock);
        passed = wait_past_loop(target_epoch, max_wait_us, &h);
    }
    if (passed) {
        ++w.hits;
        return true;
    }
    w.stuck_slot = h.lagging_slot;
    w.stuck_epoch = h.epoch;
    return false;
}

bool wait_past_unlocked(uint64_t target_epoch,
                        std::unique_lock<std::mutex>& lock,
                        uint32_t max_wait_us) noexcept {
    if (target_epoch == 0) {
        return false;
    }
    Horizon h = horizon();
    if (safe(h, target_epoch)) {
        return true;
    }
    if (max_wait_us == 0) {
        return false;
    }
    const OfflineScope offline;
    const ScopedUnlock unlock(lock);
    return wait_past_loop(target_epoch, max_wait_us, &h);
}

Stats stats() noexcept {
    Stats s;
    s.epoch = g_epoch.load(std::memory_order_relaxed);
    s.registered = g_high_water.load(std::memory_order_relaxed);
    s.untracked_online = g_untracked_online.load(std::memory_order_relaxed);
    s.progress_notifies = g_progress_notifies.load(std::memory_order_relaxed);
    return s;
}

}  // namespace playgta6::os::reader_epochs
