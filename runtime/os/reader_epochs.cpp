#include "os/reader_epochs.h"

#include <atomic>
#include <chrono>
#include <thread>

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

// Kept trivial so quiesce() reads it without a TLS init guard; t_release frees the slot at exit.
thread_local Slot* t_slot = nullptr;
thread_local bool t_claim_tried = false;
thread_local bool t_untracked_online = false;

struct SlotRelease {
    ~SlotRelease() {
        if (t_slot != nullptr) {
            t_slot->epoch.store(0, std::memory_order_release);
            t_slot->used.store(0, std::memory_order_release);
            t_slot = nullptr;
        }
        if (t_untracked_online) {
            t_untracked_online = false;
            g_untracked_online.fetch_sub(1, std::memory_order_release);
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
        t_slot->epoch.store(0, std::memory_order_release);
    } else {
        t_untracked_online = false;
        g_untracked_online.fetch_sub(1, std::memory_order_release);
    }
}

bool online() noexcept {
    return t_slot != nullptr ? t_slot->epoch.load(std::memory_order_relaxed) != 0 : t_untracked_online;
}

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
        s->epoch.store(g, std::memory_order_release);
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
    // Not steady_microseconds(): tests freeze that clock.
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::microseconds(timeout_us);
    while (std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
        h = horizon();
        if (safe(h, stamp)) {
            ++w.hits;
            return true;
        }
    }
    w.stuck_slot = h.lagging_slot;
    w.stuck_epoch = h.epoch;
    return false;
}

Stats stats() noexcept {
    Stats s;
    s.epoch = g_epoch.load(std::memory_order_relaxed);
    s.registered = g_high_water.load(std::memory_order_relaxed);
    s.untracked_online = g_untracked_online.load(std::memory_order_relaxed);
    return s;
}

}  // namespace playgta6::os::reader_epochs
