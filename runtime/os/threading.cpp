#include "os/threading.h"
#include "os/guest_window.h"
#include "os/thread_name.h"

#include <chrono>
#include <memory>
#include <unordered_map>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

namespace playgta6::os {

namespace {

inline void cpu_pause_hint() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER)
    __yield();
#else
    __asm__ __volatile__("yield");
#endif
#else
    // No-op on Wasm and other targets.
#endif
}

std::atomic<uint64_t> g_next_tls_table_id{1};

struct ThreadSlotEntry {
    uint64_t generation = 0;
    void* value = nullptr;
};

struct ThreadTableStorage {
    std::array<ThreadSlotEntry, TlsTable::kMaxSlots> slots{};
};

// Per-thread TLS cache:
// - Primary table (default_tls_table() in production) uses an inline 128-slot flat array
//   (zero mutexes, zero hash lookups, zero heap allocations on hot TlsGetValue/TlsSetValue)
//   with a lazily allocated overflow array for slots [128, kMaxSlots).
// - Secondary tables (only used when multiple TlsTable instances exist on one thread) use a
//   1-entry MRU pointer cache backed by a lazily allocated map.
struct ThreadTlsCache {
    static constexpr uint32_t kInlineSlots = 128;
    static constexpr uint32_t kOverflowSlots = TlsTable::kMaxSlots - kInlineSlots;

    uint64_t primary_table_id = 0;
    std::array<ThreadSlotEntry, kInlineSlots> inline_slots{};
    std::unique_ptr<std::array<ThreadSlotEntry, kOverflowSlots>> overflow_slots;

    uint64_t last_extra_table_id = 0;
    ThreadTableStorage* last_extra_storage = nullptr;
    std::unique_ptr<std::unordered_map<uint64_t, std::unique_ptr<ThreadTableStorage>>> extra_tables;
};

ThreadTlsCache& thread_tls_cache() {
    thread_local ThreadTlsCache cache;
    return cache;
}

}  // namespace

// ---------------------------------------------------------------------------
// TlsTable
// ---------------------------------------------------------------------------

TlsTable::TlsTable()
    : table_id_(g_next_tls_table_id.fetch_add(1, std::memory_order_relaxed)) {
    for (auto& state : slot_state_) {
        state.store(0, std::memory_order_relaxed);
    }
}

uint32_t TlsTable::tls_alloc() {
    std::lock_guard<std::mutex> lock(alloc_mutex_);
    for (uint32_t i = 0; i < kMaxSlots; ++i) {
        const uint64_t s = slot_state_[i].load(std::memory_order_relaxed);
        if ((s & 1ULL) == 0ULL) {
            const uint64_t next_gen = (s >> 1) + 1ULL;
            slot_state_[i].store((next_gen << 1) | 1ULL, std::memory_order_release);
            allocated_count_.fetch_add(1, std::memory_order_relaxed);
            return i;
        }
    }
    return kInvalidIndex;
}

bool TlsTable::tls_free(uint32_t index) {
    if (index >= kMaxSlots) {
        return false;
    }
    std::lock_guard<std::mutex> lock(alloc_mutex_);
    const uint64_t s = slot_state_[index].load(std::memory_order_relaxed);
    if ((s & 1ULL) == 0ULL) {
        return false;
    }
    const uint64_t next_gen = (s >> 1) + 1ULL;
    slot_state_[index].store((next_gen << 1), std::memory_order_release);
    allocated_count_.fetch_sub(1, std::memory_order_relaxed);
    return true;
}

void* TlsTable::tls_get(uint32_t index) const {
    if (index >= kMaxSlots) [[unlikely]] {
        return nullptr;
    }
    const uint64_t s = slot_state_[index].load(std::memory_order_acquire);
    if ((s & 1ULL) == 0ULL) [[unlikely]] {
        return nullptr;
    }
    const uint64_t gen = s >> 1;
    ThreadTlsCache& cache = thread_tls_cache();
    if (cache.primary_table_id == table_id_) [[likely]] {
        if (index < ThreadTlsCache::kInlineSlots) [[likely]] {
            const ThreadSlotEntry& entry = cache.inline_slots[index];
            return entry.generation == gen ? entry.value : nullptr;
        }
        if (!cache.overflow_slots) {
            return nullptr;
        }
        const ThreadSlotEntry& entry = (*cache.overflow_slots)[index - ThreadTlsCache::kInlineSlots];
        return entry.generation == gen ? entry.value : nullptr;
    }
    if (cache.last_extra_table_id == table_id_ && cache.last_extra_storage != nullptr) {
        const ThreadSlotEntry& entry = cache.last_extra_storage->slots[index];
        return entry.generation == gen ? entry.value : nullptr;
    }
    if (!cache.extra_tables) {
        return nullptr;
    }
    const auto it = cache.extra_tables->find(table_id_);
    if (it == cache.extra_tables->end() || !it->second) {
        return nullptr;
    }
    cache.last_extra_table_id = table_id_;
    cache.last_extra_storage = it->second.get();
    const ThreadSlotEntry& entry = it->second->slots[index];
    return entry.generation == gen ? entry.value : nullptr;
}

bool TlsTable::tls_set(uint32_t index, void* value) {
    if (index >= kMaxSlots) [[unlikely]] {
        return false;
    }
    const uint64_t s = slot_state_[index].load(std::memory_order_acquire);
    if ((s & 1ULL) == 0ULL) [[unlikely]] {
        return false;
    }
    const uint64_t gen = s >> 1;
    ThreadTlsCache& cache = thread_tls_cache();
    if (cache.primary_table_id == 0) {
        cache.primary_table_id = table_id_;
    }
    if (cache.primary_table_id == table_id_) [[likely]] {
        if (index < ThreadTlsCache::kInlineSlots) [[likely]] {
            cache.inline_slots[index] = ThreadSlotEntry{gen, value};
            return true;
        }
        if (!cache.overflow_slots) {
            cache.overflow_slots =
                std::make_unique<std::array<ThreadSlotEntry, ThreadTlsCache::kOverflowSlots>>();
        }
        (*cache.overflow_slots)[index - ThreadTlsCache::kInlineSlots] = ThreadSlotEntry{gen, value};
        return true;
    }
    if (cache.last_extra_table_id == table_id_ && cache.last_extra_storage != nullptr) {
        cache.last_extra_storage->slots[index] = ThreadSlotEntry{gen, value};
        return true;
    }
    if (!cache.extra_tables) {
        cache.extra_tables =
            std::make_unique<std::unordered_map<uint64_t, std::unique_ptr<ThreadTableStorage>>>();
    }
    auto& storage = (*cache.extra_tables)[table_id_];
    if (!storage) {
        storage = std::make_unique<ThreadTableStorage>();
    }
    cache.last_extra_table_id = table_id_;
    cache.last_extra_storage = storage.get();
    storage->slots[index] = ThreadSlotEntry{gen, value};
    return true;
}

uint32_t TlsTable::allocated_count() const {
    return allocated_count_.load(std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Lock-free 64-bit atomic SRWLock primitives & SrwLock
// ---------------------------------------------------------------------------
//
// 64-bit word layout (0 == unlocked):
//   bits  0..29 : active reader count (kReaderMask)
//   bit   30    : kExclusive (1 when held exclusively)
//   bit   31    : kWaiters   (1 when any waiter may be parked in atomic_ref::wait)
//   bits 32..63 : waiting exclusive writer count (blocks new readers from starving writers)
//
// Lost-wakeup invariant:
// - No thread calls wait(cur) unless (cur & (kExclusive | kReaderMask)) != 0 and (cur & kWaiters) != 0.
// - Acquiring preserves kWaiters; only unlock_exclusive and the last reader in unlock_shared ever
//   clear kWaiters, and both unconditionally call notify_all() immediately after clearing it.

namespace srw_word {

namespace {

constexpr uint64_t kReaderMask = (uint64_t{1} << 30) - 1;
constexpr uint64_t kExclusive = uint64_t{1} << 30;
constexpr uint64_t kWaiters = uint64_t{1} << 31;
constexpr uint64_t kWriterWaitOne = uint64_t{1} << 32;
constexpr uint64_t kWriterWaitMask = ~uint64_t{0} << 32;
constexpr uint32_t kSrwSpinIters = 32;

void lock_exclusive_slow(std::atomic_ref<uint64_t> state) noexcept {
    for (uint32_t spin = 0; spin < kSrwSpinIters; ++spin) {
        uint64_t cur = state.load(std::memory_order_relaxed);
        if ((cur & (kExclusive | kReaderMask)) == 0) {
            if (state.compare_exchange_weak(cur, cur | kExclusive,
                                            std::memory_order_acquire,
                                            std::memory_order_relaxed)) {
                return;
            }
        }
        cpu_pause_hint();
    }

    // About to park: suspend this thread's guest_window WritePins so a window run relocation
    // never waits on a thread that is itself waiting (possibly on the relocating thread).
    const guest_window::ScopedSuspendWritePins suspend_pins;
    // Announce waiting writer so incoming readers yield rather than starving us.
    state.fetch_add(kWriterWaitOne, std::memory_order_relaxed);
    for (;;) {
        uint64_t cur = state.load(std::memory_order_acquire);
        if ((cur & (kExclusive | kReaderMask)) == 0) {
            // Acquire exclusive and decrement waiting-writer count in one atomic CAS.
            const uint64_t next = (cur - kWriterWaitOne) | kExclusive;
            if (state.compare_exchange_weak(cur, next,
                                            std::memory_order_acquire,
                                            std::memory_order_relaxed)) {
                return;
            }
            continue;
        }
        if ((cur & kWaiters) == 0) {
            if (!state.compare_exchange_weak(cur, cur | kWaiters,
                                             std::memory_order_relaxed,
                                             std::memory_order_relaxed)) {
                continue;
            }
            cur |= kWaiters;
        }
        state.wait(cur, std::memory_order_acquire);
    }
}

void lock_shared_slow(std::atomic_ref<uint64_t> state) noexcept {
    for (uint32_t spin = 0; spin < kSrwSpinIters; ++spin) {
        uint64_t cur = state.load(std::memory_order_relaxed);
        if ((cur & (kExclusive | kWriterWaitMask)) == 0) {
            if (state.compare_exchange_weak(cur, cur + 1,
                                            std::memory_order_acquire,
                                            std::memory_order_relaxed)) {
                return;
            }
        }
        cpu_pause_hint();
    }

    const guest_window::ScopedSuspendWritePins suspend_pins;
    for (;;) {
        uint64_t cur = state.load(std::memory_order_acquire);
        if ((cur & (kExclusive | kWriterWaitMask)) == 0) {
            if (state.compare_exchange_weak(cur, cur + 1,
                                            std::memory_order_acquire,
                                            std::memory_order_relaxed)) {
                return;
            }
            continue;
        }
        if ((cur & (kExclusive | kReaderMask)) == 0) {
            // Lock is momentarily free while a waiting writer is waking up to claim it;
            // never park on an unlocked word—yield so the writer acquires immediately.
            std::this_thread::yield();
            continue;
        }
        if ((cur & kWaiters) == 0) {
            if (!state.compare_exchange_weak(cur, cur | kWaiters,
                                             std::memory_order_relaxed,
                                             std::memory_order_relaxed)) {
                continue;
            }
            cur |= kWaiters;
        }
        state.wait(cur, std::memory_order_acquire);
    }
}

}  // namespace

void lock_exclusive(uint64_t& word) noexcept {
    std::atomic_ref<uint64_t> state(word);
    uint64_t expected = 0;
    if (state.compare_exchange_strong(expected, kExclusive,
                                      std::memory_order_acquire,
                                      std::memory_order_relaxed)) [[likely]] {
        return;
    }
    lock_exclusive_slow(state);
}

bool try_lock_exclusive(uint64_t& word) noexcept {
    std::atomic_ref<uint64_t> state(word);
    uint64_t cur = 0;
    if (state.compare_exchange_strong(cur, kExclusive,
                                      std::memory_order_acquire,
                                      std::memory_order_relaxed)) [[likely]] {
        return true;
    }
    for (;;) {
        if ((cur & (kExclusive | kReaderMask)) != 0) {
            return false;
        }
        if (state.compare_exchange_weak(cur, cur | kExclusive,
                                        std::memory_order_acquire,
                                        std::memory_order_relaxed)) {
            return true;
        }
    }
}

void unlock_exclusive(uint64_t& word) noexcept {
    std::atomic_ref<uint64_t> state(word);
    uint64_t expected = kExclusive;
    if (state.compare_exchange_strong(expected, 0,
                                      std::memory_order_release,
                                      std::memory_order_relaxed)) [[likely]] {
        return;
    }
    // Clear exclusive & waiters bits while preserving any waiting-writer count, then wake all.
    state.fetch_and(~(kExclusive | kWaiters), std::memory_order_release);
    state.notify_all();
}

void lock_shared(uint64_t& word) noexcept {
    std::atomic_ref<uint64_t> state(word);
    uint64_t cur = state.load(std::memory_order_relaxed);
    if ((cur & (kExclusive | kWriterWaitMask)) == 0) [[likely]] {
        if (state.compare_exchange_weak(cur, cur + 1,
                                        std::memory_order_acquire,
                                        std::memory_order_relaxed)) [[likely]] {
            return;
        }
    }
    lock_shared_slow(state);
}

bool try_lock_shared(uint64_t& word) noexcept {
    std::atomic_ref<uint64_t> state(word);
    uint64_t cur = state.load(std::memory_order_relaxed);
    for (;;) {
        if ((cur & (kExclusive | kWriterWaitMask)) != 0) {
            return false;
        }
        if (state.compare_exchange_weak(cur, cur + 1,
                                        std::memory_order_acquire,
                                        std::memory_order_relaxed)) {
            return true;
        }
    }
}

void unlock_shared(uint64_t& word) noexcept {
    std::atomic_ref<uint64_t> state(word);
    const uint64_t prev = state.fetch_sub(1, std::memory_order_release);
    if ((prev & kReaderMask) == 1 && (prev & kWaiters) != 0) [[unlikely]] {
        state.fetch_and(~kWaiters, std::memory_order_release);
        state.notify_all();
    }
}

}  // namespace srw_word

void SrwLock::lock_exclusive() noexcept {
    srw_word::lock_exclusive(state_);
}

bool SrwLock::try_lock_exclusive() noexcept {
    return srw_word::try_lock_exclusive(state_);
}

void SrwLock::unlock_exclusive() noexcept {
    srw_word::unlock_exclusive(state_);
}

void SrwLock::lock_shared() noexcept {
    srw_word::lock_shared(state_);
}

bool SrwLock::try_lock_shared() noexcept {
    return srw_word::try_lock_shared(state_);
}

void SrwLock::unlock_shared() noexcept {
    srw_word::unlock_shared(state_);
}

// ---------------------------------------------------------------------------
// XTaskQueue::TaskRing
// ---------------------------------------------------------------------------

void XTaskQueue::TaskRing::push_back(TaskEntry&& entry) {
    if (count_ == buf_.size()) {
        grow();
    }
    const size_t tail = (head_ + count_) & (buf_.size() - 1);
    buf_[tail] = std::move(entry);
    ++count_;
}

XTaskQueue::TaskEntry XTaskQueue::TaskRing::pop_front() {
    TaskEntry out = std::move(buf_[head_]);
    buf_[head_] = TaskEntry{};
    head_ = (head_ + 1) & (buf_.size() - 1);
    --count_;
    return out;
}

void XTaskQueue::TaskRing::drain_into(std::vector<TaskEntry>& out) {
    out.reserve(out.size() + count_);
    while (count_ > 0) {
        out.push_back(pop_front());
    }
}

void XTaskQueue::TaskRing::grow() {
    const size_t new_cap = buf_.empty() ? 64u : buf_.size() * 2u;
    std::vector<TaskEntry> next(new_cap);
    if (count_ > 0) {
        const size_t mask = buf_.size() - 1;
        for (size_t i = 0; i < count_; ++i) {
            next[i] = std::move(buf_[(head_ + i) & mask]);
        }
    }
    buf_.swap(next);
    head_ = 0;
}

// ---------------------------------------------------------------------------
// XTaskQueue
// ---------------------------------------------------------------------------

XTaskQueue::XTaskQueue(DispatchMode work_mode,
                       DispatchMode completion_mode,
                       uint32_t work_threads,
                       bool work_serialized,
                       bool completion_serialized) {
    work_port_.mode = work_mode;
    completion_port_.mode = completion_mode;

    if (work_mode == DispatchMode::ThreadPool) {
        const uint32_t n = work_threads == 0 ? 1u : work_threads;
        work_port_.max_workers = work_serialized ? n : (n > kMaxPoolWorkers ? n : kMaxPoolWorkers);
        start_workers(work_port_, n);
    }
    if (completion_mode == DispatchMode::ThreadPool) {
        completion_port_.max_workers = completion_serialized ? 1u : kMaxPoolWorkers;
        start_workers(completion_port_, 1u);
    }
}

XTaskQueue::~XTaskQueue() {
    // Entries still queued own resources (their callbacks free them): cancel them so every
    // cancellable one runs once with canceled=true instead of being destroyed unrun.
    terminate(true, true);
}

namespace {

// Counts a callback as active for its scope, also when the callback exits by an exception, so a
// terminating queue never waits for a callback that is gone.
template <typename Port>
struct ActiveCallback {
    explicit ActiveCallback(Port& p) : port(p) {}
    ~ActiveCallback() {
        std::lock_guard<std::mutex> lock(port.mutex);
        --port.active_callbacks;
        if (port.active_callbacks == 0 && port.terminated) {
            port.done_cv.notify_all();
        }
    }
    Port& port;
};

// Re-locks `lock` on scope exit, finishes the active callback, and optionally restores `idle`.
// Used by worker_loop and drain_port so consecutive items share a single mutex acquisition.
template <typename Port>
struct ScopedPortRun {
    ScopedPortRun(std::unique_lock<std::mutex>& l, Port& p, bool inc_idle)
        : lock(l), port(p), restore_idle(inc_idle) {}
    ~ScopedPortRun() {
        lock.lock();
        --port.active_callbacks;
        if (restore_idle) {
            ++port.idle;
        }
        if (port.active_callbacks == 0 && port.terminated) {
            port.done_cv.notify_all();
        }
    }
    std::unique_lock<std::mutex>& lock;
    Port& port;
    bool restore_idle;
};

}  // namespace

void XTaskQueue::start_workers(Port& port, uint32_t count) {
    std::lock_guard<std::mutex> lock(port.join_mutex);
    {
        std::lock_guard<std::mutex> state(port.mutex);
        port.idle += count;
        port.worker_count += count;
    }
    port.workers.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        port.workers.emplace_back([this, &port]() { worker_loop(port); });
    }
}

void XTaskQueue::grow_port(Port& port) {
    std::lock_guard<std::mutex> lock(port.join_mutex);
    {
        std::lock_guard<std::mutex> state(port.mutex);
        if (port.terminated || port.queue.size() <= port.idle || port.worker_count >= port.max_workers) {
            return;
        }
        ++port.idle;
        ++port.worker_count;
    }
    port.workers.emplace_back([this, &port]() { worker_loop(port); });
}

void XTaskQueue::worker_loop(Port& port) {
    playgta6::os::name_this_thread(L"pg6-xtask-worker");
    std::unique_lock<std::mutex> lock(port.mutex);
    while (true) {
        if (port.queue.empty()) {
            port.cv.wait(lock, [&]() {
                return !port.queue.empty() || port.terminated;
            });
            if (port.queue.empty()) {
                if (port.terminated) {
                    break;
                }
                continue;
            }
        }
        TaskEntry entry = port.queue.pop_front();
        ++port.active_callbacks;
        --port.idle;
        lock.unlock();

        {
            ScopedPortRun<Port> run(lock, port, /*inc_idle=*/true);
            entry.invoke(false);
            // Release callback captures outside the port lock.
            entry = TaskEntry{};
        }
    }
}

bool XTaskQueue::submit_to_port(Port& port, TaskEntry entry) {
    if (entry.empty()) {
        return false;
    }

    if (port.mode == DispatchMode::Immediate) {
        {
            std::lock_guard<std::mutex> lock(port.mutex);
            if (port.terminated) {
                return false;
            }
            ++port.active_callbacks;
        }
        {
            ActiveCallback<Port> active(port);
            entry.invoke(false);
            entry = TaskEntry{};
        }
        return true;
    }

    bool need_grow = false;
    {
        std::lock_guard<std::mutex> lock(port.mutex);
        if (port.terminated) {
            return false;
        }
        port.queue.push_back(std::move(entry));
        if (port.mode == DispatchMode::ThreadPool &&
            port.queue.size() > port.idle &&
            port.worker_count < port.max_workers) {
            need_grow = true;
        }
    }
    port.cv.notify_one();
    if (need_grow) {
        grow_port(port);
    }
    return true;
}

bool XTaskQueue::submit_work(SimpleCallback cb) {
    if (!cb) {
        return false;
    }
    TaskEntry entry;
    entry.simple_cb = std::move(cb);
    entry.invoke_on_cancel = false;
    return submit_to_port(work_port_, std::move(entry));
}

bool XTaskQueue::submit_work_cancellable(TaskCallback cb) {
    if (!cb) {
        return false;
    }
    TaskEntry entry;
    entry.task_cb = std::move(cb);
    entry.invoke_on_cancel = true;
    return submit_to_port(work_port_, std::move(entry));
}

bool XTaskQueue::submit_work_raw(RawCallback cb, void* context, bool invoke_on_cancel) {
    if (cb == nullptr) {
        return false;
    }
    TaskEntry entry;
    entry.raw_cb = cb;
    entry.raw_ctx = context;
    entry.invoke_on_cancel = invoke_on_cancel;
    return submit_to_port(work_port_, std::move(entry));
}

bool XTaskQueue::submit_completion(SimpleCallback cb) {
    if (!cb) {
        return false;
    }
    TaskEntry entry;
    entry.simple_cb = std::move(cb);
    entry.invoke_on_cancel = false;
    return submit_to_port(completion_port_, std::move(entry));
}

bool XTaskQueue::submit_completion_cancellable(TaskCallback cb) {
    if (!cb) {
        return false;
    }
    TaskEntry entry;
    entry.task_cb = std::move(cb);
    entry.invoke_on_cancel = true;
    return submit_to_port(completion_port_, std::move(entry));
}

bool XTaskQueue::submit_completion_raw(RawCallback cb, void* context, bool invoke_on_cancel) {
    if (cb == nullptr) {
        return false;
    }
    TaskEntry entry;
    entry.raw_cb = cb;
    entry.raw_ctx = context;
    entry.invoke_on_cancel = invoke_on_cancel;
    return submit_to_port(completion_port_, std::move(entry));
}

bool XTaskQueue::dispatch_from_port(Port& port, uint32_t timeout_ms) {
    TaskEntry entry;
    bool have_entry = false;
    {
        std::unique_lock<std::mutex> lock(port.mutex);
        if (!port.queue.empty()) {
            entry = port.queue.pop_front();
            ++port.active_callbacks;
            have_entry = true;
        } else if (timeout_ms == 0 || port.terminated) {
            return false;
        }
    }
    if (!have_entry) {
        const guest_window::ScopedSuspendWritePins suspend_pins;
        std::unique_lock<std::mutex> lock(port.mutex);
        const bool ready = port.cv.wait_for(
            lock,
            std::chrono::milliseconds(timeout_ms),
            [&]() { return !port.queue.empty() || port.terminated; });
        if (!ready || port.queue.empty()) {
            return false;
        }
        entry = port.queue.pop_front();
        ++port.active_callbacks;
    }

    {
        ActiveCallback<Port> active(port);
        entry.invoke(false);
        entry = TaskEntry{};
    }
    return true;
}

bool XTaskQueue::dispatch_work(uint32_t timeout_ms) {
    return dispatch_from_port(work_port_, timeout_ms);
}

bool XTaskQueue::dispatch_completion(uint32_t timeout_ms) {
    return dispatch_from_port(completion_port_, timeout_ms);
}

size_t XTaskQueue::drain_port(Port& port) {
    size_t count = 0;
    std::unique_lock<std::mutex> lock(port.mutex);
    while (!port.queue.empty()) {
        TaskEntry entry = port.queue.pop_front();
        ++port.active_callbacks;
        lock.unlock();
        {
            ScopedPortRun<Port> run(lock, port, /*inc_idle=*/false);
            entry.invoke(false);
            entry = TaskEntry{};
        }
        ++count;
    }
    return count;
}

size_t XTaskQueue::drain_work() {
    return drain_port(work_port_);
}

size_t XTaskQueue::drain_completion() {
    return drain_port(completion_port_);
}

void XTaskQueue::terminate_port(Port& port, bool wait, bool cancel_pending) {
    std::vector<TaskEntry> canceled_entries;
    {
        std::lock_guard<std::mutex> lock(port.mutex);
        port.terminated = true;
        if (cancel_pending) {
            port.queue.drain_into(canceled_entries);
        }
    }
    port.cv.notify_all();

    for (auto& entry : canceled_entries) {
        if (!entry.empty() && entry.invoke_on_cancel) {
            entry.invoke(true);
        }
    }
    canceled_entries.clear();

    if (!wait) {
        return;
    }

    const guest_window::ScopedSuspendWritePins suspend_pins;

    std::vector<std::thread> to_join;
    bool called_from_worker = false;
    const auto self_id = std::this_thread::get_id();
    {
        std::lock_guard<std::mutex> lock(port.join_mutex);
        std::vector<std::thread> remaining;
        for (auto& worker : port.workers) {
            if (!worker.joinable()) {
                continue;
            }
            if (worker.get_id() == self_id) {
                called_from_worker = true;
                remaining.push_back(std::move(worker));
            } else {
                to_join.push_back(std::move(worker));
            }
        }
        port.workers = std::move(remaining);
    }

    for (auto& worker : to_join) {
        worker.join();
    }

    if (!called_from_worker) {
        std::unique_lock<std::mutex> lock(port.mutex);
        port.done_cv.wait(lock, [&]() { return port.active_callbacks == 0; });
    }
}

void XTaskQueue::terminate(bool wait, bool cancel_pending) {
    terminated_.store(true, std::memory_order_release);
    terminate_port(work_port_, wait, cancel_pending);
    terminate_port(completion_port_, wait, cancel_pending);
}

bool XTaskQueue::is_terminated() const {
    return terminated_.load(std::memory_order_acquire);
}

size_t XTaskQueue::pending_work_count() const {
    std::lock_guard<std::mutex> lock(work_port_.mutex);
    return work_port_.queue.size();
}

size_t XTaskQueue::pending_completion_count() const {
    std::lock_guard<std::mutex> lock(completion_port_.mutex);
    return completion_port_.queue.size();
}

}  // namespace playgta6::os
