#include "os/threading.h"
#include "os/guest_window.h"
#include "os/futex_wait.h"
#include "os/runtime_thread_counter.h"
#include "os/thread_name.h"

#include <algorithm>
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
//   bit   31    : kWaiters   (1 when any waiter may be parked in futex_wait_value)
//   bits 32..63 : waiting exclusive writer count (blocks new readers from starving writers)
//
// Lost-wakeup invariant:
// - No thread calls wait(cur) unless (cur & (kExclusive | kReaderMask)) != 0 and (cur & kWaiters) != 0.
// - Acquiring preserves kWaiters; only unlock_exclusive and the last reader in unlock_shared ever
//   clear kWaiters, and both unconditionally call futex_wake_all_value() immediately after clearing it.

namespace srw_word {

namespace {

constexpr uint64_t kReaderMask = (uint64_t{1} << 30) - 1;
constexpr uint64_t kExclusive = uint64_t{1} << 30;
constexpr uint64_t kWaiters = uint64_t{1} << 31;
constexpr uint64_t kWriterWaitOne = uint64_t{1} << 32;
constexpr uint64_t kWriterWaitMask = ~uint64_t{0} << 32;
constexpr uint32_t kSrwSpinIters = 32;

void lock_exclusive_slow(uint64_t& word) noexcept {
    std::atomic_ref<uint64_t> state(word);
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
        futex_wait_value(word, cur);
    }
}

void lock_shared_slow(uint64_t& word) noexcept {
    std::atomic_ref<uint64_t> state(word);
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
        futex_wait_value(word, cur);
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
    lock_exclusive_slow(word);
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
    futex_wake_all_value(word);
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
    lock_shared_slow(word);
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
        futex_wake_all_value(word);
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
// Process-wide shared bounded lazy thread pool for XTaskQueue ThreadPool ports
// ---------------------------------------------------------------------------

struct SharedTaskPoolAccess {
    using Port = XTaskQueue::Port;

    static void run_token(Port& port) {
        XTaskQueue::run_shared_token(port);
    }
};

namespace {

using TaskPort = SharedTaskPoolAccess::Port;

// Thread-local intrusive stack of ports currently executing callbacks on this thread so
// XTaskQueue::terminate(wait=true) called from inside a callback on the same port never
// self-deadlocks.
struct ActivePortFrame {
    TaskPort* port = nullptr;
    ActivePortFrame* prev = nullptr;
};

thread_local ActivePortFrame* t_active_port_head = nullptr;
thread_local bool t_on_shared_pool_worker = false;

size_t count_self_active_on_port(const TaskPort* port) noexcept {
    size_t count = 0;
    for (const ActivePortFrame* f = t_active_port_head; f != nullptr; f = f->prev) {
        if (f->port == port) {
            ++count;
        }
    }
    return count;
}

// Growable power-of-two ring buffer of ready Port pointers (zero allocs on steady-state hot paths).
class PortRing {
public:
    bool empty() const noexcept { return count_ == 0; }
    size_t size() const noexcept { return count_; }

    void push_back(TaskPort* port) {
        if (count_ == buf_.size()) {
            grow();
        }
        const size_t tail = (head_ + count_) & (buf_.size() - 1);
        buf_[tail] = port;
        ++count_;
    }

    TaskPort* pop_front() noexcept {
        TaskPort* out = buf_[head_];
        buf_[head_] = nullptr;
        head_ = (head_ + 1) & (buf_.size() - 1);
        --count_;
        return out;
    }

    size_t erase_all(TaskPort* target) noexcept {
        if (count_ == 0) {
            return 0;
        }
        const size_t mask = buf_.size() - 1;
        size_t kept = 0;
        size_t removed = 0;
        for (size_t i = 0; i < count_; ++i) {
            TaskPort* p = buf_[(head_ + i) & mask];
            if (p == target) {
                ++removed;
            } else {
                buf_[(head_ + kept) & mask] = p;
                ++kept;
            }
        }
        for (size_t i = kept; i < count_; ++i) {
            buf_[(head_ + i) & mask] = nullptr;
        }
        count_ = kept;
        return removed;
    }

private:
    void grow() {
        const size_t new_cap = buf_.empty() ? 32u : buf_.size() * 2u;
        std::vector<TaskPort*> next(new_cap, nullptr);
        if (count_ > 0) {
            const size_t mask = buf_.size() - 1;
            for (size_t i = 0; i < count_; ++i) {
                next[i] = buf_[(head_ + i) & mask];
            }
        }
        buf_.swap(next);
        head_ = 0;
    }

    std::vector<TaskPort*> buf_;
    size_t head_ = 0;
    size_t count_ = 0;
};

class SharedTaskPool {
public:
    static constexpr size_t kMaxWorkers = XTaskQueue::kMaxSharedPoolWorkers;

    static SharedTaskPool& instance() {
        static SharedTaskPool pool;
        return pool;
    }

    void enqueue(TaskPort* port) {
        bool need_grow = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopping_) {
                return;
            }
            ready_.push_back(port);
            ready_count_.store(ready_.size(), std::memory_order_relaxed);
            if (ready_.size() > idle_ && worker_count_ < kMaxWorkers) {
                need_grow = true;
            }
        }
        cv_.notify_one();
        if (need_grow) {
            grow();
        }
    }

    size_t purge_queued(TaskPort* port) {
        std::lock_guard<std::mutex> lock(mutex_);
        const size_t removed = ready_.erase_all(port);
        if (removed != 0) {
            ready_count_.store(ready_.size(), std::memory_order_relaxed);
        }
        return removed;
    }

    bool has_queued_work() const noexcept {
        return ready_count_.load(std::memory_order_relaxed) != 0;
    }

    size_t worker_count() const noexcept {
        return live_workers_.load(std::memory_order_acquire);
    }

    void set_idle_retire_timeout(std::chrono::milliseconds timeout) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            idle_retire_timeout_ =
                timeout.count() > 0 ? timeout : XTaskQueue::kDefaultSharedPoolIdleRetireTimeout;
            ++timeout_gen_;
        }
        cv_.notify_all();
    }

    // Helps execute one queued token if called from a shared worker currently waiting inside
    // terminate_port, preventing pool exhaustion deadlock if all workers terminate other queues.
    bool help_one() {
        TaskPort* port = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (ready_.empty()) {
                return false;
            }
            port = ready_.pop_front();
            ready_count_.store(ready_.size(), std::memory_order_relaxed);
        }
        if (port != nullptr) {
            SharedTaskPoolAccess::run_token(*port);
            return true;
        }
        return false;
    }

    ~SharedTaskPool() {
        std::vector<std::thread> to_join;
        {
            std::lock_guard<std::mutex> join_lock(join_mutex_);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                stopping_ = true;
                exited_ids_.clear();
            }
            cv_.notify_all();
            to_join.swap(workers_);
        }
        for (auto& w : to_join) {
            if (w.joinable()) {
                w.join();
            }
        }
        live_workers_.store(0, std::memory_order_release);
    }

private:
    SharedTaskPool() = default;

    void grow() {
        std::lock_guard<std::mutex> join_lock(join_mutex_);
        std::vector<std::thread> to_join;
        std::vector<std::thread::id> exited;
        bool spawn = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!exited_ids_.empty()) {
                exited.swap(exited_ids_);
            }
            if (!stopping_ && ready_.size() > idle_ && worker_count_ < kMaxWorkers) {
                ++idle_;
                ++worker_count_;
                live_workers_.store(worker_count_, std::memory_order_release);
                spawn = true;
            }
        }
        if (!exited.empty()) {
            for (auto it = workers_.begin(); it != workers_.end();) {
                if (std::find(exited.begin(), exited.end(), it->get_id()) != exited.end()) {
                    to_join.push_back(std::move(*it));
                    it = workers_.erase(it);
                } else {
                    ++it;
                }
            }
        }
        if (spawn) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
        // Retired threads have already broken out of worker_loop() and released mutex_, so joining
        // them here under join_mutex_ cannot deadlock and ensures ~SharedTaskPool() waits for them.
        for (auto& w : to_join) {
            if (w.joinable()) {
                w.join();
            }
        }
    }

    void worker_loop() {
        playgta6::os::ScopedRuntimeWasmThread wasm_thread_scope;
        playgta6::os::name_this_thread(L"pg6-xtask-pool");
        t_on_shared_pool_worker = true;
        std::unique_lock<std::mutex> lock(mutex_);
        while (true) {
            if (ready_.empty()) {
                const uint64_t gen = timeout_gen_;
                const auto timeout = idle_retire_timeout_;
                const bool woken = cv_.wait_for(lock, timeout, [&]() {
                    return !ready_.empty() || stopping_ || timeout_gen_ != gen;
                });
                if (ready_.empty()) {
                    if (stopping_) {
                        if (idle_ > 0) {
                            --idle_;
                        }
                        if (worker_count_ > 0) {
                            --worker_count_;
                        }
                        live_workers_.store(worker_count_, std::memory_order_release);
                        break;
                    }
                    if (!woken) {
                        if (idle_ > 0) {
                            --idle_;
                        }
                        if (worker_count_ > 0) {
                            --worker_count_;
                        }
                        live_workers_.store(worker_count_, std::memory_order_release);
                        exited_ids_.push_back(std::this_thread::get_id());
                        break;
                    }
                    continue;
                }
            }
            TaskPort* port = ready_.pop_front();
            ready_count_.store(ready_.size(), std::memory_order_relaxed);
            --idle_;
            lock.unlock();

            struct IdleRestore {
                std::unique_lock<std::mutex>& lock;
                size_t& idle;
                ~IdleRestore() {
                    lock.lock();
                    ++idle;
                }
            } restore{lock, idle_};

            if (port != nullptr) {
                SharedTaskPoolAccess::run_token(*port);
            }
        }
        t_on_shared_pool_worker = false;
    }

    std::mutex mutex_;
    std::condition_variable cv_;
    PortRing ready_;
    std::atomic<size_t> ready_count_{0};
    size_t idle_ = 0;
    size_t worker_count_ = 0;
    std::chrono::milliseconds idle_retire_timeout_{XTaskQueue::kDefaultSharedPoolIdleRetireTimeout};
    uint64_t timeout_gen_ = 0;
    bool stopping_ = false;
    std::vector<std::thread::id> exited_ids_;

    std::mutex join_mutex_;
    std::vector<std::thread> workers_;
    std::atomic<size_t> live_workers_{0};
};

// Counts a callback as active for its scope, also when the callback exits by an exception, so a
// terminating queue never waits for a callback that is gone.
template <typename Port>
struct ActiveCallback {
    explicit ActiveCallback(Port& p) : port(p), frame{&p, t_active_port_head} {
        t_active_port_head = &frame;
    }
    ~ActiveCallback() {
        t_active_port_head = frame.prev;
        std::lock_guard<std::mutex> lock(port.mutex);
        --port.active_callbacks;
        if (port.active_callbacks == 0 && port.queued_tokens == 0 && port.terminated) {
            port.done_cv.notify_all();
        }
    }
    Port& port;
    ActivePortFrame frame;
};

// Re-locks `lock` on scope exit, finishes the active callback, and optionally restores `idle`.
// Used by dedicated worker_loop and drain_port so consecutive items share a single mutex acquisition.
template <typename Port>
struct ScopedPortRun {
    ScopedPortRun(std::unique_lock<std::mutex>& l, Port& p, bool inc_idle)
        : lock(l), port(p), restore_idle(inc_idle), frame{&p, t_active_port_head} {
        t_active_port_head = &frame;
    }
    ~ScopedPortRun() {
        t_active_port_head = frame.prev;
        lock.lock();
        --port.active_callbacks;
        if (restore_idle) {
            ++port.idle;
        }
        if (port.active_callbacks == 0 && port.queued_tokens == 0 && port.terminated) {
            port.done_cv.notify_all();
        }
    }
    std::unique_lock<std::mutex>& lock;
    Port& port;
    bool restore_idle;
    ActivePortFrame frame;
};

}  // namespace

// ---------------------------------------------------------------------------
// XTaskQueue
// ---------------------------------------------------------------------------

XTaskQueue::XTaskQueue(DispatchMode work_mode,
                       DispatchMode completion_mode,
                       uint32_t work_threads,
                       bool work_serialized,
                       bool completion_serialized) {
    (void)work_threads;
    work_port_.mode = work_mode;
    completion_port_.mode = completion_mode;

    if (work_mode == DispatchMode::ThreadPool || completion_mode == DispatchMode::ThreadPool) {
        // Ensure the shared pool outlives this XTaskQueue during static teardown.
        (void)SharedTaskPool::instance();
    }
    if (work_mode == DispatchMode::ThreadPool) {
        work_port_.use_shared_pool = true;
        work_port_.max_concurrency = work_serialized ? 1u : kMaxSharedPoolWorkers;
    }
    if (completion_mode == DispatchMode::ThreadPool) {
        completion_port_.use_shared_pool = true;
        completion_port_.max_concurrency = completion_serialized ? 1u : kMaxSharedPoolWorkers;
    }
}

XTaskQueue::XTaskQueue(DedicatedPoolTag, uint32_t max_workers) {
    work_port_.mode = DispatchMode::ThreadPool;
    work_port_.use_shared_pool = false;
    work_port_.max_workers = max_workers == 0 ? 1u : max_workers;
    completion_port_.mode = DispatchMode::Manual;
}

std::unique_ptr<XTaskQueue> XTaskQueue::create_dedicated_pool(uint32_t max_workers) {
    return std::unique_ptr<XTaskQueue>(new XTaskQueue(DedicatedPoolTag{}, max_workers));
}

size_t XTaskQueue::shared_pool_worker_count() {
    return SharedTaskPool::instance().worker_count();
}

void XTaskQueue::set_shared_pool_idle_retire_timeout_for_tests(std::chrono::milliseconds timeout) {
    SharedTaskPool::instance().set_idle_retire_timeout(timeout);
}

XTaskQueue::~XTaskQueue() {
    // Entries still queued own resources (their callbacks free them): cancel them so every
    // cancellable one runs once with canceled=true instead of being destroyed unrun.
    terminate(true, true);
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

void XTaskQueue::run_shared_token(Port& port) {
    std::unique_lock<std::mutex> lock(port.mutex);
    --port.queued_tokens;

    constexpr size_t kMaxBurstWhenContended = 1;
    size_t ran = 0;

    while (!port.queue.empty()) {
        TaskEntry entry = port.queue.pop_front();
        ++port.active_callbacks;
        lock.unlock();

        struct SharedRunGuard {
            std::unique_lock<std::mutex>& lock;
            Port& port;
            ActivePortFrame frame;
            bool committed = false;

            SharedRunGuard(std::unique_lock<std::mutex>& l, Port& p)
                : lock(l), port(p), frame{&p, t_active_port_head} {
                t_active_port_head = &frame;
            }
            ~SharedRunGuard() {
                t_active_port_head = frame.prev;
                if (!committed) {
                    lock.lock();
                    --port.active_callbacks;
                    bool need_requeue = false;
                    if (!port.queue.empty() &&
                        port.queued_tokens < port.queue.size() &&
                        (port.active_callbacks + port.queued_tokens) < port.max_concurrency) {
                        ++port.queued_tokens;
                        need_requeue = true;
                    }
                    if (port.terminated && port.active_callbacks == 0 && port.queued_tokens == 0) {
                        port.done_cv.notify_all();
                    }
                    lock.unlock();
                    if (need_requeue) {
                        SharedTaskPool::instance().enqueue(&port);
                    }
                }
            }
        };

        {
            SharedRunGuard guard(lock, port);
            entry.invoke(false);
            // Release callback captures outside the port lock.
            entry = TaskEntry{};
            lock.lock();
            --port.active_callbacks;
            guard.committed = true;
        }

        ++ran;

        if (!port.queue.empty()) {
            if (SharedTaskPool::instance().has_queued_work() && ran >= kMaxBurstWhenContended) {
                bool need_requeue = false;
                if (port.queued_tokens < port.queue.size() &&
                    (port.active_callbacks + port.queued_tokens) < port.max_concurrency) {
                    ++port.queued_tokens;
                    need_requeue = true;
                }
                if (port.terminated && port.active_callbacks == 0 && port.queued_tokens == 0) {
                    port.done_cv.notify_all();
                }
                lock.unlock();
                if (need_requeue) {
                    SharedTaskPool::instance().enqueue(&port);
                }
                return;
            }
            continue;
        }
        break;
    }

    if (port.terminated && port.active_callbacks == 0 && port.queued_tokens == 0) {
        port.done_cv.notify_all();
    }
}

void XTaskQueue::worker_loop(Port& port) {
    playgta6::os::ScopedRuntimeWasmThread wasm_thread_scope;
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

    if (port.use_shared_pool) {
        bool push_token = false;
        {
            std::lock_guard<std::mutex> lock(port.mutex);
            if (port.terminated) {
                return false;
            }
            port.queue.push_back(std::move(entry));
            if ((port.active_callbacks + port.queued_tokens) < port.max_concurrency &&
                port.queued_tokens < port.queue.size()) {
                ++port.queued_tokens;
                push_token = true;
            }
        }
        if (push_token) {
            SharedTaskPool::instance().enqueue(&port);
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

    if (port.use_shared_pool && cancel_pending) {
        const size_t purged = SharedTaskPool::instance().purge_queued(&port);
        if (purged != 0) {
            std::lock_guard<std::mutex> lock(port.mutex);
            port.queued_tokens = (port.queued_tokens >= purged) ? (port.queued_tokens - purged) : 0u;
            if (port.active_callbacks == 0 && port.queued_tokens == 0) {
                port.done_cv.notify_all();
            }
        }
    }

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

    if (port.use_shared_pool) {
        const size_t self_active = count_self_active_on_port(&port);
        if (self_active == 0) {
            std::unique_lock<std::mutex> lock(port.mutex);
            while (port.active_callbacks != 0 || port.queued_tokens != 0) {
                if (t_on_shared_pool_worker) {
                    lock.unlock();
                    if (SharedTaskPool::instance().help_one()) {
                        lock.lock();
                        continue;
                    }
                    lock.lock();
                    if (port.active_callbacks == 0 && port.queued_tokens == 0) {
                        break;
                    }
                    port.done_cv.wait_for(lock, std::chrono::milliseconds(1), [&]() {
                        return port.active_callbacks == 0 && port.queued_tokens == 0;
                    });
                } else {
                    port.done_cv.wait(lock, [&]() {
                        return port.active_callbacks == 0 && port.queued_tokens == 0;
                    });
                }
            }
        }
        return;
    }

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

// ---------------------------------------------------------------------------
// DelayTimer (shared lazy timer thread)
// ---------------------------------------------------------------------------

DelayTimer& DelayTimer::instance() {
    static DelayTimer timer;
    return timer;
}

DelayTimer::~DelayTimer() {
    shutdown(false);
}

void DelayTimer::schedule(uint64_t group_tag, uint64_t item_tag, uint32_t delay_ms, Callback cb) {
    if (!cb) {
        return;
    }
    const auto due = std::chrono::steady_clock::now() + std::chrono::milliseconds(delay_ms);
    std::vector<std::thread> to_join;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!retired_.empty()) {
            to_join.swap(retired_);
        }
        if (!running_) {
            if (thread_.joinable() && thread_.get_id() != std::this_thread::get_id()) {
                to_join.push_back(std::move(thread_));
            }
            stop_ = false;
            running_ = true;
            thread_ = std::thread([this]() { run(); });
        }
        const bool wake = items_.empty() || due < items_.begin()->first;
        items_.emplace(due, Item{group_tag, item_tag, std::move(cb)});
        if (wake) {
            cv_.notify_one();
        }
    }
    for (auto& old : to_join) {
        if (old.joinable()) {
            old.join();
        }
    }
}

void DelayTimer::cancel_matching(uint64_t group_tag, uint64_t item_tag, bool invoke_canceled) {
    std::vector<Item> canceled;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto it = items_.begin(); it != items_.end();) {
            if (it->second.group_tag == group_tag &&
                (item_tag == 0 || it->second.item_tag == item_tag)) {
                canceled.push_back(std::move(it->second));
                it = items_.erase(it);
            } else {
                ++it;
            }
        }
        if (!canceled.empty()) {
            cv_.notify_all();
        }
    }
    if (invoke_canceled) {
        for (Item& item : canceled) {
            if (item.cb) {
                item.cb(true);
            }
        }
    }
    // Otherwise `canceled` drops out of scope outside mutex_, running callback capture destructors.
}

void DelayTimer::shutdown(bool invoke_canceled) {
    std::vector<Item> pending;
    std::vector<std::thread> to_join;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
        running_ = false;
        for (auto& [due, item] : items_) {
            (void)due;
            pending.push_back(std::move(item));
        }
        items_.clear();
        if (!retired_.empty()) {
            to_join.swap(retired_);
        }
        if (thread_.joinable() && thread_.get_id() != std::this_thread::get_id()) {
            to_join.push_back(std::move(thread_));
        }
        cv_.notify_all();
    }
    for (auto& old : to_join) {
        if (old.joinable()) {
            old.join();
        }
    }
    if (invoke_canceled) {
        for (Item& item : pending) {
            if (item.cb) {
                item.cb(true);
            }
        }
    }
}

bool DelayTimer::thread_running() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return running_;
}

void DelayTimer::set_idle_retire_timeout_for_tests(std::chrono::milliseconds timeout) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        idle_retire_timeout_ = timeout.count() > 0 ? timeout : kDefaultIdleRetireTimeout;
        ++timeout_gen_;
    }
    cv_.notify_all();
}

void DelayTimer::run() {
    playgta6::os::ScopedRuntimeWasmThread wasm_thread_scope;
    playgta6::os::name_this_thread(L"pg6-delay-timer");
    std::unique_lock<std::mutex> lock(mutex_);
    while (!stop_) {
        if (items_.empty()) {
            const uint64_t gen = timeout_gen_;
            const auto timeout = idle_retire_timeout_;
            const bool woken = cv_.wait_for(lock, timeout, [this, gen]() {
                return stop_ || !items_.empty() || timeout_gen_ != gen;
            });
            if (!woken && !stop_ && items_.empty()) {
                running_ = false;
                if (thread_.joinable() && thread_.get_id() == std::this_thread::get_id()) {
                    retired_.push_back(std::move(thread_));
                }
                return;
            }
            continue;
        }
        auto it = items_.begin();
        const auto due = it->first;
        if (std::chrono::steady_clock::now() < due) {
            cv_.wait_until(lock, due);
            continue;
        }
        Item item = std::move(it->second);
        items_.erase(it);
        lock.unlock();
        if (item.cb) {
            item.cb(false);
            item.cb = {};
        }
        lock.lock();
    }
}

}  // namespace playgta6::os
