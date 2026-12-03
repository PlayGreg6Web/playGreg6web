#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace playgta6::os {

// Win32 / Xbox Thread Local Storage slot table (TlsAlloc / TlsFree / TlsGetValue / TlsSetValue).
// Supports up to 1024 concurrent slots with per-thread isolation and generation-tracked slot reuse.
class TlsTable {
public:
    static constexpr uint32_t kMaxSlots = 1024;
    static constexpr uint32_t kInvalidIndex = 0xFFFFFFFFu;

    TlsTable();
    ~TlsTable() = default;

    TlsTable(const TlsTable&) = delete;
    TlsTable& operator=(const TlsTable&) = delete;

    // Allocates a free TLS slot and initializes its value to nullptr on all threads.
    // Returns kInvalidIndex if all kMaxSlots are in use.
    uint32_t tls_alloc();

    // Frees a previously allocated TLS slot. Returns false if index is invalid or unallocated.
    bool tls_free(uint32_t index);

    // Returns the calling thread's value for slot `index`, or nullptr if invalid/unallocated/unset.
    void* tls_get(uint32_t index) const;

    // Sets the calling thread's value for slot `index`. Returns false if invalid/unallocated.
    bool tls_set(uint32_t index, void* value);

    uint32_t allocated_count() const;

private:
    uint64_t table_id_ = 0;
    mutable std::mutex alloc_mutex_;
    // Encodes (generation << 1) | allocated_bit for lock-free tls_get/tls_set validation.
    std::array<std::atomic<uint64_t>, kMaxSlots> slot_state_{};
    std::atomic<uint32_t> allocated_count_{0};
};

// Low-level lock-free 64-bit atomic SRWLock primitives operating directly on an 8-byte-aligned
// 64-bit state word (0 = unlocked). Shared by playgta6::os::SrwLock and in-place Win32 Pg6SrwLock.
namespace srw_word {
void lock_exclusive(uint64_t& word) noexcept;
bool try_lock_exclusive(uint64_t& word) noexcept;
void unlock_exclusive(uint64_t& word) noexcept;
void lock_shared(uint64_t& word) noexcept;
bool try_lock_shared(uint64_t& word) noexcept;
void unlock_shared(uint64_t& word) noexcept;
}  // namespace srw_word

// Win32 / Xbox Slim Reader/Writer Lock (SRWLOCK) backed by a single 64-bit atomic word + futex
// wait/wake (os/futex_wait.h; lock-free uncontended fast path, true parallel readers, writer-fair).
// Also satisfies C++ Lockable and SharedLockable for std::unique_lock / std::shared_lock.
class SrwLock {
public:
    SrwLock() = default;
    ~SrwLock() = default;

    SrwLock(const SrwLock&) = delete;
    SrwLock& operator=(const SrwLock&) = delete;

    void lock_exclusive() noexcept;
    bool try_lock_exclusive() noexcept;
    void unlock_exclusive() noexcept;

    void lock_shared() noexcept;
    bool try_lock_shared() noexcept;
    void unlock_shared() noexcept;

    // Standard Lockable interface aliases.
    void lock() noexcept { lock_exclusive(); }
    bool try_lock() noexcept { return try_lock_exclusive(); }
    void unlock() noexcept { unlock_exclusive(); }

private:
    alignas(8) uint64_t state_ = 0;
};

// Xbox GDK XTaskQueue shim with separate Work and Completion ports.
// Supports Manual dispatch, shared bounded ThreadPool worker draining, and Immediate execution.
class XTaskQueue {
public:
    enum class DispatchMode {
        Manual,
        ThreadPool,
        Immediate,
    };

    using SimpleCallback = std::function<void()>;
    using TaskCallback = std::function<void(bool canceled)>;
    using RawCallback = void (*)(void* context, bool canceled);

    // Upper bound on process-wide shared XTaskQueue worker threads (lazy-started on first submit).
    static constexpr size_t kMaxSharedPoolWorkers = 4;
    // Default idle timeout after which unused shared XTaskQueue workers retire cleanly (#2419, #663).
    static constexpr std::chrono::milliseconds kDefaultSharedPoolIdleRetireTimeout{2000};

    explicit XTaskQueue(DispatchMode work_mode = DispatchMode::Manual,
                        DispatchMode completion_mode = DispatchMode::Manual,
                        uint32_t work_threads = 1,
                        bool work_serialized = false,
                        bool completion_serialized = false);
    ~XTaskQueue();

    // Creates a work-only queue backed by a dedicated, lazily-grown pool bounded to `max_workers`
    // threads (0 threads until first submit; all workers joined by terminate(true, ...)).
    // Used by win32_sync's Vista thread pool so set_thread_pool_max_threads(N) enforces an exact
    // per-pool worker ceiling.
    static std::unique_ptr<XTaskQueue> create_dedicated_pool(uint32_t max_workers);

    // Current number of live worker threads in the process-wide shared XTaskQueue pool.
    static size_t shared_pool_worker_count();

    // Test hook: overrides the shared pool's idle retirement timeout (<= 0 resets to default).
    static void set_shared_pool_idle_retire_timeout_for_tests(std::chrono::milliseconds timeout);

    XTaskQueue(const XTaskQueue&) = delete;
    XTaskQueue& operator=(const XTaskQueue&) = delete;

    bool submit_work(SimpleCallback cb);
    bool submit_work_cancellable(TaskCallback cb);
    bool submit_work_raw(RawCallback cb, void* context, bool invoke_on_cancel = true);

    bool submit_completion(SimpleCallback cb);
    bool submit_completion_cancellable(TaskCallback cb);
    bool submit_completion_raw(RawCallback cb, void* context, bool invoke_on_cancel = true);

    // Pops and executes at most one queued item from the respective port.
    // If timeout_ms > 0, waits up to timeout_ms milliseconds for an item to arrive.
    bool dispatch_work(uint32_t timeout_ms = 0);
    bool dispatch_completion(uint32_t timeout_ms = 0);

    // Non-blocking drain of all currently queued items on the calling thread.
    size_t drain_work();
    size_t drain_completion();

    // Stops accepting new callbacks. When cancel_pending is true, pending queued callbacks
    // are canceled (cancellable callbacks are invoked with canceled=true).
    // When wait is true, joins worker threads and waits for in-flight callbacks to finish.
    void terminate(bool wait = true, bool cancel_pending = false);

    bool is_terminated() const;
    size_t pending_work_count() const;
    size_t pending_completion_count() const;

private:
    struct TaskEntry {
        RawCallback raw_cb = nullptr;
        void* raw_ctx = nullptr;
        SimpleCallback simple_cb;
        TaskCallback task_cb;
        bool invoke_on_cancel = false;

        bool empty() const noexcept {
            return raw_cb == nullptr && !simple_cb && !task_cb;
        }

        void invoke(bool canceled) {
            if (raw_cb != nullptr) {
                raw_cb(raw_ctx, canceled);
            } else if (task_cb) {
                task_cb(canceled);
            } else if (simple_cb && !canceled) {
                simple_cb();
            }
        }
    };

    // Growable power-of-two ring buffer: avoids per-push/pop heap allocations (especially on MSVC
    // where std::deque allocates 1-element blocks for structs > 8 bytes).
    class TaskRing {
    public:
        bool empty() const noexcept { return count_ == 0; }
        size_t size() const noexcept { return count_; }

        void push_back(TaskEntry&& entry);
        TaskEntry pop_front();
        void drain_into(std::vector<TaskEntry>& out);

    private:
        void grow();

        std::vector<TaskEntry> buf_;
        size_t head_ = 0;
        size_t count_ = 0;
    };

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)  // intentional cache-line alignment padding
#endif
    struct alignas(64) Port {
        DispatchMode mode = DispatchMode::Manual;
        bool use_shared_pool = false;
        mutable std::mutex mutex;
        std::condition_variable cv;
        std::condition_variable done_cv;
        TaskRing queue;
        size_t active_callbacks = 0;
        bool terminated = false;
        // Shared-pool scheduling state (when use_shared_pool == true):
        size_t queued_tokens = 0;
        size_t max_concurrency = 1;
        // Dedicated-pool state (only for create_dedicated_pool):
        std::mutex join_mutex;
        std::vector<std::thread> workers;
        size_t idle = 0;
        size_t worker_count = 0;
        size_t max_workers = 1;
    };
#ifdef _MSC_VER
#pragma warning(pop)
#endif

    struct DedicatedPoolTag {};
    XTaskQueue(DedicatedPoolTag, uint32_t max_workers);

    friend struct SharedTaskPoolAccess;

    void grow_port(Port& port);
    static void run_shared_token(Port& port);

    bool submit_to_port(Port& port, TaskEntry entry);
    bool dispatch_from_port(Port& port, uint32_t timeout_ms);
    size_t drain_port(Port& port);
    void worker_loop(Port& port);
    void terminate_port(Port& port, bool wait, bool cancel_pending);

    Port work_port_;
    Port completion_port_;
    std::atomic<bool> terminated_{false};
};

// Process-wide shared lazy timer thread for delayed callbacks (XAsyncSchedule,
// XTaskQueueSubmitDelayedCallback). Spawns 0 threads until the first delayed item is scheduled,
// keeps at most 1 timer thread across all subsystems, and supports tag-based cancellation.
class DelayTimer {
public:
    using Callback = std::function<void(bool canceled)>;
    static constexpr std::chrono::milliseconds kDefaultIdleRetireTimeout{2000};

    static DelayTimer& instance();

    void schedule(uint64_t group_tag, uint64_t item_tag, uint32_t delay_ms, Callback cb);

    // Cancels pending items matching `group_tag` (and `item_tag` when non-zero).
    // If `invoke_canceled` is true, invokes each canceled callback with `canceled=true` outside
    // the timer lock; otherwise drops them outside the lock so RAII cleanup runs cleanly.
    void cancel_matching(uint64_t group_tag, uint64_t item_tag, bool invoke_canceled);

    // Stops and joins the timer thread cleanly (also dropping or canceling pending items).
    void shutdown(bool invoke_canceled = false);

    bool thread_running() const;

    // Test hook: overrides the idle retirement timeout (<= 0 resets to default).
    void set_idle_retire_timeout_for_tests(std::chrono::milliseconds timeout);

private:
    DelayTimer() = default;
    ~DelayTimer();
    DelayTimer(const DelayTimer&) = delete;
    DelayTimer& operator=(const DelayTimer&) = delete;

    struct Item {
        uint64_t group_tag = 0;
        uint64_t item_tag = 0;
        Callback cb;
    };

    void run();

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::multimap<std::chrono::steady_clock::time_point, Item> items_;
    std::thread thread_;
    std::vector<std::thread> retired_;
    std::chrono::milliseconds idle_retire_timeout_{kDefaultIdleRetireTimeout};
    uint64_t timeout_gen_ = 0;
    bool running_ = false;
    bool stop_ = false;
};

}  // namespace playgta6::os
