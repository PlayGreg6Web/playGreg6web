#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace playgta6::os::scarlett::dstorage {

// Wave 4 / R11 P0.1 sliding-window & worker-pool policy defaults (#2419).
inline constexpr size_t kSlidingWindowDefaultMaxRequests = 256u;
inline constexpr uint64_t kSlidingWindowDefaultMaxSourceBytes = 32ull * 1024ull * 1024ull;

inline constexpr uint32_t kPipelineDefaultDStorageWorkerThreads = 6u;
inline constexpr uint32_t kPipelineWasmBurstWorkerLimit = 8u;
inline constexpr uint32_t kPipelineWasmBurstRuntimeThreadCeiling = 20u;
inline constexpr uint32_t kPipelineWasmBurstIdleRetireTimeoutMs = 15000u;
inline constexpr uint32_t kPipelineNativeBurstIdleRetireTimeoutMs = 250u;
inline constexpr uint32_t kPipelineWasmIdleRetireTimeoutMs = 15000u;
inline constexpr uint32_t kPipelineNativeIdleRetireTimeoutMs = 10000u;
inline constexpr uint32_t kPipelineWasmReadBatchDepth = 8u;
inline constexpr uint32_t kPipelineMaxReadBatchDepth = 8u;
inline constexpr size_t kPipelineMaxBatchStagingSlots = 16u;  // matches os::kHttpfsMaxReadv

inline constexpr size_t kPipelinePrefetchMaxSpans = 8u;
inline constexpr uint64_t kPipelinePrefetchMaxBytes = 4ull * 1024ull * 1024ull;
inline constexpr size_t kPipelineMaxRetainedStagingBytes = 4u * 1024u * 1024u;
inline constexpr size_t kPipelineMaxRetainedBatchSlotBytes = 1u * 1024u * 1024u;

enum class QueueItemKind : uint8_t {
    Request = 0,
    Status = 1,
    Signal = 2,
};

struct AddressRange {
    uint64_t start = 0;
    uint64_t end = 0;  // exclusive, clamped on overflow to UINT64_MAX
};

struct PlannedItemDesc {
    QueueItemKind kind = QueueItemKind::Request;
    bool cancelled = false;
    bool has_error = false;
    bool source_memory = false;
    bool physical_pages = false;
    uint64_t source_va = 0;
    uint64_t source_size = 0;
    uint64_t dst_va = 0;
    uint64_t dst_size = 0;
};

struct BatchPlanLimits {
    size_t max_requests = kSlidingWindowDefaultMaxRequests;
    uint64_t max_source_bytes = kSlidingWindowDefaultMaxSourceBytes;
};

enum class PlanDecision : uint8_t {
    Accept = 0,
    StopCapacity,
    StopOverlap,
};

// Cross-fence sliding-window batch planner (#2419 P0.1).
// Collects requests and intermediate Status/Signal fences into one execution window up to
// `max_requests` (default 256) and `max_source_bytes` (default 32 MiB), stopping ONLY on
// window capacity or an address hazard (WAW destination overlap, RAW/WAR with SourceMemory,
// or duplicate physical-page array VA). Reusable across batches with zero hot-path allocations.
class DStorageBatchPlanner {
public:
    DStorageBatchPlanner() = default;

    void reset() noexcept;
    void reserve(size_t capacity);
    void trim(size_t max_retained_entries = 1024u);
    void release();

    PlanDecision try_accept(const PlannedItemDesc& item, const BatchPlanLimits& limits);

    size_t request_count() const noexcept { return req_count_; }
    uint64_t request_bytes() const noexcept { return req_bytes_; }
    size_t fence_count() const noexcept { return fence_count_; }
    size_t item_count() const noexcept { return item_count_; }

    static AddressRange make_range(uint64_t base, uint64_t size) noexcept;
    static bool ranges_overlap(AddressRange a, AddressRange b) noexcept;

private:
    bool overlaps_dst(AddressRange candidate) const noexcept;
    bool overlaps_src(AddressRange candidate) const noexcept;
    bool has_phys_array(uint64_t va) const noexcept;

    std::vector<AddressRange> dst_ranges_;
    std::vector<AddressRange> src_ranges_;
    std::vector<uint64_t> phys_array_vas_;
    uint64_t min_dst_ = UINT64_MAX;
    uint64_t max_dst_ = 0;
    uint64_t min_src_ = UINT64_MAX;
    uint64_t max_src_ = 0;
    size_t req_count_ = 0;
    uint64_t req_bytes_ = 0;
    size_t fence_count_ = 0;
    size_t item_count_ = 0;
};

// Zero-allocation callback table for FifoFenceTracker.
struct FifoCallbacks {
    using RequestDoneFn = void (*)(void* ctx, size_t index, int32_t hr, bool cancelled);
    using StatusFn = void (*)(void* ctx, size_t index, int32_t hr_since_fence);
    using SignalFn = void (*)(void* ctx, size_t index);

    void* ctx = nullptr;
    RequestDoneFn on_request_done = nullptr;
    StatusFn on_status = nullptr;
    SignalFn on_signal = nullptr;
};

// Exact FIFO completion-head tracker for out-of-order parallel window execution (#2419 P0.1).
// Workers mark arbitrary request indices complete as soon as each request finishes; a lock-free
// serialized drainer advances `completed_head` monotonically in exact FIFO submission order,
// immediately releasing crossed Status (with exact per-segment `hr_since_fence`) and Signal
// items without waiting for later items in the window to complete.
class FifoFenceTracker {
public:
    FifoFenceTracker() = default;
    ~FifoFenceTracker() = default;
    FifoFenceTracker(const FifoFenceTracker&) = delete;
    FifoFenceTracker& operator=(const FifoFenceTracker&) = delete;

    void begin_batch(size_t count, int32_t initial_hr_since_fence);
    void configure_item(size_t index, QueueItemKind kind, bool cancelled) noexcept;
    // Marks an item done before parallel workers start (e.g. cancelled, validation error, zero-byte).
    void mark_completed_upfront(size_t index, int32_t hr) noexcept;

    // Marks request `index` complete with `hr` and immediately drains any ready FIFO prefix.
    void complete_item(size_t index, int32_t hr, const FifoCallbacks& cb);
    // Advances `completed_head` across any leading fences / already-completed items.
    void drain(const FifoCallbacks& cb);
    // Final drain at the end of a window.
    void finish(const FifoCallbacks& cb);

    size_t completed_head() const noexcept { return head_.load(std::memory_order_acquire); }
    int32_t hr_since_fence() const noexcept { return hr_since_fence_; }
    size_t count() const noexcept { return count_; }

    void trim(size_t max_retained_items = 1024u);
    void release();

private:
    static constexpr uint32_t kDrainActive = 1u << 0;
    static constexpr uint32_t kDrainDirty = 1u << 1;

    void ensure_capacity(size_t count);

    std::unique_ptr<std::atomic<uint8_t>[]> completed_;
    size_t completed_cap_ = 0;
    std::vector<int32_t> results_;
    std::vector<QueueItemKind> kinds_;
    std::vector<uint8_t> cancelled_;
    size_t count_ = 0;
    std::atomic<size_t> head_{0};
    std::atomic<uint32_t> drain_state_{0};
    int32_t hr_since_fence_ = 0;  // S_OK_HR; mutated strictly by active drainer
};

// Selects the `readv` span group size for a file-read batch.
// Enables `readv` whenever the transport supports it and there are at least 2 spans (removing
// the overly restrictive `spans.size() > max_workers` guard that disabled `readv` on small batches).
size_t compute_readv_group_size(bool supports_readv,
                                size_t span_count,
                                uint32_t read_batch_depth,
                                size_t max_read_batch_depth,
                                size_t max_httpfs_readv) noexcept;

// Reusable uninitialized byte staging buffer with bounded retention (zero-init avoided on resize).
class BoundedStagingBuffer {
public:
    BoundedStagingBuffer() = default;
    ~BoundedStagingBuffer() = default;
    BoundedStagingBuffer(const BoundedStagingBuffer&) = delete;
    BoundedStagingBuffer& operator=(const BoundedStagingBuffer&) = delete;
    BoundedStagingBuffer(BoundedStagingBuffer&&) noexcept = default;
    BoundedStagingBuffer& operator=(BoundedStagingBuffer&&) noexcept = default;

    bool resize(size_t n) noexcept;
    void trim(size_t max_retained) noexcept;
    void release() noexcept;

    uint8_t* data() noexcept { return ptr_.get(); }
    const uint8_t* data() const noexcept { return ptr_.get(); }
    size_t size() const noexcept { return size_; }
    size_t capacity() const noexcept { return cap_; }

private:
    std::unique_ptr<uint8_t[]> ptr_;
    size_t size_ = 0;
    size_t cap_ = 0;
};

// Reusable thread-local staging buffers so blocking I/O never holds guest_window::WritePin (#2419 P1.3).
BoundedStagingBuffer& thread_dstorage_read_staging() noexcept;
std::array<BoundedStagingBuffer, kPipelineMaxBatchStagingSlots>& thread_dstorage_batch_staging() noexcept;

// Copies `size` bytes from host staging `src` into CPU-window guest address `window_va`,
// holding guest_window::WritePin strictly around the microsecond memcpy and updating write marks.
// If `window_va` relocated while blocking I/O was in flight, writes into the newly mapped live frame.
void copy_staged_to_window_pinned(uint64_t window_va, void* fallback_dst, const uint8_t* src, size_t size) noexcept;

// RAII staging helper for single blocking reads whose caller passed a CPU-window host pointer.
// Redirects blocking I/O into thread-local staging with ZERO WritePin held, commits via
// copy_staged_to_window_pinned() on success, and trims retained staging on scope exit.
class ScopedWindowReadDst {
public:
    ScopedWindowReadDst(void* dst, size_t size) noexcept;
    ~ScopedWindowReadDst() noexcept;
    ScopedWindowReadDst(const ScopedWindowReadDst&) = delete;
    ScopedWindowReadDst& operator=(const ScopedWindowReadDst&) = delete;

    bool ok() const noexcept { return ok_; }
    bool staged() const noexcept { return stage_ != nullptr; }
    void* io_dst() const noexcept { return io_dst_; }
    uint64_t window_va() const noexcept { return window_va_; }
    void commit() noexcept;

private:
    void* fallback_dst_ = nullptr;
    void* io_dst_ = nullptr;
    size_t size_ = 0;
    uint64_t window_va_ = 0;
    BoundedStagingBuffer* stage_ = nullptr;
    bool ok_ = true;
};

// RAII staging helper for batched readv calls with up to kPipelineMaxBatchStagingSlots entries.
class ScopedWindowBatchStaging {
public:
    ScopedWindowBatchStaging() noexcept;
    ~ScopedWindowBatchStaging() noexcept;
    ScopedWindowBatchStaging(const ScopedWindowBatchStaging&) = delete;
    ScopedWindowBatchStaging& operator=(const ScopedWindowBatchStaging&) = delete;

    // Prepares slot `slot` for `dst`/`size`. Returns false only on OOM for a window destination.
    bool prepare(size_t slot, void* dst, size_t size, void** out_io_dst) noexcept;
    // Commits staged bytes into the live window frame with a microsecond WritePin (no-op if unstaged).
    void commit(size_t slot, void* fallback_dst, size_t size) noexcept;

private:
    std::array<BoundedStagingBuffer, kPipelineMaxBatchStagingSlots>& bufs_;
    std::array<uint64_t, kPipelineMaxBatchStagingSlots> window_vas_{};
};

// RAII guard for XMem physical-page busy_pages membership across unlocked bulk memcpy (#2419 P1.3).
// Reacquires `lock` if unlocked, erases all claimed handles from `busy_pages`, and notifies `cv`.
class ScopedBusyPageSet {
public:
    ScopedBusyPageSet(std::unordered_set<uint64_t>& busy_pages,
                      std::condition_variable& cv,
                      std::unique_lock<std::mutex>& lock) noexcept
        : busy_pages_(busy_pages), cv_(cv), lock_(lock) {}
    ~ScopedBusyPageSet() { release(); }
    ScopedBusyPageSet(const ScopedBusyPageSet&) = delete;
    ScopedBusyPageSet& operator=(const ScopedBusyPageSet&) = delete;

    void reserve(size_t n) { handles_.reserve(n); }
    void claim_locked(uint64_t handle) {
        if (busy_pages_.insert(handle).second) {
            handles_.push_back(handle);
        }
    }
    void release() {
        if (handles_.empty()) {
            return;
        }
        if (!lock_.owns_lock()) {
            lock_.lock();
        }
        for (uint64_t h : handles_) {
            busy_pages_.erase(h);
        }
        handles_.clear();
        cv_.notify_all();
    }

private:
    std::unordered_set<uint64_t>& busy_pages_;
    std::condition_variable& cv_;
    std::unique_lock<std::mutex>& lock_;
    std::vector<uint64_t> handles_;
};

// Growable power-of-two circular ring (avoids per-node std::deque allocations on MSVC).
template <typename T>
class CircularRing {
public:
    bool empty() const noexcept { return count_ == 0u; }
    size_t size() const noexcept { return count_; }

    void push_back(T&& v) {
        if (count_ == buf_.size()) {
            grow();
        }
        const size_t tail = (head_ + count_) & (buf_.size() - 1u);
        buf_[tail] = std::move(v);
        ++count_;
    }

    const T& front() const { return buf_[head_]; }
    const T& at(size_t offset) const { return buf_[(head_ + offset) & (buf_.size() - 1u)]; }

    T pop_front() {
        T out = std::move(buf_[head_]);
        head_ = (head_ + 1u) & (buf_.size() - 1u);
        --count_;
        return out;
    }

    T pop_at(size_t offset) {
        if (offset == 0u) {
            return pop_front();
        }
        const size_t mask = buf_.size() - 1u;
        T out = std::move(buf_[(head_ + offset) & mask]);
        for (size_t i = offset; i > 0u; --i) {
            buf_[(head_ + i) & mask] = std::move(buf_[(head_ + i - 1u) & mask]);
        }
        head_ = (head_ + 1u) & mask;
        --count_;
        return out;
    }

    template <typename Fn>
    void for_each(Fn&& fn) {
        if (count_ == 0u) {
            return;
        }
        const size_t mask = buf_.size() - 1u;
        for (size_t i = 0; i < count_; ++i) {
            fn(buf_[(head_ + i) & mask]);
        }
    }

    void swap(CircularRing& other) noexcept {
        buf_.swap(other.buf_);
        std::swap(head_, other.head_);
        std::swap(count_, other.count_);
    }

private:
    void grow() {
        const size_t next_cap = buf_.empty() ? 16u : (buf_.size() * 2u);
        std::vector<T> grown(next_cap);
        if (count_ != 0u) {
            const size_t mask = buf_.size() - 1u;
            for (size_t i = 0; i < count_; ++i) {
                grown[i] = std::move(buf_[(head_ + i) & mask]);
            }
        }
        buf_.swap(grown);
        head_ = 0u;
    }

    std::vector<T> buf_;
    size_t head_ = 0u;
    size_t count_ = 0u;
};

// Lock-free per-batch active start-time tracker so overlapping worker batches report exact age
// of any stalled batch without falsely accumulating busy time across completed batches.
class ActiveBatchTracker {
public:
    static constexpr size_t kSlots = 32u;

    int acquire(int64_t now_ms) noexcept;
    void release(int slot) noexcept;
    int64_t oldest_start_ms() const noexcept;
    void reset() noexcept;

private:
    std::atomic<int64_t> start_ms_[kSlots]{};
    std::atomic<uint32_t> overflow_active_{0u};
    std::atomic<int64_t> overflow_since_ms_{0};
};

}  // namespace playgta6::os::scarlett::dstorage
