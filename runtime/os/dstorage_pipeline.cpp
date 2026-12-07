#include "os/dstorage_pipeline.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>

#include "os/guest_window.h"
#include "os/vmem.h"

namespace playgta6::os::scarlett::dstorage {

// ---------------------------------------------------------------------------
// DStorageBatchPlanner
// ---------------------------------------------------------------------------

void DStorageBatchPlanner::reset() noexcept {
    dst_ranges_.clear();
    src_ranges_.clear();
    phys_array_vas_.clear();
    min_dst_ = UINT64_MAX;
    max_dst_ = 0;
    min_src_ = UINT64_MAX;
    max_src_ = 0;
    req_count_ = 0;
    req_bytes_ = 0;
    fence_count_ = 0;
    item_count_ = 0;
}

void DStorageBatchPlanner::reserve(size_t capacity) {
    dst_ranges_.reserve(capacity);
    src_ranges_.reserve(std::min<size_t>(capacity, 64u));
    phys_array_vas_.reserve(std::min<size_t>(capacity, 64u));
}

void DStorageBatchPlanner::trim(size_t max_retained_entries) {
    reset();
    if (dst_ranges_.capacity() > max_retained_entries) {
        std::vector<AddressRange>().swap(dst_ranges_);
    }
    if (src_ranges_.capacity() > max_retained_entries) {
        std::vector<AddressRange>().swap(src_ranges_);
    }
    if (phys_array_vas_.capacity() > max_retained_entries) {
        std::vector<uint64_t>().swap(phys_array_vas_);
    }
}

void DStorageBatchPlanner::release() {
    reset();
    std::vector<AddressRange>().swap(dst_ranges_);
    std::vector<AddressRange>().swap(src_ranges_);
    std::vector<uint64_t>().swap(phys_array_vas_);
}

AddressRange DStorageBatchPlanner::make_range(uint64_t base, uint64_t size) noexcept {
    if (size == 0u) {
        return AddressRange{base, base};
    }
    const uint64_t end = base > (UINT64_MAX - size) ? UINT64_MAX : (base + size);
    return AddressRange{base, end};
}

bool DStorageBatchPlanner::ranges_overlap(AddressRange a, AddressRange b) noexcept {
    return a.start < a.end && b.start < b.end && a.start < b.end && b.start < a.end;
}

bool DStorageBatchPlanner::overlaps_dst(AddressRange candidate) const noexcept {
    if (dst_ranges_.empty() || candidate.start >= candidate.end) {
        return false;
    }
    if (candidate.end <= min_dst_ || candidate.start >= max_dst_) {
        return false;
    }
    for (const AddressRange& r : dst_ranges_) {
        if (ranges_overlap(candidate, r)) {
            return true;
        }
    }
    return false;
}

bool DStorageBatchPlanner::overlaps_src(AddressRange candidate) const noexcept {
    if (src_ranges_.empty() || candidate.start >= candidate.end) {
        return false;
    }
    if (candidate.end <= min_src_ || candidate.start >= max_src_) {
        return false;
    }
    for (const AddressRange& r : src_ranges_) {
        if (ranges_overlap(candidate, r)) {
            return true;
        }
    }
    return false;
}

bool DStorageBatchPlanner::has_phys_array(uint64_t va) const noexcept {
    for (uint64_t existing : phys_array_vas_) {
        if (existing == va) {
            return true;
        }
    }
    return false;
}

PlanDecision DStorageBatchPlanner::try_accept(const PlannedItemDesc& item, const BatchPlanLimits& limits) {
    if (item.kind != QueueItemKind::Request) {
        ++fence_count_;
        ++item_count_;
        return PlanDecision::Accept;
    }

    if (req_count_ > 0u) {
        if (limits.max_requests != 0u && req_count_ >= limits.max_requests) {
            return PlanDecision::StopCapacity;
        }
        if (limits.max_source_bytes != 0u &&
            (req_bytes_ >= limits.max_source_bytes ||
             item.source_size > (limits.max_source_bytes - req_bytes_))) {
            return PlanDecision::StopCapacity;
        }
    }

    const bool active_req = !item.cancelled && !item.has_error;
    AddressRange dst_range{};
    bool has_dst_range = false;
    AddressRange src_range{};
    bool has_src_range = false;

    if (active_req) {
        if (!item.physical_pages && item.dst_size > 0u) {
            dst_range = make_range(item.dst_va, item.dst_size);
            has_dst_range = dst_range.start < dst_range.end;
            if (has_dst_range && (overlaps_dst(dst_range) || overlaps_src(dst_range))) {
                return PlanDecision::StopOverlap;
            }
        } else if (item.physical_pages && item.dst_va != 0u) {
            if (has_phys_array(item.dst_va)) {
                return PlanDecision::StopOverlap;
            }
        }

        if (item.source_memory && item.source_size > 0u) {
            src_range = make_range(item.source_va, item.source_size);
            has_src_range = src_range.start < src_range.end;
            if (has_src_range && overlaps_dst(src_range)) {
                return PlanDecision::StopOverlap;
            }
        }
    }

    if (has_dst_range) {
        dst_ranges_.push_back(dst_range);
        if (dst_range.start < min_dst_) {
            min_dst_ = dst_range.start;
        }
        if (dst_range.end > max_dst_) {
            max_dst_ = dst_range.end;
        }
    } else if (active_req && item.physical_pages && item.dst_va != 0u) {
        phys_array_vas_.push_back(item.dst_va);
    }

    if (has_src_range) {
        src_ranges_.push_back(src_range);
        if (src_range.start < min_src_) {
            min_src_ = src_range.start;
        }
        if (src_range.end > max_src_) {
            max_src_ = src_range.end;
        }
    }

    ++req_count_;
    req_bytes_ += item.source_size;
    ++item_count_;
    return PlanDecision::Accept;
}

// ---------------------------------------------------------------------------
// FifoFenceTracker
// ---------------------------------------------------------------------------

void FifoFenceTracker::ensure_capacity(size_t count) {
    if (count > completed_cap_) {
        const size_t new_cap = std::max<size_t>(count, std::max<size_t>(completed_cap_ * 2u, 256u));
        completed_ = std::make_unique<std::atomic<uint8_t>[]>(new_cap);
        completed_cap_ = new_cap;
    }
}

void FifoFenceTracker::begin_batch(size_t count, int32_t initial_hr_since_fence) {
    ensure_capacity(count);
    count_ = count;
    head_.store(0u, std::memory_order_relaxed);
    drain_state_.store(0u, std::memory_order_relaxed);
    hr_since_fence_ = initial_hr_since_fence;
    results_.assign(count, 0);
    kinds_.assign(count, QueueItemKind::Request);
    cancelled_.assign(count, 0u);
    for (size_t i = 0; i < count; ++i) {
        completed_[i].store(0u, std::memory_order_relaxed);
    }
}

void FifoFenceTracker::configure_item(size_t index, QueueItemKind kind, bool cancelled) noexcept {
    if (index < count_) {
        kinds_[index] = kind;
        cancelled_[index] = cancelled ? 1u : 0u;
    }
}

void FifoFenceTracker::mark_completed_upfront(size_t index, int32_t hr) noexcept {
    if (index < count_) {
        results_[index] = hr;
        completed_[index].store(1u, std::memory_order_relaxed);
    }
}

void FifoFenceTracker::complete_item(size_t index, int32_t hr, const FifoCallbacks& cb) {
    if (index >= count_) {
        return;
    }
    results_[index] = hr;
    completed_[index].store(1u, std::memory_order_release);
    drain(cb);
}

void FifoFenceTracker::drain(const FifoCallbacks& cb) {
    if (count_ == 0u) {
        return;
    }
    const uint32_t prev = drain_state_.fetch_or(kDrainActive | kDrainDirty, std::memory_order_acq_rel);
    if ((prev & kDrainActive) != 0u) {
        // Active drainer will observe kDrainDirty (with release-acquire sync) and rescan before exiting.
        return;
    }
    for (;;) {
        drain_state_.exchange(kDrainActive, std::memory_order_acq_rel);
        size_t h = head_.load(std::memory_order_relaxed);
        while (h < count_) {
            const QueueItemKind kind = kinds_[h];
            if (kind == QueueItemKind::Request) {
                if (completed_[h].load(std::memory_order_acquire) == 0u) {
                    break;
                }
                const bool cancelled = cancelled_[h] != 0u;
                const int32_t hr = results_[h];
                if (!cancelled && hr < 0 && hr_since_fence_ >= 0) {
                    hr_since_fence_ = hr;
                }
                if (cb.on_request_done != nullptr) {
                    cb.on_request_done(cb.ctx, h, hr, cancelled);
                }
                ++h;
                head_.store(h, std::memory_order_release);
            } else if (kind == QueueItemKind::Status) {
                const int32_t seg_hr = hr_since_fence_;
                hr_since_fence_ = 0;
                if (cb.on_status != nullptr) {
                    cb.on_status(cb.ctx, h, seg_hr);
                }
                ++h;
                head_.store(h, std::memory_order_release);
            } else {
                if (cb.on_signal != nullptr) {
                    cb.on_signal(cb.ctx, h);
                }
                ++h;
                head_.store(h, std::memory_order_release);
            }
        }
        uint32_t expected = kDrainActive;
        if (drain_state_.compare_exchange_strong(expected, 0u, std::memory_order_acq_rel,
                                                 std::memory_order_acquire)) {
            break;
        }
    }
}

void FifoFenceTracker::finish(const FifoCallbacks& cb) {
    drain(cb);
}

void FifoFenceTracker::trim(size_t max_retained_items) {
    count_ = 0u;
    head_.store(0u, std::memory_order_relaxed);
    drain_state_.store(0u, std::memory_order_relaxed);
    results_.clear();
    kinds_.clear();
    cancelled_.clear();
    if (completed_cap_ > max_retained_items) {
        completed_.reset();
        completed_cap_ = 0u;
    }
    if (results_.capacity() > max_retained_items) {
        std::vector<int32_t>().swap(results_);
    }
    if (kinds_.capacity() > max_retained_items) {
        std::vector<QueueItemKind>().swap(kinds_);
    }
    if (cancelled_.capacity() > max_retained_items) {
        std::vector<uint8_t>().swap(cancelled_);
    }
}

void FifoFenceTracker::release() {
    trim(0u);
}

// ---------------------------------------------------------------------------
// readv grouping & window-safe staging helpers
// ---------------------------------------------------------------------------

size_t compute_readv_group_size(bool supports_readv,
                                size_t span_count,
                                uint32_t read_batch_depth,
                                size_t max_read_batch_depth,
                                size_t max_httpfs_readv) noexcept {
    if (!supports_readv || span_count < 2u) {
        return 1u;
    }
    const size_t cap =
        std::min<size_t>({static_cast<size_t>(read_batch_depth), max_read_batch_depth, max_httpfs_readv});
    if (cap < 2u) {
        return 1u;
    }
    return std::min(cap, span_count);
}

bool BoundedStagingBuffer::resize(size_t n) noexcept {
    if (n > cap_) {
        const size_t alloc_cap = std::max(n, cap_ * 2u);
        std::unique_ptr<uint8_t[]> next(new (std::nothrow) uint8_t[alloc_cap]);
        if (!next) {
            next.reset(new (std::nothrow) uint8_t[n]);
            if (!next) {
                return false;
            }
            ptr_ = std::move(next);
            cap_ = n;
        } else {
            ptr_ = std::move(next);
            cap_ = alloc_cap;
        }
    }
    size_ = n;
    return true;
}

void BoundedStagingBuffer::trim(size_t max_retained) noexcept {
    size_ = 0u;
    if (cap_ > max_retained) {
        ptr_.reset();
        cap_ = 0u;
    }
}

void BoundedStagingBuffer::release() noexcept {
    ptr_.reset();
    size_ = 0u;
    cap_ = 0u;
}

BoundedStagingBuffer& thread_dstorage_read_staging() noexcept {
    thread_local BoundedStagingBuffer buf;
    return buf;
}

std::array<BoundedStagingBuffer, kPipelineMaxBatchStagingSlots>& thread_dstorage_batch_staging() noexcept {
    thread_local std::array<BoundedStagingBuffer, kPipelineMaxBatchStagingSlots> bufs;
    return bufs;
}

void copy_staged_to_window_pinned(uint64_t window_va, void* fallback_dst, const uint8_t* src, size_t size) noexcept {
    if (size == 0u || src == nullptr) {
        return;
    }
    guest_window::WritePin window_pin(window_va, size);
    if (void* cur = guest_window::contiguous(window_va, size); cur != nullptr) {
        const HostWriteScope host_write(cur, size);
        std::memcpy(cur, src, size);
        guest_window::mark_written(window_va, size);
        return;
    }
    if (guest_window::copy_to_guest(window_va, src, size)) {
        return;
    }
    if (fallback_dst != nullptr) {
        const HostWriteScope host_write(fallback_dst, size);
        std::memcpy(fallback_dst, src, size);
    }
}

ScopedWindowReadDst::ScopedWindowReadDst(void* dst, size_t size) noexcept
    : fallback_dst_(dst), io_dst_(dst), size_(size) {
    if (size == 0u || dst == nullptr || !guest_window::enabled()) {
        return;
    }
    const uint64_t dst_va = guest_window::guest_address(dst);
    if (!guest_window::in_window(dst_va)) {
        return;
    }
    window_va_ = dst_va;
    stage_ = &thread_dstorage_read_staging();
    if (!stage_->resize(size)) {
        stage_ = nullptr;
        ok_ = false;
        return;
    }
    io_dst_ = stage_->data();
}

ScopedWindowReadDst::~ScopedWindowReadDst() noexcept {
    if (stage_ != nullptr) {
        stage_->trim(kPipelineMaxRetainedStagingBytes);
    }
}

void ScopedWindowReadDst::commit() noexcept {
    if (stage_ != nullptr && size_ > 0u) {
        copy_staged_to_window_pinned(window_va_, fallback_dst_, stage_->data(), size_);
    }
}

ScopedWindowBatchStaging::ScopedWindowBatchStaging() noexcept : bufs_(thread_dstorage_batch_staging()) {}

ScopedWindowBatchStaging::~ScopedWindowBatchStaging() noexcept {
    for (size_t i = 0; i < window_vas_.size(); ++i) {
        if (window_vas_[i] != 0u) {
            bufs_[i].trim(kPipelineMaxRetainedBatchSlotBytes);
        }
    }
}

bool ScopedWindowBatchStaging::prepare(size_t slot, void* dst, size_t size, void** out_io_dst) noexcept {
    *out_io_dst = dst;
    if (slot >= window_vas_.size() || dst == nullptr || size == 0u || !guest_window::enabled()) {
        return true;
    }
    const uint64_t dst_va = guest_window::guest_address(dst);
    if (!guest_window::in_window(dst_va)) {
        return true;
    }
    if (!bufs_[slot].resize(size)) {
        return false;
    }
    window_vas_[slot] = dst_va;
    *out_io_dst = bufs_[slot].data();
    return true;
}

void ScopedWindowBatchStaging::commit(size_t slot, void* fallback_dst, size_t size) noexcept {
    if (slot < window_vas_.size() && window_vas_[slot] != 0u && size > 0u) {
        copy_staged_to_window_pinned(window_vas_[slot], fallback_dst, bufs_[slot].data(), size);
    }
}

int ActiveBatchTracker::acquire(int64_t now_ms) noexcept {
    const int64_t stamp = now_ms > 0 ? now_ms : 1;
    for (size_t i = 0; i < kSlots; ++i) {
        int64_t expected = 0;
        if (start_ms_[i].compare_exchange_strong(expected, stamp, std::memory_order_acq_rel,
                                                 std::memory_order_relaxed)) {
            return static_cast<int>(i);
        }
    }
    if (overflow_active_.fetch_add(1u, std::memory_order_acq_rel) == 0u) {
        overflow_since_ms_.store(stamp, std::memory_order_release);
    }
    return -1;
}

void ActiveBatchTracker::release(int slot) noexcept {
    if (slot >= 0 && static_cast<size_t>(slot) < kSlots) {
        start_ms_[static_cast<size_t>(slot)].store(0, std::memory_order_release);
        return;
    }
    if (overflow_active_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
        overflow_since_ms_.store(0, std::memory_order_release);
    }
}

int64_t ActiveBatchTracker::oldest_start_ms() const noexcept {
    int64_t oldest = 0;
    for (size_t i = 0; i < kSlots; ++i) {
        const int64_t s = start_ms_[i].load(std::memory_order_acquire);
        if (s > 0 && (oldest == 0 || s < oldest)) {
            oldest = s;
        }
    }
    if (overflow_active_.load(std::memory_order_acquire) != 0u) {
        const int64_t s = overflow_since_ms_.load(std::memory_order_acquire);
        if (s > 0 && (oldest == 0 || s < oldest)) {
            oldest = s;
        }
    }
    return oldest;
}

void ActiveBatchTracker::reset() noexcept {
    for (size_t i = 0; i < kSlots; ++i) {
        start_ms_[i].store(0, std::memory_order_relaxed);
    }
    overflow_active_.store(0u, std::memory_order_relaxed);
    overflow_since_ms_.store(0, std::memory_order_relaxed);
}

}  // namespace playgta6::os::scarlett::dstorage
