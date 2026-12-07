#pragma once

// Bounded, zero-allocation steady-state deduplicator for speculative compute-written texture
// read-backs (#2419, W5-A1). Enforces at most one in-flight read-back and at most one read-back
// per `present_epoch` for each `(texture_id, mip)` key in fixed storage (<= 512 entries). When
// full, only idle (`!in_flight`) entries are LRU-evicted; all-in-flight rejects as backpressure.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace playgta6::gpu::d3d12_guest {

class ComputeReadbackDedup {
public:
    static constexpr size_t kMaxCapacity = 512;
    static constexpr size_t kDefaultCapacity = kMaxCapacity;

    struct Stats {
        uint64_t acquired = 0;
        uint64_t skipped_in_flight = 0;
        uint64_t skipped_same_present = 0;
        uint64_t skipped_capacity = 0;
        uint64_t released = 0;
        uint64_t evicted = 0;
        uint64_t destroyed_removed = 0;
        size_t active_entries = 0;
        size_t in_flight_entries = 0;
        size_t capacity = 0;
    };

    // Optional RAII lease that releases `(texture_id, mip)` on destruction unless dismissed.
    class ScopedRelease {
    public:
        ScopedRelease() = default;
        ScopedRelease(ComputeReadbackDedup* dedup, uint32_t texture_id, uint32_t mip) noexcept
            : dedup_(dedup), texture_id_(texture_id), mip_(mip) {}
        ~ScopedRelease() { reset(); }

        ScopedRelease(const ScopedRelease&) = delete;
        ScopedRelease& operator=(const ScopedRelease&) = delete;
        ScopedRelease(ScopedRelease&& other) noexcept
            : dedup_(other.dedup_), texture_id_(other.texture_id_), mip_(other.mip_) {
            other.dedup_ = nullptr;
        }
        ScopedRelease& operator=(ScopedRelease&& other) noexcept {
            if (this != &other) {
                reset();
                dedup_ = other.dedup_;
                texture_id_ = other.texture_id_;
                mip_ = other.mip_;
                other.dedup_ = nullptr;
            }
            return *this;
        }

        void reset() noexcept {
            if (dedup_ != nullptr) {
                ComputeReadbackDedup* d = dedup_;
                dedup_ = nullptr;
                d->release(texture_id_, mip_);
            }
        }
        void dismiss() noexcept { dedup_ = nullptr; }
        explicit operator bool() const noexcept { return dedup_ != nullptr; }

    private:
        ComputeReadbackDedup* dedup_ = nullptr;
        uint32_t texture_id_ = 0;
        uint32_t mip_ = 0;
    };

    explicit ComputeReadbackDedup(size_t capacity = kDefaultCapacity) noexcept
        : capacity_(std::clamp<size_t>(capacity, 1u, kMaxCapacity)) {
        stats_.capacity = capacity_;
    }

    ComputeReadbackDedup(const ComputeReadbackDedup&) = delete;
    ComputeReadbackDedup& operator=(const ComputeReadbackDedup&) = delete;

    // Acquires `(texture_id, mip)` for `present_epoch` iff not in-flight and not yet issued in
    // `present_epoch`. Returns true and marks in-flight on success.
    bool try_acquire(uint32_t texture_id, uint32_t mip, uint64_t present_epoch) {
        std::lock_guard<std::mutex> lock(mutex_);
        const size_t idx = find_locked(texture_id, mip);
        if (idx < stats_.active_entries) {
            Entry& e = entries_[idx];
            if (e.in_flight) {
                ++stats_.skipped_in_flight;
                return false;
            }
            if (e.has_epoch && e.last_present_epoch == present_epoch) {
                ++stats_.skipped_same_present;
                return false;
            }
            e.in_flight = true;
            e.has_epoch = true;
            e.last_present_epoch = present_epoch;
            e.last_used_tick = ++tick_;
            ++stats_.in_flight_entries;
            ++stats_.acquired;
            return true;
        }

        size_t slot = stats_.active_entries;
        if (stats_.active_entries >= capacity_) {
            size_t victim = capacity_;
            uint64_t oldest_tick = UINT64_MAX;
            for (size_t i = 0; i < stats_.active_entries; ++i) {
                if (!entries_[i].in_flight && entries_[i].last_used_tick < oldest_tick) {
                    oldest_tick = entries_[i].last_used_tick;
                    victim = i;
                }
            }
            if (victim >= stats_.active_entries) {
                ++stats_.skipped_capacity;
                return false;
            }
            slot = victim;
            ++stats_.evicted;
        } else {
            ++stats_.active_entries;
        }

        Entry& e = entries_[slot];
        e.texture_id = texture_id;
        e.mip = mip;
        e.last_present_epoch = present_epoch;
        e.last_used_tick = ++tick_;
        e.in_flight = true;
        e.has_epoch = true;
        ++stats_.in_flight_entries;
        ++stats_.acquired;
        return true;
    }

    // Clears `in_flight` on completion (callback-safe and idempotent). Returns true iff cleared.
    bool release(uint32_t texture_id, uint32_t mip) {
        std::lock_guard<std::mutex> lock(mutex_);
        const size_t idx = find_locked(texture_id, mip);
        if (idx >= stats_.active_entries || !entries_[idx].in_flight) {
            return false;
        }
        entries_[idx].in_flight = false;
        entries_[idx].last_used_tick = ++tick_;
        if (stats_.in_flight_entries > 0) {
            --stats_.in_flight_entries;
        }
        ++stats_.released;
        return true;
    }

    // Removes all mip entries for `texture_id` on destroy. Returns the number removed.
    size_t on_texture_destroyed(uint32_t texture_id) {
        std::lock_guard<std::mutex> lock(mutex_);
        size_t removed = 0;
        size_t i = 0;
        while (i < stats_.active_entries) {
            if (entries_[i].texture_id == texture_id) {
                if (entries_[i].in_flight && stats_.in_flight_entries > 0) {
                    --stats_.in_flight_entries;
                }
                entries_[i] = entries_[stats_.active_entries - 1u];
                entries_[stats_.active_entries - 1u] = Entry{};
                --stats_.active_entries;
                ++removed;
            } else {
                ++i;
            }
        }
        stats_.destroyed_removed += removed;
        return removed;
    }

    // Clears all active entries (e.g. on device reset / lost). Preserves lifetime counters.
    void reset() {
        std::lock_guard<std::mutex> lock(mutex_);
        for (size_t i = 0; i < stats_.active_entries; ++i) {
            entries_[i] = Entry{};
        }
        stats_.active_entries = 0;
        stats_.in_flight_entries = 0;
    }

    bool is_in_flight(uint32_t texture_id, uint32_t mip) const {
        std::lock_guard<std::mutex> lock(mutex_);
        const size_t idx = find_locked(texture_id, mip);
        return idx < stats_.active_entries && entries_[idx].in_flight;
    }

    size_t capacity() const noexcept { return capacity_; }

    Stats stats() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return stats_;
    }

private:
    struct Entry {
        uint32_t texture_id = 0;
        uint32_t mip = 0;
        uint64_t last_present_epoch = 0;
        uint64_t last_used_tick = 0;
        bool in_flight = false;
        bool has_epoch = false;
    };

    size_t find_locked(uint32_t texture_id, uint32_t mip) const noexcept {
        for (size_t i = 0; i < stats_.active_entries; ++i) {
            if (entries_[i].texture_id == texture_id && entries_[i].mip == mip) {
                return i;
            }
        }
        return stats_.active_entries;
    }

    const size_t capacity_;
    mutable std::mutex mutex_;
    std::array<Entry, kMaxCapacity> entries_{};
    uint64_t tick_ = 0;
    Stats stats_{};
};

}  // namespace playgta6::gpu::d3d12_guest
