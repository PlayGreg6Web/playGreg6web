#pragma once

// Bounded, zero-allocation steady-state deduplicator for speculative compute-written texture
// read-backs (#2419, W5-A1). Enforces at most one in-flight read-back and at most one read-back
// per `present_epoch` for each `(texture_id, mip)` key in fixed storage (<= 512 entries). When
// full, only idle (`!in_flight`) entries are LRU-evicted; all-in-flight rejects as backpressure.
//
// Opt-in throttle (boot options `compute_readback_min_presents` / `compute_readback_kb_per_present`,
// default 0 = unchanged): the guest CPU reads of these textures are plain Wasm loads the runtime
// cannot see, so the read-backs cannot be made lazy on touch; instead each key is read back at most
// once every N present epochs (the next write after that is read back, older ones are dropped), and
// at most M bytes are issued per present epoch (the first read-back of an epoch always passes). A
// skipped key keeps the bytes of its last re-tile in guest memory (at most N presents old).

#include <algorithm>
#include <array>
#include <cstddef>
#include <atomic>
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
        uint64_t skipped_interval = 0;  // throttle: read back fewer than min_presents epochs ago
        uint64_t skipped_budget = 0;    // throttle: the epoch's byte budget is spent
        uint64_t acquired_bytes = 0;    // bytes of the acquired read-backs (try_acquire with bytes)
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

    // Process-wide throttle (0 = off for each field). Set once at boot.
    struct Throttle {
        uint32_t min_presents = 0;           // > 1: at most one read-back per key every N present epochs
        uint64_t max_bytes_per_present = 0;  // > 0: byte budget per present epoch
    };
    static void set_throttle(const Throttle& t) noexcept {
        throttle_min_presents().store(t.min_presents, std::memory_order_relaxed);
        throttle_max_bytes().store(t.max_bytes_per_present, std::memory_order_relaxed);
    }
    static Throttle throttle() noexcept {
        return {throttle_min_presents().load(std::memory_order_relaxed),
                throttle_max_bytes().load(std::memory_order_relaxed)};
    }

    // Acquires `(texture_id, mip)` for `present_epoch` iff not in-flight and not yet issued in
    // `present_epoch`. Returns true and marks in-flight on success.
    bool try_acquire(uint32_t texture_id, uint32_t mip, uint64_t present_epoch) {
        return try_acquire(texture_id, mip, present_epoch, 0, Throttle{});
    }

    // Same, plus the read-back's size and the process-wide throttle (set_throttle).
    bool try_acquire(uint32_t texture_id, uint32_t mip, uint64_t present_epoch, uint64_t bytes) {
        return try_acquire(texture_id, mip, present_epoch, bytes, throttle());
    }

    bool try_acquire(uint32_t texture_id, uint32_t mip, uint64_t present_epoch, uint64_t bytes,
                     const Throttle& throttle) {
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
            if (throttle.min_presents > 1 && e.has_epoch && present_epoch > e.last_present_epoch &&
                present_epoch - e.last_present_epoch < throttle.min_presents) {
                ++stats_.skipped_interval;
                return false;
            }
            if (!budget_allows_locked(present_epoch, bytes, throttle)) {
                return false;
            }
            e.in_flight = true;
            e.has_epoch = true;
            e.last_present_epoch = present_epoch;
            e.last_used_tick = ++tick_;
            ++stats_.in_flight_entries;
            ++stats_.acquired;
            spend_locked(bytes);
            return true;
        }

        if (!budget_allows_locked(present_epoch, bytes, throttle)) {
            return false;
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
        spend_locked(bytes);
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

    // The epoch's byte budget; the first read-back of an epoch always passes (no starvation of a
    // read-back larger than the budget).
    bool budget_allows_locked(uint64_t present_epoch, uint64_t bytes, const Throttle& throttle) {
        if (throttle.max_bytes_per_present == 0) {
            return true;
        }
        if (!budget_has_epoch_ || budget_epoch_ != present_epoch) {
            budget_has_epoch_ = true;
            budget_epoch_ = present_epoch;
            budget_spent_ = 0;
        }
        if (budget_spent_ != 0 && budget_spent_ + bytes > throttle.max_bytes_per_present) {
            ++stats_.skipped_budget;
            return false;
        }
        return true;
    }
    void spend_locked(uint64_t bytes) noexcept {
        budget_spent_ += bytes;
        stats_.acquired_bytes += bytes;
    }

    static std::atomic<uint32_t>& throttle_min_presents() noexcept {
        static std::atomic<uint32_t> v{0};
        return v;
    }
    static std::atomic<uint64_t>& throttle_max_bytes() noexcept {
        static std::atomic<uint64_t> v{0};
        return v;
    }

    const size_t capacity_;
    mutable std::mutex mutex_;
    std::array<Entry, kMaxCapacity> entries_{};
    uint64_t tick_ = 0;
    uint64_t budget_epoch_ = 0;
    uint64_t budget_spent_ = 0;
    bool budget_has_epoch_ = false;
    Stats stats_{};
};

}  // namespace playgta6::gpu::d3d12_guest
