// Native executor: the in-flight submit record of a device loss. The record keeps the submits the GPU has
// not finished (completions arrive in order and prune it) so a loss can name what was running. A hang
// (DXGI_ERROR_DEVICE_HUNG) is almost always the OLDEST incomplete submit, so when more than `capacity` are
// in flight the record keeps the oldest ones and drops the NEWER ones, counting them (a run that dropped the
// oldest first lost exactly the submit that hung). Pure logic, no GPU.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>

namespace playgta6::gpu::native_exec {

constexpr size_t kInflightRecordCapacity = 64;
// Dropped submits remembered (to prune them on completion); further ones are only counted.
constexpr size_t kInflightDroppedTracked = 4096;

// T: seq (uint64_t, rising), frame, draws, dispatches (uint64_t).
template <typename T>
class InflightRecord {
public:
    struct Dropped {
        uint64_t seq = 0, frame = 0, draws = 0, dispatches = 0;
    };
    // The dropped submits that are still incomplete.
    struct DroppedSummary {
        uint64_t count = 0, first_seq = 0, last_seq = 0, first_frame = 0, last_frame = 0, draws = 0, dispatches = 0;
    };

    explicit InflightRecord(size_t capacity = kInflightRecordCapacity) : capacity_(capacity ? capacity : 1) {}

    // A new submit. Full: the new one is dropped (summarised), the older incomplete ones stay.
    void track(const T& f) {
        if (kept_.size() < capacity_) {
            kept_.push_back(f);
            return;
        }
        ++dropped_total_;
        if (dropped_.size() < kInflightDroppedTracked)
            dropped_.push_back({f.seq, f.frame, f.draws, f.dispatches});
        else
            ++dropped_untracked_;
    }

    // Submit `seq` finished: it and everything older is complete (completions arrive in order).
    void complete(uint64_t seq) {
        while (!kept_.empty() && kept_.front().seq <= seq) kept_.pop_front();
        while (!dropped_.empty() && dropped_.front().seq <= seq) dropped_.pop_front();
        if (kept_.empty() && dropped_.empty()) dropped_untracked_ = 0;
    }

    void clear() {
        kept_.clear();
        dropped_.clear();
        dropped_untracked_ = 0;
        dropped_total_ = 0;
    }

    bool empty() const { return kept_.empty() && dropped_.empty() && dropped_untracked_ == 0; }
    // Oldest incomplete first; the front is the oldest incomplete submit.
    const std::deque<T>& kept() const { return kept_; }
    const T* oldest() const { return kept_.empty() ? nullptr : &kept_.front(); }
    uint64_t dropped_total() const { return dropped_total_; }

    DroppedSummary dropped_summary() const {
        DroppedSummary s;
        for (const Dropped& d : dropped_) {
            if (!s.count) {
                s.first_seq = d.seq;
                s.first_frame = d.frame;
            }
            ++s.count;
            s.last_seq = d.seq;
            s.last_frame = d.frame;
            s.draws += d.draws;
            s.dispatches += d.dispatches;
        }
        s.count += dropped_untracked_;
        return s;
    }

private:
    size_t capacity_;
    std::deque<T> kept_;
    std::deque<Dropped> dropped_;
    uint64_t dropped_untracked_ = 0, dropped_total_ = 0;
};

}  // namespace playgta6::gpu::native_exec
