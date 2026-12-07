#pragma once

// Re-upload of the buffers a WebGPU device loss zeroes (follow-up to #3283 / #3290).
//
// The worker's device recovery (web/workers/wgpu_device_recovery.js) recreates every logged buffer
// under its old id and restores the contents of COPY_DST buffers up to REPLAY_SHADOW_BUFFER_MAX_BYTES
// (2 MiB); every larger buffer comes back zeroed. The runtime's upload shadows still describe the old
// contents, so without help the flush keeps them as uploaded and draws read zeros.
//
// On a device_generation bump Device::flush_cpu_buffers queues every CPU-backed buffer the replay does
// not restore (tracked CPU-visible buffers, relocated storage homes in the 4 MiB shared chunks or in
// large dedicated buffers, relocated IA buffers), then resets a byte budget of them per flush: their
// upload state is forgotten (a tracked buffer's shadow becomes zeros, what the GPU buffer now holds) so
// that flush compares and uploads them whole. Relocated uniform homes live in 1 MiB chunks the replay
// restores. Buffers with no CPU source (GPU-only heaps, readback) cannot be restored: they are counted
// and reported once.
//
// Pure bookkeeping (the queue and its budget), unit-tested without a Device.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace playgta6::gpu::device_loss_reupload {

// wgpu_device_recovery.js REPLAY_SHADOW_BUFFER_MAX_BYTES: larger buffers come back zeroed.
inline constexpr uint64_t kReplayRestoredMaxBytes = uint64_t{2} << 20;
// Bytes reset per flush (at least one item): spreads a large re-upload over a few submissions.
inline constexpr uint64_t kDefaultFlushBudgetBytes = uint64_t{32} << 20;

inline constexpr bool lost_by_replay(uint64_t buffer_bytes) { return buffer_bytes > kReplayRestoredMaxBytes; }

enum class Family : uint8_t { Buffer, Storage, Ia };

// One buffer or relocated range to re-upload, by the key its table finds it under at reset time (an
// entry gone by then is skipped; one re-created under the same key is uploaded again, harmlessly).
struct Item {
    Family family = Family::Buffer;
    uint64_t key = 0;   // Buffer: resource id; Storage / Ia: the range's GPU VA
    uint64_t size = 0;  // Storage / Ia: the range's size (its table key)
    bool dedicated = false;  // Storage: the key's dedicated flag
    uint64_t bytes = 0;      // bytes the reset uploads (budget)
};

struct Stats {
    uint64_t recoveries = 0;         // generation bumps seen
    uint64_t queued = 0;             // items queued over all recoveries
    uint64_t queued_bytes = 0;
    uint64_t reset = 0;              // items reset (each uploaded whole by the flush that reset it)
    uint64_t reset_bytes = 0;
    uint64_t flushes_with_reset = 0;
    uint64_t gpu_only_lost = 0;      // buffers over the replay limit with no CPU source, at the last recovery
};

class Queue {
public:
    // A new recovery: drops what an earlier one left pending (it is queued again in full).
    void restart() {
        items_.clear();
        next_ = 0;
    }
    void push(const Item& item) { items_.push_back(item); }
    bool empty() const { return next_ == items_.size(); }
    size_t pending() const { return items_.size() - next_; }
    // Moves the next items into `out` while their bytes fit `budget`; always at least one.
    void take(uint64_t budget, std::vector<Item>* out) {
        out->clear();
        uint64_t used = 0;
        while (next_ < items_.size()) {
            const Item& it = items_[next_];
            if (!out->empty() && used + it.bytes > budget) {
                break;
            }
            used += it.bytes;
            out->push_back(it);
            ++next_;
        }
        if (empty()) {
            restart();
        }
    }

private:
    std::vector<Item> items_;
    size_t next_ = 0;
};

// Device state (under Device::flush_mutex_).
struct State {
    uint32_t seen_generation = 0;
    uint64_t budget_bytes = kDefaultFlushBudgetBytes;
    bool warned_gpu_only = false;
    Queue queue;
    std::vector<Item> batch;  // reused
    Stats stats;
};

}  // namespace playgta6::gpu::device_loss_reupload
