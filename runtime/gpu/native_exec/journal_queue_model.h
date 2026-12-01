// Off-thread recovery journal (--recovery-journal-offthread): the executor thread posts one item per
// executed batch (the batch's journal operations plus a reference that keeps the batch bytes alive), and
// an existing idle thread (the GPU stall watcher, pg6-gpu-stall) applies them in order. No thread of its
// own: the native thread count is held to the browser-parity limit.
//
// Ordering: one consumer at a time takes everything queued and applies it before finishing, so items are
// applied in post order. wait_idle() is the fence: when it returns, every item posted before the call has
// been applied (nothing queued, no take() without its finish()). The executor calls it before anything
// reads the journal on its own thread (a recovery replay, a bind group rebuilt from its journaled packet,
// the stats).
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <utility>
#include <vector>

namespace playgta6::gpu::native_exec {

template <class Item>
class JournalQueue {
public:
    // Producer. Returns the number of items queued after this one was added.
    size_t post(Item&& item) {
        std::lock_guard<std::mutex> lock(mu_);
        queue_.push_back(std::move(item));
        ready_.store(true, std::memory_order_release);
        return queue_.size();
    }
    // Consumer: whether take() has anything (a cheap check for a wake-up predicate).
    bool ready() const { return ready_.load(std::memory_order_acquire); }
    // Consumer: moves everything queued into `out` (in order) and marks a drain in progress. False: nothing.
    bool take(std::vector<Item>& out) {
        std::lock_guard<std::mutex> lock(mu_);
        if (queue_.empty()) return false;
        out.reserve(out.size() + queue_.size());
        for (Item& it : queue_) out.push_back(std::move(it));
        queue_.clear();
        ready_.store(false, std::memory_order_release);
        draining_ = true;
        return true;
    }
    // Consumer: the items of the last take() are applied.
    void finish() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            draining_ = false;
        }
        idle_cv_.notify_all();
    }
    // The fence: returns once nothing is queued or being applied. Returns the nanoseconds it waited (0: idle).
    uint64_t wait_idle() {
        std::unique_lock<std::mutex> lock(mu_);
        if (queue_.empty() && !draining_) return 0;
        const auto t0 = std::chrono::steady_clock::now();
        idle_cv_.wait(lock, [&] { return queue_.empty() && !draining_; });
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        return ns > 0 ? static_cast<uint64_t>(ns) : 1;
    }
    bool idle() const {
        std::lock_guard<std::mutex> lock(mu_);
        return queue_.empty() && !draining_;
    }
    size_t queued() const {
        std::lock_guard<std::mutex> lock(mu_);
        return queue_.size();
    }

private:
    mutable std::mutex mu_;
    std::condition_variable idle_cv_;
    std::deque<Item> queue_;
    std::atomic<bool> ready_{false};
    bool draining_ = false;
};

}  // namespace playgta6::gpu::native_exec
