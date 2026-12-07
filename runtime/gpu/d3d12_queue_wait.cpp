#include "gpu/d3d12_queue_wait.h"

#include <algorithm>
#include <utility>

#include "os/runtime_thread_counter.h"
#include "os/thread_name.h"

namespace playgta6::gpu::d3d12_guest {

namespace {

// The queue whose held operations this thread is running: its own calls go straight through.
thread_local const void* t_running_queue = nullptr;

bool should_log(uint64_t n) {
    return n <= 16 || n % 256 == 0;
}

}  // namespace

QueueWaitGate::QueueWaitGate(std::chrono::milliseconds timeout, Notify notify, bool watchdog)
    : timeout_(timeout), notify_(std::move(notify)), watchdog_enabled_(watchdog) {}

QueueWaitGate::~QueueWaitGate() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    watchdog_cv_.notify_all();
    if (watchdog_.joinable()) {
        watchdog_.join();
    }
}

bool QueueWaitGate::wait(const void* queue, Ready ready, std::string what) {
    std::lock_guard<std::mutex> lock(mutex_);
    const bool holding = queues_.count(queue) != 0;
    if (!holding && ready()) {
        return false;
    }
    queues_[queue].entries.push_back({std::move(ready), {}, {}, std::move(what), std::chrono::steady_clock::now()});
    held_.fetch_add(1, std::memory_order_acq_rel);
    ++stats_.waits_held;
    start_watchdog_locked();
    return true;
}

bool QueueWaitGate::defer(const void* queue, Op& op, std::vector<const void*> refs) {
    if (t_running_queue == queue) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = queues_.find(queue);
    if (it == queues_.end()) {
        return false;
    }
    it->second.entries.push_back({{}, std::move(op), std::move(refs), {}, std::chrono::steady_clock::now()});
    held_.fetch_add(1, std::memory_order_acq_rel);
    ++stats_.ops_held;
    return true;
}

void QueueWaitGate::poll() {
    release(Force::None);
}

void QueueWaitGate::wake() {
    if (!watchdog_enabled_) {
        poll();
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        wake_ = true;
    }
    watchdog_cv_.notify_all();
}

void QueueWaitGate::drain() {
    while (release(Force::Oldest)) {
    }
}

bool QueueWaitGate::flush_referencing(const void* ref) {
    bool forced = false;
    for (int spins = 0; spins < 1 << 16; ++spins) {
        const void* queue = nullptr;
        bool busy = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (const auto& [key, held] : queues_) {
                for (const Entry& e : held.entries) {
                    if (std::find(e.refs.begin(), e.refs.end(), ref) != e.refs.end()) {
                        queue = key;
                        busy = held.busy;
                        break;
                    }
                }
                if (queue != nullptr) {
                    break;
                }
            }
        }
        if (queue == nullptr) {
            return forced;
        }
        if (busy) {
            std::this_thread::yield();  // another thread is running that queue's operations
            continue;
        }
        forced = release(Force::Queue, queue) || forced;
    }
    return forced;
}

bool QueueWaitGate::release(Force force, const void* force_queue) {
    bool progressed = false;
    std::vector<std::string> logs;
    for (;;) {
        Op op;
        const void* key = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto now = std::chrono::steady_clock::now();
            const void* oldest = nullptr;
            std::chrono::steady_clock::time_point oldest_since{};
            for (auto it = queues_.begin(); it != queues_.end();) {
                Held& h = it->second;
                if (h.busy) {
                    ++it;
                    continue;
                }
                while (!h.entries.empty() && h.entries.front().ready) {
                    Entry& e = h.entries.front();
                    if (e.ready()) {
                        ++stats_.released_by_signal;
                    } else if (now - e.since >= timeout_) {
                        if (should_log(++stats_.released_by_timeout)) {
                            logs.push_back("ID3D12CommandQueue::Wait: " + e.what + " not signalled after " +
                                           std::to_string(timeout_.count()) + " ms; released anyway (timeout #" +
                                           std::to_string(stats_.released_by_timeout) + ")");
                        }
                    } else {
                        break;
                    }
                    h.entries.pop_front();
                    held_.fetch_sub(1, std::memory_order_acq_rel);
                    progressed = true;
                }
                if (h.entries.empty()) {
                    it = queues_.erase(it);
                    continue;
                }
                if (!h.entries.front().ready) {
                    key = it->first;
                    op = std::move(h.entries.front().op);
                    h.entries.pop_front();
                    h.busy = true;  // the entry's count now stands for the busy queue
                    break;
                }
                const bool candidate = force == Force::Oldest || (force == Force::Queue && it->first == force_queue);
                if (candidate && (oldest == nullptr || h.entries.front().since < oldest_since)) {
                    oldest = it->first;
                    oldest_since = h.entries.front().since;
                }
                ++it;
            }
            if (key == nullptr) {
                if (oldest == nullptr) {
                    break;
                }
                Entry& e = queues_[oldest].entries.front();
                if (should_log(++stats_.released_by_drain)) {
                    logs.push_back("ID3D12CommandQueue::Wait: " + e.what + " not signalled; released early (" +
                                   (force == Force::Oldest ? "present" : "command list reset") + ", #" +
                                   std::to_string(stats_.released_by_drain) + ")");
                }
                queues_[oldest].entries.pop_front();
                held_.fetch_sub(1, std::memory_order_acq_rel);
                force = Force::None;
                progressed = true;
                continue;
            }
        }
        const void* const prev = t_running_queue;
        t_running_queue = key;
        if (op) {
            op();
        }
        t_running_queue = prev;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = queues_.find(key);
            if (it != queues_.end()) {
                it->second.busy = false;
                if (it->second.entries.empty()) {
                    queues_.erase(it);
                }
            }
            held_.fetch_sub(1, std::memory_order_acq_rel);
        }
        progressed = true;
    }
    if (notify_) {
        for (const std::string& line : logs) {
            notify_(line);
        }
    }
    return progressed;
}

QueueWaitGate::Stats QueueWaitGate::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

void QueueWaitGate::start_watchdog_locked() {
    if (!watchdog_enabled_ || watchdog_.joinable() || stop_) {
        return;
    }
    // Enforces the timeout while no queue or fence call comes (a CPU wait on a held signal).
    const auto tick = std::clamp(timeout_ / 4, std::chrono::milliseconds(1), std::chrono::milliseconds(5));
    watchdog_ = std::thread([this, tick] {
        playgta6::os::ScopedRuntimeWasmThread wasm_thread_scope;
        playgta6::os::name_this_thread(L"pg6-queue-wait");
        std::unique_lock<std::mutex> lock(mutex_);
        while (!stop_) {
            watchdog_cv_.wait_for(lock, tick, [this] { return stop_ || wake_; });
            wake_ = false;
            if (stop_ || held_.load(std::memory_order_acquire) == 0) {
                continue;
            }
            lock.unlock();
            poll();
            lock.lock();
        }
    });
}

}  // namespace playgta6::gpu::d3d12_guest
