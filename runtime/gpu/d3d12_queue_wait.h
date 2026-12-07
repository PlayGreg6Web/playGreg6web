#pragma once

// ID3D12CommandQueue::Wait ordering (#2419: black frames / flicker).
//
// Work is handed to the GPU process at submission and runs in submission order on one timeline,
// so a queue wait for a fence value another queue (or the CPU) has not signalled yet cannot be
// expressed in the packet stream. Instead the gate holds the waiting queue: the wait and every
// later operation on that queue (ExecuteCommandLists, Signal) are kept, in order, in a per-queue
// list and run once the wait's fence value is reached. Other queues keep submitting, so the work
// that produces the signal lands in the stream first.
//
// Never hangs the title: a wait held longer than `timeout` is released anyway with a loud log
// (a signal that never comes, or two queues waiting on each other), a watchdog thread enforces the
// timeout while no other call comes, and a present drains everything first (`drain`), releasing
// the waits in the best order it can, so a frame is never presented with its work still held.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace playgta6::gpu::d3d12_guest {

class QueueWaitGate {
public:
    using Ready = std::function<bool()>;
    using Op = std::function<void()>;
    using Notify = std::function<void(const std::string&)>;

    struct Stats {
        uint64_t waits_held = 0;           // waits not satisfied when issued
        uint64_t ops_held = 0;             // queue operations queued behind a wait
        uint64_t released_by_signal = 0;   // waits whose fence value arrived
        uint64_t released_by_timeout = 0;  // waits released after `timeout` (loud)
        uint64_t released_by_drain = 0;    // waits force-released by a present
    };

    explicit QueueWaitGate(std::chrono::milliseconds timeout, Notify notify = {}, bool watchdog = true);
    ~QueueWaitGate();
    QueueWaitGate(const QueueWaitGate&) = delete;
    QueueWaitGate& operator=(const QueueWaitGate&) = delete;

    // Cheap fast-path check: true while any queue holds work.
    bool any_held() const { return held_.load(std::memory_order_acquire) != 0; }
    // Records a GPU wait on `queue`. Returns true when it is held (`ready()` false, or the queue
    // already holds earlier work); `ready` is then polled until it holds or the wait times out.
    bool wait(const void* queue, Ready ready, std::string what);
    // Queues `op` behind `queue`'s held work and returns true; returns false (op untouched) when
    // the queue holds nothing, so the caller runs it inline.
    bool defer(const void* queue, Op& op, std::vector<const void*> refs = {});
    // Runs the held work whose waits are satisfied or timed out.
    void poll();
    // A fence was signalled: the watchdog thread runs what it released now (inline without one), so
    // held work never runs nested inside a signalling caller.
    void wake();
    // A held operation refers to `ref` (a command list the title is about to re-record): forces the
    // waits in front of it so it runs now. True when something was forced.
    bool flush_referencing(const void* ref);
    // Present: runs everything held. Satisfied waits go first; the oldest unsatisfied wait is
    // forced next, repeatedly, so work another queue signals still lands in order where it can.
    void drain();
    Stats stats() const;

private:
    struct Entry {
        Ready ready;  // set for a wait, empty for an operation
        Op op;
        std::vector<const void*> refs;  // objects the operation reads when it runs
        std::string what;
        std::chrono::steady_clock::time_point since;
    };
    struct Held {
        std::deque<Entry> entries;
        bool busy = false;  // a thread is running this queue's operations
    };
    enum class Force { None, Oldest, Queue };
    // Pops and runs released operations until none is runnable; `force` releases one head wait
    // (the oldest, or `force_queue`'s) when nothing else can run. True when anything progressed.
    bool release(Force force, const void* force_queue = nullptr);
    void start_watchdog_locked();

    const std::chrono::milliseconds timeout_;
    Notify notify_;
    const bool watchdog_enabled_;
    mutable std::mutex mutex_;
    std::map<const void*, Held> queues_;
    std::atomic<size_t> held_{0};  // held entries + busy queues
    Stats stats_;
    std::thread watchdog_;
    std::condition_variable watchdog_cv_;
    bool stop_ = false;
    bool wake_ = false;
};

}  // namespace playgta6::gpu::d3d12_guest
