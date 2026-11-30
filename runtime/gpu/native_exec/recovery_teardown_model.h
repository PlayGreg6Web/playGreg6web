// Native executor: the lost device's teardown, off the recovery's critical path (pure logic, no GPU).
//
// A recovery used to release the lost device inline: its objects (0.4 s on a real hang) and Dawn's
// Device::Destroy on the lost device (3.5 s) came before the new device was even requested. Nothing the
// new device needs depends on that work, so the old device and everything made from it are handed to a
// teardown thread (a Graveyard of moved-out containers, then the device) and the recovery goes on with
// the new device and the replay. One teardown runs at a time: a second one, a retry of a failed device
// creation, and the executor's destructor wait for the one in flight.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

namespace playgta6::gpu::native_exec {

// Containers and handles moved out of the executor, destroyed together later (in the order they were
// buried: the order the executor used to clear them in). bury() leaves the source default-constructed.
class Graveyard {
public:
    template <class T>
    void bury(T& v) {
        held_.push_back(std::make_shared<T>(std::move(v)));
        v = T();
    }
    template <class T, size_t N>
    void bury(T (&v)[N]) {  // a C array: its elements
        for (T& e : v) bury(e);
    }
    template <class... Ts>
    void bury_all(Ts&... vs) {
        (bury(vs), ...);
    }
    size_t size() const { return held_.size(); }
    void clear() {
        for (auto& h : held_) h.reset();
        held_.clear();
    }

private:
    std::vector<std::shared_ptr<void>> held_;
};

// Runs teardown jobs one at a time on a thread of their own. background = false runs a job inline in
// submit() (the old behaviour; the executor also uses it when a background teardown is not safe).
class BackgroundTeardown {
public:
    explicit BackgroundTeardown(bool background = true) : background_(background) {}
    BackgroundTeardown(const BackgroundTeardown&) = delete;
    BackgroundTeardown& operator=(const BackgroundTeardown&) = delete;
    ~BackgroundTeardown() { wait(); }

    // Starts `job`. A job still running is waited for first (the wait is added to wait_ns()).
    // Returns true when the job runs on the teardown thread, false when it ran inline.
    bool submit(std::function<void()> job, bool background = true) {
        wait();
        if (!background || !background_) {
            run(job);
            return false;
        }
        busy_.store(true, std::memory_order_release);
        thread_ = std::thread([this, j = std::move(job)]() mutable {
            run(j);
            j = nullptr;  // the job's captures are released on this thread, before busy() goes false
            busy_.store(false, std::memory_order_release);
        });
        return true;
    }
    // True while a background job is running (it may have finished but not been joined: wait() joins).
    bool busy() const { return busy_.load(std::memory_order_acquire); }
    // Blocks until the running job is done and joins its thread. Time spent blocking counts in wait_ns().
    void wait() {
        if (!thread_.joinable()) return;
        const auto t0 = std::chrono::steady_clock::now();
        thread_.join();
        wait_ns_ += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }
    uint64_t jobs() const { return jobs_.load(std::memory_order_relaxed); }       // finished jobs
    uint64_t total_ns() const { return total_ns_.load(std::memory_order_relaxed); }  // sum of their run times
    uint64_t last_ns() const { return last_ns_.load(std::memory_order_relaxed); }
    uint64_t wait_ns() const { return wait_ns_; }  // blocked in wait(): only the executor thread calls it

private:
    void run(const std::function<void()>& job) {
        const auto t0 = std::chrono::steady_clock::now();
        if (job) job();
        const uint64_t ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        last_ns_.store(ns, std::memory_order_relaxed);
        total_ns_.fetch_add(ns, std::memory_order_relaxed);
        jobs_.fetch_add(1, std::memory_order_relaxed);
    }

    const bool background_;
    std::thread thread_;
    std::atomic<bool> busy_{false};
    std::atomic<uint64_t> jobs_{0}, total_ns_{0}, last_ns_{0};
    uint64_t wait_ns_ = 0;
};

}  // namespace playgta6::gpu::native_exec
