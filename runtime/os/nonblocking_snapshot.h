#pragma once

// Non-blocking JSON snapshot for diagnostics exports (#2419). The browser coordinator worker calls
// playgta6_runtime_diagnostics_json() every 2 s, and that export reads ~20 subsystems (GPU tables, the
// device, DirectStorage, thread tables, the arena, xmem, io_timeline, wait profile, ...), each under its
// own lock. In one run a GPU producer held such a lock while it waited ~30 s for ring space, and the
// coordinator - which also relays other signals - froze inside the export for those 30 s.
//
// NonBlockingSnapshot moves the collection to its own persistent thread. get() asks that thread for a
// fresh snapshot and waits at most `budget`; if the collection does not finish in time (some lock is
// held), it returns the last finished snapshot with a "diagnostics_status" object appended
// ({"fresh":false,"collect_busy_ms":N,"age_ms":M}), or only that object when nothing finished yet.
// While a collection is still stuck from an earlier call, get() does not wait at all. A fresh snapshot is
// returned unchanged, so the JSON shape stays the same as a direct collection.
//
// Header-only and platform-free (std::thread), so tests/test_nonblocking_snapshot.cpp uses it as is.

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace playgta6::os {

class NonBlockingSnapshot {
public:
    using Collect = std::function<std::string()>;
    using Clock = std::chrono::steady_clock;

    // max_bytes: the stale marker is only appended while the result stays within this size.
    explicit NonBlockingSnapshot(Collect collect, size_t max_bytes = SIZE_MAX)
        : state_(std::make_shared<State>()) {
        state_->collect = std::move(collect);
        state_->max_bytes = max_bytes;
    }

    // The collector thread keeps a reference to the state, so a collection stuck at destruction (or at
    // process exit) never touches freed memory; the thread exits once it is idle again.
    ~NonBlockingSnapshot() {
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            state_->stop = true;
        }
        state_->cv.notify_all();
    }

    NonBlockingSnapshot(const NonBlockingSnapshot&) = delete;
    NonBlockingSnapshot& operator=(const NonBlockingSnapshot&) = delete;

    std::string get(std::chrono::milliseconds budget) {
        State& s = *state_;
        std::unique_lock<std::mutex> lock(s.mutex);
        const bool was_busy = s.requested > s.completed;
        if (!was_busy) {
            s.requested++;
            s.request_time = Clock::now();
        }
        const uint64_t want = s.requested;
        if (!s.thread_started) {
            s.thread_started = true;
            std::thread(&NonBlockingSnapshot::run, state_).detach();
        }
        s.cv.notify_all();
        // A collection still stuck from an earlier call: answer at once from the cache.
        if (!was_busy) {
            s.cv.wait_for(lock, budget, [&] { return s.completed >= want; });
        }
        if (s.completed >= want) {
            return s.last;
        }
        const auto now = Clock::now();
        const auto busy_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - s.request_time).count();
        std::string status = "\"diagnostics_status\":{\"fresh\":false,\"collect_busy_ms\":" + std::to_string(busy_ms);
        if (s.completed > 0) {
            status += ",\"age_ms\":" +
                std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(now - s.last_time).count());
        }
        status += "}";
        if (s.completed == 0 || s.last.size() < 2 || s.last.back() != '}') {
            return "{" + status + "}";
        }
        if (s.last.size() + status.size() + 1 > s.max_bytes) {
            return s.last;
        }
        std::string out = s.last;
        out.pop_back();
        if (out.size() > 1) {
            out.push_back(',');
        }
        out += status;
        out.push_back('}');
        return out;
    }

private:
    struct State {
        std::mutex mutex;
        std::condition_variable cv;
        Collect collect;
        size_t max_bytes = SIZE_MAX;
        uint64_t requested = 0, completed = 0;
        bool thread_started = false, stop = false;
        Clock::time_point request_time{}, last_time{};
        std::string last;
    };

    static void run(std::shared_ptr<State> state) {
        State& s = *state;
        std::unique_lock<std::mutex> lock(s.mutex);
        for (;;) {
            s.cv.wait(lock, [&] { return s.stop || s.requested > s.completed; });
            if (s.requested <= s.completed) {
                return;  // stopped and idle
            }
            const uint64_t taking = s.requested;
            lock.unlock();
            std::string json;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND) || defined(__EXCEPTIONS)
            try {
                json = s.collect();
            } catch (...) {
                json = "{}";
            }
#else
            json = s.collect();
#endif
            lock.lock();
            s.last = std::move(json);
            s.last_time = Clock::now();
            s.completed = taking;
            s.cv.notify_all();
        }
    }

    std::shared_ptr<State> state_;
};

}  // namespace playgta6::os
