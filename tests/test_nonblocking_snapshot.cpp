// Non-blocking diagnostics snapshot (os/nonblocking_snapshot.h, #2419): a collection that blocks on a
// held lock must not block get(); it gets the previous snapshot marked stale instead.

#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>

#include "os/nonblocking_snapshot.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_nonblocking_snapshot.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl((expr), #expr, __LINE__)

using playgta6::os::NonBlockingSnapshot;
using Clock = std::chrono::steady_clock;

bool has(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

int64_t ms_since(Clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
}

}  // namespace

int main() {
    // The section lock: the collector takes it, the "GPU producer" (this thread) holds it.
    std::mutex section_lock;
    std::atomic<int> value{1};
    std::atomic<int> collections{0};
    NonBlockingSnapshot snapshot(
        [&] {
            std::lock_guard<std::mutex> lock(section_lock);
            collections++;
            return "{\"value\":" + std::to_string(value.load()) + "}";
        },
        /*max_bytes=*/4096);

    // Uncontended: fresh and unchanged (no status marker).
    CHECK(snapshot.get(std::chrono::seconds(5)) == "{\"value\":1}");
    value = 2;
    CHECK(snapshot.get(std::chrono::seconds(5)) == "{\"value\":2}");

    // Contended: returns within the budget with the cached snapshot plus a stale marker.
    {
        std::unique_lock<std::mutex> held(section_lock);
        value = 3;
        auto t0 = Clock::now();
        std::string s = snapshot.get(std::chrono::milliseconds(5));
        CHECK(ms_since(t0) < 500);
        CHECK(has(s, "\"value\":2"));
        CHECK(has(s, "\"diagnostics_status\":{\"fresh\":false,\"collect_busy_ms\":"));
        CHECK(has(s, "\"age_ms\":"));
        // Collection still stuck: the next call does not wait at all, even with a long budget.
        t0 = Clock::now();
        s = snapshot.get(std::chrono::seconds(30));
        CHECK(ms_since(t0) < 100);
        CHECK(has(s, "\"value\":2") && has(s, "\"fresh\":false"));
    }
    // Lock released: the stuck collection finishes; the following call is fresh again.
    {
        const auto deadline = Clock::now() + std::chrono::seconds(10);
        std::string s;
        do {
            s = snapshot.get(std::chrono::seconds(5));
        } while (s != "{\"value\":3}" && Clock::now() < deadline);
        CHECK(s == "{\"value\":3}");
    }

    // Nothing finished yet: only the status object.
    {
        std::mutex never;
        std::unique_lock<std::mutex> held(never);
        auto* blocked = new NonBlockingSnapshot([&] {
            std::lock_guard<std::mutex> lock(never);
            return std::string("{\"x\":1}");
        });
        const auto t0 = Clock::now();
        const std::string s = blocked->get(std::chrono::milliseconds(5));
        CHECK(ms_since(t0) < 500);
        CHECK(s.rfind("{\"diagnostics_status\":{\"fresh\":false,\"collect_busy_ms\":", 0) == 0);
        CHECK(!has(s, "age_ms"));
        // Destroying the snapshot while its collection is stuck is safe (the thread owns the state).
        delete blocked;
        held.unlock();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    // The marker is dropped when it would push the result past max_bytes.
    {
        std::mutex lock;
        const std::string big = "{\"pad\":\"" + std::string(90, 'a') + "\"}";
        NonBlockingSnapshot capped(
            [&] {
                std::lock_guard<std::mutex> g(lock);
                return big;
            },
            /*max_bytes=*/big.size() + 10);
        CHECK(capped.get(std::chrono::seconds(5)) == big);
        std::unique_lock<std::mutex> held(lock);
        CHECK(capped.get(std::chrono::milliseconds(5)) == big);
        held.unlock();
        capped.get(std::chrono::seconds(5));
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "%d test(s) failed\n", g_failures);
        return 1;
    }
    std::printf("test_nonblocking_snapshot: ok\n");
    return 0;
}
