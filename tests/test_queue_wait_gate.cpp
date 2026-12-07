// Unit tests for QueueWaitGate: ID3D12CommandQueue::Wait ordering (#2419, d3d12_queue_wait.h).
#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "gpu/d3d12_queue_wait.h"

namespace {

int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_queue_wait_gate.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using playgta6::gpu::d3d12_guest::QueueWaitGate;
using namespace std::chrono_literals;

const int kQueueA = 0;
const int kQueueB = 1;

// Defers `fn` on `queue`, or runs it inline as the queue would when nothing is held.
void submit(QueueWaitGate& gate, const void* queue, std::function<void()> fn, std::vector<const void*> refs = {}) {
    QueueWaitGate::Op op = fn;
    if (!gate.defer(queue, op, std::move(refs))) {
        fn();
    }
}

void test_unmet_wait_orders_later_work_after_the_signal() {
    QueueWaitGate gate(10s, {}, /*watchdog=*/false);
    std::atomic<uint64_t> fence{0};
    std::vector<std::string> order;
    // Queue A waits for value 1 that queue B produces later in submission order.
    CHECK(gate.wait(&kQueueA, [&] { return fence.load() >= 1; }, "fence value 1"));
    CHECK(gate.any_held());
    submit(gate, &kQueueA, [&] { order.push_back("A consumer"); });
    submit(gate, &kQueueA, [&] { order.push_back("A signal"); });
    submit(gate, &kQueueB, [&] { order.push_back("B producer"); });  // B is not held
    gate.poll();
    CHECK(order.size() == 1);  // still waiting
    fence = 1;
    gate.poll();
    CHECK((order == std::vector<std::string>{"B producer", "A consumer", "A signal"}));
    CHECK(!gate.any_held());
    const auto s = gate.stats();
    CHECK(s.waits_held == 1 && s.ops_held == 2 && s.released_by_signal == 1 && s.released_by_timeout == 0);
}

void test_met_wait_holds_nothing() {
    QueueWaitGate gate(10s, {}, false);
    CHECK(!gate.wait(&kQueueA, [] { return true; }, "met"));
    CHECK(!gate.any_held());
    bool ran = false;
    submit(gate, &kQueueA, [&] { ran = true; });
    CHECK(ran);
}

void test_timeout_releases_loudly() {
    std::vector<std::string> logs;
    QueueWaitGate gate(2ms, [&](const std::string& line) { logs.push_back(line); }, false);
    CHECK(gate.wait(&kQueueA, [] { return false; }, "fence 0x10 value 7"));  // never signalled
    bool ran = false;
    submit(gate, &kQueueA, [&] { ran = true; });
    std::this_thread::sleep_for(10ms);
    gate.poll();
    CHECK(ran);
    CHECK(gate.stats().released_by_timeout == 1);
    CHECK(logs.size() == 1 && logs[0].find("value 7") != std::string::npos);
}

void test_drain_runs_signalled_work_first_then_forces() {
    QueueWaitGate gate(10s, {}, false);
    std::atomic<uint64_t> a_fence{0};
    std::vector<std::string> order;
    // B waits on a value nobody signals; A waits on a value B's held work signals.
    CHECK(gate.wait(&kQueueA, [&] { return a_fence.load() >= 1; }, "a"));
    submit(gate, &kQueueA, [&] { order.push_back("A"); });
    CHECK(gate.wait(&kQueueB, [] { return false; }, "b"));
    submit(gate, &kQueueB, [&] {
        order.push_back("B");
        a_fence = 1;
    });
    gate.drain();  // present: nothing stays held
    CHECK(!gate.any_held());
    CHECK(order.size() == 2);
    CHECK(gate.stats().released_by_drain >= 1);
}

void test_reset_list_flushes_the_held_execute() {
    QueueWaitGate gate(10s, {}, false);
    const int list = 0;
    CHECK(gate.wait(&kQueueA, [] { return false; }, "never"));
    bool ran = false;
    submit(gate, &kQueueA, [&] { ran = true; }, {&list});
    bool other = false;
    submit(gate, &kQueueA, [&] { other = true; });
    CHECK(gate.flush_referencing(&list));
    CHECK(ran);
    CHECK(other);  // nothing behind it is held by a wait any more
    CHECK(!gate.flush_referencing(&list));
}

void test_held_operation_resubmitting_on_its_queue_runs_inline() {
    QueueWaitGate gate(10s, {}, false);
    bool fence = false;
    std::vector<int> order;
    CHECK(gate.wait(&kQueueA, [&] { return fence; }, "x"));
    submit(gate, &kQueueA, [&] {
        order.push_back(1);
        submit(gate, &kQueueA, [&] { order.push_back(2); });  // e.g. Signal -> signal_now
    });
    fence = true;
    gate.poll();
    CHECK((order == std::vector<int>{1, 2}));
}

void test_watchdog_runs_released_work_after_wake() {
    QueueWaitGate gate(10s, {}, /*watchdog=*/true);
    std::atomic<bool> fence{false};
    std::atomic<bool> ran{false};
    CHECK(gate.wait(&kQueueA, [&] { return fence.load(); }, "w"));
    submit(gate, &kQueueA, [&] { ran = true; });
    fence = true;
    gate.wake();
    for (int i = 0; i < 1000 && !ran.load(); ++i) {
        std::this_thread::sleep_for(1ms);
    }
    CHECK(ran.load());
}

}  // namespace

int main() {
    test_unmet_wait_orders_later_work_after_the_signal();
    test_met_wait_holds_nothing();
    test_timeout_releases_loudly();
    test_drain_runs_signalled_work_first_then_forces();
    test_reset_list_flushes_the_held_execute();
    test_held_operation_resubmitting_on_its_queue_runs_inline();
    test_watchdog_runs_released_work_after_wake();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_queue_wait_gate: OK\n");
    return 0;
}
