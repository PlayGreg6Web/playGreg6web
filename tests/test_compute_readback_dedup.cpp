// Unit tests for non-blocking speculative ReadbackGate API and ComputeReadbackDedup (#2419, W5-A1).
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "gpu/compute_readback_dedup.h"
#include "gpu/d3d12_readback.h"

namespace {

int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_compute_readback_dedup.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

namespace dg = playgta6::gpu::d3d12_guest;

void report_done_seq(uint64_t done_addr, uint64_t seq) {
    auto* block = reinterpret_cast<dg::ReadbackGate::DoneBlock*>(done_addr);
    block->consumer_reports_seq.store(1, std::memory_order_release);
    block->slots[seq & (dg::ReadbackGate::kDoneSeqSlots - 1)].store(static_cast<uint32_t>(seq),
                                                                     std::memory_order_release);
    block->count.fetch_add(1, std::memory_order_acq_rel);
}

void test_nonblocking_never_parks_and_completes_out_of_order() {
    dg::ReadbackGate gate(/*hold=*/true, std::chrono::milliseconds(5000));
    CHECK(gate.nonblocking_done_address() != gate.done_address());
    const auto* raw = reinterpret_cast<const uint32_t*>(gate.nonblocking_done_address());
    CHECK(raw[1] == dg::ReadbackGate::kDoneSeqMagic && raw[2] == dg::ReadbackGate::kDoneSeqSlots);

    std::vector<int> completed_order;
    const uint32_t s1 = gate.issue_nonblocking_with_completion([&] {
        (void)gate.stats();  // runs outside mutex_: must never deadlock
        completed_order.push_back(1);
    });
    const uint32_t s2 = gate.issue_nonblocking_with_completion(
        0, 256, dg::ReadbackKind::SpeculativeComputeTexture, /*tag=*/42, [&] { completed_order.push_back(2); });
    const uint32_t s3 = gate.issue_with_completion(
        0, 128, dg::ReadbackKind::InternalDiagnostic, /*tag=*/7, [&] { completed_order.push_back(3); },
        /*fence_blocking=*/false);
    CHECK(s1 == 1 && s2 == 2 && s3 == 3);

    // Fence-blocking state is untouched: park() must NEVER hold a guest fence or spawn the poller.
    CHECK(gate.pending_count() == 0);
    CHECK(!gate.poller_running_for_tests());
    bool fence_released = false;
    CHECK(!gate.park([&] { fence_released = true; }));
    CHECK(!fence_released);
    CHECK(!gate.poller_running_for_tests());

    auto st = gate.stats();
    CHECK(st.issued == 0 && st.pending == 0 && st.signals_held == 0 && st.signals_pending == 0);
    CHECK(st.nonblocking_issued == 3 && st.nonblocking_completed == 0 && st.nonblocking_in_flight == 3);
    CHECK(st.nonblocking_in_flight_high_water == 3);
    CHECK(st.issued_by_kind[static_cast<size_t>(dg::ReadbackKind::SpeculativeComputeTexture)] == 2);
    CHECK(st.issued_by_kind[static_cast<size_t>(dg::ReadbackKind::InternalDiagnostic)] == 1);
    CHECK(st.bytes_by_kind[static_cast<size_t>(dg::ReadbackKind::SpeculativeComputeTexture)] == 256);

    // Out-of-order completion in per-seq mode: s3 finishes before s1/s2 without head-of-line blocking!
    report_done_seq(gate.nonblocking_done_address(), s3);
    CHECK(gate.is_nonblocking_complete(s3));
    CHECK(!gate.is_nonblocking_complete(s1));
    CHECK(!gate.is_nonblocking_complete(s2));
    // park() opportunistically drains completed non-blocking readbacks and still returns false.
    CHECK(!gate.park([&] { fence_released = true; }));
    CHECK(!fence_released);
    CHECK(completed_order.size() == 1 && completed_order[0] == 3);
    CHECK(gate.stats().nonblocking_completed == 1 && gate.stats().nonblocking_in_flight == 2);

    // Complete s1 and s2 via poll() / try_poll_nonblocking().
    report_done_seq(gate.nonblocking_done_address(), s1);
    CHECK(gate.try_poll_nonblocking(s1));
    CHECK(!gate.try_poll_nonblocking(s2));
    CHECK(completed_order.size() == 2 && completed_order[1] == 1);

    report_done_seq(gate.nonblocking_done_address(), s2);
    CHECK(gate.poll() == 0);  // 0 parked signals released, still drains non-blocking callback
    CHECK(completed_order.size() == 3 && completed_order[2] == 2);

    st = gate.stats();
    CHECK(st.nonblocking_issued == 3 && st.nonblocking_completed == 3 && st.nonblocking_in_flight == 0);
    CHECK(st.completed_by_kind[static_cast<size_t>(dg::ReadbackKind::SpeculativeComputeTexture)] == 2);
    CHECK(st.completed_by_kind[static_cast<size_t>(dg::ReadbackKind::InternalDiagnostic)] == 1);
    const std::string json = dg::readback_stats_json(st);
    CHECK(json.find("\"nonblocking_issued\":3") != std::string::npos);
    CHECK(json.find("\"nonblocking_completed\":3") != std::string::npos);
    CHECK(json.find("\"nonblocking_in_flight\":0") != std::string::npos);
}

void test_blocking_still_holds_fences_independently_of_nonblocking() {
    dg::ReadbackGate gate(/*hold=*/true, std::chrono::milliseconds(5000));

    int nb_ran = 0;
    int blk_ran = 0;
    const uint32_t nb_seq = gate.issue_nonblocking_with_completion(
        0, 64, dg::ReadbackKind::SpeculativeComputeTexture, 10, [&] { ++nb_ran; });
    const uint32_t blk_seq = gate.issue_with_completion(
        0, 32, dg::ReadbackKind::GuestCopyTexture, 20, [&] { ++blk_ran; });
    CHECK(nb_seq == 1 && blk_seq == 1);

    // Blocking readback MUST hold the fence signal.
    std::atomic<int> fence_signalled{0};
    CHECK(gate.park([&] { fence_signalled.fetch_add(1, std::memory_order_acq_rel); }));
    CHECK(gate.pending_count() == 1);
    CHECK(gate.stats().signals_pending == 1);
    CHECK(gate.stats().nonblocking_in_flight == 1);

    // Complete ONLY the blocking readback (count-only consumer): fence releases immediately even
    // though the speculative non-blocking readback is still in flight!
    auto* blk_done = reinterpret_cast<std::atomic<uint32_t>*>(gate.done_address());
    blk_done->fetch_add(1, std::memory_order_release);
    gate.notify();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (fence_signalled.load(std::memory_order_acquire) == 0 &&
           std::chrono::steady_clock::now() < deadline) {
        gate.poll();
        std::this_thread::yield();
    }
    CHECK(fence_signalled.load(std::memory_order_acquire) == 1);
    CHECK(blk_ran == 1 && nb_ran == 0);
    CHECK(gate.pending_count() == 0);
    CHECK(gate.stats().nonblocking_in_flight == 1);
    // Subsequent fence is NOT held even while non-blocking readback stays in flight.
    CHECK(!gate.park([] {}));

    // Now finish the non-blocking readback (count-only consumer on nb_done_).
    auto* nb_done = reinterpret_cast<std::atomic<uint32_t>*>(gate.nonblocking_done_address());
    nb_done->fetch_add(1, std::memory_order_release);
    CHECK(gate.poll_nonblocking() == 1);
    CHECK(nb_ran == 1);
    CHECK(gate.stats().nonblocking_in_flight == 0);

    // Check Guest* aliases map to expected ReadbackKind slots.
    const auto st = gate.stats();
    CHECK(st.issued_by_kind[static_cast<size_t>(dg::ReadbackKind::GuestCopyTexture)] == 1);
    CHECK(st.completed_by_kind[static_cast<size_t>(dg::ReadbackKind::GuestCopyTexture)] == 1);
    static_assert(dg::ReadbackKind::GuestCopyBuffer == dg::ReadbackKind::Buffer);
    static_assert(dg::ReadbackKind::GuestCopyTexture == dg::ReadbackKind::Texture);
    static_assert(dg::ReadbackKind::GuestResolveQuery == dg::ReadbackKind::OcclusionQuery);
}

void test_nonblocking_reset_and_destructor_no_leaks_or_deadlock() {
    std::atomic<int> destroyed{0};
    struct ReentrantGuard {
        dg::ReadbackGate* g;
        std::atomic<int>* count;
        ReentrantGuard(dg::ReadbackGate* gate, std::atomic<int>* c) : g(gate), count(c) {}
        ~ReentrantGuard() {
            (void)g->stats();
            count->fetch_add(1, std::memory_order_relaxed);
        }
    };

    std::weak_ptr<int> weak_scratch;
    {
        dg::ReadbackGate gate(/*hold=*/true, std::chrono::milliseconds(5000));
        {
            auto scratch = std::make_shared<int>(99);
            weak_scratch = scratch;
            auto rg = std::make_shared<ReentrantGuard>(&gate, &destroyed);
            gate.issue_nonblocking_with_completion([scratch, rg] {}, dg::ReadbackKind::Other, 1);
        }
        CHECK(!weak_scratch.expired());
        CHECK(gate.stats().nonblocking_in_flight == 1);

        CHECK(gate.reset(/*release_parked=*/false) == 0);
        CHECK(weak_scratch.expired());
        CHECK(destroyed.load(std::memory_order_acquire) == 1);
        CHECK(gate.stats().nonblocking_in_flight == 0);
        CHECK(gate.stats().nonblocking_issued == 0);

        // Usable again after reset; pending callback destroyed cleanly in ~ReadbackGate().
        {
            auto scratch2 = std::make_shared<int>(77);
            weak_scratch = scratch2;
            auto rg2 = std::make_shared<ReentrantGuard>(&gate, &destroyed);
            const uint32_t fresh = gate.issue_nonblocking_with_completion([scratch2, rg2] {});
            CHECK(fresh == 1);
        }
        CHECK(!weak_scratch.expired());
    }
    CHECK(weak_scratch.expired());
    CHECK(destroyed.load(std::memory_order_acquire) == 2);
}

void test_dedup_epoch_and_in_flight_rules() {
    dg::ComputeReadbackDedup dedup;
    // Present epoch 0 works cleanly (not confused with uninitialized 0).
    CHECK(dedup.try_acquire(/*texture_id=*/100, /*mip=*/0, /*present_epoch=*/0));
    CHECK(dedup.is_in_flight(100, 0));
    // Duplicate in same epoch while in-flight -> skipped_in_flight.
    CHECK(!dedup.try_acquire(100, 0, 0));
    // Next present epoch while STILL in-flight -> still skipped_in_flight (must not poison epoch 1).
    CHECK(!dedup.try_acquire(100, 0, 1));
    // Different mip of same texture is independent.
    CHECK(dedup.try_acquire(100, 1, 0));

    CHECK(dedup.release(100, 0));
    CHECK(!dedup.is_in_flight(100, 0));
    CHECK(!dedup.release(100, 0));  // idempotent

    // Same present epoch 0 after completion -> skipped_same_present.
    CHECK(!dedup.try_acquire(100, 0, 0));
    // Next present epoch 1 after completion -> allowed!
    CHECK(dedup.try_acquire(100, 0, 1));
    CHECK(dedup.is_in_flight(100, 0));

    const auto st = dedup.stats();
    CHECK(st.acquired == 3);
    CHECK(st.skipped_in_flight == 2);
    CHECK(st.skipped_same_present == 1);
    CHECK(st.released == 1);
    CHECK(st.active_entries == 2);
    CHECK(st.in_flight_entries == 2);
}

void test_dedup_destroy_scoped_release_and_bounded_capacity() {
    dg::ComputeReadbackDedup dedup(/*capacity=*/4);
    CHECK(dedup.capacity() == 4);

    // Fill all 4 slots with in-flight readbacks.
    for (uint32_t tex = 1; tex <= 4; ++tex) {
        CHECK(dedup.try_acquire(tex, 0, 10));
    }
    // 5th texture rejected while all 4 slots are in flight (never evicts in-flight entries).
    CHECK(!dedup.try_acquire(5, 0, 10));
    CHECK(dedup.stats().skipped_capacity == 1);
    CHECK(dedup.stats().active_entries == 4);

    // Release textures 2 then 1 -> texture 2 has older last_used_tick, so LRU evicts texture 2.
    CHECK(dedup.release(2, 0));
    CHECK(dedup.release(1, 0));
    CHECK(dedup.try_acquire(5, 0, 10));
    CHECK(dedup.stats().evicted == 1);
    CHECK(dedup.stats().active_entries == 4);
    CHECK(dedup.is_in_flight(3, 0) && dedup.is_in_flight(4, 0) && dedup.is_in_flight(5, 0));

    // Texture destruction cleans up all mips (both in-flight and idle) and tolerates late release.
    CHECK(dedup.release(3, 0));
    CHECK(dedup.try_acquire(3, 1, 10));  // evicts idle (1,0), now tex 3 has mip 0 (idle) & mip 1 (in-flight)
    CHECK(dedup.on_texture_destroyed(3) == 2);
    CHECK(!dedup.is_in_flight(3, 1));
    CHECK(!dedup.release(3, 1));  // late callback release after destroy is a clean no-op
    CHECK(dedup.try_acquire(3, 0, 10));  // reused ID can acquire immediately in same epoch

    // Integrated ReadbackGate + ComputeReadbackDedup + ScopedRelease RAII flow.
    dg::ReadbackGate gate(/*hold=*/true, std::chrono::milliseconds(5000));
    dedup.reset();
    CHECK(dedup.stats().active_entries == 0 && dedup.stats().in_flight_entries == 0);

    CHECK(dedup.try_acquire(77, 0, 5));
    auto lease = std::make_shared<dg::ComputeReadbackDedup::ScopedRelease>(&dedup, 77, 0);
    int retiled = 0;
    const uint32_t seq = gate.issue_nonblocking_with_completion(
        0, 512, dg::ReadbackKind::SpeculativeComputeTexture, 77, [lease, &retiled] {
            ++retiled;
            lease->reset();
        });
    lease.reset();  // callback owns the only remaining reference
    CHECK(dedup.is_in_flight(77, 0));
    CHECK(!dedup.try_acquire(77, 0, 5));
    CHECK(!gate.park([] {}));  // never holds guest fence

    report_done_seq(gate.nonblocking_done_address(), seq);
    CHECK(!gate.park([] {}));  // drains completion, retiles, and releases dedup lease
    CHECK(retiled == 1);
    CHECK(!dedup.is_in_flight(77, 0));
    CHECK(!dedup.try_acquire(77, 0, 5));  // still deduplicated within epoch 5
    CHECK(dedup.try_acquire(77, 0, 6));   // allowed on next present epoch 6
}

}  // namespace

int main() {
    test_nonblocking_never_parks_and_completes_out_of_order();
    test_blocking_still_holds_fences_independently_of_nonblocking();
    test_nonblocking_reset_and_destructor_no_leaks_or_deadlock();
    test_dedup_epoch_and_in_flight_rules();
    test_dedup_destroy_scoped_release_and_bounded_capacity();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_compute_readback_dedup: %d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_compute_readback_dedup: OK");
    return 0;
}
