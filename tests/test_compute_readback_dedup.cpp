// Unit tests for non-blocking speculative ReadbackGate API and ComputeReadbackDedup (#2419, W5-A1).
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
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

void test_nonblocking_abi_flag_and_coalesce_state() {
    static_assert(playgta6::kGpuPacketFlagNonBlockingReadback == (1u << 0));
    static_assert(sizeof(playgta6::GpuPacketHeader) == 8);

    playgta6::gpu::CommandEncoder enc;
    uint8_t host_buf[256] = {};
    const uint64_t host_base = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(host_buf));
    constexpr uint64_t kGuestBase = 0x400000ull;
    constexpr uint64_t kDoneAddr = 0x10000ull;

    playgta6::GpuReadbackBufferPayload p1{};
    p1.buffer_id = 7u;
    p1.src_offset = 16u;
    p1.size = 32u;
    p1.dst_addr = host_base;
    p1.done_addr = kDoneAddr;

    const size_t seq_offset = enc.size() + sizeof(playgta6::GpuPacketHeader);
    enc.emit_packet(playgta6::GpuOpcode::ReadbackBuffer, &p1, sizeof(p1));
    const size_t single_pkt_size = enc.size();

    dg::ReadbackBufferCoalesceState coal;
    coal.note_emitted(playgta6::GpuOpcode::ReadbackBuffer, seq_offset, enc.size(), &p1, sizeof(p1), kGuestBase);
    uint64_t last_bytes = 32u;

    auto verify_ok = [&](uint64_t gva, size_t len) -> void* {
        if (gva < kGuestBase || gva - kGuestBase + len > sizeof(host_buf)) {
            return nullptr;
        }
        return host_buf + (gva - kGuestBase);
    };

    // Contiguous second and third readbacks coalesce in place without growing the encoder.
    playgta6::GpuReadbackBufferPayload p2 = p1;
    p2.src_offset = 48u;
    p2.size = 64u;
    p2.dst_addr = host_base + 32u;
    CHECK(coal.try_coalesce(enc, seq_offset, /*last_retile=*/false, last_bytes, &p2, sizeof(p2),
                            kGuestBase + 32u, verify_ok));
    CHECK(last_bytes == 96u);
    CHECK(enc.size() == single_pkt_size);

    playgta6::GpuReadbackBufferPayload p3 = p1;
    p3.src_offset = 112u;
    p3.size = 16u;
    p3.dst_addr = host_base + 96u;
    CHECK(coal.try_coalesce(enc, seq_offset, /*last_retile=*/false, last_bytes, &p3, sizeof(p3),
                            kGuestBase + 96u, verify_ok));
    CHECK(last_bytes == 112u);
    CHECK(enc.size() == single_pkt_size);

    playgta6::GpuReadbackBufferPayload decoded{};
    std::memcpy(&decoded, enc.data() + seq_offset, sizeof(decoded));
    CHECK(decoded.buffer_id == 7u && decoded.src_offset == 16u && decoded.size == 112u &&
          decoded.dst_addr == host_base && decoded.done_addr == kDoneAddr);

    // Non-contiguous src_offset, guest VA, host dst_addr, different buffer/done_addr, retile,
    // host-span failure, and > kMaxCoalescedBytes must all refuse coalescing.
    playgta6::GpuReadbackBufferPayload bad = p1;
    bad.src_offset = 128u + 4u;
    bad.size = 16u;
    bad.dst_addr = host_base + 112u;
    CHECK(!coal.try_coalesce(enc, seq_offset, false, last_bytes, &bad, sizeof(bad), kGuestBase + 112u, verify_ok));

    bad.src_offset = 128u;
    CHECK(!coal.try_coalesce(enc, seq_offset, false, last_bytes, &bad, sizeof(bad), kGuestBase + 116u, verify_ok));

    bad.dst_addr = host_base + 116u;
    CHECK(!coal.try_coalesce(enc, seq_offset, false, last_bytes, &bad, sizeof(bad), kGuestBase + 112u, verify_ok));

    bad.dst_addr = host_base + 112u;
    bad.buffer_id = 8u;
    CHECK(!coal.try_coalesce(enc, seq_offset, false, last_bytes, &bad, sizeof(bad), kGuestBase + 112u, verify_ok));

    bad.buffer_id = 7u;
    bad.done_addr = kDoneAddr + 16u;
    CHECK(!coal.try_coalesce(enc, seq_offset, false, last_bytes, &bad, sizeof(bad), kGuestBase + 112u, verify_ok));

    bad.done_addr = kDoneAddr;
    CHECK(!coal.try_coalesce(enc, seq_offset, /*last_retile=*/true, last_bytes, &bad, sizeof(bad),
                             kGuestBase + 112u, verify_ok));
    CHECK(!coal.try_coalesce(enc, seq_offset, false, last_bytes, &bad, sizeof(bad), kGuestBase + 112u,
                             [](uint64_t, size_t) -> void* { return nullptr; }));

    bad.size = dg::ReadbackBufferCoalesceState::kMaxCoalescedBytes;
    CHECK(!coal.try_coalesce(enc, seq_offset, false, last_bytes, &bad, sizeof(bad), kGuestBase + 112u,
                             [&](uint64_t, size_t) -> void* { return host_buf; }));

    // Any intervening packet in CommandEncoder breaks coalescing.
    bad.size = 16u;
    enc.nop();
    CHECK(!coal.try_coalesce(enc, seq_offset, false, last_bytes, &bad, sizeof(bad), kGuestBase + 112u, verify_ok));
    CHECK(last_bytes == 112u);

    coal.reset();
    CHECK(!coal.valid);
}

void test_park_for_seq_per_queue_and_out_of_order() {
    dg::ReadbackGate gate(/*hold=*/true, std::chrono::milliseconds(5000));

    CHECK(!gate.has_pending_up_to(0));
    CHECK(!gate.has_pending_up_to(1));
    CHECK(gate.is_seq_reported(0));
    CHECK(!gate.is_seq_reported(1));

    const uint64_t s1 = gate.issue64(0, 16, dg::ReadbackKind::Buffer, 1);
    const uint64_t s2 = gate.issue64(0, 16, dg::ReadbackKind::Buffer, 2);
    const uint64_t s3 = gate.issue64(0, 16, dg::ReadbackKind::Buffer, 3);
    const uint64_t s4 = gate.issue64(0, 16, dg::ReadbackKind::Buffer, 4);
    CHECK(s1 == 1 && s2 == 2 && s3 == 3 && s4 == 4);
    CHECK(gate.has_pending_up_to(1) && gate.has_pending_up_to(2) && gate.has_pending_up_to(4));
    CHECK(gate.has_pending_up_to(99));  // clamped to issued_ = 4

    // required_seq == 0 never parks even while other queues have pending readbacks.
    bool q0_ran = false;
    CHECK(!gate.park_for_seq([&] { q0_ran = true; }, 0));
    CHECK(!q0_ran && gate.stats().signals_pending == 0);

    // Queue A parks behind seq 4; Queue B parks behind seq 2 (placed behind A in parked_).
    std::mutex order_mu;
    std::vector<int> released_order;
    auto push_order = [&](int tag) {
        std::lock_guard<std::mutex> lk(order_mu);
        released_order.push_back(tag);
    };
    auto wait_order_size = [&](size_t want) -> bool {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        for (;;) {
            {
                std::lock_guard<std::mutex> lk(order_mu);
                if (released_order.size() >= want) {
                    return true;
                }
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            gate.poll();
            std::this_thread::yield();
        }
    };
    CHECK(gate.park_for_seq([&] { push_order(40); }, s4));
    CHECK(gate.park_for_seq([&] { push_order(20); }, s2));
    CHECK(gate.stats().signals_pending == 2);

    // Out-of-order per-seq completion: seq 2 finishes before seq 1 -> neither fence releases yet,
    // because seq 1 <= 2 has not landed yet.
    report_done_seq(gate.done_address(), s2);
    CHECK(gate.is_seq_reported(s2));
    CHECK(!gate.is_seq_reported(s1));
    CHECK(gate.has_pending_up_to(s2));
    CHECK(gate.poll() == 0);
    {
        std::lock_guard<std::mutex> lk(order_mu);
        CHECK(released_order.empty());
    }

    // Now seq 1 lands -> all seqs <= 2 are reported! Queue B releases immediately without waiting
    // behind Queue A (which still waits for seq 3 & 4).
    report_done_seq(gate.done_address(), s1);
    gate.notify();
    CHECK(gate.is_seq_reported(s1));
    CHECK(!gate.has_pending_up_to(s2));
    CHECK(gate.has_pending_up_to(s3));
    CHECK(wait_order_size(1));
    {
        std::lock_guard<std::mutex> lk(order_mu);
        CHECK(released_order.size() == 1 && released_order[0] == 20);
    }
    CHECK(gate.stats().signals_pending == 1);

    // Queue C with required_seq <= 2 does NOT park even while Queue A (required_seq = 4) is parked!
    bool qc_ran = false;
    CHECK(!gate.park_for_seq([&] { qc_ran = true; }, s2));
    CHECK(!qc_ran && gate.stats().signals_pending == 1);

    // Untargeted park() entries stay strictly FIFO behind earlier untargeted entries.
    CHECK(gate.park([&] { push_order(41); }));
    CHECK(gate.park([&] { push_order(42); }));
    CHECK(gate.stats().signals_pending == 3);

    // Report seq 4 before seq 3: still held until seq 3 completes.
    report_done_seq(gate.done_address(), s4);
    CHECK(gate.is_seq_reported(s4) && !gate.is_seq_reported(s3));
    CHECK(gate.has_pending_up_to(s4));
    CHECK(gate.poll() == 0);

    report_done_seq(gate.done_address(), s3);
    gate.notify();
    CHECK(!gate.has_pending_up_to(s4));
    CHECK(wait_order_size(4));
    {
        std::lock_guard<std::mutex> lk(order_mu);
        CHECK(released_order.size() == 4 && released_order[1] == 40 && released_order[2] == 41 &&
              released_order[3] == 42);
    }
    CHECK(gate.stats().signals_pending == 0);

    // Same-target ordering: an incoming park_for_seq(s5) drains earlier ready signals for <= s5
    // before returning false so signal ordering on the same queue is preserved.
    const uint64_t s5 = gate.issue64(0, 16, dg::ReadbackKind::Buffer, 5);
    std::mutex same_mu;
    std::vector<int> q_same;
    auto push_same = [&](int v) {
        std::lock_guard<std::mutex> lk(same_mu);
        q_same.push_back(v);
    };
    CHECK(gate.park_for_seq([&] { push_same(1); }, s5));
    CHECK(gate.park_for_seq([&] { push_same(2); }, s5));
    report_done_seq(gate.done_address(), s5);
    if (!gate.park_for_seq([&] { push_same(3); }, s5)) {
        push_same(3);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    for (;;) {
        {
            std::lock_guard<std::mutex> lk(same_mu);
            if (q_same.size() >= 3) {
                break;
            }
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            break;
        }
        gate.poll();
        std::this_thread::yield();
    }
    {
        std::lock_guard<std::mutex> lk(same_mu);
        CHECK(q_same.size() == 3 && q_same[0] == 1 && q_same[1] == 2 && q_same[2] == 3);
    }

    // Timeout release works cleanly with park_for_seq as well.
    {
        dg::ReadbackGate tg(/*hold=*/true, std::chrono::milliseconds(10));
        tg.set_release_on_timeout(true, std::chrono::milliseconds(20));
        const uint64_t ts = tg.issue64(0, 8, dg::ReadbackKind::Buffer, 9);
        std::atomic<int> released{0};
        CHECK(tg.park_for_seq([&] { released.fetch_add(1, std::memory_order_acq_rel); }, ts));
        const auto t_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (released.load(std::memory_order_acquire) == 0 &&
               std::chrono::steady_clock::now() < t_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CHECK(released.load(std::memory_order_acquire) == 1);
        CHECK(tg.stats().timed_out_releases >= 1);
        CHECK(!tg.has_pending_up_to(ts));
    }
}

}  // namespace

void test_dedup_throttle_interval_and_budget() {
    using T = dg::ComputeReadbackDedup::Throttle;
    // Interval: at most one read-back per key every 3 present epochs.
    {
        dg::ComputeReadbackDedup dedup;
        const T every3{3, 0};
        CHECK(dedup.try_acquire(1, 0, 10, 100, every3));
        CHECK(dedup.release(1, 0));
        CHECK(!dedup.try_acquire(1, 0, 11, 100, every3));
        CHECK(!dedup.try_acquire(1, 0, 12, 100, every3));
        CHECK(dedup.try_acquire(1, 0, 13, 100, every3));  // the next write after the interval
        CHECK(dedup.try_acquire(2, 0, 13, 100, every3));  // a new key is never held back by the interval
        const auto st = dedup.stats();
        CHECK(st.skipped_interval == 2 && st.acquired == 3 && st.acquired_bytes == 300);
        // A lower epoch (counter source change) is not treated as "too recent".
        CHECK(dedup.release(1, 0));
        CHECK(dedup.try_acquire(1, 0, 5, 100, every3));
    }
    // Budget: 250 bytes per epoch; the first read-back of an epoch always passes.
    {
        dg::ComputeReadbackDedup dedup;
        const T budget{0, 250};
        CHECK(dedup.try_acquire(1, 0, 1, 200, budget));
        CHECK(!dedup.try_acquire(2, 0, 1, 100, budget));  // 300 > 250
        CHECK(dedup.try_acquire(3, 0, 1, 50, budget));    // 250 fits
        CHECK(dedup.try_acquire(4, 0, 2, 1000, budget));  // new epoch: first passes even over budget
        CHECK(!dedup.try_acquire(2, 0, 2, 1, budget));
        CHECK(dedup.try_acquire(2, 0, 3, 100, budget));   // the skipped key gets the next epoch
        const auto st = dedup.stats();
        CHECK(st.skipped_budget == 2 && st.acquired == 4 && st.acquired_bytes == 1350);
        CHECK(!dedup.is_in_flight(5, 0) && st.active_entries == 4);  // a skipped new key takes no slot
    }
    // Off (default): unchanged behaviour, including through the process-wide setter.
    {
        dg::ComputeReadbackDedup dedup;
        CHECK(dg::ComputeReadbackDedup::throttle().min_presents == 0 &&
              dg::ComputeReadbackDedup::throttle().max_bytes_per_present == 0);
        for (uint64_t epoch = 0; epoch < 4; ++epoch) {
            CHECK(dedup.try_acquire(1, 0, epoch, 1u << 20));
            CHECK(dedup.release(1, 0));
        }
        dg::ComputeReadbackDedup::set_throttle(T{2, 0});
        CHECK(!dedup.try_acquire(1, 0, 4, 1));
        CHECK(dedup.try_acquire(1, 0, 5, 1));
        dg::ComputeReadbackDedup::set_throttle(T{});
        CHECK(dedup.stats().skipped_interval == 1);
    }
}

int main() {
    test_nonblocking_never_parks_and_completes_out_of_order();
    test_blocking_still_holds_fences_independently_of_nonblocking();
    test_nonblocking_reset_and_destructor_no_leaks_or_deadlock();
    test_dedup_epoch_and_in_flight_rules();
    test_dedup_destroy_scoped_release_and_bounded_capacity();
    test_dedup_throttle_interval_and_budget();
    test_nonblocking_abi_flag_and_coalesce_state();
    test_park_for_seq_per_queue_and_out_of_order();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_compute_readback_dedup: %d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_compute_readback_dedup: OK");
    return 0;
}
