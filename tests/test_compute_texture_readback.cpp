// Unit tests for the compute-written texture read-back re-tile (runtime/gpu/compute_texture_readback.h)
// and its round trip against gfx10_detile. Synthetic data only.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "gpu/compute_texture_readback.h"
#include "gpu/d3d12_readback.h"
#include "gpu/gfx10_detile.h"
#include "os/runtime_thread_counter.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_compute_texture_readback.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6::gpu;
namespace cr = playgta6::gpu::compute_readback;

std::vector<uint8_t> synth(size_t n, uint32_t seed) {
    std::vector<uint8_t> v(n);
    uint32_t x = seed * 2654435761u + 1u;
    for (size_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        v[i] = static_cast<uint8_t>(x & 0x7Fu);  // never all-0xFF
    }
    return v;
}

// Every swizzle mode the detiler supports (console layout 0x100 | mode) x the float formats:
// re-tile -> detile is the identity, and the bytes outside the mip are untouched.
void test_round_trip_all_modes() {
    const uint32_t modes[] = {0, 1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 25, 26, 27, 29, 30, 31};
    const uint32_t formats[] = {41, 54, 16, 34, 10, 2};
    const uint32_t sizes[][2] = {{256, 256}, {64, 32}, {100, 60}, {17, 5}};
    uint32_t seed = 1;
    uint32_t planned = 0;
    for (uint32_t mode : modes) {
        if (!gfx10::is_swizzle_supported(static_cast<gfx10::SwizzleMode>(mode))) continue;
        for (uint32_t f : formats) {
            for (const auto& sz : sizes) {
                for (uint32_t mips : {1u, 4u}) {
                    cr::Target t;
                    t.dxgi_format = f;
                    t.width = sz[0];
                    t.height = sz[1];
                    t.mip_levels = mips;
                    t.d3d12_layout = 0x100u | mode;
                    t.is_2d = true;
                    for (uint32_t mip = 0; mip < mips; ++mip) {
                        const cr::Plan p = cr::plan_readback(t, mip);
                        if (!p.ok) continue;  // unplaceable combination: nothing to read back
                        ++planned;
                        const std::vector<uint8_t> lin = synth(p.linear_bytes, ++seed);
                        std::vector<uint8_t> surface(p.surface_bytes, 0xA5);
                        CHECK(cr::retile_into_guest(p, lin.data(), lin.size(), surface.data(), surface.size()));
                        std::vector<uint8_t> back;
                        const gfx10::DetileResult r =
                            gfx10::detile_surface_subresource(p.desc, mip, 0u, surface.data(), surface.size(), back);
                        CHECK(r.ok);
                        CHECK(back == lin);
                        // a second mip written afterwards must not disturb this one
                        if (mip + 1 < mips) {
                            const cr::Plan q = cr::plan_readback(t, mip + 1);
                            if (q.ok) {
                                const std::vector<uint8_t> lin2 = synth(q.linear_bytes, ++seed);
                                CHECK(cr::retile_into_guest(q, lin2.data(), lin2.size(), surface.data(),
                                                            surface.size()));
                                gfx10::detile_surface_subresource(p.desc, mip, 0u, surface.data(), surface.size(), back);
                                CHECK(back == lin);
                            }
                        }
                    }
                }
            }
        }
    }
    CHECK(planned > 100);
}

void test_plan_rejects() {
    cr::Target t;
    t.dxgi_format = 41;
    t.width = t.height = 256;
    t.d3d12_layout = 0x100u | 9u;
    t.is_2d = true;
    CHECK(cr::plan_readback(t, 0).ok);
    CHECK(cr::plan_readback(t, 0).row_bytes == 1024u);
    CHECK(!cr::plan_readback(t, 1).ok);  // one mip level only
    cr::Target u = t;
    u.is_2d = false;
    CHECK(!cr::plan_readback(u, 0).ok);
    u = t;
    u.dxgi_format = 28;  // R8G8B8A8_UNORM is not a float format
    CHECK(!cr::plan_readback(u, 0).ok);
    u = t;
    u.d3d12_layout = 1;  // D3D12 ROW_MAJOR: not a console layout
    CHECK(!cr::plan_readback(u, 0).ok);
    u = t;
    u.width = u.height = 1024;  // 4 MiB tight: over the cap
    CHECK(!cr::plan_readback(u, 0).ok);
    u = t;
    u.d3d12_layout = 0x100u | 4u;  // undocumented swizzle mode
    CHECK(!cr::plan_readback(u, 0).ok);
}

// Only real GPU results: an untouched (sentinel) scratch is never written to the guest.
void test_never_fabricated() {
    cr::Target t;
    t.dxgi_format = 41;
    t.width = t.height = 64;
    t.d3d12_layout = 0x100u | 10u;
    t.is_2d = true;
    const cr::Plan p = cr::plan_readback(t, 0);
    CHECK(p.ok);
    std::vector<uint8_t> scratch(p.linear_bytes);
    cr::fill_sentinel(scratch.data(), scratch.size());
    CHECK(!cr::was_delivered(scratch.data(), scratch.size()));
    std::vector<uint8_t> surface(p.surface_bytes, 0x5A);
    const std::vector<uint8_t> before = surface;
    CHECK(!cr::retile_into_guest(p, scratch.data(), scratch.size(), surface.data(), surface.size()));
    CHECK(surface == before);
    scratch[scratch.size() / 2] = 0x00;  // the consumer wrote something
    CHECK(cr::was_delivered(scratch.data(), scratch.size()));
    CHECK(cr::retile_into_guest(p, scratch.data(), scratch.size(), surface.data(), surface.size()));
    // short buffers are rejected
    CHECK(!cr::retile_into_guest(p, scratch.data(), scratch.size() - 4, surface.data(), surface.size()));
    CHECK(!cr::retile_into_guest(p, scratch.data(), scratch.size(), surface.data(), surface.size() - 1));
}

// The gate runs a read-back's completion callback once, in order, only after the consumer reported
// it done (the consumer adds 1 to the u32 at done_address), and marks no guest range for va 0.
void test_gate_completion_callback() {
    d3d12_guest::ReadbackGate gate(/*hold=*/false, std::chrono::milliseconds(5000));
    std::vector<int> order;
    const uint32_t s1 = gate.issue_with_completion(0, 0, d3d12_guest::ReadbackKind::Texture, 0, [&] { order.push_back(1); });
    const uint32_t s2 = gate.issue_with_completion(0, 0, d3d12_guest::ReadbackKind::Texture, 0, [&] { order.push_back(2); });
    CHECK(s1 == 1 && s2 == 2);
    CHECK(gate.pending_count() == 2);
    gate.poll();
    CHECK(order.empty());  // nothing completed yet: no callback
    auto* done = reinterpret_cast<std::atomic<uint32_t>*>(gate.done_address());
    done->fetch_add(1);
    CHECK(gate.try_poll_slot(1));
    CHECK(order.size() == 1 && order[0] == 1);
    done->fetch_add(1);
    CHECK(gate.try_poll_slot(2));
    CHECK(order.size() == 2 && order[1] == 2);
    gate.poll();
    CHECK(order.size() == 2);  // never run twice
}

// #2419: a consumer that reports seqs (DoneBlock slots) gets completions matched per seq. Later
// read-backs finishing first must not complete (and free the scratch of) an earlier one still in
// flight; an evicted range's scratch stays alive until its own seq is reported; u32 seq wrap works.
void report_seq(d3d12_guest::ReadbackGate& gate, uint64_t seq) {
    using Gate = d3d12_guest::ReadbackGate;
    auto* block = reinterpret_cast<Gate::DoneBlock*>(gate.done_address());
    block->consumer_reports_seq.store(1);
    block->slots[seq & (Gate::kDoneSeqSlots - 1)].store(static_cast<uint32_t>(seq));
    block->count.fetch_add(1);
}

void test_gate_per_seq_completion() {
    using Gate = d3d12_guest::ReadbackGate;
    {
        Gate gate(/*hold=*/true, std::chrono::milliseconds(5000));
        const auto* raw = reinterpret_cast<const uint32_t*>(gate.done_address());
        CHECK(raw[1] == Gate::kDoneSeqMagic && raw[2] == Gate::kDoneSeqSlots);  // what the worker looks for
        std::vector<int> order;
        std::vector<std::weak_ptr<int>> scratch;
        for (int i = 1; i <= 4; ++i) {
            auto buf = std::make_shared<int>(i);
            scratch.push_back(buf);
            gate.issue_with_completion(0, 0, d3d12_guest::ReadbackKind::Texture, 0, [buf, &order] { order.push_back(*buf); });
        }
        bool released = false;
        CHECK(gate.park([&] { released = true; }));
        report_seq(gate, 3);
        report_seq(gate, 4);  // the counter is now 2: the old gate completed seq 1 and 2 here
        gate.poll();
        CHECK(order.empty());
        CHECK(!gate.is_complete(1) && !gate.try_poll_slot(1));
        CHECK(!scratch[0].expired() && !scratch[1].expired());
        CHECK(gate.stats().per_seq && gate.stats().reported_ahead == 2 && gate.completed_count() == 0);
        CHECK(!released);
        report_seq(gate, 1);
        CHECK(gate.try_poll_slot(1) && !gate.is_complete(2));
        CHECK(order.size() == 1 && order[0] == 1 && scratch[0].expired() && !scratch[1].expired());
        report_seq(gate, 2);
        gate.poll();
        CHECK(order.size() == 4 && order[1] == 2 && order[2] == 3 && order[3] == 4);
        CHECK(released && gate.pending_count() == 0 && gate.stats().reported_ahead == 0);
    }
    {
        Gate gate(/*hold=*/true, std::chrono::milliseconds(5000), /*ring_capacity=*/16);
        gate.set_limits(/*max_pending_ranges=*/2, 0, 0);
        report_seq(gate, 0);  // flag only (slot 0 is the base value): the consumer reports seqs
        gate.poll();
        CHECK(gate.stats().per_seq && gate.completed_count() == 0);
        bool ran_evicted = false;
        std::vector<std::weak_ptr<int>> scratch;
        for (int i = 1; i <= 4; ++i) {
            auto buf = std::make_shared<int>(i);
            scratch.push_back(buf);
            gate.issue_with_completion(0, 0, d3d12_guest::ReadbackKind::Texture, 0, [buf, i, &ran_evicted] {
                if (i <= 2) ran_evicted = true;
            });
        }
        CHECK(gate.stats().ranges_evicted == 2 && gate.stats().evicted_held == 2);
        CHECK(!scratch[0].expired() && !scratch[1].expired());  // still owned: the copy may still land
        report_seq(gate, 2);
        gate.poll();
        CHECK(!scratch[0].expired() && !scratch[1].expired());
        report_seq(gate, 1);
        gate.poll();
        CHECK(scratch[0].expired() && scratch[1].expired() && !ran_evicted);
        CHECK(!scratch[2].expired());
    }
    {
        Gate gate(/*hold=*/false, std::chrono::milliseconds(5000));
        CHECK(gate.seed_sequence_for_testing(0xFFFFFFFEull));
        const uint64_t a = gate.issue64(0, 0);
        const uint64_t b = gate.issue64(0, 0);  // u32 seq 0
        const uint64_t c = gate.issue64(0, 0);
        CHECK(a == 0xFFFFFFFFull && b == 0x100000000ull && c == 0x100000001ull);
        report_seq(gate, c);
        CHECK(!gate.try_poll_slot(a) && !gate.try_poll_slot(b));
        report_seq(gate, a);
        CHECK(gate.try_poll_slot(a) && !gate.try_poll_slot(b));
        report_seq(gate, b);
        CHECK(gate.try_poll_slot(c) && gate.pending_count() == 0);
        CHECK(gate.reset() == 0);
        CHECK(gate.issue64(0, 0) == 1 && !gate.try_poll_slot(1));  // reset clears the slots too
        report_seq(gate, 1);
        CHECK(gate.try_poll_slot(1));
    }
}

// Exercises ReadbackGate lock-free idle park/poll/is_complete fast paths, fixed-size circular
// completed_ring_ wraparound, 32-bit sequence wraparound, and concurrent park/release FIFO order.
void test_readback_gate_fast_paths_and_ring_wrap() {
    d3d12_guest::ReadbackGate gate(/*hold=*/true, std::chrono::milliseconds(5000), /*ring_capacity=*/16);
    auto* done = reinterpret_cast<std::atomic<uint32_t>*>(gate.done_address());

    // 1. Idle fast path: park() returns false and poll() returns 0 with zero readbacks issued.
    bool ran = false;
    CHECK(!gate.park([&] { ran = true; }));
    CHECK(!ran);
    CHECK(gate.poll() == 0);
    CHECK(gate.is_complete(0));
    CHECK(!gate.is_complete(1));

    // 2. Issue 24 readbacks (> ring_capacity 16), complete them all, verify circular completed_ring_
    //    retains the newest 16 in exact FIFO order and lock-free is_complete() returns true.
    for (uint32_t i = 1; i <= 24; ++i) {
        const uint64_t seq = gate.issue64(0, 64, d3d12_guest::ReadbackKind::ComputeReadback, i);
        CHECK(seq == i);
    }
    CHECK(gate.pending_count() == 24);
    CHECK(!gate.is_complete(1));
    done->fetch_add(24, std::memory_order_release);
    CHECK(gate.try_poll_slot(24));
    CHECK(gate.is_complete(1));
    CHECK(gate.is_complete(24));
    CHECK(gate.pending_count() == 0);

    // Partial drain (6 slots), then full drain (10 slots) -> total 16 newest (seq 9..24).
    std::vector<d3d12_guest::ReadbackSlot> drained;
    CHECK(gate.drain_completed_slots(&drained, 6) == 6);
    CHECK(drained.size() == 6);
    CHECK(gate.drain_completed_slots(&drained, 0) == 10);
    CHECK(drained.size() == 16);
    for (size_t i = 0; i < drained.size(); ++i) {
        CHECK(drained[i].seq == 9u + i);
        CHECK(drained[i].tag == 9u + i);
        CHECK(drained[i].completed);
    }
    CHECK(gate.drain_completed_slots(nullptr, 0) == 0);

    // Now completely idle again -> lock-free park() returns false!
    CHECK(!gate.park([&] { ran = true; }));
    CHECK(!ran);

    // 3. 32-bit wraparound across 0xFFFFFFFF -> 0x100000000 with parked FIFO signals.
    CHECK(gate.seed_sequence_for_testing(0xFFFFFFFEull));
    const uint64_t w1 = gate.issue64(0, 16, d3d12_guest::ReadbackKind::Buffer, 101);
    const uint64_t w2 = gate.issue64(0, 16, d3d12_guest::ReadbackKind::Buffer, 102);
    const uint64_t w3 = gate.issue64(0, 16, d3d12_guest::ReadbackKind::Buffer, 103);
    CHECK(w1 == 0xFFFFFFFFull && w2 == 0x100000000ull && w3 == 0x100000001ull);
    std::vector<int> released;
    CHECK(gate.park([&] { released.push_back(1); }));
    CHECK(gate.park([&] { released.push_back(2); }));
    CHECK(released.empty());
    done->fetch_add(3, std::memory_order_release);
    gate.notify();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (gate.stats().signals_pending != 0 && std::chrono::steady_clock::now() < deadline) {
        gate.poll();
        std::this_thread::yield();
    }
    CHECK(gate.stats().signals_pending == 0);
    CHECK(gate.is_complete(w3));
    CHECK(released.size() == 2 && released[0] == 1 && released[1] == 2);

    // Drain with null out pointer resets completed_count_ cleanly.
    CHECK(gate.drain_completed_slots(nullptr, 2) == 2);
    CHECK(gate.drain_completed_slots(nullptr, 0) == 1);
    CHECK(gate.drain_completed_slots(nullptr, 0) == 0);
}

// Verifies ReadbackGate's poller thread (`pg6-readback-poller`) retires cleanly after idle
// timeout, decrements live_runtime_wasm_thread_count() back to baseline, respawns and completes
// new parked signals without stranding, and joins cleanly on destruction (#2419, #663).
void test_readback_poller_idle_retirement() {
    static_assert(d3d12_guest::ReadbackGate::kDefaultPollerIdleRetireTimeout ==
                  std::chrono::milliseconds(1000));

    auto wait_until = [](auto pred, std::chrono::milliseconds limit = std::chrono::milliseconds(3000)) -> bool {
        const auto deadline = std::chrono::steady_clock::now() + limit;
        while (!pred()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        return true;
    };

    const uint32_t base_live = playgta6::os::live_runtime_wasm_thread_count();
    {
        d3d12_guest::ReadbackGate gate(/*hold=*/true, std::chrono::milliseconds(5000));
        gate.set_poller_idle_retire_timeout_for_tests(std::chrono::milliseconds(30));
        auto* done = reinterpret_cast<std::atomic<uint32_t>*>(gate.done_address());

        CHECK(!gate.poller_running_for_tests());
        CHECK(playgta6::os::live_runtime_wasm_thread_count() == base_live);

        // Two park -> complete -> idle-retire -> respawn cycles.
        for (int cycle = 0; cycle < 2; ++cycle) {
            const uint64_t seq = gate.issue64(0, 16, d3d12_guest::ReadbackKind::Buffer,
                                              static_cast<uint32_t>(cycle + 1));
            CHECK(seq == static_cast<uint64_t>(cycle + 1));
            std::atomic<int> released{0};
            CHECK(gate.park([&] { released.fetch_add(1, std::memory_order_acq_rel); }));
            CHECK(gate.poller_running_for_tests());
            CHECK(wait_until([&] {
                return playgta6::os::live_runtime_wasm_thread_count() >= base_live + 1u;
            }));

            done->fetch_add(1, std::memory_order_release);
            gate.notify();
            CHECK(wait_until([&] { return released.load(std::memory_order_acquire) == 1; }));
            CHECK(gate.stats().signals_pending == 0);

            // Once parked_ stays empty past the idle timeout, poller retires and releases its
            // Wasm64 thread slot back to baseline.
            CHECK(wait_until([&] {
                return !gate.poller_running_for_tests() &&
                       playgta6::os::live_runtime_wasm_thread_count() == base_live;
            }));
        }
        // Destructor joins the retired poller handle cleanly without a final park().
    }
    CHECK(playgta6::os::live_runtime_wasm_thread_count() == base_live);
}

// Verifies ReadbackGate safe guest VA+bytes clamping, bounded memory caps (ranges_ & parked_) in
// hold=true mode with deadlock-free re-entrant destructors, non-blocking / clean Wasm64 timeout
// fallback, and safe reset(release_parked) recovery.
void test_readback_bounds_timeout_and_reset_safety() {
    auto wait_until = [](auto pred, std::chrono::milliseconds limit = std::chrono::milliseconds(3000)) -> bool {
        const auto deadline = std::chrono::steady_clock::now() + limit;
        while (!pred()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        return true;
    };

    // 1. VA + bytes overflow clamping & saturating byte counters.
    {
        d3d12_guest::ReadbackGate gate(/*hold=*/true, std::chrono::milliseconds(5000));
        auto* done = reinterpret_cast<std::atomic<uint32_t>*>(gate.done_address());
        const uint64_t s1 = gate.issue64(UINT64_MAX - 16ull, 1024ull, d3d12_guest::ReadbackKind::Buffer, 1);
        CHECK(s1 == 1);
        done->fetch_add(1, std::memory_order_release);
        CHECK(gate.try_poll_slot(s1));
        CHECK(gate.stats().clamped_ranges == 1);
        CHECK(gate.stats().pending_bytes == 0);
    }

    // 2. Bounded ranges_ (count + byte cap) and parked_ cap in hold=true mode with re-entrant dtor.
    {
        d3d12_guest::ReadbackGate gate(/*hold=*/true, std::chrono::milliseconds(5000), /*ring_capacity=*/16);
        gate.set_limits(/*max_pending_ranges=*/4, /*max_pending_bytes=*/256, /*max_parked_signals=*/3);

        std::atomic<int> evicted_dtor_calls{0};
        struct ReentrantDtor {
            d3d12_guest::ReadbackGate* g;
            std::atomic<int>* count;
            ~ReentrantDtor() {
                if (g != nullptr && count != nullptr) {
                    (void)g->stats();  // must not deadlock if destroyed on range eviction
                    count->fetch_add(1, std::memory_order_relaxed);
                }
            }
        };

        for (uint32_t i = 1; i <= 8; ++i) {
            auto guard = std::make_shared<ReentrantDtor>(ReentrantDtor{&gate, &evicted_dtor_calls});
            gate.issue_with_completion(0, 64, d3d12_guest::ReadbackKind::ComputeReadback, i, [guard] {});
        }
        const auto st = gate.stats();
        CHECK(st.ranges_evicted >= 4);
        CHECK(st.pending_bytes <= 256);
        CHECK(evicted_dtor_calls.load(std::memory_order_acquire) >= 4);

        // Parked signal cap: parking 5 signals when max_parked_signals == 3 releases oldest 2 cleanly.
        std::vector<int> overflow_order;
        for (int i = 1; i <= 5; ++i) {
            CHECK(gate.park([&, i] {
                (void)gate.stats();  // must run outside mutex_
                overflow_order.push_back(i);
            }));
        }
        CHECK(gate.stats().signals_pending == 3);
        CHECK(gate.stats().parked_overflows == 2);
        CHECK(overflow_order.size() == 2 && overflow_order[0] == 1 && overflow_order[1] == 2);

        // reset(release_parked=true) invokes remaining 3 parked signals in FIFO order outside lock.
        const size_t released = gate.reset(/*release_parked=*/true);
        CHECK(released == 3);
        CHECK(overflow_order.size() == 5 && overflow_order[2] == 3 && overflow_order[3] == 4 &&
              overflow_order[4] == 5);
        CHECK(gate.pending_count() == 0);
        CHECK(gate.stats().signals_pending == 0);
        CHECK(gate.stats().pending_bytes == 0);
        CHECK(gate.completed_count() == 0);

        // Gate remains fully usable after reset().
        auto* done = reinterpret_cast<std::atomic<uint32_t>*>(gate.done_address());
        const uint64_t fresh = gate.issue64(0, 32, d3d12_guest::ReadbackKind::Buffer, 77);
        CHECK(fresh == 1);
        done->fetch_add(1, std::memory_order_release);
        CHECK(gate.try_poll_slot(fresh));
    }

    // 3. Clean Wasm64 timeout release (no guest hang) + non-blocking / bounded wait_for_slot.
    {
        d3d12_guest::ReadbackGate gate(/*hold=*/true, std::chrono::milliseconds(15));
        gate.set_release_on_timeout(true);
        CHECK(gate.release_on_timeout());

        const uint64_t s1 = gate.issue64(0, 16, d3d12_guest::ReadbackKind::OcclusionQuery, 10);
        // Unissued sequence must return false immediately without waiting 5000 ms.
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(!gate.wait_for_slot(s1 + 99, std::chrono::milliseconds(5000)));
        const auto unissued_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        CHECK(unissued_ms < 500);

        // Non-blocking fallback (0 ms) and short bounded timeout return false cleanly.
        d3d12_guest::ReadbackSlot slot{};
        CHECK(!gate.wait_for_slot(s1, std::chrono::milliseconds(0), &slot));
        CHECK(slot.seq == s1 && !slot.completed);
        CHECK(!gate.wait_for_slot(s1, std::chrono::milliseconds(10), &slot));
        CHECK(!slot.completed);

        // Parked signal with release_on_timeout=true releases cleanly after 15 ms without hanging.
        std::atomic<int> released_by_timeout{0};
        CHECK(gate.park([&] { released_by_timeout.fetch_add(1, std::memory_order_acq_rel); }));
        CHECK(wait_until([&] { return released_by_timeout.load(std::memory_order_acquire) == 1; }));
        CHECK(gate.stats().timeouts >= 1);
        CHECK(gate.stats().timed_out_releases >= 1);
        CHECK(gate.stats().signals_pending == 0);

        // wait_for_slot wakes promptly when consumer completes and notifies.
        auto* done = reinterpret_cast<std::atomic<uint32_t>*>(gate.done_address());
        std::thread completer([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            done->fetch_add(1, std::memory_order_release);
            gate.notify();
        });
        CHECK(gate.wait_for_slot(s1, std::chrono::milliseconds(2000), &slot));
        CHECK(slot.seq == s1 && slot.completed);
        completer.join();

        // reset(release_parked=false) drops pending ranges & parked signals safely without invoking them.
        const uint64_t s2 = gate.issue64(0, 16, d3d12_guest::ReadbackKind::Buffer, 20);
        CHECK(s2 == 2);
        std::atomic<int> dropped_invoked{0};
        CHECK(gate.park([&] { dropped_invoked.fetch_add(1, std::memory_order_relaxed); }));
        CHECK(gate.reset(/*release_parked=*/false) == 1);
        CHECK(dropped_invoked.load(std::memory_order_acquire) == 0);
        CHECK(gate.stats().signals_pending == 0);
    }
}

// #2419: a read-back the consumer never answers must not park the title's fence forever. With a
// release timeout the held signal is released, the read-backs it waited for are written off (the
// signals behind them follow without another timeout), the write-off shrinks as late completions
// arrive, and a read-back answered in time keeps the normal path (no timed-out release).
void test_readback_release_after_timeout_writes_off() {
    auto wait_until = [](auto pred, std::chrono::milliseconds limit = std::chrono::milliseconds(3000)) -> bool {
        const auto deadline = std::chrono::steady_clock::now() + limit;
        while (!pred()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return true;
    };
    d3d12_guest::ReadbackGate gate(/*hold=*/true, std::chrono::milliseconds(5));
    gate.set_release_on_timeout(true, std::chrono::milliseconds(40));
    auto* done = reinterpret_cast<std::atomic<uint32_t>*>(gate.done_address());

    // Normal path: answered within the release timeout -> released by completion.
    gate.issue64(0, 8);
    std::atomic<int> normal{0};
    CHECK(gate.park([&] { normal.fetch_add(1); }));
    done->fetch_add(1, std::memory_order_release);
    gate.notify();
    CHECK(wait_until([&] { return normal.load() == 1; }));
    CHECK(gate.stats().timed_out_releases == 0);

    // Two read-backs never answered: the signal is released after ~40 ms, not before.
    gate.issue64(0, 8);
    gate.issue64(0, 8);
    std::atomic<int> stuck{0};
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(gate.park([&] { stuck.fetch_add(1); }));
    CHECK(wait_until([&] { return stuck.load() == 1; }));
    const auto held_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    CHECK(held_ms >= 30);
    d3d12_guest::ReadbackGate::Stats st = gate.stats();
    CHECK(st.timed_out_releases == 1);
    CHECK(st.abandoned == 2);
    CHECK(st.abandoned_outstanding == 2);
    CHECK(st.release_after_ms == 40);
    CHECK(st.signals_pending == 0);
    // A later signal behind the same written-off read-backs is not held again.
    CHECK(!gate.park([] {}));

    // A new read-back still holds its signal until it is answered itself: the written-off ones
    // landing late (counted first, stream order) do not release it.
    gate.issue64(0, 8);
    std::atomic<int> fresh{0};
    CHECK(gate.park([&] { fresh.fetch_add(1); }));
    done->fetch_add(2, std::memory_order_release);
    gate.notify();
    gate.poll();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(fresh.load() == 0);
    CHECK(gate.stats().abandoned_outstanding == 0);
    done->fetch_add(1, std::memory_order_release);
    gate.notify();
    CHECK(wait_until([&] { return fresh.load() == 1; }));

    CHECK(gate.completed_count() == 4);
    gate.poll();
    st = gate.stats();
    CHECK(st.pending == 0);
    CHECK(st.timed_out_releases == 1);

    const std::string json = d3d12_guest::readback_stats_json(st);
    CHECK(json.find("\"readback_timeouts_released\":1") != std::string::npos);
    CHECK(json.find("\"issued\":4") != std::string::npos);
    CHECK(json.find("\"ring_issue_slot\":4") != std::string::npos);
    CHECK(json.front() == '{' && json.back() == '}');

    // reset() clears the write-off.
    gate.reset();
    CHECK(gate.stats().abandoned_outstanding == 0);
}
}  // namespace

int main() {
    test_round_trip_all_modes();
    test_plan_rejects();
    test_never_fabricated();
    test_gate_completion_callback();
    test_gate_per_seq_completion();
    test_readback_gate_fast_paths_and_ring_wrap();
    test_readback_poller_idle_retirement();
    test_readback_bounds_timeout_and_reset_safety();
    test_readback_release_after_timeout_writes_off();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_compute_texture_readback: OK");
    return 0;
}
