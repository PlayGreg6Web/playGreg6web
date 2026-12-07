// Unit tests for reader_epochs wait/wake + lock-dropping helpers and the XMem compact-slab
// downward-evacuation planner & telemetry (#2419). Synthetic data only.

#include "os/reader_epochs.h"
#include "os/xmem_slab_reclaim.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace re = playgta6::os::reader_epochs;
namespace sr = playgta6::os::xmem_slab_reclaim;

namespace {

int g_failures = 0;

void check_impl(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [test_xmem_slab_reclaim.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

constexpr uint64_t k64K = sr::kFrameSizeBytes;
constexpr uint64_t MiB = uint64_t{1} << 20;

// ---------------------------------------------------------------------------
// 1. reader_epochs tests
// ---------------------------------------------------------------------------

void test_wait_past_wakes_immediately_on_offline_scope() {
    std::atomic<bool> reader_online{false};
    std::atomic<bool> go_offline{false};
    std::atomic<bool> stop{false};
    std::thread reader([&] {
        const re::GuestCodeScope online;
        reader_online.store(true, std::memory_order_release);
        while (!go_offline.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        {
            const re::OfflineScope offline;
            while (!stop.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    });

    while (!reader_online.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }

    const uint64_t notifies_before = re::stats().progress_notifies;
    const uint64_t stamp = re::advance();
    CHECK(!re::safe(re::horizon(), stamp));

    go_offline.store(true, std::memory_order_release);
    re::PastWait w;
    const auto t0 = std::chrono::steady_clock::now();
    // Generous 2000 ms timeout; OfflineScope should wake wait_past within a few ms.
    const bool ok = re::wait_past(w, stamp, 2'000'000);
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count();

    stop.store(true, std::memory_order_release);
    reader.join();

    CHECK(ok);
    CHECK(w.waits == 1);
    CHECK(w.hits == 1);
    CHECK(elapsed_ms < 1000);
    CHECK(re::stats().progress_notifies > notifies_before);
}

void test_wait_past_wakes_immediately_on_quiesce() {
    std::atomic<bool> reader_online{false};
    std::atomic<bool> do_quiesce{false};
    std::atomic<bool> stop{false};
    std::thread reader([&] {
        const re::GuestCodeScope online;
        reader_online.store(true, std::memory_order_release);
        while (!do_quiesce.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        re::quiesce();
        while (!stop.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });

    while (!reader_online.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }

    const uint64_t notifies_before = re::stats().progress_notifies;
    const uint64_t stamp = re::advance();
    do_quiesce.store(true, std::memory_order_release);

    re::PastWait w;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = re::wait_past(w, stamp, 2'000'000);
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count();

    stop.store(true, std::memory_order_release);
    reader.join();

    CHECK(ok);
    CHECK(w.waits == 1);
    CHECK(w.hits == 1);
    CHECK(elapsed_ms < 1000);
    CHECK(re::stats().progress_notifies > notifies_before);
}

void test_wait_past_unlocked_releases_mutex_during_wait() {
    std::mutex mtx;
    std::atomic<bool> reader_online{false};
    std::atomic<bool> go{false};
    std::atomic<bool> stop{false};
    std::atomic<bool> reader_acquired_mtx{false};

    // Lagging reader MUST acquire `mtx` before it can enter OfflineScope.
    // If wait_past_unlocked did not drop `mtx`, this would stall until timeout.
    std::thread reader([&] {
        const re::GuestCodeScope online;
        reader_online.store(true, std::memory_order_release);
        while (!go.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        {
            std::lock_guard<std::mutex> guard(mtx);
            reader_acquired_mtx.store(true, std::memory_order_release);
        }
        {
            const re::OfflineScope offline;
            while (!stop.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    });

    while (!reader_online.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }

    std::unique_lock<std::mutex> lock(mtx);
    const uint64_t stamp = re::advance();
    go.store(true, std::memory_order_release);

    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = re::wait_past_unlocked(stamp, lock, 2'000'000u);
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count();

    CHECK(ok);
    CHECK(lock.owns_lock());
    CHECK(reader_acquired_mtx.load(std::memory_order_acquire));
    CHECK(elapsed_ms < 1000);

    lock.unlock();
    stop.store(true, std::memory_order_release);
    reader.join();
}

void test_wait_past_unlocked_past_wait_and_stuck_suppression() {
    std::mutex mtx;
    std::atomic<bool> reader_online{false};
    std::atomic<bool> do_quiesce{false};
    std::atomic<bool> reader_quiesced{false};
    std::atomic<bool> stop{false};

    std::thread reader([&] {
        const re::GuestCodeScope online;
        reader_online.store(true, std::memory_order_release);
        while (!do_quiesce.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        re::quiesce();
        reader_quiesced.store(true, std::memory_order_release);
        while (!stop.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });

    while (!reader_online.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }

    std::unique_lock<std::mutex> lock(mtx);
    const uint64_t stamp = re::advance();
    re::PastWait w;

    // 1. Reader is stuck: short 2 ms timeout fails cleanly and re-acquires lock.
    CHECK(!re::wait_past_unlocked(w, stamp, lock, 2'000u));
    CHECK(lock.owns_lock());
    CHECK(w.waits == 1);
    CHECK(w.hits == 0);
    CHECK(w.stuck_slot != 0);

    // 2. Same stuck reader: suppressed immediately with 0 additional waits.
    CHECK(!re::wait_past_unlocked(w, stamp, lock, 500'000u));
    CHECK(lock.owns_lock());
    CHECK(w.waits == 1);

    // 3. Reader quiesces -> now immediately safe without waiting.
    do_quiesce.store(true, std::memory_order_release);
    while (!reader_quiesced.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    CHECK(re::wait_past_unlocked(w, stamp, lock, 500'000u));
    CHECK(lock.owns_lock());
    CHECK(w.waits == 1);

    // 4. Stamp 0 is never safe and keeps lock held.
    CHECK(!re::wait_past_unlocked(0, lock, 50'000u));
    CHECK(!re::wait_past_unlocked(w, 0, lock, 50'000u));
    CHECK(lock.owns_lock());

    lock.unlock();
    stop.store(true, std::memory_order_release);
    reader.join();
}

void test_wait_past_unlocked_caller_online_no_mutual_stall() {
    // Both threads are online in GuestCodeScope: Thread A enters wait_past_unlocked (which must
    // mark Thread A offline during the wait), allowing Thread B to finish its own wait_past and
    // go offline so Thread A immediately wakes.
    std::mutex mtx;
    std::atomic<bool> b_online{false};
    std::atomic<bool> go{false};
    std::atomic<bool> b_passed{false};

    std::thread thread_b([&] {
        const re::GuestCodeScope online;
        b_online.store(true, std::memory_order_release);
        while (!go.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const uint64_t stamp_b = re::advance();
        re::PastWait wb;
        b_passed.store(re::wait_past(wb, stamp_b, 2'000'000), std::memory_order_release);
        // Leaving GuestCodeScope goes offline and wakes Thread A.
    });

    const re::GuestCodeScope online_a;
    while (!b_online.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }

    std::unique_lock<std::mutex> lock(mtx);
    const uint64_t stamp_a = re::advance();
    go.store(true, std::memory_order_release);

    const bool a_passed = re::wait_past_unlocked(stamp_a, lock, 2'000'000u);
    CHECK(a_passed);
    CHECK(lock.owns_lock());
    lock.unlock();
    thread_b.join();
    CHECK(b_passed.load(std::memory_order_acquire));
}

// ---------------------------------------------------------------------------
// 2. xmem_slab_reclaim tests
// ---------------------------------------------------------------------------

sr::SlabDescriptor make_slab(uint32_t index,
                             uint64_t base_va,
                             uint64_t size_bytes,
                             uint32_t mapped,
                             uint32_t retired,
                             uint32_t unmapped_homed) {
    const uint32_t total = static_cast<uint32_t>(size_bytes / k64K);
    const uint32_t used = mapped + retired + unmapped_homed;
    const uint32_t free_f = total > used ? (total - used) : 0u;
    return sr::SlabDescriptor{index, base_va, size_bytes, mapped, retired, unmapped_homed, free_f};
}

// Applies a planned evacuation to a mutable copy of descriptors and asserts every releasable slab
// is 100% empty and no receiver overflows.
void simulate_plan_execution(std::vector<sr::SlabDescriptor>& slabs, const sr::SlabReclaimPlan& plan) {
    std::unordered_map<uint32_t, size_t> pos_by_id;
    for (size_t i = 0; i < slabs.size(); ++i) {
        pos_by_id[slabs[i].slab_index] = i;
    }
    for (const auto& mv : plan.moves) {
        CHECK(pos_by_id.count(mv.src_slab) == 1);
        CHECK(pos_by_id.count(mv.dst_slab) == 1);
        auto& src = slabs[pos_by_id[mv.src_slab]];
        auto& dst = slabs[pos_by_id[mv.dst_slab]];
        CHECK(dst.base_va < src.base_va);
        CHECK(src.mapped_frames == 0 && src.retired_frames == 0);
        CHECK(src.unmapped_homed_frames >= mv.frame_count);
        CHECK(dst.free_frames >= mv.frame_count);
        src.unmapped_homed_frames -= mv.frame_count;
        src.free_frames += mv.frame_count;
        dst.unmapped_homed_frames += mv.frame_count;
        dst.free_frames -= mv.frame_count;
    }
    for (const uint32_t id : plan.releasable_slabs) {
        CHECK(pos_by_id.count(id) == 1);
        const auto& s = slabs[pos_by_id[id]];
        CHECK(s.mapped_frames == 0);
        CHECK(s.retired_frames == 0);
        CHECK(s.unmapped_homed_frames == 0);
    }
}

void test_below_soft_limit_no_op() {
    std::vector<sr::SlabDescriptor> slabs;
    constexpr uint64_t kBase = uint64_t{4} << 30;
    // 96 slabs x 16 MiB = 1536 MiB (exact soft limit -> must NOT trigger).
    for (uint32_t i = 0; i < 96; ++i) {
        slabs.push_back(make_slab(i, kBase + i * (16 * MiB), 16 * MiB, 0, 0, 4));
    }
    const sr::SlabReclaimPlan plan = sr::plan_downward_evacuation(slabs.data(), slabs.size());
    CHECK(!plan.triggered);
    CHECK(plan.total_slab_bytes == 1536 * MiB);
    CHECK(plan.projected_slab_bytes == 1536 * MiB);
    CHECK(plan.reclaimable_bytes == 0);
    CHECK(plan.moves.empty());
    CHECK(plan.releasable_slabs.empty());
    CHECK(sr::verify_plan_invariants(slabs.data(), slabs.size(), plan));

    // Empty input is also a clean no-op.
    const sr::SlabReclaimPlan empty_plan = sr::plan_downward_evacuation(nullptr, 0);
    CHECK(!empty_plan.triggered);
    CHECK(empty_plan.total_slabs == 0);
    CHECK(sr::verify_plan_invariants(nullptr, 0, empty_plan));
}

void test_147_slabs_fragmented_reclaim_400_to_800_mib() {
    // Models the live 147-slab fragmentation state (> 1536 MiB cap):
    //   - 147 slabs x 16 MiB = 2,352 MiB total (816 MiB over 1536 MiB soft limit).
    //   - Slabs 0..79 (1,280 MiB): live mapped runs + free holes (~64..96 free frames each).
    //   - Slabs 80..146 (67 high-VA slabs = 1,072 MiB):
    //       * 5 already-empty slabs (0 mapped, 0 retired, 0 unmapped)
    //       * 50 sparse unmapped-only donor slabs (4..36 unmapped frames)
    //       * 6 dense unmapped-only slabs (192 unmapped frames > 50% fill -> skipped)
    //       * 3 slabs with active mapped_frames (pinned, never moved)
    //       * 3 slabs with active retired_frames (pinned, never moved)
    constexpr uint64_t kBase = uint64_t{4} << 30;
    constexpr uint64_t kSlabSize = 16 * MiB;  // 256 frames per slab
    std::vector<sr::SlabDescriptor> slabs;
    slabs.reserve(147);

    for (uint32_t i = 0; i < 80; ++i) {
        const uint32_t mapped = 140u + (i % 40u);  // 140..179 mapped frames
        const uint32_t unmapped = 16u;             // 16 unmapped frames -> 61..100 free frames
        slabs.push_back(make_slab(i, kBase + i * kSlabSize, kSlabSize, mapped, 0, unmapped));
    }
    for (uint32_t i = 80; i < 147; ++i) {
        const uint32_t rel = i - 80;
        if (rel < 3) {
            slabs.push_back(make_slab(i, kBase + i * kSlabSize, kSlabSize, 32, 0, 8));
        } else if (rel < 6) {
            slabs.push_back(make_slab(i, kBase + i * kSlabSize, kSlabSize, 0, 12, 8));
        } else if (rel < 12) {
            // Dense unmapped-only (> 50% fill = > 128 frames): skipped by sparsity threshold.
            slabs.push_back(make_slab(i, kBase + i * kSlabSize, kSlabSize, 0, 0, 192));
        } else if (rel >= 62) {
            // Already empty top 5 slabs.
            slabs.push_back(make_slab(i, kBase + i * kSlabSize, kSlabSize, 0, 0, 0));
        } else {
            // Sparse high-VA donor slabs (4..36 unmapped homed frames).
            const uint32_t unmapped = 4u + ((rel * 7u) % 33u);
            slabs.push_back(make_slab(i, kBase + i * kSlabSize, kSlabSize, 0, 0, unmapped));
        }
    }
    CHECK(slabs.size() == 147);

    const sr::SlabReclaimPlan plan = sr::plan_downward_evacuation(slabs.data(), slabs.size());
    CHECK(plan.triggered);
    CHECK(plan.total_slab_bytes == 147ULL * kSlabSize);
    CHECK(plan.soft_limit_bytes == 1536 * MiB);
    CHECK(sr::verify_plan_invariants(slabs.data(), slabs.size(), plan));

    // Must reclaim >= 816 MiB (pulling projected_slab_bytes <= 1536 MiB soft limit!).
    CHECK(plan.reclaimable_bytes >= 816 * MiB);
    CHECK(plan.projected_slab_bytes <= 1536 * MiB);
    CHECK(plan.empty_slabs_releasable == 5);
    CHECK(plan.evacuated_slabs_releasable >= 46);
    CHECK(plan.max_va_after < plan.max_va_before);
    CHECK(!plan.moves.empty());

    // Simulate execution on the descriptor table and confirm every releasable slab hits 0 frames.
    std::vector<sr::SlabDescriptor> mutated = slabs;
    simulate_plan_execution(mutated, plan);

    std::printf("  147-slab scenario: reclaimed %llu MiB (%u empty + %u evacuated slabs), "
                "%zu moves (%u frames), max_va dropped by %llu MiB\n",
                static_cast<unsigned long long>(plan.reclaimable_bytes >> 20),
                plan.empty_slabs_releasable,
                plan.evacuated_slabs_releasable,
                plan.moves.size(),
                plan.frames_to_move,
                static_cast<unsigned long long>((plan.max_va_before - plan.max_va_after) >> 20));
}

void test_all_or_nothing_atomicity_and_partial_skip() {
    constexpr uint64_t kBase = uint64_t{4} << 30;
    constexpr uint64_t kSlab = 8 * MiB;     // 128 frames
    constexpr uint64_t kBigSlab = 32 * MiB;  // 512 frames
    std::vector<sr::SlabDescriptor> slabs = {
        // Low slab 0 (8 MiB): 20 free frames available.
        make_slab(0, kBase + 0 * kSlab, kSlab, 108, 0, 0),
        // Mid slab 1 (8 MiB): 15 unmapped frames + 113 free frames (fits in slab 0's 20 free!).
        make_slab(1, kBase + 1 * kSlab, kSlab, 0, 0, 15),
        // Highest slab 2 (32 MiB = 512 frames): 150 unmapped frames (29% fill -> sparse donor),
        // but total lower-VA free frames = 20 + 113 = 133 < 150 -> MUST skip atomically with
        // ZERO partial moves!
        make_slab(2, kBase + 2 * kSlab, kBigSlab, 0, 0, 150),
    };
    sr::SlabReclaimConfig cfg;
    cfg.soft_limit_bytes = 8 * MiB;  // trigger (48 MiB > 8 MiB)

    const sr::SlabReclaimPlan plan = sr::plan_downward_evacuation(slabs.data(), slabs.size(), cfg);
    CHECK(plan.triggered);
    CHECK(sr::verify_plan_invariants(slabs.data(), slabs.size(), plan));
    // Slab 2 skipped atomically (150 > 133 lower free), slab 1 drained completely into slab 0.
    CHECK(plan.skipped_no_target_slabs == 1);
    CHECK(plan.releasable_slabs.size() == 1);
    CHECK(plan.releasable_slabs[0] == 1);
    CHECK(plan.moves.size() == 1);
    CHECK(plan.moves[0].src_slab == 1);
    CHECK(plan.moves[0].dst_slab == 0);
    CHECK(plan.moves[0].frame_count == 15);
    CHECK(plan.reclaimable_bytes == kSlab);

    std::vector<sr::SlabDescriptor> mutated = slabs;
    simulate_plan_execution(mutated, plan);
}

void test_empty_low_slab_acts_as_receiver_for_many_high_donors() {
    // Slab 0 is completely empty (128 free frames); slabs 1..16 each hold 8 unmapped frames
    // (16 x 8 = 128). Draining top-down packs all 16 high-VA slabs into slab 0, reclaiming
    // 16 slabs (128 MiB) with zero chained moves instead of releasing slab 0 for only 8 MiB.
    constexpr uint64_t kBase = uint64_t{4} << 30;
    constexpr uint64_t kSlab = 8 * MiB;
    std::vector<sr::SlabDescriptor> slabs;
    slabs.push_back(make_slab(0, kBase, kSlab, 0, 0, 0));
    for (uint32_t i = 1; i <= 16; ++i) {
        slabs.push_back(make_slab(i, kBase + i * kSlab, kSlab, 0, 0, 8));
    }
    sr::SlabReclaimConfig cfg;
    cfg.soft_limit_bytes = 8 * MiB;

    const sr::SlabReclaimPlan plan = sr::plan_downward_evacuation(slabs.data(), slabs.size(), cfg);
    CHECK(plan.triggered);
    CHECK(sr::verify_plan_invariants(slabs.data(), slabs.size(), plan));
    CHECK(plan.evacuated_slabs_releasable == 16);
    CHECK(plan.empty_slabs_releasable == 0);
    CHECK(plan.releasable_slabs.size() == 16);
    CHECK(plan.reclaimable_bytes == 16 * kSlab);
    CHECK(plan.projected_slab_bytes == kSlab);
    CHECK(plan.max_va_after == kBase + kSlab);
    CHECK(plan.frames_to_move == 128);

    std::vector<sr::SlabDescriptor> mutated = slabs;
    simulate_plan_execution(mutated, plan);
    CHECK(mutated[0].unmapped_homed_frames == 128);
    CHECK(mutated[0].free_frames == 0);
}

void test_unsorted_input_and_noncontiguous_slab_indices() {
    constexpr uint64_t kBase = uint64_t{8} << 30;
    constexpr uint64_t kSlab = 8 * MiB;
    // Deliberately shuffled input order and arbitrary slab_index IDs.
    std::vector<sr::SlabDescriptor> slabs = {
        make_slab(900, kBase + 3 * kSlab, kSlab, 0, 0, 12),
        make_slab(42, kBase + 0 * kSlab, kSlab, 100, 0, 0),   // 28 free
        make_slab(777, kBase + 2 * kSlab, kSlab, 0, 0, 10),
        make_slab(105, kBase + 1 * kSlab, kSlab, 118, 0, 0),  // 10 free
    };
    sr::SlabReclaimConfig cfg;
    cfg.soft_limit_bytes = 16 * MiB;

    const sr::SlabReclaimPlan plan = sr::plan_downward_evacuation(slabs.data(), slabs.size(), cfg);
    CHECK(plan.triggered);
    CHECK(sr::verify_plan_invariants(slabs.data(), slabs.size(), plan));
    CHECK(plan.releasable_slabs.size() == 2);
    CHECK(plan.releasable_slabs[0] == 900);
    CHECK(plan.releasable_slabs[1] == 777);
    // Both evacuate downward into lowest-VA receiver 42 (28 free >= 12 + 10 = 22).
    CHECK(plan.moves.size() == 2);
    CHECK(plan.moves[0].src_slab == 900 && plan.moves[0].dst_slab == 42 &&
          plan.moves[0].frame_count == 12);
    CHECK(plan.moves[1].src_slab == 777 && plan.moves[1].dst_slab == 42 &&
          plan.moves[1].frame_count == 10);

    std::vector<sr::SlabDescriptor> mutated = slabs;
    simulate_plan_execution(mutated, plan);
}

void test_budgets_reserve_and_hysteresis_target() {
    constexpr uint64_t kBase = uint64_t{4} << 30;
    constexpr uint64_t kSlab = 8 * MiB;  // 128 frames
    std::vector<sr::SlabDescriptor> slabs = {
        make_slab(0, kBase + 0 * kSlab, kSlab, 100, 0, 0),  // 28 free -> 8 avail with reserve=20
        make_slab(1, kBase + 1 * kSlab, kSlab, 100, 0, 0),  // 28 free -> 8 avail with reserve=20
        make_slab(2, kBase + 2 * kSlab, kSlab, 128, 0, 0),  // 0 free (live full slab)
        make_slab(3, kBase + 3 * kSlab, kSlab, 0, 0, 10),   // sparse donor (only slabs 0..2 below)
        make_slab(4, kBase + 4 * kSlab, kSlab, 0, 0, 30),   // dense (> max_donor_unmapped_frames=16)
        make_slab(5, kBase + 5 * kSlab, kSlab, 0, 0, 10),   // highest sparse donor
    };

    // Reserve 20 free frames in each receiver -> only 8 avail in slab 0 and 8 in slab 1 (16 total
    // below slab 3). Slab 5 (10 frames) splits across slab 0 (8) + slab 1 (2) = 2 moves.
    // Slab 4 (30 frames) exceeds max_donor_unmapped_frames (16) -> skipped_dense.
    // Slab 3 (10 frames) only has 6 remaining lower-VA avail frames (in slab 1) -> skipped_no_target.
    sr::SlabReclaimConfig cfg;
    cfg.soft_limit_bytes = 32 * MiB;
    cfg.target_bytes = 16 * MiB;  // hysteresis target below soft limit
    cfg.min_dst_free_reserve_frames = 20;
    cfg.max_donor_unmapped_frames = 16;

    const sr::SlabReclaimPlan plan = sr::plan_downward_evacuation(slabs.data(), slabs.size(), cfg);
    CHECK(plan.triggered);
    CHECK(plan.target_bytes == 16 * MiB);
    CHECK(sr::verify_plan_invariants(slabs.data(), slabs.size(), plan));
    CHECK(plan.releasable_slabs.size() == 1);
    CHECK(plan.releasable_slabs[0] == 5);
    CHECK(plan.moves.size() == 2);
    CHECK(plan.moves[0].src_slab == 5 && plan.moves[0].dst_slab == 0 &&
          plan.moves[0].frame_count == 8);
    CHECK(plan.moves[1].src_slab == 5 && plan.moves[1].dst_slab == 1 &&
          plan.moves[1].frame_count == 2);
    CHECK(plan.skipped_dense_slabs == 1);
    CHECK(plan.skipped_no_target_slabs == 1);

    // Check max_moves_per_pass = 1 blocks slab 5 (needs 2 moves across slab 0 & 1) cleanly with
    // zero partial moves, and also blocks slab 3 (needs 2 moves: 8 + 2).
    cfg.max_moves_per_pass = 1;
    const sr::SlabReclaimPlan tight = sr::plan_downward_evacuation(slabs.data(), slabs.size(), cfg);
    CHECK(sr::verify_plan_invariants(slabs.data(), slabs.size(), tight));
    CHECK(tight.moves.empty());
    CHECK(tight.releasable_slabs.empty());
    CHECK(tight.skipped_budget_slabs >= 1);

    // Check max_frames_per_pass skips a larger donor (slab 4, 30 frames) but still drains both
    // smaller donors (slab 5 + slab 3 = 20 frames total).
    sr::SlabReclaimConfig frame_cfg;
    frame_cfg.soft_limit_bytes = 32 * MiB;
    frame_cfg.target_bytes = 16 * MiB;
    frame_cfg.max_frames_per_pass = 20;
    const sr::SlabReclaimPlan framed =
        sr::plan_downward_evacuation(slabs.data(), slabs.size(), frame_cfg);
    CHECK(sr::verify_plan_invariants(slabs.data(), slabs.size(), framed));
    CHECK(framed.frames_to_move == 20);  // slab 5 (10) + slab 3 (10); slab 4 (30) skipped by budget
    CHECK(framed.releasable_slabs.size() == 2);
    CHECK(framed.skipped_budget_slabs >= 1);
}

void test_zero_alloc_steady_state_reuse() {
    constexpr uint64_t kBase = uint64_t{4} << 30;
    constexpr uint64_t kSlab = 16 * MiB;
    std::vector<sr::SlabDescriptor> slabs;
    for (uint32_t i = 0; i < 120; ++i) {
        if (i < 60) {
            slabs.push_back(make_slab(i, kBase + i * kSlab, kSlab, 180, 0, 12));
        } else {
            slabs.push_back(make_slab(i, kBase + i * kSlab, kSlab, 0, 0, 10));
        }
    }

    sr::SlabReclaimPlan plan;
    plan.reserve_for(128, 256);

    // Warm once, then snapshot all buffer data pointers & capacities.
    sr::plan_downward_evacuation(slabs.data(), slabs.size(), sr::SlabReclaimConfig{}, plan);
    CHECK(plan.triggered && !plan.moves.empty());

    const void* moves_ptr = plan.moves.data();
    const size_t moves_cap = plan.moves.capacity();
    const void* rel_ptr = plan.releasable_slabs.data();
    const size_t rel_cap = plan.releasable_slabs.capacity();
    const void* ord_ptr = plan.scratch_order_.data();
    const void* avail_ptr = plan.scratch_avail_free_.data();
    const void* dst_ptr = plan.scratch_dst_used_.data();
    const void* flag_ptr = plan.scratch_released_.data();
    const void* pend_ptr = plan.scratch_pending_.data();

    for (int iter = 0; iter < 50; ++iter) {
        sr::plan_downward_evacuation(slabs.data(), slabs.size(), sr::SlabReclaimConfig{}, plan);
        CHECK(plan.moves.data() == moves_ptr && plan.moves.capacity() == moves_cap);
        CHECK(plan.releasable_slabs.data() == rel_ptr &&
              plan.releasable_slabs.capacity() == rel_cap);
        CHECK(plan.scratch_order_.data() == ord_ptr);
        CHECK(plan.scratch_avail_free_.data() == avail_ptr);
        CHECK(plan.scratch_dst_used_.data() == dst_ptr);
        CHECK(plan.scratch_released_.data() == flag_ptr);
        CHECK(plan.scratch_pending_.data() == pend_ptr);
    }
    CHECK(sr::verify_plan_invariants(slabs.data(), slabs.size(), plan));
}

void test_telemetry_and_summary_formatting() {
    sr::SlabReclaimTelemetry t;
    constexpr uint64_t kBase = uint64_t{4} << 30;
    constexpr uint64_t kSlab = 8 * MiB;
    std::vector<sr::SlabDescriptor> slabs = {
        make_slab(0, kBase + 0 * kSlab, kSlab, 80, 0, 0),
        make_slab(1, kBase + 1 * kSlab, kSlab, 0, 0, 6),
        make_slab(2, kBase + 2 * kSlab, kSlab, 0, 0, 0),
    };
    sr::SlabReclaimConfig cfg;
    cfg.soft_limit_bytes = 8 * MiB;

    const sr::SlabReclaimPlan plan = sr::plan_downward_evacuation(slabs.data(), slabs.size(), cfg);
    sr::record_plan(t, plan);
    sr::record_execution(t, static_cast<uint32_t>(plan.moves.size()), plan.frames_to_move,
                         static_cast<uint32_t>(plan.releasable_slabs.size()),
                         plan.reclaimable_bytes);

    CHECK(t.plan_calls == 1);
    CHECK(t.triggered_plans == 1);
    CHECK(t.plans_with_reclaim == 1);
    CHECK(t.total_empty_slabs_planned == 1);
    CHECK(t.total_evacuated_slabs_planned == 1);
    CHECK(t.total_frames_planned == 6);
    CHECK(t.total_frames_executed == 6);
    CHECK(t.total_slabs_released == 2);
    CHECK(t.total_bytes_reclaimed == 16 * MiB);
    CHECK(t.peak_slab_bytes_seen == 24 * MiB);
    CHECK(t.peak_reclaim_pass_bytes == 16 * MiB);

    char buf[256];
    const size_t n = sr::format_telemetry_summary(t, buf, sizeof(buf));
    CHECK(n > 0 && n < sizeof(buf));
    CHECK(std::strstr(buf, "reclaimed_mib=16") != nullptr);
    CHECK(std::strstr(buf, "slabs_rel=2") != nullptr);

    // Small buffer truncation & null safety.
    char tiny[8];
    const size_t n_tiny = sr::format_telemetry_summary(t, tiny, sizeof(tiny));
    CHECK(n_tiny == sizeof(tiny) - 1);
    CHECK(tiny[sizeof(tiny) - 1] == '\0');
    CHECK(sr::format_telemetry_summary(t, nullptr, 16) == 0);
    CHECK(sr::format_telemetry_summary(t, tiny, 0) == 0);
}

}  // namespace

int main() {
    std::printf("test_xmem_slab_reclaim\n");
    test_wait_past_wakes_immediately_on_offline_scope();
    test_wait_past_wakes_immediately_on_quiesce();
    test_wait_past_unlocked_releases_mutex_during_wait();
    test_wait_past_unlocked_past_wait_and_stuck_suppression();
    test_wait_past_unlocked_caller_online_no_mutual_stall();
    test_below_soft_limit_no_op();
    test_147_slabs_fragmented_reclaim_400_to_800_mib();
    test_all_or_nothing_atomicity_and_partial_skip();
    test_empty_low_slab_acts_as_receiver_for_many_high_donors();
    test_unsorted_input_and_noncontiguous_slab_indices();
    test_budgets_reserve_and_hysteresis_target();
    test_zero_alloc_steady_state_reuse();
    test_telemetry_and_summary_formatting();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_xmem_slab_reclaim: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_xmem_slab_reclaim: all tests passed\n");
    return 0;
}
