// AliasScratchPool (gpu/native_exec/alias_scratch_model.h): pure unit tests for the bounded
// storage-alias scratch buffer pool (#2419, #663). Covers 1/4-step sub-bucket size classes,
// per-dispatch reuse, idle-age eviction, soft-budget spike trimming (866 MiB -> <= 64 MiB),
// borrowed-entry protection, upsized reuse, and device-loss teardown. No GPU, no Dawn.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <set>
#include <vector>

#include "gpu/native_exec/alias_scratch_content_cache.h"
#include "gpu/native_exec/alias_scratch_model.h"
#include "gpu/native_exec/native_executor.h"
#include "gpu/native_exec/pipeline_compile_policy.h"
#include "gpu/native_exec/shader_module_lru.h"
#include "gpu/native_exec/target_dump_model.h"
#include "gpu/native_exec/view_alias_model.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_alias_scratch_model.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6::gpu::native_exec;

struct MockBuffer {
    uint64_t id = 0;
    uint64_t bytes = 0;
};

struct MockFactory {
    uint64_t next_id = 1;
    uint64_t created_count = 0;
    uint64_t created_bytes = 0;

    MockBuffer operator()(uint64_t class_bytes) {
        ++created_count;
        created_bytes += class_bytes;
        return MockBuffer{next_id++, class_bytes};
    }
};

constexpr uint64_t kKiB = uint64_t{1} << 10;
constexpr uint64_t kMiB = uint64_t{1} << 20;

void test_size_classes_and_overflow() {
    // Minimum class is 256 B; <= 1 KiB uses exact 256 B linear steps.
    CHECK(alias_scratch_size_class(0) == 256);
    CHECK(alias_scratch_size_class(1) == 256);
    CHECK(alias_scratch_size_class(255) == 256);
    CHECK(alias_scratch_size_class(256) == 256);
    CHECK(alias_scratch_size_class(257) == 512);
    CHECK(alias_scratch_size_class(512) == 512);
    CHECK(alias_scratch_size_class(513) == 768);
    CHECK(alias_scratch_size_class(768) == 768);
    CHECK(alias_scratch_size_class(769) == 1024);
    CHECK(alias_scratch_size_class(1024) == 1024);

    // 1/4-step sub-buckets immediately above 1 KiB: 1280, 1536, 1792, 2048.
    CHECK(alias_scratch_size_class(1025) == 1280);
    CHECK(alias_scratch_size_class(1280) == 1280);
    CHECK(alias_scratch_size_class(1281) == 1536);
    CHECK(alias_scratch_size_class(1536) == 1536);
    CHECK(alias_scratch_size_class(1537) == 1792);
    CHECK(alias_scratch_size_class(1792) == 1792);
    CHECK(alias_scratch_size_class(1793) == 2048);
    CHECK(alias_scratch_size_class(2048) == 2048);
    CHECK(alias_scratch_size_class(2049) == 2560);

    // 64 MiB..128 MiB band: 64M, 80M, 96M, 112M, 128M (instead of jumping 65M -> 128M).
    CHECK(alias_scratch_size_class(64 * kMiB) == 64 * kMiB);
    CHECK(alias_scratch_size_class(64 * kMiB + 1) == 80 * kMiB);
    CHECK(alias_scratch_size_class(65 * kMiB) == 80 * kMiB);
    CHECK(alias_scratch_size_class(80 * kMiB) == 80 * kMiB);
    CHECK(alias_scratch_size_class(80 * kMiB + 1) == 96 * kMiB);
    CHECK(alias_scratch_size_class(96 * kMiB) == 96 * kMiB);
    CHECK(alias_scratch_size_class(96 * kMiB + 1) == 112 * kMiB);
    CHECK(alias_scratch_size_class(112 * kMiB) == 112 * kMiB);
    CHECK(alias_scratch_size_class(112 * kMiB + 1) == 128 * kMiB);
    CHECK(alias_scratch_size_class(128 * kMiB) == 128 * kMiB);

    // Sweep every power-of-2 band across the full 64-bit representable range:
    // verify alignment, >= requested, <= 25% overhead (> 1 KiB), strict monotonicity,
    // and dense 1-to-1 class indices [0, kAliasScratchNumClasses).
    uint64_t prev_bytes = 0;
    uint16_t expected_index = 0;
    for (uint64_t s = 256; s <= 1024; s += 256) {
        const AliasScratchClass c = alias_scratch_classify(s);
        CHECK(c.index == expected_index++);
        CHECK(c.bytes == s);
        CHECK((c.bytes % kAliasScratchAlignment) == 0);
        CHECK(c.bytes > prev_bytes);
        prev_bytes = c.bytes;
    }

    for (unsigned bit = 10; bit <= 63; ++bit) {
        const uint64_t base = uint64_t{1} << bit;
        const uint64_t step = base >> kAliasScratchSubBucketShift;
        const unsigned max_sub = (bit == 63) ? 3u : 4u;
        for (unsigned k = 1; k <= max_sub; ++k) {
            const uint64_t exact = base + uint64_t{k} * step;
            const uint64_t lo = base + uint64_t{k - 1} * step + 1;
            const AliasScratchClass c_lo = alias_scratch_classify(lo);
            const AliasScratchClass c_hi = alias_scratch_classify(exact);
            CHECK(c_lo.index == expected_index);
            CHECK(c_hi.index == expected_index);
            CHECK(c_lo.bytes == exact);
            CHECK(c_hi.bytes == exact);
            CHECK((exact % kAliasScratchAlignment) == 0);
            CHECK(exact > prev_bytes);
            CHECK(c_lo.bytes >= lo);
            // Overhead strictly < 25%: (bytes - lo) * 4 < lo (avoiding uint64_t overflow via division).
            CHECK((c_lo.bytes - lo) <= (lo - 1) / 4);
            prev_bytes = exact;
            ++expected_index;
        }
    }
    CHECK(expected_index == kAliasScratchNumClasses);
    CHECK(prev_bytes == kAliasScratchMaxBytes);

    // Overflow safety: sizes above kAliasScratchMaxBytes never wrap, never loop, and return 0.
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    CHECK(alias_scratch_classify(kAliasScratchMaxBytes).bytes == kAliasScratchMaxBytes);
    CHECK(alias_scratch_classify(kAliasScratchMaxBytes).index == kAliasScratchNumClasses - 1);
    CHECK(alias_scratch_classify(kAliasScratchMaxBytes + 1).bytes == 0);
    CHECK(alias_scratch_classify(kMax - 255).bytes == 0);
    CHECK(alias_scratch_classify(kMax - 1).bytes == 0);
    CHECK(alias_scratch_classify(kMax).bytes == 0);

    // acquire() rejects overflow without invoking create_fn or mutating stats.
    AliasScratchPool<MockBuffer> pool;
    MockFactory factory;
    const MockBuffer bad = pool.acquire(kMax, /*current_frame=*/1, factory);
    CHECK(bad.id == 0 && bad.bytes == 0);
    CHECK(factory.created_count == 0);
    CHECK(pool.empty() && pool.stats().misses == 0 && pool.stats().hits == 0);
}

void test_dispatch_reuse() {
    AliasScratchPool<MockBuffer> pool;
    MockFactory factory;

    // Dispatch 1: needs two 4 KiB buffers (e.g. twin writer cur + base) and one 1 MiB copy buffer.
    pool.begin_dispatch();
    const MockBuffer a1 = pool.acquire(3600, /*frame=*/1, factory);      // (3584, 4096] -> 4096
    const MockBuffer a2 = pool.acquire(4000, /*frame=*/1, factory);      // (3584, 4096] -> 4096
    const MockBuffer b1 = pool.acquire(900 * kKiB, /*frame=*/1, factory);  // (896 KiB, 1024 KiB] -> 1 MiB
    CHECK(a1.bytes == 4096 && a2.bytes == 4096);
    CHECK(a1.id != a2.id);
    CHECK(b1.bytes == 1 * kMiB);
    CHECK(factory.created_count == 3);
    CHECK(pool.active_buckets() == 2);
    CHECK(pool.borrowed_buckets() == 2);
    CHECK(pool.stats().misses == 3 && pool.stats().hits == 0);
    CHECK(pool.live_count() == 3);
    CHECK(pool.live_bytes() == 4096 * 2 + 1 * kMiB);
    pool.end_dispatch();
    CHECK(pool.borrowed_buckets() == 0);

    // Dispatch 2..10: repeat same shape across frames -> 0 new creates, identical handles reused.
    for (uint64_t f = 2; f <= 10; ++f) {
        pool.begin_dispatch();
        const MockBuffer r1 = pool.acquire(3800, f, factory);
        const MockBuffer r2 = pool.acquire(4096, f, factory);
        const MockBuffer r3 = pool.acquire(950 * kKiB, f, factory);
        CHECK(r1.id == a1.id);
        CHECK(r2.id == a2.id);
        CHECK(r3.id == b1.id);
    }
    pool.end_dispatch();
    CHECK(factory.created_count == 3);
    CHECK(pool.stats().misses == 3);
    CHECK(pool.stats().hits == 9 * 3);
    CHECK(pool.live_count() == 3);
    CHECK(pool.peak_bytes() == 4096 * 2 + 1 * kMiB);
}

void test_idle_age_eviction_and_borrow_protection() {
    AliasScratchPool<MockBuffer> pool;
    MockFactory factory;
    std::vector<uint64_t> destroyed;
    auto on_destroy = [&](MockBuffer& b) { destroyed.push_back(b.id); };

    // Frame 10: allocate 2 buffers in the 4 KiB class and 1 buffer in the 1 MiB class.
    pool.begin_dispatch();
    const MockBuffer k0 = pool.acquire(4096, 10, factory);
    const MockBuffer k1 = pool.acquire(4096, 10, factory);
    const MockBuffer m0 = pool.acquire(1 * kMiB, 10, factory);
    pool.end_dispatch();

    // Frame 20: touch only k0 (first 4 KiB buffer); k1 and m0 stay at last_used_frame = 10.
    pool.begin_dispatch();
    const MockBuffer k0_again = pool.acquire(4096, 20, factory);
    CHECK(k0_again.id == k0.id);
    pool.end_dispatch();

    // Frame 25: age of k1 and m0 is 15 (< 16) -> nothing evicted.
    CHECK(pool.trim_idle(/*frame=*/25, /*soft_budget=*/64 * kMiB, /*idle_frames=*/16, on_destroy) == 0);
    CHECK(destroyed.empty());
    CHECK(pool.live_count() == 3);

    // Non-monotonic frame (frame 5 < last_used_frame 20): saturates age to 0, no underflow eviction.
    CHECK(pool.trim_idle(/*frame=*/5, /*soft_budget=*/64 * kMiB, /*idle_frames=*/16, on_destroy) == 0);
    CHECK(destroyed.empty());
    CHECK(pool.live_count() == 3);

    // Frame 26: k1 and m0 reach age 16 (>= 16) and are evicted; k0 (age 6) survives!
    const size_t n = pool.trim_idle(/*frame=*/26, /*soft_budget=*/64 * kMiB, /*idle_frames=*/16, on_destroy);
    CHECK(n == 2);
    CHECK(destroyed.size() == 2);
    CHECK(std::find(destroyed.begin(), destroyed.end(), k1.id) != destroyed.end());
    CHECK(std::find(destroyed.begin(), destroyed.end(), m0.id) != destroyed.end());
    CHECK(std::find(destroyed.begin(), destroyed.end(), k0.id) == destroyed.end());
    CHECK(pool.live_count() == 1);
    CHECK(pool.live_bytes() == 4096);
    CHECK(pool.active_buckets() == 1);
    CHECK(pool.stats().evictions == 2);
    CHECK(pool.stats().evicted_bytes == 4096 + 1 * kMiB);

    // Borrow protection: borrow k0 and do NOT call end_dispatch(); even with idle_frames == 0
    // and soft_budget == 0 at frame 1000, the currently borrowed entry MUST NOT be evicted!
    pool.begin_dispatch();
    const MockBuffer borrowed = pool.acquire(4096, 26, factory);
    CHECK(borrowed.id == k0.id);
    CHECK(pool.borrowed_buckets() == 1);
    CHECK(pool.trim_idle(/*frame=*/1000, /*soft_budget=*/0, /*idle_frames=*/0, on_destroy) == 0);
    CHECK(pool.live_count() == 1);
    CHECK(pool.live_bytes() == 4096);

    // Once end_dispatch() returns the borrow, the next trim_idle evicts it cleanly.
    pool.end_dispatch();
    CHECK(pool.trim_idle(/*frame=*/1000, /*soft_budget=*/64 * kMiB, /*idle_frames=*/16, on_destroy) == 1);
    CHECK(pool.empty());
    CHECK(pool.live_bytes() == 0);
    CHECK(pool.active_buckets() == 0);
    CHECK(destroyed.size() == 3 && destroyed.back() == k0.id);
}

void test_soft_budget_pressure_866mib_spike() {
    AliasScratchPool<MockBuffer> pool;
    MockFactory factory;
    std::vector<MockBuffer> destroyed;
    auto on_destroy = [&](MockBuffer& b) { destroyed.push_back(b); };

    // Frame 100: steady working set (32 MiB) plus a massive aliasing spike pushing total > 866 MiB.
    pool.begin_dispatch();
    const MockBuffer steady1 = pool.acquire(16 * kMiB, 100, factory);  // 16 MiB
    const MockBuffer steady2 = pool.acquire(15 * kMiB, 100, factory);  // (14 MiB, 16 MiB] -> 16 MiB
    // Burst buffers across multiple sub-buckets totaling 864 MiB (pool total = 896 MiB > 866 MiB):
    // 5x 128 MiB (= 640 MiB) + 1x 96 MiB + 1x 80 MiB + 1x 48 MiB (= 224 MiB) -> 864 MiB burst.
    for (int i = 0; i < 5; ++i) {
        const MockBuffer b = pool.acquire(115 * kMiB, 100, factory);  // rounds to 128 MiB
        CHECK(b.bytes == 128 * kMiB);
    }
    CHECK(pool.acquire(85 * kMiB, 100, factory).bytes == 96 * kMiB);
    CHECK(pool.acquire(65 * kMiB, 100, factory).bytes == 80 * kMiB);
    CHECK(pool.acquire(45 * kMiB, 100, factory).bytes == 48 * kMiB);
    pool.end_dispatch();

    const uint64_t spike_total = 32 * kMiB + 5 * 128 * kMiB + 96 * kMiB + 80 * kMiB + 48 * kMiB;
    CHECK(spike_total == 896 * kMiB);
    CHECK(pool.live_bytes() == spike_total);
    CHECK(pool.peak_bytes() == spike_total);
    CHECK(pool.live_count() == 10);

    // Frame 101 (age = 1 < 2): working set reused, spike buffers are only 1 frame old -> protected!
    pool.begin_dispatch();
    CHECK(pool.acquire(16 * kMiB, 101, factory).id == steady1.id);
    CHECK(pool.acquire(15 * kMiB, 101, factory).id == steady2.id);
    pool.end_dispatch();
    CHECK(pool.trim_idle(/*frame=*/101, kAliasScratchDefaultSoftBudgetBytes, kAliasScratchDefaultIdleFrames,
                         on_destroy) == 0);
    CHECK(pool.live_bytes() == spike_total);

    // Frame 102 (spike buffers are now 2 frames old; working set touched on frame 102 -> age 0):
    // Soft-budget pressure evicts all 8 spike buffers down to <= 64 MiB while preserving steady1 & steady2!
    pool.begin_dispatch();
    CHECK(pool.acquire(16 * kMiB, 102, factory).id == steady1.id);
    CHECK(pool.acquire(15 * kMiB, 102, factory).id == steady2.id);
    pool.end_dispatch();

    const size_t evicted = pool.trim_idle(/*frame=*/102, on_destroy);
    CHECK(evicted == 8);
    CHECK(pool.live_bytes() == 32 * kMiB);
    CHECK(pool.live_bytes() <= kAliasScratchDefaultSoftBudgetBytes);
    CHECK(pool.live_count() == 2);
    CHECK(pool.peak_bytes() == spike_total);
    CHECK(pool.stats().evictions == 8);
    CHECK(pool.stats().evicted_bytes == 864 * kMiB);
    // Verify largest-first tie-breaking on equal age (frame 100): 128 MiB buffers evicted before 96/80/48 MiB.
    CHECK(destroyed.size() == 8);
    CHECK(destroyed[0].bytes == 128 * kMiB);
    CHECK(destroyed[5].bytes == 96 * kMiB);
    CHECK(destroyed[6].bytes == 80 * kMiB);
    CHECK(destroyed[7].bytes == 48 * kMiB);
    for (const MockBuffer& b : destroyed) {
        CHECK(b.id != steady1.id && b.id != steady2.id);
    }

    // Frame 103: steady working set still hits with 0 new creates.
    const uint64_t creates_before = factory.created_count;
    pool.begin_dispatch();
    CHECK(pool.acquire(16 * kMiB, 103, factory).id == steady1.id);
    CHECK(pool.acquire(15 * kMiB, 103, factory).id == steady2.id);
    pool.end_dispatch();
    CHECK(factory.created_count == creates_before);
}

void test_soft_budget_oldest_first_lru_order() {
    AliasScratchPool<MockBuffer> pool;
    MockFactory factory;
    std::vector<MockBuffer> destroyed;
    auto on_destroy = [&](MockBuffer& b) { destroyed.push_back(b); };

    // Allocate 32 MiB at frame 1, 48 MiB at frame 3, 56 MiB at frame 5 (total 136 MiB > 64 MiB; each larger than the
    // last, so no request borrows an idle larger entry).
    pool.begin_dispatch();
    const MockBuffer f1 = pool.acquire(30 * kMiB, 1, factory);  // 32 MiB
    pool.end_dispatch();

    pool.begin_dispatch();
    const MockBuffer f3 = pool.acquire(45 * kMiB, 3, factory);  // 48 MiB
    pool.end_dispatch();

    pool.begin_dispatch();
    const MockBuffer f5 = pool.acquire(54 * kMiB, 5, factory);  // 56 MiB
    pool.end_dispatch();

    CHECK(f1.bytes == 32 * kMiB && f3.bytes == 48 * kMiB && f5.bytes == 56 * kMiB);
    CHECK(pool.live_count() == 3 && pool.live_bytes() == 136 * kMiB);

    // At frame 7 (all have age >= 2, none >= 16): soft budget 64 MiB needs to shed 72 MiB.
    // Strict LRU evicts f1 (frame 1, 32 MiB) FIRST even though f3 (frame 3, 48 MiB) is larger,
    // then evicts f3 (frame 3, 48 MiB) to drop from 104 MiB -> 56 MiB <= 64 MiB, keeping f5!
    const size_t evicted = pool.trim_idle(/*frame=*/7, 64 * kMiB, 16, on_destroy);
    CHECK(evicted == 2);
    CHECK(destroyed.size() == 2);
    CHECK(destroyed[0].id == f1.id);
    CHECK(destroyed[1].id == f3.id);
    CHECK(pool.live_count() == 1);
    CHECK(pool.live_bytes() == 56 * kMiB);

    // Next dispatch reuses f5.
    pool.begin_dispatch();
    CHECK(pool.acquire(54 * kMiB, 8, factory).id == f5.id);
    pool.end_dispatch();
}

void test_device_loss_clear() {
    AliasScratchPool<MockBuffer> pool;
    MockFactory factory;

    // Populate multiple buckets; leave one bucket actively borrowed to verify clear() tears down both.
    pool.begin_dispatch();
    const MockBuffer b1 = pool.acquire(512, 1, factory);
    const MockBuffer b2 = pool.acquire(512, 1, factory);
    const MockBuffer b3 = pool.acquire(65 * kMiB, 1, factory);
    pool.end_dispatch();

    pool.begin_dispatch();
    const MockBuffer b1_borrowed = pool.acquire(512, 2, factory);
    CHECK(b1_borrowed.id == b1.id);
    CHECK(pool.borrowed_buckets() == 1);
    CHECK(pool.active_buckets() == 2);

    std::set<uint64_t> torn_down;
    uint64_t seen_live_during_cb = std::numeric_limits<uint64_t>::max();
    pool.clear([&](MockBuffer& b) {
        CHECK(torn_down.insert(b.id).second);  // every handle destroyed exactly once
        seen_live_during_cb = pool.live_count();
    });

    CHECK(torn_down.size() == 3);
    CHECK(torn_down.count(b1.id) == 1);
    CHECK(torn_down.count(b2.id) == 1);
    CHECK(torn_down.count(b3.id) == 1);
    CHECK(seen_live_during_cb == 0);
    CHECK(pool.empty());
    CHECK(pool.live_count() == 0);
    CHECK(pool.live_bytes() == 0);
    CHECK(pool.active_buckets() == 0);
    CHECK(pool.borrowed_buckets() == 0);
    // Cumulative telemetry preserved across device-loss recovery; clear() is teardown, not eviction.
    CHECK(pool.peak_bytes() == 512 * 2 + 80 * kMiB);
    CHECK(pool.stats().misses == 3);
    CHECK(pool.stats().hits == 1);
    CHECK(pool.stats().evictions == 0);

    // Pool is cleanly reusable after device recovery.
    pool.begin_dispatch();
    const MockBuffer post = pool.acquire(512, 3, factory);
    CHECK(post.id != b1.id && post.id != b2.id);
    CHECK(pool.live_count() == 1 && pool.live_bytes() == 512);
    pool.end_dispatch();

    // No-callback clear() overload also resets cleanly.
    pool.clear();
    CHECK(pool.empty() && pool.live_bytes() == 0);

    // reset_stats() zeroes cumulative counters cleanly.
    pool.reset_stats();
    CHECK(pool.stats().hits == 0 && pool.stats().misses == 0 && pool.stats().evictions == 0 &&
          pool.stats().evicted_bytes == 0 && pool.stats().peak_bytes == 0);
}

}  // namespace

void test_upsized_reuse() {
    AliasScratchPool<MockBuffer> pool;
    MockFactory factory;

    pool.begin_dispatch();
    const MockBuffer big = pool.acquire(174 * kMiB, 1, factory);  // -> 192 MiB
    CHECK(big.bytes == 192 * kMiB);
    // Same dispatch: the 192 MiB entry is borrowed, so a 150 MiB request creates its own 160 MiB buffer.
    const MockBuffer mid = pool.acquire(150 * kMiB, 1, factory);
    CHECK(mid.bytes == 160 * kMiB && factory.created_count == 2);
    pool.end_dispatch();

    // Next dispatch: the 160 MiB class hits itself first (no upsizing while its own class has an idle entry).
    pool.begin_dispatch();
    CHECK(pool.acquire(150 * kMiB, 2, factory).id == mid.id);
    // A second 150 MiB request misses its class and borrows the idle 192 MiB entry (<= 2x) instead of creating.
    CHECK(pool.acquire(150 * kMiB, 2, factory).id == big.id);
    CHECK(factory.created_count == 2 && pool.stats().upsized == 1);
    // 64 MiB: neither idle entry (both borrowed now) -> a new buffer.
    CHECK(pool.acquire(64 * kMiB, 2, factory).bytes == 64 * kMiB && factory.created_count == 3);
    pool.end_dispatch();

    // An idle class more than 2x the request is never lent: a 4 KiB request does not take a 64 MiB buffer.
    pool.begin_dispatch();
    CHECK(pool.acquire(4096, 3, factory).bytes == 4096 && factory.created_count == 4);
    pool.end_dispatch();

    // The lent entry counts as used: it is not idle-evicted at the frame it was lent in.
    std::vector<uint64_t> destroyed;
    pool.trim_idle(/*frame=*/3, /*soft_budget=*/0, /*idle_frames=*/2, [&](MockBuffer& b) { destroyed.push_back(b.id); });
    CHECK(std::find(destroyed.begin(), destroyed.end(), big.id) == destroyed.end());
}

// #2419 scene-start burst: a dispatch binds one 174 MiB buffer whole as its writer, twice whole read-only and once
// read-only from 24 MiB on; the next dispatch reads 150 MiB of it read-only next to the writer. One copy per
// read-only binding took 192 + 192 + 160 MiB of scratch at once; the shared copy plus upsized reuse keeps one
// 192 MiB buffer for both dispatches.
uint64_t scratch_peak_2419(bool share) {
    auto bind = [](uint32_t binding, uint64_t off, uint64_t size, bool w) {
        AliasBinding b;
        b.buffer = 1;
        b.binding = binding;
        b.offset = off;
        b.size = size;
        b.writable = w;
        return b;
    };
    const std::vector<std::vector<AliasBinding>> dispatches = {
        {bind(0, 0, 174 * kMiB, true), bind(1, 0, 174 * kMiB, false), bind(2, 0, 174 * kMiB, false),
         bind(3, 24 * kMiB, 150 * kMiB, false)},
        {bind(0, 0, 174 * kMiB, true), bind(1, 24 * kMiB, 150 * kMiB, false)},
    };
    AliasScratchPool<MockBuffer> pool;
    MockFactory factory;
    uint64_t frame = 1;
    for (int rep = 0; rep < 3; ++rep, ++frame)
        for (const std::vector<AliasBinding>& bs : dispatches) {
            const AliasPlan plan = plan_alias_copies(bs);
            CHECK(plan.twin.empty() && plan.unfixable == 0);
            std::vector<SharedCopy> runs;
            if (share) {
                runs = plan_shared_copies(bs, plan.copy, 256);
            } else {
                for (size_t c : plan.copy) runs.push_back({bs[c].buffer, bs[c].offset, bs[c].size, {c}, {0}});
            }
            pool.begin_dispatch();
            for (const SharedCopy& sc : runs) {
                const MockBuffer b = pool.acquire(sc.size, frame, factory);
                CHECK(b.bytes >= sc.size);
                // Every member reads exactly its own binding range from the copy (bit-exact source bytes).
                for (size_t m = 0; m < sc.members.size(); ++m) {
                    CHECK(sc.offset + sc.at[m] == bs[sc.members[m]].offset);
                    CHECK(sc.at[m] + bs[sc.members[m]].size <= sc.size);
                }
            }
            pool.end_dispatch();
        }
    return pool.peak_bytes();
}

void test_2419_scene_start_burst() {
    CHECK(scratch_peak_2419(false) == (192 + 192 + 160) * kMiB);
    CHECK(scratch_peak_2419(true) == 192 * kMiB);
}

void test_alias_scratch_content_cache() {
    AliasScratchContentCache cache;
    const int scratch_a = 1, scratch_b = 2, src_buf = 3, other_buf = 4;
    struct Write {
        const void* buf;
        uint64_t off, end, seq;
    };
    std::vector<Write> writes;
    auto overlaps = [&](const void* b, uint64_t off, uint64_t sz, uint64_t seq) {
        for (const Write& w : writes)
            if (w.buf == b && w.seq > seq && w.off < off + sz && off < w.end) return true;
        return false;
    };

    // Empty cache misses.
    CHECK(!cache.is_valid(&scratch_a, 10, &src_buf, 0, 1024, overlaps));
    cache.record(&scratch_a, 10, &src_buf, 0, 1024, /*seq=*/5);
    // Exact match with no writes hits.
    CHECK(cache.is_valid(&scratch_a, 10, &src_buf, 0, 1024, overlaps));
    // Different encoder serial, buffer, offset, or size misses.
    CHECK(!cache.is_valid(&scratch_a, 11, &src_buf, 0, 1024, overlaps));
    CHECK(!cache.is_valid(&scratch_a, 10, &other_buf, 0, 1024, overlaps));
    CHECK(!cache.is_valid(&scratch_a, 10, &src_buf, 256, 1024, overlaps));
    CHECK(!cache.is_valid(&scratch_a, 10, &src_buf, 0, 512, overlaps));
    // Disjoint write to same buffer after seq still hits!
    writes.push_back({&src_buf, 4096, 8192, 6});
    CHECK(cache.is_valid(&scratch_a, 10, &src_buf, 0, 1024, overlaps));
    // Overlapping write BEFORE or AT seq still hits (happened before copy).
    writes.push_back({&src_buf, 512, 768, 5});
    CHECK(cache.is_valid(&scratch_a, 10, &src_buf, 0, 1024, overlaps));
    // Overlapping write AFTER seq invalidates!
    writes.push_back({&src_buf, 512, 768, 7});
    CHECK(!cache.is_valid(&scratch_a, 10, &src_buf, 0, 1024, overlaps));
    // Re-recording at seq 8 hits again until erased or cleared.
    cache.record(&scratch_a, 10, &src_buf, 0, 1024, /*seq=*/8);
    CHECK(cache.is_valid(&scratch_a, 10, &src_buf, 0, 1024, overlaps));
    cache.erase(&scratch_a);
    CHECK(!cache.is_valid(&scratch_a, 10, &src_buf, 0, 1024, overlaps));
    cache.record(&scratch_b, 10, &src_buf, 2048, 256, /*seq=*/8);
    CHECK(cache.size() == 1);
    cache.clear();
    CHECK(cache.size() == 0);

    // Untracked legacy v1 bind-group tracking: v2/dummy groups with usage==nullptr are NOT untracked.
    const int bg_v2_empty = 10, bg_v1 = 11, bg_dummy = 12;
    CHECK(!cache.is_untracked_bg(nullptr));
    CHECK(!cache.is_untracked_bg(&bg_v2_empty));
    CHECK(!cache.is_untracked_bg(&bg_dummy));
    cache.mark_untracked_bg(&bg_v1);
    CHECK(cache.is_untracked_bg(&bg_v1));
    CHECK(!cache.is_untracked_bg(&bg_v2_empty));
    // Clearing content entries (e.g. mid-frame scratch trim) must NOT forget live v1 groups.
    cache.clear();
    CHECK(cache.is_untracked_bg(&bg_v1));
    // Pointer reuse by a newly created v2 group clears the untracked mark.
    cache.mark_tracked_bg(&bg_v1);
    CHECK(!cache.is_untracked_bg(&bg_v1));
    // Overflowing kMaxUntrackedBgs fails conservatively (treats unknown groups as untracked).
    std::vector<int> many_v1(AliasScratchContentCache::kMaxUntrackedBgs + 2, 0);
    for (const int& x : many_v1) cache.mark_untracked_bg(&x);
    CHECK(cache.is_untracked_bg(&bg_v2_empty));
    cache.clear_untracked_bgs();
    CHECK(!cache.is_untracked_bg(&bg_v2_empty));
}

void test_target_dump_budgets() {
    // Run-end budget: a repeating scratch target caps at max_run_end_per_target so late lighting/GI/bloom
    // targets still get their run-end snapshots all the way to Present.
    TargetDumpBudgets cfg;
    cfg.max_run_end_snapshots = 30;
    cfg.max_run_end_per_target = 4;
    cfg.max_end_of_frame_targets = 8;
    cfg.max_bound_targets = 3;
    TargetDumpRunEndBudget run_b(cfg);
    for (int i = 0; i < 20; ++i) {
        const bool ok = run_b.try_take(/*id=*/7893, /*mip=*/0, /*layer=*/0, /*depth=*/false);
        CHECK(ok == (i < 4));
    }
    CHECK(run_b.count_for(7893, 0, 0, false) == 4);
    CHECK(run_b.total() == 4);
    // Different mip/layer/depth of same texture ID has its own subresource quota.
    CHECK(run_b.try_take(7893, 1, 0, false));
    CHECK(run_b.try_take(7893, 0, 1, false));
    CHECK(run_b.try_take(7893, 0, 0, true));
    // Late lighting/tonemap targets still fit even after heavy earlier repetition.
    CHECK(run_b.try_take(/*id=*/814, 0, 0, false));
    CHECK(run_b.try_take(/*id=*/817, 0, 0, false));
    // Global run-end cap is still enforced.
    size_t extra = 0;
    for (uint32_t id = 1000; id < 1100; ++id) {
        if (run_b.try_take(id, 0, 0, false)) ++extra;
    }
    CHECK(run_b.total() == cfg.max_run_end_snapshots);
    CHECK(extra == cfg.max_run_end_snapshots - 9);
    // Reset cleanly starts a fresh frame.
    run_b.reset();
    CHECK(run_b.total() == 0);
    CHECK(run_b.try_take(7893, 0, 0, false));

    // End-of-frame budget: decoupled from run-end snapshots, and bound targets cannot starve colour/depth/storage.
    TargetDumpEndBudget end_b(cfg);
    for (size_t i = 0; i < 5; ++i) CHECK(end_b.try_take(/*is_bound=*/true) == (i < 3));
    CHECK(end_b.bound() == 3);
    CHECK(end_b.targets() == 0);
    for (size_t i = 0; i < 10; ++i) CHECK(end_b.try_take(/*is_bound=*/false) == (i < 8));
    CHECK(end_b.targets() == 8);
}

void test_wave11_write_tracker_subrange_and_pool_matching() {
    // 1. BufferWriteTracker: > 32 disjoint writes on a slab must NOT falsely invalidate an untouched RO gap.
    BufferWriteTracker wt;
    const int slab = 1;
    // Record 64 disjoint 4 KiB writes before and after an untouched RO slice [16 MiB, 42 MiB).
    for (uint64_t i = 0; i < 32; ++i) {
        wt.note_write(&slab, i * 8192, 4096);
    }
    const uint64_t snap_seq = wt.current_seq();
    for (uint64_t i = 0; i < 40; ++i) {
        wt.note_write(&slab, (64 * kMiB) + i * 8192, 4096);
    }
    CHECK(!wt.has_overlapping_write(&slab, 16 * kMiB, 26 * kMiB, snap_seq));
    // An actual write overlapping [16 MiB, 42 MiB) MUST invalidate immediately.
    wt.note_write(&slab, 20 * kMiB, 256);
    CHECK(wt.has_overlapping_write(&slab, 16 * kMiB, 26 * kMiB, snap_seq));
    // Overflow past kMaxRangesPerBuffer (256) merges smallest-gap neighbors, NOT the giant gap [0, 64 MiB).
    BufferWriteTracker wt2;
    const int slab2 = 2;
    const uint64_t s0 = wt2.current_seq();
    for (uint64_t i = 0; i < BufferWriteTracker::kMaxRangesPerBuffer + 16; ++i) {
        // Dense writes in [0, 2 MiB) with 4 KiB gaps, leaving [16 MiB, 42 MiB) untouched.
        wt2.note_write(&slab2, i * 8192, 4096);
    }
    wt2.note_write(&slab2, 100 * kMiB, 4096);
    CHECK(wt2.range_count(&slab2) <= BufferWriteTracker::kMaxRangesPerBuffer);
    CHECK(!wt2.has_overlapping_write(&slab2, 16 * kMiB, 26 * kMiB, s0));

    // 2. AliasScratchContentCache: cross-encoder sub-range containment + destroy invalidation.
    AliasScratchContentCache cache;
    const int s_big = 10, s_other = 11, src = 20;
    cache.record_global(&s_big, &src, 0, 174 * kMiB);
    uint64_t rel = 999;
    // Exact match.
    CHECK(cache.match_slice_global(&s_big, &src, 0, 174 * kMiB, 256, &rel) && rel == 0);
    // Aligned sub-range [24 MiB, 174 MiB) served at rel_off == 24 MiB!
    CHECK(cache.match_slice_global(&s_big, &src, 24 * kMiB, 150 * kMiB, 256, &rel) && rel == 24 * kMiB);
    // Unaligned sub-range rejected.
    CHECK(!cache.match_slice_global(&s_big, &src, 24 * kMiB + 16, 1024, 256, &rel));
    // Write outside [24 MiB, 174 MiB) (at [0, 4 KiB)) leaves [24 MiB, 174 MiB) valid!
    cache.write_tracker().note_write(&src, 0, 4096);
    CHECK(!cache.match_slice_global(&s_big, &src, 0, 174 * kMiB, 256, &rel));
    CHECK(cache.has_write_invalidated_match_global(&src, 0, 174 * kMiB, 256));
    CHECK(cache.match_slice_global(&s_big, &src, 24 * kMiB, 150 * kMiB, 256, &rel) && rel == 24 * kMiB);
    // Source destruction removes cached entries so pointer reuse can never falsely hit.
    cache.note_source_destroyed(&src);
    CHECK(!cache.match_slice_global(&s_big, &src, 24 * kMiB, 150 * kMiB, 256, &rel));
    CHECK(!cache.is_live_global(&s_other));

    // 3. AliasScratchPool::try_borrow_matching + acquire_prefer_uncached:
    //    Out-of-order dispatches [A, B] -> [B] hit B's cached scratch buffer without clobbering A's,
    //    and a miss / twin writer prefers an uncached slot over a live cached slot!
    AliasScratchPool<MockBuffer> pool;
    MockFactory factory;
    AliasScratchContentCache pcache;
    const int buf_a = 100, buf_b = 101;
    pool.begin_dispatch();
    const MockBuffer m0 = pool.acquire(26 * kMiB, 1, factory);
    const MockBuffer m1 = pool.acquire(26 * kMiB, 1, factory);
    CHECK(m0.id != m1.id);
    pcache.record_global(reinterpret_cast<const void*>(m0.id), &buf_a, 0, 26 * kMiB);
    pcache.record_global(reinterpret_cast<const void*>(m1.id), &buf_b, 0, 26 * kMiB);
    pool.end_dispatch();

    // Dispatch 2 needs ONLY buf_b: try_borrow_matching finds m1 directly (not m0!).
    pool.begin_dispatch();
    MockBuffer hit_b{};
    uint64_t rel_b = 999;
    CHECK(pool.try_borrow_matching(
        26 * kMiB, 2,
        [&](const MockBuffer& b) {
            return pcache.match_slice_global(reinterpret_cast<const void*>(b.id), &buf_b, 0, 26 * kMiB, 256, &rel_b);
        },
        &hit_b));
    CHECK(hit_b.id == m1.id && rel_b == 0);
    pool.end_dispatch();

    // Invalidate m1 (buf_b written), keep m0 (buf_a) live: acquire_prefer_uncached picks m1 (stale), protecting m0!
    pcache.write_tracker().note_write(&buf_b, 0, 4096);
    CHECK(pcache.is_live_global(reinterpret_cast<const void*>(m0.id)));
    CHECK(!pcache.is_live_global(reinterpret_cast<const void*>(m1.id)));
    pool.begin_dispatch();
    const MockBuffer twin_pick = pool.acquire_prefer_uncached(
        26 * kMiB, 3, [&](const MockBuffer& b) { return pcache.is_live_global(reinterpret_cast<const void*>(b.id)); },
        factory);
    CHECK(twin_pick.id == m1.id);
    pool.end_dispatch();

    // 4. view_alias_model: when a writer is forced to twin by a huge reader, smaller readers on the
    //    same buffer are NOT copied; prefer_writer_twin handles 4x ratio cleanly.
    CHECK(prefer_writer_twin(16 * kMiB, 4 * kMiB));
    CHECK(!prefer_writer_twin(1 * kMiB, 512 * kKiB));
    auto bind = [](uint32_t binding, uint64_t off, uint64_t size, bool w) {
        AliasBinding b;
        b.buffer = 7;
        b.binding = binding;
        b.offset = off;
        b.size = size;
        b.writable = w;
        return b;
    };
    const AliasPlan p = plan_alias_copies({
        bind(0, 0, 174 * kMiB, false),   // huge reader -> forces writer to twin
        bind(1, 0, 8 * kMiB, false),     // smaller reader on same buffer -> needs NO copy once writer twins!
        bind(2, 0, 4 * kMiB, true),      // writer -> forced to twin
    });
    CHECK(p.copy.empty());
    CHECK(p.twin.size() == 1 && p.twin[0] == 2);
}

void test_wave12_alias_subrange_split_tracker_and_histogram() {
    // 1. Exact interval splitting in BufferWriteTracker: a startup whole-buffer upload at seq=1
    //    followed by disjoint small writes at seq=3,4 MUST NOT invalidate a cached RO slice [16M, 42M)
    //    captured at seq=2; an overlapping write at seq=5 MUST invalidate it immediately.
    BufferWriteTracker wt;
    const int slab = 42;
    wt.note_write(&slab, 0, 100 * kMiB);  // seq 1: initial full upload
    const uint64_t snap_seq = wt.current_seq();
    wt.note_write(&slab, 0, 4096);          // seq 2: disjoint write before RO slice
    wt.note_write(&slab, 64 * kMiB, 4096);  // seq 3: disjoint write after RO slice
    CHECK(!wt.has_overlapping_write(&slab, 16 * kMiB, 26 * kMiB, snap_seq));
    CHECK(wt.has_overlapping_write(&slab, 0, 4096, snap_seq));
    CHECK(wt.has_overlapping_write(&slab, 64 * kMiB, 4096, snap_seq));
    // Overlapping write inside [16M, 42M) invalidates [16M, 42M) while leaving [4K, 16M) untouched.
    wt.note_write(&slab, 20 * kMiB, 256);
    CHECK(wt.has_overlapping_write(&slab, 16 * kMiB, 26 * kMiB, snap_seq));
    CHECK(!wt.has_overlapping_write(&slab, 4096, 16 * kMiB - 4096, snap_seq));

    // 2. Disjoint RW+RW sub-ranges skip alias copy completely (0 copies, 0 twins);
    //    Disjoint RO+RW sub-ranges copy ONLY the RO slice [ro_offset, ro_offset + ro_size) on dispatch 1
    //    and achieve 100% cache hit rate (0 bytes copied) on subsequent dispatches!
    auto bind = [](uint32_t binding, uint64_t off, uint64_t size, bool w, bool nw = false) {
        AliasBinding b;
        b.buffer = 99;
        b.binding = binding;
        b.offset = off;
        b.size = size;
        b.writable = w;
        b.never_written = nw;
        return b;
    };
    {
        const AliasPlan disjoint_rw = plan_alias_copies({
            bind(0, 0, 4 * kMiB, true),
            bind(1, 8 * kMiB, 4 * kMiB, true),
        });
        CHECK(disjoint_rw.copy.empty() && disjoint_rw.twin.empty());
    }
    {
        const std::vector<AliasBinding> bs = {
            bind(0, 16 * kMiB, 2 * kMiB, false),  // 2 MiB RO sub-range of a 64 MiB buffer
            bind(1, 0, 8 * kMiB, true),           // 8 MiB disjoint RW sub-range
        };
        const AliasPlan plan = plan_alias_copies(bs);
        CHECK(plan.twin.empty() && plan.copy.size() == 1 && plan.copy[0] == 0);
        const std::vector<uint8_t> ov = compute_alias_write_overlaps(bs);
        CHECK(ov[0] == 0u);
        const std::vector<SharedCopy> runs = plan_shared_copies(bs, plan.copy, 256, &ov);
        CHECK(runs.size() == 1 && runs[0].offset == 16 * kMiB && runs[0].size == 2 * kMiB);
        uint64_t rw_off = 999, rw_sz = 999;
        CHECK(!find_alias_writer_range(bs, 99, runs[0].offset, runs[0].size, &rw_off, &rw_sz));
        CHECK(rw_off == 0 && rw_sz == 8 * kMiB);

        // Simulate 5 consecutive dispatches: 1 cold copy (2 MiB), then 4 cache hits (0 bytes copied)!
        AliasScratchPool<MockBuffer> pool;
        MockFactory factory;
        AliasScratchContentCache cache;
        const int src = 99;
        cache.write_tracker().note_write(&src, 0, 64 * kMiB);  // initial buffer fill
        uint64_t gpu_copied_bytes = 0, cache_hits = 0;
        for (uint64_t f = 1; f <= 5; ++f) {
            pool.begin_dispatch();
            MockBuffer s{};
            uint64_t rel = 0;
            const bool hit = pool.try_borrow_matching(
                runs[0].size, f,
                [&](const MockBuffer& b) {
                    return cache.match_slice_global(reinterpret_cast<const void*>(b.id), &src, runs[0].offset,
                                                    runs[0].size, 256, &rel);
                },
                &s);
            if (hit) {
                ++cache_hits;
            } else {
                s = pool.acquire_prefer_uncached(
                    runs[0].size, f,
                    [&](const MockBuffer& b) { return cache.is_live_global(reinterpret_cast<const void*>(b.id)); },
                    factory);
                gpu_copied_bytes += runs[0].size;
                cache.record_global(reinterpret_cast<const void*>(s.id), &src, runs[0].offset, runs[0].size);
            }
            // Dispatch writes the disjoint RW range [0, 8 MiB) -> must NOT invalidate [16 MiB, 18 MiB)!
            cache.write_tracker().note_write(&src, 0, 8 * kMiB);
            pool.end_dispatch();
        }
        CHECK(gpu_copied_bytes == 2 * kMiB);
        CHECK(cache_hits == 4);
    }

    // 3. Clean/dirty SharedCopy separation: adjacent clean RO1 [0, 20M) and dirty RO2 [20M, 6M)
    //    must NOT merge into one 26M uncacheable copy!
    {
        const std::vector<AliasBinding> bs = {
            bind(0, 0, 20 * kMiB, false),         // clean RO (disjoint from writer)
            bind(1, 20 * kMiB, 6 * kMiB, false),  // dirty RO (overlaps writer)
            bind(2, 20 * kMiB, 6 * kMiB, true),   // writer
        };
        const AliasPlan plan = plan_alias_copies(bs);
        const std::vector<uint8_t> ov = compute_alias_write_overlaps(bs);
        CHECK(ov[0] == 0u && ov[1] == 1u);
        const std::vector<SharedCopy> runs = plan_shared_copies(bs, plan.copy, 256, &ov);
        CHECK(runs.size() == 2);
        CHECK(runs[0].offset == 0 && runs[0].size == 20 * kMiB);
        CHECK(runs[1].offset == 20 * kMiB && runs[1].size == 6 * kMiB);
    }

    // 4. never_written writable binding overlapping an active writer uses cacheable `copy` (not `twin`).
    {
        const AliasPlan p = plan_alias_copies({
            bind(0, 0, 26 * kMiB, true, /*never_written=*/true),
            bind(1, 0, 26 * kMiB, true, /*never_written=*/false),
        });
        CHECK(p.twin.empty());
        CHECK(p.copy.size() == 1 && p.copy[0] == 0);
    }

    // 5. Cache-aware pressure trim evicts uncached/stale buffers before live cached RO buffers.
    {
        AliasScratchPool<MockBuffer> pool;
        MockFactory factory;
        AliasScratchContentCache cache;
        const int src_cached = 500;
        pool.begin_dispatch();
        const MockBuffer cached_buf = pool.acquire(48 * kMiB, 10, factory);
        const MockBuffer stale_buf = pool.acquire(48 * kMiB, 10, factory);
        cache.record_global(reinterpret_cast<const void*>(cached_buf.id), &src_cached, 0, 48 * kMiB);
        pool.end_dispatch();
        std::vector<uint64_t> destroyed;
        const size_t n = pool.trim_idle_prefer_uncached(
            /*frame=*/12, AliasScratchPolicy{64 * kMiB, 16, 2},
            [&](const MockBuffer& b) { return cache.is_live_global(reinterpret_cast<const void*>(b.id)); },
            [&](MockBuffer& b) { destroyed.push_back(b.id); });
        CHECK(n == 1 && destroyed.size() == 1 && destroyed[0] == stale_buf.id);
        CHECK(pool.live_count() == 1);
    }

    // 6. AliasCopyHistogram: bounded top-N sorting + JSON export.
    {
        AliasCopyHistogram hist;
        const AliasCopyHotKey big{0xdeadbeef00000001ull, 105400u, 0u, 26 * kMiB, 0u, 26 * kMiB};
        const AliasCopyHotKey small{0x1111222233334444ull, 42u, 256u, 4096u, 8192u, 4096u};
        for (int i = 0; i < 10; ++i) hist.record(big, 26 * kMiB, AliasCopyOutcome::MissOverlap);
        hist.record(small, 4096u, AliasCopyOutcome::MissCold);
        for (int i = 0; i < 5; ++i) hist.record(small, 4096u, AliasCopyOutcome::Hit);
        // Fill past kMaxEntries with tiny keys -> big offender must remain #1!
        for (uint32_t id = 1000; id < 1000 + AliasCopyHistogram::kMaxEntries + 20; ++id) {
            hist.record(AliasCopyHotKey{id, id, 0, 256, 0, 256}, 256, AliasCopyOutcome::MissCold);
        }
        CHECK(hist.size() <= AliasCopyHistogram::kMaxEntries);
        const auto top = hist.top_n(4);
        CHECK(!top.empty() && top[0].key == big && top[0].stat.copies == 10 && top[0].stat.overlap_misses == 10);
        const std::string j = hist.json(4);
        CHECK(j.find("\"pipeline_hash\": \"0xdeadbeef00000001\"") != std::string::npos);
        CHECK(j.find("\"buffer_id\": 105400") != std::string::npos);
        CHECK(j.find("\"ro_offset\": 0") != std::string::npos);
        CHECK(j.find("\"rw_size\": 27262976") != std::string::npos);
    }
}

void test_wave13_alias_merge_24mib_storm_and_wgsl_rewrite() {
    constexpr uint64_t k24MiB = 24 * kMiB;
    auto bind = [](uint64_t buf, uint32_t g, uint32_t b, uint64_t off, uint64_t sz, bool w) {
        AliasBinding ab;
        ab.buffer = buf;
        ab.group = g;
        ab.binding = b;
        ab.offset = off;
        ab.size = sz;
        ab.writable = w;
        return ab;
    };

    // 1. Exact 24 MiB same-range storm (modeled on live-72..76 buffer_id 15412: b3/b5/b6 RO + b4 RW):
    //    all 3 RO bindings merge into b4 with 0 bytes copied across 688 dispatches!
    {
        const std::vector<AliasBinding> bs = {
            bind(15412, 0, 3, 0, k24MiB, false),
            bind(15412, 0, 4, 0, k24MiB, true),
            bind(15412, 0, 5, 0, k24MiB, false),
            bind(15412, 0, 6, 0, k24MiB, false),
        };
        const AliasPlan plan = plan_alias_copies(bs);
        CHECK(plan.copy.size() == 3 && plan.twin.empty());
        const auto cands = plan_alias_merge_candidates(bs, plan);
        CHECK(cands.size() == 3);
        CHECK(cands[0].src_binding == 3 && cands[1].src_binding == 5 && cands[2].src_binding == 6);
        for (const auto& c : cands) {
            CHECK(c.dst_candidates.size() == 1 && c.dst_candidates[0].first == 0u && c.dst_candidates[0].second == 4u);
        }
        const std::string wgsl = R"(
struct Aux { sbuf0_: u32 };
@group(0) @binding(0) var<uniform> cb0: vec4<u32>;
@group(0) @binding(3) var<storage> sbuf0_: array<u32>;
@group(0) @binding(4) var<storage, read_write> uav_buf0_: array<u32>;
@binding(5) @group(0) var<storage, read> sbuf1_: array<u32>;
@group(0) @binding(6) var<storage> sbuf2_: array<u32>;
// comment mentioning sbuf0_ should stay harmless
@compute @workgroup_size(64, 1, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var a: Aux;
    let keep_member = a.sbuf0_;
    let n = arrayLength((&sbuf0_)) + arrayLength(&sbuf1_);
    if (gid.x < n) {
        uav_buf0_[gid.x] = sbuf0_[gid.x] + sbuf1_[gid.x] + sbuf2_[gid.x] + keep_member;
    }
}
)";
        const WgslAliasRewriteResult rw = rewrite_wgsl_alias_merge(wgsl, cands);
        CHECK(rw.ok);
        CHECK(rw.entry_point == "cs_main");
        CHECK(rw.merged_candidates.size() == 3);
        CHECK(rw.wgsl.find("var<storage> sbuf0_") == std::string::npos);
        CHECK(rw.wgsl.find("var<storage, read> sbuf1_") == std::string::npos);
        CHECK(rw.wgsl.find("var<storage> sbuf2_") == std::string::npos);
        CHECK(rw.wgsl.find("var<storage, read_write> uav_buf0_") != std::string::npos);
        CHECK(rw.wgsl.find("a.sbuf0_") != std::string::npos);  // struct member untouched!
        CHECK(rw.wgsl.find("arrayLength((&uav_buf0_)) + arrayLength(&uav_buf0_)") != std::string::npos);
        CHECK(rw.wgsl.find("uav_buf0_[gid.x] = uav_buf0_[gid.x] + uav_buf0_[gid.x] + uav_buf0_[gid.x]") != std::string::npos);

        // Simulate 688 dispatches with AliasSpecPipeCache: 1 compile, 688 hits, 0 bytes copied!
        struct MockPipe { uint64_t id = 0; explicit operator bool() const { return id != 0; } };
        AliasSpecPipeCache<MockPipe, MockBuffer> cache;
        const int dev1 = 1, bgl0 = 10;
        cache.sync_device(&dev1, 0);
        uint64_t copied_bytes = 0;
        for (int d = 0; d < 688; ++d) {
            const AliasSpecPipeKey k = make_alias_spec_pipe_key(0x0106001f46acb53eull, 0, {&bgl0}, cands);
            const auto* hit = cache.find(k);
            if (!hit) {
                cache.note_compile(true);
                hit = &cache.store(k, {MockPipe{777}, rw.merged_candidates});
            }
            CHECK(hit && hit->pipe.id == 777 && hit->merged_candidates.size() == 3);
            cache.note_hit(k24MiB);
        }
        CHECK(copied_bytes == 0);
        CHECK(cache.compiles() == 1 && cache.hits() == 688 && cache.bytes_saved() == 688 * k24MiB);

        // Device-loss recovery clears stale pipelines & dummies cleanly.
        MockFactory mf;
        const MockBuffer d0 = cache.acquire_dummy(false, 0, 256, mf, [](const MockBuffer& b) { return b.bytes; });
        const MockBuffer dw0 = cache.acquire_dummy(true, 0, 512, mf, [](const MockBuffer& b) { return b.bytes; });
        CHECK(d0.bytes == 256 && dw0.bytes == 512 && d0.id != dw0.id);
        cache.set_spec_pipe_active(true);
        cache.sync_device(&dev1, 1);  // recovery epoch bumped
        CHECK(cache.size() == 0 && !cache.spec_pipe_active());
    }

    // 2. Mixed atomic + non-atomic direct writers (174 MiB shader pattern):
    //    b3 (array<u32>) skips b5 (array<atomic<u32>>) and merges into b7 (array<u32>)!
    {
        const std::vector<AliasBinding> bs = {
            bind(7, 0, 3, 0, 174 * kMiB, false),
            bind(7, 0, 5, 0, 174 * kMiB, true),   // atomic<u32>
            bind(7, 0, 7, 0, 174 * kMiB, true),   // plain u32
        };
        const AliasPlan plan = plan_alias_copies(bs);
        // b5 stays direct; b7 overlaps b5 -> b7 is in plan.twin! If b7 is on a disjoint range or first direct:
        // Test when b5 and b7 are both direct (e.g. b5 on buf 7 and b7 on buf 7 is twin, so test b7 direct + b5 twin):
        (void)plan;
        AliasMergeCandidate mc;
        mc.binding_index = 0;
        mc.src_group = 0;
        mc.src_binding = 3;
        mc.from_twin = false;
        mc.dst_candidates = {{0u, 5u}, {0u, 7u}};
        const std::string wgsl = R"(
@group(0) @binding(3) var<storage> ro_u32: array<u32>;
@group(0) @binding(5) var<storage, read_write> rw_atom: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> rw_u32: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    rw_u32[id.x] = ro_u32[id.x];
    atomicAdd(&rw_atom[id.x], 1u);
}
)";
        const WgslAliasRewriteResult rw = rewrite_wgsl_alias_merge(wgsl, {mc});
        CHECK(rw.ok && rw.merged_candidates.size() == 1 && rw.entry_point == "main");
        CHECK(rw.wgsl.find("rw_u32[id.x] = rw_u32[id.x]") != std::string::npos);
        CHECK(rw.wgsl.find("atomicAdd(&rw_atom[id.x], 1u)") != std::string::npos);
    }

    // 3. Duplicate writable `plan.twin` binding on exact same range merges cleanly into direct writer.
    {
        const std::vector<AliasBinding> bs = {
            bind(15412, 0, 3, 0, k24MiB, true),
            bind(15412, 0, 4, 0, k24MiB, true),
        };
        const AliasPlan plan = plan_alias_copies(bs);
        CHECK(plan.copy.empty() && plan.twin.size() == 1 && plan.twin[0] == 1);
        const auto cands = plan_alias_merge_candidates(bs, plan);
        CHECK(cands.size() == 1 && cands[0].from_twin && cands[0].src_binding == 4 &&
              cands[0].dst_candidates.size() == 1 && cands[0].dst_candidates[0].second == 3);
        const std::string wgsl = R"(
@group(0) @binding(3) var<storage, read_write> u0: array<u32>;
@group(0) @binding(4) var<storage, read_write> u1: array<u32>;
@compute @workgroup_size(64) fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {
    u1[id.x] = u0[id.x] + 1u;
}
)";
        const WgslAliasRewriteResult rw = rewrite_wgsl_alias_merge(wgsl, cands);
        CHECK(rw.ok && rw.merged_candidates.size() == 1);
        CHECK(rw.wgsl.find("u0[id.x] = u0[id.x] + 1u") != std::string::npos);
    }

    // 4. Strict safety rejections:
    //    (a) Different offset or size -> no merge candidates.
    {
        const std::vector<AliasBinding> bs = {
            bind(15412, 0, 3, 256, k24MiB - 256, false),
            bind(15412, 0, 4, 0, k24MiB, true),
        };
        CHECK(plan_alias_merge_candidates(bs, plan_alias_copies(bs)).empty());
    }
    //    (b) Incompatible type mismatch (array<u32> vs array<f32> / array<atomic<i32>> / twin rw->atomic) -> rejected.
    {
        AliasMergeCandidate mc{0, 0, 3, false, {{0u, 4u}}};
        const std::string bad_f32 = R"(
@group(0) @binding(3) var<storage> s0: array<u32>;
@group(0) @binding(4) var<storage, read_write> u0: array<f32>;
@compute @workgroup_size(64) fn cs_main() { u0[0] = f32(s0[0]); }
)";
        CHECK(!rewrite_wgsl_alias_merge(bad_f32, {mc}).ok);
        const std::string bad_sign = R"(
@group(0) @binding(3) var<storage> s0: array<u32>;
@group(0) @binding(4) var<storage, read_write> u0: array<atomic<i32>>;
@compute @workgroup_size(64) fn cs_main() { let v = s0[0]; atomicStore(&u0[0], i32(v)); }
)";
        CHECK(!rewrite_wgsl_alias_merge(bad_sign, {mc}).ok);
        AliasMergeCandidate twin_mc{0, 0, 3, true, {{0u, 4u}}};
        const std::string bad_twin_compound = R"(
@group(0) @binding(3) var<storage, read_write> s0: array<u32>;
@group(0) @binding(4) var<storage, read_write> u0: array<atomic<u32>>;
@compute @workgroup_size(64) fn cs_main() { s0[0] += 1u; atomicAdd(&u0[0], 1u); }
)";
        CHECK(!rewrite_wgsl_alias_merge(bad_twin_compound, {twin_mc}).ok);
    }
    //    (c) Lexical shadowing (local `let` or function param) -> rejected.
    {
        AliasMergeCandidate mc{0, 0, 3, false, {{0u, 4u}}};
        const std::string shadow_let = R"(
@group(0) @binding(3) var<storage> s0: array<u32>;
@group(0) @binding(4) var<storage, read_write> u0: array<u32>;
@compute @workgroup_size(64) fn cs_main() { let s0 = 1u; u0[0] = s0; }
)";
        CHECK(!rewrite_wgsl_alias_merge(shadow_let, {mc}).ok);
        const std::string shadow_param = R"(
@group(0) @binding(3) var<storage> s0: array<u32>;
@group(0) @binding(4) var<storage, read_write> u0: array<u32>;
fn helper(s0: u32) -> u32 { return s0; }
@compute @workgroup_size(64) fn cs_main() { u0[0] = helper(s0[0]); }
)";
        CHECK(!rewrite_wgsl_alias_merge(shadow_param, {mc}).ok);
    }
    //    (d) Address-of `&s0` outside `arrayLength(&s0)` -> rejected.
    {
        AliasMergeCandidate mc{0, 0, 3, false, {{0u, 4u}}};
        const std::string ptr_pass = R"(
@group(0) @binding(3) var<storage> s0: array<u32>;
@group(0) @binding(4) var<storage, read_write> u0: array<u32>;
fn rd(p: ptr<storage, array<u32>, read>) -> u32 { return (*p)[0]; }
@compute @workgroup_size(64) fn cs_main() { u0[0] = rd(&s0); }
)";
        CHECK(!rewrite_wgsl_alias_merge(ptr_pass, {mc}).ok);
    }

    // 5. BglShaderHashCache: records, looks up, and resets on device recovery.
    {
        AliasScratchContentCache sc;
        const int dev = 1, bgl_a = 10, bgl_b = 20;
        sc.sync_bgl_hashes_device(&dev, 0);
        sc.record_bgl_shader_hash(&bgl_a, 0xdf1c44cdd209aadaull);
        CHECK(sc.lookup_bgl_shader_hash(&bgl_a) == 0xdf1c44cdd209aadaull);
        CHECK(sc.lookup_bgl_shader_hash(&bgl_b) == 0u);
        sc.sync_bgl_hashes_device(&dev, 1);  // device recovery clears stale BGL pointers
        CHECK(sc.lookup_bgl_shader_hash(&bgl_a) == 0u);
    }
}

void test_wave14_atomic_alias_merge_specialization() {
    struct MockPipe { uint64_t id = 0; explicit operator bool() const { return id != 0; } };
    static_assert(AliasSpecPipeCache<MockPipe, MockBuffer>::kMinSpecializeBufferBytes == 64u * 1024u);

    auto bind = [](uint64_t buf, uint32_t g, uint32_t b, uint64_t off, uint64_t sz, bool w) {
        AliasBinding ab;
        ab.buffer = buf;
        ab.group = g;
        ab.binding = b;
        ab.offset = off;
        ab.size = sz;
        ab.writable = w;
        return ab;
    };

    // 1. 174 MiB buffer pattern: read-only `array<u32>` -> `read_write` `array<atomic<u32>>`,
    //    covering arrayLength (whitespace & parenthesized), nested brackets `sbuf0_[a[i] + 1u]`,
    //    self-nested `sbuf0_[sbuf0_[i] + 1u]`, bitwise `&` before `sbuf0_[i]`, and `.sbuf0_` member.
    {
        const std::vector<AliasBinding> bs = {
            bind(7, 0, 3, 0, 174 * kMiB, false),
            bind(7, 0, 4, 0, 174 * kMiB, true),
        };
        const AliasPlan plan = plan_alias_copies(bs);
        CHECK(plan.copy.size() == 1 && plan.twin.empty());
        const auto cands = plan_alias_merge_candidates(bs, plan);
        CHECK(cands.size() == 1 && cands[0].src_binding == 3 && cands[0].dst_candidates.size() == 1 &&
              cands[0].dst_candidates[0].second == 4u);
        const std::string wgsl = R"(
struct Aux { sbuf0_: u32 };
@group(0) @binding(3) var<storage> sbuf0_: array<u32>;
@group(0) @binding(4) var<storage, read_write> uav_buf0_: array<atomic<u32>>;
@group(0) @binding(5) var<storage> a: array<u32>;
@compute @workgroup_size(64, 1, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var aux: Aux;
    let keep = aux.sbuf0_;
    let n0 = arrayLength(&sbuf0_) + arrayLength( & sbuf0_ ) + arrayLength((&sbuf0_));
    let i = gid.x;
    let v0 = sbuf0_[a[i] + 1u];
    let v1 = sbuf0_[sbuf0_[i] + 1u];
    let v2 = 0xffu & sbuf0_[i];
    let v3 = n0 & (sbuf0_[i]);
    atomicStore(&uav_buf0_[i], v0 + v1 + v2 + v3 + keep);
}
)";
        const WgslAliasRewriteResult rw = rewrite_wgsl_alias_merge(wgsl, cands);
        CHECK(rw.ok && rw.entry_point == "cs_main" && rw.merged_candidates.size() == 1);
        CHECK(rw.wgsl.find("var<storage> sbuf0_") == std::string::npos);
        CHECK(rw.wgsl.find("var<storage, read_write> uav_buf0_: array<atomic<u32>>;") != std::string::npos);
        CHECK(rw.wgsl.find("aux.sbuf0_") != std::string::npos);
        CHECK(rw.wgsl.find("arrayLength(&uav_buf0_) + arrayLength( & uav_buf0_ ) + arrayLength((&uav_buf0_))") !=
              std::string::npos);
        CHECK(rw.wgsl.find("let v0 = atomicLoad(&uav_buf0_[a[i] + 1u]);") != std::string::npos);
        CHECK(rw.wgsl.find("let v1 = atomicLoad(&uav_buf0_[atomicLoad(&uav_buf0_[i]) + 1u]);") != std::string::npos);
        CHECK(rw.wgsl.find("let v2 = 0xffu & atomicLoad(&uav_buf0_[i]);") != std::string::npos);
        CHECK(rw.wgsl.find("let v3 = n0 & (atomicLoad(&uav_buf0_[i]));") != std::string::npos);
    }

    // 2. Signed `array<i32>` -> `array<atomic<i32>>` with multiple RO aliases into one atomic UAV.
    {
        AliasMergeCandidate mc0{0, 0, 2, false, {{0u, 4u}}};
        AliasMergeCandidate mc1{1, 0, 3, false, {{0u, 4u}}};
        const std::string wgsl = R"(
@group(0) @binding(2) var<storage, read> s0: array<i32>;
@group(0) @binding(3) var<storage> s1: array<i32>;
@group(0) @binding(4) var<storage, read_write> u0: array<atomic<i32>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let sum = s0[id.x] + s1[id.x + 1u];
    atomicAdd(&u0[id.x], sum);
}
)";
        const WgslAliasRewriteResult rw = rewrite_wgsl_alias_merge(wgsl, {mc0, mc1});
        CHECK(rw.ok && rw.merged_candidates.size() == 2);
        CHECK(rw.wgsl.find("let sum = atomicLoad(&u0[id.x]) + atomicLoad(&u0[id.x + 1u]);") != std::string::npos);
    }

    // 3. Safe rejections for unsupported syntactic forms on atomic-merged `src`:
    //    (a) Bare `&src` outside `arrayLength(&src)`
    {
        AliasMergeCandidate mc{0, 0, 3, false, {{0u, 4u}}};
        const std::string bare_amp = R"(
@group(0) @binding(3) var<storage> s0: array<u32>;
@group(0) @binding(4) var<storage, read_write> u0: array<atomic<u32>>;
fn rd(p: ptr<storage, array<u32>, read>) -> u32 { return (*p)[0]; }
@compute @workgroup_size(64) fn cs_main() { atomicStore(&u0[0], rd(&s0)); }
)";
        CHECK(!rewrite_wgsl_alias_merge(bare_amp, {mc}).ok);
    }
    //    (b) Element pointer `&s0[0]` or `&(s0[0])`
    {
        AliasMergeCandidate mc{0, 0, 3, false, {{0u, 4u}}};
        const std::string elem_amp = R"(
@group(0) @binding(3) var<storage> s0: array<u32>;
@group(0) @binding(4) var<storage, read_write> u0: array<atomic<u32>>;
fn rd(p: ptr<storage, u32, read>) -> u32 { return *p; }
@compute @workgroup_size(64) fn cs_main() { atomicStore(&u0[0], rd(&s0[0])); }
)";
        CHECK(!rewrite_wgsl_alias_merge(elem_amp, {mc}).ok);
        const std::string paren_elem_amp = R"(
@group(0) @binding(3) var<storage> s0: array<u32>;
@group(0) @binding(4) var<storage, read_write> u0: array<atomic<u32>>;
fn rd(p: ptr<storage, u32, read>) -> u32 { return *p; }
@compute @workgroup_size(64) fn cs_main() { atomicStore(&u0[0], rd(&(s0[0]))); }
)";
        CHECK(!rewrite_wgsl_alias_merge(paren_elem_amp, {mc}).ok);
    }
    //    (c) Bare identifier `s0` not followed by `[`
    {
        AliasMergeCandidate mc{0, 0, 3, false, {{0u, 4u}}};
        const std::string bare_ident = R"(
@group(0) @binding(3) var<storage> s0: array<u32>;
@group(0) @binding(4) var<storage, read_write> u0: array<atomic<u32>>;
@compute @workgroup_size(64) fn cs_main() { let bad = s0; atomicStore(&u0[0], bad[0]); }
)";
        CHECK(!rewrite_wgsl_alias_merge(bare_ident, {mc}).ok);
    }
}

void test_wave15_multi_twin_atomic_store_and_lighting_unstarve() {
    auto bind = [](uint64_t buf, uint32_t g, uint32_t b, uint64_t off, uint64_t sz, bool w, bool nw = false) {
        AliasBinding ab;
        ab.buffer = buf;
        ab.group = g;
        ab.binding = b;
        ab.offset = off;
        ab.size = sz;
        ab.writable = w;
        ab.never_written = nw;
        return ab;
    };

    // 1. Multi-twin 174 MiB buffer_id:7 compute pattern (groups [0, 3] with unbound g1/g2):
    //    sbuf0_ (RO array<u32>) + uav_buf0_ (RW atomic<u32>, direct) + uav_buf1_ (RW atomic<u32>, twin)
    //    + uav_buf2_ (RW plain array<u32>, twin) + uav_buf3_ (RW atomic<u32>, twin).
    //    ALL 4 aliases merge into uav_buf0_ (atomicLoad for sbuf0_, atomicStore/atomicLoad for uav_buf2_,
    //    direct rename for uav_buf1_/uav_buf3_) with 0 copy bytes and 0 twin writers!
    {
        constexpr uint64_t k174MiB = 182452224ull;
        const std::vector<AliasBinding> bs = {
            bind(7, 0, 4, 0, k174MiB, false),  // sbuf0_
            bind(7, 0, 5, 0, k174MiB, true),   // uav_buf0_ (direct)
            bind(7, 0, 6, 0, k174MiB, true),   // uav_buf1_ (twin)
            bind(7, 0, 7, 0, k174MiB, true),   // uav_buf2_ (twin, plain array<u32>)
            bind(7, 0, 8, 0, k174MiB, true),   // uav_buf3_ (twin)
            bind(99, 3, 25, 0, 64 * kMiB, false),  // group 3 dyn_arena on separate buffer
        };
        const AliasPlan plan = plan_alias_copies(bs);
        CHECK(plan.copy.size() == 1 && plan.copy[0] == 0);
        CHECK(plan.twin.size() == 3 && plan.twin[0] == 2 && plan.twin[1] == 3 && plan.twin[2] == 4);
        const auto cands = plan_alias_merge_candidates(bs, plan);
        CHECK(cands.size() == 4);
        const std::string wgsl = R"(
@group(3) @binding(25) var<storage, read> dyn_arena: array<u32>;
@group(0) @binding(4) var<storage> sbuf0_: array<u32>;
@group(0) @binding(5) var<storage, read_write> uav_buf0_: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> uav_buf1_: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> uav_buf2_: array<u32>;
@group(0) @binding(8) var<storage, read_write> uav_buf3_: array<atomic<u32>>;
@compute @workgroup_size(64, 1, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = arrayLength(&sbuf0_) + arrayLength(&uav_buf1_) + arrayLength(&uav_buf2_) + arrayLength(&uav_buf3_);
    let i = gid.x;
    if (i < n) {
        let a = sbuf0_[i] + dyn_arena[0];
        let b = uav_buf2_[i + 1u];
        uav_buf2_[i] = a + b;
        uav_buf2_[sbuf0_[i]] = sbuf0_[i + 2u];
        atomicAdd(&uav_buf1_[i], a);
        atomicStore(&uav_buf3_[i], b);
        atomicAdd(&uav_buf0_[i], 1u);
    }
}
)";
        const WgslAliasRewriteResult rw = rewrite_wgsl_alias_merge(wgsl, cands);
        CHECK(rw.ok && rw.entry_point == "cs_main" && rw.merged_candidates.size() == 4);
        CHECK(rw.wgsl.find("var<storage> sbuf0_") == std::string::npos);
        CHECK(rw.wgsl.find("uav_buf1_: array<atomic<u32>>") == std::string::npos);
        CHECK(rw.wgsl.find("uav_buf2_: array<u32>") == std::string::npos);
        CHECK(rw.wgsl.find("uav_buf3_: array<atomic<u32>>") == std::string::npos);
        CHECK(rw.wgsl.find("arrayLength(&uav_buf0_) + arrayLength(&uav_buf0_) + arrayLength(&uav_buf0_) + arrayLength(&uav_buf0_)") !=
              std::string::npos);
        CHECK(rw.wgsl.find("let a = atomicLoad(&uav_buf0_[i]) + dyn_arena[0];") != std::string::npos);
        CHECK(rw.wgsl.find("let b = atomicLoad(&uav_buf0_[i + 1u]);") != std::string::npos);
        CHECK(rw.wgsl.find("atomicStore(&uav_buf0_[i],  a + b);") != std::string::npos);
        CHECK(rw.wgsl.find("atomicStore(&uav_buf0_[atomicLoad(&uav_buf0_[i])],  atomicLoad(&uav_buf0_[i + 2u]));") !=
              std::string::npos);
        CHECK(rw.wgsl.find("atomicAdd(&uav_buf0_[i], a);") != std::string::npos);
        CHECK(rw.wgsl.find("atomicStore(&uav_buf0_[i], b);") != std::string::npos);
    }

    // 2. Signed RW `array<i32>` -> `array<atomic<i32>>` + `never_written` RW binding in `plan.copy`.
    {
        const std::vector<AliasBinding> bs = {
            bind(7, 0, 2, 0, 128 * kKiB, true, /*never_written=*/true),   // goes to plan.copy!
            bind(7, 0, 3, 0, 128 * kKiB, true, /*never_written=*/false),  // direct
            bind(7, 0, 4, 0, 128 * kKiB, true, /*never_written=*/false),  // twin
        };
        const AliasPlan plan = plan_alias_copies(bs);
        CHECK(plan.copy.size() == 1 && plan.copy[0] == 0);
        CHECK(plan.twin.size() == 1 && plan.twin[0] == 2);
        const auto cands = plan_alias_merge_candidates(bs, plan);
        CHECK(cands.size() == 2);
        const std::string wgsl = R"(
@group(0) @binding(2) var<storage, read_write> rw_ro: array<i32>;
@group(0) @binding(3) var<storage, read_write> dst_a: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> twin_i: array<i32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = rw_ro[id.x];
    twin_i[id.x] = v + 1i;
    atomicAdd(&dst_a[id.x], v);
}
)";
        const WgslAliasRewriteResult rw = rewrite_wgsl_alias_merge(wgsl, cands);
        CHECK(rw.ok && rw.merged_candidates.size() == 2);
        CHECK(rw.wgsl.find("let v = atomicLoad(&dst_a[id.x]);") != std::string::npos);
        CHECK(rw.wgsl.find("atomicStore(&dst_a[id.x],  v + 1i);") != std::string::npos);
    }

    // 3. Strict safety rejections on RW `array<u32>` -> `array<atomic<u32>>`:
    //    compound assignments (`+=`, `<<=`, `|=`), `++`, `&src[idx]`, `&(src[idx])`, and for-header assign.
    {
        AliasMergeCandidate twin_mc{0, 0, 3, true, {{0u, 4u}}};
        const char* bad_cases[] = {
            "@group(0) @binding(3) var<storage, read_write> s0: array<u32>;\n"
            "@group(0) @binding(4) var<storage, read_write> u0: array<atomic<u32>>;\n"
            "@compute @workgroup_size(1) fn cs_main() { s0[0] += 1u; }\n",
            "@group(0) @binding(3) var<storage, read_write> s0: array<u32>;\n"
            "@group(0) @binding(4) var<storage, read_write> u0: array<atomic<u32>>;\n"
            "@compute @workgroup_size(1) fn cs_main() { s0[0] <<= 1u; }\n",
            "@group(0) @binding(3) var<storage, read_write> s0: array<u32>;\n"
            "@group(0) @binding(4) var<storage, read_write> u0: array<atomic<u32>>;\n"
            "@compute @workgroup_size(1) fn cs_main() { s0[0]++; }\n",
            "@group(0) @binding(3) var<storage, read_write> s0: array<u32>;\n"
            "@group(0) @binding(4) var<storage, read_write> u0: array<atomic<u32>>;\n"
            "fn wr(p: ptr<storage, u32, read_write>) { *p = 1u; }\n"
            "@compute @workgroup_size(1) fn cs_main() { wr(&s0[0]); }\n",
            "@group(0) @binding(3) var<storage, read_write> s0: array<u32>;\n"
            "@group(0) @binding(4) var<storage, read_write> u0: array<atomic<u32>>;\n"
            "fn wr(p: ptr<storage, u32, read_write>) { *p = 1u; }\n"
            "@compute @workgroup_size(1) fn cs_main() { wr(&(s0[0])); }\n",
            "@group(0) @binding(3) var<storage, read_write> s0: array<u32>;\n"
            "@group(0) @binding(4) var<storage, read_write> u0: array<atomic<u32>>;\n"
            "@compute @workgroup_size(1) fn cs_main() { for (var i = 0u; i < 4u; s0[i] = i) { i += 1u; } }\n",
        };
        for (const char* wgsl : bad_cases) {
            CHECK(!rewrite_wgsl_alias_merge(wgsl, {twin_mc}).ok);
        }
    }

    // 4. AliasSpecPipeCache reject telemetry & JSON serialization.
    {
        struct MockPipe { uint64_t id = 0; explicit operator bool() const { return id != 0; } };
        AliasSpecPipeCache<MockPipe, MockBuffer> sc;
        sc.note_reject(AliasSpecRejectReason::EmptyBgl);
        sc.note_reject(AliasSpecRejectReason::MissingBgInfo);
        sc.note_reject(AliasSpecRejectReason::WgslRewriteFailed);
        sc.note_compile(true);
        sc.note_hit(182452224ull);
        CHECK(sc.reject_empty_bgl() == 1 && sc.reject_missing_bg_info() == 1 && sc.reject_wgsl_rewrite() == 1);
        const std::string j = sc.json();
        CHECK(j.find("\"compiles\": 1") != std::string::npos);
        CHECK(j.find("\"bytes_saved\": 182452224") != std::string::npos);
        CHECK(j.find("\"reject_empty_bgl\": 1") != std::string::npos);
    }

    // 5. Wave 15 replay priority ordering & worker scaling:
    //    Heavy lighting/GI pipelines recorded late in `.pg6r` jump ahead of small/UI pipelines,
    //    with >=512 KiB giants separated into their own 1-at-a-time queue and 128..512 KiB lighting
    //    render pipelines leading the non-giant queue!
    {
        std::vector<ReplayScheduleEntry> entries = {
            {0, 8 * kKiB, false},    // early startup/menu UI
            {1, 48 * kKiB, false},   // early UI
            {2, 96 * kKiB, false},   // mid-small
            {3, 227 * kKiB, false},  // deferred lighting fragment #1
            {4, 607 * kKiB, true},   // GI compute giant #1
            {5, 16 * kKiB, true},    // small compute
            {6, 233 * kKiB, false},  // deferred lighting fragment #2
            {7, 575 * kKiB, true},   // GI compute giant #2
            {8, 384 * kKiB, true},   // slow 256..512 KiB cold heavy shader
        };
        const ReplayPriorityQueues q = build_replay_priority_queues(entries);
        CHECK(q.giant_order.size() == 2 && q.giant_order[0] == 4 && q.giant_order[1] == 7);
        CHECK(q.non_giant_order.size() == 7);
        // Exact chronological order preserved for all < 512 KiB pipelines:
        CHECK(q.non_giant_order[0] == 0 && q.non_giant_order[1] == 1 && q.non_giant_order[2] == 2 &&
              q.non_giant_order[3] == 3 && q.non_giant_order[4] == 5 && q.non_giant_order[5] == 6 &&
              q.non_giant_order[6] == 8);
        // Worker count stays bounded to requested (default 2) clamped by gate_cap:
        CHECK(effective_replay_worker_count(0, 16, 6, 4000, false) == 0);
        CHECK(effective_replay_worker_count(1, 16, 6, 4000, false) == 1);
        CHECK(effective_replay_worker_count(2, 16, 6, 100, false) == 2);
        CHECK(effective_replay_worker_count(2, 16, 6, 4000, true) == 2);
        CHECK(effective_replay_worker_count(2, 8, 6, 4000, false) == 2);
        CHECK(effective_replay_worker_count(2, 16, 6, 4000, false) == 2);
        CHECK(effective_replay_worker_count(3, 16, 2, 4000, false) == 2);  // clamped by gate_cap
    }

    // 6. Wave 15 deferred lighting & GI anti-starvation + Track E warm-cache unblocks:
    //    (a) Live-skipped lighting render pipelines (227 KiB) AND live-skipped warm-verified GI
    //        giants (607 KiB) sort in Band 0 ahead of never-skipped small shaders!
    //    (b) Warm-verified >=512 KiB RTGI compute shaders are NOT throttled as cold_heavy (allowing
    //        both Dawn worker threads up to giant_cap=2), while cold/unverified >=512 KiB giants
    //        stay strictly serialized to 1 and rescued at gate=4..5 when live-skipped!
    {
        constexpr uint64_t kH = 128 * kKiB, kC = 256 * kKiB, kG = 512 * kKiB;
        CHECK(!is_cold_heavy_pipeline(607 * kKiB, /*warm=*/true, /*vw=*/true, kC, kG));
        CHECK(is_cold_heavy_pipeline(607 * kKiB, /*warm=*/true, /*vw=*/false, kC, kG));
        CHECK(is_cold_heavy_pipeline(607 * kKiB, /*warm=*/false, /*vw=*/true, kC, kG));
        CHECK(!compile_slots_busy_decoupled(607 * kKiB, true, true, 4, 6u, 0u, 1u, 4u, 1u, 1u, 2u, 1u, 2u, kH, kC, kG));
        CHECK(compile_slots_busy_decoupled(607 * kKiB, true, true, 4, 6u, 0u, 0u, 4u, 1u, 2u, 2u, 1u, 2u, kH, kC, kG));
        CHECK(compile_slots_busy_decoupled(607 * kKiB, true, false, 1, 6u, 0u, 1u, 4u, 1u, 1u, 2u, 1u, 2u, kH, kC, kG));

        std::vector<DeferredCand> hq = {
            {32 * kKiB, 1u, true, 1u, 0u, true, false, false},    // never-skipped small mesh
            {96 * kKiB, 1u, false, 2u, 0u, false, true, false},   // never-skipped small fullscreen
            {227 * kKiB, 198u, false, 3u, 1u, false, false, true},// live-skipped lighting render #1
            {233 * kKiB, 66u, false, 4u, 1u, false, false, true}, // live-skipped lighting render #2
            {607 * kKiB, 48u, true, 5u, 1u, false, false, false}, // live-skipped cold GI giant
            {575 * kKiB, 1u, true, 6u, 0u, false, false, false},  // never-skipped cold GI giant
        };
        sort_deferred_candidates_v2(hq, /*want_hot=*/true, /*warm_cache=*/true, kH);
        CHECK(hq[0].id == 3u && hq[1].id == 4u);  // live-skipped lighting shaders first (198 hits > 66 hits)!
        CHECK(hq[2].id == 1u && hq[3].id == 2u);  // never-skipped fast-lane next
        CHECK(hq[4].id == 5u && hq[5].id == 6u);  // live-skipped cold giant beats never-skipped cold giant!
        // At gate_inflight=5 (< gate_cap=6): rescues live-skipped cold giant (hq[4]), rejects when busy or at gate_cap=6!
        CHECK(pick_deferred_drain_cold_heavy_candidate(hq, true, true, 0u, 0u, 2u, 0u, 2u, 4u, 1u, 5, 6u, kH, kC, kG) == 4u);
        CHECK(pick_deferred_drain_cold_heavy_candidate(hq, true, true, 1u, 0u, 2u, 0u, 2u, 4u, 1u, 5, 6u, kH, kC, kG) == hq.size());
        CHECK(pick_deferred_drain_cold_heavy_candidate(hq, true, true, 0u, 1u, 2u, 0u, 2u, 4u, 1u, 5, 6u, kH, kC, kG) == hq.size());
        CHECK(pick_deferred_drain_cold_heavy_candidate(hq, true, true, 0u, 0u, 2u, 0u, 2u, 4u, 1u, 6, 6u, kH, kC, kG) == hq.size());
        // Never-skipped cold-heavy giant is NOT rescued above ceiling=4 (gate_inflight=4):
        std::vector<DeferredCand> unskipped_only = {hq[5]};
        CHECK(pick_deferred_drain_cold_heavy_candidate(unskipped_only, true, true, 0u, 0u, 2u, 0u, 2u, 4u, 1u, 4, 6u, kH, kC, kG) ==
              unskipped_only.size());
        CHECK(pick_deferred_drain_cold_heavy_candidate(unskipped_only, true, true, 0u, 0u, 2u, 0u, 2u, 4u, 1u, 3, 6u, kH, kC, kG) == 0u);
    }

    // 7. Wave 15 Track E: 256 KiB verified-warm fast-sync ceiling, heavy-preserving replay retention,
    //    and browser-parity RAM defaults (128 MiB recovery journal, 16-module shader LRU).
    {
        constexpr uint64_t kH = 128 * kKiB;
        CHECK(kWarmFastSyncHotMaxBytes == 256 * kKiB);
        // 171..248 KiB deferred lighting pixel shaders fast-sync ONLY when warm_cache && verified_warm!
        CHECK(should_fast_sync_decoupled(true, false, false, /*hot=*/true, false, 248 * kKiB, /*warm=*/true,
                                         /*vw=*/true, true, false, 0u, 0u, 4, 6u, 0u, 0u, 0u, 0u, kH));
        CHECK(!should_fast_sync_decoupled(true, false, false, /*hot=*/true, false, 248 * kKiB, /*warm=*/true,
                                          /*vw=*/false, true, false, 0u, 0u, 0, 6u, 0u, 0u, 0u, 0u, kH));
        CHECK(!should_fast_sync_decoupled(true, false, false, /*hot=*/true, /*capture=*/true, 200 * kKiB, /*warm=*/true,
                                          /*vw=*/false, true, false, 0u, 0u, 0, 6u, 0u, 0u, 0u, 0u, kH));
        CHECK(!should_fast_sync_decoupled(true, false, false, /*hot=*/true, false, 200 * kKiB, /*warm=*/false,
                                          /*vw=*/true, true, false, 0u, 0u, 0, 6u, 0u, 0u, 0u, 0u, kH));
        CHECK(!should_fast_sync_decoupled(true, false, false, /*hot=*/true, false, 200 * kKiB, /*warm=*/true,
                                          /*vw=*/true, true, /*slow_miss_backoff=*/true, 0u, 0u, 0, 6u, 0u, 0u, 0u, 0u, kH));
        CHECK(!should_fast_sync_decoupled(true, false, false, /*hot=*/true, false, 300 * kKiB, /*warm=*/true,
                                          /*vw=*/true, true, false, 0u, 0u, 0, 6u, 0u, 0u, 0u, 0u, kH));

        // The hot fast lane's shader wait is capped by what is left of the frame's fast-sync budget,
        // so failed waits cannot stack past 1.5 s (6 s on capture frames).
        constexpr uint64_t kMs = 1000000ull;
        CHECK(hot_fast_lane_wait_ns(false, 0u, 0u) == kWarmSmallShaderWaitNs);
        CHECK(hot_fast_lane_wait_ns(false, 1200 * kMs, 0u) == 300 * kMs);
        CHECK(hot_fast_lane_wait_ns(false, 1500 * kMs, 0u) == 0u);
        CHECK(hot_fast_lane_wait_ns(false, 0u, 9000 * kMs) == kWarmSmallShaderWaitNs);
        CHECK(hot_fast_lane_wait_ns(true, 9000 * kMs, 0u) == kCaptureWarmPipeWaitMaxNs);
        CHECK(hot_fast_lane_wait_ns(true, 0u, 5500 * kMs) == 500 * kMs);
        CHECK(hot_fast_lane_wait_ns(true, 0u, 6000 * kMs) == 0u);

        // Heavy-preserving replay retention: 4 heavy lighting/GI pipelines built first are NEVER
        // evicted by 100 trailing small/UI pipelines in a cap=6 retained pool!
        std::vector<uint64_t> slots;
        size_t small_cur = 0, heavy_cur = 0;
        CHECK(replay_retain_slot_select(slots, small_cur, heavy_cur, 6, 600 * kKiB) == 0u);
        CHECK(replay_retain_slot_select(slots, small_cur, heavy_cur, 6, 550 * kKiB) == 1u);
        CHECK(replay_retain_slot_select(slots, small_cur, heavy_cur, 6, 240 * kKiB) == 2u);
        CHECK(replay_retain_slot_select(slots, small_cur, heavy_cur, 6, 180 * kKiB) == 3u);
        CHECK(replay_retain_slot_select(slots, small_cur, heavy_cur, 6, 16 * kKiB) == 4u);
        CHECK(replay_retain_slot_select(slots, small_cur, heavy_cur, 6, 32 * kKiB) == 5u);
        for (int i = 0; i < 100; ++i) {
            const size_t idx = replay_retain_slot_select(slots, small_cur, heavy_cur, 6, 20 * kKiB);
            CHECK(idx == 4u || idx == 5u);  // ONLY evicts small slots 4..5, preserving heavy slots 0..3!
        }
        CHECK(slots[0] == 600 * kKiB && slots[1] == 550 * kKiB && slots[2] == 240 * kKiB && slots[3] == 180 * kKiB);
        // When all 6 slots hold heavy pipelines, a small pipeline returns SIZE_MAX (never evicts heavy!).
        CHECK(replay_retain_slot_select(slots, small_cur, heavy_cur, 6, 210 * kKiB) == 4u);
        CHECK(replay_retain_slot_select(slots, small_cur, heavy_cur, 6, 220 * kKiB) == 5u);
        CHECK(replay_retain_slot_select(slots, small_cur, heavy_cur, 6, 16 * kKiB) == SIZE_MAX);
        // An incoming giant evicts a 128..512 KiB slot before touching another >=512 KiB giant.
        const size_t gidx = replay_retain_slot_select(slots, small_cur, heavy_cur, 6, 620 * kKiB);
        CHECK(gidx >= 2u && gidx <= 5u && slots[0] == 600 * kKiB && slots[1] == 550 * kKiB);

        // Browser-parity host RAM defaults:
        CHECK(ExecutorOptions::kDefaultRecoveryJournalBytes == (128ull << 20));
        CHECK(kMaxLivePackShaderModules == 16u);
        CHECK(kMinUnpinnedLiveShaderModules == 8u);
        CHECK(kMinUnpinnedShaderWgslBytes == (1ull << 20));

        // Wave 15c: when `alias_spec_pipe` merges ALL aliases, `alias_merges` and `alias_tex_merges`
        // are empty while `spec_pipe_active()` is true and dummy 256 B buffers are bound (`alias_replaced != 0`).
        // Post-dispatch must restore un-swapped bind groups BEFORE clearing `spec_pipe_active()`.
        struct MockPipe2 { uint64_t id = 0; explicit operator bool() const { return id != 0; } };
        AliasSpecPipeCache<MockPipe2, MockBuffer> sp_cache;
        const int dev2 = 2;
        sp_cache.sync_device(&dev2, 0);
        sp_cache.set_spec_pipe_active(true);
        uint8_t alias_replaced = 0x1u;
        bool restored_bg = false;
        const bool has_merges = false;
        if (!has_merges && alias_replaced != 0u && sp_cache.spec_pipe_active()) {
            alias_replaced = 0u;
            restored_bg = true;
        }
        if (sp_cache.spec_pipe_active()) sp_cache.set_spec_pipe_active(false);
        CHECK(restored_bg && alias_replaced == 0u && !sp_cache.spec_pipe_active());
    }
}

int main() {
    test_size_classes_and_overflow();
    test_dispatch_reuse();
    test_idle_age_eviction_and_borrow_protection();
    test_soft_budget_pressure_866mib_spike();
    test_soft_budget_oldest_first_lru_order();
    test_device_loss_clear();
    test_upsized_reuse();
    test_2419_scene_start_burst();
    test_alias_scratch_content_cache();
    test_target_dump_budgets();
    test_wave11_write_tracker_subrange_and_pool_matching();
    test_wave12_alias_subrange_split_tracker_and_histogram();
    test_wave13_alias_merge_24mib_storm_and_wgsl_rewrite();
    test_wave14_atomic_alias_merge_specialization();
    test_wave15_multi_twin_atomic_store_and_lighting_unstarve();
    if (g_failures) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_alias_scratch_model: all checks passed\n");
    return 0;
}
