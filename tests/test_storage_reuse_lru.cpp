// Storage relocation LRU (gpu/storage_reuse_lru.h): the indexed reuse lookup gives the same home as
// the linear reuse scan, on random insert / bind / erase / evict sequences with stale bind presents.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

#include "gpu/storage_reuse_lru.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

struct Entry;
using Lru = playgta6::gpu::d3d12_guest::StorageReuseLru<Entry>;
struct Entry {
    Lru::Node node;
    bool live = false;
    bool in_frame = false;
};

uint64_t random_capacity(std::mt19937_64& rng) {
    switch (rng() % 4) {
    case 0: return uint64_t{256} << (rng() % 15);                // powers of two
    case 1: return (uint64_t{512} << (rng() % 15)) - 256;      // just below the next one
    case 2: return 256 * (1 + rng() % 64);                         // dense small sizes
    default: return 256 * (1 + rng() % (uint64_t{1} << 16));       // anything up to 16 MiB
    }
}

// Order and the reuse lookups agree with the linear scan at every step.
void run_sequence(uint64_t seed, size_t window, size_t pool, size_t ops) {
    std::mt19937_64 rng(seed);
    Lru lru(window);
    std::vector<std::unique_ptr<Entry>> entries;
    for (size_t i = 0; i < pool; ++i) {
        entries.push_back(std::make_unique<Entry>());
    }
    std::vector<Entry*> live;
    uint64_t present = 10;
    size_t found_both = 0, queries = 0;
    size_t expected_ded_count = 0;
    uint64_t expected_ded_bytes = 0;
    for (size_t op = 0; op < ops; ++op) {
        const unsigned kind = static_cast<unsigned>(rng() % 100);
        // Binds may carry a present read before the lock (up to two behind).
        const uint64_t stale = rng() % 8 == 0 ? std::min<uint64_t>(present, rng() % 3) : 0;
        if (kind < 3) {
            ++present;
        } else if (kind < 30) {
            Entry* e = entries[rng() % pool].get();
            if (!e->live) {
                const uint64_t cap = random_capacity(rng);
                const bool ded = rng() % 4 == 0;
                lru.push_back(&e->node, e, present - stale, cap, ded);
                e->live = true;
                e->in_frame = (rng() % 5 == 0);
                live.push_back(e);
                if (ded) {
                    ++expected_ded_count;
                    expected_ded_bytes += cap;
                }
            }
        } else if (kind < 70 && !live.empty()) {
            lru.touch(&live[rng() % live.size()]->node, present - stale);
        } else if (kind < 80 && !live.empty()) {
            const size_t i = rng() % live.size();
            Entry* e = rng() % 2 == 0 ? live[i] : lru.front()->entry;  // anywhere, or the eviction victim
            if (e->node.dedicated) {
                --expected_ded_count;
                expected_ded_bytes -= e->node.slot_capacity;
            }
            lru.erase(&e->node);
            e->live = false;
            live.erase(std::find(live.begin(), live.end(), e));
        } else {
            const uint64_t need = 256 * (1 + rng() % (rng() % 2 == 0 ? 64 : (uint64_t{1} << 16)));
            const bool dedicated = rng() % 4 == 0;
            const bool forced = rng() % 8 == 0;
            const uint64_t reuse_after = 1 + rng() % 4;
            uint64_t max_cap = 0;
            switch (rng() % 5) {
                case 0: max_cap = 0; break;
                case 1: max_cap = playgta6::gpu::d3d12_guest::max_reuse_capacity(need); break;
                case 2: max_cap = need; break;
                case 3: max_cap = need + 256 * (rng() % 32); break;
                default: max_cap = need > 256 ? need - 256 : 0; break;  // max_cap < need edge case
            }
            size_t steps_linear = 0, steps_indexed = 0;
            const Lru::Node* a =
                lru.find_reuse_linear(present, forced, need, dedicated, reuse_after, &steps_linear, max_cap);
            const Lru::Node* b =
                lru.find_reuse(present, forced, need, dedicated, reuse_after, &steps_indexed, max_cap);
            CHECK(a == b);
            if (a != b) {
                std::fprintf(stderr, "  seed %llu op %zu: linear %p indexed %p\n",
                             static_cast<unsigned long long>(seed), op, static_cast<const void*>(a),
                             static_cast<const void*>(b));
                return;
            }
            ++queries;
            found_both += a != nullptr ? 1 : 0;
        }
        CHECK(lru.size() == live.size());
        CHECK(lru.dedicated_size() == expected_ded_count);
        CHECK(lru.dedicated_bytes() == expected_ded_bytes);
        if (op % 128 == 0) {
            // Dedicated-only list matches the global LRU filtered to dedicated nodes.
            const Lru::Node* dn = lru.dedicated_front();
            size_t seen_ded = 0;
            for (const Lru::Node* gn = lru.front(); gn != nullptr; gn = Lru::next(gn)) {
                if (gn->dedicated) {
                    CHECK(dn == gn);
                    dn = dn != nullptr ? Lru::dedicated_next(dn) : nullptr;
                    ++seen_ded;
                }
            }
            CHECK(dn == nullptr && seen_ded == expected_ded_count);

            // Differential check of select_cold_dedicated against a global-list reference scan.
            const uint64_t cold_frames = 1 + (rng() % 8);
            const uint64_t soft = expected_ded_bytes / 2;
            const uint64_t target = expected_ded_bytes / 4;
            constexpr size_t kCap = 8;
            std::array<Lru::Node*, kCap> got{};
            const size_t n_got = lru.select_cold_dedicated(
                present, cold_frames, soft, target, got.data(), got.size(),
                [](const Lru::Node& n) { return !n.entry->in_frame; });
            std::vector<const Lru::Node*> ref;
            if (expected_ded_bytes > soft && present >= cold_frames) {
                const uint64_t cutoff = present - cold_frames;
                uint64_t proj = expected_ded_bytes;
                size_t scanned = 0;
                for (const Lru::Node* gn = lru.front();
                     gn != nullptr && ref.size() < kCap && scanned < kCap * 4 && proj > target;
                     gn = Lru::next(gn)) {
                    if (!gn->dedicated) {
                        continue;
                    }
                    ++scanned;
                    if (gn->last_used_present > cutoff) {
                        break;
                    }
                    if (gn->entry->in_frame) {
                        continue;
                    }
                    ref.push_back(gn);
                    proj -= std::min(proj, gn->slot_capacity);
                }
            }
            CHECK(n_got == ref.size());
            for (size_t i = 0; i < std::min(n_got, ref.size()); ++i) {
                CHECK(got[i] == ref[i]);
            }
        }
    }
    // Both outcomes were exercised.
    CHECK(queries > 0 && found_both > 0 && found_both < queries);
}

void test_random_sequences() {
    for (uint64_t seed = 1; seed <= 40; ++seed) {
        run_sequence(seed, 8, 32, 4000);       // window smaller than the population
        run_sequence(seed + 1000, 64, 48, 4000);  // window larger than the population
        run_sequence(seed + 2000, 128, 1024, 20000);
    }
}

void test_window_and_settled_stop() {
    Lru lru(2);
    Entry e[4];
    lru.push_back(&e[0].node, &e[0], 1, 256, false);   // too small
    lru.push_back(&e[1].node, &e[1], 1, 256, false);   // too small
    lru.push_back(&e[2].node, &e[2], 1, 4096, false);  // rank 2: outside a window of 2
    CHECK(lru.find_reuse(10, false, 1024, false, 3, nullptr) == nullptr);
    lru.touch(&e[0].node, 1);  // e[2] moves into the window
    CHECK(lru.find_reuse(10, false, 1024, false, 3, nullptr) == &e[2].node);
    // A recently bound node ahead of the candidate stops the walk.
    lru.erase(&e[0].node);
    lru.touch(&e[2].node, 9);
    lru.push_back(&e[3].node, &e[3], 1, 8192, false);
    CHECK(lru.find_reuse(10, false, 1024, false, 3, nullptr) == nullptr);   // e[1], e[2] (busy) | e[3]
    CHECK(lru.find_reuse(10, true, 1024, false, 3, nullptr) == &e[2].node);  // forced: no settle stop
    CHECK(lru.find_reuse(12, false, 1024, false, 3, nullptr) == &e[2].node);
    lru.clear();
    CHECK(lru.empty() && lru.front() == nullptr);
}

void test_same_present_and_tail_touch_edge_cases() {
    for (size_t win : {size_t{0}, size_t{1}, size_t{2}, size_t{3}}) {
        Lru lru(win);
        Entry e[4];
        lru.push_back(&e[0].node, &e[0], 5, 256, false);
        lru.push_back(&e[1].node, &e[1], 5, 512, false);
        lru.push_back(&e[2].node, &e[2], 5, 1024, false);
        lru.push_back(&e[3].node, &e[3], 6, 2048, false);

        auto verify_all = [&](uint64_t now) {
            for (uint64_t need : {uint64_t{256}, uint64_t{512}, uint64_t{1024}, uint64_t{2048}}) {
                for (bool forced : {false, true}) {
                    CHECK(lru.find_reuse(now, forced, need, false, 2, nullptr) ==
                          lru.find_reuse_linear(now, forced, need, false, 2, nullptr));
                }
            }
        };

        verify_all(8);
        // Same-present tail no-op.
        lru.touch(&e[3].node, 6);
        verify_all(8);
        // Cross-present tail update (single-node present group transitions cleanly).
        lru.touch(&e[3].node, 7);
        verify_all(8);
        verify_all(9);
        // Same-present head/middle/boundary touches stay in existing present group.
        lru.touch(&e[0].node, 5);
        verify_all(8);
        lru.touch(&e[1].node, 5);
        verify_all(8);
        lru.touch(&e[2].node, 5);
        verify_all(8);
        // Same-present single-node group touch on e[3] after moving others ahead.
        lru.touch(&e[3].node, 7);
        verify_all(9);
    }
}

void test_cold_dedicated_reclamation_policy() {
    constexpr uint64_t kMiB = uint64_t{1u} << 20;
    constexpr uint64_t kSoftBudget = 128u * kMiB;
    constexpr uint64_t kTargetBudget = 96u * kMiB;
    constexpr uint64_t kColdFrames = 60;
    constexpr size_t kMaxVictims = 16;

    Lru lru(1024);
    std::vector<std::unique_ptr<Entry>> shared;
    std::vector<std::unique_ptr<Entry>> dedicated;

    // 2,000 cold shared entries ahead of dedicated entries: must never be evicted or counted in dedicated_bytes().
    for (size_t i = 0; i < 2000; ++i) {
        shared.push_back(std::make_unique<Entry>());
        lru.push_back(&shared.back()->node, shared.back().get(), 0, 256u << 10, /*dedicated=*/false);
    }
    CHECK(lru.dedicated_size() == 0);
    CHECK(lru.dedicated_bytes() == 0);
    CHECK(lru.dedicated_front() == nullptr);

    // 40 dedicated entries x 4 MiB = 160 MiB at present 0..39.
    for (size_t i = 0; i < 40; ++i) {
        dedicated.push_back(std::make_unique<Entry>());
        lru.push_back(&dedicated.back()->node, dedicated.back().get(), i, 4u * kMiB, /*dedicated=*/true);
    }
    CHECK(lru.dedicated_size() == 40);
    CHECK(lru.dedicated_bytes() == 160u * kMiB);

    std::array<Lru::Node*, kMaxVictims> victims{};
    size_t predicate_calls = 0;
    auto can_evict = [&](const Lru::Node& n) {
        ++predicate_calls;
        return !n.entry->in_frame;
    };

    // Before kColdFrames: O(1) no-op, never invokes can_evict.
    CHECK(lru.select_cold_dedicated(59, kColdFrames, kSoftBudget, kTargetBudget, victims.data(), victims.size(),
                                    can_evict) == 0);
    CHECK(predicate_calls == 0);

    // Under/at soft budget: O(1) no-op, never invokes can_evict.
    CHECK(lru.select_cold_dedicated(200, kColdFrames, 160u * kMiB, kTargetBudget, victims.data(), victims.size(),
                                    can_evict) == 0);
    CHECK(predicate_calls == 0);

    // At present 63: entries 0..3 are cold (last_used_present <= 3), entry 4 is warm (4 > 3).
    // Pin entry 1 as in-frame; expect [0, 2, 3] and stop at warm entry 4.
    dedicated[1]->in_frame = true;
    const size_t n1 = lru.select_cold_dedicated(63, kColdFrames, kSoftBudget, kTargetBudget, victims.data(),
                                                victims.size(), can_evict);
    CHECK(n1 == 3);
    CHECK(victims[0] == &dedicated[0]->node);
    CHECK(victims[1] == &dedicated[2]->node);
    CHECK(victims[2] == &dedicated[3]->node);
    for (size_t i = 0; i < n1; ++i) {
        lru.erase(victims[i]);
    }
    CHECK(lru.dedicated_size() == 37);
    CHECK(lru.dedicated_bytes() == 148u * kMiB);

    // Touch dedicated[4] at present 120: moves it to the back of dedicated list so it becomes warm.
    dedicated[1]->in_frame = false;
    lru.touch(&dedicated[4]->node, 120);
    CHECK(lru.dedicated_front() == &dedicated[1]->node);

    // At present 120: entries 1 and 5..39 are cold (last_used_present <= 60).
    // 148 MiB -> 96 MiB requires evicting 13 entries x 4 MiB = 52 MiB (< kMaxVictims = 16).
    const size_t n2 = lru.select_cold_dedicated(120, kColdFrames, kSoftBudget, kTargetBudget, victims.data(),
                                                victims.size(), can_evict);
    CHECK(n2 == 13);
    CHECK(victims[0] == &dedicated[1]->node);
    CHECK(victims[1] == &dedicated[5]->node);
    CHECK(victims[12] == &dedicated[16]->node);
    for (size_t i = 0; i < n2; ++i) {
        lru.erase(victims[i]);
    }
    CHECK(lru.dedicated_size() == 24);
    CHECK(lru.dedicated_bytes() == 96u * kMiB);
    // Shared entries untouched.
    CHECK(lru.size() == 2000 + 24);

    // Hysteresis: now at 96 MiB (<= 128 MiB soft budget), calling again does nothing.
    predicate_calls = 0;
    CHECK(lru.select_cold_dedicated(120, kColdFrames, kSoftBudget, kTargetBudget, victims.data(), victims.size(),
                                    can_evict) == 0);
    CHECK(predicate_calls == 0);

    // Per-present victim cap: add 20 cold 4 MiB dedicated entries -> 176 MiB (> 128 MiB).
    // Need 80 MiB to hit 96 MiB (20 x 4 MiB entries), so the cap of 16 stops at exactly 16.
    for (size_t i = 0; i < 20; ++i) {
        dedicated.push_back(std::make_unique<Entry>());
        lru.push_back(&dedicated.back()->node, dedicated.back().get(), 121, 4u * kMiB, /*dedicated=*/true);
    }
    CHECK(lru.dedicated_bytes() == 176u * kMiB);
    const size_t n3 = lru.select_cold_dedicated(200, kColdFrames, kSoftBudget, kTargetBudget, victims.data(),
                                                victims.size(), can_evict);
    CHECK(n3 == kMaxVictims);

    // max_scan bound: pinning every live dedicated node still bounds predicate invocations to max_scan.
    for (auto& e : dedicated) {
        e->in_frame = true;
    }
    predicate_calls = 0;
    CHECK(lru.select_cold_dedicated(200, kColdFrames, kSoftBudget, kTargetBudget, victims.data(), victims.size(),
                                    can_evict, /*max_scan=*/12) == 0);
    CHECK(predicate_calls == 12);

    // clear() resets dedicated tracking completely.
    lru.clear();
    CHECK(lru.empty());
    CHECK(lru.dedicated_size() == 0);
    CHECK(lru.dedicated_bytes() == 0);
    CHECK(lru.dedicated_front() == nullptr);
}

void test_max_reuse_capacity_and_oversize_cap() {
    using playgta6::gpu::d3d12_guest::max_reuse_capacity;
    constexpr uint64_t k4K = uint64_t{4u} << 10;
    constexpr uint64_t k64K = uint64_t{64u} << 10;
    constexpr uint64_t k1M = uint64_t{1u} << 20;
    constexpr uint64_t k4M = uint64_t{4u} << 20;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();

    // max_reuse_capacity formula + overflow saturation.
    CHECK(max_reuse_capacity(k4K) == k4K + k64K);
    CHECK(max_reuse_capacity(k64K) == k64K * 2u);
    CHECK(max_reuse_capacity(k1M) == k1M * 2u);
    CHECK(max_reuse_capacity(kMax) == kMax);
    CHECK(max_reuse_capacity((kMax / 2u) + 1u) == kMax);
    CHECK(max_reuse_capacity(kMax - 1024u) == kMax);

    // 4 KiB request must NOT steal a settled 4 MiB slot when bounded by max_reuse_capacity(4 KiB),
    // MUST reuse a settled 64 KiB slot, and max_capacity == 0 retains legacy unbounded reuse.
    Lru lru(64);
    Entry big4m{}, med64k{}, exact4k{};
    lru.push_back(&big4m.node, &big4m, 1, k4M, /*dedicated=*/true);
    CHECK(lru.find_reuse(10, false, k4K, true, 3, nullptr, max_reuse_capacity(k4K)) == nullptr);
    CHECK(lru.find_reuse_linear(10, false, k4K, true, 3, nullptr, max_reuse_capacity(k4K)) == nullptr);
    CHECK(lru.find_reuse(10, false, k4K, true, 3, nullptr, 0) == &big4m.node);
    CHECK(lru.find_reuse(10, false, k4K, true, 3, nullptr) == &big4m.node);  // default arg = 0

    // Add a 64 KiB slot behind the 4 MiB slot: bounded lookup skips 4 MiB and picks 64 KiB.
    lru.push_back(&med64k.node, &med64k, 1, k64K, /*dedicated=*/true);
    CHECK(lru.find_reuse(10, false, k4K, true, 3, nullptr, max_reuse_capacity(k4K)) == &med64k.node);
    CHECK(lru.find_reuse_linear(10, false, k4K, true, 3, nullptr, max_reuse_capacity(k4K)) == &med64k.node);

    // Same-bucket boundary check: max_capacity == need only matches exact capacity; max_capacity < need returns null.
    lru.push_back(&exact4k.node, &exact4k, 1, k4K, /*dedicated=*/true);
    CHECK(lru.find_reuse(10, false, k4K, true, 3, nullptr, k4K) == &exact4k.node);
    CHECK(lru.find_reuse(10, false, k4K, true, 3, nullptr, k4K - 1u) == nullptr);
}

}  // namespace

int main() {
    test_window_and_settled_stop();
    test_same_present_and_tail_touch_edge_cases();
    test_cold_dedicated_reclamation_policy();
    test_max_reuse_capacity_and_oversize_cap();
    test_random_sequences();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("storage reuse lru: ok\n");
    return 0;
}
