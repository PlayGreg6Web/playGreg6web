#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/d3d12_guest_resources.h"
#include "gpu/small_texture_pool.h"
#include "gpu/texture_budget.h"
#include "guest/com_bridge.h"
#include "os/os_shim.h"
#include "os/vmem.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_texture_budget.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
using namespace playgta6::gpu;

void test_cap_floor() {
    CHECK(cap_floor_for(4096, 4096, 13, 0) == 0);      // no cap
    CHECK(cap_floor_for(4096, 2048, 13, 1024) == 2);   // 4096 -> 1024 drops two levels
    CHECK(cap_floor_for(4096, 4096, 13, 256) == 4);
    CHECK(cap_floor_for(512, 512, 10, 1024) == 0);     // already fits
    CHECK(cap_floor_for(300, 100, 9, 256) == 1);       // the larger side decides
    CHECK(cap_floor_for(4096, 4096, 2, 256) == 1);     // never drops the last level
    CHECK(cap_floor_for(4096, 4096, 1, 256) == 0);
}

void test_chain_bytes() {
    // BC1 (4x4 blocks, 8 B): 256x256 mip 0 = 64*64*8, mip 1 = 32*32*8, ...
    CHECK(texture_chain_bytes(256, 256, 1, 1, 4, 4, 8) == 64u * 64u * 8u);
    CHECK(texture_chain_bytes(256, 256, 1, 2, 4, 4, 8, 1) == 32u * 32u * 8u);
    CHECK(texture_chain_bytes(8, 8, 1, 4, 0, 4, 8) == 0);
}

void test_pressure_tiers() {
    constexpr uint64_t b = 1000;
    CHECK(cap_for_pressure(0, 0, 0) == 0);              // no budget, no base cap
    CHECK(cap_for_pressure(999, 0, 1024) == 1024);      // base cap only
    CHECK(cap_for_pressure(690, b, 0) == 0);            // below 70 percent
    CHECK(cap_for_pressure(700, b, 0) == kTextureCapMedium);
    CHECK(cap_for_pressure(840, b, 0) == kTextureCapMedium);
    CHECK(cap_for_pressure(850, b, 0) == kTextureCapHigh);
    CHECK(cap_for_pressure(700, b, 256) == 256);        // the tighter of base and tier wins
    CHECK(cap_for_pressure(850, b, 512) == kTextureCapHigh);
    CHECK(cap_for_pressure(100, b, 1024) == 1024);
    CHECK(cap_for_pressure(UINT64_MAX / 10 * 8, UINT64_MAX, 0) == kTextureCapMedium);  // no overflow
}

void test_tracker() {
    TextureBudget t;
    t.set_budget_bytes(1000);
    t.set_pressure_mip_cap_enabled(true);
    CHECK(t.current_cap() == 0);
    t.note_created(720);
    CHECK(t.current_cap() == kTextureCapMedium);
    t.note_created(200);
    CHECK(t.current_cap() == kTextureCapHigh);
    CHECK(t.stats().used_bytes == 920 && t.stats().peak_used_bytes == 920);
    t.note_destroyed(500);  // memory frees: the cap loosens
    CHECK(t.current_cap() == 0);
    CHECK(t.stats().cap_changes == 3 && t.stats().peak_used_bytes == 920);
    t.note_destroyed(100000);  // over-release clamps at zero
    CHECK(t.stats().used_bytes == 0);
    t.note_capped(2, 4096);
    t.note_capped(1, 100);
    t.note_restored();
    const TextureBudgetStats s = t.stats();
    CHECK(s.textures_capped == 2 && s.mips_dropped == 3 && s.bytes_not_uploaded == 4196 && s.textures_restored == 1);
    t.set_base_cap(1024);
    CHECK(t.current_cap() == 1024 && t.stats().base_cap == 1024);
    t.reset();
    CHECK(t.stats().cap_changes == 0 && t.stats().budget_bytes == 0);
}

void test_host_realloc() {
    TextureBudget t;
    t.set_budget_bytes(1000);
    t.set_pressure_mip_cap_enabled(true);
    t.note_created(900);  // 90%: cap 256
    CHECK(t.current_cap() == kTextureCapHigh);
    // A 1024x1024 BC1-like texture (4x4 blocks of 8 bytes): shrinking it by 2 levels saves its top two.
    const uint64_t full = texture_chain_bytes(1024, 1024, 1, 11, 4, 4, 8);
    const uint64_t capped = texture_chain_bytes(1024, 1024, 1, 11, 4, 4, 8, 2);
    CHECK(full - capped == texture_chain_bytes(1024, 1024, 1, 2, 4, 4, 8));
    // The capped host texture has the chain of a 256x256 texture with 9 levels.
    CHECK(capped == texture_chain_bytes(256, 256, 1, 9, 4, 4, 8));
    t.note_host_realloc(static_cast<int64_t>(300));
    CHECK(t.stats().used_bytes == 600 && t.stats().host_bytes_saved == 300 && t.stats().host_reallocs == 1);
    CHECK(t.stats().peak_used_bytes == 900);
    CHECK(t.current_cap() == 0);
    // Restore hysteresis: growing back by 300 would return to 90%, so it does not fit a 0-level floor.
    CHECK(!t.restore_fits(1024, 1024, 11, 0, 300));
    CHECK(t.cap_with_extra(300) == kTextureCapHigh);
    CHECK(t.restore_fits(1024, 1024, 11, 0, 50));  // 65% stays below the medium tier
    CHECK(t.restore_fits(1024, 1024, 11, 2, 300));  // the capped size itself is allowed
    t.note_host_realloc(-300);  // restored
    CHECK(t.stats().used_bytes == 900 && t.stats().host_bytes_saved == 0 && t.stats().host_reallocs == 2);
    // A shrunk texture destroyed: released bytes are counted back, then its full size leaves.
    t.note_host_realloc(300);
    t.note_shrunk_released(300);
    t.note_destroyed(300 + 0);
    CHECK(t.stats().used_bytes == 600 && t.stats().host_bytes_saved == 0);
    t.reset();
    CHECK(t.stats().host_reallocs == 0 && t.stats().host_bytes_saved == 0);
}

void test_3d_and_array_chain_bytes() {
    // 2D cubemap (6 constant array layers) vs 3D volume (depth halves per mip):
    const uint64_t face = texture_chain_bytes(256, 256, 1, 9, 4, 4, 16, 0, 1);
    const uint64_t cube = texture_chain_bytes(256, 256, 1, 9, 4, 4, 16, 0, 6);
    CHECK(cube == face * 6u);
    const uint64_t vol = texture_chain_bytes(32, 32, 32, 6, 1, 1, 4, 0, 1);
    const uint64_t expected_vol = (32u * 32u * 32u + 16u * 16u * 16u + 8u * 8u * 8u +
                                   4u * 4u * 4u + 2u * 2u * 2u + 1u) * 4u;
    CHECK(vol == expected_vol);
    CHECK(texture_chain_bytes(32, 32, 1, 4, 1, 1, 4, 0, 0) == 0u);
    CHECK(cap_floor_for_3d(128, 128, 512, 10, 256) == 1u);  // depth decides
    CHECK(cap_floor_for_3d(128, 128, 128, 8, 256) == 0u);
}

void test_pressure_tiers_and_reclaim_targets() {
    constexpr uint64_t b = 1000;
    CHECK(pressure_tier_for(0, 0) == BudgetPressureTier::Normal);
    CHECK(pressure_tier_for(699, b) == BudgetPressureTier::Normal);
    CHECK(pressure_tier_for(700, b) == BudgetPressureTier::Medium);
    CHECK(pressure_tier_for(799, b) == BudgetPressureTier::Medium);
    CHECK(pressure_tier_for(800, b) == BudgetPressureTier::Reclaim);
    CHECK(pressure_tier_for(849, b) == BudgetPressureTier::Reclaim);
    CHECK(pressure_tier_for(850, b) == BudgetPressureTier::High);
    CHECK(pressure_tier_for(919, b) == BudgetPressureTier::High);
    CHECK(pressure_tier_for(920, b) == BudgetPressureTier::Critical);

    // Reclaim target with hysteresis:
    CHECK(reclaim_target_bytes(790, b, /*reclaim_active=*/false) == 0u);
    CHECK(reclaim_target_bytes(800, b, /*reclaim_active=*/false) == 120u);  // 800 - 680
    // While reclaim_active is latched, usage between 68% and 80% still reclaims down to 68%.
    CHECK(reclaim_target_bytes(750, b, /*reclaim_active=*/true) == 70u);    // 750 - 680
    CHECK(reclaim_target_bytes(680, b, /*reclaim_active=*/true) == 0u);
    CHECK(reclaim_target_bytes(600, b, /*reclaim_active=*/true) == 0u);
    // Incoming allocation lookahead triggers reclamation before exceeding 80%.
    CHECK(reclaim_target_bytes(750, b, /*reclaim_active=*/false, /*incoming=*/60) == 130u);  // 810 - 680
    CHECK(reclaim_target_bytes(UINT64_MAX - 10, UINT64_MAX, false, 100) > 0u);
}

void test_lru_ordering_pinning_and_age_protection() {
    TextureBudget t;
    t.set_budget_bytes(1000);

    // Register 4 textures at frame 1 (ids 1..4, 200B each = 800B -> 80% Reclaim tier).
    // Pin id 1 (back buffer), mark id 2 non-evictable, leave ids 3 and 4 evictable.
    t.register_texture(1, 200, /*frame=*/1, /*pinned=*/true, /*evictable=*/true);
    t.register_texture(2, 200, /*frame=*/1, /*pinned=*/false, /*evictable=*/false);
    t.register_texture(3, 200, /*frame=*/1, /*pinned=*/false, /*evictable=*/true);
    t.register_texture(4, 200, /*frame=*/1, /*pinned=*/false, /*evictable=*/true);
    t.note_created(800);

    TextureBudgetStats s = t.stats();
    CHECK(s.lru_tracked_textures == 4u && s.lru_tracked_bytes == 800u && s.lru_pinned_textures == 1u);
    CHECK(s.pressure_tier == static_cast<uint8_t>(BudgetPressureTier::Reclaim));

    // Touch id 3 at frame 2 so LRU order of evictable entries is [4 (older), 3 (newer)].
    t.touch_texture(3, /*frame=*/2);

    // At frame 2 with default min_age_frames = 2: id 4 has age 1 (< 2) and id 3 has age 0 -> both protected!
    auto cands_f2 = t.select_eviction_candidates(/*current_frame=*/2);
    CHECK(cands_f2.empty());
    CHECK(t.is_reclaim_active());

    // At frame 3 with min_age_frames = 2: id 4 has age 2 (eligible!), id 3 has age 1 (protected),
    // id 1 pinned, id 2 non-evictable -> only id 4 selected!
    auto cands_f3 = t.select_eviction_candidates(/*current_frame=*/3);
    CHECK(cands_f3.size() == 1u && cands_f3[0].resource_id == 4u && cands_f3[0].bytes == 200u);

    // Push into Critical tier (>= 92%): the working set stays protected below the hard ceiling, so
    // id 3 (age 1, previous frame) is kept and only id 4 is selected (#2419 thrash fix).
    t.register_texture(5, 150, /*frame=*/3, /*pinned=*/false, /*evictable=*/true);
    t.note_created(150);  // 950 / 1000 = 95% Critical
    CHECK(t.current_pressure_tier() == BudgetPressureTier::Critical);
    CHECK(!t.over_hard_ceiling());
    auto cands_crit = t.select_eviction_candidates(/*current_frame=*/3, /*target_bytes=*/0, 64, 2);
    CHECK(cands_crit.size() == 1u && cands_crit[0].resource_id == 4u);

    // Over the hard ceiling (200%) the protection shrinks to the current frame: id 3 becomes eligible,
    // while current-frame ids 5 and 6 and pinned id 1 remain protected.
    t.register_texture(6, 1100, /*frame=*/3, /*pinned=*/false, /*evictable=*/true);
    t.note_created(1100);  // 2050 / 1000
    CHECK(t.over_hard_ceiling());
    auto cands_ceiling = t.select_eviction_candidates(/*current_frame=*/3, /*target_bytes=*/0, 64, 2);
    CHECK(cands_ceiling.size() == 2u);
    CHECK(cands_ceiling[0].resource_id == 4u);
    CHECK(cands_ceiling[1].resource_id == 3u);
    t.unregister_texture(6);
    t.note_destroyed(1100);

    // Complete evictions and verify hysteresis clears once usage drops below 680B.
    t.note_destroyed(200);
    t.note_lru_evicted(4, 200);
    CHECK(t.is_reclaim_active());  // 750 > 680 -> hysteresis stays latched!
    CHECK(t.bytes_to_reclaim() == 70u);

    t.note_destroyed(200);
    t.note_lru_evicted(3, 200);
    CHECK(!t.is_reclaim_active());  // 550 <= 680 -> hysteresis cleared!
    CHECK(t.bytes_to_reclaim() == 0u);

    s = t.stats();
    CHECK(s.lru_tracked_textures == 3u && s.lru_tracked_bytes == 550u);
    CHECK(s.lru_evictions == 2u && s.lru_bytes_reclaimed == 400u);

    // Dynamic pin / unpin and byte size update.
    t.set_texture_pinned(5, true);
    CHECK(t.stats().lru_pinned_textures == 2u);
    t.update_texture_bytes(5, 100);
    CHECK(t.stats().lru_tracked_bytes == 500u);
    t.set_texture_pinned(5, false);
    CHECK(t.stats().lru_pinned_textures == 1u);
    t.unregister_texture(5);
    CHECK(t.stats().lru_tracked_textures == 2u && t.stats().lru_tracked_bytes == 400u);

    t.reset();
    s = t.stats();
    CHECK(s.lru_tracked_textures == 0u && s.lru_tracked_bytes == 0u && s.lru_evictions == 0u &&
          s.lru_bytes_reclaimed == 0u && s.lru_pinned_textures == 0u && !s.reclaim_active);
}

void test_working_set_over_budget_is_kept_not_thrashed() {
    // dtr1x (#2419): pinned + non-evictable textures alone exceed the budget, so the use sits in the
    // Critical tier for good. A frame binds the same evictable textures every frame; none of them
    // may be evicted (and re-created next frame) while the use is under the hard ceiling.
    TextureBudget t;
    t.set_budget_bytes(1000);
    t.register_texture(1, 700, 0, /*pinned=*/true, /*evictable=*/false);
    t.register_texture(2, 200, 0, /*pinned=*/false, /*evictable=*/false);
    for (uint32_t id = 10; id < 14; ++id) {
        t.register_texture(id, 100, 1, /*pinned=*/false, /*evictable=*/true);
    }
    t.note_created(1300);  // 130%: Critical, under the 200% hard ceiling
    CHECK(t.current_pressure_tier() == BudgetPressureTier::Critical && !t.over_hard_ceiling());

    uint64_t evicted = 0;
    for (uint64_t frame = 2; frame < 50; ++frame) {
        for (uint32_t id = 10; id < 14; ++id) {
            t.touch_texture(id, frame);
        }
        const uint64_t goal = t.bytes_to_reclaim(0);
        CHECK(goal != 0u);
        evicted += t.select_eviction_candidates(frame, goal).size();
    }
    CHECK(evicted == 0u);

    // A texture not bound for two frames is cold and still reclaimed.
    t.register_texture(20, 100, 1, /*pinned=*/false, /*evictable=*/true);
    t.note_created(100);
    const auto cold = t.select_eviction_candidates(50, t.bytes_to_reclaim(0));
    CHECK(cold.size() == 1u && cold[0].resource_id == 20u);

    // Exhausted latch: a reclaim that found nothing is skipped for the same frame until the use grows
    // by kTextureReclaimRetryBytes (or reaches the hard ceiling); a new frame retries.
    TextureBudget big;
    big.set_budget_bytes(1000ull << 20);
    big.register_texture(1, 1300ull << 20, 0, /*pinned=*/true, /*evictable=*/false);
    big.note_created(1300ull << 20);
    CHECK(!big.reclaim_exhausted(5));
    big.note_reclaim_exhausted(5);
    CHECK(big.reclaim_exhausted(5));
    CHECK(big.reclaim_exhausted(5, kTextureReclaimRetryBytes - 1));
    CHECK(!big.reclaim_exhausted(5, kTextureReclaimRetryBytes));
    CHECK(!big.reclaim_exhausted(6));
    CHECK(!big.reclaim_exhausted(5, 700ull << 20));  // 2000 MiB: at the hard ceiling
    big.reset();
    CHECK(!big.reclaim_exhausted(5));

    // A latch noted over the hard ceiling holds there as well (#2419): with the working set at the
    // ceiling, every texture create walked the whole LRU under the device lock. It still retries on a
    // new frame or after kTextureReclaimRetryBytes of growth.
    TextureBudget over;
    over.set_budget_bytes(1000ull << 20);
    over.register_texture(1, 2100ull << 20, 0, /*pinned=*/true, /*evictable=*/false);
    over.note_created(2100ull << 20);
    CHECK(over.over_hard_ceiling());
    CHECK(!over.reclaim_exhausted(5));
    over.note_reclaim_exhausted(5);
    CHECK(over.reclaim_exhausted(5));
    CHECK(over.reclaim_exhausted(5, kTextureReclaimRetryBytes - 1));
    CHECK(!over.reclaim_exhausted(5, kTextureReclaimRetryBytes));
    CHECK(!over.reclaim_exhausted(6));
    // Past kTextureLatchCeilingPercent of the budget the latch retries after the smaller
    // kTextureLatchCeilingRetryBytes step, but still holds: re-walking per create held the device lock
    // most of the time at 289% of the budget (#2419).
    TextureBudget top;
    top.set_budget_bytes(1000ull << 20);
    top.register_texture(1, 2480ull << 20, 0, /*pinned=*/true, /*evictable=*/false);
    top.note_created(2480ull << 20);
    top.note_reclaim_exhausted(5);
    CHECK(top.reclaim_exhausted(5));
    CHECK(top.reclaim_exhausted(5, (20ull << 20) - 1));
    CHECK(!top.reclaim_exhausted(5, 20ull << 20));  // 2500 MiB: the smaller step is already past
    CHECK(!top.reclaim_exhausted(6));
    TextureBudget past;
    past.set_budget_bytes(1000ull << 20);
    past.register_texture(1, 2890ull << 20, 0, /*pinned=*/true, /*evictable=*/false);
    past.note_created(2890ull << 20);
    CHECK(!past.reclaim_exhausted(5));
    past.note_reclaim_exhausted(5);
    CHECK(past.reclaim_exhausted(5));
    CHECK(past.reclaim_exhausted(5, kTextureLatchCeilingRetryBytes - 1));
    CHECK(!past.reclaim_exhausted(5, kTextureLatchCeilingRetryBytes));
    CHECK(!past.reclaim_exhausted(6));
}

void test_streaming_gigabytes_hysteresis_and_concurrency() {
    // Simulate streaming 4 GiB of 3D open-world textures within a 512 MiB Chrome VRAM budget
    // across 120 frames, verifying usage stays bounded without thrashing active-frame textures.
    TextureBudget t;
    constexpr uint64_t kBudget = 512ull << 20;
    constexpr uint64_t kTexSize = 16ull << 20;  // 16 MiB per streamed 3D/BC7 texture
    t.set_budget_bytes(kBudget);
    // Keep 2 pinned render targets (32 MiB).
    t.register_texture(1, 16ull << 20, 0, /*pinned=*/true, /*evictable=*/false);
    t.register_texture(2, 16ull << 20, 0, /*pinned=*/true, /*evictable=*/false);
    t.note_created(32ull << 20);

    uint32_t next_id = 100;
    for (uint64_t frame = 1; frame <= 120; ++frame) {
        // Stream 2 new 16 MiB textures per frame (3.84 GiB total streamed).
        for (int k = 0; k < 2; ++k) {
            const uint64_t goal = t.bytes_to_reclaim(kTexSize);
            if (goal > 0) {
                for (const auto& c : t.select_eviction_candidates(frame, goal)) {
                    t.note_destroyed(c.bytes);
                    t.note_lru_evicted(c.resource_id, c.bytes);
                }
            }
            const uint32_t id = next_id++;
            t.register_texture(id, kTexSize, frame, /*pinned=*/false, /*evictable=*/true);
            t.note_created(kTexSize);
        }
        // Usage must stay well below the 512 MiB hard ceiling.
        CHECK(t.stats().used_bytes <= kBudget);
    }
    const TextureBudgetStats st = t.stats();
    CHECK(st.lru_evictions >= 200u);
    CHECK(st.lru_bytes_reclaimed >= (3ull << 30));
    CHECK(st.lru_pinned_textures == 2u);

    // Multi-threaded stress test: concurrent register, touch, select, unregister, stats.
    t.reset();
    t.set_budget_bytes(64ull << 20);
    std::vector<std::thread> workers;
    for (uint32_t w = 0; w < 4; ++w) {
        workers.emplace_back([&, w] {
            const uint32_t base = 10000u + w * 200u;
            for (uint32_t i = 0; i < 100u; ++i) {
                t.register_texture(base + i, 64u << 10, i, (i % 16u) == 0u, true);
                t.touch_texture(base + (i / 2u), i + 1u);
                if ((i % 10u) == 0u) {
                    (void)t.select_eviction_candidates(i + 5u, 128u << 10, 8u, 2u);
                    (void)t.stats();
                }
            }
            for (uint32_t i = 0; i < 100u; ++i) {
                t.unregister_texture(base + i);
            }
        });
    }
    for (auto& th : workers) {
        th.join();
    }
    CHECK(t.stats().lru_tracked_textures == 0u && t.stats().lru_tracked_bytes == 0u &&
          t.stats().lru_pinned_textures == 0u);
}

void test_pending_textures_stay_out_of_host_use() {
    // Lazily created guest textures (G66): registered with their create packet still held, they are
    // counted but leave the host use, the cap and reclamation alone until their host texture exists.
    TextureBudget t;
    t.set_budget_bytes(1000);
    t.register_texture(1, 100, 1, /*pinned=*/false, /*evictable=*/true);
    t.note_created(100);
    t.register_texture(2, 900, 1, /*pinned=*/false, /*evictable=*/false, /*resident=*/false);
    t.note_created(900);
    TextureBudgetStats s = t.stats();
    CHECK(s.used_bytes == 100u && s.pending_bytes == 900u && s.pending_textures == 1u);
    CHECK(s.peak_used_bytes == 100u);
    CHECK(t.current_pressure_tier() == BudgetPressureTier::Normal && t.current_cap() == 0);
    CHECK(t.bytes_to_reclaim() == 0u);
    CHECK(t.select_eviction_candidates(5, 0).empty());  // the address texture is not evicted

    // A capped reallocation of the held create moves the pending bytes, not the host use.
    t.note_host_realloc(400);
    t.update_texture_bytes(2, 500);
    s = t.stats();
    CHECK(s.used_bytes == 100u && s.pending_bytes == 500u);

    // Its create packet is written: now it counts (and presses the address texture out).
    t.set_texture_resident(2);
    s = t.stats();
    CHECK(s.used_bytes == 600u && s.pending_bytes == 0u && s.pending_textures == 0u && s.peak_used_bytes == 600u);
    CHECK(t.current_pressure_tier() == BudgetPressureTier::Normal);
    t.set_texture_resident(2);  // idempotent
    CHECK(t.stats().used_bytes == 600u);

    // A texture released before its create was written leaves no trace in the host use.
    t.register_texture(3, 300, 2, false, false, /*resident=*/false);
    t.note_created(300);
    CHECK(t.stats().used_bytes == 600u && t.stats().pending_bytes == 300u);
    t.unregister_texture(3);
    t.note_destroyed(300);
    s = t.stats();
    CHECK(s.used_bytes == 600u && s.pending_bytes == 0u && s.lru_tracked_textures == 2u);

    // Many held creates past the budget: no pressure, no reclamation of the resident textures.
    for (uint32_t id = 10; id < 20; ++id) {
        t.register_texture(id, 1000, 3, false, false, /*resident=*/false);
        t.note_created(1000);
    }
    CHECK(t.current_pressure_tier() == BudgetPressureTier::Normal && t.bytes_to_reclaim() == 0u);
    t.reset();
    CHECK(t.stats().pending_bytes == 0u && t.stats().pending_textures == 0u);
}
void test_cap_floor_bitwidth_oracle_and_exact_pct_boundaries() {
    auto ref_drop = [](uint32_t side, uint32_t mips, uint32_t cap) -> uint32_t {
        if (cap == 0 || mips <= 1) return 0;
        uint32_t drop = 0;
        while (drop + 1 < mips && (drop >= 32 ? 1u : std::max(1u, side >> drop)) > cap) {
            ++drop;
        }
        return drop;
    };
    const uint32_t sides[] = {0u,   1u,    2u,    3u,    4u,     255u,       256u,       257u,
                              511u, 512u,  513u,  700u,  1023u,  1024u,      1025u,      1026u,
                              4096u, 8192u, 16384u, 0x7fffffffu, 0x80000000u, 0xffffffffu};
    const uint32_t caps[] = {0u, 1u, 2u, 3u, 255u, 256u, 257u, 512u, 1024u, 0x7fffffffu, 0xffffffffu};
    const uint32_t mips_list[] = {0u, 1u, 2u, 4u, 12u, 31u, 32u, 35u};
    for (uint32_t s : sides) {
        for (uint32_t c : caps) {
            for (uint32_t m : mips_list) {
                const uint32_t want = ref_drop(s, m, c);
                CHECK(cap_floor_for(s, 1u, m, c) == want);
                CHECK(cap_floor_for(1u, s, m, c) == want);
                CHECK(cap_floor_for_3d(1u, 1u, s, m, c) == want);
            }
        }
    }

    // Exact integer threshold boundaries (non-multiples of 100 and near-UINT64_MAX budgets).
    CHECK(cap_for_pressure(7u, 11u, 0u) == 0u);          // 7/11 = 63.6% < 70%
    CHECK(cap_for_pressure(8u, 11u, 0u) == kTextureCapMedium);  // 8/11 = 72.7% >= 70%
    CHECK(pressure_tier_for(9u, 11u) == BudgetPressureTier::Reclaim);  // 9/11 = 81.8% >= 80%
    CHECK(pressure_tier_for(10u, 11u) == BudgetPressureTier::High);    // 10/11 = 90.9% >= 85%
    CHECK(pressure_tier_for(11u, 11u) == BudgetPressureTier::Critical);
    constexpr uint64_t kHuge = UINT64_MAX - 7u;
    const uint64_t huge_70 = (kHuge / 100u) * 70u + ((kHuge % 100u) * 70u) / 100u;
    CHECK(cap_for_pressure(huge_70, kHuge, 0u) == 0u);  // remainder > 0 so huge_70 * 100 < kHuge * 70
    CHECK(cap_for_pressure(huge_70 + 1u, kHuge, 0u) == kTextureCapMedium);

    // Flat LRU hash table growth, backward-shift erase, and node recycling stress.
    TextureBudget tb;
    tb.set_budget_bytes(100000);
    for (uint32_t i = 1; i <= 500; ++i) {
        tb.register_texture(i, 100u + i, i, (i % 10u) == 0u, true, true);
    }
    CHECK(tb.stats().lru_tracked_textures == 500u);
    CHECK(tb.stats().lru_pinned_textures == 50u);
    for (uint32_t i = 1; i <= 500; i += 2) {
        tb.unregister_texture(i);
    }
    CHECK(tb.stats().lru_tracked_textures == 250u);
    for (uint32_t i = 2; i <= 500; i += 2) {
        tb.touch_texture(i, 600u);
    }
    // Evict remaining unpinned even entries in LRU order (oldest first).
    const auto cands = tb.select_eviction_candidates(700u, 1000000u, 300u, 1u);
    CHECK(cands.size() == 200u);
    CHECK(cands.front().resource_id == 2u && cands.back().resource_id == 498u);
    for (const auto& c : cands) {
        tb.note_lru_evicted(c.resource_id);
    }
    CHECK(tb.stats().lru_tracked_textures == 50u);  // only the 50 pinned multiples of 10 remain
}

void test_lossless_pressure_mip_cap_disabled() {
    TextureBudget t;
    CHECK(!t.pressure_mip_cap_enabled());
    t.set_budget_bytes(1000);
    // Push usage to 95% (Critical tier) with base_cap == 0:
    // mip capping must remain completely disabled (0 px), while pressure tiers and LRU reclamation still fire.
    t.register_texture(1, 200, /*frame=*/1, /*pinned=*/true, /*evictable=*/true);
    t.register_texture(2, 300, /*frame=*/1, /*pinned=*/false, /*evictable=*/true);
    t.register_texture(3, 450, /*frame=*/1, /*pinned=*/false, /*evictable=*/true);
    t.note_created(950);
    CHECK(t.current_pressure_tier() == BudgetPressureTier::Critical);
    CHECK(t.current_cap() == 0u);
    CHECK(t.cap_with_extra(200) == 0u);
    CHECK(t.restore_fits(4096, 4096, 13, 0, 200));
    CHECK(t.stats().cap_changes == 0u);
    // Pure lossless LRU reclamation must still trigger down to 68% target (950 - 680 = 270).
    CHECK(t.bytes_to_reclaim() == 270u);
    CHECK(t.is_reclaim_active());
    const auto cands = t.select_eviction_candidates(/*current_frame=*/5);
    CHECK(cands.size() == 1u && cands[0].resource_id == 2u && cands[0].bytes == 300u);
    t.note_destroyed(cands[0].bytes);
    t.note_lru_evicted(cands[0].resource_id, cands[0].bytes);
    CHECK(!t.is_reclaim_active());  // 650 <= 680 -> reclaimed below low watermark
    CHECK(t.bytes_to_reclaim() == 0u);
    // Explicit base_cap is still returned verbatim without pressure tightening to 512/256.
    t.note_created(300);  // back to 950 (95%)
    t.set_base_cap(1024);
    CHECK(t.current_cap() == 1024u);
    CHECK(t.cap_with_extra(200) == 1024u);
}

void test_lossless_default_and_reset() {
    TextureBudget t;
    CHECK(!t.pressure_mip_cap_enabled());
    t.set_budget_bytes(1000);
    t.note_created(900);  // 90% budget pressure stays lossless by default
    CHECK(t.current_cap() == 0u && t.cap_with_extra(0) == 0u);
    t.set_pressure_mip_cap_enabled(true);
    CHECK(t.pressure_mip_cap_enabled() && t.current_cap() == kTextureCapHigh);
    // reset() never re-enables lossy pressure mip-capping.
    t.reset();
    CHECK(!t.pressure_mip_cap_enabled());
    t.set_budget_bytes(1000);
    t.note_created(900);  // 90% budget pressure remains lossless after reset()
    CHECK(t.current_cap() == 0u && t.cap_with_extra(0) == 0u);
}

void test_lossless_768mib_default_budget_reclaim_headroom() {
    // Verify the 768 MiB browser-parity default lossless texture budget (#2419, #663):
    // 80% reclaim trigger fires at ~614.4 MiB and reclaims cold textures down to 68% (~522.24 MiB),
    // and 92% Critical fires at ~706.56 MiB with zero mip capping (pressure_mip_cap_enabled == false,
    // base_cap == 0).
    constexpr uint64_t kBudget = 768ull << 20;
    TextureBudget t;
    t.set_budget_bytes(kBudget);
    t.set_base_cap(0);
    t.set_pressure_mip_cap_enabled(false);

    // Pinned render targets (256 MiB) + cold off-screen textures (358 MiB) = 614 MiB (< 80% = 614.4 MiB).
    t.register_texture(1, 256ull << 20, /*frame=*/1, /*pinned=*/true, /*evictable=*/false);
    t.register_texture(2, 200ull << 20, /*frame=*/1, /*pinned=*/false, /*evictable=*/true);
    t.register_texture(3, 158ull << 20, /*frame=*/1, /*pinned=*/false, /*evictable=*/true);
    t.note_created(614ull << 20);
    CHECK(t.current_pressure_tier() == BudgetPressureTier::Medium);
    CHECK(t.bytes_to_reclaim() == 0u);
    CHECK(t.current_cap() == 0u);

    // Streaming another 1 MiB reaches 615 MiB (>= 80% = 614.4 MiB Reclaim threshold) and triggers soft LRU
    // reclamation toward 68% (522.24 MiB) while staying 100% lossless (cap == 0).
    t.register_texture(4, 1ull << 20, /*frame=*/5, /*pinned=*/false, /*evictable=*/true);
    t.note_created(1ull << 20);
    CHECK(t.current_pressure_tier() == BudgetPressureTier::Reclaim);
    CHECK(t.current_cap() == 0u);
    const uint64_t soft_goal = t.bytes_to_reclaim();
    CHECK(soft_goal > (92ull << 20) && soft_goal < (93ull << 20));  // 615 - 522.24 MiB

    // Streaming another 91 MiB (total 706 MiB) is High (< 92% = 706.56 MiB); +1 MiB (707 MiB)
    // crosses Critical (>= 92%) while staying 100% lossless (cap == 0) and triggering cold LRU
    // eviction down to <= 522.24 MiB (68%).
    t.register_texture(5, 91ull << 20, /*frame=*/5, /*pinned=*/false, /*evictable=*/true);
    t.note_created(91ull << 20);
    CHECK(t.current_pressure_tier() == BudgetPressureTier::High);
    CHECK(t.current_cap() == 0u);
    t.register_texture(6, 1ull << 20, /*frame=*/5, /*pinned=*/false, /*evictable=*/true);
    t.note_created(1ull << 20);
    CHECK(t.current_pressure_tier() == BudgetPressureTier::Critical);
    CHECK(t.current_cap() == 0u);
    const uint64_t goal = t.bytes_to_reclaim();
    CHECK(goal > (184ull << 20) && goal < (185ull << 20));  // 707 - 522.24 MiB
    const auto cands = t.select_eviction_candidates(/*current_frame=*/5);
    CHECK(cands.size() == 1u && cands[0].resource_id == 2u && cands[0].bytes == (200ull << 20));
    t.note_destroyed(cands[0].bytes);
    t.note_lru_evicted(cands[0].resource_id, cands[0].bytes);
    CHECK(!t.is_reclaim_active());  // 507 MiB <= 522.24 MiB low watermark
    CHECK(t.bytes_to_reclaim() == 0u);
    CHECK(t.current_cap() == 0u);
    CHECK(t.stats().cap_changes == 0u);
}

void test_deferred_materialization_triggers_reclaim_and_protects_new() {
    // Deferred textures registered on an early frame sit at the LRU tail while pending; when
    // materialized via set_texture_resident() + touch_texture(id, cur_frame), bytes_to_reclaim(0)
    // becomes > 0 and LRU eviction reclaims ONLY cold older resident textures while keeping newly
    // materialized textures protected and current_cap() == 0 (100% lossless).
    constexpr uint64_t kBudget = 768ull << 20;
    TextureBudget t;
    t.set_budget_bytes(kBudget);
    t.set_base_cap(0);
    t.set_pressure_mip_cap_enabled(false);

    // Deferred textures created early on frame 1 (sitting at the LRU tail while pending).
    t.register_texture(10, 200ull << 20, /*frame=*/1, /*pinned=*/false, /*evictable=*/true, /*resident=*/false);
    t.note_created(200ull << 20);
    t.register_texture(11, 200ull << 20, /*frame=*/1, /*pinned=*/false, /*evictable=*/true, /*resident=*/false);
    t.note_created(200ull << 20);

    // Resident textures from frame 1 (500 MiB < 80% = 614.4 MiB): no reclamation yet.
    t.register_texture(20, 250ull << 20, /*frame=*/1, /*pinned=*/false, /*evictable=*/true, /*resident=*/true);
    t.note_created(250ull << 20);
    t.register_texture(21, 250ull << 20, /*frame=*/1, /*pinned=*/false, /*evictable=*/true, /*resident=*/true);
    t.note_created(250ull << 20);

    CHECK(t.stats().used_bytes == (500ull << 20));
    CHECK(t.stats().pending_bytes == (400ull << 20));
    CHECK(t.bytes_to_reclaim(0u) == 0u);
    CHECK(t.current_cap() == 0u);

    // Materialize both deferred textures on frame 5 (touching them on cur_frame as Device::emit_locked does):
    // host usage jumps to 900 MiB (> 768 MiB budget -> Critical), bytes_to_reclaim(0) > 0.
    t.set_texture_resident(10);
    t.touch_texture(10, /*frame=*/5);
    t.set_texture_resident(11);
    t.touch_texture(11, /*frame=*/5);

    CHECK(t.stats().used_bytes == (900ull << 20));
    CHECK(t.stats().pending_bytes == 0u);
    CHECK(t.current_pressure_tier() == BudgetPressureTier::Critical);
    const uint64_t goal = t.bytes_to_reclaim(0u);
    CHECK(goal > (377ull << 20) && goal < (378ull << 20));  // 900 - 522.24 MiB
    CHECK(t.current_cap() == 0u);

    // Candidate selection on frame 5 must pick ONLY cold resident textures 20 and 21, never 10 or 11.
    const auto cands = t.select_eviction_candidates(/*current_frame=*/5, goal, 512u);
    CHECK(cands.size() == 2u);
    CHECK(cands[0].resource_id == 20u && cands[1].resource_id == 21u);
    for (const auto& c : cands) {
        t.note_destroyed(c.bytes);
        t.note_lru_evicted(c.resource_id, c.bytes);
    }
    CHECK(t.stats().used_bytes == (400ull << 20));
    CHECK(t.bytes_to_reclaim(0u) == 0u);
    CHECK(!t.is_reclaim_active());
    CHECK(t.current_cap() == 0u);
    CHECK(t.stats().cap_changes == 0u);
}

void test_device_deferred_materialization_reclaims_cold_address_textures() {
    // End-to-end Device test (#2419, #663): materializing deferred address textures via submit()
    // triggers lossless LRU eviction of cold non-in-frame, non-recorded address textures, trims
    // large_texture_pool parked bytes if over limit, emits DestroyResource packets cleanly, and
    // protects newly materialized and recorded-command-list textures with zero mip capping.
    namespace dg = playgta6::gpu::d3d12_guest;
    namespace com = playgta6::guest::com;
    namespace os = playgta6::os;

    TextureBudget& budget = texture_budget();
    budget.reset();
    small_texture_pool().reset();
    large_texture_pool().reset();

    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);

    {
        std::vector<uint8_t> stream;
        dg::DeviceOptions opts{};
        opts.defer_gpu_objects = true;
        opts.sink = [&stream](const uint8_t* data, size_t size) { stream.insert(stream.end(), data, data + size); };
        auto device = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        CHECK(device);

        // 10 MiB lossless budget: 80% reclaim trigger = 8 MiB -> 68% target = 6.8 MiB; 92% Critical = 9.2 MiB.
        constexpr uint64_t kBudget = 10ull << 20;
        constexpr uint32_t kFmtRgba8 = 28u;  // DXGI_FORMAT_R8G8B8A8_UNORM (4 B/texel)
        constexpr uint32_t kW2M = 1024u, kH2M = 512u;  // 2 MiB
        constexpr uint32_t kW1M = 512u, kH1M = 512u;   // 1 MiB
        constexpr uint64_t k2M = 2ull << 20;
        constexpr uint64_t k1M = 1ull << 20;
        budget.set_budget_bytes(kBudget);
        budget.set_base_cap(0);
        budget.set_pressure_mip_cap_enabled(false);

        const uint64_t va_base = dg::Device::kFakeGpuVaBase + 0x10000000ull;

        // 1. Create 3 deferred address textures FIRST on frame 0 (2 MiB each = 6 MiB pending, 0 host used).
        std::vector<uint32_t> deferred_ids;
        for (uint32_t i = 0; i < 3u; ++i) {
            const uint32_t id = device->ensure_address_texture(
                va_base + uint64_t{i} * 0x100000ull, kFmtRgba8, kW2M, kH2M, 1u, 1u, 0u,
                GpuTextureDimension::Dim2D, false, /*defer_if_enabled=*/true);
            CHECK(id != 0u);
            CHECK(device->gpu_object_pending(id));
            deferred_ids.push_back(id);
        }

        // 2. Create 3 cold resident address textures (2 MiB each = 6 MiB) + 1 recorded resident texture (1 MiB)
        //    -> 7 MiB resident (< 80% = 8 MiB), so 0 evictions yet.
        std::vector<uint32_t> cold_ids;
        for (uint32_t i = 0; i < 3u; ++i) {
            const uint32_t id = device->ensure_address_texture(
                va_base + uint64_t{10u + i} * 0x100000ull, kFmtRgba8, kW2M, kH2M, 1u, 1u, 0u,
                GpuTextureDimension::Dim2D, false, /*defer_if_enabled=*/false);
            CHECK(id != 0u);
            CHECK(!device->gpu_object_pending(id));
            cold_ids.push_back(id);
        }
        const uint32_t recorded_id = device->ensure_address_texture(
            va_base + 0x2000000ull, kFmtRgba8, kW1M, kH1M, 1u, 1u, 0u,
            GpuTextureDimension::Dim2D, false, /*defer_if_enabled=*/false);
        CHECK(recorded_id != 0u);

        CHECK(budget.stats().used_bytes == 3u * k2M + k1M);
        CHECK(budget.stats().pending_bytes == 3u * k2M);
        CHECK(budget.stats().lru_evictions == 0u);
        CHECK(budget.current_cap() == 0u);

        // 3. Advance 3 frames so cold_ids are older than kTextureLruDefaultProtectFrames and not in-frame.
        for (int f = 0; f < 3; ++f) {
            device->present();
            device->on_frame_presented();
        }

        // Pin `recorded_id` via an unexecuted CommandListBridge so reclamation must skip it.
        CommandEncoder unexecuted_enc;
        bridge::CommandListBridge unexecuted_list(device->state_bridge(), unexecuted_enc);
        device->state_bridge().note_encoder_resource_used(unexecuted_enc, recorded_id);
        CHECK(device->state_bridge().is_resource_recorded(recorded_id));

        // 4. Materialize all 3 deferred textures (+6 MiB -> 13 MiB, over 10 MiB budget) in one submit().
        const size_t stream_mark = stream.size();
        CommandEncoder use_enc;
        for (const uint32_t id : deferred_ids) {
            GpuClearTexturePayload clr{};
            clr.texture_id = id;
            use_enc.emit_packet(kGpuOpcodeClearTexture, &clr, sizeof(clr));
        }
        device->submit(use_enc);

        // Inspect packets emitted by that submit (including immediate reclamation destroys).
        std::vector<uint32_t> created_ids;
        std::vector<uint32_t> destroyed_ids;
        size_t off = stream_mark;
        while (off + sizeof(GpuPacketHeader) <= stream.size()) {
            GpuPacketHeader hdr{};
            std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
            const size_t next = off + sizeof(GpuPacketHeader) + hdr.payload_bytes;
            if (next > stream.size()) {
                break;
            }
            const uint8_t* payload = stream.data() + off + sizeof(GpuPacketHeader);
            if (static_cast<GpuOpcode>(hdr.opcode) == GpuOpcode::CreateTexture2 &&
                hdr.payload_bytes >= sizeof(GpuCreateTexture2Payload)) {
                GpuCreateTexture2Payload p{};
                std::memcpy(&p, payload, sizeof(p));
                created_ids.push_back(p.id);
            } else if (static_cast<GpuOpcode>(hdr.opcode) == GpuOpcode::DestroyResource &&
                       hdr.payload_bytes >= sizeof(GpuDestroyResourcePayload)) {
                GpuDestroyResourcePayload p{};
                std::memcpy(&p, payload, sizeof(p));
                destroyed_ids.push_back(p.id);
            }
            off = next;
        }

        // All 3 deferred textures must have been created and must survive reclamation.
        for (const uint32_t id : deferred_ids) {
            CHECK(!device->gpu_object_pending(id));
            CHECK(std::find(created_ids.begin(), created_ids.end(), id) != created_ids.end());
            CHECK(std::find(destroyed_ids.begin(), destroyed_ids.end(), id) == destroyed_ids.end());
            bridge::TextureInfo info{};
            CHECK(device->state_bridge().texture_info(id, &info));
        }
        // The recorded texture must NOT be evicted.
        CHECK(std::find(destroyed_ids.begin(), destroyed_ids.end(), recorded_id) == destroyed_ids.end());
        {
            bridge::TextureInfo info{};
            CHECK(device->state_bridge().texture_info(recorded_id, &info));
        }
        // All 3 cold resident address textures must have been evicted to bring usage back below budget.
        for (const uint32_t id : cold_ids) {
            CHECK(std::find(destroyed_ids.begin(), destroyed_ids.end(), id) != destroyed_ids.end());
            bridge::TextureInfo info{};
            CHECK(!device->state_bridge().texture_info(id, &info));
        }
        const TextureBudgetStats st = budget.stats();
        CHECK(st.pending_bytes == 0u);
        CHECK(st.used_bytes == 3u * k2M + k1M);  // 7 MiB <= 10 MiB budget
        CHECK(st.used_bytes <= kBudget);
        CHECK(st.lru_evictions == 3u);
        CHECK(st.lru_bytes_reclaimed == 3u * k2M);
        CHECK(budget.current_cap() == 0u);
        CHECK(st.cap_changes == 0u);

        // 5. Parked large_texture_pool textures are also trimmed when deferred materialization
        //    pushes usage across the reclaim threshold.
        const uint32_t parked_id = device->allocate_id();
        SmallTextureShape parked_shape{};
        parked_shape.owner = reinterpret_cast<uintptr_t>(device.get());
        parked_shape.dxgi_format = kFmtRgba8;
        parked_shape.width = kW2M;
        parked_shape.height = kH2M;
        parked_shape.depth = 1u;
        parked_shape.mip_levels = 1u;
        parked_shape.dim = static_cast<uint8_t>(GpuTextureDimension::Dim2D);
        CHECK(large_texture_pool().release(parked_shape, parked_id, k2M, nullptr, nullptr));
        budget.note_created(k2M);  // 7 + 2 = 9 MiB (already counted while parked)
        const uint32_t deferred_trim_id = device->ensure_address_texture(
            va_base + 0x3000000ull, kFmtRgba8, kW1M, kH1M, 1u, 1u, 0u,
            GpuTextureDimension::Dim2D, false, /*defer_if_enabled=*/true);
        CHECK(deferred_trim_id != 0u && device->gpu_object_pending(deferred_trim_id));
        const size_t trim_mark = stream.size();
        CommandEncoder trim_enc;
        GpuClearTexturePayload trim_clr{};
        trim_clr.texture_id = deferred_trim_id;
        trim_enc.emit_packet(kGpuOpcodeClearTexture, &trim_clr, sizeof(trim_clr));
        device->submit(trim_enc);

        bool destroyed_parked = false;
        size_t trim_off = trim_mark;
        while (trim_off + sizeof(GpuPacketHeader) <= stream.size()) {
            GpuPacketHeader hdr{};
            std::memcpy(&hdr, stream.data() + trim_off, sizeof(hdr));
            const size_t next = trim_off + sizeof(GpuPacketHeader) + hdr.payload_bytes;
            if (next > stream.size()) {
                break;
            }
            if (static_cast<GpuOpcode>(hdr.opcode) == GpuOpcode::DestroyResource &&
                hdr.payload_bytes >= sizeof(GpuDestroyResourcePayload)) {
                GpuDestroyResourcePayload p{};
                std::memcpy(&p, stream.data() + trim_off + sizeof(GpuPacketHeader), sizeof(p));
                if (p.id == parked_id) {
                    destroyed_parked = true;
                }
            }
            trim_off = next;
        }
        CHECK(!device->gpu_object_pending(deferred_trim_id));
        CHECK(destroyed_parked);
        CHECK(large_texture_pool().stats().parked_bytes == 0u);
        CHECK(budget.stats().used_bytes == 3u * k2M + 2u * k1M);  // 8 MiB (parked 2 MiB reclaimed)
        CHECK(budget.current_cap() == 0u);
    }

    budget.reset();
    small_texture_pool().reset();
    large_texture_pool().reset();
    com::set_guest_memory(nullptr);
}

void test_non_resident_evictable_textures_skipped_by_lru() {
    TextureBudget t;
    t.set_budget_bytes(1000);
    t.set_pressure_mip_cap_enabled(false);

    // Non-resident pending texture at the LRU tail (even when unpinned + evictable): consumes zero
    // host VRAM and must never be returned by select_eviction_candidates().
    t.register_texture(1, 500, /*frame=*/1, /*pinned=*/false, /*evictable=*/true, /*resident=*/false);
    t.note_created(500);
    // Resident textures push host usage to 950 / 1000 (95% Critical).
    t.register_texture(2, 450, /*frame=*/1, /*pinned=*/false, /*evictable=*/true, /*resident=*/true);
    t.note_created(450);
    t.register_texture(3, 500, /*frame=*/1, /*pinned=*/false, /*evictable=*/true, /*resident=*/true);
    t.note_created(500);

    CHECK(t.stats().used_bytes == 950u && t.stats().pending_bytes == 500u);
    CHECK(t.current_pressure_tier() == BudgetPressureTier::Critical);

    // Both default min_age_frames and min_age_frames == 0 must skip non-resident id 1.
    const auto cands = t.select_eviction_candidates(/*current_frame=*/5, /*target_bytes=*/900, 64, 2);
    CHECK(cands.size() == 2u && cands[0].resource_id == 2u && cands[1].resource_id == 3u);
    const auto cands_age0 = t.select_eviction_candidates(/*current_frame=*/1, /*target_bytes=*/900, 64, 0);
    CHECK(cands_age0.size() == 2u && cands_age0[0].resource_id == 2u && cands_age0[1].resource_id == 3u);

    // Once id 1 becomes resident on the host, it IS eligible at the LRU tail.
    t.set_texture_resident(1);
    CHECK(t.stats().used_bytes == 1450u && t.stats().pending_bytes == 0u);
    const auto cands_after = t.select_eviction_candidates(/*current_frame=*/5, /*target_bytes=*/400, 64, 2);
    CHECK(cands_after.size() == 1u && cands_after[0].resource_id == 1u && cands_after[0].bytes == 500u);
}

void test_min_age_zero_same_frame_fallback_respects_protections() {
    TextureBudget t;
    t.set_budget_bytes(1000);
    t.set_pressure_mip_cap_enabled(false);

    // All textures registered on the same frame (single-frame world-load burst at frame 10).
    t.register_texture(1, 200, /*frame=*/10, /*pinned=*/true, /*evictable=*/true, /*resident=*/true);
    t.note_created(200);
    t.register_texture(2, 200, /*frame=*/10, /*pinned=*/false, /*evictable=*/false, /*resident=*/true);
    t.note_created(200);
    t.register_texture(3, 300, /*frame=*/10, /*pinned=*/false, /*evictable=*/true, /*resident=*/false);
    t.note_created(300);
    t.register_texture(4, 200, /*frame=*/10, /*pinned=*/false, /*evictable=*/true, /*resident=*/true);
    t.note_created(200);
    t.register_texture(5, 200, /*frame=*/10, /*pinned=*/false, /*evictable=*/true, /*resident=*/true);
    t.note_created(200);
    t.register_texture(6, 150, /*frame=*/10, /*pinned=*/false, /*evictable=*/true, /*resident=*/true);
    t.note_created(150);

    // Resident usage = 200 + 200 + 200 + 200 + 150 = 950 / 1000 (95% Critical), lossless cap == 0.
    CHECK(t.stats().used_bytes == 950u);
    CHECK(t.current_pressure_tier() == BudgetPressureTier::Critical);
    CHECK(t.current_cap() == 0u);

    const uint64_t goal = t.bytes_to_reclaim();
    CHECK(goal == 270u);  // 950 - 680

    // Default min_age_frames = 2 protects all same-frame textures even under Critical pressure.
    CHECK(t.select_eviction_candidates(/*current_frame=*/10, goal, 512).empty());

    // min_age_frames = 0 fallback selects same-frame unpinned evictable resident textures in LRU order,
    // while still protecting pinned (id 1), non-evictable (id 2), and non-resident (id 3).
    const auto fallback = t.select_eviction_candidates(/*current_frame=*/10, goal, 512, /*min_age_frames=*/0);
    CHECK(fallback.size() == 2u);
    CHECK(fallback[0].resource_id == 4u && fallback[0].bytes == 200u);
    CHECK(fallback[1].resource_id == 5u && fallback[1].bytes == 200u);

    // Requesting a huge target still never selects ids 1, 2, or 3.
    const auto all_same_frame = t.select_eviction_candidates(/*current_frame=*/10, 10000, 512, /*min_age_frames=*/0);
    CHECK(all_same_frame.size() == 3u);
    CHECK(all_same_frame[0].resource_id == 4u && all_same_frame[1].resource_id == 5u &&
          all_same_frame[2].resource_id == 6u);
}

void test_large_max_candidates_reclaims_small_texture_tail() {
    TextureBudget t;
    constexpr uint64_t kBudget = 50ull << 20;  // 50 MiB
    constexpr uint64_t kSmall = 64ull << 10;   // 64 KiB each
    t.set_budget_bytes(kBudget);
    t.set_pressure_mip_cap_enabled(false);

    // 12 MiB pinned render targets + 600 x 64 KiB (37.5 MiB) small evictable textures = 49.5 MiB (99% Critical).
    t.register_texture(1, 12ull << 20, /*frame=*/1, /*pinned=*/true, /*evictable=*/false);
    t.note_created(12ull << 20);
    for (uint32_t i = 0; i < 600u; ++i) {
        t.register_texture(100u + i, kSmall, /*frame=*/1, /*pinned=*/false, /*evictable=*/true);
        t.note_created(kSmall);
    }
    CHECK(t.current_pressure_tier() == BudgetPressureTier::Critical);
    const uint64_t goal = t.bytes_to_reclaim();
    CHECK(goal == (49ull << 20) + (512ull << 10) - (34ull << 20));  // 15.5 MiB = 248 x 64 KiB

    // Default max_candidates = 64 only grabs 4 MiB (< 15.5 MiB goal).
    const auto cands_64 = t.select_eviction_candidates(/*current_frame=*/5, goal, /*max_candidates=*/64);
    CHECK(cands_64.size() == 64u);
    CHECK(cands_64.size() * kSmall < goal);

    // Raising max_candidates to 512 satisfies the entire 15.5 MiB goal in one pass (248 victims).
    const auto cands_512 = t.select_eviction_candidates(/*current_frame=*/5, goal, /*max_candidates=*/512);
    CHECK(cands_512.size() == 248u);
    CHECK(cands_512.size() * kSmall >= goal);
    CHECK(cands_512.front().resource_id == 100u && cands_512.back().resource_id == 347u);

    for (const auto& c : cands_512) {
        t.note_destroyed(c.bytes);
        t.note_lru_evicted(c.resource_id, c.bytes);
    }
    CHECK(!t.is_reclaim_active());
    CHECK(t.bytes_to_reclaim() == 0u);
    CHECK(t.stats().used_bytes <= (34ull << 20));
    CHECK(t.current_cap() == 0u);
}

void test_note_lru_evicted_to_pending_accounting() {
    TextureBudget t;
    constexpr uint64_t kBudget = 1000u;
    t.set_budget_bytes(kBudget);
    t.set_base_cap(0);
    t.set_pressure_mip_cap_enabled(false);

    // Pinned 400 B + two evictable resident textures (300 B each) -> 1000 B (100% Critical).
    t.register_texture(1, 400, /*frame=*/1, /*pinned=*/true, /*evictable=*/false, /*resident=*/true);
    t.note_created(400);
    t.register_texture(2, 300, /*frame=*/1, /*pinned=*/false, /*evictable=*/true, /*resident=*/true);
    t.note_created(300);
    t.register_texture(3, 300, /*frame=*/1, /*pinned=*/false, /*evictable=*/true, /*resident=*/true);
    t.note_created(300);

    CHECK(t.bytes_to_reclaim() == 320u);  // 1000 - 680
    CHECK(t.is_reclaim_active());

    // Unknown / zero id is a clean no-op.
    CHECK(!t.note_lru_evicted_to_pending(0u));
    CHECK(!t.note_lru_evicted_to_pending(999u));

    // Evict id 2 back to pending: drops host used_bytes without double-subtracting used_,
    // moves 300 B to pending_, increments lru_evictions & lru_bytes_reclaimed, stays tracked.
    CHECK(t.note_lru_evicted_to_pending(2u));
    TextureBudgetStats s = t.stats();
    CHECK(s.used_bytes == 700u);
    CHECK(s.pending_bytes == 300u);
    CHECK(s.pending_textures == 1u);
    CHECK(s.lru_tracked_textures == 3u);
    CHECK(s.lru_tracked_bytes == 1000u);
    CHECK(s.lru_evictions == 1u);
    CHECK(s.lru_bytes_reclaimed == 300u);
    CHECK(t.is_reclaim_active());  // 700 > 680 low watermark

    // Idempotent: calling again on an already-pending entry must not double-add pending_ or evictions.
    CHECK(!t.note_lru_evicted_to_pending(2u));
    s = t.stats();
    CHECK(s.used_bytes == 700u && s.pending_bytes == 300u && s.pending_textures == 1u && s.lru_evictions == 1u);

    // select_eviction_candidates must skip pending id 2 and pick resident id 3.
    const auto cands = t.select_eviction_candidates(/*current_frame=*/5, /*target_bytes=*/500u);
    CHECK(cands.size() == 1u && cands[0].resource_id == 3u && cands[0].bytes == 300u);

    // Evicting id 3 drops host usage to 400 <= 680 -> clears reclaim_active_.
    CHECK(t.note_lru_evicted_to_pending(3u));
    s = t.stats();
    CHECK(s.used_bytes == 400u && s.pending_bytes == 600u && s.pending_textures == 2u);
    CHECK(s.lru_evictions == 2u && s.lru_bytes_reclaimed == 600u);
    CHECK(!t.is_reclaim_active());
    CHECK(t.bytes_to_reclaim() == 0u);

    // Re-materializing id 2 via set_texture_resident() seamlessly restores host used_bytes.
    t.set_texture_resident(2u);
    t.touch_texture(2u, /*frame=*/6);
    s = t.stats();
    CHECK(s.used_bytes == 700u && s.pending_bytes == 300u && s.pending_textures == 1u);
    CHECK(s.lru_tracked_textures == 3u && s.lru_tracked_bytes == 1000u);

    // Releasing still-pending id 3 (note_destroyed BEFORE unregister_texture, as untrack_guest_texture does)
    // leaves host used_bytes completely unchanged and drops pending_ to 0.
    t.note_destroyed(300u);
    t.unregister_texture(3u);
    s = t.stats();
    CHECK(s.used_bytes == 700u && s.pending_bytes == 0u && s.pending_textures == 0u);
    CHECK(s.lru_tracked_textures == 2u && s.lru_tracked_bytes == 700u);

    // Releasing resident id 2 and pinned id 1 returns every counter to exact 0.
    t.note_destroyed(300u);
    t.unregister_texture(2u);
    t.note_destroyed(400u);
    t.unregister_texture(1u);
    s = t.stats();
    CHECK(s.used_bytes == 0u && s.pending_bytes == 0u && s.pending_textures == 0u);
    CHECK(s.lru_tracked_textures == 0u && s.lru_tracked_bytes == 0u && s.lru_pinned_textures == 0u);
}

void test_device_evicts_and_rematerializes_cold_placed_and_committed_textures() {
    // End-to-end Device test (#2419, #663): cold read-only guest-VA CreatePlacedResource /
    // CreateCommittedResource / CreatePlacedResourceX textures (> 64 KiB) are losslessly evicted
    // under VRAM budget pressure, re-parked in deferred_creates_, and transparently re-materialized
    // at 100% full resolution (CreateTexture2 strictly before WriteTexture) on next bind, while
    // RTs, depth buffers, UAVs, copy destinations, small textures, DEFAULT-heap textures,
    // recorded-command-list textures, and in-frame textures are never evicted.
    namespace dg = playgta6::gpu::d3d12_guest;
    namespace com = playgta6::guest::com;
    namespace os = playgta6::os;

    TextureBudget& budget = texture_budget();
    budget.reset();
    small_texture_pool().reset();
    large_texture_pool().reset();

    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);

    {
        std::vector<uint8_t> stream;
        dg::DeviceOptions opts{};
        opts.defer_gpu_objects = true;
        opts.sink = [&stream](const uint8_t* data, size_t size) { stream.insert(stream.end(), data, data + size); };
        auto device = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        CHECK(device);

        // 16 MiB lossless budget: 80% reclaim trigger = 12.8 MiB -> 68% target = 10.88 MiB; 92% Critical = 14.72 MiB.
        constexpr uint64_t kBudget = 16ull << 20;
        constexpr uint32_t kFmtRgba8 = 28u;  // DXGI_FORMAT_R8G8B8A8_UNORM (4 B/texel)
        constexpr uint32_t kFmtD32 = 40u;    // DXGI_FORMAT_D32_FLOAT (4 B/texel)
        constexpr uint32_t kW2M = 1024u, kH2M = 512u;  // 2 MiB
        constexpr uint32_t kW1M = 512u, kH1M = 512u;   // 1 MiB
        constexpr uint32_t kW64K = 128u, kH64K = 128u; // 64 KiB (== kSmallTextureMaxBytes, skipped)
        constexpr uint64_t k2M = 2ull << 20;
        constexpr uint64_t k1M = 1ull << 20;
        constexpr uint64_t k64K = 64ull << 10;
        budget.set_budget_bytes(kBudget);
        budget.set_base_cap(0);
        budget.set_pressure_mip_cap_enabled(false);

        auto make_tex_desc = [](uint32_t w, uint32_t h, uint32_t fmt, uint32_t flags) {
            dg::GuestResourceDesc d{};
            d.Dimension = dg::ResourceDimension::Texture2D;
            d.Width = w;
            d.Height = h;
            d.DepthOrArraySize = 1;
            d.MipLevels = 1;
            d.Format = fmt;
            d.SampleCount = 1;
            d.Layout = 0;  // D3D12_TEXTURE_LAYOUT_UNKNOWN (linear rows in sync_bound_texture_memory)
            d.Flags = flags;
            return d;
        };

        // CPU-visible heap (Upload) for placed read-only textures + GPU-only DEFAULT heap for non-evictable test.
        dg::GuestHeapDesc upload_heap_desc{};
        upload_heap_desc.SizeInBytes = 16ull << 20;
        upload_heap_desc.Properties.Type = dg::HeapType::Upload;
        auto upload_heap = com::create_object<dg::Heap>(com::implements(dg::kID3D12Heap), device, upload_heap_desc);
        CHECK(upload_heap && upload_heap->valid() && upload_heap->cpu_visible());

        dg::GuestHeapDesc default_heap_desc{};
        default_heap_desc.SizeInBytes = 4ull << 20;
        default_heap_desc.Properties.Type = dg::HeapType::Default;
        auto default_heap = com::create_object<dg::Heap>(com::implements(dg::kID3D12Heap), device, default_heap_desc);
        CHECK(default_heap && default_heap->valid() && !default_heap->cpu_visible());

        // 1. Cold read-only guest-VA placed texture on CPU-visible heap (2 MiB) -> EVICTABLE.
        dg::Resource::Placement p_placed{};
        p_placed.placed_heap = upload_heap;
        p_placed.heap_offset = 0;
        auto cold_placed = com::create_object<dg::Resource>(
            com::implements(dg::kID3D12Resource), device, make_tex_desc(kW2M, kH2M, kFmtRgba8, 0u), p_placed, 0u);
        CHECK(cold_placed && cold_placed->initialize());
        CHECK(device->gpu_object_pending(cold_placed->id()));

        // 2. Cold read-only caller-address placed texture (Xbox slot 133 style, 2 MiB) -> EVICTABLE.
        const uint64_t caller_va = arena.virtual_alloc(0, k2M, os::kMemReserve | os::kMemCommit, os::PageProtect::ReadWrite);
        CHECK(caller_va != 0u);
        dg::Resource::Placement p_addr{};
        p_addr.address = caller_va;
        auto cold_addr = com::create_object<dg::Resource>(
            com::implements(dg::kID3D12Resource), device, make_tex_desc(kW2M, kH2M, kFmtRgba8, 0u), p_addr, 0u);
        CHECK(cold_addr && cold_addr->initialize());

        // 3. Cold read-only CPU-visible committed texture (2 MiB) -> EVICTABLE.
        dg::Resource::Placement p_committed{};
        p_committed.heap.Type = dg::HeapType::Upload;
        auto cold_committed = com::create_object<dg::Resource>(
            com::implements(dg::kID3D12Resource), device, make_tex_desc(kW2M, kH2M, kFmtRgba8, 0u), p_committed, 0u);
        CHECK(cold_committed && cold_committed->initialize());

        // 4. Protected textures that must NEVER be evicted:
        //    - RenderTarget (1 MiB)
        dg::Resource::Placement p_rt{};
        p_rt.placed_heap = upload_heap;
        p_rt.heap_offset = 2ull << 20;
        auto rt_tex = com::create_object<dg::Resource>(
            com::implements(dg::kID3D12Resource), device,
            make_tex_desc(kW1M, kH1M, kFmtRgba8, dg::ResourceFlags::AllowRenderTarget), p_rt, 0u);
        CHECK(rt_tex && rt_tex->initialize());

        //    - DepthStencil (1 MiB)
        dg::Resource::Placement p_depth{};
        p_depth.placed_heap = upload_heap;
        p_depth.heap_offset = 3ull << 20;
        auto depth_tex = com::create_object<dg::Resource>(
            com::implements(dg::kID3D12Resource), device,
            make_tex_desc(kW1M, kH1M, kFmtD32, dg::ResourceFlags::AllowDepthStencil), p_depth, 0u);
        CHECK(depth_tex && depth_tex->initialize());

        //    - UAV Storage texture (1 MiB)
        dg::Resource::Placement p_uav{};
        p_uav.placed_heap = upload_heap;
        p_uav.heap_offset = 4ull << 20;
        auto uav_tex = com::create_object<dg::Resource>(
            com::implements(dg::kID3D12Resource), device,
            make_tex_desc(kW1M, kH1M, kFmtRgba8, dg::ResourceFlags::AllowUnorderedAccess), p_uav, 0u);
        CHECK(uav_tex && uav_tex->initialize());

        //    - Copy-destination texture (placed on CPU-visible heap, 2 MiB, marked via note_texture_copy_destination)
        dg::Resource::Placement p_copydst{};
        p_copydst.placed_heap = upload_heap;
        p_copydst.heap_offset = 6ull << 20;
        auto copy_dst_tex = com::create_object<dg::Resource>(
            com::implements(dg::kID3D12Resource), device, make_tex_desc(kW2M, kH2M, kFmtRgba8, 0u), p_copydst, 0u);
        CHECK(copy_dst_tex && copy_dst_tex->initialize());
        device->note_texture_copy_destination(copy_dst_tex->id());

        //    - Small texture (== 64 KiB <= kSmallTextureMaxBytes, skipped to avoid churn)
        dg::Resource::Placement p_small{};
        p_small.placed_heap = upload_heap;
        p_small.heap_offset = 8ull << 20;
        auto small_tex = com::create_object<dg::Resource>(
            com::implements(dg::kID3D12Resource), device, make_tex_desc(kW64K, kH64K, kFmtRgba8, 0u), p_small, 0u);
        CHECK(small_tex && small_tex->initialize());

        //    - DEFAULT-heap texture (fake GPU VA >= kFakeGpuVaBase, 1 MiB)
        dg::Resource::Placement p_def{};
        p_def.placed_heap = default_heap;
        p_def.heap_offset = 0;
        auto default_tex = com::create_object<dg::Resource>(
            com::implements(dg::kID3D12Resource), device, make_tex_desc(kW1M, kH1M, kFmtRgba8, 0u), p_def, 0u);
        CHECK(default_tex && default_tex->initialize());

        //    - Recorded-command-list placed texture (1 MiB, pinned in unexecuted CommandListBridge)
        dg::Resource::Placement p_rec{};
        p_rec.placed_heap = upload_heap;
        p_rec.heap_offset = 9ull << 20;
        auto recorded_tex = com::create_object<dg::Resource>(
            com::implements(dg::kID3D12Resource), device, make_tex_desc(kW1M, kH1M, kFmtRgba8, 0u), p_rec, 0u);
        CHECK(recorded_tex && recorded_tex->initialize());

        // Write distinct non-zero pixel patterns into the 3 evictable guest-VA textures.
        std::vector<uint8_t> pattern_placed(k2M, 0x3Au);
        std::vector<uint8_t> pattern_addr(k2M, 0x5Cu);
        std::vector<uint8_t> pattern_committed(k2M, 0x7Eu);
        CHECK(com::write_guest(cold_placed->cpu_address(), pattern_placed.data(), pattern_placed.size()));
        CHECK(com::write_guest(cold_addr->cpu_address(), pattern_addr.data(), pattern_addr.size()));
        CHECK(com::write_guest(cold_committed->cpu_address(), pattern_committed.data(), pattern_committed.size()));

        // Materialize all 10 textures on frame 0 (6 + 1 + 1 + 1 + 2 + 0.0625 + 1 + 1 = 13.0625 MiB -> Wait: keep below
        // 80% trigger = 12.8 MiB? No, let's check: 13.0625 > 12.8, so materialize them on frame 0 when all are
        // in-frame/protected, so 0 evictions happen on frame 0!).
        {
            CommandEncoder init_enc;
            CHECK(device->sync_bound_texture_memory(cold_placed->id(), init_enc));
            CHECK(device->sync_bound_texture_memory(cold_addr->id(), init_enc));
            CHECK(device->sync_bound_texture_memory(cold_committed->id(), init_enc));
            for (uint32_t id : {rt_tex->id(), depth_tex->id(), uav_tex->id(), copy_dst_tex->id(), small_tex->id(),
                                default_tex->id(), recorded_tex->id()}) {
                GpuClearTexturePayload clr{};
                clr.texture_id = id;
                init_enc.emit_packet(kGpuOpcodeClearTexture, &clr, sizeof(clr));
            }
            device->submit(init_enc);
        }

        const uint64_t expected_initial = 3u * k2M + k1M + k1M + k1M + k2M + k64K + k1M + k1M;  // 13 MiB + 64 KiB
        CHECK(budget.stats().used_bytes == expected_initial);
        CHECK(budget.stats().pending_bytes == 0u);
        CHECK(budget.stats().lru_evictions == 0u);
        CHECK(budget.current_cap() == 0u);

        // Advance 3 frames so the frame-0 textures are cold (age >= 2) and no longer in-frame.
        for (int f = 0; f < 3; ++f) {
            device->present();
            device->on_frame_presented();
        }

        // Pin recorded_tex via an unexecuted CommandListBridge.
        CommandEncoder unexecuted_enc;
        bridge::CommandListBridge unexecuted_list(device->state_bridge(), unexecuted_enc);
        device->state_bridge().note_encoder_resource_used(unexecuted_enc, recorded_tex->id());
        CHECK(device->state_bridge().is_resource_recorded(recorded_tex->id()));

        // Materialize 2 new 2 MiB placed textures on frame 3 (+4 MiB -> 17.0625 MiB > 16 MiB budget -> Critical!).
        dg::Resource::Placement p_hot1{};
        p_hot1.placed_heap = upload_heap;
        p_hot1.heap_offset = 10ull << 20;
        auto hot1 = com::create_object<dg::Resource>(
            com::implements(dg::kID3D12Resource), device, make_tex_desc(kW2M, kH2M, kFmtRgba8, 0u), p_hot1, 0u);
        CHECK(hot1 && hot1->initialize());
        dg::Resource::Placement p_hot2{};
        p_hot2.placed_heap = upload_heap;
        p_hot2.heap_offset = 12ull << 20;
        auto hot2 = com::create_object<dg::Resource>(
            com::implements(dg::kID3D12Resource), device, make_tex_desc(kW2M, kH2M, kFmtRgba8, 0u), p_hot2, 0u);
        CHECK(hot2 && hot2->initialize());

        const size_t evict_mark = stream.size();
        {
            CommandEncoder hot_enc;
            for (uint32_t id : {hot1->id(), hot2->id()}) {
                GpuClearTexturePayload clr{};
                clr.texture_id = id;
                hot_enc.emit_packet(kGpuOpcodeClearTexture, &clr, sizeof(clr));
            }
            device->submit(hot_enc);
        }

        // Scan packets emitted during the hot burst + immediate lossless reclamation.
        std::vector<uint32_t> destroyed_ids;
        for (size_t off = evict_mark; off + sizeof(GpuPacketHeader) <= stream.size();) {
            GpuPacketHeader hdr{};
            std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
            const size_t next = off + sizeof(GpuPacketHeader) + hdr.payload_bytes;
            if (next > stream.size()) {
                break;
            }
            if (static_cast<GpuOpcode>(hdr.opcode) == GpuOpcode::DestroyResource &&
                hdr.payload_bytes >= sizeof(GpuDestroyResourcePayload)) {
                GpuDestroyResourcePayload p{};
                std::memcpy(&p, stream.data() + off + sizeof(GpuPacketHeader), sizeof(p));
                destroyed_ids.push_back(p.id);
            }
            off = next;
        }

        // All 3 cold evictable guest-VA placed/committed textures must be evicted to pending!
        for (uint32_t id : {cold_placed->id(), cold_addr->id(), cold_committed->id()}) {
            CHECK(std::find(destroyed_ids.begin(), destroyed_ids.end(), id) != destroyed_ids.end());
            CHECK(device->gpu_object_pending(id));
            bridge::TextureInfo info{};
            CHECK(device->state_bridge().texture_info(id, &info));
            CHECK(!device->state_bridge().retired(id));
        }
        // None of the protected / non-evictable / hot textures may be evicted!
        for (uint32_t id : {rt_tex->id(), depth_tex->id(), uav_tex->id(), copy_dst_tex->id(), small_tex->id(),
                            default_tex->id(), recorded_tex->id(), hot1->id(), hot2->id()}) {
            CHECK(std::find(destroyed_ids.begin(), destroyed_ids.end(), id) == destroyed_ids.end());
            CHECK(!device->gpu_object_pending(id));
        }
        TextureBudgetStats st = budget.stats();
        CHECK(st.used_bytes == expected_initial - 3u * k2M + 2u * k2M);  // 11 MiB + 64 KiB <= 16 MiB
        CHECK(st.used_bytes <= kBudget);
        CHECK(st.pending_bytes == 3u * k2M);
        CHECK(st.pending_textures == 3u);
        CHECK(st.lru_evictions == 3u);
        CHECK(st.lru_bytes_reclaimed == 3u * k2M);
        CHECK(budget.current_cap() == 0u);
        CHECK(st.cap_changes == 0u);

        // Transparent full-res re-materialization of cold_placed:
        // sync_bound_texture_memory MUST re-upload even though guest memory bytes did not change,
        // and submit() MUST emit CreateTexture2(cold_placed) strictly BEFORE WriteTexture(cold_placed)!
        const size_t remat_mark = stream.size();
        {
            CommandEncoder remat_enc;
            CHECK(device->sync_bound_texture_memory(cold_placed->id(), remat_enc));
            device->submit(remat_enc);
        }
        size_t create_pos = SIZE_MAX;
        size_t write_pos = SIZE_MAX;
        GpuCreateTexture2Payload remat_create{};
        bool write_payload_matched = false;
        for (size_t off = remat_mark; off + sizeof(GpuPacketHeader) <= stream.size();) {
            GpuPacketHeader hdr{};
            std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
            const size_t next = off + sizeof(GpuPacketHeader) + hdr.payload_bytes;
            if (next > stream.size()) {
                break;
            }
            const uint8_t* payload = stream.data() + off + sizeof(GpuPacketHeader);
            if (static_cast<GpuOpcode>(hdr.opcode) == GpuOpcode::CreateTexture2 &&
                hdr.payload_bytes >= sizeof(GpuCreateTexture2Payload)) {
                GpuCreateTexture2Payload p{};
                std::memcpy(&p, payload, sizeof(p));
                if (p.id == cold_placed->id() && create_pos == SIZE_MAX) {
                    create_pos = off;
                    remat_create = p;
                }
            } else if (static_cast<GpuOpcode>(hdr.opcode) == GpuOpcode::WriteTexture &&
                       hdr.payload_bytes >= sizeof(GpuWriteTexturePayload)) {
                GpuWriteTexturePayload p{};
                std::memcpy(&p, payload, sizeof(p));
                if (p.texture_id == cold_placed->id()) {
                    if (write_pos == SIZE_MAX) {
                        write_pos = off;
                    }
                    const uint8_t* texels = payload + sizeof(GpuWriteTexturePayload);
                    if (p.data_len > 0 && hdr.payload_bytes >= sizeof(GpuWriteTexturePayload) + p.data_len &&
                        texels[0] == 0x3Au && texels[p.data_len - 1] == 0x3Au) {
                        write_payload_matched = true;
                    }
                }
            }
            off = next;
        }
        CHECK(create_pos != SIZE_MAX);
        CHECK(write_pos != SIZE_MAX);
        CHECK(create_pos < write_pos);  // CreateTexture2 strictly precedes WriteTexture!
        CHECK(remat_create.width == kW2M && remat_create.height == kH2M && remat_create.mip_levels == 1u);
        CHECK(write_payload_matched);
        CHECK(!device->gpu_object_pending(cold_placed->id()));
        st = budget.stats();
        CHECK(st.used_bytes == expected_initial - 2u * k2M + 2u * k2M);  // +2 MiB restored
        CHECK(st.pending_bytes == 2u * k2M);
        CHECK(st.pending_textures == 2u);
        CHECK(budget.current_cap() == 0u);

        // Second eviction via ensure_address_texture() (queued into next_submission_ with
        // pending_evict_destroy = true), followed immediately by re-bind + submit():
        // verifies exact wire order DestroyResource(id) < CreateTexture2(id) < WriteTexture(id)!
        for (int f = 0; f < 3; ++f) {
            device->present();
            device->on_frame_presented();
        }
        const uint64_t f_now = device->present_epoch();
        {
            CommandEncoder frame_flush;
            device->state_bridge().advance_present_frame(device->presents(), frame_flush);
            if (frame_flush.size() != 0) {
                device->submit(frame_flush);
            }
        }
        budget.touch_texture(hot1->id(), f_now);
        budget.touch_texture(hot2->id(), f_now);
        // Mark hot1 and hot2 as used in the current frame so Pass 3 Critical reclamation keeps them
        // resident while evicting cold_placed (which is cold and not in-frame).
        device->state_bridge().note_resource_used(hot1->id());
        device->state_bridge().note_resource_used(hot2->id());
        const uint32_t trigger_addr_id = device->ensure_address_texture(
            dg::Device::kFakeGpuVaBase + 0x50000000ull, kFmtRgba8, kW2M, kH2M, 1u, 1u, 0u,
            GpuTextureDimension::Dim2D, false, /*defer_if_enabled=*/false);
        CHECK(trigger_addr_id != 0u);
        CHECK(device->gpu_object_pending(cold_placed->id()));
        CHECK(!device->gpu_object_pending(hot1->id()));
        CHECK(!device->gpu_object_pending(hot2->id()));

        const size_t remat2_mark = stream.size();
        {
            CommandEncoder remat2_enc;
            CHECK(device->sync_bound_texture_memory(cold_placed->id(), remat2_enc));
            device->submit(remat2_enc);
        }
        size_t destroy2_pos = SIZE_MAX;
        size_t create2_pos = SIZE_MAX;
        size_t write2_pos = SIZE_MAX;
        bool write2_matched = false;
        for (size_t off = remat2_mark; off + sizeof(GpuPacketHeader) <= stream.size();) {
            GpuPacketHeader hdr{};
            std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
            const size_t next = off + sizeof(GpuPacketHeader) + hdr.payload_bytes;
            if (next > stream.size()) {
                break;
            }
            const uint8_t* payload = stream.data() + off + sizeof(GpuPacketHeader);
            if (static_cast<GpuOpcode>(hdr.opcode) == GpuOpcode::DestroyResource &&
                hdr.payload_bytes >= sizeof(GpuDestroyResourcePayload)) {
                GpuDestroyResourcePayload p{};
                std::memcpy(&p, payload, sizeof(p));
                if (p.id == cold_placed->id() && destroy2_pos == SIZE_MAX) {
                    destroy2_pos = off;
                }
            } else if (static_cast<GpuOpcode>(hdr.opcode) == GpuOpcode::CreateTexture2 &&
                       hdr.payload_bytes >= sizeof(GpuCreateTexture2Payload)) {
                GpuCreateTexture2Payload p{};
                std::memcpy(&p, payload, sizeof(p));
                if (p.id == cold_placed->id() && create2_pos == SIZE_MAX) {
                    create2_pos = off;
                }
            } else if (static_cast<GpuOpcode>(hdr.opcode) == GpuOpcode::WriteTexture &&
                       hdr.payload_bytes >= sizeof(GpuWriteTexturePayload)) {
                GpuWriteTexturePayload p{};
                std::memcpy(&p, payload, sizeof(p));
                if (p.texture_id == cold_placed->id()) {
                    if (write2_pos == SIZE_MAX) {
                        write2_pos = off;
                    }
                    const uint8_t* texels = payload + sizeof(GpuWriteTexturePayload);
                    if (p.data_len > 0 && hdr.payload_bytes >= sizeof(GpuWriteTexturePayload) + p.data_len &&
                        texels[0] == 0x3Au && texels[p.data_len - 1] == 0x3Au) {
                        write2_matched = true;
                    }
                }
            }
            off = next;
        }
        CHECK(destroy2_pos != SIZE_MAX);
        CHECK(create2_pos != SIZE_MAX);
        CHECK(write2_pos != SIZE_MAX);
        CHECK(destroy2_pos < create2_pos && create2_pos < write2_pos);
        CHECK(write2_matched);
        CHECK(!device->gpu_object_pending(cold_placed->id()));

        // Destroying a still-evicted placed/committed texture (cold_committed) drops pending_bytes
        // cleanly without emitting a duplicate DestroyResource or altering host used_bytes.
        const uint32_t committed_id = cold_committed->id();
        const uint64_t used_before_release = budget.stats().used_bytes;
        const size_t release_mark = stream.size();
        cold_committed.reset();
        bool duplicate_destroy = false;
        for (size_t off = release_mark; off + sizeof(GpuPacketHeader) <= stream.size();) {
            GpuPacketHeader hdr{};
            std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
            const size_t next = off + sizeof(GpuPacketHeader) + hdr.payload_bytes;
            if (next > stream.size()) {
                break;
            }
            if (static_cast<GpuOpcode>(hdr.opcode) == GpuOpcode::DestroyResource &&
                hdr.payload_bytes >= sizeof(GpuDestroyResourcePayload)) {
                GpuDestroyResourcePayload p{};
                std::memcpy(&p, stream.data() + off + sizeof(GpuPacketHeader), sizeof(p));
                if (p.id == committed_id) {
                    duplicate_destroy = true;
                }
            }
            off = next;
        }
        CHECK(!duplicate_destroy);
        CHECK(!device->gpu_object_pending(committed_id));
        st = budget.stats();
        CHECK(st.used_bytes == used_before_release);
        CHECK(st.pending_bytes == k2M);
        CHECK(st.pending_textures == 1u);

        arena.release(caller_va);
    }

    // After all resources and device are destroyed, zero budget drift or leaked pending bytes.
    const TextureBudgetStats final_st = budget.stats();
    CHECK(final_st.used_bytes == 0u);
    CHECK(final_st.pending_bytes == 0u);
    CHECK(final_st.pending_textures == 0u);
    CHECK(final_st.lru_tracked_textures == 0u);
    CHECK(final_st.lru_tracked_bytes == 0u);

    budget.reset();
    small_texture_pool().reset();
    large_texture_pool().reset();
    com::set_guest_memory(nullptr);
}

void test_resident_bucket_telemetry_and_set_evictable() {
    TextureBudget t;
    t.set_budget_bytes(10000);
    t.set_pressure_mip_cap_enabled(false);

    auto check_invariants = [&]() {
        const TextureBudgetStats s = t.stats();
        CHECK(s.evictable_bytes + s.pinned_bytes + s.non_evictable_unpinned_bytes == s.used_bytes);
        CHECK(s.evictable_count + s.pinned_count + s.non_evictable_unpinned_count ==
              s.lru_tracked_textures - s.pending_textures);
    };

    // Pending textures must NOT appear in any resident bucket.
    t.register_texture(1, 1000, /*frame=*/1, /*pinned=*/false, /*evictable=*/true, /*resident=*/false);
    t.note_created(1000);
    t.register_texture(2, 2000, /*frame=*/1, /*pinned=*/true, /*evictable=*/false, /*resident=*/false);
    t.note_created(2000);
    t.register_texture(3, 500, /*frame=*/1, /*pinned=*/false, /*evictable=*/false, /*resident=*/false);
    t.note_created(500);
    {
        const TextureBudgetStats s = t.stats();
        CHECK(s.evictable_bytes == 0u && s.evictable_count == 0u);
        CHECK(s.pinned_bytes == 0u && s.pinned_count == 0u);
        CHECK(s.non_evictable_unpinned_bytes == 0u && s.non_evictable_unpinned_count == 0u);
        check_invariants();
    }

    // Materialize all three: each lands in its exact mutually exclusive resident bucket.
    t.set_texture_resident(1);
    t.set_texture_resident(2);
    t.set_texture_resident(3);
    {
        const TextureBudgetStats s = t.stats();
        CHECK(s.evictable_bytes == 1000u && s.evictable_count == 1u);
        CHECK(s.pinned_bytes == 2000u && s.pinned_count == 1u);
        CHECK(s.non_evictable_unpinned_bytes == 500u && s.non_evictable_unpinned_count == 1u);
        check_invariants();
    }

    // Pinned takes precedence over evictable: pinning id 1 moves it from evictable -> pinned.
    t.set_texture_pinned(1, true);
    {
        const TextureBudgetStats s = t.stats();
        CHECK(s.evictable_bytes == 0u && s.evictable_count == 0u);
        CHECK(s.pinned_bytes == 3000u && s.pinned_count == 2u);
        CHECK(s.non_evictable_unpinned_bytes == 500u && s.non_evictable_unpinned_count == 1u);
        check_invariants();
    }
    // Unpinning id 1 restores it to evictable; set_texture_evictable(false) moves it to non_evictable_unpinned.
    t.set_texture_pinned(1, false);
    t.set_texture_evictable(1, false);
    {
        const TextureBudgetStats s = t.stats();
        CHECK(s.evictable_bytes == 0u && s.evictable_count == 0u);
        CHECK(s.pinned_bytes == 2000u && s.pinned_count == 1u);
        CHECK(s.non_evictable_unpinned_bytes == 1500u && s.non_evictable_unpinned_count == 2u);
        check_invariants();
    }
    t.set_texture_evictable(1, true);
    check_invariants();

    // update_texture_bytes adjusts resident bucket bytes in place.
    t.note_host_realloc(250);
    t.update_texture_bytes(1, 750);
    {
        const TextureBudgetStats s = t.stats();
        CHECK(s.evictable_bytes == 750u && s.evictable_count == 1u);
        check_invariants();
    }

    // note_lru_evicted_to_pending drops id 1 from evictable bucket while leaving it tracked as pending.
    CHECK(t.note_lru_evicted_to_pending(1));
    {
        const TextureBudgetStats s = t.stats();
        CHECK(s.evictable_bytes == 0u && s.evictable_count == 0u);
        CHECK(s.pending_bytes == 750u && s.pending_textures == 1u);
        CHECK(s.lru_evictions == 1u && s.lru_bytes_reclaimed == 750u);
        check_invariants();
    }

    // Re-registering existing id 3 with new size/flags updates buckets cleanly.
    t.note_created(300);
    t.register_texture(3, 800, /*frame=*/2, /*pinned=*/false, /*evictable=*/true, /*resident=*/true);
    {
        const TextureBudgetStats s = t.stats();
        CHECK(s.evictable_bytes == 800u && s.evictable_count == 1u);
        CHECK(s.non_evictable_unpinned_bytes == 0u && s.non_evictable_unpinned_count == 0u);
        check_invariants();
    }

    // note_lru_evicted removes id 3 from evictable bucket.
    t.note_destroyed(800);
    t.note_lru_evicted(3, 800);
    {
        const TextureBudgetStats s = t.stats();
        CHECK(s.evictable_bytes == 0u && s.evictable_count == 0u);
        CHECK(s.lru_evictions == 2u && s.lru_bytes_reclaimed == 1550u);
        check_invariants();
    }

    t.reset();
    {
        const TextureBudgetStats s = t.stats();
        CHECK(s.evictable_bytes == 0u && s.pinned_bytes == 0u && s.non_evictable_unpinned_bytes == 0u);
        CHECK(s.evictable_count == 0u && s.pinned_count == 0u && s.non_evictable_unpinned_count == 0u);
    }
}

void test_filtered_candidate_selection_skips_protected_tail() {
    TextureBudget t;
    constexpr uint64_t kBudget = 100ull << 20;
    constexpr uint64_t kSize = 256ull << 10;  // 256 KiB each
    t.set_budget_bytes(kBudget);
    t.set_pressure_mip_cap_enabled(false);

    // Put 600 textures at the LRU tail (ids 1..600 = 150 MiB, > budget and > 512 max_candidates)
    // followed by 20 cold evictable textures (ids 1001..1020 = 5 MiB) behind them.
    for (uint32_t i = 1; i <= 600; ++i) {
        t.register_texture(i, kSize, /*frame=*/1, /*pinned=*/false, /*evictable=*/true, /*resident=*/true);
        t.note_created(kSize);
    }
    for (uint32_t i = 1001; i <= 1020; ++i) {
        t.register_texture(i, kSize, /*frame=*/1, /*pinned=*/false, /*evictable=*/true, /*resident=*/true);
        t.note_created(kSize);
    }

    // Predicate rejects ids <= 600 (simulating 600 in-frame / recorded textures at the LRU tail).
    auto only_cold = [](uint32_t id, void*) -> bool { return id > 600u; };
    const auto cands = t.select_eviction_candidates_filtered(/*current_frame=*/5, /*target_bytes=*/2ull << 20,
                                                           /*max_candidates=*/512u, /*min_age_frames=*/2u,
                                                           only_cold, nullptr, /*after_tick=*/0u);
    // Must walk right past all 600 rejected tail entries and select 8 cold textures (8 * 256 KiB = 2 MiB).
    CHECK(cands.size() == 8u);
    CHECK(cands.front().resource_id == 1001u && cands.back().resource_id == 1008u);

    // after_tick resumes cleanly from cands.back().last_used_tick without repeating earlier entries.
    const auto next_cands = t.select_eviction_candidates_filtered(/*current_frame=*/5, /*target_bytes=*/1ull << 20,
                                                                /*max_candidates=*/512u, /*min_age_frames=*/2u,
                                                                only_cold, nullptr, cands.back().last_used_tick);
    CHECK(next_cands.size() == 4u);
    CHECK(next_cands.front().resource_id == 1009u && next_cands.back().resource_id == 1012u);
}

void test_device_tail_starvation_closed_frame_flush_and_immediate_create() {
    namespace dg = playgta6::gpu::d3d12_guest;
    namespace com = playgta6::guest::com;
    namespace os = playgta6::os;

    TextureBudget& budget = texture_budget();
    budget.reset();
    small_texture_pool().reset();
    large_texture_pool().reset();

    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);

    auto make_tex_desc = [](uint32_t w, uint32_t h, uint32_t fmt, uint32_t flags) {
        dg::GuestResourceDesc d{};
        d.Dimension = dg::ResourceDimension::Texture2D;
        d.Width = w;
        d.Height = h;
        d.DepthOrArraySize = 1;
        d.MipLevels = 1;
        d.Format = fmt;
        d.SampleCount = 1;
        d.Layout = 0;
        d.Flags = flags;
        return d;
    };
    auto scan_destroyed = [](const std::vector<uint8_t>& stream, size_t start) {
        std::vector<uint32_t> out;
        for (size_t off = start; off + sizeof(GpuPacketHeader) <= stream.size();) {
            GpuPacketHeader hdr{};
            std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
            const size_t next = off + sizeof(GpuPacketHeader) + hdr.payload_bytes;
            if (next > stream.size()) {
                break;
            }
            if (static_cast<GpuOpcode>(hdr.opcode) == GpuOpcode::DestroyResource &&
                hdr.payload_bytes >= sizeof(GpuDestroyResourcePayload)) {
                GpuDestroyResourcePayload p{};
                std::memcpy(&p, stream.data() + off + sizeof(GpuPacketHeader), sizeof(p));
                out.push_back(p.id);
            }
            off = next;
        }
        return out;
    };

    constexpr uint32_t kFmtRgba8 = 28u;
    constexpr uint32_t kW2M = 1024u, kH2M = 512u;  // 2 MiB
    constexpr uint64_t k2M = 2ull << 20;

    // Part A: Tail starvation fix + immediate flush when frame_open_ == false (via present(plane)).
    {
        std::vector<uint8_t> stream;
        dg::DeviceOptions opts{};
        opts.defer_gpu_objects = true;
        opts.sink = [&stream](const uint8_t* data, size_t size) { stream.insert(stream.end(), data, data + size); };
        auto device = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        CHECK(device);

        // 10 MiB budget: 80% trigger = 8 MiB -> 68% target = 6.8 MiB.
        budget.set_budget_bytes(10ull << 20);
        budget.set_base_cap(0);
        budget.set_pressure_mip_cap_enabled(false);

        dg::GuestHeapDesc upload_heap_desc{};
        upload_heap_desc.SizeInBytes = 16ull << 20;
        upload_heap_desc.Properties.Type = dg::HeapType::Upload;
        auto upload_heap = com::create_object<dg::Heap>(com::implements(dg::kID3D12Heap), device, upload_heap_desc);
        CHECK(upload_heap && upload_heap->valid());

        auto make_placed = [&](uint64_t off, uint32_t flags = 0u) {
            dg::Resource::Placement pl{};
            pl.placed_heap = upload_heap;
            pl.heap_offset = off;
            auto r = com::create_object<dg::Resource>(com::implements(dg::kID3D12Resource), device,
                                                      make_tex_desc(kW2M, kH2M, kFmtRgba8, flags), pl, 0u);
            CHECK(r && r->initialize());
            return r;
        };

        // 3 recorded-at-tail placed textures (6 MiB total > reclaim_goal!) followed by 2 cold placed textures (4 MiB).
        // Previously, the 3 recorded tail textures filled accumulated >= goal and starved eviction of cold1/cold2!
        auto rec1 = make_placed(0ull << 20);
        auto rec2 = make_placed(2ull << 20);
        auto rec3 = make_placed(4ull << 20);
        auto cold1 = make_placed(6ull << 20);
        auto cold2 = make_placed(8ull << 20);
        auto plane_tex = make_placed(10ull << 20, dg::ResourceFlags::AllowRenderTarget);

        std::vector<uint8_t> fill_bytes(k2M, 0x42u);
        CHECK(com::write_guest(cold1->cpu_address(), fill_bytes.data(), fill_bytes.size()));

        // Materialize rec1..rec3 first (oldest in LRU), then cold1..cold2 (behind them) on frame 0.
        {
            CommandEncoder enc;
            for (uint32_t id : {rec1->id(), rec2->id(), rec3->id(), cold1->id(), cold2->id()}) {
                GpuClearTexturePayload clr{};
                clr.texture_id = id;
                enc.emit_packet(kGpuOpcodeClearTexture, &clr, sizeof(clr));
            }
            device->submit(enc);
        }
        // Check resident bucket telemetry: all 5 are resident evictable (10 MiB); plane_tex is still pending.
        {
            const TextureBudgetStats st = budget.stats();
            CHECK(st.used_bytes == 5u * k2M);
            CHECK(st.evictable_bytes == 5u * k2M && st.evictable_count == 5u);
            CHECK(st.pinned_bytes == 0u && st.pinned_count == 0u);
            CHECK(st.non_evictable_unpinned_bytes == 0u && st.non_evictable_unpinned_count == 0u);
        }

        // Advance 3 frames so rec1..rec3 and cold1..cold2 are all cold (age >= 2).
        for (int f = 0; f < 3; ++f) {
            device->present();
            device->on_frame_presented();
        }

        // Pin rec1..rec3 in an unexecuted command list so they sit at the LRU tail as un-evictable.
        CommandEncoder unexecuted_enc;
        bridge::CommandListBridge unexecuted_list(device->state_bridge(), unexecuted_enc);
        device->state_bridge().note_encoder_resource_used(unexecuted_enc, rec1->id());
        device->state_bridge().note_encoder_resource_used(unexecuted_enc, rec2->id());
        device->state_bridge().note_encoder_resource_used(unexecuted_enc, rec3->id());

        // Present with deferred plane_tex: plane_tex materializes (+2 MiB pinned -> 12 MiB > 10 MiB budget)
        // AND present() sets frame_open_ = false BEFORE calling reclaim_texture_budget_after_materialize(..., true)!
        // Must skip rec1..rec3 at the tail, evict cold1 & cold2, AND flush DestroyResource IMMEDIATELY to `stream`!
        const size_t present_mark = stream.size();
        const uint32_t plane_id = plane_tex->id();
        CHECK(device->present(std::span<const uint32_t>(&plane_id, 1)) == 1u);

        const std::vector<uint32_t> destroyed = scan_destroyed(stream, present_mark);
        CHECK(std::find(destroyed.begin(), destroyed.end(), cold1->id()) != destroyed.end());
        CHECK(std::find(destroyed.begin(), destroyed.end(), cold2->id()) != destroyed.end());
        CHECK(std::find(destroyed.begin(), destroyed.end(), rec1->id()) == destroyed.end());
        CHECK(std::find(destroyed.begin(), destroyed.end(), rec2->id()) == destroyed.end());
        CHECK(std::find(destroyed.begin(), destroyed.end(), rec3->id()) == destroyed.end());
        CHECK(device->gpu_object_pending(cold1->id()));
        CHECK(device->gpu_object_pending(cold2->id()));

        const TextureBudgetStats st = budget.stats();
        CHECK(st.used_bytes == 4u * k2M);  // rec1..rec3 (6 MiB) + plane_tex (2 MiB)
        CHECK(st.evictable_bytes == 3u * k2M && st.evictable_count == 3u);
        CHECK(st.pinned_bytes == k2M && st.pinned_count == 1u);
        CHECK(st.lru_evictions == 2u && st.lru_bytes_reclaimed == 2u * k2M);

        // Destroying still-evicted cold2 must NOT emit a duplicate DestroyResource.
        const uint32_t cold2_id = cold2->id();
        const size_t rel_mark = stream.size();
        cold2.reset();
        const std::vector<uint32_t> dup = scan_destroyed(stream, rel_mark);
        CHECK(std::find(dup.begin(), dup.end(), cold2_id) == dup.end());
    }

    // Part B: Non-deferred creation (defer_gpu_objects == false) triggers immediate LRU eviction & flush.
    budget.reset();
    small_texture_pool().reset();
    large_texture_pool().reset();
    {
        std::vector<uint8_t> stream;
        dg::DeviceOptions opts{};
        opts.defer_gpu_objects = false;
        opts.sink = [&stream](const uint8_t* data, size_t size) { stream.insert(stream.end(), data, data + size); };
        auto device = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        CHECK(device);

        budget.set_budget_bytes(6ull << 20);  // 6 MiB: 80% trigger = 4.8 MiB -> 68% target = 4.08 MiB
        budget.set_base_cap(0);
        budget.set_pressure_mip_cap_enabled(false);

        dg::GuestHeapDesc upload_heap_desc{};
        upload_heap_desc.SizeInBytes = 8ull << 20;
        upload_heap_desc.Properties.Type = dg::HeapType::Upload;
        auto upload_heap = com::create_object<dg::Heap>(com::implements(dg::kID3D12Heap), device, upload_heap_desc);
        CHECK(upload_heap && upload_heap->valid());

        auto make_imm = [&](uint64_t off) {
            dg::Resource::Placement pl{};
            pl.placed_heap = upload_heap;
            pl.heap_offset = off;
            auto r = com::create_object<dg::Resource>(com::implements(dg::kID3D12Resource), device,
                                                      make_tex_desc(kW2M, kH2M, kFmtRgba8, 0u), pl, 0u);
            CHECK(r && r->initialize());
            return r;
        };

        auto t1 = make_imm(0ull << 20);
        auto t2 = make_imm(2ull << 20);
        CHECK(budget.stats().used_bytes == 2u * k2M);

        for (int f = 0; f < 3; ++f) {
            device->present();
            device->on_frame_presented();
        }

        // Creating t3 immediately (+2 MiB -> 6 MiB = 100% Critical) must evict cold t1 and flush DestroyResource now!
        const size_t imm_mark = stream.size();
        auto t3 = make_imm(4ull << 20);
        const std::vector<uint32_t> destroyed = scan_destroyed(stream, imm_mark);
        CHECK(std::find(destroyed.begin(), destroyed.end(), t1->id()) != destroyed.end());
        CHECK(std::find(destroyed.begin(), destroyed.end(), t3->id()) == destroyed.end());
        CHECK(device->gpu_object_pending(t1->id()));
        CHECK(!device->gpu_object_pending(t3->id()));
        CHECK(budget.stats().used_bytes == 2u * k2M);
    }

    budget.reset();
    small_texture_pool().reset();
    large_texture_pool().reset();
    com::set_guest_memory(nullptr);
}

std::vector<uint8_t>* g_wgpu_ring_capture = nullptr;
void capture_wgpu_ring(const uint8_t* data, size_t len) {
    if (g_wgpu_ring_capture != nullptr && data != nullptr && len != 0) {
        g_wgpu_ring_capture->insert(g_wgpu_ring_capture->end(), data, data + len);
    }
}

void test_browser_wgpu_ring_lru_eviction_msaa_promoted_and_3d_cube() {
    // Browser Wasm64 GPU command-ring parity test (#2419, #663):
    //   1) DeviceOptions::sink left EMPTY so 100% of packets route through os::wgpu_submit()
    //      (the exact Browser Wasm64 GPU ring path).
    //   2) Resource::initialize() accounts host WebGPU VRAM accurately for MSAA targets (4x) and
    //      promoted WebGPU formats (A8_UNORM -> rgba8unorm 4x, Xbox HDR 7E3 -> rgba16float 2x).
    //   3) Cold placed 3D volume and 6-layer cubemap textures evict under VRAM pressure with
    //      immediate DestroyResource flush onto os::wgpu_submit() and full-resolution
    //      re-materialization (CreateTexture2 strictly before WriteTexture).
    //   4) Deferred-eviction DestroyResource clearing pending_evict_destroy re-arms upload
    //      tracking even if a concurrent bind cleared host_evicted before DestroyResource landed.
    namespace dg = playgta6::gpu::d3d12_guest;
    namespace com = playgta6::guest::com;
    namespace os = playgta6::os;

    TextureBudget& budget = texture_budget();
    budget.reset();
    small_texture_pool().reset();
    large_texture_pool().reset();

    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);

    std::vector<uint8_t> ring_stream;
    g_wgpu_ring_capture = &ring_stream;
    os::set_wgpu_submit_observer(&capture_wgpu_ring);

    {
        dg::DeviceOptions opts{};
        opts.defer_gpu_objects = true;
        // Intentionally leave opts.sink empty: routes through os::wgpu_submit (Browser ring).
        auto device = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        CHECK(device);

        constexpr uint64_t kBudget = 16ull << 20;  // 80% = 12.8 MiB, 68% = 10.88 MiB, 92% = 14.72 MiB
        constexpr uint32_t kFmtRgba8 = 28u;        // DXGI_FORMAT_R8G8B8A8_UNORM (4 B)
        constexpr uint32_t kFmtA8 = 65u;           // DXGI_FORMAT_A8_UNORM (1 B -> rgba8unorm 4 B)
        constexpr uint32_t kFmtHdr7e3 = 116u;      // DXGI_FORMAT_R10G10B10_7E3_A2_FLOAT (4 B -> rgba16float 8 B)
        budget.set_budget_bytes(kBudget);
        budget.set_base_cap(0);
        budget.set_pressure_mip_cap_enabled(false);

        dg::GuestHeapDesc upload_heap_desc{};
        upload_heap_desc.SizeInBytes = 20ull << 20;
        upload_heap_desc.Properties.Type = dg::HeapType::Upload;
        auto upload_heap = com::create_object<dg::Heap>(com::implements(dg::kID3D12Heap), device, upload_heap_desc);
        CHECK(upload_heap && upload_heap->valid() && upload_heap->cpu_visible());

        auto make_desc = [](uint32_t dim, uint32_t w, uint32_t h, uint16_t d, uint32_t fmt,
                            uint32_t samples, uint32_t flags) {
            dg::GuestResourceDesc desc{};
            desc.Dimension = dim;
            desc.Width = w;
            desc.Height = h;
            desc.DepthOrArraySize = d;
            desc.MipLevels = 1;
            desc.Format = fmt;
            desc.SampleCount = samples;
            desc.Layout = 0;
            desc.Flags = flags;
            return desc;
        };
        auto place = [&](const dg::GuestResourceDesc& d, uint64_t off) {
            dg::Resource::Placement pl{};
            pl.placed_heap = upload_heap;
            pl.heap_offset = off;
            auto r = com::create_object<dg::Resource>(com::implements(dg::kID3D12Resource), device, d, pl, 0u);
            CHECK(r && r->initialize());
            return r;
        };

        // 1. Placed 3D volume texture: 256x256x4 RGBA8 = 1 MiB (oldest LRU victim).
        constexpr uint64_t kVol3dBytes = 1ull << 20;
        auto vol3d = place(make_desc(dg::ResourceDimension::Texture3D, 256, 256, 4, kFmtRgba8, 1, 0), 0ull << 20);
        // 2. Placed 6-layer cubemap texture: 512x512x6 RGBA8 = 6 MiB (2nd oldest LRU victim).
        constexpr uint64_t kCubeBytes = 6ull << 20;
        auto cube6 = place(make_desc(dg::ResourceDimension::Texture2D, 512, 512, 6, kFmtRgba8, 1, 0), 1ull << 20);
        // 3. Promoted A8_UNORM (512x256 -> rgba8unorm 4 B/texel = 512 KiB host VRAM).
        constexpr uint64_t kA8HostBytes = 512ull << 10;
        auto a8_tex = place(make_desc(dg::ResourceDimension::Texture2D, 512, 256, 1, kFmtA8, 1, 0), 7ull << 20);
        // 4. Promoted Xbox HDR 7E3 (512x256 -> rgba16float 8 B/texel = 1 MiB host VRAM).
        constexpr uint64_t kHdrHostBytes = 1ull << 20;
        auto hdr_tex = place(make_desc(dg::ResourceDimension::Texture2D, 512, 256, 1, kFmtHdr7e3, 1, 0), 8ull << 20);
        // 5. 4x MSAA RenderTarget (256x256x4x4 = 1 MiB host VRAM, pinned).
        constexpr uint64_t kMsaaBytes = 1ull << 20;
        auto msaa_rt = place(
            make_desc(dg::ResourceDimension::Texture2D, 256, 256, 1, kFmtRgba8, 4, dg::ResourceFlags::AllowRenderTarget),
            9ull << 20);

        // Fill vol3d and cube6 with distinct non-zero patterns.
        std::vector<uint8_t> vol_pat(kVol3dBytes, 0x4Bu);
        std::vector<uint8_t> cube_pat(kCubeBytes, 0x6Du);
        CHECK(com::write_guest(vol3d->cpu_address(), vol_pat.data(), vol_pat.size()));
        CHECK(com::write_guest(cube6->cpu_address(), cube_pat.data(), cube_pat.size()));

        // Materialize in LRU order on frame 0 (total = 9.5 MiB < 12.8 MiB trigger -> 0 evictions).
        {
            CommandEncoder enc;
            CHECK(device->sync_bound_texture_memory(vol3d->id(), enc));
            CHECK(device->sync_bound_texture_memory(cube6->id(), enc));
            for (uint32_t id : {a8_tex->id(), hdr_tex->id(), msaa_rt->id()}) {
                GpuClearTexturePayload clr{};
                clr.texture_id = id;
                enc.emit_packet(kGpuOpcodeClearTexture, &clr, sizeof(clr));
            }
            device->submit(enc);
        }
        const uint64_t expected_base = kVol3dBytes + kCubeBytes + kA8HostBytes + kHdrHostBytes + kMsaaBytes;
        CHECK(budget.stats().used_bytes == expected_base);
        CHECK(budget.stats().lru_evictions == 0u);
        CHECK(ring_stream.size() > 0u);

        // Age 3 frames so vol3d and cube6 become cold.
        for (int f = 0; f < 3; ++f) {
            device->present();
            device->on_frame_presented();
        }

        // Materialize +6 MiB of hot textures (15.5 MiB > 92% Critical) -> must immediately flush
        // DestroyResource(vol3d) and DestroyResource(cube6) onto os::wgpu_submit!
        auto hot1 = place(make_desc(dg::ResourceDimension::Texture2D, 1024, 1024, 1, kFmtRgba8, 1, 0), 10ull << 20);
        auto hot2 = place(make_desc(dg::ResourceDimension::Texture2D, 1024, 512, 1, kFmtRgba8, 1, 0), 14ull << 20);
        const size_t evict_mark = ring_stream.size();
        {
            CommandEncoder hot_enc;
            for (uint32_t id : {hot1->id(), hot2->id()}) {
                GpuClearTexturePayload clr{};
                clr.texture_id = id;
                hot_enc.emit_packet(kGpuOpcodeClearTexture, &clr, sizeof(clr));
            }
            device->submit(hot_enc);
        }
        std::vector<uint32_t> destroyed_ids;
        for (size_t off = evict_mark; off + sizeof(GpuPacketHeader) <= ring_stream.size();) {
            GpuPacketHeader hdr{};
            std::memcpy(&hdr, ring_stream.data() + off, sizeof(hdr));
            const size_t next = off + sizeof(GpuPacketHeader) + hdr.payload_bytes;
            if (next > ring_stream.size()) {
                break;
            }
            if (static_cast<GpuOpcode>(hdr.opcode) == GpuOpcode::DestroyResource &&
                hdr.payload_bytes >= sizeof(GpuDestroyResourcePayload)) {
                GpuDestroyResourcePayload p{};
                std::memcpy(&p, ring_stream.data() + off + sizeof(GpuPacketHeader), sizeof(p));
                destroyed_ids.push_back(p.id);
            }
            off = next;
        }
        CHECK(std::find(destroyed_ids.begin(), destroyed_ids.end(), vol3d->id()) != destroyed_ids.end());
        CHECK(std::find(destroyed_ids.begin(), destroyed_ids.end(), cube6->id()) != destroyed_ids.end());
        CHECK(std::find(destroyed_ids.begin(), destroyed_ids.end(), msaa_rt->id()) == destroyed_ids.end());
        CHECK(device->gpu_object_pending(vol3d->id()));
        CHECK(device->gpu_object_pending(cube6->id()));
        CHECK(budget.stats().used_bytes <= kBudget);

        // Transparently re-materialize vol3d (Dim3D, depth=4) and cube6 (Dim2D, depth_or_layers=6)
        // over os::wgpu_submit: CreateTexture2 strictly precedes WriteTexture with intact bytes!
        const size_t remat_mark = ring_stream.size();
        {
            CommandEncoder remat_enc;
            CHECK(device->sync_bound_texture_memory(vol3d->id(), remat_enc));
            CHECK(device->sync_bound_texture_memory(cube6->id(), remat_enc));
            device->submit(remat_enc);
        }
        size_t vol_create_pos = SIZE_MAX, vol_write_pos = SIZE_MAX;
        size_t cube_create_pos = SIZE_MAX, cube_write_pos = SIZE_MAX;
        GpuCreateTexture2Payload vol_ct{}, cube_ct{};
        bool vol_bytes_ok = false, cube_bytes_ok = false;
        for (size_t off = remat_mark; off + sizeof(GpuPacketHeader) <= ring_stream.size();) {
            GpuPacketHeader hdr{};
            std::memcpy(&hdr, ring_stream.data() + off, sizeof(hdr));
            const size_t next = off + sizeof(GpuPacketHeader) + hdr.payload_bytes;
            if (next > ring_stream.size()) {
                break;
            }
            const uint8_t* payload = ring_stream.data() + off + sizeof(GpuPacketHeader);
            if (static_cast<GpuOpcode>(hdr.opcode) == GpuOpcode::CreateTexture2 &&
                hdr.payload_bytes >= sizeof(GpuCreateTexture2Payload)) {
                GpuCreateTexture2Payload p{};
                std::memcpy(&p, payload, sizeof(p));
                if (p.id == vol3d->id() && vol_create_pos == SIZE_MAX) {
                    vol_create_pos = off;
                    vol_ct = p;
                } else if (p.id == cube6->id() && cube_create_pos == SIZE_MAX) {
                    cube_create_pos = off;
                    cube_ct = p;
                }
            } else if (static_cast<GpuOpcode>(hdr.opcode) == GpuOpcode::WriteTexture &&
                       hdr.payload_bytes >= sizeof(GpuWriteTexturePayload)) {
                GpuWriteTexturePayload p{};
                std::memcpy(&p, payload, sizeof(p));
                const uint8_t* texels = payload + sizeof(GpuWriteTexturePayload);
                if (p.texture_id == vol3d->id()) {
                    if (vol_write_pos == SIZE_MAX) {
                        vol_write_pos = off;
                    }
                    if (p.data_len > 0 && texels[0] == 0x4Bu) {
                        vol_bytes_ok = true;
                    }
                } else if (p.texture_id == cube6->id()) {
                    if (cube_write_pos == SIZE_MAX) {
                        cube_write_pos = off;
                    }
                    if (p.data_len > 0 && texels[0] == 0x6Du) {
                        cube_bytes_ok = true;
                    }
                }
            }
            off = next;
        }
        CHECK(vol_create_pos < vol_write_pos && vol_write_pos != SIZE_MAX);
        CHECK(vol_ct.dimension == static_cast<uint8_t>(GpuTextureDimension::Dim3D) && vol_ct.depth_or_layers == 4u);
        CHECK(vol_bytes_ok);
        CHECK(cube_create_pos < cube_write_pos && cube_write_pos != SIZE_MAX);
        CHECK(cube_ct.dimension == static_cast<uint8_t>(GpuTextureDimension::Dim2D) && cube_ct.depth_or_layers == 6u);
        CHECK(cube_bytes_ok);

        // Deferred-eviction race regression check:
        // Trigger eviction of vol3d via ensure_address_texture (queued in next_submission_ with
        // pending_evict_destroy = true). Touch vol3d with sync_bound_texture_memory BEFORE draining
        // DestroyResource (clearing host_evicted), then drain DestroyResource -> emit_locked MUST
        // re-arm upload state so the subsequent re-bind re-uploads texels instead of all-black!
        for (int f = 0; f < 3; ++f) {
            device->present();
            device->on_frame_presented();
        }
        {
            CommandEncoder ff;
            device->state_bridge().advance_present_frame(device->presents(), ff);
            if (ff.size() != 0) {
                device->submit(ff);
            }
        }
        const uint64_t f_now = device->present_epoch();
        for (uint32_t keep_id : {cube6->id(), a8_tex->id(), hdr_tex->id(), hot1->id(), hot2->id()}) {
            budget.touch_texture(keep_id, f_now);
            device->state_bridge().note_resource_used(keep_id);
        }
        const uint32_t addr_trigger = device->ensure_address_texture(
            dg::Device::kFakeGpuVaBase + 0x60000000ull, kFmtRgba8, 1024, 512, 1u, 1u, 0u,
            GpuTextureDimension::Dim2D, false, /*defer_if_enabled=*/false);
        CHECK(addr_trigger != 0u);
        CHECK(device->gpu_object_pending(vol3d->id()));

        // Concurrent bind BEFORE DestroyResource(vol3d) drains: clears host_evicted in tracked_textures_.
        {
            CommandEncoder racing_enc;
            CHECK(device->sync_bound_texture_memory(vol3d->id(), racing_enc));
        }
        // Now drain the queued DestroyResource(vol3d) through emit_locked (pending_evict_destroy true -> false).
        {
            CommandEncoder drain_enc;
            device->submit(drain_enc);
        }
        // Next bind MUST see re-armed host_evicted == true and emit CreateTexture2 < WriteTexture!
        const size_t race_remat_mark = ring_stream.size();
        {
            CommandEncoder after_enc;
            CHECK(device->sync_bound_texture_memory(vol3d->id(), after_enc));
            device->submit(after_enc);
        }
        size_t rc = SIZE_MAX, rw = SIZE_MAX;
        for (size_t off = race_remat_mark; off + sizeof(GpuPacketHeader) <= ring_stream.size();) {
            GpuPacketHeader hdr{};
            std::memcpy(&hdr, ring_stream.data() + off, sizeof(hdr));
            const size_t next = off + sizeof(GpuPacketHeader) + hdr.payload_bytes;
            if (next > ring_stream.size()) {
                break;
            }
            const uint8_t* payload = ring_stream.data() + off + sizeof(GpuPacketHeader);
            if (static_cast<GpuOpcode>(hdr.opcode) == GpuOpcode::CreateTexture2 &&
                hdr.payload_bytes >= sizeof(GpuCreateTexture2Payload)) {
                GpuCreateTexture2Payload p{};
                std::memcpy(&p, payload, sizeof(p));
                if (p.id == vol3d->id() && rc == SIZE_MAX) {
                    rc = off;
                }
            } else if (static_cast<GpuOpcode>(hdr.opcode) == GpuOpcode::WriteTexture &&
                       hdr.payload_bytes >= sizeof(GpuWriteTexturePayload)) {
                GpuWriteTexturePayload p{};
                std::memcpy(&p, payload, sizeof(p));
                if (p.texture_id == vol3d->id() && rw == SIZE_MAX) {
                    rw = off;
                }
            }
            off = next;
        }
        CHECK(rc != SIZE_MAX && rw != SIZE_MAX && rc < rw);
    }

    os::set_wgpu_submit_observer(nullptr);
    g_wgpu_ring_capture = nullptr;

    CHECK(budget.stats().used_bytes == 0u);
    CHECK(budget.stats().pending_bytes == 0u);
    budget.reset();
    small_texture_pool().reset();
    large_texture_pool().reset();
    com::set_guest_memory(nullptr);
}

// #2419: sync_bound_texture_memory telemetry accumulates and reset() clears it.
void test_sync_copy_counters() {
    TextureBudget t;
    t.note_sync_copy(3u << 20);
    t.note_sync_copy(1u << 20);
    t.note_sync_unchanged(2u << 20);
    TextureBudgetStats s = t.stats();
    CHECK(s.sync_copied_bytes == (4u << 20));
    CHECK(s.sync_unchanged_bytes == (2u << 20));
    t.reset();
    s = t.stats();
    CHECK(s.sync_copied_bytes == 0u && s.sync_unchanged_bytes == 0u);
}

// #2419: the LRU reclaim runs with address_textures_mutex_ held and asks, per candidate, whether an
// unexecuted command list recorded it. That is a device-wide count lookup: the reclaim costs the same
// with 2 or 256 open lists (it used to gather or search every list's recorded set, ~7 ms a walk in the
// title, while every recording thread waited on the lock).
double time_reclaim_with_open_lists(size_t list_count, uint32_t* evictions, double* lookup_ms) {
    namespace dg = playgta6::gpu::d3d12_guest;
    namespace com = playgta6::guest::com;
    namespace os = playgta6::os;

    TextureBudget& budget = texture_budget();
    budget.reset();
    small_texture_pool().reset();
    large_texture_pool().reset();
    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);
    double elapsed_ms = 0.0;
    {
        dg::DeviceOptions opts{};
        opts.sink = [](const uint8_t*, size_t) {};
        auto device = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        CHECK(device);
        constexpr uint64_t kBudget = 64ull << 20;  // 80% trigger = 51.2 MiB, 68% target = 43.5 MiB
        constexpr uint32_t kFmtRgba8 = 28u;
        budget.set_budget_bytes(kBudget);
        budget.set_base_cap(0);
        budget.set_pressure_mip_cap_enabled(false);
        const uint64_t va_base = dg::Device::kFakeGpuVaBase + 0x10000000ull;
        // 200 cold 256 KiB textures (50 MiB): under the trigger.
        for (uint32_t i = 0; i < 200u; ++i) {
            CHECK(device->ensure_address_texture(va_base + uint64_t{i} * 0x100000ull, kFmtRgba8, 256u, 256u, 1u, 1u,
                                                 0u, GpuTextureDimension::Dim2D, false, false) != 0u);
        }
        for (int f = 0; f < 3; ++f) {
            device->present();
            device->on_frame_presented();
        }
        // A small texture (still under the trigger) takes the frame's advance_present_frame out of the
        // timed create below.
        CHECK(device->ensure_address_texture(va_base + 0x30000000ull, kFmtRgba8, 16u, 16u, 1u, 1u, 0u,
                                             GpuTextureDimension::Dim2D, false, false) != 0u);
        // Open lists holding back resources the reclaim walks past (none of the textures).
        constexpr uint32_t kIdsPerList = 1024;
        std::vector<CommandEncoder> encoders(list_count);
        std::vector<std::unique_ptr<bridge::CommandListBridge>> lists;
        std::vector<uint32_t> ids(kIdsPerList);
        for (size_t l = 0; l < list_count; ++l) {
            lists.push_back(std::make_unique<bridge::CommandListBridge>(device->state_bridge(), encoders[l]));
            for (uint32_t i = 0; i < kIdsPerList; ++i) {
                ids[i] = 0x40000000u + static_cast<uint32_t>(l) * kIdsPerList + i;
                device->state_bridge().note_encoder_resource_used(encoders[l], ids[i]);
            }
        }
        // is_resource_recorded itself costs the same with 2 or 256 open lists (it locked and searched each).
        uint32_t hits = 0;
        const auto l0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < 102400u; ++i) {
            hits += device->state_bridge().is_resource_recorded(0x40000000u + i % (2u * kIdsPerList)) ? 1u : 0u;
        }
        *lookup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - l0).count();
        CHECK(hits == 102400u);
        // A 4 MiB texture crosses the trigger: the reclaim evicts cold textures down to the target.
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(device->ensure_address_texture(va_base + 0x20000000ull, kFmtRgba8, 1024u, 1024u, 1u, 1u, 0u,
                                             GpuTextureDimension::Dim2D, false, false) != 0u);
        elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        *evictions = static_cast<uint32_t>(budget.stats().lru_evictions);
        lists.clear();
    }
    budget.reset();
    small_texture_pool().reset();
    large_texture_pool().reset();
    com::set_guest_memory(nullptr);
    return elapsed_ms;
}

void test_reclaim_cost_independent_of_open_command_lists() {
    double few = 1e30;
    double many = 1e30;
    uint32_t few_evictions = 0;
    uint32_t many_evictions = 0;
    double few_lookup = 1e30;
    double many_lookup = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
        double lookup = 0.0;
        few = std::min(few, time_reclaim_with_open_lists(2, &few_evictions, &lookup));
        few_lookup = std::min(few_lookup, lookup);
        many = std::min(many, time_reclaim_with_open_lists(256, &many_evictions, &lookup));
        many_lookup = std::min(many_lookup, lookup);
    }
    std::printf("reclaim with open lists: 2 lists %.3f ms, 256 lists %.3f ms (%u / %u evictions); "
                "102400 recorded lookups %.2f / %.2f ms\n",
                few, many, few_evictions, many_evictions, few_lookup, many_lookup);
    CHECK(few_evictions > 0u && few_evictions == many_evictions);
    CHECK(many <= few * 3.0 + 2.0);
    CHECK(many_lookup <= few_lookup * 4.0 + 5.0);
}

// #2419: the LRU reclaim decides its victims under address_textures_mutex_ and tears the evicted
// address textures down (bridge unregister, view / bind-group invalidation, DestroyResource) after
// the unlock. `count` cold 64 KiB textures fill ~78% of the budget; a texture of ~20% of it crosses
// the trigger and the reclaim evicts a share of them proportional to `count`.
struct ReclaimTiming {
    double locked_ms = 0.0;  // inside reclaim_texture_budget_locked (address_textures_mutex_ held)
    double total_ms = 0.0;   // the whole ensure_address_texture, teardown after the unlock included
    uint32_t evictions = 0;
    uint64_t deferred = 0;
};

ReclaimTiming time_reclaim_of(uint32_t count) {
    namespace dg = playgta6::gpu::d3d12_guest;
    namespace com = playgta6::guest::com;
    namespace os = playgta6::os;

    TextureBudget& budget = texture_budget();
    budget.reset();
    small_texture_pool().reset();
    large_texture_pool().reset();
    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);
    ReclaimTiming out{};
    {
        dg::DeviceOptions opts{};
        opts.sink = [](const uint8_t*, size_t) {};
        auto device = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        CHECK(device);
        constexpr uint64_t kTexBytes = 64u << 10;  // 128x128 RGBA8
        constexpr uint32_t kFmtRgba8 = 28u;
        const uint64_t budget_bytes = uint64_t{count} * kTexBytes * 100u / 78u;
        budget.set_budget_bytes(budget_bytes);
        budget.set_base_cap(0);
        budget.set_pressure_mip_cap_enabled(false);
        const uint64_t va_base = dg::Device::kFakeGpuVaBase + 0x10000000ull;
        for (uint32_t i = 0; i < count; ++i) {
            CHECK(device->ensure_address_texture(va_base + uint64_t{i} * 0x10000ull, kFmtRgba8, 128u, 128u, 1u, 1u,
                                                 0u, GpuTextureDimension::Dim2D, false, false) != 0u);
        }
        for (int f = 0; f < 3; ++f) {
            device->present();
            device->on_frame_presented();
        }
        CHECK(device->ensure_address_texture(va_base + 0x30000000ull, kFmtRgba8, 16u, 16u, 1u, 1u, 0u,
                                             GpuTextureDimension::Dim2D, false, false) != 0u);
        // A square texture of ~20% of the budget crosses the trigger.
        uint32_t side = 128u;
        while (uint64_t{side} * 2u * side * 2u * 4u <= budget_bytes / 5u) {
            side *= 2u;
        }
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(device->ensure_address_texture(va_base + 0x20000000ull, kFmtRgba8, side, side, 1u, 1u, 0u,
                                             GpuTextureDimension::Dim2D, false, false) != 0u);
        out.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        out.locked_ms = static_cast<double>(device->last_reclaim_locked_ns()) / 1e6;
        out.evictions = static_cast<uint32_t>(budget.stats().lru_evictions);
        out.deferred = device->deferred_address_teardowns();
    }
    budget.reset();
    small_texture_pool().reset();
    large_texture_pool().reset();
    com::set_guest_memory(nullptr);
    return out;
}

void test_reclaim_teardown_runs_after_unlock() {
    ReclaimTiming few{};
    ReclaimTiming many{};
    few.total_ms = many.total_ms = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
        const ReclaimTiming f = time_reclaim_of(200u);
        const ReclaimTiming m = time_reclaim_of(1600u);
        if (f.total_ms < few.total_ms) {
            few = f;
        }
        if (m.total_ms < many.total_ms) {
            many = m;
        }
    }
    std::printf("reclaim of 200 textures: %u evicted, %.3f ms locked / %.3f ms total; "
                "1600 textures: %u evicted, %.3f ms locked / %.3f ms total\n",
                few.evictions, few.locked_ms, few.total_ms, many.evictions, many.locked_ms, many.total_ms);
    CHECK(few.evictions > 0u && many.evictions > few.evictions * 4u);
    // Every evicted address texture was torn down after the unlock, none under it.
    CHECK(few.deferred == few.evictions && many.deferred == many.evictions);
    CHECK(many.locked_ms <= many.total_ms);
}

// #2419: an address texture evicted by a reclaim is torn down after address_textures_mutex_ is
// released. A thread asking for the same addresses meanwhile must get either the still-live texture
// or a new id, never an id whose teardown is pending: every id it holds at the end is registered
// with the bridge and not retired, and every evicted id is gone from the bridge.
void test_ensure_address_texture_during_deferred_teardown() {
    namespace dg = playgta6::gpu::d3d12_guest;
    namespace com = playgta6::guest::com;
    namespace os = playgta6::os;

    TextureBudget& budget = texture_budget();
    budget.reset();
    small_texture_pool().reset();
    large_texture_pool().reset();
    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);
    {
        dg::DeviceOptions opts{};
        opts.sink = [](const uint8_t*, size_t) {};
        auto device = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        CHECK(device);
        constexpr uint32_t kCount = 600u;
        constexpr uint64_t kTexBytes = 64u << 10;
        constexpr uint32_t kFmtRgba8 = 28u;
        budget.set_budget_bytes(uint64_t{kCount} * kTexBytes * 100u / 78u);
        budget.set_base_cap(0);
        budget.set_pressure_mip_cap_enabled(false);
        const uint64_t va_base = dg::Device::kFakeGpuVaBase + 0x10000000ull;
        auto va_of = [&](uint32_t i) { return va_base + uint64_t{i} * 0x10000ull; };
        auto ensure = [&](uint32_t i) {
            return device->ensure_address_texture(va_of(i), kFmtRgba8, 128u, 128u, 1u, 1u, 0u,
                                                  GpuTextureDimension::Dim2D, false, false);
        };
        std::vector<uint32_t> first(kCount);
        for (uint32_t i = 0; i < kCount; ++i) {
            first[i] = ensure(i);
            CHECK(first[i] != 0u);
        }
        for (int f = 0; f < 3; ++f) {
            device->present();
            device->on_frame_presented();
        }
        std::atomic<bool> go{false};
        std::atomic<bool> stop{false};
        std::vector<uint32_t> held(kCount, 0u);
        std::thread reader([&] {
            while (!go.load()) {
                std::this_thread::yield();
            }
            uint32_t i = 0;
            while (!stop.load()) {
                held[i] = ensure(i);
                i = (i + 1u) % kCount;
            }
        });
        go.store(true);
        // Several reclaims while the reader keeps asking for (and re-creating) the evicted ones.
        for (uint32_t k = 0; k < 6u; ++k) {
            CHECK(device->ensure_address_texture(va_base + 0x20000000ull + uint64_t{k} * 0x1000000ull, kFmtRgba8,
                                                 1024u, 1024u, 1u, 1u, 0u, GpuTextureDimension::Dim2D, false,
                                                 false) != 0u);
            device->present();
            device->on_frame_presented();
        }
        stop.store(true);
        reader.join();
        CHECK(device->deferred_address_teardowns() > 0u);
        uint32_t recreated = 0;
        for (uint32_t i = 0; i < kCount; ++i) {
            const uint32_t now = ensure(i);
            bridge::TextureInfo info{};
            CHECK(now != 0u && device->state_bridge().texture_info(now, &info) && !device->state_bridge().retired(now));
            if (now != first[i]) {
                ++recreated;
                CHECK(!device->state_bridge().texture_info(first[i], &info));
                CHECK(device->state_bridge().retired(first[i]));
            }
            if (held[i] != 0u && held[i] != now) {
                // The reader's id was evicted later on: torn down, and never handed out again.
                CHECK(!device->state_bridge().texture_info(held[i], &info));
            }
        }
        CHECK(recreated > 0u);
    }
    budget.reset();
    small_texture_pool().reset();
    large_texture_pool().reset();
    com::set_guest_memory(nullptr);
}
}  // namespace

int main() {
    test_cap_floor();
    test_chain_bytes();
    test_pressure_tiers();
    test_tracker();
    test_host_realloc();
    test_3d_and_array_chain_bytes();
    test_pressure_tiers_and_reclaim_targets();
    test_lru_ordering_pinning_and_age_protection();
    test_working_set_over_budget_is_kept_not_thrashed();
    test_streaming_gigabytes_hysteresis_and_concurrency();
    test_pending_textures_stay_out_of_host_use();
    test_cap_floor_bitwidth_oracle_and_exact_pct_boundaries();
    test_lossless_pressure_mip_cap_disabled();
    test_lossless_default_and_reset();
    test_lossless_768mib_default_budget_reclaim_headroom();
    test_deferred_materialization_triggers_reclaim_and_protects_new();
    test_device_deferred_materialization_reclaims_cold_address_textures();
    test_non_resident_evictable_textures_skipped_by_lru();
    test_min_age_zero_same_frame_fallback_respects_protections();
    test_large_max_candidates_reclaims_small_texture_tail();
    test_note_lru_evicted_to_pending_accounting();
    test_device_evicts_and_rematerializes_cold_placed_and_committed_textures();
    test_resident_bucket_telemetry_and_set_evictable();
    test_filtered_candidate_selection_skips_protected_tail();
    test_device_tail_starvation_closed_frame_flush_and_immediate_create();
    test_browser_wgpu_ring_lru_eviction_msaa_promoted_and_3d_cube();
    test_sync_copy_counters();
    test_reclaim_cost_independent_of_open_command_lists();
    test_reclaim_teardown_runs_after_unlock();
    test_ensure_address_texture_during_deferred_teardown();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_texture_budget: ok");
    return 0;
}
