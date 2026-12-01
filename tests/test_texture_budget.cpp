#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/small_texture_pool.h"
#include "gpu/texture_budget.h"
#include "guest/com_bridge.h"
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

    // Push into Critical tier (>= 92%): id 3 (age 1, NOT current frame 3) becomes eligible in Critical,
    // while a current-frame texture (id 5 at frame 3) and pinned id 1 remain protected!
    t.register_texture(5, 150, /*frame=*/3, /*pinned=*/false, /*evictable=*/true);
    t.note_created(150);  // 950 / 1000 = 95% Critical
    CHECK(t.current_pressure_tier() == BudgetPressureTier::Critical);
    auto cands_crit = t.select_eviction_candidates(/*current_frame=*/3, /*target_bytes=*/0, 64, 2);
    // Target is 950 - 680 = 270 -> selects id 4 (200B) + id 3 (200B) = 400B >= 270B, never id 1, 2, or 5!
    CHECK(cands_crit.size() == 2u);
    CHECK(cands_crit[0].resource_id == 4u);
    CHECK(cands_crit[1].resource_id == 3u);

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
    CHECK(t.pressure_mip_cap_enabled());
    t.set_budget_bytes(1000);
    t.set_pressure_mip_cap_enabled(false);
    CHECK(!t.pressure_mip_cap_enabled());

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

    // reset() restores the default pressure_mip_cap_enabled() == true.
    t.reset();
    CHECK(t.pressure_mip_cap_enabled());
    t.set_budget_bytes(1000);
    t.note_created(950);
    CHECK(t.current_cap() == kTextureCapHigh);
    CHECK(t.cap_with_extra(0) == kTextureCapHigh);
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
    test_streaming_gigabytes_hysteresis_and_concurrency();
    test_pending_textures_stay_out_of_host_use();
    test_cap_floor_bitwidth_oracle_and_exact_pct_boundaries();
    test_lossless_pressure_mip_cap_disabled();
    test_lossless_768mib_default_budget_reclaim_headroom();
    test_deferred_materialization_triggers_reclaim_and_protects_new();
    test_device_deferred_materialization_reclaims_cold_address_textures();
    test_non_resident_evictable_textures_skipped_by_lru();
    test_min_age_zero_same_frame_fallback_respects_protections();
    test_large_max_candidates_reclaims_small_texture_tail();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_texture_budget: ok");
    return 0;
}
