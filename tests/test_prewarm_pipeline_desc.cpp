// Focused unit tests for Wave 10 Track 1:
//   - Canonical prewarm key deduplication (stale DXIL-vs-native shader identity pruning)
//   - Reached-before-unreached warm-list priority ordering with pack_sizes
//   - Prewarm host busy-burst draining without starving live pump backlog
//   - Native executor pipeline compile policy (capture sync, starvation rescue, cold giant caps,
//     hot giant shader-prep cap, shader-module LRU unpinned headroom, bounded wait slices)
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

#include "gpu/native_exec/pipeline_compile_policy.h"
#include "gpu/pipeline_prewarm.h"
#include "gpu/pipeline_prewarm_host.h"
#include "gpu/prewarm_pipeline_desc.h"
#include "gpu/shader_pack_index.h"

namespace {

int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_prewarm_pipeline_desc.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
using namespace playgta6::gpu;
namespace ne = playgta6::gpu::native_exec;

std::vector<uint8_t> make_compute_desc(uint64_t pack_key, uint64_t cs_shader_id, uint32_t rs_id) {
    PrewarmPipelineDesc d{};
    d.kind = kPrewarmKindCompute;
    d.pack_key0 = pack_key;
    d.compute.cs_shader = cs_shader_id;
    d.compute.root_signature_id = rs_id;
    d.has_layout = false;
    return encode_prewarm_pipeline_desc(d);
}

std::vector<uint8_t> make_graphics_desc(uint64_t vs_pack, uint64_t fs_pack, uint64_t vs_id, uint64_t fs_id,
                                        uint8_t rtv_fmt) {
    PrewarmPipelineDesc d{};
    d.kind = kPrewarmKindGraphics;
    d.pack_key0 = vs_pack;
    d.pack_key1 = fs_pack;
    std::memset(&d.graphics, 0, sizeof(d.graphics));
    d.graphics.vs_shader = vs_id;
    d.graphics.ps_shader = fs_id;
    d.graphics.color_target_count = 1;
    d.graphics.color_targets[0].format = static_cast<pso::WgpuTextureFormat>(rtv_fmt);
    d.has_layout = false;
    return encode_prewarm_pipeline_desc(d);
}

std::vector<uint8_t> make_mesh_v5_desc(uint64_t fs_pack, uint64_t fs_id, uint32_t max_verts, uint32_t max_prims,
                                       uint32_t vwords) {
    PrewarmPipelineDesc d{};
    d.kind = kPrewarmKindGraphics;
    d.pack_key0 = fs_pack;
    d.pack_key1 = 0;
    d.has_mesh_vs = true;
    d.mesh_vs_output = {max_verts, max_prims, vwords};
    std::memset(&d.graphics, 0, sizeof(d.graphics));
    d.graphics.vs_shader = bridge::mesh_draw_vertex_identity(d.mesh_vs_output, nullptr);
    d.graphics.ps_shader = fs_id;
    d.graphics.color_target_count = 1;
    d.graphics.color_targets[0].format = static_cast<pso::WgpuTextureFormat>(22);
    return encode_prewarm_pipeline_desc(d);
}

void test_canonical_dedup_prunes_stale_shader_identities() {
    constexpr uint64_t kPackCs = 0x82539bf0bf4bb8beull;
    constexpr uint32_t kRsA = 0xf52a7554u;
    constexpr uint32_t kRsB = 0x99887766u;

    // Run 1 recorded stale DXIL shader identity; Run 2 recorded pack-key identity for the exact
    // same (pack_key0, root_signature_id), plus a second distinct root_signature_id.
    const auto stale_cs = make_compute_desc(kPackCs, 0x668f2222bf337731ull, kRsA);
    const auto fresh_cs = make_compute_desc(kPackCs, kPackCs, kRsA);
    const auto other_rs = make_compute_desc(kPackCs, kPackCs, kRsB);

    PipelinePrewarm seed;
    CHECK(seed.note_title_pipeline_full(kPrewarmKindCompute, kPackCs, 0, stale_cs));
    const std::vector<uint8_t> old_list = seed.save_warm_list();

    PipelinePrewarm run2;
    uint32_t added = 0;
    CHECK(run2.load_warm_list(old_list.data(), old_list.size(), nullptr, &added) && added == 1);
    CHECK(run2.note_title_pipeline_full(kPrewarmKindCompute, kPackCs, 0, fresh_cs));
    CHECK(run2.note_title_pipeline_full(kPrewarmKindCompute, kPackCs, 0, other_rs));
    // Saving must keep fresh_cs + other_rs and prune stale_cs from the unreached tail.
    const std::vector<uint8_t> clean = run2.save_warm_list();

    PipelinePrewarm run3;
    added = 0;
    CHECK(run3.load_warm_list(clean.data(), clean.size(), nullptr, &added) && added == 2);
    PrewarmTask t[4] = {};
    CHECK(run3.take(t, 4) == 2);
    CHECK(*run3.detail_of(t[0].id) == fresh_cs);
    CHECK(*run3.detail_of(t[1].id) == other_rs);

    // Loading a list that already has BOTH fresh and stale entries deduplicates on load too.
    PipelinePrewarm both;
    CHECK(both.note_title_pipeline_full(kPrewarmKindCompute, kPackCs, 0, fresh_cs));
    CHECK(both.note_title_pipeline_full(kPrewarmKindCompute, kPackCs, 0, stale_cs));
    const std::vector<uint8_t> raw_dup = both.save_warm_list();
    PipelinePrewarm dedup;
    added = 0;
    CHECK(dedup.load_warm_list(raw_dup.data(), raw_dup.size(), nullptr, &added) && added == 1);

    // Graphics: same (vs_pack, fs_pack, state) with different volatile vs_id/fs_id deduplicates,
    // while different RTV format stays distinct.
    const auto gfx_fresh = make_graphics_desc(0x101, 0x202, 0x101, 0x202, 22);
    const auto gfx_stale = make_graphics_desc(0x101, 0x202, 0xAAAA, 0xBBBB, 22);
    const auto gfx_other = make_graphics_desc(0x101, 0x202, 0x101, 0x202, 40);
    PipelinePrewarm gsrc;
    CHECK(gsrc.note_title_pipeline_full(kPrewarmKindGraphics, 0x101, 0x202, gfx_fresh));
    CHECK(gsrc.note_title_pipeline_full(kPrewarmKindGraphics, 0x101, 0x202, gfx_stale));
    CHECK(gsrc.note_title_pipeline_full(kPrewarmKindGraphics, 0x101, 0x202, gfx_other));
    const std::vector<uint8_t> gbytes = gsrc.save_warm_list();
    PipelinePrewarm gdst;
    added = 0;
    CHECK(gdst.load_warm_list(gbytes.data(), gbytes.size(), nullptr, &added) && added == 2);

    // v5 mesh-draw graphics: same fs_pack with different mesh_vs_output stays distinct,
    // while same mesh_vs_output with stale ps_shader id deduplicates.
    const auto m1_fresh = make_mesh_v5_desc(0x303, 0x303, 64, 126, 8);
    const auto m1_stale = make_mesh_v5_desc(0x303, 0x999, 64, 126, 8);
    const auto m2_diff = make_mesh_v5_desc(0x303, 0x303, 128, 256, 12);
    PipelinePrewarm msrc;
    CHECK(msrc.note_title_pipeline_full(kPrewarmKindGraphics, 0x303, 0, m1_fresh));
    CHECK(msrc.note_title_pipeline_full(kPrewarmKindGraphics, 0x303, 0, m1_stale));
    CHECK(msrc.note_title_pipeline_full(kPrewarmKindGraphics, 0x303, 0, m2_diff));
    const std::vector<uint8_t> mbytes = msrc.save_warm_list();
    PipelinePrewarm mdst;
    added = 0;
    CHECK(mdst.load_warm_list(mbytes.data(), mbytes.size(), nullptr, &added) && added == 2);
}

void test_reached_prefix_prioritized_ahead_of_unreached_tail_giants() {
    // Run 1 observes 4 full compute pipelines:
    //   100 (820 KiB), 200 (650 KiB), 300 (32 KiB), 400 (790 KiB)
    PipelinePrewarm run1;
    CHECK(run1.note_title_pipeline_full(kPrewarmKindCompute, 100, 0, make_compute_desc(100, 100, 1)));
    CHECK(run1.note_title_pipeline_full(kPrewarmKindCompute, 200, 0, make_compute_desc(200, 200, 1)));
    CHECK(run1.note_title_pipeline_full(kPrewarmKindCompute, 300, 0, make_compute_desc(300, 300, 1)));
    CHECK(run1.note_title_pipeline_full(kPrewarmKindCompute, 400, 0, make_compute_desc(400, 400, 1)));
    const std::vector<uint8_t> list1 = run1.save_warm_list();

    // Run 2 only reaches 200 (650 KiB) and 300 (32 KiB); 100 (820 KiB) and 400 (790 KiB) are unreached tail.
    PipelinePrewarm run2;
    CHECK(run2.load_warm_list(list1.data(), list1.size(), nullptr));
    CHECK(run2.note_title_pipeline_full(kPrewarmKindCompute, 200, 0, make_compute_desc(200, 200, 1)));
    CHECK(run2.note_title_pipeline_full(kPrewarmKindCompute, 300, 0, make_compute_desc(300, 300, 1)));
    const std::vector<uint8_t> list2 = run2.save_warm_list();

    // Header word 3 must carry reached_kept == 2.
    uint32_t header_reached = 0;
    std::memcpy(&header_reached, list2.data() + 12, 4);
    CHECK(header_reached == 2u);

    auto sizes = std::make_shared<ShaderPackSizes>();
    (*sizes)[100] = 820u * 1024u;
    (*sizes)[200] = 650u * 1024u;
    (*sizes)[300] = 32u * 1024u;
    (*sizes)[400] = 790u * 1024u;

    // Run 3 loads with pack_sizes_: reached heavy (200) and reached small (300) MUST queue
    // BEFORE unreached giant tail entries (100 @ 820 KiB, 400 @ 790 KiB)!
    PipelinePrewarm run3;
    run3.set_max_in_flight(8);
    run3.set_pack_sizes(sizes);
    uint32_t added = 0;
    CHECK(run3.load_warm_list(list2.data(), list2.size(), nullptr, &added) && added == 4);
    PrewarmTask tasks[8] = {};
    CHECK(run3.take(tasks, 8) == 4);
    CHECK(tasks[0].key0 == 200);  // reached heavy first
    CHECK(tasks[1].key0 == 300);  // reached small second
    CHECK(tasks[2].key0 == 100);  // unreached 820 KiB third
    CHECK(tasks[3].key0 == 400);  // unreached 790 KiB fourth
}

void test_host_busy_burst_drains_full_pipelines_fast_and_respects_gate() {
    PipelinePrewarm src;
    for (uint64_t k = 1; k <= 8; ++k) {
        CHECK(src.note_title_pipeline_full(kPrewarmKindCompute, k, 0, make_compute_desc(k, k, 1)));
    }
    const std::vector<uint8_t> warm = src.save_warm_list();
    pipeline_prewarm().reset();
    CHECK(pipeline_prewarm().load_warm_list(warm.data(), warm.size(), nullptr));

    std::atomic<int> built{0};
    std::atomic<int> busy_checks{0};
    PrewarmBuilder b;
    b.ready = [] { return true; };
    b.build = [](uint32_t, uint64_t, uint64_t) { return true; };
    b.build_pipeline = [&](uint32_t, uint32_t, uint64_t, uint64_t, const std::vector<uint8_t>&) {
        ++built;
        return PrewarmBuild::Built;
    };
    b.may_build = [] { return false; };
    b.may_build_busy = [&] {
        ++busy_checks;
        return true;
    };
    b.busy_interval_ms = 25;
    b.busy_burst = 4;
    // Explicit busy_burst == 4 drains 8 tasks in 1 interval (~25ms) while re-checking may_build_busy before each task.
    const auto t0 = std::chrono::steady_clock::now();
    prewarm_host_start(b);
    prewarm_host_wait();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    CHECK(built.load() == 8);
    CHECK(busy_checks.load() >= 8);  // re-checked before every single task in the burst
    CHECK(ms < 140);
    CHECK(prewarm_host_report_json().find("\"busy_builds\": 8,") != std::string::npos);
    pipeline_prewarm().reset();
}

void test_compile_policy_capture_sync_and_starvation_rescue() {
    constexpr uint64_t kSceneBit = uint64_t{1} << 63;
    const std::vector<uint64_t> dump_targets = {5u, kSceneBit | 6u, kSceneBit | 22u};
    CHECK(!ne::scheduled_capture_frame_active(dump_targets, 4u, false, 0u, kSceneBit));
    CHECK(ne::scheduled_capture_frame_active(dump_targets, 5u, false, 0u, kSceneBit));
    CHECK(!ne::scheduled_capture_frame_active(dump_targets, 16212u, true, 4u, kSceneBit));
    CHECK(ne::scheduled_capture_frame_active(dump_targets, 16213u, true, 5u, kSceneBit));

    // Cold giant compiles stay serialized at 1 in-flight to prevent DXC D3D12 E_OUTOFMEMORY.
    CHECK(ne::effective_cold_giant_cap(false, 6u) == 0u);
    CHECK(ne::effective_cold_giant_cap(true, 2u) == 1u);
    CHECK(ne::effective_cold_giant_cap(true, 6u) == 1u);
    CHECK(ne::effective_cold_huge_cap(false, 6u) == 0u);
    CHECK(ne::effective_cold_huge_cap(true, 2u) == 1u);
    CHECK(ne::effective_cold_huge_cap(true, 6u) == 1u);
    CHECK(ne::effective_cold_heavy_prep_cap(2u) == 1u);
    CHECK(ne::effective_cold_heavy_prep_cap(6u) == 1u);

    // Hot giant shader prep cap prevents materializing 150+ giant shaders ahead of Dawn's 2 threads.
    CHECK(ne::can_prepare_hot_giant_shader(0u, false));
    CHECK(ne::can_prepare_hot_giant_shader(3u, false));
    CHECK(!ne::can_prepare_hot_giant_shader(4u, false));
    CHECK(ne::can_prepare_hot_giant_shader(10u, true));

    // Shader LRU effective cap: exact base cap when unpinned, guaranteed unpinned headroom when pinned.
    const auto unpinned = ne::effective_shader_lru_cap(32u, 8ull << 20, 0u, 0u);
    CHECK(unpinned.max_live == 32u && unpinned.max_wgsl_bytes == (8ull << 20));
    const auto pinned = ne::effective_shader_lru_cap(32u, 8ull << 20, 40u, 20ull << 20);
    CHECK(pinned.max_live == 40u + ne::kMinUnpinnedLiveShaderModules);
    CHECK(pinned.max_wgsl_bytes == (20ull << 20) + ne::kMinUnpinnedShaderWgslBytes);

    // decide_pipe_wait:
    // 1. Dump capture frame -> CaptureSync unconditionally, even if normal budget spent.
    {
        const auto d = ne::decide_pipe_wait(/*dump=*/true, false, 0u, false, 0u, 500000000ull, true, 5u, 0u, 0u);
        CHECK(d.mode == ne::PipeWaitMode::CaptureSync && d.sync_required);
        CHECK(d.wait_ns == ne::kCapturePipeWaitMaxNs && d.slot_wait_ns == ne::kCaptureSlotWaitMaxNs);
    }
    // 2. Explicitly disabled wait (allow==0 && spent==0) on non-dump frame -> stays 0.
    {
        const auto d = ne::decide_pipe_wait(false, true, 0u, false, 0u, 0u, true, 0u, 5u, 0u);
        CHECK(d.mode == ne::PipeWaitMode::Normal && d.wait_ns == 0u && !d.sync_required);
    }
    // 3. Screenshot frame -> ScreenshotSync bounded by remaining frame budget.
    {
        const auto d = ne::decide_pipe_wait(false, true, ne::kScreenshotFrameWaitMaxNs - 4ull * 1000000000ull, false,
                                            500000000ull, 0u, true, 2u, 0u, 0u);
        CHECK(d.mode == ne::PipeWaitMode::ScreenshotSync && d.sync_required);
        CHECK(d.wait_ns == 4ull * 1000000000ull);
    }
    // 4. Multi-frame skipped normal pipeline -> StarvationRescue bounded per frame.
    {
        const auto d = ne::decide_pipe_wait(false, false, 0u, false, 0u, 500000000ull, true, 1u,
                                            ne::kStarvationSkipFrameThreshold, 0u);
        CHECK(d.mode == ne::PipeWaitMode::StarvationRescue && !d.sync_required);
        CHECK(d.wait_ns == ne::kStarvationRescueWaitPerPipeNs);
        CHECK(d.slot_wait_ns == ne::kStarvationRescueSlotWaitCapNs);
    }
    // 5. StarvationRescue frame budget exhausted -> falls back to Normal.
    {
        const auto d = ne::decide_pipe_wait(false, false, 0u, false, 0u, 500000000ull, true, 1u,
                                            ne::kStarvationSkipFrameThreshold, ne::kStarvationRescueFrameBudgetNs);
        CHECK(d.mode == ne::PipeWaitMode::Normal && d.wait_ns == 0u);
    }

    // PipeStarvationTracker: counts distinct presents, resets frame budgets on new present.
    ne::PipeStarvationTracker tr;
    const uint64_t dk = ne::deferred_slot_track_key(true, 42u);
    const uint64_t pk = ne::pending_pipe_track_key(reinterpret_cast<const void*>(0x1234));
    CHECK(dk != pk);
    tr.begin_frame(100);
    CHECK(tr.note_skip(dk, 100) == 1u);
    CHECK(tr.note_skip(dk, 100) == 1u);  // same present does not double-count
    tr.charge_rescue(1000);
    CHECK(tr.rescue_spent_ns() == 1000u);
    tr.begin_frame(101);
    CHECK(tr.rescue_spent_ns() == 0u);
    CHECK(tr.note_skip(dk, 101) == 2u);
    CHECK(tr.note_timeout(pk) == 1u && tr.wait_timeouts(pk) == 1u);
    tr.erase(dk);
    CHECK(tr.skipped_frames(dk) == 0u);

    // run_bounded_wait_slices: stops on done, stop, or max_ns cleanly.
    uint64_t fake_now = 0;
    int steps = 0;
    const uint64_t dt1 = ne::run_bounded_wait_slices(
        20u, 5u, [&] { return steps >= 3; }, [] { return false; },
        [&](uint64_t s) {
            ++steps;
            fake_now += s;
        },
        [&] { return fake_now; });
    CHECK(steps == 3 && dt1 == 15u);

    steps = 0;
    bool stopped = false;
    const uint64_t dt2 = ne::run_bounded_wait_slices(
        100u, 5u, [] { return false; }, [&] { return stopped; },
        [&](uint64_t s) {
            ++steps;
            fake_now += s;
            if (steps == 2) stopped = true;
        },
        [&] { return fake_now; });
    CHECK(steps == 2 && dt2 == 10u);

    // compile_slots_busy_for_bytes checks gate, async cap, giant cap, huge cap.
    constexpr uint64_t kH = 128u * 1024u, kG = 512u * 1024u;
    CHECK(!ne::compile_slots_busy_for_bytes(64u * 1024u, 6u, false, 4u, 2u, 2u, 2u, 2u, 2u, kH, kG));
    CHECK(ne::compile_slots_busy_for_bytes(kG, 6u, false, 4u, 2u, 2u, 2u, 2u, 2u, kH, kG));
    CHECK(!ne::compile_slots_busy_for_bytes(kG, 6u, false, 4u, 2u, 1u, 2u, 1u, 2u, kH, kG));
    CHECK(ne::compile_slots_busy_for_bytes(kH, 6u, false, 4u, 2u, 0u, 2u, 2u, 2u, kH, kG));
}

void test_wave11_fast_sync_gate_warm_cache_and_starvation_promotion() {
    constexpr uint64_t kH = 128u * 1024u, kC = 256u * 1024u, kG = 512u * 1024u;

    // 1. Unified fast_sync_allowed_now: arrival and build agree once normal_pipe_budget_spent_ns hits cap.
    CHECK(ne::fast_sync_allowed_now(true, false, false, false, 16u * 1024u, kH, 1u, 3, 6u, 0u));
    CHECK(!ne::fast_sync_allowed_now(true, false, false, false, 16u * 1024u, kH, 1u, 3, 6u,
                                    ne::kFastSyncFrameBudgetNs));
    CHECK(!ne::fast_sync_allowed_now(true, false, false, true, 48u * 1024u, kH, 1u, 3, 6u,
                                    ne::kFastSyncFrameBudgetNs));
    // Synthetic helpers stay allowed even past the non-synthetic frame budget.
    CHECK(ne::fast_sync_allowed_now(true, false, true, false, 2048u, kH, 1u, 5, 6u, ne::kFastSyncFrameBudgetNs));
    CHECK(!ne::fast_sync_allowed_now(false, false, true, false, 2048u, kH, 1u, 5, 6u, 0u));
    CHECK(!ne::fast_sync_allowed_now(true, true, true, false, 2048u, kH, 1u, 5, 6u, 0u));

    // 2. Hard CompileGate launch guard never allows oversubscribing gate_cap.
    CHECK(ne::compile_gate_allows_launch(5, 6u));
    CHECK(!ne::compile_gate_allows_launch(6, 6u));
    CHECK(!ne::compile_gate_allows_launch(76, 6u));
    CHECK(ne::compile_gate_allows_launch(99, 0u));

    // 3. Warm blob_cache detection + cache-aware caps (cold stays serialized at 1; warm uses both Dawn threads).
    CHECK(!ne::blob_cache_is_warm(31u, 0u));
    CHECK(ne::blob_cache_is_warm(32u, 0u));
    CHECK(ne::blob_cache_is_warm(7371u, 114u));  // 98.5% warm
    CHECK(!ne::blob_cache_is_warm(80u, 20u));    // 80% < 85%
    CHECK(ne::blob_cache_is_warm(85u, 15u));     // exactly 85%
    CHECK(ne::effective_cold_giant_cap_for_cache(true, 6u, false) == 1u);
    CHECK(ne::effective_cold_giant_cap_for_cache(true, 6u, true) == 2u);
    CHECK(ne::effective_cold_giant_cap_for_cache(true, 2u, true) == 1u);
    CHECK(ne::effective_cold_huge_cap_for_cache(true, 6u, false) == 1u);
    CHECK(ne::effective_cold_huge_cap_for_cache(true, 6u, true) == 2u);
    CHECK(ne::effective_hot_giant_cap_for_cache(true, 6u, false) == 1u);
    CHECK(ne::effective_hot_giant_cap_for_cache(true, 6u, true) == 2u);
    CHECK(ne::effective_hot_huge_cap_for_cache(true, 6u, false) == 1u);
    CHECK(ne::effective_hot_huge_cap_for_cache(true, 6u, true) == 2u);

    ne::BlobCacheWarmthCache wc;
    int samples = 0;
    CHECK(!wc.check(1000u, [&] {
        ++samples;
        return std::pair<uint64_t, uint64_t>{10u, 5u};
    }, 500u));
    CHECK(samples == 1);
    CHECK(!wc.check(1200u, [&] {
        ++samples;
        return std::pair<uint64_t, uint64_t>{100u, 1u};
    }, 500u));
    CHECK(samples == 1);  // cached within period
    CHECK(wc.check(1600u, [&] {
        ++samples;
        return std::pair<uint64_t, uint64_t>{100u, 1u};
    }, 500u));
    CHECK(samples == 2);

    // 4. Starvation-promoted deferred sorting: starved Tier-2 giant (587 KiB, skipped 2 frames) beats
    //    non-starved Tier-1 (180 KiB, skipped 0..1), and 3+-frame starved giant beats even brand-new Tier-0.
    std::vector<ne::DeferredCand> cands = {
        {180u * 1024u, 50u, true, 1u, 0u},  // Tier 1 non-starved
        {587u * 1024u, 6u, true, 2u, 2u},   // Tier 2 starved 2 frames
        {32u * 1024u, 1u, true, 3u, 0u},    // Tier 0 non-starved
        {557u * 1024u, 6u, true, 4u, 3u},   // Tier 2 critically starved 3 frames
    };
    ne::sort_deferred_candidates(cands, true, kH, kC, kG);
    CHECK(cands[0].id == 4u);  // 3-frame starved giant first
    CHECK(cands[1].id == 3u);  // fast Tier 0 second
    CHECK(cands[2].id == 2u);  // 2-frame starved giant beats non-starved Tier 1
    CHECK(cands[3].id == 1u);  // non-starved Tier 1 last

    // 5. PipeStarvationTracker suppresses immediate duplicate settle_budgeted on same present/ended/completed.
    ne::PipeStarvationTracker tr;
    const uint64_t dk = ne::deferred_slot_track_key(true, 99u);
    tr.begin_frame(10u);
    CHECK(!tr.is_recent_settle_fail(dk, 10u, 5u, 7u));
    tr.note_settle_fail(dk, 10u, 5u, 7u);
    CHECK(tr.is_recent_settle_fail(dk, 10u, 5u, 7u));
    CHECK(!tr.is_recent_settle_fail(dk, 10u, 6u, 7u));   // gate completion invalidates
    CHECK(!tr.is_recent_settle_fail(dk, 10u, 5u, 8u));   // worker completion invalidates
    CHECK(!tr.is_recent_settle_fail(dk, 11u, 5u, 7u));   // next present invalidates
    tr.clear_settle_fail(dk);
    CHECK(!tr.is_recent_settle_fail(dk, 10u, 5u, 7u));
}

void test_wave11_prewarm_skips_unreached_and_mod_only_in_live_mode() {
    // Run 1 observes 2 full pipelines (100, 200) and 2 module-only entries (300, 400).
    PipelinePrewarm r1;
    CHECK(r1.note_title_pipeline_full(kPrewarmKindCompute, 100, 0, make_compute_desc(100, 100, 1)));
    CHECK(r1.note_title_pipeline_full(kPrewarmKindCompute, 200, 0, make_compute_desc(200, 200, 1)));
    CHECK(r1.note_title_pipeline(kPrewarmKindCompute, 300, 0));
    CHECK(r1.note_title_pipeline(kPrewarmKindCompute, 400, 0));
    const auto list1 = r1.save_warm_list();

    // Run 2 reaches only 100 and 300 -> 200 (full) and 400 (mod-only) become the unreached tail.
    PipelinePrewarm r2;
    CHECK(r2.load_warm_list(list1.data(), list1.size(), nullptr));
    CHECK(r2.note_title_pipeline_full(kPrewarmKindCompute, 100, 0, make_compute_desc(100, 100, 1)));
    CHECK(r2.note_title_pipeline(kPrewarmKindCompute, 300, 0));
    const auto list2 = r2.save_warm_list();

    // With pack_sizes_, lookahead on reached 100 must NOT promote mod-only (300/400) or unreached (200).
    auto sizes = std::make_shared<ShaderPackSizes>();
    (*sizes)[100] = 600u * 1024u;
    (*sizes)[200] = 700u * 1024u;
    (*sizes)[300] = 40u * 1024u;
    (*sizes)[400] = 40u * 1024u;
    pipeline_prewarm().reset();
    pipeline_prewarm().set_pack_sizes(sizes);
    CHECK(pipeline_prewarm().load_warm_list(list2.data(), list2.size(), nullptr));
    CHECK(pipeline_prewarm().has_full_entries());

    // Live full-pipeline prewarm (build_pipeline + may_build) builds ONLY reached full (100),
    // skipping unreached full (200) and module-only (300, 400) while preserving kept_unreached on save.
    std::vector<uint64_t> built_full;
    std::vector<uint64_t> built_mod;
    PrewarmBuilder b;
    b.ready = [] { return true; };
    b.build = [&](uint32_t, uint64_t k0, uint64_t) {
        built_mod.push_back(k0);
        return true;
    };
    b.build_pipeline = [&](uint32_t, uint32_t, uint64_t k0, uint64_t, const std::vector<uint8_t>&) {
        built_full.push_back(k0);
        return PrewarmBuild::Built;
    };
    b.may_build = [] { return false; };
    b.may_build_busy = [] { return true; };
    b.busy_interval_ms = 5;
    b.busy_burst = 0;  // auto -> 4 when build_pipeline is set
    prewarm_host_start(b);
    prewarm_host_wait();
    CHECK(built_full == std::vector<uint64_t>{100});
    CHECK(built_mod.empty());
    const PrewarmUse u = pipeline_prewarm().use_stats();
    CHECK(u.pipelines_prewarmed == 1u && u.prewarmed == 0u && u.wasted == 0u);
    // Unreached full (200) and module-only entries stay queued and are preserved by save_warm_list().
    const auto saved = pipeline_prewarm().save_warm_list();
    PipelinePrewarm check_saved;
    uint32_t added = 0;
    CHECK(check_saved.load_warm_list(saved.data(), saved.size(), nullptr, &added) && added == 4u);
    pipeline_prewarm().set_pack_sizes(nullptr);
    pipeline_prewarm().reset();
}

}  // namespace

int main() {
    test_canonical_dedup_prunes_stale_shader_identities();
    test_reached_prefix_prioritized_ahead_of_unreached_tail_giants();
    test_host_busy_burst_drains_full_pipelines_fast_and_respects_gate();
    test_compile_policy_capture_sync_and_starvation_rescue();
    test_wave11_fast_sync_gate_warm_cache_and_starvation_promotion();
    test_wave11_prewarm_skips_unreached_and_mod_only_in_live_mode();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_prewarm_pipeline_desc: %d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_prewarm_pipeline_desc: ok");
    return 0;
}
