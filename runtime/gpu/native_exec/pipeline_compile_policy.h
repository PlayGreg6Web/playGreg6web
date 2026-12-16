// Pure C++20 policy helpers for deferred pipeline compilation, capture-frame sync-wait,
// multi-frame starvation rescue, and shader-module LRU unpinned headroom.
// Zero Dawn/WebGPU headers so every branch is directly unit-testable on all platforms.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "gpu/native_exec/compile_cap_model.h"

namespace playgta6::gpu::native_exec {

// Maximum hot giant (>= 512 KiB) shaders kept materialized in shader_module_lru ahead of
// Dawn's 2-thread async pipeline pool. Prevents 150+ giant shaders from pinning ~75 MiB WGSL
// (~4.8 GiB Tint AST RAM) while Dawn can only compile 2 at a time.
inline constexpr uint32_t kMaxPreparedHotGiantShaders = 4u;

// Minimum unpinned shader-module headroom preserved in ShaderModuleLru whenever deferred
// pipelines are holding pinned modules, preventing instant thrashing eviction of shared shaders.
inline constexpr size_t kMinUnpinnedLiveShaderModules = 16u;
inline constexpr uint64_t kMinUnpinnedShaderWgslBytes = 2ull << 20;

// Bounded deadlock-free wait ceilings (nanoseconds). Kept safely below the guest's 30 s
// render-thread hang watchdog (`sub_1423CF620`) so cold capture/screenshot frames never stall
// `live_pump` long enough to trip the guest watchdog.
inline constexpr uint64_t kSyncPollSliceNs = 5ull * 1000000ull;           // 5 ms WaitAny/ProcessEvents slice
inline constexpr uint64_t kSlotPollSliceMs = 2ull;                        // 2 ms slot-wait sleep slice
inline constexpr uint64_t kCaptureSlotWaitMaxNs = 5ull * 1000000000ull;   // 5 s per compile slot wait on dump frame
inline constexpr uint64_t kCaptureShaderWaitMaxNs = 6ull * 1000000000ull;
inline constexpr uint64_t kCapturePipeWaitMaxNs = 6ull * 1000000000ull;   // 6 s per pipeline on dump frame
inline constexpr uint64_t kCaptureFrameWaitMaxNs = 10ull * 1000000000ull; // 10 s total dump-frame wait cap (leaves 20 s for encode+dump < 30 s watchdog)
inline constexpr uint64_t kScreenshotPipeWaitMaxNs = 5ull * 1000000000ull;
inline constexpr uint64_t kScreenshotFrameWaitMaxNs = 8ull * 1000000000ull;

// Multi-frame starvation escalation on normal live frames (never silent-skip across 15+ frames,
// while staying bounded <= 500 ms/frame so startup UI never stalls for 40 s).
inline constexpr uint32_t kStarvationSkipFrameThreshold = 2u;
inline constexpr uint64_t kStarvationRescueWaitPerPipeNs = 250ull * 1000000ull;    // 250 ms per escalated pipe
inline constexpr uint64_t kStarvationRescueFrameBudgetNs = 500ull * 1000000ull;    // 500 ms cap per normal frame
inline constexpr uint64_t kStarvationRescueSlotWaitCapNs = 200ull * 1000000ull;    // 200 ms cap waiting for Dawn slot

// Per-frame ceiling for non-synthetic fast-sync compiles on the executor thread.
// When Dawn's blob cache is warm (>= 85% hits, ~2-4 ms per pipeline load), allow a higher budget
// and size ceiling so warm-cache pipelines load directly instead of piling up thousands of
// deferred entries and burning 60-90 s in async_pipeline_wait_ns.
inline constexpr uint64_t kFastSyncFrameBudgetNs = 150ull * 1000000ull;
inline constexpr uint64_t kWarmFastSyncFrameBudgetNs = 400ull * 1000000ull;
inline constexpr uint64_t kWarmFastSyncHotMaxBytes = 96ull * 1024ull;
inline constexpr uint64_t kWarmFastSyncColdMaxBytes = 48ull * 1024ull;

// Single source of truth for BOTH pipeline arrival (`create_*_pipeline2`) AND build (`build_*_pipeline2` /
// `settle_budgeted`): guarantees arrival never bypasses `compile_gated()` only for `build_*_pipeline2` to
// flip `fast_sync` to false and flood `g_gate` with ungated async compiles.
inline constexpr bool fast_sync_allowed_now(bool async_pipelines, bool replaying, bool synthetic, bool hot,
                                            uint64_t total_bytes, uint64_t huge_bytes, uint32_t huge_inflight,
                                            int64_t gate_inflight, uint32_t gate_cap,
                                            uint64_t normal_pipe_budget_spent_ns,
                                            uint64_t fast_sync_frame_budget_ns = kFastSyncFrameBudgetNs) noexcept {
    if (!async_pipelines || replaying) return false;
    if (!synthetic && normal_pipe_budget_spent_ns >= fast_sync_frame_budget_ns) return false;
    return should_fast_sync_for_state(synthetic, hot, total_bytes, huge_bytes, huge_inflight, gate_inflight, gate_cap);
}

// True once Dawn's persistent blob cache has proven >= 85% hits over >= 32 lookups.
// On warm runs DXC does not execute on hits, so both Dawn async threads can drain giant/huge
// pipelines concurrently without cold DXC E_OUTOFMEMORY spikes.
inline constexpr bool blob_cache_is_warm(uint64_t hits, uint64_t misses) noexcept {
    const uint64_t total = hits + misses;
    return hits >= 32u && total > 0u && hits * 20u >= total * 17u;
}

// Hard CompileGate launch guard: never submit a new async pipeline past `gate_cap` even on
// capture/screenshot frames, preventing 70+ deep Dawn FIFO jams and `compile_slot_timeouts`.
inline constexpr bool compile_gate_allows_launch(int64_t gate_inflight, uint32_t gate_cap) noexcept {
    return gate_cap == 0u || gate_inflight < static_cast<int64_t>(gate_cap);
}

struct ScopedBoolFlag {
    bool& target;
    bool prev;
    ScopedBoolFlag(bool& flag, bool next) noexcept : target(flag), prev(flag) { target = next; }
    ~ScopedBoolFlag() noexcept { target = prev; }
};

struct BlobCacheWarmthCache {
    uint64_t last_sample_ns = 0;
    bool warm = false;
    template <class SampleFn>
    bool check(uint64_t now_ns, SampleFn&& sample_hits_misses, uint64_t period_ns = 50ull * 1000000ull) {
        if (last_sample_ns == 0 || now_ns - last_sample_ns >= period_ns) {
            last_sample_ns = now_ns;
            const auto [hits, misses] = sample_hits_misses();
            warm = blob_cache_is_warm(hits, misses);
        }
        return warm;
    }
};

// Read-only match against a sorted `--dump-targets-at` or `--screenshot-at` schedule (never
// mutates shot_next or consumes interactive screenshot requests).
inline bool scheduled_capture_frame_active(const std::vector<uint64_t>& targets, uint64_t frame_count,
                                           bool scene_entered, uint64_t scene_frames_seen,
                                           uint64_t scene_frame_bit) noexcept {
    if (targets.empty()) return false;
    if (std::binary_search(targets.begin(), targets.end(), frame_count)) return true;
    if (scene_entered) {
        const uint64_t next_scene_key = scene_frame_bit | (scene_frames_seen + 1u);
        if (std::binary_search(targets.begin(), targets.end(), next_scene_key)) return true;
    }
    return false;
}

// Keep cold prewarm giant compiles serialized at 1 in-flight to prevent DXC D3D12
// E_OUTOFMEMORY spikes and loading-screen command-queue starvation when compiling
// multiple 512+ KiB deferred-lighting shaders concurrently.
inline constexpr uint32_t effective_cold_giant_cap(bool allow_cold_heavy, uint32_t /*gate_cap*/) noexcept {
    if (!allow_cold_heavy) return 0u;
    return kMaxGiantCompilesInflight;
}

inline constexpr uint32_t effective_cold_huge_cap(bool allow_cold_heavy, uint32_t /*gate_cap*/) noexcept {
    if (!allow_cold_heavy) return 0u;
    return 1u;
}

inline constexpr uint32_t effective_cold_heavy_prep_cap(uint32_t /*gate_cap*/) noexcept {
    return kMaxColdHeavyShadersPrepared;
}

inline constexpr uint32_t effective_cold_giant_cap_for_cache(bool allow_cold_heavy, uint32_t gate_cap,
                                                             bool warm_cache) noexcept {
    if (!allow_cold_heavy) return 0u;
    if (warm_cache && (gate_cap == 0u || gate_cap >= 4u)) return kMaxGiantCompilesWhenIdle;
    return effective_cold_giant_cap(allow_cold_heavy, gate_cap);
}

inline constexpr uint32_t effective_cold_huge_cap_for_cache(bool allow_cold_heavy, uint32_t gate_cap,
                                                            bool warm_cache) noexcept {
    if (!allow_cold_heavy) return 0u;
    if (warm_cache && (gate_cap == 0u || gate_cap >= 4u)) return kMaxHugeCompilesInflight;
    return effective_cold_huge_cap(allow_cold_heavy, gate_cap);
}

inline constexpr uint32_t effective_hot_giant_cap_for_cache(bool has_hot_sub_giant, uint32_t gate_cap,
                                                            bool warm_cache) noexcept {
    if (warm_cache && (gate_cap == 0u || gate_cap >= 4u)) return kMaxGiantCompilesWhenIdle;
    return effective_giant_compile_cap_for_gate(has_hot_sub_giant, gate_cap);
}

inline constexpr uint32_t effective_hot_huge_cap_for_cache(bool has_hot_small, uint32_t gate_cap,
                                                           bool warm_cache) noexcept {
    if (warm_cache && (gate_cap == 0u || gate_cap >= 4u)) return kMaxHugeCompilesInflight;
    return effective_huge_compile_cap_for_gate(true, has_hot_small, gate_cap);
}

inline constexpr bool can_prepare_hot_giant_shader(uint32_t prepared_hot_giants, bool sync_required) noexcept {
    return sync_required || prepared_hot_giants < kMaxPreparedHotGiantShaders;
}

struct ShaderLruEffectiveCap {
    size_t max_live = 0;
    uint64_t max_wgsl_bytes = 0;
};

// Computes effective LRU limits so pinned deferred shaders never force thrashing eviction of
// active/recently-used unpinned shader modules. When nothing is pinned, returns exact inputs.
inline constexpr ShaderLruEffectiveCap effective_shader_lru_cap(size_t base_max_live, uint64_t base_max_wgsl_bytes,
                                                                size_t pinned_live_count,
                                                                uint64_t pinned_live_bytes) noexcept {
    ShaderLruEffectiveCap out{base_max_live, base_max_wgsl_bytes};
    if (pinned_live_count == 0u) return out;
    const size_t min_live = pinned_live_count + kMinUnpinnedLiveShaderModules;
    if (min_live > out.max_live) out.max_live = min_live;
    if (base_max_wgsl_bytes != 0u && pinned_live_bytes > 0u) {
        const uint64_t min_bytes = pinned_live_bytes + kMinUnpinnedShaderWgslBytes;
        if (min_bytes > out.max_wgsl_bytes) out.max_wgsl_bytes = min_bytes;
    }
    return out;
}

enum class PipeWaitMode : uint8_t {
    Normal = 0,
    StarvationRescue = 1,
    ScreenshotSync = 2,
    CaptureSync = 3,
};

struct PipeWaitDecision {
    PipeWaitMode mode = PipeWaitMode::Normal;
    uint64_t wait_ns = 0;
    uint64_t slot_wait_ns = 0;
    bool sync_required = false;
};

inline PipeWaitDecision decide_pipe_wait(bool dump_active, bool screenshot_active, uint64_t screenshot_frame_spent_ns,
                                         bool priority_slot, uint64_t allowance_ns, uint64_t frame_spent_ns,
                                         bool others_waiting, uint32_t prior_timeouts, uint32_t skipped_frames,
                                         uint64_t rescue_frame_spent_ns) noexcept {
    PipeWaitDecision d{};
    if (dump_active && screenshot_frame_spent_ns < kCaptureFrameWaitMaxNs) {
        const uint64_t rem = kCaptureFrameWaitMaxNs - screenshot_frame_spent_ns;
        d.mode = PipeWaitMode::CaptureSync;
        d.wait_ns = std::min(kCapturePipeWaitMaxNs, rem);
        d.slot_wait_ns = std::min(kCaptureSlotWaitMaxNs, d.wait_ns);
        d.sync_required = true;
        return d;
    }
    const bool wait_explicitly_disabled = (allowance_ns == 0u && frame_spent_ns == 0u);
    if (screenshot_active && !wait_explicitly_disabled && screenshot_frame_spent_ns < kScreenshotFrameWaitMaxNs) {
        const uint64_t rem = kScreenshotFrameWaitMaxNs - screenshot_frame_spent_ns;
        d.mode = PipeWaitMode::ScreenshotSync;
        d.wait_ns = std::min(kScreenshotPipeWaitMaxNs, rem);
        d.slot_wait_ns = std::min(kCaptureSlotWaitMaxNs, d.wait_ns);
        d.sync_required = true;
        return d;
    }
    if (wait_explicitly_disabled) {
        return d;
    }
    if (skipped_frames >= kStarvationSkipFrameThreshold && rescue_frame_spent_ns < kStarvationRescueFrameBudgetNs) {
        const uint64_t rem = kStarvationRescueFrameBudgetNs - rescue_frame_spent_ns;
        d.mode = PipeWaitMode::StarvationRescue;
        d.wait_ns = std::min(kStarvationRescueWaitPerPipeNs, rem);
        d.slot_wait_ns = std::min(kStarvationRescueSlotWaitCapNs, d.wait_ns);
        d.sync_required = false;
        return d;
    }
    d.mode = PipeWaitMode::Normal;
    d.wait_ns = effective_async_pipe_wait_ns(allowance_ns, priority_slot, others_waiting, prior_timeouts);
    d.slot_wait_ns = 0u;
    d.sync_required = false;
    return d;
}

// Bounded executor-thread tracker of how many distinct presents a pending/deferred pipeline has
// been skipped on, plus per-frame rescue / screenshot sync budgets.
class PipeStarvationTracker {
public:
    static constexpr size_t kMaxEntries = 4096u;

    struct Record {
        uint64_t last_skip_present = UINT64_MAX;
        uint32_t skipped_frames = 0u;
        uint8_t wait_timeouts = 0u;
    };

    void begin_frame(uint64_t present_index) noexcept {
        if (cur_present_ != present_index) {
            cur_present_ = present_index;
            rescue_spent_ns_ = 0u;
            screenshot_spent_ns_ = 0u;
            fast_sync_spent_ns_ = 0u;
            last_fail_key_ = UINT64_MAX;
        }
    }

    // Suppresses back-to-back duplicate `settle_budgeted()` sleeps when `SetPipeline` /
    // `SetComputePipeline` calls `settle_budgeted()` and then `resolve_budgeted()` -> `await_pipe()`
    // immediately retries the exact same still-deferred slot with zero intervening completions.
    void note_settle_fail(uint64_t key, uint64_t present_index, uint64_t gate_ended,
                          uint64_t workers_completed) noexcept {
        last_fail_key_ = key;
        last_fail_present_ = present_index;
        last_fail_ended_ = gate_ended;
        last_fail_completed_ = workers_completed;
    }

    void clear_settle_fail(uint64_t key) noexcept {
        if (last_fail_key_ == key) last_fail_key_ = UINT64_MAX;
    }

    bool is_recent_settle_fail(uint64_t key, uint64_t present_index, uint64_t gate_ended,
                               uint64_t workers_completed) const noexcept {
        return last_fail_key_ == key && last_fail_present_ == present_index && last_fail_ended_ == gate_ended &&
               last_fail_completed_ == workers_completed;
    }

    uint32_t skipped_frames(uint64_t key) const noexcept {
        auto it = entries_.find(key);
        return it != entries_.end() ? it->second.skipped_frames : 0u;
    }

    uint32_t wait_timeouts(uint64_t key) const noexcept {
        auto it = entries_.find(key);
        return it != entries_.end() ? it->second.wait_timeouts : 0u;
    }

    uint32_t note_skip(uint64_t key, uint64_t present_index) {
        if (entries_.size() >= kMaxEntries && entries_.find(key) == entries_.end()) {
            entries_.clear();
        }
        Record& r = entries_[key];
        if (r.last_skip_present != present_index) {
            r.last_skip_present = present_index;
            if (r.skipped_frames < UINT32_MAX) ++r.skipped_frames;
        }
        return r.skipped_frames;
    }

    uint32_t note_timeout(uint64_t key) {
        if (entries_.size() >= kMaxEntries && entries_.find(key) == entries_.end()) {
            entries_.clear();
        }
        Record& r = entries_[key];
        if (r.wait_timeouts < 255u) ++r.wait_timeouts;
        return r.wait_timeouts;
    }

    void erase(uint64_t key) noexcept { entries_.erase(key); }
    void clear() noexcept {
        entries_.clear();
        rescue_spent_ns_ = 0u;
        screenshot_spent_ns_ = 0u;
        fast_sync_spent_ns_ = 0u;
        last_fail_key_ = UINT64_MAX;
    }

    void charge_rescue(uint64_t ns) noexcept { rescue_spent_ns_ += ns; }
    void charge_screenshot(uint64_t ns) noexcept { screenshot_spent_ns_ += ns; }
    void charge_fast_sync(uint64_t ns) noexcept { fast_sync_spent_ns_ += ns; }
    uint64_t rescue_spent_ns() const noexcept { return rescue_spent_ns_; }
    uint64_t screenshot_spent_ns() const noexcept { return screenshot_spent_ns_; }
    uint64_t fast_sync_spent_ns() const noexcept { return fast_sync_spent_ns_; }

private:
    std::unordered_map<uint64_t, Record> entries_;
    uint64_t cur_present_ = UINT64_MAX;
    uint64_t rescue_spent_ns_ = 0u;
    uint64_t screenshot_spent_ns_ = 0u;
    uint64_t fast_sync_spent_ns_ = 0u;
    uint64_t last_fail_key_ = UINT64_MAX;
    uint64_t last_fail_present_ = UINT64_MAX;
    uint64_t last_fail_ended_ = 0u;
    uint64_t last_fail_completed_ = 0u;
};

// Stable tracking key for an AsyncSlot: deferred slots key by (compute, deferred_id);
// compiling slots key by PendingPipe pointer (non-overlapping high bit 63 = 1).
inline uint64_t deferred_slot_track_key(bool compute, uint32_t deferred_id) noexcept {
    return (compute ? (uint64_t{1} << 32) : 0ull) | uint64_t{deferred_id};
}

inline uint64_t pending_pipe_track_key(const void* pending_ptr) noexcept {
    return (uint64_t{1} << 63) | static_cast<uint64_t>(reinterpret_cast<uintptr_t>(pending_ptr));
}

inline constexpr bool compile_slots_busy_for_bytes(uint64_t bytes, uint32_t gate_cap, bool gate_full,
                                                   uint32_t hot_pipe_cap, uint32_t async_inflight,
                                                   uint32_t giant_inflight, uint32_t giant_cap,
                                                   uint32_t huge_inflight, uint32_t huge_cap,
                                                   uint64_t huge_bytes, uint64_t giant_bytes) noexcept {
    if (gate_cap != 0u && gate_full) return true;
    if (hot_pipe_cap != 0u && async_inflight >= hot_pipe_cap) return true;
    if (bytes >= giant_bytes && giant_inflight >= giant_cap) return true;
    if (bytes >= huge_bytes && huge_inflight >= huge_cap) return true;
    return false;
}

template <class Budget>
inline void charge_wait_decision(PipeWaitMode mode, Budget& pipe_budget, PipeStarvationTracker& tracker,
                                 bool priority_slot, uint64_t dt) noexcept {
    if (mode == PipeWaitMode::Normal) pipe_budget.charge(priority_slot, dt);
    else if (mode == PipeWaitMode::ScreenshotSync || mode == PipeWaitMode::CaptureSync) tracker.charge_screenshot(dt);
    else if (mode == PipeWaitMode::StarvationRescue) tracker.charge_rescue(dt);
}

// Deadlock-free bounded sliced wait loop: runs `step(slice_ns)` until `done()`, `stop()`,
// or `max_ns` elapses. Returns elapsed nanoseconds.
template <class DoneFn, class StopFn, class StepFn, class NowFn>
inline uint64_t run_bounded_wait_slices(uint64_t max_ns, uint64_t slice_ns, DoneFn&& done, StopFn&& stop,
                                        StepFn&& step, NowFn&& now_fn) {
    const uint64_t t0 = now_fn();
    while (!done() && !stop()) {
        const uint64_t elapsed = now_fn() - t0;
        if (elapsed >= max_ns) break;
        const uint64_t slice = std::min(slice_ns, max_ns - elapsed);
        step(slice);
    }
    return now_fn() - t0;
}

struct HotDeferredSummary {
    bool dirty = true;
    size_t render_count = 0;
    size_t compute_count = 0;
    bool has_hot_sub_giant = false;
    bool has_hot_small = false;
    uint32_t prepared_hot_giants = 0;
};

template <class RenderMap, class ComputeMap, class BytesFn>
inline void refresh_hot_deferred_summary(HotDeferredSummary& s, const RenderMap& dr, const ComputeMap& dc,
                                         uint64_t huge_bytes, uint64_t giant_bytes, BytesFn&& wgsl_bytes) {
    if (!s.dirty && s.render_count == dr.size() && s.compute_count == dc.size()) return;
    s.has_hot_sub_giant = false;
    s.has_hot_small = false;
    s.prepared_hot_giants = 0;
    auto scan = [&](const auto& m) {
        for (const auto& [id, d] : m) {
            if (!d.hot) continue;
            const uint64_t b = wgsl_bytes(d.a) + wgsl_bytes(d.b);
            if (b < giant_bytes) s.has_hot_sub_giant = true;
            else if ((!d.a || !d.a->pending) && (!d.b || !d.b->pending)) ++s.prepared_hot_giants;
            if (b < huge_bytes) s.has_hot_small = true;
        }
    };
    scan(dr);
    scan(dc);
    s.render_count = dr.size();
    s.compute_count = dc.size();
    s.dirty = false;
}

struct DeferredCand {
    uint64_t bytes = 0;
    uint32_t hot_hits = 0;
    bool compute = false;
    uint32_t id = 0;
    uint32_t skipped_frames = 0;
};

// Starvation-aware hot candidate band:
//   0: critically starved (>= kStarvationSkipFrameThreshold + 1, 3+ frames) — beats everything.
//   1: non-starved Tier 0 (< huge_bytes, < 128 KiB) — clears fast shaders in ms on frames 1..2.
//   2: starved (>= kStarvationSkipFrameThreshold, 2 frames) — promotes starved Tier 2 giants
//      (e.g. deferred-lighting tile compute shaders) ahead of non-starved Tier 1 (128..512 KiB)
//      so Tier 1 can never lock out Tier 2 across multiple frames.
//   3: non-starved Tier 1 (128..512 KiB)
//   4: non-starved Tier 2 (>= 512 KiB)
inline constexpr int deferred_hot_starvation_band(uint64_t bytes, uint32_t skipped_frames, uint64_t huge_bytes,
                                                  uint64_t giant_bytes) noexcept {
    if (skipped_frames > kStarvationSkipFrameThreshold) return 0;
    const int tier = deferred_size_tier(bytes, huge_bytes, giant_bytes);
    if (tier == 0) return 1;
    if (skipped_frames >= kStarvationSkipFrameThreshold) return 2;
    return tier + 2;
}

inline constexpr bool deferred_hot_precedes_starved(uint64_t a_bytes, uint32_t a_hits, uint32_t a_skipped,
                                                    uint64_t b_bytes, uint32_t b_hits, uint32_t b_skipped,
                                                    uint64_t huge_bytes, uint64_t giant_bytes) noexcept {
    const int ba = deferred_hot_starvation_band(a_bytes, a_skipped, huge_bytes, giant_bytes);
    const int bb = deferred_hot_starvation_band(b_bytes, b_skipped, huge_bytes, giant_bytes);
    if (ba != bb) return ba < bb;
    if ((ba == 0 || ba == 2) && a_skipped != b_skipped) return a_skipped > b_skipped;
    if (ba != 1 && a_hits != b_hits) return a_hits > b_hits;
    return a_bytes < b_bytes;
}

inline void sort_deferred_candidates(std::vector<DeferredCand>& cands, bool want_hot, uint64_t huge_bytes,
                                     uint64_t cold_defer_huge_bytes, uint64_t giant_bytes) {
    std::sort(cands.begin(), cands.end(), [=](const DeferredCand& a, const DeferredCand& b) {
        if (want_hot) {
            if (deferred_hot_precedes_starved(a.bytes, a.hot_hits, a.skipped_frames, b.bytes, b.hot_hits,
                                              b.skipped_frames, huge_bytes, giant_bytes))
                return true;
            if (deferred_hot_precedes_starved(b.bytes, b.hot_hits, b.skipped_frames, a.bytes, a.hot_hits,
                                              a.skipped_frames, huge_bytes, giant_bytes))
                return false;
        } else {
            if (deferred_cold_precedes(a.bytes, b.bytes, cold_defer_huge_bytes)) return true;
            if (deferred_cold_precedes(b.bytes, a.bytes, cold_defer_huge_bytes)) return false;
        }
        if (a.compute != b.compute) return a.compute < b.compute;
        return a.id < b.id;
    });
}

}  // namespace playgta6::gpu::native_exec
