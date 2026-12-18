// Pure C++20 policy helpers for deferred pipeline compilation, capture-frame sync-wait,
// multi-frame starvation rescue, and shader-module LRU unpinned headroom.
// Zero Dawn/WebGPU headers so every branch is directly unit-testable on all platforms.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include "gpu/native_exec/compile_cap_model.h"

namespace playgta6::gpu::native_exec {

// Maximum hot giant (>= 512 KiB) shaders kept materialized in shader_module_lru ahead of
// Dawn's 2-thread async pipeline pool. Prevents 150+ giant shaders from pinning ~75 MiB WGSL
// (~4.8 GiB Tint AST RAM) while Dawn can only compile 2 at a time.
inline constexpr uint32_t kMaxPreparedHotGiantShaders = 4u;

// Minimum unpinned shader-module headroom preserved in ShaderModuleLru whenever deferred
// pipelines are holding pinned modules, preventing instant thrashing eviction of shared shaders
// while keeping unpinned Tint AST host RAM tightly bounded.
inline constexpr size_t kMinUnpinnedLiveShaderModules = 8u;
inline constexpr uint64_t kMinUnpinnedShaderWgslBytes = 1ull << 20;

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
inline constexpr uint64_t kWarmFastSyncHotUnverifiedMaxBytes = 96ull * 1024ull;
inline constexpr uint64_t kWarmFastSyncHotMaxBytes = 256ull * 1024ull;
inline constexpr uint64_t kWarmFastSyncColdMaxBytes = 48ull * 1024ull;

// Wave 12: Separate warm fast-sync budgets (cold arrivals vs. hot draws/dispatches vs. capture)
// and TDR-safe slow-miss backoff so cold arrivals never starve hot mesh/lighting/tonemap shaders,
// while unverified >= 256 KiB / >= 512 KiB cold giants NEVER run synchronously.
inline constexpr uint64_t kWarmColdFastSyncFrameBudgetNs = 200ull * 1000000ull;
inline constexpr uint64_t kWarmHotFastSyncFrameBudgetNs = 1500ull * 1000000ull;
inline constexpr uint64_t kWarmFastSyncSlowMissNs = 250ull * 1000000ull;
inline constexpr uint64_t kWarmSmallShaderWaitNs = 500ull * 1000000ull;
inline constexpr uint64_t kWarmVerifiedFastSyncMaxBytes = 2ull * 1024ull * 1024ull;

// Wave 12/14: Separated capture-frame budgets (cold giants vs. warm/small drain).
// Worst-case combined (2 s + 6 s = 8 s) stays safely below the ~20 s guest render-thread watchdog (sub_1423CF620),
// while giving hot deferred lighting/GI/post pipelines enough headroom to compile and execute on capture frames.
inline constexpr uint64_t kCaptureColdGiantSlotWaitMaxNs = 500ull * 1000000ull;
inline constexpr uint64_t kCaptureColdGiantPipeWaitMaxNs = 1000ull * 1000000ull;
inline constexpr uint64_t kCaptureColdGiantFrameWaitMaxNs = 2000ull * 1000000ull;
inline constexpr uint64_t kScreenshotColdGiantFrameWaitMaxNs = 1000ull * 1000000ull;
inline constexpr uint64_t kCaptureWarmSlotWaitMaxNs = 500ull * 1000000ull;
inline constexpr uint64_t kCaptureWarmPipeWaitMaxNs = 1500ull * 1000000ull;
inline constexpr uint64_t kCaptureWarmFrameWaitMaxNs = 6000ull * 1000000ull;
inline constexpr uint64_t kScreenshotWarmFrameWaitMaxNs = 5000ull * 1000000ull;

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

// Wave 12: Decoupled fast-sync policy with separate cold/hot/capture budgets and TDR-safe giant guard.
// Unverified >= 256 KiB heavy/giant compiles NEVER fast-sync; tiny/small (<= 64 KiB) hot mesh/world
// shaders and verified-warm pipelines (even > 96 KiB when warm & shaders ready) resolve immediately
// without sitting behind cold giants in Dawn's 2-thread async FIFO.
inline constexpr bool should_fast_sync_decoupled(
    bool async_pipelines, bool replaying, bool synthetic, bool hot, bool capture_frame,
    uint64_t total_bytes, bool warm_cache, bool verified_warm, bool shaders_ready,
    bool slow_miss_backoff, uint32_t huge_inflight, uint32_t cold_heavy_inflight,
    int64_t gate_inflight, uint32_t gate_cap,
    uint64_t cold_fast_sync_spent_ns, uint64_t hot_fast_sync_spent_ns,
    uint64_t capture_warm_spent_ns, uint64_t normal_pipe_budget_spent_ns,
    uint64_t huge_bytes) noexcept {
    if (!async_pipelines || replaying) return false;
    if (synthetic) {
        return should_fast_sync_for_state(true, hot, total_bytes, huge_bytes, huge_inflight, gate_inflight, gate_cap);
    }
    if (total_bytes > kWarmFastSyncHotMaxBytes) {
        return false;
    }
    if (hot) {
        const uint64_t budget = capture_frame ? kCaptureWarmFrameWaitMaxNs : kWarmHotFastSyncFrameBudgetNs;
        const uint64_t spent = capture_frame ? capture_warm_spent_ns : hot_fast_sync_spent_ns;
        if (spent >= budget) return false;
        if (total_bytes <= kFastLanePrioritySmallBytes) {
            return warm_cache || capture_frame || huge_inflight > 0u || cold_heavy_inflight > 0u;
        }
        // 96..256 KiB deferred lighting/world pixel shaders fast-sync ONLY when blob-cache-warm
        // and verified-warm (never blocking the frame on a cold DXC compile).
        if (total_bytes > kWarmFastSyncHotUnverifiedMaxBytes) {
            return warm_cache && verified_warm && !slow_miss_backoff;
        }
        return warm_cache && !slow_miss_backoff && (verified_warm || shaders_ready || capture_frame);
    }
    if (warm_cache && !slow_miss_backoff && cold_fast_sync_spent_ns < kWarmColdFastSyncFrameBudgetNs) {
        if (total_bytes <= kWarmFastSyncColdMaxBytes) return true;
        if (verified_warm && shaders_ready && total_bytes <= kFastLanePrioritySmallBytes) return true;
    }
    return fast_sync_allowed_now(async_pipelines, replaying, false, false, total_bytes, huge_bytes, huge_inflight,
                                 gate_inflight, gate_cap, normal_pipe_budget_spent_ns);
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

struct CaptureBudgetState {
    uint64_t warm_spent_ns = 0;
    uint64_t cold_giant_spent_ns = 0;
};

// Wave 12: Capture-frame wait decision separating the cold-giant wait cap from the warm/small
// pipeline drain budget so 2 stuck cold giants can NEVER burn the capture budget and cascade-drop
// 1,000+ warm 2 ms mesh/G-buffer/lighting/fog/exposure/tonemap pipelines.
inline PipeWaitDecision decide_pipe_wait_classified(bool dump_active, bool screenshot_active, bool is_cold_giant,
                                                    const CaptureBudgetState& capture_budgets, bool priority_slot,
                                                    uint64_t allowance_ns, uint64_t frame_spent_ns, bool others_waiting,
                                                    uint32_t prior_timeouts, uint32_t skipped_frames,
                                                    uint64_t rescue_frame_spent_ns) noexcept {
    PipeWaitDecision d{};
    const bool wait_explicitly_disabled = (allowance_ns == 0u && frame_spent_ns == 0u);
    if (dump_active) {
        if (is_cold_giant) {
            if (capture_budgets.cold_giant_spent_ns < kCaptureColdGiantFrameWaitMaxNs) {
                const uint64_t rem = kCaptureColdGiantFrameWaitMaxNs - capture_budgets.cold_giant_spent_ns;
                d.mode = PipeWaitMode::CaptureSync;
                d.wait_ns = std::min(kCaptureColdGiantPipeWaitMaxNs, rem);
                d.slot_wait_ns = std::min(kCaptureColdGiantSlotWaitMaxNs, d.wait_ns);
                d.sync_required = false;
                return d;
            }
            return d;  // cold-giant capture cap exhausted: fail fast without stalling warm pipelines
        }
        if (capture_budgets.warm_spent_ns < kCaptureWarmFrameWaitMaxNs) {
            const uint64_t rem = kCaptureWarmFrameWaitMaxNs - capture_budgets.warm_spent_ns;
            d.mode = PipeWaitMode::CaptureSync;
            d.wait_ns = std::min(kCaptureWarmPipeWaitMaxNs, rem);
            d.slot_wait_ns = std::min(kCaptureWarmSlotWaitMaxNs, d.wait_ns);
            d.sync_required = true;
            return d;
        }
    }
    if (screenshot_active && !wait_explicitly_disabled) {
        if (is_cold_giant) {
            if (capture_budgets.cold_giant_spent_ns < kScreenshotColdGiantFrameWaitMaxNs) {
                const uint64_t rem = kScreenshotColdGiantFrameWaitMaxNs - capture_budgets.cold_giant_spent_ns;
                d.mode = PipeWaitMode::ScreenshotSync;
                d.wait_ns = std::min(kCaptureColdGiantPipeWaitMaxNs, rem);
                d.slot_wait_ns = std::min(kCaptureColdGiantSlotWaitMaxNs, d.wait_ns);
                d.sync_required = false;
                return d;
            }
            return d;
        }
        if (capture_budgets.warm_spent_ns < kScreenshotWarmFrameWaitMaxNs) {
            const uint64_t rem = kScreenshotWarmFrameWaitMaxNs - capture_budgets.warm_spent_ns;
            d.mode = PipeWaitMode::ScreenshotSync;
            d.wait_ns = std::min(kCaptureWarmPipeWaitMaxNs, rem);
            d.slot_wait_ns = std::min(kCaptureWarmSlotWaitMaxNs, d.wait_ns);
            d.sync_required = true;
            return d;
        }
    }
    return decide_pipe_wait(false, false, 0u, priority_slot, allowance_ns, frame_spent_ns, others_waiting,
                            prior_timeouts, skipped_frames, rescue_frame_spent_ns);
}

// Bounded executor-thread tracker of how many distinct presents a pending/deferred pipeline has
// been skipped on, plus per-key settle-fail isolation and per-frame rescue / capture / fast-sync budgets.
class PipeStarvationTracker {
public:
    static constexpr size_t kMaxEntries = 4096u;

    struct Record {
        uint64_t last_skip_present = UINT64_MAX;
        uint32_t skipped_frames = 0u;
        uint8_t wait_timeouts = 0u;
        uint64_t fail_present = UINT64_MAX;
        uint64_t fail_ended = 0u;
        uint64_t fail_completed = 0u;
    };

    void begin_frame(uint64_t present_index) noexcept {
        if (cur_present_ != present_index) {
            cur_present_ = present_index;
            rescue_spent_ns_ = 0u;
            screenshot_spent_ns_ = 0u;
            capture_warm_spent_ns_ = 0u;
            capture_cold_giant_spent_ns_ = 0u;
            fast_sync_spent_ns_ = 0u;
            cold_fast_sync_spent_ns_ = 0u;
            hot_fast_sync_spent_ns_ = 0u;
            slow_miss_backoff_ = false;
        }
    }

    // Strictly per-pipeline-key settle-fail suppression: prevents duplicate back-to-back sleeps on
    // the exact same still-deferred key while NEVER suppressing unrelated warm pipelines when a
    // different giant timed out.
    void note_settle_fail(uint64_t key, uint64_t present_index, uint64_t gate_ended,
                          uint64_t workers_completed) {
        if (entries_.size() >= kMaxEntries && entries_.find(key) == entries_.end()) {
            entries_.clear();
        }
        Record& r = entries_[key];
        r.fail_present = present_index;
        r.fail_ended = gate_ended;
        r.fail_completed = workers_completed;
    }

    void clear_settle_fail(uint64_t key) noexcept {
        auto it = entries_.find(key);
        if (it != entries_.end()) it->second.fail_present = UINT64_MAX;
    }

    bool is_recent_settle_fail(uint64_t key, uint64_t present_index, uint64_t gate_ended,
                               uint64_t workers_completed) const noexcept {
        auto it = entries_.find(key);
        if (it == entries_.end()) return false;
        const Record& r = it->second;
        return r.fail_present == present_index && r.fail_ended == gate_ended &&
               r.fail_completed == workers_completed;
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
        capture_warm_spent_ns_ = 0u;
        capture_cold_giant_spent_ns_ = 0u;
        fast_sync_spent_ns_ = 0u;
        cold_fast_sync_spent_ns_ = 0u;
        hot_fast_sync_spent_ns_ = 0u;
        slow_miss_backoff_ = false;
    }

    void charge_rescue(uint64_t ns) noexcept { rescue_spent_ns_ += ns; }
    void charge_screenshot(uint64_t ns) noexcept { screenshot_spent_ns_ += ns; }
    void charge_capture_warm(uint64_t ns) noexcept {
        capture_warm_spent_ns_ += ns;
        screenshot_spent_ns_ += ns;
    }
    void charge_capture_cold_giant(uint64_t ns) noexcept { capture_cold_giant_spent_ns_ += ns; }
    void charge_fast_sync(uint64_t ns) noexcept { fast_sync_spent_ns_ += ns; }
    void charge_cold_fast_sync(uint64_t ns) noexcept {
        cold_fast_sync_spent_ns_ += ns;
        fast_sync_spent_ns_ += ns;
    }
    void charge_hot_fast_sync(uint64_t ns) noexcept {
        hot_fast_sync_spent_ns_ += ns;
        fast_sync_spent_ns_ += ns;
    }
    void note_slow_miss() noexcept { slow_miss_backoff_ = true; }

    uint64_t rescue_spent_ns() const noexcept { return rescue_spent_ns_; }
    uint64_t screenshot_spent_ns() const noexcept { return screenshot_spent_ns_; }
    uint64_t capture_warm_spent_ns() const noexcept { return capture_warm_spent_ns_; }
    uint64_t capture_cold_giant_spent_ns() const noexcept { return capture_cold_giant_spent_ns_; }
    CaptureBudgetState capture_budgets() const noexcept {
        return CaptureBudgetState{capture_warm_spent_ns_, capture_cold_giant_spent_ns_};
    }
    uint64_t fast_sync_spent_ns() const noexcept { return fast_sync_spent_ns_; }
    uint64_t cold_fast_sync_spent_ns() const noexcept { return cold_fast_sync_spent_ns_; }
    uint64_t hot_fast_sync_spent_ns() const noexcept { return hot_fast_sync_spent_ns_; }
    bool slow_miss_backoff() const noexcept { return slow_miss_backoff_; }

private:
    std::unordered_map<uint64_t, Record> entries_;
    uint64_t cur_present_ = UINT64_MAX;
    uint64_t rescue_spent_ns_ = 0u;
    uint64_t screenshot_spent_ns_ = 0u;
    uint64_t capture_warm_spent_ns_ = 0u;
    uint64_t capture_cold_giant_spent_ns_ = 0u;
    uint64_t fast_sync_spent_ns_ = 0u;
    uint64_t cold_fast_sync_spent_ns_ = 0u;
    uint64_t hot_fast_sync_spent_ns_ = 0u;
    bool slow_miss_backoff_ = false;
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

template <class Budget>
inline void charge_wait_decision_classified(PipeWaitMode mode, Budget& pipe_budget, PipeStarvationTracker& tracker,
                                            bool priority_slot, bool is_cold_giant, uint64_t dt) noexcept {
    if (mode == PipeWaitMode::Normal) {
        pipe_budget.charge(priority_slot, dt);
    } else if (mode == PipeWaitMode::ScreenshotSync || mode == PipeWaitMode::CaptureSync) {
        if (is_cold_giant) tracker.charge_capture_cold_giant(dt);
        else tracker.charge_capture_warm(dt);
    } else if (mode == PipeWaitMode::StarvationRescue) {
        tracker.charge_rescue(dt);
    }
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
    bool mesh_output = false;
    bool fullscreen = false;
    bool verified_warm = false;
};

struct PendingPipeMeta {
    uint64_t total_bytes = 0;
    bool cold_heavy = false;
    bool fast_lane = false;
    bool verified_warm = false;
};

class PendingPipeMetaTable {
public:
    static constexpr size_t kMaxEntries = 8192u;
    void put(const void* key, PendingPipeMeta m) {
        if (!key) return;
        if (map_.size() >= kMaxEntries && map_.find(key) == map_.end()) map_.clear();
        map_[key] = m;
    }
    const PendingPipeMeta* find(const void* key) const noexcept {
        if (!key) return nullptr;
        auto it = map_.find(key);
        return it != map_.end() ? &it->second : nullptr;
    }
    void erase(const void* key) noexcept {
        if (key) map_.erase(key);
    }
    void clear() noexcept { map_.clear(); }
    size_t size() const noexcept { return map_.size(); }

private:
    std::unordered_map<const void*, PendingPipeMeta> map_;
};

class WarmProvenanceCache {
public:
    static constexpr size_t kMaxEntries = 4096u;
    template <class ProbeFn>
    bool check(uint64_t hash, ProbeFn&& probe) {
        if (hash == 0u) return true;
        auto it = cache_.find(hash);
        if (it != cache_.end()) return it->second;
        const bool ok = probe(hash);
        if (ok) {  // cache positive warm-list hits; unverified hashes may become prewarmed later
            if (cache_.size() >= kMaxEntries) cache_.clear();
            cache_[hash] = true;
        }
        return ok;
    }
    void clear() noexcept { cache_.clear(); }

private:
    std::unordered_map<uint64_t, bool> cache_;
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

// Wave 12/15 priority ordering:
//   Hot:
//     0: Live-skipped (`skipped_frames > 0`) fast-lane pipelines (any fast-lane size, including
//        150-400 KiB deferred-lighting render pipelines) — beats all never-skipped pipelines!
//     1: Never-skipped small priority/mesh/compute shaders (<= 64 KiB, mesh_output || fullscreen || compute)
//     2: Never-skipped remaining Tier-0 small shaders (< 128 KiB)
//     3: Never-skipped medium / verified-warm world/lighting/fog/exposure/tonemap fast-lane pipelines
//     4: Critically starved (> 2 frames) cold heavy/giant shaders
//     5: Starved (2 frames) cold heavy/giant shaders
//     6: Live-skipped (1 frame) cold heavy/giant shaders — beats never-skipped cold heavy/giant
//     7: Unskipped cold heavy/giant shaders (always LAST)
//   Cold:
//     0: Small <= 64 KiB (mesh/fullscreen first, then shortest)
//     1: Medium < 256 KiB or verified-warm fast-lane (shortest first)
//     2: Cold heavy/giant >= 256 KiB (always LAST, never blocking small/warm shaders)
inline constexpr int deferred_hot_priority_band(const DeferredCand& c, bool warm_cache, uint64_t huge_bytes) noexcept {
    const bool fast_lane = is_fast_lane_pipeline(c.bytes, warm_cache, c.verified_warm);
    const bool warm_verified = warm_cache && c.verified_warm;
    if ((fast_lane || warm_verified) && c.skipped_frames > 0u) return 0;
    if (c.bytes <= kFastLanePrioritySmallBytes && (c.mesh_output || c.fullscreen || c.compute)) return 1;
    if (c.bytes < huge_bytes) return 2;
    if (fast_lane || warm_verified) return 3;
    if (c.skipped_frames > kStarvationSkipFrameThreshold) return 4;
    if (c.skipped_frames >= kStarvationSkipFrameThreshold) return 5;
    if (c.skipped_frames > 0u) return 6;
    return 7;
}

inline constexpr bool deferred_hot_precedes_priority(const DeferredCand& a, const DeferredCand& b, bool warm_cache,
                                                     uint64_t huge_bytes) noexcept {
    const int ba = deferred_hot_priority_band(a, warm_cache, huge_bytes);
    const int bb = deferred_hot_priority_band(b, warm_cache, huge_bytes);
    if (ba != bb) return ba < bb;
    const bool pa = a.mesh_output || a.fullscreen;
    const bool pb = b.mesh_output || b.fullscreen;
    if (ba == 0) {
        if (a.skipped_frames != b.skipped_frames) return a.skipped_frames > b.skipped_frames;
        if (a.hot_hits != b.hot_hits) return a.hot_hits > b.hot_hits;
        if (pa != pb) return pa;
        return a.bytes < b.bytes;
    }
    if ((ba == 1 || ba == 2 || ba == 3) && pa != pb) return pa;
    if (a.skipped_frames != b.skipped_frames) return a.skipped_frames > b.skipped_frames;
    if (ba >= 3 && a.hot_hits != b.hot_hits) return a.hot_hits > b.hot_hits;
    if (ba >= 4 && pa != pb) return pa;
    return a.bytes < b.bytes;
}

inline constexpr int deferred_cold_priority_band(const DeferredCand& c, bool warm_cache) noexcept {
    if (c.bytes <= kFastLanePrioritySmallBytes) return 0;
    if (is_fast_lane_pipeline(c.bytes, warm_cache, c.verified_warm)) return 1;
    return 2;
}

inline constexpr bool deferred_cold_precedes_fast_first(const DeferredCand& a, const DeferredCand& b,
                                                        bool warm_cache) noexcept {
    const int ba = deferred_cold_priority_band(a, warm_cache);
    const int bb = deferred_cold_priority_band(b, warm_cache);
    if (ba != bb) return ba < bb;
    const bool pa = a.mesh_output || a.fullscreen;
    const bool pb = b.mesh_output || b.fullscreen;
    if (pa != pb) return pa;
    return a.bytes < b.bytes;
}

inline void sort_deferred_candidates_v2(std::vector<DeferredCand>& cands, bool want_hot, bool warm_cache,
                                        uint64_t huge_bytes) {
    std::sort(cands.begin(), cands.end(), [=](const DeferredCand& a, const DeferredCand& b) {
        if (want_hot) {
            if (deferred_hot_precedes_priority(a, b, warm_cache, huge_bytes)) return true;
            if (deferred_hot_precedes_priority(b, a, warm_cache, huge_bytes)) return false;
        } else {
            if (deferred_cold_precedes_fast_first(a, b, warm_cache)) return true;
            if (deferred_cold_precedes_fast_first(b, a, warm_cache)) return false;
        }
        if (a.compute != b.compute) return a.compute < b.compute;
        return a.id < b.id;
    });
}

// Wave 14: During loading/menu/intro frames (`!scene_entered`), aggressively drain cold deferred
// pipelines up to `gate_cap` (reserving at most 1 slot for active shader workers when `gate_cap > 2`)
// so world/skinning/lighting/GI pipelines compile ahead of gameplay instead of leaving `g_gate` idle.
inline constexpr uint32_t effective_deferred_drain_pipe_cap(uint32_t gate_cap, uint32_t shader_worker_threads,
                                                            bool want_hot, bool warm_cache,
                                                            bool scene_entered) noexcept {
    if (want_hot || scene_entered) {
        return effective_async_pipeline_cap_for_cache(gate_cap, shader_worker_threads, want_hot, warm_cache);
    }
    if (gate_cap == 0u) return 0u;
    if (gate_cap <= 2u) return 1u;
    const uint32_t reserve = shader_worker_threads > 0u ? 1u : 0u;
    return gate_cap > reserve ? (gate_cap - reserve) : 1u;
}

// Wave 14: Picks the highest-priority cold-heavy candidate in sorted `cands` for the idle 1-slot
// cold-heavy lane BEFORE fast-lane fills `gate_inflight` to `cold_giant_gate_ceiling(gate_cap)`.
// Prevents continuous fast-lane arrivals from starving hot deferred lighting/GI pipelines while
// strictly preserving the 1-in-flight cap so Dawn's 2nd worker thread stays open for fast-lane.
inline size_t pick_cold_heavy_lane_candidate(const std::vector<DeferredCand>& cands, bool warm_cache,
                                             uint32_t cold_heavy_inflight, int64_t gate_inflight,
                                             uint32_t gate_cap, uint64_t cold_defer_huge_bytes,
                                             uint64_t giant_bytes) noexcept {
    if (cold_heavy_inflight >= kMaxColdHeavyLaneInflight) return cands.size();
    const uint32_t ceiling = cold_giant_gate_ceiling(gate_cap);
    if (ceiling != 0u && gate_inflight >= static_cast<int64_t>(ceiling)) return cands.size();
    for (size_t i = 0; i < cands.size(); ++i) {
        if (is_cold_heavy_pipeline(cands[i].bytes, warm_cache, cands[i].verified_warm,
                                   cold_defer_huge_bytes, giant_bytes)) {
            return i;
        }
    }
    return cands.size();
}

// Wave 15: Live-skipped cold-heavy lane selector for `pump_deferred`.
// Normal cold-heavy pipelines respect `cold_giant_gate_ceiling(gate_cap)` (e.g. 4 on cap=6).
// When a hot cold-heavy lighting/GI pipeline has ALREADY been skipped by live draws/dispatches
// (`skipped_frames > 0`), allows the single cold-heavy lane (`cold_heavy_inflight == 0`,
// `giant_inflight < kMaxGiantCompilesInflight`) to launch while `gate_inflight < gate_cap`,
// leaving the 2 reserved fast-lane slots up to `hard_compile_gate_limit(gate_cap)` untouched.
inline size_t pick_deferred_drain_cold_heavy_candidate(
    const std::vector<DeferredCand>& cands, bool want_hot, bool warm_cache,
    uint32_t cold_heavy_inflight, uint32_t giant_inflight, uint32_t giant_cap,
    uint32_t huge_inflight, uint32_t huge_cap, uint32_t async_pipe_cap, uint32_t async_inflight,
    int64_t gate_inflight, uint32_t gate_cap, uint64_t huge_bytes,
    uint64_t cold_defer_huge_bytes, uint64_t giant_bytes) noexcept {
    if (!compile_gate_hard_allows_launch(gate_inflight, gate_cap)) return cands.size();
    if (gate_cap != 0u && gate_inflight >= static_cast<int64_t>(gate_cap)) return cands.size();
    if (cold_heavy_inflight >= kMaxColdHeavyLaneInflight) return cands.size();
    if (async_pipe_cap != 0u && async_inflight >= async_pipe_cap) return cands.size();
    const uint32_t ceiling = cold_giant_gate_ceiling(gate_cap);
    const bool above_ceiling = ceiling != 0u && gate_inflight >= static_cast<int64_t>(ceiling);
    if (above_ceiling && !want_hot) return cands.size();
    const uint32_t eff_giant_cap = above_ceiling ? std::min(giant_cap, kMaxGiantCompilesInflight) : giant_cap;
    for (size_t i = 0; i < cands.size(); ++i) {
        const DeferredCand& c = cands[i];
        if (!is_cold_heavy_pipeline(c.bytes, warm_cache, c.verified_warm, cold_defer_huge_bytes, giant_bytes)) continue;
        if (above_ceiling && c.skipped_frames == 0u) continue;
        if (c.bytes >= giant_bytes && giant_inflight >= eff_giant_cap) continue;
        if (c.bytes >= huge_bytes && huge_inflight >= huge_cap) continue;
        return i;
    }
    return cands.size();
}

// Wave 15: Prioritized two-queue pipeline replay scheduling (zero `.pg6r` format changes).
// Partitions loaded replay records into:
//   - `giant_order`: `>= giant_bytes` (512 KiB) GI/lighting giants in ascending record order,
//     drained strictly 1-at-a-time (`kMaxGiantCompilesInflight = 1`) without blocking other workers;
//   - `non_giant_order`: `128..512 KiB` medium-heavy lighting/world pipelines FIRST, then
//     `64..128 KiB`, then `< 64 KiB` small/UI pipelines, so 3D world lighting compiles ahead of
//     thousands of menu/startup shaders.
struct ReplayScheduleEntry {
    size_t record_index = 0;
    uint64_t total_bytes = 0;
    bool is_compute = false;
};

struct ReplayPriorityQueues {
    std::vector<size_t> giant_order;
    std::vector<size_t> non_giant_order;
};

inline ReplayPriorityQueues build_replay_priority_queues(
    const std::vector<ReplayScheduleEntry>& entries,
    uint64_t huge_bytes = 128u * 1024u,
    uint64_t giant_bytes = 512u * 1024u,
    uint64_t small_priority_bytes = 64u * 1024u,
    uint64_t slow_heavy_bytes = 256u * 1024u) {
    ReplayPriorityQueues q;
    std::vector<size_t> lighting_med;
    std::vector<size_t> mid_small;
    std::vector<size_t> tiny;
    std::vector<size_t> slow_heavy;
    for (const ReplayScheduleEntry& e : entries) {
        if (e.total_bytes >= giant_bytes) q.giant_order.push_back(e.record_index);
        else if (e.total_bytes >= slow_heavy_bytes) slow_heavy.push_back(e.record_index);
        else if (e.total_bytes >= huge_bytes) lighting_med.push_back(e.record_index);
        else if (e.total_bytes >= small_priority_bytes) mid_small.push_back(e.record_index);
        else tiny.push_back(e.record_index);
    }
    // Interleave 4 fast (<128 KiB: 64..128 KiB skinning/world first, then <64 KiB) : 1 lighting
    // (128..256 KiB) so fast skinning/character/world pipelines (e.g. 109 KiB 4-bone skinning CS)
    // are never starved behind hundreds of cold 128..256 KiB shaders, while deferred lighting
    // shaders still warm up steadily ahead of the 256..512 KiB slow-heavy tail.
    std::vector<size_t> fast;
    fast.reserve(mid_small.size() + tiny.size());
    fast.insert(fast.end(), mid_small.begin(), mid_small.end());
    fast.insert(fast.end(), tiny.begin(), tiny.end());
    q.non_giant_order.reserve(lighting_med.size() + fast.size() + slow_heavy.size());
    size_t fi = 0, li = 0;
    while (fi < fast.size() || li < lighting_med.size()) {
        for (size_t k = 0; k < 4u && fi < fast.size(); ++k) q.non_giant_order.push_back(fast[fi++]);
        if (li < lighting_med.size()) q.non_giant_order.push_back(lighting_med[li++]);
    }
    q.non_giant_order.insert(q.non_giant_order.end(), slow_heavy.begin(), slow_heavy.end());
    return q;
}

// Wave 15: Size-aware retained replay pipeline slot selection (RAM-bounded at `cap`, protecting
// heavy >= 128 KiB lighting and >= 512 KiB GI pipelines from being evicted by subsequent small/UI
// pipelines in the replay tail). Returns slot index to write/replace, or `SIZE_MAX` when `cap` is
// full of heavier pipelines and the incoming small pipeline should not evict them.
inline size_t replay_retain_slot_select(std::vector<uint64_t>& slot_bytes, size_t& small_cursor,
                                        size_t& heavy_cursor, size_t cap, uint64_t new_bytes,
                                        uint64_t heavy_bytes = 128u * 1024u,
                                        uint64_t giant_bytes = 512u * 1024u) {
    if (cap == 0u) return SIZE_MAX;
    if (slot_bytes.size() < cap) {
        slot_bytes.push_back(new_bytes);
        return slot_bytes.size() - 1u;
    }
    // 1) Always evict a small (< heavy_bytes) slot first, round-robin.
    for (size_t step = 0; step < cap; ++step) {
        const size_t idx = (small_cursor + step) % cap;
        if (slot_bytes[idx] < heavy_bytes) {
            slot_bytes[idx] = new_bytes;
            small_cursor = (idx + 1u) % cap;
            return idx;
        }
    }
    // 2) All slots hold heavy pipelines: never let a small pipeline evict a heavy/lighting pipeline.
    if (new_bytes < heavy_bytes) return SIZE_MAX;
    // 3) If incoming is a giant (>= giant_bytes), prefer evicting a non-giant heavy slot first.
    if (new_bytes >= giant_bytes) {
        for (size_t step = 0; step < cap; ++step) {
            const size_t idx = (heavy_cursor + step) % cap;
            if (slot_bytes[idx] < giant_bytes) {
                slot_bytes[idx] = new_bytes;
                heavy_cursor = (idx + 1u) % cap;
                return idx;
            }
        }
    }
    // 4) Otherwise evict round-robin among heavy slots (never evicting a giant for a non-giant).
    if (new_bytes < giant_bytes) {
        for (size_t step = 0; step < cap; ++step) {
            const size_t idx = (heavy_cursor + step) % cap;
            if (slot_bytes[idx] < giant_bytes) {
                slot_bytes[idx] = new_bytes;
                heavy_cursor = (idx + 1u) % cap;
                return idx;
            }
        }
        return SIZE_MAX;
    }
    const size_t idx = heavy_cursor % cap;
    slot_bytes[idx] = new_bytes;
    heavy_cursor = (idx + 1u) % cap;
    return idx;
}

// Wave 15: Scales multi-thread replay workers to 3-4 on >= 8-core hosts for large replay files
// (>= 256 records) while preserving 0/1-thread configs, WARP fallback-adapter budgets, and
// strict `clamp_to_compile_cap` enforcement.
inline constexpr uint32_t effective_replay_worker_count(uint32_t requested, uint32_t hw_threads,
                                                        uint32_t gate_cap, size_t loaded_records,
                                                        bool force_fallback_adapter) noexcept {
    if (requested == 0u) return 0u;
    uint32_t target = requested;
    if (!force_fallback_adapter && requested >= 2u && loaded_records >= 256u) {
        if (hw_threads >= 16u && target < 4u) target = 4u;
        else if (hw_threads >= 8u && target < 3u) target = 3u;
    }
    return clamp_to_compile_cap(target, gate_cap);
}

// Wave 14: Replay worker compile-gate admission — enforces `hard_compile_gate_limit(gate_cap)` and
// `gate_cap`, yields a slot to active title compiles, and keeps replay giants below
// `cold_giant_gate_ceiling(gate_cap)` and `kMaxGiantCompilesInflight`.
inline constexpr bool replay_can_acquire_gate_slot(int64_t gate_inflight, uint32_t gate_cap,
                                                   int64_t compile_pending, bool is_giant,
                                                   uint32_t giant_inflight) noexcept {
    if (!compile_gate_hard_allows_launch(gate_inflight, gate_cap)) return false;
    if (gate_cap != 0u && gate_inflight >= static_cast<int64_t>(gate_cap)) return false;
    if (gate_cap >= 3u && compile_pending > 0 && gate_inflight + 1 >= static_cast<int64_t>(gate_cap)) {
        return false;
    }
    if (is_giant) {
        if (giant_inflight >= kMaxGiantCompilesInflight) return false;
        const uint32_t ceiling = cold_giant_gate_ceiling(gate_cap);
        if (gate_cap >= 4u && gate_inflight >= static_cast<int64_t>(ceiling)) return false;
    }
    return true;
}

template <class T>
inline bool try_acquire_capped_slot(std::atomic<T>& counter, T limit) noexcept {
    T cur = counter.load(std::memory_order_relaxed);
    do {
        if (cur >= limit) return false;
    } while (!counter.compare_exchange_weak(cur, static_cast<T>(cur + 1), std::memory_order_relaxed));
    return true;
}

// Per-device decoupled lane counters (device-loss safe: late callbacks only decrement their own
// shared_ptr, never poisoning a recreated device; any leaked async pending count is reclaimed on recovery).
struct ExecLaneCounters {
    std::shared_ptr<std::atomic<uint32_t>> fast_lane;
    std::shared_ptr<std::atomic<uint32_t>> cold_heavy;
    std::shared_ptr<std::atomic<int64_t>> live_async;
    const void* device_key = nullptr;
    uint64_t recovery_epoch = 0;

    bool ensure(const void* dev, uint64_t epoch, std::atomic<int64_t>* compile_pending = nullptr) {
        if (!fast_lane || !cold_heavy || !live_async || device_key != dev || recovery_epoch != epoch) {
            if (compile_pending && live_async) {
                const int64_t leaked = live_async->exchange(0, std::memory_order_relaxed);
                if (leaked > 0) compile_pending->fetch_sub(leaked, std::memory_order_relaxed);
            }
            fast_lane = std::make_shared<std::atomic<uint32_t>>(0u);
            cold_heavy = std::make_shared<std::atomic<uint32_t>>(0u);
            live_async = std::make_shared<std::atomic<int64_t>>(0);
            device_key = dev;
            recovery_epoch = epoch;
            return true;
        }
        return false;
    }
    uint32_t fast_lane_count() const noexcept { return fast_lane ? fast_lane->load(std::memory_order_relaxed) : 0u; }
    uint32_t cold_heavy_count() const noexcept { return cold_heavy ? cold_heavy->load(std::memory_order_relaxed) : 0u; }
    int64_t live_async_count() const noexcept { return live_async ? live_async->load(std::memory_order_relaxed) : 0; }
};

inline void release_device_async_pending(const std::shared_ptr<std::atomic<int64_t>>& live_async,
                                         std::atomic<int64_t>& compile_pending) noexcept {
    if (!live_async) {
        compile_pending.fetch_sub(1, std::memory_order_relaxed);
        return;
    }
    int64_t cur = live_async->load(std::memory_order_relaxed);
    while (cur > 0 && !live_async->compare_exchange_weak(cur, cur - 1, std::memory_order_relaxed)) {}
    if (cur > 0) compile_pending.fetch_sub(1, std::memory_order_relaxed);
}

// Deadlock-free hard compile-gate waiter: pumps Dawn callbacks until total in-flight drops below
// `hard_compile_gate_limit(gate.cap())` (e.g. 8 for cap=6) or `max_ns` / `stop()` fires.
template <class PumpFn, class StopFn, class SleepFn, class NowFn>
inline bool wait_for_hard_compile_slot(const CompileGate& gate, uint64_t max_ns, PumpFn&& pump_events,
                                       StopFn&& stop, SleepFn&& sleep_slice, NowFn&& now_fn) {
    const uint32_t cap = gate.cap();
    if (compile_gate_hard_allows_launch(gate.inflight(), cap)) return true;
    if (max_ns == 0u) {
        pump_events();
        return compile_gate_hard_allows_launch(gate.inflight(), cap);
    }
    const uint64_t t0 = now_fn();
    while (!compile_gate_hard_allows_launch(gate.inflight(), cap) && !stop()) {
        pump_events();
        if (compile_gate_hard_allows_launch(gate.inflight(), cap)) return true;
        if (max_ns != ~uint64_t{0} && now_fn() - t0 >= max_ns) break;
        sleep_slice();
    }
    return compile_gate_hard_allows_launch(gate.inflight(), cap);
}

template <class DeferredMap, class BytesFn, class KickFn>
inline bool prekick_capture_deferred_slot(DeferredMap& dm, uint32_t id, BytesFn&& bytes_fn, KickFn&& kick_fn) {
    auto it = dm.find(id);
    if (it == dm.end()) return false;
    if (bytes_fn(it->second.a) + bytes_fn(it->second.b) >= kFastLaneSmallBytes) return false;
    it->second.hot = true;
    bool kicked = false;
    if (it->second.a && it->second.a->pending) kicked |= kick_fn(it->second.a);
    if (it->second.b && it->second.b->pending) kicked |= kick_fn(it->second.b);
    return kicked;
}

// Capture-frame warm pre-kick: scans a frame's commands before pass 0 and priority-kicks pending
// shaders of fast-lane (< 256 KiB or verified-warm) deferred pipelines so Tint parses them in
// parallel on background workers while earlier passes encode.
template <class Cmds, class VisitFn>
inline size_t prekick_capture_frame_warm_pipelines(const Cmds& cmds, size_t max_kicks, VisitFn&& visit) {
    size_t kicked = 0;
    for (const auto& cmd : cmds) {
        if (kicked >= max_kicks) break;
        if (visit(cmd)) ++kicked;
    }
    return kicked;
}

}  // namespace playgta6::gpu::native_exec
