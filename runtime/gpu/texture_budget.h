#pragma once

// Host GPU memory budget and streamed-texture size cap (backlog 37).
//
// All textures of the title together do not fit a typical host GPU; paging then costs seconds per
// frame or the device is lost. The budget tracker counts the bytes of live host textures against a
// configured budget and derives a size cap from the share in use: below kTextureCapMediumPercent of
// the budget only the configured base cap applies (0 = none), from there up to
// kTextureCapHighPercent the cap is 512 px, above that 256 px. A texture whose largest side is over
// the cap uploads only the mip levels at or below it (the top levels are dropped and the texture's
// views start at the first held level: a lower resolution, not invented content). When memory
// frees and the cap loosens, the dropped levels are uploaded again the next time the texture is
// bound.
//
// A capped texture whose host allocation can be replaced is also *reallocated* at the capped size
// (fewer levels, smaller base; the bridge maps guest mip indices onto the host levels), so the
// dropped levels cost no GPU memory; the budget counts the smaller chain. Loosening reallocates at
// the larger size and re-uploads from guest memory, but only when the restored use still stays
// below the pressure tier the cap came from (cap_with_extra / restore_fits), so a texture does not
// flap between the sizes as its own shrinking moves the use across a threshold.
//
// A guest resource's host texture is created lazily (G66, Device::defer_create): its create packet is
// held until the first packet that uses it, and many are never used at all. Such a texture is
// registered as not resident: it is counted (note_created) but its bytes are left out of the use the
// cap, the pressure tier and LRU reclamation see, until set_texture_resident() marks its create packet
// written. Otherwise never-created textures fill the budget and reclamation evicts address textures
// to free memory the host never allocated.
//
// Pure bookkeeping, thread-safe, no GPU packets.

#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

namespace playgta6::gpu {

inline constexpr uint32_t kTextureCapMediumPercent = 70;
inline constexpr uint32_t kTextureCapHighPercent = 85;
inline constexpr uint32_t kTextureCapMedium = 512;
inline constexpr uint32_t kTextureCapHigh = 256;

// VRAM LRU reclamation pressure tiers & hysteresis watermarks.
// Soft reclamation begins at 80% of budget and continues until usage drops to the 68% target
// watermark (hysteresis prevents thrashing around a single threshold). Above 92% (Critical),
// aggressive reclamation evicts younger non-current-frame textures while still protecting pinned
// resources (back buffers, render targets, depth/stencil) and textures used in the current frame.
inline constexpr uint32_t kTextureReclaimTriggerPercent = 80;
inline constexpr uint32_t kTextureReclaimTargetPercent = 68;
inline constexpr uint32_t kTextureReclaimCriticalPercent = 92;
inline constexpr uint64_t kTextureLruDefaultProtectFrames = 2;

// Working-set protection (#2419): the budget is a soft cap. Below kTextureHardCeilingPercent of it,
// textures touched in the current or previous frame are never evicted, even in the Critical tier, and
// the same-frame fallback pass stays off: a frame whose working set is over the budget runs over it
// instead of evicting textures it binds again a few draws later (evict-then-recreate churn, ~2.5k
// evictions per frame in the dtr1x run). Only above the hard ceiling does the protection shrink to
// the current frame. When a reclaim finds nothing it may evict, further walks are skipped until the
// frame advances or the use grows by kTextureReclaimRetryBytes (no LRU walk per texture create).
inline constexpr uint32_t kTextureHardCeilingPercent = 200;
inline constexpr uint64_t kTextureReclaimRetryBytes = 64ull << 20;

// Adaptive soft cap (#2419): an LRU-evicted texture created again within kTextureThrashWindowFrames of
// its eviction is a re-creation (evict-then-recreate churn: 94k evictions and 48 GB re-uploaded in the
// ebh1 run). kTextureThrashRaiseCount re-creations inside one window of kTextureThrashWindowFrames raise
// the effective budget by kTextureBudgetRaisePercent of the configured one (at most one raise per window,
// so a single world-load burst does not jump to the ceiling), up to twice the configured
// budget and at most kTextureAdaptiveBudgetCeilingBytes: half of Chrome WebGPU's 3 GiB local VRAM
// parity limit, so the hard ceiling (kTextureHardCeilingPercent of the effective budget) stays at that
// limit. A configured budget at or above the ceiling is never raised. The tiers, the hard ceiling and
// reclamation all use the effective budget.
//
// The raise is capped by real GPU memory headroom (#2419: a raise to 1.5 GiB took Chrome's GPU-local use
// to 10.2 of 10.8 GB and lost the device): with a GPU local usage / budget fed by note_gpu_memory()
// (DXGI QueryVideoMemoryInfo, native harness), the raise never takes the local usage above
// kTextureRaiseGpuLocalPercent of the local budget, and a local usage above it lowers the raise again by the
// excess. Without that telemetry (the browser: WebGPU exposes no memory budget) the raise stays within
// kTextureAdaptiveRaiseFallbackBytes in total.
inline constexpr uint64_t kTextureThrashWindowFrames = 16;
inline constexpr uint32_t kTextureThrashRaiseCount = 64;
inline constexpr uint32_t kTextureBudgetRaisePercent = 25;
inline constexpr uint64_t kTextureAdaptiveBudgetCeilingBytes = 1536ull << 20;
inline constexpr uint32_t kTextureRaiseGpuLocalPercent = 75;
inline constexpr uint64_t kTextureAdaptiveRaiseFallbackBytes = 512ull << 20;

enum class BudgetPressureTier : uint8_t {
    Normal = 0,    // < 70%: base cap only, no forced reclamation
    Medium = 1,    // [70%, 80%): 512 px cap, no forced reclamation
    Reclaim = 2,   // [80%, 85%): 512 px cap + soft LRU reclamation toward 68%
    High = 3,      // [85%, 92%): 256 px cap + LRU reclamation toward 68%
    Critical = 4,  // >= 92%: 256 px cap + aggressive LRU reclamation (only pinned & current-frame protected)
};

// Bytes of the mip chain (levels start_mip..mips-1) of a width x height x depth (x array_layers)
// texture whose blocks are block_w x block_h texels of block_bytes bytes.
// For 3D volumes, pass depth > 1 and array_layers = 1 (depth halves each mip).
// For 2D arrays / cubemaps, pass depth = 1 and array_layers = slices (constant across mips).
uint64_t texture_chain_bytes(uint32_t width, uint32_t height, uint32_t depth, uint32_t mips, uint32_t block_w,
                             uint32_t block_h, uint32_t block_bytes, uint32_t start_mip = 0,
                             uint32_t array_layers = 1) noexcept;

// Number of top mip levels to drop so no side of the first level that remains exceeds `cap`
// texels. 0 when cap is 0 (no cap) or the texture already fits; never drops the last level.
uint32_t cap_floor_for(uint32_t width, uint32_t height, uint32_t mips, uint32_t cap) noexcept;

// 3D variant of cap_floor_for: considers width, height, and depth.
uint32_t cap_floor_for_3d(uint32_t width, uint32_t height, uint32_t depth, uint32_t mips, uint32_t cap) noexcept;

// The cap for a given memory use: base_cap (0 = none) below the medium threshold, then the
// tighter of base_cap and the pressure tier. budget_bytes == 0 means no budget (base cap only).
uint32_t cap_for_pressure(uint64_t used_bytes, uint64_t budget_bytes, uint32_t base_cap) noexcept;

// Pressure tier derived from `used_bytes` / `budget_bytes` (Normal when budget_bytes == 0).
BudgetPressureTier pressure_tier_for(uint64_t used_bytes, uint64_t budget_bytes) noexcept;

// Bytes that should be reclaimed via LRU eviction given current usage, budget, hysteresis latch
// `reclaim_active`, and optional `incoming_bytes` about to be allocated. Returns 0 when no
// reclamation is needed (budget_bytes == 0 or usage below trigger and not already reclaiming).
uint64_t reclaim_target_bytes(uint64_t used_bytes, uint64_t budget_bytes, bool reclaim_active = false,
                              uint64_t incoming_bytes = 0) noexcept;

struct LruEvictCandidate {
    uint32_t resource_id = 0;
    uint64_t bytes = 0;
    uint64_t last_used_tick = 0;
    uint64_t last_used_frame = 0;
};

struct TextureBudgetStats {
    uint64_t budget_bytes = 0;             // effective budget (configured + adaptive raise)
    uint64_t configured_budget_bytes = 0;  // set_budget_bytes()
    uint64_t budget_raises = 0;            // adaptive raises of the effective budget
    uint64_t budget_lowers = 0;            // raises lowered again by GPU local usage over the headroom
    uint64_t gpu_local_usage_bytes = 0;    // last note_gpu_memory() (0 = no telemetry)
    uint64_t gpu_local_budget_bytes = 0;
    uint64_t recreations = 0;              // evicted textures created again within kTextureThrashWindowFrames
    uint64_t recreated_bytes = 0;          // their bytes (uploaded again from guest memory)
    // sync_bound_texture_memory: guest bytes copied out of guest memory for a check / upload, and the
    // bytes read and hashed that matched the last upload (no upload).
    uint64_t sync_copied_bytes = 0;
    uint64_t sync_unchanged_bytes = 0;
    uint64_t used_bytes = 0;       // host-resident bytes (counted bytes minus pending_bytes)
    uint64_t peak_used_bytes = 0;
    uint64_t pending_bytes = 0;    // counted textures whose host texture is not created yet
    uint64_t pending_textures = 0;
    uint32_t base_cap = 0;
    uint32_t current_cap = 0;         // 0 = none
    uint64_t cap_changes = 0;         // times the effective cap moved
    uint64_t textures_capped = 0;     // upload passes that dropped at least one top level
    uint64_t mips_dropped = 0;        // top levels not uploaded, summed over those passes
    uint64_t bytes_not_uploaded = 0;  // texel bytes those levels would have taken
    uint64_t textures_restored = 0;   // textures that got dropped levels back after the cap loosened
    uint64_t host_reallocs = 0;       // host textures re-created at another size by the cap
    uint64_t host_bytes_saved = 0;    // bytes the currently shrunk host textures are below full size
    // LRU residency & reclamation telemetry:
    uint64_t lru_tracked_textures = 0;  // textures currently tracked in the LRU residency table
    uint64_t lru_tracked_bytes = 0;     // total bytes of currently tracked LRU textures
    uint64_t lru_evictions = 0;         // textures evicted via LRU reclamation
    uint64_t lru_bytes_reclaimed = 0;   // total bytes reclaimed via LRU eviction
    uint64_t lru_pinned_textures = 0;   // currently pinned (protected) textures (resident or pending)
    // Resident host-VRAM breakdown (mutually exclusive buckets summing to resident tracked bytes/count):
    uint64_t evictable_bytes = 0;                // resident, unpinned, evictable textures
    uint64_t pinned_bytes = 0;                   // resident, pinned textures (RT/DS/swapchain/copy-dest)
    uint64_t non_evictable_unpinned_bytes = 0;   // resident, unpinned, non-evictable (UAV/DEFAULT/small/etc.)
    uint64_t evictable_count = 0;
    uint64_t pinned_count = 0;
    uint64_t non_evictable_unpinned_count = 0;
    uint8_t pressure_tier = 0;          // static_cast<uint8_t>(BudgetPressureTier)
    bool reclaim_active = false;        // hysteresis latch: reclaiming down to low watermark
};

class TextureBudget {
public:
    void set_budget_bytes(uint64_t bytes) noexcept;  // the configured budget (clears an adaptive raise)
    uint64_t effective_budget_bytes() const noexcept;  // configured + adaptive raise
    void set_base_cap(uint32_t cap) noexcept;
    // Controls whether memory pressure lowers current_cap()/cap_with_extra() below base_cap.
    // Defaults to true; setting false enforces lossless full-resolution textures while keeping
    // pressure tiers, hysteresis, and LRU reclamation active.
    void set_pressure_mip_cap_enabled(bool enabled) noexcept;
    bool pressure_mip_cap_enabled() const noexcept;
    void reset() noexcept;  // tests and per-run reports: counters, use, LRU state and configuration

    // A host texture of `bytes` was created / destroyed.
    void note_created(uint64_t bytes) noexcept;
    void note_destroyed(uint64_t bytes) noexcept;

    // The cap in force now (re-derived from current use; logs when it moves).
    uint32_t current_cap() noexcept;

    // Records that an upload pass dropped `mips` top levels (`bytes` of texels) of one texture.
    void note_capped(uint32_t mips, uint64_t bytes) noexcept;
    void note_restored() noexcept { restored_.fetch_add(1, std::memory_order_relaxed); }

    // The cap that would be in force if `extra_bytes` more were in use (a restore that grows a texture).
    uint32_t cap_with_extra(uint64_t extra_bytes) const noexcept;
    // True when growing a width x height x mips texture to start at level `target_floor`, costing
    // `extra_bytes` more, still leaves a cap that allows that floor (hysteresis for restores).
    bool restore_fits(uint32_t width, uint32_t height, uint32_t mips, uint32_t target_floor,
                      uint64_t extra_bytes) const noexcept;

    // A host texture was re-created at another size: `saved_delta` is the change of its bytes below
    // full size (positive = shrunk further). The used bytes move by the same amount.
    void note_host_realloc(int64_t saved_delta) noexcept;

    // A shrunk texture goes away: its caller then note_destroyed()s the full size, so the saved bytes
    // are counted back in first (net: the shrunk bytes leave the use).
    void note_shrunk_released(uint64_t saved_bytes) noexcept;

    // ---- Thread-safe O(1) LRU texture residency & VRAM reclamation ----
    // Registers (or updates) a live texture in the LRU residency table.
    // `pinned` protects back buffers, render targets, depth/stencil, etc. from LRU eviction.
    // `evictable` marks whether the caller can destroy/evict this host texture under VRAM pressure.
    // `resident` = false: the host texture is not created yet (its create packet is held); its bytes
    // stay out of the host use until set_texture_resident(). Register before note_created().
    void register_texture(uint32_t resource_id, uint64_t bytes, uint64_t frame = 0, bool pinned = false,
                          bool evictable = true, bool resident = true);
    // The host texture of `resource_id` now exists (its held create packet was written).
    void set_texture_resident(uint32_t resource_id);
    // Moves `resource_id` to MRU front and records its latest access frame.
    void touch_texture(uint32_t resource_id, uint64_t frame = 0);
    // Updates the tracked host byte size of a registered texture (e.g. after cap shrink/restore).
    void update_texture_bytes(uint32_t resource_id, uint64_t new_bytes);
    // Updates pin state (e.g. when a texture is designated as the swapchain back buffer).
    void set_texture_pinned(uint32_t resource_id, bool pinned);
    // Updates evictability (e.g. when a texture becomes a GPU copy destination or readback target).
    void set_texture_evictable(uint32_t resource_id, bool evictable);
    // Removes a texture from LRU tracking (no-op if not registered).
    void unregister_texture(uint32_t resource_id);

    // Current pressure tier and hysteresis reclamation state.
    BudgetPressureTier current_pressure_tier() const noexcept;
    bool is_reclaim_active() const noexcept;
    // Evaluates pressure + hysteresis (latching reclaim_active on trigger, clearing at low watermark)
    // and returns how many bytes should be reclaimed (0 when below trigger).
    uint64_t bytes_to_reclaim(uint64_t incoming_bytes = 0) noexcept;
    // True when the host use plus `incoming_bytes` reaches kTextureHardCeilingPercent of the budget.
    bool over_hard_ceiling(uint64_t incoming_bytes = 0) const noexcept;
    // A reclaim at `frame` found nothing it may evict. reclaim_exhausted() then answers true for the
    // same frame until the use plus incoming bytes grows kTextureReclaimRetryBytes past the use seen
    // here or reaches the hard ceiling.
    void note_reclaim_exhausted(uint64_t frame) noexcept;
    bool reclaim_exhausted(uint64_t frame, uint64_t incoming_bytes = 0) const noexcept;

    // Optional acceptance filter for select_eviction_candidates_filtered() (zero-alloc function pointer).
    using EvictAcceptFn = bool (*)(uint32_t resource_id, void* ctx);

    // Selects least-recently-used evictable, unpinned textures to satisfy `target_bytes` (or, when
    // `target_bytes == 0`, the pressure-tiered hysteresis reclaim target). Protects textures touched
    // within `min_age_frames` of `current_frame` below the hard ceiling, and always protects
    // current-frame textures (`last_used_frame >= current_frame`) when `min_age_frames > 0`.
    std::vector<LruEvictCandidate> select_eviction_candidates(
        uint64_t current_frame, uint64_t target_bytes = 0, uint32_t max_candidates = 64,
        uint64_t min_age_frames = kTextureLruDefaultProtectFrames);

    // Predicate-filtered and cursor-resumable variant: `accept` (when non-null) is evaluated before
    // counting a candidate toward `max_candidates` or `target_bytes` so in-frame / recorded /
    // protected textures at the LRU tail never starve eviction of cold textures behind them.
    // `after_tick` (when non-zero) skips entries with `last_used_tick <= after_tick`.
    std::vector<LruEvictCandidate> select_eviction_candidates_filtered(
        uint64_t current_frame, uint64_t target_bytes = 0, uint32_t max_candidates = 64,
        uint64_t min_age_frames = kTextureLruDefaultProtectFrames, EvictAcceptFn accept = nullptr,
        void* accept_ctx = nullptr, uint64_t after_tick = 0);

    // Records completion of an LRU eviction: unregisters `resource_id`, increments eviction stats,
    // and refreshes the hysteresis latch. If `bytes_reclaimed == 0`, uses the entry's tracked bytes.
    void note_lru_evicted(uint32_t resource_id, uint64_t bytes_reclaimed = 0);

    // Transitions a resident tracked texture back to pending/non-resident (its host texture was
    // destroyed under VRAM pressure while its guest resource stays alive and re-materializable).
    // Moves its tracked bytes into pending_ (dropping host_used() without double-subtracting used_),
    // increments lru_evictions_ and lru_bytes_reclaimed_, and refreshes the hysteresis latch.
    // Returns false if `resource_id` is not registered or is already non-resident.
    bool note_lru_evicted_to_pending(uint32_t resource_id, uint64_t bytes_reclaimed = 0);

    // A texture LRU-evicted at `evicted_frame` is created again (`bytes`): counted as a re-creation when
    // within kTextureThrashWindowFrames of the latest touched frame, and may raise the effective budget.
    // Textures evicted to pending are matched by set_texture_resident() itself; this is for evictions
    // that unregister the texture (address textures, re-created under a new id).
    void note_recreated(uint64_t evicted_frame, uint64_t bytes);

    // GPU local (dedicated VRAM) usage and budget of the process, from the platform memory telemetry; caps
    // the adaptive raise and lowers it while the usage is above kTextureRaiseGpuLocalPercent of the budget.
    // A budget of 0 means unknown (the raise falls back to kTextureAdaptiveRaiseFallbackBytes).
    void note_gpu_memory(uint64_t local_usage, uint64_t local_budget) noexcept;

    // sync_bound_texture_memory telemetry (TextureBudgetStats::sync_copied_bytes / sync_unchanged_bytes).
    void note_sync_copy(uint64_t bytes) noexcept { sync_copied_.fetch_add(bytes, std::memory_order_relaxed); }
    void note_sync_unchanged(uint64_t bytes) noexcept {
        sync_unchanged_.fetch_add(bytes, std::memory_order_relaxed);
    }

    TextureBudgetStats stats() const noexcept;

private:
    static constexpr uint32_t kInvalidLru = UINT32_MAX;
    struct LruEntry {
        uint32_t resource_id = 0;
        uint32_t prev = kInvalidLru;
        uint32_t next = kInvalidLru;
        uint64_t bytes = 0;
        uint64_t last_used_tick = 0;
        uint64_t last_used_frame = 0;
        uint64_t evicted_frame = 0;  // latest_frame_ + 1 when evicted to pending; 0 = not evicted
        bool pinned = false;
        bool evictable = true;
        bool resident = true;
    };

    void update_hysteresis_after_free_locked() noexcept;
    void note_recreated_locked(uint64_t evicted_frame, uint64_t bytes) noexcept;
    void add_resident_bucket_locked(const LruEntry& e) noexcept;
    void sub_resident_bucket_locked(const LruEntry& e) noexcept;
    uint64_t host_used() const noexcept;  // used_ minus the bytes of not yet created textures
    void note_peak() noexcept;
    void drop_pending_locked(const LruEntry& e) noexcept;
    uint32_t lru_find_locked(uint32_t resource_id) const noexcept;
    void lru_rehash_locked(size_t new_cap);
    void lru_insert_hash_locked(uint32_t resource_id, uint32_t node_idx);
    void lru_erase_hash_locked(uint32_t resource_id) noexcept;
    void lru_move_front_locked(uint32_t idx) noexcept;
    uint32_t lru_alloc_node_locked();
    void lru_erase_node_locked(uint32_t idx) noexcept;

    std::atomic<uint64_t> budget_{0};
    std::atomic<uint64_t> budget_raise_{0};  // adaptive raise on top of budget_
    std::atomic<uint64_t> budget_raises_{0};
    std::atomic<uint64_t> budget_lowers_{0};
    std::atomic<uint64_t> gpu_local_usage_{0};
    std::atomic<uint64_t> gpu_local_budget_{0};
    std::atomic<uint64_t> raise_at_gpu_sample_{0};  // budget_raise_ when gpu_local_usage_ was sampled
    std::atomic<uint64_t> sync_copied_{0};
    std::atomic<uint64_t> sync_unchanged_{0};
    std::atomic<uint64_t> used_{0};     // every counted texture, created or not
    std::atomic<uint64_t> pending_{0};  // of those, not created on the host yet (changed under lru_mutex_)
    std::atomic<uint64_t> peak_{0};
    std::atomic<uint32_t> base_cap_{0};
    std::atomic<uint32_t> last_cap_{0};
    std::atomic<bool> pressure_mip_cap_enabled_{true};
    std::atomic<uint64_t> cap_changes_{0};
    std::atomic<uint64_t> capped_{0};
    std::atomic<uint64_t> mips_dropped_{0};
    std::atomic<uint64_t> bytes_skipped_{0};
    std::atomic<uint64_t> restored_{0};
    std::atomic<uint64_t> reallocs_{0};
    std::atomic<uint64_t> saved_{0};

    mutable std::mutex lru_mutex_;
    std::vector<LruEntry> lru_nodes_;        // contiguous node pool (zero per-texture heap allocs)
    std::vector<uint32_t> lru_free_;         // recycled indices in lru_nodes_
    std::vector<uint32_t> lru_hash_slots_;   // open-addressed: slot holds (node_idx + 1), 0 = empty
    size_t lru_hash_mask_ = 0;
    uint32_t lru_head_ = kInvalidLru;        // MRU front
    uint32_t lru_tail_ = kInvalidLru;        // LRU back
    uint32_t lru_live_count_ = 0;
    std::atomic<uint32_t> lru_live_atomic_{0};
    uint64_t lru_tick_ = 0;
    uint64_t lru_tracked_bytes_ = 0;
    uint64_t lru_pinned_count_ = 0;
    uint64_t lru_pending_count_ = 0;
    uint64_t lru_evictable_bytes_ = 0;
    uint64_t lru_pinned_bytes_ = 0;
    uint64_t lru_non_evictable_unpinned_bytes_ = 0;
    uint64_t lru_evictable_count_ = 0;
    uint64_t lru_pinned_resident_count_ = 0;
    uint64_t lru_non_evictable_unpinned_count_ = 0;
    uint64_t lru_evictions_ = 0;
    uint64_t lru_bytes_reclaimed_ = 0;
    uint64_t latest_frame_ = 0;  // newest frame touch_texture / register_texture saw
    uint64_t recreations_ = 0;
    uint64_t recreated_bytes_ = 0;
    uint64_t thrash_window_start_ = 0;  // frame the current re-creation window began
    uint32_t thrash_window_count_ = 0;  // re-creations in it
    uint64_t next_raise_frame_ = 0;     // no adaptive raise before this frame (one per window)
    std::atomic<bool> reclaim_active_{false};
    std::atomic<uint64_t> exhausted_frame_{UINT64_MAX};  // UINT64_MAX = no exhausted reclaim latched
    std::atomic<uint64_t> exhausted_used_{0};
};

TextureBudget& texture_budget() noexcept;

}  // namespace playgta6::gpu
