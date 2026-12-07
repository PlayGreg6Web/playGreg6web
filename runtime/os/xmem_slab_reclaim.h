#pragma once

// Compact-slab downward-evacuation planner and telemetry (#2419).
//
// When XMem compact slabs exceed their soft byte limit (default 1536 MiB), high-VA slabs with no
// live mapped or retired frames are often pinned solely by a sparse set of unmapped homed
// PhysicalPages. Evacuating those unmapped frames into free frames of strictly lower-VA slabs
// avoids GuestHeap fragmentation and reader-epoch stalls, empties the high-VA donor slabs 100%,
// and lets the caller release them back to the virtual-memory arena (reclaiming hundreds of MiB
// and pulling the high-VA tail downward).
//
// Decoupled from XMemState internals via POD descriptor structs; reusing SlabReclaimPlan across
// calls performs zero steady-state heap allocations.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace playgta6::os::xmem_slab_reclaim {

inline constexpr uint64_t kFrameSizeBytes = uint64_t{64} << 10;          // 64 KiB XMem page
inline constexpr uint64_t kDefaultSoftLimitBytes = uint64_t{1536} << 20;  // 1536 MiB (1.5 GiB)

// Snapshot of one XMem CompactSlab, completely decoupled from XMemState internals.
struct SlabDescriptor {
    uint32_t slab_index = 0;             // caller's index into compact_slabs[]
    uint64_t base_va = 0;                // 64 KiB-aligned slab base VA
    uint64_t size_bytes = 0;             // slab size in bytes (multiple of frame_size_bytes)
    uint32_t mapped_frames = 0;          // frames currently mapped into guest window slots
    uint32_t retired_frames = 0;         // frames awaiting reader-epoch retirement
    uint32_t unmapped_homed_frames = 0;  // unmapped PhysicalPages still homed in this slab
    uint32_t free_frames = 0;            // free frames available to receive evacuated pages
};

// Exact downward move of unmapped homed frames from a high-VA donor slab to a lower-VA receiver.
struct EvacuationMove {
    uint32_t src_slab = 0;     // donor SlabDescriptor::slab_index
    uint32_t dst_slab = 0;     // receiver SlabDescriptor::slab_index (strictly lower base_va)
    uint32_t frame_count = 0;  // exact number of unmapped homed frames to move src -> dst
};

// Policy knobs for plan_downward_evacuation().
struct SlabReclaimConfig {
    uint64_t soft_limit_bytes = kDefaultSoftLimitBytes;  // trigger when total_slab_bytes > this
    uint64_t target_bytes = 0;                           // stop once projected <= this (0 => soft_limit)
    uint32_t min_retained_slabs = 1;                     // retain at least N lowest-VA slabs
    uint32_t max_donor_unmapped_frames = 0;              // optional absolute cap per donor (0 => pct only)
    uint32_t max_donor_fill_pct = 50;                    // donor unmapped_homed <= pct% of slab frames
    uint32_t max_moves_per_pass = 256;                   // cap total EvacuationMove records (0 => unlimited)
    uint32_t max_frames_per_pass = 0;                    // cap total frames evacuated per pass (0 => unlimited)
    uint32_t min_dst_free_reserve_frames = 0;            // leave at least N free frames untouched per receiver
    uint64_t frame_size_bytes = kFrameSizeBytes;         // bytes per frame (default 64 KiB)
};

// Reusable plan output + internal scratch buffers. Passing the same instance to repeated
// plan_downward_evacuation() calls retains vector capacities for zero steady-state allocations.
struct SlabReclaimPlan {
    bool triggered = false;                   // true when total_slab_bytes > soft_limit_bytes
    uint64_t total_slab_bytes = 0;            // sum of input slab sizes
    uint64_t soft_limit_bytes = 0;            // effective soft limit used
    uint64_t target_bytes = 0;                // effective stop target used
    uint64_t reclaimable_bytes = 0;           // sum of size_bytes for releasable_slabs
    uint64_t projected_slab_bytes = 0;        // total_slab_bytes - reclaimable_bytes
    uint64_t max_va_before = 0;               // highest (base_va + size_bytes) before reclaim
    uint64_t max_va_after = 0;                // projected highest (base_va + size_bytes) after release
    uint32_t total_slabs = 0;
    uint32_t empty_slabs_releasable = 0;      // already 0-homed slabs releasable with 0 moves
    uint32_t evacuated_slabs_releasable = 0;  // donor slabs drained 100% by `moves`
    uint32_t frames_to_move = 0;              // sum of move.frame_count across `moves`
    uint32_t skipped_dense_slabs = 0;         // 0-mapped/0-retired slabs exceeding donor sparsity cap
    uint32_t skipped_no_target_slabs = 0;     // sparse donors with insufficient lower-VA free frames
    uint32_t skipped_budget_slabs = 0;        // sparse donors exceeding per-pass move/frame budget
    std::vector<EvacuationMove> moves;        // ordered src -> dst moves (no chained moves)
    std::vector<uint32_t> releasable_slabs;   // slab_index list guaranteed 100% empty after `moves`

    // Internal scratch buffers kept across calls so steady-state planning never allocates.
    struct PendingSlice {
        uint32_t sorted_pos = 0;
        uint32_t frame_count = 0;
    };
    std::vector<uint32_t> scratch_order_;
    std::vector<uint32_t> scratch_avail_free_;
    std::vector<uint32_t> scratch_dst_used_;
    std::vector<uint8_t> scratch_released_;
    std::vector<PendingSlice> scratch_pending_;

    // Resets result fields while keeping all vector capacities intact.
    void clear_results() noexcept;
    // Pre-allocates output and scratch capacities for zero-alloc steady-state planning.
    void reserve_for(size_t max_slabs, size_t max_moves = 256);
};

// Cumulative reclaim telemetry across passes (for boot reports / diagnostics).
struct SlabReclaimTelemetry {
    uint64_t plan_calls = 0;
    uint64_t triggered_plans = 0;
    uint64_t plans_with_reclaim = 0;
    uint64_t total_moves_planned = 0;
    uint64_t total_frames_planned = 0;
    uint64_t total_empty_slabs_planned = 0;
    uint64_t total_evacuated_slabs_planned = 0;
    uint64_t total_bytes_planned = 0;
    uint64_t total_moves_executed = 0;
    uint64_t total_frames_executed = 0;
    uint64_t total_slabs_released = 0;
    uint64_t total_bytes_reclaimed = 0;
    uint64_t peak_slab_bytes_seen = 0;
    uint64_t peak_reclaim_pass_bytes = 0;
};

// Plans strictly downward evacuations (dst.base_va < src.base_va) from sparse high-VA donor slabs
// (mapped_frames == 0 && retired_frames == 0) into lower-VA free frames when total_slab_bytes >
// config.soft_limit_bytes. Every planned donor is all-or-nothing (100% drained into lower-VA
// receivers, zero partial evacuations, zero chained dst->src moves).
// Reuses `out`'s buffers (zero heap allocations once capacities are warmed).
void plan_downward_evacuation(const SlabDescriptor* slabs,
                              size_t slab_count,
                              const SlabReclaimConfig& config,
                              SlabReclaimPlan& out);

// Convenience overload returning a new SlabReclaimPlan by value.
SlabReclaimPlan plan_downward_evacuation(const SlabDescriptor* slabs,
                                         size_t slab_count,
                                         const SlabReclaimConfig& config = {});

// Updates cumulative telemetry from a completed plan or executed reclaim pass.
void record_plan(SlabReclaimTelemetry& telemetry, const SlabReclaimPlan& plan) noexcept;
void record_execution(SlabReclaimTelemetry& telemetry,
                      uint32_t moves_executed,
                      uint32_t frames_executed,
                      uint32_t slabs_released,
                      uint64_t bytes_reclaimed) noexcept;

// Formats a concise single-line summary into caller-owned `buf` (zero heap allocations).
// Returns the number of characters written (excluding NUL), or 0 if buf == nullptr || cap == 0.
size_t format_telemetry_summary(const SlabReclaimTelemetry& telemetry,
                                char* buf,
                                size_t cap) noexcept;

// Verifies every structural invariant of `plan` against `slabs`:
//   - all moves are strictly downward (dst.base_va < src.base_va) with frame_count > 0;
//   - all donors have mapped_frames == 0 && retired_frames == 0 and are 100% drained;
//   - no receiver is also a donor or releasable (no chained moves);
//   - no receiver exceeds its free_frames capacity;
//   - every releasable slab is unique, 0-mapped, 0-retired, and 100% empty after moves;
//   - reclaimable_bytes, projected_slab_bytes, and frames_to_move match exactly.
bool verify_plan_invariants(const SlabDescriptor* slabs,
                            size_t slab_count,
                            const SlabReclaimPlan& plan,
                            uint64_t frame_size_bytes = kFrameSizeBytes);

}  // namespace playgta6::os::xmem_slab_reclaim
