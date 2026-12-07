#pragma once

// Bounded, amortized O(1) metadata pruning for StateBridgeDevice and high-water
// capacity trimming for CommandList / CommandListBridge (#2419, Wave 4 / R13 Task 5).
//
// Design invariants:
// * Zero nested locks: each device table is pruned under its own mutex independently.
// * Zero hot-path overhead: non-pruning presents / unregisters execute only relaxed atomic
//   checks against the present interval and dead-entry watermark.
// * 100% live-state preservation: live textures/buffers keep their exact resource_last_use_
//   ticks; retire_epoch_ remains strictly monotonic; retired IDs are never pruned while inside
//   the retirement window or referenced by any unexecuted command list, active frame, or
//   pending deferred destroy; live ViewRecord addresses in std::deque remain pointer-stable.
// * 100% zero-alloc steady state: high-water trimming only fires when capacity exceeds BOTH
//   4x the recent recording size AND the configured floor, shrinking to max(2x used, floor).

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <utility>
#include <vector>

namespace playgta6::gpu::bridge {

class StateBridgeDevice;
class CommandListBridge;

namespace prune {

// Periodic pruning cadence (presents) and retirement safety window (presents).
inline constexpr uint64_t kPrunePresentInterval = 120;
inline constexpr uint64_t kRetiredRetentionPresents = 120;
// Dead-entry watermark triggering an early bounded prune pass on present / unregister.
inline constexpr size_t kDeadEntryWatermark = 1024;
// Per-pass batch limits to keep worst-case frame pause strictly bounded.
inline constexpr size_t kMaxRetiredPruneBatch = 4096;
inline constexpr size_t kMaxLastUsePruneBatch = 4096;
// Bucket-compaction floor and hysteresis (compact when empty or buckets > size * 8).
inline constexpr size_t kHashBucketTrimFloor = 512;
// High-water capacity trim floors for CommandList / CommandListBridge recordings.
inline constexpr size_t kListEncoderByteFloor = size_t{256} << 10;
inline constexpr size_t kCmdListEntryFloor = 512;
inline constexpr size_t kCmdListHashBucketFloor = 512;
inline constexpr size_t kSharedVecCapTrimFloor = 64;

// Clears a vector and trims excess high-water capacity when it exceeds both `floor_entries`
// and 4x the recording size just cleared, retaining max(2x used, floor_entries) so steady-state
// recordings stay 100% zero-alloc (mirrors CommandEncoder::clear_and_trim).
template <typename T>
inline void clear_and_trim_vector(std::vector<T>& vec, size_t floor_entries) {
    const size_t used = vec.size();
    const size_t cap = vec.capacity();
    vec.clear();
    if (cap > floor_entries && cap / 4u > used) {
        const size_t target = (used > floor_entries / 2u) ? (used * 2u) : floor_entries;
        std::vector<T> shrunk;
        shrunk.reserve(target);
        vec.swap(shrunk);
    }
}

// Trims a live vector's excess capacity in place without clearing its elements when capacity
// exceeds both `floor_entries` and 4x its current size.
template <typename T>
inline void trim_vector_capacity(std::vector<T>& vec, size_t floor_entries) {
    const size_t used = vec.size();
    const size_t cap = vec.capacity();
    if (cap > floor_entries && cap / 4u > used) {
        const size_t target = (used > floor_entries / 2u) ? (used * 2u) : floor_entries;
        std::vector<T> shrunk;
        shrunk.reserve(target);
        shrunk.insert(shrunk.end(), std::make_move_iterator(vec.begin()), std::make_move_iterator(vec.end()));
        vec.swap(shrunk);
    }
}

// Clears an unordered_map / unordered_set and shrinks its bucket table when it exceeds both
// `floor_buckets` and 4x the entry count just cleared. Retains max(2x used, floor_buckets)
// buckets when non-empty so steady-state recordings stay zero-alloc, or frees all buckets
// when empty.
template <typename HashContainer>
inline void clear_and_trim_hash_container(HashContainer& map, size_t floor_buckets) {
    const size_t used = map.size();
    const size_t buckets = map.bucket_count();
    map.clear();
    if (buckets > floor_buckets && buckets / 4u > used) {
        HashContainer shrunk;
        if (used > 0u) {
            const size_t target = (used > floor_buckets / 2u) ? (used * 2u) : floor_buckets;
            shrunk.reserve(target);
        }
        map.swap(shrunk);
    }
}

// Compacts a live unordered_map / unordered_set's bucket table when its bucket array is
// severely oversized (> floor_buckets and either empty or > 8x live size). Returns true
// when compaction ran.
template <typename HashContainer>
inline bool compact_hash_buckets(HashContainer& map, size_t floor_buckets = kHashBucketTrimFloor) {
    const size_t used = map.size();
    const size_t buckets = map.bucket_count();
    if (buckets <= floor_buckets) {
        return false;
    }
    if (used == 0u) {
        HashContainer empty;
        map.swap(empty);
        return true;
    }
    if (buckets / 8u > used) {
        HashContainer compact;
        compact.reserve(used * 2u);
        compact.insert(std::make_move_iterator(map.begin()), std::make_move_iterator(map.end()));
        map.swap(compact);
        return true;
    }
    return false;
}

struct RetiredStamp {
    uint32_t resource_id = 0;
    uint64_t retired_present = 0;
};

struct PruneStats {
    uint64_t prune_passes = 0;
    uint64_t retired_pruned = 0;
    uint64_t last_use_pruned = 0;
    uint64_t shared_links_pruned = 0;
    uint64_t views_tail_trimmed = 0;
    uint64_t view_texture_links_pruned = 0;
    uint64_t buckets_compacted = 0;
};

struct MemoryFootprint {
    size_t retired_resources = 0;
    size_t retired_buckets = 0;
    size_t retired_queue = 0;
    size_t resource_last_use = 0;
    size_t resource_last_use_buckets = 0;
    size_t shared_by_resource = 0;
    size_t shared_by_resource_buckets = 0;
    size_t shared_by_resource_vec_cap = 0;
    size_t views_size = 0;
    size_t view_live_size = 0;
    size_t live_views = 0;
    size_t free_views_size = 0;
    size_t free_views_cap = 0;
    size_t views_by_texture = 0;
    size_t views_by_texture_buckets = 0;
};

struct CommandListBridgeCapacities {
    size_t memory_groups_cap = 0;
    const void* memory_groups_data = nullptr;
    size_t memory_group_index_buckets = 0;
    size_t recorded_resources_buckets = 0;
    size_t pinned_budget_cap = 0;
    const void* pinned_budget_data = nullptr;
    size_t pinned_budget_set_buckets = 0;
    size_t scoped_bind_groups_buckets = 0;
    size_t refresh_owned_cap = 0;
};

// Embedded inside StateBridgeDevice; each field is guarded by its corresponding existing
// device mutex or accessed atomically (zero new coarse locks).
struct DevicePruneState {
    // Guarded by StateBridgeDevice::resources_mutex_.
    std::deque<RetiredStamp> retired_queue;
    // Relaxed / acquire-release hints for lock-free fast-path checks.
    std::atomic<uint64_t> synced_present{0};
    std::atomic<uint64_t> last_prune_present{0};
    std::atomic<uint64_t> oldest_retired_present{UINT64_MAX};
    std::atomic<size_t> retired_queue_size{0};
    std::atomic<size_t> free_view_count{0};
    std::atomic<size_t> stale_shared_links{0};
    std::atomic<bool> last_use_backlog{false};
    // Guarded by StateBridgeDevice::retire_mutex_: resource_use_tick_ from the previous
    // periodic prune window (entries untouched since before this tick and not live are stale).
    uint64_t prev_window_use_tick = 0;
    // Counters (relaxed atomics, read by telemetry / tests).
    std::atomic<uint64_t> prune_passes{0};
    std::atomic<uint64_t> retired_pruned{0};
    std::atomic<uint64_t> last_use_pruned{0};
    std::atomic<uint64_t> shared_links_pruned{0};
    std::atomic<uint64_t> views_tail_trimmed{0};
    std::atomic<uint64_t> view_texture_links_pruned{0};
    std::atomic<uint64_t> buckets_compacted{0};
};

// Friend facade implementing all StateBridgeDevice pruning and diagnostic inspection.
struct StateBridgePruner {
    // Called under StateBridgeDevice::resources_mutex_ (unique_lock) when `resource_id` is
    // newly retired. Records its retirement present stamp in `retired_resources_` and FIFO queue.
    static void record_retired_locked(StateBridgeDevice& dev, uint32_t resource_id);

    // Called from StateBridgeDevice::unregister_resources_quiet() after releasing its locks.
    // Triggers bounded pruning when dead-entry watermarks are exceeded.
    static void on_unregister_batch(StateBridgeDevice& dev);

    // Called from StateBridgeDevice::advance_present_frame() after advancing synced_present_count_.
    // Amortized O(1): executes a bounded pruning pass every kPrunePresentInterval presents or
    // when dead-entry watermarks are exceeded.
    static void on_present_frame(StateBridgeDevice& dev, uint64_t present_count);

    // Runs a bounded pruning pass across all four monotonic tables. When `force` is true, runs
    // regardless of present interval or watermarks (still honoring the retirement safety window).
    // Returns total entries/links pruned.
    static size_t prune_now(StateBridgeDevice& dev, bool force = false);

    // Diagnostics & test inspection.
    static PruneStats stats(const StateBridgeDevice& dev) noexcept;
    static MemoryFootprint inspect_footprint(const StateBridgeDevice& dev);
    static CommandListBridgeCapacities inspect_bridge_capacities(const CommandListBridge& bridge);

private:
    static size_t prune_retired_resources(StateBridgeDevice& dev, uint64_t current_present);
    static size_t prune_resource_last_use(StateBridgeDevice& dev, bool advance_window);
    static size_t prune_device_shared_links(StateBridgeDevice& dev);
    static size_t prune_views(StateBridgeDevice& dev);
};

}  // namespace prune
}  // namespace playgta6::gpu::bridge
