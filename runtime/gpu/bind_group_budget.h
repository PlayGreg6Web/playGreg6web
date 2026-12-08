#pragma once

// Global guest-side bind-group budget and O(1) pinned-safe LRU tracker (#1077).
//
// Each CommandListBridge keeps its own BindGroupCache bounded per list (kMaxCachedBindGroups),
// and device-shared mode shares identical immutable groups across lists. When a title holds many
// command lists simultaneously — especially idle lists that rarely call Reset() — the sum across
// lists can grow into hundreds of thousands of live WebGPU / Dawn bind groups, exhausting Dawn's
// D3D12 descriptor heaps or Chromium's GPU process memory.
//
// BindGroupBudget tracks every live guest bind-group id globally across all command lists using
// an intrusive index-based two-list structure + open-addressed hash table:
//   - unpinned_lru_: entries with pin_count == 0 (MRU head -> LRU tail, O(1) touch/insert/evict).
//   - pinned_list_:  entries with pin_count > 0 (currently bound or recorded in an unsubmitted
//                    command list; never visited or selected during eviction).
//
// All methods acquire only the budget's own internal leaf mutex (never calling back into
// StateBridgeDevice or CommandListBridge), so it cannot participate in lock inversions. Once the
// node pool reaches steady-state capacity, track/touch/untrack/pin/unpin perform zero heap
// allocations.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <vector>

namespace playgta6::gpu {

// Default global guest-side cap on live bind groups across all command lists (#1077).
inline constexpr size_t kDefaultBindGroupBudget = 16384;

// Sentinel owner tag for device-shared or non-list-specific bind groups.
// CommandListBridge instances use monotonic owner ids >= 1.
inline constexpr uint64_t kBindGroupOwnerDevice = 0;

// Parses PLAYGTA6_GUEST_BIND_GROUP_BUDGET (or fallback PG6_GUEST_BIND_GROUP_BUDGET /
// PLAYGTA6_BIND_GROUP_BUDGET). Returns 0 when explicitly set to "0" (unlimited), otherwise the
// parsed positive limit or kDefaultBindGroupBudget when unset or invalid.
size_t default_bind_group_budget_from_env() noexcept;

// Pure helper for testing env parsing without mutating process environment.
size_t parse_bind_group_budget_value(const char* value, size_t fallback = kDefaultBindGroupBudget) noexcept;

// Merges non-zero ids from `incoming` into `dst`, keeping `dst` sorted/deduplicated and capped
// at `max_count` entries (used to bound deferred budget eviction queues on busy bridges, #2419).
void merge_capped_unique_budget_ids(std::vector<uint32_t>& dst, std::span<const uint32_t> incoming,
                                    size_t max_count);

struct BindGroupBudgetStats {
    size_t limit = 0;             // 0 = unlimited
    size_t live = 0;              // currently tracked live bind groups
    size_t pinned = 0;            // currently pinned (in-flight / active) bind groups
    size_t peak_live = 0;         // lifetime peak of live tracked bind groups
    uint64_t tracked_total = 0;   // total new bind groups tracked over lifetime
    uint64_t evicted = 0;         // bind groups evicted due to global budget pressure
    uint64_t copy_reused = 0;     // copy/blit/conversion bind groups reused from pool
    uint64_t copy_destroyed = 0;  // copy/blit/conversion bind groups destroyed or retired
};

struct BindGroupEvictCandidate {
    uint32_t id = 0;
    uint64_t owner_id = kBindGroupOwnerDevice;
};

class BindGroupBudget {
public:
    static constexpr size_t kUseCurrentLimit = ~size_t{0};

    explicit BindGroupBudget(size_t limit = kDefaultBindGroupBudget);
    ~BindGroupBudget() = default;
    BindGroupBudget(const BindGroupBudget&) = delete;
    BindGroupBudget& operator=(const BindGroupBudget&) = delete;

    // Sets the global cap (0 = unlimited). Does not itself evict; callers enforce via
    // collect_eviction_candidates() or evict_to_target().
    void set_limit(size_t limit) noexcept;
    size_t limit() const noexcept { return limit_.load(std::memory_order_relaxed); }

    // Lock-free fast-path probes for hot recording paths.
    size_t live() const noexcept { return live_.load(std::memory_order_relaxed); }
    bool over_limit() const noexcept {
        const size_t lim = limit_.load(std::memory_order_relaxed);
        return lim != 0 && live_.load(std::memory_order_relaxed) > lim;
    }
    bool under_pressure() const noexcept {
        const size_t lim = limit_.load(std::memory_order_relaxed);
        return lim != 0 && live_.load(std::memory_order_relaxed) > (lim - (lim / 4u));
    }

    // Registers a newly created guest bind group, or updates owner & touches to MRU if already
    // present. Returns true if newly inserted, false if id == 0 or already tracked.
    bool track(uint32_t id, uint64_t owner_id = kBindGroupOwnerDevice);

    // Registers a newly created guest bind group directly as pinned (pin_count = 1), or updates
    // owner and increments pin_count if already tracked. Combines track() + pin() into one lock.
    bool track_pinned(uint32_t id, uint64_t owner_id = kBindGroupOwnerDevice);

    // Moves an unpinned bind group to the MRU head in O(1). Safe no-op for unknown or pinned ids.
    bool touch(uint32_t id);

    // Lock-free fast-path touch: skips acquiring mutex_ when no unpinned entries exist or `id`
    // is already at the unpinned MRU head; otherwise delegates to touch(id).
    void touch_if_unpinned(uint32_t id);

    // Removes a tracked bind group. When `was_evicted` is true, increments `evicted`.
    // Returns true if the id was present and removed.
    bool untrack(uint32_t id, bool was_evicted = false);

    // Removes a batch of tracked bind groups under a single lock acquisition.
    // Returns the number of ids that were present and removed.
    size_t untrack_batch(std::span<const uint32_t> ids, bool was_evicted = false);

    // Increments the pin count on a tracked bind group, moving it off the unpinned LRU list while
    // pin_count > 0 so eviction never selects or scans it. Returns false if `id` is not tracked.
    bool pin(uint32_t id);

    // Decrements the pin count on a tracked bind group. When pin_count reaches 0, moves it to the
    // MRU head of the unpinned LRU list so it becomes eligible for future eviction.
    bool unpin(uint32_t id);

    // Unpins a batch of bind-group ids under a single lock acquisition.
    void unpin_batch(std::span<const uint32_t> ids);

    bool is_pinned(uint32_t id) const;
    bool contains(uint32_t id) const;

    // Collects oldest-first unpinned LRU victims needed to reduce `live` to `target_live`
    // (defaults to `limit()`). Never selects pinned entries and never scans pinned nodes.
    // Does not remove the candidates; callers must call `untrack(id, true)` once removed from
    // their owning cache and scheduled for DestroyResource.
    size_t collect_eviction_candidates(std::vector<BindGroupEvictCandidate>* out,
                                       size_t target_live = kUseCurrentLimit,
                                       size_t max_candidates = 0) const;

    // Atomically pops and untracks oldest-first unpinned LRU victims down to `target_live`,
    // incrementing `evicted` for each removed victim.
    size_t evict_to_target(std::vector<BindGroupEvictCandidate>* out,
                           size_t target_live = kUseCurrentLimit);

    // Lock-free telemetry counters for copy / blit / conversion bind groups.
    void record_copy_reused(uint64_t count = 1) noexcept {
        copy_reused_.fetch_add(count, std::memory_order_relaxed);
    }
    void record_copy_destroyed(uint64_t count = 1) noexcept {
        copy_destroyed_.fetch_add(count, std::memory_order_relaxed);
    }

    // Clears all currently tracked entries (e.g. device shutdown / device-lost reset) while
    // preserving lifetime monotonic telemetry and configured limit.
    void clear();

    BindGroupBudgetStats stats() const;

private:
    static constexpr uint32_t kNone = ~uint32_t{0};
    static constexpr uint8_t kSlotEmpty = 0;
    static constexpr uint8_t kSlotOccupied = 1;
    static constexpr uint8_t kSlotTombstone = 2;

    struct Node {
        uint32_t id = 0;
        uint32_t pin_count = 0;
        uint64_t owner_id = kBindGroupOwnerDevice;
        uint32_t prev = kNone;
        uint32_t next = kNone;
        bool in_use = false;
    };

    struct HashSlot {
        uint32_t key = 0;
        uint32_t node_idx = kNone;
        uint8_t state = kSlotEmpty;
    };

    void link_head(uint32_t& head, uint32_t& tail, uint32_t idx) noexcept;
    void unlink(uint32_t& head, uint32_t& tail, uint32_t idx) noexcept;

    static uint32_t hash_id(uint32_t id) noexcept;
    uint32_t find_node_locked(uint32_t id) const noexcept;
    void insert_map_locked(uint32_t id, uint32_t node_idx);
    void erase_map_locked(uint32_t id) noexcept;
    void rehash_map_locked(size_t new_cap);

    uint32_t alloc_node_locked();
    void free_node_locked(uint32_t idx) noexcept;
    void untrack_node_locked(uint32_t idx, bool was_evicted) noexcept;
    void sync_unpinned_atomics_locked() noexcept;
    size_t compute_evict_count_locked(size_t target_live, size_t max_candidates) const noexcept;

    mutable std::mutex mutex_;
    std::atomic<size_t> limit_{kDefaultBindGroupBudget};
    std::atomic<size_t> live_{0};
    std::atomic<size_t> unpinned_count_{0};
    std::atomic<uint32_t> unpinned_head_id_{0};
    std::atomic<uint64_t> copy_reused_{0};
    std::atomic<uint64_t> copy_destroyed_{0};

    std::vector<Node> nodes_;
    uint32_t free_head_ = kNone;

    uint32_t unpinned_head_ = kNone;
    uint32_t unpinned_tail_ = kNone;
    uint32_t pinned_head_ = kNone;
    uint32_t pinned_tail_ = kNone;
    size_t pinned_count_ = 0;

    std::vector<HashSlot> map_;
    size_t map_occupied_ = 0;
    size_t map_tombstones_ = 0;

    size_t peak_live_ = 0;
    uint64_t tracked_total_ = 0;
    uint64_t evicted_ = 0;
};

}  // namespace playgta6::gpu
