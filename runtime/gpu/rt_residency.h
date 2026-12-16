// Residency planning, bounded streaming TLAS/BLAS residency cache, and fault service for the paged
// RT arena (docs/RAYTRACING_DESIGN.md sections 3, 5, contract C2). Pure bookkeeping on top of
// gpu/rt_arena.h:
//  - AddressSource: the reflection `address_sources` of a program (which root params / root constants /
//    user-data dwords hold guest addresses, and which of them are BVH roots) and how to resolve them
//    against a dispatch's bound state into the guest ranges that have to be resident.
//  - BVH roots: the whole structure (header dw1 = size) and, through a TLAS, the structures its
//    instances reach. Needs the CPU to read the header/instances; pages a builder wrote on the GPU
//    cannot be walked -> skip reason structures_unavailable.
//  - StructureResidencyCache: strictly bounded, thread-safe (shared_mutex) TLAS/BLAS residency cache
//    tracking TLAS->BLAS reference edges so stale unreferenced BLAS pages evict cleanly without
//    dangling references and device teardown resets all pinned state completely.
//  - FaultTracker: the GPU logs non-resident accesses in pg6_rt_stats (word 0 = count, word 1 = log
//    attempts, words 2..31 = page + 1); the tracker turns a readback into pages made resident for the
//    next dispatch, counted, with lock-free stat reads and clean device-teardown reset.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <utility>
#include <vector>

#include "gpu/rt_arena.h"

namespace playgta6::gpu::rt_residency {

// C2 reflection field (per program), JSON array:
//   "address_sources": [
//     {"kind": "root_param",     "index": 3, "extent": 65536},               // root CBV/SRV/UAV: 64-bit GPU VA
//     {"kind": "root_constants", "index": 0, "dword": 2, "bvh_root": true},  // lo = dword, hi = dword + 1
//     {"kind": "user_data",      "index": 4, "extent": 256}                  // lo = user-data dword, hi = index + 1
//   ]
// `extent` (bytes, default 1 = just the page of the address) is the range made resident from the
// address. `bvh_root` marks the address as the header of a BVH structure: the whole structure and,
// for a TLAS, every BLAS its instances name are made resident.
enum class SourceKind : uint8_t { RootParam, RootConstants, UserData };

struct AddressSource {
    SourceKind kind = SourceKind::RootParam;
    uint32_t index = 0;
    uint32_t dword = 0;  // root_constants only
    uint64_t extent = 1;
    bool bvh_root = false;
};

bool parse_address_sources(const std::string& json, std::vector<AddressSource>* out, std::string* error);

// Why a source did not resolve to an address (counted per reason in Plan::unresolved_by_reason).
enum class Unresolved : uint8_t { NoInput, Unbound, Null, DescriptorTable, OutOfRange, Count };
const char* unresolved_name(Unresolved r);

// A descriptor table a user_data dword points at: `count` 32-byte-stride slots of GFX10 buffer
// descriptors (V#) starting at guest address `address`. Every buffer slot adds its range to the plan.
struct DescriptorTableRef {
    uint64_t address = 0;
    uint32_t stride = 32;
    uint32_t count = 0;
    bool truncated = false;         // the table has more slots than were offered (the caller clamped it)
    bool is_implicit_heap = false;  // SM 6.6 directly-indexed resource heap (also walk known live TLASes)
    uint64_t heap_byte_size = 0;    // total byte span of the bound implicit heap (capacity * stride, 0 = unknown)
};
constexpr uint32_t kMaxTableDescriptors = 64;
constexpr uint32_t kMaxTableSlotBytes = 64;

// Why a table slot added no range (Plan::table_skips).
enum class TableSkip : uint8_t { Zero, NotBuffer, Unreadable, NullBase, Truncated, Count };
const char* table_skip_name(TableSkip r);

// Bound state of one dispatch. Any callback may be empty (the source is then unresolved).
struct DispatchInputs {
    std::function<bool(uint32_t index, uint64_t* va)> root_param;
    std::function<bool(uint32_t index, uint32_t dword, uint32_t* value)> root_constant;
    std::function<bool(uint32_t index, uint32_t* value)> user_data;
    // Optional: why user_data(index) failed (default Unbound).
    std::function<Unresolved(uint32_t index)> user_data_failure;
    // Optional: the descriptor table user_data(index) points at (when user_data_failure says
    // DescriptorTable). False = not resolvable (stays counted as descriptor_table).
    std::function<bool(uint32_t index, DescriptorTableRef* table)> descriptor_table;
    // Guest memory read (bytes at a 40-bit address).
    std::function<bool(uint64_t addr, void* dst, size_t bytes)> read_guest;
    // Optional: live TLAS GPU VAs tracked by the BVH builder (walked for SM 6.6 implicit resource heaps
    // whose TLAS descriptor may reside past the kMaxTableDescriptors slot scan limit).
    std::function<void(std::vector<uint64_t>*)> known_tlas_addresses;
};

constexpr uint32_t kMaxInstances = 1u << 20;
constexpr uint64_t kMaxStructureBytes = 1ull << 30;
constexpr uint32_t kMaxWalkedStructures = 8192u;

struct Plan {
    std::vector<std::pair<uint64_t, uint64_t>> ranges;  // (address, size) to make resident
    uint64_t zero_guard_pages = 0;                      // pages 1..zero_guard_pages aliased to shared zero page
    uint32_t unresolved = 0;                            // sources the dispatch did not bind (or null)
    uint32_t unresolved_by_reason[static_cast<size_t>(Unresolved::Count)] = {};
    uint32_t tables_followed = 0;                       // descriptor tables walked (not counted unresolved)
    uint32_t table_buffers = 0;                         // buffer descriptors that added a range
    uint32_t table_skips[static_cast<size_t>(TableSkip::Count)] = {};
    uint32_t structures = 0;                            // BVH structures walked
    uint32_t bad_headers = 0;                           // bvh_root addresses without a valid header
    bool structures_unavailable = false;                // GPU-written or unreadable structure
    bool walk_truncated = false;                        // exceeded kMaxWalkedStructures ceiling

    // Clears all fields while preserving `ranges` capacity (unless it exceeds `max_retained_capacity`
    // when nonzero) so steady-state dispatches perform zero heap allocations.
    void reset(size_t max_retained_capacity = 0);
};

// Bounded, reusable flat open-addressing visited set for BVH residency walks (zero per-node mallocs
// and O(1) generation-stamped reset between dispatches).
struct PlanScratch {
    std::vector<uint64_t> visited_keys;
    std::vector<uint32_t> visited_stamps;
    uint32_t current_stamp = 0;
    uint32_t visited_count = 0;
    uint32_t max_walked_structures = kMaxWalkedStructures;

    void clear_for_walk();
    bool mark_visited(uint64_t addr);
    void trim(size_t max_slots = 512u);
    void reset();
    size_t bytes_allocated() const;
};

// Zero-alloc steady-state residency planner writing into caller-owned `*out` using `scratch`
// (or a bounded thread-local scratch when `scratch == nullptr`).
void plan_dispatch_into(const std::vector<AddressSource>& sources, const DispatchInputs& in,
                        const rt_arena::Arena* arena, Plan* out, PlanScratch* scratch = nullptr);

// Resolves `sources` against `in` (and walks BVH roots) into the ranges the dispatch needs. `arena`
// (optional) tells which pages are GPU-owned.
Plan plan_dispatch(const std::vector<AddressSource>& sources, const DispatchInputs& in, const rt_arena::Arena* arena);

struct Outcome {
    bool ok = true;
    rt_arena::SkipReason reason = rt_arena::SkipReason::Count;  // valid when !ok (already counted)
};

// plan_dispatch + ensure on the arena (begin_dispatch is the caller's). On failure the skip is counted
// on the arena and the dispatch must not be recorded. When `plan_out` is non-null, its `ranges`
// capacity is reused in place.
Outcome prepare_dispatch(rt_arena::Arena& arena, const std::vector<AddressSource>& sources, const DispatchInputs& in,
                         Plan* plan_out = nullptr, PlanScratch* scratch = nullptr);

// Reads a full 64 KiB RT arena page; if the full-page read fails (e.g. partially mapped guest
// region), falls back to reading sixteen 4 KiB subpages and zero-fills only unmapped subpages.
// Returns true if at least one subpage was readable.
bool read_arena_page_best_effort(const std::function<bool(uint64_t, void*, size_t)>& reader,
                                 uint64_t page_addr, uint8_t* dst, size_t page_bytes);

// -----------------------------------------------------------------------------
// Bounded streaming TLAS/BLAS residency cache (thread-safe, zero-alloc hot path)
// -----------------------------------------------------------------------------

struct StructureEntry {
    uint64_t id = 0;          // arena pin id (nonzero when resident)
    uint64_t gpu_addr = 0;    // 40-bit 256-byte aligned base address
    uint64_t byte_size = 0;   // structure size in bytes
    uint32_t page_count = 0;  // 64 KiB arena pages spanned
    uint32_t generation = 0;  // caller/header generation
    uint64_t last_frame = 0;  // most recent frame touching this structure
    uint32_t tlas_refs = 0;   // active TLASes referencing this BLAS (>0 blocks eviction)
    bool is_tlas = false;
};

struct ResidencyStats {
    uint32_t live_structures = 0;
    uint32_t live_tlas = 0;
    uint32_t live_blas = 0;
    uint32_t referenced_blas = 0;
    uint64_t pinned_pages = 0;
    uint64_t max_pinned_pages = 0;
    uint32_t max_structures = 0;
    uint64_t pins = 0;
    uint64_t hits = 0;
    uint64_t evictions = 0;
    uint64_t stale_evictions = 0;
    uint64_t rejected_invalid = 0;
    uint64_t rejected_budget = 0;
    uint64_t resets = 0;
};

// Manages bounded TLAS/BLAS pinning against an `rt_arena::Arena` under sustained 3D-world streaming:
//  - Strictly enforces `max_pinned_pages` (capped to arena capacity) and `max_structures`.
//  - Tracks TLAS -> BLAS reference edges so referenced BLASes are never evicted (zero dangling refs).
//  - Uses `std::shared_mutex` so concurrent read-mostly lookups (`contains`, `lookup`, `stats`) run
//    without mutual exclusion while updates/evictions serialize cleanly.
//  - Pre-allocates flat slot & open-addressing hash storage for zero steady-state heap allocations.
class StructureResidencyCache {
public:
    explicit StructureResidencyCache(uint64_t max_pinned_pages = 0, uint32_t max_structures = 4096u);

    void begin_frame();
    uint64_t current_frame() const;

    // Read-mostly lock-clean lookups (shared lock).
    bool contains(uint64_t gpu_addr) const;
    bool lookup(uint64_t gpu_addr, StructureEntry* out) const;
    ResidencyStats stats() const;

    // Ensures a BLAS/TLAS is pinned in `arena` within bounded page/structure budgets, evicting
    // unreferenced LRU BLASes (and stale previous-frame TLASes if needed) before failing ArenaFull.
    rt_arena::Ensure pin_or_touch(rt_arena::Arena& arena, uint64_t gpu_addr, uint64_t byte_size, bool is_tlas,
                                  uint32_t generation = 0);

    // O(1) MRU refresh for an already-resident structure (zero allocs).
    bool touch(uint64_t gpu_addr);

    // Replaces the set of resident BLAS addresses referenced by `tlas_addr`. Deduplicates inputs,
    // updates `tlas_refs` atomically with no transient 0-ref window, and ignores non-resident addrs.
    bool set_tlas_references(uint64_t tlas_addr, const uint64_t* blas_addrs, size_t count);

    // Releases a structure from `arena` and the cache. Refuses to release a BLAS still referenced by
    // a live TLAS (`tlas_refs > 0`) unless `force == true`.
    bool release(rt_arena::Arena& arena, uint64_t gpu_addr, bool force = false);

    // Evicts all unreferenced (`tlas_refs == 0`) structures idle for more than `max_idle_frames`.
    // Returns the number of structures evicted.
    uint32_t evict_stale(rt_arena::Arena& arena, uint64_t max_idle_frames);

    // Complete device teardown reset: releases all pinned structures from `arena` (if non-null) and
    // zeroes all residency tracking state cleanly.
    void reset(rt_arena::Arena* arena = nullptr);

private:
    static constexpr uint32_t kNoSlot = 0xFFFFFFFFu;

    struct Slot {
        StructureEntry entry{};
        uint32_t lru_prev = kNoSlot;
        uint32_t lru_next = kNoSlot;
        bool active = false;
        std::vector<uint32_t> referenced_slots;  // TLAS only: deduplicated BLAS slot indices
    };

    static size_t hash_addr(uint64_t addr) noexcept;
    uint32_t find_slot_locked(uint64_t masked_addr) const noexcept;
    void insert_index_locked(uint64_t masked_addr, uint32_t slot_idx) noexcept;
    void erase_index_locked(uint64_t masked_addr) noexcept;
    void lru_unlink_locked(uint32_t idx) noexcept;
    void lru_push_front_locked(uint32_t idx) noexcept;
    void lru_move_front_locked(uint32_t idx) noexcept;
    void clear_tlas_refs_locked(Slot& tlas_slot) noexcept;
    void release_slot_locked(rt_arena::Arena* arena, uint32_t idx) noexcept;
    bool evict_one_locked(rt_arena::Arena& arena, uint32_t skip_slot = kNoSlot,
                          bool allow_tlas_eviction = false) noexcept;

    mutable std::shared_mutex mutex_;
    uint64_t max_pinned_pages_ = 0;
    uint32_t max_structures_ = 0;
    uint64_t frame_ = 1;
    uint64_t next_pin_id_ = 1;

    std::vector<Slot> slots_;
    std::vector<uint32_t> free_slots_;
    std::vector<uint32_t> hash_table_;  // stores slot index or kNoSlot
    size_t hash_mask_ = 0;
    uint32_t lru_head_ = kNoSlot;  // MRU
    uint32_t lru_tail_ = kNoSlot;  // LRU

    // Reusable scratch buffer for set_tlas_references() deduplication (zero steady-state allocs).
    std::vector<uint32_t> scratch_new_refs_;

    uint32_t live_structures_ = 0;
    uint32_t live_tlas_ = 0;
    uint32_t live_blas_ = 0;
    uint32_t referenced_blas_ = 0;
    uint64_t pinned_pages_ = 0;
    uint64_t pins_ = 0;
    uint64_t hits_ = 0;
    uint64_t evictions_ = 0;
    uint64_t stale_evictions_ = 0;
    uint64_t rejected_invalid_ = 0;
    uint64_t rejected_budget_ = 0;
    uint64_t resets_ = 0;
};

constexpr uint32_t kFaultLogEntries = 30;
constexpr uint32_t kStatsWords = 32;  // words of pg6_rt_stats the tracker reads
constexpr uint32_t kMaxFaultSamplePages = 8;

struct FaultStats {
    uint64_t faults = 0;                  // total counted by the GPU
    uint64_t pages_serviced = 0;          // newly made resident because of a fault
    uint64_t pages_already_resident = 0;  // logged, but resident by the time we looked (stale directory)
    uint64_t pages_unserviceable = 0;     // arena full, table full or out of range
    uint64_t null_page_faults = 0;        // logged page == 0 (null guard region)
    uint64_t unlogged = 0;                // faults whose page the 30-entry log could not hold
    uint64_t readbacks = 0;
    uint32_t sample_page_count = 0;
    uint64_t sample_pages[kMaxFaultSamplePages] = {};  // first distinct faulted page indices
};

class FaultTracker {
public:
    // `words` = the first kStatsWords dwords of pg6_rt_stats read back. Makes the logged pages resident
    // (they upload with the next dispatch's prepare) and updates the arena's rt_fault. Returns true when
    // the caller must zero words 1..31 (never word 0, the monotonic counter) before the next frame.
    bool consume(const uint32_t* words, size_t count, rt_arena::Arena& arena);

    // Resets monotonic GPU counter tracking and all counters on device teardown/recreation.
    void reset();

    // Lock-free atomic snapshot safe to call concurrently from diagnostics/HUD threads.
    FaultStats stats() const;
    std::string json() const;

private:
    mutable std::mutex write_mutex_;
    uint32_t last_count_ = 0;
    std::atomic<uint64_t> faults_{0};
    std::atomic<uint64_t> pages_serviced_{0};
    std::atomic<uint64_t> pages_already_resident_{0};
    std::atomic<uint64_t> pages_unserviceable_{0};
    std::atomic<uint64_t> null_page_faults_{0};
    std::atomic<uint64_t> unlogged_{0};
    std::atomic<uint64_t> readbacks_{0};
    std::atomic<uint32_t> sample_page_count_{0};
    std::atomic<uint64_t> sample_pages_[kMaxFaultSamplePages]{};
};

}  // namespace playgta6::gpu::rt_residency
