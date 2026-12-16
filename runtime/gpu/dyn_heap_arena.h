// Dynamic descriptor heap view (docs/DYNAMIC_DESCRIPTOR_ABI.md, #2419): the runtime half of the
// binding ABI for buffer descriptors a stage loads at a run-time offset the translator cannot bound
// (`unresolved: dynamic_offset_unbounded`: bindless / SM 6.6 heap indexing with a data-dependent
// index, descriptors picked per workgroup).
//
// The stage keeps the V# words as run-time values (read from a mirror of the shader-visible
// resource heap) and reaches the buffer through its 48-bit base address: the runtime keeps the
// buffer resources the heap references resident in one read-only arena buffer and publishes a
// sorted VA -> arena range table the WGSL prelude binary-searches. Three bindings in group 3:
//   24  pg6_dyn_meta:  array<u32> (read)   header | heap words (32-byte slots) | ranges
//   25  pg6_dyn_arena: array<u32> (read)   resident resources, 256-byte aligned
//   26  pg6_dyn_ctx:   uniform             per-dispatch byte offsets of the stage's table bases
//
// Pure bookkeeping (no WebGPU): residency with LRU eviction across dispatches, the copies that
// refresh a resident resource whose content version changed (GPU copy resource -> arena before the
// dispatch), the packed meta buffer, the heap scan that finds the referenced buffers, the WGSL
// prelude and its CPU twin. Not wired into the state bridge yet: nothing calls it until the
// translator emits the `dyn_heap` sources and BridgeOptions gains the (default-off) switch.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace playgta6::gpu::dyn_heap {

constexpr uint32_t kBindGroup = 3;
constexpr uint32_t kBindMeta = 24;
constexpr uint32_t kBindArena = 25;
constexpr uint32_t kBindCtx = 26;
constexpr uint32_t kBindArena1 = 27;
constexpr uint32_t kBindArena2 = 28;
constexpr uint32_t kBindArena3 = 29;

constexpr uint32_t kArenaCount = 4;
constexpr uint64_t kMaxSingleArenaBytes = 512ull << 20;  // WebGPU/Dawn maxStorageBufferBindingSize cap
constexpr uint32_t kArenaIdBit = 0x80000000u;            // bit 31 = arena_index bit 0 (legacy arena 1 bit)
constexpr uint32_t kArenaIdHiBit = 0x40000000u;          // bit 30 = arena_index bit 1 (arenas 2..3)
constexpr uint32_t kArenaOffsetMask = 0x3fffffffu;       // bits 29:0 = byte offset inside <= 512 MiB arena

inline constexpr uint32_t encode_arena_offset(uint32_t arena_index, uint64_t arena_offset) noexcept {
    return static_cast<uint32_t>(arena_offset & kArenaOffsetMask) |
           ((arena_index & 1u) != 0u ? kArenaIdBit : 0u) |
           ((arena_index & 2u) != 0u ? kArenaIdHiBit : 0u);
}

inline constexpr uint32_t decode_arena_index(uint32_t encoded) noexcept {
    return ((encoded >> 31u) & 1u) | ((encoded >> 29u) & 2u);
}

// pg6_dyn_ctx: base_byte[kMaxBases] (vec4-packed): byte offset, inside the heap words, of the table
// (or heap start) the stage's base k names (reflection `dyn_heap.bases[k]`).
constexpr uint32_t kMaxBases = 8;
constexpr uint32_t kCtxBytes = kMaxBases * 4;

// pg6_dyn_meta header (dwords).
constexpr uint32_t kMetaMagic = 0x48443650u;  // "P6DH"
constexpr uint32_t kMetaVersion = 1;
constexpr uint32_t kHeaderDwords = 8;
constexpr uint32_t kHdrMagic = 0, kHdrVersion = 1, kHdrHeapSlots = 2, kHdrWordsDw = 3, kHdrRangeCount = 4,
                   kHdrRangesDw = 5, kHdrArenaBytes = 6;
constexpr uint32_t kSlotBytes = 32;  // CBV_SRV_UAV slot (descriptor_words.h kViewSlotBytes)
constexpr uint32_t kSlotDwords = kSlotBytes / 4;
// One range: {va_lo, va_hi (bits 47:32), bytes, (arena_index << 31) | arena byte offset}, sorted by VA, disjoint.
constexpr uint32_t kRangeDwords = 4;

constexpr uint64_t kArenaAlign = 256;               // minStorageBufferOffsetAlignment
constexpr uint64_t kMaxArenaBytes = kMaxSingleArenaBytes * kArenaCount;  // 4 x 512 MiB = 2 GiB
constexpr uint64_t kVaMask = (1ull << 48) - 1;
constexpr uint32_t kRawResourceIdBit = 0x80000000u;         // synthetic resource IDs for raw-VA spans
constexpr uint64_t kMaxRawVSharpBytes = 32ull << 20;        // bounded raw V# span cap
constexpr uint64_t kMaxRawSentinelVSharpBytes = 4ull << 20; // unbounded (0x80000000+) raw V# span cap
constexpr uint64_t kMaxRawCoalescedSpanBytes = 32ull << 20; // coalesced raw span cap
constexpr uint64_t kRawCoalesceGapBytes = 4096u;            // merge raw V# spans within one 4 KiB page

// A buffer resource a heap descriptor points into. `version` changes whenever its content does
// (CPU upload, GPU write); the arena copy is refreshed when it differs.
struct Resource {
    uint32_t id = 0;
    uint64_t va = 0;
    uint64_t bytes = 0;
    uint64_t version = 0;
};

// GPU copy the caller encodes before the dispatch: resource bytes [src_offset, src_offset + bytes)
// -> arena[arena_index] at [arena_offset, arena_offset + bytes).
struct CopyOp {
    uint32_t resource_id = 0;
    uint64_t arena_offset = 0;
    uint64_t bytes = 0;  // copy bytes rounded up to 4 (copyBufferToBuffer granularity)
    uint32_t arena_index = 0;
    uint64_t src_offset = 0;
};

// Bounded, lossless set of 4-byte-aligned dirty subranges inside a resident resource.
// Keeps up to kMaxRanges disjoint spans (merging adjacent spans within kCoalesceGapBytes, or the
// closest adjacent pair on overflow) so small writes at opposite ends of a large buffer never
// force a full-buffer GPU copy.
struct DirtyRange {
    uint64_t begin = 0;
    uint64_t end = 0;
};

struct DirtyRangeSet {
    static constexpr size_t kMaxRanges = 4u;
    static constexpr uint64_t kCoalesceGapBytes = 4096u;
    DirtyRange ranges[kMaxRanges] = {};
    uint8_t count = 0;
    bool full = false;

    void mark_full() noexcept {
        count = 0;
        full = true;
    }
    void clear() noexcept {
        count = 0;
        full = false;
    }
    bool empty() const noexcept { return !full && count == 0; }
    void add(uint64_t offset, uint64_t bytes) noexcept;
};

enum class Skip : uint8_t { Empty, TooLarge, Overlap, ArenaFull, Deferred, Count };
const char* skip_name(Skip s);

struct Plan {
    std::vector<CopyOp> copies;
    uint32_t resident = 0;  // wanted resources resident after the plan
    uint32_t skipped[static_cast<size_t>(Skip::Count)] = {};
    bool ranges_changed = false;  // the range table must be re-packed
    uint64_t largest_arena_full_bytes = 0;
    void clear();
};

struct Stats {
    uint64_t resident_resources = 0, resident_bytes = 0;
    uint64_t plans = 0, copies = 0, copy_bytes = 0, subrange_copies = 0, evictions = 0;
    uint64_t skipped[static_cast<size_t>(Skip::Count)] = {};
};

class Arena {
public:
    explicit Arena(uint64_t capacity_bytes);

    uint64_t capacity() const { return capacity_; }
    uint64_t arena_capacity(uint32_t idx) const { return idx < kArenaCount ? arena_cap_[idx] : 0; }

    // Makes `wanted` resident for the dispatch of `epoch` (monotonic, e.g. the dispatch serial):
    // new resources are placed (evicting least-recently-wanted ones from earlier epochs when the
    // arena is full), resident ones whose version changed are re-copied. Duplicates are ignored.
    // At most `max_new` resources / `max_new_bytes` are placed per call; the rest are skipped as
    // `deferred` and placed by a later call, so one dispatch never carries the whole warm-up copy.
    void plan(const Resource* wanted, size_t count, uint64_t epoch, Plan* out, uint32_t max_new = UINT32_MAX,
              uint64_t max_new_bytes = UINT64_MAX,
              std::unordered_map<uint32_t, DirtyRangeSet>* dirty_ranges = nullptr);
    // Incremental fast path when the resident selection did not change: emits only subrange/full
    // copies for resident entries present in `dirty_ranges` and updates their versions.
    void plan_dirty_only(const std::unordered_map<uint32_t, uint64_t>& versions,
                         std::unordered_map<uint32_t, DirtyRangeSet>* dirty_ranges, Plan* out);
    // Targeted defragmentation: evicts entries from the highest arena offset downward in the best
    // candidate arena until a contiguous free block of `required_bytes` (aligned to kArenaAlign)
    // opens up, preserving large front-of-arena buffers untouched.
    bool evict_tail_to_fit(uint64_t required_bytes);
    void forget(uint32_t resource_id);  // resource destroyed or its memory remapped
    void reset();                       // device lost / teardown
    // New capacity (splits across arena 0 <= 512 MiB and arena 1 <= 512 MiB): every resource is dropped.
    void resize(uint64_t capacity_bytes);
    bool contains(uint32_t resource_id) const { return by_id_.count(resource_id) != 0; }
    // Arena offset, byte size, and optional arena index of a resident resource; false when not resident.
    bool find(uint32_t resource_id, uint64_t* arena_offset, uint64_t* bytes, uint32_t* arena_index = nullptr) const;
    void for_each_resident(
        const std::function<void(uint32_t id, uint32_t arena_index, uint64_t arena_offset, uint64_t bytes)>& fn) const {
        for (const auto& [id, e] : by_id_) {
            fn(id, e.arena_index, e.arena_offset, e.bytes);
        }
    }

    size_t range_count() const { return by_va_.size(); }
    // header | heap_words (heap_slots * 8 dwords) | ranges.
    void pack_meta(const uint32_t* heap_words, uint32_t heap_slots, std::vector<uint32_t>* out) const;
    // Packs only the header and sorted range table (skipping heap_slots * 8 zero dwords).
    void pack_header_and_ranges(uint32_t heap_slots, uint32_t out_header[kHeaderDwords],
                                std::vector<uint32_t>* out_ranges) const;
    // Arena offset of `va` and bytes valid from it; false when no resident range holds it.
    bool resolve(uint64_t va, uint64_t* arena_offset, uint64_t* valid_bytes, uint32_t* arena_index = nullptr) const;

    const Stats& stats() const { return stats_; }

private:
    struct Entry {
        uint64_t va = 0, bytes = 0, alloc = 0, arena_offset = 0, version = 0, last_epoch = 0;
        uint32_t arena_index = 0;
    };

    void emit_dirty_copies(uint32_t id, const Entry& e, std::unordered_map<uint32_t, DirtyRangeSet>* dirty_ranges,
                           Plan* out);
    bool allocate(uint64_t size, uint32_t* arena_index, uint64_t* offset);
    void release(uint32_t arena_index, uint64_t offset, uint64_t size);
    void evict(uint32_t id);
    bool overlaps(uint64_t va, uint64_t bytes) const;
    bool evict_stale_overlaps(uint64_t va, uint64_t bytes, uint64_t epoch);

    uint64_t capacity_ = 0;
    uint64_t arena_cap_[kArenaCount] = {};
    Stats stats_{};
    std::map<uint32_t, Entry> by_id_;
    std::map<uint64_t, uint32_t> by_va_;       // range start -> resource id
    std::map<uint64_t, uint64_t> free_[kArenaCount];  // per-arena free block offset -> size
    std::unordered_set<uint32_t> plan_seen_;          // reusable scratch for plan()
};

// Which buffer resources the buffer descriptors of a heap (or table) reference. `lookup` maps a V#
// base address to the resource holding it; each resource is listed once, in slot order. When
// `raw_out` is non-null, unmapped V# descriptors (Xbox raw-VA allocations with no ID3D12Resource)
// are collected, clipped against registered resources, and coalesced into disjoint spans.
struct RawSpan {
    uint64_t va = 0;
    uint64_t bytes = 0;
};
struct ScanStats {
    uint32_t buffers = 0, images = 0, zero = 0, unknown = 0, unmapped = 0;
};
using LookupFn = std::function<bool(uint64_t va, Resource* out)>;
void collect_heap_buffers(const uint32_t* heap_words, uint32_t slots, const LookupFn& lookup,
                          std::vector<Resource>* out, ScanStats* stats,
                          std::vector<RawSpan>* raw_out = nullptr);

// CPU twins of the prelude functions (same arithmetic, for tests and the boot-report probe).
uint32_t twin_word(const std::vector<uint32_t>& meta, const uint32_t ctx_base_byte[kMaxBases], uint32_t base_id,
                   uint32_t byte_offset);
// {arena byte offset, valid bytes} of the buffer the V# names; {0, 0} when it is not resident.
void twin_resolve(const std::vector<uint32_t>& meta, const uint32_t vsharp[4], uint32_t out[2]);
uint32_t twin_load32(const std::vector<uint32_t>& arena_dwords, const uint32_t resolved[2], uint32_t byte_offset,
                     const std::vector<uint32_t>* arena1_dwords = nullptr,
                     const std::vector<uint32_t>* arena2_dwords = nullptr,
                     const std::vector<uint32_t>* arena3_dwords = nullptr);

// The runtime-owned WGSL prelude (versioned with kMetaVersion) the loader prepends to a stage whose
// reflection has a `dyn_heap` block, like the RT prelude.
extern const char kPreludeWgsl[];

}  // namespace playgta6::gpu::dyn_heap
