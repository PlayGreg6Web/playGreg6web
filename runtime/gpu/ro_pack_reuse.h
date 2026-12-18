#pragma once

// Reuse of already-built `ro_pack` sets across draws and presents (#2419).
//
// A packed set is a pure function of its plan (header words + the source ranges each copy reads)
// and of the source bytes. When a set with the same plan was built before and nothing has written
// any of its source ranges since, its copies would write the same bytes again. With boot option
// `ro_pack_reuse` (PG6_RO_PACK_REUSE=0|1, default on at boot):
//
//   Record side (CommandListBridge::prepare_ro_pack): a set's slice comes from the reuse Store,
//   keyed by the exact plan words (not a hash): the same plan gets the same slice. The header copy
//   and entry copies are recorded as a Segment (byte range of the list's packet stream).
//
//   Submit side (Device::submit_parts): the decision is made in GPU order, at the ring sink. A
//   WriteTracker sees every packet the device sends, and records, per 4 KiB page of each buffer, the
//   sequence number of the last packet that could write it: CreateBuffer / DestroyResource /
//   WriteBuffer / ResolveQuery, and every Draw* / Dispatch* for each writable storage buffer binding
//   of the bind groups bound at that point (range from the bind group entry and its dynamic offset).
//   An opcode it does not know invalidates everything. A segment is skipped (its bytes are not
//   sent) when its slice still holds the build of the same Store entry, no packet wrote that slice
//   range since, and no source range was written since. Otherwise it is sent, and the slice's state
//   becomes "built here".
//
// Lists record ahead of execution and may execute several times, so record time only picks the
// slice; whether the copies run is decided per execution. A Store eviction never breaks a recorded
// list: its segment no longer matches the slice's state and is sent again.
//
// Per-copy reuse across presents: the sources of most sets move between presents (rotated buffers,
// ring offsets), so a set's exact plan is rarely seen again, while its layout (total size, header,
// per copy destination and length) is. A new key adopts the entry of a key with the same layout that
// was not used in the current present: same slice, same generation. The submit side keeps the build
// state per copy (source buffer, offset, length, sequence number when it was copied): a segment whose
// slice holds a build of its generation sends only the copies whose source moved or was written
// since, or whose slice range was written by anything else since, plus the header if its range was
// written. Each copy of a segment is a SetBindGroup2 + DispatchCompute of its own after the params
// uploads and SetComputePipeline, so any subset of them can go out.
//
// Device loss: the GPU worker's recovery recreates every buffer zeroed and bumps its device generation
// (os::wgpu_device_generation). The submit side checks it before deciding a part's segments: when it
// grows it forgets every build, so each set's next use sends all of its copies again.
//
// GPU hazards: a slice is only rewritten by packets later in the device stream than the work that
// read it, and the stream is one WebGPU queue, which orders a later pass's writes after an earlier
// pass's reads (across submits and presents too). A set's copies run in a compute pass outside any
// render pass, so a draw that read the earlier contents is in an earlier pass. This is the rule the
// full re-send of a changed set already relies on; a per-copy send writes a subset of those bytes.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gpu/device_generation.h"
#include "gpu/ro_pack_bridge.h"
#include "gpu/ro_pack_cap.h"
#include "os/os_shim.h"

namespace playgta6::gpu::ro_pack_reuse {

// Process-wide switch (boot option `ro_pack_reuse`, PG6_RO_PACK_REUSE=0|1; the boot default is on,
// the switch itself starts off until boot sets it).
void set_enabled(bool enabled) noexcept;
bool enabled() noexcept;

inline constexpr uint64_t kPageBytes = 4096;
inline constexpr uint64_t kSliceAlign = ro_pack::kSliceAlignBytes;  // slices start and grow in 256 B steps
inline constexpr uint64_t kSlabBytes = 32ull << 20;  // slab size (32 MiB lets larger sets cache within the 128 MiB store)
inline constexpr uint32_t kDefaultStoreMb = 128;     // cap of cached sets' slabs (PG6_RO_PACK_REUSE_MB)
inline constexpr uint32_t kMaxStoreMb = 1024;
inline constexpr uint32_t kAutoSlabs = 0xffffffffu;  // Store: max slabs from store_mb() at first use
inline constexpr uint32_t kMaxEntries = 16384;

// Store cap in MiB (boot option `ro_pack_reuse_mb`, PG6_RO_PACK_REUSE_MB; clamped to 32..kMaxStoreMb).
void set_store_mb(uint32_t mb) noexcept;
uint32_t store_mb() noexcept;

// The exact identity of a packed set's bytes: total size, header words, and per copy the source
// buffer, offset and length and the destination word offset.
void build_key(const ro_pack::PackPlan& plan, std::vector<uint32_t>* out);

// ---- Record side ----

struct Placement {
    uint32_t buffer_id = 0;  // slab buffer
    uint64_t offset = 0;     // slice offset inside the slab (kSliceAlign aligned)
    uint64_t size = 0;       // slice bytes (the plan's total_bytes)
    uint64_t gen = 0;        // Store entry identity (never reused)
    bool hit = false;        // the Store already held this key
};

struct StoreStats {
    uint64_t hits = 0;
    uint64_t inserts = 0;
    uint64_t evictions = 0;
    uint64_t refused = 0;      // too large, or no room without evicting a set of the current present
    uint64_t reinserts = 0;    // inserts of a key evicted before (capacity misses)
    uint64_t slabs = 0;
    uint64_t entries = 0;
    uint64_t live_bytes = 0;   // allocated slice bytes (256 B rounded)
    // First use of an entry in a present: the per-present working set, its exact bytes and what
    // power-of-two blocks (4 KiB ..) would take.
    uint64_t distinct = 0;
    uint64_t distinct_bytes = 0;
    uint64_t distinct_pow2_bytes = 0;
    // New keys whose layout (total size, header, per copy length and destination) matches an earlier
    // key: how many of their copies read another source buffer or offset than that key's.
    uint64_t layout_matches = 0;
    uint64_t layout_copies = 0;
    uint64_t layout_copies_buffer = 0;   // another source buffer
    uint64_t layout_copies_offset = 0;   // same buffer, another offset
    uint64_t layout_bytes = 0;
    uint64_t layout_changed_bytes = 0;
    uint64_t layout_one_copy = 0;        // exactly one copy differs
    // New keys that took over the entry of a key with the same layout not used in this present, and
    // how many of their copies read the same source range as that key's.
    uint64_t adopted = 0;
    uint64_t adopted_copies = 0;
    uint64_t adopted_same = 0;
};

// Slices for cached sets: 256 B aligned best-fit ranges in up to `max_slabs` slabs of `slab_bytes`
// (free ranges coalesce). When no free range fits: evict least recently used entries not used in
// this present or the previous one, then add a slab while under the cap, then evict entries of
// the previous present; an entry used in the current present is never evicted (the set is refused
// and gets a one-off slice instead), so when the working set exceeds the cap, a stable subset of
// it stays cached across presents instead of LRU cycling through all of it. A key not in the Store
// first adopts an entry of the same layout not used in this present (the one with the most equal
// sources; see the header comment). Not thread-safe on its own (callers sharing a Store lock mutex()).
class Store {
public:
    explicit Store(uint64_t slab_bytes = kSlabBytes, uint32_t max_slabs = kAutoSlabs,
                   uint32_t max_entries = kMaxEntries);
    // Dedicated lock for callers sharing one Store across recording threads (keeps it off
    // StateBridgeDevice::objects_mutex_). Lock order: Store::mutex() before submit_mutex_.
    std::mutex& mutex() const noexcept { return mutex_; }
    // The slice for `key` (`bytes` long) at record-time present `present`: its entry's (hit) or a
    // new one. `new_slab()` returns the buffer id of a new `slab_bytes` slab (0: none). False: not
    // cached (use a one-off slice). An adopted entry keeps its slice and generation (hit false).
    bool place(std::span<const uint32_t> key, uint64_t bytes, uint64_t present,
               const std::function<uint32_t()>& new_slab, Placement* out);
    const StoreStats& stats() const noexcept { return stats_; }
    // Free bytes and largest free range over all slabs (tests).
    uint64_t free_bytes() const noexcept;
    uint64_t largest_free() const noexcept;

private:
    struct LayoutSource {
        uint32_t buffer = 0;
        uint32_t off_lo = 0;
        uint32_t off_hi = 0;
    };
    struct LayoutRecord {
        static constexpr uint32_t kInlineCopies = 8;
        size_t key_size = 0;
        uint32_t copy_count = 0;
        std::array<LayoutSource, kInlineCopies> inline_src{};
        std::vector<LayoutSource> overflow_src;
    };
    struct Entry {
        std::vector<uint32_t> key;
        uint64_t hash = 0;
        uint32_t slab = 0;
        uint64_t offset = 0;
        uint64_t alloc = 0;  // allocated bytes (size rounded up to kSliceAlign)
        uint64_t gen = 0;
        uint64_t size = 0;
        uint64_t last_present = 0;
        uint64_t layout = 0;  // layout hash (0: the key is not a build_key)
        std::list<uint32_t>::iterator lru;
        bool live = false;
    };
    struct Slab {
        uint32_t buffer_id = 0;
        std::map<uint64_t, uint64_t> free;  // offset -> bytes, coalesced
    };

    static void store_layout_sources(LayoutRecord& rec, std::span<const uint32_t> key, size_t first, uint32_t copies);
    void note_use(Entry& e, uint64_t present, bool fresh = false);
    void note_layout(std::span<const uint32_t> key, uint64_t layout, size_t first);
    // The entry with `key`'s layout not used in `present` with the most equal sources, or -1.
    int64_t adoptable(std::span<const uint32_t> key, uint64_t layout, size_t first, uint64_t bytes,
                      uint64_t present) const;
    void erase_index(std::unordered_multimap<uint64_t, uint32_t>& map, uint64_t hash, uint32_t idx);
    bool alloc_range(uint64_t bytes, uint32_t* slab, uint64_t* offset);
    void free_range(uint32_t slab, uint64_t offset, uint64_t bytes);
    void evict(uint32_t idx);
    // Evicts LRU entries last used before `before` until `bytes` fit (true) or none is left.
    bool evict_until_fits(uint64_t bytes, uint64_t before, uint32_t* slab, uint64_t* offset);

    mutable std::mutex mutex_;
    uint64_t slab_bytes_;
    uint32_t max_slabs_;
    uint32_t max_entries_;
    std::vector<Slab> slabs_;
    std::vector<Entry> entries_;
    std::vector<uint32_t> free_entries_;
    std::unordered_multimap<uint64_t, uint32_t> by_hash_;
    std::unordered_set<uint64_t> evicted_;                // key hashes evicted (reinserts), bounded
    std::unordered_map<uint64_t, LayoutRecord> layouts_;  // layout hash -> last copy sources, bounded
    std::unordered_multimap<uint64_t, uint32_t> by_layout_;  // layout hash -> live entries
    std::list<uint32_t> lru_;                             // front = most recent
    uint64_t next_gen_ = 1;
    StoreStats stats_;
};

// One recorded set: bytes [begin, end) of the list's stream are its header copy and entry copies.
// A split segment (header_end != 0) is [begin, header_end) the header copy, [header_end, copies_at)
// the copies' params uploads and SetComputePipeline, then each copy's own packets (Segments::ranges);
// any other segment only goes out whole.
struct Segment {
    size_t begin = 0;
    size_t end = 0;
    size_t header_end = 0;
    size_t copies_at = 0;
    uint64_t header_bytes = 0;  // slice bytes the header copy writes
    Placement place;
    uint32_t src_begin = 0;  // into Segments::sources (and Segments::ranges)
    uint32_t src_count = 0;
    uint32_t copies = 0;
    uint64_t copy_bytes = 0;
    // Optional same-target render-pass split around this segment (#2419): when Send::None skips
    // [begin, end), elide the EndRenderPass at [split_end_begin, split_end_end) and the matching
    // load-only BeginRenderPass at [reopen_begin, reopen_end) so the render pass stays open.
    size_t split_end_begin = 0;
    size_t split_end_end = 0;
    size_t reopen_begin = 0;
    size_t reopen_end = 0;
};

// True when the encoded BeginRenderPass packets at `prev_begin` and `reopen_begin` target the exact
// same attachments (texture, view, non-discard storeOp, read_only) and `reopen_begin` loads every
// attachment (no Clear loadOp).
bool same_render_pass_targets_and_loads_only(const uint8_t* bytes, size_t n, size_t prev_begin,
                                             size_t reopen_begin) noexcept;

// True when `bytes` still holds a live sole EndRenderPass at [s.split_end_begin, s.split_end_end),
// a live load-only BeginRenderPass at [s.reopen_begin, s.reopen_end), only non-writing device-level
// packets in [s.split_end_end, s.begin), and only legal mid-pass device-level packets in
// [s.end, s.reopen_begin).
bool can_elide_render_pass_split(const uint8_t* bytes, size_t n, const Segment& s) noexcept;

struct SourceRange {
    uint32_t buffer_id = 0;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint64_t dst = 0;  // byte offset in the slice
};

// A command list's segments in stream order (cleared with the list's Reset).
struct Segments {
    std::vector<Segment> segs;
    std::vector<SourceRange> sources;
    std::vector<std::pair<size_t, size_t>> ranges;  // per source: its copy's stream bytes (empty: whole only)

    void clear() noexcept {
        segs.clear();
        sources.clear();
        ranges.clear();
    }
    bool empty() const noexcept { return segs.empty(); }
    void add(size_t begin, size_t end, const Placement& place, const ro_pack::PackPlan& plan);
    // A split segment; `copy_ranges` per plan copy (CopyParamsCache::emit_batch with ranges).
    void add(size_t begin, size_t header_end, size_t end, const Placement& place, const ro_pack::PackPlan& plan,
             std::span<const std::pair<size_t, size_t>> copy_ranges);
    // Attaches a candidate same-target render-pass split to `segs[seg_index]` if `bytes` holds a
    // sole EndRenderPass at [split_end_begin, split_end_end) and a matching load-only
    // BeginRenderPass at [reopen_begin, reopen_end) targeting the same attachments as `prev_begin`.
    bool attach_render_pass_split(size_t seg_index, const uint8_t* bytes, size_t n, size_t prev_begin,
                                  size_t split_end_begin, size_t split_end_end, size_t reopen_begin,
                                  size_t reopen_end) noexcept;
};

// ---- Submit side ----

// Last-write sequence numbers per buffer page, from the packets sent (see the header comment).
// Not thread-safe: fed under the device's submit lock.
class WriteTracker {
public:
    void note_stream(const uint8_t* bytes, size_t n);
    // Whether no packet since `seq` (exclusive) may have written [offset, offset + bytes) of `buffer`.
    bool unchanged_since(uint32_t buffer, uint64_t offset, uint64_t bytes, uint64_t seq) const;
    uint64_t seq() const noexcept { return seq_; }
    uint64_t presents() const noexcept { return presents_; }
    // Dispatch and CopyBuffer writes to `buffer` inside a segment are the segment's own copies (its
    // slice): the segment state covers them. Outside a segment they count like any other write.
    void set_in_segment(bool in_segment) noexcept;
    void note_managed(uint32_t buffer) { managed_.insert(buffer); }
    void invalidate_all() noexcept { global_seq_ = ++seq_; }

private:
    static constexpr uint64_t kChunkPages = 256;  // 1 MiB
    static constexpr uint32_t kFlatIdLimit = 65536u;
    static constexpr uint32_t kEmptySlot = 0xffffffffu;

    // Hybrid O(1) flat-indexed pool for dense low IDs (< kFlatIdLimit) + hash map for high IDs.
    template <typename T>
    class FlatIdMap {
    public:
        T* find(uint32_t id) noexcept {
            if (id < flat_idx_.size()) {
                const uint32_t slot = flat_idx_[id];
                return slot != kEmptySlot ? &pool_[slot] : nullptr;
            }
            if (id < kFlatIdLimit) {
                return nullptr;
            }
            const auto it = overflow_.find(id);
            return it != overflow_.end() ? &it->second : nullptr;
        }
        const T* find(uint32_t id) const noexcept {
            if (id < flat_idx_.size()) {
                const uint32_t slot = flat_idx_[id];
                return slot != kEmptySlot ? &pool_[slot] : nullptr;
            }
            if (id < kFlatIdLimit) {
                return nullptr;
            }
            const auto it = overflow_.find(id);
            return it != overflow_.end() ? &it->second : nullptr;
        }
        T& get_or_create(uint32_t id) {
            if (id < kFlatIdLimit) {
                if (id >= flat_idx_.size()) {
                    const size_t need = static_cast<size_t>(id) + 1u;
                    size_t next = flat_idx_.empty() ? 64u : flat_idx_.size();
                    while (next < need) {
                        next *= 2u;
                    }
                    if (next > kFlatIdLimit) {
                        next = kFlatIdLimit;
                    }
                    flat_idx_.resize(next, kEmptySlot);
                }
                uint32_t slot = flat_idx_[id];
                if (slot == kEmptySlot) {
                    if (!free_slots_.empty()) {
                        slot = free_slots_.back();
                        free_slots_.pop_back();
                    } else {
                        slot = static_cast<uint32_t>(pool_.size());
                        pool_.emplace_back();
                    }
                    flat_idx_[id] = slot;
                }
                return pool_[slot];
            }
            return overflow_[id];
        }
        void erase(uint32_t id) {
            if (id < kFlatIdLimit) {
                if (id < flat_idx_.size()) {
                    const uint32_t slot = flat_idx_[id];
                    if (slot != kEmptySlot) {
                        flat_idx_[id] = kEmptySlot;
                        pool_[slot] = T{};
                        free_slots_.push_back(slot);
                    }
                }
                return;
            }
            overflow_.erase(id);
        }

    private:
        std::vector<uint32_t> flat_idx_;
        std::vector<T> pool_;
        std::vector<uint32_t> free_slots_;
        std::unordered_map<uint32_t, T> overflow_;
    };

    class FlatIdSet {
    public:
        void insert(uint32_t id) {
            if (id < kFlatIdLimit) {
                if (id >= flat_.size()) {
                    const size_t need = static_cast<size_t>(id) + 1u;
                    size_t next = flat_.empty() ? 64u : flat_.size();
                    while (next < need) {
                        next *= 2u;
                    }
                    if (next > kFlatIdLimit) {
                        next = kFlatIdLimit;
                    }
                    flat_.resize(next, 0u);
                }
                flat_[id] = 1u;
                return;
            }
            overflow_.insert(id);
        }
        bool contains(uint32_t id) const noexcept {
            if (id < flat_.size()) {
                return flat_[id] != 0u;
            }
            if (id < kFlatIdLimit) {
                return false;
            }
            return overflow_.find(id) != overflow_.end();
        }
        void erase(uint32_t id) {
            if (id < kFlatIdLimit) {
                if (id < flat_.size()) {
                    flat_[id] = 0u;
                }
                return;
            }
            overflow_.erase(id);
        }

    private:
        std::vector<uint8_t> flat_;
        std::unordered_set<uint32_t> overflow_;
    };

    template <typename T, size_t InlineCap>
    struct InlineList {
        std::array<T, InlineCap> inline_data{};
        uint32_t count = 0;
        std::vector<T> overflow;

        void clear() noexcept {
            count = 0;
            overflow.clear();
        }
        bool empty() const noexcept { return count == 0; }
        uint32_t size() const noexcept { return count; }
        void push_back(const T& v) {
            if (count < InlineCap) {
                inline_data[count++] = v;
            } else {
                overflow.push_back(v);
                ++count;
            }
        }
        const T& operator[](size_t i) const noexcept {
            return i < InlineCap ? inline_data[i] : overflow[i - InlineCap];
        }
        void copy_from(const InlineList& src) {
            count = src.count;
            const uint32_t inline_n = count < InlineCap ? count : static_cast<uint32_t>(InlineCap);
            for (uint32_t i = 0; i < inline_n; ++i) {
                inline_data[i] = src.inline_data[i];
            }
            if (count > InlineCap) {
                overflow = src.overflow;
            } else if (!overflow.empty()) {
                overflow.clear();
            }
        }
    };

    struct Buffer {
        uint64_t size = 0;  // 0: unknown (every write covers it all)
        uint64_t whole = 0;
        std::vector<uint64_t> page;        // lazily sized
        std::vector<uint64_t> chunk_whole;  // chunk fully written
        std::vector<uint64_t> chunk_max;    // any write in the chunk
    };
    static constexpr int32_t kDynUnknown = -2;
    struct WritableEntry {
        uint64_t offset = 0;
        uint64_t size = 0;       // 0 = to the end
        uint32_t buffer = 0;
        int32_t dyn_index = -1;  // kDynUnknown: layout or binding unknown
    };
    struct Layout {
        std::vector<uint32_t> binding;
        std::vector<uint8_t> writable;     // storage (read_write) buffer
        std::vector<int32_t> dyn_index;    // -1: no dynamic offset
    };
    struct Group {
        uint64_t gen = 0;
        InlineList<WritableEntry, 4> writes;
    };
    struct Bound {
        uint32_t group = 0;      // 0: none
        bool known = true;       // false: a group this tracker did not see created (draws invalidate all)
        uint64_t group_gen = 0;  // Group::gen when `writes` was snapshotted
        InlineList<WritableEntry, 4> writes;  // the group's writable entries when it was bound
        InlineList<uint32_t, 8> offsets;

        void reset() noexcept {
            group = 0;
            known = true;
            group_gen = 0;
            writes.clear();
            offsets.clear();
        }
    };

    void note_packet(uint16_t op, const uint8_t* p, uint32_t len);
    void write(uint32_t buffer, uint64_t offset, uint64_t bytes);
    void write_bound(bool render);

    uint64_t seq_ = 0;
    uint64_t global_seq_ = 0;
    uint64_t presents_ = 0;
    uint64_t group_gen_ = 0;
    bool in_render_pass_ = false;
    bool in_segment_ = false;
    FlatIdMap<Buffer> buffers_;
    FlatIdMap<Layout> layouts_;
    FlatIdMap<Group> groups_;
    FlatIdSet managed_;
    FlatIdMap<uint32_t> layout_groups_;    // pipeline layout -> group count
    FlatIdMap<uint32_t> pipeline_groups_;  // pipeline -> its layout's group count
    uint32_t used_groups_[2] = {8, 8};     // [render]: groups the bound pipeline uses
    Bound bound_[2][8];                    // [render][group index]
};

struct SubmitStats {
    uint64_t segments = 0;
    uint64_t copies = 0;
    uint64_t skipped = 0;
    uint64_t skipped_same_present = 0;
    uint64_t skipped_prev_present = 0;
    uint64_t skipped_copies = 0;
    uint64_t skipped_copy_bytes = 0;
    uint64_t skipped_stream_bytes = 0;
    uint64_t miss_unbuilt = 0;   // slice holds no build of this entry (first build, evicted, overwritten)
    uint64_t miss_source = 0;    // a copy's source moved or was written since it was built
    uint64_t miss_slice = 0;     // the header's or a copy's slice range was written since it was built
    uint64_t partial = 0;        // segments sent in part
    uint64_t copies_sent = 0;
    uint64_t header_skipped = 0; // header copies left out of partial segments
    uint64_t copy_moved = 0;     // copies whose source buffer, offset or length differ from the build
    uint64_t copy_written = 0;   // copies whose source range was written since
    uint64_t copy_dest = 0;      // copies whose slice range was written since
    uint64_t device_resets = 0;  // device generation bumps (every build forgotten)
    uint64_t splits_elided = 0;  // same-target EndRenderPass + BeginRenderPass splits elided on Send::None
};

enum class Send : uint8_t { None, All, Part };

// Submit-time state: the tracker plus the build state of every cached slice.
class SubmitState {
public:
    void note_stream(const uint8_t* bytes, size_t n) { tracker_.note_stream(bytes, n); }
    // note_stream() while reuse is on (the device sink calls this for every packet).
    void note_sink(const uint8_t* bytes, size_t n) {
        if (enabled()) {
            tracker_.note_stream(bytes, n);
        }
    }
    // What of `seg` goes out (counts the decision); for Part, send_header() and send_copy(i).
    Send decide(const Segment& seg, const Segments& all);
    bool send_header() const noexcept { return send_header_; }
    bool send_copy(uint32_t i) const noexcept { return i < send_copy_.size() && send_copy_[i] != 0; }
    // `seg` went out as decided: its slice now holds the builds of what was sent.
    void note_sent(const Segment& seg, const Segments& all, Send send);
    void note_split_elided(size_t elided_bytes) noexcept {
        ++stats_.splits_elided;
        stats_.skipped_stream_bytes += elided_bytes;
    }
    WriteTracker& tracker() noexcept { return tracker_; }
    const SubmitStats& stats() const noexcept { return stats_; }
    // The worker's device generation: when it grows, nothing is known built any more.
    void note_device_generation(uint32_t gen);
    // One `[ro_pack_reuse]` line with per-present averages since the previous call ("" on the first).
    std::string report_window(uint64_t presents, const StoreStats& store);

private:
    struct CopyBuilt {
        uint32_t buffer = 0;
        uint64_t offset = 0;
        uint64_t bytes = 0;
        uint64_t dst = 0;
        uint64_t seq = 0;  // 0: not built
    };
    struct Built {
        uint64_t size = 0;
        uint64_t gen = 0;
        uint64_t seq = 0;  // header
        uint64_t present = 0;
        std::vector<CopyBuilt> copies;
    };
    WriteTracker tracker_;
    std::unordered_map<uint32_t, std::map<uint64_t, Built>> built_;  // slab -> offset -> build
    SubmitStats stats_;
    SubmitStats prev_{};
    StoreStats prev_store_{};
    uint64_t prev_presents_ = 0;
    bool armed_ = false;
    uint32_t device_gen_ = 0;
    bool send_header_ = false;
    std::vector<uint8_t> send_copy_;
};

// Writes `line` to the host log (nothing for "").
void log_line(const std::string& line);

// Sends `bytes` through `emit` in order, leaving out the segments `state` finds unchanged.
template <typename Emit>
void emit_with_segments(SubmitState& state, const uint8_t* bytes, size_t n, const Segments& segs, Emit&& emit) {
    state.note_device_generation(std::max(os::wgpu_device_generation(), device_generation::current()));
    size_t at = 0;
    for (const Segment& s : segs.segs) {
        if (s.begin < at || s.end > n || s.end < s.begin) {
            continue;  // not this stream's layout (never expected): its bytes go out unchanged
        }
        const bool split_candidate =
            s.reopen_end > s.reopen_begin && s.split_end_begin >= at && can_elide_render_pass_split(bytes, n, s);
        const size_t prefix_end = split_candidate ? s.split_end_begin : s.begin;
        if (prefix_end > at) {
            emit(bytes + at, prefix_end - at);
        }
        const Send send = state.decide(s, segs);
        if (send == Send::None) {
            if (split_candidate) {
                if (s.begin > s.split_end_end) {
                    emit(bytes + s.split_end_end, s.begin - s.split_end_end);
                }
                if (s.reopen_begin > s.end) {
                    emit(bytes + s.end, s.reopen_begin - s.end);
                }
                state.note_split_elided((s.split_end_end - s.split_end_begin) + (s.reopen_end - s.reopen_begin));
                at = s.reopen_end;
            } else {
                at = s.end;
            }
            continue;
        }
        if (split_candidate && s.begin > prefix_end) {
            emit(bytes + prefix_end, s.begin - prefix_end);
        }
        at = s.end;
        state.tracker().set_in_segment(true);
        state.tracker().note_managed(s.place.buffer_id);
        if (send == Send::All) {
            if (s.end > s.begin) {
                emit(bytes + s.begin, s.end - s.begin);
            }
        } else {
            size_t run_begin = 0, run_end = 0;  // adjacent pieces go out as one
            auto piece = [&](size_t b, size_t e) {
                if (e <= b) {
                    return;
                }
                if (run_end > run_begin && run_end == b) {
                    run_end = e;
                    return;
                }
                if (run_end > run_begin) {
                    emit(bytes + run_begin, run_end - run_begin);
                }
                run_begin = b;
                run_end = e;
            };
            if (state.send_header()) {
                piece(s.begin, s.header_end);
            }
            bool params = false;
            for (uint32_t i = 0; i < s.src_count; ++i) {
                if (state.send_copy(i)) {
                    if (!params) {
                        piece(s.header_end, s.copies_at);
                        params = true;
                    }
                    piece(segs.ranges[s.src_begin + i].first, segs.ranges[s.src_begin + i].second);
                }
            }
            if (run_end > run_begin) {
                emit(bytes + run_begin, run_end - run_begin);
            }
        }
        state.tracker().set_in_segment(false);
        state.note_sent(s, segs, send);
    }
    if (n > at) {
        emit(bytes + at, n - at);
    }
}

// `emit_with_segments` for a part that may have no segments (null or empty: sent as is).
template <typename Emit>
void emit_part(SubmitState& state, const uint8_t* bytes, size_t n, const Segments* segs, Emit&& emit) {
    if (segs == nullptr || segs->empty()) {
        emit(bytes, n);
        return;
    }
    emit_with_segments(state, bytes, n, *segs, std::forward<Emit>(emit));
}

using SegmentView = std::span<const Segments* const>;

// The per-part Segments of one submit, parallel to its parts (null: none). Reuses a thread-local
// table unless `reuse` is false (a nested submit on the same thread).
class PartSegments {
public:
    PartSegments(bool reuse, size_t parts);
    void set(size_t part, const Segments* segs) noexcept { (*table_)[part] = segs; }
    SegmentView view() const noexcept { return *table_; }

private:
    std::vector<const Segments*> own_;
    std::vector<const Segments*>* table_;
};

// The store stats `log_windows` prints. Read them before taking submit_mutex_: the bridge's stats take
// the store's mutex, which deferred slab creates hold while they wait for submit_mutex_ (#2419).
template <typename Bridge>
StoreStats read_store(const Bridge* bridge) {
    return enabled() && bridge != nullptr ? bridge->ro_pack_reuse_stats() : StoreStats{};
}

// The `[ro_pack]` and `[ro_pack_reuse]` window lines of one present (reuse's only with reuse on and
// `store` set).
inline void log_windows(SubmitState& state, uint64_t presents, const StoreStats* store) {
    ro_pack::log_window(presents);
    if (enabled() && store != nullptr) {
        log_line(state.report_window(presents, *store));
    }
}

}  // namespace playgta6::gpu::ro_pack_reuse
