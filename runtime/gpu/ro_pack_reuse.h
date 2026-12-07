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

#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gpu/ro_pack_bridge.h"
#include "gpu/ro_pack_cap.h"

namespace playgta6::gpu::ro_pack_reuse {

// Process-wide switch (boot option `ro_pack_reuse`, PG6_RO_PACK_REUSE=0|1; the boot default is on,
// the switch itself starts off until boot sets it).
void set_enabled(bool enabled) noexcept;
bool enabled() noexcept;

inline constexpr uint64_t kPageBytes = 4096;
inline constexpr uint64_t kSliceAlign = ro_pack::kSliceAlignBytes;  // slices start and grow in 256 B steps
inline constexpr uint64_t kSlabBytes = 16ull << 20;  // one set's cap (ro_pack::kDefaultMaxSlabBytes)
inline constexpr uint32_t kDefaultStoreMb = 128;     // cap of cached sets' slabs (PG6_RO_PACK_REUSE_MB)
inline constexpr uint32_t kMaxStoreMb = 1024;
inline constexpr uint32_t kAutoSlabs = 0xffffffffu;  // Store: max slabs from store_mb() at first use
inline constexpr uint32_t kMaxEntries = 16384;

// Store cap in MiB (boot option `ro_pack_reuse_mb`, PG6_RO_PACK_REUSE_MB; clamped to 16..kMaxStoreMb).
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
};

// Slices for cached sets: 256 B aligned best-fit ranges in up to `max_slabs` slabs of `slab_bytes`
// (free ranges coalesce). When no free range fits: evict least recently used entries not used in
// this present or the previous one, then add a slab while under the cap, then evict entries of
// the previous present; an entry used in the current present is never evicted (the set is refused
// and gets a one-off slice instead), so when the working set exceeds the cap, a stable subset of
// it stays cached across presents instead of LRU cycling through all of it. Not thread-safe (the
// caller locks).
class Store {
public:
    explicit Store(uint64_t slab_bytes = kSlabBytes, uint32_t max_slabs = kAutoSlabs,
                   uint32_t max_entries = kMaxEntries);
    // The slice for `key` (`bytes` long) at record-time present `present`: its entry's (hit) or a
    // new one. `new_slab()` returns the buffer id of a new `slab_bytes` slab (0: none). False: not
    // cached (use a one-off slice).
    bool place(std::span<const uint32_t> key, uint64_t bytes, uint64_t present,
               const std::function<uint32_t()>& new_slab, Placement* out);
    const StoreStats& stats() const noexcept { return stats_; }
    // Free bytes and largest free range over all slabs (tests).
    uint64_t free_bytes() const noexcept;
    uint64_t largest_free() const noexcept;

private:
    struct Entry {
        std::vector<uint32_t> key;
        uint64_t hash = 0;
        uint32_t slab = 0;
        uint64_t offset = 0;
        uint64_t alloc = 0;  // allocated bytes (size rounded up to kSliceAlign)
        uint64_t gen = 0;
        uint64_t size = 0;
        uint64_t last_present = 0;
        std::list<uint32_t>::iterator lru;
        bool live = false;
    };
    struct Slab {
        uint32_t buffer_id = 0;
        std::map<uint64_t, uint64_t> free;  // offset -> bytes, coalesced
    };

    void note_use(Entry& e, uint64_t present, bool fresh = false);
    void note_layout(std::span<const uint32_t> key);
    bool alloc_range(uint64_t bytes, uint32_t* slab, uint64_t* offset);
    void free_range(uint32_t slab, uint64_t offset, uint64_t bytes);
    void evict(uint32_t idx);
    // Evicts LRU entries last used before `before` until `bytes` fit (true) or none is left.
    bool evict_until_fits(uint64_t bytes, uint64_t before, uint32_t* slab, uint64_t* offset);

    uint64_t slab_bytes_;
    uint32_t max_slabs_;
    uint32_t max_entries_;
    std::vector<Slab> slabs_;
    std::vector<Entry> entries_;
    std::vector<uint32_t> free_entries_;
    std::unordered_multimap<uint64_t, uint32_t> by_hash_;
    std::unordered_set<uint64_t> evicted_;  // key hashes evicted (reinserts), bounded
    std::unordered_map<uint64_t, std::vector<uint32_t>> layouts_;  // layout hash -> last key, bounded
    std::list<uint32_t> lru_;  // front = most recent
    uint64_t next_gen_ = 1;
    StoreStats stats_;
};

// One recorded set: bytes [begin, end) of the list's stream are its header copy and entry copies.
struct Segment {
    size_t begin = 0;
    size_t end = 0;
    Placement place;
    uint32_t src_begin = 0;  // into Segments::sources
    uint32_t src_count = 0;
    uint32_t copies = 0;
    uint64_t copy_bytes = 0;
};

struct SourceRange {
    uint32_t buffer_id = 0;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

// A command list's segments in stream order (cleared with the list's Reset).
struct Segments {
    std::vector<Segment> segs;
    std::vector<SourceRange> sources;

    void clear() noexcept {
        segs.clear();
        sources.clear();
    }
    bool empty() const noexcept { return segs.empty(); }
    void add(size_t begin, size_t end, const Placement& place, const ro_pack::PackPlan& plan);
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
    // Dispatch writes to `buffer` inside a segment are the segment's own copies (its slice): the
    // segment state covers them. Outside a segment they count like any other write.
    void set_in_segment(bool in_segment) noexcept;
    void note_managed(uint32_t buffer) { managed_.emplace(buffer, true); }
    void invalidate_all() noexcept { global_seq_ = ++seq_; }

private:
    static constexpr uint64_t kChunkPages = 256;  // 1 MiB
    struct Buffer {
        uint64_t size = 0;  // 0: unknown (every write covers it all)
        uint64_t whole = 0;
        std::vector<uint64_t> page;        // lazily sized
        std::vector<uint64_t> chunk_whole;  // chunk fully written
        std::vector<uint64_t> chunk_max;    // any write in the chunk
    };
    static constexpr int32_t kDynUnknown = -2;
    struct WritableEntry {
        uint32_t buffer = 0;
        uint64_t offset = 0;
        uint64_t size = 0;     // 0 = to the end
        int32_t dyn_index = -1;  // kDynUnknown: layout or binding unknown
    };
    struct Layout {
        std::vector<uint32_t> binding;
        std::vector<uint8_t> writable;     // storage (read_write) buffer
        std::vector<int32_t> dyn_index;    // -1: no dynamic offset
    };
    struct Group {
        std::vector<WritableEntry> writes;
    };
    struct Bound {
        uint32_t group = 0;  // 0: none
        bool known = true;   // false: a group this tracker did not see created (draws invalidate all)
        std::vector<WritableEntry> writes;  // the group's writable entries when it was bound
        std::vector<uint32_t> offsets;
    };

    void note_packet(uint16_t op, const uint8_t* p, uint32_t len);
    void write(uint32_t buffer, uint64_t offset, uint64_t bytes);
    void write_bound(bool render);

    uint64_t seq_ = 0;
    uint64_t global_seq_ = 0;
    uint64_t presents_ = 0;
    bool in_render_pass_ = false;
    bool in_segment_ = false;
    std::unordered_map<uint32_t, Buffer> buffers_;
    std::unordered_map<uint32_t, Layout> layouts_;
    std::unordered_map<uint32_t, Group> groups_;
    std::unordered_map<uint32_t, bool> managed_;
    std::unordered_map<uint32_t, uint32_t> layout_groups_;    // pipeline layout -> group count
    std::unordered_map<uint32_t, uint32_t> pipeline_groups_;  // pipeline -> its layout's group count
    uint32_t used_groups_[2] = {8, 8};                        // [render]: groups the bound pipeline uses
    Bound bound_[2][8];                                       // [render][group index]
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
    uint64_t miss_source = 0;    // a source range was written since the build
    uint64_t miss_slice = 0;     // the slice range was written since the build
};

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
    // Whether `seg` can be left out (counts the decision).
    bool skip(const Segment& seg, const Segments& all);
    // `seg` was sent: its slice now holds its build.
    void note_sent(const Segment& seg);
    WriteTracker& tracker() noexcept { return tracker_; }
    const SubmitStats& stats() const noexcept { return stats_; }
    // One `[ro_pack_reuse]` line with per-present averages since the previous call ("" on the first).
    std::string report_window(uint64_t presents, const StoreStats& store);

private:
    struct Built {
        uint64_t size = 0;
        uint64_t gen = 0;
        uint64_t seq = 0;
        uint64_t present = 0;
    };
    WriteTracker tracker_;
    std::unordered_map<uint32_t, std::map<uint64_t, Built>> built_;  // slab -> offset -> build
    SubmitStats stats_;
    SubmitStats prev_{};
    StoreStats prev_store_{};
    uint64_t prev_presents_ = 0;
    bool armed_ = false;
};

// Writes `line` to the host log (nothing for "").
void log_line(const std::string& line);

// Sends `bytes` through `emit` in order, leaving out the segments `state` finds unchanged.
template <typename Emit>
void emit_with_segments(SubmitState& state, const uint8_t* bytes, size_t n, const Segments& segs, Emit&& emit) {
    size_t at = 0;
    for (const Segment& s : segs.segs) {
        if (s.begin < at || s.end > n || s.end < s.begin) {
            continue;  // not this stream's layout (never expected): its bytes go out unchanged
        }
        if (s.begin > at) {
            emit(bytes + at, s.begin - at);
        }
        if (state.skip(s, segs)) {
            at = s.end;
            continue;
        }
        state.tracker().set_in_segment(true);
        state.tracker().note_managed(s.place.buffer_id);
        if (s.end > s.begin) {
            emit(bytes + s.begin, s.end - s.begin);
        }
        state.tracker().set_in_segment(false);
        state.note_sent(s);
        at = s.end;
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
// objects_mutex_, which deferred creates hold while they wait for submit_mutex_ (#2419).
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
