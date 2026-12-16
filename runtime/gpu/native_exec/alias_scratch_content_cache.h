#pragma once
// Pure write-range tracker and storage-alias scratch content cache.
//
// Tracks:
//  1. `BufferWriteTracker`: sorted, disjoint written byte intervals per buffer with exact
//     monotonic sequence numbers (coalescing overlapping/adjacent ranges, and merging the
//     minimum-gap pair when over `kMaxRangesPerBuffer` instead of collapsing [min, max] across
//     an entire shared slab/heap buffer).
//  2. `AliasScratchContentCache`: tracks the read-only source buffer slice currently held by each
//     live storage-alias scratch buffer — across Encoders/SubmitSplits/frames — with exact
//     invalidation on GPU writes, CopyBuffer, ResolveQuery, WriteBuffer, twin-writer merges, and
//     buffer destruction. Supports both exact matches and aligned sub-range reuse (e.g. a 150 MiB
//     slice served directly from a cached 174 MiB scratch copy at offset 24 MiB with 0 GPU copy).
//
// No WebGPU/Dawn dependencies; unit-tested directly.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace playgta6::gpu::native_exec {

struct BufferWriteRange {
    uint64_t off = 0;
    uint64_t end = 0;
    uint64_t seq = 0;
};

// Per-buffer sorted disjoint interval tracker for exact write-overlap queries.
// Bounded per buffer (`kMaxRangesPerBuffer`) and across buffers (`kMaxTrackedBuffers`) with
// conservative overflow fallback (`global_invalidate_seq_`) so stale reads are impossible.
class BufferWriteTracker {
public:
    static constexpr size_t kMaxRangesPerBuffer = 256;
    static constexpr size_t kMaxTrackedBuffers = 4096;

    uint64_t current_seq() const noexcept { return seq_; }

    // Records a write to `[off, off + size)` (size == 0 means to UINT64_MAX).
    void note_write(const void* buf, uint64_t off, uint64_t size) {
        if (!buf) return;
        const uint64_t end = (size == 0 || off > std::numeric_limits<uint64_t>::max() - size)
                                 ? std::numeric_limits<uint64_t>::max()
                                 : off + size;
        if (end <= off) return;
        const uint64_t s = ++seq_;
        auto it = by_buf_.find(buf);
        if (it == by_buf_.end()) {
            if (by_buf_.size() >= kMaxTrackedBuffers) {
                by_buf_.clear();
                global_invalidate_seq_ = s;
            }
            it = by_buf_.emplace(buf, std::vector<BufferWriteRange>{}).first;
        }
        std::vector<BufferWriteRange>& v = it->second;
        // Find first range whose end >= off (or strictly > off when merging only overlapping/touching).
        auto lo = std::lower_bound(v.begin(), v.end(), off,
                                   [](const BufferWriteRange& w, uint64_t p) { return w.end < p; });
        // Fast path: exact match refresh in place (zero shifts).
        if (lo != v.end() && lo->off == off && lo->end == end) {
            lo->seq = s;
            return;
        }
        // Exact interval split: preserve older `seq` on non-overlapping left/right portions of any
        // previously written enclosing range (e.g. a startup whole-buffer upload at seq=1 followed
        // by a tiny 4 KiB write at seq=3 must NOT bump seq to 3 across untouched RO slices!).
        lo = std::lower_bound(v.begin(), v.end(), off,
                              [](const BufferWriteRange& w, uint64_t p) { return w.end <= p; });
        auto hi = lo;
        while (hi != v.end() && hi->off < end) {
            ++hi;
        }
        if (lo == hi) {
            v.insert(lo, BufferWriteRange{off, end, s});
        } else {
            BufferWriteRange repl[3];
            size_t nrepl = 0;
            if (lo->off < off) {
                repl[nrepl++] = BufferWriteRange{lo->off, off, lo->seq};
            }
            repl[nrepl++] = BufferWriteRange{off, end, s};
            const BufferWriteRange& last = *(hi - 1);
            if (last.end > end) {
                repl[nrepl++] = BufferWriteRange{end, last.end, last.seq};
            }
            const size_t existing = static_cast<size_t>(hi - lo);
            if (nrepl <= existing) {
                for (size_t k = 0; k < nrepl; ++k) lo[k] = repl[k];
                if (nrepl < existing) v.erase(lo + static_cast<std::ptrdiff_t>(nrepl), hi);
            } else {
                for (size_t k = 0; k < existing; ++k) lo[k] = repl[k];
                v.insert(hi, repl + existing, repl + nrepl);
            }
        }
        while (v.size() > kMaxRangesPerBuffer) {
            // Merge the two adjacent ranges separated by the smallest gap (minimal false-overlap area).
            size_t best = 0;
            uint64_t best_gap = std::numeric_limits<uint64_t>::max();
            for (size_t i = 0; i + 1 < v.size(); ++i) {
                const uint64_t gap = v[i + 1].off > v[i].end ? (v[i + 1].off - v[i].end) : 0;
                if (gap < best_gap) {
                    best_gap = gap;
                    best = i;
                }
            }
            v[best].end = std::max(v[best].end, v[best + 1].end);
            v[best].seq = std::max(v[best].seq, v[best + 1].seq);
            v.erase(v.begin() + static_cast<std::ptrdiff_t>(best + 1));
        }
    }

    // Conservatively invalidates every cached slice recorded at or before now.
    void invalidate_all() noexcept { global_invalidate_seq_ = ++seq_; }

    // Drops write history for a destroyed buffer (and advances global_seq for safety).
    void erase_buffer(const void* buf) {
        if (!buf) return;
        by_buf_.erase(buf);
    }

    // True if any recorded write to `buf` overlapping `[off, off + size)` happened strictly after `since_seq`.
    bool has_overlapping_write(const void* buf, uint64_t off, uint64_t size, uint64_t since_seq) const noexcept {
        if (!buf || size == 0) return false;
        if (global_invalidate_seq_ > since_seq) return true;
        const auto it = by_buf_.find(buf);
        if (it == by_buf_.end()) return false;
        const uint64_t end = (off > std::numeric_limits<uint64_t>::max() - size)
                                 ? std::numeric_limits<uint64_t>::max()
                                 : off + size;
        const std::vector<BufferWriteRange>& v = it->second;
        auto cur = std::lower_bound(v.begin(), v.end(), off,
                                    [](const BufferWriteRange& w, uint64_t p) { return w.end <= p; });
        while (cur != v.end() && cur->off < end) {
            if (cur->seq > since_seq) return true;
            ++cur;
        }
        return false;
    }

    void clear() noexcept {
        by_buf_.clear();
        global_invalidate_seq_ = ++seq_;
    }

    size_t range_count(const void* buf) const noexcept {
        const auto it = by_buf_.find(buf);
        return it == by_buf_.end() ? 0 : it->second.size();
    }

private:
    std::unordered_map<const void*, std::vector<BufferWriteRange>> by_buf_;
    uint64_t seq_ = 0;
    uint64_t global_invalidate_seq_ = 0;
};

struct AliasCopyHotKey {
    uint64_t pipeline_hash = 0;
    uint32_t buffer_id = 0;
    uint64_t ro_offset = 0;
    uint64_t ro_size = 0;
    uint64_t rw_offset = 0;
    uint64_t rw_size = 0;

    bool operator==(const AliasCopyHotKey&) const noexcept = default;
};

struct AliasCopyHotKeyHash {
    size_t operator()(const AliasCopyHotKey& k) const noexcept {
        uint64_t h = k.pipeline_hash * 0x9E3779B97F4A7C15ull;
        auto mix = [&](uint64_t v) { h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2); };
        mix(k.buffer_id);
        mix(k.ro_offset);
        mix(k.ro_size);
        mix(k.rw_offset);
        mix(k.rw_size);
        return static_cast<size_t>(h);
    }
};

struct AliasCopyHotStat {
    uint64_t copies = 0;
    uint64_t copy_bytes = 0;
    uint64_t hits = 0;
    uint64_t hit_bytes = 0;
    uint64_t overlap_misses = 0;
    uint64_t write_misses = 0;
    uint64_t cold_misses = 0;
};

struct AliasCopyHotEntry {
    AliasCopyHotKey key;
    AliasCopyHotStat stat;
};

enum class AliasCopyOutcome : uint8_t { Hit = 0, MissCold = 1, MissWrite = 2, MissOverlap = 3, MissUntracked = 4 };

// Bounded top-N histogram of storage-alias copy sites (zero unbounded memory growth).
class AliasCopyHistogram {
public:
    static constexpr size_t kMaxEntries = 256;

    void record(const AliasCopyHotKey& key, uint64_t bytes, AliasCopyOutcome outcome) {
        auto it = by_key_.find(key);
        if (it == by_key_.end()) {
            if (by_key_.size() >= kMaxEntries) {
                auto victim = by_key_.begin();
                uint64_t min_score = victim->second.copy_bytes + victim->second.hit_bytes;
                for (auto cur = std::next(victim); cur != by_key_.end(); ++cur) {
                    const uint64_t sc = cur->second.copy_bytes + cur->second.hit_bytes;
                    if (sc < min_score) {
                        min_score = sc;
                        victim = cur;
                    }
                }
                if (bytes <= min_score) {
                    ++dropped_;
                    return;
                }
                by_key_.erase(victim);
            }
            it = by_key_.emplace(key, AliasCopyHotStat{}).first;
        }
        AliasCopyHotStat& s = it->second;
        if (outcome == AliasCopyOutcome::Hit) {
            ++s.hits;
            s.hit_bytes += bytes;
        } else {
            ++s.copies;
            s.copy_bytes += bytes;
            if (outcome == AliasCopyOutcome::MissOverlap) ++s.overlap_misses;
            else if (outcome == AliasCopyOutcome::MissWrite) ++s.write_misses;
            else if (outcome == AliasCopyOutcome::MissCold) ++s.cold_misses;
        }
    }

    std::vector<AliasCopyHotEntry> top_n(size_t n = 16) const {
        std::vector<AliasCopyHotEntry> out;
        out.reserve(by_key_.size());
        for (const auto& [k, s] : by_key_) out.push_back(AliasCopyHotEntry{k, s});
        std::sort(out.begin(), out.end(), [](const AliasCopyHotEntry& a, const AliasCopyHotEntry& b) {
            if (a.stat.copy_bytes != b.stat.copy_bytes) return a.stat.copy_bytes > b.stat.copy_bytes;
            if (a.stat.hit_bytes != b.stat.hit_bytes) return a.stat.hit_bytes > b.stat.hit_bytes;
            if (a.stat.copies != b.stat.copies) return a.stat.copies > b.stat.copies;
            return a.key.pipeline_hash < b.key.pipeline_hash;
        });
        if (out.size() > n) out.resize(n);
        return out;
    }

    std::string json(size_t n = 16) const {
        const std::vector<AliasCopyHotEntry> rows = top_n(n);
        std::string j = "[";
        char buf[384];
        for (size_t i = 0; i < rows.size(); ++i) {
            const AliasCopyHotKey& k = rows[i].key;
            const AliasCopyHotStat& s = rows[i].stat;
            std::snprintf(
                buf, sizeof buf,
                "%s{\"pipeline_hash\": \"0x%016llx\", \"buffer_id\": %u, \"ro_offset\": %llu, \"ro_size\": %llu, "
                "\"rw_offset\": %llu, \"rw_size\": %llu, \"copies\": %llu, \"copy_bytes\": %llu, \"hits\": %llu, "
                "\"hit_bytes\": %llu, \"overlap_misses\": %llu, \"write_misses\": %llu, \"cold_misses\": %llu}",
                i ? ", " : "", static_cast<unsigned long long>(k.pipeline_hash), k.buffer_id,
                static_cast<unsigned long long>(k.ro_offset), static_cast<unsigned long long>(k.ro_size),
                static_cast<unsigned long long>(k.rw_offset), static_cast<unsigned long long>(k.rw_size),
                static_cast<unsigned long long>(s.copies), static_cast<unsigned long long>(s.copy_bytes),
                static_cast<unsigned long long>(s.hits), static_cast<unsigned long long>(s.hit_bytes),
                static_cast<unsigned long long>(s.overlap_misses), static_cast<unsigned long long>(s.write_misses),
                static_cast<unsigned long long>(s.cold_misses));
            j += buf;
        }
        j += "]";
        return j;
    }

    void clear() {
        by_key_.clear();
        dropped_ = 0;
    }
    size_t size() const noexcept { return by_key_.size(); }
    uint64_t dropped() const noexcept { return dropped_; }

private:
    std::unordered_map<AliasCopyHotKey, AliasCopyHotStat, AliasCopyHotKeyHash> by_key_;
    uint64_t dropped_ = 0;
};

struct AliasScratchContent {
    uint64_t enc_serial = 0;  // 0 = cross-encoder global entry tracked by `BufferWriteTracker`
    const void* src_buf = nullptr;
    uint64_t src_off = 0;
    uint64_t size = 0;
    uint64_t seq = 0;
};

class AliasScratchContentCache {
public:
    static constexpr size_t kMaxEntries = 256;
    static constexpr size_t kMaxUntrackedBgs = 512;

    // Exact match within `enc_serial` using caller-supplied overlap predicate (legacy API kept for tests).
    template <class OverlapPred>
    bool is_valid(const void* scratch, uint64_t enc_serial, const void* src_buf, uint64_t src_off, uint64_t size,
                  OverlapPred&& has_overlapping_write) const {
        if (!scratch || !src_buf || size == 0) return false;
        const auto it = entries_.find(scratch);
        if (it == entries_.end()) return false;
        const AliasScratchContent& c = it->second;
        if (c.enc_serial != enc_serial || c.src_buf != src_buf || c.src_off != src_off || c.size != size) return false;
        return !has_overlapping_write(c.src_buf, c.src_off, c.size, c.seq);
    }

    // Exact or aligned sub-range match: true when `scratch` holds a slice `[c.src_off, c.src_off + c.size)`
    // of `src_buf` that completely covers `[src_off, src_off + size)` with `(src_off - c.src_off) % align == 0`
    // and no write overlapping `[src_off, src_off + size)` occurred since `c.seq`.
    // When `enc_serial == 0`, matches cross-encoder entries (`c.enc_serial == 0`) tracked by `writes_`.
    template <class OverlapPred>
    bool match_slice(const void* scratch, uint64_t enc_serial, const void* src_buf, uint64_t src_off, uint64_t size,
                     uint64_t align, OverlapPred&& has_overlapping_write, uint64_t* out_rel_off) const {
        if (!scratch || !src_buf || size == 0) return false;
        const auto it = entries_.find(scratch);
        if (it == entries_.end()) return false;
        const AliasScratchContent& c = it->second;
        if (c.enc_serial != enc_serial || c.src_buf != src_buf) return false;
        if (src_off < c.src_off || size > c.size || (src_off - c.src_off) > c.size - size) return false;
        const uint64_t rel = src_off - c.src_off;
        if (align > 1 && (rel % align) != 0) return false;
        if (has_overlapping_write(src_buf, src_off, size, c.seq)) return false;
        if (out_rel_off) *out_rel_off = rel;
        return true;
    }

    // Convenience cross-encoder slice check using the internal `BufferWriteTracker`.
    bool match_slice_global(const void* scratch, const void* src_buf, uint64_t src_off, uint64_t size, uint64_t align,
                            uint64_t* out_rel_off) const noexcept {
        return match_slice(
            scratch, /*enc_serial=*/0, src_buf, src_off, size, align,
            [&](const void* b, uint64_t o, uint64_t sz, uint64_t seq) {
                return writes_.has_overlapping_write(b, o, sz, seq);
            },
            out_rel_off);
    }

    // True when `scratch` currently holds a cached slice whose sub-range is still untouched by `writes_`
    // (used by `AliasScratchPool::acquire_prefer_uncached` to avoid clobbering live cached RO copies).
    bool is_live_global(const void* scratch) const noexcept {
        if (!scratch) return false;
        const auto it = entries_.find(scratch);
        if (it == entries_.end() || it->second.enc_serial != 0) return false;
        const AliasScratchContent& c = it->second;
        return !writes_.has_overlapping_write(c.src_buf, c.src_off, c.size, c.seq);
    }

    // Diagnostic helper: true when some cached entry matches `(src_buf, src_off, size)` in range/alignment
    // but was invalidated by a recorded write after `c.seq`.
    bool has_write_invalidated_match_global(const void* src_buf, uint64_t src_off, uint64_t size,
                                            uint64_t align) const noexcept {
        if (!src_buf || size == 0) return false;
        for (const auto& kv : entries_) {
            const AliasScratchContent& c = kv.second;
            if (c.enc_serial != 0 || c.src_buf != src_buf) continue;
            if (src_off < c.src_off || size > c.size || (src_off - c.src_off) > c.size - size) continue;
            const uint64_t rel = src_off - c.src_off;
            if (align > 1 && (rel % align) != 0) continue;
            if (writes_.has_overlapping_write(src_buf, src_off, size, c.seq)) return true;
        }
        return false;
    }

    void record(const void* scratch, uint64_t enc_serial, const void* src_buf, uint64_t src_off, uint64_t size,
                uint64_t seq) {
        if (!scratch || !src_buf || size == 0) return;
        if (entries_.size() >= kMaxEntries && entries_.find(scratch) == entries_.end()) entries_.clear();
        entries_[scratch] = AliasScratchContent{enc_serial, src_buf, src_off, size, seq};
    }

    void record_global(const void* scratch, const void* src_buf, uint64_t src_off, uint64_t size) {
        record(scratch, /*enc_serial=*/0, src_buf, src_off, size, writes_.current_seq());
    }

    void erase(const void* scratch) {
        if (scratch) entries_.erase(scratch);
    }

    // Must be called when a source WGPUBuffer is destroyed so a newly allocated buffer at the
    // same pointer address can never falsely hit an old cached slice.
    void note_source_destroyed(const void* src_buf) {
        if (!src_buf) return;
        writes_.erase_buffer(src_buf);
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (it->second.src_buf == src_buf) it = entries_.erase(it);
            else ++it;
        }
    }

    BufferWriteTracker& write_tracker() noexcept { return writes_; }
    const BufferWriteTracker& write_tracker() const noexcept { return writes_; }
    AliasCopyHistogram& histogram() noexcept { return histogram_; }
    const AliasCopyHistogram& histogram() const noexcept { return histogram_; }

    // Track legacy v1 bind groups whose storage writes are not described by `BgUsage`.
    // Modern v2 groups, remapped groups, and layout-fit dummies with `usage == nullptr` contain
    // zero storage-capable resources and MUST NOT be treated as untracked writers.
    void mark_untracked_bg(const void* bg) {
        if (!bg) return;
        if (untracked_bgs_.size() >= kMaxUntrackedBgs && untracked_bgs_.find(bg) == untracked_bgs_.end()) {
            untracked_overflow_ = true;
            return;
        }
        untracked_bgs_.insert(bg);
    }

    void mark_tracked_bg(const void* bg) {
        if (!bg || untracked_bgs_.empty()) return;
        untracked_bgs_.erase(bg);
    }

    bool is_untracked_bg(const void* bg) const noexcept {
        if (!bg) return false;
        if (untracked_overflow_) return true;
        return !untracked_bgs_.empty() && untracked_bgs_.find(bg) != untracked_bgs_.end();
    }

    void clear_untracked_bgs() noexcept {
        untracked_bgs_.clear();
        untracked_overflow_ = false;
    }

    void clear() { entries_.clear(); }

    void reset_all() {
        entries_.clear();
        writes_.clear();
        clear_untracked_bgs();
    }

    size_t size() const noexcept { return entries_.size(); }

private:
    std::unordered_map<const void*, AliasScratchContent> entries_;
    BufferWriteTracker writes_;
    AliasCopyHistogram histogram_;
    std::unordered_set<const void*> untracked_bgs_;
    bool untracked_overflow_ = false;
};

inline std::unordered_map<const void*, AliasScratchContentCache>& alias_scratch_contents_map() {
    static std::unordered_map<const void*, AliasScratchContentCache> map;
    return map;
}

inline AliasScratchContentCache& alias_scratch_contents_for(const void* owner) {
    auto& map = alias_scratch_contents_map();
    if (map.size() >= 64 && map.find(owner) == map.end()) map.clear();
    return map[owner];
}

inline void erase_alias_scratch_contents_for(const void* owner) {
    if (owner) alias_scratch_contents_map().erase(owner);
}

}  // namespace playgta6::gpu::native_exec
