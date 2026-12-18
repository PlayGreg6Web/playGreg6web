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
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gpu/native_exec/view_alias_model.h"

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
        bgl_hashes_.clear();
        if (on_reset_) on_reset_();
    }

    size_t size() const noexcept { return entries_.size(); }

    void set_on_reset(std::function<void()> fn) { on_reset_ = std::move(fn); }

    // Bounded BGL -> shader_hash cache so storage_tex_dummies reports the real pipeline_hash
    // instead of 0x0000000000000000 for explicit v2 bind groups.
    void sync_bgl_hashes_device(const void* dev, uint64_t recovery_epoch) {
        if (dev != bgl_dev_ || recovery_epoch != bgl_recovery_epoch_) {
            bgl_hashes_.clear();
            bgl_dev_ = dev;
            bgl_recovery_epoch_ = recovery_epoch;
        }
    }

    void record_bgl_shader_hash(const void* bgl, uint64_t shader_hash) {
        if (!bgl || shader_hash == 0) return;
        if (bgl_hashes_.size() >= kMaxBglHashes && bgl_hashes_.find(bgl) == bgl_hashes_.end()) {
            bgl_hashes_.clear();
        }
        bgl_hashes_[bgl] = shader_hash;
    }

    uint64_t lookup_bgl_shader_hash(const void* bgl) const noexcept {
        if (!bgl) return 0;
        const auto it = bgl_hashes_.find(bgl);
        return it != bgl_hashes_.end() ? it->second : 0;
    }

private:
    static constexpr size_t kMaxBglHashes = 4096;
    std::unordered_map<const void*, AliasScratchContent> entries_;
    BufferWriteTracker writes_;
    AliasCopyHistogram histogram_;
    std::unordered_set<const void*> untracked_bgs_;
    bool untracked_overflow_ = false;
    std::unordered_map<const void*, uint64_t> bgl_hashes_;
    const void* bgl_dev_ = nullptr;
    uint64_t bgl_recovery_epoch_ = 0;
    std::function<void()> on_reset_;
};

// Key for cached alias-merged compute pipeline specializations.
struct AliasSpecPipeKey {
    uint64_t shader_hash = 0;
    uint32_t g0_shift = 0;
    std::vector<const void*> bgls;
    std::vector<uint64_t> cand_sig;

    bool operator==(const AliasSpecPipeKey&) const noexcept = default;
};

struct AliasSpecPipeKeyHash {
    size_t operator()(const AliasSpecPipeKey& k) const noexcept {
        uint64_t h = k.shader_hash * 0x9E3779B97F4A7C15ull;
        auto mix = [&](uint64_t v) { h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2); };
        mix(k.g0_shift);
        mix(k.bgls.size());
        for (const void* p : k.bgls) mix(reinterpret_cast<uintptr_t>(p));
        mix(k.cand_sig.size());
        for (uint64_t v : k.cand_sig) mix(v);
        return static_cast<size_t>(h);
    }
};

inline AliasSpecPipeKey make_alias_spec_pipe_key(uint64_t shader_hash, uint32_t g0_shift,
                                                 std::vector<const void*> bgls,
                                                 const std::vector<AliasMergeCandidate>& cands) {
    AliasSpecPipeKey k;
    k.shader_hash = shader_hash;
    k.g0_shift = g0_shift;
    k.bgls = std::move(bgls);
    k.cand_sig.reserve(cands.size() * 3);
    for (const AliasMergeCandidate& c : cands) {
        k.cand_sig.push_back((uint64_t{c.src_group} << 33) | (uint64_t{c.src_binding} << 1) | (c.from_twin ? 1u : 0u));
        for (const auto& [dg, db] : c.dst_candidates) {
            k.cand_sig.push_back((uint64_t{dg} << 32) | db);
        }
        k.cand_sig.push_back(std::numeric_limits<uint64_t>::max());
    }
    return k;
}

enum class AliasSpecRejectReason : uint8_t {
    EmptyBgl = 0,
    MissingBgInfo = 1,
    WgslUnavailableOrTooLarge = 2,
    WgslRewriteFailed = 3,
    CompileInvalid = 4,
};

// Bounded cache of alias-merged compute pipelines + dedicated non-colliding merge dummy buffers.
// Templated on GPU handle types so pure unit tests compile without Dawn/WebGPU headers.
template <typename PipeHandle, typename BufHandle>
class AliasSpecPipeCache {
public:
    static constexpr size_t kMaxEntries = 256;
    static constexpr uint64_t kMaxSpecializeWgslBytes = uint64_t{512} << 10;
    // Only specialize compute pipelines for multi-KiB/MiB aliased buffers (>= 64 KiB): tiny
    // buffers copy in microseconds and synthetic small-buffer tests explicitly exercise the
    // copy-before-dispatch snapshot sharing path.
    static constexpr uint64_t kMinSpecializeBufferBytes = uint64_t{64} << 10;

    struct Entry {
        PipeHandle pipe{};
        std::vector<size_t> merged_candidates;
    };

    void sync_device(const void* dev, uint64_t recovery_epoch) {
        if (dev != device_ || recovery_epoch != recovery_epoch_) {
            clear();
            device_ = dev;
            recovery_epoch_ = recovery_epoch;
        }
    }

    const Entry* find(const AliasSpecPipeKey& key) const {
        const auto it = entries_.find(key);
        return it != entries_.end() ? &it->second : nullptr;
    }

    const Entry& store(AliasSpecPipeKey key, Entry entry) {
        if (entries_.size() >= kMaxEntries && entries_.find(key) == entries_.end()) {
            entries_.clear();
        }
        return entries_.insert_or_assign(std::move(key), std::move(entry)).first->second;
    }

    template <typename CreateBufFn, typename SizeOfFn>
    BufHandle acquire_dummy(bool writable, uint32_t slot, uint64_t need, CreateBufFn&& create_buf,
                            SizeOfFn&& size_of) {
        auto& pool = writable ? dummy_w_ : dummy_r_;
        if (slot >= pool.size()) pool.resize(slot + 1);
        BufHandle& b = pool[slot];
        const uint64_t want = std::max<uint64_t>(256u, need);
        if (size_of(b) < want) {
            uint64_t cls = 256;
            while (cls < want) cls <<= 1;
            b = create_buf(cls);
        }
        return b;
    }

    bool spec_pipe_active() const noexcept { return spec_pipe_active_; }
    void set_spec_pipe_active(bool v) noexcept { spec_pipe_active_ = v; }
    void note_hit(uint64_t saved_bytes) noexcept { ++hits_; bytes_saved_ += saved_bytes; }
    void note_compile(bool ok) noexcept { if (ok) ++compiles_; else ++failures_; }
    void note_reject(AliasSpecRejectReason r) noexcept {
        switch (r) {
            case AliasSpecRejectReason::EmptyBgl: ++reject_empty_bgl_; break;
            case AliasSpecRejectReason::MissingBgInfo: ++reject_missing_bg_info_; break;
            case AliasSpecRejectReason::WgslUnavailableOrTooLarge: ++reject_wgsl_size_; break;
            case AliasSpecRejectReason::WgslRewriteFailed: ++reject_wgsl_rewrite_; break;
            case AliasSpecRejectReason::CompileInvalid: ++reject_compile_invalid_; break;
        }
    }
    uint64_t hits() const noexcept { return hits_; }
    uint64_t compiles() const noexcept { return compiles_; }
    uint64_t failures() const noexcept { return failures_; }
    uint64_t bytes_saved() const noexcept { return bytes_saved_; }
    uint64_t reject_empty_bgl() const noexcept { return reject_empty_bgl_; }
    uint64_t reject_missing_bg_info() const noexcept { return reject_missing_bg_info_; }
    uint64_t reject_wgsl_size() const noexcept { return reject_wgsl_size_; }
    uint64_t reject_wgsl_rewrite() const noexcept { return reject_wgsl_rewrite_; }
    uint64_t reject_compile_invalid() const noexcept { return reject_compile_invalid_; }
    size_t size() const noexcept { return entries_.size(); }

    std::string json() const {
        char buf[384];
        std::snprintf(
            buf, sizeof buf,
            "{\"entries\": %llu, \"compiles\": %llu, \"failures\": %llu, \"hits\": %llu, \"bytes_saved\": %llu, "
            "\"reject_empty_bgl\": %llu, \"reject_missing_bg_info\": %llu, \"reject_wgsl_size\": %llu, "
            "\"reject_wgsl_rewrite\": %llu, \"reject_compile_invalid\": %llu}",
            static_cast<unsigned long long>(entries_.size()), static_cast<unsigned long long>(compiles_),
            static_cast<unsigned long long>(failures_), static_cast<unsigned long long>(hits_),
            static_cast<unsigned long long>(bytes_saved_), static_cast<unsigned long long>(reject_empty_bgl_),
            static_cast<unsigned long long>(reject_missing_bg_info_), static_cast<unsigned long long>(reject_wgsl_size_),
            static_cast<unsigned long long>(reject_wgsl_rewrite_), static_cast<unsigned long long>(reject_compile_invalid_));
        return std::string(buf);
    }

    void clear() {
        entries_.clear();
        dummy_r_.clear();
        dummy_w_.clear();
        spec_pipe_active_ = false;
    }

private:
    std::unordered_map<AliasSpecPipeKey, Entry, AliasSpecPipeKeyHash> entries_;
    std::vector<BufHandle> dummy_r_;
    std::vector<BufHandle> dummy_w_;
    const void* device_ = nullptr;
    uint64_t recovery_epoch_ = 0;
    bool spec_pipe_active_ = false;
    uint64_t hits_ = 0;
    uint64_t compiles_ = 0;
    uint64_t failures_ = 0;
    uint64_t bytes_saved_ = 0;
    uint64_t reject_empty_bgl_ = 0;
    uint64_t reject_missing_bg_info_ = 0;
    uint64_t reject_wgsl_size_ = 0;
    uint64_t reject_wgsl_rewrite_ = 0;
    uint64_t reject_compile_invalid_ = 0;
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

template <typename PipeHandle, typename BufHandle>
inline AliasSpecPipeCache<PipeHandle, BufHandle>& alias_spec_pipe_cache_for(const void* owner) {
    static std::unordered_map<const void*, AliasSpecPipeCache<PipeHandle, BufHandle>> map;
    if (map.size() >= 64 && map.find(owner) == map.end()) map.clear();
    auto& cache = map[owner];
    alias_scratch_contents_for(owner).set_on_reset([owner]() { map.erase(owner); });
    return cache;
}

inline void erase_alias_scratch_contents_for(const void* owner) {
    if (!owner) return;
    auto& map = alias_scratch_contents_map();
    if (auto it = map.find(owner); it != map.end()) {
        it->second.reset_all();
        map.erase(it);
    }
}

// Helper for resolving a BGL's real shader_hash from executor pipeline tables (used by
// `create_bind_group2` so `storage_tex_dummies` never prints 0x0000000000000000).
template <typename Impl>
inline uint64_t resolve_bgl_shader_hash_for(Impl* self, const void* bgl_ptr) {
    if (!self || !bgl_ptr) return 0;
    auto& sc = alias_scratch_contents_for(self);
    sc.sync_bgl_hashes_device(self->device.Get(), self->stats.recoveries);
    if (const uint64_t cached = sc.lookup_bgl_shader_hash(bgl_ptr)) return cached;
    uint64_t found = 0;
    for (const auto& [pid, ce] : self->compute_pipelines) {
        if (ce.expected_g0_bgl && ce.expected_g0_bgl.Get() == bgl_ptr && ce.vs_hash != 0) {
            found = ce.vs_hash;
            break;
        }
    }
    if (!found) {
        for (const auto& [pid, dp] : self->deferred_compute) {
            if (!dp.a || dp.a->hash == 0 || !dp.layout) continue;
            for (const auto& b : dp.layout->bgls) {
                if (b && b.Get() == bgl_ptr) { found = dp.a->hash; break; }
            }
            if (found) break;
        }
    }
    if (!found) {
        for (const auto& [pid, re] : self->render_pipelines) {
            if (re.perf_hash == 0 || !re.rebuild || !re.rebuild->layout) continue;
            for (const auto& b : re.rebuild->layout->bgls) {
                if (b && b.Get() == bgl_ptr) { found = re.perf_hash; break; }
            }
            if (found) break;
        }
    }
    if (!found) {
        for (const auto& [pid, dp] : self->deferred_render) {
            const uint64_t h = (dp.b && dp.b->hash) ? dp.b->hash : (dp.a ? dp.a->hash : 0);
            if (h == 0 || !dp.layout) continue;
            for (const auto& b : dp.layout->bgls) {
                if (b && b.Get() == bgl_ptr) { found = h; break; }
            }
            if (found) break;
        }
    }
    if (found) sc.record_bgl_shader_hash(bgl_ptr, found);
    return found;
}

// Helper for recording active pipeline shader_hash -> bound BGLs during `flush_binds_impl`.
template <typename Impl, typename Encoder>
inline void note_bound_bgl_shader_hashes_for(Impl* self, const Encoder& e) {
    if (!self) return;
    uint64_t sh = 0;
    if (e.cpass && e.active_compute) {
        sh = self->compute_hash_of(*e.active_compute);
    } else if (e.rpass && e.active_pipeline) {
        auto it = self->render_pipelines.find(*e.active_pipeline);
        if (it != self->render_pipelines.end()) sh = it->second.perf_hash;
    }
    if (sh == 0) return;
    auto& sc = alias_scratch_contents_for(self);
    sc.sync_bgl_hashes_device(self->device.Get(), self->stats.recoveries);
    for (uint32_t g = 0; g < Encoder::kBindSlots; ++g) {
        if ((e.want_mask >> g & 1u) && e.want[g].usage && e.want[g].usage->layout) {
            sc.record_bgl_shader_hash(e.want[g].usage->layout.Get(), sh);
        }
    }
}

#ifdef WGPU_STRLEN
// Restores the original compute pipeline (and stream bind groups when no alias merges ran)
// after a dispatch that ran on a specialized alias-merged pipeline with 256 B dummy swaps.
template <typename Impl, typename Encoder>
inline void restore_alias_spec_pipe_if_active(Impl* self, Encoder& e, bool restored_already) {
    auto& spec_cache = alias_spec_pipe_cache_for<wgpu::ComputePipeline, wgpu::Buffer>(self);
    if (!spec_cache.spec_pipe_active()) return;
    spec_cache.set_spec_pipe_active(false);
    if (!restored_already && e.cpass) {
        if (e.alias_replaced != 0) {
            e.alias_replaced = 0;
            self->alias_restore_state(e, {});
            return;
        }
        if (e.active_compute && e.compute_valid) {
            auto pit = self->compute_pipelines.find(*e.active_compute);
            if (pit != self->compute_pipelines.end()) {
                if (const wgpu::ComputePipeline* cp = self->resolve_budgeted(pit->second)) {
                    e.set_compute_pipeline(*cp);
                    e.cur_cpipe = *cp;
                }
            }
        }
    }
}

// Helper for zero-copy same-range alias-merged compute pipeline specialization, invoked from
// `NativeExecutor::Impl::resolve_buffer_aliases`. Keeps `native_exec_bind_flush.cpp` compact.
template <typename Impl, typename Encoder, typename PipeHandle, typename BufHandle, typename AliasSwapVec,
          typename AliasRefVec>
inline PipeHandle try_specialize_alias_merge_compute(Impl* self, Encoder& e, const std::vector<AliasBinding>& bs,
                                                     const AliasRefVec& refs, AliasPlan& plan,
                                                     AliasSwapVec& swaps) {
    PipeHandle out_pipe{};
    if (!self || !e.active_compute || !e.compute_valid || (plan.copy.empty() && plan.twin.empty())) return out_pipe;
    static const bool disabled = [] {
        const char* v = std::getenv("PG6_NO_ALIAS_MERGE_PIPE");
        return v != nullptr && *v != '\0' && *v != '0';
    }();
    if (disabled) return out_pipe;
    auto cands = plan_alias_merge_candidates(bs, plan);
    cands.erase(std::remove_if(cands.begin(), cands.end(), [&](const AliasMergeCandidate& c) {
                    return c.binding_index >= bs.size() ||
                           bs[c.binding_index].size < AliasSpecPipeCache<PipeHandle, BufHandle>::kMinSpecializeBufferBytes;
                }),
                cands.end());
    if (cands.empty()) return out_pipe;
    const auto pit = self->compute_pipelines.find(*e.active_compute);
    if (pit == self->compute_pipelines.end() || pit->second.vs_hash == 0 || !self->pack) return out_pipe;
    const uint64_t sh = pit->second.vs_hash;
    const uint32_t g0_shift = pit->second.vs_g0_shift;

    // Collect exact BindGroupLayouts for groups 0..max_g (filling unbound gaps via empty_bgl()).
    int max_g = -1;
    for (uint32_t g = 0; g < e.cbound.size(); ++g) if (e.cbound[g].group) max_g = static_cast<int>(g);
    if (max_g < 0) return out_pipe;
    auto& spec_cache = alias_spec_pipe_cache_for<PipeHandle, BufHandle>(self);
    spec_cache.sync_device(self->device.Get(), self->stats.recoveries);
    std::vector<decltype(self->empty_layout)> bgl_handles(static_cast<size_t>(max_g) + 1);
    std::vector<const void*> bgl_ptrs(static_cast<size_t>(max_g) + 1, nullptr);
    for (int g = 0; g <= max_g; ++g) {
        const auto& sg = e.cbound[static_cast<size_t>(g)];
        if (!sg.group) {
            auto eb = self->empty_bgl();
            if (!eb) {
                spec_cache.note_reject(AliasSpecRejectReason::EmptyBgl);
                return out_pipe;
            }
            bgl_handles[static_cast<size_t>(g)] = eb;
            bgl_ptrs[static_cast<size_t>(g)] = eb.Get();
            continue;
        }
        auto sit = e.subst_bg_infos.find(sg.group.Get());
        const auto* info =
            (sit != e.subst_bg_infos.end() && sit->second->group.Get() == sg.group.Get()) ? sit->second.get() : nullptr;
        if (!info) {
            auto it = self->bg_infos.find(sg.group.Get());
            info = (it != self->bg_infos.end() && it->second->group.Get() == sg.group.Get()) ? it->second.get() : nullptr;
        }
        decltype(self->empty_layout) bgl{};
        if (info && info->layout) {
            bgl = info->layout;
        } else if (static_cast<size_t>(g) < Encoder::kBindSlots && e.want[static_cast<size_t>(g)].group &&
                   e.want[static_cast<size_t>(g)].group.Get() == sg.group.Get() &&
                   e.want[static_cast<size_t>(g)].usage && e.want[static_cast<size_t>(g)].usage->layout) {
            bgl = e.want[static_cast<size_t>(g)].usage->layout;
        } else if (pit->second.pipeline) {
            const auto mit = self->compute_meta.find(*e.active_compute);
            const bool is_auto = mit != self->compute_meta.end() && mit->second.remap && !mit->second.reflected_bgl0 &&
                                 pit->second.fit.mask == 0;
            if (!is_auto) {
                decltype(self->empty_layout) probed{};
                if (self->created_valid([&] { probed = pit->second.pipeline.GetBindGroupLayout(static_cast<uint32_t>(g)); }) &&
                    probed) {
                    bgl = std::move(probed);
                }
            }
        }
        if (!bgl) {
            // `register_bg_info` intentionally omits empty bind groups (zero buffers/textures/dummies)
            // and `create_bind_group2` omits empty `bg_usage`, so a non-null empty bind group at
            // `g1`/`g2` (including on auto-layout pipelines) must fall back to `empty_bgl()` instead
            // of rejecting with `MissingBgInfo`. Dawn's `CreateComputePipeline` inside `created_valid`
            // safely rejects any layout mismatch if the shader actually expects bindings in group `g`.
            auto eb = self->empty_bgl();
            if (!eb) {
                spec_cache.note_reject(AliasSpecRejectReason::EmptyBgl);
                return out_pipe;
            }
            bgl = std::move(eb);
        }
        bgl_handles[static_cast<size_t>(g)] = bgl;
        bgl_ptrs[static_cast<size_t>(g)] = bgl.Get();
    }

    AliasSpecPipeKey key = make_alias_spec_pipe_key(sh, g0_shift, std::move(bgl_ptrs), cands);
    const typename AliasSpecPipeCache<PipeHandle, BufHandle>::Entry* hit = spec_cache.find(key);
    if (!hit) {
        typename AliasSpecPipeCache<PipeHandle, BufHandle>::Entry built;
        auto se = std::make_shared<typename decltype(self->shaders)::mapped_type::element_type>();
        se->hash = sh;
        se->group0_binding_shift = g0_shift;
        std::optional<std::string> raw = Impl::pack_text(self->pack, *se);
        if (raw && !raw->empty() && raw->size() <= AliasSpecPipeCache<PipeHandle, BufHandle>::kMaxSpecializeWgslBytes) {
            WgslAliasRewriteResult rw = rewrite_wgsl_alias_merge(*raw, cands);
            if (rw.ok && !rw.merged_candidates.empty()) {
                const std::string wgsl = Impl::dawn_wgsl(rw.wgsl);
                PipeHandle compiled{};
                const bool valid = self->created_valid([&] {
                    decltype(self->device.CreatePipelineLayout(nullptr)) pl;
                    {
                        wgpu::PipelineLayoutDescriptor pld{};
                        pld.bindGroupLayoutCount = bgl_handles.size();
                        pld.bindGroupLayouts = bgl_handles.data();
                        pl = self->device.CreatePipelineLayout(&pld);
                    }
                    wgpu::ShaderModule mod = self->make_module(wgsl);
                    wgpu::ComputePipelineDescriptor cd{};
                    cd.layout = pl;
                    cd.compute.module = mod;
                    cd.compute.entryPoint = {rw.entry_point.data(), rw.entry_point.size()};
                    compiled = self->device.CreateComputePipeline(&cd);
                });
                if (valid && compiled) {
                    built.pipe = std::move(compiled);
                    built.merged_candidates = std::move(rw.merged_candidates);
                    spec_cache.note_compile(true);
                } else {
                    spec_cache.note_compile(false);
                    spec_cache.note_reject(AliasSpecRejectReason::CompileInvalid);
                }
            } else {
                spec_cache.note_compile(false);
                spec_cache.note_reject(AliasSpecRejectReason::WgslRewriteFailed);
            }
        } else {
            spec_cache.note_compile(false);
            spec_cache.note_reject(AliasSpecRejectReason::WgslUnavailableOrTooLarge);
        }
        hit = &spec_cache.store(std::move(key), std::move(built));
    }
    if (!hit->pipe || hit->merged_candidates.empty()) return out_pipe;

    // Apply dummy swaps and remove merged bindings from `plan.copy` / `plan.twin`.
    auto& scratch_contents = alias_scratch_contents_for(self);
    uint32_t dummy_r_slot = 0, dummy_w_slot = 0;
    std::vector<uint8_t> merged_bs(bs.size(), 0u);
    auto create_dummy_buf = [&](uint64_t cls) {
        wgpu::BufferDescriptor bd{};
        bd.size = cls;
        bd.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
        return self->device.CreateBuffer(&bd);
    };
    auto buf_size_of = [](const BufHandle& b) -> uint64_t { return b ? b.GetSize() : 0u; };
    for (size_t ci : hit->merged_candidates) {
        if (ci >= cands.size()) continue;
        const size_t bi = cands[ci].binding_index;
        if (bi >= bs.size()) continue;
        const AliasBinding& ab = bs[bi];
        const auto& binfo = refs[bi].info->bufs[refs[bi].buf];
        uint64_t min_sz = 0;
        if (ab.group < Encoder::kBindSlots && e.want[ab.group].usage) {
            for (const auto& ru : e.want[ab.group].usage->m.uses) {
                if (!ru.texture && ru.entry == binfo.entry) { min_sz = ru.min_size; break; }
            }
        }
        const uint64_t need = std::max<uint64_t>(256u, (min_sz + 255u) & ~uint64_t{255});
        BufHandle db = spec_cache.acquire_dummy(ab.writable, ab.writable ? dummy_w_slot++ : dummy_r_slot++, need,
                                                create_dummy_buf, buf_size_of);
        typename AliasSwapVec::value_type sw{};
        sw.group = ab.group;
        sw.entry = binfo.entry;
        sw.scratch = std::move(db);
        sw.offset = 0;
        sw.size = need;
        swaps.push_back(std::move(sw));
        merged_bs[bi] = 1u;
        spec_cache.note_hit(ab.size);
        ++self->stats.storage_alias_cache_hits;
        self->stats.storage_alias_cache_hit_bytes += ab.size;
        uint64_t rw_off = ab.offset, rw_sz = ab.size;
        (void)find_alias_writer_range(bs, ab.buffer, ab.offset, ab.size, &rw_off, &rw_sz);
        scratch_contents.histogram().record(
            AliasCopyHotKey{sh, binfo.buffer_id, ab.offset, ab.size, rw_off, rw_sz}, ab.size, AliasCopyOutcome::Hit);
    }
    auto erase_merged = [&](std::vector<size_t>& vec) {
        vec.erase(std::remove_if(vec.begin(), vec.end(), [&](size_t idx) { return idx < merged_bs.size() && merged_bs[idx]; }),
                  vec.end());
    };
    erase_merged(plan.copy);
    erase_merged(plan.twin);
    out_pipe = hit->pipe;
    return out_pipe;
}
#endif  // WGPU_STRLEN

}  // namespace playgta6::gpu::native_exec
