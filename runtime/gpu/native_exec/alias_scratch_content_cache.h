#pragma once
// Pure per-encoder cache tracking the read-only source buffer slice currently held by each live
// storage-alias scratch buffer. Eliminates redundant GPU copy dispatches when consecutive
// dispatches alias the same immutable read-only range against disjoint writable ranges on a
// shared heap/slab buffer. No WebGPU/Dawn dependencies; unit-tested directly.

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace playgta6::gpu::native_exec {

struct AliasScratchContent {
    uint64_t enc_serial = 0;
    const void* src_buf = nullptr;
    uint64_t src_off = 0;
    uint64_t size = 0;
    uint64_t seq = 0;
};

class AliasScratchContentCache {
public:
    static constexpr size_t kMaxEntries = 256;
    static constexpr size_t kMaxUntrackedBgs = 512;

    // True when `scratch` already holds the exact bytes of (`src_buf`, `src_off`, `size`) from
    // `enc_serial` and `has_overlapping_write(src_buf, src_off, size, entry_seq)` is false.
    template <class OverlapPred>
    bool is_valid(const void* scratch, uint64_t enc_serial, const void* src_buf, uint64_t src_off, uint64_t size,
                  OverlapPred&& has_overlapping_write) const {
        if (!scratch || !src_buf || size == 0) return false;
        auto it = entries_.find(scratch);
        if (it == entries_.end()) return false;
        const AliasScratchContent& c = it->second;
        if (c.enc_serial != enc_serial || c.src_buf != src_buf || c.src_off != src_off || c.size != size) return false;
        return !has_overlapping_write(c.src_buf, c.src_off, c.size, c.seq);
    }

    void record(const void* scratch, uint64_t enc_serial, const void* src_buf, uint64_t src_off, uint64_t size,
                uint64_t seq) {
        if (!scratch || !src_buf || size == 0) return;
        if (entries_.size() >= kMaxEntries && entries_.find(scratch) == entries_.end()) entries_.clear();
        entries_[scratch] = AliasScratchContent{enc_serial, src_buf, src_off, size, seq};
    }

    void erase(const void* scratch) {
        if (scratch) entries_.erase(scratch);
    }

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
    size_t size() const noexcept { return entries_.size(); }

private:
    std::unordered_map<const void*, AliasScratchContent> entries_;
    std::unordered_set<const void*> untracked_bgs_;
    bool untracked_overflow_ = false;
};

inline AliasScratchContentCache& alias_scratch_contents_for(const void* owner) {
    static std::unordered_map<const void*, AliasScratchContentCache> map;
    if (map.size() >= 64 && map.find(owner) == map.end()) map.clear();
    return map[owner];
}

}  // namespace playgta6::gpu::native_exec
