#include "gpu/dyn_heap_arena.h"

#include <algorithm>
#include <iterator>
#include <limits>
#include <unordered_set>

#include "gpu/gfx10_descriptors.h"

namespace playgta6::gpu::dyn_heap {

namespace {

constexpr uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// Bytes the V# addresses (gfx10::buffer_byte_size on the raw words), saturated to u32 like the
// prelude: structured (stride != 0, oob_select != 3) = num_records * stride, raw = num_records.
uint32_t vsharp_bytes(const uint32_t vs[4]) {
    const uint32_t stride = (vs[1] >> 16) & 0x3fffu;
    const uint32_t oob = (vs[3] >> 28) & 3u;
    if (stride != 0u && oob != 3u) {
        return vs[2] > 0xffffffffu / stride ? 0xffffffffu : vs[2] * stride;
    }
    return vs[2];
}

// Clips raw V# spans against registered ID3D12Resource intervals and coalesces adjacent/overlapping
// spans into disjoint [va, va + bytes) regions without ever crossing a registered resource.
void coalesce_raw_spans(std::vector<RawSpan>* raw, const std::vector<Resource>& registered) {
    if (raw == nullptr || raw->empty()) {
        return;
    }
    std::vector<std::pair<uint64_t, uint64_t>> res_ranges;
    res_ranges.reserve(registered.size());
    for (const Resource& r : registered) {
        const uint64_t va = r.va & kVaMask;
        if (r.bytes == 0 || va >= kVaMask + 1ull) {
            continue;
        }
        const uint64_t end = std::min<uint64_t>(va + r.bytes, kVaMask + 1ull);
        if (end > va) {
            res_ranges.emplace_back(va, end);
        }
    }
    std::sort(res_ranges.begin(), res_ranges.end());
    size_t merged_res = 0;
    for (size_t i = 0; i < res_ranges.size(); ++i) {
        if (merged_res != 0 && res_ranges[i].first <= res_ranges[merged_res - 1].second) {
            res_ranges[merged_res - 1].second = std::max(res_ranges[merged_res - 1].second, res_ranges[i].second);
        } else {
            res_ranges[merged_res++] = res_ranges[i];
        }
    }
    res_ranges.resize(merged_res);

    std::sort(raw->begin(), raw->end(), [](const RawSpan& a, const RawSpan& b) {
        return a.va != b.va ? a.va < b.va : a.bytes > b.bytes;
    });

    // Clip every raw span against registered resource intervals.
    std::vector<RawSpan> clipped;
    clipped.reserve(raw->size());
    size_t res_cursor = 0;
    for (const RawSpan& sp : *raw) {
        uint64_t cur = sp.va;
        const uint64_t end = sp.va + sp.bytes;
        while (res_cursor < res_ranges.size() && res_ranges[res_cursor].second <= cur) {
            ++res_cursor;
        }
        size_t r = res_cursor;
        while (cur < end && r < res_ranges.size() && res_ranges[r].first < end) {
            if (res_ranges[r].first > cur) {
                const uint64_t seg_end = std::min(end, res_ranges[r].first);
                if (seg_end - cur >= 4u) {
                    clipped.push_back(RawSpan{cur, (seg_end - cur) & ~uint64_t{3}});
                }
            }
            cur = std::max(cur, res_ranges[r].second);
            ++r;
        }
        if (cur < end && end - cur >= 4u) {
            clipped.push_back(RawSpan{cur, (end - cur) & ~uint64_t{3}});
        }
    }
    if (clipped.empty()) {
        raw->clear();
        return;
    }
    std::sort(clipped.begin(), clipped.end(), [](const RawSpan& a, const RawSpan& b) {
        return a.va != b.va ? a.va < b.va : a.bytes > b.bytes;
    });

    auto has_registered_between = [&](uint64_t a, uint64_t b) {
        if (a >= b || res_ranges.empty()) {
            return false;
        }
        const auto it = std::lower_bound(
            res_ranges.begin(), res_ranges.end(), a,
            [](const std::pair<uint64_t, uint64_t>& range, uint64_t val) { return range.second <= val; });
        return it != res_ranges.end() && it->first < b;
    };

    std::vector<RawSpan> out;
    out.reserve(clipped.size());
    for (const RawSpan& sp : clipped) {
        if (sp.bytes < 4u) {
            continue;
        }
        if (!out.empty()) {
            RawSpan& prev = out.back();
            const uint64_t prev_end = prev.va + prev.bytes;
            const uint64_t sp_end = sp.va + sp.bytes;
            const uint64_t merged_end = std::max(prev_end, sp_end);
            const bool close = sp.va <= prev_end || (sp.va - prev_end) <= kRawCoalesceGapBytes;
            if (close && (merged_end - prev.va) <= kMaxRawCoalescedSpanBytes &&
                !has_registered_between(prev_end, sp.va)) {
                prev.bytes = merged_end - prev.va;
                continue;
            }
            if (sp.va < prev_end) {
                // Overlapping but exceeds max coalesced span size: trim start to remain disjoint.
                if (sp_end <= prev_end || sp_end - prev_end < 4u) {
                    continue;
                }
                out.push_back(RawSpan{prev_end, (sp_end - prev_end) & ~uint64_t{3}});
                continue;
            }
        }
        out.push_back(sp);
    }
    raw->swap(out);
}

}  // namespace

const char* skip_name(Skip s) {
    switch (s) {
        case Skip::Empty: return "empty";
        case Skip::TooLarge: return "too_large";
        case Skip::Overlap: return "overlap";
        case Skip::ArenaFull: return "arena_full";
        case Skip::Deferred: return "deferred";
        case Skip::Count: break;
    }
    return "unknown";
}

void DirtyRangeSet::add(uint64_t offset, uint64_t bytes) noexcept {
    if (full || bytes == 0u) {
        return;
    }
    if (bytes == std::numeric_limits<uint64_t>::max() || offset > std::numeric_limits<uint64_t>::max() - bytes) {
        mark_full();
        return;
    }
    const uint64_t raw_end = offset + bytes;
    if (raw_end > std::numeric_limits<uint64_t>::max() - 3u) {
        mark_full();
        return;
    }
    uint64_t lo = offset & ~uint64_t{3};
    uint64_t hi = (raw_end + 3u) & ~uint64_t{3};
    if (hi <= lo) {
        return;
    }
    DirtyRange tmp[kMaxRanges + 1];
    size_t n = 0;
    bool inserted = false;
    for (uint8_t i = 0; i < count; ++i) {
        const DirtyRange& r = ranges[i];
        if (r.end < lo && lo - r.end > kCoalesceGapBytes) {
            tmp[n++] = r;
            continue;
        }
        if (hi < r.begin && r.begin - hi > kCoalesceGapBytes) {
            if (!inserted) {
                tmp[n++] = DirtyRange{lo, hi};
                inserted = true;
            }
            tmp[n++] = r;
            continue;
        }
        lo = std::min(lo, r.begin);
        hi = std::max(hi, r.end);
    }
    if (!inserted) {
        tmp[n++] = DirtyRange{lo, hi};
    }
    while (n > kMaxRanges) {
        size_t best = 0;
        uint64_t best_gap = tmp[1].begin - tmp[0].end;
        for (size_t i = 1; i + 1 < n; ++i) {
            const uint64_t gap = tmp[i + 1].begin - tmp[i].end;
            if (gap < best_gap) {
                best_gap = gap;
                best = i;
            }
        }
        tmp[best].end = tmp[best + 1].end;
        for (size_t i = best + 1; i + 1 < n; ++i) {
            tmp[i] = tmp[i + 1];
        }
        --n;
    }
    count = static_cast<uint8_t>(n);
    for (size_t i = 0; i < n; ++i) {
        ranges[i] = tmp[i];
    }
}

void Plan::clear() {
    copies.clear();
    resident = 0;
    std::fill(std::begin(skipped), std::end(skipped), 0u);
    ranges_changed = false;
    largest_arena_full_bytes = 0;
}

Arena::Arena(uint64_t capacity_bytes) { resize(capacity_bytes); }

void Arena::resize(uint64_t capacity_bytes) {
    capacity_ = std::min(capacity_bytes, kMaxArenaBytes) / kArenaAlign * kArenaAlign;
    uint64_t rem = capacity_;
    for (uint32_t i = 0; i < kArenaCount; ++i) {
        arena_cap_[i] = std::min(rem, kMaxSingleArenaBytes);
        rem -= arena_cap_[i];
    }
    reset();
}

bool Arena::find(uint32_t resource_id, uint64_t* arena_offset, uint64_t* bytes, uint32_t* arena_index) const {
    const auto it = by_id_.find(resource_id);
    if (it == by_id_.end()) {
        return false;
    }
    *arena_offset = it->second.arena_offset;
    *bytes = it->second.bytes;
    if (arena_index != nullptr) {
        *arena_index = it->second.arena_index;
    }
    return true;
}

void Arena::reset() {
    by_id_.clear();
    by_va_.clear();
    for (uint32_t a = 0; a < kArenaCount; ++a) {
        free_[a].clear();
        if (arena_cap_[a] != 0) {
            free_[a].emplace(0, arena_cap_[a]);
        }
    }
    stats_.resident_resources = 0;
    stats_.resident_bytes = 0;
}

bool Arena::allocate(uint64_t size, uint32_t* arena_index, uint64_t* offset) {
    for (uint32_t a = 0; a < kArenaCount; ++a) {
        if (arena_cap_[a] < size) {
            continue;
        }
        auto& fl = free_[a];
        auto best = fl.end();
        for (auto it = fl.begin(); it != fl.end(); ++it) {
            if (it->second < size) {
                continue;
            }
            if (best == fl.end() || it->second < best->second) {
                best = it;
                if (best->second == size) {
                    break;  // exact fit
                }
            }
        }
        if (best != fl.end()) {
            const uint64_t off = best->first, rest = best->second - size;
            fl.erase(best);
            if (rest != 0) {
                fl.emplace(off + size, rest);
            }
            *arena_index = a;
            *offset = off;
            return true;
        }
    }
    return false;
}

void Arena::release(uint32_t arena_index, uint64_t offset, uint64_t size) {
    if (arena_index >= kArenaCount) {
        return;
    }
    auto& fl = free_[arena_index];
    auto it = fl.emplace(offset, size).first;
    if (auto next = std::next(it); next != fl.end() && it->first + it->second == next->first) {
        it->second += next->second;
        fl.erase(next);
    }
    if (it != fl.begin()) {
        auto prev = std::prev(it);
        if (prev->first + prev->second == it->first) {
            prev->second += it->second;
            fl.erase(it);
        }
    }
}

void Arena::evict(uint32_t id) {
    auto it = by_id_.find(id);
    if (it == by_id_.end()) {
        return;
    }
    release(it->second.arena_index, it->second.arena_offset, it->second.alloc);
    by_va_.erase(it->second.va);
    stats_.resident_bytes -= it->second.bytes;
    --stats_.resident_resources;
    by_id_.erase(it);
}

void Arena::forget(uint32_t resource_id) { evict(resource_id); }

bool Arena::overlaps(uint64_t va, uint64_t bytes) const {
    auto next = by_va_.lower_bound(va);
    if (next != by_va_.end() && next->first < va + bytes) {
        return true;
    }
    if (next != by_va_.begin()) {
        const auto prev = std::prev(next);
        const Entry& e = by_id_.at(prev->second);
        if (e.va + e.bytes > va) {
            return true;
        }
    }
    return false;
}

bool Arena::evict_stale_overlaps(uint64_t va, uint64_t bytes, uint64_t epoch) {
    const uint64_t end = va + bytes;
    std::vector<uint32_t> stale;
    auto it = by_va_.lower_bound(va);
    if (it != by_va_.begin()) {
        const auto prev = std::prev(it);
        const Entry& e = by_id_.at(prev->second);
        if (e.va + e.bytes > va) {
            if (e.last_epoch >= epoch) {
                return false;  // overlaps a resource actively wanted in this epoch
            }
            stale.push_back(prev->second);
        }
    }
    for (; it != by_va_.end() && it->first < end; ++it) {
        const Entry& e = by_id_.at(it->second);
        if (e.last_epoch >= epoch) {
            return false;
        }
        stale.push_back(it->second);
    }
    if (stale.empty()) {
        return false;
    }
    for (const uint32_t id : stale) {
        evict(id);
        ++stats_.evictions;
    }
    return true;
}

void Arena::emit_dirty_copies(uint32_t id, const Entry& e, std::unordered_map<uint32_t, DirtyRangeSet>* dirty_ranges,
                              Plan* out) {
    const uint64_t total_copy_bytes = align_up(e.bytes, 4);
    if (dirty_ranges != nullptr) {
        const auto dit = dirty_ranges->find(id);
        if (dit != dirty_ranges->end()) {
            const DirtyRangeSet drs = dit->second;
            dirty_ranges->erase(dit);
            if (!drs.full && drs.count != 0) {
                for (uint8_t k = 0; k < drs.count; ++k) {
                    if (drs.ranges[k].begin >= total_copy_bytes) {
                        continue;
                    }
                    const uint64_t lo = drs.ranges[k].begin & ~uint64_t{3};
                    const uint64_t hi = std::min<uint64_t>(align_up(drs.ranges[k].end, 4), total_copy_bytes);
                    if (hi <= lo) {
                        continue;
                    }
                    const uint64_t len = hi - lo;
                    out->copies.push_back(CopyOp{id, e.arena_offset + lo, len, e.arena_index, lo});
                    ++stats_.copies;
                    stats_.copy_bytes += len;
                    if (lo != 0 || len < total_copy_bytes) {
                        ++stats_.subrange_copies;
                    }
                }
                return;
            }
        }
    }
    out->copies.push_back(CopyOp{id, e.arena_offset, total_copy_bytes, e.arena_index, 0});
    ++stats_.copies;
    stats_.copy_bytes += total_copy_bytes;
}

bool Arena::evict_tail_to_fit(uint64_t required_bytes) {
    const uint64_t need = align_up(required_bytes, kArenaAlign);
    if (need == 0) {
        return true;
    }
    uint32_t best_arena = kArenaCount;
    uint64_t best_free = 0;
    for (uint32_t a = 0; a < kArenaCount; ++a) {
        if (arena_cap_[a] < need) {
            continue;
        }
        uint64_t total_free = 0;
        for (const auto& [foff, fsz] : free_[a]) {
            (void)foff;
            if (fsz >= need) {
                return true;
            }
            total_free += fsz;
        }
        if (best_arena == kArenaCount || total_free > best_free) {
            best_arena = a;
            best_free = total_free;
        }
    }
    if (best_arena == kArenaCount) {
        return false;
    }
    std::vector<std::pair<uint64_t, uint32_t>> victims;
    for (const auto& [id, e] : by_id_) {
        if (e.arena_index == best_arena) {
            victims.emplace_back(e.arena_offset, id);
        }
    }
    std::sort(victims.begin(), victims.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (const auto& [off, id] : victims) {
        (void)off;
        evict(id);
        ++stats_.evictions;
        for (const auto& [foff, fsz] : free_[best_arena]) {
            (void)foff;
            if (fsz >= need) {
                return true;
            }
        }
    }
    return false;
}

void Arena::plan_dirty_only(const std::unordered_map<uint32_t, uint64_t>& versions,
                            std::unordered_map<uint32_t, DirtyRangeSet>* dirty_ranges, Plan* out) {
    out->clear();
    ++stats_.plans;
    out->resident = static_cast<uint32_t>(by_id_.size());
    if (dirty_ranges == nullptr || dirty_ranges->empty()) {
        return;
    }
    std::vector<uint32_t> dirty_ids;
    dirty_ids.reserve(dirty_ranges->size());
    for (const auto& [id, drs] : *dirty_ranges) {
        if (!drs.empty()) {
            dirty_ids.push_back(id);
        }
    }
    std::sort(dirty_ids.begin(), dirty_ids.end());
    for (const uint32_t id : dirty_ids) {
        const auto it = by_id_.find(id);
        if (it == by_id_.end()) {
            dirty_ranges->erase(id);
            continue;
        }
        const auto vit = versions.find(id);
        const uint64_t ver = vit != versions.end() ? vit->second : 0u;
        if (it->second.version == ver) {
            dirty_ranges->erase(id);
            continue;
        }
        it->second.version = ver;
        emit_dirty_copies(id, it->second, dirty_ranges, out);
    }
    dirty_ranges->clear();
}

void Arena::plan(const Resource* wanted, size_t count, uint64_t epoch, Plan* out, uint32_t max_new,
                 uint64_t max_new_bytes, std::unordered_map<uint32_t, DirtyRangeSet>* dirty_ranges) {
    out->clear();
    uint32_t placed_new = 0;
    uint64_t placed_new_bytes = 0;
    ++stats_.plans;
    // Touch first, so placing a new resource never evicts one this dispatch also wants.
    for (size_t i = 0; i < count; ++i) {
        auto it = by_id_.find(wanted[i].id);
        if (it != by_id_.end()) {
            it->second.last_epoch = epoch;
        }
    }
    plan_seen_.clear();
    plan_seen_.reserve(count);
    const auto skip = [&](Skip s) {
        ++out->skipped[static_cast<size_t>(s)];
        ++stats_.skipped[static_cast<size_t>(s)];
    };
    const auto copy_full = [&](uint32_t id, const Entry& e) {
        const uint64_t copy_bytes = align_up(e.bytes, 4);
        out->copies.push_back(CopyOp{id, e.arena_offset, copy_bytes, e.arena_index, 0});
        ++stats_.copies;
        stats_.copy_bytes += copy_bytes;
        if (dirty_ranges != nullptr) {
            dirty_ranges->erase(id);
        }
    };
    uint64_t max_single = 0;
    for (uint32_t a = 0; a < kArenaCount; ++a) {
        max_single = std::max(max_single, arena_cap_[a]);
    }
    for (size_t i = 0; i < count; ++i) {
        const Resource& w = wanted[i];
        if (!plan_seen_.insert(w.id).second) {
            continue;
        }
        const uint64_t va = w.va & kVaMask;
        if (w.bytes == 0) {
            skip(Skip::Empty);
            continue;
        }
        auto it = by_id_.find(w.id);
        if (it != by_id_.end() && (it->second.va != va || it->second.bytes != w.bytes)) {
            evict(w.id);  // re-created or re-placed under the same id
            out->ranges_changed = true;
            it = by_id_.end();
        }
        if (it != by_id_.end()) {
            if (it->second.version != w.version) {
                it->second.version = w.version;
                emit_dirty_copies(w.id, it->second, dirty_ranges, out);
            }
            ++out->resident;
            continue;
        }
        const uint64_t alloc = align_up(w.bytes, kArenaAlign);
        if (alloc > max_single || va + w.bytes > kVaMask + 1) {
            skip(Skip::TooLarge);
            continue;
        }
        if (overlaps(va, w.bytes)) {
            if (evict_stale_overlaps(va, w.bytes, epoch)) {
                out->ranges_changed = true;
            } else {
                skip(Skip::Overlap);
                continue;
            }
        }
        if (placed_new >= max_new || (placed_new != 0 && placed_new_bytes + alloc > max_new_bytes)) {
            skip(Skip::Deferred);
            continue;
        }
        uint32_t arena_idx = 0;
        uint64_t offset = 0;
        bool placed = allocate(alloc, &arena_idx, &offset);
        while (!placed) {
            uint32_t victim = 0;
            uint64_t oldest = std::numeric_limits<uint64_t>::max();
            for (const auto& [id, e] : by_id_) {
                if (e.last_epoch < epoch && e.last_epoch < oldest) {
                    oldest = e.last_epoch;
                    victim = id;
                }
            }
            if (oldest == std::numeric_limits<uint64_t>::max()) {
                break;
            }
            evict(victim);
            if (dirty_ranges != nullptr) {
                dirty_ranges->erase(victim);
            }
            ++stats_.evictions;
            out->ranges_changed = true;
            placed = allocate(alloc, &arena_idx, &offset);
        }
        if (!placed) {
            skip(Skip::ArenaFull);
            out->largest_arena_full_bytes = std::max(out->largest_arena_full_bytes, alloc);
            continue;
        }
        Entry e;
        e.va = va;
        e.bytes = w.bytes;
        e.alloc = alloc;
        e.arena_offset = offset;
        e.arena_index = arena_idx;
        e.version = w.version;
        e.last_epoch = epoch;
        by_id_.emplace(w.id, e);
        by_va_.emplace(va, w.id);
        ++stats_.resident_resources;
        stats_.resident_bytes += w.bytes;
        out->ranges_changed = true;
        copy_full(w.id, e);
        ++out->resident;
        ++placed_new;
        placed_new_bytes += alloc;
    }
}

void Arena::pack_header_and_ranges(uint32_t heap_slots, uint32_t out_header[kHeaderDwords],
                                   std::vector<uint32_t>* out_ranges) const {
    const size_t words = size_t{heap_slots} * kSlotDwords;
    std::fill(out_header, out_header + kHeaderDwords, 0u);
    out_header[kHdrMagic] = kMetaMagic;
    out_header[kHdrVersion] = kMetaVersion;
    out_header[kHdrHeapSlots] = heap_slots;
    out_header[kHdrWordsDw] = kHeaderDwords;
    out_header[kHdrRangeCount] = static_cast<uint32_t>(by_va_.size());
    out_header[kHdrRangesDw] = static_cast<uint32_t>(kHeaderDwords + words);
    out_header[kHdrArenaBytes] = static_cast<uint32_t>(capacity_);
    out_ranges->resize(by_va_.size() * kRangeDwords);
    uint32_t* r = out_ranges->data();
    for (const auto& [va, id] : by_va_) {
        const Entry& e = by_id_.at(id);
        r[0] = static_cast<uint32_t>(va);
        r[1] = static_cast<uint32_t>(va >> 32);
        r[2] = static_cast<uint32_t>(e.bytes);
        r[3] = encode_arena_offset(e.arena_index, e.arena_offset);
        r += kRangeDwords;
    }
}

void Arena::pack_meta(const uint32_t* heap_words, uint32_t heap_slots, std::vector<uint32_t>* out) const {
    const size_t words = size_t{heap_slots} * kSlotDwords;
    out->assign(kHeaderDwords + words + by_va_.size() * kRangeDwords, 0u);
    uint32_t* m = out->data();
    m[kHdrMagic] = kMetaMagic;
    m[kHdrVersion] = kMetaVersion;
    m[kHdrHeapSlots] = heap_slots;
    m[kHdrWordsDw] = kHeaderDwords;
    m[kHdrRangeCount] = static_cast<uint32_t>(by_va_.size());
    m[kHdrRangesDw] = static_cast<uint32_t>(kHeaderDwords + words);
    m[kHdrArenaBytes] = static_cast<uint32_t>(capacity_);
    if (words != 0 && heap_words != nullptr) {
        std::copy(heap_words, heap_words + words, m + kHeaderDwords);
    }
    uint32_t* r = m + kHeaderDwords + words;
    for (const auto& [va, id] : by_va_) {
        const Entry& e = by_id_.at(id);
        r[0] = static_cast<uint32_t>(va);
        r[1] = static_cast<uint32_t>(va >> 32);
        r[2] = static_cast<uint32_t>(e.bytes);
        r[3] = encode_arena_offset(e.arena_index, e.arena_offset);
        r += kRangeDwords;
    }
}

bool Arena::resolve(uint64_t va, uint64_t* arena_offset, uint64_t* valid_bytes, uint32_t* arena_index) const {
    va &= kVaMask;
    auto it = by_va_.upper_bound(va);
    if (it == by_va_.begin()) {
        return false;
    }
    --it;
    const Entry& e = by_id_.at(it->second);
    if (va - e.va >= e.bytes) {
        return false;
    }
    *arena_offset = e.arena_offset + (va - e.va);
    *valid_bytes = e.bytes - (va - e.va);
    if (arena_index != nullptr) {
        *arena_index = e.arena_index;
    }
    return true;
}

void collect_heap_buffers(const uint32_t* heap_words, uint32_t slots, const LookupFn& lookup,
                          std::vector<Resource>* out, ScanStats* stats, std::vector<RawSpan>* raw_out) {
    out->clear();
    if (raw_out != nullptr) {
        raw_out->clear();
    }
    ScanStats s{};
    std::unordered_set<uint32_t> seen;
    for (uint32_t i = 0; i < slots; ++i) {
        const uint32_t* w = heap_words + size_t{i} * kSlotDwords;
        switch (gfx10::classify_slot(w)) {
            case gfx10::SlotContent::Zero: ++s.zero; continue;
            case gfx10::SlotContent::Image: ++s.images; continue;
            case gfx10::SlotContent::Unknown: ++s.unknown; continue;
            case gfx10::SlotContent::Buffer: break;
        }
        const gfx10::BufferResource b = gfx10::decode_buffer(w);
        if (b.base == 0) {
            ++s.zero;  // null CBV / SRV words
            continue;
        }
        ++s.buffers;
        Resource r;
        if (!lookup || !lookup(b.base, &r)) {
            ++s.unmapped;
            if (raw_out != nullptr) {
                const uint64_t raw_len = vsharp_bytes(w);
                const uint64_t va = b.base & kVaMask;
                if (raw_len >= 4u && va != 0 && va <= kVaMask) {
                    const uint64_t cap =
                        raw_len >= 0x80000000ull ? kMaxRawSentinelVSharpBytes : kMaxRawVSharpBytes;
                    uint64_t len = align_up(std::min<uint64_t>(raw_len, cap), 4u);
                    len = std::min<uint64_t>(len, (kVaMask + 1ull) - va);
                    if (len >= 4u) {
                        raw_out->push_back(RawSpan{va, len});
                    }
                }
            }
            continue;
        }
        if (seen.insert(r.id).second) {
            out->push_back(r);
        }
    }
    if (raw_out != nullptr && !raw_out->empty()) {
        coalesce_raw_spans(raw_out, *out);
    }
    if (stats != nullptr) {
        *stats = s;
    }
}

uint32_t twin_word(const std::vector<uint32_t>& meta, const uint32_t ctx_base_byte[kMaxBases], uint32_t base_id,
                   uint32_t byte_offset) {
    if (base_id >= kMaxBases || meta.size() < kHeaderDwords) {
        return 0u;
    }
    const uint32_t w = (ctx_base_byte[base_id] + byte_offset) >> 2;
    if (w >= meta[kHdrHeapSlots] * kSlotDwords) {
        return 0u;
    }
    const size_t idx = size_t{meta[kHdrWordsDw]} + w;
    return idx < meta.size() ? meta[idx] : 0u;
}

void twin_resolve(const std::vector<uint32_t>& meta, const uint32_t vs[4], uint32_t out[2]) {
    out[0] = out[1] = 0u;
    if (meta.size() < kHeaderDwords) {
        return;
    }
    const uint32_t lo = vs[0], hi = vs[1] & 0xffffu;
    const uint32_t rdw = meta[kHdrRangesDw];
    // upper_bound over (hi, lo): first range starting above the address.
    uint32_t first = 0, count = meta[kHdrRangeCount];
    while (count > 0u) {
        const uint32_t step = count >> 1;
        const uint32_t i = first + step;
        const uint32_t rlo = meta[rdw + i * kRangeDwords], rhi = meta[rdw + i * kRangeDwords + 1];
        if (rhi < hi || (rhi == hi && rlo <= lo)) {
            first = i + 1u;
            count -= step + 1u;
        } else {
            count = step;
        }
    }
    if (first == 0u) {
        return;
    }
    const uint32_t r = rdw + (first - 1u) * kRangeDwords;
    const uint32_t rlo = meta[r], rhi = meta[r + 1], bytes = meta[r + 2];
    const uint32_t dlo = lo - rlo;
    const uint32_t dhi = hi - rhi - (lo < rlo ? 1u : 0u);
    if (dhi != 0u || dlo >= bytes) {
        return;
    }
    out[0] = meta[r + 3] + dlo;
    out[1] = std::min(bytes - dlo, vsharp_bytes(vs));
}

uint32_t twin_load32(const std::vector<uint32_t>& arena_dwords, const uint32_t r[2], uint32_t byte_offset,
                     const std::vector<uint32_t>* arena1_dwords, const std::vector<uint32_t>* arena2_dwords,
                     const std::vector<uint32_t>* arena3_dwords) {
    if (r[1] < 4u || byte_offset > r[1] - 4u) {
        return 0u;
    }
    const uint32_t arena_id = decode_arena_index(r[0]);
    const uint32_t idx = ((r[0] & kArenaOffsetMask) + byte_offset) >> 2u;
    switch (arena_id) {
        case 0u:
            return idx < arena_dwords.size() ? arena_dwords[idx] : 0u;
        case 1u:
            return (arena1_dwords != nullptr && idx < arena1_dwords->size()) ? (*arena1_dwords)[idx] : 0u;
        case 2u:
            return (arena2_dwords != nullptr && idx < arena2_dwords->size()) ? (*arena2_dwords)[idx] : 0u;
        default:
            return (arena3_dwords != nullptr && idx < arena3_dwords->size()) ? (*arena3_dwords)[idx] : 0u;
    }
}

// Keep in step with the twins above and the layout constants in the header.
const char kPreludeWgsl[] = R"WGSL(// playgta6 dynamic descriptor heap prelude v1 (docs/DYNAMIC_DESCRIPTOR_ABI.md)
struct Pg6DynCtx {
    base_byte: array<vec4<u32>, 2>,
}
@group(3) @binding(24) var<storage, read> pg6_dyn_meta: array<u32>;
@group(3) @binding(25) var<storage, read> pg6_dyn_arena: array<u32>;
@group(3) @binding(26) var<uniform> pg6_dyn_ctx: Pg6DynCtx;
@group(3) @binding(27) var<storage, read> pg6_dyn_arena1: array<u32>;
@group(3) @binding(28) var<storage, read> pg6_dyn_arena2: array<u32>;
@group(3) @binding(29) var<storage, read> pg6_dyn_arena3: array<u32>;

// Dword at byte_off past the table (or heap start) the stage's base `base_id` names; 0 outside the heap.
fn pg6_dyn_word(base_id: u32, byte_off: u32) -> u32 {
    let ok_b = base_id < 8u;
    let bi = min(base_id, 7u);
    let w = (pg6_dyn_ctx.base_byte[bi >> 2u][bi & 3u] + byte_off) >> 2u;
    let ok_w = ok_b && (w < pg6_dyn_meta[2u] * 8u);
    let mlen = max(arrayLength(&pg6_dyn_meta), 1u) - 1u;
    return select(0u, pg6_dyn_meta[min(pg6_dyn_meta[3u] + w, mlen)], ok_w);
}

fn pg6_dyn_vsharp_bytes(vs: vec4<u32>) -> u32 {
    let stride = (vs.y >> 16u) & 0x3fffu;
    // num_records * stride saturated to u32 without a division: `0xffffffffu / stride` made
    // NVIDIA's D3D12 compiler fail the cull pipelines with E_OUTOFMEMORY. stride < 2^14, so
    // neither partial product overflows.
    let structured = stride != 0u && ((vs.w >> 28u) & 3u) != 3u;
    let hi = (vs.z >> 16u) * stride;
    let lo = (vs.z & 0xffffu) * stride;
    let ovf = (hi >> 16u) != 0u || (hi << 16u) > 0xffffffffu - lo;
    let sbytes = select((hi << 16u) + lo, 0xffffffffu, ovf);
    return select(vs.z, sbytes, structured);
}

// (arena byte offset, valid bytes) of the buffer a V# names; (0, 0) when its base is not resident.
fn pg6_dyn_resolve(vs: vec4<u32>) -> vec2<u32> {
    let lo = vs.x;
    let hi = vs.y & 0xffffu;
    let rdw = pg6_dyn_meta[5u];
    var first = 0u;
    var count = pg6_dyn_meta[4u];
    let mlen = max(arrayLength(&pg6_dyn_meta), 1u) - 1u;
    loop {
        if (count == 0u) {
            break;
        }
        let step = count >> 1u;
        let i = first + step;
        let base_i = rdw + i * 4u;
        let rlo = pg6_dyn_meta[min(base_i, mlen)];
        let rhi = pg6_dyn_meta[min(base_i + 1u, mlen)];
        let le = rhi < hi || (rhi == hi && rlo <= lo);
        first = select(first, i + 1u, le);
        count = select(step, count - step - 1u, le);
    }
    let has_f = first != 0u;
    let r = rdw + select(0u, first - 1u, has_f) * 4u;
    let rlo = pg6_dyn_meta[min(r, mlen)];
    let rhi = pg6_dyn_meta[min(r + 1u, mlen)];
    let bytes = pg6_dyn_meta[min(r + 2u, mlen)];
    let aoff = pg6_dyn_meta[min(r + 3u, mlen)];
    let dlo = lo - rlo;
    let dhi = hi - rhi - select(0u, 1u, lo < rlo);
    let ok = has_f && dhi == 0u && dlo < bytes;
    return select(vec2<u32>(0u, 0u), vec2<u32>(aoff + dlo, min(bytes - dlo, pg6_dyn_vsharp_bytes(vs))), ok);
}

// Dword at byte_off of a resolved buffer; 0 out of bounds (raw-buffer OOB semantics).
// Bits 31:30 of r.x encode the 4 arenas (bit 31 = bit 0, bit 30 = bit 1); each arena is <= 512 MiB
// so offset addition never carries into bit 30.
fn pg6_dyn_load32(r: vec2<u32>, byte_off: u32) -> u32 {
    let arena_id = ((r.x >> 31u) & 1u) | ((r.x >> 29u) & 2u);
    let idx = ((r.x & 0x3fffffffu) + byte_off) >> 2u;
    let ok = r.y >= 4u && byte_off <= r.y - 4u;
    switch (arena_id) {
        case 0u: {
            let alen = arrayLength(&pg6_dyn_arena);
            return select(0u, pg6_dyn_arena[min(idx, max(alen, 1u) - 1u)], ok && idx < alen);
        }
        case 1u: {
            let alen1 = arrayLength(&pg6_dyn_arena1);
            return select(0u, pg6_dyn_arena1[min(idx, max(alen1, 1u) - 1u)], ok && idx < alen1);
        }
        case 2u: {
            let alen2 = arrayLength(&pg6_dyn_arena2);
            return select(0u, pg6_dyn_arena2[min(idx, max(alen2, 1u) - 1u)], ok && idx < alen2);
        }
        default: {
            let alen3 = arrayLength(&pg6_dyn_arena3);
            return select(0u, pg6_dyn_arena3[min(idx, max(alen3, 1u) - 1u)], ok && idx < alen3);
        }
    }
}
)WGSL";

}  // namespace playgta6::gpu::dyn_heap
