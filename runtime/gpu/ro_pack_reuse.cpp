#include "gpu/ro_pack_reuse.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>

#include "abi/playgta6_abi.h"
#include "os/os_shim.h"

namespace playgta6::gpu::ro_pack_reuse {

namespace {

std::atomic<bool> g_enabled{false};
std::atomic<uint32_t> g_store_mb{kDefaultStoreMb};

uint32_t rd32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

uint64_t rd64(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

uint64_t hash_words(std::span<const uint32_t> words) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (const uint32_t w : words) {
        h = (h ^ w) * 0x100000001b3ull;
    }
    return h ^ (h >> 31);
}

// build_key: [total lo, total hi, header count, header..., per copy: buffer, offset lo, offset hi,
// word_len, word_offset]. The index of the first copy word, or 0 when `key` is not that shape.
size_t first_copy_word(std::span<const uint32_t> key) {
    if (key.size() < 3 || key.size() < 3u + key[2] || (key.size() - 3u - key[2]) % 5u != 0) {
        return 0;
    }
    return 3u + key[2];
}

// The key's layout: every word but the copies' sources (0: not a build_key).
uint64_t layout_hash(std::span<const uint32_t> key, size_t first) {
    if (first == 0) {
        return 0;
    }
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < first; ++i) {
        h = (h ^ key[i]) * 0x100000001b3ull;
    }
    for (size_t c = first; c < key.size(); c += 5u) {
        // Source words (c, c+1, c+2) are hashed as 0u, bit-exact with per-word masking.
        h *= 0x100000001b3ull;
        h *= 0x100000001b3ull;
        h *= 0x100000001b3ull;
        h = (h ^ key[c + 3u]) * 0x100000001b3ull;
        h = (h ^ key[c + 4u]) * 0x100000001b3ull;
    }
    return (h ^ (h >> 31)) | 1u;
}

bool same_view_desc(const GpuTextureViewDesc& a, const GpuTextureViewDesc& b) noexcept {
    return a.format == b.format && a.dimension == b.dimension && a.aspect == b.aspect &&
           a.base_mip_level == b.base_mip_level && a.mip_level_count == b.mip_level_count &&
           a.base_array_layer == b.base_array_layer && a.array_layer_count == b.array_layer_count;
}

bool render_pass_loads_only(const GpuBeginRenderPassPayload& p) noexcept {
    if (p.color_count > kGpuMaxColorAttachments) {
        return false;
    }
    for (uint32_t i = 0; i < p.color_count; ++i) {
        if (p.color[i].texture_id != 0 && p.color[i].load_op != static_cast<uint8_t>(GpuLoadOp::Load)) {
            return false;
        }
    }
    const GpuRenderPassDepthStencilAttachment& d = p.depth_stencil;
    return d.texture_id == 0 || (d.depth_load_op != static_cast<uint8_t>(GpuLoadOp::Clear) &&
                                 d.stencil_load_op != static_cast<uint8_t>(GpuLoadOp::Clear));
}

bool is_mid_pass_allowed_opcode(uint16_t opcode, bool allow_buffer_writes) noexcept {
    switch (static_cast<GpuOpcode>(opcode)) {
    case GpuOpcode::Nop:
    case GpuOpcode::CreateShaderModule:
    case GpuOpcode::CreateRenderPipeline:
    case GpuOpcode::CreateRenderPipeline2:
    case GpuOpcode::CreateComputePipeline:
    case GpuOpcode::CreateComputePipeline2:
    case GpuOpcode::CreateBindGroupLayout:
    case GpuOpcode::CreatePipelineLayout:
    case GpuOpcode::CreateBindGroup:
    case GpuOpcode::CreateBindGroup2:
    case GpuOpcode::CreateTexture:
    case GpuOpcode::CreateTexture2:
    case GpuOpcode::CreateSampler:
    case GpuOpcode::CreateSampler2:
        return true;
    case GpuOpcode::CreateBuffer:
    case GpuOpcode::WriteBuffer:
    case GpuOpcode::DestroyResource:
        return allow_buffer_writes;
    default:
        return false;
    }
}

bool all_packets_allowed_mid_pass(const uint8_t* bytes, size_t begin, size_t end,
                                  bool allow_buffer_writes) noexcept {
    size_t at = begin;
    while (at < end) {
        if (end - at < sizeof(GpuPacketHeader)) {
            return false;
        }
        GpuPacketHeader h{};
        std::memcpy(&h, bytes + at, sizeof(h));
        if (h.payload_bytes > end - at - sizeof(h) || !is_mid_pass_allowed_opcode(h.opcode, allow_buffer_writes)) {
            return false;
        }
        at += sizeof(h) + h.payload_bytes;
    }
    return at == end;
}

}  // namespace

void set_enabled(bool enabled) noexcept { g_enabled.store(enabled, std::memory_order_relaxed); }
bool enabled() noexcept { return g_enabled.load(std::memory_order_relaxed); }
void set_store_mb(uint32_t mb) noexcept {
    g_store_mb.store(std::clamp<uint32_t>(mb, kSlabBytes >> 20, kMaxStoreMb), std::memory_order_relaxed);
}
uint32_t store_mb() noexcept { return g_store_mb.load(std::memory_order_relaxed); }

void build_key(const ro_pack::PackPlan& plan, std::vector<uint32_t>* out) {
    out->clear();
    out->push_back(static_cast<uint32_t>(plan.total_bytes));
    out->push_back(static_cast<uint32_t>(plan.total_bytes >> 32));
    out->push_back(static_cast<uint32_t>(plan.header_words.size()));
    out->insert(out->end(), plan.header_words.begin(), plan.header_words.end());
    for (const ro_pack::CopyOp& op : plan.copies) {
        out->push_back(op.src_buffer_id);
        out->push_back(static_cast<uint32_t>(op.src_byte_offset));
        out->push_back(static_cast<uint32_t>(op.src_byte_offset >> 32));
        out->push_back(op.word_len);
        out->push_back(op.word_offset);
    }
}

// ---- Store ----

Store::Store(uint64_t slab_bytes, uint32_t max_slabs, uint32_t max_entries)
    : slab_bytes_(std::max<uint64_t>(slab_bytes / kSliceAlign * kSliceAlign, kSliceAlign)),
      max_slabs_(max_slabs),
      max_entries_(max_entries) {}

uint64_t Store::free_bytes() const noexcept {
    uint64_t n = 0;
    for (const Slab& s : slabs_) {
        for (const auto& [off, bytes] : s.free) {
            n += bytes;
        }
    }
    return n;
}

uint64_t Store::largest_free() const noexcept {
    uint64_t n = 0;
    for (const Slab& s : slabs_) {
        for (const auto& [off, bytes] : s.free) {
            n = std::max(n, bytes);
        }
    }
    return n;
}

void Store::note_use(Entry& e, uint64_t present, bool fresh) {
    if (!fresh && e.last_present == present) {
        return;
    }
    uint64_t pow2 = kPageBytes;
    while (pow2 < e.size) {
        pow2 <<= 1;
    }
    ++stats_.distinct;
    stats_.distinct_bytes += e.size;
    stats_.distinct_pow2_bytes += pow2;
    e.last_present = present;
}

void Store::store_layout_sources(LayoutRecord& rec, std::span<const uint32_t> key, size_t first, uint32_t copies) {
    rec.key_size = key.size();
    rec.copy_count = copies;
    const uint32_t inline_n = std::min(copies, LayoutRecord::kInlineCopies);
    for (uint32_t i = 0; i < inline_n; ++i) {
        const size_t c = first + size_t{i} * 5u;
        rec.inline_src[i] = LayoutSource{key[c], key[c + 1u], key[c + 2u]};
    }
    if (copies > LayoutRecord::kInlineCopies) {
        const uint32_t extra = copies - LayoutRecord::kInlineCopies;
        rec.overflow_src.resize(extra);
        for (uint32_t i = 0; i < extra; ++i) {
            const size_t c = first + size_t{i + LayoutRecord::kInlineCopies} * 5u;
            rec.overflow_src[i] = LayoutSource{key[c], key[c + 1u], key[c + 2u]};
        }
    } else if (!rec.overflow_src.empty()) {
        rec.overflow_src.clear();
    }
}

void Store::note_layout(std::span<const uint32_t> key, uint64_t layout, size_t first) {
    if (layout == 0) {
        return;
    }
    const uint32_t copies = static_cast<uint32_t>((key.size() - first) / 5u);
    if (const auto it = layouts_.find(layout); it != layouts_.end()) {
        LayoutRecord& rec = it->second;
        if (rec.key_size == key.size() && rec.copy_count == copies) {
            uint64_t changed = 0;
            for (uint32_t i = 0; i < copies; ++i) {
                const size_t c = first + size_t{i} * 5u;
                const uint32_t buf = key[c];
                const uint32_t lo = key[c + 1u];
                const uint32_t hi = key[c + 2u];
                const uint64_t bytes = uint64_t{key[c + 3u]} * 4u;
                LayoutSource& prev = i < LayoutRecord::kInlineCopies
                                         ? rec.inline_src[i]
                                         : rec.overflow_src[i - LayoutRecord::kInlineCopies];
                stats_.layout_bytes += bytes;
                ++stats_.layout_copies;
                if (buf != prev.buffer) {
                    ++stats_.layout_copies_buffer;
                    ++changed;
                    stats_.layout_changed_bytes += bytes;
                } else if (lo != prev.off_lo || hi != prev.off_hi) {
                    ++stats_.layout_copies_offset;
                    ++changed;
                    stats_.layout_changed_bytes += bytes;
                }
                prev.buffer = buf;
                prev.off_lo = lo;
                prev.off_hi = hi;
            }
            ++stats_.layout_matches;
            stats_.layout_one_copy += changed == 1 ? 1u : 0u;
            return;
        }
        store_layout_sources(rec, key, first, copies);
        return;
    }
    const size_t cap = std::min<size_t>(4u * static_cast<size_t>(max_entries_), 65536u);
    if (layouts_.size() >= cap) {
        layouts_.clear();
    }
    LayoutRecord& rec = layouts_[layout];
    store_layout_sources(rec, key, first, copies);
}

bool Store::alloc_range(uint64_t bytes, uint32_t* slab, uint64_t* offset) {
    // Best fit: the smallest free range that holds `bytes` (lowest slab and offset on ties).
    uint32_t best_slab = 0;
    uint64_t best_off = 0;
    uint64_t best_bytes = 0;
    for (uint32_t s = 0; s < slabs_.size(); ++s) {
        for (const auto& [off, n] : slabs_[s].free) {
            if (n >= bytes && (best_bytes == 0 || n < best_bytes)) {
                best_slab = s;
                best_off = off;
                best_bytes = n;
            }
        }
    }
    if (best_bytes == 0) {
        return false;
    }
    std::map<uint64_t, uint64_t>& free = slabs_[best_slab].free;
    free.erase(best_off);
    if (best_bytes > bytes) {
        free.emplace(best_off + bytes, best_bytes - bytes);
    }
    *slab = best_slab;
    *offset = best_off;
    return true;
}

void Store::free_range(uint32_t slab, uint64_t offset, uint64_t bytes) {
    std::map<uint64_t, uint64_t>& free = slabs_[slab].free;
    auto next = free.lower_bound(offset);
    if (next != free.begin()) {
        const auto prev = std::prev(next);
        if (prev->first + prev->second == offset) {
            offset = prev->first;
            bytes += prev->second;
            free.erase(prev);
        }
    }
    if (next != free.end() && offset + bytes == next->first) {
        bytes += next->second;
        free.erase(next);
    }
    free.emplace(offset, bytes);
}

void Store::erase_index(std::unordered_multimap<uint64_t, uint32_t>& map, uint64_t hash, uint32_t idx) {
    const auto range = map.equal_range(hash);
    for (auto it = range.first; it != range.second; ++it) {
        if (it->second == idx) {
            map.erase(it);
            return;
        }
    }
}

int64_t Store::adoptable(std::span<const uint32_t> key, uint64_t layout, size_t first, uint64_t bytes,
                         uint64_t present) const {
    constexpr uint32_t kMaxScan = 64;
    int64_t best = -1;
    uint64_t best_same = 0, best_present = 0;
    uint32_t scanned = 0;
    const auto range = by_layout_.equal_range(layout);
    for (auto it = range.first; it != range.second && scanned < kMaxScan; ++it, ++scanned) {
        const Entry& e = entries_[it->second];
        if (!e.live || e.last_present >= present || e.size != bytes || e.key.size() != key.size()) {
            continue;
        }
        bool same_layout = true;
        for (size_t i = 0; i < first; ++i) {
            if (e.key[i] != key[i]) {
                same_layout = false;
                break;
            }
        }
        uint64_t same = 0;
        for (size_t c = first; c < key.size() && same_layout; c += 5u) {
            if (e.key[c + 3u] != key[c + 3u] || e.key[c + 4u] != key[c + 4u]) {
                same_layout = false;
                break;
            }
            if (e.key[c] == key[c] && e.key[c + 1u] == key[c + 1u] && e.key[c + 2u] == key[c + 2u]) {
                ++same;
            }
        }
        if (same_layout && (best < 0 || same > best_same || (same == best_same && e.last_present > best_present))) {
            best = it->second;
            best_same = same;
            best_present = e.last_present;
        }
    }
    return best;
}

void Store::evict(uint32_t idx) {
    Entry& e = entries_[idx];
    erase_index(by_hash_, e.hash, idx);
    if (e.layout != 0) {
        erase_index(by_layout_, e.layout, idx);
    }
    if (evicted_.size() >= 4u * max_entries_) {
        evicted_.clear();
    }
    evicted_.insert(e.hash);
    lru_.erase(e.lru);
    free_range(e.slab, e.offset, e.alloc);
    stats_.live_bytes -= e.alloc;
    e.live = false;
    e.key.clear();
    free_entries_.push_back(idx);
    ++stats_.evictions;
    --stats_.entries;
}

bool Store::evict_until_fits(uint64_t bytes, uint64_t before, uint32_t* slab, uint64_t* offset) {
    while (!lru_.empty() && entries_[lru_.back()].last_present < before) {
        evict(lru_.back());
        if (alloc_range(bytes, slab, offset)) {
            return true;
        }
    }
    return false;
}

bool Store::place(std::span<const uint32_t> key, uint64_t bytes, uint64_t present,
                  const std::function<uint32_t()>& new_slab, Placement* out) {
    if (max_slabs_ == kAutoSlabs) {
        max_slabs_ = static_cast<uint32_t>((uint64_t{store_mb()} << 20) / slab_bytes_);
    }
    if (bytes == 0 || bytes > slab_bytes_ || max_slabs_ == 0 || max_entries_ == 0) {
        ++stats_.refused;
        return false;
    }
    const uint64_t h = hash_words(key);
    const auto range = by_hash_.equal_range(h);
    for (auto it = range.first; it != range.second; ++it) {
        Entry& e = entries_[it->second];
        if (e.key.size() == key.size() && std::equal(key.begin(), key.end(), e.key.begin())) {
            lru_.splice(lru_.begin(), lru_, e.lru);
            note_use(e, present);
            *out = Placement{slabs_[e.slab].buffer_id, e.offset, e.size, e.gen, true};
            ++stats_.hits;
            return true;
        }
    }
    const size_t first = first_copy_word(key);
    const uint64_t layout = first != 0 ? layout_hash(key, first) : 0u;
    if (const int64_t a = layout != 0 ? adoptable(key, layout, first, bytes, present) : -1; a >= 0) {
        // Same layout, not used in this present: the new key takes the entry over (slice and
        // generation); the submit side re-sends only the copies that differ.
        const uint32_t idx = static_cast<uint32_t>(a);
        Entry& e = entries_[idx];
        for (size_t c = first; c < key.size(); c += 5) {
            ++stats_.adopted_copies;
            stats_.adopted_same += e.key[c] == key[c] && e.key[c + 1] == key[c + 1] && e.key[c + 2] == key[c + 2] ? 1u : 0u;
        }
        erase_index(by_hash_, e.hash, idx);
        e.key.assign(key.begin(), key.end());
        e.hash = h;
        by_hash_.emplace(h, idx);
        lru_.splice(lru_.begin(), lru_, e.lru);
        note_use(e, present);
        note_layout(key, layout, first);
        evicted_.erase(h);
        ++stats_.adopted;
        *out = Placement{slabs_[e.slab].buffer_id, e.offset, e.size, e.gen, false};
        return true;
    }
    const uint64_t alloc = (bytes + kSliceAlign - 1) / kSliceAlign * kSliceAlign;
    // Entries used in this present or the previous one are the working set: stale ones go first,
    // then the cap grows, then the previous present's; the current present's stay.
    const uint64_t prev = present == 0 ? 0 : present - 1;
    uint32_t slab = 0;
    uint64_t offset = 0;
    bool placed = alloc_range(alloc, &slab, &offset) || evict_until_fits(alloc, prev, &slab, &offset);
    while (!placed && slabs_.size() < max_slabs_) {
        const uint32_t id = new_slab();
        if (id == 0) {
            break;
        }
        Slab s;
        s.buffer_id = id;
        s.free.emplace(0, slab_bytes_);
        slabs_.push_back(std::move(s));
        ++stats_.slabs;
        placed = alloc_range(alloc, &slab, &offset);
    }
    if (!placed && !evict_until_fits(alloc, present, &slab, &offset)) {
        ++stats_.refused;
        return false;
    }
    while (stats_.entries >= max_entries_ && !lru_.empty()) {
        evict(lru_.back());
    }
    uint32_t idx = 0;
    if (!free_entries_.empty()) {
        idx = free_entries_.back();
        free_entries_.pop_back();
    } else {
        idx = static_cast<uint32_t>(entries_.size());
        entries_.emplace_back();
    }
    Entry& e = entries_[idx];
    e.key.assign(key.begin(), key.end());
    e.hash = h;
    e.slab = slab;
    e.offset = offset;
    e.alloc = alloc;
    e.size = bytes;
    e.gen = next_gen_++;
    note_use(e, present, /*fresh=*/true);
    e.live = true;
    e.layout = layout;
    lru_.push_front(idx);
    e.lru = lru_.begin();
    by_hash_.emplace(h, idx);
    if (layout != 0) {
        by_layout_.emplace(layout, idx);
    }
    note_layout(key, layout, first);
    if (evicted_.erase(h) != 0) {
        ++stats_.reinserts;
    }
    ++stats_.inserts;
    ++stats_.entries;
    stats_.live_bytes += alloc;
    *out = Placement{slabs_[slab].buffer_id, offset, bytes, e.gen, false};
    return true;
}

// ---- Segments ----

void Segments::add(size_t begin, size_t end, const Placement& place, const ro_pack::PackPlan& plan) {
    Segment s;
    s.begin = begin;
    s.end = end;
    s.place = place;
    s.src_begin = static_cast<uint32_t>(sources.size());
    for (const ro_pack::CopyOp& op : plan.copies) {
        if (op.word_len != 0) {
            sources.push_back(
                {op.src_buffer_id, op.src_byte_offset, uint64_t{op.word_len} * 4u, uint64_t{op.word_offset} * 4u});
            ranges.emplace_back(0, 0);
            s.copy_bytes += uint64_t{op.word_len} * 4u;
            ++s.copies;
        }
    }
    s.src_count = static_cast<uint32_t>(sources.size()) - s.src_begin;
    const size_t header_words = plan.header_words.empty() ? std::min<size_t>(std::max<size_t>(ro_pack::kMinSliceBytes / 4u, 4u), 16u)
                                                          : plan.header_words.size();
    s.header_bytes = std::min<uint64_t>(uint64_t{header_words} * 4u, place.size);
    segs.push_back(s);
}

void Segments::add(size_t begin, size_t header_end, size_t end, const Placement& place,
                   const ro_pack::PackPlan& plan, std::span<const std::pair<size_t, size_t>> copy_ranges) {
    add(begin, end, place, plan);
    Segment& s = segs.back();
    if (copy_ranges.size() != plan.copies.size() || header_end < begin || header_end > end) {
        return;  // not the expected shape: whole only
    }
    // Copy ranges follow the params uploads in stream order, inside the segment.
    size_t at = end;
    size_t prev = header_end;
    uint32_t k = 0;
    for (size_t i = 0; i < plan.copies.size(); ++i) {
        if (plan.copies[i].word_len == 0) {
            continue;
        }
        const auto [b, e] = copy_ranges[i];
        if (b < prev || e < b || e > end) {
            return;
        }
        at = std::min(at, b);
        prev = e;
        ranges[s.src_begin + k++] = {b, e};
    }
    s.header_end = header_end;
    s.copies_at = at;
}

bool same_render_pass_targets_and_loads_only(const uint8_t* bytes, size_t n, size_t prev_begin,
                                             size_t reopen_begin) noexcept {
    constexpr size_t kBeginSize = sizeof(GpuPacketHeader) + sizeof(GpuBeginRenderPassPayload);
    if (bytes == nullptr || prev_begin > n || n - prev_begin < kBeginSize || reopen_begin > n ||
        n - reopen_begin < kBeginSize) {
        return false;
    }
    GpuPacketHeader h1{}, h2{};
    std::memcpy(&h1, bytes + prev_begin, sizeof(h1));
    std::memcpy(&h2, bytes + reopen_begin, sizeof(h2));
    if (h1.opcode != static_cast<uint16_t>(GpuOpcode::BeginRenderPass) ||
        h1.payload_bytes != sizeof(GpuBeginRenderPassPayload) ||
        h2.opcode != static_cast<uint16_t>(GpuOpcode::BeginRenderPass) ||
        h2.payload_bytes != sizeof(GpuBeginRenderPassPayload)) {
        return false;
    }
    GpuBeginRenderPassPayload p1{}, p2{};
    std::memcpy(&p1, bytes + prev_begin + sizeof(h1), sizeof(p1));
    std::memcpy(&p2, bytes + reopen_begin + sizeof(h2), sizeof(p2));
    if (p1.color_count != p2.color_count || !render_pass_loads_only(p2)) {
        return false;
    }
    for (uint32_t i = 0; i < p1.color_count; ++i) {
        const GpuRenderPassColorAttachment& c1 = p1.color[i];
        const GpuRenderPassColorAttachment& c2 = p2.color[i];
        if (c1.texture_id != c2.texture_id) {
            return false;
        }
        if (c1.texture_id != 0 &&
            (c1.store_op != c2.store_op || c1.store_op == static_cast<uint8_t>(GpuStoreOp::Discard) ||
             !same_view_desc(c1.view, c2.view))) {
            return false;
        }
    }
    const GpuRenderPassDepthStencilAttachment& d1 = p1.depth_stencil;
    const GpuRenderPassDepthStencilAttachment& d2 = p2.depth_stencil;
    if (d1.texture_id != d2.texture_id) {
        return false;
    }
    if (d1.texture_id != 0 &&
        (d1.depth_store_op != d2.depth_store_op || d1.stencil_store_op != d2.stencil_store_op ||
         d1.depth_store_op == static_cast<uint8_t>(GpuStoreOp::Discard) ||
         d1.stencil_store_op == static_cast<uint8_t>(GpuStoreOp::Discard) ||
         d1.depth_read_only != d2.depth_read_only || d1.stencil_read_only != d2.stencil_read_only ||
         !same_view_desc(d1.view, d2.view))) {
        return false;
    }
    return true;
}

bool can_elide_render_pass_split(const uint8_t* bytes, size_t n, const Segment& s) noexcept {
    constexpr size_t kBeginSize = sizeof(GpuPacketHeader) + sizeof(GpuBeginRenderPassPayload);
    if (bytes == nullptr || s.split_end_end <= s.split_end_begin || s.reopen_end <= s.reopen_begin) {
        return false;
    }
    if (s.split_end_end > s.begin || s.end < s.begin || s.reopen_begin < s.end || s.reopen_end > n) {
        return false;
    }
    if (s.split_end_end - s.split_end_begin != sizeof(GpuPacketHeader) ||
        s.reopen_end - s.reopen_begin != kBeginSize) {
        return false;
    }
    GpuPacketHeader end_h{};
    std::memcpy(&end_h, bytes + s.split_end_begin, sizeof(end_h));
    if (end_h.opcode != static_cast<uint16_t>(GpuOpcode::EndRenderPass) || end_h.payload_bytes != 0) {
        return false;
    }
    GpuPacketHeader begin_h{};
    std::memcpy(&begin_h, bytes + s.reopen_begin, sizeof(begin_h));
    if (begin_h.opcode != static_cast<uint16_t>(GpuOpcode::BeginRenderPass) ||
        begin_h.payload_bytes != sizeof(GpuBeginRenderPassPayload)) {
        return false;
    }
    GpuBeginRenderPassPayload reopen{};
    std::memcpy(&reopen, bytes + s.reopen_begin + sizeof(begin_h), sizeof(reopen));
    if (!render_pass_loads_only(reopen)) {
        return false;
    }
    return all_packets_allowed_mid_pass(bytes, s.split_end_end, s.begin, /*allow_buffer_writes=*/false) &&
           all_packets_allowed_mid_pass(bytes, s.end, s.reopen_begin, /*allow_buffer_writes=*/true);
}

bool Segments::attach_render_pass_split(size_t seg_index, const uint8_t* bytes, size_t n, size_t prev_begin,
                                        size_t split_end_begin, size_t split_end_end, size_t reopen_begin,
                                        size_t reopen_end) noexcept {
    if (seg_index >= segs.size()) {
        return false;
    }
    Segment& s = segs[seg_index];
    Segment probe = s;
    probe.split_end_begin = split_end_begin;
    probe.split_end_end = split_end_end;
    probe.reopen_begin = reopen_begin;
    probe.reopen_end = reopen_end;
    if (prev_begin >= split_end_begin || !can_elide_render_pass_split(bytes, n, probe) ||
        !same_render_pass_targets_and_loads_only(bytes, n, prev_begin, reopen_begin)) {
        s.split_end_begin = 0;
        s.split_end_end = 0;
        s.reopen_begin = 0;
        s.reopen_end = 0;
        return false;
    }
    s.split_end_begin = split_end_begin;
    s.split_end_end = split_end_end;
    s.reopen_begin = reopen_begin;
    s.reopen_end = reopen_end;
    return true;
}

// ---- WriteTracker ----

void WriteTracker::set_in_segment(bool in_segment) noexcept {
    in_segment_ = in_segment;
    if (!in_segment) {
        // The segment's copies bound group 0 last; the stream sets it again before any use.
        bound_[0][0].reset();
    }
}

void WriteTracker::write(uint32_t buffer, uint64_t offset, uint64_t bytes) {
    if (buffer == 0) {
        return;
    }
    const uint64_t s = ++seq_;
    Buffer& b = buffers_.get_or_create(buffer);
    if (b.size == 0 || (offset == 0 && bytes >= b.size)) {
        b.whole = s;
        return;
    }
    if (offset >= b.size) {
        return;
    }
    const uint64_t end = bytes == 0 || bytes > b.size - offset ? b.size : offset + bytes;
    const uint64_t pages = (b.size + kPageBytes - 1) / kPageBytes;
    const uint64_t chunks = (pages + kChunkPages - 1) / kChunkPages;
    if (b.chunk_max.empty()) {
        b.chunk_max.assign(chunks, 0);
        b.chunk_whole.assign(chunks, 0);
    }
    const uint64_t p0 = offset / kPageBytes;
    const uint64_t p1 = (end + kPageBytes - 1) / kPageBytes;  // exclusive
    for (uint64_t c = p0 / kChunkPages; c * kChunkPages < p1; ++c) {
        const uint64_t c0 = c * kChunkPages;
        const uint64_t c1 = std::min(c0 + kChunkPages, pages);
        b.chunk_max[c] = s;
        if (p0 <= c0 && p1 >= c1) {
            b.chunk_whole[c] = s;
            continue;
        }
        if (b.page.empty()) {
            b.page.assign(pages, 0);
        }
        for (uint64_t p = std::max(p0, c0); p < std::min(p1, c1); ++p) {
            b.page[p] = s;
        }
    }
}

bool WriteTracker::unchanged_since(uint32_t buffer, uint64_t offset, uint64_t bytes, uint64_t seq) const {
    if (global_seq_ > seq) {
        return false;
    }
    const Buffer* bp = buffers_.find(buffer);
    if (bp == nullptr) {
        return true;  // nothing ever wrote it (not even its CreateBuffer: never expected for a source)
    }
    const Buffer& b = *bp;
    if (b.whole > seq) {
        return false;
    }
    if (b.chunk_max.empty() || bytes == 0 || offset >= b.size) {
        return true;
    }
    const uint64_t end = bytes > b.size - offset ? b.size : offset + bytes;
    const uint64_t pages = (b.size + kPageBytes - 1) / kPageBytes;
    const uint64_t p0 = offset / kPageBytes;
    const uint64_t p1 = (end + kPageBytes - 1) / kPageBytes;
    for (uint64_t c = p0 / kChunkPages; c * kChunkPages < p1; ++c) {
        if (b.chunk_max[c] <= seq) {
            continue;
        }
        if (b.chunk_whole[c] > seq) {
            return false;
        }
        const uint64_t c0 = c * kChunkPages;
        const uint64_t c1 = std::min(c0 + kChunkPages, pages);
        for (uint64_t p = std::max(p0, c0); p < std::min(p1, c1); ++p) {
            if (!b.page.empty() && b.page[p] > seq) {
                return false;
            }
        }
    }
    return true;
}

void WriteTracker::write_bound(bool render) {
    const uint32_t used = std::min<uint32_t>(used_groups_[render ? 1 : 0], 8u);
    for (uint32_t g = 0; g < used; ++g) {
        const Bound& bd = bound_[render ? 1 : 0][g];
        if (bd.group == 0) {
            continue;
        }
        if (!bd.known) {
            invalidate_all();
            return;
        }
        const uint32_t write_count = bd.writes.size();
        for (uint32_t wi = 0; wi < write_count; ++wi) {
            const WritableEntry& w = bd.writes[wi];
            if (in_segment_ && managed_.contains(w.buffer)) {
                continue;
            }
            uint64_t offset = w.offset;
            if (w.dyn_index == kDynUnknown && !bd.offsets.empty()) {
                write(w.buffer, 0, 0);  // binding not in a known layout: a dynamic offset may move it anywhere
                continue;
            }
            if (w.dyn_index >= 0) {
                if (static_cast<uint32_t>(w.dyn_index) >= bd.offsets.size()) {
                    write(w.buffer, 0, 0);  // offset unknown: all of it
                    continue;
                }
                offset += bd.offsets[static_cast<size_t>(w.dyn_index)];
            }
            write(w.buffer, offset, w.size);
        }
    }
}

void WriteTracker::note_stream(const uint8_t* bytes, size_t n) {
    size_t at = 0;
    while (n - at >= sizeof(GpuPacketHeader)) {
        GpuPacketHeader h{};
        std::memcpy(&h, bytes + at, sizeof(h));
        if (h.payload_bytes > n - at - sizeof(h)) {
            invalidate_all();  // truncated packet: not understood
            return;
        }
        note_packet(h.opcode, bytes + at + sizeof(h), h.payload_bytes);
        at += sizeof(h) + h.payload_bytes;
    }
    if (at != n) {
        invalidate_all();
    }
}

void WriteTracker::note_packet(uint16_t op, const uint8_t* p, uint32_t len) {
    switch (static_cast<GpuOpcode>(op)) {
    case GpuOpcode::CreateBuffer: {
        if (len < sizeof(GpuCreateBufferPayload)) {
            invalidate_all();
            return;
        }
        const uint32_t id = rd32(p);
        Buffer& b = buffers_.get_or_create(id);
        b = Buffer{};
        b.size = rd64(p + offsetof(GpuCreateBufferPayload, byte_size));
        b.whole = ++seq_;  // new contents (zeros)
        return;
    }
    case GpuOpcode::DestroyResource: {
        if (len < sizeof(GpuDestroyResourcePayload)) {
            invalidate_all();
            return;
        }
        const uint32_t id = rd32(p);
        if (Buffer* b = buffers_.find(id); b != nullptr) {
            *b = Buffer{};
            b->whole = ++seq_;
        }
        groups_.erase(id);
        layouts_.erase(id);
        managed_.erase(id);
        layout_groups_.erase(id);
        pipeline_groups_.erase(id);
        return;
    }
    case GpuOpcode::WriteBuffer:
        if (len < sizeof(GpuWriteBufferPayload)) {
            invalidate_all();
            return;
        }
        if (const uint32_t data_len = rd32(p + offsetof(GpuWriteBufferPayload, data_len)); data_len != 0) {
            const uint32_t dst_id = rd32(p);
            if (in_segment_ && managed_.contains(dst_id)) {
                return;
            }
            write(dst_id, rd32(p + offsetof(GpuWriteBufferPayload, dst_offset)), data_len);
        }
        return;
    case GpuOpcode::CreateBindGroupLayout: {
        if (len < sizeof(GpuCreateBindGroupLayoutPayload)) {
            invalidate_all();
            return;
        }
        const uint32_t id = rd32(p);
        const uint32_t count = rd32(p + offsetof(GpuCreateBindGroupLayoutPayload, entry_count));
        if (count == 0 || len < sizeof(GpuCreateBindGroupLayoutPayload) + uint64_t{count} * sizeof(GpuBindGroupLayoutEntry)) {
            layouts_.erase(id);  // no entries (manifest reference): unknown, every buffer counts as written
            return;
        }
        Layout& l = layouts_.get_or_create(id);
        l = Layout{};
        std::vector<std::pair<uint32_t, uint32_t>> dyn;  // (binding, entry) of dynamic-offset entries
        for (uint32_t i = 0; i < count; ++i) {
            GpuBindGroupLayoutEntry e{};
            std::memcpy(&e, p + sizeof(GpuCreateBindGroupLayoutPayload) + size_t{i} * sizeof(e), sizeof(e));
            const bool buffer = e.type == static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
            l.binding.push_back(e.binding);
            l.writable.push_back(buffer && e.binding_type == static_cast<uint8_t>(GpuBufferBindingType::Storage) ? 1 : 0);
            l.dyn_index.push_back(-1);
            if (buffer && (e.flags & GpuBindGroupLayoutEntryFlags::HasDynamicOffset) != 0) {
                dyn.emplace_back(e.binding, i);
            }
        }
        std::sort(dyn.begin(), dyn.end());  // dynamic offsets come in binding order
        for (size_t k = 0; k < dyn.size(); ++k) {
            l.dyn_index[dyn[k].second] = static_cast<int32_t>(k);
        }
        return;
    }
    case GpuOpcode::CreateBindGroup2: {
        if (len < sizeof(GpuCreateBindGroup2Payload)) {
            invalidate_all();
            return;
        }
        const uint32_t id = rd32(p);
        const uint32_t layout_id = rd32(p + offsetof(GpuCreateBindGroup2Payload, layout_id));
        const uint32_t count = rd32(p + offsetof(GpuCreateBindGroup2Payload, entry_count));
        const Layout* l = layouts_.find(layout_id);
        Group& g = groups_.get_or_create(id);
        g.gen = ++group_gen_;
        g.writes.clear();
        for (uint32_t i = 0; i < count; ++i) {
            const size_t at = sizeof(GpuCreateBindGroup2Payload) + size_t{i} * sizeof(GpuBindGroupEntry2);
            if (at + sizeof(GpuBindGroupEntry2) > len) {
                groups_.erase(id);  // unknown: draws with it invalidate everything
                return;
            }
            GpuBindGroupEntry2 e{};
            std::memcpy(&e, p + at, sizeof(e));
            if (e.resource_type != static_cast<uint32_t>(GpuBindResourceType::Buffer) || e.resource_id == 0) {
                continue;
            }
            bool writable = true;  // unknown layout or binding: assume written
            int32_t dyn = kDynUnknown;
            if (l != nullptr) {
                for (size_t k = 0; k < l->binding.size(); ++k) {
                    if (l->binding[k] == e.binding) {
                        writable = l->writable[k] != 0;
                        dyn = e.array_index == 0 ? l->dyn_index[k] : -1;
                        if (e.array_index != 0 && l->dyn_index[k] >= 0) {
                            e.size = 0;  // array element with a dynamic offset: all of the buffer
                            e.offset = 0;
                        }
                        break;
                    }
                }
            }
            if (writable) {
                WritableEntry we{};
                we.offset = e.offset;
                we.size = e.size;
                we.buffer = e.resource_id;
                we.dyn_index = dyn;
                g.writes.push_back(we);
            }
        }
        return;
    }
    case GpuOpcode::SetBindGroup2: {
        if (len < sizeof(GpuSetBindGroup2Payload)) {
            invalidate_all();
            return;
        }
        const uint32_t index = rd32(p);
        if (index >= 8) {
            invalidate_all();
            return;
        }
        const uint32_t new_group = rd32(p + offsetof(GpuSetBindGroup2Payload, bind_group_id));
        Bound& b = bound_[in_render_pass_ ? 1 : 0][index];
        if (new_group == 0) {
            b.group = 0;
            b.group_gen = 0;
            b.known = true;
            b.writes.clear();
        } else if (const Group* g = groups_.find(new_group); g != nullptr) {
            // Fast path: rebinding the same live group (e.g. dynamic-offset update) skips copying writes.
            if (b.group != new_group || !b.known || b.group_gen != g->gen) {
                b.group = new_group;
                b.group_gen = g->gen;
                b.known = true;
                b.writes.copy_from(g->writes);
            }
        } else {
            b.group = new_group;
            b.group_gen = 0;
            b.known = false;
            b.writes.clear();
        }
        const uint32_t count = rd32(p + offsetof(GpuSetBindGroup2Payload, dynamic_offset_count));
        b.offsets.clear();
        const uint32_t max_in_payload =
            len > sizeof(GpuSetBindGroup2Payload)
                ? static_cast<uint32_t>((len - sizeof(GpuSetBindGroup2Payload)) / 4u)
                : 0u;
        const uint32_t n = std::min(count, max_in_payload);
        for (uint32_t i = 0; i < n; ++i) {
            b.offsets.push_back(rd32(p + sizeof(GpuSetBindGroup2Payload) + size_t{i} * 4u));
        }
        return;
    }
    case GpuOpcode::SetBindGroup: {
        // v1 groups carry no layout this tracker reads: every draw with one bound invalidates all.
        const uint32_t index = len >= 4 ? rd32(p) : 8u;
        if (index >= 8) {
            invalidate_all();
            return;
        }
        Bound& b = bound_[in_render_pass_ ? 1 : 0][index];
        b.group = 1;
        b.group_gen = 0;
        b.known = false;
        b.writes.clear();
        b.offsets.clear();
        return;
    }
    case GpuOpcode::CreatePipelineLayout:
        if (len >= sizeof(GpuCreatePipelineLayoutPayload)) {
            layout_groups_.get_or_create(rd32(p)) =
                rd32(p + offsetof(GpuCreatePipelineLayoutPayload, bind_group_layout_count));
        }
        return;
    case GpuOpcode::CreateRenderPipeline2:
    case GpuOpcode::CreateComputePipeline2: {
        const size_t lo = static_cast<GpuOpcode>(op) == GpuOpcode::CreateRenderPipeline2
                              ? offsetof(GpuCreateRenderPipeline2Payload, pipeline_layout_id)
                              : offsetof(GpuCreateComputePipeline2Payload, pipeline_layout_id);
        if (len >= lo + 4) {
            const uint32_t pipe_id = rd32(p);
            if (const uint32_t* cnt = layout_groups_.find(rd32(p + lo)); cnt != nullptr) {
                pipeline_groups_.get_or_create(pipe_id) = *cnt;
            } else {
                pipeline_groups_.erase(pipe_id);
            }
        }
        return;
    }
    case GpuOpcode::SetPipeline:
    case GpuOpcode::SetComputePipeline: {
        const bool render = static_cast<GpuOpcode>(op) == GpuOpcode::SetPipeline;
        uint32_t used = 8;
        if (len >= 4) {
            if (const uint32_t* cnt = pipeline_groups_.find(rd32(p)); cnt != nullptr) {
                used = *cnt;
            }
        }
        used_groups_[render ? 1 : 0] = used;
        return;
    }
    case GpuOpcode::BeginRenderPass:
        in_render_pass_ = true;
        return;
    case GpuOpcode::EndRenderPass:
        in_render_pass_ = false;
        return;
    case GpuOpcode::Draw:
    case GpuOpcode::DrawIndexed:
    case GpuOpcode::DrawIndirect:
    case GpuOpcode::DrawIndexedIndirect:
        write_bound(true);
        return;
    case GpuOpcode::DispatchCompute:
    case GpuOpcode::DispatchIndirect:
        write_bound(false);
        return;
    case GpuOpcode::Present:
        ++presents_;
        return;
    case GpuOpcode::Nop:
    case GpuOpcode::BeginFrame:
    case GpuOpcode::ClearColor:
    case GpuOpcode::CreateShaderModule:
    case GpuOpcode::CreateRenderPipeline:
    case GpuOpcode::SetVertexBuffer:
    case GpuOpcode::CreateTexture:
    case GpuOpcode::WriteTexture:
    case GpuOpcode::CreateSampler:
    case GpuOpcode::CreateBindGroup:  // v1: only SetBindGroup matters (above)
    case GpuOpcode::SetIndexBuffer:
    case GpuOpcode::CreateComputePipeline:
    case GpuOpcode::SetViewport:
    case GpuOpcode::SetScissorRect:
    case GpuOpcode::SetBlendConstant:
    case GpuOpcode::SetStencilReference:
    case GpuOpcode::CreateSampler2:
    case GpuOpcode::CreateTexture2:
    case GpuOpcode::ReadbackBuffer:
    case GpuOpcode::ReadbackTexture:
        return;
    default:
        break;
    }
    if (op == static_cast<uint16_t>(kGpuOpcodeCopyBuffer)) {
        if (len < sizeof(GpuCopyBufferPayload)) {
            invalidate_all();
            return;
        }
        const uint32_t dst_id = rd32(p + offsetof(GpuCopyBufferPayload, dst_id));
        const uint64_t copy_size = rd64(p + offsetof(GpuCopyBufferPayload, size));
        if (copy_size == 0 || (in_segment_ && managed_.contains(dst_id))) {
            return;
        }
        write(dst_id, rd64(p + offsetof(GpuCopyBufferPayload, dst_offset)), copy_size);
        return;
    }
    if (op == static_cast<uint16_t>(kGpuOpcodeResolveQuery)) {
        if (len < sizeof(GpuResolveQueryPayload)) {
            invalidate_all();
            return;
        }
        const uint32_t count = rd32(p + offsetof(GpuResolveQueryPayload, count));
        write(rd32(p + offsetof(GpuResolveQueryPayload, buffer_id)), rd64(p + offsetof(GpuResolveQueryPayload, dst_offset)),
              std::max<uint64_t>(uint64_t{count} * 8u, 8u));
        return;
    }
    if (op == static_cast<uint16_t>(kGpuOpcodeClearTexture) || op == static_cast<uint16_t>(kGpuOpcodeCopyTexture) ||
        op == static_cast<uint16_t>(kGpuOpcodeCreateQuerySet) || op == static_cast<uint16_t>(kGpuOpcodeQuery) ||
        op == static_cast<uint16_t>(kGpuOpcodeSubmitSplit)) {
        return;  // textures and query sets only
    }
    invalidate_all();  // an opcode this tracker does not know
}

// ---- SubmitState ----

Send SubmitState::decide(const Segment& seg, const Segments& all) {
    ++stats_.segments;
    stats_.copies += seg.copies;
    send_header_ = true;
    send_copy_.assign(seg.src_count, 1u);
    const auto slab = built_.find(seg.place.buffer_id);
    const Built* b = nullptr;
    if (slab != built_.end()) {
        if (const auto it = slab->second.find(seg.place.offset); it != slab->second.end()) {
            b = &it->second;
        }
    }
    if (b == nullptr || b->gen != seg.place.gen || b->size != seg.place.size) {
        ++stats_.miss_unbuilt;
        stats_.copies_sent += seg.copies;
        return Send::All;
    }
    const uint32_t buffer = seg.place.buffer_id;
    const uint64_t lo = seg.place.offset;
    send_header_ = !tracker_.unchanged_since(buffer, lo, seg.header_bytes, b->seq);
    bool slice_written = send_header_, source_changed = false;
    uint32_t sent = 0;
    uint64_t left_bytes = 0;
    for (uint32_t i = 0; i < seg.src_count; ++i) {
        const SourceRange& s = all.sources[seg.src_begin + i];
        const CopyBuilt* c = i < b->copies.size() ? &b->copies[i] : nullptr;
        bool send = true;
        if (c == nullptr || c->seq == 0 || c->buffer != s.buffer_id || c->offset != s.offset || c->bytes != s.bytes ||
            c->dst != s.dst) {
            ++stats_.copy_moved;
            source_changed = true;
        } else if (!tracker_.unchanged_since(s.buffer_id, s.offset, s.bytes, c->seq)) {
            ++stats_.copy_written;
            source_changed = true;
        } else if (!tracker_.unchanged_since(buffer, lo + s.dst, s.bytes, c->seq)) {
            ++stats_.copy_dest;  // something else wrote this copy's slice range
            slice_written = true;
        } else {
            send = false;
            left_bytes += s.bytes;
        }
        send_copy_[i] = send ? 1u : 0u;
        sent += send ? 1u : 0u;
    }
    if (!send_header_ && sent == 0) {
        ++stats_.skipped;
        const uint64_t age = tracker_.presents() - b->present;
        stats_.skipped_same_present += age == 0 ? 1u : 0u;
        stats_.skipped_prev_present += age == 1 ? 1u : 0u;
        stats_.skipped_copies += seg.copies;
        stats_.skipped_copy_bytes += seg.copy_bytes;
        stats_.skipped_stream_bytes += seg.end - seg.begin;
        return Send::None;
    }
    stats_.miss_source += source_changed ? 1u : 0u;
    stats_.miss_slice += !source_changed && slice_written ? 1u : 0u;
    if (seg.header_end == 0 || (send_header_ && sent == seg.src_count)) {
        send_header_ = true;  // not split, or nothing to leave out
        send_copy_.assign(seg.src_count, 1u);
        stats_.copies_sent += seg.copies;
        return Send::All;
    }
    ++stats_.partial;
    stats_.copies_sent += sent;
    stats_.header_skipped += send_header_ ? 0u : 1u;
    stats_.skipped_copies += seg.copies - sent;
    stats_.skipped_copy_bytes += left_bytes;
    return Send::Part;
}

void SubmitState::note_device_generation(uint32_t gen) {
    if (gen <= device_gen_) {
        return;  // monotonic; a thread whose host env has no ring reads 0
    }
    device_gen_ = gen;
    ++stats_.device_resets;
    tracker_.invalidate_all();
    built_.clear();  // per copy builds too: every segment's next decide is a miss_unbuilt
}

void SubmitState::note_sent(const Segment& seg, const Segments& all, Send send) {
    std::map<uint64_t, Built>& m = built_[seg.place.buffer_id];
    const uint64_t lo = seg.place.offset;
    const uint64_t now = tracker_.seq();
    const bool split = seg.header_end != 0;
    auto copy_built = [&](uint32_t i) {
        const SourceRange& s = all.sources[seg.src_begin + i];
        // A split copy with no packets (no bind group) wrote nothing: not built.
        const bool wrote = !split || all.ranges[seg.src_begin + i].second > all.ranges[seg.src_begin + i].first;
        return CopyBuilt{s.buffer_id, s.offset, s.bytes, s.dst, wrote ? now : 0u};
    };
    if (send == Send::Part) {
        const auto it = m.find(lo);
        if (it != m.end() && it->second.gen == seg.place.gen && it->second.copies.size() == seg.src_count) {
            Built& b = it->second;
            b.seq = send_header_ ? now : b.seq;
            b.present = tracker_.presents();
            for (uint32_t i = 0; i < seg.src_count; ++i) {
                if (send_copy(i)) {
                    b.copies[i] = copy_built(i);
                }
            }
            return;
        }
    }
    const uint64_t hi = lo + seg.place.size;
    auto it = m.lower_bound(lo);
    if (it != m.begin()) {
        const auto prev = std::prev(it);
        if (prev->first + prev->second.size > lo) {
            it = prev;
        }
    }
    while (it != m.end() && it->first < hi) {
        it = m.erase(it);  // overlapping builds are overwritten
    }
    if (send != Send::All) {
        return;  // a part with no build to add to (never expected): nothing is known built
    }
    Built nb{seg.place.size, seg.place.gen, now, tracker_.presents(), {}};
    nb.copies.reserve(seg.src_count);
    for (uint32_t i = 0; i < seg.src_count; ++i) {
        nb.copies.push_back(copy_built(i));
    }
    m[lo] = std::move(nb);
}

PartSegments::PartSegments(bool reuse, size_t parts) {
    thread_local std::vector<const Segments*> t_table;
    table_ = reuse ? &t_table : &own_;
    table_->assign(parts, nullptr);
}

void log_line(const std::string& line) {
    if (!line.empty()) {
        os::log(line);
    }
}

std::string SubmitState::report_window(uint64_t presents, const StoreStats& store) {
    if (!armed_ || presents <= prev_presents_) {
        armed_ = true;
        prev_presents_ = presents;
        prev_ = stats_;
        prev_store_ = store;
        return {};
    }
    const double n = static_cast<double>(presents - prev_presents_);
    auto per = [&](uint64_t now, uint64_t before) { return static_cast<double>(now - before) / n; };
    const SubmitStats& s = stats_;
    const SubmitStats& p = prev_;
    const StoreStats& q = prev_store_;
    constexpr double kMb = 1024.0 * 1024.0;
    char buf[1600];
    std::snprintf(
        buf, sizeof(buf),
        "[ro_pack_reuse] presents=%llu per_present: segments=%.0f copies=%.0f skipped=%.0f (same_present=%.0f "
        "prev_present=%.0f older=%.0f) skipped_copies=%.0f skipped_copy_mb=%.1f skipped_stream_kb=%.0f "
        "miss_unbuilt=%.0f miss_source=%.0f miss_slice=%.0f store: hits=%.0f inserts=%.0f reinserts=%.0f "
        "evictions=%.0f refused=%.0f distinct=%.0f distinct_mb=%.1f distinct_pow2_mb=%.1f slabs=%llu store_mb=%llu "
        "live_mb=%.1f entries=%llu new_layout_match=%.0f (copies=%.0f buffer=%.0f offset=%.0f one_copy=%.0f "
        "mb=%.1f changed_mb=%.1f) copies_sent=%.0f partial=%.0f header_skipped=%.0f copy_moved=%.0f "
        "copy_written=%.0f copy_dest=%.0f adopted=%.0f (copies=%.0f same=%.0f) splits_elided=%.0f",
        static_cast<unsigned long long>(presents - prev_presents_), per(s.segments, p.segments), per(s.copies, p.copies),
        per(s.skipped, p.skipped), per(s.skipped_same_present, p.skipped_same_present),
        per(s.skipped_prev_present, p.skipped_prev_present),
        per(s.skipped - s.skipped_same_present - s.skipped_prev_present,
            p.skipped - p.skipped_same_present - p.skipped_prev_present),
        per(s.skipped_copies, p.skipped_copies), per(s.skipped_copy_bytes, p.skipped_copy_bytes) / kMb,
        per(s.skipped_stream_bytes, p.skipped_stream_bytes) / 1024.0, per(s.miss_unbuilt, p.miss_unbuilt),
        per(s.miss_source, p.miss_source), per(s.miss_slice, p.miss_slice), per(store.hits, q.hits),
        per(store.inserts, q.inserts), per(store.reinserts, q.reinserts), per(store.evictions, q.evictions),
        per(store.refused, q.refused), per(store.distinct, q.distinct), per(store.distinct_bytes, q.distinct_bytes) / kMb,
        per(store.distinct_pow2_bytes, q.distinct_pow2_bytes) / kMb, static_cast<unsigned long long>(store.slabs),
        static_cast<unsigned long long>((store.slabs * kSlabBytes) >> 20),
        static_cast<double>(store.live_bytes) / kMb, static_cast<unsigned long long>(store.entries),
        per(store.layout_matches, q.layout_matches), per(store.layout_copies, q.layout_copies),
        per(store.layout_copies_buffer, q.layout_copies_buffer), per(store.layout_copies_offset, q.layout_copies_offset),
        per(store.layout_one_copy, q.layout_one_copy), per(store.layout_bytes, q.layout_bytes) / kMb,
        per(store.layout_changed_bytes, q.layout_changed_bytes) / kMb, per(s.copies_sent, p.copies_sent),
        per(s.partial, p.partial), per(s.header_skipped, p.header_skipped), per(s.copy_moved, p.copy_moved),
        per(s.copy_written, p.copy_written), per(s.copy_dest, p.copy_dest), per(store.adopted, q.adopted),
        per(store.adopted_copies, q.adopted_copies), per(store.adopted_same, q.adopted_same),
        per(s.splits_elided, p.splits_elided));
    prev_presents_ = presents;
    prev_ = stats_;
    prev_store_ = store;
    return std::string(buf);
}

}  // namespace playgta6::gpu::ro_pack_reuse
