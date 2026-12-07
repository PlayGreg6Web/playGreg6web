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

void Store::note_layout(std::span<const uint32_t> key) {
    // build_key: [total lo, total hi, header count, header..., per copy: buffer, offset lo, offset hi,
    // word_len, word_offset].
    if (key.size() < 3 || key.size() < 3u + key[2] || (key.size() - 3u - key[2]) % 5u != 0) {
        return;
    }
    const size_t first = 3u + key[2];
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < key.size(); ++i) {
        const bool source = i >= first && (i - first) % 5u < 3u;
        h = (h ^ (source ? 0u : key[i])) * 0x100000001b3ull;
    }
    auto [it, fresh] = layouts_.try_emplace(h);
    if (!fresh && it->second.size() == key.size()) {
        uint64_t changed = 0;
        for (size_t c = first; c < key.size(); c += 5) {
            const uint64_t bytes = uint64_t{key[c + 3]} * 4u;
            stats_.layout_bytes += bytes;
            ++stats_.layout_copies;
            if (key[c] != it->second[c]) {
                ++stats_.layout_copies_buffer;
            } else if (key[c + 1] != it->second[c + 1] || key[c + 2] != it->second[c + 2]) {
                ++stats_.layout_copies_offset;
            } else {
                continue;
            }
            ++changed;
            stats_.layout_changed_bytes += bytes;
        }
        ++stats_.layout_matches;
        stats_.layout_one_copy += changed == 1 ? 1u : 0u;
    } else if (fresh && layouts_.size() > 4u * max_entries_) {
        layouts_.clear();
        layouts_.try_emplace(h);
        it = layouts_.find(h);
    }
    it->second.assign(key.begin(), key.end());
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

void Store::evict(uint32_t idx) {
    Entry& e = entries_[idx];
    const auto range = by_hash_.equal_range(e.hash);
    for (auto it = range.first; it != range.second; ++it) {
        if (it->second == idx) {
            by_hash_.erase(it);
            break;
        }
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
    lru_.push_front(idx);
    e.lru = lru_.begin();
    by_hash_.emplace(h, idx);
    note_layout(key);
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
            sources.push_back({op.src_buffer_id, op.src_byte_offset, uint64_t{op.word_len} * 4u});
            s.copy_bytes += uint64_t{op.word_len} * 4u;
            ++s.copies;
        }
    }
    s.src_count = static_cast<uint32_t>(sources.size()) - s.src_begin;
    segs.push_back(s);
}

// ---- WriteTracker ----

void WriteTracker::set_in_segment(bool in_segment) noexcept {
    in_segment_ = in_segment;
    if (!in_segment) {
        // The segment's copies bound group 0 last; the stream sets it again before any use.
        bound_[0][0] = Bound{};
    }
}

void WriteTracker::write(uint32_t buffer, uint64_t offset, uint64_t bytes) {
    if (buffer == 0) {
        return;
    }
    const uint64_t s = ++seq_;
    Buffer& b = buffers_[buffer];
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
    const auto it = buffers_.find(buffer);
    if (it == buffers_.end()) {
        return true;  // nothing ever wrote it (not even its CreateBuffer: never expected for a source)
    }
    const Buffer& b = it->second;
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
        for (const WritableEntry& w : bd.writes) {
            if (in_segment_ && managed_.count(w.buffer) != 0) {
                continue;
            }
            uint64_t offset = w.offset;
            if (w.dyn_index == kDynUnknown && !bd.offsets.empty()) {
                write(w.buffer, 0, 0);  // binding not in a known layout: a dynamic offset may move it anywhere
                continue;
            }
            if (w.dyn_index >= 0) {
                if (static_cast<size_t>(w.dyn_index) >= bd.offsets.size()) {
                    write(w.buffer, 0, 0);  // offset unknown: all of it
                    continue;
                }
                offset += bd.offsets[w.dyn_index];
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
        Buffer& b = buffers_[id];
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
        if (const auto it = buffers_.find(id); it != buffers_.end()) {
            it->second = Buffer{};
            it->second.whole = ++seq_;
        }
        groups_.erase(id);
        layouts_.erase(id);
        managed_.erase(id);
        return;
    }
    case GpuOpcode::WriteBuffer:
        if (len < sizeof(GpuWriteBufferPayload)) {
            invalidate_all();
            return;
        }
        if (const uint32_t data_len = rd32(p + offsetof(GpuWriteBufferPayload, data_len)); data_len != 0) {
            write(rd32(p), rd32(p + offsetof(GpuWriteBufferPayload, dst_offset)), data_len);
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
        Layout& l = layouts_[id];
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
        const auto lit = layouts_.find(layout_id);
        const Layout* l = lit != layouts_.end() ? &lit->second : nullptr;
        Group& g = groups_[id];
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
                g.writes.push_back({e.resource_id, e.offset, e.size, dyn});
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
        Bound& b = bound_[in_render_pass_ ? 1 : 0][index];
        b.group = rd32(p + offsetof(GpuSetBindGroup2Payload, bind_group_id));
        b.writes.clear();
        b.known = b.group == 0;
        if (const auto it = groups_.find(b.group); it != groups_.end()) {
            b.known = true;
            b.writes = it->second.writes;
        }
        const uint32_t count = rd32(p + offsetof(GpuSetBindGroup2Payload, dynamic_offset_count));
        b.offsets.clear();
        for (uint32_t i = 0; i < count && sizeof(GpuSetBindGroup2Payload) + (i + 1) * 4u <= len; ++i) {
            b.offsets.push_back(rd32(p + sizeof(GpuSetBindGroup2Payload) + i * 4u));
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
        b.known = false;
        b.writes.clear();
        return;
    }
    case GpuOpcode::CreatePipelineLayout:
        if (len >= sizeof(GpuCreatePipelineLayoutPayload)) {
            layout_groups_[rd32(p)] = rd32(p + offsetof(GpuCreatePipelineLayoutPayload, bind_group_layout_count));
        }
        return;
    case GpuOpcode::CreateRenderPipeline2:
    case GpuOpcode::CreateComputePipeline2: {
        const size_t lo = static_cast<GpuOpcode>(op) == GpuOpcode::CreateRenderPipeline2
                              ? offsetof(GpuCreateRenderPipeline2Payload, pipeline_layout_id)
                              : offsetof(GpuCreateComputePipeline2Payload, pipeline_layout_id);
        if (len >= lo + 4) {
            const auto it = layout_groups_.find(rd32(p + lo));
            if (it != layout_groups_.end()) {
                pipeline_groups_[rd32(p)] = it->second;
            } else {
                pipeline_groups_.erase(rd32(p));
            }
        }
        return;
    }
    case GpuOpcode::SetPipeline:
    case GpuOpcode::SetComputePipeline: {
        const bool render = static_cast<GpuOpcode>(op) == GpuOpcode::SetPipeline;
        uint32_t used = 8;
        if (len >= 4) {
            if (const auto it = pipeline_groups_.find(rd32(p)); it != pipeline_groups_.end()) {
                used = it->second;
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

bool SubmitState::skip(const Segment& seg, const Segments& all) {
    ++stats_.segments;
    stats_.copies += seg.copies;
    const auto slab = built_.find(seg.place.buffer_id);
    const Built* b = nullptr;
    if (slab != built_.end()) {
        if (const auto it = slab->second.find(seg.place.offset); it != slab->second.end()) {
            b = &it->second;
        }
    }
    if (b == nullptr || b->gen != seg.place.gen || b->size != seg.place.size) {
        ++stats_.miss_unbuilt;
        return false;
    }
    if (!tracker_.unchanged_since(seg.place.buffer_id, seg.place.offset, seg.place.size, b->seq)) {
        ++stats_.miss_slice;
        return false;
    }
    for (uint32_t i = 0; i < seg.src_count; ++i) {
        const SourceRange& s = all.sources[seg.src_begin + i];
        if (!tracker_.unchanged_since(s.buffer_id, s.offset, s.bytes, b->seq)) {
            ++stats_.miss_source;
            return false;
        }
    }
    ++stats_.skipped;
    const uint64_t age = tracker_.presents() - b->present;
    stats_.skipped_same_present += age == 0 ? 1u : 0u;
    stats_.skipped_prev_present += age == 1 ? 1u : 0u;
    stats_.skipped_copies += seg.copies;
    stats_.skipped_copy_bytes += seg.copy_bytes;
    stats_.skipped_stream_bytes += seg.end - seg.begin;
    return true;
}

void SubmitState::note_sent(const Segment& seg) {
    std::map<uint64_t, Built>& m = built_[seg.place.buffer_id];
    const uint64_t lo = seg.place.offset;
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
    m[lo] = Built{seg.place.size, seg.place.gen, tracker_.seq(), tracker_.presents()};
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
    char buf[1280];
    std::snprintf(
        buf, sizeof(buf),
        "[ro_pack_reuse] presents=%llu per_present: segments=%.0f copies=%.0f skipped=%.0f (same_present=%.0f "
        "prev_present=%.0f older=%.0f) skipped_copies=%.0f skipped_copy_mb=%.1f skipped_stream_kb=%.0f "
        "miss_unbuilt=%.0f miss_source=%.0f miss_slice=%.0f store: hits=%.0f inserts=%.0f reinserts=%.0f "
        "evictions=%.0f refused=%.0f distinct=%.0f distinct_mb=%.1f distinct_pow2_mb=%.1f slabs=%llu store_mb=%llu "
        "live_mb=%.1f entries=%llu new_layout_match=%.0f (copies=%.0f buffer=%.0f offset=%.0f one_copy=%.0f "
        "mb=%.1f changed_mb=%.1f)",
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
        per(store.layout_changed_bytes, q.layout_changed_bytes) / kMb);
    prev_presents_ = presents;
    prev_ = stats_;
    prev_store_ = store;
    return std::string(buf);
}

}  // namespace playgta6::gpu::ro_pack_reuse
