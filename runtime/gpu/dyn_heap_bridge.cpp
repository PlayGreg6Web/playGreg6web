#include "gpu/dyn_heap_bridge.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <unordered_set>

#include "gpu/descriptor_heap.h"
#include "gpu/device_generation.h"
#include "gpu/dyn_index_join.h"
#include "gpu/ro_pack_bridge.h"

namespace playgta6::gpu::dyn_heap {

namespace {

std::mutex g_options_mutex;
Options g_options{};
std::atomic<bool> g_enabled{false};

std::mutex g_report_mutex;
const DeviceState* g_report_state = nullptr;

constexpr uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

uint64_t guest_hash_chunk_bytes(uint64_t total_bytes) noexcept {
    return total_bytes <= kGuestSmallSpanBytes ? kGuestSmallHashChunkBytes : uint64_t{kWriteChunkBytes};
}

// Fast 64-bit word-at-a-time content hash for raw-VA guest memory coherency checks.
uint64_t hash_guest_chunk(const uint8_t* data, size_t len) noexcept {
    uint64_t h = 0x9e3779b97f4a7c15ull ^ (static_cast<uint64_t>(len) * 0xbf58476d1ce4e5b9ull);
    size_t i = 0;
    for (; i + 8u <= len; i += 8u) {
        uint64_t w = 0;
        std::memcpy(&w, data + i, sizeof(w));
        h ^= w + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
        h *= 0x94d049bb133111ebull;
    }
    if (i < len) {
        uint64_t tail = 0;
        std::memcpy(&tail, data + i, len - i);
        h ^= tail;
        h *= 0x94d049bb133111ebull;
    }
    h ^= h >> 30u;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27u;
    h *= 0x94d049bb133111ebull;
    h ^= h >> 31u;
    return h;
}

uint64_t meta_bytes_for(uint32_t heap_slots) {
    const uint64_t dwords = uint64_t{kHeaderDwords} + uint64_t{heap_slots} * kSlotDwords + uint64_t{kMaxRanges} * kRangeDwords;
    return align_up(dwords * 4u, 256u);
}

}  // namespace

void configure(const Options& options) {
    std::lock_guard lock(g_options_mutex);
    g_options = options;
    uint64_t requested = options.arena_bytes;
    if (requested == kDefaultArenaBytes) {
        if (const char* v = std::getenv("PG6_DYN_HEAP_ARENA_MB"); v != nullptr && *v != '\0' && v[0] != '-') {
            char* end = nullptr;
            const unsigned long long mb = std::strtoull(v, &end, 10);
            if (end != v && *end == '\0' && mb > 0ull) {
                requested = static_cast<uint64_t>(mb) << 20;
            }
        }
    }
    g_options.arena_bytes = std::clamp<uint64_t>(requested, kArenaAlign, kMaxArenaBytes);
    g_enabled.store(options.enabled, std::memory_order_release);
}

Options options() {
    std::lock_guard lock(g_options_mutex);
    return g_options;
}

bool enabled() { return g_enabled.load(std::memory_order_acquire); }

DeviceState::DeviceState(DeviceHooks hooks)
    : hooks_(std::move(hooks)),
      arena_(enabled() ? std::min(kMinArenaBytes, options().arena_bytes) : kArenaAlign),
      device_generation_(device_generation::current()) {
    std::lock_guard lock(g_report_mutex);
    g_report_state = this;
}

DeviceState::~DeviceState() {
    std::lock_guard lock(g_report_mutex);
    if (g_report_state == this) {
        g_report_state = nullptr;
    }
}

uint64_t DeviceState::next_serial() {
    std::lock_guard lock(mutex_);
    return ++serial_;
}

void DeviceState::ensure_buffers_locked(uint64_t meta_bytes_needed, CommandEncoder& encoder) {
    const auto create = [&](uint32_t usage, uint64_t bytes) {
        const uint32_t id = hooks_.allocate_id();
        hooks_.emit_device_object(id, encoder, [&](CommandEncoder& dst) { dst.create_buffer(id, usage, bytes); });
        return id;
    };
    if (buffers_.ctx == 0) {
        buffers_.ctx = create(GpuBufferUsage::Uniform | GpuBufferUsage::CopyDst, kCtxBytes);  // zero-filled
    }
    if (buffers_.arena == 0) {
        buffers_.arena_bytes = std::max<uint64_t>(arena_.arena_capacity(0), kArenaAlign);
        buffers_.arena = create(GpuBufferUsage::Storage | GpuBufferUsage::CopyDst, buffers_.arena_bytes);
    }
    if (buffers_.arena1 == 0) {
        buffers_.arena1_bytes = std::max<uint64_t>(arena_.arena_capacity(1), kArenaAlign);
        buffers_.arena1 = create(GpuBufferUsage::Storage | GpuBufferUsage::CopyDst, buffers_.arena1_bytes);
    }
    if (buffers_.arena2 == 0) {
        buffers_.arena2_bytes = std::max<uint64_t>(arena_.arena_capacity(2), kArenaAlign);
        buffers_.arena2 = create(GpuBufferUsage::Storage | GpuBufferUsage::CopyDst, buffers_.arena2_bytes);
    }
    if (buffers_.arena3 == 0) {
        buffers_.arena3_bytes = std::max<uint64_t>(arena_.arena_capacity(3), kArenaAlign);
        buffers_.arena3 = create(GpuBufferUsage::Storage | GpuBufferUsage::CopyDst, buffers_.arena3_bytes);
    }
    if (buffers_.meta == 0 || buffers_.meta_bytes < meta_bytes_needed) {
        if (buffers_.meta != 0) {
            hooks_.retire(buffers_.meta);
            ++counters_.meta_grows;
        }
        buffers_.meta_bytes = std::max(meta_bytes_needed, meta_bytes_for(0));
        buffers_.meta = create(GpuBufferUsage::Storage | GpuBufferUsage::CopyDst, buffers_.meta_bytes);
        words_.assign(words_.size(), 0u);  // a new buffer is zero: rewrite every non-zero word
        last_header_valid_ = false;
        last_ranges_words_.clear();
        ranges_dirty_ = true;
    }
}

void DeviceState::write_meta_locked(uint64_t byte_offset, const uint32_t* words, size_t count,
                                    CommandEncoder& encoder) {
    const size_t chunk = kWriteChunkBytes / 4u;
    for (size_t i = 0; i < count; i += chunk) {
        const size_t n = std::min(chunk, count - i);
        encoder.write_buffer(buffers_.meta, static_cast<uint32_t>(byte_offset + i * 4u), words + i,
                             static_cast<uint32_t>(n * 4u));
        ++counters_.meta_writes;
        counters_.meta_write_bytes += n * 4u;
    }
}

uint64_t DeviceState::trim_readable_guest_span_locked(uint64_t va, uint64_t bytes) const {
    if (!hooks_.read_guest || bytes < 4u) {
        return 0;
    }
    uint32_t probe = 0;
    if (!hooks_.read_guest(va, &probe, sizeof(probe))) {
        return 0;
    }
    if (hooks_.read_guest(va + bytes - 4u, &probe, sizeof(probe))) {
        return bytes;
    }
    constexpr uint64_t kPage = 4096u;
    uint64_t lo = 0;
    uint64_t hi = (bytes - 1u) / kPage;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo + 1u) / 2u;
        const uint64_t off = mid * kPage;
        if (off + 4u <= bytes && hooks_.read_guest(va + off, &probe, sizeof(probe))) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    const uint64_t page_end = ((va + lo * kPage) & ~(kPage - 1u)) + kPage;
    const uint64_t avail = page_end > va ? (page_end - va) : 0u;
    return std::min<uint64_t>(bytes, avail & ~uint64_t{3});
}

bool DeviceState::probe_guest_nonzero_locked(uint64_t va, uint64_t bytes) const {
    if (!hooks_.read_guest || va == 0 || bytes < 4u) {
        return false;
    }
    constexpr uint64_t kSampleBytes = 256u;
    uint8_t buf[kSampleBytes];
    if (bytes <= 4096u) {
        for (uint64_t off = 0; off < bytes; off += kSampleBytes) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kSampleBytes, bytes - off));
            if (!hooks_.read_guest(va + off, buf, n)) {
                continue;
            }
            for (size_t i = 0; i < n; ++i) {
                if (buf[i] != 0u) {
                    return true;
                }
            }
        }
        return false;
    }
    for (uint64_t s = 0; s < 8u; ++s) {
        const uint64_t raw_off = s == 7u ? (bytes > kSampleBytes ? bytes - kSampleBytes : 0u) : (bytes * s) / 8u;
        const uint64_t off = raw_off & ~uint64_t{3};
        if (off >= bytes) {
            continue;
        }
        const size_t n = static_cast<size_t>(std::min<uint64_t>(kSampleBytes, bytes - off));
        if (!hooks_.read_guest(va + off, buf, n)) {
            continue;
        }
        for (size_t i = 0; i < n; ++i) {
            if (buf[i] != 0u) {
                return true;
            }
        }
    }
    return false;
}

void DeviceState::read_guest_chunk_locked(uint64_t va, uint64_t valid_bytes, uint64_t off, uint64_t len,
                                          uint8_t* dst) const {
    constexpr uint64_t kPage = 4096u;
    const uint64_t copy_n = off < valid_bytes ? std::min<uint64_t>(len, valid_bytes - off) : 0u;
    const bool full_ok = copy_n == len && hooks_.read_guest(va + off, dst, static_cast<size_t>(len));
    if (!full_ok) {
        std::memset(dst, 0, static_cast<size_t>(len));
        for (uint64_t p = 0; p < copy_n; p += kPage) {
            const uint64_t pn = std::min<uint64_t>(kPage, copy_n - p);
            if (!hooks_.read_guest(va + off + p, dst + p, static_cast<size_t>(pn))) {
                std::memset(dst + p, 0, static_cast<size_t>(pn));
            }
        }
    }
}

void DeviceState::upload_guest_backed_copy_locked(const CopyOp& c, CommandEncoder& encoder) {
    if (!hooks_.read_guest || c.bytes == 0u) {
        return;
    }
    const auto it = guest_span_by_id_.find(c.resource_id);
    if (it == guest_span_by_id_.end()) {
        return;
    }
    const uint32_t dst_arena = buffers_.arena_id(c.arena_index);
    if (dst_arena == 0u) {
        return;
    }
    const uint64_t va = it->second.first + c.src_offset;
    const uint64_t valid_bytes =
        it->second.second > c.src_offset ? std::min<uint64_t>(c.bytes, it->second.second - c.src_offset) : 0u;
    const uint64_t full_copy_bytes = align_up(it->second.second, 4u);
    const bool record_hashes = (c.src_offset == 0u && c.bytes == full_copy_bytes);
    const uint64_t hash_chunk = guest_hash_chunk_bytes(full_copy_bytes);
    std::vector<uint64_t>* hashes = nullptr;
    if (record_hashes) {
        hashes = &guest_chunk_hashes_[c.resource_id];
        hashes->clear();
        hashes->reserve(static_cast<size_t>((c.bytes + hash_chunk - 1u) / hash_chunk));
    }
    if (raw_upload_scratch_.size() < kWriteChunkBytes) {
        raw_upload_scratch_.resize(kWriteChunkBytes);
    }
    for (uint64_t off = 0; off < c.bytes; off += kWriteChunkBytes) {
        const uint64_t n = std::min<uint64_t>(kWriteChunkBytes, c.bytes - off);
        read_guest_chunk_locked(va, valid_bytes, off, n, raw_upload_scratch_.data());
        if (hashes != nullptr) {
            for (uint64_t sub = 0; sub < n; sub += hash_chunk) {
                const uint64_t sub_n = std::min<uint64_t>(hash_chunk, n - sub);
                hashes->push_back(hash_guest_chunk(raw_upload_scratch_.data() + sub, static_cast<size_t>(sub_n)));
            }
        }
        encoder.write_buffer(dst_arena, static_cast<uint32_t>(c.arena_offset + off), raw_upload_scratch_.data(),
                             static_cast<uint32_t>(n));
    }
    ++counters_.raw_va_uploads;
    counters_.raw_va_upload_bytes += c.bytes;
}

void DeviceState::refresh_guest_backed_locked(uint64_t list_serial, CommandEncoder& encoder) {
    if (!hooks_.read_guest || guest_backed_ids_.empty()) {
        return;
    }
    std::vector<uint32_t> hot_or_small;
    std::vector<uint32_t> large;
    hot_or_small.reserve(guest_backed_ids_.size());
    for (const uint32_t id : guest_backed_ids_) {
        const auto up_it = guest_uploaded_list_.find(id);
        if (up_it != guest_uploaded_list_.end() && up_it->second == list_serial) {
            continue;  // freshly uploaded during this command list
        }
        uint64_t aoff = 0, abytes = 0;
        uint32_t aidx = 0;
        if (!arena_.find(id, &aoff, &abytes, &aidx)) {
            continue;
        }
        const auto sp_it = guest_span_by_id_.find(id);
        if (sp_it == guest_span_by_id_.end() || sp_it->second.second < 4u) {
            continue;
        }
        if (sp_it->second.second <= kGuestSmallSpanBytes || guest_hot_ids_.count(id) != 0u) {
            hot_or_small.push_back(id);
        } else {
            large.push_back(id);
        }
    }
    if (hot_or_small.empty() && large.empty()) {
        return;
    }
    std::sort(hot_or_small.begin(), hot_or_small.end());
    std::sort(large.begin(), large.end());
    if (raw_upload_scratch_.size() < kWriteChunkBytes) {
        raw_upload_scratch_.resize(kWriteChunkBytes);
    }
    uint64_t scanned_bytes = 0;
    auto check_span = [&](uint32_t id) {
        uint64_t aoff = 0, abytes = 0;
        uint32_t aidx = 0;
        if (!arena_.find(id, &aoff, &abytes, &aidx)) {
            return;
        }
        const uint32_t dst_arena = buffers_.arena_id(aidx);
        if (dst_arena == 0u) {
            return;
        }
        const auto sp_it = guest_span_by_id_.find(id);
        if (sp_it == guest_span_by_id_.end()) {
            return;
        }
        const uint64_t va = sp_it->second.first;
        const uint64_t valid_bytes = std::min(sp_it->second.second, abytes);
        const uint64_t copy_bytes = align_up(abytes, 4u);
        if (copy_bytes == 0u) {
            return;
        }
        const uint64_t chunk_sz = guest_hash_chunk_bytes(copy_bytes);
        const size_t num_chunks = static_cast<size_t>((copy_bytes + chunk_sz - 1u) / chunk_sz);
        auto& hashes = guest_chunk_hashes_[id];
        const bool had_hashes = (hashes.size() == num_chunks);
        if (!had_hashes) {
            hashes.assign(num_chunks, 0u);
        }
        bool any_changed = false;
        size_t chunk_idx = 0;
        for (uint64_t off = 0; off < copy_bytes; off += chunk_sz, ++chunk_idx) {
            const uint64_t n = std::min<uint64_t>(chunk_sz, copy_bytes - off);
            read_guest_chunk_locked(va, valid_bytes, off, n, raw_upload_scratch_.data());
            scanned_bytes += n;
            const uint64_t h = hash_guest_chunk(raw_upload_scratch_.data(), static_cast<size_t>(n));
            if (!had_hashes || hashes[chunk_idx] != h) {
                hashes[chunk_idx] = h;
                encoder.write_buffer(dst_arena, static_cast<uint32_t>(aoff + off), raw_upload_scratch_.data(),
                                     static_cast<uint32_t>(n));
                ++counters_.raw_va_uploads;
                counters_.raw_va_upload_bytes += n;
                ++counters_.raw_va_refreshes;
                counters_.raw_va_refresh_bytes += n;
                any_changed = true;
            }
        }
        if (any_changed && guest_hot_ids_.size() < 1024u) {
            guest_hot_ids_.insert(id);
        }
    };
    for (const uint32_t id : hot_or_small) {
        if (scanned_bytes >= kMaxGuestRefreshScanBytesPerList) {
            break;
        }
        check_span(id);
    }
    if (!large.empty()) {
        if (guest_refresh_large_cursor_ >= large.size()) {
            guest_refresh_large_cursor_ = 0u;
        }
        size_t checked_large = 0;
        while (checked_large < large.size() &&
               (checked_large == 0u || scanned_bytes < kMaxGuestRefreshScanBytesPerList)) {
            check_span(large[guest_refresh_large_cursor_]);
            guest_refresh_large_cursor_ = (guest_refresh_large_cursor_ + 1u) % large.size();
            ++checked_large;
        }
    }
}

void DeviceState::scan_heap_locked(const d3d12_state::DescriptorHeap* heap, const d3d12_state::DescriptorSlotSource* source,
                                   CommandEncoder& encoder) {
    const uint32_t slots = std::min(heap->capacity(), d3d12_state::kMaxDescriptorsPerHeap);
    snapshot_.clear();
    if (!source->snapshot(*heap, 0, slots, &snapshot_) || snapshot_.size() < size_t{slots} * kSlotBytes) {
        ++counters_.unreadable_heap;
        return;
    }
    ++counters_.heap_scans;
    heap_ = heap;
    heap_generation_ = heap->generation();
    if (slots != heap_slots_) {
        heap_slots_ = slots;
        ranges_dirty_ = true;  // the ranges follow the words
    }
    ensure_buffers_locked(meta_bytes_for(slots), encoder);
    const size_t count = size_t{slots} * kSlotDwords;
    fresh_words_.resize(count);
    if (count != 0) {
        std::memcpy(fresh_words_.data(), snapshot_.data(), count * 4u);
    }
    words_.resize(count, 0u);
    // Changed runs only; runs closer than 64 dwords are merged into one write.
    size_t i = 0;
    while (i < count) {
        if (fresh_words_[i] == words_[i]) {
            ++i;
            continue;
        }
        size_t end = i + 1, last_diff = i;
        while (end < count && end - last_diff <= 64) {
            if (fresh_words_[end] != words_[end]) {
                last_diff = end;
            }
            ++end;
        }
        write_meta_locked(uint64_t{kHeaderDwords + i} * 4u, fresh_words_.data() + i, last_diff + 1 - i, encoder);
        i = last_diff + 1;
    }
    words_.swap(fresh_words_);
    ScanStats stats{};
    std::vector<Resource> previous;
    previous.swap(candidates_);
    collect_heap_buffers(words_.data(), slots, hooks_.lookup, &candidates_, &stats,
                         hooks_.read_guest ? &raw_spans_scratch_ : nullptr);
    uint64_t raw_candidates = 0, raw_bytes = 0, raw_unreadable = 0;
    raw_va_top_bytes_.clear();
    if (hooks_.read_guest && !raw_spans_scratch_.empty()) {
        for (const RawSpan& sp : raw_spans_scratch_) {
            const uint64_t readable = trim_readable_guest_span_locked(sp.va, sp.bytes);
            if (readable < 4u) {
                ++raw_unreadable;
                continue;
            }
            auto id_it = raw_id_by_va_.find(sp.va);
            uint32_t id = 0;
            if (id_it == raw_id_by_va_.end()) {
                id = kRawResourceIdBit | (next_raw_id_++);
                raw_id_by_va_.emplace(sp.va, id);
            } else {
                id = id_it->second;
            }
            guest_span_by_id_[id] = {sp.va, readable};
            guest_backed_ids_.insert(id);
            candidates_.push_back(Resource{id, sp.va, readable, 0});
            if (last_write_.find(id) == last_write_.end()) {
                last_write_.emplace(id, ++serial_);
            }
            ++raw_candidates;
            raw_bytes += readable;
            raw_va_top_bytes_.push_back(readable);
        }
        std::sort(raw_va_top_bytes_.begin(), raw_va_top_bytes_.end(), std::greater<uint64_t>());
        if (raw_va_top_bytes_.size() > 8u) {
            raw_va_top_bytes_.resize(8u);
        }
    }
    counters_.heap_slots = slots;
    counters_.heap_buffers = stats.buffers;
    counters_.heap_unmapped = stats.unmapped;
    counters_.raw_va_candidates = raw_candidates;
    counters_.raw_va_bytes = raw_bytes;
    counters_.raw_va_unreadable = raw_unreadable;
    counters_.candidates = candidates_.size();
    candidate_ids_.clear();
    candidate_ids_.reserve(candidates_.size());
    for (const Resource& c : candidates_) {
        candidate_ids_.insert(c.id);
    }
    // Most rescans (any descriptor write bumps the generation) name the same buffers: reselecting
    // then only reshuffles an over-budget selection by recency and churns the arena.
    const auto same = [](const Resource& a, const Resource& b) {
        return a.id == b.id && a.va == b.va && a.bytes == b.bytes;
    };
    if (!std::equal(previous.begin(), previous.end(), candidates_.begin(), candidates_.end(), same)) {
        selection_dirty_ = true;
    }
}

void DeviceState::select_locked(CommandEncoder& encoder) {
    ++counters_.selections;
    const uint64_t budget = std::max(options().arena_bytes, kArenaAlign);
    const bool has_resident = arena_.stats().resident_resources != 0;
    struct Pick {
        const Resource* r;
        uint64_t written;
        bool keep;  // already resident or freshly GPU-written since last selection (total preorder key)
    };
    std::vector<Pick> res_picks;
    std::vector<Pick> raw_picks;
    res_picks.reserve(candidates_.size());
    uint64_t unwritten = 0, oversized = 0, over_budget = 0;
    unwritten_top_bytes_.clear();
    for (const Resource& c : candidates_) {
        auto it = last_write_.find(c.id);
        if (it == last_write_.end()) {
            if ((c.id & kRawResourceIdBit) == 0u && hooks_.read_guest && c.bytes >= 4u &&
                probed_unwritten_.insert(c.id).second && probe_guest_nonzero_locked(c.va, c.bytes)) {
                ++counters_.unwritten_nonzero_guest;
                counters_.unwritten_nonzero_bytes += c.bytes;
                it = last_write_.emplace(c.id, ++serial_).first;
                guest_span_by_id_[c.id] = {c.va, c.bytes};
                guest_backed_ids_.insert(c.id);
            } else {
                ++unwritten;  // nothing wrote it: it reads 0 resident or not
                unwritten_top_bytes_.push_back(c.bytes);
                continue;
            }
        }
        if (align_up(c.bytes, kArenaAlign) > std::min(budget / 2u, kMaxSingleArenaBytes)) {
            ++oversized;
            continue;
        }
        if ((c.id & kRawResourceIdBit) != 0u) {
            raw_picks.push_back(Pick{&c, it->second, has_resident && arena_.contains(c.id)});
        } else {
            bool keep = false;
            if (has_resident) {
                keep = arena_.contains(c.id);
                if (!keep) {
                    const auto git = gpu_write_.find(c.id);
                    keep = git != gpu_write_.end() && git->second > last_selection_serial_;
                }
            }
            res_picks.push_back(Pick{&c, it->second, keep});
        }
    }
    std::sort(unwritten_top_bytes_.begin(), unwritten_top_bytes_.end(), std::greater<uint64_t>());
    if (unwritten_top_bytes_.size() > 8u) {
        unwritten_top_bytes_.resize(8u);
    }
    // Registered ID3D12Resources are always selected first: when the arena is already populated,
    // keep resident buffers sticky (preventing eviction/re-copy churn across rescans) while letting
    // freshly GPU-written buffers compete by recency so active dynamic GPU outputs are never starved.
    std::stable_sort(res_picks.begin(), res_picks.end(), [](const Pick& a, const Pick& b) {
        if (a.keep != b.keep) {
            return a.keep;
        }
        return a.written > b.written;
    });
    std::stable_sort(raw_picks.begin(), raw_picks.end(), [](const Pick& a, const Pick& b) { return a.written > b.written; });
    // Keep already-resident raw-VA spans first (preventing churn/re-uploads across heap rescans),
    // then pack smallest new raw-VA spans first so one 16 MiB raw span does not crowd out hundreds
    // of small descriptor/cull/meshlet/instance/light tables.
    std::stable_sort(raw_picks.begin(), raw_picks.end(), [&](const Pick& a, const Pick& b) {
        const bool ra = arena_.contains(a.r->id);
        const bool rb = arena_.contains(b.r->id);
        if (ra != rb) {
            return ra;
        }
        return a.r->bytes < b.r->bytes;
    });
    std::vector<Resource> prev_wanted;
    prev_wanted.swap(wanted_);
    wanted_.reserve(prev_wanted.size());
    // Leave 12.5% free-list slack on large arenas so fragmentation does not cause arena_full skips.
    const uint64_t select_cap = budget >= (16ull << 20) ? (budget - budget / 8u) : budget;
    constexpr uint64_t kSmallBufferBytes = 4ull << 20;
    uint64_t total = 0;
    uint64_t over_budget_bytes = 0;
    uint64_t over_budget_small = 0;
    over_budget_top_bytes_.clear();
    std::vector<uint8_t> res_chosen(res_picks.size(), 0u);
    std::vector<uint8_t> raw_chosen(raw_picks.size(), 0u);
    // 4-phase selection on >= 64 MiB arenas so giant registered buffers never starve small raw-VA
    // tables (culling, meshlet descriptors, skinning/instance transforms, light lists):
    //   1) small registered buffers (<= 4 MiB) up to 1/2 of select_cap
    //   2) small raw-VA spans (<= 4 MiB) up to 1/3 of select_cap (combined small <= 3/4 of select_cap)
    //   3) remaining registered buffers (large scene/scratch buffers) up to select_cap
    //   4) remaining raw-VA spans up to select_cap
    if (budget >= (64ull << 20)) {
        const uint64_t res_small_cap = select_cap / 2u;
        for (size_t i = 0; i < res_picks.size(); ++i) {
            const uint64_t alloc = align_up(res_picks[i].r->bytes, kArenaAlign);
            if (alloc > kSmallBufferBytes || total + alloc > res_small_cap) {
                continue;
            }
            res_chosen[i] = 1u;
            total += alloc;
            wanted_.push_back(*res_picks[i].r);
        }
        const uint64_t raw_small_cap = select_cap / 3u;
        const uint64_t combined_small_cap = (select_cap * 3u) / 4u;
        uint64_t raw_small_total = 0;
        for (size_t i = 0; i < raw_picks.size(); ++i) {
            const uint64_t alloc = align_up(raw_picks[i].r->bytes, kArenaAlign);
            if (alloc > kSmallBufferBytes || raw_small_total + alloc > raw_small_cap ||
                total + alloc > combined_small_cap) {
                continue;
            }
            raw_chosen[i] = 1u;
            raw_small_total += alloc;
            total += alloc;
            wanted_.push_back(*raw_picks[i].r);
        }
    }
    auto select_remaining = [&](const std::vector<Pick>& tier, const std::vector<uint8_t>& chosen) {
        for (size_t i = 0; i < tier.size(); ++i) {
            if (chosen[i]) {
                continue;
            }
            const uint64_t alloc = align_up(tier[i].r->bytes, kArenaAlign);
            if (total + alloc > select_cap) {
                ++over_budget;
                over_budget_bytes += alloc;
                over_budget_top_bytes_.push_back(tier[i].r->bytes);
                if (alloc <= kSmallBufferBytes) {
                    ++over_budget_small;
                }
                continue;
            }
            total += alloc;
            wanted_.push_back(*tier[i].r);
        }
    };
    select_remaining(res_picks, res_chosen);
    select_remaining(raw_picks, raw_chosen);
    std::sort(over_budget_top_bytes_.begin(), over_budget_top_bytes_.end(), std::greater<uint64_t>());
    if (over_budget_top_bytes_.size() > 8u) {
        over_budget_top_bytes_.resize(8u);
    }
    selected_top_bytes_.clear();
    uint64_t raw_selected = 0, raw_selected_bytes = 0;
    for (const Resource& w : wanted_) {
        selected_top_bytes_.push_back(w.bytes);
        if ((w.id & kRawResourceIdBit) != 0u) {
            ++raw_selected;
            raw_selected_bytes += align_up(w.bytes, kArenaAlign);
        }
    }
    counters_.raw_va_selected = raw_selected;
    counters_.raw_va_selected_bytes = raw_selected_bytes;
    std::sort(selected_top_bytes_.begin(), selected_top_bytes_.end(), std::greater<uint64_t>());
    if (selected_top_bytes_.size() > 8u) {
        selected_top_bytes_.resize(8u);
    }
    // On large arenas (>= 64 MiB), place largest buffers first (e.g. 174 MiB scene buffer at
    // offset 0) so small tables pack cleanly into the remaining arena without fragmenting it.
    if (budget >= (64ull << 20)) {
        std::stable_sort(wanted_.begin(), wanted_.end(),
                         [](const Resource& a, const Resource& b) { return a.bytes > b.bytes; });
    }
    counters_.selected = wanted_.size();
    counters_.selected_bytes = total;
    counters_.unwritten = unwritten;
    counters_.oversized = oversized;
    counters_.over_budget = over_budget;
    counters_.over_budget_bytes = over_budget_bytes;
    counters_.over_budget_small = over_budget_small;
    const auto same_wanted = [](const Resource& a, const Resource& b) {
        return a.id == b.id && a.va == b.va && a.bytes == b.bytes;
    };
    const bool wanted_changed =
        !std::equal(prev_wanted.begin(), prev_wanted.end(), wanted_.begin(), wanted_.end(), same_wanted);
    selection_dirty_ = false;
    last_selection_serial_ = serial_;
    if (wanted_changed) {
        defragged_for_selection_ = false;
        selection_plan_pending_ = true;
        plan_dirty_ = true;
    }
    // Size the arena(s) to the selection (a quarter of slack for fragmentation).
    // Arena 0 grows in powers of two up to 512 MiB; above 512 MiB, arenas 1..3 grow in 128 MiB
    // steps (640 -> 768 -> ...) up to `budget` so moderate overflows stay compact.
    // When selection stays <= half capacity for kArenaShrinkIdleSelections consecutive selections,
    // shrink cleanly (retiring old buffers and re-placing live bindings) to reclaim idle VRAM.
    const uint64_t need = total + total / 4u;
    uint64_t want = kMinArenaBytes;
    while (want < need && want < std::min(budget, kMaxSingleArenaBytes)) {
        want <<= 1;
    }
    if (need > kMaxSingleArenaBytes && budget > kMaxSingleArenaBytes) {
        const uint64_t extra = align_up(need - kMaxSingleArenaBytes, 128ull << 20);
        want = std::min(kMaxSingleArenaBytes + extra, budget);
    }
    want = std::min(want, budget);
    const bool grow = want > arena_.capacity();
    bool shrink = false;
    if (!grow && arena_.capacity() > kMinArenaBytes && want <= arena_.capacity() / 2u) {
        if (++shrink_idle_selections_ >= kArenaShrinkIdleSelections) {
            shrink = true;
            shrink_idle_selections_ = 0;
        }
    } else {
        shrink_idle_selections_ = 0;
    }
    if (grow || shrink) {
        const uint64_t old_cap[kArenaCount] = {arena_.arena_capacity(0), arena_.arena_capacity(1),
                                               arena_.arena_capacity(2), arena_.arena_capacity(3)};
        arena_.resize(want);
        gpu_dirty_.clear();
        guest_chunk_hashes_.clear();
        guest_uploaded_list_.clear();
        guest_hot_ids_.clear();
        uint32_t* buf_ids[kArenaCount] = {&buffers_.arena, &buffers_.arena1, &buffers_.arena2, &buffers_.arena3};
        for (uint32_t i = 0; i < kArenaCount; ++i) {
            if (*buf_ids[i] != 0 && arena_.arena_capacity(i) != old_cap[i]) {
                hooks_.retire(*buf_ids[i]);
                *buf_ids[i] = 0;
            }
        }
        if (grow) {
            ++counters_.arena_grows;
        } else {
            ++counters_.arena_shrinks;
        }
        defragged_for_selection_ = false;
        selection_plan_pending_ = !wanted_.empty();
        plan_dirty_ = !wanted_.empty();
        ranges_dirty_ = true;
        ensure_buffers_locked(buffers_.meta_bytes, encoder);
        sync_mirror_locked();
    }
}

void DeviceState::write_header_and_ranges_locked(CommandEncoder& encoder) {
    uint32_t hdr[kHeaderDwords] = {};
    arena_.pack_header_and_ranges(heap_slots_, hdr, &ranges_scratch_);
    const uint32_t ranges_dw = hdr[kHdrRangesDw];
    if (hdr[kHdrRangeCount] > kMaxRanges) {
        hdr[kHdrRangeCount] = kMaxRanges;
        ranges_scratch_.resize(size_t{kMaxRanges} * kRangeDwords);
        ++counters_.ranges_truncated;
    }
    if (!last_header_valid_ || std::memcmp(last_header_, hdr, sizeof(hdr)) != 0) {
        write_meta_locked(0, hdr, kHeaderDwords, encoder);
        std::memcpy(last_header_, hdr, sizeof(hdr));
        last_header_valid_ = true;
    }
    const size_t count = ranges_scratch_.size();
    if (last_ranges_dw_ != ranges_dw) {
        last_ranges_words_.clear();
        last_ranges_dw_ = ranges_dw;
    }
    size_t i = 0;
    while (i < count) {
        if (i < last_ranges_words_.size() && ranges_scratch_[i] == last_ranges_words_[i]) {
            ++i;
            continue;
        }
        size_t end = i + 1, last_diff = i;
        while (end < count && end - last_diff <= 64) {
            if (end >= last_ranges_words_.size() || ranges_scratch_[end] != last_ranges_words_[end]) {
                last_diff = end;
            }
            ++end;
        }
        write_meta_locked(uint64_t{ranges_dw + i} * 4u, ranges_scratch_.data() + i, last_diff + 1 - i, encoder);
        i = last_diff + 1;
    }
    last_ranges_words_.assign(ranges_scratch_.begin(), ranges_scratch_.end());
    ranges_dirty_ = false;
}

void DeviceState::note_device_generation_locked() {
    const uint32_t gen = device_generation::current();
    if (gen == device_generation_) {
        return;
    }
    device_generation_ = gen;
    ++counters_.device_recoveries;
    arena_.reset();                     // resident copies point at zeroed bytes: copy them again
    gpu_dirty_.clear();
    guest_chunk_hashes_.clear();
    guest_uploaded_list_.clear();
    guest_hot_ids_.clear();
    guest_refresh_list_ = 0;
    sync_mirror_locked();               // drop stale arena offsets until resources are placed again
    words_.assign(words_.size(), 0u);   // the meta is zero (or stale): rewrite every non-zero word
    last_header_valid_ = false;
    last_ranges_words_.clear();
    heap_ = nullptr;                    // at the next rescan
    ranges_dirty_ = true;
    defragged_for_selection_ = false;
    selection_plan_pending_ = !wanted_.empty();
    plan_dirty_ = !wanted_.empty();     // re-place and re-copy the current selection even if unchanged
}

Bindings DeviceState::prepare(const d3d12_state::DescriptorHeap* heap, const d3d12_state::DescriptorSlotSource* source,
                              uint64_t list_serial, bool table_base, CommandEncoder& encoder,
                              std::vector<CopyOp>* copies) {
    std::lock_guard lock(mutex_);
    copies->clear();
    ++counters_.dispatches;
    note_device_generation_locked();
    ensure_buffers_locked(meta_bytes_for(heap_slots_), encoder);
    if (!enabled()) {
        ++counters_.dispatches_off;
        if (ranges_dirty_) {
            write_header_and_ranges_locked(encoder);
        }
        return buffers_;
    }
    if (table_base) {
        ++counters_.table_bases;
    }
    if (heap == nullptr || source == nullptr || !source->reads(*heap)) {
        ++counters_.no_heap;
    } else if (heap != heap_ || (heap->generation() != heap_generation_ && heap_scan_list_ != list_serial)) {
        heap_scan_list_ = list_serial;
        scan_heap_locked(heap, source, encoder);
    }
    drain_cpu_writes_locked();
    if (selection_dirty_ && selection_list_ != list_serial) {
        selection_list_ = list_serial;
        select_locked(encoder);
    } else if (shrink_idle_selections_ != 0u && selection_list_ != list_serial) {
        selection_list_ = list_serial;
        if (shrink_idle_selections_ + 1u >= kArenaShrinkIdleSelections) {
            select_locked(encoder);
        } else {
            ++shrink_idle_selections_;
        }
    }
    bool ranges_changed = false;
    if (plan_dirty_) {
        if (!selection_plan_pending_) {
            // Steady-state fast path: selection is already placed; sync only dirty GPU subranges.
            arena_.plan_dirty_only(gpu_write_, &gpu_dirty_, &plan_);
            ranges_changed = plan_.ranges_changed;
            plan_dirty_ = !gpu_dirty_.empty();
        } else {
            // Version = serial of the last compute write: a resident resource is copied again only
            // after one (CPU uploads are mirrored by note_cpu_write).
            for (Resource& w : wanted_) {
                const auto it = gpu_write_.find(w.id);
                w.version = it != gpu_write_.end() ? it->second : 0u;
            }
            const uint32_t max_new =
                ro_pack::copy_buffer_packet() ? kMaxPlacementsPerDispatchDma : kMaxPlacementsPerDispatch;
            const uint64_t max_new_bytes =
                ro_pack::copy_buffer_packet() ? kMaxPlacementBytesPerDispatchDma : kMaxPlacementBytesPerDispatch;
            arena_.plan(wanted_.data(), wanted_.size(), ++serial_, &plan_, max_new, max_new_bytes, &gpu_dirty_);
            // Targeted defragmentation if free-list fragmentation blocked a large selected buffer
            // even though the entire selection fits inside the arena capacity: evict tail entries
            // only so large front-of-arena buffers (e.g. 174 MiB scene buffer) are never wiped.
            if (plan_.skipped[static_cast<size_t>(Skip::ArenaFull)] != 0u && !defragged_for_selection_ &&
                counters_.selected_bytes <= arena_.capacity()) {
                defragged_for_selection_ = true;
                std::vector<CopyOp> prior_copies = std::move(plan_.copies);
                const bool tail_ok =
                    plan_.largest_arena_full_bytes != 0u && arena_.evict_tail_to_fit(plan_.largest_arena_full_bytes);
                if (tail_ok) {
                    ++counters_.tail_defrags;
                    prior_copies.erase(
                        std::remove_if(prior_copies.begin(), prior_copies.end(),
                                       [&](const CopyOp& c) {
                                           uint64_t off = 0, sz = 0;
                                           uint32_t aidx = 0;
                                           return !arena_.find(c.resource_id, &off, &sz, &aidx) ||
                                                  aidx != c.arena_index || c.arena_offset != off + c.src_offset;
                                       }),
                        prior_copies.end());
                } else {
                    ++counters_.full_resets;
                    prior_copies.clear();
                    arena_.reset();
                    gpu_dirty_.clear();
                }
                sync_mirror_locked();
                arena_.plan(wanted_.data(), wanted_.size(), ++serial_, &plan_, max_new, max_new_bytes, &gpu_dirty_);
                if (!prior_copies.empty()) {
                    prior_copies.insert(prior_copies.end(), plan_.copies.begin(), plan_.copies.end());
                    plan_.copies.swap(prior_copies);
                }
                ranges_dirty_ = true;
            }
            for (auto it = gpu_dirty_.begin(); it != gpu_dirty_.end();) {
                if (!arena_.contains(it->first)) {
                    it = gpu_dirty_.erase(it);
                } else {
                    ++it;
                }
            }
            ranges_changed = plan_.ranges_changed;
            const bool has_deferred = plan_.skipped[static_cast<size_t>(Skip::Deferred)] != 0;
            selection_plan_pending_ = has_deferred;
            plan_dirty_ = has_deferred || !gpu_dirty_.empty();
        }
        copies->clear();
        copies->reserve(plan_.copies.size());
        for (const CopyOp& c : plan_.copies) {
            if ((c.resource_id & kRawResourceIdBit) != 0u || guest_backed_ids_.count(c.resource_id) != 0u) {
                upload_guest_backed_copy_locked(c, encoder);
                guest_uploaded_list_[c.resource_id] = list_serial;
            } else {
                copies->push_back(c);
            }
        }
    }
    if (ranges_changed || ranges_dirty_) {
        write_header_and_ranges_locked(encoder);
        sync_mirror_locked();
    }
    if (hooks_.read_guest && !guest_backed_ids_.empty() && guest_refresh_list_ != list_serial) {
        guest_refresh_list_ = list_serial;
        refresh_guest_backed_locked(list_serial, encoder);
    }
    return buffers_;
}

void DeviceState::confirm_copies(std::vector<CopyOp>* copies) {
    std::lock_guard lock(mutex_);
    const auto gone = [&](const CopyOp& c) {
        uint64_t offset = 0, bytes = 0;
        uint32_t arena_idx = 0;
        if (!arena_.find(c.resource_id, &offset, &bytes, &arena_idx) || arena_idx != c.arena_index) {
            return true;
        }
        const uint64_t end = align_up(bytes, 4u);
        return c.src_offset > end || c.bytes > end - c.src_offset || c.arena_offset != offset + c.src_offset;
    };
    const size_t before = copies->size();
    copies->erase(std::remove_if(copies->begin(), copies->end(), gone), copies->end());
    counters_.copies_dropped += before - copies->size();
}

void DeviceState::note_gpu_write(uint32_t resource_id) {
    note_gpu_write_range(resource_id, 0u, std::numeric_limits<uint64_t>::max());
}

void DeviceState::note_gpu_write_range(uint32_t resource_id, uint64_t offset, uint64_t bytes) {
    std::lock_guard lock(mutex_);
    const uint64_t serial = ++serial_;
    const bool first_gpu_write = gpu_write_.insert_or_assign(resource_id, serial).second;
    guest_backed_ids_.erase(resource_id);
    guest_chunk_hashes_.erase(resource_id);
    guest_uploaded_list_.erase(resource_id);
    guest_hot_ids_.erase(resource_id);
    const bool first_write = last_write_.insert_or_assign(resource_id, serial).second;
    const bool is_candidate = candidate_ids_.count(resource_id) != 0u;
    const bool is_resident = arena_.contains(resource_id);
    if ((first_write || (first_gpu_write && !is_resident)) && is_candidate) {
        selection_dirty_ = true;  // newly written (or first GPU write on an over-budget) candidate
    }
    if (is_resident) {
        if (bytes == 0u || bytes == std::numeric_limits<uint64_t>::max()) {
            gpu_dirty_[resource_id].mark_full();
        } else {
            gpu_dirty_[resource_id].add(offset, bytes);
        }
        plan_dirty_ = true;
    }
    ++counters_.gpu_writes_noted;
}

void DeviceState::note_cpu_write(uint32_t resource_id, uint64_t offset, const void* data, uint64_t bytes,
                                 CommandEncoder& encoder) {
    // Only the leaf mirror lock: the uploaders call this with guest-memory locks held, and prepare
    // reads guest memory (heap words) and creates device objects under mutex_.
    std::lock_guard lock(mirror_mutex_);
    ++mirror_counts_.cpu_writes_noted;
    if (pending_written_.insert(resource_id).second) {
        pending_writes_.push_back(resource_id);
    }
    const auto it = mirror_resident_.find(resource_id);
    if (bytes == 0 || it == mirror_resident_.end()) {
        return;
    }
    const uint32_t dst_arena =
        it->second.arena_index < kArenaCount ? mirror_arenas_[it->second.arena_index] : 0u;
    if (dst_arena == 0) {
        return;
    }
    const uint64_t end = align_up(it->second.bytes, 4u);
    if (offset >= end) {
        return;
    }
    // The same bytes at the same place in the resource's arena range, in the same queue order as the
    // upload itself: the arena copy stays as current as the resource without a GPU copy.
    const uint64_t n = std::min(bytes, end - offset);
    encoder.write_buffer(dst_arena, static_cast<uint32_t>(it->second.arena_offset + offset), data,
                         static_cast<uint32_t>(n));
    ++mirror_counts_.mirror_writes;
    mirror_counts_.mirror_bytes += n;
}

void DeviceState::drain_cpu_writes_locked() {
    std::vector<uint32_t> ids;
    {
        std::lock_guard lock(mirror_mutex_);
        ids.swap(pending_writes_);
        pending_written_.clear();
    }
    for (const uint32_t id : ids) {
        probed_unwritten_.erase(id);
        guest_backed_ids_.erase(id);
        guest_chunk_hashes_.erase(id);
        guest_uploaded_list_.erase(id);
        guest_hot_ids_.erase(id);
        if (last_write_.insert_or_assign(id, ++serial_).second && candidate_ids_.count(id) != 0u) {
            selection_dirty_ = true;  // first write: a new candidate for the selection
        }
    }
}

void DeviceState::sync_mirror_locked() {
    std::lock_guard lock(mirror_mutex_);
    mirror_arenas_[0] = buffers_.arena;
    mirror_arenas_[1] = buffers_.arena1;
    mirror_arenas_[2] = buffers_.arena2;
    mirror_arenas_[3] = buffers_.arena3;
    mirror_resident_.clear();
    arena_.for_each_resident([&](uint32_t id, uint32_t arena_index, uint64_t arena_offset, uint64_t bytes) {
        mirror_resident_.emplace(id, MirrorRange{arena_offset, bytes, arena_index});
    });
}

void DeviceState::forget(std::span<const uint32_t> resource_ids) {
    std::lock_guard lock(mutex_);
    bool any = false, arena_changed = false;
    for (const uint32_t id : resource_ids) {
        gpu_write_.erase(id);
        gpu_dirty_.erase(id);
        candidate_ids_.erase(id);
        probed_unwritten_.erase(id);
        guest_backed_ids_.erase(id);
        guest_chunk_hashes_.erase(id);
        guest_uploaded_list_.erase(id);
        guest_hot_ids_.erase(id);
        guest_span_by_id_.erase(id);
        any |= last_write_.erase(id) != 0;
        if (arena_.contains(id)) {
            arena_.forget(id);
            ranges_dirty_ = true;
            arena_changed = true;
        }
    }
    if (arena_changed) {
        sync_mirror_locked();
        if (!candidates_.empty()) {
            selection_dirty_ = true;
        }
    }
    if (!any) {
        return;  // never written: never selected (candidates are refreshed by the next heap scan)
    }
    const std::unordered_set<uint32_t> gone(resource_ids.begin(), resource_ids.end());
    const auto dead = [&](const Resource& r) { return gone.count(r.id) != 0; };
    candidates_.erase(std::remove_if(candidates_.begin(), candidates_.end(), dead), candidates_.end());
    wanted_.erase(std::remove_if(wanted_.begin(), wanted_.end(), dead), wanted_.end());
    counters_.candidates = candidates_.size();
}

std::string DeviceState::report_json() const {
    std::lock_guard lock(mutex_);
    const Stats& s = arena_.stats();
    Counters c = counters_;
    {
        std::lock_guard mlock(mirror_mutex_);
        c.cpu_writes_noted = mirror_counts_.cpu_writes_noted;
        c.mirror_writes = mirror_counts_.mirror_writes;
        c.mirror_bytes = mirror_counts_.mirror_bytes;
    }
    std::ostringstream o;
    o << "{\"enabled\": " << (enabled() ? "true" : "false") << ", \"dispatches\": " << c.dispatches
      << ", \"dispatches_off\": " << c.dispatches_off << ", \"no_heap\": " << c.no_heap
      << ", \"unreadable_heap\": " << c.unreadable_heap << ", \"heap_scans\": " << c.heap_scans
      << ", \"heap_slots\": " << c.heap_slots << ", \"heap_buffers\": " << c.heap_buffers
      << ", \"heap_unmapped\": " << c.heap_unmapped << ", \"candidates\": " << c.candidates
      << ", \"arena_bytes\": " << arena_.capacity() << ", \"resident_resources\": " << s.resident_resources
      << ", \"resident_bytes\": " << s.resident_bytes << ", \"plans\": " << s.plans << ", \"copies\": " << s.copies
      << ", \"copy_bytes\": " << s.copy_bytes << ", \"subrange_copies\": " << s.subrange_copies
      << ", \"evictions\": " << s.evictions << ", \"skipped\": {";
    for (size_t i = 0; i < static_cast<size_t>(Skip::Count); ++i) {
        o << (i != 0 ? ", " : "") << '"' << skip_name(static_cast<Skip>(i)) << "\": " << s.skipped[i];
    }
    o << "}, \"meta_bytes\": " << buffers_.meta_bytes << ", \"meta_writes\": " << c.meta_writes
      << ", \"meta_write_bytes\": " << c.meta_write_bytes << ", \"meta_grows\": " << c.meta_grows
      << ", \"ranges_truncated\": " << c.ranges_truncated << ", \"gpu_writes_noted\": " << c.gpu_writes_noted
      << ", \"cpu_writes_noted\": " << c.cpu_writes_noted << ", \"selections\": " << c.selections
      << ", \"selected\": " << c.selected << ", \"selected_bytes\": " << c.selected_bytes
      << ", \"unwritten\": " << c.unwritten << ", \"oversized\": " << c.oversized
      << ", \"over_budget\": " << c.over_budget << ", \"over_budget_bytes\": " << c.over_budget_bytes
      << ", \"over_budget_small\": " << c.over_budget_small << ", \"arena_grows\": " << c.arena_grows
      << ", \"arena_shrinks\": " << c.arena_shrinks
      << ", \"tail_defrags\": " << c.tail_defrags << ", \"full_resets\": " << c.full_resets
      << ", \"mirror_writes\": " << c.mirror_writes << ", \"mirror_bytes\": " << c.mirror_bytes
      << ", \"copies_dropped\": " << c.copies_dropped << ", \"table_bases\": " << c.table_bases
      << ", \"device_recoveries\": " << c.device_recoveries
      << ", \"raw_va_candidates\": " << c.raw_va_candidates << ", \"raw_va_bytes\": " << c.raw_va_bytes
      << ", \"raw_va_unreadable\": " << c.raw_va_unreadable << ", \"raw_va_selected\": " << c.raw_va_selected
      << ", \"raw_va_selected_bytes\": " << c.raw_va_selected_bytes
      << ", \"raw_va_uploads\": " << c.raw_va_uploads << ", \"raw_va_upload_bytes\": " << c.raw_va_upload_bytes
      << ", \"raw_va_refreshes\": " << c.raw_va_refreshes << ", \"raw_va_refresh_bytes\": " << c.raw_va_refresh_bytes
      << ", \"unwritten_nonzero_guest\": " << c.unwritten_nonzero_guest
      << ", \"unwritten_nonzero_bytes\": " << c.unwritten_nonzero_bytes;
    auto write_sizes = [&](const char* key, const std::vector<uint64_t>& v) {
        o << ", \"" << key << "\": [";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i != 0) o << ", ";
            o << v[i];
        }
        o << "]";
    };
    write_sizes("selected_top_bytes", selected_top_bytes_);
    write_sizes("over_budget_top_bytes", over_budget_top_bytes_);
    write_sizes("unwritten_top_bytes", unwritten_top_bytes_);
    write_sizes("raw_va_top_bytes", raw_va_top_bytes_);
    o << "}";
    return o.str();
}

std::string report_json() {
    std::string out;
    {
        std::lock_guard lock(g_report_mutex);
        out = g_report_state != nullptr ? g_report_state->report_json()
              : enabled()                ? std::string("{\"enabled\": true, \"dispatches\": 0}")
                                         : std::string("{\"enabled\": false}");
    }
    // Texture / sampler index chains (gpu/dyn_index_join.h), the other half of the same ABI.
    out.insert(out.size() - 1, ", \"index_chain\": " + dyn_index::report_json());
    return out;
}

}  // namespace playgta6::gpu::dyn_heap
