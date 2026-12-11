#include "gpu/dyn_heap_bridge.h"

#include <algorithm>
#include <atomic>
#include <cstring>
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

uint64_t meta_bytes_for(uint32_t heap_slots) {
    const uint64_t dwords = uint64_t{kHeaderDwords} + uint64_t{heap_slots} * kSlotDwords + uint64_t{kMaxRanges} * kRangeDwords;
    return align_up(dwords * 4u, 256u);
}

}  // namespace

void configure(const Options& options) {
    std::lock_guard lock(g_options_mutex);
    g_options = options;
    g_options.arena_bytes = std::clamp<uint64_t>(options.arena_bytes, kArenaAlign, kMaxArenaBytes);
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
    if (buffers_.meta == 0 || buffers_.meta_bytes < meta_bytes_needed) {
        if (buffers_.meta != 0) {
            hooks_.retire(buffers_.meta);
            ++counters_.meta_grows;
        }
        buffers_.meta_bytes = std::max(meta_bytes_needed, meta_bytes_for(0));
        buffers_.meta = create(GpuBufferUsage::Storage | GpuBufferUsage::CopyDst, buffers_.meta_bytes);
        words_.assign(words_.size(), 0u);  // a new buffer is zero: rewrite every non-zero word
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
    std::vector<uint32_t> fresh(count);
    std::memcpy(fresh.data(), snapshot_.data(), count * 4u);
    words_.resize(count, 0u);
    // Changed runs only; runs closer than 64 dwords are merged into one write.
    size_t i = 0;
    while (i < count) {
        if (fresh[i] == words_[i]) {
            ++i;
            continue;
        }
        size_t end = i + 1, last_diff = i;
        while (end < count && end - last_diff <= 64) {
            if (fresh[end] != words_[end]) {
                last_diff = end;
            }
            ++end;
        }
        write_meta_locked(uint64_t{kHeaderDwords + i} * 4u, fresh.data() + i, last_diff + 1 - i, encoder);
        i = last_diff + 1;
    }
    words_.swap(fresh);
    ScanStats stats{};
    std::vector<Resource> previous;
    previous.swap(candidates_);
    collect_heap_buffers(words_.data(), slots, hooks_.lookup, &candidates_, &stats);
    counters_.heap_slots = slots;
    counters_.heap_buffers = stats.buffers;
    counters_.heap_unmapped = stats.unmapped;
    counters_.candidates = candidates_.size();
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
    struct Pick {
        const Resource* r;
        uint64_t written;
    };
    std::vector<Pick> picks;
    picks.reserve(candidates_.size());
    uint64_t unwritten = 0, oversized = 0, over_budget = 0;
    unwritten_top_bytes_.clear();
    for (const Resource& c : candidates_) {
        const auto it = last_write_.find(c.id);
        if (it == last_write_.end()) {
            ++unwritten;  // nothing wrote it: it reads 0 resident or not
            unwritten_top_bytes_.push_back(c.bytes);
            continue;
        }
        if (align_up(c.bytes, kArenaAlign) > std::min(budget / 2u, kMaxSingleArenaBytes)) {
            ++oversized;
            continue;
        }
        picks.push_back(Pick{&c, it->second});
    }
    std::sort(unwritten_top_bytes_.begin(), unwritten_top_bytes_.end(), std::greater<uint64_t>());
    if (unwritten_top_bytes_.size() > 8u) {
        unwritten_top_bytes_.resize(8u);
    }
    // Most recently written first (the per-frame inputs a cull reads); slot order breaks ties.
    std::stable_sort(picks.begin(), picks.end(), [](const Pick& a, const Pick& b) { return a.written > b.written; });
    wanted_.clear();
    // Leave 12.5% free-list slack on large arenas so fragmentation does not cause arena_full skips.
    const uint64_t select_cap = budget >= (16ull << 20) ? (budget - budget / 8u) : budget;
    // On large arenas (>= 64 MiB), reserve up to half of select_cap for small/medium tables
    // (<= 4 MiB: meshlet descriptors, instance/material/bone/light tables) first so a handful of
    // giant 64–182 MiB pools cannot starve hundreds of small buffers out of residency.
    constexpr uint64_t kSmallBufferBytes = 4ull << 20;
    uint64_t total = 0;
    uint64_t over_budget_bytes = 0;
    uint64_t over_budget_small = 0;
    std::vector<uint8_t> chosen(picks.size(), 0u);
    if (budget >= (64ull << 20)) {
        const uint64_t small_cap = select_cap / 2u;
        for (size_t i = 0; i < picks.size(); ++i) {
            const uint64_t alloc = align_up(picks[i].r->bytes, kArenaAlign);
            if (alloc > kSmallBufferBytes || total + alloc > small_cap) {
                continue;
            }
            chosen[i] = 1u;
            total += alloc;
            wanted_.push_back(*picks[i].r);
        }
    }
    over_budget_top_bytes_.clear();
    for (size_t i = 0; i < picks.size(); ++i) {
        if (chosen[i]) {
            continue;
        }
        const uint64_t alloc = align_up(picks[i].r->bytes, kArenaAlign);
        if (total + alloc > select_cap) {
            ++over_budget;
            over_budget_bytes += alloc;
            over_budget_top_bytes_.push_back(picks[i].r->bytes);
            if (alloc <= kSmallBufferBytes) {
                ++over_budget_small;
            }
            continue;
        }
        total += alloc;
        wanted_.push_back(*picks[i].r);
    }
    std::sort(over_budget_top_bytes_.begin(), over_budget_top_bytes_.end(), std::greater<uint64_t>());
    if (over_budget_top_bytes_.size() > 8u) {
        over_budget_top_bytes_.resize(8u);
    }
    selected_top_bytes_.clear();
    for (const Resource& w : wanted_) {
        selected_top_bytes_.push_back(w.bytes);
    }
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
    selection_dirty_ = false;
    defragged_for_selection_ = false;
    plan_dirty_ = true;
    // Size the arena(s) to the selection (a quarter of slack for fragmentation), never shrinking.
    // Arena 0 grows in powers of two up to 512 MiB; above 512 MiB, arena 1 grows in 256 MiB steps
    // (768 MiB -> 1024 MiB) so moderate overflows don't allocate an extra 256 MiB prematurely.
    const uint64_t need = total + total / 4u;
    uint64_t want = kMinArenaBytes;
    while (want < need && want < std::min(budget, kMaxSingleArenaBytes)) {
        want <<= 1;
    }
    if (need > kMaxSingleArenaBytes && budget > kMaxSingleArenaBytes) {
        const uint64_t extra = align_up(need - kMaxSingleArenaBytes, 256ull << 20);
        want = std::min(kMaxSingleArenaBytes + extra, budget);
    }
    want = std::min(want, budget);
    if (want > arena_.capacity()) {
        const uint64_t old_cap0 = arena_.arena_capacity(0);
        const uint64_t old_cap1 = arena_.arena_capacity(1);
        arena_.resize(want);
        if (buffers_.arena != 0 && arena_.arena_capacity(0) != old_cap0) {
            hooks_.retire(buffers_.arena);
            buffers_.arena = 0;
        }
        if (buffers_.arena1 != 0 && arena_.arena_capacity(1) != old_cap1) {
            hooks_.retire(buffers_.arena1);
            buffers_.arena1 = 0;
        }
        ++counters_.arena_grows;
        ranges_dirty_ = true;
        ensure_buffers_locked(buffers_.meta_bytes, encoder);
    }
}

void DeviceState::write_header_and_ranges_locked(CommandEncoder& encoder) {
    arena_.pack_meta(nullptr, heap_slots_, &meta_scratch_);
    uint32_t* m = meta_scratch_.data();
    const uint32_t ranges_dw = m[kHdrRangesDw];
    if (m[kHdrRangeCount] > kMaxRanges) {
        m[kHdrRangeCount] = kMaxRanges;
        ++counters_.ranges_truncated;
    }
    write_meta_locked(0, m, kHeaderDwords, encoder);
    const size_t range_words = size_t{m[kHdrRangeCount]} * kRangeDwords;
    if (range_words != 0) {
        write_meta_locked(uint64_t{ranges_dw} * 4u, m + ranges_dw, range_words, encoder);
    }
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
    sync_mirror_locked();               // drop stale arena offsets until resources are placed again
    words_.assign(words_.size(), 0u);  // the meta is zero (or stale): rewrite every non-zero word
    heap_ = nullptr;                    // at the next rescan
    ranges_dirty_ = true;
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
    }
    bool ranges_changed = false;
    if (plan_dirty_) {
        // Version = serial of the last compute write: a resident resource is copied again only after
        // one (CPU uploads are mirrored by note_cpu_write).
        for (Resource& w : wanted_) {
            const auto it = gpu_write_.find(w.id);
            w.version = it != gpu_write_.end() ? it->second : 0u;
        }
        const uint32_t max_new =
            ro_pack::copy_buffer_packet() ? kMaxPlacementsPerDispatchDma : kMaxPlacementsPerDispatch;
        const uint64_t max_new_bytes =
            ro_pack::copy_buffer_packet() ? kMaxPlacementBytesPerDispatchDma : kMaxPlacementBytesPerDispatch;
        arena_.plan(wanted_.data(), wanted_.size(), ++serial_, &plan_, max_new, max_new_bytes);
        // One-shot defragment if free-list fragmentation blocked a large selected buffer even
        // though the entire selection fits inside the arena capacity.
        if (plan_.skipped[static_cast<size_t>(Skip::ArenaFull)] != 0u && !defragged_for_selection_ &&
            counters_.selected_bytes <= arena_.capacity()) {
            defragged_for_selection_ = true;
            arena_.reset();
            sync_mirror_locked();
            arena_.plan(wanted_.data(), wanted_.size(), ++serial_, &plan_, max_new, max_new_bytes);
            ranges_dirty_ = true;
        }
        copies->assign(plan_.copies.begin(), plan_.copies.end());
        ranges_changed = plan_.ranges_changed;
        plan_dirty_ = plan_.skipped[static_cast<size_t>(Skip::Deferred)] != 0;
    }
    if (ranges_changed || ranges_dirty_) {
        write_header_and_ranges_locked(encoder);
        sync_mirror_locked();
    }
    return buffers_;
}

void DeviceState::confirm_copies(std::vector<CopyOp>* copies) {
    std::lock_guard lock(mutex_);
    const auto gone = [&](const CopyOp& c) {
        uint64_t offset = 0, bytes = 0;
        uint32_t arena_idx = 0;
        return !arena_.find(c.resource_id, &offset, &bytes, &arena_idx) || offset != c.arena_offset ||
               arena_idx != c.arena_index;
    };
    const size_t before = copies->size();
    copies->erase(std::remove_if(copies->begin(), copies->end(), gone), copies->end());
    counters_.copies_dropped += before - copies->size();
}

void DeviceState::note_gpu_write(uint32_t resource_id) {
    std::lock_guard lock(mutex_);
    const uint64_t serial = ++serial_;
    gpu_write_[resource_id] = serial;
    if (last_write_.insert_or_assign(resource_id, serial).second) {
        selection_dirty_ = true;  // first write: a new candidate for the selection
    }
    if (arena_.contains(resource_id)) {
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
        if (last_write_.insert_or_assign(id, ++serial_).second) {
            selection_dirty_ = true;  // first write: a new candidate for the selection
        }
    }
}

void DeviceState::sync_mirror_locked() {
    std::lock_guard lock(mirror_mutex_);
    mirror_arenas_[0] = buffers_.arena;
    mirror_arenas_[1] = buffers_.arena1;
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
        any |= last_write_.erase(id) != 0;
        if (arena_.contains(id)) {
            arena_.forget(id);
            ranges_dirty_ = true;
            arena_changed = true;
        }
    }
    if (arena_changed) {
        sync_mirror_locked();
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
      << ", \"copy_bytes\": " << s.copy_bytes << ", \"evictions\": " << s.evictions << ", \"skipped\": {";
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
      << ", \"mirror_writes\": " << c.mirror_writes << ", \"mirror_bytes\": " << c.mirror_bytes
      << ", \"copies_dropped\": " << c.copies_dropped << ", \"table_bases\": " << c.table_bases
      << ", \"device_recoveries\": " << c.device_recoveries;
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
