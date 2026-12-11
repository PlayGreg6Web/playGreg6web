// XMem CPU/GPU windows (O27). Design and evidence: xmem_windows.h.

#include "os/xmem_windows.h"

#include "os/guest_window.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>

namespace playgta6::os::xmem_windows {

namespace {

constexpr uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) / a * a;
}

PlacementPolicy default_policy() {
#if defined(__EMSCRIPTEN__)
    return PlacementPolicy::PhantomGpuWindows;
#else
    return PlacementPolicy::Arena;
#endif
}

// Sparse chunked GPU page table (#1077): 4096 x 64 KiB pages = 256 MiB GPU VA per 16 KiB chunk
// (4 B/page instead of ~48 B/node in unordered_map), freed immediately when a chunk empties.
constexpr uint64_t kGpuPageChunkShift = 28;  // 256 MiB
constexpr size_t kGpuPageChunkEntries = size_t{1} << (kGpuPageChunkShift - 16);
constexpr uint32_t kGpuPageUnmapped = UINT32_MAX;

struct GpuPageChunk {
    std::array<uint32_t, kGpuPageChunkEntries> pool_pages;
    std::array<uint8_t, kGpuPageChunkEntries> pool_ids;
    uint16_t mapped_count = 0;
    GpuPageChunk() {
        pool_pages.fill(kGpuPageUnmapped);
        pool_ids.fill(0);
    }
};

struct State {
    std::shared_mutex mutex;
    std::atomic<PlacementPolicy> policy{default_policy()};
    uint64_t next_phantom = kPhantomBase;
    std::map<uint64_t, uint64_t> phantom;  // base -> size
    std::map<uint64_t, Window> windows;    // base -> window
    std::vector<AliasPair> pairs;
    std::map<uint64_t, AliasListener> listeners;
    uint64_t next_listener = 1;
    std::vector<uint64_t> pool_bases{0};  // pool_id -> pool_va (0 = unknown/unset)
    std::map<uint64_t, std::unique_ptr<GpuPageChunk>> gpu_page_chunks;  // (gpu_va >> 28) -> chunk
    uint64_t gpu_mapped_pages = 0;
    uint64_t gpu_mapping_updates = 0;
    std::atomic<uint64_t> gpu_mapped_min_va{UINT64_MAX};
    std::atomic<uint64_t> gpu_mapped_max_va{0};
    std::atomic<uint64_t> gpu_mapping_gen{0};
    std::atomic<uint64_t> phys_write_gen{0};
    uint64_t gpu_mapping_kind_entries[4] = {};
    uint64_t gpu_mapping_repeated_single_runs = 0;
    uint64_t gpu_mapping_skipped_entries = 0;
    int64_t cpu_window_mapped = 0;
};

State& state() {
    static State s;
    return s;
}

bool window_containing_locked(const State& s, uint64_t va, uint64_t len, Window* out) {
    auto it = s.windows.upper_bound(va);
    if (it == s.windows.begin()) {
        return false;
    }
    --it;
    const Window& w = it->second;
    if (va - w.base >= w.size || len > w.size - (va - w.base)) {
        return false;
    }
    if (out != nullptr) {
        *out = w;
    }
    return true;
}

}  // namespace

bool classify(uint32_t allocation_type, uint32_t protect, uint64_t size, WindowKind* kind) {
    constexpr uint32_t kMemCommitBit = 0x1000u, kMemReserveBit = 0x2000u;
    if ((allocation_type & kMemReserveBit) == 0 || (allocation_type & kMemCommitBit) != 0 ||
        (allocation_type & kMemPhysical) == 0 || size < kMinWindowBytes) {
        return false;
    }
    if (kind != nullptr) {
        *kind = (protect & 0xFFu) == 0x01u ? WindowKind::Gpu : WindowKind::Cpu;  // PAGE_NOACCESS
    }
    return true;
}

PlacementPolicy policy() {
    return state().policy.load(std::memory_order_acquire);
}

void set_policy(PlacementPolicy policy) {
    state().policy.store(policy, std::memory_order_release);
}

bool place_phantom(WindowKind kind) {
    const PlacementPolicy p = policy();
    return kind == WindowKind::Gpu &&
           (p == PlacementPolicy::PhantomGpuWindows || p == PlacementPolicy::PhantomGpuTranslatedCpu);
}

bool place_translated(WindowKind kind) {
    return kind == WindowKind::Cpu && policy() == PlacementPolicy::PhantomGpuTranslatedCpu;
}

uint64_t reserve_phantom(uint64_t size) {
    if (size == 0) {
        return 0;
    }
    State& s = state();
    std::unique_lock<std::shared_mutex> lock(s.mutex);
    const uint64_t bytes = align_up(size, kWindowPageSize);
    if (bytes > kPhantomLimit - s.next_phantom) {
        return 0;
    }
    const uint64_t base = s.next_phantom;
    s.next_phantom += bytes;
    s.phantom.emplace(base, bytes);
    return base;
}

bool is_phantom(uint64_t va, uint64_t len) {
    if (va < kPhantomBase || va >= kPhantomLimit) {
        return false;
    }
    State& s = state();
    std::shared_lock<std::shared_mutex> lock(s.mutex);
    auto it = s.phantom.upper_bound(va);
    if (it == s.phantom.begin()) {
        return false;
    }
    --it;
    return va - it->first < it->second && len <= it->second - (va - it->first);
}

void note_window(const Window& window) {
    std::vector<AliasListener> to_call;
    AliasPair pair{};
    bool paired = false;
    {
        State& s = state();
        std::unique_lock<std::shared_mutex> lock(s.mutex);
        s.windows[window.base] = window;
        // Pair with an unpaired window of the other kind and the same size (the most recent one).
        for (auto it = s.windows.rbegin(); it != s.windows.rend(); ++it) {
            const Window& other = it->second;
            if (other.base == window.base || other.kind == window.kind || other.size != window.size) {
                continue;
            }
            const bool taken = std::any_of(s.pairs.begin(), s.pairs.end(), [&](const AliasPair& p) {
                return p.cpu_base == other.base || p.gpu_base == other.base;
            });
            if (taken) {
                continue;
            }
            pair.cpu_base = window.kind == WindowKind::Cpu ? window.base : other.base;
            pair.gpu_base = window.kind == WindowKind::Gpu ? window.base : other.base;
            pair.size = window.size;
            s.pairs.push_back(pair);
            paired = true;
            break;
        }
        if (paired) {
            for (const auto& [id, fn] : s.listeners) {
                to_call.push_back(fn);
            }
        }
    }
    for (const AliasListener& fn : to_call) {
        fn(pair);
    }
}

bool forget_window(uint64_t base) {
    State& s = state();
    std::unique_lock<std::shared_mutex> lock(s.mutex);
    auto it = s.windows.find(base);
    if (it == s.windows.end()) {
        return false;
    }
    if (it->second.kind == WindowKind::Gpu) {
        const uint64_t lo = it->second.base, hi = it->second.base + it->second.size;
        const uint64_t first_key = lo >> kGpuPageChunkShift;
        const uint64_t last_key = hi > lo ? ((hi - 1) >> kGpuPageChunkShift) : first_key;
        for (auto c = s.gpu_page_chunks.lower_bound(first_key);
             c != s.gpu_page_chunks.end() && c->first <= last_key;) {
            const uint64_t chunk_base = c->first << kGpuPageChunkShift;
            const uint64_t chunk_end = chunk_base + (uint64_t{1} << kGpuPageChunkShift);
            if (chunk_base >= lo && chunk_end <= hi) {
                s.gpu_mapped_pages -= c->second->mapped_count;
                c = s.gpu_page_chunks.erase(c);
                continue;
            }
            const uint64_t ov_lo = std::max(lo, chunk_base);
            const uint64_t ov_hi = std::min(hi, chunk_end);
            const size_t i_lo = static_cast<size_t>((ov_lo - chunk_base) >> 16);
            const size_t i_hi = static_cast<size_t>((ov_hi - chunk_base) >> 16);
            GpuPageChunk& chunk = *c->second;
            for (size_t i = i_lo; i < i_hi; ++i) {
                if (chunk.pool_pages[i] != kGpuPageUnmapped) {
                    chunk.pool_pages[i] = kGpuPageUnmapped;
                    --chunk.mapped_count;
                    --s.gpu_mapped_pages;
                }
            }
            c = chunk.mapped_count == 0 ? s.gpu_page_chunks.erase(c) : std::next(c);
        }
    }
    s.pairs.erase(std::remove_if(s.pairs.begin(), s.pairs.end(),
                                 [&](const AliasPair& p) { return p.cpu_base == base || p.gpu_base == base; }),
                  s.pairs.end());
    s.phantom.erase(base);
    s.windows.erase(it);
    return true;
}

std::vector<Window> windows() {
    State& s = state();
    std::shared_lock<std::shared_mutex> lock(s.mutex);
    std::vector<Window> out;
    for (const auto& [base, w] : s.windows) {
        out.push_back(w);
    }
    return out;
}

std::vector<AliasPair> alias_pairs() {
    State& s = state();
    std::shared_lock<std::shared_mutex> lock(s.mutex);
    return s.pairs;
}

bool find_window(uint64_t va, uint64_t len, Window* out) {
    State& s = state();
    std::shared_lock<std::shared_mutex> lock(s.mutex);
    return window_containing_locked(s, va, len, out);
}

uint64_t add_alias_listener(AliasListener listener) {
    std::vector<AliasPair> existing;
    uint64_t id = 0;
    {
        State& s = state();
        std::unique_lock<std::shared_mutex> lock(s.mutex);
        id = s.next_listener++;
        s.listeners.emplace(id, listener);
        existing = s.pairs;
    }
    for (const AliasPair& p : existing) {
        listener(p);
    }
    return id;
}

void remove_alias_listener(uint64_t id) {
    State& s = state();
    std::unique_lock<std::shared_mutex> lock(s.mutex);
    s.listeners.erase(id);
}

PageMappingResult apply_gpu_page_mappings(std::span<const PageMappingRange> ranges, uint64_t pool_va, uint64_t pool_pages) {
    PageMappingResult r;
    std::vector<std::pair<uint64_t, uint64_t>> dirty_cpu_ranges;
    {
        State& s = state();
        std::unique_lock<std::shared_mutex> lock(s.mutex);
        ++s.gpu_mapping_updates;
        uint8_t pool_id = 0;
        if (pool_va != 0) {
            for (size_t i = 1; i < s.pool_bases.size(); ++i) {
                if (s.pool_bases[i] == pool_va) {
                    pool_id = static_cast<uint8_t>(i);
                    break;
                }
            }
            if (pool_id == 0 && s.pool_bases.size() < 256u) {
                pool_id = static_cast<uint8_t>(s.pool_bases.size());
                s.pool_bases.push_back(pool_va);
            }
        }
        Window cached_win{};
        bool has_cached_win = false;
        AliasPair cached_pair{};
        bool has_cached_pair = false;
        uint64_t cached_chunk_key = ~uint64_t{0};
        GpuPageChunk* cached_chunk = nullptr;
        auto note_dirty_gpu_page = [&](uint64_t page_va) {
            if (!has_cached_pair || page_va < cached_pair.gpu_base ||
                page_va - cached_pair.gpu_base > cached_pair.size - kWindowPageSize) {
                has_cached_pair = false;
                for (const AliasPair& p : s.pairs) {
                    if (page_va >= p.gpu_base && page_va - p.gpu_base <= p.size - kWindowPageSize) {
                        cached_pair = p;
                        has_cached_pair = true;
                        break;
                    }
                }
            }
            if (!has_cached_pair) {
                return;
            }
            const uint64_t cpu_va = cached_pair.cpu_base + (page_va - cached_pair.gpu_base);
            if (!dirty_cpu_ranges.empty() &&
                dirty_cpu_ranges.back().first + dirty_cpu_ranges.back().second == cpu_va) {
                dirty_cpu_ranges.back().second += kWindowPageSize;
            } else {
                dirty_cpu_ranges.emplace_back(cpu_va, kWindowPageSize);
            }
        };
        for (const PageMappingRange& range : ranges) {
            uint64_t page_va = range.gpu_va & ~(kWindowPageSize - 1);
            for (const PageMappingEntry& e : range.entries) {
                if (e.kind > kKeep) {
                    ++r.skipped_entries;
                    continue;
                }
                ++r.kind_entries[e.kind];
                if (e.kind == kMapSinglePage && e.count > 1) {
                    ++r.repeated_single_runs;
                }
                if (e.kind == kKeep) {
                    page_va += uint64_t{e.count} * kWindowPageSize;
                    r.kept_pages += e.count;
                    continue;
                }
                for (uint32_t i = 0; i < e.count; ++i, page_va += kWindowPageSize) {
                    if (!has_cached_win || page_va < cached_win.base ||
                        page_va - cached_win.base > cached_win.size - kWindowPageSize) {
                        has_cached_win = window_containing_locked(s, page_va, kWindowPageSize, &cached_win) &&
                                         cached_win.kind == WindowKind::Gpu;
                    }
                    if (!has_cached_win) {
                        ++r.outside_window;
                        continue;
                    }
                    const uint64_t chunk_key = page_va >> kGpuPageChunkShift;
                    const size_t entry_idx = static_cast<size_t>((page_va >> 16) & (kGpuPageChunkEntries - 1));
                    if (e.kind == kUnmap) {
                        if (chunk_key != cached_chunk_key) {
                            cached_chunk_key = chunk_key;
                            auto cit = s.gpu_page_chunks.find(chunk_key);
                            cached_chunk = cit != s.gpu_page_chunks.end() ? cit->second.get() : nullptr;
                        }
                        if (cached_chunk != nullptr && cached_chunk->pool_pages[entry_idx] != kGpuPageUnmapped) {
                            cached_chunk->pool_pages[entry_idx] = kGpuPageUnmapped;
                            cached_chunk->pool_ids[entry_idx] = 0;
                            --cached_chunk->mapped_count;
                            --s.gpu_mapped_pages;
                            if (cached_chunk->mapped_count == 0) {
                                s.gpu_page_chunks.erase(chunk_key);
                                cached_chunk = nullptr;
                            }
                            note_dirty_gpu_page(page_va);
                        }
                        ++r.unmapped_pages;
                        continue;
                    }
                    const uint64_t pool_page = uint64_t{e.pool_page} + (e.kind == kMapConsecutive ? i : 0u);
                    if ((pool_pages != 0 && pool_page >= pool_pages) || pool_page >= kGpuPageUnmapped) {
                        ++r.outside_window;
                        continue;
                    }
                    if (chunk_key != cached_chunk_key || cached_chunk == nullptr) {
                        cached_chunk_key = chunk_key;
                        auto& slot = s.gpu_page_chunks[chunk_key];
                        if (!slot) {
                            slot = std::make_unique<GpuPageChunk>();
                        }
                        cached_chunk = slot.get();
                    }
                    if (cached_chunk->pool_pages[entry_idx] == kGpuPageUnmapped) {
                        ++cached_chunk->mapped_count;
                        ++s.gpu_mapped_pages;
                    }
                    cached_chunk->pool_pages[entry_idx] = static_cast<uint32_t>(pool_page);
                    cached_chunk->pool_ids[entry_idx] = pool_id;
                    const uint64_t page_end = page_va + kWindowPageSize;
                    if (page_va < s.gpu_mapped_min_va.load(std::memory_order_relaxed)) {
                        s.gpu_mapped_min_va.store(page_va, std::memory_order_release);
                    }
                    if (page_end > s.gpu_mapped_max_va.load(std::memory_order_relaxed)) {
                        s.gpu_mapped_max_va.store(page_end, std::memory_order_release);
                    }
                    ++r.mapped_pages;
                    note_dirty_gpu_page(page_va);
                }
            }
        }
        for (int k = 0; k < 4; ++k) {
            s.gpu_mapping_kind_entries[k] += r.kind_entries[k];
        }
        s.gpu_mapping_repeated_single_runs += r.repeated_single_runs;
        s.gpu_mapping_skipped_entries += r.skipped_entries;
        if (r.mapped_pages != 0 || !dirty_cpu_ranges.empty()) {
            s.gpu_mapping_gen.fetch_add(1, std::memory_order_release);
        }
    }
    // Notify the translated CPU window write-mark table outside s.mutex so streamed textures
    // backed by these GPU tiles immediately detect newly mapped pages on their next bind (#2419).
    for (const auto& [cpu_va, bytes] : dirty_cpu_ranges) {
        os::guest_window::mark_written(cpu_va, static_cast<size_t>(bytes));
    }
    return r;
}

uint64_t gpu_mapping_generation() {
    return state().gpu_mapping_gen.load(std::memory_order_acquire);
}

void note_physical_page_write() {
    state().phys_write_gen.fetch_add(1, std::memory_order_release);
}

uint64_t physical_page_write_generation() {
    return state().phys_write_gen.load(std::memory_order_acquire);
}

int64_t gpu_page_pool_index(uint64_t gpu_va) {
    State& s = state();
    std::shared_lock<std::shared_mutex> lock(s.mutex);
    const uint64_t page_va = gpu_va & ~(kWindowPageSize - 1);
    auto cit = s.gpu_page_chunks.find(page_va >> kGpuPageChunkShift);
    if (cit == s.gpu_page_chunks.end()) {
        return -1;
    }
    const uint32_t idx = cit->second->pool_pages[static_cast<size_t>((page_va >> 16) & (kGpuPageChunkEntries - 1))];
    return idx == kGpuPageUnmapped ? -1 : static_cast<int64_t>(idx);
}

bool lookup_gpu_page(uint64_t gpu_va, GpuPageMapping* out) {
    State& s = state();
    std::shared_lock<std::shared_mutex> lock(s.mutex);
    const uint64_t page_va = gpu_va & ~(kWindowPageSize - 1);
    auto cit = s.gpu_page_chunks.find(page_va >> kGpuPageChunkShift);
    if (cit == s.gpu_page_chunks.end()) {
        return false;
    }
    const size_t entry_idx = static_cast<size_t>((page_va >> 16) & (kGpuPageChunkEntries - 1));
    const uint32_t pool_page = cit->second->pool_pages[entry_idx];
    if (pool_page == kGpuPageUnmapped) {
        return false;
    }
    const uint8_t pool_id = cit->second->pool_ids[entry_idx];
    if (out != nullptr) {
        out->pool_va = pool_id < s.pool_bases.size() ? s.pool_bases[pool_id] : 0;
        out->pool_page = pool_page;
    }
    return true;
}

uint64_t gpu_page_backing_va(uint64_t gpu_va) {
    GpuPageMapping m{};
    if (!lookup_gpu_page(gpu_va, &m) || m.pool_va == 0) {
        return 0;
    }
    return m.pool_va + uint64_t{m.pool_page} * kWindowPageSize;
}

bool has_gpu_page_mappings_in_range(uint64_t gpu_va, uint64_t len) {
    if (gpu_va == 0 || len == 0) {
        return false;
    }
    State& s = state();
    const uint64_t end_va = len > UINT64_MAX - gpu_va ? UINT64_MAX : gpu_va + len;
    const uint64_t min_va = s.gpu_mapped_min_va.load(std::memory_order_acquire);
    const uint64_t max_va = s.gpu_mapped_max_va.load(std::memory_order_acquire);
    if (min_va >= max_va || end_va <= min_va || gpu_va >= max_va) {
        return false;
    }
    std::shared_lock<std::shared_mutex> lock(s.mutex);
    if (s.gpu_mapped_pages == 0) {
        return false;
    }
    const uint64_t first_page = gpu_va & ~(kWindowPageSize - 1);
    const uint64_t last_page = (end_va - 1u) & ~(kWindowPageSize - 1);
    const uint64_t first_chunk = first_page >> kGpuPageChunkShift;
    const uint64_t last_chunk = last_page >> kGpuPageChunkShift;
    for (uint64_t ck = first_chunk; ck <= last_chunk; ++ck) {
        auto cit = s.gpu_page_chunks.find(ck);
        if (cit == s.gpu_page_chunks.end()) {
            continue;
        }
        const uint64_t chunk_base = ck << kGpuPageChunkShift;
        const uint64_t start_p = std::max(first_page, chunk_base);
        const uint64_t stop_p = std::min(last_page, chunk_base + (uint64_t{kGpuPageChunkEntries - 1} << 16));
        const size_t i0 = static_cast<size_t>((start_p >> 16) & (kGpuPageChunkEntries - 1));
        const size_t i1 = static_cast<size_t>((stop_p >> 16) & (kGpuPageChunkEntries - 1));
        const auto& pages = cit->second->pool_pages;
        const auto& ids = cit->second->pool_ids;
        for (size_t i = i0; i <= i1; ++i) {
            if (pages[i] != kGpuPageUnmapped && ids[i] != 0) {
                return true;
            }
        }
    }
    return false;
}

void note_cpu_window_mapping(int64_t delta_bytes) {
    State& s = state();
    std::unique_lock<std::shared_mutex> lock(s.mutex);
    s.cpu_window_mapped += delta_bytes;
}

Accounting accounting() {
    State& s = state();
    std::shared_lock<std::shared_mutex> lock(s.mutex);
    Accounting a;
    for (const auto& [base, w] : s.windows) {
        if (w.kind == WindowKind::Cpu) {
            ++a.cpu_windows;
            a.cpu_window_reserved += w.size;
        } else {
            ++a.gpu_windows;
            a.gpu_window_reserved += w.size;
        }
    }
    for (const auto& [base, size] : s.phantom) {
        a.phantom_reserved += size;
    }
    a.alias_pairs = s.pairs.size();
    a.cpu_window_mapped = s.cpu_window_mapped > 0 ? static_cast<uint64_t>(s.cpu_window_mapped) : 0;
    a.gpu_window_mapped = s.gpu_mapped_pages * kWindowPageSize;
    a.gpu_mapping_updates = s.gpu_mapping_updates;
    for (int k = 0; k < 4; ++k) {
        a.gpu_mapping_kind_entries[k] = s.gpu_mapping_kind_entries[k];
    }
    a.gpu_mapping_repeated_single_runs = s.gpu_mapping_repeated_single_runs;
    a.gpu_mapping_skipped_entries = s.gpu_mapping_skipped_entries;
    return a;
}

std::string describe() {
    const Accounting a = accounting();
    char b[320];
    std::snprintf(b, sizeof(b),
                  "xmem windows: %" PRIu64 " CPU (%" PRIu64 " MiB reserved, %" PRIu64 " MiB mapped), %" PRIu64
                  " GPU (%" PRIu64 " MiB reserved, %" PRIu64 " MiB mapped), %" PRIu64 " alias pairs, %" PRIu64
                  " MiB phantom",
                  a.cpu_windows, a.cpu_window_reserved >> 20, a.cpu_window_mapped >> 20, a.gpu_windows,
                  a.gpu_window_reserved >> 20, a.gpu_window_mapped >> 20, a.alias_pairs, a.phantom_reserved >> 20);
    return b;
}

FitResult plan_fit(std::span<const PlannedReservation> sequence, uint64_t pool_bytes, uint64_t fixed_bytes,
                   PlacementPolicy policy) {
    FitResult r;
    uint64_t used = fixed_bytes;
    for (size_t i = 0; i < sequence.size(); ++i) {
        const PlannedReservation& q = sequence[i];
        const uint64_t bytes = align_up(q.size, kWindowPageSize);
        WindowKind kind{};
        const bool is_window = classify(q.allocation_type, q.protect, q.size, &kind);
        if (is_window && kind == WindowKind::Gpu &&
            (policy == PlacementPolicy::PhantomGpuWindows || policy == PlacementPolicy::PhantomGpuTranslatedCpu)) {
            r.phantom_bytes += bytes;
            continue;
        }
        if (is_window && kind == WindowKind::Cpu && policy == PlacementPolicy::PhantomGpuTranslatedCpu &&
            r.translated_bytes == 0) {
            r.translated_bytes += bytes;  // one translated window; it takes no pool address space
            continue;
        }
        if (used > pool_bytes || bytes > pool_bytes - used) {
            if (r.first_failure == SIZE_MAX) {
                r.first_failure = i;
            }
            continue;
        }
        used += bytes;
        r.identity_bytes += bytes;
    }
    r.fits = r.first_failure == SIZE_MAX;
    return r;
}

void reset_for_testing() {
    State& s = state();
    std::unique_lock<std::shared_mutex> lock(s.mutex);
    s.policy.store(default_policy(), std::memory_order_release);
    s.next_phantom = kPhantomBase;
    s.phantom.clear();
    s.windows.clear();
    s.pairs.clear();
    s.listeners.clear();
    s.pool_bases.assign(1, 0);
    s.gpu_page_chunks.clear();
    s.gpu_mapped_pages = 0;
    s.gpu_mapping_updates = 0;
    s.gpu_mapped_min_va.store(UINT64_MAX, std::memory_order_release);
    s.gpu_mapped_max_va.store(0, std::memory_order_release);
    s.gpu_mapping_gen.store(0, std::memory_order_release);
    s.phys_write_gen.store(0, std::memory_order_release);
    for (uint64_t& n : s.gpu_mapping_kind_entries) {
        n = 0;
    }
    s.gpu_mapping_repeated_single_runs = 0;
    s.gpu_mapping_skipped_entries = 0;
    s.cpu_window_mapped = 0;
}

}  // namespace playgta6::os::xmem_windows
