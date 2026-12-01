// Native executor: GPU / process memory over time and the lifetime of objects the executor's own
// caches hold past the stream's DestroyResource. Pure logic, no GPU.
//
// A std-pack boot lost the device at ~150 s (ID3D12Device::CreateDescriptorHeap E_OUTOFMEMORY, and every
// new device failed the same way). The boot report had no numbers to say what ran out, so the executor
// samples DXGI QueryVideoMemoryInfo, the process / system commit and the live object counts per kind
// every few seconds into `memory_timeline` (MemoryTimeline below keeps a bounded, evenly thinned series).
//
// The caches that look objects up by handle (view_meta: view -> subresource range, bg_infos: bind group ->
// its buffer / texture bindings) hold a reference to every texture, buffer and bind group they describe,
// so a destroyed texture stayed alive in Dawn until the cache wrapped (8192 views / 16384 groups).
// RetiredSet collects what DestroyResource dropped; the executor purges those caches of it once the
// frame that may still record them is encoded.
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace playgta6::gpu::native_exec {

// Bytes of a texture's storage: every mip of every layer (3D: depth halves with the mips), `bits` per
// texel (block-compressed formats: bits per texel of the block, 4 or 8), times the sample count.
inline uint64_t texture_storage_bytes(uint32_t width, uint32_t height, uint32_t depth_or_layers, uint32_t mips,
                                      uint32_t samples, uint32_t bits_per_texel, bool is_3d) {
    if (width == 0 || height == 0) return 0;
    if (mips == 0) mips = 1;
    if (samples == 0) samples = 1;
    uint64_t bits = 0;
    for (uint32_t m = 0; m < mips && m < 32; ++m) {
        const uint64_t w = width >> m ? width >> m : 1;
        const uint64_t h = height >> m ? height >> m : 1;
        const uint64_t d = is_3d ? (depth_or_layers >> m ? depth_or_layers >> m : 1) : (depth_or_layers ? depth_or_layers : 1);
        bits += w * h * d * bits_per_texel;
    }
    return (bits + 7) / 8 * samples;
}

// The largest live buffers of a sample (the guest's alias-window / reserved buffers are whole-size host
// buffers, so a handful of entries can be most of the buffer bytes).
struct TopBuffer {
    uint32_t id = 0;
    uint32_t usage = 0;
    uint64_t bytes = 0;
};
inline constexpr size_t kTopBuffers = 6;
using TopBuffers = std::array<TopBuffer, kTopBuffers>;

// Inserts (id, usage, bytes) into `top`, kept sorted by bytes descending; entries with 0 bytes are empty.
inline void note_top_buffer(TopBuffers& top, uint32_t id, uint32_t usage, uint64_t bytes) {
    size_t slot = kTopBuffers;
    for (size_t i = 0; i < kTopBuffers; ++i) {
        if (bytes > top[i].bytes) {
            slot = i;
            break;
        }
    }
    if (slot == kTopBuffers) return;
    for (size_t i = kTopBuffers - 1; i > slot; --i) top[i] = top[i - 1];
    top[slot] = TopBuffer{id, usage, bytes};
}

// Folds Dawn's memory-infra dump (dawn::native::DumpMemoryStatistics: one scalar per object attribute,
// named like a path with the object's address in it) into a few rows: hex addresses and digits dropped
// from the name, so thousands of per-object entries sum into one row per category / attribute / unit.
class DawnDumpFold {
public:
    void add(const char* name, const char* key, const char* units, uint64_t value) {
        std::string row;
        for (const char* c = name ? name : ""; *c != 0; ++c) {
            if (c[0] == '0' && (c[1] == 'x' || c[1] == 'X')) {  // an address: skip it whole
                c += 2;
                while (std::isxdigit(static_cast<unsigned char>(*c))) ++c;
                --c;
                continue;
            }
            if (!std::isdigit(static_cast<unsigned char>(*c)) && *c != '"' && *c != '\\') row += *c;
        }
        row += std::string("|") + (key ? key : "") + "|" + (units ? units : "");
        rows_[row] += value;
    }
    // The `max_rows` largest rows, biggest first, as a JSON array of {"name", "value"}.
    std::string json(size_t max_rows = 24) const {
        std::vector<std::pair<std::string, uint64_t>> v(rows_.begin(), rows_.end());
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        std::string o = "[";
        for (size_t i = 0; i < v.size() && i < max_rows; ++i) {
            o += (i ? ", {\"name\": \"" : "{\"name\": \"") + v[i].first + "\", \"value\": " + std::to_string(v[i].second) + "}";
        }
        return o + "]";
    }
    size_t rows() const { return rows_.size(); }

private:
    std::map<std::string, uint64_t> rows_;
};

// One sample of the memory timeline. Sizes in bytes; counts are the executor's live handles per kind
// (what its tables and caches hold: Dawn frees an object once nothing references it).
struct MemorySample {
    uint64_t t_ms = 0;           // since the executor started
    uint64_t presents = 0;
    // DXGI QueryVideoMemoryInfo for this process (0 when unavailable).
    uint64_t gpu_local_usage = 0, gpu_local_budget = 0;
    uint64_t gpu_nonlocal_usage = 0, gpu_nonlocal_budget = 0;
    // Process private commit / working set and the system-wide commit charge and limit.
    uint64_t process_private = 0, process_working_set = 0;
    uint64_t system_commit = 0, system_commit_limit = 0;
    // Live handles per kind.
    uint64_t buffers = 0, buffer_bytes = 0;
    uint64_t textures = 0, texture_bytes = 0, texture_views = 0;
    uint64_t twin_textures = 0, twin_bytes = 0;          // depth / norm16 twins of live textures
    uint64_t alias_textures = 0, alias_texture_bytes = 0;  // storage-alias twin pool
    uint64_t alias_buffers = 0, alias_buffer_bytes = 0;    // storage-alias scratch pool
    uint64_t snap_textures = 0, snap_texture_bytes = 0;    // usage-scope snapshot pool
    uint64_t snap_buffers = 0, snap_buffer_bytes = 0;
    uint64_t dummy_objects = 0;                            // dummy buffers / views / samplers / textures
    uint64_t bind_groups = 0, bind_group_layouts = 0, pipeline_layouts = 0;
    uint64_t bind_groups_evicted = 0;  // ids whose Dawn group the bind group budget dropped (rebuilt on bind)
    uint64_t render_pipelines = 0, compute_pipelines = 0, shader_modules = 0, samplers = 0, query_sets = 0;
    uint64_t bg_infos = 0, bg_descs = 0, view_meta = 0, remap_cache = 0;
    // Textures the caches still reference although the stream destroyed them (should stay ~0).
    uint64_t dead_textures_pinned = 0, dead_texture_bytes_pinned = 0;
    uint64_t retired_pending = 0;  // destroyed handles waiting for the next purge
    uint64_t journal_bytes = 0;
    uint64_t pending_maps = 0;  // read-back / timer maps in flight
    // Dawn's own accounting of the device (Dawn's ComputeEstimatedMemoryUsageInfo / GetAllocatorMemoryInfo):
    // the estimate by object kind, and the D3D12 allocator's heaps (`allocated` over `used` is slack Dawn keeps).
    uint64_t dawn_est_total = 0, dawn_est_buffers = 0, dawn_est_textures = 0, dawn_est_depth = 0, dawn_est_msaa = 0;
    uint64_t dawn_alloc_used = 0, dawn_alloc_allocated = 0, dawn_alloc_lazy_used = 0, dawn_alloc_lazy_allocated = 0;
    TopBuffers top_buffers{};
    // DawnDumpFold::json() of the device's memory dump; only taken for samples that can become the peak
    // (a walk of every Dawn object), "" otherwise.
    std::string dawn_dump;
    const char* tag = "";       // "" periodic, "device_lost", "final", ...
};

// A bounded series: at most `capacity` samples spanning the whole run. When full, every second sample is
// dropped and the sampling interval doubles, so the series stays evenly spaced. Tagged samples (device
// lost) are kept apart and never thinned.
class MemoryTimeline {
public:
    explicit MemoryTimeline(size_t capacity = 128, uint64_t interval_ms = 5000)
        : capacity_(capacity < 4 ? 4 : capacity), interval_ms_(interval_ms ? interval_ms : 1) {}

    // True when a periodic sample is due at `t_ms`.
    bool due(uint64_t t_ms) const { return samples_.empty() || t_ms >= last_ms_ + interval_ms_; }

    void push(const MemorySample& s) {
        if (s.tag && *s.tag) {
            if (tagged_.size() < 32) tagged_.push_back(s);
            return;
        }
        last_ms_ = s.t_ms;
        samples_.push_back(s);
        if (samples_.size() >= capacity_) {
            std::vector<MemorySample> kept;
            kept.reserve(capacity_ / 2 + 1);
            for (size_t i = 0; i < samples_.size(); i += 2) kept.push_back(samples_[i]);
            samples_.swap(kept);
            interval_ms_ *= 2;
        }
        note_peak(s);
    }

    const std::vector<MemorySample>& samples() const { return samples_; }
    const std::vector<MemorySample>& tagged() const { return tagged_; }
    uint64_t interval_ms() const { return interval_ms_; }
    const MemorySample& peak() const { return peak_; }  // the sample with the highest local GPU usage

private:
    void note_peak(const MemorySample& s) {
        if (!have_peak_ || s.gpu_local_usage > peak_.gpu_local_usage) {
            peak_ = s;
            have_peak_ = true;
        }
    }
    size_t capacity_;
    uint64_t interval_ms_;
    uint64_t last_ms_ = 0;
    std::vector<MemorySample> samples_;
    std::vector<MemorySample> tagged_;
    MemorySample peak_;
    bool have_peak_ = false;
};

// When to ask Dawn to free the heaps its D3D12 allocator keeps pooled but unused (dawn::native::
// ReduceMemoryUsage). A 300 s boot held 8.06 GiB of allocator heaps for 6.48 GiB of objects (#663),
// and live native boot Iter 7 held 724 MiB of slack above 3.0 GiB with zero trims (#2419): the
// difference is video memory the process holds (and, with the driver counting it, private commit)
// for nothing. The trim runs when `allocated - used` meets the slack threshold and the cooldown
// interval passed since the last run, tightening both thresholds once `allocated` reaches
// `pressure_allocated` (approaching Chrome's 3.0 GiB VRAM ceiling). Dawn says whether work is left
// to delete once the GPU finished with it, which asks for one more trim after `retry_ms`.
struct SlackTrimPolicy {
    uint64_t min_slack = 256ull << 20;
    uint64_t min_interval_ms = 5000;
    uint64_t retry_ms = 500;
    uint64_t pressure_allocated = 2048ull << 20;
    uint64_t pressure_min_slack = 128ull << 20;
    uint64_t pressure_interval_ms = 1000;
};

class SlackTrimmer {
public:
    explicit SlackTrimmer(SlackTrimPolicy p = {}) : policy_(p) {}
    bool due(uint64_t now_ms, uint64_t allocated, uint64_t used) const {
        if (retry_) return now_ms >= last_ms_ + policy_.retry_ms;
        const bool under_pressure = policy_.pressure_allocated != 0 && allocated >= policy_.pressure_allocated;
        const uint64_t interval = under_pressure
            ? (std::min)(policy_.min_interval_ms, policy_.pressure_interval_ms)
            : policy_.min_interval_ms;
        const uint64_t slack_threshold = under_pressure
            ? (std::min)(policy_.min_slack, policy_.pressure_min_slack)
            : policy_.min_slack;
        if (ran_ && now_ms < last_ms_ + interval) return false;
        return allocated > used && (allocated - used) >= slack_threshold;
    }
    // After the trim ran; `more` is ReduceMemoryUsage's return value (objects left to delete).
    void note_run(uint64_t now_ms, bool more) {
        ran_ = true;
        last_ms_ = now_ms;
        retry_ = more;
        ++runs_;
    }
    uint64_t runs() const { return runs_; }
    bool has_run() const { return ran_; }
    uint64_t last_run_ms() const { return last_ms_; }

private:
    SlackTrimPolicy policy_;
    bool ran_ = false;
    bool retry_ = false;
    uint64_t last_ms_ = 0;
    uint64_t runs_ = 0;
};

// High-water VRAM slack trim policy: when Dawn's allocator footprint approaches Chrome's 3.0 GiB
// ceiling (`min_allocated` = 2,300 MiB) with >= `min_slack` (96 MiB) of pooled-but-unused heaps,
// bypass SlackTrimmer's multi-second cooldown while still throttling to `min_interval_ms` (150 ms)
// so mid-frame streaming/eviction bursts cannot stall in a tight loop (#2419, #663).
struct HighPressureSlackPolicy {
    uint64_t min_allocated = 2300ull << 20;
    uint64_t min_slack = 96ull << 20;
    uint64_t min_interval_ms = 150;
};

inline bool should_urgent_trim_dawn_slack(uint64_t now_ms, bool has_run, uint64_t last_run_ms,
                                          uint64_t allocated, uint64_t used,
                                          const HighPressureSlackPolicy& p = {}) {
    if (p.min_allocated == 0 || allocated < p.min_allocated) return false;
    if (allocated <= used || (allocated - used) < p.min_slack) return false;
    if (has_run && (now_ms < last_run_ms || (now_ms - last_run_ms) < p.min_interval_ms)) return false;
    return true;
}

// When a retired-cache purge drops a large footprint (`min_purged_bytes` = 64 MiB) while Dawn's
// allocator is already under VRAM pressure (`min_allocated` = 1,800 MiB), trigger an urgent
// Dawn slack trim + queue drain so those destroyed resources release their D3D12 heaps promptly
// instead of waiting for SlackTrimmer's normal cooldown (#2419, #663).
struct RetiredTrimPolicy {
    uint64_t min_purged_bytes = 64ull << 20;
    uint64_t min_allocated = 1800ull << 20;
};

inline bool should_urgent_trim_after_retired_purge(uint64_t purged_bytes, uint64_t allocated,
                                                   const RetiredTrimPolicy& p = {}) {
    return purged_bytes >= p.min_purged_bytes && allocated >= p.min_allocated;
}

// What a Dawn trim gave back. On D3D12 ReduceMemoryUsage (patch 0004) only queues the pooled heaps for release:
// each ID3D12Heap is kept until the serial pending at the call completes, and the allocator's
// totalAllocatedMemory drops later, in a device tick. Reading the counter right after the call sees no drop
// (dawn_trim_freed_mb stayed 0 with 0004 built in, #2419), so the drop is credited when the counter is next
// sampled: for `window_ms` after a trim, each step counts min(fall of allocated, fall of allocated - used).
// A heap leaving the pool lowers both; a committed resource destroyed meanwhile lowers allocated and used
// alike (slack unchanged), and a new resource placed in a partly used heap lowers slack only (allocated
// unchanged), so neither is credited. A diagnostic, not an input to any decision.
class TrimCredit {
public:
    explicit TrimCredit(uint64_t window_ms = 3000) : window_ms_(window_ms) {}
    // A trim ran at `now_ms`; the allocator's allocated / used bytes before and after the call.
    void on_trim(uint64_t now_ms, uint64_t alloc_before, uint64_t used_before, uint64_t alloc_after,
                 uint64_t used_after) {
        freed_ += step(alloc_before, slack(alloc_before, used_before), alloc_after, slack(alloc_after, used_after));
        last_alloc_ = alloc_after;
        last_slack_ = slack(alloc_after, used_after);
        until_ms_ = now_ms + window_ms_;
        open_ = true;
    }
    // A read of the allocator's bytes at `now_ms` (any time; a no-op once the window of the last trim is over).
    void on_sample(uint64_t now_ms, uint64_t allocated, uint64_t used) {
        if (!open_) return;
        const uint64_t sl = slack(allocated, used);
        freed_ += step(last_alloc_, last_slack_, allocated, sl);
        last_alloc_ = allocated;
        last_slack_ = sl;
        if (now_ms >= until_ms_) open_ = false;
    }
    bool open() const { return open_; }
    uint64_t freed_bytes() const { return freed_; }

private:
    static uint64_t slack(uint64_t allocated, uint64_t used) { return allocated > used ? allocated - used : 0; }
    static uint64_t step(uint64_t a0, uint64_t s0, uint64_t a1, uint64_t s1) {
        const uint64_t da = a1 < a0 ? a0 - a1 : 0;
        const uint64_t ds = s1 < s0 ? s0 - s1 : 0;
        return da < ds ? da : ds;
    }
    uint64_t window_ms_;
    uint64_t freed_ = 0;
    uint64_t last_alloc_ = 0;
    uint64_t last_slack_ = 0;
    uint64_t until_ms_ = 0;
    bool open_ = false;
};

// Decides whether trim_dawn_slack_values should drain Dawn's queue after Pass 1's ReduceMemoryUsage().
// On D3D12 (Dawn patch 0004), Device::ReduceMemoryUsageImpl() always returns false and defers actual
// ID3D12Heap release until the pending serial completes and DeviceTick() runs, so draining under VRAM
// pressure must not be gated solely on `more == true` (#2419, #663).
inline bool should_drain_dawn_trim_queue(bool has_queue, bool under_vram_pressure, bool more,
                                         bool urgent_eviction, uint64_t slack_before,
                                         uint64_t remaining_slack, uint64_t freed_pass1,
                                         uint64_t pressure_min_slack_bytes,
                                         uint64_t urgent_min_freed_bytes) {
    if (!has_queue || !under_vram_pressure) return false;
    if (more) return true;
    if (slack_before >= pressure_min_slack_bytes || remaining_slack >= pressure_min_slack_bytes) return true;
    return urgent_eviction && freed_pass1 < urgent_min_freed_bytes;
}

// Decides whether a second submit+tick drain is needed after the post-drain ReduceMemoryUsage() pass:
// if Step 1 retired recently-destroyed small resources into Dawn's buddy pools (or Dawn reported `more`),
// Step 2 queued those newly-emptied 4 MiB heaps to DeallocateResourceHeap at the next pending serial and
// one more submit+tick is needed to release them now instead of skipping static fragmentation.
inline bool should_drain_dawn_trim_post_reduce(bool more, bool retired_new_resources,
                                               uint64_t remaining_slack,
                                               uint64_t pressure_min_slack_bytes) {
    return more || (retired_new_resources && remaining_slack >= pressure_min_slack_bytes);
}

// Handles DestroyResource dropped from the id tables, kept until the caches are purged of them. `H` is
// any handle type with Get() (the wgpu C++ wrappers); the set is keyed by the raw pointer and the handle
// is held so the address cannot be reused by a new object before the purge. Optional byte tracking
// sums the unique retired footprint so callers can trigger mid-burst purges before Present.
template <class H>
class RetiredSet {
public:
    void add(const H& h, uint64_t bytes = 0) {
        if (!h) return;
        if (keys_.insert(h.Get()).second) {
            held_.push_back(h);
            bytes_ += bytes;
        }
    }
    bool contains(const void* key) const { return key != nullptr && keys_.count(key) != 0; }
    bool empty() const { return keys_.empty(); }
    size_t size() const { return keys_.size(); }
    uint64_t bytes() const { return bytes_; }
    void clear() {
        keys_.clear();
        held_.clear();
        bytes_ = 0;
    }

private:
    std::unordered_set<const void*> keys_;
    std::vector<H> held_;
    uint64_t bytes_ = 0;
};

// When to purge retired handles from handle-keyed caches (view_meta, bg_infos). Always purges after
// Present when any retired handle is pending; between Presents, purges once enough objects or bytes
// have accumulated so long streaming/loading bursts do not pin hundreds of MiB of dead textures.
struct RetiredPurgePolicy {
    size_t batch_min_objects = 32;
    uint64_t batch_min_bytes = 32ull << 20;
};

inline bool should_purge_retired(size_t retired_objects, uint64_t retired_bytes,
                                 bool after_present, const RetiredPurgePolicy& p = {}) {
    if (retired_objects == 0) return false;
    if (after_present) return true;
    return retired_objects >= p.batch_min_objects || retired_bytes >= p.batch_min_bytes;
}

// Erases from `cache` (a map keyed by a handle pointer) every entry `dead(entry)` says references a retired
// object. Returns the number erased.
template <class Map, class Dead>
size_t purge_cache(Map& cache, Dead dead) {
    size_t n = 0;
    for (auto it = cache.begin(); it != cache.end();) {
        if (dead(*it)) {
            it = cache.erase(it);
            ++n;
        } else {
            ++it;
        }
    }
    return n;
}

}  // namespace playgta6::gpu::native_exec
