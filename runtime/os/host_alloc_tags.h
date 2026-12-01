#pragma once

// Who holds the harness's mimalloc heap (#663: ~8.7 GiB of it was untagged). Two cheap pieces:
//  - a thread-local subsystem tag (HostAllocTagScope) the runtime sets around the code that allocates;
//  - a byte-sampling tracker the harness's operator new / delete (os/host_new_delete.cpp) feed: about one
//    allocation per `interval` bytes allocated is recorded (tcmalloc-style, exponential gaps, weight
//    s / (1 - e^(-s/interval)), so the sum over live samples is an unbiased estimate of the live bytes) with
//    its tag, size class and a few return addresses, and forgotten again when it is freed. A free costs one
//    bit test of a 512 KiB filter; only a sampled block (a few per second) takes the table path.
// The numbers are estimates of live (allocated) bytes per tag, not page-granular committed bytes: compare
// their sum with mimalloc's committed figure (host_memory.mimalloc) - the rest is allocator retention.
// Header-only on purpose: the tag scope is used by code that is also built without mimalloc (Emscripten),
// and the tracker is unit-tested without it.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <new>
#include <string>
#include <vector>

namespace playgta6::os {

enum class HostAllocTag : uint8_t {
    Untagged = 0,    // outside every scope: Dawn's own threads and allocations, the CRT's callers, unnamed owners
    ExecDispatch,    // native executor, packets not listed below (draws, bind groups, passes, state)
    ExecJournal,     // the executor's recovery journal
    ExecShader,      // CreateShaderModule packets and the shader workers: WGSL text, reflection, Dawn modules
    ExecPipeline,    // CreateRender/ComputePipeline packets and the deferred (async) compiles
    ExecResource,    // buffer / texture / sampler creation and writes
    ExecReplay,      // pipeline replay recording / saving
    GuestShadow,     // CPU-visible guest buffer shadows
    GuestShim,       // host code run on guest threads (OS / D3D12 / Xbox shims) outside a finer scope
    Audio,           // audio output thread and mixing buffers
    DStorage,        // DirectStorage request buffers
    FileCache,       // file / package reads and caches
    Count
};

inline constexpr size_t kHostAllocTagCount = static_cast<size_t>(HostAllocTag::Count);

inline const char* host_alloc_tag_name(size_t t) {
    static constexpr const char* kNames[kHostAllocTagCount] = {
        "untagged", "exec_dispatch", "exec_journal", "exec_shader", "exec_pipeline", "exec_resource",
        "exec_replay", "guest_shadow", "guest_shim", "audio", "dstorage", "file_cache"};
    return t < kHostAllocTagCount ? kNames[t] : "?";
}

inline thread_local uint8_t t_host_alloc_tag = 0;

// Tags every allocation of this thread inside the scope.
class HostAllocTagScope {
public:
    explicit HostAllocTagScope(HostAllocTag t) : prev_(t_host_alloc_tag) { t_host_alloc_tag = static_cast<uint8_t>(t); }
    ~HostAllocTagScope() { t_host_alloc_tag = prev_; }
    HostAllocTagScope(const HostAllocTagScope&) = delete;
    HostAllocTagScope& operator=(const HostAllocTagScope&) = delete;

private:
    uint8_t prev_;
};

// Sets the calling thread's base tag (a worker thread's whole life); returns the previous one.
inline HostAllocTag host_alloc_set_thread_tag(HostAllocTag t) {
    const auto prev = static_cast<HostAllocTag>(t_host_alloc_tag);
    t_host_alloc_tag = static_cast<uint8_t>(t);
    return prev;
}

inline constexpr size_t kHostAllocSizeClasses = 5;
inline const char* host_alloc_size_class_name(size_t c) {
    static constexpr const char* kNames[kHostAllocSizeClasses] = {"le256", "le4k", "le64k", "le1m", "gt1m"};
    return c < kHostAllocSizeClasses ? kNames[c] : "?";
}
inline size_t host_alloc_size_class(uint64_t bytes) {
    return bytes <= 256 ? 0 : bytes <= (uint64_t{4} << 10) ? 1 : bytes <= (uint64_t{64} << 10) ? 2
         : bytes <= (uint64_t{1} << 20) ? 3 : 4;
}

// Per-thread sampling state: the bytes left until the next sample (exponential gaps).
struct HostAllocSampleState {
    int64_t countdown = 0;
    uint64_t rng = 0;
};
inline thread_local HostAllocSampleState t_host_alloc_sample;

inline uint64_t host_alloc_next_random(HostAllocSampleState& s) {
    if (s.rng == 0) s.rng = (reinterpret_cast<uintptr_t>(&s) | 1) * 0x9E3779B97F4A7C15ull;
    s.rng ^= s.rng << 13;
    s.rng ^= s.rng >> 7;
    s.rng ^= s.rng << 17;
    return s.rng;
}
inline void host_alloc_seed_thread(uint64_t seed) {
    t_host_alloc_sample.rng = seed | 1;
    t_host_alloc_sample.countdown = 0;
}
inline int64_t host_alloc_next_gap(HostAllocSampleState& s, uint64_t interval) {
    const double u = (static_cast<double>(host_alloc_next_random(s) >> 11) + 1.0) / 9007199254740993.0;  // (0, 1]
    const double gap = -std::log(u) * static_cast<double>(interval);
    return gap < 1.0 ? 1 : gap > 4.0e18 ? int64_t{4000000000000000000} : static_cast<int64_t>(gap);
}
// True when an allocation of `n` bytes is to be recorded. A few instructions on the common path.
inline bool host_alloc_should_sample(size_t n, uint64_t interval) {
    HostAllocSampleState& s = t_host_alloc_sample;
    const int64_t left = s.countdown - static_cast<int64_t>(n);
    if (left > 0) {
        s.countdown = left;
        return false;
    }
    s.countdown = host_alloc_next_gap(s, interval);
    return true;
}

struct HostAllocTagTotals {
    int64_t live = 0;
    uint64_t peak = 0;
    uint64_t samples = 0;  // live sampled blocks
    uint64_t by_size[kHostAllocSizeClasses] = {};
};
struct HostAllocSite {
    uint8_t tag = 0;
    unsigned frames = 0;
    uintptr_t addr[8] = {};
    int64_t live = 0;
};

class HostAllocTracker {
public:
    static constexpr size_t kWays = 4;
    static constexpr size_t kMaxFrames = 8;
    static constexpr size_t kSites = 8192;  // distinct (tag, return addresses) stacks; 1024 overflowed in a boot

    // `zeroed_alloc(bytes, align)` returns zero-filled memory (never freed; the tracker lives for the
    // process). Not operator new: the tracker sits under it. `bucket_bits`: 2^bits buckets of 4 entries
    // (64 B); `filter_bits`: 2^bits one-bit filter slots. False when the allocation failed.
    bool init(uint64_t interval_bytes, unsigned bucket_bits, unsigned filter_bits,
              void* (*zeroed_alloc)(size_t bytes, size_t align)) {
        interval_ = interval_bytes < 1024 ? 1024 : interval_bytes;
        bucket_bits_ = bucket_bits;
        filter_bits_ = filter_bits;
        buckets_ = static_cast<Bucket*>(zeroed_alloc(sizeof(Bucket) << bucket_bits, 64));
        filter_ = static_cast<std::atomic<uint64_t>*>(zeroed_alloc(sizeof(uint64_t) << (filter_bits - 6), 64));
        sites_ = static_cast<Site*>(zeroed_alloc(sizeof(Site) * kSites, 64));
        if (buckets_ == nullptr || filter_ == nullptr || sites_ == nullptr) {
            buckets_ = nullptr;
            return false;
        }
        return true;
    }
    bool ready() const { return buckets_ != nullptr; }
    uint64_t interval() const { return interval_; }

    // Records a sampled live block of `usable` bytes at `p`.
    void record(const void* p, size_t usable, HostAllocTag tag, const uintptr_t* frames, unsigned nframes) {
        if (!ready() || p == nullptr) return;
        const double s = static_cast<double>(usable < 1 ? 1 : usable);
        const double weight = s / (-std::expm1(-s / static_cast<double>(interval_)));
        const uint64_t w = weight < 1.0 ? 1 : weight > 4.0e18 ? uint64_t{4000000000000000000} : static_cast<uint64_t>(weight);
        const uint32_t kib = static_cast<uint32_t>(std::min<uint64_t>((w + 1023) >> 10, 0xFFFFFFFFull));
        const auto t = static_cast<uint8_t>(tag) < kHostAllocTagCount ? static_cast<uint8_t>(tag) : uint8_t{0};
        const uint32_t site = site_for(t, frames, nframes);
        const uint8_t cls = static_cast<uint8_t>(host_alloc_size_class(usable));
        const uintptr_t key = reinterpret_cast<uintptr_t>(p);
        Bucket& b = buckets_[bucket_index(key)];
        bool stored = false;
        for (size_t i = 0; i < kWays && !stored; ++i) {
            uintptr_t expect = 0;
            if (b.e[i].key.load(std::memory_order_relaxed) == 0 &&
                b.e[i].key.compare_exchange_strong(expect, key, std::memory_order_acq_rel)) {
                b.e[i].info.store(pack(kib, site, t, cls), std::memory_order_release);
                stored = true;
            }
        }
        const uint64_t bytes = static_cast<uint64_t>(kib) << 10;
        if (!stored) {
            dropped_.fetch_add(1, std::memory_order_relaxed);
            dropped_bytes_.fetch_add(bytes, std::memory_order_relaxed);
            return;
        }
        filter_set(key);
        const int64_t now = tag_[t].live.fetch_add(static_cast<int64_t>(bytes), std::memory_order_relaxed) + static_cast<int64_t>(bytes);
        note_max(tag_[t].peak, now > 0 ? static_cast<uint64_t>(now) : 0);
        tag_[t].samples.fetch_add(1, std::memory_order_relaxed);
        tag_[t].by_size[cls].fetch_add(static_cast<int64_t>(bytes), std::memory_order_relaxed);
        const int64_t tot = total_live_.fetch_add(static_cast<int64_t>(bytes), std::memory_order_relaxed) + static_cast<int64_t>(bytes);
        note_max(total_peak_, tot > 0 ? static_cast<uint64_t>(tot) : 0);
        sites_[site].live.fetch_add(static_cast<int64_t>(bytes), std::memory_order_relaxed);
        total_recorded_.fetch_add(1, std::memory_order_relaxed);
    }

    // Every free calls this: one filter bit test unless the block may be a sampled one.
    void on_free(const void* p) {
        if (!ready() || p == nullptr) return;
        const uintptr_t key = reinterpret_cast<uintptr_t>(p);
        if (!filter_test(key)) return;
        Bucket& b = buckets_[bucket_index(key)];
        for (size_t i = 0; i < kWays; ++i) {
            if (b.e[i].key.load(std::memory_order_acquire) != key) continue;
            const uint64_t info = b.e[i].info.load(std::memory_order_acquire);
            uintptr_t expect = key;
            if (!b.e[i].key.compare_exchange_strong(expect, 0, std::memory_order_acq_rel)) continue;
            const int64_t bytes = static_cast<int64_t>(info_kib(info)) << 10;
            const uint8_t t = info_tag(info);
            tag_[t].live.fetch_sub(bytes, std::memory_order_relaxed);
            tag_[t].samples.fetch_sub(1, std::memory_order_relaxed);
            tag_[t].by_size[info_class(info)].fetch_sub(bytes, std::memory_order_relaxed);
            total_live_.fetch_sub(bytes, std::memory_order_relaxed);
            sites_[info_site(info)].live.fetch_sub(bytes, std::memory_order_relaxed);
            return;
        }
    }

    HostAllocTagTotals tag_totals(size_t t) const {
        HostAllocTagTotals o;
        if (t >= kHostAllocTagCount) return o;
        o.live = std::max<int64_t>(tag_[t].live.load(std::memory_order_relaxed), 0);
        o.peak = tag_[t].peak.load(std::memory_order_relaxed);
        o.samples = static_cast<uint64_t>(std::max<int64_t>(tag_[t].samples.load(std::memory_order_relaxed), 0));
        for (size_t c = 0; c < kHostAllocSizeClasses; ++c)
            o.by_size[c] = static_cast<uint64_t>(std::max<int64_t>(tag_[t].by_size[c].load(std::memory_order_relaxed), 0));
        return o;
    }
    uint64_t total_live() const { return static_cast<uint64_t>(std::max<int64_t>(total_live_.load(std::memory_order_relaxed), 0)); }
    uint64_t total_peak() const { return total_peak_.load(std::memory_order_relaxed); }
    uint64_t dropped() const { return dropped_.load(std::memory_order_relaxed); }
    uint64_t dropped_bytes() const { return dropped_bytes_.load(std::memory_order_relaxed); }
    uint64_t recorded() const { return total_recorded_.load(std::memory_order_relaxed); }

    // The `max` allocation sites holding the most estimated live bytes.
    std::vector<HostAllocSite> top_sites(size_t max) const {
        std::vector<HostAllocSite> v;
        if (!ready()) return v;
        const uint32_t used = std::min<uint32_t>(sites_used_.load(std::memory_order_acquire), static_cast<uint32_t>(kSites));
        for (uint32_t i = 0; i < used; ++i) {
            const int64_t live = sites_[i].live.load(std::memory_order_relaxed);
            if (live <= 0) continue;
            HostAllocSite s;
            s.tag = sites_[i].tag;
            s.frames = sites_[i].nframes;
            for (unsigned f = 0; f < s.frames; ++f) s.addr[f] = sites_[i].addr[f];
            s.live = live;
            v.push_back(s);
        }
        std::sort(v.begin(), v.end(), [](const HostAllocSite& a, const HostAllocSite& b) { return a.live > b.live; });
        if (v.size() > max) v.resize(max);
        return v;
    }

private:
    struct Entry {
        std::atomic<uintptr_t> key;
        std::atomic<uint64_t> info;  // weight KiB (32) | site (16) | tag (8) | size class (8)
    };
    struct alignas(64) Bucket {
        Entry e[kWays];
    };
    struct Site {
        uint64_t hash;  // 0: empty
        uint8_t tag;
        uint8_t nframes;
        uintptr_t addr[kMaxFrames];
        std::atomic<int64_t> live;
    };
    struct TagCounters {
        std::atomic<int64_t> live{0};
        std::atomic<uint64_t> peak{0};
        std::atomic<int64_t> samples{0};
        std::atomic<int64_t> by_size[kHostAllocSizeClasses] = {};
    };

    static uint64_t pack(uint32_t kib, uint32_t site, uint8_t tag, uint8_t cls) {
        return (static_cast<uint64_t>(kib) << 32) | (static_cast<uint64_t>(site & 0xFFFF) << 16) |
               (static_cast<uint64_t>(tag) << 8) | cls;
    }
    static uint32_t info_kib(uint64_t i) { return static_cast<uint32_t>(i >> 32); }
    static uint32_t info_site(uint64_t i) { return static_cast<uint32_t>((i >> 16) & 0xFFFF); }
    static uint8_t info_tag(uint64_t i) { return static_cast<uint8_t>((i >> 8) & 0xFF); }
    static uint8_t info_class(uint64_t i) { return static_cast<uint8_t>(i & 0xFF); }
    static void note_max(std::atomic<uint64_t>& a, uint64_t v) {
        uint64_t c = a.load(std::memory_order_relaxed);
        while (v > c && !a.compare_exchange_weak(c, v, std::memory_order_relaxed)) {
        }
    }
    size_t bucket_index(uintptr_t key) const {
        if (bucket_bits_ == 0) return 0;
        return static_cast<size_t>(((key >> 4) * 0x9E3779B97F4A7C15ull) >> (64 - bucket_bits_));
    }
    size_t filter_slot(uintptr_t key) const {
        return static_cast<size_t>(((key >> 4) * 0xC2B2AE3D27D4EB4Full) >> (64 - filter_bits_));
    }
    void filter_set(uintptr_t key) {
        const size_t s = filter_slot(key);
        filter_[s >> 6].fetch_or(uint64_t{1} << (s & 63), std::memory_order_relaxed);
    }
    bool filter_test(uintptr_t key) const {
        const size_t s = filter_slot(key);
        return (filter_[s >> 6].load(std::memory_order_relaxed) >> (s & 63)) & 1;
    }

    // Index of the site (tag + return addresses), 0 when the table is full. Index 0 is the overflow site.
    uint32_t site_for(uint8_t tag, const uintptr_t* frames, unsigned n) {
        n = std::min<unsigned>(n, kMaxFrames);
        uint64_t h = 0xCBF29CE484222325ull ^ tag;
        for (unsigned i = 0; i < n; ++i) h = (h ^ frames[i]) * 0x100000001B3ull;
        if (h == 0) h = 1;
        std::lock_guard<std::mutex> lock(sites_mutex_);
        uint32_t used = sites_used_.load(std::memory_order_relaxed);
        for (uint32_t i = 1; i < used; ++i) {
            if (sites_[i].hash == h) return i;
        }
        if (used == 0) {  // slot 0: the overflow site
            sites_[0].hash = ~uint64_t{0};
            sites_[0].tag = 0;
            sites_[0].nframes = 0;
            used = 1;
        }
        if (used >= kSites) return 0;
        Site& s = sites_[used];
        s.hash = h;
        s.tag = tag;
        s.nframes = static_cast<uint8_t>(n);
        for (unsigned i = 0; i < n; ++i) s.addr[i] = frames[i];
        sites_used_.store(used + 1, std::memory_order_release);
        return used;
    }

    uint64_t interval_ = uint64_t{128} << 10;
    unsigned bucket_bits_ = 0, filter_bits_ = 6;
    Bucket* buckets_ = nullptr;
    std::atomic<uint64_t>* filter_ = nullptr;
    Site* sites_ = nullptr;
    std::mutex sites_mutex_;
    std::atomic<uint32_t> sites_used_{0};
    TagCounters tag_[kHostAllocTagCount];
    std::atomic<int64_t> total_live_{0};
    std::atomic<uint64_t> total_peak_{0}, dropped_{0}, dropped_bytes_{0}, total_recorded_{0};
};

// The process-wide tracker (null: tracking off or no mimalloc). Set once at start-up by the harness's
// allocator (os/host_alloc_stats.cpp).
inline std::atomic<HostAllocTracker*> g_host_alloc_tracker{nullptr};

// `{...}` for the boot report's host_memory.mimalloc_tags: per tag live / peak estimate and size classes,
// the biggest allocation sites, and the part of mimalloc's committed bytes (`mi_committed`, 0: unknown) the
// live blocks do not explain (allocator retention + untracked bytes). `describe` renders one return address.
inline std::string host_alloc_tags_json(const HostAllocTracker& t, uint64_t mi_committed,
                                        std::string (*describe)(uintptr_t) = nullptr) {
    auto n = [](uint64_t v) { return std::to_string(v); };
    std::string o = "{\"sample_interval\": " + n(t.interval()) + ", \"recorded\": " + n(t.recorded()) +
                    ", \"dropped_samples\": " + n(t.dropped()) + ", \"dropped_bytes\": " + n(t.dropped_bytes()) +
                    ", \"live_total\": " + n(t.total_live()) + ", \"peak_total\": " + n(t.total_peak());
    if (mi_committed != 0) {
        o += ", \"mimalloc_committed\": " + n(mi_committed) + ", \"retained_estimate\": " +
             n(mi_committed > t.total_live() ? mi_committed - t.total_live() : 0);
    }
    o += ", \"tags\": {";
    for (size_t i = 0; i < kHostAllocTagCount; ++i) {
        const HostAllocTagTotals v = t.tag_totals(i);
        o += std::string(i == 0 ? "" : ", ") + "\"" + host_alloc_tag_name(i) + "\": {\"live\": " + n(static_cast<uint64_t>(v.live)) +
             ", \"peak\": " + n(v.peak) + ", \"samples\": " + n(v.samples) + ", \"by_size\": {";
        for (size_t c = 0; c < kHostAllocSizeClasses; ++c)
            o += std::string(c == 0 ? "" : ", ") + "\"" + host_alloc_size_class_name(c) + "\": " + n(v.by_size[c]);
        o += "}}";
    }
    o += "}, \"top_sites\": [";
    const std::vector<HostAllocSite> sites = t.top_sites(24);
    for (size_t i = 0; i < sites.size(); ++i) {
        o += std::string(i == 0 ? "" : ", ") + "{\"tag\": \"" + host_alloc_tag_name(sites[i].tag) + "\", \"live\": " +
             n(static_cast<uint64_t>(sites[i].live)) + ", \"frames\": [";
        for (unsigned f = 0; f < sites[i].frames; ++f) {
            std::string d;
            if (describe != nullptr) {
                d = describe(sites[i].addr[f]);
            } else {
                char buf[24];
                std::snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(sites[i].addr[f]));
                d = buf;
            }
            o += std::string(f == 0 ? "" : ", ") + "\"" + d + "\"";
        }
        o += "]}";
    }
    o += "]}";
    return o;
}

}  // namespace playgta6::os
