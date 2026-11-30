#pragma once

// Temporary measurement (PR #2585 follow-up): how does each Dawn bind group the executor creates differ from
// the closest of the last few groups created with the same layout? Classes, checked in this order:
//   texture  - a sampler or texture view differs
//   buffer   - a bound buffer object differs (samplers / views the same)
//   size     - the same buffers, a binding size differs
//   offset   - the same buffers and sizes, only buffer offsets differ (dynamic offsets would serve it)
//   ident    - every entry the same
//   first    - no earlier group with the layout
// Counters are cumulative; the caller logs them and diffs over the window it cares about.
//
// BgOriginProbe (below): where the bound buffers come from (guest origin, size, usage, region) in heavy frames,
// and how many groups a content-keyed cache would find if each region were one Dawn buffer bound with dynamic
// offsets.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gpu/buffer_origin_probe.h"

namespace playgta6::gpu::native_exec {

struct BgShapeEntry {
    uint32_t binding = 0;
    const void* buffer = nullptr;
    uint64_t offset = 0, size = 0;
    const void* sampler = nullptr;
    const void* view = nullptr;
    uint8_t buffer_type = 0xff;  // 0 uniform, 1 storage, 2 read-only storage, 0xff not a buffer entry
    bool dynamic = false;        // the layout entry already has a dynamic offset
    // Origin (buffer entries only): the stream resource id, whether the entry is an executor dummy / a padded twin,
    // the title's usage flags and the Dawn buffer's size.
    uint32_t res_id = 0;
    bool dummy = false, twin = false;
    uint32_t usage = 0;
    uint64_t bsize = 0;
};

// ---- origin of the bound buffers (heavy frames only) ----
//
// Per frame: the distinct Dawn buffers bound, each with its origin (BufferOriginRegistry: kind, VA, heap), size,
// usage and bindings. Regions: placed resources are slices of their heap (one region per heap); every other tagged
// buffer with a VA joins the VA-adjacent buffers of its kind (gap 0 / 64 KiB / 16 MiB). The reuse estimate: the
// share of groups whose content key was already seen (this frame / since the start) when each region were one Dawn
// buffer bound with dynamic offsets (layouts that fit 10 dynamic uniform / 4 dynamic storage entries, 256-aligned
// offsets) against today's key (buffer object + offsets) and against dynamic offsets over today's buffers.
class BgOriginProbe {
public:
    static constexpr int kGaps = 3;
    static constexpr uint64_t kGapBytes[kGaps] = {0, 64ull << 10, 16ull << 20};
    static constexpr int kDummy = static_cast<int>(playgta6::gpu::BufOrigin::kCount);
    static constexpr int kTwin = kDummy + 1, kUnknown = kDummy + 2, kKinds = kDummy + 3;
    static constexpr int kVariants = 2 + kGaps;  // A today, C dynamic offsets per buffer, B_g per region
    static constexpr uint32_t kMaxDynUniform = 10, kMaxDynStorage = 4;

    static const char* kind_name(int k) {
        if (k == kDummy) return "dummy";
        if (k == kTwin) return "padded_twin";
        if (k == kUnknown) return "untracked_id";
        return playgta6::gpu::buf_origin_name(static_cast<playgta6::gpu::BufOrigin>(k));
    }

    BgOriginProbe() {
        const char* v = std::getenv("PG6_BG_SHAPE_HEAVY");
        heavy_groups_ = v && *v ? std::strtoull(v, nullptr, 10) : 3000;
    }

    struct RegionRef {
        uint64_t key = 0, base = 0;
    };
    struct FrameBuf {
        int kind = kUnknown;
        uint64_t va = 0, bsize = 0, heap_base = 0;
        uint32_t usage = 0, res_id = 0;
        uint64_t bindings = 0, uniform_bindings = 0, storage_bindings = 0;
        RegionRef region[kGaps];
    };
    struct RegionAcc {
        int kind = 0;
        uint64_t lo = ~0ull, hi = 0, bindings = 0, frames = 0, max_bufs = 0;
    };

    // At a present boundary (before the first group of the new present).
    void frame(uint64_t present) {
        if (present == present_) return;
        if (present_ != ~0ull) end_frame();
        present_ = present;
        if (playgta6::gpu::BufferOriginRegistry::generation() != snap_gen_) build_snapshot();
    }

    // One group; `layout_uniform / layout_storage` are the layout's buffer entries by type.
    void add(const void* layout, const std::vector<BgShapeEntry>& g, uint32_t layout_uniform, uint32_t layout_storage) {
        ++frame_groups_;
        const bool fits = layout_uniform <= kMaxDynUniform && layout_storage <= kMaxDynStorage;
        uint64_t h[kVariants];
        for (uint64_t& x : h) x = mix(0x9e3779b97f4a7c15ull, reinterpret_cast<uintptr_t>(layout));
        for (const BgShapeEntry& e : g) {
            const uint64_t tail =
                mix(mix(e.binding, reinterpret_cast<uintptr_t>(e.sampler)), reinterpret_cast<uintptr_t>(e.view));
            if (!e.buffer) {
                for (uint64_t& x : h) x = mix(x, tail);
                continue;
            }
            FrameBuf& fb = frame_buf(e);
            ++fb.bindings;
            if (e.buffer_type == 0) ++fb.uniform_bindings;
            else ++fb.storage_bindings;
            const uint64_t base = mix(tail, e.size);
            const uint64_t bp = reinterpret_cast<uintptr_t>(e.buffer);
            h[0] = mix(h[0], mix(mix(base, bp), e.offset));
            const bool dyn_c = fits && !(e.offset & 255);
            h[1] = mix(h[1], mix(mix(base, bp), dyn_c ? 0 : e.offset + 1));
            for (int gi = 0; gi < kGaps; ++gi) {
                const RegionRef& r = fb.region[gi];
                const uint64_t off = r.base ? fb.va - r.base + e.offset : e.offset;
                const bool dyn = fits && !(off & 255);
                h[2 + gi] = mix(h[2 + gi], mix(mix(base, r.key), dyn ? 0 : off + 1));
            }
        }
        for (int v = 0; v < kVariants; ++v) {
            if (!frame_set_[v].insert(h[v]).second) ++frame_hit_[v];
            if (!life_set_[v].insert(h[v]).second) ++life_hit_[v];
            if (life_set_[v].size() > 6'000'000) life_set_[v].clear();
        }
    }

    void print(const char* tag) const {
        auto u = [](uint64_t v) { return static_cast<unsigned long long>(v); };
        const double f = heavy_frames_ ? static_cast<double>(heavy_frames_) : 1.0;
        std::fprintf(stderr, "[bg_origin] %s heavy_frames=%llu (>= %llu groups/frame) groups/frame=%.0f\n", tag,
                     u(heavy_frames_), u(heavy_groups_), heavy_groups_sum_ / f);
        for (int k = 0; k < kKinds; ++k) {
            const KindAcc& a = kind_[k];
            if (!a.bufs) continue;
            uint32_t top_usage = 0;
            uint64_t top_n = 0;
            for (const auto& kv : a.usage)
                if (kv.second > top_n) top_n = kv.second, top_usage = kv.first;
            std::fprintf(stderr,
                         "[bg_origin]   %-18s bufs/frame=%.1f bind/frame=%.1f (uniform %.1f storage %.1f) avg_bytes=%llu max_bytes=%llu usage=0x%x sizes(<4K/<64K/<1M/<16M/>=16M)=%llu/%llu/%llu/%llu/%llu\n",
                         kind_name(k), a.bufs / f, a.bindings / f, a.uniform / f, a.storage / f, u(a.bytes / a.bufs),
                         u(a.max_bytes), top_usage, u(a.size_hist[0]), u(a.size_hist[1]), u(a.size_hist[2]),
                         u(a.size_hist[3]), u(a.size_hist[4]));
        }
        std::fprintf(stderr, "[bg_origin]   distinct buffers/frame=%.1f (max %llu), placed heaps/frame=%.1f\n", bufs_sum_ / f,
                     u(bufs_max_), heaps_sum_ / f);
        for (int gi = 0; gi < kGaps; ++gi)
            std::fprintf(stderr,
                         "[bg_origin]   regions gap=%lluK: regions/frame=%.1f bufs/region=%.2f max_span_bytes=%llu avg_sum_span_bytes/frame=%llu regions_span_over_1GiB/frame=%.2f\n",
                         u(kGapBytes[gi] >> 10), reg_sum_[gi] / f, reg_sum_[gi] > 0 ? bufs_sum_ / reg_sum_[gi] : 0.0,
                         u(span_max_[gi]), u(static_cast<uint64_t>(span_sum_[gi] / f)), reg_big_[gi] / f);
        static const char* const vn[kVariants] = {"A_today(buffer,offset)", "C_dyn_per_buffer", "B_region_gap0",
                                                  "B_region_gap64K", "B_region_gap16M"};
        for (int v = 0; v < kVariants; ++v)
            std::fprintf(stderr, "[bg_origin]   reuse %-24s same_frame_hit=%.1f%% lifetime_hit=%.1f%% (heavy groups %llu)\n",
                         vn[v], heavy_groups_sum_ > 0 ? 100.0 * heavy_frame_hit_[v] / heavy_groups_sum_ : 0.0,
                         heavy_groups_sum_ > 0 ? 100.0 * heavy_life_hit_[v] / heavy_groups_sum_ : 0.0,
                         u(static_cast<uint64_t>(heavy_groups_sum_)));
        std::vector<std::pair<uint64_t, const RegionAcc*>> top;
        for (const auto& kv : top_regions_) top.emplace_back(kv.second.bindings, &kv.second);
        std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (size_t i = 0; i < top.size() && i < 8; ++i) {
            const RegionAcc& r = *top[i].second;
            std::fprintf(stderr,
                         "[bg_origin]   top_region#%zu(gap64K) kind=%s bind/frame=%.1f frames=%llu max_bufs=%llu span_bytes=%llu\n",
                         i, kind_name(r.kind), r.bindings / f, u(r.frames), u(r.max_bufs), u(r.hi > r.lo ? r.hi - r.lo : 0));
        }
        std::fflush(stderr);
    }

private:
    struct KindAcc {
        uint64_t bufs = 0, bindings = 0, uniform = 0, storage = 0, bytes = 0, max_bytes = 0;
        uint64_t size_hist[5] = {};
        std::map<uint32_t, uint64_t> usage;  // bindings by usage flags
    };

    static uint64_t mix(uint64_t h, uint64_t v) {
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        return h;
    }

    // Region of every registered buffer, from the registry as it is at the frame start.
    void build_snapshot() {
        struct R {
            uint32_t id;
            playgta6::gpu::BufOriginRec r;
        };
        std::vector<R> all;
        playgta6::gpu::BufferOriginRegistry::for_each(
            [&](uint32_t id, const playgta6::gpu::BufOriginRec& r) { all.push_back({id, r}); });
        std::sort(all.begin(), all.end(), [](const R& a, const R& b) {
            return a.r.kind != b.r.kind ? a.r.kind < b.r.kind : a.r.va != b.r.va ? a.r.va < b.r.va : a.id < b.id;
        });
        for (int gi = 0; gi < kGaps; ++gi) {
            by_id_[gi].clear();
            size_t i = 0;
            while (i < all.size()) {
                const R& first = all[i];
                if (first.r.va == 0) {  // no VA (relocation chunks, rings): its own region
                    by_id_[gi][first.id] = {first.id | (1ull << 62), 0};
                    ++i;
                    continue;
                }
                size_t j = i;
                if (first.r.kind == playgta6::gpu::BufOrigin::ResPlaced) {  // a heap is a region
                    while (j < all.size() && all[j].r.kind == first.r.kind) {
                        if (all[j].r.heap_base != first.r.heap_base) break;
                        by_id_[gi][all[j].id] = {first.r.heap_base | (1ull << 61), first.r.heap_base};
                        ++j;
                    }
                    i = j;
                    continue;
                }
                uint64_t end = first.r.va + first.r.size;
                while (j < all.size() && all[j].r.kind == first.r.kind && all[j].r.va != 0 &&
                       all[j].r.va <= end + kGapBytes[gi]) {
                    end = std::max(end, all[j].r.va + all[j].r.size);
                    by_id_[gi][all[j].id] = {first.r.va | (static_cast<uint64_t>(first.r.kind) << 56), first.r.va};
                    ++j;
                }
                i = j;
            }
        }
        snap_gen_ = playgta6::gpu::BufferOriginRegistry::generation();
    }

    FrameBuf& frame_buf(const BgShapeEntry& e) {
        auto ins = bufs_.try_emplace(e.buffer);
        FrameBuf& fb = ins.first->second;
        if (!ins.second) return fb;
        fb.bsize = e.bsize;
        fb.usage = e.usage;
        fb.res_id = e.res_id;
        playgta6::gpu::BufOriginRec r;
        if (e.dummy) {
            fb.kind = kDummy;
        } else if (e.twin) {
            fb.kind = kTwin;
        } else if (playgta6::gpu::BufferOriginRegistry::lookup(e.res_id, r)) {
            fb.kind = static_cast<int>(r.kind);
            fb.va = r.va;
            fb.heap_base = r.heap_base;
        } else {
            fb.kind = kUnknown;
        }
        for (int gi = 0; gi < kGaps; ++gi) {
            const auto it = by_id_[gi].find(e.res_id);
            if (it != by_id_[gi].end() && fb.kind < kDummy) fb.region[gi] = it->second;
            else fb.region[gi] = {reinterpret_cast<uintptr_t>(e.buffer), 0};  // its own Dawn buffer
        }
        return fb;
    }

    void end_frame() {
        const bool heavy = frame_groups_ >= heavy_groups_;
        if (heavy) {
            ++heavy_frames_;
            heavy_groups_sum_ += static_cast<double>(frame_groups_);
            for (int v = 0; v < kVariants; ++v) heavy_frame_hit_[v] += frame_hit_[v], heavy_life_hit_[v] += life_hit_[v];
            bufs_sum_ += static_cast<double>(bufs_.size());
            if (bufs_.size() > bufs_max_) bufs_max_ = bufs_.size();
            std::unordered_set<uint64_t> heaps;
            for (const auto& kv : bufs_) {
                const FrameBuf& fb = kv.second;
                KindAcc& a = kind_[fb.kind];
                ++a.bufs;
                a.bindings += fb.bindings, a.uniform += fb.uniform_bindings, a.storage += fb.storage_bindings;
                a.bytes += fb.bsize;
                if (fb.bsize > a.max_bytes) a.max_bytes = fb.bsize;
                a.size_hist[fb.bsize < (4u << 10)    ? 0
                            : fb.bsize < (64u << 10) ? 1
                            : fb.bsize < (1u << 20)  ? 2
                            : fb.bsize < (16u << 20) ? 3
                                                     : 4]++;
                a.usage[fb.usage] += fb.bindings;
                if (fb.kind == static_cast<int>(playgta6::gpu::BufOrigin::ResPlaced)) heaps.insert(fb.heap_base);
            }
            heaps_sum_ += static_cast<double>(heaps.size());
            for (int gi = 0; gi < kGaps; ++gi) {
                struct Reg {
                    int kind = 0;
                    uint64_t lo = ~0ull, hi = 0, bindings = 0, bufs = 0;
                };
                std::unordered_map<uint64_t, Reg> regs;
                for (const auto& kv : bufs_) {
                    const FrameBuf& fb = kv.second;
                    Reg& r = regs[fb.region[gi].key];
                    r.kind = fb.kind;
                    if (fb.va) r.lo = std::min(r.lo, fb.va), r.hi = std::max(r.hi, fb.va + fb.bsize);
                    r.bindings += fb.bindings;
                    ++r.bufs;
                }
                reg_sum_[gi] += static_cast<double>(regs.size());
                for (const auto& kv : regs) {
                    const Reg& r = kv.second;
                    const uint64_t span = r.hi > r.lo ? r.hi - r.lo : 0;
                    span_sum_[gi] += static_cast<double>(span);
                    if (span > span_max_[gi]) span_max_[gi] = span;
                    if (span > (1ull << 30)) reg_big_[gi] += 1;
                    if (gi == 1 && r.bufs >= 2) {
                        RegionAcc& ra = top_regions_[kv.first];
                        ra.kind = r.kind;
                        ra.lo = std::min(ra.lo, r.lo), ra.hi = std::max(ra.hi, r.hi);
                        ra.bindings += r.bindings;
                        ++ra.frames;
                        if (r.bufs > ra.max_bufs) ra.max_bufs = r.bufs;
                    }
                }
            }
        }
        bufs_.clear();
        for (int v = 0; v < kVariants; ++v) frame_set_[v].clear(), frame_hit_[v] = life_hit_[v] = 0;
        frame_groups_ = 0;
        if (heavy && heavy_frames_ % 50 == 0) print("running");
    }

    uint64_t present_ = ~0ull, heavy_groups_ = 3000, frame_groups_ = 0, heavy_frames_ = 0, snap_gen_ = ~0ull;
    double heavy_groups_sum_ = 0, bufs_sum_ = 0, heaps_sum_ = 0;
    uint64_t bufs_max_ = 0;
    double reg_sum_[kGaps] = {}, span_sum_[kGaps] = {}, reg_big_[kGaps] = {};
    uint64_t span_max_[kGaps] = {};
    uint64_t frame_hit_[kVariants] = {}, life_hit_[kVariants] = {}, heavy_frame_hit_[kVariants] = {},
             heavy_life_hit_[kVariants] = {};
    std::unordered_set<uint64_t> frame_set_[kVariants], life_set_[kVariants];
    std::unordered_map<const void*, FrameBuf> bufs_;
    KindAcc kind_[kKinds];
    std::unordered_map<uint64_t, RegionAcc> top_regions_;
    std::unordered_map<uint32_t, RegionRef> by_id_[kGaps];
};

class BgShapeProbe {
public:
    enum Class { kFirst, kIdent, kOffset, kSize, kBuffer, kTexture, kClassCount };
    static constexpr size_t kHistory = 8;

    struct Stats {
        uint64_t groups = 0;
        std::array<uint64_t, kClassCount> cls{};
        uint64_t uniform_entries = 0, storage_entries = 0, ro_storage_entries = 0, other_entries = 0;
        uint64_t already_dynamic_entries = 0;
        // offset-class groups: the entries whose offset differs, by buffer type, and how many per group
        uint64_t off_uniform = 0, off_storage = 0, off_already_dynamic = 0;
        std::array<uint64_t, 6> off_per_group{};  // 1, 2, 3, 4, 5-8, >8
        uint64_t off_unaligned = 0;               // a differing offset not 256-aligned
        // offset-class groups that would also fit the default dynamic limits (<= 8 uniform, <= 4 storage
        // entries made dynamic: every buffer entry of the layout, the conservative design)
        uint64_t off_fit_all_buffers = 0;
        // frames (present boundaries): distinct buffers bound, and distinct buffers behind differing offsets
        uint64_t frames = 0, distinct_buffers_sum = 0, distinct_off_buffers_sum = 0;
        uint64_t distinct_buffers_max = 0, distinct_off_buffers_max = 0;
    };

    const Stats& stats() const { return stats_; }
    const BgOriginProbe& origin() const { return origin_; }

    void frame(uint64_t present) {
        origin_.frame(present);
        if (present == present_) return;
        present_ = present;
        if (!frame_buffers_.empty() || !frame_off_buffers_.empty()) {
            ++stats_.frames;
            stats_.distinct_buffers_sum += frame_buffers_.size();
            stats_.distinct_off_buffers_sum += frame_off_buffers_.size();
            if (frame_buffers_.size() > stats_.distinct_buffers_max) stats_.distinct_buffers_max = frame_buffers_.size();
            if (frame_off_buffers_.size() > stats_.distinct_off_buffers_max)
                stats_.distinct_off_buffers_max = frame_off_buffers_.size();
        }
        frame_buffers_.clear();
        frame_off_buffers_.clear();
    }

    Class add(const void* layout, const std::vector<BgShapeEntry>& g) {
        ++stats_.groups;
        uint32_t layout_uniform = 0, layout_storage = 0;
        for (const BgShapeEntry& e : g) {
            if (e.buffer_type == 0) ++stats_.uniform_entries, ++layout_uniform;
            else if (e.buffer_type == 1) ++stats_.storage_entries, ++layout_storage;
            else if (e.buffer_type == 2) ++stats_.ro_storage_entries, ++layout_storage;
            else ++stats_.other_entries;
            if (e.dynamic) ++stats_.already_dynamic_entries;
            if (e.buffer) frame_buffers_.insert(e.buffer);
        }
        origin_.add(layout, g, layout_uniform, layout_storage);
        Ring& r = rings_[layout];
        Class best = kFirst;
        size_t best_i = 0;
        for (size_t i = 0; i < r.n; ++i) {
            const Class c = classify(r.groups[i], g);
            if (best == kFirst || c < best) best = c, best_i = i;
            if (best == kIdent) break;
        }
        ++stats_.cls[best];
        if (best == kOffset) {
            const std::vector<BgShapeEntry>& prev = r.groups[best_i];
            uint32_t n = 0;
            for (size_t i = 0; i < g.size(); ++i) {
                if (g[i].offset == prev[i].offset) continue;
                ++n;
                if (g[i].buffer_type == 0) ++stats_.off_uniform;
                else ++stats_.off_storage;
                if (g[i].dynamic) ++stats_.off_already_dynamic;
                if ((g[i].offset | prev[i].offset) & 255) ++stats_.off_unaligned;
                frame_off_buffers_.insert(g[i].buffer);
            }
            ++stats_.off_per_group[n <= 4 ? (n ? n - 1 : 0) : n <= 8 ? 4 : 5];
            if (layout_uniform <= 8 && layout_storage <= 4) ++stats_.off_fit_all_buffers;
        }
        r.groups[r.next] = g;
        r.next = (r.next + 1) % kHistory;
        if (r.n < kHistory) ++r.n;
        return best;
    }

    static Class classify(const std::vector<BgShapeEntry>& a, const std::vector<BgShapeEntry>& b) {
        if (a.size() != b.size()) return kTexture;
        bool buf = false, size = false, off = false;
        for (size_t i = 0; i < a.size(); ++i) {
            const BgShapeEntry& x = a[i];
            const BgShapeEntry& y = b[i];
            if (x.binding != y.binding || x.sampler != y.sampler || x.view != y.view) return kTexture;
            if (x.buffer != y.buffer) buf = true;
            else if (x.size != y.size) size = true;
            else if (x.offset != y.offset) off = true;
        }
        return buf ? kBuffer : size ? kSize : off ? kOffset : kIdent;
    }

private:
    struct Ring {
        std::array<std::vector<BgShapeEntry>, kHistory> groups;
        size_t n = 0, next = 0;
    };
    std::unordered_map<const void*, Ring> rings_;
    std::unordered_set<const void*> frame_buffers_, frame_off_buffers_;
    uint64_t present_ = ~0ull;
    Stats stats_;
    BgOriginProbe origin_;
};

}  // namespace playgta6::gpu::native_exec
