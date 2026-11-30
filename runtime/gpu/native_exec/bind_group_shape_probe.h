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

#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace playgta6::gpu::native_exec {

struct BgShapeEntry {
    uint32_t binding = 0;
    const void* buffer = nullptr;
    uint64_t offset = 0, size = 0;
    const void* sampler = nullptr;
    const void* view = nullptr;
    uint8_t buffer_type = 0xff;  // 0 uniform, 1 storage, 2 read-only storage, 0xff not a buffer entry
    bool dynamic = false;        // the layout entry already has a dynamic offset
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

    void frame(uint64_t present) {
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
};

}  // namespace playgta6::gpu::native_exec
