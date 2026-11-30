// Native executor: per-stage binding counts of a bind group / pipeline layout against the device's
// per-stage limits, GPU-independent. Dawn rejects a layout whose bindings in one shader stage exceed
// maxStorageBuffersPerShaderStage and friends, with error text that names no shader. This model
// counts the bindings per stage and class (what Dawn counts across all groups of a pipeline layout)
// and keeps a deduplicated table of the pipelines that exceed a limit, keyed by their shader hashes,
// for the boot report. Diagnosis only: nothing here changes what is sent to Dawn.
// tests/test_native_exec_model.cpp runs it on every host build.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "gpu/native_exec/reflection_model.h"

namespace playgta6::gpu::native_exec::layout_limits {

enum class Cls : uint8_t { StorageBuffer, StorageTexture, UniformBuffer, Sampler, SampledTexture };
inline constexpr size_t kClsCount = 5;
inline constexpr size_t kStageCount = 3;  // vertex, fragment, compute: bit i of a visibility mask

inline const char* cls_name(Cls c) {
    static const char* k[kClsCount] = {"storage_buffers", "storage_textures", "uniform_buffers", "samplers", "sampled_textures"};
    return k[static_cast<size_t>(c)];
}
inline const char* stage_name(size_t s) {
    static const char* k[kStageCount] = {"vertex", "fragment", "compute"};
    return s < kStageCount ? k[s] : "";
}

// maxXPerShaderStage per class (WebGPU defaults until the device's are read).
struct Limits {
    std::array<uint32_t, kClsCount> per_class = {8, 4, 12, 16, 16};
    uint32_t of(Cls c) const { return per_class[static_cast<size_t>(c)]; }
};

// Bindings per stage and class. A binding visible to several stages counts in each.
struct StageCounts {
    std::array<std::array<uint32_t, kClsCount>, kStageCount> n{};

    void add(uint32_t visibility, Cls c) {
        for (size_t s = 0; s < kStageCount; ++s)
            if (visibility & (1u << s)) ++n[s][static_cast<size_t>(c)];
    }
    void add(const StageCounts& o) {
        for (size_t s = 0; s < kStageCount; ++s)
            for (size_t c = 0; c < kClsCount; ++c) n[s][c] += o.n[s][c];
    }
    // Reflection layout entry (an external texture has no class of its own here: it is sampled).
    void add(const reflect::LayoutEntryDesc& e) {
        using K = reflect::LayoutEntryDesc::Kind;
        switch (e.kind) {
            case K::Buffer: add(e.visibility, e.buffer_type == 0 ? Cls::UniformBuffer : Cls::StorageBuffer); break;
            case K::Sampler: add(e.visibility, Cls::Sampler); break;
            case K::Texture:
            case K::ExternalTexture: add(e.visibility, Cls::SampledTexture); break;
            case K::StorageTexture: add(e.visibility, Cls::StorageTexture); break;
        }
    }
    template <class Groups>
    static StageCounts of_groups(const Groups& groups) {
        StageCounts c;
        for (const auto& g : groups)
            for (const auto& e : g) c.add(e);
        return c;
    }
};

// One pipeline identity that exceeded one limit in one stage.
struct OverLimitRow {
    enum class Source : uint8_t { Layout, Reflection };  // the layout handed to Dawn / the shaders' own bindings
    bool compute = false;
    std::array<uint64_t, 2> hashes{};  // {vs, fs} or {cs, 0}; 0 = none
    uint8_t stage = 0;                 // bit index of the visibility mask
    Cls cls = Cls::StorageBuffer;
    Source source = Source::Layout;
    uint32_t needed = 0;
    uint32_t limit = 0;
    uint64_t pipelines = 0;  // pipeline creations that hit this row
    uint32_t over() const { return needed - limit; }
};

class OverLimitTable {
public:
    static constexpr size_t kMaxRows = 4096;

    // Checks `counts` against `limits` for the stages in `stage_mask`; every exceeded class becomes
    // (or updates) a row. Returns how many classes were over.
    size_t note(bool compute, std::array<uint64_t, 2> hashes, uint32_t stage_mask, const StageCounts& counts, const Limits& limits,
                OverLimitRow::Source source) {
        size_t over = 0;
        for (size_t s = 0; s < kStageCount; ++s) {
            if (!(stage_mask & (1u << s))) continue;
            for (size_t c = 0; c < kClsCount; ++c) {
                const uint32_t need = counts.n[s][c], lim = limits.of(static_cast<Cls>(c));
                if (need <= lim) continue;
                ++over;
                const Key key{compute, hashes, static_cast<uint8_t>(s), static_cast<uint8_t>(c), static_cast<uint8_t>(source)};
                auto it = rows_.find(key);
                if (it == rows_.end()) {
                    if (rows_.size() >= kMaxRows) {
                        ++dropped_;
                        continue;
                    }
                    OverLimitRow r;
                    r.compute = compute;
                    r.hashes = hashes;
                    r.stage = static_cast<uint8_t>(s);
                    r.cls = static_cast<Cls>(c);
                    r.source = source;
                    it = rows_.emplace(key, r).first;
                }
                OverLimitRow& r = it->second;
                r.needed = std::max(r.needed, need);
                r.limit = lim;
                ++r.pipelines;
            }
        }
        return over;
    }

    size_t rows() const { return rows_.size(); }
    uint64_t dropped() const { return dropped_; }  // new rows refused once kMaxRows was reached

    // Largest excess first, then largest need, then by hash for a stable order.
    std::vector<OverLimitRow> sorted() const {
        std::vector<OverLimitRow> v;
        v.reserve(rows_.size());
        for (const auto& kv : rows_) v.push_back(kv.second);
        std::sort(v.begin(), v.end(), [](const OverLimitRow& a, const OverLimitRow& b) {
            if (a.over() != b.over()) return a.over() > b.over();
            if (a.needed != b.needed) return a.needed > b.needed;
            return std::make_tuple(a.hashes, a.stage, a.cls, a.source) < std::make_tuple(b.hashes, b.stage, b.cls, b.source);
        });
        return v;
    }

    // `[{"vs": "0x..", "fs": "0x..", "stage": "fragment", "type": "uniform_buffers", "needed": 17, "limit": 12,
    //    "over": 5, "source": "layout", "pipelines": 3}, ...]`, sorted().
    std::string json() const {
        std::string j = "[";
        bool first = true;
        for (const OverLimitRow& r : sorted()) {
            if (!first) j += ", ";
            first = false;
            j += "{";
            if (r.compute) {
                j += "\"cs\": \"" + reflect::format_hash(r.hashes[0]) + "\"";
            } else {
                j += "\"vs\": \"" + reflect::format_hash(r.hashes[0]) + "\", \"fs\": ";
                j += r.hashes[1] ? "\"" + reflect::format_hash(r.hashes[1]) + "\"" : "null";
            }
            j += std::string(", \"stage\": \"") + stage_name(r.stage) + "\", \"type\": \"" + cls_name(r.cls) +
                 "\", \"needed\": " + std::to_string(r.needed) + ", \"limit\": " + std::to_string(r.limit) +
                 ", \"over\": " + std::to_string(r.over()) + ", \"source\": \"" +
                 (r.source == OverLimitRow::Source::Layout ? "layout" : "reflection") + "\", \"pipelines\": " +
                 std::to_string(r.pipelines) + "}";
        }
        return j + "]";
    }

private:
    using Key = std::tuple<bool, std::array<uint64_t, 2>, uint8_t, uint8_t, uint8_t>;
    std::map<Key, OverLimitRow> rows_;
    uint64_t dropped_ = 0;
};

}  // namespace playgta6::gpu::native_exec::layout_limits
