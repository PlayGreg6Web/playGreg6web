#pragma once
// Native executor: bounded storage-texture dummy fallback diagnostic & hint model.
//
// Tracks EVERY path where a storage-texture binding (explicit v2 bind group or layout:'auto'/fitted
// remap) falls back to an executor dummy texture, classifying the exact reason so lighting/post-fx
// UAV outputs can never be silently dropped without a diagnostic or `storage_format_hints` entry.
// Pure C++20 (no WebGPU/Dawn headers); unit-tested directly.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

#include "gpu/native_exec/layout_model.h"
#include "gpu/storage_texture_census.h"

namespace playgta6::gpu::native_exec {

enum class StorageTexDummyReason : uint8_t {
    NullResourceId = 0,       // stream passed resource_id == 0 (unresolved descriptor or bridge nulled)
    KindMismatch = 1,         // non-texture resource bound to storage texture slot
    DimUnfixable = 2,         // texture dimension cannot match layout entry view_dim (e.g. 2d vs 3d)
    RangeUnfixable = 3,       // view mip/layer range out of bounds
    FormatUnsupported = 4,    // resolve_storage_format() unsupported on this device
    FormatMismatch = 5,       // texture format disagrees with layout entry storage_format
    MissingStorageUsage = 6,  // texture lacks StorageBinding usage
    ViewCreateFailed = 7,     // texture_view() returned null
    RemapNoMatch = 8,         // layout:'auto'/by_binding remap picked Dummy with no matching resource
    Count = 9,
};

inline const char* storage_tex_dummy_reason_name(StorageTexDummyReason r) noexcept {
    switch (r) {
        case StorageTexDummyReason::NullResourceId: return "null_resource_id";
        case StorageTexDummyReason::KindMismatch: return "kind_mismatch";
        case StorageTexDummyReason::DimUnfixable: return "dim_unfixable";
        case StorageTexDummyReason::RangeUnfixable: return "range_unfixable";
        case StorageTexDummyReason::FormatUnsupported: return "format_unsupported";
        case StorageTexDummyReason::FormatMismatch: return "format_mismatch";
        case StorageTexDummyReason::MissingStorageUsage: return "missing_storage_usage";
        case StorageTexDummyReason::ViewCreateFailed: return "view_create_failed";
        case StorageTexDummyReason::RemapNoMatch: return "remap_no_match";
        case StorageTexDummyReason::Count: break;
    }
    return "unknown";
}

// Recommended WebGPU storage format code for a mismatched storage texture view (mirrors
// depth_twin_helpers.h `recommended_storage_hint_format` without pulling bridge headers).
inline uint8_t native_recommended_storage_format(uint8_t fmt) noexcept {
    switch (fmt) {
        case 23: return 22;  // rgba8unorm-srgb -> rgba8unorm
        case 28: return 27;  // bgra8unorm-srgb -> bgra8unorm
        case 3: case 7: return 14;   // r8uint/r16uint -> r32uint
        case 4: case 8: return 15;   // r8sint/r16sint -> r32sint
        case 12: case 19: return 33; // rg8uint/rg16uint -> rg32uint
        case 13: case 20: return 34; // rg8sint/rg16sint -> rg32sint
        case 30: return 38;          // rgb10a2uint -> rgba16uint
        case 9: case 21: case 31: case 32: case 5: case 17: case 36: case 6: case 18: case 37:
            return 40;               // r16f/rg16f/rgb10a2unorm/rg11b10ufloat/norm16 -> rgba16float
        case 2: case 11: return 24;  // r8snorm/rg8snorm -> rgba8snorm
        default: return fmt;
    }
}

struct ExplicitStorageTexCheck {
    bool dummy = false;
    StorageTexDummyReason reason = StorageTexDummyReason::FormatUnsupported;
    bool emit_format_hint = false;
    uint8_t recommended_format = 0;
};

// Classifies whether an explicit v2 StorageTexture binding can be bound directly or must fall back
// to dummy, and whether a `storage_format_hints` entry should be emitted.
inline ExplicitStorageTexCheck check_explicit_storage_tex(bool has_storage_usage, bool format_supported,
                                                          uint8_t resolved_format, uint8_t tex_format,
                                                          uint8_t declared_format) noexcept {
    ExplicitStorageTexCheck out{};
    const uint8_t rec = native_recommended_storage_format(resolved_format ? resolved_format : tex_format);
    const bool fmt_mismatch = declared_format != 0 && resolved_format != 0 && resolved_format != declared_format;
    const bool rec_differs = declared_format != 0 && rec != 0 && rec != declared_format;
    if (!has_storage_usage) {
        out.dummy = true;
        out.reason = StorageTexDummyReason::MissingStorageUsage;
        out.emit_format_hint = rec_differs;
        out.recommended_format = rec;
        return out;
    }
    if (!format_supported || resolved_format == 0) {
        out.dummy = true;
        out.reason = StorageTexDummyReason::FormatUnsupported;
        out.emit_format_hint = rec_differs;
        out.recommended_format = rec;
        return out;
    }
    if (fmt_mismatch) {
        out.dummy = true;
        out.reason = StorageTexDummyReason::FormatMismatch;
        out.emit_format_hint = rec_differs;
        out.recommended_format = rec;
        return out;
    }
    return out;
}

struct RemapStorageTexDiag {
    StorageTexDummyReason reason = StorageTexDummyReason::RemapNoMatch;
    uint8_t tex_format = 0;
    uint8_t tex_dim = 0;
    uint8_t declared_format = 0;
    uint8_t recommended_format = 0;
    bool emit_format_hint = false;
};

// Diagnoses why `RemapPicker` returned `Dummy` for a `WgslBindingKind::StorageTexture` binding.
inline RemapStorageTexDiag diagnose_remap_storage_tex_dummy(const std::vector<RemapResource>& av,
                                                            const WgslBinding& b, bool by_binding) noexcept {
    RemapStorageTexDiag out{};
    out.declared_format = b.storage_format.empty() ? 0 : format_code_by_name(b.storage_format);
    const RemapResource* cand = nullptr;
    for (const RemapResource& r : av) {
        if (r.is_dummy) continue;
        if (r.binding == b.binding) {
            cand = &r;
            break;
        }
    }
    if (!cand && !by_binding) {
        for (const RemapResource& r : av) {
            if (!r.is_dummy && r.kind == WgslBindingKind::StorageTexture) {
                cand = &r;
                break;
            }
        }
    }
    if (!cand) {
        out.reason = by_binding ? StorageTexDummyReason::NullResourceId : StorageTexDummyReason::RemapNoMatch;
        return out;
    }
    out.tex_format = cand->format.value_or(0);
    out.tex_dim = cand->view_dim.value_or(0);
    out.recommended_format = native_recommended_storage_format(out.tex_format);
    if (cand->kind != WgslBindingKind::StorageTexture) {
        out.reason = StorageTexDummyReason::KindMismatch;
        return out;
    }
    if (cand->texture_usage && (*cand->texture_usage & kRemapTextureUsageStorage) == 0) {
        out.reason = StorageTexDummyReason::MissingStorageUsage;
        out.emit_format_hint =
            out.declared_format != 0 && out.recommended_format != 0 && out.recommended_format != out.declared_format;
        return out;
    }
    if (cand->view_dim && *cand->view_dim != b.view_dim) {
        out.reason = StorageTexDummyReason::DimUnfixable;
        return out;
    }
    if (cand->format && !b.storage_format.empty() && format_info(*cand->format).name != b.storage_format) {
        out.reason = StorageTexDummyReason::FormatMismatch;
        out.emit_format_hint =
            out.declared_format != 0 && out.recommended_format != 0 && out.recommended_format != out.declared_format;
        return out;
    }
    out.reason = StorageTexDummyReason::RemapNoMatch;
    return out;
}

struct StorageTexDummyKey {
    uint64_t pipeline_hash = 0;
    uint32_t layout_id = 0;
    uint32_t binding = 0;
    StorageTexDummyReason reason = StorageTexDummyReason::NullResourceId;
    uint8_t tex_format = 0;
    uint8_t declared_format = 0;
    uint8_t tex_dim = 0;
    uint8_t layout_dim = 0;

    bool operator==(const StorageTexDummyKey&) const noexcept = default;
};

struct StorageTexDummyKeyHash {
    size_t operator()(const StorageTexDummyKey& k) const noexcept {
        uint64_t h = k.pipeline_hash * 0x9E3779B97F4A7C15ull;
        auto mix = [&](uint64_t v) { h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2); };
        mix((uint64_t{k.layout_id} << 32) | k.binding);
        mix(uint64_t{static_cast<uint8_t>(k.reason)} | (uint64_t{k.tex_format} << 8) |
            (uint64_t{k.declared_format} << 16) | (uint64_t{k.tex_dim} << 24) | (uint64_t{k.layout_dim} << 32));
        return static_cast<size_t>(h);
    }
};

struct StorageTexDummyStat {
    uint64_t hits = 0;
    uint32_t sample_tex_id = 0;
};

struct StorageTexDummyEntry {
    StorageTexDummyKey key;
    StorageTexDummyStat stat;
};

class StorageTexDummyTracker {
public:
    static constexpr size_t kMaxEntries = 128;

    void record(const StorageTexDummyKey& key, uint32_t sample_tex_id) {
        ++total_;
        const size_t ri = static_cast<size_t>(key.reason);
        if (ri < by_reason_.size()) ++by_reason_[ri];
        auto it = entries_.find(key);
        if (it == entries_.end()) {
            if (entries_.size() >= kMaxEntries) {
                ++dropped_;
                return;
            }
            it = entries_.emplace(key, StorageTexDummyStat{0, sample_tex_id}).first;
        }
        ++it->second.hits;
        if (it->second.sample_tex_id == 0 && sample_tex_id != 0) it->second.sample_tex_id = sample_tex_id;
    }

    uint64_t total() const noexcept { return total_; }
    uint64_t dropped() const noexcept { return dropped_; }
    uint64_t count_reason(StorageTexDummyReason r) const noexcept {
        const size_t i = static_cast<size_t>(r);
        return i < by_reason_.size() ? by_reason_[i] : 0;
    }

    std::vector<StorageTexDummyEntry> top_n(size_t n = 16) const {
        std::vector<StorageTexDummyEntry> out;
        out.reserve(entries_.size());
        for (const auto& [k, s] : entries_) out.push_back(StorageTexDummyEntry{k, s});
        std::sort(out.begin(), out.end(), [](const StorageTexDummyEntry& a, const StorageTexDummyEntry& b) {
            if (a.stat.hits != b.stat.hits) return a.stat.hits > b.stat.hits;
            if (a.key.pipeline_hash != b.key.pipeline_hash) return a.key.pipeline_hash > b.key.pipeline_hash;
            return a.key.binding < b.key.binding;
        });
        if (out.size() > n) out.resize(n);
        return out;
    }

    std::string json(size_t n = 16) const {
        std::string j = "{\"total\": " + std::to_string(total_) + ", \"dropped\": " + std::to_string(dropped_) +
                        ", \"by_reason\": {";
        for (size_t i = 0; i < by_reason_.size(); ++i) {
            j += (i ? ", \"" : "\"");
            j += storage_tex_dummy_reason_name(static_cast<StorageTexDummyReason>(i));
            j += "\": " + std::to_string(by_reason_[i]);
        }
        j += "}, \"top\": [";
        const std::vector<StorageTexDummyEntry> rows = top_n(n);
        char buf[384];
        for (size_t i = 0; i < rows.size(); ++i) {
            const StorageTexDummyKey& k = rows[i].key;
            const StorageTexDummyStat& s = rows[i].stat;
            std::snprintf(
                buf, sizeof buf,
                "%s{\"pipeline_hash\": \"0x%016llx\", \"layout_id\": %u, \"binding\": %u, \"reason\": \"%s\", "
                "\"tex_format\": \"%s\", \"declared_format\": \"%s\", \"tex_dim\": %u, \"layout_dim\": %u, "
                "\"hits\": %llu, \"sample_tex_id\": %u}",
                i ? ", " : "", static_cast<unsigned long long>(k.pipeline_hash), k.layout_id, k.binding,
                storage_tex_dummy_reason_name(k.reason),
                format_valid(k.tex_format) ? format_info(k.tex_format).name : "none",
                format_valid(k.declared_format) ? format_info(k.declared_format).name : "none",
                static_cast<unsigned>(k.tex_dim), static_cast<unsigned>(k.layout_dim),
                static_cast<unsigned long long>(s.hits), s.sample_tex_id);
            j += buf;
        }
        j += "]}";
        return j;
    }

    void clear() {
        entries_.clear();
        by_reason_.fill(0);
        total_ = 0;
        dropped_ = 0;
    }

private:
    std::unordered_map<StorageTexDummyKey, StorageTexDummyStat, StorageTexDummyKeyHash> entries_;
    std::array<uint64_t, static_cast<size_t>(StorageTexDummyReason::Count)> by_reason_{};
    uint64_t total_ = 0;
    uint64_t dropped_ = 0;
};

inline void emit_native_storage_format_hint(uint64_t shader_hash, uint8_t stage, uint8_t group, uint32_t binding,
                                            uint8_t wgpu_format, uint8_t declared_format,
                                            uint8_t recommended_format) {
    if (declared_format == 0 || recommended_format == 0 || declared_format == recommended_format) return;
    playgta6::gpu::StorageFormatHint h{};
    h.shader_hash = shader_hash;
    h.stage = stage;
    h.group = group;
    h.binding = binding;
    h.wgpu_format = wgpu_format;
    h.declared_storage_format = declared_format;
    h.recommended_storage_format = recommended_format;
    h.kind = playgta6::gpu::StorageFormatHintKind::FormatMismatch;
    h.hits = 1;
    playgta6::gpu::note_storage_format_hint(h);
}

inline std::unordered_map<const void*, StorageTexDummyTracker>& storage_tex_dummies_map() {
    static std::unordered_map<const void*, StorageTexDummyTracker> map;
    return map;
}

inline StorageTexDummyTracker& storage_tex_dummies_for(const void* owner) {
    auto& map = storage_tex_dummies_map();
    if (map.size() >= 64 && map.find(owner) == map.end()) map.clear();
    return map[owner];
}

inline void erase_storage_tex_dummies_for(const void* owner) {
    if (owner) storage_tex_dummies_map().erase(owner);
}

}  // namespace playgta6::gpu::native_exec
