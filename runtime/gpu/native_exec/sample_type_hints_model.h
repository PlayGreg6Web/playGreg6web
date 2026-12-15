// Sample-type hints (#663): the translator declares every non-depth texture `texture_*<f32>`, so a bind
// group that binds an integer view there (r32uint, rg32uint, ...) gets the entry's zero dummy
// (bind_group_sample_type_dummies). The draws / dispatches (direct and indirect) that use such a group, and
// an auto-layout group 0 remap that binds a dummy for it (RemapPicker::pick_integer_texture), record the stage, its
// group and binding (as the pack numbers it) and the view's integer sample type once, and the run writes
// them to `sample_type_hints.json`; `pack-rdna2 --sample-type-hints` reads that file and declares the
// slot `texture_*<u32|i32>`. Pure; no GPU involved.
#pragma once

#include <cstdint>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "gpu/native_exec/layout_model.h"
#include "gpu/native_exec/reflection_model.h"

namespace playgta6::gpu::native_exec {

// An entry of a bind group bound as its dummy because the view's integer sample type does not match the
// layout entry's: the binding and the view's format code.
struct SampleTypeDummy {
    uint32_t binding = 0;
    uint8_t format = 0;
};

// One stage slot that met an integer view. stage: 0 vertex, 1 fragment, 2 compute. sample_type: the
// view's (WgslSampleType::Uint / Sint).
struct SampleTypeHint {
    uint64_t hash = 0;
    uint8_t stage = 0;
    uint32_t group = 0;
    uint32_t binding = 0;
    WgslSampleType sample_type = WgslSampleType::Uint;
    uint8_t format = 0;
};

// The integer sample type of a format code (Uint / Sint), Float for any other format.
inline WgslSampleType integer_sample_type_of(uint8_t format) {
    if (!format_valid(format) || format_is_depth(format)) return WgslSampleType::Float;
    const WgslSampleType t = texture_sample_type(format, true);
    return t == WgslSampleType::Uint || t == WgslSampleType::Sint ? t : WgslSampleType::Float;
}

// True when a reflected stage record declares a sampled texture at `(group, binding)`.
inline bool stage_record_owns_texture_binding(const reflect::StageRecord& rec, uint32_t group,
                                              uint32_t binding) noexcept {
    if (group >= rec.group_layouts.size()) return false;
    for (const reflect::LayoutEntryDesc& e : rec.group_layouts[group]) {
        if (e.binding == binding) return e.kind == reflect::LayoutEntryDesc::Kind::Texture;
    }
    return false;
}

// True when a WGSL stage's parsed `@group(group)` bindings declare a sampled texture at `binding`.
inline bool wgsl_groups_own_texture_binding(const std::vector<std::vector<WgslBinding>>& groups, uint32_t group,
                                            uint32_t binding) noexcept {
    if (group >= groups.size()) return false;
    for (const WgslBinding& b : groups[group]) {
        if (b.binding == binding) return b.kind == WgslBindingKind::Texture;
    }
    return false;
}

// The recorded hints, each (hash, stage, group, binding) once (the first view's type wins), at most kMax.
class SampleTypeHints {
public:
    static constexpr size_t kMax = 4096;

    // false: already recorded, not an integer format, or full.
    bool note(uint64_t hash, uint8_t stage, uint32_t group, uint32_t binding, uint8_t format) {
        if (!hash) return false;
        const WgslSampleType t = integer_sample_type_of(format);
        if (t == WgslSampleType::Float || list_.size() >= kMax) return false;
        if (!seen_.emplace(hash, stage, group, binding).second) return false;
        list_.push_back(SampleTypeHint{hash, stage, group, binding, t, format});
        return true;
    }
    size_t size() const { return list_.size(); }
    const std::vector<SampleTypeHint>& list() const { return list_; }
    void clear() {
        seen_.clear();
        list_.clear();
    }

    // {"version": 1, "hints": [{"hash": "0x...", "stage": "compute", "group": 0, "binding": 12,
    //   "sample_type": "uint", "format": "rg32uint"}, ...]}
    std::string json() const {
        std::string o = "{\"version\": 1, \"hints\": [";
        for (size_t i = 0; i < list_.size(); ++i) {
            const SampleTypeHint& h = list_[i];
            if (i) o += ", ";
            o += "\n  {\"hash\": \"" + reflect::format_hash(h.hash) + "\", \"stage\": \"";
            o += h.stage == 0 ? "vertex" : h.stage == 1 ? "fragment" : "compute";
            o += "\", \"group\": " + std::to_string(h.group) + ", \"binding\": " + std::to_string(h.binding);
            o += ", \"sample_type\": \"";
            o += h.sample_type == WgslSampleType::Sint ? "sint" : "uint";
            o += "\", \"format\": \"";
            o += format_valid(h.format) ? format_info(h.format).name : "";
            o += "\"}";
        }
        o += list_.empty() ? "]}\n" : "\n]}\n";
        return o;
    }

private:
    std::set<std::tuple<uint64_t, uint8_t, uint32_t, uint32_t>> seen_;
    std::vector<SampleTypeHint> list_;
};

}  // namespace playgta6::gpu::native_exec
