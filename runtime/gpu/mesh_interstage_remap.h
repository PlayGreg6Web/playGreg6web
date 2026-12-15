#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

#include "gpu/xbox_embedded_native.h"

namespace playgta6::gpu::bridge {

inline constexpr uint32_t kMaxMeshAttributes = 15;

// Semantic-to-location remap table for the runtime mesh-draw vertex shader (SPI_PS_INPUT_CNTL parity).
// slot[ps_loc] holds the ms_out attribute index feeding @location(ps_loc), or kMissing for default (0,0,0,1).
struct MeshInterstageRemap {
    static constexpr uint8_t kMissing = 0xFFu;
    uint8_t count = 0;
    std::array<uint8_t, kMaxMeshAttributes> slot{};
};

// Reconstructable descriptor of a runtime-generated mesh-draw vertex stage (prewarm v5).
struct MeshDrawVsSpec {
    uint32_t max_vertices = 0;
    uint32_t max_primitives = 0;
    uint32_t vertex_words = 0;
    bool has_remap = false;
    MeshInterstageRemap remap{};
};

// Matches MS FSSM output semantics against PS FSSM input semantics.
// Returns true and populates `out` only when a non-identity mapping (or padded output count) is needed.
inline bool build_mesh_interstage_remap(const d3d12_guest::xbox::FssmStageParam* ms_params, uint8_t ms_count,
                                        const d3d12_guest::xbox::FssmStageParam* ps_params, uint8_t ps_count,
                                        uint32_t attr_count, MeshInterstageRemap* out) noexcept {
    if (out == nullptr || ps_params == nullptr || ps_count == 0 || (ms_count > 0 && ms_params == nullptr)) {
        return false;
    }
    uint8_t ms_loc_by_sem[256];
    std::memset(ms_loc_by_sem, MeshInterstageRemap::kMissing, sizeof(ms_loc_by_sem));
    for (uint8_t i = 0; i < ms_count; ++i) {
        const auto& o = ms_params[i];
        if (ms_loc_by_sem[o.semantic_reg] == MeshInterstageRemap::kMissing) {
            ms_loc_by_sem[o.semantic_reg] = o.location;
        }
    }
    uint32_t max_loc = attr_count;
    for (uint8_t i = 0; i < ps_count; ++i) {
        const uint32_t loc = ps_params[i].location;
        if (loc < kMaxMeshAttributes && loc + 1u > max_loc) {
            max_loc = loc + 1u;
        }
    }
    max_loc = std::min<uint32_t>(max_loc, kMaxMeshAttributes);
    out->count = static_cast<uint8_t>(max_loc);
    out->slot.fill(MeshInterstageRemap::kMissing);
    for (uint32_t i = 0; i < max_loc; ++i) {
        out->slot[i] = i < attr_count ? static_cast<uint8_t>(i) : MeshInterstageRemap::kMissing;
    }
    bool any_non_identity = (max_loc != attr_count);
    if (ms_count == 0) {
        return any_non_identity;
    }
    bool matched_ps_loc[kMaxMeshAttributes]{};
    for (uint8_t i = 0; i < ps_count; ++i) {
        const auto& inp = ps_params[i];
        if (inp.location >= max_loc || matched_ps_loc[inp.location]) {
            continue;
        }
        matched_ps_loc[inp.location] = true;
        const uint8_t src = ms_loc_by_sem[inp.semantic_reg];
        if (src == MeshInterstageRemap::kMissing || src >= attr_count) {
            out->slot[inp.location] = MeshInterstageRemap::kMissing;
            any_non_identity = true;
            continue;
        }
        out->slot[inp.location] = src;
        if (src != inp.location) {
            any_non_identity = true;
        }
    }
    return any_non_identity;
}

}  // namespace playgta6::gpu::bridge
