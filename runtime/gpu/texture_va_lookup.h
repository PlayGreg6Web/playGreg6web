#pragma once

// Multi-owner GPU virtual-address texture index with DXGI format-family & dimension ranking.
//
// Placed resources on a D3D12 heap routinely alias the same GPU VA across passes (for example:
// an R32_UINT visbuffer, an R16G16B16A16_FLOAT HDR target, a D32_FLOAT depth buffer, and an
// R8G8B8A8_UNORM G-buffer sharing one transient heap offset). Keeping every live owner at each
// VA and ranking lookups by:
//   1. Exact DXGI format match
//   2. Compatible typeless / depth-plane / sRGB-sibling view match
//   3. Same DXGI format family
//   4. Matching texture dimension (+ MSAA sample-count match)
//   5. Most recently registered owner (recency)
// avoids wrong-format descriptor decodes and unnecessary dummy fallbacks while preserving O(1)
// recency lookup when no format/dimension hint is supplied.

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "abi/playgta6_abi.h"

namespace playgta6::gpu::bridge {

// Canonical DXGI format family identifier. Concrete formats that share a typeless family map to
// the family's typeless DXGI code (or canonical group code for Xbox-only depth/stencil); standalone
// concrete formats map to their own DXGI code so unrelated formats never share a family.
inline constexpr uint32_t dxgi_format_family(uint32_t dxgi) noexcept {
    switch (dxgi) {
    case 1u: case 2u: case 3u: case 4u:
        return 1u;   // R32G32B32A32
    case 5u: case 6u: case 7u: case 8u:
        return 5u;   // R32G32B32
    case 9u: case 10u: case 11u: case 12u: case 13u: case 14u:
        return 9u;   // R16G16B16A16
    case 15u: case 16u: case 17u: case 18u:
        return 15u;  // R32G32
    case 19u: case 20u: case 21u: case 22u:
        return 19u;  // R32G8X24
    case 23u: case 24u: case 25u: case 89u:
        return 23u;  // R10G10B10A2
    case 27u: case 28u: case 29u: case 30u: case 31u: case 32u:
        return 27u;  // R8G8B8A8
    case 33u: case 34u: case 35u: case 36u: case 37u: case 38u:
        return 33u;  // R16G16
    case 39u: case 40u: case 41u: case 42u: case 43u:
        return 39u;  // R32 (R32_TYPELESS / D32_FLOAT / R32_FLOAT / R32_UINT / R32_SINT)
    case 44u: case 45u: case 46u: case 47u:
        return 44u;  // R24G8
    case 48u: case 49u: case 50u: case 51u: case 52u:
        return 48u;  // R8G8
    case 53u: case 54u: case 55u: case 56u: case 57u: case 58u: case 59u:
        return 53u;  // R16 (R16_TYPELESS / R16_FLOAT / D16_UNORM / R16_UNORM / UINT / SNORM / SINT)
    case 60u: case 61u: case 62u: case 63u: case 64u: case 65u:
        return 60u;  // R8 (+ A8_UNORM at family-fallback rank only; see texture_va_format_rank)
    case 70u: case 71u: case 72u:
        return 70u;  // BC1
    case 73u: case 74u: case 75u:
        return 73u;  // BC2
    case 76u: case 77u: case 78u:
        return 76u;  // BC3
    case 79u: case 80u: case 81u:
        return 79u;  // BC4
    case 82u: case 83u: case 84u:
        return 82u;  // BC5
    case 87u: case 90u: case 91u:
        return 90u;  // B8G8R8A8
    case 88u: case 92u: case 93u:
        return 92u;  // B8G8R8X8
    case 94u: case 95u: case 96u:
        return 94u;  // BC6H
    case 97u: case 98u: case 99u:
        return 97u;  // BC7
    case 118u: case 119u: case 120u:
        return 118u; // Xbox D16_UNORM_S8_UINT / R16_UNORM_X8_TYPELESS / X16_TYPELESS_G8_UINT
    default:
        return dxgi;
    }
}

inline constexpr bool is_dxgi_typeless_format(uint32_t dxgi) noexcept {
    switch (dxgi) {
    case 1u: case 5u: case 9u: case 15u: case 19u: case 23u: case 27u: case 33u:
    case 39u: case 44u: case 48u: case 53u: case 60u: case 70u: case 73u: case 76u:
    case 79u: case 82u: case 90u: case 92u: case 94u: case 97u:
        return true;
    default:
        return false;
    }
}

// Concrete depth/stencil texture format paired with its valid SRV plane format (symmetric).
inline constexpr bool is_depth_stencil_view_pair(uint32_t a, uint32_t b) noexcept {
    auto one_way = [](uint32_t ds, uint32_t plane) noexcept {
        switch (ds) {
        case 40u:  return plane == 41u;                         // D32_FLOAT <-> R32_FLOAT
        case 55u:  return plane == 56u;                         // D16_UNORM <-> R16_UNORM
        case 45u:  return plane == 46u || plane == 47u;         // D24_UNORM_S8_UINT <-> R24_X8 / X24_G8
        case 20u:  return plane == 21u || plane == 22u;         // D32_FLOAT_S8X24_UINT <-> R32_X8X24 / X32_G8X24
        case 118u: return plane == 119u || plane == 120u;       // Xbox D16_UNORM_S8_UINT <-> R16_X8 / X16_G8
        default:   return false;
        }
    };
    return one_way(a, b) || one_way(b, a);
}

// Concrete linear UNORM paired with its sRGB sibling (symmetric).
inline constexpr bool is_srgb_linear_pair(uint32_t a, uint32_t b) noexcept {
    const uint32_t lo = a < b ? a : b;
    const uint32_t hi = a < b ? b : a;
    return (lo == 28u && hi == 29u) ||  // R8G8B8A8_UNORM / SRGB
           (lo == 71u && hi == 72u) ||  // BC1_UNORM / SRGB
           (lo == 74u && hi == 75u) ||  // BC2_UNORM / SRGB
           (lo == 77u && hi == 78u) ||  // BC3_UNORM / SRGB
           (lo == 87u && hi == 91u) ||  // B8G8R8A8_UNORM / SRGB
           (lo == 88u && hi == 93u) ||  // B8G8R8X8_UNORM / SRGB
           (lo == 98u && hi == 99u);    // BC7_UNORM / SRGB
}

// Ranks how well a candidate texture's DXGI format matches a requested view DXGI format:
//   3 = exact format match
//   2 = directly view-compatible (typeless owner, depth-plane SRV pair, or sRGB/linear sibling)
//   1 = same DXGI format family (different concrete interpretation, e.g. R32_UINT vs R32_FLOAT)
//   0 = incompatible format family (or unspecified format)
inline constexpr uint32_t texture_va_format_rank(uint32_t tex_dxgi, uint32_t desired_dxgi) noexcept {
    if (tex_dxgi == 0u || desired_dxgi == 0u) {
        return 0u;
    }
    if (tex_dxgi == desired_dxgi) {
        return 3u;
    }
    if (dxgi_format_family(tex_dxgi) != dxgi_format_family(desired_dxgi)) {
        return 0u;
    }
    // A8_UNORM (65) shares hw_fmt=1 with R8_UNORM on GFX10 but is not part of R8_TYPELESS in D3D12.
    constexpr uint32_t kDxgiA8Unorm = 65u;
    const bool a8_involved = (tex_dxgi == kDxgiA8Unorm || desired_dxgi == kDxgiA8Unorm);
    if (!a8_involved &&
        (is_dxgi_typeless_format(tex_dxgi) || is_dxgi_typeless_format(desired_dxgi) ||
         is_depth_stencil_view_pair(tex_dxgi, desired_dxgi) ||
         is_srgb_linear_pair(tex_dxgi, desired_dxgi))) {
        return 2u;
    }
    return 1u;
}

// Ranks how well a candidate texture's dimension & sample count match a d3d12_state::ViewDimension:
//   2 = matching texture dimension AND matching MSAA-ness
//   1 = matching texture dimension (MSAA differs)
//   0 = dimension mismatch or unspecified view dimension
inline constexpr uint32_t texture_va_dimension_rank(GpuTextureDimension tex_dim, uint32_t tex_sample_count,
                                                    uint32_t desired_view_dim) noexcept {
    GpuTextureDimension want_dim = GpuTextureDimension::Dim2D;
    bool want_msaa = false;
    switch (desired_view_dim) {
    case 2u:   // Texture1D
    case 3u:   // Texture1DArray
        want_dim = GpuTextureDimension::Dim1D;
        break;
    case 4u:   // Texture2D
    case 5u:   // Texture2DArray
    case 9u:   // TextureCube
    case 10u:  // TextureCubeArray
        want_dim = GpuTextureDimension::Dim2D;
        break;
    case 6u:   // Texture2DMs
    case 7u:   // Texture2DMsArray
        want_dim = GpuTextureDimension::Dim2D;
        want_msaa = true;
        break;
    case 8u:   // Texture3D
        want_dim = GpuTextureDimension::Dim3D;
        break;
    default:
        return 0u;
    }
    if (tex_dim != want_dim) {
        return 0u;
    }
    const bool tex_msaa = tex_sample_count > 1u;
    return (tex_msaa == want_msaa) ? 2u : 1u;
}

// Multi-owner VA -> live texture resource-id index (oldest -> newest per VA).
// External locking (StateBridgeDevice::resources_mutex_) serializes mutations and allows
// concurrent lock-shared zero-alloc lookups.
class TextureVaIndex {
public:
    void add_or_promote(uint64_t gpu_va, uint32_t resource_id) {
        if (gpu_va == 0u || resource_id == 0u) {
            return;
        }
        std::vector<uint32_t>& owners = by_va_[gpu_va];
        if (!owners.empty() && owners.back() == resource_id) {
            return;
        }
        if (const auto it = std::find(owners.begin(), owners.end(), resource_id); it != owners.end()) {
            owners.erase(it);
        }
        owners.push_back(resource_id);
    }

    void remove(uint64_t gpu_va, uint32_t resource_id) {
        if (gpu_va == 0u || resource_id == 0u) {
            return;
        }
        const auto it = by_va_.find(gpu_va);
        if (it == by_va_.end()) {
            return;
        }
        std::vector<uint32_t>& owners = it->second;
        owners.erase(std::remove(owners.begin(), owners.end(), resource_id), owners.end());
        if (owners.empty()) {
            by_va_.erase(it);
        }
    }

    // Zero-alloc ranked lookup over all live owners at `gpu_va`.
    // `lookup_info(uint32_t id, uint32_t* out_dxgi, GpuTextureDimension* out_dim, uint32_t* out_samples)`
    // returns true if `id` has metadata available.
    template <typename LookupFn>
    uint32_t find_best(uint64_t gpu_va, uint32_t desired_dxgi, uint32_t desired_view_dim,
                       LookupFn&& lookup_info) const {
        if (gpu_va == 0u) {
            return 0u;
        }
        const auto it = by_va_.find(gpu_va);
        if (it == by_va_.end() || it->second.empty()) {
            return 0u;
        }
        const std::vector<uint32_t>& owners = it->second;
        // Fast path: single owner or pure recency query (no format/dimension hints).
        if (owners.size() == 1u || (desired_dxgi == 0u && desired_view_dim == 0u)) {
            return owners.back();
        }
        uint32_t best_id = owners.back();
        uint32_t best_score = 0u;
        bool has_best = false;
        const uint32_t perfect_score =
            (desired_dxgi != 0u ? (3u << 4) : 0u) | (desired_view_dim != 0u ? 2u : 0u);
        // Walk newest -> oldest; strictly-greater score preserves recency on ties.
        for (size_t i = owners.size(); i-- > 0;) {
            const uint32_t id = owners[i];
            uint32_t tex_dxgi = 0u;
            GpuTextureDimension tex_dim = GpuTextureDimension::Dim2D;
            uint32_t tex_samples = 1u;
            uint32_t score = 0u;
            if (lookup_info(id, &tex_dxgi, &tex_dim, &tex_samples)) {
                const uint32_t fmt_rank = texture_va_format_rank(tex_dxgi, desired_dxgi);
                const uint32_t dim_rank = texture_va_dimension_rank(tex_dim, tex_samples, desired_view_dim);
                score = (fmt_rank << 4) | dim_rank;
            }
            if (!has_best || score > best_score) {
                best_id = id;
                best_score = score;
                has_best = true;
                if (score == perfect_score) {
                    return best_id;
                }
            }
        }
        return best_id;
    }

    size_t owner_count(uint64_t gpu_va) const noexcept {
        const auto it = by_va_.find(gpu_va);
        return it != by_va_.end() ? it->second.size() : 0u;
    }

    size_t unique_va_count() const noexcept { return by_va_.size(); }

private:
    std::unordered_map<uint64_t, std::vector<uint32_t>> by_va_;
};

}  // namespace playgta6::gpu::bridge
