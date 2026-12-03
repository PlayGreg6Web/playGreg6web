#pragma once

// xg_xs.dll texture format metrics (block size and bytes per block) and the full mip chain length.

#include "os/xbox_scarlett.h"

#include <algorithm>
#include <cstdint>

namespace playgta6::os::scarlett {

struct FormatMetrics {
    uint32_t block_width = 1;
    uint32_t block_height = 1;
    uint32_t bytes_per_block = 4;
};

inline FormatMetrics format_metrics(uint32_t dxgi_format) {
    switch (dxgi_format) {
        case kDxgiFormatR8Unorm:
            return {1, 1, 1};
        case kDxgiFormatR8G8Unorm:
        case kDxgiFormatR16Float:
            return {1, 1, 2};
        case kDxgiFormatR8G8B8A8Unorm:
        case kDxgiFormatR8G8B8A8UnormSrgb:
        case kDxgiFormatB8G8R8A8Unorm:
        case kDxgiFormatR32Float:
        case kDxgiFormatD32Float:
        case kDxgiFormatD24UnormS8Uint:
            return {1, 1, 4};
        case kDxgiFormatR16G16B16A16Float:
            return {1, 1, 8};
        case kDxgiFormatR32G32B32A32Float:
            return {1, 1, 16};
        case kDxgiFormatBc1Unorm:
        case kDxgiFormatBc1UnormSrgb:
        case kDxgiFormatBc4Unorm:
            return {4, 4, 8};
        case kDxgiFormatBc2Unorm:
        case kDxgiFormatBc3Unorm:
        case kDxgiFormatBc3UnormSrgb:
        case kDxgiFormatBc5Unorm:
        case kDxgiFormatBc6hUf16:
        case kDxgiFormatBc7Unorm:
        case kDxgiFormatBc7UnormSrgb:
            return {4, 4, 16};
        default:
            return {1, 1, 4};
    }
}

inline uint32_t compute_full_mip_count(uint32_t width, uint32_t height, uint32_t depth) {
    uint32_t dim = std::max({width, height, depth, 1u});
    uint32_t mips = 1;
    while (dim > 1) {
        dim >>= 1u;
        ++mips;
    }
    return std::min(mips, 16u);
}

}  // namespace playgta6::os::scarlett
