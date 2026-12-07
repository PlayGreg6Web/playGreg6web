#pragma once

// G79 / R5 Bug 3: WebGPU-valid MSAA resolve pipeline & scratch-RT cache helpers (#2419).
//
// Supports:
//  - Depth MSAA resolves (`texture_depth_multisampled_2d`) with valid WebGPU
//    `stencil_front.compare = Always` and `stencil_back.compare = Always`;
//  - Float/UNORM/SNORM/sRGB color MSAA resolves (`texture_multisampled_2d<f32>`, 4-sample average);
//  - Integer color MSAA resolves (`*_UINT` / `*_SINT`, `texture_multisampled_2d<u32/i32>`, sample 0);
//  - Non-RT `CopyDst` resolve destinations via a bounded LRU scratch RT + `CopyTexture`.

#include <cstdint>
#include <functional>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "gpu/cmd_encoder.h"
#include "gpu/pso_cache.h"

namespace playgta6::gpu::bridge {
class StateBridgeDevice;
}

namespace playgta6::gpu::d3d12_guest {

enum class MsaaResolveKind : uint8_t {
    Unsupported = 0,
    Float = 1,
    Uint = 2,
    Sint = 3,
    Depth = 4,
};

// Classifies a WebGPU texture format into its MSAA resolve shader family.
MsaaResolveKind classify_msaa_resolve_format(pso::WgpuTextureFormat format) noexcept;

// Returns the WGSL fragment shader source for a given MSAA resolve kind (empty if unsupported).
std::string_view msaa_resolve_fs_wgsl(MsaaResolveKind kind) noexcept;

struct MsaaResolveCache {
    static constexpr size_t kMaxScratchTextures = 16;

    struct StageSet {
        uint32_t fs = 0;
        uint32_t group_layout = 0;
        uint32_t pipeline_layout = 0;
        std::unordered_map<uint8_t, uint32_t> pipelines;  // WgpuTextureFormat code -> pipeline id
    };

    struct ScratchEntry {
        uint8_t format = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t texture_id = 0;
        uint64_t last_use = 0;
    };

    uint32_t vs = 0;
    StageSet color_float;
    StageSet color_uint;
    StageSet color_sint;
    StageSet depth;
    std::vector<ScratchEntry> scratch_textures;
    uint64_t scratch_tick = 0;
};

struct MsaaResolveCallbacks {
    std::function<uint32_t()> allocate_id;
    std::function<void(const CommandEncoder&)> submit_setup;
};

// Emits a WebGPU-valid MSAA resolve pass (4x MSAA 2D/2D-array subresource -> 1x 2D/2D-array
// subresource) into `enc`. When `dst_attachable` is false and the destination is not the swapchain,
// resolves into a bounded LRU-cached scratch RT and copies into `(dst_texture_id, dst_mip, dst_layer)`.
bool emit_msaa_resolve_impl(MsaaResolveCache& cache,
                            std::mutex& cache_mutex,
                            bridge::StateBridgeDevice& bridge,
                            const MsaaResolveCallbacks& cb,
                            uint32_t dst_texture_id,
                            uint32_t dst_mip,
                            uint32_t dst_layer,
                            uint32_t src_texture_id,
                            uint32_t src_layer,
                            uint32_t resolve_dxgi_format,
                            bool dst_attachable,
                            CommandEncoder& enc);

}  // namespace playgta6::gpu::d3d12_guest
