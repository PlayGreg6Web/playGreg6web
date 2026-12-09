#pragma once

#include <cstddef>
#include <cstdint>

namespace playgta6::gpu::d3d12_guest {
class Device;
}

namespace playgta6::gpu::ffx_upscale {

// AMD FidelityFX SDK 1.1+ / 2.x Upscale API descriptor type IDs
// (FFX_API_EFFECT_ID_UPSCALE = 0x00010000).
inline constexpr uint64_t kCreateContextDescTypeUpscale = 0x00010000ULL;
inline constexpr uint64_t kDispatchDescTypeUpscale = 0x00010001ULL;
inline constexpr uint64_t kQueryDescTypeGetUpscaleRatioFromQualityMode = 0x00010002ULL;
inline constexpr uint64_t kQueryDescTypeGetRenderResolutionFromQualityMode = 0x00010003ULL;
inline constexpr uint64_t kQueryDescTypeGetJitterPhaseCount = 0x00010004ULL;
inline constexpr uint64_t kQueryDescTypeGetJitterOffset = 0x00010005ULL;
inline constexpr uint64_t kQueryDescTypeGetGpuMemoryUsage = 0x00010008ULL;
inline constexpr uint64_t kQueryDescTypeGetGpuMemoryUsageV2 = 0x00010009ULL;

struct FfxApiHeader {
    uint64_t type = 0;
    FfxApiHeader* p_next = nullptr;
};
static_assert(sizeof(FfxApiHeader) == 16);

struct FfxApiDimensions2D {
    uint32_t width = 0;
    uint32_t height = 0;
};
static_assert(sizeof(FfxApiDimensions2D) == 8);

struct FfxApiFloatCoords2D {
    float x = 0.0f;
    float y = 0.0f;
};
static_assert(sizeof(FfxApiFloatCoords2D) == 8);

struct FfxApiResourceDescription {
    uint32_t type = 0;
    uint32_t format = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 0;
    uint32_t mip_count = 0;
    uint32_t flags = 0;
    uint32_t usage = 0;
};
static_assert(sizeof(FfxApiResourceDescription) == 32);

struct FfxApiResource {
    void* resource = nullptr;
    FfxApiResourceDescription description{};
    uint32_t state = 0;
};
static_assert(sizeof(FfxApiResource) == 48);

struct FfxCreateContextDescUpscale {
    FfxApiHeader header{};
    uint32_t flags = 0;
    FfxApiDimensions2D max_render_size{};
    FfxApiDimensions2D max_upscale_size{};
    void* fp_message = nullptr;
};
static_assert(sizeof(FfxCreateContextDescUpscale) == 48);

struct FfxDispatchDescUpscale {
    FfxApiHeader header{};
    void* command_list = nullptr;
    FfxApiResource color{};
    FfxApiResource depth{};
    FfxApiResource motion_vectors{};
    FfxApiResource exposure{};
    FfxApiResource reactive{};
    FfxApiResource transparency_and_composition{};
    FfxApiResource output{};
    FfxApiFloatCoords2D jitter_offset{};
    FfxApiFloatCoords2D motion_vector_scale{};
    FfxApiDimensions2D render_size{};
    FfxApiDimensions2D upscale_size{};
    bool enable_sharpening = false;
    float sharpness = 0.0f;
    float frame_time_delta = 0.0f;
    float pre_exposure = 1.0f;
    bool reset = false;
    float camera_near = 0.0f;
    float camera_far = 0.0f;
    float camera_fov_angle_vertical = 0.0f;
    float view_space_to_meters_factor = 1.0f;
    uint32_t flags = 0;
};
static_assert(offsetof(FfxDispatchDescUpscale, command_list) == 16);
static_assert(offsetof(FfxDispatchDescUpscale, color) == 24);
static_assert(offsetof(FfxDispatchDescUpscale, output) == 312);
static_assert(offsetof(FfxDispatchDescUpscale, jitter_offset) == 360);
static_assert(offsetof(FfxDispatchDescUpscale, render_size) == 376);
static_assert(offsetof(FfxDispatchDescUpscale, upscale_size) == 384);
static_assert(offsetof(FfxDispatchDescUpscale, enable_sharpening) == 392);
static_assert(offsetof(FfxDispatchDescUpscale, sharpness) == 396);
static_assert(sizeof(FfxDispatchDescUpscale) == 432);

struct FfxQueryDescUpscaleGetUpscaleRatioFromQualityMode {
    FfxApiHeader header{};
    uint32_t quality_mode = 0;
    float* out_upscale_ratio = nullptr;
};

struct FfxQueryDescUpscaleGetRenderResolutionFromQualityMode {
    FfxApiHeader header{};
    uint32_t display_width = 0;
    uint32_t display_height = 0;
    uint32_t quality_mode = 0;
    uint32_t* out_render_width = nullptr;
    uint32_t* out_render_height = nullptr;
};

struct FfxQueryDescUpscaleGetJitterOffset {
    FfxApiHeader header{};
    int32_t index = 0;
    int32_t phase_count = 0;
    float* out_x = nullptr;
    float* out_y = nullptr;
};

struct FfxEffectMemoryUsage {
    uint64_t total_usage_in_bytes = 0;
    uint64_t aliasable_usage_in_bytes = 0;
};

struct FfxQueryDescUpscaleGetGpuMemoryUsage {
    FfxApiHeader header{};
    FfxEffectMemoryUsage* gpu_memory_usage_upscaler = nullptr;
};

struct FfxQueryDescUpscaleGetGpuMemoryUsageV2 {
    FfxApiHeader header{};
    void* device = nullptr;
    FfxApiDimensions2D max_render_size{};
    FfxApiDimensions2D max_upscale_size{};
    uint32_t flags = 0;
    FfxEffectMemoryUsage* gpu_memory_usage_upscaler = nullptr;
};

struct Stats {
    uint64_t dispatches_emitted = 0;
    uint64_t dispatches_skipped = 0;
    uint64_t scratch_copies = 0;
};

// Records a jitter-compensated anti-ringing Lanczos2 + optional RCAS HDR upscale pass
// from desc.color -> desc.output into desc.command_list.
// Returns true if the GPU pass was emitted, false if inputs were missing/unsupported.
bool dispatch_upscale(const FfxDispatchDescUpscale& desc,
                      uint32_t context_flags,
                      uint32_t max_upscale_width,
                      uint32_t max_upscale_height);

// Releases cached GPU state associated with a destroyed d3d12_guest::Device.
void forget_device(d3d12_guest::Device* device);

Stats stats();
void reset_stats();

// Pure-function FidelityFX SDK query helpers.
float upscale_ratio_for_quality_mode(uint32_t quality_mode) noexcept;
float halton_value(int32_t index, int32_t base) noexcept;

}  // namespace playgta6::gpu::ffx_upscale
