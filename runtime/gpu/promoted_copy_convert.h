#pragma once

// Lossless CPU texel & row conversion for DXGI texture formats promoted to wider WebGPU formats
// during CopyTextureRegion uploads (R5 Bug 4 & Bug 5, #2419).
//
// Covered conversions:
//   * Packed / alpha-only -> rgba8unorm:
//       A8_UNORM (1B), B5G6R5_UNORM (2B), B5G5R5A1_UNORM (2B), B4G4R4A4_UNORM (2B)
//   * Xbox HDR 10-bit float -> rgba16float:
//       R10G10B10_7E3_A2_FLOAT (4B), R10G10B10_6E4_A2_FLOAT (4B)
//   * Render-target-promoted HDR / SNORM -> float16:
//       R11G11B10_FLOAT (4B) -> rgba16float (8B)
//       R9G9B9E5_SHAREDEXP (4B) -> rgba16float (8B)
//       R8_SNORM (1B) -> r16float (2B), R8G8_SNORM (2B) -> rg16float (4B),
//       R8G8B8A8_SNORM (4B) -> rgba16float (8B)
//   * Promoted 16-bit normalized -> float32 / float16 (delegates to pso::convert_norm16_texels):
//       R16/RG16/RGBA16 UNORM & SNORM

#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/pso_cache.h"

namespace playgta6::gpu::promoted_copy_convert {

enum class ConversionKind : uint8_t {
    None = 0,
    A8UnormToRgba8Unorm,
    B5G6R5UnormToRgba8Unorm,
    B5G5R5A1UnormToRgba8Unorm,
    B4G4R4A4UnormToRgba8Unorm,
    R10G10B10_7E3_A2FloatToRgba16Float,
    R10G10B10_6E4_A2FloatToRgba16Float,
    R11G11B10FloatToRgba16Float,
    R9G9B9E5SharedExpToRgba16Float,
    R8SnormToR16Float,
    R8G8SnormToRg16Float,
    R8G8B8A8SnormToRgba16Float,
    R16UnormToR32Float,
    R16UnormToR16Float,
    R16SnormToR32Float,
    R16SnormToR16Float,
    R16G16UnormToRg32Float,
    R16G16UnormToRg16Float,
    R16G16SnormToRg32Float,
    R16G16SnormToRg16Float,
    R16G16B16A16UnormToRgba32Float,
    R16G16B16A16UnormToRgba16Float,
    R16G16B16A16SnormToRgba32Float,
    R16G16B16A16SnormToRgba16Float,
};

struct ConversionSpec {
    ConversionKind kind = ConversionKind::None;
    uint32_t src_bpp = 0;  // bytes per guest texel
    uint32_t dst_bpp = 0;  // bytes per host WebGPU texel
    bool active() const noexcept { return kind != ConversionKind::None; }
};

// Derives the creation FormatUsage from D3D12_RESOURCE_FLAGS (AllowDepthStencil -> DepthStencil,
// AllowRenderTarget -> RenderTarget, else Sampled), matching Resource::initialize().
pso::FormatUsage format_usage_from_flags(uint32_t resource_flags) noexcept;

// Resolves a texture's actual host WebGPU format: prefers `created_format` registered in
// StateBridgeDevice (preserving storage_base_format() for sRGB+UAV textures and SampledOnly
// promotions), falling back to map_texture_format(dxgi_format, usage, features).
pso::WgpuTextureFormat resolve_wgpu_format(uint32_t dxgi_format, uint32_t resource_flags,
                                           pso::WgpuTextureFormat created_format, uint32_t features) noexcept;

// Classifies the lossless texel conversion from a guest DXGI format to its host WebGPU format.
// Returns ConversionKind::None when no conversion is needed (native match) or unsupported (e.g. BC).
ConversionSpec classify(pso::DxgiFormat from, pso::WgpuTextureFormat to) noexcept;
ConversionSpec classify(uint32_t dxgi_format, pso::WgpuTextureFormat to) noexcept;

// Converts `count` tightly-packed texels according to `kind`. Returns false on invalid kind or null.
bool convert_texels(ConversionKind kind, const uint8_t* src, size_t count, uint8_t* dst) noexcept;

// Converts `slices` x `rows` rows of `width` texels (`src_pitch` bytes between rows, `slice_pitch`
// bytes between slices) into 256-byte-aligned rows in `*out` (`*out_pitch` bytes per row, `rows`
// packed per slice). Reuses `*out`'s capacity and zero-fills row padding.
bool convert_rows(ConversionKind kind, const uint8_t* src, size_t src_size, uint32_t width, uint32_t rows,
                  uint32_t slices, uint32_t src_pitch, uint64_t slice_pitch, std::vector<uint8_t>* out,
                  uint32_t* out_pitch);

}  // namespace playgta6::gpu::promoted_copy_convert
